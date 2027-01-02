// llama.goose: Qwen4-35B-A3B / Pack of Pups 5-Layer DFlash-2 Drafter (loads directly from `.basalt` `dflash2` section!).
//
// Only 294 MB VRAM -> ~0.6 ms per 8-token draft! Reuses the target model's LM head (`b_lm_q`, `b_lm_s`)
// and `pups_gemm_q8_0_b8` / `pups_gemm_f16_b8` / `pups_silu_q8_b8` / `pups_argmax_p1_b8` / `p2_b8`.

import std;
import math;
import file_io;
import gguf;
import basalt_fmt;
import vk_compute from "da-z/goose-gpu@v0.3.0";
import pups_b8_shaders from "../gpu/pups_b8";
import qwen_df2_shaders from "../gpu/qwen_df2";
import basalt_shaders from "../gpu/basalt";
import tensor from "da-z/goose-tensor@v0.3.0";
import dflash2_shaders from "../gpu/dflash2";
import pups_b8_ptx from "../gpu/pups_b8_ptx";
import qwen_df2_ptx from "../gpu/qwen_df2_ptx";
import qwen_df2_cu_ptx from "../gpu/qwen_df2_cu_ptx";
import basalt_cu_b8_ptx from "../gpu/basalt_cu_b8_ptx";
import basalt_ptx from "../gpu/basalt_ptx";
import dflash2_ptx from "../gpu/dflash2_ptx";

fn qdf2_pipe(vk_s: const u8[:], cu_s: const u8[:], n_ro: i64, n_rw: i64) -> i64 {
    return vk_pipe_create(if vk_is_cuda() != 0 { cu_s } else { vk_s }, n_ro, n_rw);
}

root struct QwenDf2 {
    ok: bool,
    has_selector: bool,
    use_dvocab: bool,
    sel_fd: i64,
    vocab_size: i64,
    pred_cb_off: i64,
    succ_cb_off: i64,
    n_dv_base: i64,
    n_dv_cap: i64,
    n_dv_cur: i64,
    b_dvocab: i64,    // [n_dv_cap] u32 draft-vocab token IDs
    b_dv_cfg: i64,    // [1] u32 host-visible active draft-vocab count
    b_tfeat: i64,     // [8 * 10240] f32 (written by target model at layers 20, 24, 28, 32, 36)
    b_df_x: i64,      // [8 * 2048] f32 (host-visible: [embed(anchor), embed(mask)*7])
    b_dyn_inj: i64,   // [2] u32 (host-visible: [inj_pos, n_acc])
    b_dyn_drf: i64,   // [2] u32 (host-visible: [pos, 8])
    b_df_toks: i64,   // [8] u32 (host-visible: drafted token IDs)
    b_top16_val: i64, // [8 * 16] f32 (host-visible)
    b_top16_idx: i64, // [8 * 16] u32 (host-visible)
    b_sel_gate: i64,  // [8 * 256] f32 (host-visible)
    b_k_cache: i64,
    b_v_cache: i64,
    b_fc_q: i64,
    b_fc_s: i64,
    b_norms: i64,
    b_kn: i64,
    b_k_q: i64,
    b_k_s: i64,
    b_v_q: i64,
    b_v_s: i64,
    b_cossin: i64,
    max_seq: i64,
    bf16_lut: f32[>..],   // [65536] O(1) BF16->F32 lookup table (replaces 30k pow() calls/step!)
    pred_cb: u8[>..],     // [V * 512] in-RAM BF16 predecessor codebook (zero pread during decode!)
    succ_cb: u8[>..],     // [V * 512] in-RAM BF16 successor codebook (zero pread during decode!)
    dvocab_ids: u32[>..], // [n_dv_cur] active draft-vocab token IDs (CPU mirror for O(1) remap)
    in_dv_base: u8[>..],
    in_dv_cur: u8[>..],
    ctx_toks: u32[>..],
}

fn qdf2_sync_ctx_vocab(df: QwenDf2&, toks: const u32[:], reset: bool) {
    if !df.ok || !df.use_dvocab { return; }
    if reset {
        for i in 0..df.ctx_toks.len {
            let tid = df.ctx_toks[i] as i64;
            if tid >= 0 && tid < df.in_dv_cur.len { df.in_dv_cur[tid] = df.in_dv_base[tid]; }
        }
        df.ctx_toks.resize(0, 0);
        df.dvocab_ids.resize(df.n_dv_base, 0);
        df.n_dv_cur = df.n_dv_base;
    }
    var added: u32[>..] = [];
    let old_n = df.n_dv_cur;
    for i in 0..toks.len {
        let tid = toks[i] as i64;
        if tid >= 0 && tid < df.in_dv_cur.len && df.in_dv_cur[tid] == 0 && df.n_dv_cur < df.n_dv_cap {
            df.in_dv_cur[tid] = 1;
            df.ctx_toks.push(toks[i]);
            df.dvocab_ids.push(toks[i]);
            added.push(toks[i]);
            df.n_dv_cur = df.n_dv_cur + 1;
        }
    }
    if added.len > 0 {
        vk_upload_u32_at(df.b_dvocab, old_n * 4, added);
    }
    if reset || added.len > 0 {
        vk_upload_u32(df.b_dv_cfg, [df.n_dv_cur as u32]);
    }
}

fn qdf2_u32_1(a: u32) -> i64 { let b = vk_buf_create(4); vk_upload_u32(b, [a]); return b; }
fn qdf2_u32_2(a: u32, b0: u32) -> i64 { let b = vk_buf_create(8); vk_upload_u32(b, [a, b0]); return b; }
fn qdf2_u32_3(a: u32, b0: u32, c: u32) -> i64 { let b = vk_buf_create(12); vk_upload_u32(b, [a, b0, c]); return b; }
fn qdf2_u32_4(a: u32, b0: u32, c: u32, d: u32) -> i64 { let b = vk_buf_create(16); vk_upload_u32(b, [a, b0, c, d]); return b; }
fn qdf2_u32_5(a: u32, b0: u32, c: u32, d: u32, e: u32) -> i64 { let b = vk_buf_create(20); vk_upload_u32(b, [a, b0, c, d, e]); return b; }

fn qdf2_bf16_to_f32(u: u32) -> f32 {
    let bits = u << 16;
    let sign: f32 = if (bits & 0x80000000) != 0 { -1.0 } else { 1.0 };
    let exp_i = ((bits >> 23) & 255) as i32;
    let mant = (bits & 0x7FFFFF) as i32;
    if exp_i == 0 || exp_i == 255 { return 0.0; }
    let e = exp_i - 127;
    let m = 1.0 + (mant as f64) / 8388608.0;
    return (sign as f64 * m * pow(2.0, e as f64)) as f32;
}

fn qdf2_f32_to_f16(v: f32) -> u32 {
    var x = v;
    var sign: u32 = 0;
    if x < 0.0 { sign = 0x8000; x = -x; }
    if x == 0.0 || !(x == x) { return sign; }
    if x >= 65504.0 { return sign | 0x7BFF; }
    if x < 6.103515625e-5 {
        let m = (x * 16777216.0 + 0.5) as i64;
        return sign | ((m & 1023) as u32);
    }
    var e: i64 = 15;
    var f: f64 = x as f64;
    while f >= 2.0 { f = f * 0.5; e = e + 1; }
    while f < 1.0  { f = f * 2.0; e = e - 1; }
    var m = ((f - 1.0) * 1024.0 + 0.5) as i64;
    if m >= 1024 { m = 0; e = e + 1; }
    if e >= 31 { return sign | 0x7BFF; }
    return sign | ((e as u32) << 10) | ((m & 1023) as u32);
}

fn qdf2_find_substr(hay: const u8[:], start: i64, pat: const u8[:]) -> i64 {
    if pat.len == 0 || start + pat.len > hay.len { return -1; }
    var i = start;
    let lim = hay.len - pat.len;
    while i <= lim {
        if hay[i] == pat[0] {
            var ok = true;
            for j in 1..pat.len {
                if hay[i + j] != pat[j] { ok = false; break; }
            }
            if ok { return i; }
        }
        i = i + 1;
    }
    return -1;
}

fn qdf2_parse_i64_after(hay: const u8[:], start: i64, key: const u8[:]) -> i64 {
    let p0 = qdf2_find_substr(hay, start, key);
    if p0 < 0 { return -1; }
    var i = p0 + key.len;
    while i < hay.len && (hay[i] < 48 || hay[i] > 57) { i = i + 1; }
    var v: i64 = 0;
    while i < hay.len && hay[i] >= 48 && hay[i] <= 57 {
        v = v * 10 + ((hay[i] - 48) as i64);
        i = i + 1;
    }
    return v;
}

fn qdf2_find_tensor(meta: const u8[:], df2_start: i64, name: const u8[:], out_off: i64&, out_bytes: i64&) -> bool {
    var qname: u8[>..] = [];
    format(qname, "\"", name, "\"");
    let p = qdf2_find_substr(meta, df2_start, qname);
    if p < 0 { return false; }
    out_off = qdf2_parse_i64_after(meta, p, "\"offset\"");
    out_bytes = qdf2_parse_i64_after(meta, p, "\"bytes\"");
    return out_off >= 0 && out_bytes > 0;
}

fn qdf2_upload_bf16_as_f32(
    fd: i64, sec_off: i64, meta: const u8[:], df2_start: i64, name: const u8[:],
    buf: i64, elem_off: i64, raw_tmp: u8[>..]&, f_tmp: f32[>..]&
) -> bool {
    var off: i64 = 0; var bytes: i64 = 0;
    if !qdf2_find_tensor(meta, df2_start, name, off, bytes) { return false; }
    let n = bytes / 2;
    raw_tmp.resize(bytes, 0);
    let _ = goose_file_pread(fd, sec_off + off, raw_tmp);
    f_tmp.resize(n, 0.0);
    for i in 0..n {
        let u = (raw_tmp[i * 2] as u32) | ((raw_tmp[i * 2 + 1] as u32) << 8);
        f_tmp[i] = qdf2_bf16_to_f32(u);
    }
    vk_upload_f32_at(buf, elem_off * 4, f_tmp);
    return true;
}

fn qdf2_upload_bf16_as_f16(
    fd: i64, sec_off: i64, meta: const u8[:], df2_start: i64, name: const u8[:],
    buf: i64, u32_off: i64, raw_tmp: u8[>..]&, u_tmp: u32[>..]&
) -> bool {
    var off: i64 = 0; var bytes: i64 = 0;
    if !qdf2_find_tensor(meta, df2_start, name, off, bytes) { return false; }
    let nh = bytes / 4;
    raw_tmp.resize(bytes, 0);
    let _ = goose_file_pread(fd, sec_off + off, raw_tmp);
    u_tmp.resize(nh, 0);
    for i in 0..nh {
        let u0 = (raw_tmp[i * 4] as u32) | ((raw_tmp[i * 4 + 1] as u32) << 8);
        let u1 = (raw_tmp[i * 4 + 2] as u32) | ((raw_tmp[i * 4 + 3] as u32) << 8);
        u_tmp[i] = qdf2_f32_to_f16(qdf2_bf16_to_f32(u0)) | (qdf2_f32_to_f16(qdf2_bf16_to_f32(u1)) << 16);
    }
    vk_upload_u32_at(buf, u32_off * 4, u_tmp);
    return true;
}

fn qdf2_upload_q8_0(
    fd: i64, sec_off: i64, meta: const u8[:], df2_start: i64, name: const u8[:],
    N: i64, K: i64, b_q8: i64, q_u32_off: i64, b_sc: i64, s_u32_off: i64,
    raw_tmp: u8[>..]&, s_q8: u32[>..]&, s_sc: u32[>..]&
) -> bool {
    var off: i64 = 0; var bytes: i64 = 0;
    if !qdf2_find_tensor(meta, df2_start, name, off, bytes) { return false; }
    let n_grps = K / 32;
    let n_pairs = n_grps / 2;
    raw_tmp.resize(bytes, 0);
    let _ = goose_file_pread(fd, sec_off + off, raw_tmp);
    s_q8.resize(N * n_grps * 8, 0);
    s_sc.resize(N * n_pairs, 0);
    for r in 0..N {
        let rb_q = r * n_grps * 8;
        let rb_s = r * n_pairs;
        for g in 0..n_grps {
            let boff = (r * n_grps + g) * 34;
            let d16 = (raw_tmp[boff] as u32) | ((raw_tmp[boff + 1] as u32) << 8);
            if (g & 1) == 0 { s_sc[rb_s + (g >> 1)] = d16; }
            else            { s_sc[rb_s + (g >> 1)] = s_sc[rb_s + (g >> 1)] | (d16 << 16); }
            let oq = rb_q + g * 8;
            for w in 0..8 { s_q8[oq + w] = rd_u32(raw_tmp, boff + 2 + w * 4) as u32; }
        }
    }
    vk_upload_u32_at(b_q8, q_u32_off * 4, s_q8);
    vk_upload_u32_at(b_sc, s_u32_off * 4, s_sc);
    return true;
}

// Load 5-layer DFlash-2 drafter from `.basalt` file and record Slot 1 (KV inject) + Slot 2 (8-token draft)!
fn qdf2_init_from_basalt(
    basalt_path: const u8[:], V: i64, max_seq: i64,
    b_lm_q: i64, b_lm_s: i64, head_is_i8: bool,
    df: QwenDf2&
) -> bool {
    df.ok = false;
    let fd = goose_file_open(basalt_path);
    if fd < 0 { return false; }
    var bf = BasaltFile {
        version: 0, n_sections: 0, file_bytes: 0, part: 0, extra_parts: 0,
        hdr: [], sections: [], exp_layers: [], n_expert: 256, meta_raw: []
    };
    if !basalt_open_parse(fd, bf) { goose_file_close(fd); return false; }
    let si = basalt_find_section(bf, "dflash2");
    if si < 0 { goose_file_close(fd); return false; }
    let sec_off = bf.sections[si].offset;
    let df2_start = qdf2_find_substr(bf.meta_raw, 0, "\"dflash2\"");
    if df2_start < 0 { goose_file_close(fd); return false; }

    let L: i64 = 5;
    // Allocate weights (~294 MB VRAM)
    let b_fc_q   = vk_buf_create(2048 * 2560 * 4);
    let b_fc_s   = vk_buf_create(2048 * 160 * 4);
    let b_norms  = vk_buf_create((L * 2 + 2) * 2048 * 4); // [0..4]=in_norm, [5..9]=post_norm, [10]=hidden_norm, [11]=final_norm
    let b_qn     = vk_buf_create(L * 128 * 4);
    let b_kn     = vk_buf_create(L * 128 * 4);
    let b_basek  = vk_buf_create(L * 2 * 4 * 2048 * 4);
    let b_kproj  = vk_buf_create(L * 2 * 512 * 1024 * 4); // FP16 packed
    let b_q_q    = vk_buf_create(L * 2048 * 512 * 4);
    let b_q_s    = vk_buf_create(L * 2048 * 32 * 4);
    let b_k_q    = vk_buf_create(L * 256 * 512 * 4);
    let b_k_s    = vk_buf_create(L * 256 * 32 * 4);
    let b_v_q    = vk_buf_create(L * 256 * 512 * 4);
    let b_v_s    = vk_buf_create(L * 256 * 32 * 4);
    let b_o_q    = vk_buf_create(L * 2048 * 512 * 4);
    let b_o_s    = vk_buf_create(L * 2048 * 32 * 4);
    let b_g_q    = vk_buf_create(L * 6144 * 512 * 4);
    let b_g_s    = vk_buf_create(L * 6144 * 32 * 4);
    let b_u_q    = vk_buf_create(L * 6144 * 512 * 4);
    let b_u_s    = vk_buf_create(L * 6144 * 32 * 4);
    let b_d_q    = vk_buf_create(L * 2048 * 1536 * 4);
    let b_d_s    = vk_buf_create(L * 2048 * 96 * 4);

    var raw_tmp: u8[>..] = [];
    var f_tmp: f32[>..] = [];
    var u_tmp: u32[>..] = [];
    var s_q8: u32[>..] = [];
    var s_sc: u32[>..] = [];
    var tname: u8[>..] = [];

    let _ = qdf2_upload_q8_0(fd, sec_off, bf.meta_raw, df2_start, "fc.weight", 2048, 10240, b_fc_q, 0, b_fc_s, 0, raw_tmp, s_q8, s_sc);
    let _ = qdf2_upload_bf16_as_f32(fd, sec_off, bf.meta_raw, df2_start, "hidden_norm.weight", b_norms, 10 * 2048, raw_tmp, f_tmp);
    let _ = qdf2_upload_bf16_as_f32(fd, sec_off, bf.meta_raw, df2_start, "norm.weight",        b_norms, 11 * 2048, raw_tmp, f_tmp);

    for l in 0..L {
        tname.resize(0, 0); format(tname, "layers.", l, ".input_layernorm.weight");
        let _ = qdf2_upload_bf16_as_f32(fd, sec_off, bf.meta_raw, df2_start, tname, b_norms, l * 2048, raw_tmp, f_tmp);
        tname.resize(0, 0); format(tname, "layers.", l, ".post_attention_layernorm.weight");
        let _ = qdf2_upload_bf16_as_f32(fd, sec_off, bf.meta_raw, df2_start, tname, b_norms, (5 + l) * 2048, raw_tmp, f_tmp);
        tname.resize(0, 0); format(tname, "layers.", l, ".self_attn.q_norm.weight");
        let _ = qdf2_upload_bf16_as_f32(fd, sec_off, bf.meta_raw, df2_start, tname, b_qn, l * 128, raw_tmp, f_tmp);
        tname.resize(0, 0); format(tname, "layers.", l, ".self_attn.k_norm.weight");
        let _ = qdf2_upload_bf16_as_f32(fd, sec_off, bf.meta_raw, df2_start, tname, b_kn, l * 128, raw_tmp, f_tmp);
        tname.resize(0, 0); format(tname, "layers.", l, ".attention_conv.base_kernel");
        let _ = qdf2_upload_bf16_as_f32(fd, sec_off, bf.meta_raw, df2_start, tname, b_basek, (l * 2) * 8192, raw_tmp, f_tmp);
        tname.resize(0, 0); format(tname, "layers.", l, ".mlp_conv.base_kernel");
        let _ = qdf2_upload_bf16_as_f32(fd, sec_off, bf.meta_raw, df2_start, tname, b_basek, (l * 2 + 1) * 8192, raw_tmp, f_tmp);
        tname.resize(0, 0); format(tname, "layers.", l, ".attention_conv.kernel_projection.weight");
        let _ = qdf2_upload_bf16_as_f16(fd, sec_off, bf.meta_raw, df2_start, tname, b_kproj, (l * 2) * 512 * 1024, raw_tmp, u_tmp);
        tname.resize(0, 0); format(tname, "layers.", l, ".mlp_conv.kernel_projection.weight");
        let _ = qdf2_upload_bf16_as_f16(fd, sec_off, bf.meta_raw, df2_start, tname, b_kproj, (l * 2 + 1) * 512 * 1024, raw_tmp, u_tmp);

        tname.resize(0, 0); format(tname, "layers.", l, ".self_attn.q_proj.weight");
        let _ = qdf2_upload_q8_0(fd, sec_off, bf.meta_raw, df2_start, tname, 2048, 2048, b_q_q, l * 2048 * 512, b_q_s, l * 2048 * 32, raw_tmp, s_q8, s_sc);
        tname.resize(0, 0); format(tname, "layers.", l, ".self_attn.k_proj.weight");
        let _ = qdf2_upload_q8_0(fd, sec_off, bf.meta_raw, df2_start, tname, 256,  2048, b_k_q, l * 256 * 512,  b_k_s, l * 256 * 32,  raw_tmp, s_q8, s_sc);
        tname.resize(0, 0); format(tname, "layers.", l, ".self_attn.v_proj.weight");
        let _ = qdf2_upload_q8_0(fd, sec_off, bf.meta_raw, df2_start, tname, 256,  2048, b_v_q, l * 256 * 512,  b_v_s, l * 256 * 32,  raw_tmp, s_q8, s_sc);
        tname.resize(0, 0); format(tname, "layers.", l, ".self_attn.o_proj.weight");
        let _ = qdf2_upload_q8_0(fd, sec_off, bf.meta_raw, df2_start, tname, 2048, 2048, b_o_q, l * 2048 * 512, b_o_s, l * 2048 * 32, raw_tmp, s_q8, s_sc);
        tname.resize(0, 0); format(tname, "layers.", l, ".mlp.gate_proj.weight");
        let _ = qdf2_upload_q8_0(fd, sec_off, bf.meta_raw, df2_start, tname, 6144, 2048, b_g_q, l * 6144 * 512, b_g_s, l * 6144 * 32, raw_tmp, s_q8, s_sc);
        tname.resize(0, 0); format(tname, "layers.", l, ".mlp.up_proj.weight");
        let _ = qdf2_upload_q8_0(fd, sec_off, bf.meta_raw, df2_start, tname, 6144, 2048, b_u_q, l * 6144 * 512, b_u_s, l * 6144 * 32, raw_tmp, s_q8, s_sc);
        tname.resize(0, 0); format(tname, "layers.", l, ".mlp.down_proj.weight");
        let _ = qdf2_upload_q8_0(fd, sec_off, bf.meta_raw, df2_start, tname, 2048, 6144, b_d_q, l * 2048 * 1536, b_d_s, l * 2048 * 96, raw_tmp, s_q8, s_sc);
    }
    // Optional 256-rank bilinear candidate_selector (hidden_projection in 1 MB VRAM, codebooks via pread!)
    df.has_selector = false;
    df.sel_fd = -1;
    df.vocab_size = V;
    df.pred_cb_off = 0;
    df.succ_cb_off = 0;
    let b_sel_w = vk_buf_create(256 * 1024 * 4); // [256, 2048] FP16 packed = 1 MB
    var pred_off: i64 = 0; var pred_bytes: i64 = 0;
    var succ_off: i64 = 0; var succ_bytes: i64 = 0;
    let min_cb_bytes = V * 512;
    if qdf2_upload_bf16_as_f16(fd, sec_off, bf.meta_raw, df2_start, "candidate_selector.hidden_projection.weight", b_sel_w, 0, raw_tmp, u_tmp)
        && qdf2_find_tensor(bf.meta_raw, df2_start, "candidate_selector.predecessor_codebook", pred_off, pred_bytes)
        && qdf2_find_tensor(bf.meta_raw, df2_start, "candidate_selector.successor_codebook", succ_off, succ_bytes)
        && pred_bytes >= min_cb_bytes && succ_bytes >= min_cb_bytes
    {
        df.pred_cb.resize(min_cb_bytes, 0);
        df.succ_cb.resize(min_cb_bytes, 0);
        if goose_file_pread(fd, sec_off + pred_off, df.pred_cb) == min_cb_bytes
            && goose_file_pread(fd, sec_off + succ_off, df.succ_cb) == min_cb_bytes
        {
            df.has_selector = true;
            df.pred_cb_off = sec_off + pred_off;
            df.succ_cb_off = sec_off + succ_off;
        }
    }
    let use_cu_df2: bool = vk_is_cuda() != 0 && vk_cuda_cc() >= 89 && head_is_i8;
    df.use_dvocab = false;
    df.n_dv_base = 0;
    df.n_dv_cap = 0;
    df.n_dv_cur = 0;
    df.b_dvocab = -1;
    df.b_dv_cfg = -1;
    let si_dv = basalt_find_section(bf, "mtp/draft_vocab");
    if use_cu_df2 && si_dv >= 0 && bf.sections[si_dv].bytes >= 4 {
        df.in_dv_base.resize(V, 0);
        df.in_dv_cur.resize(V, 0);
        df.ctx_toks.resize(0, 0);
        df.dvocab_ids.resize(0, 0);
        let dv_sz = bf.sections[si_dv].bytes;
        raw_tmp.resize(dv_sz, 0);
        if goose_file_pread(fd, bf.sections[si_dv].offset, raw_tmp) == dv_sz {
            let n_all = dv_sz / 4;
            var prev: i64 = -1;
            for i in 0..n_all {
                let tid = rd_u32(raw_tmp, i * 4);
                if i > 0 && tid < prev { break; } // end of sorted tier-0 base draft vocab
                prev = tid;
                if tid >= 0 && tid < V {
                    df.dvocab_ids.push(tid as u32);
                    df.in_dv_base[tid] = 1;
                    df.in_dv_cur[tid] = 1;
                }
            }
            if df.dvocab_ids.len >= 1024 {
                df.n_dv_base = df.dvocab_ids.len;
                df.n_dv_cap = df.n_dv_base + 1024;
                df.n_dv_cur = df.n_dv_base;
                df.b_dvocab = vk_buf_create(df.n_dv_cap * 4);
                vk_upload_u32_at(df.b_dvocab, 0, df.dvocab_ids);
                df.b_dv_cfg = vk_buf_create_host(4);
                vk_upload_u32(df.b_dv_cfg, [df.n_dv_base as u32]);
                df.use_dvocab = true;
            }
        }
    }
    goose_file_close(fd);

    // Full RoPE d_h=128, theta=1e7 CosSin table
    let b_cossin = vk_buf_create(max_seq * 128 * 4);
    f_tmp.resize(max_seq * 128, 0.0);
    for p in 0..max_seq {
        for i in 0..64 {
            let freq = 1.0 / pow(10000000.0, (2.0 * (i as f64)) / 128.0);
            let ang = (p as f64) * freq;
            f_tmp[p * 128 + i * 2]     = cos(ang) as f32;
            f_tmp[p * 128 + i * 2 + 1] = sin(ang) as f32;
        }
    }
    vk_upload_f32(b_cossin, f_tmp);

    // Activations & caches
    df.b_tfeat     = vk_buf_create(8 * 10240 * 4);
    df.b_df_x      = vk_buf_create_host(8 * 2048 * 4);
    df.b_dyn_inj   = vk_buf_create_host(8);
    df.b_dyn_drf   = vk_buf_create_host(8);
    df.b_df_toks   = vk_buf_create_host(32);
    df.b_top16_val = vk_buf_create_host(8 * 16 * 4);
    df.b_top16_idx = vk_buf_create_host(8 * 16 * 4);
    df.b_sel_gate  = vk_buf_create_host(8 * 256 * 4);
    df.b_k_cache = vk_buf_create(L * max_seq * 128 * 4);
    df.b_v_cache = vk_buf_create(L * max_seq * 128 * 4);
    df.b_fc_q    = b_fc_q;
    df.b_fc_s    = b_fc_s;
    df.b_norms   = b_norms;
    df.b_kn      = b_kn;
    df.b_k_q     = b_k_q;
    df.b_k_s     = b_k_s;
    df.b_v_q     = b_v_q;
    df.b_v_s     = b_v_s;
    df.b_cossin  = b_cossin;
    df.max_seq   = max_seq;

    let b_tf_q8 = vk_buf_create(8 * 2560 * 4);
    let b_tf_db = vk_buf_create(8 * 1280 * 4);
    let b_h_raw = vk_buf_create(8 * 2048 * 4);
    let b_xn    = vk_buf_create(8 * 2048 * 4);
    let b_xn_q8 = vk_buf_create(8 * 512 * 4);
    let b_xn_db = vk_buf_create(8 * 256 * 4);
    let b_q     = vk_buf_create(8 * 2048 * 4);
    let b_k     = vk_buf_create(8 * 256 * 4);
    let b_v     = vk_buf_create(8 * 256 * 4);
    let b_kd    = vk_buf_create(8 * 256 * 4);
    let b_vd    = vk_buf_create(8 * 256 * 4);
    let b_ao_q8 = vk_buf_create(8 * 512 * 4);
    let b_ao_db = vk_buf_create(8 * 256 * 4);
    let b_sub   = vk_buf_create(8 * 2048 * 4);
    let b_kp    = vk_buf_create(8 * 512 * 4);
    let b_fg    = vk_buf_create(8 * 6144 * 4);
    let b_fu    = vk_buf_create(8 * 6144 * 4);
    let b_sw_q8 = vk_buf_create(8 * 1536 * 4);
    let b_sw_db = vk_buf_create(8 * 768 * 4);
    let lm_v_cap: i64 = if df.use_dvocab { df.n_dv_cap } else { V };
    let b_logits = vk_buf_create(8 * lm_v_cap * 4);
    let b_pval   = vk_buf_create(8 * 64 * 16 * 4);
    let b_pidx   = vk_buf_create(8 * 64 * 16 * 4);
    let b_part_o = if use_cu_df2 { vk_buf_create(16 * 8 * 2048 * 4) } else { -1 };
    let b_part_ml = if use_cu_df2 { vk_buf_create(16 * 8 * 16 * 2 * 4) } else { -1 };

    // Record Slot 1: KV Inject (runs after target prefill or target verify accept!)
    let is_apple = goose_is_apple() != 0;
    let q8_div: u32 = if is_apple { 64 } else { 4 };
    let p_qf = if use_cu_df2 { vk_pipe_create(SHADER_QDF2_CU_QUANT_FEAT_Q32_B8_PTX, 1, 2) } else { qdf2_pipe(SHADER_QDF2_QUANT_FEAT_B8, SHADER_QDF2_QUANT_FEAT_B8_PTX, 1, 2) };
    vk_pipe_bind(p_qf, [df.b_tfeat], [b_tf_q8, b_tf_db]);
    let p_fc = if use_cu_df2 { vk_pipe_create(SHADER_QDF2_CU_GEMM_Q8_0_DP4A_B8_PTX, 5, 1) } else if is_apple { tensor_pipe_gemm_q8_0_b8_coop() } else { qdf2_pipe(SHADER_PUPS_GEMM_Q8_0_B8, SHADER_PUPS_GEMM_Q8_0_B8_PTX, 5, 1) };
    vk_pipe_bind(p_fc, [b_tf_q8, b_tf_db, b_fc_q, b_fc_s, qdf2_u32_4(2048, 320, 0, 0)], [b_h_raw]);
    let p_hn = if use_cu_df2 { vk_pipe_create(SHADER_QDF2_CU_RMSNORM_Q32_B8_PTX, 3, 3) } else { qdf2_pipe(SHADER_QDF2_RMSNORM_Q8_B8, SHADER_QDF2_RMSNORM_Q8_B8_PTX, 3, 3) };
    vk_pipe_bind(p_hn, [b_h_raw, b_norms, qdf2_u32_1(10 * 2048)], [b_xn, b_xn_q8, b_xn_db]);

    vk_cmd_select(1);
    vk_cmd_begin_reusable();
    vk_cmd_dispatch(p_qf, if use_cu_df2 { 320 } else { 40 }, 8, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_fc, if use_cu_df2 { 256 } else { 2048 / q8_div }, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_hn, 1, 8, 1); vk_cmd_barrier();
    for l in 0..L {
        let lu = l as u32;
        let pk = if use_cu_df2 { vk_pipe_create(SHADER_QDF2_CU_GEMM_Q8_0_DP4A_B8_PTX, 5, 1) } else { qdf2_pipe(SHADER_PUPS_GEMM_Q8_0_B8, SHADER_PUPS_GEMM_Q8_0_B8_PTX, 5, 1) };
        vk_pipe_bind(pk, [b_xn_q8, b_xn_db, b_k_q, b_k_s, qdf2_u32_4(256, 64, lu * 256 * 128, lu * 256 * 32)], [b_k]);
        let pv = if use_cu_df2 { vk_pipe_create(SHADER_QDF2_CU_GEMM_Q8_0_DP4A_B8_PTX, 5, 1) } else { qdf2_pipe(SHADER_PUPS_GEMM_Q8_0_B8, SHADER_PUPS_GEMM_Q8_0_B8_PTX, 5, 1) };
        vk_pipe_bind(pv, [b_xn_q8, b_xn_db, b_v_q, b_v_s, qdf2_u32_4(256, 64, lu * 256 * 128, lu * 256 * 32)], [b_v]);
        let pi = if use_cu_df2 { vk_pipe_create(SHADER_QDF2_CU_KV_INJECT_PTX, 6, 2) } else { qdf2_pipe(SHADER_QDF2_KV_INJECT, SHADER_QDF2_KV_INJECT_PTX, 6, 2) };
        vk_pipe_bind(pi, [b_k, b_v, b_kn, b_cossin, df.b_dyn_inj, qdf2_u32_2(lu, max_seq as u32)], [df.b_k_cache, df.b_v_cache]);
        vk_cmd_dispatch(pk, if use_cu_df2 { 32 } else { 64 }, 1, 1);
        vk_cmd_dispatch(pv, if use_cu_df2 { 32 } else { 64 }, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(pi, 2, 8, 1); vk_cmd_barrier();
    }
    vk_cmd_end();

    // Record Slot 2: 5-Layer DFlash-2 Draft + Target LM Head + Argmax (B=8 tokens!)
    let p_sw = if use_cu_df2 { vk_pipe_create(SHADER_QDF2_CU_SILU_Q32_B8_PTX, 2, 2) } else { qdf2_pipe(SHADER_PUPS_SILU_Q8_B8, SHADER_PUPS_SILU_Q8_B8_PTX, 3, 2) };
    if use_cu_df2 {
        vk_pipe_bind(p_sw, [b_fg, b_fu], [b_sw_q8, b_sw_db]);
    } else {
        vk_pipe_bind(p_sw, [b_fg, b_fu, qdf2_u32_3(1, 6144, 6144)], [b_sw_q8, b_sw_db]);
    }
    let p_fn = if use_cu_df2 { vk_pipe_create(SHADER_QDF2_CU_RMSNORM_Q32_B8_PTX, 3, 3) } else { qdf2_pipe(SHADER_QDF2_RMSNORM_Q8_B8, SHADER_QDF2_RMSNORM_Q8_B8_PTX, 3, 3) };
    vk_pipe_bind(p_fn, [df.b_df_x, b_norms, qdf2_u32_1(11 * 2048)], [b_xn, b_xn_q8, b_xn_db]);
    var lm_use_coop = false;
    var p_lm: i64 = -1;
    if use_cu_df2 {
        if df.use_dvocab {
            p_lm = vk_pipe_create(SHADER_QDF2_CU_HEAD_I8_DVOCAB_MMA_B8_PTX, 6, 1);
            vk_pipe_bind(p_lm, [b_xn_q8, b_xn_db, b_lm_q, b_lm_s, df.b_dvocab, df.b_dv_cfg], [b_logits]);
        } else {
            p_lm = vk_pipe_create(SHADER_BASALT_CU_GEMM_I8_MMA_W4_B8_PTX, 5, 1);
            vk_pipe_bind(p_lm, [b_xn_q8, b_xn_db, b_lm_q, b_lm_s, qdf2_u32_4(V as u32, 64, 0, 0)], [b_logits]);
        }
    } else {
        if head_is_i8 && (V % 64) == 0 {
            p_lm = tensor_pipe_gemm_i8_b8_coop();
            if p_lm >= 0 {
                lm_use_coop = true;
                vk_pipe_bind(p_lm, [b_xn, b_lm_q, b_lm_s, qdf2_u32_4(V as u32, 2048, 0, 0)], [b_logits]);
            }
        }
        if !lm_use_coop {
            p_lm = if head_is_i8 {
                tensor_pipe_gemm_i8_dp4a_b8()
            } else {
                qdf2_pipe(SHADER_PUPS_GEMM_Q8_0_B8, SHADER_PUPS_GEMM_Q8_0_B8_PTX, 5, 1)
            };
            let lm_cfg = if head_is_i8 { qdf2_u32_4(V as u32, 128, 0, 0) } else { qdf2_u32_4(V as u32, 64, 0, 0) };
            vk_pipe_bind(p_lm, [b_xn_q8, b_xn_db, b_lm_q, b_lm_s, lm_cfg], [b_logits]);
        }
    }
    let p_sel = if use_cu_df2 { vk_pipe_create(SHADER_BASALT_CU_GEMM_F16_B8_PTX, 3, 1) } else { qdf2_pipe(SHADER_PUPS_GEMM_F16_B8, SHADER_PUPS_GEMM_F16_B8_PTX, 3, 1) };
    if use_cu_df2 {
        vk_pipe_bind(p_sel, [b_xn, b_sel_w, qdf2_u32_3(256, 256, 0)], [df.b_sel_gate]);
    } else {
        vk_pipe_bind(p_sel, [b_xn, b_sel_w, qdf2_u32_5(256, 2048, 0, 1, 256)], [df.b_sel_gate]);
    }
    let b_vcfg = if df.use_dvocab { df.b_dv_cfg } else { qdf2_u32_1(V as u32) };
    let p_a1 = qdf2_pipe(SHADER_PUPS_ARGMAX_P1_B8, SHADER_PUPS_ARGMAX_P1_B8_PTX, 2, 2);
    vk_pipe_bind(p_a1, [b_logits, b_vcfg], [b_pval, b_pidx]);
    let p_a2 = qdf2_pipe(SHADER_PUPS_ARGMAX_P2_B8, SHADER_PUPS_ARGMAX_P2_B8_PTX, 2, 1);
    vk_pipe_bind(p_a2, [b_pval, b_pidx], [df.b_df_toks]);
    let p_t1 = qdf2_pipe(SHADER_DF2_TOPK16_P1, SHADER_DF2_TOPK16_P1_PTX, 2, 2);
    vk_pipe_bind(p_t1, [b_logits, b_vcfg], [b_pval, b_pidx]);
    let p_t2 = qdf2_pipe(SHADER_DF2_TOPK16_P2, SHADER_DF2_TOPK16_P2_PTX, 2, 2);
    vk_pipe_bind(p_t2, [b_pval, b_pidx], [df.b_top16_val, df.b_top16_idx]);

    vk_cmd_select(2);
    vk_cmd_begin_reusable();
    for l in 0..L {
        let lu = l as u32;
        let pn1 = if use_cu_df2 { vk_pipe_create(SHADER_QDF2_CU_RMSNORM_Q32_B8_PTX, 3, 3) } else { qdf2_pipe(SHADER_QDF2_RMSNORM_Q8_B8, SHADER_QDF2_RMSNORM_Q8_B8_PTX, 3, 3) };
        vk_pipe_bind(pn1, [df.b_df_x, b_norms, qdf2_u32_1(lu * 2048)], [b_xn, b_xn_q8, b_xn_db]);
        let pq = if use_cu_df2 { vk_pipe_create(SHADER_QDF2_CU_GEMM_Q8_0_DP4A_B8_PTX, 5, 1) } else if is_apple { tensor_pipe_gemm_q8_0_b8_coop() } else { qdf2_pipe(SHADER_PUPS_GEMM_Q8_0_B8, SHADER_PUPS_GEMM_Q8_0_B8_PTX, 5, 1) };
        vk_pipe_bind(pq, [b_xn_q8, b_xn_db, b_q_q, b_q_s, qdf2_u32_4(2048, 64, lu * 2048 * 128, lu * 2048 * 32)], [b_q]);
        let pk = if use_cu_df2 { vk_pipe_create(SHADER_QDF2_CU_GEMM_Q8_0_DP4A_B8_PTX, 5, 1) } else { qdf2_pipe(SHADER_PUPS_GEMM_Q8_0_B8, SHADER_PUPS_GEMM_Q8_0_B8_PTX, 5, 1) };
        vk_pipe_bind(pk, [b_xn_q8, b_xn_db, b_k_q, b_k_s, qdf2_u32_4(256, 64, lu * 256 * 128, lu * 256 * 32)], [b_k]);
        let pv = if use_cu_df2 { vk_pipe_create(SHADER_QDF2_CU_GEMM_Q8_0_DP4A_B8_PTX, 5, 1) } else { qdf2_pipe(SHADER_PUPS_GEMM_Q8_0_B8, SHADER_PUPS_GEMM_Q8_0_B8_PTX, 5, 1) };
        vk_pipe_bind(pv, [b_xn_q8, b_xn_db, b_v_q, b_v_s, qdf2_u32_4(256, 64, lu * 256 * 128, lu * 256 * 32)], [b_v]);
        let pdk = if use_cu_df2 { vk_pipe_create(SHADER_QDF2_CU_DRAFT_KV_B8_PTX, 6, 2) } else { qdf2_pipe(SHADER_QDF2_DRAFT_KV_B8, SHADER_QDF2_DRAFT_KV_B8_PTX, 6, 2) };
        vk_pipe_bind(pdk, [b_k, b_v, b_kn, b_cossin, df.b_dyn_drf, qdf2_u32_1(lu)], [b_kd, b_vd]);
        var pat: i64 = -1;
        var pat_r: i64 = -1;
        if use_cu_df2 {
            pat = vk_pipe_create(SHADER_QDF2_CU_ATTN_SPLIT_B8_PTX, 9, 2);
            vk_pipe_bind(pat, [b_q, b_qn, b_cossin, df.b_k_cache, df.b_v_cache, b_kd, b_vd, df.b_dyn_drf, qdf2_u32_2(lu, max_seq as u32)], [b_part_o, b_part_ml]);
            pat_r = vk_pipe_create(SHADER_QDF2_CU_ATTN_REDUCE_Q32_B8_PTX, 2, 2);
            vk_pipe_bind(pat_r, [b_part_o, b_part_ml], [b_ao_q8, b_ao_db]);
        } else {
            pat = qdf2_pipe(SHADER_QDF2_ATTN_B8, SHADER_QDF2_ATTN_B8_PTX, 9, 2);
            vk_pipe_bind(pat, [b_q, b_qn, b_cossin, df.b_k_cache, df.b_v_cache, b_kd, b_vd, df.b_dyn_drf, qdf2_u32_2(lu, max_seq as u32)], [b_ao_q8, b_ao_db]);
        }
        let po = if use_cu_df2 { vk_pipe_create(SHADER_QDF2_CU_GEMM_Q8_0_DP4A_B8_PTX, 5, 1) } else if is_apple { tensor_pipe_gemm_q8_0_b8_coop() } else { qdf2_pipe(SHADER_PUPS_GEMM_Q8_0_B8, SHADER_PUPS_GEMM_Q8_0_B8_PTX, 5, 1) };
        vk_pipe_bind(po, [b_ao_q8, b_ao_db, b_o_q, b_o_s, qdf2_u32_4(2048, 64, lu * 2048 * 128, lu * 2048 * 32)], [b_sub]);
        let pkp1 = if use_cu_df2 { vk_pipe_create(SHADER_BASALT_CU_GEMM_F16_MMA_B8_PTX, 3, 1) } else { qdf2_pipe(SHADER_PUPS_GEMM_F16_B8, SHADER_PUPS_GEMM_F16_B8_PTX, 3, 1) };
        if use_cu_df2 {
            vk_pipe_bind(pkp1, [b_xn, b_kproj, qdf2_u32_3(512, 256, (lu * 2) * 512 * 256)], [b_kp]);
        } else {
            vk_pipe_bind(pkp1, [b_xn, b_kproj, qdf2_u32_5(512, 2048, (lu * 2) * 512 * 1024, 1, 512)], [b_kp]);
        }
        let ppre1 = if use_cu_df2 { vk_pipe_create(SHADER_QDF2_CU_PRE_CONV_Q32_B8_PTX, 4, 2) } else { qdf2_pipe(SHADER_QDF2_PRE_CONV_Q8_B8, SHADER_QDF2_PRE_CONV_Q8_B8_PTX, 4, 2) };
        vk_pipe_bind(ppre1, [b_xn, b_kp, b_basek, qdf2_u32_1((lu * 2) * 8192)], [b_xn_q8, b_xn_db]);
        let pc1 = if use_cu_df2 { vk_pipe_create(SHADER_QDF2_CU_DYN_CONV_ADD_B8_PTX, 4, 1) } else { qdf2_pipe(SHADER_QDF2_DYN_CONV_ADD_B8, SHADER_QDF2_DYN_CONV_ADD_B8_PTX, 4, 1) };
        vk_pipe_bind(pc1, [b_sub, b_kp, b_basek, qdf2_u32_1((lu * 2) * 8192)], [df.b_df_x]);

        let pn2 = if use_cu_df2 { vk_pipe_create(SHADER_QDF2_CU_RMSNORM_Q32_B8_PTX, 3, 3) } else { qdf2_pipe(SHADER_QDF2_RMSNORM_Q8_B8, SHADER_QDF2_RMSNORM_Q8_B8_PTX, 3, 3) };
        vk_pipe_bind(pn2, [df.b_df_x, b_norms, qdf2_u32_1((5 + lu) * 2048)], [b_xn, b_xn_q8, b_xn_db]);
        let pg = if use_cu_df2 { vk_pipe_create(SHADER_QDF2_CU_GEMM_Q8_0_MMA_B8_PTX, 5, 1) } else if is_apple { tensor_pipe_gemm_q8_0_b8_coop() } else { qdf2_pipe(SHADER_PUPS_GEMM_Q8_0_B8, SHADER_PUPS_GEMM_Q8_0_B8_PTX, 5, 1) };
        vk_pipe_bind(pg, [b_xn_q8, b_xn_db, b_g_q, b_g_s, qdf2_u32_4(6144, 64, lu * 6144 * 128, lu * 6144 * 32)], [b_fg]);
        let pu = if use_cu_df2 { vk_pipe_create(SHADER_QDF2_CU_GEMM_Q8_0_MMA_B8_PTX, 5, 1) } else if is_apple { tensor_pipe_gemm_q8_0_b8_coop() } else { qdf2_pipe(SHADER_PUPS_GEMM_Q8_0_B8, SHADER_PUPS_GEMM_Q8_0_B8_PTX, 5, 1) };
        vk_pipe_bind(pu, [b_xn_q8, b_xn_db, b_u_q, b_u_s, qdf2_u32_4(6144, 64, lu * 6144 * 128, lu * 6144 * 32)], [b_fu]);
        let pd = if use_cu_df2 { vk_pipe_create(SHADER_QDF2_CU_GEMM_Q8_0_DP4A_B8_PTX, 5, 1) } else if is_apple { tensor_pipe_gemm_q8_0_b8_coop() } else { qdf2_pipe(SHADER_PUPS_GEMM_Q8_0_B8, SHADER_PUPS_GEMM_Q8_0_B8_PTX, 5, 1) };
        vk_pipe_bind(pd, [b_sw_q8, b_sw_db, b_d_q, b_d_s, qdf2_u32_4(2048, 192, lu * 2048 * 384, lu * 2048 * 96)], [b_sub]);
        let pkp2 = if use_cu_df2 { vk_pipe_create(SHADER_BASALT_CU_GEMM_F16_MMA_B8_PTX, 3, 1) } else { qdf2_pipe(SHADER_PUPS_GEMM_F16_B8, SHADER_PUPS_GEMM_F16_B8_PTX, 3, 1) };
        if use_cu_df2 {
            vk_pipe_bind(pkp2, [b_xn, b_kproj, qdf2_u32_3(512, 256, (lu * 2 + 1) * 512 * 256)], [b_kp]);
        } else {
            vk_pipe_bind(pkp2, [b_xn, b_kproj, qdf2_u32_5(512, 2048, (lu * 2 + 1) * 512 * 1024, 1, 512)], [b_kp]);
        }
        let ppre2 = if use_cu_df2 { vk_pipe_create(SHADER_QDF2_CU_PRE_CONV_Q32_B8_PTX, 4, 2) } else { qdf2_pipe(SHADER_QDF2_PRE_CONV_Q8_B8, SHADER_QDF2_PRE_CONV_Q8_B8_PTX, 4, 2) };
        vk_pipe_bind(ppre2, [b_xn, b_kp, b_basek, qdf2_u32_1((lu * 2 + 1) * 8192)], [b_xn_q8, b_xn_db]);
        let pc2 = if use_cu_df2 { vk_pipe_create(SHADER_QDF2_CU_DYN_CONV_ADD_B8_PTX, 4, 1) } else { qdf2_pipe(SHADER_QDF2_DYN_CONV_ADD_B8, SHADER_QDF2_DYN_CONV_ADD_B8_PTX, 4, 1) };
        vk_pipe_bind(pc2, [b_sub, b_kp, b_basek, qdf2_u32_1((lu * 2 + 1) * 8192)], [df.b_df_x]);

        vk_cmd_dispatch(pn1, 1, 8, 1); vk_cmd_barrier();
        vk_cmd_dispatch(pkp1, if use_cu_df2 { 32 } else { 128 }, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(ppre1, 8, 8, 1); vk_cmd_barrier();
        vk_cmd_dispatch(pq, if use_cu_df2 { 256 } else { 2048 / q8_div }, 1, 1);
        vk_cmd_dispatch(pk, if use_cu_df2 { 32 } else { 64 }, 1, 1);
        vk_cmd_dispatch(pv, if use_cu_df2 { 32 } else { 64 }, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(pdk, 2, 8, 1); vk_cmd_barrier();
        if use_cu_df2 {
            vk_cmd_dispatch(pat, 2, 8, 16); vk_cmd_barrier();
            vk_cmd_dispatch(pat_r, 16, 8, 1); vk_cmd_barrier();
        } else {
            vk_cmd_dispatch(pat, 16, 8, 1); vk_cmd_barrier();
        }
        vk_cmd_dispatch(po, if use_cu_df2 { 256 } else { 2048 / q8_div }, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(pc1, 8, 8, 1); vk_cmd_barrier();

        vk_cmd_dispatch(pn2, 1, 8, 1); vk_cmd_barrier();
        vk_cmd_dispatch(pkp2, if use_cu_df2 { 32 } else { 128 }, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(ppre2, 8, 8, 1); vk_cmd_barrier();
        vk_cmd_dispatch(pg, if use_cu_df2 { 192 } else { 6144 / q8_div }, 1, 1);
        vk_cmd_dispatch(pu, if use_cu_df2 { 192 } else { 6144 / q8_div }, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_sw, 24, 8, 1); vk_cmd_barrier();
        vk_cmd_dispatch(pd, if use_cu_df2 { 256 } else { 2048 / q8_div }, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(pc2, 8, 8, 1); vk_cmd_barrier();
    }
    vk_cmd_dispatch(p_fn, 1, 8, 1); vk_cmd_barrier();
    if df.has_selector {
        vk_cmd_dispatch(p_sel, if use_cu_df2 { 256 } else { 64 }, 1, 1);
    }
    if use_cu_df2 {
        vk_cmd_dispatch(p_lm, ((lm_v_cap + 31) / 32) as u32, 1, 1); vk_cmd_barrier();
    } else if lm_use_coop {
        vk_cmd_dispatch(p_lm, (V / 64) as u32, 1, 1); vk_cmd_barrier();
    } else {
        vk_cmd_dispatch(p_lm, ((V + 3) / 4) as u32, 1, 1); vk_cmd_barrier();
    }
    if df.has_selector {
        vk_cmd_dispatch(p_t1, 64, 8, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_t2, 1, 8, 1);
    } else {
        vk_cmd_dispatch(p_a1, 64, 8, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_a2, 1, 8, 1);
    }
    vk_cmd_end();

    df.ok = true;
    df.bf16_lut.resize(65536, 0.0);
    for u in 0..65536 { df.bf16_lut[u] = qdf2_bf16_to_f32(u as u32); }
    if df.has_selector {
        print("llama.goose [DFlash-2 Qwen4]: loaded 5L Q8_0 drafter (294 MB VRAM, B=8, candidate_selector=on) from .basalt!");
    } else {
        print("llama.goose [DFlash-2 Qwen4]: loaded 5L Q8_0 drafter (294 MB VRAM, B=8, candidate_selector=off) from .basalt!");
    }
    return true;
}

// Record 1-submit B<=512 CoopMat DFlash-2 KV prefill injection into `slot_id` (replaces 124 B=8 submits!).
// Scratch buffers (`b_h_raw`, `b_xn`: >= 512*2048 f32; `b_k`, `b_v`: >= 512*256 f32) alias idle prefill buffers!
fn qdf2_record_prefill_inject_b512(
    df: const QwenDf2&,
    b64_tfeat: i64,
    b_h_raw: i64, b_xn: i64, b_k: i64, b_v: i64,
    slot_id: i64
) -> bool {
    if !df.ok { return false; }
    let p_fc = tensor_pipe_gemm_q8_0_coop();
    if p_fc < 0 { return false; }
    vk_pipe_bind(p_fc, [b64_tfeat, df.b_fc_q, df.b_fc_s, df.b_dyn_inj, qdf2_u32_4(2048, 320, 0, 0)], [b_h_raw]);
    let p_hn = qdf2_pipe(SHADER_QDF2_RMSNORM_F32_B512, SHADER_QDF2_RMSNORM_F32_B512_PTX, 4, 1);
    vk_pipe_bind(p_hn, [b_h_raw, df.b_norms, df.b_dyn_inj, qdf2_u32_1(10 * 2048)], [b_xn]);

    vk_cmd_select(slot_id);
    vk_cmd_begin_reusable();
    vk_cmd_dispatch(p_fc, 32, 8, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_hn, 1, 512, 1); vk_cmd_barrier();
    for l in 0..5 {
        let lu = l as u32;
        let pk = tensor_pipe_gemm_q8_0_coop();
        vk_pipe_bind(pk, [b_xn, df.b_k_q, df.b_k_s, df.b_dyn_inj, qdf2_u32_4(256, 64, lu * 256 * 128, lu * 256 * 32)], [b_k]);
        let pv = tensor_pipe_gemm_q8_0_coop();
        vk_pipe_bind(pv, [b_xn, df.b_v_q, df.b_v_s, df.b_dyn_inj, qdf2_u32_4(256, 64, lu * 256 * 128, lu * 256 * 32)], [b_v]);
        let pi = qdf2_pipe(SHADER_QDF2_KV_INJECT, SHADER_QDF2_KV_INJECT_PTX, 6, 2);
        vk_pipe_bind(pi, [b_k, b_v, df.b_kn, df.b_cossin, df.b_dyn_inj, qdf2_u32_2(lu, df.max_seq as u32)], [df.b_k_cache, df.b_v_cache]);
        vk_cmd_dispatch(pk, 4, 8, 1);
        vk_cmd_dispatch(pv, 4, 8, 1); vk_cmd_barrier();
        vk_cmd_dispatch(pi, 2, 512, 1); vk_cmd_barrier();
    }
    vk_cmd_end();
    return true;
}

// 256-rank bilinear candidate_selector path walk on CPU (~20 us, exact BF16 codebooks + calibrated draft probs!).
fn qdf2_select_path_probs(df: const QwenDf2&, anchor: u32, out_cand: u32[:], out_prob: f32[:]) {
    out_cand[0] = anchor;
    out_prob[0] = 1.0;
    if !df.has_selector || df.pred_cb.len < df.vocab_size * 512 || df.vocab_size <= 0 {
        var df_toks: u32[8] = [0; 8];
        vk_download_u32(df.b_df_toks, df_toks);
        for k in 1..8 {
            let raw_id = df_toks[k] as i64;
            out_cand[k] = if df.use_dvocab && raw_id >= 0 && raw_id < df.dvocab_ids.len { df.dvocab_ids[raw_id] } else { df_toks[k] };
            out_prob[k] = 0.8;
        }
        return;
    }
    var top_val: f32[128] = [0.0; 128];
    var top_idx: u32[128] = [0; 128];
    var gate: f32[2048] = [0.0; 2048];
    vk_download_f32(df.b_top16_val, top_val);
    vk_download_u32(df.b_top16_idx, top_idx);
    vk_download_f32(df.b_sel_gate, gate);
    if df.use_dvocab {
        for i in 0..128 {
            let di = top_idx[i] as i64;
            if di >= 0 && di < df.dvocab_ids.len { top_idx[i] = df.dvocab_ids[di]; }
        }
    }

    var cond: f32[256] = [0.0; 256];
    var scs: f32[16] = [0.0; 16];
    var pred: i64 = anchor as i64;
    for p in 1..8 {
        var has_pred = false;
        if pred >= 0 && pred < df.vocab_size {
            has_pred = true;
            let pbase = pred * 512;
            let g_off = p * 256;
            for r in 0..256 {
                let u = (df.pred_cb[pbase + r * 2] as i64) | ((df.pred_cb[pbase + r * 2 + 1] as i64) << 8);
                cond[r] = df.bf16_lut[u] * gate[g_off + r];
            }
        }
        var best_sc: f32 = -1.0e9;
        var best_tok: u32 = top_idx[p * 16];
        for k in 0..16 {
            let cand: i64 = top_idx[p * 16 + k] as i64;
            var dot: f32 = 0.0;
            if has_pred && cand >= 0 && cand < df.vocab_size {
                let sbase = cand * 512;
                for r in 0..256 {
                    let u = (df.succ_cb[sbase + r * 2] as i64) | ((df.succ_cb[sbase + r * 2 + 1] as i64) << 8);
                    dot = dot + cond[r] * df.bf16_lut[u];
                }
            }
            let sc = top_val[p * 16 + k] + dot;
            scs[k] = sc;
            if sc > best_sc {
                best_sc = sc;
                best_tok = cand as u32;
            }
        }
        var sum_e: f32 = 0.0;
        for k in 0..16 {
            let d: f32 = scs[k] - best_sc;
            if d > -20.0 { sum_e = sum_e + (exp(d as f64) as f32); }
        }
        out_cand[p] = best_tok;
        out_prob[p] = if sum_e > 0.0 { 1.0 / sum_e } else { 0.5 };
        pred = best_tok as i64;
    }
}

fn qdf2_select_path(df: const QwenDf2&, anchor: u32, out_cand: u32[:]) {
    var dummy_p: f32[8] = [0.0; 8];
    qdf2_select_path_probs(df, anchor, out_cand, dummy_p);
}
