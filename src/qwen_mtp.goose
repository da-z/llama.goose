// llama.goose: Qwen4-35B-A3B Native MTP (Multi-Token Prediction) Drafter (Vulkan 1.4 / Metal).
//
// Loads the 1-layer Qwen4-Exp MTP drafter directly from `.basalt` (`mtp/dense`, `mtp/dense.index`,
// `mtp/experts` Q2_0, `mtp/draft_vocab`, and the 6 `mtp.*` FP8 hyper-connection matrices in `hc_fp8`)
// into ~275 MB VRAM, sharing the main model's `head_i8` LM head and `b_cossin` RoPE table.
//
// Command buffer slots used (disjoint from DFlash-2 and hybrid B=512 prefill):
//   - Slot 101: KV-only catch-up (fc_emb + fc_hid + Attn HC + K/V append; ~0.03 ms/tok)
//   - Slot 102: Full 1-step MTP draft (updates `b_r_in` in-place with R_out + outputs tok & top-1 prob)
//   - Slot 103: Copy target `b_res_hc[0]` -> `b_r_in`
//   - Slot 104: Copy target `b8_res_hc[row]` -> `b_r_in`
//   - Slot 105: Copy target `b64_res_hc[row]` -> `b_r_in`

import std;
import os;
import math;
import file_io;
import basalt_fmt;
import qwen_df2;
import vk_compute from "da-z/goose-gpu@v0.3.0";
import pups_ptx from "../gpu/pups_ptx";
import basalt_ptx from "../gpu/basalt_ptx";
import qwen_mtp_ptx from "../gpu/qwen_mtp_ptx";
import tensor from "da-z/goose-tensor@v0.3.0";
import pups_shaders from "../gpu/pups";
import basalt_shaders from "../gpu/basalt";
import qwen_mtp_shaders from "../gpu/qwen_mtp";

fn qmtp_pipe(vk_s: const u8[:], cu_s: const u8[:], n_ro: i64, n_rw: i64) -> i64 {
    return vk_pipe_create(if vk_is_cuda() != 0 { cu_s } else { vk_s }, n_ro, n_rw);
}

root struct QwenMtp {
    ok: bool,
    max_seq: i64,
    n_dv_base: i64,
    n_dv_cap: i64,
    n_dv_cur: i64,
    b_r_in: i64,
    b_emb_in: i64,
    b_pos: i64,
    b_copy_row: i64,
    b_dv_cfg: i64,
    b_dvocab: i64,
    b_out_tok: i64,
    b_out_prob: i64,
    has_b8_copy: bool,
    has_b64_copy: bool,
    in_dv_base: u8[>..],
    in_dv_cur: u8[>..],
    ctx_toks: u32[>..],
}

fn qmtp_u32_1(a: u32) -> i64 {
    let b = vk_buf_create(4);
    vk_upload_u32(b, [a]);
    return b;
}

fn qmtp_u32_2(a: u32, c: u32) -> i64 {
    let b = vk_buf_create(8);
    vk_upload_u32(b, [a, c]);
    return b;
}

fn qmtp_u32_4(a: u32, c: u32, d: u32, e: u32) -> i64 {
    let b = vk_buf_create(16);
    vk_upload_u32(b, [a, c, d, e]);
    return b;
}

fn qmtp_parse_i64_at(buf: const u8[:], p0: i64, end: i64, next_p: i64&) -> i64 {
    var p = p0;
    while p < end && (buf[p] == 32 || buf[p] == 9) { p = p + 1; }
    var v: i64 = 0;
    while p < end && buf[p] >= 48 && buf[p] <= 57 {
        v = v * 10 + ((buf[p] - 48) as i64);
        p = p + 1;
    }
    next_p = p;
    return v;
}

// Parse `<name> <kind> <rows> <cols> <off> <bytes>` lines in `mtp/dense.index`.
fn qmtp_find_dense(idx: const u8[:], name: const u8[:], out_off: i64&, out_bytes: i64&) -> bool {
    let n = idx.len;
    var p: i64 = 0;
    while p < n {
        var le = p;
        while le < n && idx[le] != 10 && idx[le] != 13 { le = le + 1; }
        var ns = p;
        while ns < le && idx[ns] != 32 && idx[ns] != 9 { ns = ns + 1; }
        if ns - p == name.len {
            var eq = true;
            for i in 0..name.len {
                if idx[p + i] != name[i] { eq = false; break; }
            }
            if eq {
                var q = ns;
                while q < le && (idx[q] == 32 || idx[q] == 9) { q = q + 1; }
                while q < le && idx[q] != 32 && idx[q] != 9 { q = q + 1; } // skip kind
                var np: i64 = q;
                let _ = qmtp_parse_i64_at(idx, np, le, np); // rows
                let _ = qmtp_parse_i64_at(idx, np, le, np); // cols
                out_off = qmtp_parse_i64_at(idx, np, le, np);
                out_bytes = qmtp_parse_i64_at(idx, np, le, np);
                return true;
            }
        }
        p = le + 1;
    }
    return false;
}

fn qmtp_upload_f32(
    fd: i64, sec_off: i64, idx: const u8[:], name: const u8[:],
    dst_buf: i64, dst_f32_off: i64, raw_tmp: u8[>..]&, f_tmp: f32[>..]&
) -> bool {
    var off: i64 = 0; var bytes: i64 = 0;
    if !qmtp_find_dense(idx, name, off, bytes) { return false; }
    raw_tmp.resize(bytes, 0);
    let _ = goose_file_pread(fd, sec_off + off, raw_tmp);
    let nf = bytes / 4;
    f_tmp.resize(nf, 0.0);
    for i in 0..nf { f_tmp[i] = rd_f32(raw_tmp, i * 4); }
    vk_upload_f32_at(dst_buf, dst_f32_off * 4, f_tmp);
    return true;
}

fn qmtp_upload_bf16_as_f16(
    fd: i64, sec_off: i64, idx: const u8[:], name: const u8[:],
    dst_buf: i64, dst_u32_off: i64, raw_tmp: u8[>..]&, u_tmp: u32[>..]&
) -> bool {
    var off: i64 = 0; var bytes: i64 = 0;
    if !qmtp_find_dense(idx, name, off, bytes) { return false; }
    raw_tmp.resize(bytes, 0);
    let _ = goose_file_pread(fd, sec_off + off, raw_tmp);
    let nh = bytes / 4;
    u_tmp.resize(nh, 0);
    for i in 0..nh {
        let u0 = (raw_tmp[i * 4] as u32) | ((raw_tmp[i * 4 + 1] as u32) << 8);
        let u1 = (raw_tmp[i * 4 + 2] as u32) | ((raw_tmp[i * 4 + 3] as u32) << 8);
        u_tmp[i] = qdf2_f32_to_f16(qdf2_bf16_to_f32(u0)) | (qdf2_f32_to_f16(qdf2_bf16_to_f32(u1)) << 16);
    }
    vk_upload_u32_at(dst_buf, dst_u32_off * 4, u_tmp);
    return true;
}

fn qmtp_upload_q8_0(
    fd: i64, sec_off: i64, idx: const u8[:], name: const u8[:],
    N: i64, K: i64, b_q8: i64, b_sc: i64,
    raw_tmp: u8[>..]&, s_q8: u32[>..]&, s_sc: u32[>..]&
) -> bool {
    var off: i64 = 0; var bytes: i64 = 0;
    if !qmtp_find_dense(idx, name, off, bytes) { return false; }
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
    vk_upload_u32(b_q8, s_q8);
    vk_upload_u32(b_sc, s_sc);
    return true;
}

// Convert per-row FP8 E4M3FN matrix in `hc_fp8` into symmetric per-row INT8 + F32 scales for `tensor_pipe_gemm_i8_dp4a_b1`.
fn qmtp_upload_hc_fp8(
    fd: i64, hcf8_off: i64, meta: const u8[:], hcf8_mpos: i64, name: const u8[:],
    rows: i64, cols: i64, dst_w: i64, dst_w_u32: i64, dst_s: i64, dst_s_f32: i64,
    e4m3_lut: const f32[:], raw_tmp: u8[>..]&, u_tmp: u32[>..]&, f_tmp: f32[>..]&
) -> bool {
    var pat: u8[>..] = [];
    format(pat, "\"", name, "\"");
    let pos = qdf2_find_substr(meta, hcf8_mpos, pat);
    if pos < 0 { return false; }
    let c_pos = qdf2_find_substr(meta, pos, "\"codes\":");
    let s_pos = qdf2_find_substr(meta, pos, "\"scales\":");
    if c_pos < 0 || s_pos < 0 { return false; }
    var np: i64 = 0;
    let c_off = qmtp_parse_i64_at(meta, c_pos + 8, meta.len, np);
    let s_off = qmtp_parse_i64_at(meta, s_pos + 9, meta.len, np);
    raw_tmp.resize(rows * 2, 0);
    let _ = goose_file_pread(fd, hcf8_off + s_off, raw_tmp);
    f_tmp.resize(rows, 0.0);
    for r in 0..rows {
        let su = (raw_tmp[r * 2] as u32) | ((raw_tmp[r * 2 + 1] as u32) << 8);
        f_tmp[r] = qdf2_bf16_to_f32(su);
    }
    raw_tmp.resize(rows * cols, 0);
    let _ = goose_file_pread(fd, hcf8_off + c_off, raw_tmp);
    let cw = cols / 4;
    u_tmp.resize(rows * cw, 0);
    var rbuf: f32[>..] = []; rbuf.resize(cols, 0.0);
    for r in 0..rows {
        let rsc = f_tmp[r];
        let rb = r * cols;
        var am: f32 = 0.0;
        for c in 0..cols {
            let v = e4m3_lut[raw_tmp[rb + c] as i64] * rsc;
            rbuf[c] = v;
            let av = if v < 0.0 { -v } else { v };
            if av > am { am = av; }
        }
        let d = am / 127.0;
        let inv = if am > 1.0e-12 { 127.0 / am } else { 0.0 };
        f_tmp[r] = d;
        let wb = r * cw;
        for k in 0..cw {
            var q0 = floor(rbuf[k * 4 + 0] * inv + 0.5) as i32; if q0 > 127 { q0 = 127; } if q0 < -127 { q0 = -127; }
            var q1 = floor(rbuf[k * 4 + 1] * inv + 0.5) as i32; if q1 > 127 { q1 = 127; } if q1 < -127 { q1 = -127; }
            var q2 = floor(rbuf[k * 4 + 2] * inv + 0.5) as i32; if q2 > 127 { q2 = 127; } if q2 < -127 { q2 = -127; }
            var q3 = floor(rbuf[k * 4 + 3] * inv + 0.5) as i32; if q3 > 127 { q3 = 127; } if q3 < -127 { q3 = -127; }
            u_tmp[wb + k] = ((q0 & 255) as u32) | (((q1 & 255) as u32) << 8) | (((q2 & 255) as u32) << 16) | (((q3 & 255) as u32) << 24);
        }
    }
    vk_upload_u32_at(dst_w, dst_w_u32 * 4, u_tmp);
    vk_upload_f32_at(dst_s, dst_s_f32 * 4, f_tmp);
    return true;
}

// Reset dynamic context tokens at the start of a new prompt/request and append any OOV prompt tokens to `b_dvocab`.
fn qmtp_sync_ctx_vocab(mtp: QwenMtp&, toks: const u32[:], reset: bool) {
    if !mtp.ok { return; }
    if reset {
        for i in 0..mtp.ctx_toks.len {
            let tid = mtp.ctx_toks[i] as i64;
            if tid >= 0 && tid < mtp.in_dv_cur.len { mtp.in_dv_cur[tid] = mtp.in_dv_base[tid]; }
        }
        mtp.ctx_toks.resize(0, 0);
        mtp.n_dv_cur = mtp.n_dv_base;
    }
    let old_n = mtp.n_dv_cur;
    var added: u32[>..] = [];
    for i in 0..toks.len {
        let tid = toks[i] as i64;
        if tid >= 0 && tid < mtp.in_dv_cur.len && mtp.in_dv_cur[tid] == 0 && mtp.n_dv_cur < mtp.n_dv_cap {
            mtp.in_dv_cur[tid] = 1;
            mtp.ctx_toks.push(toks[i]);
            added.push(toks[i]);
            mtp.n_dv_cur = mtp.n_dv_cur + 1;
        }
    }
    if added.len > 0 {
        vk_upload_u32_at(mtp.b_dvocab, old_n * 4, added);
    }
    if reset || added.len > 0 {
        vk_upload_u32(mtp.b_dv_cfg, [mtp.n_dv_cur as u32]);
    }
}

// Load MTP drafter from `.basalt` and record Slots 101 (KV catch-up), 102 (Full draft), and 103..105 (R copy).
fn qmtp_init_from_basalt(
    fd: i64, bf: const BasaltFile&, V: i64, max_seq: i64,
    b_cossin: i64, b_lm_w: i64, b_lm_s: i64,
    b_res_hc: i64, b8_res_hc: i64, b64_res_hc: i64,
    e4m3_lut: const f32[:],
    mtp: QwenMtp&
) -> bool {
    mtp.ok = false;
    let si_d   = basalt_find_section(bf, "mtp/dense");
    let si_di  = basalt_find_section(bf, "mtp/dense.index");
    let si_e   = basalt_find_section(bf, "mtp/experts");
    let si_dv  = basalt_find_section(bf, "mtp/draft_vocab");
    let si_hc8 = basalt_find_section(bf, "hc_fp8");
    if si_d < 0 || si_di < 0 || si_e < 0 || si_hc8 < 0 { return false; }

    let hcf8_mpos = qdf2_find_substr(bf.meta_raw, 0, "\"hc_fp8\"");
    if hcf8_mpos < 0 { return false; }

    var idx_txt: u8[>..] = [];
    idx_txt.resize(bf.sections[si_di].bytes, 0);
    let _ = goose_file_pread(fd, bf.sections[si_di].offset, idx_txt);

    let dense_off = bf.sections[si_d].offset;
    let hcf8_off  = bf.sections[si_hc8].offset;
    let exp_off   = bf.sections[si_e].offset;

    // 1. Allocate weight buffers (~275 MB VRAM total)
    let b_pre_emb_n = vk_buf_create(2048 * 4);
    let b_pre_hid_n = vk_buf_create(8192 * 4);
    let b_hc_norms  = vk_buf_create(3 * 8192 * 4); // [0]=attn, [1]=mlp, [2]=mixer
    let b_qkn       = vk_buf_create(512 * 4);      // [0..255]=q_norm, [256..511]=k_norm
    let b_hc_inj    = vk_buf_create(2 * 4 * 4096 * 4);
    let b_hc_dn_w   = vk_buf_create(3 * 256 * 2048 * 4);
    let b_hc_dn_s   = vk_buf_create(3 * 256 * 4);
    let b_hc_up_w   = vk_buf_create(3 * 8192 * 64 * 4);
    let b_hc_up_s   = vk_buf_create(3 * 8192 * 4);
    let b_router    = vk_buf_create(256 * 1024 * 4);
    let b_sh_gate   = vk_buf_create(1024 * 4);

    let b_fce_q = vk_buf_create(2048 * 512 * 4); let b_fce_s = vk_buf_create(2048 * 32 * 4);
    let b_fch_q = vk_buf_create(2048 * 512 * 4); let b_fch_s = vk_buf_create(2048 * 32 * 4);
    let b_q_q   = vk_buf_create(8192 * 512 * 4); let b_q_s   = vk_buf_create(8192 * 32 * 4);
    let b_k_q   = vk_buf_create(512 * 512 * 4);  let b_k_s   = vk_buf_create(512 * 32 * 4);
    let b_v_q   = vk_buf_create(512 * 512 * 4);  let b_v_s   = vk_buf_create(512 * 32 * 4);
    let b_o_q   = vk_buf_create(2048 * 1024 * 4); let b_o_s  = vk_buf_create(2048 * 64 * 4);
    let b_shg_q = vk_buf_create(512 * 512 * 4);  let b_shg_s = vk_buf_create(512 * 32 * 4);
    let b_shu_q = vk_buf_create(512 * 512 * 4);  let b_shu_s = vk_buf_create(512 * 32 * 4);
    let b_shd_q = vk_buf_create(2048 * 128 * 4); let b_shd_s = vk_buf_create(2048 * 8 * 4);

    let blob_bytes: i64 = 884736;
    let b_experts = vk_buf_create(256 * blob_bytes);

    // 2. Stream weights from .basalt into VRAM
    var raw_tmp: u8[>..] = [];
    var f_tmp: f32[>..] = [];
    var u_tmp: u32[>..] = [];
    var s_q8: u32[>..] = [];
    var s_sc: u32[>..] = [];

    if !qmtp_upload_f32(fd, dense_off, idx_txt, "pre_fc_norm_embedding.weight", b_pre_emb_n, 0, raw_tmp, f_tmp) { return false; }
    if !qmtp_upload_f32(fd, dense_off, idx_txt, "pre_fc_norm_hidden.weight", b_pre_hid_n, 0, raw_tmp, f_tmp) { return false; }
    if !qmtp_upload_f32(fd, dense_off, idx_txt, "attn_hyper_connection.hc_norm.weight", b_hc_norms, 0, raw_tmp, f_tmp) { return false; }
    if !qmtp_upload_f32(fd, dense_off, idx_txt, "mlp_hyper_connection.hc_norm.weight", b_hc_norms, 8192, raw_tmp, f_tmp) { return false; }
    if !qmtp_upload_f32(fd, dense_off, idx_txt, "hyper_connection_mixer.hc_norm.weight", b_hc_norms, 16384, raw_tmp, f_tmp) { return false; }
    if !qmtp_upload_f32(fd, dense_off, idx_txt, "self_attn.q_norm.weight", b_qkn, 0, raw_tmp, f_tmp) { return false; }
    if !qmtp_upload_f32(fd, dense_off, idx_txt, "self_attn.k_norm.weight", b_qkn, 256, raw_tmp, f_tmp) { return false; }

    if !qmtp_upload_bf16_as_f16(fd, dense_off, idx_txt, "attn_hyper_connection.block_inject_weight.weight", b_hc_inj, 0, raw_tmp, u_tmp) { return false; }
    if !qmtp_upload_bf16_as_f16(fd, dense_off, idx_txt, "mlp_hyper_connection.block_inject_weight.weight", b_hc_inj, 4 * 4096, raw_tmp, u_tmp) { return false; }
    if !qmtp_upload_bf16_as_f16(fd, dense_off, idx_txt, "mlp.gate.weight", b_router, 0, raw_tmp, u_tmp) { return false; }
    if !qmtp_upload_bf16_as_f16(fd, dense_off, idx_txt, "mlp.shared_expert_gate.weight", b_sh_gate, 0, raw_tmp, u_tmp) { return false; }

    if !qmtp_upload_q8_0(fd, dense_off, idx_txt, "fc_embedding.weight", 2048, 2048, b_fce_q, b_fce_s, raw_tmp, s_q8, s_sc) { return false; }
    if !qmtp_upload_q8_0(fd, dense_off, idx_txt, "fc_hidden.weight", 2048, 2048, b_fch_q, b_fch_s, raw_tmp, s_q8, s_sc) { return false; }
    if !qmtp_upload_q8_0(fd, dense_off, idx_txt, "self_attn.q_proj.weight", 8192, 2048, b_q_q, b_q_s, raw_tmp, s_q8, s_sc) { return false; }
    if !qmtp_upload_q8_0(fd, dense_off, idx_txt, "self_attn.k_proj.weight", 512, 2048, b_k_q, b_k_s, raw_tmp, s_q8, s_sc) { return false; }
    if !qmtp_upload_q8_0(fd, dense_off, idx_txt, "self_attn.v_proj.weight", 512, 2048, b_v_q, b_v_s, raw_tmp, s_q8, s_sc) { return false; }
    if !qmtp_upload_q8_0(fd, dense_off, idx_txt, "self_attn.o_proj.weight", 2048, 4096, b_o_q, b_o_s, raw_tmp, s_q8, s_sc) { return false; }
    if !qmtp_upload_q8_0(fd, dense_off, idx_txt, "mlp.shared_expert.gate_proj.weight", 512, 2048, b_shg_q, b_shg_s, raw_tmp, s_q8, s_sc) { return false; }
    if !qmtp_upload_q8_0(fd, dense_off, idx_txt, "mlp.shared_expert.up_proj.weight", 512, 2048, b_shu_q, b_shu_s, raw_tmp, s_q8, s_sc) { return false; }
    if !qmtp_upload_q8_0(fd, dense_off, idx_txt, "mlp.shared_expert.down_proj.weight", 2048, 512, b_shd_q, b_shd_s, raw_tmp, s_q8, s_sc) { return false; }

    if !qmtp_upload_hc_fp8(fd, hcf8_off, bf.meta_raw, hcf8_mpos, "mtp.attn_hyper_connection.input_mix_weight_down.weight", 256, 8192, b_hc_dn_w, 0, b_hc_dn_s, 0, e4m3_lut, raw_tmp, u_tmp, f_tmp) { return false; }
    if !qmtp_upload_hc_fp8(fd, hcf8_off, bf.meta_raw, hcf8_mpos, "mtp.attn_hyper_connection.input_mix_weight_up.weight", 8192, 256, b_hc_up_w, 0, b_hc_up_s, 0, e4m3_lut, raw_tmp, u_tmp, f_tmp) { return false; }
    if !qmtp_upload_hc_fp8(fd, hcf8_off, bf.meta_raw, hcf8_mpos, "mtp.mlp_hyper_connection.input_mix_weight_down.weight", 256, 8192, b_hc_dn_w, 256 * 2048, b_hc_dn_s, 256, e4m3_lut, raw_tmp, u_tmp, f_tmp) { return false; }
    if !qmtp_upload_hc_fp8(fd, hcf8_off, bf.meta_raw, hcf8_mpos, "mtp.mlp_hyper_connection.input_mix_weight_up.weight", 8192, 256, b_hc_up_w, 8192 * 64, b_hc_up_s, 8192, e4m3_lut, raw_tmp, u_tmp, f_tmp) { return false; }
    if !qmtp_upload_hc_fp8(fd, hcf8_off, bf.meta_raw, hcf8_mpos, "mtp.hyper_connection_mixer.input_mix_weight_down.weight", 256, 8192, b_hc_dn_w, 2 * 256 * 2048, b_hc_dn_s, 2 * 256, e4m3_lut, raw_tmp, u_tmp, f_tmp) { return false; }
    if !qmtp_upload_hc_fp8(fd, hcf8_off, bf.meta_raw, hcf8_mpos, "mtp.hyper_connection_mixer.input_mix_weight_up.weight", 8192, 256, b_hc_up_w, 2 * 8192 * 64, b_hc_up_s, 2 * 8192, e4m3_lut, raw_tmp, u_tmp, f_tmp) { return false; }

    // Stream 256 Q2_0 experts in 16-expert chunks (216 MB total)
    let chunk_e: i64 = 16;
    raw_tmp.resize(chunk_e * blob_bytes, 0);
    u_tmp.resize(chunk_e * (blob_bytes / 4), 0);
    var e0: i64 = 0;
    while e0 < 256 {
        let _ = goose_file_pread(fd, exp_off + e0 * blob_bytes, raw_tmp);
        let nw = chunk_e * (blob_bytes / 4);
        for i in 0..nw { u_tmp[i] = rd_u32(raw_tmp, i * 4) as u32; }
        vk_upload_u32_at(b_experts, e0 * blob_bytes, u_tmp);
        e0 = e0 + chunk_e;
    }

    // Load tier-0 base draft vocabulary (40,282 tokens + 512 dynamic context slots)
    mtp.in_dv_base.resize(V, 0);
    mtp.in_dv_cur.resize(V, 0);
    mtp.ctx_toks.resize(0, 0);
    var dv_list: u32[>..] = [];
    if si_dv >= 0 && bf.sections[si_dv].bytes >= 4 {
        let dv_sz = bf.sections[si_dv].bytes;
        raw_tmp.resize(dv_sz, 0);
        let _ = goose_file_pread(fd, bf.sections[si_dv].offset, raw_tmp);
        let n_all = dv_sz / 4;
        var prev: i64 = -1;
        for i in 0..n_all {
            let tid = rd_u32(raw_tmp, i * 4);
            if i > 0 && tid < prev { break; } // stop at end of sorted tier-0 base vocabulary
            prev = tid;
            if tid >= 0 && tid < V {
                dv_list.push(tid as u32);
                mtp.in_dv_base[tid] = 1;
                mtp.in_dv_cur[tid] = 1;
            }
        }
    } else {
        for i in 0..V { dv_list.push(i as u32); mtp.in_dv_base[i] = 1; mtp.in_dv_cur[i] = 1; }
    }
    let n_dv_base = dv_list.len;
    let n_dv_cap = n_dv_base + 512;
    let b_dvocab = vk_buf_create(n_dv_cap * 4);
    vk_upload_u32_at(b_dvocab, 0, dv_list);
    let b_dv_cfg = vk_buf_create_host(4);
    vk_upload_u32(b_dv_cfg, [n_dv_base as u32]);

    // 3. Allocate 1-layer FP16 KV cache (4 MB) + scratch buffers (~4 MB)
    let b_k_cache = vk_buf_create(max_seq * 256 * 4);
    let b_v_cache = vk_buf_create(max_seq * 256 * 4);

    let b_r_in     = vk_buf_create(8192 * 4);
    let b_r_cur    = vk_buf_create(8192 * 4);
    let b_emb_in   = vk_buf_create_host(2048 * 4);
    let b_pos      = vk_buf_create_host(8);
    let b_copy_row = vk_buf_create_host(4);
    let b_eq8      = vk_buf_create(512 * 4);  let b_edb = vk_buf_create(256 * 4);
    let b_hq8      = vk_buf_create(2048 * 4); let b_hdb = vk_buf_create(1024 * 4);
    let b_e2       = vk_buf_create(2048 * 4);
    let b_h2       = vk_buf_create(8192 * 4);
    let b_hc_n     = vk_buf_create(8192 * 4);
    let b_hc_nq8   = vk_buf_create(2048 * 4); let b_hc_ndb = vk_buf_create(1024 * 4);
    let b_hc_d     = vk_buf_create(256 * 4);
    let b_hc_dq8   = vk_buf_create(64 * 4);   let b_hc_ddb = vk_buf_create(32 * 4);
    let b_hc_u     = vk_buf_create(8192 * 4);
    let b_inj4     = vk_buf_create(4 * 4);
    let b_cur      = vk_buf_create(2048 * 4);
    let b_cur_q8   = vk_buf_create(512 * 4);  let b_cur_db = vk_buf_create(256 * 4);
    let b_q_out    = vk_buf_create(8192 * 4);
    let b_k_out    = vk_buf_create(512 * 4);
    let b_v_out    = vk_buf_create(512 * 4);
    let b_mid_q8   = vk_buf_create(1024 * 4); let b_mid_db = vk_buf_create(512 * 4);
    let b_blk_out  = vk_buf_create(2048 * 4);
    let b_rt_log   = vk_buf_create(256 * 4);
    let b_top_ids  = vk_buf_create(8 * 4);    let b_top_w = vk_buf_create(8 * 4);
    let b_sh_g     = vk_buf_create(512 * 4);  let b_sh_u = vk_buf_create(512 * 4);
    let b_sh_gt    = vk_buf_create(4);
    let b_sh_q8    = vk_buf_create(128 * 4);  let b_sh_db = vk_buf_create(64 * 4);
    let b_sh_out   = vk_buf_create(2048 * 4);
    let b_moe_mid  = vk_buf_create(8 * 512 * 4);
    let b_moe_mq8  = vk_buf_create(8 * 128 * 4);
    let b_moe_md   = vk_buf_create(8 * 32 * 4);
    let b_logits   = vk_buf_create(n_dv_cap * 4);
    let b_pval     = vk_buf_create(64 * 4);
    let b_pidx     = vk_buf_create(64 * 4);
    let b_psum     = vk_buf_create(64 * 4);
    let b_out_tok  = vk_buf_create_host(4);
    let b_out_prob = vk_buf_create_host(4);

    // 4. Create pipelines
    let p_n_emb = qmtp_pipe(SHADER_QMTP_RMS_NORM_Q8, SHADER_QMTP_RMS_NORM_Q8_PTX, 3, 2);
    vk_pipe_bind(p_n_emb, [b_emb_in, b_pre_emb_n, qmtp_u32_1(2048)], [b_eq8, b_edb]);
    let p_n_hid = qmtp_pipe(SHADER_QMTP_RMS_NORM_Q8, SHADER_QMTP_RMS_NORM_Q8_PTX, 3, 2);
    vk_pipe_bind(p_n_hid, [b_r_in, b_pre_hid_n, qmtp_u32_1(8192)], [b_hq8, b_hdb]);
    let p_fce = qmtp_pipe(SHADER_PUPS_GEMV_Q8_0, SHADER_PUPS_GEMV_Q8_0_PTX, 5, 1);
    vk_pipe_bind(p_fce, [b_eq8, b_edb, b_fce_q, b_fce_s, qmtp_u32_4(2048, 64, 0, 0)], [b_e2]);
    let p_fch = qmtp_pipe(SHADER_QMTP_FC_HIDDEN_Q8_0, SHADER_QMTP_FC_HIDDEN_Q8_0_PTX, 4, 1);
    vk_pipe_bind(p_fch, [b_hq8, b_hdb, b_fch_q, b_fch_s], [b_h2]);
    let p_add_n = qmtp_pipe(SHADER_QMTP_ADD_BCAST_HC_NORM, SHADER_QMTP_ADD_BCAST_HC_NORM_PTX, 3, 4);
    vk_pipe_bind(p_add_n, [b_h2, b_e2, b_hc_norms], [b_r_cur, b_hc_n, b_hc_nq8, b_hc_ndb]);

    let p_ad = tensor_pipe_gemm_i8_dp4a_b1();
    vk_pipe_bind(p_ad, [b_hc_nq8, b_hc_ndb, b_hc_dn_w, b_hc_dn_s, qmtp_u32_4(256, 512, 0, 0)], [b_hc_d]);
    let p_ai = qmtp_pipe(SHADER_PUPS_GEMV_F16, SHADER_PUPS_GEMV_F16_PTX, 3, 1);
    vk_pipe_bind(p_ai, [b_hc_n, b_hc_inj, qmtp_u32_4(4, 8192, 0, 4)], [b_inj4]);
    let p_qd = tensor_pipe_quant_f32_q8();
    vk_pipe_bind(p_qd, [b_hc_d, qmtp_u32_2(256, 1)], [b_hc_dq8, b_hc_ddb]);
    let p_au = tensor_pipe_gemm_i8_dp4a_b1();
    vk_pipe_bind(p_au, [b_hc_dq8, b_hc_ddb, b_hc_up_w, b_hc_up_s, qmtp_u32_4(8192, 16, 0, 0)], [b_hc_u]);
    let p_hcmix = qmtp_pipe(SHADER_PUPS_HC_MIX_Q8, SHADER_PUPS_HC_MIX_Q8_PTX, 2, 3);
    vk_pipe_bind(p_hcmix, [b_hc_n, b_hc_u], [b_cur, b_cur_q8, b_cur_db]);

    let p_q = qmtp_pipe(SHADER_PUPS_GEMV_Q8_0, SHADER_PUPS_GEMV_Q8_0_PTX, 5, 1);
    vk_pipe_bind(p_q, [b_cur_q8, b_cur_db, b_q_q, b_q_s, qmtp_u32_4(8192, 64, 0, 0)], [b_q_out]);
    let p_k = qmtp_pipe(SHADER_PUPS_GEMV_Q8_0, SHADER_PUPS_GEMV_Q8_0_PTX, 5, 1);
    vk_pipe_bind(p_k, [b_cur_q8, b_cur_db, b_k_q, b_k_s, qmtp_u32_4(512, 64, 0, 0)], [b_k_out]);
    let p_v = qmtp_pipe(SHADER_PUPS_GEMV_Q8_0, SHADER_PUPS_GEMV_Q8_0_PTX, 5, 1);
    vk_pipe_bind(p_v, [b_cur_q8, b_cur_db, b_v_q, b_v_s, qmtp_u32_4(512, 64, 0, 0)], [b_v_out]);
    let c_al0 = qmtp_u32_2(0, max_seq as u32);
    let p_kvw = qmtp_pipe(SHADER_BASALT_QSA_KV_WRITE_F16, SHADER_BASALT_QSA_KV_WRITE_F16_PTX, 6, 2);
    vk_pipe_bind(p_kvw, [b_k_out, b_v_out, b_qkn, b_cossin, b_pos, c_al0], [b_k_cache, b_v_cache]);
    let p_qa = qmtp_pipe(SHADER_BASALT_QSA_ATTN_F16_Q8, SHADER_BASALT_QSA_ATTN_F16_Q8_PTX, 7, 2);
    vk_pipe_bind(p_qa, [b_q_out, b_qkn, b_cossin, b_k_cache, b_v_cache, b_pos, c_al0], [b_mid_q8, b_mid_db]);
    let p_o = qmtp_pipe(SHADER_PUPS_GEMV_Q8_0, SHADER_PUPS_GEMV_Q8_0_PTX, 5, 1);
    vk_pipe_bind(p_o, [b_mid_q8, b_mid_db, b_o_q, b_o_s, qmtp_u32_4(2048, 128, 0, 0)], [b_blk_out]);

    let p_cnf = qmtp_pipe(SHADER_BASALT_HC_COMBINE_NORM, SHADER_BASALT_HC_COMBINE_NORM_PTX, 4, 4);
    vk_pipe_bind(p_cnf, [b_blk_out, b_inj4, b_hc_norms, qmtp_u32_2(8192, 1)], [b_r_cur, b_hc_n, b_hc_nq8, b_hc_ndb]);
    let p_fd = tensor_pipe_gemm_i8_dp4a_b1();
    vk_pipe_bind(p_fd, [b_hc_nq8, b_hc_ndb, b_hc_dn_w, b_hc_dn_s, qmtp_u32_4(256, 512, 256 * 512, 256)], [b_hc_d]);
    let p_fi = qmtp_pipe(SHADER_PUPS_GEMV_F16, SHADER_PUPS_GEMV_F16_PTX, 3, 1);
    vk_pipe_bind(p_fi, [b_hc_n, b_hc_inj, qmtp_u32_4(4, 8192, 4 * 4096, 4)], [b_inj4]);
    let p_fu = tensor_pipe_gemm_i8_dp4a_b1();
    vk_pipe_bind(p_fu, [b_hc_dq8, b_hc_ddb, b_hc_up_w, b_hc_up_s, qmtp_u32_4(8192, 16, 8192 * 16, 8192)], [b_hc_u]);

    let p_rt = qmtp_pipe(SHADER_PUPS_GEMV_F16, SHADER_PUPS_GEMV_F16_PTX, 3, 1);
    vk_pipe_bind(p_rt, [b_cur, b_router, qmtp_u32_4(256, 2048, 0, 0)], [b_rt_log]);
    let p_sg = qmtp_pipe(SHADER_PUPS_GEMV_F16, SHADER_PUPS_GEMV_F16_PTX, 3, 1);
    vk_pipe_bind(p_sg, [b_cur, b_sh_gate, qmtp_u32_4(1, 2048, 0, 0)], [b_sh_gt]);
    let p_shg = qmtp_pipe(SHADER_PUPS_GEMV_Q8_0, SHADER_PUPS_GEMV_Q8_0_PTX, 5, 1);
    vk_pipe_bind(p_shg, [b_cur_q8, b_cur_db, b_shg_q, b_shg_s, qmtp_u32_4(512, 64, 0, 0)], [b_sh_g]);
    let p_shu = qmtp_pipe(SHADER_PUPS_GEMV_Q8_0, SHADER_PUPS_GEMV_Q8_0_PTX, 5, 1);
    vk_pipe_bind(p_shu, [b_cur_q8, b_cur_db, b_shu_q, b_shu_s, qmtp_u32_4(512, 64, 0, 0)], [b_sh_u]);
    let p_rt_top = qmtp_pipe(SHADER_BASALT_ROUTER_TOP8, SHADER_BASALT_ROUTER_TOP8_PTX, 1, 2);
    vk_pipe_bind(p_rt_top, [b_rt_log], [b_top_ids, b_top_w]);
    let p_sh_sw = qmtp_pipe(SHADER_PUPS_SILU_Q8, SHADER_PUPS_SILU_Q8_PTX, 3, 2);
    vk_pipe_bind(p_sh_sw, [b_sh_g, b_sh_u, qmtp_u32_1(1)], [b_sh_q8, b_sh_db]);
    let p_shd = qmtp_pipe(SHADER_PUPS_GEMV_Q8_0, SHADER_PUPS_GEMV_Q8_0_PTX, 5, 1);
    vk_pipe_bind(p_shd, [b_sh_q8, b_sh_db, b_shd_q, b_shd_s, qmtp_u32_4(2048, 16, 0, 0)], [b_sh_out]);
    let p_mgu = qmtp_pipe(SHADER_QMTP_MOE_Q2_GU_SILU, SHADER_QMTP_MOE_Q2_GU_SILU_PTX, 4, 1);
    vk_pipe_bind(p_mgu, [b_cur_q8, b_cur_db, b_top_ids, b_experts], [b_moe_mid]);
    let p_qmid = qmtp_pipe(SHADER_BASALT_QUANT_Q8_MID, SHADER_BASALT_QUANT_Q8_MID_PTX, 1, 2);
    vk_pipe_bind(p_qmid, [b_moe_mid], [b_moe_mq8, b_moe_md]);
    let p_mdn = qmtp_pipe(SHADER_QMTP_MOE_Q2_DOWN_COMBINE, SHADER_QMTP_MOE_Q2_DOWN_COMBINE_PTX, 7, 1);
    vk_pipe_bind(p_mdn, [b_moe_mq8, b_moe_md, b_top_ids, b_top_w, b_experts, b_sh_out, b_sh_gt], [b_blk_out]);

    let p_cnm = qmtp_pipe(SHADER_BASALT_HC_COMBINE_NORM, SHADER_BASALT_HC_COMBINE_NORM_PTX, 4, 4);
    vk_pipe_bind(p_cnm, [b_blk_out, b_inj4, b_hc_norms, qmtp_u32_2(16384, 1)], [b_r_cur, b_hc_n, b_hc_nq8, b_hc_ndb]);
    let p_self_cp = qmtp_pipe(SHADER_QMTP_COPY_R_ROW, SHADER_QMTP_COPY_R_ROW_PTX, 2, 1);
    vk_pipe_bind(p_self_cp, [b_r_cur, qmtp_u32_1(0)], [b_r_in]);
    let p_od = tensor_pipe_gemm_i8_dp4a_b1();
    vk_pipe_bind(p_od, [b_hc_nq8, b_hc_ndb, b_hc_dn_w, b_hc_dn_s, qmtp_u32_4(256, 512, 2 * 256 * 512, 2 * 256)], [b_hc_d]);
    let p_ou = tensor_pipe_gemm_i8_dp4a_b1();
    vk_pipe_bind(p_ou, [b_hc_dq8, b_hc_ddb, b_hc_up_w, b_hc_up_s, qmtp_u32_4(8192, 16, 2 * 8192 * 16, 2 * 8192)], [b_hc_u]);
    let p_lm = qmtp_pipe(SHADER_QMTP_HEAD_I8_DVOCAB, SHADER_QMTP_HEAD_I8_DVOCAB_PTX, 6, 1);
    vk_pipe_bind(p_lm, [b_cur_q8, b_cur_db, b_lm_w, b_lm_s, b_dvocab, b_dv_cfg], [b_logits]);
    let p_a1 = qmtp_pipe(SHADER_QMTP_ARGMAX_PROB_P1, SHADER_QMTP_ARGMAX_PROB_P1_PTX, 2, 3);
    vk_pipe_bind(p_a1, [b_logits, b_dv_cfg], [b_pval, b_pidx, b_psum]);
    let p_a2 = qmtp_pipe(SHADER_QMTP_ARGMAX_PROB_P2, SHADER_QMTP_ARGMAX_PROB_P2_PTX, 4, 2);
    vk_pipe_bind(p_a2, [b_pval, b_pidx, b_psum, b_dvocab], [b_out_tok, b_out_prob]);

    // 5. Record Slot 101: KV-only catch-up
    vk_cmd_select(101);
    vk_cmd_begin_reusable();
    vk_cmd_dispatch(p_n_emb, 1, 1, 1);
    vk_cmd_dispatch(p_n_hid, 1, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_fce, 512, 1, 1);
    vk_cmd_dispatch(p_fch, 512, 4, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_add_n, 4, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_ad, 64, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_qd, 1, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_au, 2048, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_hcmix, 8, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_k, 128, 1, 1);
    vk_cmd_dispatch(p_v, 128, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_kvw, 2, 1, 1);
    vk_cmd_end();

    // 6. Record Slot 102: Full 1-step MTP draft (updates b_r_in in-place with R_out!)
    vk_cmd_select(102);
    vk_cmd_begin_reusable();
    vk_cmd_dispatch(p_n_emb, 1, 1, 1);
    vk_cmd_dispatch(p_n_hid, 1, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_fce, 512, 1, 1);
    vk_cmd_dispatch(p_fch, 512, 4, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_add_n, 4, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_ad, 64, 1, 1);
    vk_cmd_dispatch(p_ai, 1, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_qd, 1, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_au, 2048, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_hcmix, 8, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_q, 2048, 1, 1);
    vk_cmd_dispatch(p_k, 128, 1, 1);
    vk_cmd_dispatch(p_v, 128, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_kvw, 2, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_qa, 16, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_o, 512, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_cnf, 4, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_fd, 64, 1, 1);
    vk_cmd_dispatch(p_fi, 1, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_qd, 1, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_fu, 2048, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_hcmix, 8, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_rt, 64, 1, 1);
    vk_cmd_dispatch(p_sg, 1, 1, 1);
    vk_cmd_dispatch(p_shg, 128, 1, 1);
    vk_cmd_dispatch(p_shu, 128, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_rt_top, 1, 1, 1);
    vk_cmd_dispatch(p_sh_sw, 2, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_mgu, 128, 8, 1);
    vk_cmd_dispatch(p_shd, 512, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_qmid, 2, 8, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_mdn, 512, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_cnm, 4, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_self_cp, 32, 1, 1);
    vk_cmd_dispatch(p_od, 64, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_qd, 1, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_ou, 2048, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_hcmix, 8, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_lm, ((n_dv_cap + 7) / 8) as u32, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_a1, 64, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_a2, 1, 1, 1);
    vk_cmd_end();

    // 7. Record Slots 103..105: Zero-download GPU copy from target residual buffers into b_r_in!
    let p_cp1 = qmtp_pipe(SHADER_QMTP_COPY_R_ROW, SHADER_QMTP_COPY_R_ROW_PTX, 2, 1);
    vk_pipe_bind(p_cp1, [b_res_hc, qmtp_u32_1(0)], [b_r_in]);
    vk_cmd_select(103);
    vk_cmd_begin_reusable();
    vk_cmd_dispatch(p_cp1, 32, 1, 1);
    vk_cmd_end();

    mtp.has_b8_copy = false;
    if b8_res_hc >= 0 {
        let p_cp8 = qmtp_pipe(SHADER_QMTP_COPY_R_ROW, SHADER_QMTP_COPY_R_ROW_PTX, 2, 1);
        vk_pipe_bind(p_cp8, [b8_res_hc, b_copy_row], [b_r_in]);
        vk_cmd_select(104);
        vk_cmd_begin_reusable();
        vk_cmd_dispatch(p_cp8, 32, 1, 1);
        vk_cmd_end();
        mtp.has_b8_copy = true;
    }

    mtp.has_b64_copy = false;
    if b64_res_hc >= 0 {
        let p_cp64 = qmtp_pipe(SHADER_QMTP_COPY_R_ROW, SHADER_QMTP_COPY_R_ROW_PTX, 2, 1);
        vk_pipe_bind(p_cp64, [b64_res_hc, b_copy_row], [b_r_in]);
        vk_cmd_select(105);
        vk_cmd_begin_reusable();
        vk_cmd_dispatch(p_cp64, 32, 1, 1);
        vk_cmd_end();
        mtp.has_b64_copy = true;
    }

    mtp.ok = true;
    mtp.max_seq = max_seq;
    mtp.n_dv_base = n_dv_base;
    mtp.n_dv_cap = n_dv_cap;
    mtp.n_dv_cur = n_dv_base;
    mtp.b_r_in = b_r_in;
    mtp.b_emb_in = b_emb_in;
    mtp.b_pos = b_pos;
    mtp.b_copy_row = b_copy_row;
    mtp.b_dv_cfg = b_dv_cfg;
    mtp.b_dvocab = b_dvocab;
    mtp.b_out_tok = b_out_tok;
    mtp.b_out_prob = b_out_prob;

    var msg: u8[>..] = [];
    format(msg, "llama.goose [MTP Qwen4]: loaded 1L Q8_0+Q2_0 drafter (275 MB VRAM, draft_vocab=", n_dv_base, "+512 ctx) from .basalt!");
    print(msg);
    return true;
}
