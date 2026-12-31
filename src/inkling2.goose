// llama.goose: Pure-Goose Vulkan 1.4 Backend for Inkling 2 Mini (.basalt v2 NVFP4).
//
// Architecture:
//   - 24 physical layers, 48 visits per token (prelude 0..5, 3x looped core 6..17, coda 18..23)
//   - Block AttnRes residual mixing (kMaxMix = 5) + 4 low-rank (r=64) loop controllers per core layer
//   - 20 SWA layers (window 1024) + 4 Full layers (5, 11, 17, 23) with dynamic 4-tap ShortConv
//   - 24 Q heads, 8 KV heads (GQA 3:1), d_h = 128, 16-dim relative bias (extent 1024), virtual sink, output gate
//   - 128 NVFP4 experts/layer, Top-8 sigmoid router with bias + softcapped SwiGLU (gate 4.0, up 25.0)
//   - 6-bank tiered expert pool (4 VRAM + 2 host-mapped) + single pre-recorded Vulkan command buffer (Slot 0)

import std;
import os;
import math;
import file_io;
import gguf;
import basalt_fmt;
import basalt;
import server;
import honk from "da-z/honk@v0.4.1";
import vk_compute from "da-z/goose-gpu@v0.1.0";
import inkling2_shaders from "../gpu/inkling2";

fn ink2_u32_6(a: u32, b: u32, c: u32, d: u32, e: u32, f: u32) -> i64 {
    let vals: u32[6] = [a, b, c, d, e, f];
    let id = vk_buf_create(24);
    vk_upload_u32(id, vals);
    return id;
}

fn ink2_u32_11(
    a0: u32, a1: u32, a2: u32, a3: u32, a4: u32, a5: u32,
    a6: u32, a7: u32, a8: u32, a9: u32, a10: u32
) -> i64 {
    let vals: u32[11] = [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10];
    let id = vk_buf_create(44);
    vk_upload_u32(id, vals);
    return id;
}

fn ink2_bf16_to_f32(b0: u8, b1: u8) -> f32 {
    let bits: u32 = ((b0 as u32) << 16) | ((b1 as u32) << 24);
    return f32_from_u32_bits(bits as i64);
}

fn ink2_match_bytes(hay: const u8[:], pos: i64, pat: const u8[:]) -> bool {
    if pos + pat.len > hay.len { return false; }
    for i in 0..pat.len {
        if hay[pos + i] != pat[i] { return false; }
    }
    return true;
}

fn ink2_find_sub(hay: const u8[:], start: i64, pat: const u8[:]) -> i64 {
    if pat.len <= 0 || start + pat.len > hay.len { return -1; }
    let lim = hay.len - pat.len;
    let first = pat[0];
    var i = start;
    while i <= lim {
        if hay[i] == first && ink2_match_bytes(hay, i, pat) { return i; }
        i = i + 1;
    }
    return -1;
}

fn ink2_parse_i64_after(raw: const u8[:], pos: i64, end_lim: i64, key: const u8[:]) -> i64 {
    var i = pos;
    let lim = if end_lim < raw.len { end_lim } else { raw.len };
    while i + key.len < lim {
        if raw[i] == key[0] && ink2_match_bytes(raw, i, key) {
            var k = i + key.len;
            while k < lim && (raw[k] == 32 || raw[k] == 58 || raw[k] == 9) { k = k + 1; }
            var v: i64 = 0;
            while k < lim && raw[k] >= 48 && raw[k] <= 57 {
                v = v * 10 + ((raw[k] - 48) as i64);
                k = k + 1;
            }
            return v;
        }
        i = i + 1;
    }
    return -1;
}

// Find tensor descriptor in `meta_raw` after `"tensors":`
fn ink2_find_tensor(
    meta_raw: const u8[:], tensors_pos: i64, name: const u8[:],
    out_off: i64&, out_bytes: i64&, out_tid: i64&
) -> bool {
    var pat: u8[>..] = [];
    pat.push(34);
    for i in 0..name.len { pat.push(name[i]); }
    pat.push(34);
    pat.push(58);
    var p = ink2_find_sub(meta_raw, tensors_pos, pat);
    if p < 0 {
        pat.resize(0, 0);
        pat.push(34);
        for i in 0..name.len { pat.push(name[i]); }
        pat.push(34);
        pat.push(32);
        pat.push(58);
        p = ink2_find_sub(meta_raw, tensors_pos, pat);
        if p < 0 { return false; }
    }
    var obj0 = p + pat.len;
    while obj0 < meta_raw.len && meta_raw[obj0] != 123 { obj0 = obj0 + 1; }
    var obj1 = obj0 + 1;
    while obj1 < meta_raw.len && meta_raw[obj1] != 125 { obj1 = obj1 + 1; }
    out_off = ink2_parse_i64_after(meta_raw, obj0, obj1, "\"offset\"");
    out_bytes = ink2_parse_i64_after(meta_raw, obj0, obj1, "\"bytes\"");
    out_tid = ink2_parse_i64_after(meta_raw, obj0, obj1, "\"type_id\"");
    return out_off >= 0 && out_bytes > 0;
}

fn ink2_tname(out: u8[>..]&, layer: i64, suffix: const u8[:]) {
    out.resize(0, 0);
    format(out, "blk.", layer, ".", suffix);
}

fn ink2_read_f32_into(fd: i64, gguf_base: i64, off: i64, dst: f32[:], dst_off: i64, count: i64) {
    var raw: u8[>..] = [];
    raw.resize(count * 4, 0);
    let _ = goose_file_pread(fd, gguf_base + off, raw);
    for i in 0..count {
        let b = i * 4;
        let bits: u32 = (raw[b] as u32) | ((raw[b + 1] as u32) << 8)
                      | ((raw[b + 2] as u32) << 16) | ((raw[b + 3] as u32) << 24);
        dst[dst_off + i] = f32_from_u32_bits(bits as i64);
    }
}

// Append raw GGML Q8_0 matrix [n_rows, K] (34 B per 32 weights) into aligned u32 data + packed 2xF16 scales.
fn ink2_append_q8(
    fd: i64, gguf_base: i64, off: i64, n_rows: i64, K: i64,
    w_q8: u32[>..]&, w_sc: u32[>..]&
) {
    let ng = K / 32;
    let row_bytes = ng * 34;
    let k4 = K / 4;
    let ng2 = ng / 2;
    var raw: u8[>..] = [];
    raw.resize(n_rows * row_bytes, 0);
    let _ = goose_file_pread(fd, gguf_base + off, raw);

    let q_base = w_q8.len;
    let s_base = w_sc.len;
    w_q8.resize(q_base + n_rows * k4, 0);
    w_sc.resize(s_base + n_rows * ng2, 0);

    for r in 0..n_rows {
        let rb = r * row_bytes;
        let qb = q_base + r * k4;
        let sb = s_base + r * ng2;
        for g in 0..ng {
            let gb = rb + g * 34;
            let d16: u32 = (raw[gb] as u32) | ((raw[gb + 1] as u32) << 8);
            if (g & 1) == 0 {
                w_sc[sb + (g >> 1)] = d16;
            } else {
                w_sc[sb + (g >> 1)] = w_sc[sb + (g >> 1)] | (d16 << 16);
            }
            for w in 0..8 {
                let wb = gb + 2 + w * 4;
                let pk: u32 = (raw[wb] as u32) | ((raw[wb + 1] as u32) << 8)
                            | ((raw[wb + 2] as u32) << 16) | ((raw[wb + 3] as u32) << 24);
                w_q8[qb + g * 8 + w] = pk;
            }
        }
    }
}

// Append BF16 matrix [n_elems] packed as 2xF16 u32 into w_f16.
fn ink2_append_bf16_as_f16(
    fd: i64, gguf_base: i64, off: i64, n_elems: i64,
    w_f16: u32[>..]&
) -> u32 {
    let base = w_f16.len as u32;
    let n_u32 = n_elems / 2;
    var raw: u8[>..] = [];
    raw.resize(n_elems * 2, 0);
    let _ = goose_file_pread(fd, gguf_base + off, raw);
    let old_len = w_f16.len;
    w_f16.resize(old_len + n_u32, 0);
    for i in 0..n_u32 {
        let b = i * 4;
        let f0 = ink2_bf16_to_f32(raw[b], raw[b + 1]);
        let f1 = ink2_bf16_to_f32(raw[b + 2], raw[b + 3]);
        w_f16[old_len + i] = bsl_f32_to_f16(f0) | (bsl_f32_to_f16(f1) << 16);
    }
    return base;
}

// Stream BF16 LM head [V, C] from file and quantize on-the-fly into Q8_0 (group-32 int8x4 + 2xF16 scales).
fn ink2_upload_lm_head_q8(fd: i64, gguf_base: i64, off: i64, V: i64, C: i64, out_b_q8: i64&, out_b_sc: i64&) {
    let ng = C / 32;
    let ng2 = ng / 2;
    let k4 = C / 4;
    let q_total = V * k4;
    let s_total = V * ng2;
    let b_q8 = vk_buf_create(q_total * 4);
    let b_sc = vk_buf_create(s_total * 4);

    let chunk_rows: i64 = 4096;
    var raw: u8[>..] = [];
    raw.resize(chunk_rows * C * 2, 0);
    var q_buf: u32[>..] = [];
    q_buf.resize(chunk_rows * k4, 0);
    var s_buf: u32[>..] = [];
    s_buf.resize(chunk_rows * ng2, 0);

    var r0: i64 = 0;
    while r0 < V {
        let nr = if r0 + chunk_rows <= V { chunk_rows } else { V - r0 };
        let rbytes = nr * C * 2;
        if raw.len != rbytes { raw.resize(rbytes, 0); }
        let _ = goose_file_pread(fd, gguf_base + off + r0 * C * 2, raw);
        let qn = nr * k4;
        let sn = nr * ng2;
        if q_buf.len != qn { q_buf.resize(qn, 0); }
        if s_buf.len != sn { s_buf.resize(sn, 0); }

        for r in 0..nr {
            let rb = r * C * 2;
            let qb = r * k4;
            let sb = r * ng2;
            for g in 0..ng {
                let gb = rb + g * 64;
                var vals: f32[32] = [0.0; 32];
                var amax: f32 = 0.0;
                for j in 0..32 {
                    let v = ink2_bf16_to_f32(raw[gb + j * 2], raw[gb + j * 2 + 1]);
                    vals[j] = v;
                    let av = if v < 0.0 { -v } else { v };
                    if av > amax { amax = av; }
                }
                let sc: f32 = amax / 127.0;
                let inv: f32 = if sc > 0.0 { 1.0 / sc } else { 0.0 };
                let s16 = bsl_f32_to_f16(sc);
                if (g & 1) == 0 {
                    s_buf[sb + (g >> 1)] = s16;
                } else {
                    s_buf[sb + (g >> 1)] = s_buf[sb + (g >> 1)] | (s16 << 16);
                }
                for w in 0..8 {
                    var pk: u32 = 0;
                    for lane in 0..4 {
                        let x = vals[w * 4 + lane] * inv;
                        var qi: i32 = if x >= 0.0 { (x + 0.5) as i32 } else { (x - 0.5) as i32 };
                        if qi > 127 { qi = 127; }
                        if qi < -127 { qi = -127; }
                        pk = pk | (((qi as u32) & 255) << ((lane as u32) * 8));
                    }
                    q_buf[qb + g * 8 + w] = pk;
                }
            }
        }
        vk_upload_u32_at(b_q8, r0 * k4 * 4, q_buf);
        vk_upload_u32_at(b_sc, r0 * ng2 * 4, s_buf);
        r0 = r0 + nr;
    }
    out_b_q8 = b_q8;
    out_b_sc = b_sc;
}

fn ink2_is_full_layer(l: i64) -> bool {
    return l == 5 || l == 11 || l == 17 || l == 23;
}

fn ink2_build_ue4m3_lut(out: f32[>..]&) {
    out.resize(256, 0.0);
    for b in 0..256 {
        let sgn: f32 = if (b & 128) != 0 { -1.0 } else { 1.0 };
        let exp: i64 = (b >> 3) & 15;
        let man: i64 = b & 7;
        var v: f32 = 0.0;
        if exp == 0 {
            v = ((man as f32) / 8.0) * 0.015625;
        } else if exp == 15 && man == 7 {
            v = 0.0;
        } else {
            var p2: f32 = 1.0;
            let e = exp - 7;
            if e >= 0 {
                for _ in 0..e { p2 = p2 * 2.0; }
            } else {
                for _ in 0..(-e) { p2 = p2 * 0.5; }
            }
            v = (1.0 + (man as f32) / 8.0) * p2;
        }
        out[b] = sgn * v;
    }
}

fn ink2_embed_lookup_bf16(emb_bf16: const u8[:], tok: u32, C: i64, out: f32[:]) {
    let base = (tok as i64) * C * 2;
    if base < 0 || base + C * 2 > emb_bf16.len {
        for i in 0..C { out[i] = 0.0; }
        return;
    }
    for i in 0..C {
        out[i] = ink2_bf16_to_f32(emb_bf16[base + i * 2], emb_bf16[base + i * 2 + 1]);
    }
}

fn run_inkling2_gpu(
    model_path: const u8[:], user_prompt: const u8[:], has_prompt: bool,
    n_gen_in: i64, max_seq_in: i64, serve_port: i64
) -> i64 {
    let t_start = clock_ns();
    let fd = goose_file_open(model_path);
    if fd < 0 { print("llama.goose [inkling2]: failed to open model file"); return 1; }
    var bf = BasaltFile {
        version: 0, n_sections: 0, file_bytes: 0, part: 0, extra_parts: 0,
        hdr: [], sections: [], exp_layers: [], n_expert: 128, meta_raw: []
    };
    if !basalt_open_parse(fd, bf) {
        print("llama.goose [inkling2]: invalid BASALTMF header");
        goose_file_close(fd);
        return 1;
    }

    let si_gguf = basalt_find_section(bf, "gguf");
    let si_exp  = basalt_find_section(bf, "experts");
    let si_voc  = basalt_find_section(bf, "tokenizer/vocab.json");
    if si_gguf < 0 || si_exp < 0 || si_voc < 0 {
        print("llama.goose [inkling2]: missing required sections (gguf, experts, tokenizer/vocab.json)");
        goose_file_close(fd);
        return 1;
    }
    let gguf_base = bf.sections[si_gguf].offset;
    let exp_base  = bf.sections[si_exp].offset;

    let tensors_pos = ink2_find_sub(bf.meta_raw, 0, "\"tensors\"");
    if tensors_pos < 0 {
        print("llama.goose [inkling2]: missing tensors table in meta");
        goose_file_close(fd);
        return 1;
    }

    let L: i64 = 24;
    let C: i64 = 2304;
    let V: i64 = 200058;
    let max_seq: i64 = if max_seq_in > 0 { max_seq_in } else { 8192 };

    // Verify all 24 expert layers are NVFP4 (type 40)
    if bf.exp_layers.len < L {
        print("llama.goose [inkling2]: incomplete experts.layout");
        goose_file_close(fd);
        return 1;
    }
    for l in 0..L {
        if bf.exp_layers[l].gu_type != 40 || bf.exp_layers[l].d_type != 40 {
            var em: u8[>..] = [];
            format(em, "llama.goose [inkling2]: layer ", l, " uses gu_type=", bf.exp_layers[l].gu_type, " (only NVFP4 type 40 is currently supported)");
            print(em);
            goose_file_close(fd);
            return 1;
        }
    }

    // Load tokenizer
    var vocab_raw: u8[>..] = [];
    vocab_raw.resize(bf.sections[si_voc].bytes, 0);
    let _ = goose_file_pread(fd, bf.sections[si_voc].offset, vocab_raw);
    var tok_off: i64[>..] = [];
    var tok_len: i64[>..] = [];
    bsl_parse_vocab_json(vocab_raw, V, tok_off, tok_len);
    var tok_idx = BslTokIndex {
        ready: false, hm: 0, ht_id: [], dec_buf: [], dec_off: [], dec_len: []
    };
    bsl_build_tok_index(vocab_raw, tok_off, tok_len, tok_idx);

    if vk_init() != 0 {
        print("llama.goose [inkling2]: vk_init failed");
        goose_file_close(fd);
        return 1;
    }
    vk_print_device();

    // 1. Load BF16 token_embd.weight into host RAM (921 MB)
    var t_off: i64 = 0; var t_bytes: i64 = 0; var t_tid: i64 = 0;
    if !ink2_find_tensor(bf.meta_raw, tensors_pos, "token_embd.weight", t_off, t_bytes, t_tid) {
        print("llama.goose [inkling2]: missing token_embd.weight");
        goose_file_close(fd);
        return 1;
    }
    var emb_bf16: u8[>..] = [];
    emb_bf16.resize(V * C * 2, 0);
    let _ = goose_file_pread(fd, gguf_base + t_off, emb_bf16);

    // 2. Pack Norms, Queries, Convs, Clips, Rel_tbl, Router, Bias into compact F32 GPU buffers
    //    Norms layout (slot index * 2304):
    //      0: token_embd_norm
    //      1: output_norm
    //      2 + l*4 + 0: attn_norm (SWA) or attn_q_inp_norm (Full)
    //      2 + l*4 + 1: attn_k_inp_norm (Full) or copy of attn_norm
    //      2 + l*4 + 2: attn_v_inp_norm (Full) or copy of attn_norm
    //      2 + l*4 + 3: ffn_norm
    let n_norm_slots: i64 = 2 + L * 4;
    var norms_cpu: f32[>..] = [];
    norms_cpu.resize(n_norm_slots * C, 0.0);
    let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, "token_embd_norm.weight", t_off, t_bytes, t_tid);
    ink2_read_f32_into(fd, gguf_base, t_off, norms_cpu, 0, C);
    let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, "output_norm.weight", t_off, t_bytes, t_tid);
    ink2_read_f32_into(fd, gguf_base, t_off, norms_cpu, C, C);

    //    Queries layout (slot index * 2304):
    //      0: output_res_query
    //      1 + l*3 + 0..2: attn_res_query (1 vec for SWA, 3 vecs for Full; slot 0 unused on blk.0)
    //      1 + 72 + l: ffn_res_query
    //      1 + 96 + (l-6)*4 + 0..3: loop_msg_query (for l in 6..17)
    let q_ffn_base: i64 = 1 + L * 3;
    let q_loop_base: i64 = q_ffn_base + L;
    let n_query_slots: i64 = q_loop_base + 12 * 4;
    var queries_cpu: f32[>..] = [];
    queries_cpu.resize(n_query_slots * C, 0.0);
    let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, "output_res_query.weight", t_off, t_bytes, t_tid);
    ink2_read_f32_into(fd, gguf_base, t_off, queries_cpu, 0, C);

    var k_conv_cpu: f32[>..] = []; k_conv_cpu.resize(L * 1024 * 4, 0.0);
    var v_conv_cpu: f32[>..] = []; v_conv_cpu.resize(L * 1024 * 4, 0.0);
    var q_clip_cpu: f32[>..] = []; q_clip_cpu.resize(L * 24 * 128, 0.0);
    var r_clip_cpu: f32[>..] = []; r_clip_cpu.resize(L * 24 * 16, 0.0);
    var rel_tbl_cpu: f32[>..] = []; rel_tbl_cpu.resize(L * 16 * 1024, 0.0);
    var att_pc_cpu: f32[>..] = []; att_pc_cpu.resize(L * C * 4, 0.0);
    var ffn_pc_cpu: f32[>..] = []; ffn_pc_cpu.resize(L * C * 4, 0.0);
    var router_cpu: f32[>..] = []; router_cpu.resize(L * 128 * C, 0.0);
    var bias_cpu: f32[>..] = []; bias_cpu.resize(L * 128, 0.0);

    // Packed Q8_0 attention projections + Packed F16 loop controllers
    var att_q8: u32[>..] = [];
    var att_sc: u32[>..] = [];
    var ctrl_f16: u32[>..] = [];

    // Per-layer offsets into att_q8/att_sc: [q_w, q_s, k_w, k_s, v_w, v_s, o_w, o_s]
    var l_qw: u32[24] = [0; 24]; var l_qs: u32[24] = [0; 24];
    var l_kw: u32[24] = [0; 24]; var l_ks: u32[24] = [0; 24];
    var l_vw: u32[24] = [0; 24]; var l_vs: u32[24] = [0; 24];
    var l_ow: u32[24] = [0; 24]; var l_os: u32[24] = [0; 24];
    // Per-core-layer (12) x 4 controllers (q, k, v, ffn) x 3 mats (down, gain, forget)
    var c_down: u32[48] = [0; 48];
    var c_gain: u32[48] = [0; 48];
    var c_fget: u32[48] = [0; 48];

    var tnm: u8[>..] = [];
    for l in 0..L {
        let full = ink2_is_full_layer(l);
        // Norms
        let nb = 2 + l * 4;
        if full {
            ink2_tname(tnm, l, "attn_q_inp_norm.weight");
            let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
            ink2_read_f32_into(fd, gguf_base, t_off, norms_cpu, (nb + 0) * C, C);
            ink2_tname(tnm, l, "attn_k_inp_norm.weight");
            let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
            ink2_read_f32_into(fd, gguf_base, t_off, norms_cpu, (nb + 1) * C, C);
            ink2_tname(tnm, l, "attn_v_inp_norm.weight");
            let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
            ink2_read_f32_into(fd, gguf_base, t_off, norms_cpu, (nb + 2) * C, C);
        } else {
            ink2_tname(tnm, l, "attn_norm.weight");
            let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
            ink2_read_f32_into(fd, gguf_base, t_off, norms_cpu, (nb + 0) * C, C);
            for i in 0..C {
                norms_cpu[(nb + 1) * C + i] = norms_cpu[(nb + 0) * C + i];
                norms_cpu[(nb + 2) * C + i] = norms_cpu[(nb + 0) * C + i];
            }
        }
        ink2_tname(tnm, l, "ffn_norm.weight");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_read_f32_into(fd, gguf_base, t_off, norms_cpu, (nb + 3) * C, C);

        // Queries
        if l > 0 {
            ink2_tname(tnm, l, "attn_res_query.weight");
            let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
            ink2_read_f32_into(fd, gguf_base, t_off, queries_cpu, (1 + l * 3) * C, if full { 3 * C } else { C });
        }
        ink2_tname(tnm, l, "ffn_res_query.weight");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_read_f32_into(fd, gguf_base, t_off, queries_cpu, (q_ffn_base + l) * C, C);

        // Convs, Clips, Rel_tbl, Post_convs, Router, Bias
        ink2_tname(tnm, l, "attn_k_conv.weight");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_read_f32_into(fd, gguf_base, t_off, k_conv_cpu, l * 1024 * 4, 1024 * 4);
        ink2_tname(tnm, l, "attn_v_conv.weight");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_read_f32_into(fd, gguf_base, t_off, v_conv_cpu, l * 1024 * 4, 1024 * 4);
        ink2_tname(tnm, l, "attn_q_clip.weight");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_read_f32_into(fd, gguf_base, t_off, q_clip_cpu, l * 3072, 3072);
        ink2_tname(tnm, l, "attn_rel_clip.weight");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_read_f32_into(fd, gguf_base, t_off, r_clip_cpu, l * 384, 384);
        ink2_tname(tnm, l, "attn_rel_bias.weight");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_read_f32_into(fd, gguf_base, t_off, rel_tbl_cpu, l * 16384, 16384);
        ink2_tname(tnm, l, "attn_post_conv.weight");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_read_f32_into(fd, gguf_base, t_off, att_pc_cpu, l * C * 4, C * 4);
        ink2_tname(tnm, l, "ffn_post_conv.weight");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_read_f32_into(fd, gguf_base, t_off, ffn_pc_cpu, l * C * 4, C * 4);
        ink2_tname(tnm, l, "ffn_gate_inp.weight");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_read_f32_into(fd, gguf_base, t_off, router_cpu, l * 128 * C, 128 * C);
        ink2_tname(tnm, l, "exp_probs_b.bias");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_read_f32_into(fd, gguf_base, t_off, bias_cpu, l * 128, 128);

        // Q8_0 projections: Q(3072) + Gate(3072) + Rel(384) + Sink(24) = 6552 rows contiguous!
        l_qw[l] = att_q8.len as u32; l_qs[l] = att_sc.len as u32;
        ink2_tname(tnm, l, "attn_q.weight");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_append_q8(fd, gguf_base, t_off, 3072, C, att_q8, att_sc);
        ink2_tname(tnm, l, "attn_gate.weight");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_append_q8(fd, gguf_base, t_off, 3072, C, att_q8, att_sc);
        ink2_tname(tnm, l, "attn_rel.weight");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_append_q8(fd, gguf_base, t_off, 384, C, att_q8, att_sc);
        ink2_tname(tnm, l, "attn_sink.weight");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_append_q8(fd, gguf_base, t_off, 24, C, att_q8, att_sc);

        // K(1024) [+ Ktaps(32) if full]
        l_kw[l] = att_q8.len as u32; l_ks[l] = att_sc.len as u32;
        ink2_tname(tnm, l, "attn_k.weight");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_append_q8(fd, gguf_base, t_off, 1024, C, att_q8, att_sc);
        if full {
            ink2_tname(tnm, l, "attn_k_conv_proj.weight");
            let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
            ink2_append_q8(fd, gguf_base, t_off, 32, C, att_q8, att_sc);
        }

        // V(1024) [+ Vtaps(32) if full]
        l_vw[l] = att_q8.len as u32; l_vs[l] = att_sc.len as u32;
        ink2_tname(tnm, l, "attn_v.weight");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_append_q8(fd, gguf_base, t_off, 1024, C, att_q8, att_sc);
        if full {
            ink2_tname(tnm, l, "attn_v_conv_proj.weight");
            let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
            ink2_append_q8(fd, gguf_base, t_off, 32, C, att_q8, att_sc);
        }

        // Output projection O(2304 x 3072)
        l_ow[l] = att_q8.len as u32; l_os[l] = att_sc.len as u32;
        ink2_tname(tnm, l, "attn_output.weight");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_append_q8(fd, gguf_base, t_off, C, 3072, att_q8, att_sc);

        // Core layers 6..17: loop_msg_query + 4 loop controllers
        if l >= 6 && l < 18 {
            let cl = l - 6;
            ink2_tname(tnm, l, "loop_msg_query.weight");
            let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
            ink2_read_f32_into(fd, gguf_base, t_off, queries_cpu, (q_loop_base + cl * 4) * C, 4 * C);

            for s in 0..4 {
                let ci = cl * 4 + s;
                if s == 0 {
                    ink2_tname(tnm, l, "loop_q_ctrl_down.weight");
                    let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
                    c_down[ci] = ink2_append_bf16_as_f16(fd, gguf_base, t_off, 64 * 4608, ctrl_f16);
                    ink2_tname(tnm, l, "loop_q_ctrl_gain.weight");
                    let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
                    c_gain[ci] = ink2_append_bf16_as_f16(fd, gguf_base, t_off, C * 64, ctrl_f16);
                    ink2_tname(tnm, l, "loop_q_ctrl_forget.weight");
                    let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
                    c_fget[ci] = ink2_append_bf16_as_f16(fd, gguf_base, t_off, C * 64, ctrl_f16);
                } else if s == 1 {
                    ink2_tname(tnm, l, "loop_k_ctrl_down.weight");
                    let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
                    c_down[ci] = ink2_append_bf16_as_f16(fd, gguf_base, t_off, 64 * 4608, ctrl_f16);
                    ink2_tname(tnm, l, "loop_k_ctrl_gain.weight");
                    let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
                    c_gain[ci] = ink2_append_bf16_as_f16(fd, gguf_base, t_off, C * 64, ctrl_f16);
                    ink2_tname(tnm, l, "loop_k_ctrl_forget.weight");
                    let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
                    c_fget[ci] = ink2_append_bf16_as_f16(fd, gguf_base, t_off, C * 64, ctrl_f16);
                } else if s == 2 {
                    ink2_tname(tnm, l, "loop_v_ctrl_down.weight");
                    let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
                    c_down[ci] = ink2_append_bf16_as_f16(fd, gguf_base, t_off, 64 * 4608, ctrl_f16);
                    ink2_tname(tnm, l, "loop_v_ctrl_gain.weight");
                    let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
                    c_gain[ci] = ink2_append_bf16_as_f16(fd, gguf_base, t_off, C * 64, ctrl_f16);
                    ink2_tname(tnm, l, "loop_v_ctrl_forget.weight");
                    let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
                    c_fget[ci] = ink2_append_bf16_as_f16(fd, gguf_base, t_off, C * 64, ctrl_f16);
                } else {
                    ink2_tname(tnm, l, "loop_ffn_ctrl_down.weight");
                    let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
                    c_down[ci] = ink2_append_bf16_as_f16(fd, gguf_base, t_off, 64 * 4608, ctrl_f16);
                    ink2_tname(tnm, l, "loop_ffn_ctrl_gain.weight");
                    let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
                    c_gain[ci] = ink2_append_bf16_as_f16(fd, gguf_base, t_off, C * 64, ctrl_f16);
                    ink2_tname(tnm, l, "loop_ffn_ctrl_forget.weight");
                    let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
                    c_fget[ci] = ink2_append_bf16_as_f16(fd, gguf_base, t_off, C * 64, ctrl_f16);
                }
            }
        }
    }

    // Upload dense GPU buffers
    let b_norms   = vk_buf_create(norms_cpu.len * 4);   vk_upload_f32(b_norms, norms_cpu);
    let b_queries = vk_buf_create(queries_cpu.len * 4); vk_upload_f32(b_queries, queries_cpu);
    let b_k_conv  = vk_buf_create(k_conv_cpu.len * 4);  vk_upload_f32(b_k_conv, k_conv_cpu);
    let b_v_conv  = vk_buf_create(v_conv_cpu.len * 4);  vk_upload_f32(b_v_conv, v_conv_cpu);
    let b_q_clip  = vk_buf_create(q_clip_cpu.len * 4);  vk_upload_f32(b_q_clip, q_clip_cpu);
    let b_r_clip  = vk_buf_create(r_clip_cpu.len * 4);  vk_upload_f32(b_r_clip, r_clip_cpu);
    let b_rel_tbl = vk_buf_create(rel_tbl_cpu.len * 4); vk_upload_f32(b_rel_tbl, rel_tbl_cpu);
    let b_att_pc  = vk_buf_create(att_pc_cpu.len * 4);  vk_upload_f32(b_att_pc, att_pc_cpu);
    let b_ffn_pc  = vk_buf_create(ffn_pc_cpu.len * 4);  vk_upload_f32(b_ffn_pc, ffn_pc_cpu);
    let b_router  = vk_buf_create(router_cpu.len * 4);  vk_upload_f32(b_router, router_cpu);
    let b_bias    = vk_buf_create(bias_cpu.len * 4);    vk_upload_f32(b_bias, bias_cpu);
    let b_att_q8  = vk_buf_create(att_q8.len * 4);      vk_upload_u32(b_att_q8, att_q8);
    let b_att_sc  = vk_buf_create(att_sc.len * 4);      vk_upload_u32(b_att_sc, att_sc);
    let b_ctrl_f16 = vk_buf_create(ctrl_f16.len * 4);   vk_upload_u32(b_ctrl_f16, ctrl_f16);

    // 3. Stream BF16 LM head -> Q8_0 (489 MB VRAM)
    var b_lm_q8: i64 = -1;
    var b_lm_sc: i64 = -1;
    let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, "output.weight", t_off, t_bytes, t_tid);
    ink2_upload_lm_head_q8(fd, gguf_base, t_off, V, C, b_lm_q8, b_lm_sc);

    // 4. Allocate KV-cache (packed 2xF16: 40 SWA visits * 1024 + 8 Full visits * max_seq) & Conv rings
    var visit_layer: i64[48] = [0; 48];
    var visit_pass: i64[48] = [0; 48];
    var vi: i64 = 0;
    for l in 0..6 { visit_layer[vi] = l; visit_pass[vi] = 0; vi = vi + 1; }
    for p in 0..3 {
        for l in 6..18 { visit_layer[vi] = l; visit_pass[vi] = p; vi = vi + 1; }
    }
    for l in 18..24 { visit_layer[vi] = l; visit_pass[vi] = 0; vi = vi + 1; }

    var visit_kv_base: u32[48] = [0; 48];
    var visit_kv_cap: u32[48] = [0; 48];
    var kv_u32_cursor: i64 = 0;
    for v in 0..48 {
        let cap = if ink2_is_full_layer(visit_layer[v]) { max_seq } else { 1024 };
        visit_kv_base[v] = kv_u32_cursor as u32;
        visit_kv_cap[v] = cap as u32;
        kv_u32_cursor = kv_u32_cursor + cap * 8 * 64;
    }
    let b_k_cache = vk_buf_create(kv_u32_cursor * 4);
    let b_v_cache = vk_buf_create(kv_u32_cursor * 4);
    let b_k_ring  = vk_buf_create(48 * 4 * 1024 * 4);
    let b_v_ring  = vk_buf_create(48 * 4 * 1024 * 4);
    let b_a_ring  = vk_buf_create(48 * 4 * C * 4);
    let b_f_ring  = vk_buf_create(48 * 4 * C * 4);

    // 5. 6-Bank Tiered NVFP4 Expert Pool (3,072 experts * 4,478,992 B = 13.76 GB)
    //    Reserve ~2.4 GB for dense + LM + KV + desktop headroom; place 2,560 experts in 4 VRAM banks (11.46 GB)
    //    and 512 experts in 2 host-mapped banks (2.29 GB).
    let blob_bytes: i64 = 4478992;
    let total_exp: i64 = L * 128; // 3072
    let n_hot: i64 = if max_seq <= 8192 { 2560 } else if max_seq <= 16384 { 2432 } else { 2048 };
    let vram_per_bank: i64 = n_hot / 4;
    let cold_total: i64 = total_exp - n_hot;
    let host_b4: i64 = (cold_total + 1) / 2;
    let host_b5: i64 = cold_total - host_b4;

    var bank_bufs: i64[6] = [-1; 6];
    for b in 0..4 { bank_bufs[b] = vk_buf_create(vram_per_bank * blob_bytes); }
    bank_bufs[4] = vk_buf_create_host(if host_b4 > 0 { host_b4 * blob_bytes } else { 4096 });
    bank_bufs[5] = vk_buf_create_host(if host_b5 > 0 { host_b5 * blob_bytes } else { 4096 });

    var slot_map: u32[>..] = [];
    slot_map.resize(total_exp, 0);
    let blob_u32: i64 = blob_bytes / 4;
    var exp_tmp: u8[>..] = [];
    exp_tmp.resize(blob_bytes, 0);
    var exp_u32: u32[>..] = [];
    exp_u32.resize(blob_u32, 0);
    var bank_cur: i64[6] = [0; 6];

    for l in 0..L {
        let loff = exp_base + bf.exp_layers[l].offset;
        for e in 0..128 {
            let gid = l * 128 + e;
            var bk: i64 = 0;
            if gid < n_hot {
                bk = gid / vram_per_bank;
                if bk > 3 { bk = 3; }
            } else {
                let ci = gid - n_hot;
                bk = if ci < host_b4 { 4 } else { 5 };
            }
            let lslot = bank_cur[bk];
            bank_cur[bk] = lslot + 1;
            slot_map[gid] = ((bk as u32) << 16) | (lslot as u32);
            let _ = goose_file_pread(fd, loff + e * blob_bytes, exp_tmp);
            for w in 0..blob_u32 { exp_u32[w] = rd_u32(exp_tmp, w * 4) as u32; }
            vk_upload_u32_at(bank_bufs[bk], lslot * blob_bytes, exp_u32);
        }
    }
    goose_file_close(fd);

    let b_slot_map = vk_buf_create(total_exp * 4);
    vk_upload_u32(b_slot_map, slot_map);
    var ue4m3_cpu: f32[>..] = [];
    ink2_build_ue4m3_lut(ue4m3_cpu);
    let b_ue4m3 = vk_buf_create(256 * 4);
    vk_upload_f32(b_ue4m3, ue4m3_cpu);

    // 6. Runtime scratch buffers
    let b_emb_in      = vk_buf_create(C * 4);
    let b_pos         = vk_buf_create(4);
    let b_states      = vk_buf_create(9 * C * 4);     // 0:X0, 1:Pre, 2:I12a, 3:I12b, 4:BankOut, 5:I18, 6:H0, 7:H1, 8:Resid
    let b_resid_dummy = vk_buf_create(C * 4);
    let b_loop_msgs   = vk_buf_create(48 * C * 4);
    let b_mix         = vk_buf_create(3 * C * 4);
    let b_xq          = vk_buf_create(3 * C * 4);
    let b_ctrl_pair   = vk_buf_create(4608 * 4);
    let b_ctrl_z      = vk_buf_create(64 * 4);
    let b_ctrl_gain   = vk_buf_create(C * 4);
    let b_ctrl_forget = vk_buf_create(C * 4);
    let b_y_proj      = vk_buf_create(8664 * 4);      // Q(3072)+Gate(3072)+Rel(384)+Sink(24)+K(1024)+Ktaps(32)+V(1024)+Vtaps(32)
    let b_q_out       = vk_buf_create(3072 * 4);
    let b_r_out       = vk_buf_create(384 * 4);
    let b_sink_out    = vk_buf_create(24 * 4);
    let b_att_out     = vk_buf_create(3072 * 4);
    let b_o_out       = vk_buf_create(C * 4);
    let b_ffn_in      = vk_buf_create(C * 4);
    let b_top_ids     = vk_buf_create(8 * 4);
    let b_top_w       = vk_buf_create(8 * 4);
    let b_moe_mid     = vk_buf_create(8 * 1152 * 4);
    let b_moe_out     = vk_buf_create(C * 4);
    let b_logits      = vk_buf_create(V * 4);
    let b_pval        = vk_buf_create(64 * 4);
    let b_pidx        = vk_buf_create(64 * 4);
    let b_out_tok     = vk_buf_create(4);

    // 7. Pre-record the full 48-visit forward pass + LM head + argmax into Vulkan Command Buffer Slot 0!
    vk_cmd_select(0);
    vk_cmd_begin_reusable();

    // Embed RMSNorm -> States[0] (X0)
    let c_emb_norm = bsl_u32_2(0, 0);
    let p_emb_norm = vk_pipe_create(SHADER_INK2_RMSNORM, 3, 1);
    vk_pipe_bind(p_emb_norm, [b_emb_in, b_norms, c_emb_norm], [b_states]);
    vk_cmd_dispatch(p_emb_norm, 1, 1, 1);
    vk_cmd_barrier();

    // Exact walk.cpp state-slot schedule
    var blocks: u32[5] = [0; 5];
    var n_blocks: i64 = 0;
    var pre_blocks: u32[5] = [0; 5];
    var pre_n_blocks: i64 = 0;
    var hid: u32 = 0; // X0

    // Per-layer MoE & Q8 projection pipelines (reused across loop passes to stay well under Vulkan pool limits)
    var p_router: i64[24] = [-1; 24];
    var p_moe_gu: i64[24] = [-1; 24];
    var p_moe_dn: i64[24] = [-1; 24];
    var p_pq_l: i64[24] = [-1; 24];
    var p_po_l: i64[24] = [-1; 24];
    var p_pk_p0: i64[24] = [-1; 24];
    var p_pv_p0: i64[24] = [-1; 24];
    var p_pk_pm: i64[12] = [-1; 12];
    var p_pv_pm: i64[12] = [-1; 12];

    for l in 0..L {
        let full = ink2_is_full_layer(l);
        let kv_rows: u32 = if full { 1056 } else { 1024 };
        let cl_cfg = bsl_u32_1(l as u32);
        p_router[l] = vk_pipe_create(SHADER_INK2_ROUTER_TOP8, 4, 2);
        vk_pipe_bind(p_router[l], [b_ffn_in, b_router, b_bias, cl_cfg], [b_top_ids, b_top_w]);
        p_moe_gu[l] = vk_pipe_create(SHADER_INK2_MOE_NVFP4_GU, 11, 1);
        vk_pipe_bind(p_moe_gu[l], [b_ffn_in, b_top_ids, b_slot_map, bank_bufs[0], bank_bufs[1], bank_bufs[2], bank_bufs[3], bank_bufs[4], bank_bufs[5], b_ue4m3, cl_cfg], [b_moe_mid]);
        p_moe_dn[l] = vk_pipe_create(SHADER_INK2_MOE_NVFP4_DN, 12, 1);
        vk_pipe_bind(p_moe_dn[l], [b_moe_mid, b_top_ids, b_top_w, b_slot_map, bank_bufs[0], bank_bufs[1], bank_bufs[2], bank_bufs[3], bank_bufs[4], bank_bufs[5], b_ue4m3, cl_cfg], [b_moe_out]);

        let c_pq = ink2_u32_6(6552, 2304, l_qw[l], l_qs[l], 0, 0);
        p_pq_l[l] = vk_pipe_create(SHADER_INK2_GEMV_Q8, 4, 1);
        vk_pipe_bind(p_pq_l[l], [b_xq, b_att_q8, b_att_sc, c_pq], [b_y_proj]);

        let c_po = ink2_u32_6(2304, 3072, l_ow[l], l_os[l], 0, 0);
        p_po_l[l] = vk_pipe_create(SHADER_INK2_GEMV_Q8, 4, 1);
        vk_pipe_bind(p_po_l[l], [b_att_out, b_att_q8, b_att_sc, c_po], [b_o_out]);

        let xk0: u32 = if full { 2304 } else { 0 };
        let xv0: u32 = if full { 4608 } else { 0 };
        let c_pk0 = ink2_u32_6(kv_rows, 2304, l_kw[l], l_ks[l], xk0, 6552);
        p_pk_p0[l] = vk_pipe_create(SHADER_INK2_GEMV_Q8, 4, 1);
        vk_pipe_bind(p_pk_p0[l], [b_xq, b_att_q8, b_att_sc, c_pk0], [b_y_proj]);

        let c_pv0 = ink2_u32_6(kv_rows, 2304, l_vw[l], l_vs[l], xv0, 7608);
        p_pv_p0[l] = vk_pipe_create(SHADER_INK2_GEMV_Q8, 4, 1);
        vk_pipe_bind(p_pv_p0[l], [b_xq, b_att_q8, b_att_sc, c_pv0], [b_y_proj]);

        if l >= 6 && l < 18 {
            let cl = l - 6;
            if full {
                p_pk_pm[cl] = p_pk_p0[l];
                p_pv_pm[cl] = p_pv_p0[l];
            } else {
                let c_pkm = ink2_u32_6(kv_rows, 2304, l_kw[l], l_ks[l], 2304, 6552);
                p_pk_pm[cl] = vk_pipe_create(SHADER_INK2_GEMV_Q8, 4, 1);
                vk_pipe_bind(p_pk_pm[cl], [b_xq, b_att_q8, b_att_sc, c_pkm], [b_y_proj]);
                let c_pvm = ink2_u32_6(kv_rows, 2304, l_vw[l], l_vs[l], 4608, 7608);
                p_pv_pm[cl] = vk_pipe_create(SHADER_INK2_GEMV_Q8, 4, 1);
                vk_pipe_bind(p_pv_pm[cl], [b_xq, b_att_q8, b_att_sc, c_pvm], [b_y_proj]);
            }
        }
    }

    // Per-core-layer (12) x 4 controller pipelines (reused across pass 1 and pass 2)
    var p_cp_c: i64[48] = [-1; 48];
    var p_dn_c: i64[48] = [-1; 48];
    var p_gn_c: i64[48] = [-1; 48];
    var p_fg_c: i64[48] = [-1; 48];
    var p_cb_c: i64[48] = [-1; 48];
    for cl in 0..12 {
        let l = 6 + cl;
        let full = ink2_is_full_layer(l);
        let n_att_idx: u32 = (2 + l * 4) as u32;
        for s in 0..4 {
            let ci = cl * 4 + s;
            let dslot: u32 = if s < 3 && full { s as u32 } else { 0 };
            let mslot: u32 = ci as u32;
            let c_cp = bsl_u32_2(dslot, mslot);
            p_cp_c[ci] = vk_pipe_create(SHADER_INK2_CTRL_PAIR_NORM, 3, 1);
            vk_pipe_bind(p_cp_c[ci], [b_mix, b_loop_msgs, c_cp], [b_ctrl_pair]);

            let c_dn = bsl_u32_5(64, 4608, c_down[ci], 0, 0);
            p_dn_c[ci] = vk_pipe_create(SHADER_INK2_GEMV_F16, 3, 1);
            vk_pipe_bind(p_dn_c[ci], [b_ctrl_pair, b_ctrl_f16, c_dn], [b_ctrl_z]);

            let c_gn = bsl_u32_5(2304, 64, c_gain[ci], 0, 0);
            p_gn_c[ci] = vk_pipe_create(SHADER_INK2_GEMV_F16, 3, 1);
            vk_pipe_bind(p_gn_c[ci], [b_ctrl_z, b_ctrl_f16, c_gn], [b_ctrl_gain]);

            let c_fg = bsl_u32_5(2304, 64, c_fget[ci], 0, 0);
            p_fg_c[ci] = vk_pipe_create(SHADER_INK2_GEMV_F16, 3, 1);
            vk_pipe_bind(p_fg_c[ci], [b_ctrl_z, b_ctrl_f16, c_fg], [b_ctrl_forget]);

            let out_s: u32 = if s < 3 { s as u32 } else { 0 };
            let out_buf: i64 = if s < 3 { b_xq } else { b_ffn_in };
            let c_cb = bsl_u32_4(dslot, mslot, n_att_idx + (s as u32), out_s);
            p_cb_c[ci] = vk_pipe_create(SHADER_INK2_CTRL_BLEND_NORM, 6, 1);
            vk_pipe_bind(p_cb_c[ci], [b_mix, b_loop_msgs, b_ctrl_gain, b_ctrl_forget, b_norms, c_cb], [out_buf]);
        }
    }

    for v in 0..48 {
        let l = visit_layer[v];
        let pass = visit_pass[v];
        let full = ink2_is_full_layer(l);
        let boundary = (l % 6) == 0;
        let has_msgs = pass > 0;

        if l == 6 {
            if pass == 0 {
                pre_n_blocks = n_blocks;
                for i in 0..n_blocks { pre_blocks[i] = blocks[i]; }
            } else {
                n_blocks = pre_n_blocks;
                for i in 0..n_blocks { blocks[i] = pre_blocks[i]; }
                // Compute all 48 loop messages once at start of pass > 0!
                let mid_prev: u32 = if ((pass - 1) % 2) != 0 { 3 } else { 2 }; // I12b : I12a
                let bank_out: u32 = 4;
                let c_lm = ink2_u32_11(2, 48, mid_prev, bank_out, 0, 0, 0, q_loop_base as u32, 0, 0, 0);
                let p_lm = vk_pipe_create(SHADER_INK2_MIX_NORM, 4, 1);
                vk_pipe_bind(p_lm, [b_states, b_queries, b_norms, c_lm], [b_loop_msgs]);
                vk_cmd_dispatch(p_lm, 48, 1, 1);
                vk_cmd_barrier();
            }
        }

        // Determine output slot (matching walk.cpp lines 36-40)
        var out_slot: u32 = 0;
        if v + 1 < 48 {
            let nl = visit_layer[v + 1];
            let np = visit_pass[v + 1];
            if nl == 6 { out_slot = if np == 0 { 1 } else { 4 }; }            // Pre : BankOut
            else if nl == 12 { out_slot = if (np % 2) != 0 { 3 } else { 2 }; } // I12b : I12a
            else if nl == 18 { out_slot = 5; }                                 // I18
            else { out_slot = if hid == 6 { 7 } else { 6 }; }                  // H1 : H0
        } else {
            out_slot = if hid == 6 { 7 } else { 6 };
        }

        // Attention input mix (and loop controllers if pass > 0)
        var aslots: u32[5] = [0; 5];
        for i in 0..n_blocks { aslots[i] = blocks[i]; }
        aslots[n_blocks] = hid;
        let an: u32 = (n_blocks + 1) as u32;
        let nq: u32 = if full { 3 } else { 1 };
        let q_att_idx: u32 = (1 + l * 3) as u32;
        let n_att_idx: u32 = (2 + l * 4) as u32;

        if !has_msgs {
            let c_am = ink2_u32_11(an, nq, aslots[0], aslots[1], aslots[2], aslots[3], aslots[4], q_att_idx, n_att_idx, 1, 0);
            let p_am = vk_pipe_create(SHADER_INK2_MIX_NORM, 4, 1);
            vk_pipe_bind(p_am, [b_states, b_queries, b_norms, c_am], [b_xq]);
            vk_cmd_dispatch(p_am, nq, 1, 1);
            vk_cmd_barrier();
        } else {
            let c_am = ink2_u32_11(an, nq, aslots[0], aslots[1], aslots[2], aslots[3], aslots[4], q_att_idx, n_att_idx, 0, 0);
            let p_am = vk_pipe_create(SHADER_INK2_MIX_NORM, 4, 1);
            vk_pipe_bind(p_am, [b_states, b_queries, b_norms, c_am], [b_mix]);
            vk_cmd_dispatch(p_am, nq, 1, 1);
            vk_cmd_barrier();

            let cl = l - 6;
            for s in 0..3 {
                let ci = cl * 4 + s;
                vk_cmd_dispatch(p_cp_c[ci], 1, 1, 1);
                vk_cmd_barrier();
                vk_cmd_dispatch(p_dn_c[ci], 16, 1, 1);
                vk_cmd_barrier();
                vk_cmd_dispatch(p_gn_c[ci], 576, 1, 1);
                vk_cmd_dispatch(p_fg_c[ci], 576, 1, 1);
                vk_cmd_barrier();
                vk_cmd_dispatch(p_cb_c[ci], 1, 1, 1);
                vk_cmd_barrier();
            }
        }

        // Q/Gate/Rel/Sink (6552), K (1024/1056), V (1024/1056) projections
        let kv_rows: u32 = if full { 1056 } else { 1024 };
        vk_cmd_dispatch(p_pq_l[l], 1638, 1, 1);
        if has_msgs {
            vk_cmd_dispatch(p_pk_pm[l - 6], kv_rows / 4, 1, 1);
            vk_cmd_dispatch(p_pv_pm[l - 6], kv_rows / 4, 1, 1);
        } else {
            vk_cmd_dispatch(p_pk_p0[l], kv_rows / 4, 1, 1);
            vk_cmd_dispatch(p_pv_p0[l], kv_rows / 4, 1, 1);
        }
        vk_cmd_barrier();

        // Attention Prep (ShortConv K/V, clip Q/K/Rel, write KV cache + conv rings)
        let is_full_u: u32 = if full { 1 } else { 0 };
        let c_ap = bsl_u32_5(l as u32, v as u32, is_full_u, visit_kv_cap[v], visit_kv_base[v]);
        let p_ap = vk_pipe_create(SHADER_INK2_ATTN_PREP, 7, 7);
        vk_pipe_bind(p_ap, [b_y_proj, b_k_conv, b_v_conv, b_q_clip, b_r_clip, b_pos, c_ap],
                           [b_k_ring, b_v_ring, b_k_cache, b_v_cache, b_q_out, b_r_out, b_sink_out]);
        vk_cmd_dispatch(p_ap, 8, 1, 1);
        vk_cmd_barrier();

        // Attention Decode (24 heads, SWA/Full, Rel bias, Sink, Output Gate)
        let c_ad = bsl_u32_4(l as u32, is_full_u, visit_kv_cap[v], visit_kv_base[v]);
        let p_ad = vk_pipe_create(SHADER_INK2_ATTN_DECODE, 9, 1);
        vk_pipe_bind(p_ad, [b_q_out, b_r_out, b_sink_out, b_y_proj, b_rel_tbl, b_k_cache, b_v_cache, b_pos, c_ad], [b_att_out]);
        vk_cmd_dispatch(p_ad, 24, 1, 1);
        vk_cmd_barrier();

        // Output projection (2304 x 3072)
        vk_cmd_dispatch(p_po_l[l], 576, 1, 1);
        vk_cmd_barrier();

        // Post-Attention 4-tap ShortConv + Residual -> States[8] (Resid)
        let add_m: u32 = if boundary { 0 } else { 1 };
        let c_pc1 = ink2_u32_6(l as u32, v as u32, add_m, hid, 1, 8);
        let p_pc1 = vk_pipe_create(SHADER_INK2_POST_CONV, 4, 3);
        vk_pipe_bind(p_pc1, [b_o_out, b_att_pc, b_pos, c_pc1], [b_a_ring, b_states, b_resid_dummy]);
        vk_cmd_dispatch(p_pc1, 9, 1, 1);
        vk_cmd_barrier();

        // FFN input mix: if boundary, [blocks..., hid, 8]; else [blocks..., 8]
        var fslots: u32[5] = [0; 5];
        var fn_cnt: i64 = 0;
        for i in 0..n_blocks { fslots[fn_cnt] = blocks[i]; fn_cnt = fn_cnt + 1; }
        if boundary { fslots[fn_cnt] = hid; fn_cnt = fn_cnt + 1; }
        fslots[fn_cnt] = 8; fn_cnt = fn_cnt + 1;

        let q_ffn_idx: u32 = (q_ffn_base + l) as u32;
        let n_ffn_idx: u32 = (2 + l * 4 + 3) as u32;

        if !has_msgs {
            let c_fm = ink2_u32_11(fn_cnt as u32, 1, fslots[0], fslots[1], fslots[2], fslots[3], fslots[4], q_ffn_idx, n_ffn_idx, 1, 0);
            let p_fm = vk_pipe_create(SHADER_INK2_MIX_NORM, 4, 1);
            vk_pipe_bind(p_fm, [b_states, b_queries, b_norms, c_fm], [b_ffn_in]);
            vk_cmd_dispatch(p_fm, 1, 1, 1);
            vk_cmd_barrier();
        } else {
            let c_fm = ink2_u32_11(fn_cnt as u32, 1, fslots[0], fslots[1], fslots[2], fslots[3], fslots[4], q_ffn_idx, n_ffn_idx, 0, 0);
            let p_fm = vk_pipe_create(SHADER_INK2_MIX_NORM, 4, 1);
            vk_pipe_bind(p_fm, [b_states, b_queries, b_norms, c_fm], [b_mix]);
            vk_cmd_dispatch(p_fm, 1, 1, 1);
            vk_cmd_barrier();

            let cl = l - 6;
            let ci = cl * 4 + 3;
            vk_cmd_dispatch(p_cp_c[ci], 1, 1, 1);
            vk_cmd_barrier();
            vk_cmd_dispatch(p_dn_c[ci], 16, 1, 1);
            vk_cmd_barrier();
            vk_cmd_dispatch(p_gn_c[ci], 576, 1, 1);
            vk_cmd_dispatch(p_fg_c[ci], 576, 1, 1);
            vk_cmd_barrier();
            vk_cmd_dispatch(p_cb_c[ci], 1, 1, 1);
            vk_cmd_barrier();
        }

        // MoE Router + NVFP4 Gate/Up/SwiGLU + Down
        vk_cmd_dispatch(p_router[l], 1, 1, 1);
        vk_cmd_barrier();
        vk_cmd_dispatch(p_moe_gu[l], 288, 8, 1);
        vk_cmd_barrier();
        vk_cmd_dispatch(p_moe_dn[l], 576, 1, 1);
        vk_cmd_barrier();

        // Post-FFN 4-tap ShortConv + Resid (States[8]) -> States[out_slot]
        let c_pc2 = ink2_u32_6(l as u32, v as u32, 1, 8, 1, out_slot);
        let p_pc2 = vk_pipe_create(SHADER_INK2_POST_CONV, 4, 3);
        vk_pipe_bind(p_pc2, [b_moe_out, b_ffn_pc, b_pos, c_pc2], [b_f_ring, b_states, b_resid_dummy]);
        vk_cmd_dispatch(p_pc2, 9, 1, 1);
        vk_cmd_barrier();

        // Advance walk state
        if boundary {
            blocks[n_blocks] = hid;
            n_blocks = n_blocks + 1;
        }
        if v + 1 < 48 && visit_layer[v + 1] == 6 {
            hid = 1; // Pre
        } else {
            hid = out_slot;
        }
    }

    // Final Head: mix [blocks..., hid] with output_res_query (0) + output_norm (1) -> b_ffn_in
    var hslots: u32[5] = [0; 5];
    for i in 0..n_blocks { hslots[i] = blocks[i]; }
    hslots[n_blocks] = hid;
    let c_hm = ink2_u32_11((n_blocks + 1) as u32, 1, hslots[0], hslots[1], hslots[2], hslots[3], hslots[4], 0, 1, 1, 0);
    let p_hm = vk_pipe_create(SHADER_INK2_MIX_NORM, 4, 1);
    vk_pipe_bind(p_hm, [b_states, b_queries, b_norms, c_hm], [b_ffn_in]);
    vk_cmd_dispatch(p_hm, 1, 1, 1);
    vk_cmd_barrier();

    // LM Head Q8_0 GEMV (200058 x 2304)
    let c_lmh = ink2_u32_6(V as u32, 2304, 0, 0, 0, 0);
    let p_lmh = vk_pipe_create(SHADER_INK2_GEMV_Q8, 4, 1);
    vk_pipe_bind(p_lmh, [b_ffn_in, b_lm_q8, b_lm_sc, c_lmh], [b_logits]);
    vk_cmd_dispatch(p_lmh, ((V + 3) / 4) as u32, 1, 1);
    vk_cmd_barrier();

    // Argmax P1 + P2
    let c_am1 = bsl_u32_1(V as u32);
    let p_am1 = vk_pipe_create(SHADER_INK2_ARGMAX_P1, 2, 2);
    vk_pipe_bind(p_am1, [b_logits, c_am1], [b_pval, b_pidx]);
    vk_cmd_dispatch(p_am1, 64, 1, 1);
    vk_cmd_barrier();

    let p_am2 = vk_pipe_create(SHADER_INK2_ARGMAX_P2, 2, 1);
    vk_pipe_bind(p_am2, [b_pval, b_pidx], [b_out_tok]);
    vk_cmd_dispatch(p_am2, 1, 1, 1);
    vk_cmd_end();

    let load_ms = (clock_ns() - t_start) / 1000000;
    var lm_msg: u8[>..] = [];
    format(lm_msg, "llama.goose [inkling2]: loaded in ", load_ms, " ms (24L/48V, NVFP4 ", n_hot, "/", total_exp, " VRAM experts, max_seq=", max_seq, ")");
    print(lm_msg);

    // Server / CLI loop
    var eng = HonkEngine { srv_fd: -1, port: 0, tasks: [], active_conns: 0, served: 0, mw_logger: false, mw_sec_headers: false };
    var srv_ctx = HonkContext {
        conn_idx: -1, task_slot: -1, fd: -1,
        method: [], path: [], query: [], body: [],
        params: [HonkParamSpan { key_off: 0, key_len: 0, val_off: 0, val_len: 0 }; 8],
        n_params: 0, handler_id: -1
    };
    var srv = OpenAIServerState { model_id: [], is_stream: false, full_out: [], utf8_buf: [], stream_alive: true, has_tools: false, tc_state: 0, tc_buf: [], tc_count: 0, tc_json: [] };
    var srv_msgs = ChatMessages { roles: [], offs: [], lens: [], text: [] };
    var srv_req_max: i64 = 2048;
    var srv_piece: u8[>..] = [];
    if serve_port > 0 {
        if !srv_start(eng, srv, serve_port, "inkling-2-mini", "Inkling-2-Mini NVFP4") { return 1; }
    }

    var emb_row: f32[>..] = [];
    emb_row.resize(C, 0.0);
    var tok_out: u32[1] = [0];
    var prompt: u32[>..] = [];

    while true {
        prompt.resize(0, 0);
        var n_gen = if n_gen_in > 0 { n_gen_in } else { 128 };

        if serve_port > 0 {
            if !srv_next_chat(eng, srv_ctx, srv, srv_msgs, srv_req_max) { break; }
            // Inkling 2 chat template: <|message_system|><|content_text|>Thinking effort level: 0<|end_message|>
            prompt.push(200002); prompt.push(200004);
            bsl_encode_prompt_idx(tok_idx, "Thinking effort level: 0", prompt);
            prompt.push(200010);
            for mi in 0..srv_msgs.roles.len {
                let r = srv_msgs.roles[mi];
                let mo = srv_msgs.offs[mi];
                let ml = srv_msgs.lens[mi];
                if r == 0 { prompt.push(200002); }
                else if r == 1 { prompt.push(200000); }
                else if r == 2 { prompt.push(200001); }
                else { prompt.push(200003); }
                prompt.push(200004);
                bsl_encode_prompt_idx(tok_idx, srv_msgs.text[mo..(mo + ml)], prompt);
                prompt.push(200010);
            }
            prompt.push(200001); prompt.push(200004);
            srv_trim_prompt(prompt, max_seq - 64);
            n_gen = srv_req_max;
        } else {
            prompt.push(200002); prompt.push(200004);
            bsl_encode_prompt_idx(tok_idx, "Thinking effort level: 0", prompt);
            prompt.push(200010);
            prompt.push(200000); prompt.push(200004);
            if has_prompt {
                bsl_encode_prompt_idx(tok_idx, user_prompt, prompt);
            } else {
                bsl_encode_prompt_idx(tok_idx, "Explain how gravity works in two sentences.", prompt);
            }
            prompt.push(200010);
            prompt.push(200001); prompt.push(200004);
        }

        // Prefill prompt token-by-token
        let t_pf0 = clock_ns();
        var next_tok: u32 = 0;
        var pos: i64 = 0;
        while pos < prompt.len {
            ink2_embed_lookup_bf16(emb_bf16, prompt[pos], C, emb_row);
            vk_upload_f32(b_emb_in, emb_row);
            vk_upload_u32(b_pos, [pos as u32]);
            vk_cmd_select(0);
            let _ = vk_cmd_resubmit_timed();
            pos = pos + 1;
        }
        vk_download_u32(b_out_tok, tok_out);
        next_tok = tok_out[0];
        let pf_ms = (clock_ns() - t_pf0) / 1000000;

        // Decode loop
        let t_dec0 = clock_ns();
        var gen_toks: u32[>..] = [];
        var hit_eos = (next_tok == 200006 || next_tok == 200010 || next_tok == 199999);
        if !hit_eos {
            gen_toks.push(next_tok);
            if serve_port > 0 {
                srv_piece.resize(0, 0);
                bsl_append_token(vocab_raw, tok_off, tok_len, next_tok, srv_piece);
                let _ = srv_emit_piece(srv_ctx, srv, "content", srv_piece);
            }
        }

        var step: i64 = 1;
        while step < n_gen && !hit_eos && pos < max_seq - 1 {
            if serve_port > 0 && !srv.stream_alive { break; }
            ink2_embed_lookup_bf16(emb_bf16, next_tok, C, emb_row);
            vk_upload_f32(b_emb_in, emb_row);
            vk_upload_u32(b_pos, [pos as u32]);
            vk_cmd_select(0);
            let _ = vk_cmd_resubmit_timed();
            vk_download_u32(b_out_tok, tok_out);
            next_tok = tok_out[0];
            pos = pos + 1;
            if next_tok == 200006 || next_tok == 200010 || next_tok == 199999 {
                hit_eos = true;
                break;
            }
            gen_toks.push(next_tok);
            if serve_port > 0 {
                srv_piece.resize(0, 0);
                bsl_append_token(vocab_raw, tok_off, tok_len, next_tok, srv_piece);
                if !srv_emit_piece(srv_ctx, srv, "content", srv_piece) { break; }
            }
            step = step + 1;
        }
        let dec_ms = (clock_ns() - t_dec0) / 1000000;

        if serve_port > 0 {
            srv_finish_chat(eng, srv_ctx, srv, hit_eos, prompt.len, gen_toks.len, gen_toks.len, pf_ms as f64, dec_ms as f64);
        } else {
            var out_txt: u8[>..] = [];
            for i in 0..gen_toks.len {
                bsl_append_token(vocab_raw, tok_off, tok_len, gen_toks[i], out_txt);
            }
            print(out_txt);
            let dec_cnt = if gen_toks.len > 1 { gen_toks.len - 1 } else { 1 };
            let tps = if dec_ms > 0 { ((dec_cnt as f64) * 1000.0) / (dec_ms as f64) } else { 0.0 };
            var sm: u8[>..] = [];
            format(sm, "GPU Inkling-2: ", prompt.len, " prompt tok (", pf_ms, " ms), ", gen_toks.len, " gen tok in ", dec_ms, " ms (", tps, " tok/s)");
            print(sm);
            break;
        }
    }
    return 0;
}
