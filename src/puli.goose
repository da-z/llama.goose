// llama.goose: Loyal Puli 1.5 (Muse Glimmer 30B TQ1_G) Pure-Goose Vulkan 1.4 Engine!
//
// Streams 52 layers of TQ1_G ternary weights (unpacked bit-exact to 2.25 bpw on 16 CPU threads)
// + Q8_0 K/V + Q4_1 embeddings/LM-head into VRAM (~9.0 GB total) using layer-by-layer offset
// uploads, keeping host scratch RAM under ~40 MB.

import std;
import gpu_check;
import file_io;
import os;
import math;
import gguf;
import dflash2;
import honk from "da-z/honk@v0.4.1";
import server;
import vk_compute from "da-z/goose-gpu@v0.3.0";
import puli_shaders from "../gpu/puli";

fn puli_pipe_tq1g(B: i64) -> i64 {
    if B >= 4 { return vk_pipe_create(SHADER_PULI_GEMM_TQ1G_B4, 6, 1); }
    return vk_pipe_create(SHADER_PULI_GEMV_TQ1G, 6, 1);
}
fn puli_pipe_q8(B: i64) -> i64 {
    if B == 8 { return vk_pipe_create(SHADER_PULI_GEMM_Q8_0_B8, 5, 1); }
    if B == 4 { return vk_pipe_create(SHADER_PULI_GEMM_Q8_0_B4, 5, 1); }
    return vk_pipe_create(SHADER_PULI_GEMV_Q8_0, 5, 1);
}
fn puli_pipe_q4_1(B: i64) -> i64 {
    if B == 8 { return vk_pipe_create(SHADER_PULI_GEMM_Q4_1_B8, 5, 1); }
    if B == 4 { return vk_pipe_create(SHADER_PULI_GEMM_Q4_1_B4, 5, 1); }
    return vk_pipe_create(SHADER_PULI_GEMV_Q4_1, 5, 1);
}

fn puli_u32_1(a: u32) -> i64 { let b = vk_buf_create(4); vk_upload_u32(b, [a]); return b; }
fn puli_u32_2(a: u32, b0: u32) -> i64 { let b = vk_buf_create(8); vk_upload_u32(b, [a, b0]); return b; }
fn puli_u32_3(a: u32, b0: u32, c: u32) -> i64 { let b = vk_buf_create(12); vk_upload_u32(b, [a, b0, c]); return b; }
fn puli_u32_4(a: u32, b0: u32, c: u32, d: u32) -> i64 { let b = vk_buf_create(16); vk_upload_u32(b, [a, b0, c, d]); return b; }
fn puli_u32_5(a: u32, b0: u32, c: u32, d: u32, e: u32) -> i64 {
    let b = vk_buf_create(20); vk_upload_u32(b, [a, b0, c, d, e]); return b;
}
fn puli_u32_7(a: u32, b0: u32, c: u32, d: u32, e: u32, f: u32, g: u32) -> i64 {
    let b = vk_buf_create(28); vk_upload_u32(b, [a, b0, c, d, e, f, g]); return b;
}

fn puli_tname(out: u8[>..]& , layer: i64, suffix: const u8[:]) {
    out.resize(0, 0);
    format(out, "blk.", layer, ".", suffix);
}

fn puli_upload_f32_tensor_at(raw: const u8[:], gm: const GgufModel&, name: const u8[:], buf: i64, elem_off: i64, tmp: f32[>..]&) {
    let tid = gguf_find_tensor(raw, gm, name);
    if tid < 0 { return; }
    let t = gm.tensors[tid];
    let n = t.dim0 * t.dim1;
    tmp.resize(n, 0.0);
    let base = gm.data_base + t.data_off;
    for i in 0..n {
        tmp[i] = rd_f32(raw, base + i * 4);
    }
    vk_upload_f32_at(buf, elem_off * 4, tmp);
}

fn puli_pack_chunk16_2bit(t: const u32[:], off: i64) -> u32 {
    // Pack 16 trits {0,1,2} so:
    //   w & 0x03030303       = [t0, t1, t2, t3]
    //   (w>>2) & 0x03030303  = [t4, t5, t6, t7]
    //   (w>>4) & 0x03030303  = [t8, t9, t10, t11]
    //   (w>>6) & 0x03030303  = [t12, t13, t14, t15]
    let b0 = t[off + 0] | (t[off + 4] << 2) | (t[off + 8] << 4) | (t[off + 12] << 6);
    let b1 = t[off + 1] | (t[off + 5] << 2) | (t[off + 9] << 4) | (t[off + 13] << 6);
    let b2 = t[off + 2] | (t[off + 6] << 2) | (t[off + 10] << 4) | (t[off + 14] << 6);
    let b3 = t[off + 3] | (t[off + 7] << 2) | (t[off + 11] << 4) | (t[off + 15] << 6);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

fn puli_f32_to_f16(x: f32) -> u32 {
    if !(x == x) || x == 0.0 { return 0; }
    var sign: u32 = 0;
    var ax: f32 = x;
    if ax < 0.0 { sign = 32768; ax = -ax; }
    if ax >= 65504.0 { return sign | 31743; }
    if ax < 6.103515625e-5 {
        let m = (ax * 16777216.0 + 0.5) as i64;
        if m <= 0 { return sign; }
        if m >= 1024 { return sign | 1024; }
        return sign | (m as u32);
    }
    var e: i64 = 15;
    var v: f32 = ax;
    while v >= 2.0 { v = v * 0.5; e = e + 1; }
    while v < 1.0 { v = v * 2.0; e = e - 1; }
    let m = ((v - 1.0) * 1024.0 + 0.5) as i64;
    if m >= 1024 { e = e + 1; return sign | ((e as u32) << 10); }
    return sign | ((e as u32) << 10) | (m as u32);
}

fn puli_unpack_trits_sb(raw: const u8[:], boff: i64, tr: distinct u32[:]) {
    let pow3: u32[5] = [1, 3, 9, 27, 81];
    for c in 0..10 {
        let p3 = pow3[c / 2];
        let q_off = boff + 16 * (c % 2);
        for k in 0..16 {
            let q: u32 = (raw[q_off + k] * p3) & 255;
            tr[c * 16 + k] = (q * 3) >> 8;
        }
    }
    for c in 10..15 {
        let p3 = pow3[c - 10];
        let q_off = boff + 32;
        for k in 0..16 {
            let q: u32 = (raw[q_off + k] * p3) & 255;
            tr[c * 16 + k] = (q * 3) >> 8;
        }
    }
    for k in 0..16 {
        let q: u32 = (raw[boff + 48 + (k % 4)] * pow3[k / 4]) & 255;
        tr[240 + k] = (q * 3) >> 8;
    }
}

fn puli_pack_grp5_tq1g(
    raw: const u8[:], base: i64, grp: i64, N: i64, n_sb: i64,
    grp_q5: distinct u32[:]
) {
    var t0: u32[256] = [1; 256];
    var t1: u32[256] = [1; 256];
    var t2: u32[256] = [1; 256];
    var t3: u32[256] = [1; 256];
    var t4: u32[256] = [1; 256];
    let r0 = grp * 5;
    for sb in 0..n_sb {
        if r0 + 0 < N { puli_unpack_trits_sb(raw, base + ((r0 + 0) * n_sb + sb) * 58, t0); }
        if r0 + 1 < N { puli_unpack_trits_sb(raw, base + ((r0 + 1) * n_sb + sb) * 58, t1); }
        if r0 + 2 < N { puli_unpack_trits_sb(raw, base + ((r0 + 2) * n_sb + sb) * 58, t2); }
        if r0 + 3 < N { puli_unpack_trits_sb(raw, base + ((r0 + 3) * n_sb + sb) * 58, t3); }
        if r0 + 4 < N { puli_unpack_trits_sb(raw, base + ((r0 + 4) * n_sb + sb) * 58, t4); }
        let oq = sb * 64;
        for w in 0..64 {
            let k0 = w * 4;
            let b0 = t0[k0 + 0] + 3 * t1[k0 + 0] + 9 * t2[k0 + 0] + 27 * t3[k0 + 0] + 81 * t4[k0 + 0];
            let b1 = t0[k0 + 1] + 3 * t1[k0 + 1] + 9 * t2[k0 + 1] + 27 * t3[k0 + 1] + 81 * t4[k0 + 1];
            let b2 = t0[k0 + 2] + 3 * t1[k0 + 2] + 9 * t2[k0 + 2] + 27 * t3[k0 + 2] + 81 * t4[k0 + 2];
            let b3 = t0[k0 + 3] + 3 * t1[k0 + 3] + 9 * t2[k0 + 3] + 27 * t3[k0 + 3] + 81 * t4[k0 + 3];
            grp_q5[oq + w] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    }
}

fn puli_pack_gs_row(raw: const u8[:], base: i64, r: i64, n_sb: i64, s_lut: const u32[:], row_gs: distinct u32[:]) {
    for sb in 0..n_sb {
        let boff = base + (r * n_sb + sb) * 58;
        let g_lo: u32 = raw[boff + 52] | ((raw[boff + 53] as u32) << 8);
        let g_hi: u32 = raw[boff + 54] | ((raw[boff + 55] as u32) << 8);
        let s0_f16: u32 = s_lut[raw[boff + 56]];
        let s1_f16: u32 = s_lut[raw[boff + 57]];
        row_gs[sb * 2] = g_lo | (s0_f16 << 16);
        row_gs[sb * 2 + 1] = g_hi | (s1_f16 << 16);
    }
}

fn puli_upload_tq1g_layer(
    raw: const u8[:], gm: const GgufModel&, name: const u8[:],
    b_q5: i64, b_gs: i64, layer: i64, s_lut: const u32[:],
    s_q5: distinct u32[>..]&, s_gs: distinct u32[>..]&
) {
    let tid = gguf_find_tensor(raw, gm, name);
    if tid < 0 { return; }
    let t = gm.tensors[tid];
    let K = t.dim0;
    let N = t.dim1;
    let n_sb = K / 256;
    let n_halves = n_sb * 2;
    let n_grp5 = (N + 4) / 5;
    s_q5.resize(n_grp5 * n_sb * 64, 0);
    s_gs.resize(N * n_halves, 0);
    let base = gm.data_base + t.data_off;
    par for grp in 0..n_grp5 {
        puli_pack_grp5_tq1g(raw, base, grp, N, n_sb, s_q5.chunk(grp, n_grp5));
    }
    par for r in 0..N {
        puli_pack_gs_row(raw, base, r, n_sb, s_lut, s_gs.chunk(r, N));
    }
    vk_upload_u32_at(b_q5, layer * n_grp5 * n_sb * 256, s_q5);
    vk_upload_u32_at(b_gs, layer * N * n_halves * 4, s_gs);
}

fn puli_upload_q8_0_layer(
    raw: const u8[:], gm: const GgufModel&, name: const u8[:],
    b_q8: i64, b_sc: i64, layer: i64,
    s_q8: u32[>..]&, s_sc: u32[>..]&
) {
    let tid = gguf_find_tensor(raw, gm, name);
    if tid < 0 { return; }
    let t = gm.tensors[tid];
    let K = t.dim0;
    let N = t.dim1;
    let n_grps = K / 32;
    let n_pairs = n_grps / 2;
    s_q8.resize(N * n_grps * 8, 0);
    s_sc.resize(N * n_pairs, 0);
    let base = gm.data_base + t.data_off;
    for r in 0..N {
        let rb_q = r * n_grps * 8;
        let rb_s = r * n_pairs;
        for g in 0..n_grps {
            let boff = base + (r * n_grps + g) * 34;
            let d16: u32 = raw[boff] | ((raw[boff + 1] as u32) << 8);
            if (g & 1) == 0 {
                s_sc[rb_s + (g >> 1)] = d16;
            } else {
                s_sc[rb_s + (g >> 1)] = s_sc[rb_s + (g >> 1)] | (d16 << 16);
            }
            let oq = rb_q + g * 8;
            for w in 0..8 {
                s_q8[oq + w] = rd_u32(raw, boff + 2 + w * 4) as u32;
            }
        }
    }
    vk_upload_u32_at(b_q8, layer * N * n_grps * 32, s_q8);
    vk_upload_u32_at(b_sc, layer * N * n_pairs * 4, s_sc);
}

fn puli_upload_q4_1_streamed(
    raw: const u8[:], gm: const GgufModel&, name: const u8[:],
    b_q4: i64, b_dm: i64
) {
    let tid = gguf_find_tensor(raw, gm, name);
    if tid < 0 { return; }
    let t = gm.tensors[tid];
    let K = t.dim0;
    let N = t.dim1;
    let n_grps = K / 32;
    let base = gm.data_base + t.data_off;
    let chunk_rows: i64 = 4096;
    var s_q4: u32[>..] = [];
    var s_dm: u32[>..] = [];
    var r0: i64 = 0;
    while r0 < N {
        var nr = chunk_rows;
        if r0 + nr > N { nr = N - r0; }
        s_q4.resize(nr * n_grps * 4, 0);
        s_dm.resize(nr * n_grps, 0);
        for ri in 0..nr {
            let r = r0 + ri;
            let o_q = ri * n_grps * 4;
            let o_d = ri * n_grps;
            for g in 0..n_grps {
                let boff = base + (r * n_grps + g) * 20;
                s_dm[o_d + g] = rd_u32(raw, boff) as u32;
                s_q4[o_q + g * 4 + 0] = rd_u32(raw, boff + 4) as u32;
                s_q4[o_q + g * 4 + 1] = rd_u32(raw, boff + 8) as u32;
                s_q4[o_q + g * 4 + 2] = rd_u32(raw, boff + 12) as u32;
                s_q4[o_q + g * 4 + 3] = rd_u32(raw, boff + 16) as u32;
            }
        }
        vk_upload_u32_at(b_q4, r0 * n_grps * 16, s_q4);
        vk_upload_u32_at(b_dm, r0 * n_grps * 4, s_dm);
        r0 = r0 + nr;
    }
}

fn run_puli_gpu(
    raw: const u8[:], gm: const GgufModel&,
    user_prompt: const u8[:], has_prompt: bool,
    n_gen_in: i64, max_seq_in: i64, do_profile: bool, batch_in: i64,
    dflash_path: const u8[:], has_dflash: bool,
    serve_port: i64
) {
    let B = if has_dflash {
        if batch_in == 8 { 8 } else { 4 }
    } else if batch_in == 8 { 8 } else if batch_in == 4 { 4 } else { 1 };
    let kv_seqs = if has_dflash { 1 } else { B };
    let t0 = clock_ns();
    if vk_init() != 0 {
        print("llama.goose: vk_init failed");
        goose_exit_failure();
    }
    vk_print_device();

    let L = gm.n_layers;
    let C = gm.n_embd;
    let H_ff = gm.n_ff;
    let H = gm.n_head;
    let KV_H = gm.n_head_kv;
    let d_h = if gm.head_dim > 0 { gm.head_dim } else { 128 };
    let n_q = H * d_h;
    let kv_dim = KV_H * d_h;
    let V = gm.vocab_size;
    let default_max_seq: i64 = if kv_seqs == 1 { 16384 } else { 4096 };
    let max_seq: i64 = if max_seq_in >= 512 { max_seq_in } else { default_max_seq };

    if d_h != 128 || (C % 512) != 0 || (n_q % 512) != 0 || (H_ff % 512) != 0 || (kv_dim % 2) != 0 {
        print("llama.goose [Puli 1.5]: unsupported dimensions (requires d_h=128 and C/n_q/H_ff multiples of 512)");
        goose_exit_failure();
    }
    let tid_q0 = gguf_find_tensor(raw, gm, "blk.0.attn_q.weight");
    let tid_q0_in = gguf_find_tensor(raw, gm, "blk.0.attn_q.in_scale");
    if tid_q0 < 0 || tid_q0_in < 0 || gm.tensors[tid_q0].ggml_type != 144 {
        print("llama.goose [Puli 1.5]: only rotated TQ1_G (ggml_type=144) muse-glimmer GGUFs are supported");
        goose_exit_failure();
    }

    let h_c = C / 128;
    let h_q = n_q / 128;
    let h_ff = H_ff / 128;
    let grps_c = C / 32;
    let g5_q = (n_q + 4) / 5;
    let g5_c = (C + 4) / 5;
    let g5_ff = (H_ff + 4) / 5;

    // 1. Allocate GPU weight buffers (~7.7 GB VRAM total — 5-output-rows-per-byte 1.60 bpw!)
    let b_emb_q4 = vk_buf_create(V * grps_c * 16);
    let b_emb_dm = vk_buf_create(V * grps_c * 4);
    let b_emb_in = vk_buf_create(C * 4);
    let b_out_q4 = vk_buf_create(V * grps_c * 16);
    let b_out_dm = vk_buf_create(V * grps_c * 4);
    let b_out_in = vk_buf_create(C * 4);
    let b_out_norm = vk_buf_create(C * 4);

    let b_attn_norm = vk_buf_create(L * C * 4);
    let b_post_att = vk_buf_create(L * C * 4);
    let b_ffn_norm = vk_buf_create(L * C * 4);
    let b_post_ffn = vk_buf_create(L * C * 4);
    let b_qk_norm = vk_buf_create(L * 256 * 4);

    let b_wq_q2 = vk_buf_create(L * g5_q * C);
    let b_wq_gs = vk_buf_create(L * n_q * h_c * 4);
    let b_wq_in = vk_buf_create(L * C * 4);
    let b_wq_out = vk_buf_create(L * n_q * 4);

    let b_wg_q2 = vk_buf_create(L * g5_q * C);
    let b_wg_gs = vk_buf_create(L * n_q * h_c * 4);
    let b_wg_in = vk_buf_create(L * C * 4);
    let b_wg_out = vk_buf_create(L * n_q * 4);

    let b_wk_q8 = vk_buf_create(L * kv_dim * grps_c * 32);
    let b_wk_sc = vk_buf_create(L * kv_dim * (grps_c / 2) * 4);
    let b_wk_in = vk_buf_create(L * C * 4);

    let b_wv_q8 = vk_buf_create(L * kv_dim * grps_c * 32);
    let b_wv_sc = vk_buf_create(L * kv_dim * (grps_c / 2) * 4);
    let b_wv_in = vk_buf_create(L * C * 4);

    let b_wo_q2 = vk_buf_create(L * g5_c * n_q);
    let b_wo_gs = vk_buf_create(L * C * h_q * 4);
    let b_wo_in = vk_buf_create(L * n_q * 4);
    let b_wo_out = vk_buf_create(L * C * 4);

    let b_fg_q2 = vk_buf_create(L * g5_ff * C);
    let b_fg_gs = vk_buf_create(L * H_ff * h_c * 4);
    let b_fg_in = vk_buf_create(L * C * 4);
    let b_fg_out = vk_buf_create(L * H_ff * 4);

    let b_fu_q2 = vk_buf_create(L * g5_ff * C);
    let b_fu_gs = vk_buf_create(L * H_ff * h_c * 4);
    let b_fu_in = vk_buf_create(L * C * 4);
    let b_fu_out = vk_buf_create(L * H_ff * 4);

    let b_fd_q2 = vk_buf_create(L * g5_c * H_ff);
    let b_fd_gs = vk_buf_create(L * C * h_ff * 4);
    let b_fd_in = vk_buf_create(L * H_ff * 4);
    let b_fd_out = vk_buf_create(L * C * 4);

    if b_emb_q4 < 0 || b_out_q4 < 0 || b_wq_q2 < 0 || b_wg_q2 < 0 || b_wo_q2 < 0 || b_fg_q2 < 0 || b_fu_q2 < 0 || b_fd_q2 < 0 || b_fd_out < 0 {
        print("llama.goose [Puli 1.5]: Vulkan VRAM allocation failed (~9.0 GB VRAM required)");
        goose_exit_failure();
    }

    // Precompute 256-entry FP16 scale LUT: exp2((s - 128) / 24)
    var s_lut: u32[256] = [0; 256];
    for si in 0..256 {
        let sv = pow(2.0, (si - 128) / 24.0) as f32;
        s_lut[si] = puli_f32_to_f16(sv);
    }

    // 2. Stream all weights straight from GGUF buffer to VRAM (~40 MB scratch RAM, 16T parallel unpack!)
    var tmp_f: f32[>..] = [];
    var s_q2: u32[>..] = [];
    var s_gs: u32[>..] = [];
    var tname: u8[>..] = [];

    puli_upload_q4_1_streamed(raw, gm, "token_embd.weight", b_emb_q4, b_emb_dm);
    puli_upload_f32_tensor_at(raw, gm, "token_embd.in_scale", b_emb_in, 0, tmp_f);
    puli_upload_q4_1_streamed(raw, gm, "output.weight", b_out_q4, b_out_dm);
    puli_upload_f32_tensor_at(raw, gm, "output.in_scale", b_out_in, 0, tmp_f);
    puli_upload_f32_tensor_at(raw, gm, "output_norm.weight", b_out_norm, 0, tmp_f);

    for l in 0..L {
        puli_tname(tname, l, "attn_norm.weight"); puli_upload_f32_tensor_at(raw, gm, tname, b_attn_norm, l * C, tmp_f);
        puli_tname(tname, l, "post_attention_norm.weight"); puli_upload_f32_tensor_at(raw, gm, tname, b_post_att, l * C, tmp_f);
        puli_tname(tname, l, "ffn_norm.weight"); puli_upload_f32_tensor_at(raw, gm, tname, b_ffn_norm, l * C, tmp_f);
        puli_tname(tname, l, "post_ffw_norm.weight"); puli_upload_f32_tensor_at(raw, gm, tname, b_post_ffn, l * C, tmp_f);
        puli_tname(tname, l, "attn_q_norm.weight"); puli_upload_f32_tensor_at(raw, gm, tname, b_qk_norm, l * 256, tmp_f);
        puli_tname(tname, l, "attn_k_norm.weight"); puli_upload_f32_tensor_at(raw, gm, tname, b_qk_norm, l * 256 + 128, tmp_f);

        puli_tname(tname, l, "attn_q.weight"); puli_upload_tq1g_layer(raw, gm, tname, b_wq_q2, b_wq_gs, l, s_lut, s_q2, s_gs);
        puli_tname(tname, l, "attn_q.in_scale"); puli_upload_f32_tensor_at(raw, gm, tname, b_wq_in, l * C, tmp_f);
        puli_tname(tname, l, "attn_q.out_scale"); puli_upload_f32_tensor_at(raw, gm, tname, b_wq_out, l * n_q, tmp_f);

        puli_tname(tname, l, "attn_gate.weight"); puli_upload_tq1g_layer(raw, gm, tname, b_wg_q2, b_wg_gs, l, s_lut, s_q2, s_gs);
        puli_tname(tname, l, "attn_gate.in_scale"); puli_upload_f32_tensor_at(raw, gm, tname, b_wg_in, l * C, tmp_f);
        puli_tname(tname, l, "attn_gate.out_scale"); puli_upload_f32_tensor_at(raw, gm, tname, b_wg_out, l * n_q, tmp_f);

        puli_tname(tname, l, "attn_k.weight"); puli_upload_q8_0_layer(raw, gm, tname, b_wk_q8, b_wk_sc, l, s_q2, s_gs);
        puli_tname(tname, l, "attn_k.in_scale"); puli_upload_f32_tensor_at(raw, gm, tname, b_wk_in, l * C, tmp_f);

        puli_tname(tname, l, "attn_v.weight"); puli_upload_q8_0_layer(raw, gm, tname, b_wv_q8, b_wv_sc, l, s_q2, s_gs);
        puli_tname(tname, l, "attn_v.in_scale"); puli_upload_f32_tensor_at(raw, gm, tname, b_wv_in, l * C, tmp_f);

        puli_tname(tname, l, "attn_output.weight"); puli_upload_tq1g_layer(raw, gm, tname, b_wo_q2, b_wo_gs, l, s_lut, s_q2, s_gs);
        puli_tname(tname, l, "attn_output.in_scale"); puli_upload_f32_tensor_at(raw, gm, tname, b_wo_in, l * n_q, tmp_f);
        puli_tname(tname, l, "attn_output.out_scale"); puli_upload_f32_tensor_at(raw, gm, tname, b_wo_out, l * C, tmp_f);

        puli_tname(tname, l, "ffn_gate.weight"); puli_upload_tq1g_layer(raw, gm, tname, b_fg_q2, b_fg_gs, l, s_lut, s_q2, s_gs);
        puli_tname(tname, l, "ffn_gate.in_scale"); puli_upload_f32_tensor_at(raw, gm, tname, b_fg_in, l * C, tmp_f);
        puli_tname(tname, l, "ffn_gate.out_scale"); puli_upload_f32_tensor_at(raw, gm, tname, b_fg_out, l * H_ff, tmp_f);

        puli_tname(tname, l, "ffn_up.weight"); puli_upload_tq1g_layer(raw, gm, tname, b_fu_q2, b_fu_gs, l, s_lut, s_q2, s_gs);
        puli_tname(tname, l, "ffn_up.in_scale"); puli_upload_f32_tensor_at(raw, gm, tname, b_fu_in, l * C, tmp_f);
        puli_tname(tname, l, "ffn_up.out_scale"); puli_upload_f32_tensor_at(raw, gm, tname, b_fu_out, l * H_ff, tmp_f);

        puli_tname(tname, l, "ffn_down.weight"); puli_upload_tq1g_layer(raw, gm, tname, b_fd_q2, b_fd_gs, l, s_lut, s_q2, s_gs);
        puli_tname(tname, l, "ffn_down.in_scale"); puli_upload_f32_tensor_at(raw, gm, tname, b_fd_in, l * H_ff, tmp_f);
        puli_tname(tname, l, "ffn_down.out_scale"); puli_upload_f32_tensor_at(raw, gm, tname, b_fd_out, l * C, tmp_f);
    }

    let load_ms = (clock_ns() - t0) / 1000000.0;
    var lmsg: u8[>..] = [];
    format(lmsg, "llama.goose [Puli 1.5 TQ1_G]: streamed ", raw.len / 1048576, " MB (", L, "L, C=", C, ", H=", H, "/", KV_H, ", d_h=", d_h, ", H_ff=", H_ff, ", V=", V, ") to VRAM in ");
    format_flt(lmsg, load_ms, 1);
    format(lmsg, " ms");
    print(lmsg);

    // 3. RoPE cos/sin table + KV cache + activations
    var cossin: f32[>..] = []; cossin.resize(max_seq * d_h, 0.0);
    let half_d = d_h / 2;
    for pos in 0..max_seq {
        for d in 0..half_d {
            let freq = 1.0 / pow(gm.rope_theta, (2 * d) / (d_h as f64));
            let ang = pos * freq;
            cossin[pos * d_h + d] = cos(ang) as f32;
            cossin[pos * d_h + half_d + d] = sin(ang) as f32;
        }
    }
    let b_cossin = vk_buf_create(cossin.len * 4); vk_upload_f32(b_cossin, cossin);
    let b_k_cache = vk_buf_create(kv_seqs * L * max_seq * (kv_dim / 2) * 4);
    let b_v_cache = vk_buf_create(kv_seqs * L * max_seq * (kv_dim / 2) * 4);
    let b_eps = vk_buf_create(4); vk_upload_f32(b_eps, [gm.rms_eps]);

    var prompt: u32[>..] = [];
    if has_prompt {
        gguf_encode_prompt(raw, gm, user_prompt, prompt);
        if prompt.len == 0 { prompt.push(gm.bos_id as u32); }
    } else {
        gguf_encode_prompt(raw, gm, "<|begin_of_text|><|start|>user<|message|>Explain how gravity works in two sentences.<|eot|><|start|>assistant<|message|>", prompt);
    }
    var n_gen = n_gen_in;
    if prompt.len + 16 > max_seq {
        print("llama.goose [Puli 1.5]: prompt exceeds max_seq");
        goose_exit_failure();
    }
    if prompt.len + n_gen + 8 >= max_seq { n_gen = max_seq - prompt.len - 8; }
    if n_gen <= 0 {
        print("llama.goose [Puli 1.5]: n_gen must be positive");
        goose_exit_failure();
    }
    var pmsg: u8[>..] = [];
    format(pmsg, "llama.goose [Puli 1.5]: encoded prompt (", prompt.len, " tokens, merges=", gm.merge_off.len, ")");
    print(pmsg);

    let gen_stride: i64 = n_gen + 24;
    let b_x_tmp = vk_buf_create(B * C * 4);
    let b_x = vk_buf_create(B * C * 4);
    let b_xn = vk_buf_create(B * C * 4);
    let b_delta = vk_buf_create(B * C * 4);
    let b_x_q8 = vk_buf_create(B * (C / 4) * 4);
    let b_x_db = vk_buf_create(B * (C / 8) * 4);
    let b_xk_q8 = vk_buf_create(B * (C / 4) * 4);
    let b_xk_db = vk_buf_create(B * (C / 8) * 4);
    let b_xv_q8 = vk_buf_create(B * (C / 4) * 4);
    let b_xv_db = vk_buf_create(B * (C / 8) * 4);
    let b_xg_q8 = vk_buf_create(B * (C / 4) * 4);
    let b_xg_db = vk_buf_create(B * (C / 8) * 4);
    let b_q = vk_buf_create(B * n_q * 4);
    let b_k = vk_buf_create(B * kv_dim * 4);
    let b_v = vk_buf_create(B * kv_dim * 4);
    let b_gate = vk_buf_create(B * n_q * 4);
    let b_att = vk_buf_create(B * n_q * 4);
    let b_att_q8 = vk_buf_create(B * (n_q / 4) * 4);
    let b_att_db = vk_buf_create(B * (n_q / 8) * 4);
    let b_fg = vk_buf_create(B * H_ff * 4);
    let b_fu = vk_buf_create(B * H_ff * 4);
    let b_h_q8 = vk_buf_create(B * (H_ff / 4) * 4);
    let b_h_db = vk_buf_create(B * (H_ff / 8) * 4);
    let b_logits = vk_buf_create(B * V * 4);
    let b_pval = vk_buf_create(B * 64 * 4);
    let b_pidx = vk_buf_create(B * 64 * 4);
    let b_tok_cfg = if has_dflash { vk_buf_create_host(11 * 4) } else { vk_buf_create(11 * 4) };
    let b_pos_buf = if has_dflash { vk_buf_create_host(16) } else { vk_buf_create(16) };
    let b_gen_ids = if has_dflash { vk_buf_create_host(B * gen_stride * 4) } else { vk_buf_create(B * gen_stride * 4) };
    if b_k_cache < 0 || b_v_cache < 0 || b_logits < 0 || b_gen_ids < 0 {
        print("llama.goose [Puli 1.5]: Vulkan activation/KV allocation failed");
        goose_exit_failure();
    }

    // 4. Build pipelines
    let p_embed = vk_pipe_create(SHADER_PULI_EMBED_Q4_1_FWHT, 4, 1);
    vk_pipe_bind(p_embed, [b_emb_q4, b_emb_dm, b_emb_in, b_tok_cfg], [b_x_tmp]);

    let c_emb_n = puli_u32_3(C as u32, 0, 0);
    let p_emb_norm = vk_pipe_create(SHADER_PULI_RMSNORM, 4, 1);
    vk_pipe_bind(p_emb_norm, [b_x_tmp, b_out_norm, b_eps, c_emb_n], [b_x]);

    let c_natt0 = puli_u32_3(C as u32, 0, 1);
    let p_natt0 = vk_pipe_create(SHADER_PULI_RMSNORM, 4, 1);
    vk_pipe_bind(p_natt0, [b_x, b_attn_norm, b_eps, c_natt0], [b_xn]);

    var p_q_fwht: i64[>..] = []; p_q_fwht.resize(L, 0);
    var p_q: i64[>..] = []; p_q.resize(L, 0);
    var p_k_fwht: i64[>..] = []; p_k_fwht.resize(L, 0);
    var p_k: i64[>..] = []; p_k.resize(L, 0);
    var p_v_fwht: i64[>..] = []; p_v_fwht.resize(L, 0);
    var p_v: i64[>..] = []; p_v.resize(L, 0);
    var p_g_fwht: i64[>..] = []; p_g_fwht.resize(L, 0);
    var p_g: i64[>..] = []; p_g.resize(L, 0);
    var p_attn: i64[>..] = []; p_attn.resize(L, 0);
    var p_kv_ver: i64[>..] = []; p_kv_ver.resize(L, 0);
    var p_q_ver: i64[>..] = []; p_q_ver.resize(L, 0);
    var p_save_feat: i64[5] = [0; 5];
    var p_o_fwht: i64[>..] = []; p_o_fwht.resize(L, 0);
    var p_o: i64[>..] = []; p_o.resize(L, 0);
    var p_post_att: i64[>..] = []; p_post_att.resize(L, 0);
    var p_fg_fwht: i64[>..] = []; p_fg_fwht.resize(L, 0);
    var p_fg: i64[>..] = []; p_fg.resize(L, 0);
    var p_fu_fwht: i64[>..] = []; p_fu_fwht.resize(L, 0);
    var p_fu: i64[>..] = []; p_fu.resize(L, 0);
    var p_swi_fwht: i64[>..] = []; p_swi_fwht.resize(L, 0);
    var p_dn: i64[>..] = []; p_dn.resize(L, 0);
    var p_post_ffn: i64[>..] = []; p_post_ffn.resize(L, 0);

    let lm_wgs = if B > 1 { (V + 3) / 4 } else { (V + 7) / 8 };

    for l in 0..L {
        let lu = l as u32;
        let c_in_c = puli_u32_2((l * C) as u32, C as u32);
        let c_in_q = puli_u32_2((l * n_q) as u32, n_q as u32);
        let c_in_ff = puli_u32_2((l * H_ff) as u32, H_ff as u32);

        p_q_fwht[l] = vk_pipe_create(SHADER_PULI_SCALE_FWHT_Q8, 3, 2);
        vk_pipe_bind(p_q_fwht[l], [b_xn, b_wq_in, c_in_c], [b_x_q8, b_x_db]);
        let c_q = puli_u32_5(h_c as u32, n_q as u32, (l * g5_q * h_c * 8) as u32, (l * n_q * h_c) as u32, (l * n_q) as u32);
        p_q[l] = puli_pipe_tq1g(B);
        vk_pipe_bind(p_q[l], [b_x_q8, b_x_db, b_wq_q2, b_wq_gs, b_wq_out, c_q], [b_q]);

        p_k_fwht[l] = vk_pipe_create(SHADER_PULI_SCALE_FWHT_Q8, 3, 2);
        vk_pipe_bind(p_k_fwht[l], [b_xn, b_wk_in, c_in_c], [b_xk_q8, b_xk_db]);
        let c_kv = puli_u32_4(grps_c as u32, kv_dim as u32, (l * kv_dim * grps_c * 2) as u32, (l * kv_dim * (grps_c / 2)) as u32);
        p_k[l] = puli_pipe_q8(B);
        vk_pipe_bind(p_k[l], [b_xk_q8, b_xk_db, b_wk_q8, b_wk_sc, c_kv], [b_k]);

        p_v_fwht[l] = vk_pipe_create(SHADER_PULI_SCALE_FWHT_Q8, 3, 2);
        vk_pipe_bind(p_v_fwht[l], [b_xn, b_wv_in, c_in_c], [b_xv_q8, b_xv_db]);
        p_v[l] = puli_pipe_q8(B);
        vk_pipe_bind(p_v[l], [b_xv_q8, b_xv_db, b_wv_q8, b_wv_sc, c_kv], [b_v]);

        p_g_fwht[l] = vk_pipe_create(SHADER_PULI_SCALE_FWHT_Q8, 3, 2);
        vk_pipe_bind(p_g_fwht[l], [b_xn, b_wg_in, c_in_c], [b_xg_q8, b_xg_db]);
        p_g[l] = puli_pipe_tq1g(B);
        vk_pipe_bind(p_g[l], [b_xg_q8, b_xg_db, b_wg_q2, b_wg_gs, b_wg_out, c_q], [b_gate]);

        let use_rope: u32 = if (l % 4) != 3 { 1 } else { 0 };
        let c_att = puli_u32_7(lu, H as u32, KV_H as u32, d_h as u32, max_seq as u32, use_rope, L as u32);
        if has_dflash {
            p_kv_ver[l] = vk_pipe_create(SHADER_PULI_KV_WRITE_VERIFY, 6, 2);
            vk_pipe_bind(p_kv_ver[l], [b_k, b_v, b_qk_norm, b_cossin, c_att, b_pos_buf], [b_k_cache, b_v_cache]);
            p_q_ver[l] = vk_pipe_create(SHADER_PULI_Q_ROPE_GQA_GATE_VERIFY, 8, 1);
            vk_pipe_bind(p_q_ver[l], [b_q, b_gate, b_qk_norm, b_cossin, c_att, b_pos_buf, b_k_cache, b_v_cache], [b_att]);
        } else {
            p_attn[l] = vk_pipe_create(SHADER_PULI_QK_ROPE_GQA_GATE, 10, 3);
            vk_pipe_bind(p_attn[l], [b_q, b_k, b_v, b_gate, b_qk_norm, b_cossin, c_att, b_pos_buf, b_k_cache, b_v_cache], [b_k_cache, b_v_cache, b_att]);
        }

        p_o_fwht[l] = vk_pipe_create(SHADER_PULI_SCALE_FWHT_Q8, 3, 2);
        vk_pipe_bind(p_o_fwht[l], [b_att, b_wo_in, c_in_q], [b_att_q8, b_att_db]);
        let c_o = puli_u32_5(h_q as u32, C as u32, (l * g5_c * h_q * 8) as u32, (l * C * h_q) as u32, (l * C) as u32);
        p_o[l] = puli_pipe_tq1g(B);
        vk_pipe_bind(p_o[l], [b_att_q8, b_att_db, b_wo_q2, b_wo_gs, b_wo_out, c_o], [b_delta]);

        let c_pa = puli_u32_3(C as u32, (l * C) as u32, (l * C) as u32);
        p_post_att[l] = vk_pipe_create(SHADER_PULI_POSTNORM_RES_PRENORM, 4, 2);
        vk_pipe_bind(p_post_att[l], [b_delta, b_post_att, b_ffn_norm, c_pa], [b_x, b_xn]);

        p_fg_fwht[l] = vk_pipe_create(SHADER_PULI_SCALE_FWHT_Q8, 3, 2);
        vk_pipe_bind(p_fg_fwht[l], [b_xn, b_fg_in, c_in_c], [b_x_q8, b_x_db]);
        let c_ff = puli_u32_5(h_c as u32, H_ff as u32, (l * g5_ff * h_c * 8) as u32, (l * H_ff * h_c) as u32, (l * H_ff) as u32);
        p_fg[l] = puli_pipe_tq1g(B);
        vk_pipe_bind(p_fg[l], [b_x_q8, b_x_db, b_fg_q2, b_fg_gs, b_fg_out, c_ff], [b_fg]);

        p_fu_fwht[l] = vk_pipe_create(SHADER_PULI_SCALE_FWHT_Q8, 3, 2);
        vk_pipe_bind(p_fu_fwht[l], [b_xn, b_fu_in, c_in_c], [b_xk_q8, b_xk_db]);
        p_fu[l] = puli_pipe_tq1g(B);
        vk_pipe_bind(p_fu[l], [b_xk_q8, b_xk_db, b_fu_q2, b_fu_gs, b_fu_out, c_ff], [b_fu]);

        p_swi_fwht[l] = vk_pipe_create(SHADER_PULI_SWIGLU_FWHT_Q8, 4, 2);
        vk_pipe_bind(p_swi_fwht[l], [b_fg, b_fu, b_fd_in, c_in_ff], [b_h_q8, b_h_db]);

        let c_dn = puli_u32_5(h_ff as u32, C as u32, (l * g5_c * h_ff * 8) as u32, (l * C * h_ff) as u32, (l * C) as u32);
        p_dn[l] = puli_pipe_tq1g(B);
        vk_pipe_bind(p_dn[l], [b_h_q8, b_h_db, b_fd_q2, b_fd_gs, b_fd_out, c_dn], [b_delta]);

        if l + 1 < L {
            let c_pf = puli_u32_3(C as u32, (l * C) as u32, ((l + 1) * C) as u32);
            p_post_ffn[l] = vk_pipe_create(SHADER_PULI_POSTNORM_RES_PRENORM, 4, 2);
            vk_pipe_bind(p_post_ffn[l], [b_delta, b_post_ffn, b_attn_norm, c_pf], [b_x, b_xn]);
        } else {
            let c_pf = puli_u32_3(C as u32, (l * C) as u32, 0);
            p_post_ffn[l] = vk_pipe_create(SHADER_PULI_POSTNORM_RES_PRENORM, 4, 2);
            vk_pipe_bind(p_post_ffn[l], [b_delta, b_post_ffn, b_out_norm, c_pf], [b_x, b_xn]);
        }
    }

    let c_lm_in = puli_u32_2(0, C as u32);
    let p_lm_fwht = vk_pipe_create(SHADER_PULI_SCALE_FWHT_Q8, 3, 2);
    vk_pipe_bind(p_lm_fwht, [b_xn, b_out_in, c_lm_in], [b_x_q8, b_x_db]);

    let c_lm = puli_u32_2(grps_c as u32, V as u32);
    let p_lm = puli_pipe_q4_1(B);
    vk_pipe_bind(p_lm, [b_x_q8, b_x_db, b_out_q4, b_out_dm, c_lm], [b_logits]);

    let c_arg = puli_u32_1(V as u32);
    let p_arg1 = vk_pipe_create(SHADER_PULI_ARGMAX_P1_B, 2, 2);
    vk_pipe_bind(p_arg1, [b_logits, c_arg], [b_pval, b_pidx]);
    let p_arg2 = vk_pipe_create(SHADER_PULI_ARGMAX_P2_B, 2, 3);
    vk_pipe_bind(p_arg2, [b_pval, b_pidx], [b_tok_cfg, b_pos_buf, b_gen_ids]);

    let c_wgs = C / 512;
    let q_wgs = n_q / 512;
    let ff_wgs = H_ff / 512;
    let tq_q_wgs = (g5_q + 1) / 2;
    let tq_c_wgs = (g5_c + 1) / 2;
    let tq_ff_wgs = (g5_ff + 1) / 2;
    let tq_y = if B == 8 { 2 } else { 1 };
    let chunk_toks: i64 = 4;
    let n_chunks = (n_gen + chunk_toks - 1) / chunk_toks;
    let timed_toks = n_chunks * chunk_toks;

    var tok_in: u32[11] = [prompt[0], prompt[0], prompt[0], prompt[0], prompt[0], prompt[0], prompt[0], prompt[0], C as u32, gen_stride as u32, B as u32];
    var pos_in: u32[4] = [0, 1, 0, 0];
    var gen_ids: u32[>..] = []; gen_ids.resize(B * gen_stride, 0);

    if has_dflash {
        var df_raw: u8[>..] = [];
        var df = DFlash2State {
            n_layers: 0, C: 0, H: 0, KV_H: 0, d_h: 0, n_q: 0, kv_dim: 0, H_ff: 0, V: 0,
            B: 0, B_tiles: 0, max_seq: 0, mask_tok: 201818,
            has_selector: false, pred_cb_base: 0, succ_cb_base: 0, bf16_lut: [],
            b_tok_cfg: -1, b_dyn_inj: -1, b_dyn_drf: -1, b_top16_val: -1, b_top16_idx: -1, b_sel_gate: -1, b_feats: -1,
            p_feat_q8: -1, p_fc: -1, p_hid_norm: -1,
            p_inj_k: [-1; 5], p_inj_v: [-1; 5], p_inj_kv: [-1; 5],
            p_embed: -1, p_in_norm: [-1; 5], p_att_cproj: [-1; 5], p_att_cin: [-1; 5],
            p_q: [-1; 5], p_k: [-1; 5], p_v: [-1; 5], p_kv_prep: [-1; 5], p_attn: [-1; 5],
            p_att_q8: [-1; 5], p_o: [-1; 5], p_att_cout: [-1; 5], p_post_norm: [-1; 5],
            p_mlp_cproj: [-1; 5], p_mlp_cin: [-1; 5], p_fg: [-1; 5], p_fu: [-1; 5],
            p_swi_q8: [-1; 5], p_dn: [-1; 5], p_mlp_cout: [-1; 5],
            p_final_norm: -1, p_sel_gate: -1, p_lm_fwht: -1, p_lm: -1, p_topk1: -1, p_topk2: -1,
        };
        if !df2_init(df, df_raw, dflash_path, B, C, V, max_seq, b_emb_q4, b_emb_dm, b_emb_in, b_out_q4, b_out_dm, b_out_in, b_cossin, b_logits) {
            return;
        }
        for tap in 0..5 {
            let c_sf = puli_u32_2(C as u32, tap as u32);
            p_save_feat[tap] = vk_pipe_create(SHADER_PULI_SAVE_TARGET_FEAT, 2, 1);
            vk_pipe_bind(p_save_feat[tap], [b_x, c_sf], [df.b_feats]);
        }
        let sf_wgs = (C + 255) / 256;

        // Warmup GPU clocks
        tok_in[9] = 1;
        tok_in[10] = B as u32;
        vk_upload_u32(b_tok_cfg, tok_in);
        vk_upload_u32(b_pos_buf, pos_in);
        vk_cmd_begin_reusable();
        vk_cmd_dispatch(p_embed, c_wgs, B, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_emb_norm, 1, B, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_natt0, 1, B, 1); vk_cmd_barrier();
        for l in 0..L {
            vk_cmd_dispatch(p_q_fwht[l], c_wgs, B, 1);
            vk_cmd_dispatch(p_k_fwht[l], c_wgs, B, 1);
            vk_cmd_dispatch(p_v_fwht[l], c_wgs, B, 1);
            vk_cmd_dispatch(p_g_fwht[l], c_wgs, B, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_q[l], tq_q_wgs, tq_y, 1);
            vk_cmd_dispatch(p_k[l], (kv_dim + 1) / 2, 1, 1);
            vk_cmd_dispatch(p_v[l], (kv_dim + 1) / 2, 1, 1);
            vk_cmd_dispatch(p_g[l], tq_q_wgs, tq_y, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_kv_ver[l], KV_H, B, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_q_ver[l], H, B, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_o_fwht[l], q_wgs, B, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_o[l], tq_c_wgs, tq_y, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_post_att[l], 1, B, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_fg_fwht[l], c_wgs, B, 1);
            vk_cmd_dispatch(p_fu_fwht[l], c_wgs, B, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_fg[l], tq_ff_wgs, tq_y, 1);
            vk_cmd_dispatch(p_fu[l], tq_ff_wgs, tq_y, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_swi_fwht[l], ff_wgs, B, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_dn[l], tq_c_wgs, tq_y, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_post_ffn[l], 1, B, 1); vk_cmd_barrier();
        }
        vk_cmd_end();
        for _ in 0..3 { vk_cmd_resubmit_timed(); }

        // Prefill prompt tokens (capture 5 target layer features + inject into DFlash-2 KV cache)
        var pos: u32 = 0;
        var ver_ids: u32[>..] = []; ver_ids.resize(8, 0);
        var df_ids: u32[>..] = []; df_ids.resize(8, 0);
        for i in 0..prompt.len {
            for b in 0..8 { tok_in[b] = prompt[i]; }
            tok_in[9] = 1;
            tok_in[10] = 1;
            pos_in[0] = pos; pos_in[1] = pos + 1; pos_in[2] = 0; pos_in[3] = 0;
            vk_upload_u32(b_tok_cfg, tok_in);
            vk_upload_u32(b_pos_buf, pos_in);
            vk_upload_u32(df.b_dyn_inj, [pos, 1]);
            vk_cmd_begin_reusable();
            vk_cmd_dispatch(p_embed, c_wgs, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_emb_norm, 1, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_natt0, 1, 1, 1); vk_cmd_barrier();
            for l in 0..L {
                vk_cmd_dispatch(p_q_fwht[l], c_wgs, 1, 1);
                vk_cmd_dispatch(p_k_fwht[l], c_wgs, 1, 1);
                vk_cmd_dispatch(p_v_fwht[l], c_wgs, 1, 1);
                vk_cmd_dispatch(p_g_fwht[l], c_wgs, 1, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p_q[l], tq_q_wgs, tq_y, 1);
                vk_cmd_dispatch(p_k[l], (kv_dim + 1) / 2, 1, 1);
                vk_cmd_dispatch(p_v[l], (kv_dim + 1) / 2, 1, 1);
                vk_cmd_dispatch(p_g[l], tq_q_wgs, tq_y, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p_kv_ver[l], KV_H, 1, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p_q_ver[l], H, 1, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p_o_fwht[l], q_wgs, 1, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p_o[l], tq_c_wgs, tq_y, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p_post_att[l], 1, 1, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p_fg_fwht[l], c_wgs, 1, 1);
                vk_cmd_dispatch(p_fu_fwht[l], c_wgs, 1, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p_fg[l], tq_ff_wgs, tq_y, 1);
                vk_cmd_dispatch(p_fu[l], tq_ff_wgs, tq_y, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p_swi_fwht[l], ff_wgs, 1, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p_dn[l], tq_c_wgs, tq_y, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p_post_ffn[l], 1, 1, 1); vk_cmd_barrier();
                if l == 1 { vk_cmd_dispatch(p_save_feat[0], sf_wgs, 1, 1); vk_cmd_barrier(); }
                else if l == 13 { vk_cmd_dispatch(p_save_feat[1], sf_wgs, 1, 1); vk_cmd_barrier(); }
                else if l == 25 { vk_cmd_dispatch(p_save_feat[2], sf_wgs, 1, 1); vk_cmd_barrier(); }
                else if l == 37 { vk_cmd_dispatch(p_save_feat[3], sf_wgs, 1, 1); vk_cmd_barrier(); }
                else if l == 49 { vk_cmd_dispatch(p_save_feat[4], sf_wgs, 1, 1); vk_cmd_barrier(); }
            }
            if i + 1 == prompt.len {
                vk_cmd_dispatch(p_lm_fwht, c_wgs, 1, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p_lm, lm_wgs, 1, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p_arg1, 64, 1, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p_arg2, 1, 1, 1); vk_cmd_barrier();
            }
            df2_record_inject(df, 1);
            vk_cmd_end();
            vk_cmd_resubmit_timed();
            pos = pos + 1;
        }
        vk_download_u32(b_gen_ids, ver_ids);
        gpu_stop_if_failed(false);

        var out_toks: u32[>..] = [];
        out_toks.push(ver_ids[0]);
        var anchor: u32 = ver_ids[0];
        var pending_inj: i64 = 0;
        var inj_pos: u32 = 0;
        var steps: i64 = 0;
        var total_acc: i64 = 0;
        var draft_gpu_ms: f64 = 0.0;
        var verify_gpu_ms: f64 = 0.0;

        var df_tok_in: u32[11] = [0, df.mask_tok, df.mask_tok, df.mask_tok, df.mask_tok, df.mask_tok, df.mask_tok, df.mask_tok, C as u32, 1, B as u32];
        var top_val: f32[>..] = []; top_val.resize(B * 16, 0.0);
        var top_idx: u32[>..] = []; top_idx.resize(B * 16, 0);
        var sel_gate: f32[>..] = []; sel_gate.resize(B * 256, 0.0);

        // Pre-record Slot 1 (DFlash-2 Inject + Draft + Top-16 + Selector Gate) ONCE!
        vk_cmd_select(1);
        vk_cmd_begin_reusable();
        df2_record_inject(df, B);
        vk_cmd_barrier();
        df2_record_draft(df);
        vk_cmd_end();

        // Pre-record Slot 2 (Puli 1.5 52L Causal Verify + Target Feature Capture + Argmax) ONCE!
        vk_cmd_select(2);
        vk_cmd_begin_reusable();
        vk_cmd_dispatch(p_embed, c_wgs, B, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_emb_norm, 1, B, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_natt0, 1, B, 1); vk_cmd_barrier();
        for l in 0..L {
            vk_cmd_dispatch(p_q_fwht[l], c_wgs, B, 1);
            vk_cmd_dispatch(p_k_fwht[l], c_wgs, B, 1);
            vk_cmd_dispatch(p_v_fwht[l], c_wgs, B, 1);
            vk_cmd_dispatch(p_g_fwht[l], c_wgs, B, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_q[l], tq_q_wgs, tq_y, 1);
            vk_cmd_dispatch(p_k[l], (kv_dim + 1) / 2, 1, 1);
            vk_cmd_dispatch(p_v[l], (kv_dim + 1) / 2, 1, 1);
            vk_cmd_dispatch(p_g[l], tq_q_wgs, tq_y, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_kv_ver[l], KV_H, B, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_q_ver[l], H, B, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_o_fwht[l], q_wgs, B, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_o[l], tq_c_wgs, tq_y, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_post_att[l], 1, B, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_fg_fwht[l], c_wgs, B, 1);
            vk_cmd_dispatch(p_fu_fwht[l], c_wgs, B, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_fg[l], tq_ff_wgs, tq_y, 1);
            vk_cmd_dispatch(p_fu[l], tq_ff_wgs, tq_y, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_swi_fwht[l], ff_wgs, B, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_dn[l], tq_c_wgs, tq_y, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_post_ffn[l], 1, B, 1); vk_cmd_barrier();
            if l == 1 { vk_cmd_dispatch(p_save_feat[0], sf_wgs, B, 1); vk_cmd_barrier(); }
            else if l == 13 { vk_cmd_dispatch(p_save_feat[1], sf_wgs, B, 1); vk_cmd_barrier(); }
            else if l == 25 { vk_cmd_dispatch(p_save_feat[2], sf_wgs, B, 1); vk_cmd_barrier(); }
            else if l == 37 { vk_cmd_dispatch(p_save_feat[3], sf_wgs, B, 1); vk_cmd_barrier(); }
            else if l == 49 { vk_cmd_dispatch(p_save_feat[4], sf_wgs, B, 1); vk_cmd_barrier(); }
        }
        vk_cmd_dispatch(p_lm_fwht, c_wgs, B, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_lm, lm_wgs, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_arg1, 64, B, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_arg2, 1, 1, 1);
        vk_cmd_end();

        if serve_port > 0 {
            let H_HEALTH: i32 = 1;
            let H_MODELS: i32 = 2;
            let H_CHAT: i32   = 3;

            var eng = HonkEngine { srv_fd: -1, port: 0, tasks: [], active_conns: 0, served: 0, mw_logger: false, mw_sec_headers: false };
            var ctx = HonkContext {
                conn_idx: -1, task_slot: -1, fd: -1,
                method: [], path: [], query: [], body: [],
                params: [HonkParamSpan { key_off: 0, key_len: 0, val_off: 0, val_len: 0 }; 8],
                n_params: 0, handler_id: -1
            };
            var srv = OpenAIServerState { model_id: [], is_stream: false, full_out: [], utf8_buf: [], stream_alive: true, has_tools: false, tc_state: 0, tc_buf: [], tc_count: 0, tc_json: [] };
            if !srv_start(eng, srv, serve_port, "loyal-puli-1.5-30b", "Puli 1.5 + DFlash-2") { goose_exit_failure(); }

            var srv_msgs = ChatMessages { roles: [], offs: [], lens: [], text: [] };
            var full_prompt: u8[>..] = [];
            var srv_prompt: u32[>..] = [];
            var req_max: i64 = 2048;
            var piece_buf: u8[>..] = [];

            while srv_next_chat(eng, ctx, srv, srv_msgs, req_max) {

                full_prompt.resize(0, 0);
                format(full_prompt, "<|begin_of_text|>");
                for mi in 0..srv_msgs.roles.len {
                    let r = srv_msgs.roles[mi];
                    let mo = srv_msgs.offs[mi];
                    let ml = srv_msgs.lens[mi];
                    if r == CHAT_ROLE_SYSTEM {
                        format(full_prompt, "<|start|>system<|message|>");
                    } else if r == CHAT_ROLE_ASSISTANT {
                        format(full_prompt, "<|start|>assistant to=user<|message|>");
                    } else if r == CHAT_ROLE_TOOL {
                        format(full_prompt, "<|start|>user<|message|>[tool]\n");
                    } else {
                        format(full_prompt, "<|start|>user<|message|>");
                    }
                    for ci in 0..ml { full_prompt.push(srv_msgs.text[mo + ci]); }
                    format(full_prompt, "<|eot|>");
                }
                format(full_prompt, "<|start|>assistant to=user<|message|>");
                srv_prompt.resize(0, 0);
                gguf_encode_prompt(raw, gm, full_prompt, srv_prompt);
                if srv_prompt.len == 0 { srv_prompt.push(gm.bos_id as u32); }
                srv_trim_prompt(srv_prompt, max_seq - 64);
                if srv_prompt.len + req_max + B >= max_seq { req_max = max_seq - srv_prompt.len - B - 1; }
                if req_max < 1 { req_max = 1; }

                // Prefill prompt into resident Puli + DFlash-2 KV caches using Slot 0 (record once, resubmit!)
                let t_pf0 = clock_ns();
                vk_cmd_select(0);
                if srv_prompt.len > 1 {
                    vk_cmd_begin_reusable();
                    vk_cmd_dispatch(p_embed, c_wgs, 1, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p_emb_norm, 1, 1, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p_natt0, 1, 1, 1); vk_cmd_barrier();
                    for l in 0..L {
                        vk_cmd_dispatch(p_q_fwht[l], c_wgs, 1, 1);
                        vk_cmd_dispatch(p_k_fwht[l], c_wgs, 1, 1);
                        vk_cmd_dispatch(p_v_fwht[l], c_wgs, 1, 1);
                        vk_cmd_dispatch(p_g_fwht[l], c_wgs, 1, 1); vk_cmd_barrier();
                        vk_cmd_dispatch(p_q[l], tq_q_wgs, tq_y, 1);
                        vk_cmd_dispatch(p_k[l], (kv_dim + 1) / 2, 1, 1);
                        vk_cmd_dispatch(p_v[l], (kv_dim + 1) / 2, 1, 1);
                        vk_cmd_dispatch(p_g[l], tq_q_wgs, tq_y, 1); vk_cmd_barrier();
                        vk_cmd_dispatch(p_kv_ver[l], KV_H, 1, 1); vk_cmd_barrier();
                        vk_cmd_dispatch(p_q_ver[l], H, 1, 1); vk_cmd_barrier();
                        vk_cmd_dispatch(p_o_fwht[l], q_wgs, 1, 1); vk_cmd_barrier();
                        vk_cmd_dispatch(p_o[l], tq_c_wgs, tq_y, 1); vk_cmd_barrier();
                        vk_cmd_dispatch(p_post_att[l], 1, 1, 1); vk_cmd_barrier();
                        vk_cmd_dispatch(p_fg_fwht[l], c_wgs, 1, 1);
                        vk_cmd_dispatch(p_fu_fwht[l], c_wgs, 1, 1); vk_cmd_barrier();
                        vk_cmd_dispatch(p_fg[l], tq_ff_wgs, tq_y, 1);
                        vk_cmd_dispatch(p_fu[l], tq_ff_wgs, tq_y, 1); vk_cmd_barrier();
                        vk_cmd_dispatch(p_swi_fwht[l], ff_wgs, 1, 1); vk_cmd_barrier();
                        vk_cmd_dispatch(p_dn[l], tq_c_wgs, tq_y, 1); vk_cmd_barrier();
                        vk_cmd_dispatch(p_post_ffn[l], 1, 1, 1); vk_cmd_barrier();
                        if l == 1 { vk_cmd_dispatch(p_save_feat[0], sf_wgs, 1, 1); vk_cmd_barrier(); }
                        else if l == 13 { vk_cmd_dispatch(p_save_feat[1], sf_wgs, 1, 1); vk_cmd_barrier(); }
                        else if l == 25 { vk_cmd_dispatch(p_save_feat[2], sf_wgs, 1, 1); vk_cmd_barrier(); }
                        else if l == 37 { vk_cmd_dispatch(p_save_feat[3], sf_wgs, 1, 1); vk_cmd_barrier(); }
                        else if l == 49 { vk_cmd_dispatch(p_save_feat[4], sf_wgs, 1, 1); vk_cmd_barrier(); }
                    }
                    df2_record_inject(df, 1);
                    vk_cmd_end();
                }
                var s_pos: u32 = 0;
                for pi in 0..(srv_prompt.len - 1) {
                    for b in 0..8 { tok_in[b] = srv_prompt[pi]; }
                    tok_in[9] = 1; tok_in[10] = 1;
                    pos_in[0] = s_pos; pos_in[1] = s_pos + 1; pos_in[2] = 0; pos_in[3] = 0;
                    vk_upload_u32(b_tok_cfg, tok_in);
                    vk_upload_u32(b_pos_buf, pos_in);
                    vk_upload_u32(df.b_dyn_inj, [s_pos, 1]);
                    vk_cmd_resubmit_timed();
                    s_pos = s_pos + 1;
                }
                // Final prompt token: run LM head + argmax
                for b in 0..8 { tok_in[b] = srv_prompt[srv_prompt.len - 1]; }
                tok_in[9] = 1; tok_in[10] = 1;
                pos_in[0] = s_pos; pos_in[1] = s_pos + 1; pos_in[2] = 0; pos_in[3] = 0;
                vk_upload_u32(b_tok_cfg, tok_in);
                vk_upload_u32(b_pos_buf, pos_in);
                vk_upload_u32(df.b_dyn_inj, [s_pos, 1]);
                vk_cmd_begin_reusable();
                vk_cmd_dispatch(p_embed, c_wgs, 1, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p_emb_norm, 1, 1, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p_natt0, 1, 1, 1); vk_cmd_barrier();
                for l in 0..L {
                    vk_cmd_dispatch(p_q_fwht[l], c_wgs, 1, 1);
                    vk_cmd_dispatch(p_k_fwht[l], c_wgs, 1, 1);
                    vk_cmd_dispatch(p_v_fwht[l], c_wgs, 1, 1);
                    vk_cmd_dispatch(p_g_fwht[l], c_wgs, 1, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p_q[l], tq_q_wgs, tq_y, 1);
                    vk_cmd_dispatch(p_k[l], (kv_dim + 1) / 2, 1, 1);
                    vk_cmd_dispatch(p_v[l], (kv_dim + 1) / 2, 1, 1);
                    vk_cmd_dispatch(p_g[l], tq_q_wgs, tq_y, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p_kv_ver[l], KV_H, 1, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p_q_ver[l], H, 1, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p_o_fwht[l], q_wgs, 1, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p_o[l], tq_c_wgs, tq_y, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p_post_att[l], 1, 1, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p_fg_fwht[l], c_wgs, 1, 1);
                    vk_cmd_dispatch(p_fu_fwht[l], c_wgs, 1, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p_fg[l], tq_ff_wgs, tq_y, 1);
                    vk_cmd_dispatch(p_fu[l], tq_ff_wgs, tq_y, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p_swi_fwht[l], ff_wgs, 1, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p_dn[l], tq_c_wgs, tq_y, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p_post_ffn[l], 1, 1, 1); vk_cmd_barrier();
                    if l == 1 { vk_cmd_dispatch(p_save_feat[0], sf_wgs, 1, 1); vk_cmd_barrier(); }
                    else if l == 13 { vk_cmd_dispatch(p_save_feat[1], sf_wgs, 1, 1); vk_cmd_barrier(); }
                    else if l == 25 { vk_cmd_dispatch(p_save_feat[2], sf_wgs, 1, 1); vk_cmd_barrier(); }
                    else if l == 37 { vk_cmd_dispatch(p_save_feat[3], sf_wgs, 1, 1); vk_cmd_barrier(); }
                    else if l == 49 { vk_cmd_dispatch(p_save_feat[4], sf_wgs, 1, 1); vk_cmd_barrier(); }
                }
                vk_cmd_dispatch(p_lm_fwht, c_wgs, 1, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p_lm, lm_wgs, 1, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p_arg1, 64, 1, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p_arg2, 1, 1, 1); vk_cmd_barrier();
                df2_record_inject(df, 1);
                vk_cmd_end();
                vk_cmd_resubmit_timed();
                s_pos = s_pos + 1;
                vk_download_u32(b_gen_ids, ver_ids);
                gpu_stop_if_failed(false);
                let t_pf1 = clock_ns();
                let prefill_ms = ((t_pf1 - t_pf0) as f64) / 1.0e6;

                var s_done: bool = !srv.stream_alive;
                var s_anchor: u32 = ver_ids[0];
                if s_anchor == 200001 || s_anchor == 200008 || s_anchor == 200007 { s_done = true; }
                var s_gen: i64 = 0;
                var s_dec: i64 = 0;
                var s_steps: i64 = 0;
                var hit_limit: bool = false;
                piece_buf.resize(0, 0);
                if !s_done {
                    gguf_append_token(raw, gm, s_anchor, piece_buf);
                    if !srv_emit_piece(ctx, srv, "content", piece_buf) { s_done = true; }
                    piece_buf.resize(0, 0);
                    s_gen = 1;
                }
                let t_sd0 = clock_ns();
                var s_pend: i64 = 0;
                var s_inj_pos: u32 = 0;
                while !s_done && s_gen < req_max && s_pos + B < max_seq {
                    df_tok_in[0] = s_anchor;
                    vk_upload_u32(df.b_tok_cfg, df_tok_in);
                    vk_upload_u32(df.b_dyn_drf, [s_pos, B as u32]);
                    vk_upload_u32(df.b_dyn_inj, [s_inj_pos, s_pend as u32]);
                    vk_cmd_select(1);
                    vk_cmd_resubmit_timed();
                    s_pend = 0;

                    vk_download_f32(df.b_top16_val, top_val);
                    vk_download_u32(df.b_top16_idx, top_idx);
                    if df.has_selector { vk_download_f32(df.b_sel_gate, sel_gate); }
                    df2_select_path(df, df_raw, s_anchor, top_val, top_idx, sel_gate, df_ids);

                    tok_in[0] = s_anchor;
                    for k in 1..B { tok_in[k] = df_ids[k]; }
                    tok_in[9] = 1; tok_in[10] = B as u32;
                    pos_in[0] = s_pos; pos_in[1] = s_pos + 1; pos_in[2] = 0; pos_in[3] = 0;
                    vk_upload_u32(b_tok_cfg, tok_in);
                    vk_upload_u32(b_pos_buf, pos_in);
                    vk_cmd_select(2);
                    vk_cmd_resubmit_timed();
                    vk_download_u32(b_gen_ids, ver_ids);
                    gpu_stop_if_failed(false);

                    var n_acc: i64 = 1;
                    for k in 0..(B - 1) {
                        if ver_ids[k] == df_ids[k + 1] { n_acc = n_acc + 1; } else { break; }
                    }
                    s_steps = s_steps + 1;
                    for a in 0..n_acc {
                        let tok = ver_ids[a];
                        if tok == 200001 || tok == 200008 || tok == 200007 {
                            s_done = true;
                            break;
                        }
                        gguf_append_token(raw, gm, tok, piece_buf);
                        s_gen = s_gen + 1;
                        s_dec = s_dec + 1;
                        if s_gen >= req_max { s_done = true; hit_limit = true; break; }
                    }
                    if piece_buf.len > 0 {
                        if !srv_emit_piece(ctx, srv, "content", piece_buf) { s_done = true; }
                        piece_buf.resize(0, 0);
                    }
                    s_anchor = ver_ids[n_acc - 1];
                    s_inj_pos = s_pos;
                    s_pend = n_acc;
                    s_pos = s_pos + (n_acc as u32);
                }
                let t_sd1 = clock_ns();
                let decode_ms = ((t_sd1 - t_sd0) as f64) / 1.0e6;
                if !s_done && s_pos + B >= max_seq { hit_limit = true; }
                srv_finish_chat(eng, ctx, srv, !hit_limit, srv_prompt.len, s_gen, s_dec, prefill_ms, decode_ms);

                var log_line: u8[>..] = [];
                let d_tps = if decode_ms > 0.001 { s_dec * 1000.0 / decode_ms } else { 0.0 };
                let avg_a = if s_steps > 0 { s_dec * 1.0 / s_steps } else { 1.0 };
                format(log_line, "[honk] POST /v1/chat/completions 200 | prompt=", srv_prompt.len, " tok (");
                srv_append_f2(log_line, prefill_ms);
                format(log_line, " ms), gen=", s_gen, " tok (");
                srv_append_f2(log_line, decode_ms);
                format(log_line, " ms, ");
                srv_append_f2(log_line, d_tps);
                format(log_line, " tok/s, avg_accept=");
                srv_append_f2(log_line, avg_a);
                format(log_line, ")");
                print(log_line);
            }
            return;
        }

        let t_dec0 = clock_ns();
        while out_toks.len < n_gen && pos + B < max_seq {
            // A. Pre-recorded Slot 1: DFlash-2 Inject + Draft + Top-16 + Selector Gate (0 CPU re-recording!)
            df_tok_in[0] = anchor;
            vk_upload_u32(df.b_tok_cfg, df_tok_in);
            vk_upload_u32(df.b_dyn_drf, [pos, B as u32]);
            vk_upload_u32(df.b_dyn_inj, [inj_pos, pending_inj as u32]);
            vk_cmd_select(1);
            draft_gpu_ms = draft_gpu_ms + vk_cmd_resubmit_timed();
            pending_inj = 0;

            vk_download_f32(df.b_top16_val, top_val);
            vk_download_u32(df.b_top16_idx, top_idx);
            if df.has_selector {
                vk_download_f32(df.b_sel_gate, sel_gate);
            }
            df2_select_path(df, df_raw, anchor, top_val, top_idx, sel_gate, df_ids);

            // B. Pre-recorded Slot 2: Puli 1.5 Causal Block Verify + Feature Capture (0 CPU re-recording!)
            tok_in[0] = anchor;
            for k in 1..B { tok_in[k] = df_ids[k]; }
            tok_in[9] = 1;
            tok_in[10] = B as u32;
            pos_in[0] = pos; pos_in[1] = pos + 1; pos_in[2] = 0; pos_in[3] = 0;
            vk_upload_u32(b_tok_cfg, tok_in);
            vk_upload_u32(b_pos_buf, pos_in);
            vk_cmd_select(2);
            verify_gpu_ms = verify_gpu_ms + vk_cmd_resubmit_timed();
            vk_download_u32(b_gen_ids, ver_ids);
            gpu_stop_if_failed(false);

            // C. Lossless greedy acceptance check
            var n_acc: i64 = 1;
            out_toks.push(ver_ids[0]);
            for k in 0..(B - 1) {
                if ver_ids[k] == df_ids[k + 1] {
                    out_toks.push(ver_ids[k + 1]);
                    n_acc = n_acc + 1;
                } else {
                    break;
                }
            }
            anchor = ver_ids[n_acc - 1];
            inj_pos = pos;
            pending_inj = n_acc;
            pos = pos + (n_acc as u32);
            steps = steps + 1;
            total_acc = total_acc + n_acc;
        }
        let wall_ms = (clock_ns() - t_dec0) / 1000000.0;
        let tok_s = if wall_ms > 0.0 { (total_acc as f64) * 1000.0 / wall_ms } else { 0.0 };
        let avg_acc = if steps > 0 { (total_acc as f64) / steps } else { 0.0 };

        print("");
        print("llama.goose (GPU Vulkan 1.4, Powered by Loyal Puli 1.5 by Loyal, TQ1_G + DFlash-2 lossless):");
        var out_str: u8[>..] = [];
        let n_print = if out_toks.len < n_gen { out_toks.len } else { n_gen };
        for i in 0..n_print {
            gguf_append_token(raw, gm, out_toks[i], out_str);
        }
        print(out_str);
        print("");
        var smsg: u8[>..] = [];
        format(smsg, "GPU Speculative Decode (", total_acc, " tok, B=1 lossless, DFlash-2 blk=", B, "): wall=");
        format_flt(smsg, wall_ms, 2);
        format(smsg, " ms (");
        format_flt(smsg, if total_acc > 0 { wall_ms / total_acc } else { 0.0 }, 2);
        format(smsg, " ms/tok, ");
        format_flt(smsg, tok_s, 1);
        format(smsg, " tok/s) | avg_accept=");
        format_flt(smsg, avg_acc, 2);
        format(smsg, " tok/step (", steps, " steps) | draft+inj=");
        format_flt(smsg, draft_gpu_ms / 1000000.0, 2);
        format(smsg, " ms, verify=");
        format_flt(smsg, verify_gpu_ms / 1000000.0, 2);
        format(smsg, " ms");
        print(smsg);
        return;
    }

    // 5. Warmup GPU clocks
    vk_upload_u32(b_tok_cfg, tok_in);
    vk_upload_u32(b_pos_buf, pos_in);
    vk_cmd_begin_reusable();
    for _ in 0..chunk_toks {
        vk_cmd_dispatch(p_embed, c_wgs, B, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_emb_norm, 1, B, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_natt0, 1, B, 1); vk_cmd_barrier();
        for l in 0..L {
            vk_cmd_dispatch(p_q_fwht[l], c_wgs, B, 1);
            vk_cmd_dispatch(p_k_fwht[l], c_wgs, B, 1);
            vk_cmd_dispatch(p_v_fwht[l], c_wgs, B, 1);
            vk_cmd_dispatch(p_g_fwht[l], c_wgs, B, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_q[l], tq_q_wgs, tq_y, 1);
            vk_cmd_dispatch(p_k[l], (kv_dim + 1) / 2, 1, 1);
            vk_cmd_dispatch(p_v[l], (kv_dim + 1) / 2, 1, 1);
            vk_cmd_dispatch(p_g[l], tq_q_wgs, tq_y, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_attn[l], H, B, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_o_fwht[l], q_wgs, B, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_o[l], tq_c_wgs, tq_y, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_post_att[l], 1, B, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_fg_fwht[l], c_wgs, B, 1);
            vk_cmd_dispatch(p_fu_fwht[l], c_wgs, B, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_fg[l], tq_ff_wgs, tq_y, 1);
            vk_cmd_dispatch(p_fu[l], tq_ff_wgs, tq_y, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_swi_fwht[l], ff_wgs, B, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_dn[l], tq_c_wgs, tq_y, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_post_ffn[l], 1, B, 1); vk_cmd_barrier();
        }
        vk_cmd_dispatch(p_lm_fwht, c_wgs, B, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_lm, lm_wgs, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_arg1, 64, B, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_arg2, 1, 1, 1); vk_cmd_barrier();
    }
    vk_cmd_end();
    for _ in 0..4 {
        vk_cmd_resubmit_timed();
    }

    // 6. Prefill prompt tokens
    var pos: u32 = 0;
    for i in 0..prompt.len {
        for b in 0..8 { tok_in[b] = prompt[i]; }
        pos_in[0] = pos;
        pos_in[1] = pos + 1;
        pos_in[2] = 0;
        pos_in[3] = 0;
        vk_upload_u32(b_tok_cfg, tok_in);
        vk_upload_u32(b_pos_buf, pos_in);
        vk_cmd_begin_reusable();
        vk_cmd_dispatch(p_embed, c_wgs, B, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_emb_norm, 1, B, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_natt0, 1, B, 1); vk_cmd_barrier();
        for l in 0..L {
            vk_cmd_dispatch(p_q_fwht[l], c_wgs, B, 1);
            vk_cmd_dispatch(p_k_fwht[l], c_wgs, B, 1);
            vk_cmd_dispatch(p_v_fwht[l], c_wgs, B, 1);
            vk_cmd_dispatch(p_g_fwht[l], c_wgs, B, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_q[l], tq_q_wgs, tq_y, 1);
            vk_cmd_dispatch(p_k[l], (kv_dim + 1) / 2, 1, 1);
            vk_cmd_dispatch(p_v[l], (kv_dim + 1) / 2, 1, 1);
            vk_cmd_dispatch(p_g[l], tq_q_wgs, tq_y, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_attn[l], H, B, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_o_fwht[l], q_wgs, B, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_o[l], tq_c_wgs, tq_y, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_post_att[l], 1, B, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_fg_fwht[l], c_wgs, B, 1);
            vk_cmd_dispatch(p_fu_fwht[l], c_wgs, B, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_fg[l], tq_ff_wgs, tq_y, 1);
            vk_cmd_dispatch(p_fu[l], tq_ff_wgs, tq_y, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_swi_fwht[l], ff_wgs, B, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_dn[l], tq_c_wgs, tq_y, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_post_ffn[l], 1, B, 1); vk_cmd_barrier();
        }
        vk_cmd_dispatch(p_lm_fwht, c_wgs, B, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_lm, lm_wgs, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_arg1, 64, B, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_arg2, 1, 1, 1);
        vk_cmd_end();
        vk_cmd_resubmit_timed();
        pos = pos + 1;
    }
    vk_download_u32(b_gen_ids, gen_ids);
    gpu_stop_if_failed(false);
    for b in 0..B { tok_in[b] = gen_ids[b * gen_stride]; }

    // 7. Timed autoregressive decode
    pos_in[0] = pos;
    pos_in[1] = pos + 1;
    pos_in[2] = 1;
    pos_in[3] = 1;
    vk_upload_u32(b_tok_cfg, tok_in);
    vk_upload_u32(b_pos_buf, pos_in);
    vk_cmd_begin_reusable();
    for _ in 0..chunk_toks {
        vk_cmd_dispatch(p_embed, c_wgs, B, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_emb_norm, 1, B, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_natt0, 1, B, 1); vk_cmd_barrier();
        for l in 0..L {
            vk_cmd_dispatch(p_q_fwht[l], c_wgs, B, 1);
            vk_cmd_dispatch(p_k_fwht[l], c_wgs, B, 1);
            vk_cmd_dispatch(p_v_fwht[l], c_wgs, B, 1);
            vk_cmd_dispatch(p_g_fwht[l], c_wgs, B, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_q[l], tq_q_wgs, tq_y, 1);
            vk_cmd_dispatch(p_k[l], (kv_dim + 1) / 2, 1, 1);
            vk_cmd_dispatch(p_v[l], (kv_dim + 1) / 2, 1, 1);
            vk_cmd_dispatch(p_g[l], tq_q_wgs, tq_y, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_attn[l], H, B, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_o_fwht[l], q_wgs, B, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_o[l], tq_c_wgs, tq_y, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_post_att[l], 1, B, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_fg_fwht[l], c_wgs, B, 1);
            vk_cmd_dispatch(p_fu_fwht[l], c_wgs, B, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_fg[l], tq_ff_wgs, tq_y, 1);
            vk_cmd_dispatch(p_fu[l], tq_ff_wgs, tq_y, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_swi_fwht[l], ff_wgs, B, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_dn[l], tq_c_wgs, tq_y, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_post_ffn[l], 1, B, 1); vk_cmd_barrier();
        }
        vk_cmd_dispatch(p_lm_fwht, c_wgs, B, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_lm, lm_wgs, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_arg1, 64, B, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_arg2, 1, 1, 1); vk_cmd_barrier();
    }
    vk_cmd_end();

    let t_gen0 = clock_ns();
    var gpu_ns: f64 = 0.0;
    for _ in 0..n_chunks {
        gpu_ns = gpu_ns + vk_cmd_resubmit_timed();
    }
    vk_download_u32(b_gen_ids, gen_ids);
    gpu_stop_if_failed(false);
    let wall_ms = (clock_ns() - t_gen0) / 1000000.0;
    let gpu_ms = gpu_ns / 1000000.0;
    let total_toks = B * timed_toks;
    let tok_s = total_toks * 1000.0 / wall_ms;

    var out_text: u8[>..] = [];
    for s in 0..n_gen {
        let id = gen_ids[s] as i64;
        if id == gm.eos_id || id == 200008 || id == 0 { break; }
        gguf_append_token(raw, gm, id, out_text);
    }
    var b_match: i64 = 1;
    if B > 1 {
        for b in 1..B {
            var ok: bool = true;
            for s in 0..n_gen {
                if gen_ids[b * gen_stride + s] != gen_ids[s] { ok = false; break; }
            }
            if ok { b_match = b_match + 1; }
        }
    }

    print("");
    print("llama.goose (GPU Vulkan 1.4, Powered by Loyal Puli 1.5 by Loyal):");
    print(out_text);
    print("");
    var dmsg: u8[>..] = [];
    format(dmsg, "GPU Decode (", total_toks, " tok, B=", B, ", ", L, "L TQ1_G): wall=");
    format_flt(dmsg, wall_ms, 2);
    format(dmsg, " ms (");
    format_flt(dmsg, wall_ms / total_toks, 3);
    format(dmsg, " ms/tok, ");
    format_flt(dmsg, tok_s, 1);
    format(dmsg, " tok/s) | gpu=");
    format_flt(dmsg, gpu_ms, 2);
    format(dmsg, " ms");
    if B > 1 { format(dmsg, " | slots=", b_match, "/", B, " exact"); }
    print(dmsg);

    if do_profile {
        let reps: i64 = 4;
        vk_cmd_begin_reusable();
        for _ in 0..reps { for l in 0..L { vk_cmd_dispatch(p_q_fwht[l], c_wgs, B, 1); vk_cmd_barrier(); vk_cmd_dispatch(p_k_fwht[l], c_wgs, B, 1); vk_cmd_barrier(); vk_cmd_dispatch(p_v_fwht[l], c_wgs, B, 1); vk_cmd_barrier(); vk_cmd_dispatch(p_g_fwht[l], c_wgs, B, 1); vk_cmd_barrier(); vk_cmd_dispatch(p_o_fwht[l], q_wgs, B, 1); vk_cmd_barrier(); vk_cmd_dispatch(p_fg_fwht[l], c_wgs, B, 1); vk_cmd_barrier(); vk_cmd_dispatch(p_fu_fwht[l], c_wgs, B, 1); vk_cmd_barrier(); vk_cmd_dispatch(p_swi_fwht[l], ff_wgs, B, 1); vk_cmd_barrier(); } }
        vk_cmd_end();
        let us_fwht = vk_cmd_resubmit_timed() / (reps * 1000.0);

        vk_cmd_begin_reusable();
        for _ in 0..reps { for l in 0..L { vk_cmd_dispatch(p_q[l], tq_q_wgs, tq_y, 1); vk_cmd_barrier(); vk_cmd_dispatch(p_g[l], tq_q_wgs, tq_y, 1); vk_cmd_barrier(); vk_cmd_dispatch(p_o[l], tq_c_wgs, tq_y, 1); vk_cmd_barrier(); } }
        vk_cmd_end();
        let us_qgo = vk_cmd_resubmit_timed() / (reps * 1000.0);

        vk_cmd_begin_reusable();
        for _ in 0..reps { for l in 0..L { vk_cmd_dispatch(p_k[l], (kv_dim + 1) / 2, 1, 1); vk_cmd_barrier(); vk_cmd_dispatch(p_v[l], (kv_dim + 1) / 2, 1, 1); vk_cmd_barrier(); } }
        vk_cmd_end();
        let us_kv = vk_cmd_resubmit_timed() / (reps * 1000.0);

        vk_cmd_begin_reusable();
        for _ in 0..reps { for l in 0..L { vk_cmd_dispatch(p_attn[l], H, B, 1); vk_cmd_barrier(); } }
        vk_cmd_end();
        let us_att = vk_cmd_resubmit_timed() / (reps * 1000.0);

        vk_cmd_begin_reusable();
        for _ in 0..reps { for l in 0..L { vk_cmd_dispatch(p_fg[l], tq_ff_wgs, tq_y, 1); vk_cmd_barrier(); vk_cmd_dispatch(p_fu[l], tq_ff_wgs, tq_y, 1); vk_cmd_barrier(); } }
        vk_cmd_end();
        let us_fgu = vk_cmd_resubmit_timed() / (reps * 1000.0);

        vk_cmd_begin_reusable();
        for _ in 0..reps { for l in 0..L { vk_cmd_dispatch(p_dn[l], tq_c_wgs, tq_y, 1); vk_cmd_barrier(); } }
        vk_cmd_end();
        let us_dn = vk_cmd_resubmit_timed() / (reps * 1000.0);

        vk_cmd_begin_reusable();
        for _ in 0..reps { for l in 0..L { vk_cmd_dispatch(p_post_att[l], 1, B, 1); vk_cmd_barrier(); vk_cmd_dispatch(p_post_ffn[l], 1, B, 1); vk_cmd_barrier(); } }
        vk_cmd_end();
        let us_norm = vk_cmd_resubmit_timed() / (reps * 1000.0);

        vk_cmd_begin_reusable();
        for _ in 0..reps { vk_cmd_dispatch(p_lm, lm_wgs, 1, 1); vk_cmd_barrier(); }
        vk_cmd_end();
        let us_lm = vk_cmd_resubmit_timed() / (reps * 1000.0);

        var prof: u8[>..] = [];
        format(prof, "Puli Profile (us/tok): fwht="); format_flt(prof, us_fwht, 1);
        format(prof, " qgo="); format_flt(prof, us_qgo, 1);
        format(prof, " kv="); format_flt(prof, us_kv, 1);
        format(prof, " att="); format_flt(prof, us_att, 1);
        format(prof, " fgu="); format_flt(prof, us_fgu, 1);
        format(prof, " dn="); format_flt(prof, us_dn, 1);
        format(prof, " norm="); format_flt(prof, us_norm, 1);
        format(prof, " lm="); format_flt(prof, us_lm, 1);
        print(prof);
    }

    vk_shutdown();
}
