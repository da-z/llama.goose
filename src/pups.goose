// llama.goose: Pack of Pups (LoyalAI / Qwen4-35B-A3B PTQ1_S) Pure-Goose Vulkan 1.4 Engine!
//
// Streams 40 layers (30 Gated DeltaNet + 10 GQA + 1 Engram/PLE + 256 PTQ1_S ternary experts, Top-8 active)
// directly from the 16 GB GGUF via POSIX pread() into 13.3 GB VRAM (<350 MB host RAM),
// keeping the 4.48 GB Engram n-gram table and 540 MB token embeddings in OS page cache.

import std;
import os;
import math;
import gguf;
import file_io;
import gpu_check;
import qwen_df2;
import server;
import honk from "da-z/honk@v0.4.1";
import vk_compute from "da-z/goose-gpu@v0.3.0";
import pups_shaders from "../gpu/pups";
import pups_b8_shaders from "../gpu/pups_b8";
import qwen_df2_shaders from "../gpu/qwen_df2";

fn pups_bench_pipe(pipe: i64, gx: u32, gy: u32, gz: u32, reps: i64) -> f64 {
    vk_cmd_begin_reusable();
    for _ in 0..reps {
        vk_cmd_dispatch(pipe, gx, gy, gz);
        vk_cmd_barrier();
    }
    vk_cmd_end();
    let _ = vk_cmd_resubmit_timed(); // warmup
    let ns = vk_cmd_resubmit_timed();
    return (ns as f64) / 1.0e6 / (reps as f64);
}

fn pups_u32_1(a: u32) -> i64 { let b = vk_buf_create(4); vk_upload_u32(b, [a]); return b; }
fn pups_u32_2(a: u32, b0: u32) -> i64 { let b = vk_buf_create(8); vk_upload_u32(b, [a, b0]); return b; }
fn pups_u32_3(a: u32, b0: u32, c: u32) -> i64 { let b = vk_buf_create(12); vk_upload_u32(b, [a, b0, c]); return b; }
fn pups_u32_4(a: u32, b0: u32, c: u32, d: u32) -> i64 { let b = vk_buf_create(16); vk_upload_u32(b, [a, b0, c, d]); return b; }
fn pups_u32_5(a: u32, b0: u32, c: u32, d: u32, e: u32) -> i64 { let b = vk_buf_create(20); vk_upload_u32(b, [a, b0, c, d, e]); return b; }

fn pups_tname(out: u8[>..]&, layer: i64, suffix: const u8[:]) {
    out.resize(0, 0);
    format(out, "blk.", layer, ".", suffix);
}

fn pups_f32_to_f16(x: f32) -> u32 {
    if !(x == x) { return 0; }
    var sign: u32 = 0;
    var ax = x;
    if ax < 0.0 { sign = 0x8000; ax = -ax; }
    if ax >= 65504.0 { return sign | 0x7BFF; }
    if ax < 5.9604644775e-8 { return sign; }
    if ax < 6.103515625e-5 {
        let m = floor(ax * 16777216.0 + 0.5) as u32;
        return sign | (m & 1023);
    }
    var e: i64 = 15;
    var v = ax;
    while v >= 2.0 && e < 30 { v = v * 0.5; e = e + 1; }
    while v < 1.0 && e > 1 { v = v * 2.0; e = e - 1; }
    var m = floor((v - 1.0) * 1024.0 + 0.5) as i64;
    if m >= 1024 { m = 0; e = e + 1; }
    if e >= 31 { return sign | 0x7BFF; }
    return sign | ((e as u32) << 10) | ((m & 1023) as u32);
}

// Stream F32 tensor from GGUF via pread() and upload to GPU buffer at `elem_off`.
fn pups_stream_f32_at(
    fd: i64, hdr: const u8[:], gm: const GgufModel&, name: const u8[:],
    buf: i64, elem_off: i64, raw_tmp: u8[>..]&, f_tmp: f32[>..]&
) -> bool {
    let tid = gguf_find_tensor(hdr, gm, name);
    if tid < 0 { return false; }
    let t = gm.tensors[tid];
    let n = t.dim0 * t.dim1 * t.dim2;
    raw_tmp.resize(n * 4, 0);
    let _ = goose_file_pread(fd, gm.data_base + t.data_off, raw_tmp);
    f_tmp.resize(n, 0.0);
    for i in 0..n { f_tmp[i] = rd_f32(raw_tmp, i * 4); }
    vk_upload_f32_at(buf, elem_off * 4, f_tmp);
    return true;
}

// Stream F32 matrix [K, N] from GGUF, pack to FP16 (2 per u32), upload at `u32_off`.
fn pups_stream_f32_as_f16_at(
    fd: i64, hdr: const u8[:], gm: const GgufModel&, name: const u8[:],
    buf: i64, u32_off: i64, raw_tmp: u8[>..]&, u_tmp: u32[>..]&
) -> bool {
    let tid = gguf_find_tensor(hdr, gm, name);
    if tid < 0 { return false; }
    let t = gm.tensors[tid];
    let n = t.dim0 * t.dim1 * t.dim2;
    raw_tmp.resize(n * 4, 0);
    let _ = goose_file_pread(fd, gm.data_base + t.data_off, raw_tmp);
    let nh = n / 2;
    u_tmp.resize(nh, 0);
    for i in 0..nh {
        let h0 = pups_f32_to_f16(rd_f32(raw_tmp, i * 8));
        let h1 = pups_f32_to_f16(rd_f32(raw_tmp, i * 8 + 4));
        u_tmp[i] = h0 | (h1 << 16);
    }
    vk_upload_u32_at(buf, u32_off * 4, u_tmp);
    return true;
}

// Stream Q8_0 tensor [K, N] (34 B per 32 weights) -> split into Q8 u32s + packed FP16 scales.
fn pups_stream_q8_0_at(
    fd: i64, hdr: const u8[:], gm: const GgufModel&, name: const u8[:],
    b_q8: i64, q_u32_off: i64, b_sc: i64, s_u32_off: i64,
    raw_tmp: u8[>..]&, s_q8: u32[>..]&, s_sc: u32[>..]&
) -> bool {
    let tid = gguf_find_tensor(hdr, gm, name);
    if tid < 0 { return false; }
    let t = gm.tensors[tid];
    let K = t.dim0;
    let N = t.dim1;
    let n_grps = K / 32;
    let n_pairs = n_grps / 2;
    let chunk_rows: i64 = 4096;
    var r0: i64 = 0;
    while r0 < N {
        var nr = chunk_rows;
        if r0 + nr > N { nr = N - r0; }
        let nbytes = nr * n_grps * 34;
        raw_tmp.resize(nbytes, 0);
        let _ = goose_file_pread(fd, gm.data_base + t.data_off + r0 * n_grps * 34, raw_tmp);
        s_q8.resize(nr * n_grps * 8, 0);
        s_sc.resize(nr * n_pairs, 0);
        for ri in 0..nr {
            let rb_q = ri * n_grps * 8;
            let rb_s = ri * n_pairs;
            for g in 0..n_grps {
                let boff = (ri * n_grps + g) * 34;
                let d16 = (raw_tmp[boff] as u32) | ((raw_tmp[boff + 1] as u32) << 8);
                if (g & 1) == 0 {
                    s_sc[rb_s + (g >> 1)] = d16;
                } else {
                    s_sc[rb_s + (g >> 1)] = s_sc[rb_s + (g >> 1)] | (d16 << 16);
                }
                let oq = rb_q + g * 8;
                for w in 0..8 {
                    s_q8[oq + w] = rd_u32(raw_tmp, boff + 2 + w * 4) as u32;
                }
            }
        }
        vk_upload_u32_at(b_q8, (q_u32_off + r0 * n_grps * 8) * 4, s_q8);
        vk_upload_u32_at(b_sc, (s_u32_off + r0 * n_pairs) * 4, s_sc);
        r0 = r0 + nr;
    }
    return true;
}

// Unpack one PTQ1_S block (36 B = 24 qs + 2 qh + 2 d + 8 st) into 8 u32s of 2-bit trits
// (0=-1, 1=0, 2=+1; 16 trits per u32) matching dequantize_row_ptq1_s bit-exact!
fn pups_unpack_ptq1s_block(raw: const u8[:], boff: i64, out_q2: u32[>..]&, q_off: i64) {
    let pow3: u32[5] = [1, 3, 9, 27, 81];
    var q: u32[128] = [0; 128];
    var o: i64 = 0;
    // Stage c=16 on qs[0..15] -> 80 trits
    for n in 0..5 {
        let p3 = pow3[n];
        for m in 0..16 {
            let v = ((raw[boff + m] as u32) * p3) & 255;
            q[o] = (v * 3) >> 8;
            o = o + 1;
        }
    }
    // Stage c=8 on qs[16..23] -> 40 trits
    for n in 0..5 {
        let p3 = pow3[n];
        for m in 0..8 {
            let v = ((raw[boff + 16 + m] as u32) * p3) & 255;
            q[o] = (v * 3) >> 8;
            o = o + 1;
        }
    }
    // qh[0..1] -> 8 trits
    for n in 0..4 {
        let p3 = pow3[n];
        for h in 0..2 {
            let v = ((raw[boff + 24 + h] as u32) * p3) & 255;
            q[o] = (v * 3) >> 8;
            o = o + 1;
        }
    }
    // Pack 128 2-bit trits into 8 u32s (16 trits per u32)
    for w in 0..8 {
        var acc: u32 = 0;
        let base = w * 16;
        for j in 0..16 {
            acc = acc | ((q[base + j] & 3) << ((j * 2) as u32));
        }
        out_q2[q_off + w] = acc;
    }
}

// Stream 3D PTQ1_S expert tensor [K, N, E=256] for 1 layer, unpack on 16 CPU threads, upload to VRAM.
fn pups_stream_ptq1s_layer(
    fd: i64, hdr: const u8[:], gm: const GgufModel&, name: const u8[:],
    b_q2: i64, b_st: i64, b_d: i64, layer: i64,
    raw_tmp: u8[>..]&, s_q2: u32[>..]&, s_st: u32[>..]&, s_d: u32[>..]&
) -> bool {
    let tid = gguf_find_tensor(hdr, gm, name);
    if tid < 0 { return false; }
    let t = gm.tensors[tid];
    let K = t.dim0;
    let N = t.dim1;
    let E = t.dim2;
    let nb = K / 128; // 16 for gate/up, 4 for down
    let total_rows = E * N;
    let nbytes = total_rows * nb * 36;
    raw_tmp.resize(nbytes, 0);
    let _ = goose_file_pread(fd, gm.data_base + t.data_off, raw_tmp);

    s_q2.resize(total_rows * nb * 8, 0);
    s_st.resize(total_rows * nb * 2, 0);
    s_d.resize(total_rows * (nb / 2), 0);

    for r in 0..total_rows {
        let rb_q = r * nb * 8;
        let rb_st = r * nb * 2;
        let rb_d = r * (nb / 2);
        for b in 0..nb {
            let boff = (r * nb + b) * 36;
            pups_unpack_ptq1s_block(raw_tmp, boff, s_q2, rb_q + b * 8);
            let d16 = (raw_tmp[boff + 26] as u32) | ((raw_tmp[boff + 27] as u32) << 8);
            if (b & 1) == 0 {
                s_d[rb_d + (b >> 1)] = d16;
            } else {
                s_d[rb_d + (b >> 1)] = s_d[rb_d + (b >> 1)] | (d16 << 16);
            }
            s_st[rb_st + b * 2]     = rd_u32(raw_tmp, boff + 28) as u32;
            s_st[rb_st + b * 2 + 1] = rd_u32(raw_tmp, boff + 32) as u32;
        }
    }
    vk_upload_u32_at(b_q2, layer * total_rows * nb * 32, s_q2);
    vk_upload_u32_at(b_st, layer * total_rows * nb * 8,  s_st);
    vk_upload_u32_at(b_d,  layer * total_rows * (nb / 2) * 4, s_d);
    return true;
}

fn pups_embed_lookup_single(
    fd: i64, emb_file_off: i64, tok: u32,
    row_raw: u8[>..]&, out_v: f32[>..]&, dst_off: i64, f16_lut: const f32[:]
) {
    let row_bytes: i64 = 64 * 34;
    let _ = goose_file_pread(fd, emb_file_off + (tok as i64) * row_bytes, row_raw);
    for g in 0..64 {
        let boff = g * 34;
        let d16 = (row_raw[boff] as i64) | ((row_raw[boff + 1] as i64) << 8);
        let d = f16_lut[d16];
        for j in 0..32 {
            var q = row_raw[boff + 2 + j] as i32;
            if q >= 128 { q = q - 256; }
            out_v[dst_off + g * 32 + j] = (q as f32) * d;
        }
    }
}

// Host-side Q8_0 row lookup from GGUF file -> replicated across 4 HC streams [8192]
fn pups_embed_lookup(
    fd: i64, emb_file_off: i64, tok: u32,
    row_raw: u8[>..]&, out_hc: f32[>..]&, f16_lut: const f32[:]
) {
    let row_bytes: i64 = 64 * 34; // 2048 / 32 * 34 = 2176 B
    let _ = goose_file_pread(fd, emb_file_off + (tok as i64) * row_bytes, row_raw);
    for g in 0..64 {
        let boff = g * 34;
        let d16 = (row_raw[boff] as i64) | ((row_raw[boff + 1] as i64) << 8);
        let d = f16_lut[d16];
        for j in 0..32 {
            var q = row_raw[boff + 2 + j] as i32;
            if q >= 128 { q = q - 256; }
            let v = (q as f32) * d;
            let c = g * 32 + j;
            out_hc[c]        = v;
            out_hc[2048 + c] = v;
            out_hc[4096 + c] = v;
            out_hc[6144 + c] = v;
        }
    }
}

// Host-side PLE/Engram n-gram hash + 16-row PTQ1_0 lookup (448 B!) -> Q8_1 [2048]
fn pups_ple_lookup_q8(
    fd: i64, ple_file_off: i64, gm: const GgufModel&,
    hist: const u32[:], n_hist: i64, cur_tok: u32,
    row_raw: u8[>..]&, out_q8: u32[>..]&, out_db: f32[>..]&, f16_lut: const f32[:]
) {
    let eos: u64 = 248044;
    let c0: u64 = cur_tok as u64;
    var c1: u64 = eos;
    var c2: u64 = eos;
    if n_hist >= 1 {
        let t1 = hist[n_hist - 1] as u64;
        if t1 != eos {
            c1 = t1;
            if n_hist >= 2 {
                let t2 = hist[n_hist - 2] as u64;
                if t2 != eos { c2 = t2; }
            }
        }
    }
    let m0 = gm.ple_mults[0];
    let m1 = gm.ple_mults[1];
    let m2 = gm.ple_mults[2];
    let mix2 = (c0 * m0) ^ (c1 * m1);
    let mix3 = mix2 ^ (c2 * m2);

    let pow3: u32[5] = [1, 3, 9, 27, 81];
    var vals: f32[128] = [0.0; 128];
    for h in 0..16 {
        let mix = if h < 8 { mix2 } else { mix3 };
        let v_sz = gm.ple_vocabs[h] as u64;
        let row_id = ((mix % v_sz) as i64) + gm.ple_offsets[h];
        // PTQ1_0 block = 28 bytes (24 qs + 2 qh + 2 d)
        let _ = goose_file_pread(fd, ple_file_off + row_id * 28, row_raw);
        let d16 = (row_raw[26] as i64) | ((row_raw[27] as i64) << 8);
        let d = f16_lut[d16];
        var o: i64 = 0;
        for n in 0..5 {
            let p3 = pow3[n];
            for m in 0..16 {
                let v = ((row_raw[m] as u32) * p3) & 255;
                vals[o] = ((((v * 3) >> 8) as i32 - 1) as f32) * d;
                o = o + 1;
            }
        }
        for n in 0..5 {
            let p3 = pow3[n];
            for m in 0..8 {
                let v = ((row_raw[16 + m] as u32) * p3) & 255;
                vals[o] = ((((v * 3) >> 8) as i32 - 1) as f32) * d;
                o = o + 1;
            }
        }
        for n in 0..4 {
            let p3 = pow3[n];
            for hb in 0..2 {
                let v = ((row_raw[24 + hb] as u32) * p3) & 255;
                vals[o] = ((((v * 3) >> 8) as i32 - 1) as f32) * d;
                o = o + 1;
            }
        }
        // Quantize 128 floats into 8 Q8_1 groups of 16
        for g in 0..8 {
            var am: f32 = 0.0;
            for j in 0..16 {
                let av = abs(vals[g * 16 + j]);
                if av > am { am = av; }
            }
            let dq = am / 127.0;
            let inv_d = if am > 1.0e-12 { 127.0 / am } else { 0.0 };
            let g_glob = h * 8 + g;
            out_db[g_glob * 2] = dq;
            out_db[g_glob * 2 + 1] = 0.0;
            for w in 0..4 {
                var acc: u32 = 0;
                for j in 0..4 {
                    var qi = floor(vals[g * 16 + w * 4 + j] * inv_d + 0.5) as i32;
                    if qi > 127 { qi = 127; }
                    if qi < -127 { qi = -127; }
                    acc = acc | (((qi & 255) as u32) << ((j * 8) as u32));
                }
                out_q8[g_glob * 4 + w] = acc;
            }
        }
    }
}

fn run_pups_gpu(
    model_path: const u8[:], hdr: const u8[:], gm: const GgufModel&,
    user_prompt: const u8[:], has_prompt: bool, n_gen_in: i64, max_seq_in: i64, do_profile: bool,
    dflash_path: const u8[:], has_dflash: bool, serve_port: i64
) {
    let t0 = clock_ns();
    let fd = goose_file_open(model_path);
    if fd < 0 { print("llama.goose [pups]: failed to open GGUF"); goose_exit_failure(); }
    if vk_init() != 0 {
        goose_file_close(fd);
        print("llama.goose [pups]: vk_init failed");
        goose_exit_failure();
    }
    vk_print_device();

    let L: i64 = 40;
    let C: i64 = 2048;
    let V: i64 = gm.vocab_size;
    let max_seq: i64 = if max_seq_in >= 512 { max_seq_in } else { 16384 };

    var f16_lut: f32[>..] = [];
    build_f16_lut(f16_lut);

    // 1. Allocate GPU weight buffers (~13.2 GB total, 100% resident in 16 GB RTX 5080 VRAM!)
    // 1a. MoE PTQ1_S experts: Gate [40,256,512,2048], Up [40,256,512,2048], Down [40,256,2048,512]
    let gu_rows = L * 256 * 512;
    let dn_rows = L * 256 * 2048;
    let b_wg_q2 = vk_buf_create(gu_rows * 128 * 4);
    let b_wg_st = vk_buf_create(gu_rows * 32 * 4);
    let b_wg_d  = vk_buf_create(gu_rows * 8 * 4);
    let b_wu_q2 = vk_buf_create(gu_rows * 128 * 4);
    let b_wu_st = vk_buf_create(gu_rows * 32 * 4);
    let b_wu_d  = vk_buf_create(gu_rows * 8 * 4);
    let b_wd_q2 = vk_buf_create(dn_rows * 32 * 4);
    let b_wd_st = vk_buf_create(dn_rows * 8 * 4);
    let b_wd_d  = vk_buf_create(dn_rows * 2 * 4);

    // 1b. HC norms, FP16 down_inject, Q8_0 up (for 40 attn + 40 ffn + 1 head)
    let b_hc_norm = vk_buf_create((L * 2 + 1) * 8192 * 4);
    let b_hc_dn   = vk_buf_create((L * 2 + 1) * 260 * 4096 * 4); // FP16 packed (2 per u32)
    let b_hc_up_q = vk_buf_create((L * 2 + 1) * 8192 * 64 * 4);  // Q8_0 K=256 (8 grps * 8 u32)
    let b_hc_up_s = vk_buf_create((L * 2 + 1) * 8192 * 4 * 4);   // 4 scale pairs/row

    // 1c. 30 GDN layers: attn_qkv_gate [2048->12288] Q8_0, ssm_out [4096->2048] Q8_0, ba [2048->64] FP16, conv1d, ssm_params
    let b_gdn_qkv_q = vk_buf_create(30 * 12288 * 512 * 4);
    let b_gdn_qkv_s = vk_buf_create(30 * 12288 * 32 * 4);
    let b_gdn_out_q = vk_buf_create(30 * 2048 * 1024 * 4);
    let b_gdn_out_s = vk_buf_create(30 * 2048 * 64 * 4);
    let b_gdn_ba    = vk_buf_create(30 * 64 * 1024 * 4); // FP16
    let b_gdn_conv  = vk_buf_create(30 * 4 * 8192 * 4);
    let b_gdn_prm   = vk_buf_create(30 * 192 * 4);       // [ssm_a(32), ssm_dt(32), ssm_norm(128)]

    // 1d. 10 Attention layers: Q [2048->8192], K [2048->512], V [2048->512], O [4096->2048] Q8_0, QK_norm
    let b_att_q_q   = vk_buf_create(10 * 8192 * 512 * 4);
    let b_att_q_s   = vk_buf_create(10 * 8192 * 32 * 4);
    let b_att_k_q   = vk_buf_create(10 * 512 * 512 * 4);
    let b_att_k_s   = vk_buf_create(10 * 512 * 32 * 4);
    let b_att_v_q   = vk_buf_create(10 * 512 * 512 * 4);
    let b_att_v_s   = vk_buf_create(10 * 512 * 32 * 4);
    let b_att_o_q   = vk_buf_create(10 * 2048 * 1024 * 4);
    let b_att_o_s   = vk_buf_create(10 * 2048 * 64 * 4);
    let b_att_qkn   = vk_buf_create(10 * 512 * 4);

    // 1e. Router [40, 256, 2048] FP16 + Shared Expert [40, 512, 2048] gate/up + [40, 2048, 512] down Q8_0 + shexp_gate [40, 2048] FP16
    let b_router    = vk_buf_create(L * 256 * 1024 * 4);
    let b_sh_g_q    = vk_buf_create(L * 512 * 512 * 4);
    let b_sh_g_s    = vk_buf_create(L * 512 * 32 * 4);
    let b_sh_u_q    = vk_buf_create(L * 512 * 512 * 4);
    let b_sh_u_s    = vk_buf_create(L * 512 * 32 * 4);
    let b_sh_d_q    = vk_buf_create(L * 2048 * 128 * 4);
    let b_sh_d_s    = vk_buf_create(L * 2048 * 8 * 4);
    let b_sh_gate   = vk_buf_create(L * 1024 * 4); // FP16 [1, 2048] per layer

    // 1f. PLE (Layer 1): ple_key [2048->8192], ple_val [2048->2048] Q8_0, norms, conv1d
    let b_ple_k_q   = vk_buf_create(8192 * 512 * 4);
    let b_ple_k_s   = vk_buf_create(8192 * 32 * 4);
    let b_ple_v_q   = vk_buf_create(2048 * 512 * 4);
    let b_ple_v_s   = vk_buf_create(2048 * 32 * 4);
    let b_ple_nk    = vk_buf_create(8192 * 4);
    let b_ple_nq    = vk_buf_create(8192 * 4);
    let b_ple_nc    = vk_buf_create(8192 * 4);
    let b_ple_cw    = vk_buf_create(4 * 8192 * 4);

    // 1g. LM head output.weight [2048, V] Q8_0
    let b_lm_q      = vk_buf_create(V * 512 * 4);
    let b_lm_s      = vk_buf_create(V * 32 * 4);

    if b_wg_q2 < 0 || b_wu_q2 < 0 || b_wd_q2 < 0 || b_lm_q < 0 {
        goose_file_close(fd);
        print("llama.goose [pups]: VRAM allocation failed (needs ~13.3 GB VRAM)");
        goose_exit_failure();
    }

    // 2. Stream all 40 layers from GGUF to VRAM (~300 MB scratch RAM, 16 CPU threads!)
    var raw_tmp: u8[>..] = [];
    var f_tmp: f32[>..] = [];
    var u_tmp: u32[>..] = [];
    var s_q8: u32[>..] = [];
    var s_sc: u32[>..] = [];
    var s_d: u32[>..] = [];
    var tname: u8[>..] = [];

    let _ = pups_stream_q8_0_at(fd, hdr, gm, "output.weight", b_lm_q, 0, b_lm_s, 0, raw_tmp, s_q8, s_sc);
    let _ = pups_stream_f32_at(fd, hdr, gm, "output_hc_norm.weight", b_hc_norm, (L * 2) * 8192, raw_tmp, f_tmp);
    // output_hc_down is Q8_0 [8192, 256] -> unpack to FP16 into b_hc_dn slot L*2!
    let tid_hd = gguf_find_tensor(hdr, gm, "output_hc_down.weight");
    if tid_hd >= 0 {
        let thd = gm.tensors[tid_hd];
        raw_tmp.resize(256 * 256 * 34, 0);
        let _ = goose_file_pread(fd, gm.data_base + thd.data_off, raw_tmp);
        u_tmp.resize(260 * 4096, 0);
        for r in 0..256 {
            for g in 0..256 {
                let boff = (r * 256 + g) * 34;
                let d = f16_lut[(raw_tmp[boff] as i64) | ((raw_tmp[boff + 1] as i64) << 8)];
                for j in 0..16 {
                    var q0 = raw_tmp[boff + 2 + j * 2] as i32; if q0 >= 128 { q0 = q0 - 256; }
                    var q1 = raw_tmp[boff + 2 + j * 2 + 1] as i32; if q1 >= 128 { q1 = q1 - 256; }
                    u_tmp[r * 4096 + g * 16 + j] = pups_f32_to_f16((q0 as f32) * d) | (pups_f32_to_f16((q1 as f32) * d) << 16);
                }
            }
        }
        vk_upload_u32_at(b_hc_dn, (L * 2) * 260 * 4096 * 4, u_tmp);
    }
    let _ = pups_stream_q8_0_at(fd, hdr, gm, "output_hc_up.weight", b_hc_up_q, (L * 2) * 8192 * 64, b_hc_up_s, (L * 2) * 8192 * 4, raw_tmp, s_q8, s_sc);

    var gdn_idx: i64 = 0;
    var att_idx: i64 = 0;
    for l in 0..L {
        let ha = l * 2;
        let hf = l * 2 + 1;
        pups_tname(tname, l, "hc_attn_norm.weight");        let _ = pups_stream_f32_at(fd, hdr, gm, tname, b_hc_norm, ha * 8192, raw_tmp, f_tmp);
        pups_tname(tname, l, "hc_attn_down_inject.weight"); let _ = pups_stream_f32_as_f16_at(fd, hdr, gm, tname, b_hc_dn, ha * 260 * 4096, raw_tmp, u_tmp);
        pups_tname(tname, l, "hc_attn_up.weight");          let _ = pups_stream_q8_0_at(fd, hdr, gm, tname, b_hc_up_q, ha * 8192 * 64, b_hc_up_s, ha * 8192 * 4, raw_tmp, s_q8, s_sc);
        pups_tname(tname, l, "hc_ffn_norm.weight");         let _ = pups_stream_f32_at(fd, hdr, gm, tname, b_hc_norm, hf * 8192, raw_tmp, f_tmp);
        pups_tname(tname, l, "hc_ffn_down_inject.weight");  let _ = pups_stream_f32_as_f16_at(fd, hdr, gm, tname, b_hc_dn, hf * 260 * 4096, raw_tmp, u_tmp);
        pups_tname(tname, l, "hc_ffn_up.weight");           let _ = pups_stream_q8_0_at(fd, hdr, gm, tname, b_hc_up_q, hf * 8192 * 64, b_hc_up_s, hf * 8192 * 4, raw_tmp, s_q8, s_sc);

        if l == 1 {
            let _ = pups_stream_q8_0_at(fd, hdr, gm, "blk.1.ple_key.weight",   b_ple_k_q, 0, b_ple_k_s, 0, raw_tmp, s_q8, s_sc);
            let _ = pups_stream_q8_0_at(fd, hdr, gm, "blk.1.ple_value.weight", b_ple_v_q, 0, b_ple_v_s, 0, raw_tmp, s_q8, s_sc);
            let _ = pups_stream_f32_at(fd, hdr, gm, "blk.1.ple_norm_key.weight",   b_ple_nk, 0, raw_tmp, f_tmp);
            let _ = pups_stream_f32_at(fd, hdr, gm, "blk.1.ple_norm_query.weight", b_ple_nq, 0, raw_tmp, f_tmp);
            let _ = pups_stream_f32_at(fd, hdr, gm, "blk.1.ple_norm_conv.weight",  b_ple_nc, 0, raw_tmp, f_tmp);
            let _ = pups_stream_f32_at(fd, hdr, gm, "blk.1.ple_conv1d.weight",     b_ple_cw, 0, raw_tmp, f_tmp);
        }

        if (l % 4) != 3 {
            pups_tname(tname, l, "attn_qkv_gate.weight");  let _ = pups_stream_q8_0_at(fd, hdr, gm, tname, b_gdn_qkv_q, gdn_idx * 12288 * 512, b_gdn_qkv_s, gdn_idx * 12288 * 32, raw_tmp, s_q8, s_sc);
            pups_tname(tname, l, "ssm_out.weight");        let _ = pups_stream_q8_0_at(fd, hdr, gm, tname, b_gdn_out_q, gdn_idx * 2048 * 1024, b_gdn_out_s, gdn_idx * 2048 * 64, raw_tmp, s_q8, s_sc);
            pups_tname(tname, l, "ssm_beta_alpha.weight"); let _ = pups_stream_f32_as_f16_at(fd, hdr, gm, tname, b_gdn_ba, gdn_idx * 64 * 1024, raw_tmp, u_tmp);
            pups_tname(tname, l, "ssm_conv1d.weight");     let _ = pups_stream_f32_at(fd, hdr, gm, tname, b_gdn_conv, gdn_idx * 4 * 8192, raw_tmp, f_tmp);
            pups_tname(tname, l, "ssm_a");                 let _ = pups_stream_f32_at(fd, hdr, gm, tname, b_gdn_prm, gdn_idx * 192, raw_tmp, f_tmp);
            pups_tname(tname, l, "ssm_dt.bias");           let _ = pups_stream_f32_at(fd, hdr, gm, tname, b_gdn_prm, gdn_idx * 192 + 32, raw_tmp, f_tmp);
            pups_tname(tname, l, "ssm_norm.weight");       let _ = pups_stream_f32_at(fd, hdr, gm, tname, b_gdn_prm, gdn_idx * 192 + 64, raw_tmp, f_tmp);
            gdn_idx = gdn_idx + 1;
        } else {
            pups_tname(tname, l, "attn_q.weight");         let _ = pups_stream_q8_0_at(fd, hdr, gm, tname, b_att_q_q, att_idx * 8192 * 512, b_att_q_s, att_idx * 8192 * 32, raw_tmp, s_q8, s_sc);
            pups_tname(tname, l, "attn_k.weight");         let _ = pups_stream_q8_0_at(fd, hdr, gm, tname, b_att_k_q, att_idx * 512 * 512, b_att_k_s, att_idx * 512 * 32, raw_tmp, s_q8, s_sc);
            pups_tname(tname, l, "attn_v.weight");         let _ = pups_stream_q8_0_at(fd, hdr, gm, tname, b_att_v_q, att_idx * 512 * 512, b_att_v_s, att_idx * 512 * 32, raw_tmp, s_q8, s_sc);
            pups_tname(tname, l, "attn_output.weight");    let _ = pups_stream_q8_0_at(fd, hdr, gm, tname, b_att_o_q, att_idx * 2048 * 1024, b_att_o_s, att_idx * 2048 * 64, raw_tmp, s_q8, s_sc);
            pups_tname(tname, l, "attn_q_norm.weight");    let _ = pups_stream_f32_at(fd, hdr, gm, tname, b_att_qkn, att_idx * 512, raw_tmp, f_tmp);
            pups_tname(tname, l, "attn_k_norm.weight");    let _ = pups_stream_f32_at(fd, hdr, gm, tname, b_att_qkn, att_idx * 512 + 256, raw_tmp, f_tmp);
            att_idx = att_idx + 1;
        }

        pups_tname(tname, l, "ffn_gate_inp.weight");       let _ = pups_stream_f32_as_f16_at(fd, hdr, gm, tname, b_router, l * 256 * 1024, raw_tmp, u_tmp);
        pups_tname(tname, l, "ffn_gate_shexp.weight");     let _ = pups_stream_q8_0_at(fd, hdr, gm, tname, b_sh_g_q, l * 512 * 512, b_sh_g_s, l * 512 * 32, raw_tmp, s_q8, s_sc);
        pups_tname(tname, l, "ffn_up_shexp.weight");       let _ = pups_stream_q8_0_at(fd, hdr, gm, tname, b_sh_u_q, l * 512 * 512, b_sh_u_s, l * 512 * 32, raw_tmp, s_q8, s_sc);
        pups_tname(tname, l, "ffn_down_shexp.weight");     let _ = pups_stream_q8_0_at(fd, hdr, gm, tname, b_sh_d_q, l * 2048 * 128, b_sh_d_s, l * 2048 * 8, raw_tmp, s_q8, s_sc);
        pups_tname(tname, l, "ffn_gate_inp_shexp.weight"); let _ = pups_stream_f32_as_f16_at(fd, hdr, gm, tname, b_sh_gate, l * 1024, raw_tmp, u_tmp);

        pups_tname(tname, l, "ffn_gate_exps.weight");      let _ = pups_stream_ptq1s_layer(fd, hdr, gm, tname, b_wg_q2, b_wg_st, b_wg_d, l, raw_tmp, s_q8, s_sc, s_d);
        pups_tname(tname, l, "ffn_up_exps.weight");        let _ = pups_stream_ptq1s_layer(fd, hdr, gm, tname, b_wu_q2, b_wu_st, b_wu_d, l, raw_tmp, s_q8, s_sc, s_d);
        pups_tname(tname, l, "ffn_down_exps.weight");      let _ = pups_stream_ptq1s_layer(fd, hdr, gm, tname, b_wd_q2, b_wd_st, b_wd_d, l, raw_tmp, s_q8, s_sc, s_d);
    }

    let t_load = ((clock_ns() - t0) as f64) / 1.0e6;
    var lmsg: u8[>..] = [];
    format(lmsg, "llama.goose [Pack of Pups 35B-A3B PTQ1_S]: streamed 40L (256x8 experts, 13.3 GB VRAM) in ", t_load, " ms");
    print(lmsg);

    // 3. Static tables (Sign512, Sign2048, StepLut, CosSin for partial RoPE n_rot=64, theta=1e7)
    let b_sign512 = vk_buf_create(512 * 4);
    let b_sign2048 = vk_buf_create(2048 * 4);
    f_tmp.resize(512, 1.0);
    for i in 0..512 { if i < gm.hadamard_signs.len { f_tmp[i] = gm.hadamard_signs[i] as f32; } }
    vk_upload_f32(b_sign512, f_tmp);
    f_tmp.resize(2048, 1.0);
    for i in 0..2048 { if 512 + i < gm.hadamard_signs.len { f_tmp[i] = gm.hadamard_signs[512 + i] as f32; } }
    vk_upload_f32(b_sign2048, f_tmp);

    let b_step_lut = vk_buf_create(20 * 4);
    vk_upload_f32(b_step_lut, [
        0.5212848, 0.5212848, 0.66149724, 0.7236136, 0.7606424,
        0.89164203, 0.89164203, 0.92337936, 0.9374395, 0.94582105,
        1.310256, 1.310256, 1.2193841, 1.1791264, 1.155128,
        1.8389428, 1.8389428, 1.5932221, 1.4843639, 1.4194714
    ]);

    let b_cossin = vk_buf_create(max_seq * 64 * 4);
    f_tmp.resize(max_seq * 64, 0.0);
    let theta: f64 = 10000000.0;
    for p in 0..max_seq {
        for i in 0..32 {
            let freq = 1.0 / pow(theta, (2.0 * (i as f64)) / 64.0);
            let ang = (p as f64) * freq;
            f_tmp[p * 64 + i * 2]     = cos(ang) as f32;
            f_tmp[p * 64 + i * 2 + 1] = sin(ang) as f32;
        }
    }
    vk_upload_f32(b_cossin, f_tmp);

    // 4. Activation, KV, DeltaNet state & host-visible I/O buffers
    let b_res_hc   = vk_buf_create_host(8192 * 4);
    let b_ple_q8   = vk_buf_create_host(512 * 4);
    let b_ple_db   = vk_buf_create_host(256 * 4);
    let b_pos_buf  = vk_buf_create_host(8);
    let b_out_tok  = vk_buf_create_host(4);

    let b_xn       = vk_buf_create(8192 * 4);
    let b_xn_q8    = vk_buf_create(2048 * 4);
    let b_xn_db    = vk_buf_create(1024 * 4);
    let b_lo_inj   = vk_buf_create(260 * 4);
    let b_lo_q8    = vk_buf_create(64 * 4);
    let b_lo_db    = vk_buf_create(32 * 4);
    let b_hc_gate  = vk_buf_create(8192 * 4);
    let b_cur      = vk_buf_create(2048 * 4);
    let b_cur_q8   = vk_buf_create(512 * 4);
    let b_cur_db   = vk_buf_create(256 * 4);
    let b_qkvz     = vk_buf_create(12288 * 4);
    let b_ba       = vk_buf_create(64 * 4);
    let b_att_q    = vk_buf_create(8192 * 4);
    let b_att_k    = vk_buf_create(512 * 4);
    let b_att_v    = vk_buf_create(512 * 4);
    let b_mid_q8   = vk_buf_create(1024 * 4);
    let b_mid_db   = vk_buf_create(512 * 4);
    let b_blk_out  = vk_buf_create(2048 * 4);
    let b_ple_key  = vk_buf_create(8192 * 4);
    let b_ple_val  = vk_buf_create(2048 * 4);
    let b_ple_cst  = vk_buf_create(9 * 8192 * 4);
    let b_gdn_cst  = vk_buf_create(30 * 3 * 8192 * 4);
    let b_gdn_sst  = vk_buf_create(30 * 32 * 128 * 128 * 4);
    let b_k_cache  = vk_buf_create(10 * max_seq * 256 * 4); // Packed 2xF16 KV-cache (2x smaller!)
    let b_v_cache  = vk_buf_create(10 * max_seq * 256 * 4); // Packed 2xF16 KV-cache (2x smaller!)
    let b_router_o = vk_buf_create(256 * 4);
    let b_cur_rot  = vk_buf_create(512 * 4);
    let b_cur_rdb  = vk_buf_create(128 * 4);
    let b_top_ids  = vk_buf_create(8 * 4);
    let b_top_w    = vk_buf_create(8 * 4);
    let b_moe_mid  = vk_buf_create(8 * 512 * 4);
    let b_mid_mq8  = vk_buf_create(8 * 128 * 4);
    let b_mid_mdb  = vk_buf_create(8 * 32 * 4);
    let b_sh_g     = vk_buf_create(512 * 4);
    let b_sh_u     = vk_buf_create(512 * 4);
    let b_sh_q8    = vk_buf_create(128 * 4);
    let b_sh_db    = vk_buf_create(64 * 4);
    let b_sh_out   = vk_buf_create(2048 * 4);
    let b_sh_gt    = vk_buf_create(4);
    let b_logits   = vk_buf_create(V * 4);
    let b_pval     = vk_buf_create(64 * 4);
    let b_pidx     = vk_buf_create(64 * 4);

    // Zero recurrent/conv states
    f_tmp.resize(9 * 8192, 0.0); vk_upload_f32(b_ple_cst, f_tmp);
    f_tmp.resize(30 * 3 * 8192, 0.0); vk_upload_f32(b_gdn_cst, f_tmp);
    f_tmp.resize(32 * 128 * 128, 0.0);
    for gl in 0..30 { vk_upload_f32_at(b_gdn_sst, gl * 32 * 128 * 128 * 4, f_tmp); }

    // 5. Create & bind pipelines + record ALL 40 layers into ONE reusable Vulkan command buffer!
    let c_silu0 = pups_u32_1(0);
    let c_silu1 = pups_u32_1(1);
    let p_hc_silu = vk_pipe_create(SHADER_PUPS_SILU_Q8, 3, 2);
    vk_pipe_bind(p_hc_silu, [b_lo_inj, b_lo_inj, c_silu0], [b_lo_q8, b_lo_db]);

    let p_sh_swiglu = vk_pipe_create(SHADER_PUPS_SILU_Q8, 3, 2);
    vk_pipe_bind(p_sh_swiglu, [b_sh_g, b_sh_u, c_silu1], [b_sh_q8, b_sh_db]);

    let p_hc_mix = vk_pipe_create(SHADER_PUPS_HC_MIX_Q8, 2, 3);
    vk_pipe_bind(p_hc_mix, [b_xn, b_hc_gate], [b_cur, b_cur_q8, b_cur_db]);

    let p_hc_comb = vk_pipe_create(SHADER_PUPS_HC_COMBINE, 2, 1);
    vk_pipe_bind(p_hc_comb, [b_blk_out, b_lo_inj], [b_res_hc]);

    let p_ple_k = vk_pipe_create(SHADER_PUPS_GEMV_Q8_0, 5, 1);
    vk_pipe_bind(p_ple_k, [b_ple_q8, b_ple_db, b_ple_k_q, b_ple_k_s, pups_u32_4(8192, 64, 0, 0)], [b_ple_key]);

    let p_ple_v = vk_pipe_create(SHADER_PUPS_GEMV_Q8_0, 5, 1);
    vk_pipe_bind(p_ple_v, [b_ple_q8, b_ple_db, b_ple_v_q, b_ple_v_s, pups_u32_4(2048, 64, 0, 0)], [b_ple_val]);

    let p_ple_st = vk_pipe_create(SHADER_PUPS_PLE_STEP, 6, 2);
    vk_pipe_bind(p_ple_st, [b_ple_key, b_ple_val, b_ple_nk, b_ple_nq, b_ple_nc, b_ple_cw], [b_res_hc, b_ple_cst]);

    let p_rt_fwht = vk_pipe_create(SHADER_PUPS_ROUTER_FWHT2048, 3, 4);
    vk_pipe_bind(p_rt_fwht, [b_cur, b_router_o, b_sign2048], [b_cur_rot, b_cur_rdb, b_top_ids, b_top_w]);

    let p_fwht512 = vk_pipe_create(SHADER_PUPS_FWHT512_MOE, 2, 2);
    vk_pipe_bind(p_fwht512, [b_moe_mid, b_sign512], [b_mid_mq8, b_mid_mdb]);

    let p_lm = vk_pipe_create(SHADER_PUPS_GEMV_Q8_0, 5, 1);
    vk_pipe_bind(p_lm, [b_cur_q8, b_cur_db, b_lm_q, b_lm_s, pups_u32_4(V as u32, 64, 0, 0)], [b_logits]);

    let p_arg1 = vk_pipe_create(SHADER_PUPS_ARGMAX_P1, 2, 2);
    vk_pipe_bind(p_arg1, [b_logits, pups_u32_1(V as u32)], [b_pval, b_pidx]);

    let p_arg2 = vk_pipe_create(SHADER_PUPS_ARGMAX_P2, 2, 1);
    vk_pipe_bind(p_arg2, [b_pval, b_pidx], [b_out_tok]);

    // Save layer-0 & layer-3 pipes for optional --profile breakdown
    var pr_hn: i64 = -1; var pr_hd: i64 = -1; var pr_hu: i64 = -1;
    var pr_qkv: i64 = -1; var pr_gdn: i64 = -1; var pr_go: i64 = -1;
    var pr_aq: i64 = -1; var pr_qa: i64 = -1; var pr_ao: i64 = -1;
    var pr_rt: i64 = -1; var pr_mgu: i64 = -1; var pr_mdn: i64 = -1; var pr_sd: i64 = -1;

    // Optional: Load 5-layer DFlash-2 drafter (294 MB VRAM, B=8) directly from `.basalt`!
    var df = QwenDf2 {
        ok: false, has_selector: false, use_dvocab: false, sel_fd: -1, vocab_size: 0, pred_cb_off: 0, succ_cb_off: 0,
        n_dv_base: 0, n_dv_cap: 0, n_dv_cur: 0, b_dvocab: -1, b_dv_cfg: -1,
        b_tfeat: -1, b_df_x: -1, b_dyn_inj: -1, b_dyn_drf: -1, b_df_toks: -1,
        b_top16_val: -1, b_top16_idx: -1, b_sel_gate: -1, b_k_cache: -1, b_v_cache: -1,
        b_fc_q: -1, b_fc_s: -1, b_norms: -1, b_kn: -1, b_k_q: -1, b_k_s: -1,
        b_v_q: -1, b_v_s: -1, b_cossin: -1, max_seq: 0,
        bf16_lut: [], pred_cb: [], succ_cb: [],
        dvocab_ids: [], in_dv_base: [], in_dv_cur: [], ctx_toks: []
    };
    if has_dflash {
        if !qdf2_init_from_basalt(dflash_path, V, max_seq, b_lm_q, b_lm_s, false, df) {
            print("llama.goose [pups]: warning: failed to load DFlash-2 from --dflash, falling back to B=1");
        }
    }

    // Record ALL 40 layers + final HC head + LM head + Argmax into Slot 0!
    vk_cmd_select(0);
    vk_cmd_begin_reusable();
    gdn_idx = 0;
    att_idx = 0;

    // Layer 0 initial HC Attn Norm (layers 2..39 & final head fuse HC_COMBINE + HC_NORM!)
    let p_hn0 = vk_pipe_create(SHADER_PUPS_HC_NORM_Q8, 3, 3);
    vk_pipe_bind(p_hn0, [b_res_hc, b_hc_norm, pups_u32_1(0)], [b_xn, b_xn_q8, b_xn_db]);
    pr_hn = p_hn0;
    vk_cmd_dispatch(p_hn0, 4, 1, 1); vk_cmd_barrier();

    for l in 0..L {
        let ha = (l * 2) as u32;
        if l == 1 {
            vk_cmd_dispatch(p_ple_k, 8192 / 4, 1, 1);
            vk_cmd_dispatch(p_ple_v, 2048 / 4, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_ple_st, 4, 1, 1); vk_cmd_barrier();
            let p_hn1 = vk_pipe_create(SHADER_PUPS_HC_NORM_Q8, 3, 3);
            vk_pipe_bind(p_hn1, [b_res_hc, b_hc_norm, pups_u32_1(ha * 8192)], [b_xn, b_xn_q8, b_xn_db]);
            vk_cmd_dispatch(p_hn1, 4, 1, 1); vk_cmd_barrier();
        }
        // HC Attn Mix (fused HC_DOWN + SiLU + Q8_1 -> HC_UP -> HC_MIX)
        let p_hd = vk_pipe_create(SHADER_PUPS_HC_DOWN_SILU_Q8, 3, 3);
        vk_pipe_bind(p_hd, [b_xn, b_hc_dn, pups_u32_2(260, ha * 260 * 4096)], [b_lo_inj, b_lo_q8, b_lo_db]);
        let p_hu = vk_pipe_create(SHADER_PUPS_GEMV_Q8_0, 5, 1);
        vk_pipe_bind(p_hu, [b_lo_q8, b_lo_db, b_hc_up_q, b_hc_up_s, pups_u32_4(8192, 8, ha * 8192 * 16, ha * 8192 * 4)], [b_hc_gate]);
        if l == 0 { pr_hd = p_hd; pr_hu = p_hu; }

        vk_cmd_dispatch(p_hd, 17, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_hu, 2048, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_hc_mix, 8, 1, 1); vk_cmd_barrier();
        if df.ok && (l == 20 || l == 24 || l == 28 || l == 32 || l == 36) {
            let fslot: u32 = ((l - 20) / 4) as u32;
            let p_cap = vk_pipe_create(SHADER_QDF2_COPY_TAP_B8, 2, 1);
            vk_pipe_bind(p_cap, [b_cur, pups_u32_1(fslot)], [df.b_tfeat]);
            vk_cmd_dispatch(p_cap, 8, 1, 1); vk_cmd_barrier();
        }

        // Attention or Gated DeltaNet
        if (l % 4) != 3 {
            let gl = gdn_idx as u32;
            let p_qkv = vk_pipe_create(SHADER_PUPS_GEMV_Q8_0, 5, 1);
            vk_pipe_bind(p_qkv, [b_cur_q8, b_cur_db, b_gdn_qkv_q, b_gdn_qkv_s, pups_u32_4(12288, 64, gl * 12288 * 128, gl * 12288 * 32)], [b_qkvz]);
            let p_ba = vk_pipe_create(SHADER_PUPS_GEMV_F16, 3, 1);
            vk_pipe_bind(p_ba, [b_cur, b_gdn_ba, pups_u32_4(64, 2048, gl * 64 * 1024, 0)], [b_ba]);
            let c_gl = pups_u32_1(gl);
            let p_gdn = vk_pipe_create(SHADER_PUPS_GDN_STEP, 5, 4);
            vk_pipe_bind(p_gdn, [b_qkvz, b_ba, b_gdn_conv, b_gdn_prm, c_gl], [b_gdn_cst, b_gdn_sst, b_mid_q8, b_mid_db]);
            let p_sh = vk_pipe_create(SHADER_PUPS_GDN_SHIFT_QK, 2, 1);
            vk_pipe_bind(p_sh, [b_qkvz, c_gl], [b_gdn_cst]);
            let p_go = vk_pipe_create(SHADER_PUPS_GEMV_Q8_0, 5, 1);
            vk_pipe_bind(p_go, [b_mid_q8, b_mid_db, b_gdn_out_q, b_gdn_out_s, pups_u32_4(2048, 128, gl * 2048 * 256, gl * 2048 * 64)], [b_blk_out]);

            if l == 0 { pr_qkv = p_qkv; pr_gdn = p_gdn; pr_go = p_go; }
            vk_cmd_dispatch(p_qkv, 3072, 1, 1);
            vk_cmd_dispatch(p_ba, 16, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_gdn, 32, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_sh, 16, 1, 1);
            vk_cmd_dispatch(p_go, 512, 1, 1); vk_cmd_barrier();
            gdn_idx = gdn_idx + 1;
        } else {
            let al = att_idx as u32;
            let p_aq = vk_pipe_create(SHADER_PUPS_GEMV_Q8_0, 5, 1);
            vk_pipe_bind(p_aq, [b_cur_q8, b_cur_db, b_att_q_q, b_att_q_s, pups_u32_4(8192, 64, al * 8192 * 128, al * 8192 * 32)], [b_att_q]);
            let p_ak = vk_pipe_create(SHADER_PUPS_GEMV_Q8_0, 5, 1);
            vk_pipe_bind(p_ak, [b_cur_q8, b_cur_db, b_att_k_q, b_att_k_s, pups_u32_4(512, 64, al * 512 * 128, al * 512 * 32)], [b_att_k]);
            let p_av = vk_pipe_create(SHADER_PUPS_GEMV_Q8_0, 5, 1);
            vk_pipe_bind(p_av, [b_cur_q8, b_cur_db, b_att_v_q, b_att_v_s, pups_u32_4(512, 64, al * 512 * 128, al * 512 * 32)], [b_att_v]);
            let p_qa = vk_pipe_create(SHADER_PUPS_QSA_ATTN, 7, 4);
            vk_pipe_bind(p_qa, [b_att_q, b_att_k, b_att_v, b_att_qkn, b_cossin, b_pos_buf, pups_u32_2(al, max_seq as u32)], [b_k_cache, b_v_cache, b_mid_q8, b_mid_db]);
            let p_ao = vk_pipe_create(SHADER_PUPS_GEMV_Q8_0, 5, 1);
            vk_pipe_bind(p_ao, [b_mid_q8, b_mid_db, b_att_o_q, b_att_o_s, pups_u32_4(2048, 128, al * 2048 * 256, al * 2048 * 64)], [b_blk_out]);

            if l == 3 { pr_aq = p_aq; pr_qa = p_qa; pr_ao = p_ao; }
            vk_cmd_dispatch(p_aq, 2048, 1, 1);
            vk_cmd_dispatch(p_ak, 128, 1, 1);
            vk_cmd_dispatch(p_av, 128, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_qa, 16, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_ao, 512, 1, 1); vk_cmd_barrier();
            att_idx = att_idx + 1;
        }
        // Fused Attn HC_COMBINE + FFN HC_NORM + FFN HC_DOWN_SILU_Q8 -> HC_UP -> HC_MIX!
        let hf = (l * 2 + 1) as u32;
        let p_cn_f = vk_pipe_create(SHADER_PUPS_HC_COMBINE_NORM, 4, 2);
        vk_pipe_bind(p_cn_f, [b_blk_out, b_lo_inj, b_hc_norm, pups_u32_1(hf * 8192)], [b_res_hc, b_xn]);
        let p_fd = vk_pipe_create(SHADER_PUPS_HC_DOWN_SILU_Q8, 3, 3);
        vk_pipe_bind(p_fd, [b_xn, b_hc_dn, pups_u32_2(260, hf * 260 * 4096)], [b_lo_inj, b_lo_q8, b_lo_db]);
        let p_fu = vk_pipe_create(SHADER_PUPS_GEMV_Q8_0, 5, 1);
        vk_pipe_bind(p_fu, [b_lo_q8, b_lo_db, b_hc_up_q, b_hc_up_s, pups_u32_4(8192, 8, hf * 8192 * 16, hf * 8192 * 4)], [b_hc_gate]);

        vk_cmd_dispatch(p_cn_f, 4, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_fd, 17, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_fu, 2048, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_hc_mix, 8, 1, 1); vk_cmd_barrier();

        // MoE Router + Shared Expert Gate/Up/GateScalar (parallel!)
        let lu = l as u32;
        let c_lu = pups_u32_1(lu);
        let p_rt = vk_pipe_create(SHADER_PUPS_GEMV_F16, 3, 1);
        vk_pipe_bind(p_rt, [b_cur, b_router, pups_u32_4(256, 2048, lu * 256 * 1024, 0)], [b_router_o]);
        let p_sg = vk_pipe_create(SHADER_PUPS_GEMV_Q8_0, 5, 1);
        vk_pipe_bind(p_sg, [b_cur_q8, b_cur_db, b_sh_g_q, b_sh_g_s, pups_u32_4(512, 64, lu * 512 * 128, lu * 512 * 32)], [b_sh_g]);
        let p_su = vk_pipe_create(SHADER_PUPS_GEMV_Q8_0, 5, 1);
        vk_pipe_bind(p_su, [b_cur_q8, b_cur_db, b_sh_u_q, b_sh_u_s, pups_u32_4(512, 64, lu * 512 * 128, lu * 512 * 32)], [b_sh_u]);
        let p_sgt = vk_pipe_create(SHADER_PUPS_GEMV_F16, 3, 1);
        vk_pipe_bind(p_sgt, [b_cur, b_sh_gate, pups_u32_4(1, 2048, lu * 1024, 0)], [b_sh_gt]);

        vk_cmd_dispatch(p_rt, 64, 1, 1);
        vk_cmd_dispatch(p_sg, 128, 1, 1);
        vk_cmd_dispatch(p_su, 128, 1, 1);
        vk_cmd_dispatch(p_sgt, 1, 1, 1); vk_cmd_barrier();

        vk_cmd_dispatch(p_rt_fwht, 4, 1, 1);
        vk_cmd_dispatch(p_sh_swiglu, 2, 1, 1); vk_cmd_barrier();

        let p_mgu = vk_pipe_create(SHADER_PUPS_MOE_PTQ1S_GATE_UP, 11, 1);
        vk_pipe_bind(p_mgu, [b_cur_rot, b_cur_rdb, b_top_ids, b_wg_q2, b_wg_st, b_wg_d, b_wu_q2, b_wu_st, b_wu_d, b_step_lut, c_lu], [b_moe_mid]);

        let p_sd = vk_pipe_create(SHADER_PUPS_GEMV_Q8_0, 5, 1);
        vk_pipe_bind(p_sd, [b_sh_q8, b_sh_db, b_sh_d_q, b_sh_d_s, pups_u32_4(2048, 16, lu * 2048 * 32, lu * 2048 * 8)], [b_sh_out]);

        vk_cmd_dispatch(p_mgu, 128, 8, 1);
        vk_cmd_dispatch(p_sd, 512, 1, 1); vk_cmd_barrier();

        vk_cmd_dispatch(p_fwht512, 8, 1, 1); vk_cmd_barrier();

        let p_mdn = vk_pipe_create(SHADER_PUPS_MOE_PTQ1S_DOWN, 11, 1);
        vk_pipe_bind(p_mdn, [b_mid_mq8, b_mid_mdb, b_top_ids, b_top_w, b_wd_q2, b_wd_st, b_wd_d, b_step_lut, b_sh_out, b_sh_gt, c_lu], [b_blk_out]);

        if l == 0 { pr_rt = p_rt; pr_mgu = p_mgu; pr_mdn = p_mdn; pr_sd = p_sd; }
        vk_cmd_dispatch(p_mdn, 512, 1, 1); vk_cmd_barrier();
        if l == 0 {
            vk_cmd_dispatch(p_hc_comb, 8, 1, 1); vk_cmd_barrier();
        } else {
            let h_next = ((l + 1) * 2) as u32;
            let p_cn_n = vk_pipe_create(SHADER_PUPS_HC_COMBINE_NORM, 4, 2);
            vk_pipe_bind(p_cn_n, [b_blk_out, b_lo_inj, b_hc_norm, pups_u32_1(h_next * 8192)], [b_res_hc, b_xn]);
            vk_cmd_dispatch(p_cn_n, 4, 1, 1); vk_cmd_barrier();
        }
    }

    // Final HC Head Mix (already normed by layer 39's fused HC_COMBINE_NORM!) + LM Head + Argmax!
    let hh = (L * 2) as u32;
    let p_h_d = vk_pipe_create(SHADER_PUPS_HC_DOWN_SILU_Q8, 3, 3);
    vk_pipe_bind(p_h_d, [b_xn, b_hc_dn, pups_u32_2(256, hh * 260 * 4096)], [b_lo_inj, b_lo_q8, b_lo_db]);
    let p_h_u = vk_pipe_create(SHADER_PUPS_GEMV_Q8_0, 5, 1);
    vk_pipe_bind(p_h_u, [b_lo_q8, b_lo_db, b_hc_up_q, b_hc_up_s, pups_u32_4(8192, 8, hh * 8192 * 16, hh * 8192 * 4)], [b_hc_gate]);

    vk_cmd_dispatch(p_h_d, 16, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_h_u, 2048, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_hc_mix, 8, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_lm, ((V + 3) / 4) as u32, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_arg1, 64, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_arg2, 1, 1, 1);
    vk_cmd_end();

    // 5b. If DFlash-2 is active, allocate B=8 verify scratch (~110 MB) + record Slot 3 (Verify) & Slot 4 (Commit)!
    var b8_res_hc: i64 = -1; var b8_ple_q8: i64 = -1; var b8_ple_db: i64 = -1;
    var b8_ver_toks: i64 = -1; var b8_n_acc: i64 = -1;
    if df.ok {
        b8_res_hc   = vk_buf_create_host(8 * 8192 * 4);
        b8_ple_q8   = vk_buf_create_host(8 * 512 * 4);
        b8_ple_db   = vk_buf_create_host(8 * 256 * 4);
        b8_ver_toks = vk_buf_create_host(8 * 4);
        b8_n_acc    = vk_buf_create_host(4);

        let b8_xn       = vk_buf_create(8 * 8192 * 4);
        let b8_lo_inj   = vk_buf_create(8 * 260 * 4);
        let b8_lo_q8    = vk_buf_create(8 * 64 * 4);
        let b8_lo_db    = vk_buf_create(8 * 32 * 4);
        let b8_hc_gate  = vk_buf_create(8 * 8192 * 4);
        let b8_cur      = vk_buf_create(8 * 2048 * 4);
        let b8_cur_q8   = vk_buf_create(8 * 512 * 4);
        let b8_cur_db   = vk_buf_create(8 * 256 * 4);
        let b8_qkvz     = vk_buf_create(8 * 12288 * 4);
        let b8_ba       = vk_buf_create(8 * 64 * 4);
        let b8_att_q    = vk_buf_create(8 * 8192 * 4);
        let b8_att_k    = vk_buf_create(8 * 512 * 4);
        let b8_att_v    = vk_buf_create(8 * 512 * 4);
        let b8_mid_q8   = vk_buf_create(8 * 1024 * 4);
        let b8_mid_db   = vk_buf_create(8 * 512 * 4);
        let b8_blk_out  = vk_buf_create(8 * 2048 * 4);
        let b8_ple_key  = vk_buf_create(8 * 8192 * 4);
        let b8_ple_val  = vk_buf_create(8 * 2048 * 4);
        let b8_ple_gn   = vk_buf_create(8 * 8192 * 4);
        let b8_ssm_work = vk_buf_create(32 * 128 * 128 * 4);
        let b8_k_hist   = vk_buf_create(30 * 32 * 8 * 128 * 4);
        let b8_del_hist = vk_buf_create(30 * 32 * 8 * 128 * 4);
        let b8_dec_hist = vk_buf_create(30 * 32 * 8 * 4);
        let b8_qkv_hist = vk_buf_create(30 * 8 * 8192 * 4);
        let b8_router_o = vk_buf_create(8 * 256 * 4);
        let b8_cur_rot  = vk_buf_create(8 * 512 * 4);
        let b8_cur_rdb  = vk_buf_create(8 * 128 * 4);
        let b8_top_ids  = vk_buf_create(8 * 8 * 4);
        let b8_top_w    = vk_buf_create(8 * 8 * 4);
        let b8_moe_mid  = vk_buf_create(8 * 8 * 512 * 4);
        let b8_mid_mq8  = vk_buf_create(8 * 8 * 128 * 4);
        let b8_mid_mdb  = vk_buf_create(8 * 8 * 32 * 4);
        let b8_sh_g     = vk_buf_create(8 * 512 * 4);
        let b8_sh_u     = vk_buf_create(8 * 512 * 4);
        let b8_sh_q8    = vk_buf_create(8 * 128 * 4);
        let b8_sh_db    = vk_buf_create(8 * 64 * 4);
        let b8_sh_out   = vk_buf_create(8 * 2048 * 4);
        let b8_sh_gt    = vk_buf_create(8 * 4);
        let b8_logits   = vk_buf_create(8 * V * 4);
        let b8_pval     = vk_buf_create(8 * 64 * 4);
        let b8_pidx     = vk_buf_create(8 * 64 * 4);

        let p8_hc_silu = vk_pipe_create(SHADER_PUPS_SILU_Q8_B8, 3, 2);
        vk_pipe_bind(p8_hc_silu, [b8_lo_inj, b8_lo_inj, pups_u32_3(0, 256, 260)], [b8_lo_q8, b8_lo_db]);
        let p8_sh_swi = vk_pipe_create(SHADER_PUPS_SILU_Q8_B8, 3, 2);
        vk_pipe_bind(p8_sh_swi, [b8_sh_g, b8_sh_u, pups_u32_3(1, 512, 512)], [b8_sh_q8, b8_sh_db]);
        let p8_hc_mix = vk_pipe_create(SHADER_PUPS_HC_MIX_Q8_B8, 2, 3);
        vk_pipe_bind(p8_hc_mix, [b8_xn, b8_hc_gate], [b8_cur, b8_cur_q8, b8_cur_db]);
        let p8_hc_comb = vk_pipe_create(SHADER_PUPS_HC_COMBINE_B8, 2, 1);
        vk_pipe_bind(p8_hc_comb, [b8_blk_out, b8_lo_inj], [b8_res_hc]);
        let p8_ple_k = vk_pipe_create(SHADER_PUPS_GEMM_Q8_0_B8, 5, 1);
        vk_pipe_bind(p8_ple_k, [b8_ple_q8, b8_ple_db, b_ple_k_q, b_ple_k_s, pups_u32_4(8192, 64, 0, 0)], [b8_ple_key]);
        let p8_ple_v = vk_pipe_create(SHADER_PUPS_GEMM_Q8_0_B8, 5, 1);
        vk_pipe_bind(p8_ple_v, [b8_ple_q8, b8_ple_db, b_ple_v_q, b_ple_v_s, pups_u32_4(2048, 64, 0, 0)], [b8_ple_val]);
        let p8_ple_st = vk_pipe_create(SHADER_PUPS_PLE_VERIFY_B8, 7, 2);
        vk_pipe_bind(p8_ple_st, [b8_ple_key, b8_ple_val, b_ple_nk, b_ple_nq, b_ple_nc, b_ple_cw, b_ple_cst], [b8_res_hc, b8_ple_gn]);
        let p8_rt_fw = vk_pipe_create(SHADER_PUPS_ROUTER_FWHT2048_B8, 3, 4);
        vk_pipe_bind(p8_rt_fw, [b8_cur, b8_router_o, b_sign2048], [b8_cur_rot, b8_cur_rdb, b8_top_ids, b8_top_w]);
        let p8_fw512 = vk_pipe_create(SHADER_PUPS_FWHT512_MOE_B8, 2, 2);
        vk_pipe_bind(p8_fw512, [b8_moe_mid, b_sign512], [b8_mid_mq8, b8_mid_mdb]);
        let p8_lm = vk_pipe_create(SHADER_PUPS_GEMM_Q8_0_B8, 5, 1);
        vk_pipe_bind(p8_lm, [b8_cur_q8, b8_cur_db, b_lm_q, b_lm_s, pups_u32_4(V as u32, 64, 0, 0)], [b8_logits]);
        let p8_a1 = vk_pipe_create(SHADER_PUPS_ARGMAX_P1_B8, 2, 2);
        vk_pipe_bind(p8_a1, [b8_logits, pups_u32_1(V as u32)], [b8_pval, b8_pidx]);
        let p8_a2 = vk_pipe_create(SHADER_PUPS_ARGMAX_P2_B8, 2, 1);
        vk_pipe_bind(p8_a2, [b8_pval, b8_pidx], [b8_ver_toks]);

        // Record Slot 3: Full 40L Batched B=8 Verify!
        vk_cmd_select(3);
        vk_cmd_begin_reusable();
        gdn_idx = 0; att_idx = 0;
        let p8_hn0 = vk_pipe_create(SHADER_PUPS_HC_NORM_B8, 3, 1);
        vk_pipe_bind(p8_hn0, [b8_res_hc, b_hc_norm, pups_u32_1(0)], [b8_xn]);
        vk_cmd_dispatch(p8_hn0, 4, 8, 1); vk_cmd_barrier();

        for l in 0..L {
            let ha = (l * 2) as u32;
            if l == 1 {
                vk_cmd_dispatch(p8_ple_k, 2048, 1, 1);
                vk_cmd_dispatch(p8_ple_v, 512, 1, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p8_ple_st, 4, 1, 1); vk_cmd_barrier();
                let p8_hn1 = vk_pipe_create(SHADER_PUPS_HC_NORM_B8, 3, 1);
                vk_pipe_bind(p8_hn1, [b8_res_hc, b_hc_norm, pups_u32_1(ha * 8192)], [b8_xn]);
                vk_cmd_dispatch(p8_hn1, 4, 8, 1); vk_cmd_barrier();
            }
            let p8_hd = vk_pipe_create(SHADER_PUPS_GEMM_F16_B8, 3, 1);
            vk_pipe_bind(p8_hd, [b8_xn, b_hc_dn, pups_u32_5(260, 8192, ha * 260 * 4096, 4, 260)], [b8_lo_inj]);
            let p8_hu = vk_pipe_create(SHADER_PUPS_GEMM_Q8_0_B8, 5, 1);
            vk_pipe_bind(p8_hu, [b8_lo_q8, b8_lo_db, b_hc_up_q, b_hc_up_s, pups_u32_4(8192, 8, ha * 8192 * 16, ha * 8192 * 4)], [b8_hc_gate]);
            vk_cmd_dispatch(p8_hd, 65, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p8_hc_silu, 1, 8, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p8_hu, 2048, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p8_hc_mix, 8, 8, 1); vk_cmd_barrier();
            if l == 20 || l == 24 || l == 28 || l == 32 || l == 36 {
                let fslot: u32 = ((l - 20) / 4) as u32;
                let p8_cap = vk_pipe_create(SHADER_QDF2_COPY_TAP_B8, 2, 1);
                vk_pipe_bind(p8_cap, [b8_cur, pups_u32_1(fslot)], [df.b_tfeat]);
                vk_cmd_dispatch(p8_cap, 8, 8, 1); vk_cmd_barrier();
            }

            if (l % 4) != 3 {
                let gl = gdn_idx as u32;
                let c_gl = pups_u32_1(gl);
                let p8_qkv = vk_pipe_create(SHADER_PUPS_GEMM_Q8_0_B8, 5, 1);
                vk_pipe_bind(p8_qkv, [b8_cur_q8, b8_cur_db, b_gdn_qkv_q, b_gdn_qkv_s, pups_u32_4(12288, 64, gl * 12288 * 128, gl * 12288 * 32)], [b8_qkvz]);
                let p8_ba = vk_pipe_create(SHADER_PUPS_GEMM_F16_B8, 3, 1);
                vk_pipe_bind(p8_ba, [b8_cur, b_gdn_ba, pups_u32_5(64, 2048, gl * 64 * 1024, 1, 64)], [b8_ba]);
                let p8_sc = vk_pipe_create(SHADER_PUPS_GDN_SAVE_CONV_B8, 2, 1);
                vk_pipe_bind(p8_sc, [b8_qkvz, c_gl], [b8_qkv_hist]);
                let p8_gdn = vk_pipe_create(SHADER_PUPS_GDN_VERIFY_B8, 7, 4);
                vk_pipe_bind(p8_gdn, [b8_qkvz, b8_ba, b_gdn_conv, b_gdn_prm, b_gdn_cst, b_gdn_sst, c_gl], [b8_ssm_work, b8_k_hist, b8_del_hist, b8_dec_hist]);
                let p8_gnm = vk_pipe_create(SHADER_PUPS_GDN_NORM_Q8_B8, 4, 2);
                vk_pipe_bind(p8_gnm, [b8_ssm_work, b8_qkvz, b_gdn_prm, c_gl], [b8_mid_q8, b8_mid_db]);
                let p8_go = vk_pipe_create(SHADER_PUPS_GEMM_Q8_0_B8, 5, 1);
                vk_pipe_bind(p8_go, [b8_mid_q8, b8_mid_db, b_gdn_out_q, b_gdn_out_s, pups_u32_4(2048, 128, gl * 2048 * 256, gl * 2048 * 64)], [b8_blk_out]);
                vk_cmd_dispatch(p8_qkv, 3072, 1, 1);
                vk_cmd_dispatch(p8_ba, 16, 1, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p8_sc, 32, 8, 1);
                vk_cmd_dispatch(p8_gdn, 32, 4, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p8_gnm, 32, 8, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p8_go, 512, 1, 1); vk_cmd_barrier();
                gdn_idx = gdn_idx + 1;
            } else {
                let al = att_idx as u32;
                let c_al = pups_u32_2(al, max_seq as u32);
                let p8_aq = vk_pipe_create(SHADER_PUPS_GEMM_Q8_0_B8, 5, 1);
                vk_pipe_bind(p8_aq, [b8_cur_q8, b8_cur_db, b_att_q_q, b_att_q_s, pups_u32_4(8192, 64, al * 8192 * 128, al * 8192 * 32)], [b8_att_q]);
                let p8_ak = vk_pipe_create(SHADER_PUPS_GEMM_Q8_0_B8, 5, 1);
                vk_pipe_bind(p8_ak, [b8_cur_q8, b8_cur_db, b_att_k_q, b_att_k_s, pups_u32_4(512, 64, al * 512 * 128, al * 512 * 32)], [b8_att_k]);
                let p8_av = vk_pipe_create(SHADER_PUPS_GEMM_Q8_0_B8, 5, 1);
                vk_pipe_bind(p8_av, [b8_cur_q8, b8_cur_db, b_att_v_q, b_att_v_s, pups_u32_4(512, 64, al * 512 * 128, al * 512 * 32)], [b8_att_v]);
                let p8_kvw = vk_pipe_create(SHADER_PUPS_QSA_KV_WRITE_B8, 6, 2);
                vk_pipe_bind(p8_kvw, [b8_att_k, b8_att_v, b_att_qkn, b_cossin, b_pos_buf, c_al], [b_k_cache, b_v_cache]);
                let p8_qa = vk_pipe_create(SHADER_PUPS_QSA_ATTN_B8, 7, 2);
                vk_pipe_bind(p8_qa, [b8_att_q, b_att_qkn, b_cossin, b_k_cache, b_v_cache, b_pos_buf, c_al], [b8_mid_q8, b8_mid_db]);
                let p8_ao = vk_pipe_create(SHADER_PUPS_GEMM_Q8_0_B8, 5, 1);
                vk_pipe_bind(p8_ao, [b8_mid_q8, b8_mid_db, b_att_o_q, b_att_o_s, pups_u32_4(2048, 128, al * 2048 * 256, al * 2048 * 64)], [b8_blk_out]);
                vk_cmd_dispatch(p8_aq, 2048, 1, 1);
                vk_cmd_dispatch(p8_ak, 128, 1, 1);
                vk_cmd_dispatch(p8_av, 128, 1, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p8_kvw, 2, 8, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p8_qa, 16, 8, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p8_ao, 512, 1, 1); vk_cmd_barrier();
                att_idx = att_idx + 1;
            }

            let hf = (l * 2 + 1) as u32;
            let p8_cnf = vk_pipe_create(SHADER_PUPS_HC_COMBINE_NORM_B8, 4, 2);
            vk_pipe_bind(p8_cnf, [b8_blk_out, b8_lo_inj, b_hc_norm, pups_u32_1(hf * 8192)], [b8_res_hc, b8_xn]);
            let p8_fd = vk_pipe_create(SHADER_PUPS_GEMM_F16_B8, 3, 1);
            vk_pipe_bind(p8_fd, [b8_xn, b_hc_dn, pups_u32_5(260, 8192, hf * 260 * 4096, 4, 260)], [b8_lo_inj]);
            let p8_fu = vk_pipe_create(SHADER_PUPS_GEMM_Q8_0_B8, 5, 1);
            vk_pipe_bind(p8_fu, [b8_lo_q8, b8_lo_db, b_hc_up_q, b_hc_up_s, pups_u32_4(8192, 8, hf * 8192 * 16, hf * 8192 * 4)], [b8_hc_gate]);
            vk_cmd_dispatch(p8_cnf, 4, 8, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p8_fd, 65, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p8_hc_silu, 1, 8, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p8_fu, 2048, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p8_hc_mix, 8, 8, 1); vk_cmd_barrier();

            let lu = l as u32;
            let c_lu = pups_u32_1(lu);
            let p8_rt = vk_pipe_create(SHADER_PUPS_GEMM_F16_B8, 3, 1);
            vk_pipe_bind(p8_rt, [b8_cur, b_router, pups_u32_5(256, 2048, lu * 256 * 1024, 1, 256)], [b8_router_o]);
            let p8_sg = vk_pipe_create(SHADER_PUPS_GEMM_Q8_0_B8, 5, 1);
            vk_pipe_bind(p8_sg, [b8_cur_q8, b8_cur_db, b_sh_g_q, b_sh_g_s, pups_u32_4(512, 64, lu * 512 * 128, lu * 512 * 32)], [b8_sh_g]);
            let p8_su = vk_pipe_create(SHADER_PUPS_GEMM_Q8_0_B8, 5, 1);
            vk_pipe_bind(p8_su, [b8_cur_q8, b8_cur_db, b_sh_u_q, b_sh_u_s, pups_u32_4(512, 64, lu * 512 * 128, lu * 512 * 32)], [b8_sh_u]);
            let p8_sgt = vk_pipe_create(SHADER_PUPS_GEMM_F16_B8, 3, 1);
            vk_pipe_bind(p8_sgt, [b8_cur, b_sh_gate, pups_u32_5(1, 2048, lu * 1024, 1, 1)], [b8_sh_gt]);
            vk_cmd_dispatch(p8_rt, 64, 1, 1);
            vk_cmd_dispatch(p8_sg, 128, 1, 1);
            vk_cmd_dispatch(p8_su, 128, 1, 1);
            vk_cmd_dispatch(p8_sgt, 1, 1, 1); vk_cmd_barrier();

            vk_cmd_dispatch(p8_rt_fw, 4, 8, 1);
            vk_cmd_dispatch(p8_sh_swi, 2, 8, 1); vk_cmd_barrier();

            let p8_mgu = vk_pipe_create(SHADER_PUPS_MOE_PTQ1S_GATE_UP_B8, 11, 1);
            vk_pipe_bind(p8_mgu, [b8_cur_rot, b8_cur_rdb, b8_top_ids, b_wg_q2, b_wg_st, b_wg_d, b_wu_q2, b_wu_st, b_wu_d, b_step_lut, c_lu], [b8_moe_mid]);
            let p8_sd = vk_pipe_create(SHADER_PUPS_GEMM_Q8_0_B8, 5, 1);
            vk_pipe_bind(p8_sd, [b8_sh_q8, b8_sh_db, b_sh_d_q, b_sh_d_s, pups_u32_4(2048, 16, lu * 2048 * 32, lu * 2048 * 8)], [b8_sh_out]);
            vk_cmd_dispatch(p8_mgu, 128, 8, 8);
            vk_cmd_dispatch(p8_sd, 512, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p8_fw512, 8, 8, 1); vk_cmd_barrier();

            let p8_mdn = vk_pipe_create(SHADER_PUPS_MOE_PTQ1S_DOWN_B8, 11, 1);
            vk_pipe_bind(p8_mdn, [b8_mid_mq8, b8_mid_mdb, b8_top_ids, b8_top_w, b_wd_q2, b_wd_st, b_wd_d, b_step_lut, b8_sh_out, b8_sh_gt, c_lu], [b8_blk_out]);
            vk_cmd_dispatch(p8_mdn, 512, 8, 1); vk_cmd_barrier();

            if l == 0 {
                vk_cmd_dispatch(p8_hc_comb, 8, 8, 1); vk_cmd_barrier();
            } else {
                let h_next = ((l + 1) * 2) as u32;
                let p8_cnn = vk_pipe_create(SHADER_PUPS_HC_COMBINE_NORM_B8, 4, 2);
                vk_pipe_bind(p8_cnn, [b8_blk_out, b8_lo_inj, b_hc_norm, pups_u32_1(h_next * 8192)], [b8_res_hc, b8_xn]);
                vk_cmd_dispatch(p8_cnn, 4, 8, 1); vk_cmd_barrier();
            }
        }
        let p8_hd = vk_pipe_create(SHADER_PUPS_GEMM_F16_B8, 3, 1);
        vk_pipe_bind(p8_hd, [b8_xn, b_hc_dn, pups_u32_5(256, 8192, hh * 260 * 4096, 4, 260)], [b8_lo_inj]);
        let p8_hu = vk_pipe_create(SHADER_PUPS_GEMM_Q8_0_B8, 5, 1);
        vk_pipe_bind(p8_hu, [b8_lo_q8, b8_lo_db, b_hc_up_q, b_hc_up_s, pups_u32_4(8192, 8, hh * 8192 * 16, hh * 8192 * 4)], [b8_hc_gate]);
        vk_cmd_dispatch(p8_hd, 64, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p8_hc_silu, 1, 8, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p8_hu, 2048, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p8_hc_mix, 8, 8, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p8_lm, ((V + 3) / 4) as u32, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p8_a1, 64, 8, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p8_a2, 1, 8, 1);
        vk_cmd_end();

        // Record Slot 4: 1-Pass Exact GDN SSM + Conv + PLE Commit for n_acc tokens!
        let p_c_ssm = vk_pipe_create(SHADER_PUPS_GDN_COMMIT_SSM, 4, 1);
        vk_pipe_bind(p_c_ssm, [b8_k_hist, b8_del_hist, b8_dec_hist, b8_n_acc], [b_gdn_sst]);
        let p_c_cnv = vk_pipe_create(SHADER_PUPS_GDN_COMMIT_CONV, 2, 1);
        vk_pipe_bind(p_c_cnv, [b8_qkv_hist, b8_n_acc], [b_gdn_cst]);
        let p_c_ple = vk_pipe_create(SHADER_PUPS_PLE_COMMIT, 2, 1);
        vk_pipe_bind(p_c_ple, [b8_ple_gn, b8_n_acc], [b_ple_cst]);
        vk_cmd_select(4);
        vk_cmd_begin_reusable();
        vk_cmd_dispatch(p_c_ssm, 32, 30, 1);
        vk_cmd_dispatch(p_c_cnv, 32, 30, 1);
        vk_cmd_dispatch(p_c_ple, 32, 1, 1);
        vk_cmd_end();
    }

    // 6. Encode prompt & run prefill + greedy decode!
    let tid_emb = gguf_find_tensor(hdr, gm, "token_embd.weight");
    let tid_ple = gguf_find_tensor(hdr, gm, "per_layer_token_embd.weight");
    let emb_file_off = gm.data_base + gm.tensors[tid_emb].data_off;
    let ple_file_off = gm.data_base + gm.tensors[tid_ple].data_off;

    var prompt: u32[>..] = [];
    var seg: u32[>..] = [];
    // Pack of Pups (Qwen4-Exp) chat template using exact special token IDs:
    //   <|im_start|>=248045, <|im_end|>=248046, <think>=248068, </think>=248069
    var u_text: u8[>..] = [];
    if has_prompt {
        for i in 0..user_prompt.len { u_text.push(user_prompt[i]); }
    } else {
        let def_p = "Explain how gravity works in two sentences.";
        for i in 0..def_p.len { u_text.push(def_p[i]); }
    }
    prompt.push(248045); // <|im_start|>
    gguf_encode_prompt(hdr, gm, "user\n", seg);       for i in 0..seg.len { prompt.push(seg[i]); }
    gguf_encode_prompt(hdr, gm, u_text, seg);         for i in 0..seg.len { prompt.push(seg[i]); }
    prompt.push(248046); // <|im_end|>
    gguf_encode_prompt(hdr, gm, "\n", seg);           for i in 0..seg.len { prompt.push(seg[i]); }
    prompt.push(248045); // <|im_start|>
    gguf_encode_prompt(hdr, gm, "assistant\n", seg);  for i in 0..seg.len { prompt.push(seg[i]); }
    prompt.push(248068); // <think>
    gguf_encode_prompt(hdr, gm, "\n\n", seg);         for i in 0..seg.len { prompt.push(seg[i]); }
    prompt.push(248069); // </think>
    gguf_encode_prompt(hdr, gm, "\n\n", seg);         for i in 0..seg.len { prompt.push(seg[i]); }
    if prompt.len == 0 { prompt.push(gm.bos_id as u32); }

    var n_gen = n_gen_in;
    if n_gen < 1 { n_gen = 64; }
    if prompt.len + n_gen >= max_seq { n_gen = max_seq - prompt.len - 1; }

    var emb_raw: u8[>..] = []; emb_raw.resize(64 * 34, 0);
    var ple_raw: u8[>..] = []; ple_raw.resize(28, 0);
    var hc_init: f32[>..] = []; hc_init.resize(8192, 0.0);
    var ple_q8: u32[>..] = []; ple_q8.resize(512, 0);
    var ple_db: f32[>..] = []; ple_db.resize(256, 0.0);
    var out_tok_box: u32[1] = [0];
    var hist: u32[>..] = [];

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
        if !srv_start(eng, srv, serve_port, "pack-of-pups", "Pack of Pups 35B-A3B PTQ1_S") {
            if df.sel_fd >= 0 { goose_file_close(df.sel_fd); }
            goose_file_close(fd);
            vk_shutdown();
            goose_exit_failure();
        }
    }

    gpu_stop_if_failed(true);
    loop {
    if serve_port > 0 {
        if !srv_next_chat(eng, srv_ctx, srv, srv_msgs, srv_req_max) { break; }
        prompt.resize(0, 0);
        for mi in 0..srv_msgs.roles.len {
            let r = srv_msgs.roles[mi];
            let mo = srv_msgs.offs[mi];
            let ml = srv_msgs.lens[mi];
            prompt.push(248045);
            if r == CHAT_ROLE_SYSTEM {
                prompt.push(8678); prompt.push(198);
            } else if r == CHAT_ROLE_ASSISTANT {
                prompt.push(74455); prompt.push(198);
            } else if r == CHAT_ROLE_TOOL {
                prompt.push(846); prompt.push(198);
                gguf_encode_prompt(hdr, gm, "[tool]\n", seg);
                for i in 0..seg.len { prompt.push(seg[i]); }
            } else {
                prompt.push(846); prompt.push(198);
            }
            gguf_encode_prompt(hdr, gm, srv_msgs.text[mo..(mo + ml)], seg);
            for i in 0..seg.len { prompt.push(seg[i]); }
            prompt.push(248046); prompt.push(198);
        }
        prompt.push(248045); prompt.push(74455); prompt.push(198);
        prompt.push(248068); prompt.push(271); prompt.push(248069); prompt.push(271);
        srv_trim_prompt(prompt, max_seq - 64);
        n_gen = srv_req_max;
        if n_gen < 1 { n_gen = 64; }
        if prompt.len + n_gen + 9 >= max_seq { n_gen = max_seq - prompt.len - 9; }
        if n_gen < 1 { n_gen = 1; }
        // Reset recurrent GDN/PLE GPU states and host history between requests
        f_tmp.resize(0, 0.0); f_tmp.resize(9 * 8192, 0.0); vk_upload_f32(b_ple_cst, f_tmp);
        f_tmp.resize(0, 0.0); f_tmp.resize(30 * 3 * 8192, 0.0); vk_upload_f32(b_gdn_cst, f_tmp);
        f_tmp.resize(0, 0.0); f_tmp.resize(32 * 128 * 128, 0.0);
        for gl in 0..30 { vk_upload_f32_at(b_gdn_sst, gl * 32 * 128 * 128 * 4, f_tmp); }
        hist.resize(0, 0);
    }

    // Prefill
    let t_pf0 = clock_ns();
    vk_cmd_select(0);
    var pos: u32 = 0;
    for pi in 0..prompt.len {
        let tok = prompt[pi];
        pups_embed_lookup(fd, emb_file_off, tok, emb_raw, hc_init, f16_lut);
        pups_ple_lookup_q8(fd, ple_file_off, gm, hist, hist.len, tok, ple_raw, ple_q8, ple_db, f16_lut);
        vk_upload_f32(b_res_hc, hc_init);
        vk_upload_u32(b_ple_q8, ple_q8);
        vk_upload_f32(b_ple_db, ple_db);
        vk_upload_u32(b_pos_buf, [pos, pos + 1]);
        vk_cmd_select(0);
        let _ = vk_cmd_resubmit_timed();
        if df.ok {
            vk_upload_u32(df.b_dyn_inj, [pos, 1]);
            vk_cmd_select(1);
            let _ = vk_cmd_resubmit_timed();
        }
        hist.push(tok);
        pos = pos + 1;
    }
    vk_download_u32(b_out_tok, out_tok_box);
    gpu_stop_if_failed(false);
    var next_tok = out_tok_box[0];
    let pf_ms = ((clock_ns() - t_pf0) as f64) / 1.0e6;

    // Timed greedy decode (DFlash-2 B=8 speculative if --dflash, else B=1)
    var gen_toks: u32[>..] = [];
    gen_toks.push(next_tok);
    var srv_hit_eos: bool = next_tok == (gm.eos_id as u32) || next_tok == 248044 || next_tok == 248046;
    if serve_port > 0 && !srv_hit_eos {
        srv_piece.resize(0, 0);
        gguf_append_token(hdr, gm, next_tok, srv_piece);
        let _ = srv_emit_piece(srv_ctx, srv, "content", srv_piece);
    }
    let t_d0 = clock_ns();
    var gpu_ms: f64 = 0.0;
    var spec_steps: i64 = 0;
    var spec_acc: i64 = 0;

    if df.ok {
        var mask_emb: f32[>..] = []; mask_emb.resize(2048, 0.0);
        pups_embed_lookup_single(fd, emb_file_off, 248077, emb_raw, mask_emb, 0, f16_lut);
        var df_x: f32[>..] = []; df_x.resize(8 * 2048, 0.0);
        for b in 1..8 {
            for c in 0..2048 { df_x[b * 2048 + c] = mask_emb[c]; }
        }
        var df_toks: u32[8] = [0; 8];
        var ver_toks: u32[8] = [0; 8];
        var cand: u32[8] = [0; 8];
        var hc_b8: f32[>..] = []; hc_b8.resize(8 * 8192, 0.0);
        var pq_b8: u32[>..] = []; pq_b8.resize(8 * 512, 0);
        var pd_b8: f32[>..] = []; pd_b8.resize(8 * 256, 0.0);
        var hist_tmp: u32[>..] = [];

        var done = srv_hit_eos || (serve_port > 0 && !srv.stream_alive);
        while !done && gen_toks.len < n_gen && (pos as i64) + 8 < max_seq {
            // 1. Draft 7 tokens with 5-layer DFlash-2 (Slot 2)
            pups_embed_lookup_single(fd, emb_file_off, next_tok, emb_raw, df_x, 0, f16_lut);
            vk_upload_f32(df.b_df_x, df_x);
            vk_upload_u32(df.b_dyn_drf, [pos, 8]);
            vk_cmd_select(2);
            gpu_ms = gpu_ms + (vk_cmd_resubmit_timed() as f64) / 1.0e6;
            qdf2_select_path(df, next_tok, cand);
            hist_tmp.resize(0, 0);
            for hi in 0..hist.len { hist_tmp.push(hist[hi]); }
            for b in 0..8 {
                let tk = cand[b];
                pups_embed_lookup(fd, emb_file_off, tk, emb_raw, hc_init, f16_lut);
                for j in 0..8192 { hc_b8[b * 8192 + j] = hc_init[j]; }
                pups_ple_lookup_q8(fd, ple_file_off, gm, hist_tmp, hist_tmp.len, tk, ple_raw, ple_q8, ple_db, f16_lut);
                for j in 0..512 { pq_b8[b * 512 + j] = ple_q8[j]; }
                for j in 0..256 { pd_b8[b * 256 + j] = ple_db[j]; }
                hist_tmp.push(tk);
            }
            vk_upload_f32(b8_res_hc, hc_b8);
            vk_upload_u32(b8_ple_q8, pq_b8);
            vk_upload_f32(b8_ple_db, pd_b8);
            vk_upload_u32(b_pos_buf, [pos, pos + 8]);

            // 3. Verify all 8 tokens in ONE batched 40-layer pass (Slot 3)
            vk_cmd_select(3);
            gpu_ms = gpu_ms + (vk_cmd_resubmit_timed() as f64) / 1.0e6;
            vk_download_u32(b8_ver_toks, ver_toks);
            gpu_stop_if_failed(false);

            // 4. Lossless greedy acceptance
            var n_acc: i64 = 1;
            for k in 0..7 {
                if ver_toks[k] == cand[k + 1] { n_acc = n_acc + 1; } else { break; }
            }
            spec_steps = spec_steps + 1;
            spec_acc = spec_acc + n_acc;

            // 5. Commit exact n_acc tokens into GDN SSM + Conv + PLE (Slot 4) + DFlash-2 KV (Slot 1)
            vk_upload_u32(b8_n_acc, [n_acc as u32]);
            vk_cmd_select(4);
            gpu_ms = gpu_ms + (vk_cmd_resubmit_timed() as f64) / 1.0e6;
            vk_upload_u32(df.b_dyn_inj, [pos, n_acc as u32]);
            vk_cmd_select(1);
            gpu_ms = gpu_ms + (vk_cmd_resubmit_timed() as f64) / 1.0e6;

            for a in 0..n_acc {
                hist.push(cand[a]);
                let emit = ver_toks[a];
                gen_toks.push(emit);
                if emit == (gm.eos_id as u32) || emit == 248044 || emit == 248046 {
                    srv_hit_eos = true;
                    done = true;
                    break;
                }
                if serve_port > 0 {
                    srv_piece.resize(0, 0);
                    gguf_append_token(hdr, gm, emit, srv_piece);
                    if !srv_emit_piece(srv_ctx, srv, "content", srv_piece) { done = true; break; }
                }
                if gen_toks.len >= n_gen {
                    done = true;
                    break;
                }
            }
            next_tok = ver_toks[n_acc - 1];
            pos = pos + (n_acc as u32);
        }
    } else {
        vk_cmd_select(0);
        for _ in 1..n_gen {
            if srv_hit_eos || (serve_port > 0 && !srv.stream_alive) { break; }
            pups_embed_lookup(fd, emb_file_off, next_tok, emb_raw, hc_init, f16_lut);
            pups_ple_lookup_q8(fd, ple_file_off, gm, hist, hist.len, next_tok, ple_raw, ple_q8, ple_db, f16_lut);
            vk_upload_f32(b_res_hc, hc_init);
            vk_upload_u32(b_ple_q8, ple_q8);
            vk_upload_f32(b_ple_db, ple_db);
            vk_upload_u32(b_pos_buf, [pos, pos + 1]);
            gpu_ms = gpu_ms + (vk_cmd_resubmit_timed() as f64) / 1.0e6;
            vk_download_u32(b_out_tok, out_tok_box);
            gpu_stop_if_failed(false);
            hist.push(next_tok);
            next_tok = out_tok_box[0];
            gen_toks.push(next_tok);
            if next_tok == (gm.eos_id as u32) || next_tok == 248044 || next_tok == 248046 { srv_hit_eos = true; break; }
            if serve_port > 0 {
                srv_piece.resize(0, 0);
                gguf_append_token(hdr, gm, next_tok, srv_piece);
                if !srv_emit_piece(srv_ctx, srv, "content", srv_piece) { break; }
            }
            pos = pos + 1;
        }
    }
    let wall_ms = ((clock_ns() - t_d0) as f64) / 1.0e6;
    let dec_n = gen_toks.len - 1;
    let tok_s = if wall_ms > 0.001 { (dec_n as f64) * 1000.0 / wall_ms } else { 0.0 };

    if serve_port > 0 {
        srv_finish_chat(eng, srv_ctx, srv, srv_hit_eos, prompt.len, gen_toks.len, dec_n, pf_ms, wall_ms);
        var log_line: u8[>..] = [];
        format(log_line, "[honk] POST /v1/chat/completions 200 | pack-of-pups prompt=", prompt.len, " tok (");
        srv_append_f2(log_line, pf_ms);
        format(log_line, " ms) | gen=", gen_toks.len, " tok (");
        srv_append_f2(log_line, wall_ms);
        format(log_line, " ms, ");
        srv_append_f2(log_line, tok_s);
        format(log_line, " tok/s)");
        print(log_line);
        continue;
    }

    var out_text: u8[>..] = [];
    for i in 0..gen_toks.len {
        let tk = gen_toks[i];
        if tk == (gm.eos_id as u32) || tk == 248044 || tk == 248046 { break; }
        gguf_append_token(hdr, gm, tk, out_text);
    }
    if df.ok {
        print("\nllama.goose [Pack of Pups 35B-A3B PTQ1_S + DFlash-2 B=8, Vulkan 1.4]:");
    } else {
        print("\nllama.goose [Pack of Pups 35B-A3B PTQ1_S, Vulkan 1.4, B=1]:");
    }
    print(out_text);
    var stat: u8[>..] = [];
    if df.ok && spec_steps > 0 {
        let avg_acc = (spec_acc as f64) / (spec_steps as f64);
        format(stat, "\nGPU Speculative Decode (", dec_n, " tok, DFlash-2 B=8, avg_accept=", avg_acc, ", steps=", spec_steps, "): wall=", wall_ms, " ms (", wall_ms / (dec_n as f64), " ms/tok, ", tok_s, " tok/s) | gpu=", gpu_ms, " ms");
    } else {
        format(stat, "\nGPU Decode (", dec_n, " tok, B=1, 40L 256x8 PTQ1_S): wall=", wall_ms, " ms (", wall_ms / (dec_n as f64), " ms/tok, ", tok_s, " tok/s) | gpu=", gpu_ms, " ms");
    }
    print(stat);

    if do_profile {
        vk_cmd_select(1);
        let reps: i64 = 16;
        let t_hn = pups_bench_pipe(pr_hn, 4, 1, 1, reps) * 81.0;
        let t_hd = pups_bench_pipe(pr_hd, 17, 1, 1, reps) * 81.0;
        let t_hu = pups_bench_pipe(pr_hu, 2048, 1, 1, reps) * 81.0;
        let t_qkv = pups_bench_pipe(pr_qkv, 3072, 1, 1, reps) * 30.0;
        let t_gdn = pups_bench_pipe(pr_gdn, 32, 1, 1, reps) * 30.0;
        let t_go  = pups_bench_pipe(pr_go, 512, 1, 1, reps) * 30.0;
        let t_aq  = pups_bench_pipe(pr_aq, 2048, 1, 1, reps) * 10.0;
        let t_qa  = pups_bench_pipe(pr_qa, 16, 1, 1, reps) * 10.0;
        let t_ao  = pups_bench_pipe(pr_ao, 512, 1, 1, reps) * 10.0;
        let t_rt  = pups_bench_pipe(pr_rt, 64, 1, 1, reps) * 40.0;
        let t_mgu = pups_bench_pipe(pr_mgu, 128, 8, 1, reps) * 40.0;
        let t_mdn = pups_bench_pipe(pr_mdn, 512, 1, 1, reps) * 40.0;
        let t_sd  = pups_bench_pipe(pr_sd, 512, 1, 1, reps) * 40.0;
        let t_lm  = pups_bench_pipe(p_lm, ((V + 3) / 4) as u32, 1, 1, reps);
        var pmsg: u8[>..] = [];
        format(pmsg, "PROFILE (ms/tok): hc_norm=", t_hn, " hc_dn=", t_hd, " hc_up=", t_hu,
            " | gdn_qkv=", t_qkv, " gdn_step=", t_gdn, " gdn_out=", t_go,
            " | att_q=", t_aq, " qsa=", t_qa, " att_o=", t_ao,
            " | rt=", t_rt, " moe_gu=", t_mgu, " moe_dn=", t_mdn, " sh_dn=", t_sd, " | lm=", t_lm);
        print(pmsg);
    }
    break;
    }

    if df.sel_fd >= 0 { goose_file_close(df.sel_fd); }
    goose_file_close(fd);
    vk_shutdown();
}
