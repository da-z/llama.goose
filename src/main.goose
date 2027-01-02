// llama.goose: Pure-Goose, AnTT-Verified GGUF v2/v3 LLM Inference Engine (AVX-512 CPU + Vulkan 1.4 GPU).
//
// Zero Python, zero CUDA, zero C++, zero hand-written GLSL.
// Parses standard `.gguf` files natively (F32, F16, Q4_0, Q4_1, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K + embedded BPE vocab)
// and runs Llama-family architectures (SmolLM2, Llama-3, Qwen2.5, Mistral) on either:
//   - `--backend gpu`: Vulkan 1.4 SPIR-V (single reusable command buffer, `gpu-check: ok`)
//   - `--backend cpu`: Multi-threaded AVX-512 CPU (`par` / worker threads + AnTT `gguf_q4_0_dequant16`)

import std;
import os;
import math;
import file_io;
import gpu_check;
import cpu_vnni;
import gguf;
import safetensors;
import basalt_fmt;
import basalt;
import basalt_pf_cu;
import inkling2;
import qwen_df2;
import qwen_mtp;
import puli;
import pups;
import server;
import ui;
import router;
import bench_cmd;
import honk from "da-z/honk@v0.4.1";
import llama_core from "../core";
import vk_compute from "da-z/goose-gpu@v0.3.0";
import llama_shaders from "../gpu";
import llama_ptx from "../gpu/llama_ptx";
import llama_hip from "../gpu/llama_hip";
import puli_shaders from "../gpu/puli";
import inkling2_shaders from "../gpu/inkling2";
import inkling2_b8_shaders from "../gpu/inkling2_b8";
import inkling2_fp4_ptx from "../gpu/inkling2_fp4_ptx";
import inkling2_hip from "../gpu/inkling2_hip";
import inkling2_b8_hip from "../gpu/inkling2_b8_hip";
import ink2_df2_hip from "../gpu/ink2_df2_hip";
import ink2_df2_shaders from "../gpu/ink2_df2";
import pups_shaders from "../gpu/pups";
import pups_ptx from "../gpu/pups_ptx";
import pups_b8_ptx from "../gpu/pups_b8_ptx";
import basalt_ptx from "../gpu/basalt_ptx";
import basalt_fp4_ptx from "../gpu/basalt_fp4_ptx";
import basalt_cu_pf_ptx from "../gpu/basalt_cu_pf_ptx";
import basalt_cu_ix_ptx from "../gpu/basalt_cu_ix_ptx";
import qwen_df2_cu_ptx from "../gpu/qwen_df2_cu_ptx";
import basalt_cu_b8_ptx from "../gpu/basalt_cu_b8_ptx";
import qwen_df2_ptx from "../gpu/qwen_df2_ptx";
import qwen_mtp_ptx from "../gpu/qwen_mtp_ptx";
import dflash2_ptx from "../gpu/dflash2_ptx";
import pups_b8_shaders from "../gpu/pups_b8";
import qwen_df2_shaders from "../gpu/qwen_df2";
import qwen_mtp_shaders from "../gpu/qwen_mtp";
import basalt_shaders from "../gpu/basalt";
import tensor from "da-z/goose-tensor@v0.3.0";
import inkling2_ptx from "../gpu/inkling2_ptx";
import inkling2_b8_ptx from "../gpu/inkling2_b8_ptx";
import ink2_df2_ptx from "../gpu/ink2_df2_ptx";
import dflash2_shaders from "../gpu/dflash2";

root struct CpuWeights {
    n_layers: i64,
    C: i64,
    H_ff: i64,
    H: i64,
    KV_H: i64,
    d_h: i64,
    V: i64,
    qkv_n: i64,
    gu_n: i64,
    eps: f32,
    embed_q4: u32[>..],
    embed_sc: f32[>..],
    norm_att: f32[>..],
    norm_ffn: f32[>..],
    norm_fin: f32[>..],
    qkv_q4: u32[>..],
    qkv_sc: f32[>..],
    o_q4: u32[>..],
    o_sc: f32[>..],
    gu_q4: u32[>..],
    gu_sc: f32[>..],
    dn_q4: u32[>..],
    dn_sc: f32[>..],
    has_out_w: bool,
    out_q4: u32[>..],
    out_sc: f32[>..],
}

fn upload_u32_1(a: u32) -> i64 {
    let vals: u32[1] = [a];
    let id = vk_buf_create(4);
    vk_upload_u32(id, vals);
    return id;
}

fn upload_u32_2(a: u32, b: u32) -> i64 {
    let vals: u32[2] = [a, b];
    let id = vk_buf_create(8);
    vk_upload_u32(id, vals);
    return id;
}

fn upload_u32_5(a: u32, b: u32, c: u32, d: u32, e: u32) -> i64 {
    let vals: u32[5] = [a, b, c, d, e];
    let id = vk_buf_create(20);
    vk_upload_u32(id, vals);
    return id;
}

fn upload_u32_6(a: u32, b: u32, c: u32, d: u32, e: u32, f: u32) -> i64 {
    let vals: u32[6] = [a, b, c, d, e, f];
    let id = vk_buf_create(24);
    vk_upload_u32(id, vals);
    return id;
}

// Transpose row-major Group-32 INT4 [n_rows, K/8] into 16-row AVX-512 layout:
//   dst_q4[blk * n_grps * 64 + g * 64 + w * 16 + l]
//   dst_sc[blk * n_grps * 16 + g * 16 + l]
fn repack_16row(
    src_q4: const u32[:], src_sc: const f32[:], n_rows: i64, K: i64,
    dst_q4: u32[>..]&, dst_sc: f32[>..]&
) {
    let n_blks = n_rows / 16;
    let n_grps = K / 32;
    let q_words = K / 8;
    dst_q4.resize(n_blks * n_grps * 64, 0);
    dst_sc.resize(n_blks * n_grps * 16, 0.0);
    for blk in 0..n_blks {
        let qb = blk * n_grps * 64;
        let sb = blk * n_grps * 16;
        for g in 0..n_grps {
            for l in 0..16 {
                let r = blk * 16 + l;
                dst_sc[sb + g * 16 + l] = src_sc[r * n_grps + g];
                for w in 0..4 {
                    dst_q4[qb + g * 64 + w * 16 + l] = src_q4[r * q_words + g * 4 + w];
                }
            }
        }
    }
}

// 32-row (2x16) AVX-512 SIMD Group-32 INT4 GEMV:
//   - Dual-block (y16_a, y16_b) + dual-accumulator FMA chains saturate Zen 5's 2x 512-bit FMA pipes
//   - Shares x0..x7 broadcasts across 32 output rows simultaneously
//   - Algebraic `-8 * sum(x_g)` bias hoisting eliminates 64 vector subtractions per 32-row group
fn cpu_gemv_q4_avx512(
    x: const f32[:], w_q4: const u32[:], w_sc: const f32[:],
    q_off: i64, s_off: i64, K: i64, N: i64, add_res: bool, y: distinct f32[:], n_threads: i64
) {
    let n_blks = N / 16;
    let n_grps = K / 32;
    var x_bias: f32[512] = [0.0; 512];
    for g in 0..n_grps {
        var s: f32 = 0.0;
        let k0 = g * 32;
        for i in 0..32 { s = s + x[k0 + i]; }
        x_bias[g] = -8.0 * s;
    }

    var nw = n_threads;
    while nw > 1 && (n_blks % nw) != 0 { nw = nw - 1; }
    let b_per = n_blks / nw;

    par for t in 0..nw {
        let ys = y.chunk(t, nw);
        let blk0 = t * b_per;
        var bi: i64 = 0;
        while bi + 1 < b_per {
            let blk_a = blk0 + bi;
            let blk_b = blk_a + 1;
            let qa_blk = q_off + blk_a * n_grps * 64;
            let qb_blk = q_off + blk_b * n_grps * 64;
            let sa_blk = s_off + blk_a * n_grps * 16;
            let sb_blk = s_off + blk_b * n_grps * 16;
            var ya: f32[16] = [0.0; 16];
            var yb: f32[16] = [0.0; 16];
            let o0 = bi * 16;
            if add_res {
                for l in 0..16 { ya[l] = ys[o0 + l]; yb[l] = ys[o0 + 16 + l]; }
            }
            for g in 0..n_grps {
                var da0: f32[16] = [0.0; 16];
                var da1: f32[16] = [0.0; 16];
                var db0: f32[16] = [0.0; 16];
                var db1: f32[16] = [0.0; 16];
                let qga = qa_blk + g * 64;
                let qgb = qb_blk + g * 64;
                let k0 = g * 32;
                for widx in 0..4 {
                    let qwa = qga + widx * 16;
                    let qwb = qgb + widx * 16;
                    let kw = k0 + widx * 8;
                    let x0 = x[kw + 0]; let x1 = x[kw + 1];
                    let x2 = x[kw + 2]; let x3 = x[kw + 3];
                    let x4 = x[kw + 4]; let x5 = x[kw + 5];
                    let x6 = x[kw + 6]; let x7 = x[kw + 7];
                    simd for l in 16 {
                        let pka: u32 = w_q4[qwa + l];
                        let pkb: u32 = w_q4[qwb + l];
                        da0[l] = da0[l] + ((pka & 15) as i32) * x0 + (((pka >> 8) & 15) as i32) * x2
                                        + (((pka >> 16) & 15) as i32) * x4 + (((pka >> 24) & 15) as i32) * x6;
                        da1[l] = da1[l] + (((pka >> 4) & 15) as i32) * x1 + (((pka >> 12) & 15) as i32) * x3
                                        + (((pka >> 20) & 15) as i32) * x5 + (((pka >> 28) & 15) as i32) * x7;
                        db0[l] = db0[l] + ((pkb & 15) as i32) * x0 + (((pkb >> 8) & 15) as i32) * x2
                                        + (((pkb >> 16) & 15) as i32) * x4 + (((pkb >> 24) & 15) as i32) * x6;
                        db1[l] = db1[l] + (((pkb >> 4) & 15) as i32) * x1 + (((pkb >> 12) & 15) as i32) * x3
                                        + (((pkb >> 20) & 15) as i32) * x5 + (((pkb >> 28) & 15) as i32) * x7;
                    }
                }
                let sca = sa_blk + g * 16;
                let scb = sb_blk + g * 16;
                let bg = x_bias[g];
                simd for l in 16 {
                    ya[l] = ya[l] + (da0[l] + da1[l] + bg) * w_sc[sca + l];
                    yb[l] = yb[l] + (db0[l] + db1[l] + bg) * w_sc[scb + l];
                }
            }
            for l in 0..16 { ys[o0 + l] = ya[l]; ys[o0 + 16 + l] = yb[l]; }
            bi = bi + 2;
        }
        if bi < b_per {
            let blk = blk0 + bi;
            let q_blk = q_off + blk * n_grps * 64;
            let s_blk = s_off + blk * n_grps * 16;
            var y16: f32[16] = [0.0; 16];
            let o0 = bi * 16;
            if add_res {
                for l in 0..16 { y16[l] = ys[o0 + l]; }
            }
            for g in 0..n_grps {
                var d0: f32[16] = [0.0; 16];
                var d1: f32[16] = [0.0; 16];
                let qg = q_blk + g * 64;
                let k0 = g * 32;
                for widx in 0..4 {
                    let qw = qg + widx * 16;
                    let kw = k0 + widx * 8;
                    let x0 = x[kw + 0]; let x1 = x[kw + 1];
                    let x2 = x[kw + 2]; let x3 = x[kw + 3];
                    let x4 = x[kw + 4]; let x5 = x[kw + 5];
                    let x6 = x[kw + 6]; let x7 = x[kw + 7];
                    simd for l in 16 {
                        let pk: u32 = w_q4[qw + l];
                        d0[l] = d0[l] + ((pk & 15) as i32) * x0 + (((pk >> 8) & 15) as i32) * x2
                                      + (((pk >> 16) & 15) as i32) * x4 + (((pk >> 24) & 15) as i32) * x6;
                        d1[l] = d1[l] + (((pk >> 4) & 15) as i32) * x1 + (((pk >> 12) & 15) as i32) * x3
                                      + (((pk >> 20) & 15) as i32) * x5 + (((pk >> 28) & 15) as i32) * x7;
                    }
                }
                let sc_off = s_blk + g * 16;
                let bg = x_bias[g];
                simd for l in 16 {
                    y16[l] = y16[l] + (d0[l] + d1[l] + bg) * w_sc[sc_off + l];
                }
            }
            for l in 0..16 { ys[o0 + l] = y16[l]; }
        }
    }
}

fn cpu_rmsnorm(x: const f32[:], g: const f32[:], g_off: i64, C: i64, eps: f32, y: f32[:]) {
    var ss: f32 = 0.0;
    for i in 0..C { ss = ss + x[i] * x[i]; }
    let ms = ss / C;
    let rstd: f32 = if ms <= 255.0 { 1.0 / sqrt(llama_rmsnorm_denom(ms, eps)) } else { 1.0 / sqrt(ms + eps) };
    for i in 0..C { y[i] = x[i] * rstd * g[g_off + i]; }
}

fn run_cpu_backend(
    w: const CpuWeights&, raw: const u8[:], gm: const GgufModel&,
    cossin: const f32[:], prompt: const u32[:], n_gen: i64, max_seq: i64
) {
    let C = w.C;
    let H_ff = w.H_ff;
    let H = w.H;
    let KV_H = w.KV_H;
    let d_h = w.d_h;
    let half_d = d_h / 2;
    let kv_dim = KV_H * d_h;
    let gqa_ratio = H / KV_H;
    let inv_sqrt_d: f32 = 1.0 / sqrt(d_h as f32);
    let use_vnni: bool = cpu_vnni_available();
    let n_threads: i64 = if use_vnni { 8 } else { 16 };

    // Repack weights into 16-row AVX-512 layout only when falling back to FP32 SIMD GEMV
    var emb_q: u32[>..] = []; var emb_s: f32[>..] = [];
    var qkv_q: u32[>..] = []; var qkv_s: f32[>..] = [];
    var o_q: u32[>..] = []; var o_s: f32[>..] = [];
    var gu_q: u32[>..] = []; var gu_s: f32[>..] = [];
    var dn_q: u32[>..] = []; var dn_s: f32[>..] = [];
    if !use_vnni {
        if w.has_out_w {
            repack_16row(w.out_q4, w.out_sc, w.V, C, emb_q, emb_s);
        } else {
            repack_16row(w.embed_q4, w.embed_sc, w.V, C, emb_q, emb_s);
        }
        repack_16row(w.qkv_q4, w.qkv_sc, w.n_layers * w.qkv_n, C, qkv_q, qkv_s);
        repack_16row(w.o_q4, w.o_sc, w.n_layers * C, C, o_q, o_s);
        repack_16row(w.gu_q4, w.gu_sc, w.n_layers * w.gu_n, C, gu_q, gu_s);
        repack_16row(w.dn_q4, w.dn_sc, w.n_layers * C, H_ff, dn_q, dn_s);
    }

    var x: f32[>..] = []; x.resize(C, 0.0);
    var xn: f32[>..] = []; xn.resize(C, 0.0);
    var qkv: f32[>..] = []; qkv.resize(w.qkv_n, 0.0);
    var qrot: f32[>..] = []; qrot.resize(C, 0.0);
    var att: f32[>..] = []; att.resize(C, 0.0);
    var gu: f32[>..] = []; gu.resize(w.gu_n, 0.0);
    var h_act: f32[>..] = []; h_act.resize(H_ff, 0.0);
    var logits: f32[>..] = []; logits.resize(w.V, 0.0);
    var k_cache: f32[>..] = []; k_cache.resize(w.n_layers * max_seq * kv_dim, 0.0);
    var v_cache: f32[>..] = []; v_cache.resize(w.n_layers * max_seq * kv_dim, 0.0);
    var scores: f32[>..] = []; scores.resize(max_seq, 0.0);

    let total_steps = prompt.len + n_gen;
    var gen_ids: u32[>..] = []; gen_ids.resize(n_gen, 0);
    var cur_tok: u32 = prompt[0];
    var t_gen0: i64 = 0;
    var ns_qkv: i64 = 0; var ns_att: i64 = 0; var ns_o: i64 = 0;
    var ns_gu: i64 = 0; var ns_dn: i64 = 0; var ns_lm: i64 = 0;

    for pos in 0..total_steps {
        if pos == prompt.len {
            t_gen0 = clock_ns();
            ns_qkv = 0; ns_att = 0; ns_o = 0; ns_gu = 0; ns_dn = 0; ns_lm = 0;
        }
        if pos < prompt.len { cur_tok = prompt[pos]; }
        if pos >= prompt.len {
            gen_ids[pos - prompt.len] = cur_tok;
        }
        let cur_len = pos + 1;

        // 1. Embed lookup
        let q_words = C / 8;
        let n_grps = C / 32;
        for c in 0..C {
            let g = c >> 5;
            let widx = (c >> 3) & 3;
            let sh = ((c & 7) * 4) as u32;
            let pk = w.embed_q4[cur_tok * q_words + g * 4 + widx];
            let q_c: f32 = (((pk >> sh) & 15) as i32) - 8;
            x[c] = gguf_q4_0_dequant(q_c, w.embed_sc[cur_tok * n_grps + g]);
        }

        // 2. Transformer layers
        for l in 0..w.n_layers {
            let t0_l = clock_ns();
            cpu_rmsnorm(x, w.norm_att, l * C, C, w.eps, xn);
            if use_vnni {
                let _ = cpu_vnni_gemv_q4(xn, w.qkv_q4, w.qkv_sc, l * w.qkv_n * q_words, l * w.qkv_n * n_grps, C, w.qkv_n, false, qkv, n_threads);
            } else {
                cpu_gemv_q4_avx512(xn, qkv_q, qkv_s, l * w.qkv_n * q_words, l * w.qkv_n * n_grps, C, w.qkv_n, false, qkv, n_threads);
            }
            let t1_l = clock_ns(); ns_qkv = ns_qkv + (t1_l - t0_l);

            // GGUF Interleaved RoPE + KV Cache write
            for h in 0..H {
                let base = h * d_h;
                for d in 0..half_d {
                    let cv = cossin[pos * d_h + d];
                    let sv = cossin[pos * d_h + half_d + d];
                    let x0 = qkv[base + 2 * d];
                    let x1 = qkv[base + 2 * d + 1];
                    qrot[base + 2 * d] = llama_rope_x0(x0, x1, cv, sv);
                    qrot[base + 2 * d + 1] = llama_rope_x1(x0, x1, cv, sv);
                }
            }
            for kvh in 0..KV_H {
                let k_src = C + kvh * d_h;
                let v_src = C + kv_dim + kvh * d_h;
                let kv_dst = (l * max_seq + pos) * kv_dim + kvh * d_h;
                for d in 0..half_d {
                    let cv = cossin[pos * d_h + d];
                    let sv = cossin[pos * d_h + half_d + d];
                    let k0 = qkv[k_src + 2 * d];
                    let k1 = qkv[k_src + 2 * d + 1];
                    k_cache[kv_dst + 2 * d] = llama_rope_x0(k0, k1, cv, sv);
                    k_cache[kv_dst + 2 * d + 1] = llama_rope_x1(k0, k1, cv, sv);
                    v_cache[kv_dst + 2 * d] = qkv[v_src + 2 * d];
                    v_cache[kv_dst + 2 * d + 1] = qkv[v_src + 2 * d + 1];
                }
            }

            // AVX-512 SIMD + Multi-Threaded GQA Attention (contiguous K/V loads, zero strided misses!)
            if use_vnni {
                cpu_vnni_gqa_attn_c(qrot, k_cache, v_cache, att, H, gqa_ratio, d_h, cur_len, kv_dim, l * max_seq * kv_dim, inv_sqrt_d, n_threads);
            } else {
            par for h in 0..H {
                let kvh = h / gqa_ratio;
                let kv_lbase = l * max_seq * kv_dim + kvh * d_h;
                let q_off = h * d_h;
                var sc_buf: f32[512] = [0.0; 512];
                var mx: f32 = -64.0;
                for t in 0..cur_len {
                    let kb = kv_lbase + t * kv_dim;
                    var dot16: f32[16] = [0.0; 16];
                    var d0: i64 = 0;
                    while d0 < d_h {
                        simd for ll in 16 {
                            dot16[ll] = dot16[ll] + qrot[q_off + d0 + ll] * k_cache[kb + d0 + ll];
                        }
                        d0 = d0 + 16;
                    }
                    var dot: f32 = 0.0;
                    for ll in 0..16 { dot = dot + dot16[ll]; }
                    var sc = dot * inv_sqrt_d;
                    if sc < -64.0 { sc = -64.0; }
                    if sc > 64.0 { sc = 64.0; }
                    sc_buf[t] = sc;
                    if sc > mx { mx = sc; }
                }
                var sum: f32 = 0.0;
                for t in 0..cur_len {
                    let e = exp(llama_softmax_shift(sc_buf[t], mx));
                    sc_buf[t] = e;
                    sum = sum + e;
                }
                let inv_s: f32 = 1.0 / sum;
                let att_h = att.chunk(h, H);
                if d_h == 64 {
                    var o0: f32[16] = [0.0; 16];
                    var o1: f32[16] = [0.0; 16];
                    var o2: f32[16] = [0.0; 16];
                    var o3: f32[16] = [0.0; 16];
                    for t in 0..cur_len {
                        let wt = sc_buf[t] * inv_s;
                        let vb = kv_lbase + t * kv_dim;
                        simd for ll in 16 {
                            o0[ll] = o0[ll] + wt * v_cache[vb + ll];
                            o1[ll] = o1[ll] + wt * v_cache[vb + 16 + ll];
                            o2[ll] = o2[ll] + wt * v_cache[vb + 32 + ll];
                            o3[ll] = o3[ll] + wt * v_cache[vb + 48 + ll];
                        }
                    }
                    for ll in 0..16 {
                        att_h[ll] = o0[ll];
                        att_h[16 + ll] = o1[ll];
                        att_h[32 + ll] = o2[ll];
                        att_h[48 + ll] = o3[ll];
                    }
                } else {
                    var d0: i64 = 0;
                    while d0 < d_h {
                        var o16: f32[16] = [0.0; 16];
                        for t in 0..cur_len {
                            let wt = sc_buf[t] * inv_s;
                            let vb = kv_lbase + t * kv_dim + d0;
                            simd for ll in 16 {
                                o16[ll] = o16[ll] + wt * v_cache[vb + ll];
                            }
                        }
                        for ll in 0..16 { att_h[d0 + ll] = o16[ll]; }
                        d0 = d0 + 16;
                    }
                }
            }
            }

            let t2_l = clock_ns(); ns_att = ns_att + (t2_l - t1_l);
            if use_vnni {
                let _ = cpu_vnni_gemv_q4(att, w.o_q4, w.o_sc, l * C * q_words, l * C * n_grps, C, C, true, x, n_threads);
            } else {
                cpu_gemv_q4_avx512(att, o_q, o_s, l * C * q_words, l * C * n_grps, C, C, true, x, n_threads);
            }
            let t3_l = clock_ns(); ns_o = ns_o + (t3_l - t2_l);
            cpu_rmsnorm(x, w.norm_ffn, l * C, C, w.eps, xn);
            if use_vnni {
                let _ = cpu_vnni_gemv_q4(xn, w.gu_q4, w.gu_sc, l * w.gu_n * q_words, l * w.gu_n * n_grps, C, w.gu_n, false, gu, n_threads);
            } else {
                cpu_gemv_q4_avx512(xn, gu_q, gu_s, l * w.gu_n * q_words, l * w.gu_n * n_grps, C, w.gu_n, false, gu, n_threads);
            }
            let t4_l = clock_ns(); ns_gu = ns_gu + (t4_l - t3_l);
            if use_vnni {
                cpu_vnni_swiglu_c(gu, h_act, H_ff, n_threads);
            } else {
                let sw_nw: i64 = 8;
                let sw_per = H_ff / sw_nw;
                par for wt in 0..sw_nw {
                    let hc = h_act.chunk(wt, sw_nw);
                    let i0 = wt * sw_per;
                    for ii in 0..sw_per {
                        let g = gu[i0 + ii];
                        hc[ii] = (g / (1.0 + exp(-g))) * gu[H_ff + i0 + ii];
                    }
                }
            }
            if use_vnni {
                let _ = cpu_vnni_gemv_q4(h_act, w.dn_q4, w.dn_sc, l * C * (H_ff / 8), l * C * (H_ff / 32), H_ff, C, true, x, n_threads);
            } else {
                cpu_gemv_q4_avx512(h_act, dn_q, dn_s, l * C * (H_ff / 8), l * C * (H_ff / 32), H_ff, C, true, x, n_threads);
            }
            let t5_l = clock_ns(); ns_dn = ns_dn + (t5_l - t4_l);
        }

        // 3. Final RMSNorm + LM Head + Argmax (skip LM head during prompt prefill except last token!)
        if pos >= prompt.len - 1 {
            let t_lm0 = clock_ns();
            cpu_rmsnorm(x, w.norm_fin, 0, C, w.eps, xn);
            if use_vnni {
                if w.has_out_w {
                    let _ = cpu_vnni_gemv_q4(xn, w.out_q4, w.out_sc, 0, 0, C, w.V, false, logits, n_threads);
                } else {
                    let _ = cpu_vnni_gemv_q4(xn, w.embed_q4, w.embed_sc, 0, 0, C, w.V, false, logits, n_threads);
                }
            } else {
                cpu_gemv_q4_avx512(xn, emb_q, emb_s, 0, 0, C, w.V, false, logits, n_threads);
            }
            var best_v: f32 = -1.0e9;
            var best_i: u32 = 0;
            for v in 0..w.V {
                if logits[v] > best_v { best_v = logits[v]; best_i = v as u32; }
            }
            cur_tok = best_i;
            ns_lm = ns_lm + (clock_ns() - t_lm0);
        }
    }

    let wall_ms = (clock_ns() - t_gen0) / 1000000.0;
    let tok_s = n_gen * 1000.0 / wall_ms;

    var out_text: u8[>..] = [];
    for s in 0..n_gen {
        let id = gen_ids[s] as i64;
        if id == gm.eos_id || id == 0 { break; }
        gguf_append_token(raw, gm, id, out_text);
    }

    print("");
    if use_vnni {
        print("llama.goose (CPU 8T AVX-512 VNNI + Persistent Pool, AnTT-verified Q4_0):");
    } else {
        print("llama.goose (CPU 16T SIMD, AnTT-verified Q4_0):");
    }
    print(out_text);
    print("");
    var dmsg: u8[>..] = [];
    format(dmsg, "CPU Decode (", n_gen, " tok, B=1, ", w.n_layers, "L Q4_0): ");
    format_flt(dmsg, wall_ms, 2);
    format(dmsg, " ms (");
    format_flt(dmsg, wall_ms / n_gen, 3);
    format(dmsg, " ms/tok, ");
    format_flt(dmsg, tok_s, 1);
    format(dmsg, " tok/s) | qkv="); format_flt(dmsg, ns_qkv / 1000000.0, 1);
    format(dmsg, " att="); format_flt(dmsg, ns_att / 1000000.0, 1);
    format(dmsg, " o="); format_flt(dmsg, ns_o / 1000000.0, 1);
    format(dmsg, " gu="); format_flt(dmsg, ns_gu / 1000000.0, 1);
    format(dmsg, " dn="); format_flt(dmsg, ns_dn / 1000000.0, 1);
    format(dmsg, " lm="); format_flt(dmsg, ns_lm / 1000000.0, 1);
    print(dmsg);
}

fn f32_to_f16_bits(x: f32) -> u32 {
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
    if m >= 1024 {
        e = e + 1;
        return sign | ((e as u32) << 10);
    }
    return sign | ((e as u32) << 10) | (m as u32);
}

fn upload_sc_f16(sc: const f32[:]) -> i64 {
    let n_pairs = sc.len / 2;
    var pk: u32[>..] = [];
    pk.resize(n_pairs, 0);
    for i in 0..n_pairs {
        let lo = f32_to_f16_bits(sc[i * 2]);
        let hi = f32_to_f16_bits(sc[i * 2 + 1]);
        pk[i] = lo | (hi << 16);
    }
    let b = vk_buf_create(n_pairs * 4);
    vk_upload_u32(b, pk);
    return b;
}

// Native on-device K-quant helpers (Q4_K=12: 36 u32/256w exact; Q6_K=14: 56 u32/256w = 14 UVec4 aligned)
fn gguf_native_k_type(gm: const GgufModel&, tidx: i64) -> i64 {
    if tidx < 0 { return 0; }
    let t = gm.tensors[tidx];
    if (t.dim0 % 256) != 0 { return 0; }
    if t.ggml_type == 12 || t.ggml_type == 14 { return t.ggml_type; }
    return 0;
}

fn pack_gguf_q4k_into(raw: const u8[:], gm: const GgufModel&, tidx: i64, dst: u32[:], dst_off: i64) {
    let t = gm.tensors[tidx];
    let n_words = t.dim1 * (t.dim0 / 256) * 36;
    let base = gm.data_base + t.data_off;
    for i in 0..n_words {
        let o = base + i * 4;
        dst[dst_off + i] = (raw[o] as u32) | ((raw[o + 1] as u32) << 8)
                         | ((raw[o + 2] as u32) << 16) | ((raw[o + 3] as u32) << 24);
    }
}

fn pack_gguf_q6k_into(raw: const u8[:], gm: const GgufModel&, tidx: i64, dst: u32[:], dst_off: i64) {
    let t = gm.tensors[tidx];
    let n_sb = t.dim1 * (t.dim0 / 256);
    let base = gm.data_base + t.data_off;
    for sb in 0..n_sb {
        let bo = base + sb * 210;
        let doff = dst_off + sb * 56;
        for w in 0..52 {
            let o = bo + w * 4;
            dst[doff + w] = (raw[o] as u32) | ((raw[o + 1] as u32) << 8)
                          | ((raw[o + 2] as u32) << 16) | ((raw[o + 3] as u32) << 24);
        }
        dst[doff + 52] = (raw[bo + 208] as u32) | ((raw[bo + 209] as u32) << 8);
    }
}

fn upload_gguf_q4k(raw: const u8[:], gm: const GgufModel&, tidx: i64) -> i64 {
    let t = gm.tensors[tidx];
    let n_words = t.dim1 * (t.dim0 / 256) * 36;
    var tmp: u32[>..] = [];
    tmp.resize(n_words, 0);
    pack_gguf_q4k_into(raw, gm, tidx, tmp, 0);
    let b = vk_buf_create(n_words * 4);
    vk_upload_u32(b, tmp);
    return b;
}

fn upload_gguf_q6k(raw: const u8[:], gm: const GgufModel&, tidx: i64) -> i64 {
    let t = gm.tensors[tidx];
    let n_words = t.dim1 * (t.dim0 / 256) * 56;
    var tmp: u32[>..] = [];
    tmp.resize(n_words, 0);
    pack_gguf_q6k_into(raw, gm, tidx, tmp, 0);
    let b = vk_buf_create(n_words * 4);
    vk_upload_u32(b, tmp);
    return b;
}

fn upload_gguf_q4k_2(raw: const u8[:], gm: const GgufModel&, t1: i64, t2: i64) -> i64 {
    let w1 = gm.tensors[t1].dim1 * (gm.tensors[t1].dim0 / 256) * 36;
    let w2 = gm.tensors[t2].dim1 * (gm.tensors[t2].dim0 / 256) * 36;
    var tmp: u32[>..] = [];
    tmp.resize(w1 + w2, 0);
    pack_gguf_q4k_into(raw, gm, t1, tmp, 0);
    pack_gguf_q4k_into(raw, gm, t2, tmp, w1);
    let b = vk_buf_create((w1 + w2) * 4);
    vk_upload_u32(b, tmp);
    return b;
}

fn upload_gguf_q4k_3(raw: const u8[:], gm: const GgufModel&, t1: i64, t2: i64, t3: i64) -> i64 {
    let w1 = gm.tensors[t1].dim1 * (gm.tensors[t1].dim0 / 256) * 36;
    let w2 = gm.tensors[t2].dim1 * (gm.tensors[t2].dim0 / 256) * 36;
    let w3 = gm.tensors[t3].dim1 * (gm.tensors[t3].dim0 / 256) * 36;
    var tmp: u32[>..] = [];
    tmp.resize(w1 + w2 + w3, 0);
    pack_gguf_q4k_into(raw, gm, t1, tmp, 0);
    pack_gguf_q4k_into(raw, gm, t2, tmp, w1);
    pack_gguf_q4k_into(raw, gm, t3, tmp, w1 + w2);
    let b = vk_buf_create((w1 + w2 + w3) * 4);
    vk_upload_u32(b, tmp);
    return b;
}

fn lg_pipe(vk_s: const u8[:], cu_s: const u8[:], hip_s: const u8[:], n_ro: i64, n_rw: i64) -> i64 {
    return vk_pipe_create(if vk_is_cuda() != 0 { cu_s } else if vk_is_hip() != 0 { hip_s } else { vk_s }, n_ro, n_rw);
}

fn run_gpu_backend(
    w: const CpuWeights&, raw: const u8[:], gm: const GgufModel&,
    cossin: const f32[:], prompt: const u32[:], n_gen: i64, max_seq: i64, do_profile: bool,
    serve_port: i64, is_st: bool
) {
    if vk_init_cuda() != 0 {
        print("llama.goose: vk_init failed");
        goose_exit_failure();
    }
    vk_print_device();

    let C = w.C;
    let H_ff = w.H_ff;
    let H = w.H;
    let KV_H = w.KV_H;
    let d_h = w.d_h;
    let kv_dim = KV_H * d_h;
    let q_words = C / 8;
    let n_grps = C / 32;
    let dn_words = H_ff / 8;
    let dn_grps = H_ff / 32;

    let tid_emb = if is_st { -1 } else { gguf_find_tensor(raw, gm, "token_embd.weight") };
    let emb_kt = if is_st { 0 } else { gguf_native_k_type(gm, tid_emb) };
    let tid_out = if is_st { -1 } else { gguf_find_tensor(raw, gm, "output.weight") };
    let out_kt = if is_st { 0 } else if tid_out >= 0 { gguf_native_k_type(gm, tid_out) } else { emb_kt };

    var b_embed_q4: i64 = -1;
    var b_embed_sc: i64 = -1;
    var b_embed_k: i64 = -1;
    var n_native_q4k: i64 = 0;
    var n_native_q6k: i64 = 0;
    if emb_kt == 12 {
        b_embed_k = upload_gguf_q4k(raw, gm, tid_emb);
        n_native_q4k = n_native_q4k + 1;
    } else if emb_kt == 14 {
        b_embed_k = upload_gguf_q6k(raw, gm, tid_emb);
        n_native_q6k = n_native_q6k + 1;
    } else {
        b_embed_q4 = vk_buf_create(w.embed_q4.len * 4); vk_upload_u32(b_embed_q4, w.embed_q4);
        b_embed_sc = vk_buf_create(w.embed_sc.len * 4); vk_upload_f32(b_embed_sc, w.embed_sc);
    }

    let b_norm_att = vk_buf_create(w.norm_att.len * 4); vk_upload_f32(b_norm_att, w.norm_att);
    let b_norm_ffn = vk_buf_create(w.norm_ffn.len * 4); vk_upload_f32(b_norm_ffn, w.norm_ffn);
    let b_norm_fin = vk_buf_create(w.norm_fin.len * 4); vk_upload_f32(b_norm_fin, w.norm_fin);

    var b_qkv_q4: i64 = -1; var b_qkv_sc: i64 = -1;
    if w.qkv_q4.len > 0 { b_qkv_q4 = vk_buf_create(w.qkv_q4.len * 4); vk_upload_u32(b_qkv_q4, w.qkv_q4); b_qkv_sc = upload_sc_f16(w.qkv_sc); }
    var b_o_q4: i64 = -1; var b_o_sc: i64 = -1;
    if w.o_q4.len > 0 { b_o_q4 = vk_buf_create(w.o_q4.len * 4); vk_upload_u32(b_o_q4, w.o_q4); b_o_sc = upload_sc_f16(w.o_sc); }
    var b_gu_q4: i64 = -1; var b_gu_sc: i64 = -1;
    if w.gu_q4.len > 0 { b_gu_q4 = vk_buf_create(w.gu_q4.len * 4); vk_upload_u32(b_gu_q4, w.gu_q4); b_gu_sc = upload_sc_f16(w.gu_sc); }
    var b_dn_q4: i64 = -1; var b_dn_sc: i64 = -1;
    if w.dn_q4.len > 0 { b_dn_q4 = vk_buf_create(w.dn_q4.len * 4); vk_upload_u32(b_dn_q4, w.dn_q4); b_dn_sc = upload_sc_f16(w.dn_sc); }

    var b_lm_q4: i64 = b_embed_q4;
    var b_lm_sc: i64 = -1;
    var b_lm_k: i64 = -1;
    if out_kt == 12 {
        b_lm_k = if tid_out >= 0 { upload_gguf_q4k(raw, gm, tid_out) } else { b_embed_k };
        if tid_out >= 0 { n_native_q4k = n_native_q4k + 1; }
    } else if out_kt == 14 {
        b_lm_k = if tid_out >= 0 { upload_gguf_q6k(raw, gm, tid_out) } else { b_embed_k };
        if tid_out >= 0 { n_native_q6k = n_native_q6k + 1; }
    } else {
        b_lm_sc = if w.has_out_w { upload_sc_f16(w.out_sc) } else { upload_sc_f16(w.embed_sc) };
        if w.has_out_w {
            b_lm_q4 = vk_buf_create(w.out_q4.len * 4); vk_upload_u32(b_lm_q4, w.out_q4);
        }
    }

    let b_cossin = vk_buf_create(cossin.len * 4); vk_upload_f32(b_cossin, cossin);
    let b_k_cache = vk_buf_create(w.n_layers * max_seq * (kv_dim / 2) * 4); // Packed 2xF16 KV-cache (2x smaller!)
    let b_v_cache = vk_buf_create(w.n_layers * max_seq * (kv_dim / 2) * 4); // Packed 2xF16 KV-cache (2x smaller!)
    let b_sk_part = vk_buf_create(H * 16 * 130 * 4);                        // Split-K flash-decoding scratch (S=16)
    if b_k_cache < 0 || b_v_cache < 0 || b_sk_part < 0 {
        print("llama.goose: VRAM allocation failed for KV cache (try lower --max-seq)");
        vk_shutdown();
        goose_exit_failure();
    }
    let b_eps = vk_buf_create(4); vk_upload_f32(b_eps, [w.eps]);

    let b_x = vk_buf_create(C * 4);
    let b_x_q8 = vk_buf_create(n_grps * 8 * 4);
    let b_x_db = vk_buf_create(n_grps * 2 * 4);
    let b_qkv = vk_buf_create(w.qkv_n * 4);
    let b_att_q8 = vk_buf_create(n_grps * 8 * 4);
    let b_att_db = vk_buf_create(n_grps * 2 * 4);
    let b_gu = vk_buf_create(w.gu_n * 4);
    let b_h_q8 = vk_buf_create(dn_grps * 8 * 4);
    let b_h_db = vk_buf_create(dn_grps * 2 * 4);
    let b_logits = vk_buf_create(w.V * 4);
    let b_pval = vk_buf_create(64 * 4);
    let b_pidx = vk_buf_create(64 * 4);

    // Batched CoopMat prefill scratch (B <= 64, ~8 MB for Llama-3.2-1B)
    let pf_max_b: i64 = 64;
    let b_pf_toks = vk_buf_create(pf_max_b * 4);
    let b_pf_bcfg = vk_buf_create(8); // [B, pos0]
    let b_x_b = vk_buf_create(pf_max_b * C * 4);
    let b_xn_b = vk_buf_create(pf_max_b * C * 4);
    let b_qkv_b = vk_buf_create(pf_max_b * w.qkv_n * 4);
    let b_att_b = vk_buf_create(pf_max_b * C * 4);
    let b_gu_b = vk_buf_create(pf_max_b * w.gu_n * 4);
    let b_h_b = vk_buf_create(pf_max_b * H_ff * 4);

    let b_tok_cfg = vk_buf_create(8);
    let b_pos_buf = vk_buf_create(16); // [pos, cur_len, gen_idx, record_flag]
    let b_gen_ids = vk_buf_create((n_gen + 24) * 4);

    let c_C = upload_u32_1(C as u32);
    var p_embed: i64 = -1;
    var p_pf_embed: i64 = -1;
    if emb_kt == 12 {
        p_embed = lg_pipe(SHADER_LLAMA_EMBED_Q4K, SHADER_LLAMA_EMBED_Q4K_PTX, SHADER_LLAMA_EMBED_Q4K_HIP, 2, 1);
        vk_pipe_bind(p_embed, [b_embed_k, b_tok_cfg], [b_x]);
        p_pf_embed = lg_pipe(SHADER_LLAMA_EMBED_Q4K_B, SHADER_LLAMA_EMBED_Q4K_B_PTX, SHADER_LLAMA_EMBED_Q4K_B_HIP, 4, 1);
        vk_pipe_bind(p_pf_embed, [b_embed_k, b_pf_toks, c_C, b_pf_bcfg], [b_x_b]);
    } else if emb_kt == 14 {
        p_embed = lg_pipe(SHADER_LLAMA_EMBED_Q6K, SHADER_LLAMA_EMBED_Q6K_PTX, SHADER_LLAMA_EMBED_Q6K_HIP, 2, 1);
        vk_pipe_bind(p_embed, [b_embed_k, b_tok_cfg], [b_x]);
        p_pf_embed = lg_pipe(SHADER_LLAMA_EMBED_Q6K_B, SHADER_LLAMA_EMBED_Q6K_B_PTX, SHADER_LLAMA_EMBED_Q6K_B_HIP, 4, 1);
        vk_pipe_bind(p_pf_embed, [b_embed_k, b_pf_toks, c_C, b_pf_bcfg], [b_x_b]);
    } else {
        p_embed = lg_pipe(SHADER_LLAMA_EMBED_Q4, SHADER_LLAMA_EMBED_Q4_PTX, SHADER_LLAMA_EMBED_Q4_HIP, 3, 1);
        vk_pipe_bind(p_embed, [b_embed_q4, b_embed_sc, b_tok_cfg], [b_x]);
        p_pf_embed = lg_pipe(SHADER_LLAMA_EMBED_Q4_B, SHADER_LLAMA_EMBED_Q4_B_PTX, SHADER_LLAMA_EMBED_Q4_B_HIP, 5, 1);
        vk_pipe_bind(p_pf_embed, [b_embed_q4, b_embed_sc, b_pf_toks, c_C, b_pf_bcfg], [b_x_b]);
    }

    let c_swi = upload_u32_1(H_ff as u32);
    let p_swiglu = lg_pipe(SHADER_LLAMA_SWIGLU_Q8, SHADER_LLAMA_SWIGLU_Q8_PTX, SHADER_LLAMA_SWIGLU_Q8_HIP, 2, 2);
    vk_pipe_bind(p_swiglu, [b_gu, c_swi], [b_h_q8, b_h_db]);

    let p_pf_swiglu = lg_pipe(SHADER_LLAMA_SWIGLU_B, SHADER_LLAMA_SWIGLU_B_PTX, SHADER_LLAMA_SWIGLU_B_HIP, 3, 1);
    vk_pipe_bind(p_pf_swiglu, [b_gu_b, c_swi, b_pf_bcfg], [b_h_b]);
    let p_pf_copy = lg_pipe(SHADER_LLAMA_COPY_LAST_ROW, SHADER_LLAMA_COPY_LAST_ROW_PTX, SHADER_LLAMA_COPY_LAST_ROW_HIP, 3, 1);
    vk_pipe_bind(p_pf_copy, [b_x_b, c_C, b_pf_bcfg], [b_x]);

    var p_natt: i64[>..] = []; p_natt.resize(w.n_layers, 0);
    var p_qkv: i64[>..] = []; p_qkv.resize(w.n_layers, 0);
    var p_v_ex: i64[>..] = []; p_v_ex.resize(w.n_layers, -1);
    var wgs_qkv: i64[>..] = []; wgs_qkv.resize(w.n_layers, 0);
    var wgs_v_ex: i64[>..] = []; wgs_v_ex.resize(w.n_layers, 0);
    var p_attn: i64[>..] = []; p_attn.resize(w.n_layers, 0);
    var p_attn_sk: i64[>..] = []; p_attn_sk.resize(w.n_layers, 0);
    var p_attn_red: i64[>..] = []; p_attn_red.resize(w.n_layers, 0);
    var p_o: i64[>..] = []; p_o.resize(w.n_layers, 0);
    var wgs_o: i64[>..] = []; wgs_o.resize(w.n_layers, 0);
    var p_nffn: i64[>..] = []; p_nffn.resize(w.n_layers, 0);
    var p_gu: i64[>..] = []; p_gu.resize(w.n_layers, 0);
    var wgs_gu: i64[>..] = []; wgs_gu.resize(w.n_layers, 0);
    var p_dn: i64[>..] = []; p_dn.resize(w.n_layers, 0);
    var wgs_dn: i64[>..] = []; wgs_dn.resize(w.n_layers, 0);

    // Batched CoopMat prefill per-layer pipelines (gracefully disabled if GPU lacks VK_KHR_cooperative_matrix)
    var p_pf_natt: i64[>..] = []; p_pf_natt.resize(w.n_layers, -1);
    var p_pf_qkv: i64[>..] = []; p_pf_qkv.resize(w.n_layers, -1);
    var p_pf_v_ex: i64[>..] = []; p_pf_v_ex.resize(w.n_layers, -1);
    var pf_qkv_n: i64[>..] = []; pf_qkv_n.resize(w.n_layers, w.qkv_n);
    var p_pf_kvw: i64[>..] = []; p_pf_kvw.resize(w.n_layers, -1);
    var p_pf_attn: i64[>..] = []; p_pf_attn.resize(w.n_layers, -1);
    var p_pf_o: i64[>..] = []; p_pf_o.resize(w.n_layers, -1);
    var p_pf_nffn: i64[>..] = []; p_pf_nffn.resize(w.n_layers, -1);
    var p_pf_gu: i64[>..] = []; p_pf_gu.resize(w.n_layers, -1);
    var p_pf_dn: i64[>..] = []; p_pf_dn.resize(w.n_layers, -1);
    var has_coop_pf: bool = (vk_has_coop_mat() != 0) && b_pf_toks >= 0 && b_pf_bcfg >= 0 && b_x_b >= 0 && b_xn_b >= 0
                         && b_qkv_b >= 0 && b_att_b >= 0 && b_gu_b >= 0 && b_h_b >= 0
                         && p_pf_embed >= 0 && p_pf_swiglu >= 0 && p_pf_copy >= 0;
    var nbuf: u8[>..] = [];

    for l in 0..w.n_layers {
        let lu = l as u32;
        let c_na = upload_u32_2(C as u32, lu * (C as u32));
        let c_att = upload_u32_5(lu, H as u32, KV_H as u32, d_h as u32, max_seq as u32);
        let c_nf = upload_u32_2(C as u32, lu * (C as u32));

        p_natt[l] = lg_pipe(SHADER_LLAMA_RMSNORM_Q8, SHADER_LLAMA_RMSNORM_Q8_PTX, SHADER_LLAMA_RMSNORM_Q8_HIP, 4, 2);
        vk_pipe_bind(p_natt[l], [b_x, b_norm_att, b_eps, c_na], [b_x_q8, b_x_db]);

        // Detect per-layer native Q4_K / Q6_K tensors
        var tid_q: i64 = -1; var tid_k: i64 = -1; var tid_v: i64 = -1;
        var tid_o: i64 = -1; var tid_g: i64 = -1; var tid_u: i64 = -1; var tid_d: i64 = -1;
        if !is_st {
            make_blk_name(l, "attn_q.weight", nbuf); tid_q = gguf_find_tensor(raw, gm, nbuf);
            make_blk_name(l, "attn_k.weight", nbuf); tid_k = gguf_find_tensor(raw, gm, nbuf);
            make_blk_name(l, "attn_v.weight", nbuf); tid_v = gguf_find_tensor(raw, gm, nbuf);
            make_blk_name(l, "attn_output.weight", nbuf); tid_o = gguf_find_tensor(raw, gm, nbuf);
            make_blk_name(l, "ffn_gate.weight", nbuf); tid_g = gguf_find_tensor(raw, gm, nbuf);
            make_blk_name(l, "ffn_up.weight", nbuf); tid_u = gguf_find_tensor(raw, gm, nbuf);
            make_blk_name(l, "ffn_down.weight", nbuf); tid_d = gguf_find_tensor(raw, gm, nbuf);
        }
        let qt = gguf_native_k_type(gm, tid_q);
        let kt = gguf_native_k_type(gm, tid_k);
        let vt = gguf_native_k_type(gm, tid_v);
        let ot = gguf_native_k_type(gm, tid_o);
        let gt = gguf_native_k_type(gm, tid_g);
        let ut = gguf_native_k_type(gm, tid_u);
        let dt = gguf_native_k_type(gm, tid_d);

        // Q/K/V projection (native Q4_K / Q6_K or fused Q4_0)
        var b_qk_nat: i64 = -1;
        var b_v_nat: i64 = -1;
        var c_qkv_nat: i64 = -1;
        var c_pf_qkv_nat: i64 = -1;
        var c_v_nat: i64 = -1;
        var c_pf_v_nat: i64 = -1;
        let qkv_native_all = qt == 12 && kt == 12 && vt == 12;
        let qkv_native_split = qt == 12 && kt == 12 && vt == 14;
        if qkv_native_all {
            b_qk_nat = upload_gguf_q4k_3(raw, gm, tid_q, tid_k, tid_v);
            c_qkv_nat = upload_u32_5(C as u32, w.qkv_n as u32, 0, 0, 0);
            c_pf_qkv_nat = upload_u32_6(C as u32, w.qkv_n as u32, 0, 0, 0, w.qkv_n as u32);
            p_qkv[l] = lg_pipe(SHADER_LLAMA_GEMV_Q4K_DP4A, SHADER_LLAMA_GEMV_Q4K_DP4A_PTX, SHADER_LLAMA_GEMV_Q4K_DP4A_HIP, 5, 1);
            vk_pipe_bind(p_qkv[l], [b_x_q8, b_x_db, b_qk_nat, b_x, c_qkv_nat], [b_qkv]);
            wgs_qkv[l] = (w.qkv_n + 7) / 8;
            pf_qkv_n[l] = w.qkv_n;
            n_native_q4k = n_native_q4k + 3;
        } else if qkv_native_split {
            let qk_n = C + kv_dim;
            b_qk_nat = upload_gguf_q4k_2(raw, gm, tid_q, tid_k);
            b_v_nat = upload_gguf_q6k(raw, gm, tid_v);
            c_qkv_nat = upload_u32_5(C as u32, qk_n as u32, 0, 0, 0);
            c_pf_qkv_nat = upload_u32_6(C as u32, qk_n as u32, 0, 0, 0, w.qkv_n as u32);
            c_v_nat = upload_u32_5(C as u32, kv_dim as u32, 0, 0, qk_n as u32);
            c_pf_v_nat = upload_u32_6(C as u32, kv_dim as u32, 0, 0, qk_n as u32, w.qkv_n as u32);
            p_qkv[l] = lg_pipe(SHADER_LLAMA_GEMV_Q4K_DP4A, SHADER_LLAMA_GEMV_Q4K_DP4A_PTX, SHADER_LLAMA_GEMV_Q4K_DP4A_HIP, 5, 1);
            vk_pipe_bind(p_qkv[l], [b_x_q8, b_x_db, b_qk_nat, b_x, c_qkv_nat], [b_qkv]);
            p_v_ex[l] = lg_pipe(SHADER_LLAMA_GEMV_Q6K_DP4A, SHADER_LLAMA_GEMV_Q6K_DP4A_PTX, SHADER_LLAMA_GEMV_Q6K_DP4A_HIP, 5, 1);
            vk_pipe_bind(p_v_ex[l], [b_x_q8, b_x_db, b_v_nat, b_x, c_v_nat], [b_qkv]);
            wgs_qkv[l] = (qk_n + 7) / 8;
            wgs_v_ex[l] = (kv_dim + 7) / 8;
            pf_qkv_n[l] = qk_n;
            n_native_q4k = n_native_q4k + 2;
            n_native_q6k = n_native_q6k + 1;
        } else {
            let c_qkv = upload_u32_5(C as u32, w.qkv_n as u32, lu * ((w.qkv_n * q_words) as u32), lu * ((w.qkv_n * n_grps) as u32), 0);
            c_qkv_nat = c_qkv;
            p_qkv[l] = lg_pipe(SHADER_LLAMA_GEMV_Q4_DP4A, SHADER_LLAMA_GEMV_Q4_DP4A_PTX, SHADER_LLAMA_GEMV_Q4_DP4A_HIP, 6, 1);
            vk_pipe_bind(p_qkv[l], [b_x_q8, b_x_db, b_qkv_q4, b_qkv_sc, b_x, c_qkv], [b_qkv]);
            wgs_qkv[l] = (w.qkv_n + 7) / 8;
            pf_qkv_n[l] = w.qkv_n;
        }

        p_attn[l] = lg_pipe(SHADER_LLAMA_ROPE_GQA_ATTN, SHADER_LLAMA_ROPE_GQA_ATTN_PTX, SHADER_LLAMA_ROPE_GQA_ATTN_HIP, 6, 4);
        vk_pipe_bind(p_attn[l], [b_qkv, b_cossin, c_att, b_pos_buf, b_k_cache, b_v_cache], [b_k_cache, b_v_cache, b_att_q8, b_att_db]);

        p_attn_sk[l] = lg_pipe(SHADER_LLAMA_ROPE_GQA_SPLITK, SHADER_LLAMA_ROPE_GQA_SPLITK_PTX, SHADER_LLAMA_ROPE_GQA_SPLITK_HIP, 6, 3);
        vk_pipe_bind(p_attn_sk[l], [b_qkv, b_cossin, c_att, b_pos_buf, b_k_cache, b_v_cache], [b_k_cache, b_v_cache, b_sk_part]);
        p_attn_red[l] = lg_pipe(SHADER_LLAMA_ROPE_GQA_REDUCE, SHADER_LLAMA_ROPE_GQA_REDUCE_PTX, SHADER_LLAMA_ROPE_GQA_REDUCE_HIP, 2, 2);
        vk_pipe_bind(p_attn_red[l], [b_sk_part, c_att], [b_att_q8, b_att_db]);

        // O projection
        var b_o_nat: i64 = -1;
        var c_o_nat: i64 = -1;
        var c_pf_o_nat: i64 = -1;
        if ot == 12 {
            b_o_nat = upload_gguf_q4k(raw, gm, tid_o);
            c_o_nat = upload_u32_5(C as u32, C as u32, 0, 1, 0);
            c_pf_o_nat = upload_u32_6(C as u32, C as u32, 0, 1, 0, C as u32);
            p_o[l] = lg_pipe(SHADER_LLAMA_GEMV_Q4K_DP4A, SHADER_LLAMA_GEMV_Q4K_DP4A_PTX, SHADER_LLAMA_GEMV_Q4K_DP4A_HIP, 5, 1);
            vk_pipe_bind(p_o[l], [b_att_q8, b_att_db, b_o_nat, b_x, c_o_nat], [b_x]);
            wgs_o[l] = (C + 7) / 8;
            n_native_q4k = n_native_q4k + 1;
        } else if ot == 14 {
            b_o_nat = upload_gguf_q6k(raw, gm, tid_o);
            c_o_nat = upload_u32_5(C as u32, C as u32, 0, 1, 0);
            c_pf_o_nat = upload_u32_6(C as u32, C as u32, 0, 1, 0, C as u32);
            p_o[l] = lg_pipe(SHADER_LLAMA_GEMV_Q6K_DP4A, SHADER_LLAMA_GEMV_Q6K_DP4A_PTX, SHADER_LLAMA_GEMV_Q6K_DP4A_HIP, 5, 1);
            vk_pipe_bind(p_o[l], [b_att_q8, b_att_db, b_o_nat, b_x, c_o_nat], [b_x]);
            wgs_o[l] = (C + 7) / 8;
            n_native_q6k = n_native_q6k + 1;
        } else {
            let c_o = upload_u32_5(C as u32, C as u32, lu * ((C * q_words) as u32), lu * ((C * n_grps) as u32), 1);
            c_o_nat = c_o;
            p_o[l] = lg_pipe(SHADER_LLAMA_GEMV_Q4_DP4A, SHADER_LLAMA_GEMV_Q4_DP4A_PTX, SHADER_LLAMA_GEMV_Q4_DP4A_HIP, 6, 1);
            vk_pipe_bind(p_o[l], [b_att_q8, b_att_db, b_o_q4, b_o_sc, b_x, c_o], [b_x]);
            wgs_o[l] = (C + 7) / 8;
        }

        p_nffn[l] = lg_pipe(SHADER_LLAMA_RMSNORM_Q8, SHADER_LLAMA_RMSNORM_Q8_PTX, SHADER_LLAMA_RMSNORM_Q8_HIP, 4, 2);
        vk_pipe_bind(p_nffn[l], [b_x, b_norm_ffn, b_eps, c_nf], [b_x_q8, b_x_db]);

        // Gate+Up projection
        var b_gu_nat: i64 = -1;
        var c_gu_nat: i64 = -1;
        var c_pf_gu_nat: i64 = -1;
        let gu_native = gt == 12 && ut == 12;
        if gu_native {
            b_gu_nat = upload_gguf_q4k_2(raw, gm, tid_g, tid_u);
            c_gu_nat = upload_u32_5(C as u32, w.gu_n as u32, 0, 0, 0);
            c_pf_gu_nat = upload_u32_6(C as u32, w.gu_n as u32, 0, 0, 0, w.gu_n as u32);
            p_gu[l] = lg_pipe(SHADER_LLAMA_GEMV_Q4K_DP4A, SHADER_LLAMA_GEMV_Q4K_DP4A_PTX, SHADER_LLAMA_GEMV_Q4K_DP4A_HIP, 5, 1);
            vk_pipe_bind(p_gu[l], [b_x_q8, b_x_db, b_gu_nat, b_x, c_gu_nat], [b_gu]);
            wgs_gu[l] = (w.gu_n + 7) / 8;
            n_native_q4k = n_native_q4k + 2;
        } else {
            let c_gu = upload_u32_5(C as u32, w.gu_n as u32, lu * ((w.gu_n * q_words) as u32), lu * ((w.gu_n * n_grps) as u32), 0);
            c_gu_nat = c_gu;
            p_gu[l] = lg_pipe(SHADER_LLAMA_GEMV_Q4_DP4A, SHADER_LLAMA_GEMV_Q4_DP4A_PTX, SHADER_LLAMA_GEMV_Q4_DP4A_HIP, 6, 1);
            vk_pipe_bind(p_gu[l], [b_x_q8, b_x_db, b_gu_q4, b_gu_sc, b_x, c_gu], [b_gu]);
            wgs_gu[l] = (w.gu_n + 7) / 8;
        }

        // Down projection
        var b_dn_nat: i64 = -1;
        var c_dn_nat: i64 = -1;
        var c_pf_dn_nat: i64 = -1;
        if dt == 12 {
            b_dn_nat = upload_gguf_q4k(raw, gm, tid_d);
            c_dn_nat = upload_u32_5(H_ff as u32, C as u32, 0, 1, 0);
            c_pf_dn_nat = upload_u32_6(H_ff as u32, C as u32, 0, 1, 0, C as u32);
            p_dn[l] = lg_pipe(SHADER_LLAMA_GEMV_Q4K_DP4A, SHADER_LLAMA_GEMV_Q4K_DP4A_PTX, SHADER_LLAMA_GEMV_Q4K_DP4A_HIP, 5, 1);
            vk_pipe_bind(p_dn[l], [b_h_q8, b_h_db, b_dn_nat, b_x, c_dn_nat], [b_x]);
            wgs_dn[l] = (C + 7) / 8;
            n_native_q4k = n_native_q4k + 1;
        } else if dt == 14 {
            b_dn_nat = upload_gguf_q6k(raw, gm, tid_d);
            c_dn_nat = upload_u32_5(H_ff as u32, C as u32, 0, 1, 0);
            c_pf_dn_nat = upload_u32_6(H_ff as u32, C as u32, 0, 1, 0, C as u32);
            p_dn[l] = lg_pipe(SHADER_LLAMA_GEMV_Q6K_DP4A, SHADER_LLAMA_GEMV_Q6K_DP4A_PTX, SHADER_LLAMA_GEMV_Q6K_DP4A_HIP, 5, 1);
            vk_pipe_bind(p_dn[l], [b_h_q8, b_h_db, b_dn_nat, b_x, c_dn_nat], [b_x]);
            wgs_dn[l] = (C + 7) / 8;
            n_native_q6k = n_native_q6k + 1;
        } else {
            let c_dn = upload_u32_5(H_ff as u32, C as u32, lu * ((C * dn_words) as u32), lu * ((C * dn_grps) as u32), 1);
            c_dn_nat = c_dn;
            p_dn[l] = lg_pipe(SHADER_LLAMA_GEMV_Q4_DP4A, SHADER_LLAMA_GEMV_Q4_DP4A_PTX, SHADER_LLAMA_GEMV_Q4_DP4A_HIP, 6, 1);
            vk_pipe_bind(p_dn[l], [b_h_q8, b_h_db, b_dn_q4, b_dn_sc, b_x, c_dn], [b_x]);
            wgs_dn[l] = (C + 7) / 8;
        }

        if has_coop_pf {
            if qkv_native_all || qkv_native_split {
                p_pf_qkv[l] = vk_pipe_try_create(SHADER_LLAMA_GEMM_Q4K_COOP, 5, 1);
            } else {
                p_pf_qkv[l] = vk_pipe_try_create(SHADER_LLAMA_GEMM_Q4_COOP, 6, 1);
            }
            if p_pf_qkv[l] < 0 {
                has_coop_pf = false;
            } else {
                p_pf_natt[l] = lg_pipe(SHADER_LLAMA_RMSNORM_B, SHADER_LLAMA_RMSNORM_B_PTX, SHADER_LLAMA_RMSNORM_B_HIP, 5, 1);
                vk_pipe_bind(p_pf_natt[l], [b_x_b, b_norm_att, b_eps, c_na, b_pf_bcfg], [b_xn_b]);
                if qkv_native_all || qkv_native_split {
                    vk_pipe_bind(p_pf_qkv[l], [b_xn_b, b_qk_nat, b_x_b, c_pf_qkv_nat, b_pf_bcfg], [b_qkv_b]);
                    if qkv_native_split {
                        p_pf_v_ex[l] = vk_pipe_create(SHADER_LLAMA_GEMM_Q6K_COOP, 5, 1);
                        vk_pipe_bind(p_pf_v_ex[l], [b_xn_b, b_v_nat, b_x_b, c_pf_v_nat, b_pf_bcfg], [b_qkv_b]);
                    }
                } else {
                    vk_pipe_bind(p_pf_qkv[l], [b_xn_b, b_qkv_q4, b_qkv_sc, b_x_b, c_qkv_nat, b_pf_bcfg], [b_qkv_b]);
                }
                p_pf_kvw[l] = lg_pipe(SHADER_LLAMA_PREFILL_KV_WRITE_B, SHADER_LLAMA_PREFILL_KV_WRITE_B_PTX, SHADER_LLAMA_PREFILL_KV_WRITE_B_HIP, 4, 2);
                vk_pipe_bind(p_pf_kvw[l], [b_qkv_b, b_cossin, c_att, b_pf_bcfg], [b_k_cache, b_v_cache]);
                p_pf_attn[l] = lg_pipe(SHADER_LLAMA_PREFILL_ATTN_B, SHADER_LLAMA_PREFILL_ATTN_B_PTX, SHADER_LLAMA_PREFILL_ATTN_B_HIP, 6, 1);
                vk_pipe_bind(p_pf_attn[l], [b_qkv_b, b_cossin, c_att, b_pf_bcfg, b_k_cache, b_v_cache], [b_att_b]);
                if ot == 12 {
                    p_pf_o[l] = vk_pipe_create(SHADER_LLAMA_GEMM_Q4K_COOP, 5, 1);
                    vk_pipe_bind(p_pf_o[l], [b_att_b, b_o_nat, b_x_b, c_pf_o_nat, b_pf_bcfg], [b_x_b]);
                } else if ot == 14 {
                    p_pf_o[l] = vk_pipe_create(SHADER_LLAMA_GEMM_Q6K_COOP, 5, 1);
                    vk_pipe_bind(p_pf_o[l], [b_att_b, b_o_nat, b_x_b, c_pf_o_nat, b_pf_bcfg], [b_x_b]);
                } else {
                    p_pf_o[l] = vk_pipe_create(SHADER_LLAMA_GEMM_Q4_COOP, 6, 1);
                    vk_pipe_bind(p_pf_o[l], [b_att_b, b_o_q4, b_o_sc, b_x_b, c_o_nat, b_pf_bcfg], [b_x_b]);
                }
                p_pf_nffn[l] = lg_pipe(SHADER_LLAMA_RMSNORM_B, SHADER_LLAMA_RMSNORM_B_PTX, SHADER_LLAMA_RMSNORM_B_HIP, 5, 1);
                vk_pipe_bind(p_pf_nffn[l], [b_x_b, b_norm_ffn, b_eps, c_nf, b_pf_bcfg], [b_xn_b]);
                if gu_native {
                    p_pf_gu[l] = vk_pipe_create(SHADER_LLAMA_GEMM_Q4K_COOP, 5, 1);
                    vk_pipe_bind(p_pf_gu[l], [b_xn_b, b_gu_nat, b_x_b, c_pf_gu_nat, b_pf_bcfg], [b_gu_b]);
                } else {
                    p_pf_gu[l] = vk_pipe_create(SHADER_LLAMA_GEMM_Q4_COOP, 6, 1);
                    vk_pipe_bind(p_pf_gu[l], [b_xn_b, b_gu_q4, b_gu_sc, b_x_b, c_gu_nat, b_pf_bcfg], [b_gu_b]);
                }
                if dt == 12 {
                    p_pf_dn[l] = vk_pipe_create(SHADER_LLAMA_GEMM_Q4K_COOP, 5, 1);
                    vk_pipe_bind(p_pf_dn[l], [b_h_b, b_dn_nat, b_x_b, c_pf_dn_nat, b_pf_bcfg], [b_x_b]);
                } else if dt == 14 {
                    p_pf_dn[l] = vk_pipe_create(SHADER_LLAMA_GEMM_Q6K_COOP, 5, 1);
                    vk_pipe_bind(p_pf_dn[l], [b_h_b, b_dn_nat, b_x_b, c_pf_dn_nat, b_pf_bcfg], [b_x_b]);
                } else {
                    p_pf_dn[l] = vk_pipe_create(SHADER_LLAMA_GEMM_Q4_COOP, 6, 1);
                    vk_pipe_bind(p_pf_dn[l], [b_h_b, b_dn_q4, b_dn_sc, b_x_b, c_dn_nat, b_pf_bcfg], [b_x_b]);
                }
                if p_pf_natt[l] < 0 || p_pf_kvw[l] < 0 || p_pf_attn[l] < 0 || p_pf_o[l] < 0
                   || p_pf_nffn[l] < 0 || p_pf_gu[l] < 0 || p_pf_dn[l] < 0
                   || (qkv_native_split && p_pf_v_ex[l] < 0) {
                    has_coop_pf = false;
                }
            }
        }
    }

    let c_nfin = upload_u32_2(C as u32, 0);
    let p_nfin = lg_pipe(SHADER_LLAMA_RMSNORM_Q8, SHADER_LLAMA_RMSNORM_Q8_PTX, SHADER_LLAMA_RMSNORM_Q8_HIP, 4, 2);
    vk_pipe_bind(p_nfin, [b_x, b_norm_fin, b_eps, c_nfin], [b_x_q8, b_x_db]);

    var p_lm: i64 = -1;
    var wgs_lm: i64 = (w.V + 7) / 8;
    if out_kt == 12 {
        let c_lm = upload_u32_5(C as u32, w.V as u32, 0, 0, 0);
        p_lm = lg_pipe(SHADER_LLAMA_GEMV_Q4K_DP4A, SHADER_LLAMA_GEMV_Q4K_DP4A_PTX, SHADER_LLAMA_GEMV_Q4K_DP4A_HIP, 5, 1);
        vk_pipe_bind(p_lm, [b_x_q8, b_x_db, b_lm_k, b_x, c_lm], [b_logits]);
        wgs_lm = (w.V + 7) / 8;
    } else if out_kt == 14 {
        let c_lm = upload_u32_5(C as u32, w.V as u32, 0, 0, 0);
        p_lm = lg_pipe(SHADER_LLAMA_GEMV_Q6K_DP4A, SHADER_LLAMA_GEMV_Q6K_DP4A_PTX, SHADER_LLAMA_GEMV_Q6K_DP4A_HIP, 5, 1);
        vk_pipe_bind(p_lm, [b_x_q8, b_x_db, b_lm_k, b_x, c_lm], [b_logits]);
        wgs_lm = (w.V + 7) / 8;
    } else {
        let c_lm = upload_u32_5(C as u32, w.V as u32, 0, 0, 0);
        p_lm = lg_pipe(SHADER_LLAMA_GEMV_Q4_DP4A, SHADER_LLAMA_GEMV_Q4_DP4A_PTX, SHADER_LLAMA_GEMV_Q4_DP4A_HIP, 6, 1);
        vk_pipe_bind(p_lm, [b_x_q8, b_x_db, b_lm_q4, b_lm_sc, b_x, c_lm], [b_logits]);
    }
    if n_native_q4k > 0 || n_native_q6k > 0 {
        var kmsg: u8[>..] = [];
        format(kmsg, "llama.goose: native GPU K-quants active (", n_native_q4k, " Q4_K + ", n_native_q6k, " Q6_K tensors, zero Q4_0 repack)");
        print(kmsg);
    }

    let c_arg = upload_u32_1(w.V as u32);
    let p_arg1 = lg_pipe(SHADER_LLAMA_ARGMAX_P1, SHADER_LLAMA_ARGMAX_P1_PTX, SHADER_LLAMA_ARGMAX_P1_HIP, 2, 2);
    vk_pipe_bind(p_arg1, [b_logits, c_arg], [b_pval, b_pidx]);
    let p_arg2 = lg_pipe(SHADER_LLAMA_ARGMAX_P2, SHADER_LLAMA_ARGMAX_P2_PTX, SHADER_LLAMA_ARGMAX_P2_HIP, 2, 3);
    vk_pipe_bind(p_arg2, [b_pval, b_pidx], [b_tok_cfg, b_pos_buf, b_gen_ids]);

    let swi_wgs = (dn_grps + 3) / 4;
    var tok_in: u32[2] = [0, C as u32];
    var pos_in: u32[4] = [0, 1, 0, 0];
    var pf_toks: u32[64] = [0; 64];
    var pf_bcfg: u32[2] = [0, 0];
    var gen_ids: u32[>..] = []; gen_ids.resize(n_gen, 0);

    // Pre-record reusable command buffer slots:
    //   Slot 0: 1-tok decode (standard FlashAttention, cur_len < 512)
    //   Slot 1: 1-tok decode (Split-K Flash-Decoding S=16, cur_len >= 512)
    //   Slot 2: 1-tok fallback prefill (no LM head)
    //   Slot 3: Final LM head after batched prefill (copy last row -> nfin -> lm -> argmax)
    //   Slot 4: 8-tok CLI decode chunk (standard FlashAttention)
    //   Slot 5: 8-tok CLI decode chunk (Split-K Flash-Decoding S=16)
    //   Slot 6: Full B=64 CoopMat batched prefill chunk
    //   Slot 7: Dynamic tail B<64 CoopMat batched prefill chunk
    let chunk_toks: i64 = 8;
    let n_chunks = (n_gen + chunk_toks - 1) / chunk_toks;
    let timed_toks = n_chunks * chunk_toks;

    vk_cmd_select(0);
    vk_cmd_begin_reusable();
    vk_cmd_dispatch(p_embed, (C + 127) / 128, 1, 1); vk_cmd_barrier();
    for l in 0..w.n_layers {
        vk_cmd_dispatch(p_natt[l], 1, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_qkv[l], wgs_qkv[l], 1, 1);
        if p_v_ex[l] >= 0 { vk_cmd_dispatch(p_v_ex[l], wgs_v_ex[l], 1, 1); }
        vk_cmd_barrier();
        vk_cmd_dispatch(p_attn[l], H, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_o[l], wgs_o[l], 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_nffn[l], 1, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_gu[l], wgs_gu[l], 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_swiglu, swi_wgs, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_dn[l], wgs_dn[l], 1, 1); vk_cmd_barrier();
    }
    vk_cmd_dispatch(p_nfin, 1, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_lm, wgs_lm, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_arg1, 64, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_arg2, 1, 1, 1);
    vk_cmd_end();

    vk_cmd_select(1);
    vk_cmd_begin_reusable();
    vk_cmd_dispatch(p_embed, (C + 127) / 128, 1, 1); vk_cmd_barrier();
    for l in 0..w.n_layers {
        vk_cmd_dispatch(p_natt[l], 1, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_qkv[l], wgs_qkv[l], 1, 1);
        if p_v_ex[l] >= 0 { vk_cmd_dispatch(p_v_ex[l], wgs_v_ex[l], 1, 1); }
        vk_cmd_barrier();
        vk_cmd_dispatch(p_attn_sk[l], H, 16, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_attn_red[l], H, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_o[l], wgs_o[l], 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_nffn[l], 1, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_gu[l], wgs_gu[l], 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_swiglu, swi_wgs, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_dn[l], wgs_dn[l], 1, 1); vk_cmd_barrier();
    }
    vk_cmd_dispatch(p_nfin, 1, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_lm, wgs_lm, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_arg1, 64, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_arg2, 1, 1, 1);
    vk_cmd_end();

    vk_cmd_select(2);
    vk_cmd_begin_reusable();
    vk_cmd_dispatch(p_embed, (C + 127) / 128, 1, 1); vk_cmd_barrier();
    for l in 0..w.n_layers {
        vk_cmd_dispatch(p_natt[l], 1, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_qkv[l], wgs_qkv[l], 1, 1);
        if p_v_ex[l] >= 0 { vk_cmd_dispatch(p_v_ex[l], wgs_v_ex[l], 1, 1); }
        vk_cmd_barrier();
        vk_cmd_dispatch(p_attn[l], H, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_o[l], wgs_o[l], 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_nffn[l], 1, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_gu[l], wgs_gu[l], 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_swiglu, swi_wgs, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_dn[l], wgs_dn[l], 1, 1); vk_cmd_barrier();
    }
    vk_cmd_end();

    vk_cmd_select(3);
    vk_cmd_begin_reusable();
    vk_cmd_dispatch(p_pf_copy, (C + 255) / 256, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_nfin, 1, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_lm, wgs_lm, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_arg1, 64, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p_arg2, 1, 1, 1);
    vk_cmd_end();

    vk_cmd_select(4);
    vk_cmd_begin_reusable();
    for _ in 0..chunk_toks {
        vk_cmd_dispatch(p_embed, (C + 127) / 128, 1, 1); vk_cmd_barrier();
        for l in 0..w.n_layers {
            vk_cmd_dispatch(p_natt[l], 1, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_qkv[l], wgs_qkv[l], 1, 1);
            if p_v_ex[l] >= 0 { vk_cmd_dispatch(p_v_ex[l], wgs_v_ex[l], 1, 1); }
            vk_cmd_barrier();
            vk_cmd_dispatch(p_attn[l], H, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_o[l], wgs_o[l], 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_nffn[l], 1, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_gu[l], wgs_gu[l], 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_swiglu, swi_wgs, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_dn[l], wgs_dn[l], 1, 1); vk_cmd_barrier();
        }
        vk_cmd_dispatch(p_nfin, 1, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_lm, wgs_lm, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_arg1, 64, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_arg2, 1, 1, 1); vk_cmd_barrier();
    }
    vk_cmd_end();

    vk_cmd_select(5);
    vk_cmd_begin_reusable();
    for _ in 0..chunk_toks {
        vk_cmd_dispatch(p_embed, (C + 127) / 128, 1, 1); vk_cmd_barrier();
        for l in 0..w.n_layers {
            vk_cmd_dispatch(p_natt[l], 1, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_qkv[l], wgs_qkv[l], 1, 1);
            if p_v_ex[l] >= 0 { vk_cmd_dispatch(p_v_ex[l], wgs_v_ex[l], 1, 1); }
            vk_cmd_barrier();
            vk_cmd_dispatch(p_attn_sk[l], H, 16, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_attn_red[l], H, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_o[l], wgs_o[l], 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_nffn[l], 1, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_gu[l], wgs_gu[l], 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_swiglu, swi_wgs, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_dn[l], wgs_dn[l], 1, 1); vk_cmd_barrier();
        }
        vk_cmd_dispatch(p_nfin, 1, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_lm, wgs_lm, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_arg1, 64, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p_arg2, 1, 1, 1); vk_cmd_barrier();
    }
    vk_cmd_end();

    if has_coop_pf {
        vk_cmd_select(6);
        vk_cmd_begin_reusable();
        vk_cmd_dispatch(p_pf_embed, (C + 127) / 128, pf_max_b, 1); vk_cmd_barrier();
        for l in 0..w.n_layers {
            vk_cmd_dispatch(p_pf_natt[l], pf_max_b, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_pf_qkv[l], (pf_qkv_n[l] + 63) / 64, (pf_max_b + 31) / 32, 1);
            if p_pf_v_ex[l] >= 0 { vk_cmd_dispatch(p_pf_v_ex[l], (kv_dim + 63) / 64, (pf_max_b + 31) / 32, 1); }
            vk_cmd_barrier();
            vk_cmd_dispatch(p_pf_kvw[l], KV_H, pf_max_b, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_pf_attn[l], H, pf_max_b, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_pf_o[l], (C + 63) / 64, (pf_max_b + 31) / 32, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_pf_nffn[l], pf_max_b, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_pf_gu[l], (w.gu_n + 63) / 64, (pf_max_b + 31) / 32, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_pf_swiglu, (H_ff + 255) / 256, pf_max_b, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_pf_dn[l], (C + 63) / 64, (pf_max_b + 31) / 32, 1); vk_cmd_barrier();
        }
        vk_cmd_end();
    }

    // 1. Warmup GPU clocks with 100% device-local 8-token chunk (record_flag=0 avoids advancing/overflowing b_gen_ids)
    tok_in[0] = prompt[0];
    pos_in[0] = 0; pos_in[1] = 1; pos_in[2] = 0; pos_in[3] = 0;
    vk_upload_u32(b_tok_cfg, tok_in);
    vk_upload_u32(b_pos_buf, pos_in);
    vk_cmd_select(4);
    for _ in 0..48 {
        vk_cmd_resubmit_timed();
    }
    gpu_stop_if_failed(true);

    if serve_port > 0 {
        var eng = HonkEngine { srv_fd: -1, port: 0, tasks: [], active_conns: 0, served: 0, mw_logger: false, mw_sec_headers: false };
        var srv_ctx = HonkContext {
            conn_idx: -1, task_slot: -1, fd: -1,
            method: [], path: [], query: [], body: [],
            params: [HonkParamSpan { key_off: 0, key_len: 0, val_off: 0, val_len: 0 }; 8],
            n_params: 0, handler_id: -1
        };
        var srv = OpenAIServerState { model_id: [], is_stream: false, full_out: [], utf8_buf: [], stream_alive: true, has_tools: false, tc_state: 0, tc_buf: [], tc_count: 0, tc_json: [] };
        let mid = if w.V >= 128000 { "llama-3.2-1b" } else { "smollm2-135m" };
        let srv_lbl = if n_native_q4k + n_native_q6k > 0 { "Q4_K/Q6_K GPU FP16-KV" } else { "Q4_0 GPU FP16-KV" };
        if !srv_start(eng, srv, serve_port, mid, srv_lbl) { vk_shutdown(); goose_exit_failure(); }

        var srv_msgs = ChatMessages { roles: [], offs: [], lens: [], text: [] };
        var full_prompt: u8[>..] = [];
        var srv_prompt: u32[>..] = [];
        var req_max: i64 = 2048;
        var piece_buf: u8[>..] = [];

        while srv_next_chat(eng, srv_ctx, srv, srv_msgs, req_max) {
            full_prompt.resize(0, 0);
            if w.V >= 128000 {
                format(full_prompt, "<|begin_of_text|>");
                for mi in 0..srv_msgs.roles.len {
                    let r = srv_msgs.roles[mi];
                    let mo = srv_msgs.offs[mi];
                    let ml = srv_msgs.lens[mi];
                    if r == CHAT_ROLE_SYSTEM {
                        format(full_prompt, "<|start_header_id|>system<|end_header_id|>\n\n");
                    } else if r == CHAT_ROLE_ASSISTANT {
                        format(full_prompt, "<|start_header_id|>assistant<|end_header_id|>\n\n");
                    } else if r == CHAT_ROLE_TOOL {
                        format(full_prompt, "<|start_header_id|>user<|end_header_id|>\n\n[tool]\n");
                    } else {
                        format(full_prompt, "<|start_header_id|>user<|end_header_id|>\n\n");
                    }
                    for ci in 0..ml { full_prompt.push(srv_msgs.text[mo + ci]); }
                    format(full_prompt, "<|eot_id|>");
                }
                format(full_prompt, "<|start_header_id|>assistant<|end_header_id|>\n\n");
            } else {
                for mi in 0..srv_msgs.roles.len {
                    let r = srv_msgs.roles[mi];
                    let mo = srv_msgs.offs[mi];
                    let ml = srv_msgs.lens[mi];
                    if r == CHAT_ROLE_SYSTEM {
                        format(full_prompt, "<|im_start|>system\n");
                    } else if r == CHAT_ROLE_ASSISTANT {
                        format(full_prompt, "<|im_start|>assistant\n");
                    } else if r == CHAT_ROLE_TOOL {
                        format(full_prompt, "<|im_start|>user\n[tool]\n");
                    } else {
                        format(full_prompt, "<|im_start|>user\n");
                    }
                    for ci in 0..ml { full_prompt.push(srv_msgs.text[mo + ci]); }
                    format(full_prompt, "<|im_end|>\n");
                }
                format(full_prompt, "<|im_start|>assistant\n");
            }
            srv_prompt.resize(0, 0);
            gguf_encode_prompt(raw, gm, full_prompt, srv_prompt);
            if srv_prompt.len == 0 { srv_prompt.push(gm.bos_id as u32); }
            srv_trim_prompt(srv_prompt, max_seq - 64);
            if req_max < 1 { req_max = 64; }
            if srv_prompt.len + req_max + 2 >= max_seq { req_max = max_seq - srv_prompt.len - 2; }
            if req_max < 1 { req_max = 1; }

            let t_pf0 = clock_ns();
            var s_pos: u32 = 0;
            if has_coop_pf && srv_prompt.len >= 4 {
                var p_off: i64 = 0;
                while p_off < srv_prompt.len {
                    var cb = srv_prompt.len - p_off;
                    if cb > pf_max_b { cb = pf_max_b; }
                    for bi in 0..cb { pf_toks[bi] = srv_prompt[p_off + bi]; }
                    pf_bcfg[0] = cb as u32;
                    pf_bcfg[1] = p_off as u32;
                    vk_upload_u32(b_pf_toks, pf_toks);
                    vk_upload_u32(b_pf_bcfg, pf_bcfg);
                    if cb == pf_max_b {
                        vk_cmd_select(6);
                        vk_cmd_resubmit_timed();
                    } else {
                        vk_cmd_select(7);
                        vk_cmd_begin_reusable();
                        vk_cmd_dispatch(p_pf_embed, (C + 127) / 128, cb, 1); vk_cmd_barrier();
                        for l in 0..w.n_layers {
                            vk_cmd_dispatch(p_pf_natt[l], cb, 1, 1); vk_cmd_barrier();
                            vk_cmd_dispatch(p_pf_qkv[l], (pf_qkv_n[l] + 63) / 64, (cb + 31) / 32, 1);
                            if p_pf_v_ex[l] >= 0 { vk_cmd_dispatch(p_pf_v_ex[l], (kv_dim + 63) / 64, (cb + 31) / 32, 1); }
                            vk_cmd_barrier();
                            vk_cmd_dispatch(p_pf_kvw[l], KV_H, cb, 1); vk_cmd_barrier();
                            vk_cmd_dispatch(p_pf_attn[l], H, cb, 1); vk_cmd_barrier();
                            vk_cmd_dispatch(p_pf_o[l], (C + 63) / 64, (cb + 31) / 32, 1); vk_cmd_barrier();
                            vk_cmd_dispatch(p_pf_nffn[l], cb, 1, 1); vk_cmd_barrier();
                            vk_cmd_dispatch(p_pf_gu[l], (w.gu_n + 63) / 64, (cb + 31) / 32, 1); vk_cmd_barrier();
                            vk_cmd_dispatch(p_pf_swiglu, (H_ff + 255) / 256, cb, 1); vk_cmd_barrier();
                            vk_cmd_dispatch(p_pf_dn[l], (C + 63) / 64, (cb + 31) / 32, 1); vk_cmd_barrier();
                        }
                        vk_cmd_end();
                        vk_cmd_resubmit_timed();
                    }
                    p_off = p_off + cb;
                }
                pos_in[0] = (srv_prompt.len - 1) as u32; pos_in[1] = srv_prompt.len as u32; pos_in[2] = 0; pos_in[3] = 0;
                vk_upload_u32(b_pos_buf, pos_in);
                vk_cmd_select(3);
                vk_cmd_resubmit_timed();
                s_pos = srv_prompt.len as u32;
            } else {
                for i in 0..srv_prompt.len {
                    tok_in[0] = srv_prompt[i];
                    pos_in[0] = s_pos; pos_in[1] = s_pos + 1; pos_in[2] = 0; pos_in[3] = 0;
                    vk_upload_u32(b_tok_cfg, tok_in);
                    vk_upload_u32(b_pos_buf, pos_in);
                    if i + 1 < srv_prompt.len {
                        vk_cmd_select(2);
                    } else if s_pos + 1 >= 512 {
                        vk_cmd_select(1);
                    } else {
                        vk_cmd_select(0);
                    }
                    vk_cmd_resubmit_timed();
                    s_pos = s_pos + 1;
                }
            }
            vk_download_u32(b_gen_ids, gen_ids);
            gpu_stop_if_failed(false);
            let pf_ms = ((clock_ns() - t_pf0) as f64) / 1.0e6;

            var cur_tok: u32 = gen_ids[0];
            var hit_eos: bool = (cur_tok as i64) == gm.eos_id || cur_tok == 0;
            var s_gen: i64 = 0;
            let t_d0 = clock_ns();
            if !hit_eos {
                s_gen = 1;
                piece_buf.resize(0, 0);
                gguf_append_token(raw, gm, cur_tok as i64, piece_buf);
                let _ = srv_emit_piece(srv_ctx, srv, "content", piece_buf);
            }
            while !hit_eos && srv.stream_alive && s_gen < req_max && (s_pos as i64) + 1 < max_seq {
                tok_in[0] = cur_tok;
                pos_in[0] = s_pos; pos_in[1] = s_pos + 1; pos_in[2] = 0; pos_in[3] = 0;
                vk_upload_u32(b_tok_cfg, tok_in);
                vk_upload_u32(b_pos_buf, pos_in);
                if s_pos + 1 >= 512 { vk_cmd_select(1); } else { vk_cmd_select(0); }
                vk_cmd_resubmit_timed();
                vk_download_u32(b_gen_ids, gen_ids);
                gpu_stop_if_failed(false);
                cur_tok = gen_ids[0];
                s_pos = s_pos + 1;
                if (cur_tok as i64) == gm.eos_id || cur_tok == 0 { hit_eos = true; break; }
                s_gen = s_gen + 1;
                piece_buf.resize(0, 0);
                gguf_append_token(raw, gm, cur_tok as i64, piece_buf);
                if !srv_emit_piece(srv_ctx, srv, "content", piece_buf) { break; }
            }
            let dec_ms = ((clock_ns() - t_d0) as f64) / 1.0e6;
            let dec_toks = if s_gen > 1 { s_gen - 1 } else { 0 };
            srv_finish_chat(eng, srv_ctx, srv, hit_eos, srv_prompt.len, s_gen, dec_toks, pf_ms, dec_ms);
            let d_tps = if dec_ms > 0.001 { (dec_toks as f64) * 1000.0 / dec_ms } else { 0.0 };
            var log_line: u8[>..] = [];
            format(log_line, "[honk] POST /v1/chat/completions 200 | ", mid, " prompt=", srv_prompt.len, " tok (");
            srv_append_f2(log_line, pf_ms);
            format(log_line, " ms) | gen=", s_gen, " tok (");
            srv_append_f2(log_line, dec_ms);
            format(log_line, " ms, ");
            srv_append_f2(log_line, d_tps);
            format(log_line, " tok/s)");
            print(log_line);
        }
        vk_shutdown();
        return;
    }

    // 2. Prefill prompt using VK_KHR_cooperative_matrix batched prefill (B <= 64), running LM head ONCE at the end!
    let t_pf0 = clock_ns();
    var pos: u32 = 0;
    if has_coop_pf && prompt.len >= 4 {
        var p_off: i64 = 0;
        while p_off < prompt.len {
            var cb = prompt.len - p_off;
            if cb > pf_max_b { cb = pf_max_b; }
            for bi in 0..cb { pf_toks[bi] = prompt[p_off + bi]; }
            pf_bcfg[0] = cb as u32;
            pf_bcfg[1] = p_off as u32;
            vk_upload_u32(b_pf_toks, pf_toks);
            vk_upload_u32(b_pf_bcfg, pf_bcfg);
            if cb == pf_max_b {
                vk_cmd_select(6);
                vk_cmd_resubmit_timed();
            } else {
                vk_cmd_select(7);
                vk_cmd_begin_reusable();
                vk_cmd_dispatch(p_pf_embed, (C + 127) / 128, cb, 1); vk_cmd_barrier();
                for l in 0..w.n_layers {
                    vk_cmd_dispatch(p_pf_natt[l], cb, 1, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p_pf_qkv[l], (pf_qkv_n[l] + 63) / 64, (cb + 31) / 32, 1);
                    if p_pf_v_ex[l] >= 0 { vk_cmd_dispatch(p_pf_v_ex[l], (kv_dim + 63) / 64, (cb + 31) / 32, 1); }
                    vk_cmd_barrier();
                    vk_cmd_dispatch(p_pf_kvw[l], KV_H, cb, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p_pf_attn[l], H, cb, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p_pf_o[l], (C + 63) / 64, (cb + 31) / 32, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p_pf_nffn[l], cb, 1, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p_pf_gu[l], (w.gu_n + 63) / 64, (cb + 31) / 32, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p_pf_swiglu, (H_ff + 255) / 256, cb, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p_pf_dn[l], (C + 63) / 64, (cb + 31) / 32, 1); vk_cmd_barrier();
                }
                vk_cmd_end();
                vk_cmd_resubmit_timed();
            }
            p_off = p_off + cb;
        }
        pos_in[0] = (prompt.len - 1) as u32; pos_in[1] = prompt.len as u32; pos_in[2] = 0; pos_in[3] = 0;
        vk_upload_u32(b_pos_buf, pos_in);
        vk_cmd_select(3);
        vk_cmd_resubmit_timed();
        pos = prompt.len as u32;
    } else {
        for i in 0..prompt.len {
            tok_in[0] = prompt[i];
            pos_in[0] = pos; pos_in[1] = pos + 1; pos_in[2] = 0; pos_in[3] = 0;
            vk_upload_u32(b_tok_cfg, tok_in);
            vk_upload_u32(b_pos_buf, pos_in);
            if i + 1 < prompt.len {
                vk_cmd_select(2);
            } else if pos + 1 >= 512 {
                vk_cmd_select(1);
            } else {
                vk_cmd_select(0);
            }
            vk_cmd_resubmit_timed();
            pos = pos + 1;
        }
    }
    vk_download_u32(b_gen_ids, gen_ids);
    gpu_stop_if_failed(false);
    let pf_wall_ms = (clock_ns() - t_pf0) / 1000000.0;
    let first_tok: u32 = gen_ids[0];

    // 3. Upload decode start state and execute 100% device-local 8-token chunks (Split-K when cur_len >= 512!)
    tok_in[0] = first_tok;
    pos_in[0] = pos;
    pos_in[1] = pos + 1;
    pos_in[2] = 1;
    pos_in[3] = 1;
    vk_upload_u32(b_tok_cfg, tok_in);
    vk_upload_u32(b_pos_buf, pos_in);

    let t_gen0 = clock_ns();
    var gpu_ns: f64 = 0.0;
    for ch in 0..n_chunks {
        let cur_p = (pos as i64) + ch * chunk_toks;
        if cur_p >= 512 { vk_cmd_select(5); } else { vk_cmd_select(4); }
        gpu_ns = gpu_ns + vk_cmd_resubmit_timed();
    }
    vk_download_u32(b_gen_ids, gen_ids);
    gpu_stop_if_failed(false);
    let wall_ms = (clock_ns() - t_gen0) / 1000000.0;
    let gpu_ms = gpu_ns / 1000000.0;
    let tok_s = timed_toks * 1000.0 / wall_ms;

    var out_text: u8[>..] = [];
    for s in 0..n_gen {
        let id = gen_ids[s] as i64;
        if id == gm.eos_id || id == 0 { break; }
        gguf_append_token(raw, gm, id, out_text);
    }

    let qlabel = if n_native_q4k + n_native_q6k > 0 { "Q4_K/Q6_K" } else { "Q4_0" };
    print("");
    var ghdr: u8[>..] = [];
    format(ghdr, "llama.goose (GPU Vulkan 1.4 / Metal, AnTT-verified ", qlabel, ", FP16-KV):");
    print(ghdr);
    print(out_text);
    print("");
    var pfmsg: u8[>..] = [];
    format(pfmsg, "GPU Prefill (", prompt.len, " tok, ", if has_coop_pf && prompt.len >= 4 { "CoopMat B<=64" } else { "DP4A" }, "): wall=");
    format_flt(pfmsg, pf_wall_ms, 2);
    format(pfmsg, " ms (");
    format_flt(pfmsg, (prompt.len as f64) * 1000.0 / (if pf_wall_ms > 0.001 { pf_wall_ms } else { 0.001 }), 1);
    format(pfmsg, " tok/s)");
    print(pfmsg);
    var dmsg: u8[>..] = [];
    format(dmsg, "GPU Decode (", timed_toks, " tok, B=1, ", w.n_layers, "L ", qlabel, "): wall=");
    format_flt(dmsg, wall_ms, 2);
    format(dmsg, " ms (");
    format_flt(dmsg, wall_ms / timed_toks, 3);
    format(dmsg, " ms/tok, ");
    format_flt(dmsg, tok_s, 1);
    format(dmsg, " tok/s) | gpu=");
    format_flt(dmsg, gpu_ms, 2);
    format(dmsg, " ms");
    print(dmsg);

    if do_profile {
        let reps: i64 = 16;
        // Time each stage individually over all layers x reps
        vk_cmd_begin_reusable();
        for _ in 0..reps { for l in 0..w.n_layers { vk_cmd_dispatch(p_natt[l], 1, 1, 1); vk_cmd_barrier(); vk_cmd_dispatch(p_nffn[l], 1, 1, 1); vk_cmd_barrier(); } }
        vk_cmd_end();
        let us_norm = vk_cmd_resubmit_timed() / (reps * 1000.0);

        vk_cmd_begin_reusable();
        for _ in 0..reps { for l in 0..w.n_layers { vk_cmd_dispatch(p_qkv[l], wgs_qkv[l], 1, 1); if p_v_ex[l] >= 0 { vk_cmd_dispatch(p_v_ex[l], wgs_v_ex[l], 1, 1); } vk_cmd_barrier(); } }
        vk_cmd_end();
        let us_qkv = vk_cmd_resubmit_timed() / (reps * 1000.0);

        vk_cmd_begin_reusable();
        for _ in 0..reps { for l in 0..w.n_layers { vk_cmd_dispatch(p_attn[l], H, 1, 1); vk_cmd_barrier(); } }
        vk_cmd_end();
        let us_att = vk_cmd_resubmit_timed() / (reps * 1000.0);

        vk_cmd_begin_reusable();
        for _ in 0..reps { for l in 0..w.n_layers { vk_cmd_dispatch(p_o[l], wgs_o[l], 1, 1); vk_cmd_barrier(); } }
        vk_cmd_end();
        let us_o = vk_cmd_resubmit_timed() / (reps * 1000.0);

        vk_cmd_begin_reusable();
        for _ in 0..reps { for l in 0..w.n_layers { vk_cmd_dispatch(p_gu[l], wgs_gu[l], 1, 1); vk_cmd_barrier(); } }
        vk_cmd_end();
        let us_gu = vk_cmd_resubmit_timed() / (reps * 1000.0);

        vk_cmd_begin_reusable();
        for _ in 0..reps { for l in 0..w.n_layers { vk_cmd_dispatch(p_swiglu, swi_wgs, 1, 1); vk_cmd_barrier(); } }
        vk_cmd_end();
        let us_swi = vk_cmd_resubmit_timed() / (reps * 1000.0);

        vk_cmd_begin_reusable();
        for _ in 0..reps { for l in 0..w.n_layers { vk_cmd_dispatch(p_dn[l], wgs_dn[l], 1, 1); vk_cmd_barrier(); } }
        vk_cmd_end();
        let us_dn = vk_cmd_resubmit_timed() / (reps * 1000.0);

        vk_cmd_begin_reusable();
        for _ in 0..reps { vk_cmd_dispatch(p_lm, wgs_lm, 1, 1); vk_cmd_barrier(); }
        vk_cmd_end();
        let us_lm = vk_cmd_resubmit_timed() / (reps * 1000.0);

        pos_in[3] = 0;
        vk_upload_u32(b_pos_buf, pos_in);
        vk_cmd_begin_reusable();
        for _ in 0..reps { vk_cmd_dispatch(p_arg1, 64, 1, 1); vk_cmd_barrier(); vk_cmd_dispatch(p_arg2, 1, 1, 1); vk_cmd_barrier(); }
        vk_cmd_end();
        let us_arg = vk_cmd_resubmit_timed() / (reps * 1000.0);

        var pmsg: u8[>..] = [];
        format(pmsg, "GPU Profile (us/tok): norm="); format_flt(pmsg, us_norm, 1);
        format(pmsg, " qkv="); format_flt(pmsg, us_qkv, 1);
        format(pmsg, " att="); format_flt(pmsg, us_att, 1);
        format(pmsg, " o="); format_flt(pmsg, us_o, 1);
        format(pmsg, " gu="); format_flt(pmsg, us_gu, 1);
        format(pmsg, " swi="); format_flt(pmsg, us_swi, 1);
        format(pmsg, " dn="); format_flt(pmsg, us_dn, 1);
        format(pmsg, " lm="); format_flt(pmsg, us_lm, 1);
        format(pmsg, " arg="); format_flt(pmsg, us_arg, 1);
        print(pmsg);
    }

    vk_shutdown();
}

fn str_eq(a: const u8[:], b: const u8[:]) -> bool {
    if a.len != b.len { return false; }
    for i in 0..a.len { if a[i] != b[i] { return false; } }
    return true;
}

fn parse_i64(s: const u8[:]) -> i64 {
    var v: i64 = 0;
    for i in 0..s.len {
        let ch = s[i];
        if ch >= 48 && ch <= 57 {
            if v < 1000000 { v = v * 10 + (ch - 48); }
        }
    }
    return v;
}

fn parse_f32_simple(s: const u8[:]) -> f32 {
    var i: i64 = 0;
    var ipart: f64 = 0.0;
    while i < s.len && s[i] >= 48 && s[i] <= 57 {
        ipart = ipart * 10.0 + ((s[i] - 48) as f64);
        i = i + 1;
    }
    var fpart: f64 = 0.0;
    var fdiv: f64 = 1.0;
    if i < s.len && s[i] == 46 {
        i = i + 1;
        while i < s.len && s[i] >= 48 && s[i] <= 57 {
            fpart = fpart * 10.0 + ((s[i] - 48) as f64);
            fdiv = fdiv * 10.0;
            i = i + 1;
        }
    }
    return (ipart + fpart / fdiv) as f32;
}

fn main() {
    var model_path: u8[>..] = [];
    let def_path = "models/smollm2-135m-q4_0.gguf";
    for i in 0..def_path.len { model_path.push(def_path[i]); }
    var user_prompt: u8[>..] = [];
    var has_prompt: bool = false;
    var dflash_path: u8[>..] = [];
    var has_dflash: bool = false;
    var use_mtp: bool = false;
    var mtp_th: f32 = 0.35;
    var prof_path: u8[>..] = [];
    var route_prior: f32 = 0.0;
    var route_tail_skip: f32 = 0.0;
    var cpu_moe_max_t: i64 = 0;
    var has_prof: bool = false;
    // Diagnostic: feed the prompt tokens from --score-from on through the 8-token decode windows and write
    // their logits to --score-out (Inkling 2 with its drafter)
    var score_from: i64 = -1;
    var score_out: u8[>..] = [];
    var use_cpu: bool = false;
    var do_profile: bool = false;
    var n_gen: i64 = 128;
    var max_seq_arg: i64 = 0;
    var batch_size: i64 = 1;
    var serve_port: i64 = 0;
    var ui_mode: bool = false;
    var router_mode: bool = false;
    var router_cfg_path: u8[>..] = [];
    var bench_mode: bool = false;
    var bench_community: bool = false;
    format(router_cfg_path, "config.json");
    var ui_state_path: u8[>..] = [];
    format(ui_state_path, "state.json");
    var ui_root_override: u8[>..] = [];

    let argc = arg_count();
    var abuf: u8[>..] = [];
    var ai: i64 = 1;
    while ai < argc {
        abuf.resize(0, 0);
        arg(ai, abuf);
        if str_eq(abuf, "--cpu") { use_cpu = true; }
        else if str_eq(abuf, "--ui") { ui_mode = true; if serve_port == 0 { serve_port = 8093; } }
        else if str_eq(abuf, "--router") { router_mode = true; }
        else if str_eq(abuf, "bench") || str_eq(abuf, "--bench") { bench_mode = true; }
        else if str_eq(abuf, "--community") { bench_community = true; }
        else if str_eq(abuf, "--config") && ai + 1 < argc {
            ai = ai + 1;
            router_cfg_path.resize(0, 0);
            arg(ai, router_cfg_path);
        }
        else if str_eq(abuf, "--state") && ai + 1 < argc {
            ai = ai + 1;
            ui_state_path.resize(0, 0);
            arg(ai, ui_state_path);
        }
        else if str_eq(abuf, "--root") && ai + 1 < argc {
            ai = ai + 1;
            ui_root_override.resize(0, 0);
            arg(ai, ui_root_override);
        }
        else if str_eq(abuf, "--mtp") { use_mtp = true; }
        else if str_eq(abuf, "--mtp-th") && ai + 1 < argc {
            ai = ai + 1;
            abuf.resize(0, 0);
            arg(ai, abuf);
            mtp_th = parse_f32_simple(abuf);
        }
        else if str_eq(abuf, "--profile") { do_profile = true; }
        else if str_eq(abuf, "--serve") { if serve_port == 0 { serve_port = 8091; } }
        else if str_eq(abuf, "--port") && ai + 1 < argc {
            ai = ai + 1;
            abuf.resize(0, 0);
            arg(ai, abuf);
            let parsed = parse_i64(abuf);
            if parsed > 0 && parsed < 65536 { serve_port = parsed; }
        } else if str_eq(abuf, "--model") && ai + 1 < argc {
            ai = ai + 1;
            model_path.resize(0, 0);
            arg(ai, model_path);
        } else if str_eq(abuf, "--dflash") && ai + 1 < argc {
            ai = ai + 1;
            dflash_path.resize(0, 0);
            arg(ai, dflash_path);
            has_dflash = true;
        } else if str_eq(abuf, "--expert-profile") && ai + 1 < argc {
            ai = ai + 1;
            prof_path.resize(0, 0);
            arg(ai, prof_path);
            has_prof = true;
        } else if str_eq(abuf, "--score-from") && ai + 1 < argc {
            ai = ai + 1;
            abuf.resize(0, 0);
            arg(ai, abuf);
            score_from = parse_i64(abuf);
        } else if str_eq(abuf, "--score-out") && ai + 1 < argc {
            ai = ai + 1;
            score_out.resize(0, 0);
            arg(ai, score_out);
        } else if str_eq(abuf, "--route-prior") && ai + 1 < argc {
            ai = ai + 1;
            abuf.resize(0, 0);
            arg(ai, abuf);
            route_prior = parse_f32_simple(abuf);
            if route_prior != 0.0 {
                print("llama.goose: warning: --route-prior changes which experts the model uses and lowers accuracy");
            }
        } else if str_eq(abuf, "--route-tail-skip") && ai + 1 < argc {
            ai = ai + 1;
            abuf.resize(0, 0);
            arg(ai, abuf);
            route_tail_skip = parse_f32_simple(abuf);
        } else if str_eq(abuf, "--cpu-moe") && ai + 1 < argc {
            ai = ai + 1;
            abuf.resize(0, 0);
            arg(ai, abuf);
            let parsed = parse_i64(abuf);
            if parsed >= 0 && parsed <= 8 { cpu_moe_max_t = parsed; }
        } else if str_eq(abuf, "--prompt") && ai + 1 < argc {
            ai = ai + 1;
            user_prompt.resize(0, 0);
            arg(ai, user_prompt);
            has_prompt = true;
        } else if str_eq(abuf, "--tokens-file") && ai + 1 < argc {
            ai = ai + 1;
            abuf.resize(0, 0);
            arg(ai, abuf);
            if goose_set_tokens_file(abuf) == 0 {
                print("llama.goose: cannot read token ids from --tokens-file");
                goose_exit_failure();
            }
        } else if str_eq(abuf, "--n-gen") && ai + 1 < argc {
            ai = ai + 1;
            abuf.resize(0, 0);
            arg(ai, abuf);
            let parsed = parse_i64(abuf);
            if parsed > 0 && parsed <= 16384 { n_gen = parsed; }
        } else if str_eq(abuf, "--max-seq") && ai + 1 < argc {
            ai = ai + 1;
            abuf.resize(0, 0);
            arg(ai, abuf);
            let parsed = parse_i64(abuf);
            if parsed >= 512 && parsed <= 131072 { max_seq_arg = parsed; }
        } else if str_eq(abuf, "--batch") && ai + 1 < argc {
            ai = ai + 1;
            abuf.resize(0, 0);
            arg(ai, abuf);
            let parsed = parse_i64(abuf);
            if parsed == 1 || parsed == 4 || parsed == 8 { batch_size = parsed; }
        }
        ai = ai + 1;
    }

    if score_out.len > 0 && goose_score_open(score_out, score_from) == 0 {
        print("llama.goose: --score-out needs a writable file and --score-from of 1 or more");
        goose_exit_failure();
    }

    if router_mode {
        run_router_server(router_cfg_path, serve_port);
        return;
    }
    if bench_mode {
        run_bench_cmd(model_path, use_cpu, has_dflash, dflash_path, use_mtp, route_prior, max_seq_arg, n_gen, bench_community);
        return;
    }
    if ui_mode {
        run_ui_server(serve_port, ui_state_path, ui_root_override);
        return;
    }

    let t0 = clock_ns();
    var gm = GgufModel {
        n_layers: 0, n_embd: 0, n_ff: 0, n_head: 0, n_head_kv: 0,
        vocab_size: 0, head_dim: 0, is_muse_glimmer: false, is_qwen4exp: false,
        bos_id: 1, eos_id: 2, rms_eps: 1.0e-5, rope_theta: 10000.0,
        alignment: 32, data_base: 0, n_tensors: 0,
        tensors: [], tok_off: [], tok_len: [], merge_off: [], merge_len: [],
        hadamard_signs: [],
        ple_mults: [0, 0, 0],
        ple_offsets: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ple_vocabs: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    };

    // Peek header via pread first so streaming models (>10 GB, e.g. Pack of Pups / .basalt)
    // never load the entire file into host RAM. Also allow passing a Hugging Face model directory
    // containing model.safetensors + config.json + tokenizer.json!
    var peek_fd = goose_file_open(model_path);
    var fsize = if peek_fd >= 0 { goose_file_size(peek_fd) } else { 0 };
    var hdr_probe: u8[64] = [0; 64];
    let probe_got = if peek_fd >= 0 && fsize >= 64 { goose_file_pread(peek_fd, 0, hdr_probe) } else { 0 };
    if peek_fd < 0 || fsize < 64 || probe_got < 64 {
        if peek_fd >= 0 { goose_file_close(peek_fd); }
        var st_try: u8[>..] = [];
        format(st_try, model_path);
        if st_try.len > 0 && st_try[st_try.len - 1] != 47 { st_try.push(47); }
        format(st_try, "model.safetensors");
        let try_fd = goose_file_open(st_try);
        if try_fd >= 0 && goose_file_size(try_fd) >= 64 {
            model_path.resize(0, 0);
            for i in 0..st_try.len { model_path.push(st_try[i]); }
            peek_fd = try_fd;
            fsize = goose_file_size(peek_fd);
        } else {
            if try_fd >= 0 { goose_file_close(try_fd); }
            print("llama.goose: failed to open model file (GGUF, .basalt, or .safetensors)");
            goose_exit_failure();
        }
    }
    let hdr_cap: i64 = if fsize < 33554432 { fsize } else { 33554432 };
    var hdr: u8[>..] = [];
    hdr.resize(hdr_cap, 0);
    let hdr_got = goose_file_pread(peek_fd, 0, hdr);
    if hdr_got < 64 {
        goose_file_close(peek_fd);
        print("llama.goose: failed to read model header");
        goose_exit_failure();
    }
    if basalt_is_magic(hdr) {
        goose_file_close(peek_fd);
        if basalt_is_inkling2(model_path) {
            if run_inkling2_gpu(model_path, user_prompt, has_prompt, n_gen, max_seq_arg, has_dflash, do_profile, serve_port, route_prior, prof_path, has_prof) != 0 { goose_exit_failure(); }
            return;
        }
        if run_basalt_gpu(model_path, user_prompt, has_prompt, n_gen, max_seq_arg, has_dflash, use_mtp, mtp_th, prof_path, has_prof, do_profile, serve_port, route_prior, route_tail_skip, cpu_moe_max_t) != 0 { goose_exit_failure(); }
        return;
    }
    if goose_has_tokens_file() != 0 {
        print("llama.goose: --tokens-file works only with .basalt models");
        goose_exit_failure();
    }
    let is_st = st_is_safetensors(hdr, fsize);
    goose_file_close(peek_fd);
    if !is_st && gguf_parse(hdr, gm) && gm.is_qwen4exp {
        if use_cpu {
            print("llama.goose [Pack of Pups]: qwen4exp PTQ1_S currently supports Vulkan GPU only (omit --cpu)");
            goose_exit_failure();
        }
        run_pups_gpu(model_path, hdr, gm, user_prompt, has_prompt, n_gen, max_seq_arg, do_profile, dflash_path, has_dflash, serve_port);
        return;
    }

    var raw: u8[>..] = [];
    if !read_file(model_path, raw) || raw.len < 64 {
        print("llama.goose: failed to read model file");
        goose_exit_failure();
    }
    let file_mb = raw.len / 1048576;

    var sm = StModel { data_base: 0, tensors: [] };
    var st_cfg: i64[4] = [0, 64, 1, 0]; // [q_bits, q_group, tie_emb, rope_interleaved]
    var tok_buf: u8[>..] = [];
    if is_st {
        if !st_parse(raw, sm) {
            print("llama.goose: invalid safetensors header");
            goose_exit_failure();
        }
        var dir: u8[>..] = [];
        st_parent_dir(model_path, dir);
        var cfg_path: u8[>..] = []; format(cfg_path, dir, "config.json");
        var cfg_raw: u8[>..] = [];
        if !read_file(cfg_path, cfg_raw) || !st_parse_config_json(cfg_raw, gm, st_cfg) {
            print("llama.goose: failed to read/parse sibling config.json for safetensors model");
            goose_exit_failure();
        }
        var tok_path: u8[>..] = []; format(tok_path, dir, "tokenizer.json");
        var tok_raw: u8[>..] = [];
        if !read_file(tok_path, tok_raw) || !st_parse_tokenizer_json(tok_raw, gm, tok_buf) {
            print("llama.goose: failed to read/parse sibling tokenizer.json for safetensors model");
            goose_exit_failure();
        }
    } else {
        if gm.n_tensors == 0 {
            if !gguf_parse(raw, gm) {
                print("llama.goose: invalid GGUF v2/v3 header");
                goose_exit_failure();
            }
        }
        if gm.is_muse_glimmer {
            if use_cpu {
                print("llama.goose [Puli 1.5]: muse-glimmer TQ1_G currently supports Vulkan GPU only (omit --cpu)");
                goose_exit_failure();
            }
            run_puli_gpu(raw, gm, user_prompt, has_prompt, n_gen, max_seq_arg, do_profile, batch_size, dflash_path, has_dflash, serve_port);
            return;
        }
    }

    let C = gm.n_embd;
    let H_ff = gm.n_ff;
    let H = gm.n_head;
    let KV_H = gm.n_head_kv;
    let d_h = C / H;
    let kv_dim = KV_H * d_h;
    let V = gm.vocab_size;
    let qkv_n = C + 2 * kv_dim;
    let gu_n = 2 * H_ff;
    let default_max_seq: i64 = if V >= 128000 { 32768 } else { 8192 };
    let max_seq: i64 = if max_seq_arg >= 512 { max_seq_arg } else { default_max_seq };

    if (C % 64) != 0 || (H_ff % 64) != 0 || (d_h != 64 && d_h != 128) {
        print("llama.goose: unsupported model dimensions (requires C%64==0, H_ff%64==0, d_h in {64, 128})");
        goose_exit_failure();
    }

    var f16_lut: f32[>..] = [];
    build_f16_lut(f16_lut);

    let q_words = C / 8;
    let n_grps = C / 32;
    let dn_words = H_ff / 8;
    let dn_grps = H_ff / 32;

    var w = CpuWeights {
        n_layers: gm.n_layers, C: C, H_ff: H_ff, H: H, KV_H: KV_H, d_h: d_h, V: V,
        qkv_n: qkv_n, gu_n: gu_n, eps: gm.rms_eps,
        embed_q4: [], embed_sc: [], norm_att: [], norm_ffn: [], norm_fin: [],
        qkv_q4: [], qkv_sc: [], o_q4: [], o_sc: [], gu_q4: [], gu_sc: [], dn_q4: [], dn_sc: [],
        has_out_w: false, out_q4: [], out_sc: []
    };
    w.norm_fin.resize(C, 0.0);
    w.norm_att.resize(gm.n_layers * C, 0.0); w.norm_ffn.resize(gm.n_layers * C, 0.0);

    var nbuf: u8[>..] = [];
    if is_st {
        w.embed_q4.resize(V * q_words, 0); w.embed_sc.resize(V * n_grps, 0.0);
        w.qkv_q4.resize(gm.n_layers * qkv_n * q_words, 0); w.qkv_sc.resize(gm.n_layers * qkv_n * n_grps, 0.0);
        w.o_q4.resize(gm.n_layers * C * q_words, 0); w.o_sc.resize(gm.n_layers * C * n_grps, 0.0);
        w.gu_q4.resize(gm.n_layers * gu_n * q_words, 0); w.gu_sc.resize(gm.n_layers * gu_n * n_grps, 0.0);
        w.dn_q4.resize(gm.n_layers * C * dn_words, 0); w.dn_sc.resize(gm.n_layers * C * dn_grps, 0.0);
        var bf16_lut: f32[>..] = [];
        st_build_bf16_lut(bf16_lut);
        let q_bits = st_cfg[0];
        let q_group = st_cfg[1];
        let perm_rope = st_cfg[3] == 0;
        var st_ok = st_load_mat_to_q4(raw, sm, "model.embed_tokens", V, C, q_bits, q_group, false, d_h, bf16_lut, f16_lut, w.embed_q4, 0, w.embed_sc, 0);
        if !st_ok { print("llama.goose: failed to load safetensors model.embed_tokens"); goose_exit_failure(); }
        if st_cfg[2] == 0 && st_find_tensor(raw, sm, "lm_head.weight") >= 0 {
            w.out_q4.resize(V * q_words, 0); w.out_sc.resize(V * n_grps, 0.0);
            if !st_load_mat_to_q4(raw, sm, "lm_head", V, C, q_bits, q_group, false, d_h, bf16_lut, f16_lut, w.out_q4, 0, w.out_sc, 0) {
                print("llama.goose: failed to load safetensors lm_head");
                goose_exit_failure();
            }
            w.has_out_w = true;
        }
        if !st_load_f32_1d(raw, sm, "model.norm.weight", w.norm_fin, 0, C, bf16_lut, f16_lut) {
            print("llama.goose: failed to load safetensors model.norm.weight");
            goose_exit_failure();
        }
        for l in 0..gm.n_layers {
            st_layer_name(nbuf, l, "input_layernorm.weight");
            if !st_load_f32_1d(raw, sm, nbuf, w.norm_att, l * C, C, bf16_lut, f16_lut) { st_ok = false; break; }
            st_layer_name(nbuf, l, "post_attention_layernorm.weight");
            if !st_load_f32_1d(raw, sm, nbuf, w.norm_ffn, l * C, C, bf16_lut, f16_lut) { st_ok = false; break; }

            st_layer_name(nbuf, l, "self_attn.q_proj");
            if !st_load_mat_to_q4(raw, sm, nbuf, C, C, q_bits, q_group, perm_rope, d_h, bf16_lut, f16_lut,
                                  w.qkv_q4, l * qkv_n * q_words, w.qkv_sc, l * qkv_n * n_grps) { st_ok = false; break; }
            st_layer_name(nbuf, l, "self_attn.k_proj");
            if !st_load_mat_to_q4(raw, sm, nbuf, kv_dim, C, q_bits, q_group, perm_rope, d_h, bf16_lut, f16_lut,
                                  w.qkv_q4, (l * qkv_n + C) * q_words, w.qkv_sc, (l * qkv_n + C) * n_grps) { st_ok = false; break; }
            st_layer_name(nbuf, l, "self_attn.v_proj");
            if !st_load_mat_to_q4(raw, sm, nbuf, kv_dim, C, q_bits, q_group, false, d_h, bf16_lut, f16_lut,
                                  w.qkv_q4, (l * qkv_n + C + kv_dim) * q_words, w.qkv_sc, (l * qkv_n + C + kv_dim) * n_grps) { st_ok = false; break; }
            st_layer_name(nbuf, l, "self_attn.o_proj");
            if !st_load_mat_to_q4(raw, sm, nbuf, C, C, q_bits, q_group, false, d_h, bf16_lut, f16_lut,
                                  w.o_q4, l * C * q_words, w.o_sc, l * C * n_grps) { st_ok = false; break; }

            st_layer_name(nbuf, l, "mlp.gate_proj");
            if !st_load_mat_to_q4(raw, sm, nbuf, H_ff, C, q_bits, q_group, false, d_h, bf16_lut, f16_lut,
                                  w.gu_q4, l * gu_n * q_words, w.gu_sc, l * gu_n * n_grps) { st_ok = false; break; }
            st_layer_name(nbuf, l, "mlp.up_proj");
            if !st_load_mat_to_q4(raw, sm, nbuf, H_ff, C, q_bits, q_group, false, d_h, bf16_lut, f16_lut,
                                  w.gu_q4, (l * gu_n + H_ff) * q_words, w.gu_sc, (l * gu_n + H_ff) * n_grps) { st_ok = false; break; }
            st_layer_name(nbuf, l, "mlp.down_proj");
            if !st_load_mat_to_q4(raw, sm, nbuf, C, H_ff, q_bits, q_group, false, d_h, bf16_lut, f16_lut,
                                  w.dn_q4, l * C * dn_words, w.dn_sc, l * C * dn_grps) { st_ok = false; break; }
        }
        if !st_ok {
            var emsg: u8[>..] = [];
            format(emsg, "llama.goose: failed to load safetensors tensor: ", nbuf);
            print(emsg);
            goose_exit_failure();
        }
        // Replace raw contents with compact tok_buf for BPE encode/decode.
        raw.resize(tok_buf.len, 0);
        for i in 0..tok_buf.len { raw[i] = tok_buf[i]; }
    } else {
        // On GPU, native Q4_K / Q6_K tensors stream directly to device super-block kernels (zero repack to Q4_0!).
        let gpu_nat = !use_cpu;
        let tid_emb = gguf_find_tensor(raw, gm, "token_embd.weight");
        let emb_nat = gpu_nat && gguf_native_k_type(gm, tid_emb) != 0;
        if !emb_nat {
            w.embed_q4.resize(V * q_words, 0); w.embed_sc.resize(V * n_grps, 0.0);
            gguf_repack_to_q4(raw, gm, tid_emb, f16_lut, w.embed_q4, 0, w.embed_sc, 0);
        }
        let tid_out = gguf_find_tensor(raw, gm, "output.weight");
        if tid_out >= 0 {
            w.has_out_w = true;
            if !(gpu_nat && gguf_native_k_type(gm, tid_out) != 0) {
                w.out_q4.resize(V * q_words, 0); w.out_sc.resize(V * n_grps, 0.0);
                gguf_repack_to_q4(raw, gm, tid_out, f16_lut, w.out_q4, 0, w.out_sc, 0);
            }
        }
        let tid_nfin = gguf_find_tensor(raw, gm, "output_norm.weight");
        gguf_decode_vec(raw, gm, tid_nfin, f16_lut, w.norm_fin, 0);

        for l in 0..gm.n_layers {
            make_blk_name(l, "attn_norm.weight", nbuf);
            gguf_decode_vec(raw, gm, gguf_find_tensor(raw, gm, nbuf), f16_lut, w.norm_att, l * C);
            make_blk_name(l, "ffn_norm.weight", nbuf);
            gguf_decode_vec(raw, gm, gguf_find_tensor(raw, gm, nbuf), f16_lut, w.norm_ffn, l * C);

            make_blk_name(l, "attn_q.weight", nbuf); let tq = gguf_find_tensor(raw, gm, nbuf);
            make_blk_name(l, "attn_k.weight", nbuf); let tk = gguf_find_tensor(raw, gm, nbuf);
            make_blk_name(l, "attn_v.weight", nbuf); let tv = gguf_find_tensor(raw, gm, nbuf);
            let qkv_nat = gpu_nat && gguf_native_k_type(gm, tq) == 12 && gguf_native_k_type(gm, tk) == 12
                          && (gguf_native_k_type(gm, tv) == 12 || gguf_native_k_type(gm, tv) == 14);
            if !qkv_nat {
                if w.qkv_q4.len == 0 {
                    w.qkv_q4.resize(gm.n_layers * qkv_n * q_words, 0); w.qkv_sc.resize(gm.n_layers * qkv_n * n_grps, 0.0);
                }
                gguf_repack_to_q4(raw, gm, tq, f16_lut, w.qkv_q4, l * qkv_n * q_words, w.qkv_sc, l * qkv_n * n_grps);
                gguf_repack_to_q4(raw, gm, tk, f16_lut, w.qkv_q4, (l * qkv_n + C) * q_words, w.qkv_sc, (l * qkv_n + C) * n_grps);
                gguf_repack_to_q4(raw, gm, tv, f16_lut, w.qkv_q4, (l * qkv_n + C + kv_dim) * q_words, w.qkv_sc, (l * qkv_n + C + kv_dim) * n_grps);
            }

            make_blk_name(l, "attn_output.weight", nbuf); let to = gguf_find_tensor(raw, gm, nbuf);
            if !(gpu_nat && gguf_native_k_type(gm, to) != 0) {
                if w.o_q4.len == 0 {
                    w.o_q4.resize(gm.n_layers * C * q_words, 0); w.o_sc.resize(gm.n_layers * C * n_grps, 0.0);
                }
                gguf_repack_to_q4(raw, gm, to, f16_lut, w.o_q4, l * C * q_words, w.o_sc, l * C * n_grps);
            }

            make_blk_name(l, "ffn_gate.weight", nbuf); let tg = gguf_find_tensor(raw, gm, nbuf);
            make_blk_name(l, "ffn_up.weight", nbuf); let tu = gguf_find_tensor(raw, gm, nbuf);
            if !(gpu_nat && gguf_native_k_type(gm, tg) == 12 && gguf_native_k_type(gm, tu) == 12) {
                if w.gu_q4.len == 0 {
                    w.gu_q4.resize(gm.n_layers * gu_n * q_words, 0); w.gu_sc.resize(gm.n_layers * gu_n * n_grps, 0.0);
                }
                gguf_repack_to_q4(raw, gm, tg, f16_lut, w.gu_q4, l * gu_n * q_words, w.gu_sc, l * gu_n * n_grps);
                gguf_repack_to_q4(raw, gm, tu, f16_lut, w.gu_q4, (l * gu_n + H_ff) * q_words, w.gu_sc, (l * gu_n + H_ff) * n_grps);
            }

            make_blk_name(l, "ffn_down.weight", nbuf); let td = gguf_find_tensor(raw, gm, nbuf);
            if !(gpu_nat && gguf_native_k_type(gm, td) != 0) {
                if w.dn_q4.len == 0 {
                    w.dn_q4.resize(gm.n_layers * C * dn_words, 0); w.dn_sc.resize(gm.n_layers * C * dn_grps, 0.0);
                }
                gguf_repack_to_q4(raw, gm, td, f16_lut, w.dn_q4, l * C * dn_words, w.dn_sc, l * C * dn_grps);
            }
        }
    }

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

    let load_ms = (clock_ns() - t0) / 1000000.0;
    var hmsg: u8[>..] = [];
    if is_st {
        if st_cfg[0] > 0 {
            format(hmsg, "llama.goose: loaded Safetensors MLX-", st_cfg[0], "bit (", file_mb, " MB, ", gm.n_layers, "L, C=", C, ", H=", H, "/", KV_H, ", H_ff=", H_ff, ", V=", V, ") in ");
        } else {
            format(hmsg, "llama.goose: loaded Safetensors (", file_mb, " MB, ", gm.n_layers, "L, C=", C, ", H=", H, "/", KV_H, ", H_ff=", H_ff, ", V=", V, ") in ");
        }
    } else {
        format(hmsg, "llama.goose: loaded GGUF (", file_mb, " MB, ", gm.n_layers, "L, C=", C, ", H=", H, "/", KV_H, ", H_ff=", H_ff, ", V=", V, ") in ");
    }
    format_flt(hmsg, load_ms, 1);
    format(hmsg, " ms | eps="); format_flt(hmsg, gm.rms_eps, 6);
    format(hmsg, " theta="); format_flt(hmsg, gm.rope_theta, 1);
    if w.embed_sc.len > 0 { format(hmsg, " esc0="); format_flt(hmsg, w.embed_sc[0], 5); }
    format(hmsg, " na0="); format_flt(hmsg, w.norm_att[0], 5);
    if w.qkv_sc.len > 0 { format(hmsg, " qsc0="); format_flt(hmsg, w.qkv_sc[0], 5); }
    print(hmsg);

    var prompt: u32[>..] = [];
    if has_prompt {
        gguf_encode_prompt(raw, gm, user_prompt, prompt);
        if prompt.len == 0 { prompt.push(gm.bos_id as u32); }
    } else if V >= 128000 {
        // Llama-3 Instruct chat template
        gguf_encode_prompt(raw, gm, "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nExplain how gravity works in two sentences.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n", prompt);
    } else {
        // ChatML prompt (SmolLM2 / Qwen)
        gguf_encode_prompt(raw, gm, "<|im_start|>user\nExplain how gravity works in two sentences.<|im_end|>\n<|im_start|>assistant\n", prompt);
    }
    var pmsg: u8[>..] = [];
    format(pmsg, "llama.goose: encoded prompt (", prompt.len, " tokens, merges=", gm.merge_off.len, ")");
    print(pmsg);

    if prompt.len >= max_seq {
        print("llama.goose: prompt exceeds max_seq");
        goose_exit_failure();
    }
    let max_gen = max_seq - prompt.len - 8;
    if max_gen <= 0 {
        print("llama.goose: prompt too long for generation within max_seq");
        goose_exit_failure();
    }
    if n_gen > max_gen { n_gen = max_gen; }

    if use_cpu {
        run_cpu_backend(w, raw, gm, cossin, prompt, n_gen, max_seq);
    } else {
        run_gpu_backend(w, raw, gm, cossin, prompt, n_gen, max_seq, do_profile, serve_port, is_st);
    }
}
