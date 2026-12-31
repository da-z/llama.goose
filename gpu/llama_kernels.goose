// llama.goose: Model-General Pure-Goose Vulkan 1.4 Compute Kernels for GGUF LLMs!
//
// Imports the zero-axiom AnTT-verified `core/llama_core.goose` primitives directly:
//   - gguf_q4_0_dequant   (Q4_0 nibble dequantization)
//   - llama_rmsnorm_denom (strictly positive RMSNorm denominator)
//   - llama_softmax_shift (non-positive softmax shift)
//   - llama_rope_x0 / x1  (NeoX half-rotation RoPE)
//
// Supports any Llama-family GGUF architecture (SmolLM2-135M, Llama-3.2-1B, Qwen2.5, Mistral)
// with unlimited context (packed FP16 KV-cache, Split-K flash-decoding, and CoopMat prefill).
// Zero hand-written GLSL; statically verified barrier-uniform and SMEM RAW/WAR race-free by
// `upstream/goose-antt/src/gpu_check.goose`.

import gpu_lang from "../upstream/goose-antt/gpu";
import llama_core from "../core";

// 1. Dequantize token embedding row `tok` (length C) from Group-32 INT4 table into X_out[C].
//    cfg = [tok, C]. Dispatch: ((C + 127) / 128, 1, 1); wg_x = 128.
fn llama_embed_q4(
    E_q4: const u32[:],
    E_sc: const f32[:],
    cfg: const u32[:],      // [tok, C]
    X_out: distinct f32[:],
) {
    gpu_workgroup(128, 1, 1);
    let c: u32 = gpu_gid_x();
    let tok: u32 = cfg[0];
    let C: u32 = cfg[1];
    if c >= C { return; }
    let q_words: u32 = C >> 3;
    let n_grps: u32 = C >> 5;
    let g: u32 = c >> 5;
    let widx: u32 = (c >> 3) & 3;
    let nib_sh: u32 = (c & 7) * 4;
    let pk: u32 = E_q4[tok * q_words + g * 4 + widx];
    let q_c: f32 = (((pk >> nib_sh) & 15) as i32) - 8;
    X_out[c] = gguf_q4_0_dequant(q_c, E_sc[tok * n_grps + g]);
}

// 2. Fused AnTT-Verified RMSNorm + Q8_1 Quantizer (writes X_q8[K/4 u32] & X_db[K/16 f32])!
//    Runs ONCE per layer (1 workgroup, wg_x=512 = 16 warps) so all downstream GEMV workgroups execute
//    hardware DP4A (`dotPacked4x8EXT`) with ZERO barriers and ZERO shared memory!
//    cfg = [C, g_off]; eps_buf = [eps]. Dispatch: (1, 1, 1); wg_x = 512.
fn llama_rmsnorm_q8(
    X: const f32[:],
    G: const f32[:],
    eps_buf: const f32[:],
    cfg: const u32[:],      // [C, g_off]
    X_q8: distinct u32[:],  // [n_grps * 8] packed even/odd signed i8x4
    X_db: distinct f32[:],  // [n_grps * 2] = (dx, -8.0 * dx * sum(q_x))
) {
    gpu_workgroup(512, 1, 1);
    var sWarp: f32[16] = [0.0; 16];
    var sTmp: u32[512] = [0; 512];
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;   // 0..15 (16 warps)
    let lane: u32 = lx & 31; // 0..31
    let C: u32 = cfg[0];
    let g_off: u32 = cfg[1];
    let eps: f32 = eps_buf[0];
    let n_grps: u32 = C >> 5;

    var ss: f32 = 0.0;
    var i: u32 = lx;
    while i < C {
        let v: f32 = X[i];
        ss = ss + v * v;
        i = i + 512;
    }
    let wsum: f32 = gpu_subgroup_add(ss);
    if lane == 0 { sWarp[wy] = wsum; }
    gpu_barrier();

    let total_ss: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3]
                      + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7]
                      + sWarp[8] + sWarp[9] + sWarp[10] + sWarp[11]
                      + sWarp[12] + sWarp[13] + sWarp[14] + sWarp[15];
    let raw_ms: f32 = total_ss / C;
    let rstd: f32 = if raw_ms <= 255.0 { 1.0 / sqrt(llama_rmsnorm_denom(raw_ms, eps)) } else { 1.0 / sqrt(raw_ms + eps) };

    var g_base: u32 = 0;
    while g_base < n_grps {
        let g: u32 = g_base + wy;
        if g < n_grps {
            let ki: u32 = g * 32 + lane;
            let v: f32 = X[ki] * rstd * G[g_off + ki];
            let amax: f32 = gpu_subgroup_max(gpu_abs(v));
            let dx: f32 = if amax > 1.0e-8 { amax / 127.0 } else { 0.0 };
            let inv_dx: f32 = if amax > 1.0e-8 { 127.0 / amax } else { 0.0 };
            let qf: f32 = v * inv_dx;
            var qi: i32 = (if qf >= 0.0 { qf + 0.5 } else { qf - 0.5 }) as i32;
            if qi < -127 { qi = -127; }
            if qi > 127 { qi = 127; }
            let qsum: f32 = gpu_subgroup_add(qi as f32);
            sTmp[lx] = (qi as u32) & 255;
            if lane == 0 {
                X_db[g * 2] = dx;
                X_db[g * 2 + 1] = -8.0 * dx * qsum;
            }
        }
        gpu_barrier();
        if g < n_grps && lane < 8 {
            let w: u32 = lane >> 1;
            let odd: u32 = lane & 1;
            let b0: u32 = wy * 32 + w * 8 + odd;
            X_q8[g * 8 + lane] = sTmp[b0] | (sTmp[b0 + 2] << 8) | (sTmp[b0 + 4] << 16) | (sTmp[b0 + 6] << 24);
        }
        gpu_barrier();
        g_base = g_base + 16;
    }
}

// 3. Zero-Barrier, Zero-SMEM 4-Row/Warp Hardware DP4A (`Q4_0 x Q8_1`) INT4 GEMV with Packed FP16 Scales!
//    2 warps/WG (wg_x=64) = 8 rows/WG, 0 B SMEM -> balances SM wave utilization and launch overhead!
//    Reads exact Q4_0 footprint (18 B / 32 weights: 16B UVec4 nibbles + 2B packed FP16 scale)!
//    Reuses X_q8 (2x LDG.E.128) & X_db across 4 rows simultaneously -> 4x ILP & 4x fewer L1 loads!
//    Dispatch: ((N + 7) / 8, 1, 1). cfg = [K, N, q_off, s_off, add_res].
fn llama_gemv_q4_dp4a(
    X_q8: const UVec4[:],   // [n_grps * 2] packed Q8_1 activations (L1-resident!)
    X_db: const f32[:],     // [n_grps * 2] = (dx, -8.0 * dx * sum(q_x))
    W_q4: const UVec4[:],   // [N * n_grps] packed Q4_0 weights
    W_sc: const u32[:],     // [N * (n_grps / 2)] packed FP16 group scales (2 per u32)
    Res: const f32[:],
    cfg: const u32[:],      // [K, N, q_off, s_off, add_res]
    Y: distinct f32[:],
) {
    gpu_workgroup(64, 1, 1);

    let wg: u32 = gpu_wg_x();
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;   // 0..1 (2 warps = 8 rows/WG)
    let lane: u32 = lx & 31; // 0..31

    let K: u32 = cfg[0];
    let N: u32 = cfg[1];
    let q_off: u32 = cfg[2];
    let s_off: u32 = cfg[3];
    let add_res: u32 = cfg[4];

    let row0: u32 = wg * 8 + wy * 4;
    let row1: u32 = row0 + 1;
    let row2: u32 = row0 + 2;
    let row3: u32 = row0 + 3;
    let n_grps: u32 = K >> 5;
    let n_pairs: u32 = n_grps >> 1;
    let q_base: u32 = q_off >> 2;
    let s_base: u32 = s_off >> 1;
    let q_r0: u32 = q_base + row0 * n_grps;
    let q_r1: u32 = q_base + row1 * n_grps;
    let q_r2: u32 = q_base + row2 * n_grps;
    let q_r3: u32 = q_base + row3 * n_grps;
    let s_r0: u32 = s_base + row0 * n_pairs;
    let s_r1: u32 = s_base + row1 * n_pairs;
    let s_r2: u32 = s_base + row2 * n_pairs;
    let s_r3: u32 = s_base + row3 * n_pairs;
    let mask: u32 = 252645135; // 0x0F0F0F0F
    let is_hi: u32 = lane & 1;

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;
    if row3 < N {
        var g: u32 = lane;
        while g < n_grps {
            let xq0: UVec4 = X_q8[g * 2];
            let xq1: UVec4 = X_q8[g * 2 + 1];
            let dx: f32 = X_db[g * 2];
            let bx: f32 = X_db[g * 2 + 1];
            let sp_idx: u32 = g >> 1;

            let sp0: u32 = W_sc[s_r0 + sp_idx];
            let sc0: f32 = if is_hi == 0 { gpu_unpack_f16_lo(sp0) } else { gpu_unpack_f16_hi(sp0) };
            let p0: UVec4 = W_q4[q_r0 + g];
            let sp1: u32 = W_sc[s_r1 + sp_idx];
            let sc1: f32 = if is_hi == 0 { gpu_unpack_f16_lo(sp1) } else { gpu_unpack_f16_hi(sp1) };
            let p1: UVec4 = W_q4[q_r1 + g];
            let sp2: u32 = W_sc[s_r2 + sp_idx];
            let sc2: f32 = if is_hi == 0 { gpu_unpack_f16_lo(sp2) } else { gpu_unpack_f16_hi(sp2) };
            let p2: UVec4 = W_q4[q_r2 + g];
            let sp3: u32 = W_sc[s_r3 + sp_idx];
            let sc3: f32 = if is_hi == 0 { gpu_unpack_f16_lo(sp3) } else { gpu_unpack_f16_hi(sp3) };
            let p3: UVec4 = W_q4[q_r3 + g];

            let d0: i32 = gpu_dp4a(p0.x & mask, xq0.x) + gpu_dp4a((p0.x >> 4) & mask, xq0.y)
                        + gpu_dp4a(p0.y & mask, xq0.z) + gpu_dp4a((p0.y >> 4) & mask, xq0.w)
                        + gpu_dp4a(p0.z & mask, xq1.x) + gpu_dp4a((p0.z >> 4) & mask, xq1.y)
                        + gpu_dp4a(p0.w & mask, xq1.z) + gpu_dp4a((p0.w >> 4) & mask, xq1.w);
            acc0 = acc0 + ((d0 as f32) * dx + bx) * sc0;

            let d1: i32 = gpu_dp4a(p1.x & mask, xq0.x) + gpu_dp4a((p1.x >> 4) & mask, xq0.y)
                        + gpu_dp4a(p1.y & mask, xq0.z) + gpu_dp4a((p1.y >> 4) & mask, xq0.w)
                        + gpu_dp4a(p1.z & mask, xq1.x) + gpu_dp4a((p1.z >> 4) & mask, xq1.y)
                        + gpu_dp4a(p1.w & mask, xq1.z) + gpu_dp4a((p1.w >> 4) & mask, xq1.w);
            acc1 = acc1 + ((d1 as f32) * dx + bx) * sc1;

            let d2: i32 = gpu_dp4a(p2.x & mask, xq0.x) + gpu_dp4a((p2.x >> 4) & mask, xq0.y)
                        + gpu_dp4a(p2.y & mask, xq0.z) + gpu_dp4a((p2.y >> 4) & mask, xq0.w)
                        + gpu_dp4a(p2.z & mask, xq1.x) + gpu_dp4a((p2.z >> 4) & mask, xq1.y)
                        + gpu_dp4a(p2.w & mask, xq1.z) + gpu_dp4a((p2.w >> 4) & mask, xq1.w);
            acc2 = acc2 + ((d2 as f32) * dx + bx) * sc2;

            let d3: i32 = gpu_dp4a(p3.x & mask, xq0.x) + gpu_dp4a((p3.x >> 4) & mask, xq0.y)
                        + gpu_dp4a(p3.y & mask, xq0.z) + gpu_dp4a((p3.y >> 4) & mask, xq0.w)
                        + gpu_dp4a(p3.z & mask, xq1.x) + gpu_dp4a((p3.z >> 4) & mask, xq1.y)
                        + gpu_dp4a(p3.w & mask, xq1.z) + gpu_dp4a((p3.w >> 4) & mask, xq1.w);
            acc3 = acc3 + ((d3 as f32) * dx + bx) * sc3;

            g = g + 32;
        }
    } else {
        for r_off in 0..4 {
            let rr: u32 = row0 + (r_off as u32);
            if rr < N {
                var a: f32 = 0.0;
                let qr: u32 = q_base + rr * n_grps;
                let sr: u32 = s_base + rr * n_pairs;
                var g: u32 = lane;
                while g < n_grps {
                    let xq0: UVec4 = X_q8[g * 2];
                    let xq1: UVec4 = X_q8[g * 2 + 1];
                    let sp: u32 = W_sc[sr + (g >> 1)];
                    let sc: f32 = if is_hi == 0 { gpu_unpack_f16_lo(sp) } else { gpu_unpack_f16_hi(sp) };
                    let p: UVec4 = W_q4[qr + g];
                    let d: i32 = gpu_dp4a(p.x & mask, xq0.x) + gpu_dp4a((p.x >> 4) & mask, xq0.y)
                               + gpu_dp4a(p.y & mask, xq0.z) + gpu_dp4a((p.y >> 4) & mask, xq0.w)
                               + gpu_dp4a(p.z & mask, xq1.x) + gpu_dp4a((p.z >> 4) & mask, xq1.y)
                               + gpu_dp4a(p.w & mask, xq1.z) + gpu_dp4a((p.w >> 4) & mask, xq1.w);
                    a = a + ((d as f32) * X_db[g * 2] + X_db[g * 2 + 1]) * sc;
                    g = g + 32;
                }
                if r_off == 0 { acc0 = a; }
                else if r_off == 1 { acc1 = a; }
                else if r_off == 2 { acc2 = a; }
                else { acc3 = a; }
            }
        }
    }

    let tot0: f32 = gpu_subgroup_add(acc0);
    let tot1: f32 = gpu_subgroup_add(acc1);
    let tot2: f32 = gpu_subgroup_add(acc2);
    let tot3: f32 = gpu_subgroup_add(acc3);
    if lane == 0 && row0 < N {
        Y[row0] = if add_res != 0 { tot0 + Res[row0] } else { tot0 };
        if row1 < N { Y[row1] = if add_res != 0 { tot1 + Res[row1] } else { tot1 }; }
        if row2 < N { Y[row2] = if add_res != 0 { tot2 + Res[row2] } else { tot2 }; }
        if row3 < N { Y[row3] = if add_res != 0 { tot3 + Res[row3] } else { tot3 }; }
    }
}

// 4. Fused Interleaved RoPE + KV Cache Write + Grouped-Query Attention!
//    Eliminates 30 full-GPU barriers/token. Each Q-head WG rotates its Q and current K/V in SMEM;
//    only the first Q head in each KV group persists K/V to global cache (zero cross-WG race!).
//    cfg = [layer, H, KV_H, d_h, max_seq]; pos_buf = [pos, cur_len, gen_idx, record_flag].
// 4. Fused RoPE + FP16 Packed KV-Cache Write + Online FlashAttention + Q8_1 Quantizer!
//    K_cache: [n_layers, KV_H, d_h/2, max_seq] u32 (packed 2xF16 -> 2x less VRAM & 2x KV bandwidth!)
//    V_cache: [n_layers, max_seq, KV_H, d_h/2] u32 (packed 2xF16)
//    Dispatch: (H, 1, 1); wg_x = 256.
fn llama_rope_gqa_attn(
    QKV: const f32[:],
    CosSin: const f32[:],
    cfg: const u32[:],        // [layer, H, KV_H, d_h, max_seq]
    pos_buf: const u32[:],    // [pos, cur_len, ...]
    K_cache_ro: const u32[:], // readonly alias for L1-cached reads (t < pos), packed 2xF16
    V_cache_ro: const u32[:], // readonly alias for L1-cached reads (t < pos), packed 2xF16
    K_cache: distinct u32[:], // write-only at t == pos, packed 2xF16
    V_cache: distinct u32[:], // write-only at t == pos, packed 2xF16
    Out_q8: distinct u32[:],  // [(H * d_h / 32) * 8] Q8_1 packed
    Out_db: distinct f32[:],  // [(H * d_h / 32) * 2] (dx, bias)
) {
    gpu_workgroup(256, 1, 1);
    var sQ: f32[128] = [0.0; 128];
    var sKcur: f32[128] = [0.0; 128];
    var sVcur: f32[128] = [0.0; 128];
    var sScore: f32[256] = [0.0; 256];
    var sWarp: f32[8] = [0.0; 8];
    var sVout: f32[256] = [0.0; 256];
    var sTmp: u32[128] = [0; 128];

    let h: u32 = gpu_wg_x();
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let layer: u32 = cfg[0];
    let H: u32 = cfg[1];
    let KV_H: u32 = cfg[2];
    let d_h: u32 = cfg[3];
    let max_seq: u32 = cfg[4];
    let half_d: u32 = d_h >> 1;
    let pos: u32 = pos_buf[0];
    let cur_len: u32 = pos_buf[1];
    let kv_dim: u32 = KV_H * d_h;
    let kv_dim2: u32 = KV_H * half_d;
    let gqa_ratio: u32 = H / KV_H;
    let kvh: u32 = h / gqa_ratio;
    let kv_layer_base: u32 = layer * max_seq * kv_dim2 + kvh * half_d;
    let k_layer_base: u32 = (layer * KV_H + kvh) * half_d * max_seq;
    let inv_sqrt_d: f32 = 1.0 / sqrt(d_h as f32);

    // Step 1: Rotate Q[h] and K[kvh] into SMEM; head h == kvh*gqa_ratio persists packed FP16 K/V
    if lx < half_d {
        let c_val: f32 = CosSin[pos * d_h + lx];
        let s_val: f32 = CosSin[pos * d_h + half_d + lx];

        let q_base: u32 = h * d_h;
        let q0: f32 = QKV[q_base + 2 * lx];
        let q1: f32 = QKV[q_base + 2 * lx + 1];
        sQ[2 * lx] = llama_rope_x0(q0, q1, c_val, s_val);
        sQ[2 * lx + 1] = llama_rope_x1(q0, q1, c_val, s_val);

        let k_src: u32 = H * d_h + kvh * d_h;
        let k0: f32 = QKV[k_src + 2 * lx];
        let k1: f32 = QKV[k_src + 2 * lx + 1];
        let kr0: f32 = llama_rope_x0(k0, k1, c_val, s_val);
        let kr1: f32 = llama_rope_x1(k0, k1, c_val, s_val);
        sKcur[2 * lx] = kr0;
        sKcur[2 * lx + 1] = kr1;

        let v_src: u32 = H * d_h + kv_dim + kvh * d_h;
        let v0: f32 = QKV[v_src + 2 * lx];
        let v1: f32 = QKV[v_src + 2 * lx + 1];
        sVcur[2 * lx] = v0;
        sVcur[2 * lx + 1] = v1;

        if h == kvh * gqa_ratio {
            K_cache[k_layer_base + lx * max_seq + pos] = gpu_pack_f16(kr0, kr1);
            V_cache[kv_layer_base + pos * kv_dim2 + lx] = gpu_pack_f16(v0, v1);
        }
    }
    gpu_barrier();

    // Step 2: Tiled online FlashAttention (256 tokens/tile, packed FP16 KV)
    let d_mask: u32 = d_h - 1;
    let d_idx: u32 = lx & d_mask;
    let d_hi: u32 = d_idx & 1;
    let grp: u32 = if d_h == 64 { lx >> 6 } else { lx >> 7 };
    let n_grp: u32 = if d_h == 64 { 4 } else { 2 };
    let vb0: u32 = kv_layer_base + (d_idx >> 1);
    var vacc: f32 = 0.0;
    var run_m: f32 = -64.0;
    var run_l: f32 = 0.0;
    var tile: u32 = 0;
    while tile < cur_len {
        let t_tok: u32 = tile + lx;
        let rem: u32 = cur_len - tile;
        let t_cnt: u32 = if rem > 256 { 256 } else { rem };
        var local_mx: f32 = -64.0;
        if lx < t_cnt {
            var dot: f32 = 0.0;
            if t_tok == pos {
                var d: u32 = 0;
                while d < d_h {
                    dot = dot + sQ[d] * sKcur[d] + sQ[d + 1] * sKcur[d + 1]
                              + sQ[d + 2] * sKcur[d + 2] + sQ[d + 3] * sKcur[d + 3];
                    d = d + 4;
                }
            } else {
                let kb: u32 = k_layer_base + t_tok;
                var d2: u32 = 0;
                while d2 < half_d {
                    let pk0: u32 = K_cache_ro[kb + d2 * max_seq];
                    let pk1: u32 = K_cache_ro[kb + (d2 + 1) * max_seq];
                    dot = dot + sQ[d2 * 2]     * gpu_unpack_f16_lo(pk0)
                              + sQ[d2 * 2 + 1] * gpu_unpack_f16_hi(pk0)
                              + sQ[d2 * 2 + 2] * gpu_unpack_f16_lo(pk1)
                              + sQ[d2 * 2 + 3] * gpu_unpack_f16_hi(pk1);
                    d2 = d2 + 2;
                }
            }
            let raw_sc: f32 = dot * inv_sqrt_d;
            let sc: f32 = if raw_sc < -64.0 { -64.0 } else if raw_sc > 64.0 { 64.0 } else { raw_sc };
            sScore[lx] = sc;
            local_mx = sc;
        }
        let wmx: f32 = gpu_subgroup_max(local_mx);
        gpu_barrier();
        if lane == 0 { sWarp[wy] = wmx; }
        gpu_barrier();

        let m01: f32 = if sWarp[1] > sWarp[0] { sWarp[1] } else { sWarp[0] };
        let m23: f32 = if sWarp[3] > sWarp[2] { sWarp[3] } else { sWarp[2] };
        let m45: f32 = if sWarp[5] > sWarp[4] { sWarp[5] } else { sWarp[4] };
        let m67: f32 = if sWarp[7] > sWarp[6] { sWarp[7] } else { sWarp[6] };
        let m03: f32 = if m23 > m01 { m23 } else { m01 };
        let m47: f32 = if m67 > m45 { m67 } else { m45 };
        let tile_mx: f32 = if m47 > m03 { m47 } else { m03 };
        let new_m: f32 = if tile == 0 { tile_mx } else if tile_mx > run_m { tile_mx } else { run_m };
        let alpha: f32 = if tile == 0 { 0.0 } else { exp(run_m - new_m) };

        var local_sum: f32 = 0.0;
        if lx < t_cnt {
            let e: f32 = exp(llama_softmax_shift(sScore[lx], new_m));
            sScore[lx] = e;
            local_sum = e;
        }
        let wsum: f32 = gpu_subgroup_add(local_sum);
        gpu_barrier();
        if lane == 0 { sWarp[wy] = wsum; }
        gpu_barrier();

        let tile_sum: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3]
                          + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7];

        vacc = vacc * alpha;
        var tp: u32 = grp;
        while tp < t_cnt {
            let t_abs: u32 = tile + tp;
            let pv: u32 = if t_abs == pos { 0 } else { V_cache_ro[vb0 + t_abs * kv_dim2] };
            let v_val: f32 = if t_abs == pos { sVcur[d_idx] } else if d_hi != 0 { gpu_unpack_f16_hi(pv) } else { gpu_unpack_f16_lo(pv) };
            vacc = vacc + sScore[tp] * v_val;
            tp = tp + n_grp;
        }
        run_l = run_l * alpha + tile_sum;
        run_m = new_m;
        gpu_barrier();
        tile = tile + 256;
    }

    // Step 3: Final normalize
    let inv_sum: f32 = 1.0 / (run_l + 1.0e-12);
    sVout[lx] = vacc;
    gpu_barrier();
    var acc: f32 = 0.0;
    if lx < d_h {
        if d_h == 64 {
            acc = (sVout[lx] + sVout[64 + lx] + sVout[128 + lx] + sVout[192 + lx]) * inv_sum;
        } else {
            acc = (sVout[lx] + sVout[128 + lx]) * inv_sum;
        }
    }
    // Fused Q8_1 quantization of head output (d_h is multiple of 32 -> 1 warp = 1 group!)
    let amax: f32 = gpu_subgroup_max(gpu_abs(acc));
    let dx: f32 = if amax > 1.0e-8 { amax / 127.0 } else { 0.0 };
    let inv_dx: f32 = if amax > 1.0e-8 { 127.0 / amax } else { 0.0 };
    let qf: f32 = acc * inv_dx;
    var qi: i32 = (if qf >= 0.0 { qf + 0.5 } else { qf - 0.5 }) as i32;
    if qi < -127 { qi = -127; }
    if qi > 127 { qi = 127; }
    let qsum: f32 = gpu_subgroup_add(qi as f32);
    if lx < 128 { sTmp[lx] = (qi as u32) & 255; }
    gpu_barrier();
    let n_hd_grps: u32 = d_h >> 5;
    if wy < n_hd_grps && lane < 8 {
        let g: u32 = h * n_hd_grps + wy;
        let w: u32 = lane >> 1;
        let odd: u32 = lane & 1;
        let b0: u32 = wy * 32 + w * 8 + odd;
        let pk: u32 = sTmp[b0] | (sTmp[b0 + 2] << 8) | (sTmp[b0 + 4] << 16) | (sTmp[b0 + 6] << 24);
        Out_q8[g * 8 + lane] = pk;
        if lane == 0 {
            Out_db[g * 2] = dx;
            Out_db[g * 2 + 1] = -8.0 * dx * qsum;
        }
    }
}

// 5. Fused SwiGLU + Q8_1 Quantizer for any H_ff: GU[0..H_ff]=gate, GU[H_ff..2*H_ff]=up -> H_q8, H_db.
//    4 warps/WG (wg_x=128) = 4 groups of 32 per WG. Dispatch: (((H_ff / 32) + 3) / 4, 1, 1).
fn llama_swiglu_q8(
    GU: const f32[:],
    cfg: const u32[:],      // [H_ff]
    H_q8: distinct u32[:],
    H_db: distinct f32[:],
) {
    gpu_workgroup(128, 1, 1);
    var sTmp: u32[128] = [0; 128];
    let wg: u32 = gpu_wg_x();
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let H_ff: u32 = cfg[0];
    let n_grps: u32 = H_ff >> 5;
    let g: u32 = wg * 4 + wy;

    var dx: f32 = 0.0;
    var qsum: f32 = 0.0;
    if g < n_grps {
        let idx: u32 = g * 32 + lane;
        let gv: f32 = GU[idx];
        let uv: f32 = GU[H_ff + idx];
        let v: f32 = (gv / (1.0 + exp(-gv))) * uv;
        let amax: f32 = gpu_subgroup_max(gpu_abs(v));
        dx = if amax > 1.0e-8 { amax / 127.0 } else { 0.0 };
        let inv_dx: f32 = if amax > 1.0e-8 { 127.0 / amax } else { 0.0 };
        let qf: f32 = v * inv_dx;
        var qi: i32 = (if qf >= 0.0 { qf + 0.5 } else { qf - 0.5 }) as i32;
        if qi < -127 { qi = -127; }
        if qi > 127 { qi = 127; }
        qsum = gpu_subgroup_add(qi as f32);
        sTmp[lx] = (qi as u32) & 255;
    }
    gpu_barrier();
    if g < n_grps && lane < 8 {
        let w: u32 = lane >> 1;
        let odd: u32 = lane & 1;
        let b0: u32 = wy * 32 + w * 8 + odd;
        let pk: u32 = sTmp[b0] | (sTmp[b0 + 2] << 8) | (sTmp[b0 + 4] << 16) | (sTmp[b0 + 6] << 24);
        H_q8[g * 8 + lane] = pk;
        if lane == 0 {
            H_db[g * 2] = dx;
            H_db[g * 2 + 1] = -8.0 * dx * qsum;
        }
    }
}

// 6a. Parallel 2-Stage Argmax (Stage 1): 64 WGs x 256 threads = 16,384 threads scan Logits[V].
//     cfg = [V]. Dispatch: (64, 1, 1); wg_x = 256.
fn llama_argmax_p1(
    Logits: const f32[:],
    cfg: const u32[:],         // [V]
    PartVal: distinct f32[:],  // [64]
    PartIdx: distinct u32[:],  // [64]
) {
    gpu_workgroup(256, 1, 1);
    var sVal: f32[256] = [0.0; 256];
    var sIdx: u32[256] = [0; 256];
    let wg: u32 = gpu_wg_x();
    let lx: u32 = gpu_lx();
    let V: u32 = cfg[0];

    var best_v: f32 = -1.0e9;
    var best_i: u32 = 0;
    var i: u32 = wg * 256 + lx;
    while i < V {
        let v: f32 = Logits[i];
        if v > best_v {
            best_v = v;
            best_i = i;
        }
        i = i + 16384;
    }
    sVal[lx] = best_v;
    sIdx[lx] = best_i;
    gpu_barrier();

    var st: u32 = 128;
    while st > 0 {
        if lx < st {
            if sVal[lx + st] > sVal[lx] {
                sVal[lx] = sVal[lx + st];
                sIdx[lx] = sIdx[lx + st];
            }
        }
        gpu_barrier();
        st = st >> 1;
    }
    if lx == 0 {
        PartVal[wg] = sVal[0];
        PartIdx[wg] = sIdx[0];
    }
}

// 6b. Parallel 2-Stage Argmax (Stage 2) + Autoregressive State Advance (ZERO host round-trips!).
//     Reduces 64 partial maxima and advances TokCfg/PosBuf/GenIds. Dispatch: (1, 1, 1); wg_x = 64.
fn llama_argmax_p2(
    PartVal: const f32[:],    // [64]
    PartIdx: const u32[:],    // [64]
    TokCfg: distinct u32[:],  // [tok, C]
    PosBuf: distinct u32[:],  // [pos, cur_len, gen_idx, record_flag]
    GenIds: distinct u32[:],  // [max_gen]
) {
    gpu_workgroup(64, 1, 1);
    var sVal: f32[64] = [0.0; 64];
    var sIdx: u32[64] = [0; 64];
    let lx: u32 = gpu_lx();

    sVal[lx] = PartVal[lx];
    sIdx[lx] = PartIdx[lx];
    gpu_barrier();

    var st: u32 = 32;
    while st > 0 {
        if lx < st {
            if sVal[lx + st] > sVal[lx] {
                sVal[lx] = sVal[lx + st];
                sIdx[lx] = sIdx[lx + st];
            }
        }
        gpu_barrier();
        st = st >> 1;
    }
    if lx == 0 {
        let nxt: u32 = sIdx[0];
        let rec: u32 = PosBuf[3];
        if rec != 0 {
            let gidx: u32 = PosBuf[2];
            GenIds[gidx] = nxt;
            PosBuf[2] = gidx + 1;
            TokCfg[0] = nxt;
            PosBuf[0] = PosBuf[0] + 1;
            PosBuf[1] = PosBuf[1] + 1;
        } else {
            GenIds[0] = nxt;
        }
    }
}

// ============================================================================
// 7a. Split-K Parallel Flash-Decoding GQA (Stage 1: S = 16 splits per Q head)
//     Saturates all SMs at long contexts (cur_len >= 512) with 16x more WGs!
//     Only (sp == 0 && h == kvh*gqa_ratio) persists packed FP16 K/V; every WG
//     reads sKcur/sVcur when t_tok == pos (zero cross-WG data race!).
//     PartOut: [H * 16 * 130] f32 -> per (h, sp): [run_m, run_l, unnorm_v[0..d_h]].
//     Dispatch: (H, 16, 1); wg_x = 256.
// ============================================================================
fn llama_rope_gqa_splitk(
    QKV: const f32[:],
    CosSin: const f32[:],
    cfg: const u32[:],        // [layer, H, KV_H, d_h, max_seq]
    pos_buf: const u32[:],    // [pos, cur_len, ...]
    K_cache_ro: const u32[:], // packed 2xF16
    V_cache_ro: const u32[:], // packed 2xF16
    K_cache: distinct u32[:],
    V_cache: distinct u32[:],
    PartOut: distinct f32[:], // [H * 16 * 130]
) {
    gpu_workgroup(256, 1, 1);
    var sQ: f32[128] = [0.0; 128];
    var sKcur: f32[128] = [0.0; 128];
    var sVcur: f32[128] = [0.0; 128];
    var sScore: f32[256] = [0.0; 256];
    var sWarp: f32[8] = [0.0; 8];
    var sVout: f32[256] = [0.0; 256];

    let h: u32 = gpu_wg_x();
    let sp: u32 = gpu_wg_y();
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;

    let layer: u32 = cfg[0];
    let H: u32 = cfg[1];
    let KV_H: u32 = cfg[2];
    let d_h: u32 = cfg[3];
    let max_seq: u32 = cfg[4];
    let half_d: u32 = d_h >> 1;
    let pos: u32 = pos_buf[0];
    let cur_len: u32 = pos_buf[1];
    let kv_dim: u32 = KV_H * d_h;
    let kv_dim2: u32 = KV_H * half_d;
    let gqa_ratio: u32 = H / KV_H;
    let kvh: u32 = h / gqa_ratio;
    let kv_layer_base: u32 = layer * max_seq * kv_dim2 + kvh * half_d;
    let k_layer_base: u32 = (layer * KV_H + kvh) * half_d * max_seq;
    let inv_sqrt_d: f32 = 1.0 / sqrt(d_h as f32);
    let p_base: u32 = (h * 16 + sp) * 130;

    if lx < half_d {
        let c_val: f32 = CosSin[pos * d_h + lx];
        let s_val: f32 = CosSin[pos * d_h + half_d + lx];

        let q_base: u32 = h * d_h;
        let q0: f32 = QKV[q_base + 2 * lx];
        let q1: f32 = QKV[q_base + 2 * lx + 1];
        sQ[2 * lx] = llama_rope_x0(q0, q1, c_val, s_val);
        sQ[2 * lx + 1] = llama_rope_x1(q0, q1, c_val, s_val);

        let k_src: u32 = H * d_h + kvh * d_h;
        let k0: f32 = QKV[k_src + 2 * lx];
        let k1: f32 = QKV[k_src + 2 * lx + 1];
        let kr0: f32 = llama_rope_x0(k0, k1, c_val, s_val);
        let kr1: f32 = llama_rope_x1(k0, k1, c_val, s_val);
        sKcur[2 * lx] = kr0;
        sKcur[2 * lx + 1] = kr1;

        let v_src: u32 = H * d_h + kv_dim + kvh * d_h;
        let v0: f32 = QKV[v_src + 2 * lx];
        let v1: f32 = QKV[v_src + 2 * lx + 1];
        sVcur[2 * lx] = v0;
        sVcur[2 * lx + 1] = v1;

        if sp == 0 && h == kvh * gqa_ratio {
            K_cache[k_layer_base + lx * max_seq + pos] = gpu_pack_f16(kr0, kr1);
            V_cache[kv_layer_base + pos * kv_dim2 + lx] = gpu_pack_f16(v0, v1);
        }
    }
    gpu_barrier();

    let chunk: u32 = (cur_len + 15) >> 4;
    let t_start: u32 = sp * chunk;
    if t_start >= cur_len {
        if lx == 0 {
            PartOut[p_base] = -1.0e9;
            PartOut[p_base + 1] = 0.0;
        }
        if lx < d_h {
            PartOut[p_base + 2 + lx] = 0.0;
        }
        return;
    }
    let t_end_raw: u32 = t_start + chunk;
    let t_end: u32 = if t_end_raw < cur_len { t_end_raw } else { cur_len };

    let d_mask: u32 = d_h - 1;
    let d_idx: u32 = lx & d_mask;
    let d_hi: u32 = d_idx & 1;
    let grp: u32 = if d_h == 64 { lx >> 6 } else { lx >> 7 };
    let n_grp: u32 = if d_h == 64 { 4 } else { 2 };
    let vb0: u32 = kv_layer_base + (d_idx >> 1);
    var vacc: f32 = 0.0;
    var run_m: f32 = -64.0;
    var run_l: f32 = 0.0;
    var tile: u32 = t_start;
    while tile < t_end {
        let t_tok: u32 = tile + lx;
        let rem: u32 = t_end - tile;
        let t_cnt: u32 = if rem > 256 { 256 } else { rem };
        var local_mx: f32 = -64.0;
        if lx < t_cnt {
            var dot: f32 = 0.0;
            if t_tok == pos {
                var d: u32 = 0;
                while d < d_h {
                    dot = dot + sQ[d] * sKcur[d] + sQ[d + 1] * sKcur[d + 1]
                              + sQ[d + 2] * sKcur[d + 2] + sQ[d + 3] * sKcur[d + 3];
                    d = d + 4;
                }
            } else {
                let kb: u32 = k_layer_base + t_tok;
                var d2: u32 = 0;
                while d2 < half_d {
                    let pk0: u32 = K_cache_ro[kb + d2 * max_seq];
                    let pk1: u32 = K_cache_ro[kb + (d2 + 1) * max_seq];
                    dot = dot + sQ[d2 * 2]     * gpu_unpack_f16_lo(pk0)
                              + sQ[d2 * 2 + 1] * gpu_unpack_f16_hi(pk0)
                              + sQ[d2 * 2 + 2] * gpu_unpack_f16_lo(pk1)
                              + sQ[d2 * 2 + 3] * gpu_unpack_f16_hi(pk1);
                    d2 = d2 + 2;
                }
            }
            let raw_sc: f32 = dot * inv_sqrt_d;
            let sc: f32 = if raw_sc < -64.0 { -64.0 } else if raw_sc > 64.0 { 64.0 } else { raw_sc };
            sScore[lx] = sc;
            local_mx = sc;
        }
        let wmx: f32 = gpu_subgroup_max(local_mx);
        gpu_barrier();
        if lane == 0 { sWarp[wy] = wmx; }
        gpu_barrier();

        let m01: f32 = if sWarp[1] > sWarp[0] { sWarp[1] } else { sWarp[0] };
        let m23: f32 = if sWarp[3] > sWarp[2] { sWarp[3] } else { sWarp[2] };
        let m45: f32 = if sWarp[5] > sWarp[4] { sWarp[5] } else { sWarp[4] };
        let m67: f32 = if sWarp[7] > sWarp[6] { sWarp[7] } else { sWarp[6] };
        let m03: f32 = if m23 > m01 { m23 } else { m01 };
        let m47: f32 = if m67 > m45 { m67 } else { m45 };
        let tile_mx: f32 = if m47 > m03 { m47 } else { m03 };
        let new_m: f32 = if tile == t_start { tile_mx } else if tile_mx > run_m { tile_mx } else { run_m };
        let alpha: f32 = if tile == t_start { 0.0 } else { exp(run_m - new_m) };

        var local_sum: f32 = 0.0;
        if lx < t_cnt {
            let e: f32 = exp(llama_softmax_shift(sScore[lx], new_m));
            sScore[lx] = e;
            local_sum = e;
        }
        let wsum: f32 = gpu_subgroup_add(local_sum);
        gpu_barrier();
        if lane == 0 { sWarp[wy] = wsum; }
        gpu_barrier();

        let tile_sum: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3]
                          + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7];

        vacc = vacc * alpha;
        var tp: u32 = grp;
        while tp < t_cnt {
            let t_abs: u32 = tile + tp;
            let pv: u32 = if t_abs == pos { 0 } else { V_cache_ro[vb0 + t_abs * kv_dim2] };
            let v_val: f32 = if t_abs == pos { sVcur[d_idx] } else if d_hi != 0 { gpu_unpack_f16_hi(pv) } else { gpu_unpack_f16_lo(pv) };
            vacc = vacc + sScore[tp] * v_val;
            tp = tp + n_grp;
        }
        run_l = run_l * alpha + tile_sum;
        run_m = new_m;
        gpu_barrier();
        tile = tile + 256;
    }

    sVout[lx] = vacc;
    gpu_barrier();
    if lx == 0 {
        PartOut[p_base] = run_m;
        PartOut[p_base + 1] = run_l;
    }
    if lx < d_h {
        let sum_v: f32 = if d_h == 64 {
            sVout[lx] + sVout[64 + lx] + sVout[128 + lx] + sVout[192 + lx]
        } else {
            sVout[lx] + sVout[128 + lx]
        };
        PartOut[p_base + 2 + lx] = sum_v;
    }
}

// 7b. Split-K Parallel Flash-Decoding GQA (Stage 2: Merge 16 splits + Q8_1 Quantizer)
//     Dispatch: (H, 1, 1); wg_x = 128.
fn llama_rope_gqa_reduce(
    PartOut: const f32[:],   // [H * 16 * 130]
    cfg: const u32[:],       // [layer, H, KV_H, d_h, max_seq]
    Out_q8: distinct u32[:], // [(H * d_h / 32) * 8]
    Out_db: distinct f32[:], // [(H * d_h / 32) * 2]
) {
    gpu_workgroup(128, 1, 1);
    var sM: f32[16] = [0.0; 16];
    var sL: f32[16] = [0.0; 16];
    var sW: f32[16] = [0.0; 16];
    var sTmp: u32[128] = [0; 128];

    let h: u32 = gpu_wg_x();
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let d_h: u32 = cfg[3];

    if lx < 16 {
        let pb: u32 = (h * 16 + lx) * 130;
        sM[lx] = PartOut[pb];
        sL[lx] = PartOut[pb + 1];
    }
    gpu_barrier();

    var gm: f32 = -1.0e9;
    var s: u32 = 0;
    while s < 16 {
        if sL[s] > 0.0 && sM[s] > gm { gm = sM[s]; }
        s = s + 1;
    }
    if lx < 16 {
        sW[lx] = if sL[lx] > 0.0 { exp(sM[lx] - gm) } else { 0.0 };
    }
    gpu_barrier();

    var gl: f32 = 0.0;
    var s2: u32 = 0;
    while s2 < 16 {
        gl = gl + sL[s2] * sW[s2];
        s2 = s2 + 1;
    }
    let inv_l: f32 = 1.0 / (gl + 1.0e-12);

    var acc: f32 = 0.0;
    if lx < d_h {
        var sv: f32 = 0.0;
        var s3: u32 = 0;
        while s3 < 16 {
            let w: f32 = sW[s3];
            if w > 0.0 {
                sv = sv + w * PartOut[(h * 16 + s3) * 130 + 2 + lx];
            }
            s3 = s3 + 1;
        }
        acc = sv * inv_l;
    }

    let amax: f32 = gpu_subgroup_max(gpu_abs(acc));
    let dx: f32 = if amax > 1.0e-8 { amax / 127.0 } else { 0.0 };
    let inv_dx: f32 = if amax > 1.0e-8 { 127.0 / amax } else { 0.0 };
    let qf: f32 = acc * inv_dx;
    var qi: i32 = (if qf >= 0.0 { qf + 0.5 } else { qf - 0.5 }) as i32;
    if qi < -127 { qi = -127; }
    if qi > 127 { qi = 127; }
    let qsum: f32 = gpu_subgroup_add(qi as f32);
    sTmp[lx] = (qi as u32) & 255;
    gpu_barrier();

    let n_hd_grps: u32 = d_h >> 5;
    if wy < n_hd_grps && lane < 8 {
        let g: u32 = h * n_hd_grps + wy;
        let w: u32 = lane >> 1;
        let odd: u32 = lane & 1;
        let b0: u32 = wy * 32 + w * 8 + odd;
        let pk: u32 = sTmp[b0] | (sTmp[b0 + 2] << 8) | (sTmp[b0 + 4] << 16) | (sTmp[b0 + 6] << 24);
        Out_q8[g * 8 + lane] = pk;
        if lane == 0 {
            Out_db[g * 2] = dx;
            Out_db[g * 2 + 1] = -8.0 * dx * qsum;
        }
    }
}

// ============================================================================
// 8. Batched Tensor-Core Prompt Prefill Kernels (B <= 64, VK_KHR_cooperative_matrix)
// ============================================================================

// 8a. Batched Q4_0 Embedding Lookup: TokIds[0..B] -> X_b[B * C].
//     cfg = [C]; bcfg = [B, pos0]. Dispatch: ((C + 127) / 128, B, 1); wg_x = 128.
fn llama_embed_q4_b(
    E_q4: const u32[:],
    E_sc: const f32[:],
    TokIds: const u32[:],
    cfg: const u32[:],      // [C]
    bcfg: const u32[:],     // [B, pos0]
    X_b: distinct f32[:],
) {
    gpu_workgroup(128, 1, 1);
    let c: u32 = gpu_gid_x();
    let b: u32 = gpu_wg_y();
    let C: u32 = cfg[0];
    let B: u32 = bcfg[0];
    if c >= C || b >= B { return; }
    let tok: u32 = TokIds[b];
    let q_words: u32 = C >> 3;
    let n_grps: u32 = C >> 5;
    let g: u32 = c >> 5;
    let widx: u32 = (c >> 3) & 3;
    let nib_sh: u32 = (c & 7) * 4;
    let pk: u32 = E_q4[tok * q_words + g * 4 + widx];
    let q_c: f32 = (((pk >> nib_sh) & 15) as i32) - 8;
    X_b[b * C + c] = gguf_q4_0_dequant(q_c, E_sc[tok * n_grps + g]);
}

// 8b. Batched AnTT-Verified RMSNorm: X_b[B * C] -> Xn_b[B * C].
//     cfg = [C, g_off]; bcfg = [B, pos0]. Dispatch: (B, 1, 1); wg_x = 256.
fn llama_rmsnorm_b(
    X_b: const f32[:],
    G: const f32[:],
    eps_buf: const f32[:],
    cfg: const u32[:],      // [C, g_off]
    bcfg: const u32[:],     // [B, pos0]
    Xn_b: distinct f32[:],
) {
    gpu_workgroup(256, 1, 1);
    var sWarp: f32[8] = [0.0; 8];
    let b: u32 = gpu_wg_x();
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let C: u32 = cfg[0];
    let g_off: u32 = cfg[1];
    let B: u32 = bcfg[0];
    if b >= B { return; }

    let row_base: u32 = b * C;
    var ss: f32 = 0.0;
    var i: u32 = lx;
    while i < C {
        let v: f32 = X_b[row_base + i];
        ss = ss + v * v;
        i = i + 256;
    }
    let wss: f32 = gpu_subgroup_add(ss);
    if lane == 0 { sWarp[wy] = wss; }
    gpu_barrier();
    let tot: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3]
                 + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7];
    let inv_rms: f32 = 1.0 / sqrt(llama_rmsnorm_denom(tot / (C as f32), eps_buf[0]));

    var j: u32 = lx;
    while j < C {
        Xn_b[row_base + j] = X_b[row_base + j] * inv_rms * G[g_off + j];
        j = j + 256;
    }
}

// 8c. VK_KHR_cooperative_matrix Tensor-Core Q4_0 GEMM (Tile 32x64x32, 4 warps = 128 threads)!
//     Computes Y[m, n] = (add_res ? Res[m, n] : 0) + sum_k X[m, k] * dequant(W_q4[n, k], W_sc).
//     On-the-fly AnTT-verified Q4_0 -> F16 dequant directly into padded SMEM sB[64x40].
//     cfg = [K, N, q_off, s_off, add_res]; bcfg = [M, pos0].
//     Dispatch: ((N + 63) / 64, (M + 31) / 32, 1); wg_x = 128.
fn llama_gemm_q4_coop(
    X: const f32[:],        // [M * K]
    W_q4: const u32[:],     // Q4_0 packed nibbles (4 u32 / group of 32)
    W_sc: const u32[:],     // Packed 2xF16 scales
    Res: const f32[:],      // [M * N] residual (used if add_res != 0)
    cfg: const u32[:],      // [K, N, q_off, s_off, add_res]
    bcfg: const u32[:],     // [M, pos0]
    Y: distinct f32[:],     // [M * N]
) {
    gpu_workgroup(128, 1, 1);
    var sA: F16[1280] = [f16_from_f32(0.0); 1280]; // 32 x 40 F16
    var sB: F16[2560] = [f16_from_f32(0.0); 2560]; // 64 x 40 F16
    var sO: f32[2176] = [0.0; 2176];               // 32 x 68 f32

    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;   // 0..3
    let wm: u32 = wy >> 1;   // 0..1 (M halves of 16)
    let wn: u32 = wy & 1;    // 0..1 (N halves of 32)

    let K: u32 = cfg[0];
    let N: u32 = cfg[1];
    let q_off: u32 = cfg[2];
    let s_off: u32 = cfg[3];
    let add_res: u32 = cfg[4];
    let M: u32 = bcfg[0];

    let n0: u32 = gpu_wg_x() * 64;
    let m0: u32 = gpu_wg_y() * 32;
    let q_words: u32 = K >> 3;
    let n_grps: u32 = K >> 5;

    var c0: CoopMatC = coop_zero_c();
    var c1: CoopMatC = coop_zero_c();

    let b_row: u32 = lx >> 1;     // 0..63
    let b_half: u32 = lx & 1;     // 0 -> words 0..1 (k=0..15), 1 -> words 2..3 (k=16..31)
    let n_row: u32 = n0 + b_row;
    let b_valid: u32 = if n_row < N { 1 } else { 0 };
    let w_row_base: u32 = q_off + n_row * q_words;
    let s_row_base: u32 = s_off + n_row * n_grps;
    let sb_base: u32 = b_row * 40 + b_half * 16;

    var g: u32 = 0;
    while g < n_grps {
        let k0: u32 = g << 5;
        // Load sA[32 x 32] from X[m0..m0+32, k0..k0+32]
        var it: u32 = 0;
        while it < 8 {
            let idx: u32 = it * 128 + lx;
            let r: u32 = idx >> 5;
            let c: u32 = idx & 31;
            let m_row: u32 = m0 + r;
            let xv: f32 = if m_row < M { X[m_row * K + k0 + c] } else { 0.0 };
            sA[r * 40 + c] = f16_from_f32(xv);
            it = it + 1;
        }

        // Load & dequant sB[64 x 32] from Q4_0 group g
        let s_idx: u32 = s_row_base + g;
        let pk_s: u32 = if b_valid != 0 { W_sc[s_idx >> 1] } else { 0 };
        let s_hi: u32 = s_idx & 1;
        let sc: f32 = if b_valid == 0 { 0.0 } else if s_hi != 0 { gpu_unpack_f16_hi(pk_s) } else { gpu_unpack_f16_lo(pk_s) };
        let wg_off: u32 = w_row_base + g * 4 + b_half * 2;
        let w0: u32 = if b_valid != 0 { W_q4[wg_off] } else { 0 };
        let w1: u32 = if b_valid != 0 { W_q4[wg_off + 1] } else { 0 };

        sB[sb_base + 0]  = f16_from_f32(gguf_q4_0_dequant(((w0 & 15) as i32) - 8, sc));
        sB[sb_base + 1]  = f16_from_f32(gguf_q4_0_dequant((((w0 >> 4) & 15) as i32) - 8, sc));
        sB[sb_base + 2]  = f16_from_f32(gguf_q4_0_dequant((((w0 >> 8) & 15) as i32) - 8, sc));
        sB[sb_base + 3]  = f16_from_f32(gguf_q4_0_dequant((((w0 >> 12) & 15) as i32) - 8, sc));
        sB[sb_base + 4]  = f16_from_f32(gguf_q4_0_dequant((((w0 >> 16) & 15) as i32) - 8, sc));
        sB[sb_base + 5]  = f16_from_f32(gguf_q4_0_dequant((((w0 >> 20) & 15) as i32) - 8, sc));
        sB[sb_base + 6]  = f16_from_f32(gguf_q4_0_dequant((((w0 >> 24) & 15) as i32) - 8, sc));
        sB[sb_base + 7]  = f16_from_f32(gguf_q4_0_dequant((((w0 >> 28) & 15) as i32) - 8, sc));
        sB[sb_base + 8]  = f16_from_f32(gguf_q4_0_dequant(((w1 & 15) as i32) - 8, sc));
        sB[sb_base + 9]  = f16_from_f32(gguf_q4_0_dequant((((w1 >> 4) & 15) as i32) - 8, sc));
        sB[sb_base + 10] = f16_from_f32(gguf_q4_0_dequant((((w1 >> 8) & 15) as i32) - 8, sc));
        sB[sb_base + 11] = f16_from_f32(gguf_q4_0_dequant((((w1 >> 12) & 15) as i32) - 8, sc));
        sB[sb_base + 12] = f16_from_f32(gguf_q4_0_dequant((((w1 >> 16) & 15) as i32) - 8, sc));
        sB[sb_base + 13] = f16_from_f32(gguf_q4_0_dequant((((w1 >> 20) & 15) as i32) - 8, sc));
        sB[sb_base + 14] = f16_from_f32(gguf_q4_0_dequant((((w1 >> 24) & 15) as i32) - 8, sc));
        sB[sb_base + 15] = f16_from_f32(gguf_q4_0_dequant((((w1 >> 28) & 15) as i32) - 8, sc));

        gpu_barrier();

        var a0: CoopMatA = coop_init_a();
        var a1: CoopMatA = coop_init_a();
        var bM: CoopMatB = coop_init_b();
        let wa: u32 = wm * 16 * 40;
        let wb0: u32 = (wn * 32) * 40;
        let wb1: u32 = (wn * 32 + 16) * 40;
        coop_load_a_row(a0, sA, wa + 0, 40);
        coop_load_a_row(a1, sA, wa + 16, 40);
        coop_load_b_col(bM, sB, wb0 + 0, 40);  c0 = coop_mma(a0, bM, c0);
        coop_load_b_col(bM, sB, wb0 + 16, 40); c0 = coop_mma(a1, bM, c0);
        coop_load_b_col(bM, sB, wb1 + 0, 40);  c1 = coop_mma(a0, bM, c1);
        coop_load_b_col(bM, sB, wb1 + 16, 40); c1 = coop_mma(a1, bM, c1);

        gpu_barrier();
        g = g + 1;
    }

    coop_store_c_row(c0, sO, wm * 16 * 68 + wn * 32, 68);
    coop_store_c_row(c1, sO, wm * 16 * 68 + wn * 32 + 16, 68);
    gpu_barrier();

    var oi: u32 = 0;
    while oi < 16 {
        let idx: u32 = oi * 128 + lx;
        let r: u32 = idx >> 6;
        let c: u32 = idx & 63;
        let m_row: u32 = m0 + r;
        let n_col: u32 = n0 + c;
        if m_row < M && n_col < N {
            let v: f32 = sO[r * 68 + c];
            let out_idx: u32 = m_row * N + n_col;
            Y[out_idx] = if add_res != 0 { Res[out_idx] + v } else { v };
        }
        oi = oi + 1;
    }
}

// 8d. Batched Prefill RoPE-K + Packed FP16 KV-Cache Write (zero cross-WG race!).
//     cfg = [layer, H, KV_H, d_h, max_seq]; bcfg = [B, pos0].
//     Dispatch: (KV_H, B, 1); wg_x = 64.
fn llama_prefill_kv_write_b(
    QKV_b: const f32[:],
    CosSin: const f32[:],
    cfg: const u32[:],        // [layer, H, KV_H, d_h, max_seq]
    bcfg: const u32[:],       // [B, pos0]
    K_cache: distinct u32[:],
    V_cache: distinct u32[:],
) {
    gpu_workgroup(64, 1, 1);
    let kvh: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let lx: u32 = gpu_lx();
    let layer: u32 = cfg[0];
    let H: u32 = cfg[1];
    let KV_H: u32 = cfg[2];
    let d_h: u32 = cfg[3];
    let max_seq: u32 = cfg[4];
    let B: u32 = bcfg[0];
    let pos0: u32 = bcfg[1];
    let half_d: u32 = d_h >> 1;
    if b >= B || lx >= half_d { return; }

    let pos: u32 = pos0 + b;
    let q_dim: u32 = H * d_h;
    let kv_dim: u32 = KV_H * d_h;
    let qkv_n: u32 = q_dim + 2 * kv_dim;
    let kv_dim2: u32 = KV_H * half_d;

    let c_val: f32 = CosSin[pos * d_h + lx];
    let s_val: f32 = CosSin[pos * d_h + half_d + lx];

    let k_src: u32 = b * qkv_n + q_dim + kvh * d_h;
    let k0: f32 = QKV_b[k_src + 2 * lx];
    let k1: f32 = QKV_b[k_src + 2 * lx + 1];
    let kr0: f32 = llama_rope_x0(k0, k1, c_val, s_val);
    let kr1: f32 = llama_rope_x1(k0, k1, c_val, s_val);

    let v_src: u32 = b * qkv_n + q_dim + kv_dim + kvh * d_h;
    let v0: f32 = QKV_b[v_src + 2 * lx];
    let v1: f32 = QKV_b[v_src + 2 * lx + 1];

    let k_layer_base: u32 = (layer * KV_H + kvh) * half_d * max_seq;
    let kv_layer_base: u32 = layer * max_seq * kv_dim2 + kvh * half_d;
    K_cache[k_layer_base + lx * max_seq + pos] = gpu_pack_f16(kr0, kr1);
    V_cache[kv_layer_base + pos * kv_dim2 + lx] = gpu_pack_f16(v0, v1);
}

// 8e. Batched Causal Online FlashAttention for Prefill (reads packed FP16 KV-cache).
//     cfg = [layer, H, KV_H, d_h, max_seq]; bcfg = [B, pos0].
//     Dispatch: (H, B, 1); wg_x = 256.
fn llama_prefill_attn_b(
    QKV_b: const f32[:],
    CosSin: const f32[:],
    cfg: const u32[:],        // [layer, H, KV_H, d_h, max_seq]
    bcfg: const u32[:],       // [B, pos0]
    K_cache_ro: const u32[:], // packed 2xF16
    V_cache_ro: const u32[:], // packed 2xF16
    Att_b: distinct f32[:],   // [B * H * d_h]
) {
    gpu_workgroup(256, 1, 1);
    var sQ: f32[128] = [0.0; 128];
    var sScore: f32[256] = [0.0; 256];
    var sWarp: f32[8] = [0.0; 8];
    var sVout: f32[256] = [0.0; 256];

    let h: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;

    let layer: u32 = cfg[0];
    let H: u32 = cfg[1];
    let KV_H: u32 = cfg[2];
    let d_h: u32 = cfg[3];
    let max_seq: u32 = cfg[4];
    let B: u32 = bcfg[0];
    let pos0: u32 = bcfg[1];
    if b >= B { return; }

    let pos: u32 = pos0 + b;
    let cur_len: u32 = pos + 1;
    let half_d: u32 = d_h >> 1;
    let q_dim: u32 = H * d_h;
    let kv_dim: u32 = KV_H * d_h;
    let qkv_n: u32 = q_dim + 2 * kv_dim;
    let kv_dim2: u32 = KV_H * half_d;
    let gqa_ratio: u32 = H / KV_H;
    let kvh: u32 = h / gqa_ratio;
    let kv_layer_base: u32 = layer * max_seq * kv_dim2 + kvh * half_d;
    let k_layer_base: u32 = (layer * KV_H + kvh) * half_d * max_seq;
    let inv_sqrt_d: f32 = 1.0 / sqrt(d_h as f32);

    if lx < half_d {
        let c_val: f32 = CosSin[pos * d_h + lx];
        let s_val: f32 = CosSin[pos * d_h + half_d + lx];
        let q_base: u32 = b * qkv_n + h * d_h;
        let q0: f32 = QKV_b[q_base + 2 * lx];
        let q1: f32 = QKV_b[q_base + 2 * lx + 1];
        sQ[2 * lx] = llama_rope_x0(q0, q1, c_val, s_val);
        sQ[2 * lx + 1] = llama_rope_x1(q0, q1, c_val, s_val);
    }
    gpu_barrier();

    let d_mask: u32 = d_h - 1;
    let d_idx: u32 = lx & d_mask;
    let d_hi: u32 = d_idx & 1;
    let grp: u32 = if d_h == 64 { lx >> 6 } else { lx >> 7 };
    let n_grp: u32 = if d_h == 64 { 4 } else { 2 };
    let vb0: u32 = kv_layer_base + (d_idx >> 1);
    var vacc: f32 = 0.0;
    var run_m: f32 = -64.0;
    var run_l: f32 = 0.0;
    var tile: u32 = 0;
    while tile < cur_len {
        let t_tok: u32 = tile + lx;
        let rem: u32 = cur_len - tile;
        let t_cnt: u32 = if rem > 256 { 256 } else { rem };
        var local_mx: f32 = -64.0;
        if lx < t_cnt {
            var dot: f32 = 0.0;
            let kb: u32 = k_layer_base + t_tok;
            var d2: u32 = 0;
            while d2 < half_d {
                let pk0: u32 = K_cache_ro[kb + d2 * max_seq];
                let pk1: u32 = K_cache_ro[kb + (d2 + 1) * max_seq];
                dot = dot + sQ[d2 * 2]     * gpu_unpack_f16_lo(pk0)
                          + sQ[d2 * 2 + 1] * gpu_unpack_f16_hi(pk0)
                          + sQ[d2 * 2 + 2] * gpu_unpack_f16_lo(pk1)
                          + sQ[d2 * 2 + 3] * gpu_unpack_f16_hi(pk1);
                d2 = d2 + 2;
            }
            let raw_sc: f32 = dot * inv_sqrt_d;
            let sc: f32 = if raw_sc < -64.0 { -64.0 } else if raw_sc > 64.0 { 64.0 } else { raw_sc };
            sScore[lx] = sc;
            local_mx = sc;
        }
        let wmx: f32 = gpu_subgroup_max(local_mx);
        gpu_barrier();
        if lane == 0 { sWarp[wy] = wmx; }
        gpu_barrier();

        let m01: f32 = if sWarp[1] > sWarp[0] { sWarp[1] } else { sWarp[0] };
        let m23: f32 = if sWarp[3] > sWarp[2] { sWarp[3] } else { sWarp[2] };
        let m45: f32 = if sWarp[5] > sWarp[4] { sWarp[5] } else { sWarp[4] };
        let m67: f32 = if sWarp[7] > sWarp[6] { sWarp[7] } else { sWarp[6] };
        let m03: f32 = if m23 > m01 { m23 } else { m01 };
        let m47: f32 = if m67 > m45 { m67 } else { m45 };
        let tile_mx: f32 = if m47 > m03 { m47 } else { m03 };
        let new_m: f32 = if tile == 0 { tile_mx } else if tile_mx > run_m { tile_mx } else { run_m };
        let alpha: f32 = if tile == 0 { 0.0 } else { exp(run_m - new_m) };

        var local_sum: f32 = 0.0;
        if lx < t_cnt {
            let e: f32 = exp(llama_softmax_shift(sScore[lx], new_m));
            sScore[lx] = e;
            local_sum = e;
        }
        let wsum: f32 = gpu_subgroup_add(local_sum);
        gpu_barrier();
        if lane == 0 { sWarp[wy] = wsum; }
        gpu_barrier();

        let tile_sum: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3]
                          + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7];

        vacc = vacc * alpha;
        var tp: u32 = grp;
        while tp < t_cnt {
            let t_abs: u32 = tile + tp;
            let pv: u32 = V_cache_ro[vb0 + t_abs * kv_dim2];
            let v_val: f32 = if d_hi != 0 { gpu_unpack_f16_hi(pv) } else { gpu_unpack_f16_lo(pv) };
            vacc = vacc + sScore[tp] * v_val;
            tp = tp + n_grp;
        }
        run_l = run_l * alpha + tile_sum;
        run_m = new_m;
        gpu_barrier();
        tile = tile + 256;
    }

    let inv_sum: f32 = 1.0 / (run_l + 1.0e-12);
    sVout[lx] = vacc;
    gpu_barrier();
    if lx < d_h {
        let acc: f32 = if d_h == 64 {
            (sVout[lx] + sVout[64 + lx] + sVout[128 + lx] + sVout[192 + lx]) * inv_sum
        } else {
            (sVout[lx] + sVout[128 + lx]) * inv_sum
        };
        Att_b[b * q_dim + h * d_h + lx] = acc;
    }
}

// 8f. Batched SwiGLU (f32): GU_b[B * 2 * H_ff] -> H_b[B * H_ff].
//     cfg = [H_ff]; bcfg = [B, pos0]. Dispatch: ((H_ff + 255) / 256, B, 1); wg_x = 256.
fn llama_swiglu_b(
    GU_b: const f32[:],
    cfg: const u32[:],     // [H_ff]
    bcfg: const u32[:],    // [B, pos0]
    H_b: distinct f32[:],
) {
    gpu_workgroup(256, 1, 1);
    let i: u32 = gpu_gid_x();
    let b: u32 = gpu_wg_y();
    let H_ff: u32 = cfg[0];
    let B: u32 = bcfg[0];
    if i >= H_ff || b >= B { return; }
    let base: u32 = b * (H_ff * 2);
    let gv: f32 = GU_b[base + i];
    let uv: f32 = GU_b[base + H_ff + i];
    H_b[b * H_ff + i] = (gv / (1.0 + exp(-gv))) * uv;
}

// 8g. Copy last token row (B - 1) from X_b[B * C] into X_out[C] for final RMSNorm + LM Head.
//     cfg = [C]; bcfg = [B, pos0]. Dispatch: ((C + 255) / 256, 1, 1); wg_x = 256.
fn llama_copy_last_row(
    X_b: const f32[:],
    cfg: const u32[:],      // [C]
    bcfg: const u32[:],     // [B, pos0]
    X_out: distinct f32[:],
) {
    gpu_workgroup(256, 1, 1);
    let c: u32 = gpu_gid_x();
    let C: u32 = cfg[0];
    let B: u32 = bcfg[0];
    if c >= C || B == 0 { return; }
    X_out[c] = X_b[(B - 1) * C + c];
}

// ============================================================================
// 9. Native On-Device GGML Q4_K & Q6_K Super-Block Kernels (Zero Repack to Q4_0!)
//    Q4_K (type 12): 144 B = 36 u32 per 256-weight super-block (exact raw GGUF bytes!)
//    Q6_K (type 14): 210 B padded +14B = 56 u32 (14 UVec4) per 256-weight super-block (bit-exact!)
// ============================================================================

// 9a. Native Q4_K Embedding Lookup (single token): E_q4k -> X_out[C].
//     cfg = [tok, C]. Dispatch: ((C + 127) / 128, 1, 1); wg_x = 128.
fn llama_embed_q4k(
    E_q4k: const u32[:],
    cfg: const u32[:],      // [tok, C]
    X_out: distinct f32[:],
) {
    gpu_workgroup(128, 1, 1);
    let c: u32 = gpu_gid_x();
    let tok: u32 = cfg[0];
    let C: u32 = cfg[1];
    if c >= C { return; }
    let n_sb: u32 = C >> 8;
    let sb: u32 = c >> 8;
    let rem: u32 = c & 255;
    let is: u32 = rem >> 5;
    let l: u32 = rem & 31;
    let sb_base: u32 = (tok * n_sb + sb) * 36;

    let w0: u32 = E_q4k[sb_base];
    let d: f32 = gpu_unpack_f16_lo(w0);
    let dmin: f32 = gpu_unpack_f16_hi(w0);
    let sc0: u32 = E_q4k[sb_base + 1];
    let sc1: u32 = E_q4k[sb_base + 2];
    let sc2: u32 = E_q4k[sb_base + 3];
    let j: u32 = is & 3;
    let jsh: u32 = j * 8;
    let b_s0: u32 = (sc0 >> jsh) & 255;
    let b_m0: u32 = (sc1 >> jsh) & 255;
    let b_hi: u32 = (sc2 >> jsh) & 255;
    let sc_u: u32 = if is < 4 { b_s0 & 63 } else { (b_hi & 15) | ((b_s0 >> 6) << 4) };
    let mn_u: u32 = if is < 4 { b_m0 & 63 } else { (b_hi >> 4) | ((b_m0 >> 6) << 4) };

    let chunk: u32 = is >> 1;
    let is_hi: u32 = is & 1;
    let qw: u32 = E_q4k[sb_base + 4 + chunk * 8 + (l >> 2)];
    let q_val: u32 = (qw >> ((l & 3) * 8 + is_hi * 4)) & 15;
    X_out[c] = d * (sc_u as f32) * (q_val as f32) - dmin * (mn_u as f32);
}

// 9b. Native Q4_K Batched Embedding Lookup: TokIds[0..B] -> X_b[B * C].
//     cfg = [C]; bcfg = [B, pos0]. Dispatch: ((C + 127) / 128, B, 1); wg_x = 128.
fn llama_embed_q4k_b(
    E_q4k: const u32[:],
    TokIds: const u32[:],
    cfg: const u32[:],      // [C]
    bcfg: const u32[:],     // [B, pos0]
    X_b: distinct f32[:],
) {
    gpu_workgroup(128, 1, 1);
    let c: u32 = gpu_gid_x();
    let b: u32 = gpu_wg_y();
    let C: u32 = cfg[0];
    let B: u32 = bcfg[0];
    if c >= C || b >= B { return; }
    let tok: u32 = TokIds[b];
    let n_sb: u32 = C >> 8;
    let sb: u32 = c >> 8;
    let rem: u32 = c & 255;
    let is: u32 = rem >> 5;
    let l: u32 = rem & 31;
    let sb_base: u32 = (tok * n_sb + sb) * 36;

    let w0: u32 = E_q4k[sb_base];
    let d: f32 = gpu_unpack_f16_lo(w0);
    let dmin: f32 = gpu_unpack_f16_hi(w0);
    let sc0: u32 = E_q4k[sb_base + 1];
    let sc1: u32 = E_q4k[sb_base + 2];
    let sc2: u32 = E_q4k[sb_base + 3];
    let j: u32 = is & 3;
    let jsh: u32 = j * 8;
    let b_s0: u32 = (sc0 >> jsh) & 255;
    let b_m0: u32 = (sc1 >> jsh) & 255;
    let b_hi: u32 = (sc2 >> jsh) & 255;
    let sc_u: u32 = if is < 4 { b_s0 & 63 } else { (b_hi & 15) | ((b_s0 >> 6) << 4) };
    let mn_u: u32 = if is < 4 { b_m0 & 63 } else { (b_hi >> 4) | ((b_m0 >> 6) << 4) };

    let chunk: u32 = is >> 1;
    let is_hi: u32 = is & 1;
    let qw: u32 = E_q4k[sb_base + 4 + chunk * 8 + (l >> 2)];
    let q_val: u32 = (qw >> ((l & 3) * 8 + is_hi * 4)) & 15;
    X_b[b * C + c] = d * (sc_u as f32) * (q_val as f32) - dmin * (mn_u as f32);
}

// 9c. Native Q6_K Embedding Lookup (single token): E_q6k -> X_out[C].
//     cfg = [tok, C]. Dispatch: ((C + 127) / 128, 1, 1); wg_x = 128.
fn llama_embed_q6k(
    E_q6k: const u32[:],
    cfg: const u32[:],      // [tok, C]
    X_out: distinct f32[:],
) {
    gpu_workgroup(128, 1, 1);
    let c: u32 = gpu_gid_x();
    let tok: u32 = cfg[0];
    let C: u32 = cfg[1];
    if c >= C { return; }
    let n_sb: u32 = C >> 8;
    let sb: u32 = c >> 8;
    let rem: u32 = c & 255;
    let hf: u32 = rem >> 7;
    let r128: u32 = rem & 127;
    let quad: u32 = r128 >> 5;
    let l: u32 = r128 & 31;
    let sb_base: u32 = (tok * n_sb + sb) * 56;

    let ql_b: u32 = hf * 64 + (quad & 1) * 32 + l;
    let ql_w: u32 = E_q6k[sb_base + (ql_b >> 2)];
    let ql_n: u32 = (ql_w >> ((ql_b & 3) * 8 + (quad >> 1) * 4)) & 15;

    let qh_b: u32 = hf * 32 + l;
    let qh_w: u32 = E_q6k[sb_base + 32 + (qh_b >> 2)];
    let qh_2: u32 = (qh_w >> ((qh_b & 3) * 8 + quad * 2)) & 3;
    let q6: i32 = ((ql_n | (qh_2 << 4)) as i32) - 32;

    let sc_idx: u32 = hf * 8 + quad * 2 + (l >> 4);
    let sc_w: u32 = E_q6k[sb_base + 48 + (sc_idx >> 2)];
    let sc_u: u32 = (sc_w >> ((sc_idx & 3) * 8)) & 255;
    let sc_i: i32 = if sc_u >= 128 { (sc_u as i32) - 256 } else { sc_u as i32 };
    let d: f32 = gpu_unpack_f16_lo(E_q6k[sb_base + 52]);
    X_out[c] = d * (sc_i as f32) * (q6 as f32);
}

// 9d. Native Q6_K Batched Embedding Lookup: TokIds[0..B] -> X_b[B * C].
//     cfg = [C]; bcfg = [B, pos0]. Dispatch: ((C + 127) / 128, B, 1); wg_x = 128.
fn llama_embed_q6k_b(
    E_q6k: const u32[:],
    TokIds: const u32[:],
    cfg: const u32[:],      // [C]
    bcfg: const u32[:],     // [B, pos0]
    X_b: distinct f32[:],
) {
    gpu_workgroup(128, 1, 1);
    let c: u32 = gpu_gid_x();
    let b: u32 = gpu_wg_y();
    let C: u32 = cfg[0];
    let B: u32 = bcfg[0];
    if c >= C || b >= B { return; }
    let tok: u32 = TokIds[b];
    let n_sb: u32 = C >> 8;
    let sb: u32 = c >> 8;
    let rem: u32 = c & 255;
    let hf: u32 = rem >> 7;
    let r128: u32 = rem & 127;
    let quad: u32 = r128 >> 5;
    let l: u32 = r128 & 31;
    let sb_base: u32 = (tok * n_sb + sb) * 56;

    let ql_b: u32 = hf * 64 + (quad & 1) * 32 + l;
    let ql_w: u32 = E_q6k[sb_base + (ql_b >> 2)];
    let ql_n: u32 = (ql_w >> ((ql_b & 3) * 8 + (quad >> 1) * 4)) & 15;

    let qh_b: u32 = hf * 32 + l;
    let qh_w: u32 = E_q6k[sb_base + 32 + (qh_b >> 2)];
    let qh_2: u32 = (qh_w >> ((qh_b & 3) * 8 + quad * 2)) & 3;
    let q6: i32 = ((ql_n | (qh_2 << 4)) as i32) - 32;

    let sc_idx: u32 = hf * 8 + quad * 2 + (l >> 4);
    let sc_w: u32 = E_q6k[sb_base + 48 + (sc_idx >> 2)];
    let sc_u: u32 = (sc_w >> ((sc_idx & 3) * 8)) & 255;
    let sc_i: i32 = if sc_u >= 128 { (sc_u as i32) - 256 } else { sc_u as i32 };
    let d: f32 = gpu_unpack_f16_lo(E_q6k[sb_base + 52]);
    X_b[b * C + c] = d * (sc_i as f32) * (q6 as f32);
}

// 9e. Native On-Device Q4_K Vectorized 128-bit UVec4 Hardware DP4A GEMV (8 rows/WG, 2 warps)!
//     36 u32/super-block = exact 9 UVec4/super-block (hdr=UVec4[0], qs=UVec4[1..8])!
//     cfg = [K, N, w_off, add_res, y_off]. Dispatch: ((N + 7) / 8, 1, 1); wg_x = 64.
fn llama_gemv_q4k_dp4a(
    X_q8: const UVec4[:],   // [n_grps * 2]
    X_db: const f32[:],     // [n_grps * 2] = (dx, -8.0 * dx * sum(q_x))
    W_q4k: const UVec4[:],  // 9 UVec4 / 256-weight super-block (exact raw GGUF bytes!)
    Res: const f32[:],
    cfg: const u32[:],      // [K, N, w_off, add_res, y_off]
    Y: distinct f32[:],
) {
    gpu_workgroup(64, 1, 1);
    let wg: u32 = gpu_wg_x();
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;

    let K: u32 = cfg[0];
    let N: u32 = cfg[1];
    let w_off: u32 = cfg[2] >> 2;
    let add_res: u32 = cfg[3];
    let y_off: u32 = cfg[4];

    let row0: u32 = wg * 8 + wy * 4;
    let row1: u32 = row0 + 1;
    let row2: u32 = row0 + 2;
    let row3: u32 = row0 + 3;
    let n_grps: u32 = K >> 5;
    let n_sb: u32 = K >> 8;
    let row_vecs: u32 = n_sb * 9;
    let r0_base: u32 = w_off + row0 * row_vecs;
    let r1_base: u32 = w_off + row1 * row_vecs;
    let r2_base: u32 = w_off + row2 * row_vecs;
    let r3_base: u32 = w_off + row3 * row_vecs;
    let mask: u32 = 252645135; // 0x0F0F0F0F

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;

    var g: u32 = lane;
    while g < n_grps {
        let sb: u32 = g >> 3;
        let is: u32 = g & 7;
        let j: u32 = is & 3;
        let jsh: u32 = j * 8;
        let chunk: u32 = is >> 1;
        let sh: u32 = (is & 1) * 4;
        let dx: f32 = X_db[g * 2];
        let bx: f32 = 0.125 * X_db[g * 2 + 1];
        let xq0: UVec4 = X_q8[g * 2];
        let xq1: UVec4 = X_q8[g * 2 + 1];
        let sb_o: u32 = sb * 9;
        let q_o0: u32 = sb_o + 1 + chunk * 2;
        let q_o1: u32 = q_o0 + 1;

        if row0 < N {
            let hdr: UVec4 = W_q4k[r0_base + sb_o];
            let ql: UVec4 = W_q4k[r0_base + q_o0];
            let qh: UVec4 = W_q4k[r0_base + q_o1];
            let bs: u32 = (hdr.y >> jsh) & 255; let bm: u32 = (hdr.z >> jsh) & 255; let bh: u32 = (hdr.w >> jsh) & 255;
            let sc_u: u32 = if is < 4 { bs & 63 } else { (bh & 15) | ((bs >> 6) << 4) };
            let mn_u: u32 = if is < 4 { bm & 63 } else { (bh >> 4) | ((bm >> 6) << 4) };
            let a0: u32 = (ql.x >> sh) & mask; let b0: u32 = (ql.y >> sh) & mask;
            let e0: u32 = (a0 & 255) | (((a0 >> 16) & 255) << 8) | ((b0 & 255) << 16) | (((b0 >> 16) & 255) << 24);
            let o0: u32 = ((a0 >> 8) & 255) | (((a0 >> 24) & 255) << 8) | (((b0 >> 8) & 255) << 16) | (((b0 >> 24) & 255) << 24);
            let a1: u32 = (ql.z >> sh) & mask; let b1: u32 = (ql.w >> sh) & mask;
            let e1: u32 = (a1 & 255) | (((a1 >> 16) & 255) << 8) | ((b1 & 255) << 16) | (((b1 >> 16) & 255) << 24);
            let o1: u32 = ((a1 >> 8) & 255) | (((a1 >> 24) & 255) << 8) | (((b1 >> 8) & 255) << 16) | (((b1 >> 24) & 255) << 24);
            let a2: u32 = (qh.x >> sh) & mask; let b2: u32 = (qh.y >> sh) & mask;
            let e2: u32 = (a2 & 255) | (((a2 >> 16) & 255) << 8) | ((b2 & 255) << 16) | (((b2 >> 16) & 255) << 24);
            let o2: u32 = ((a2 >> 8) & 255) | (((a2 >> 24) & 255) << 8) | (((b2 >> 8) & 255) << 16) | (((b2 >> 24) & 255) << 24);
            let a3: u32 = (qh.z >> sh) & mask; let b3: u32 = (qh.w >> sh) & mask;
            let e3: u32 = (a3 & 255) | (((a3 >> 16) & 255) << 8) | ((b3 & 255) << 16) | (((b3 >> 16) & 255) << 24);
            let o3: u32 = ((a3 >> 8) & 255) | (((a3 >> 24) & 255) << 8) | (((b3 >> 8) & 255) << 16) | (((b3 >> 24) & 255) << 24);
            let dt: i32 = gpu_dp4a(e0, xq0.x) + gpu_dp4a(o0, xq0.y) + gpu_dp4a(e1, xq0.z) + gpu_dp4a(o1, xq0.w)
                        + gpu_dp4a(e2, xq1.x) + gpu_dp4a(o2, xq1.y) + gpu_dp4a(e3, xq1.z) + gpu_dp4a(o3, xq1.w);
            acc0 = acc0 + (gpu_unpack_f16_lo(hdr.x) * (sc_u as f32)) * (dt as f32) * dx + (gpu_unpack_f16_hi(hdr.x) * (mn_u as f32)) * bx;
        }
        if row1 < N {
            let hdr: UVec4 = W_q4k[r1_base + sb_o];
            let ql: UVec4 = W_q4k[r1_base + q_o0];
            let qh: UVec4 = W_q4k[r1_base + q_o1];
            let bs: u32 = (hdr.y >> jsh) & 255; let bm: u32 = (hdr.z >> jsh) & 255; let bh: u32 = (hdr.w >> jsh) & 255;
            let sc_u: u32 = if is < 4 { bs & 63 } else { (bh & 15) | ((bs >> 6) << 4) };
            let mn_u: u32 = if is < 4 { bm & 63 } else { (bh >> 4) | ((bm >> 6) << 4) };
            let a0: u32 = (ql.x >> sh) & mask; let b0: u32 = (ql.y >> sh) & mask;
            let e0: u32 = (a0 & 255) | (((a0 >> 16) & 255) << 8) | ((b0 & 255) << 16) | (((b0 >> 16) & 255) << 24);
            let o0: u32 = ((a0 >> 8) & 255) | (((a0 >> 24) & 255) << 8) | (((b0 >> 8) & 255) << 16) | (((b0 >> 24) & 255) << 24);
            let a1: u32 = (ql.z >> sh) & mask; let b1: u32 = (ql.w >> sh) & mask;
            let e1: u32 = (a1 & 255) | (((a1 >> 16) & 255) << 8) | ((b1 & 255) << 16) | (((b1 >> 16) & 255) << 24);
            let o1: u32 = ((a1 >> 8) & 255) | (((a1 >> 24) & 255) << 8) | (((b1 >> 8) & 255) << 16) | (((b1 >> 24) & 255) << 24);
            let a2: u32 = (qh.x >> sh) & mask; let b2: u32 = (qh.y >> sh) & mask;
            let e2: u32 = (a2 & 255) | (((a2 >> 16) & 255) << 8) | ((b2 & 255) << 16) | (((b2 >> 16) & 255) << 24);
            let o2: u32 = ((a2 >> 8) & 255) | (((a2 >> 24) & 255) << 8) | (((b2 >> 8) & 255) << 16) | (((b2 >> 24) & 255) << 24);
            let a3: u32 = (qh.z >> sh) & mask; let b3: u32 = (qh.w >> sh) & mask;
            let e3: u32 = (a3 & 255) | (((a3 >> 16) & 255) << 8) | ((b3 & 255) << 16) | (((b3 >> 16) & 255) << 24);
            let o3: u32 = ((a3 >> 8) & 255) | (((a3 >> 24) & 255) << 8) | (((b3 >> 8) & 255) << 16) | (((b3 >> 24) & 255) << 24);
            let dt: i32 = gpu_dp4a(e0, xq0.x) + gpu_dp4a(o0, xq0.y) + gpu_dp4a(e1, xq0.z) + gpu_dp4a(o1, xq0.w)
                        + gpu_dp4a(e2, xq1.x) + gpu_dp4a(o2, xq1.y) + gpu_dp4a(e3, xq1.z) + gpu_dp4a(o3, xq1.w);
            acc1 = acc1 + (gpu_unpack_f16_lo(hdr.x) * (sc_u as f32)) * (dt as f32) * dx + (gpu_unpack_f16_hi(hdr.x) * (mn_u as f32)) * bx;
        }
        if row2 < N {
            let hdr: UVec4 = W_q4k[r2_base + sb_o];
            let ql: UVec4 = W_q4k[r2_base + q_o0];
            let qh: UVec4 = W_q4k[r2_base + q_o1];
            let bs: u32 = (hdr.y >> jsh) & 255; let bm: u32 = (hdr.z >> jsh) & 255; let bh: u32 = (hdr.w >> jsh) & 255;
            let sc_u: u32 = if is < 4 { bs & 63 } else { (bh & 15) | ((bs >> 6) << 4) };
            let mn_u: u32 = if is < 4 { bm & 63 } else { (bh >> 4) | ((bm >> 6) << 4) };
            let a0: u32 = (ql.x >> sh) & mask; let b0: u32 = (ql.y >> sh) & mask;
            let e0: u32 = (a0 & 255) | (((a0 >> 16) & 255) << 8) | ((b0 & 255) << 16) | (((b0 >> 16) & 255) << 24);
            let o0: u32 = ((a0 >> 8) & 255) | (((a0 >> 24) & 255) << 8) | (((b0 >> 8) & 255) << 16) | (((b0 >> 24) & 255) << 24);
            let a1: u32 = (ql.z >> sh) & mask; let b1: u32 = (ql.w >> sh) & mask;
            let e1: u32 = (a1 & 255) | (((a1 >> 16) & 255) << 8) | ((b1 & 255) << 16) | (((b1 >> 16) & 255) << 24);
            let o1: u32 = ((a1 >> 8) & 255) | (((a1 >> 24) & 255) << 8) | (((b1 >> 8) & 255) << 16) | (((b1 >> 24) & 255) << 24);
            let a2: u32 = (qh.x >> sh) & mask; let b2: u32 = (qh.y >> sh) & mask;
            let e2: u32 = (a2 & 255) | (((a2 >> 16) & 255) << 8) | ((b2 & 255) << 16) | (((b2 >> 16) & 255) << 24);
            let o2: u32 = ((a2 >> 8) & 255) | (((a2 >> 24) & 255) << 8) | (((b2 >> 8) & 255) << 16) | (((b2 >> 24) & 255) << 24);
            let a3: u32 = (qh.z >> sh) & mask; let b3: u32 = (qh.w >> sh) & mask;
            let e3: u32 = (a3 & 255) | (((a3 >> 16) & 255) << 8) | ((b3 & 255) << 16) | (((b3 >> 16) & 255) << 24);
            let o3: u32 = ((a3 >> 8) & 255) | (((a3 >> 24) & 255) << 8) | (((b3 >> 8) & 255) << 16) | (((b3 >> 24) & 255) << 24);
            let dt: i32 = gpu_dp4a(e0, xq0.x) + gpu_dp4a(o0, xq0.y) + gpu_dp4a(e1, xq0.z) + gpu_dp4a(o1, xq0.w)
                        + gpu_dp4a(e2, xq1.x) + gpu_dp4a(o2, xq1.y) + gpu_dp4a(e3, xq1.z) + gpu_dp4a(o3, xq1.w);
            acc2 = acc2 + (gpu_unpack_f16_lo(hdr.x) * (sc_u as f32)) * (dt as f32) * dx + (gpu_unpack_f16_hi(hdr.x) * (mn_u as f32)) * bx;
        }
        if row3 < N {
            let hdr: UVec4 = W_q4k[r3_base + sb_o];
            let ql: UVec4 = W_q4k[r3_base + q_o0];
            let qh: UVec4 = W_q4k[r3_base + q_o1];
            let bs: u32 = (hdr.y >> jsh) & 255; let bm: u32 = (hdr.z >> jsh) & 255; let bh: u32 = (hdr.w >> jsh) & 255;
            let sc_u: u32 = if is < 4 { bs & 63 } else { (bh & 15) | ((bs >> 6) << 4) };
            let mn_u: u32 = if is < 4 { bm & 63 } else { (bh >> 4) | ((bm >> 6) << 4) };
            let a0: u32 = (ql.x >> sh) & mask; let b0: u32 = (ql.y >> sh) & mask;
            let e0: u32 = (a0 & 255) | (((a0 >> 16) & 255) << 8) | ((b0 & 255) << 16) | (((b0 >> 16) & 255) << 24);
            let o0: u32 = ((a0 >> 8) & 255) | (((a0 >> 24) & 255) << 8) | (((b0 >> 8) & 255) << 16) | (((b0 >> 24) & 255) << 24);
            let a1: u32 = (ql.z >> sh) & mask; let b1: u32 = (ql.w >> sh) & mask;
            let e1: u32 = (a1 & 255) | (((a1 >> 16) & 255) << 8) | ((b1 & 255) << 16) | (((b1 >> 16) & 255) << 24);
            let o1: u32 = ((a1 >> 8) & 255) | (((a1 >> 24) & 255) << 8) | (((b1 >> 8) & 255) << 16) | (((b1 >> 24) & 255) << 24);
            let a2: u32 = (qh.x >> sh) & mask; let b2: u32 = (qh.y >> sh) & mask;
            let e2: u32 = (a2 & 255) | (((a2 >> 16) & 255) << 8) | ((b2 & 255) << 16) | (((b2 >> 16) & 255) << 24);
            let o2: u32 = ((a2 >> 8) & 255) | (((a2 >> 24) & 255) << 8) | (((b2 >> 8) & 255) << 16) | (((b2 >> 24) & 255) << 24);
            let a3: u32 = (qh.z >> sh) & mask; let b3: u32 = (qh.w >> sh) & mask;
            let e3: u32 = (a3 & 255) | (((a3 >> 16) & 255) << 8) | ((b3 & 255) << 16) | (((b3 >> 16) & 255) << 24);
            let o3: u32 = ((a3 >> 8) & 255) | (((a3 >> 24) & 255) << 8) | (((b3 >> 8) & 255) << 16) | (((b3 >> 24) & 255) << 24);
            let dt: i32 = gpu_dp4a(e0, xq0.x) + gpu_dp4a(o0, xq0.y) + gpu_dp4a(e1, xq0.z) + gpu_dp4a(o1, xq0.w)
                        + gpu_dp4a(e2, xq1.x) + gpu_dp4a(o2, xq1.y) + gpu_dp4a(e3, xq1.z) + gpu_dp4a(o3, xq1.w);
            acc3 = acc3 + (gpu_unpack_f16_lo(hdr.x) * (sc_u as f32)) * (dt as f32) * dx + (gpu_unpack_f16_hi(hdr.x) * (mn_u as f32)) * bx;
        }
        g = g + 32;
    }

    let s0: f32 = gpu_subgroup_add(acc0);
    let s1: f32 = gpu_subgroup_add(acc1);
    let s2: f32 = gpu_subgroup_add(acc2);
    let s3: f32 = gpu_subgroup_add(acc3);
    if lane == 0 {
        if row0 < N { let i0: u32 = y_off + row0; Y[i0] = if add_res != 0 { Res[i0] + s0 } else { s0 }; }
        if row1 < N { let i1: u32 = y_off + row1; Y[i1] = if add_res != 0 { Res[i1] + s1 } else { s1 }; }
        if row2 < N { let i2: u32 = y_off + row2; Y[i2] = if add_res != 0 { Res[i2] + s2 } else { s2 }; }
        if row3 < N { let i3: u32 = y_off + row3; Y[i3] = if add_res != 0 { Res[i3] + s3 } else { s3 }; }
    }
}

// 9f. Native On-Device Q6_K Vectorized 128-bit UVec4 Hardware DP4A GEMV (8 rows/WG, 2 warps)!
//     56 u32/super-block = exact 14 UVec4/super-block (ql=0..7, qh=8..11, scales=12, d=13)!
//     Uses SWAR ((q + 0x60606060) ^ 0x80808080) to convert 4x u6 [0..63] -> 4x signed i8 [-32..31]!
//     cfg = [K, N, w_off, add_res, y_off]. Dispatch: ((N + 7) / 8, 1, 1); wg_x = 64.
fn llama_gemv_q6k_dp4a(
    X_q8: const UVec4[:],   // [n_grps * 2]
    X_db: const f32[:],     // [n_grps * 2]
    W_q6k: const UVec4[:],  // 14 UVec4 / 256-weight super-block
    Res: const f32[:],
    cfg: const u32[:],      // [K, N, w_off, add_res, y_off]
    Y: distinct f32[:],
) {
    gpu_workgroup(64, 1, 1);
    let wg: u32 = gpu_wg_x();
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;

    let K: u32 = cfg[0];
    let N: u32 = cfg[1];
    let w_off: u32 = cfg[2] >> 2;
    let add_res: u32 = cfg[3];
    let y_off: u32 = cfg[4];

    let row0: u32 = wg * 8 + wy * 4;
    let row1: u32 = row0 + 1;
    let row2: u32 = row0 + 2;
    let row3: u32 = row0 + 3;
    let n_grps: u32 = K >> 5;
    let n_sb: u32 = K >> 8;
    let row_vecs: u32 = n_sb * 14;
    let r0_base: u32 = w_off + row0 * row_vecs;
    let r1_base: u32 = w_off + row1 * row_vecs;
    let r2_base: u32 = w_off + row2 * row_vecs;
    let r3_base: u32 = w_off + row3 * row_vecs;
    let m4: u32 = 252645135;   // 0x0F0F0F0F
    let m2: u32 = 50529027;    // 0x03030303
    let c60: u32 = 1616928864; // 0x60606060
    let c80: u32 = 2155905152; // 0x80808080

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;

    var g: u32 = lane;
    while g < n_grps {
        let sb: u32 = g >> 3;
        let g8: u32 = g & 7;
        let hf: u32 = g8 >> 2;
        let quad: u32 = g8 & 3;
        let ql_v: u32 = hf * 4 + (quad & 1) * 2;
        let ql_sh: u32 = (quad >> 1) * 4;
        let qh_v: u32 = 8 + hf * 2;
        let qh_sh: u32 = quad * 2;
        let sc_lane: u32 = (hf * 8 + quad * 2) >> 2; // 0..3 -> x,y,z,w of scales UVec4!
        let sc_sh: u32 = ((hf * 8 + quad * 2) & 3) * 8;
        let dx: f32 = X_db[g * 2];
        let xq0: UVec4 = X_q8[g * 2];
        let xq1: UVec4 = X_q8[g * 2 + 1];
        let sb_o: u32 = sb * 14;

        if row0 < N {
            let sbb: u32 = r0_base + sb_o;
            let d: f32 = gpu_unpack_f16_lo(W_q6k[sbb + 13].x);
            let scv: UVec4 = W_q6k[sbb + 12];
            let sc_w: u32 = if sc_lane == 0 { scv.x } else if sc_lane == 1 { scv.y } else if sc_lane == 2 { scv.z } else { scv.w };
            let slo_u: u32 = (sc_w >> sc_sh) & 255; let shi_u: u32 = (sc_w >> (sc_sh + 8)) & 255;
            let slo: i32 = if slo_u >= 128 { (slo_u as i32) - 256 } else { slo_u as i32 };
            let shi: i32 = if shi_u >= 128 { (shi_u as i32) - 256 } else { shi_u as i32 };
            let ql0: UVec4 = W_q6k[sbb + ql_v];     let ql1: UVec4 = W_q6k[sbb + ql_v + 1];
            let qh0: UVec4 = W_q6k[sbb + qh_v];     let qh1: UVec4 = W_q6k[sbb + qh_v + 1];
            let a0: u32 = ((((ql0.x >> ql_sh) & m4) | (((qh0.x >> qh_sh) & m2) << 4)) + c60) ^ c80;
            let b0: u32 = ((((ql0.y >> ql_sh) & m4) | (((qh0.y >> qh_sh) & m2) << 4)) + c60) ^ c80;
            let e0: u32 = (a0 & 255) | (((a0 >> 16) & 255) << 8) | ((b0 & 255) << 16) | (((b0 >> 16) & 255) << 24);
            let o0: u32 = ((a0 >> 8) & 255) | (((a0 >> 24) & 255) << 8) | (((b0 >> 8) & 255) << 16) | (((b0 >> 24) & 255) << 24);
            let a1: u32 = ((((ql0.z >> ql_sh) & m4) | (((qh0.z >> qh_sh) & m2) << 4)) + c60) ^ c80;
            let b1: u32 = ((((ql0.w >> ql_sh) & m4) | (((qh0.w >> qh_sh) & m2) << 4)) + c60) ^ c80;
            let e1: u32 = (a1 & 255) | (((a1 >> 16) & 255) << 8) | ((b1 & 255) << 16) | (((b1 >> 16) & 255) << 24);
            let o1: u32 = ((a1 >> 8) & 255) | (((a1 >> 24) & 255) << 8) | (((b1 >> 8) & 255) << 16) | (((b1 >> 24) & 255) << 24);
            let dot_lo: i32 = gpu_dp4a(e0, xq0.x) + gpu_dp4a(o0, xq0.y) + gpu_dp4a(e1, xq0.z) + gpu_dp4a(o1, xq0.w);
            let a2: u32 = ((((ql1.x >> ql_sh) & m4) | (((qh1.x >> qh_sh) & m2) << 4)) + c60) ^ c80;
            let b2: u32 = ((((ql1.y >> ql_sh) & m4) | (((qh1.y >> qh_sh) & m2) << 4)) + c60) ^ c80;
            let e2: u32 = (a2 & 255) | (((a2 >> 16) & 255) << 8) | ((b2 & 255) << 16) | (((b2 >> 16) & 255) << 24);
            let o2: u32 = ((a2 >> 8) & 255) | (((a2 >> 24) & 255) << 8) | (((b2 >> 8) & 255) << 16) | (((b2 >> 24) & 255) << 24);
            let a3: u32 = ((((ql1.z >> ql_sh) & m4) | (((qh1.z >> qh_sh) & m2) << 4)) + c60) ^ c80;
            let b3: u32 = ((((ql1.w >> ql_sh) & m4) | (((qh1.w >> qh_sh) & m2) << 4)) + c60) ^ c80;
            let e3: u32 = (a3 & 255) | (((a3 >> 16) & 255) << 8) | ((b3 & 255) << 16) | (((b3 >> 16) & 255) << 24);
            let o3: u32 = ((a3 >> 8) & 255) | (((a3 >> 24) & 255) << 8) | (((b3 >> 8) & 255) << 16) | (((b3 >> 24) & 255) << 24);
            let dot_hi: i32 = gpu_dp4a(e2, xq1.x) + gpu_dp4a(o2, xq1.y) + gpu_dp4a(e3, xq1.z) + gpu_dp4a(o3, xq1.w);
            acc0 = acc0 + d * dx * ((dot_lo as f32) * (slo as f32) + (dot_hi as f32) * (shi as f32));
        }
        if row1 < N {
            let sbb: u32 = r1_base + sb_o;
            let d: f32 = gpu_unpack_f16_lo(W_q6k[sbb + 13].x);
            let scv: UVec4 = W_q6k[sbb + 12];
            let sc_w: u32 = if sc_lane == 0 { scv.x } else if sc_lane == 1 { scv.y } else if sc_lane == 2 { scv.z } else { scv.w };
            let slo_u: u32 = (sc_w >> sc_sh) & 255; let shi_u: u32 = (sc_w >> (sc_sh + 8)) & 255;
            let slo: i32 = if slo_u >= 128 { (slo_u as i32) - 256 } else { slo_u as i32 };
            let shi: i32 = if shi_u >= 128 { (shi_u as i32) - 256 } else { shi_u as i32 };
            let ql0: UVec4 = W_q6k[sbb + ql_v];     let ql1: UVec4 = W_q6k[sbb + ql_v + 1];
            let qh0: UVec4 = W_q6k[sbb + qh_v];     let qh1: UVec4 = W_q6k[sbb + qh_v + 1];
            let a0: u32 = ((((ql0.x >> ql_sh) & m4) | (((qh0.x >> qh_sh) & m2) << 4)) + c60) ^ c80;
            let b0: u32 = ((((ql0.y >> ql_sh) & m4) | (((qh0.y >> qh_sh) & m2) << 4)) + c60) ^ c80;
            let e0: u32 = (a0 & 255) | (((a0 >> 16) & 255) << 8) | ((b0 & 255) << 16) | (((b0 >> 16) & 255) << 24);
            let o0: u32 = ((a0 >> 8) & 255) | (((a0 >> 24) & 255) << 8) | (((b0 >> 8) & 255) << 16) | (((b0 >> 24) & 255) << 24);
            let a1: u32 = ((((ql0.z >> ql_sh) & m4) | (((qh0.z >> qh_sh) & m2) << 4)) + c60) ^ c80;
            let b1: u32 = ((((ql0.w >> ql_sh) & m4) | (((qh0.w >> qh_sh) & m2) << 4)) + c60) ^ c80;
            let e1: u32 = (a1 & 255) | (((a1 >> 16) & 255) << 8) | ((b1 & 255) << 16) | (((b1 >> 16) & 255) << 24);
            let o1: u32 = ((a1 >> 8) & 255) | (((a1 >> 24) & 255) << 8) | (((b1 >> 8) & 255) << 16) | (((b1 >> 24) & 255) << 24);
            let dot_lo: i32 = gpu_dp4a(e0, xq0.x) + gpu_dp4a(o0, xq0.y) + gpu_dp4a(e1, xq0.z) + gpu_dp4a(o1, xq0.w);
            let a2: u32 = ((((ql1.x >> ql_sh) & m4) | (((qh1.x >> qh_sh) & m2) << 4)) + c60) ^ c80;
            let b2: u32 = ((((ql1.y >> ql_sh) & m4) | (((qh1.y >> qh_sh) & m2) << 4)) + c60) ^ c80;
            let e2: u32 = (a2 & 255) | (((a2 >> 16) & 255) << 8) | ((b2 & 255) << 16) | (((b2 >> 16) & 255) << 24);
            let o2: u32 = ((a2 >> 8) & 255) | (((a2 >> 24) & 255) << 8) | (((b2 >> 8) & 255) << 16) | (((b2 >> 24) & 255) << 24);
            let a3: u32 = ((((ql1.z >> ql_sh) & m4) | (((qh1.z >> qh_sh) & m2) << 4)) + c60) ^ c80;
            let b3: u32 = ((((ql1.w >> ql_sh) & m4) | (((qh1.w >> qh_sh) & m2) << 4)) + c60) ^ c80;
            let e3: u32 = (a3 & 255) | (((a3 >> 16) & 255) << 8) | ((b3 & 255) << 16) | (((b3 >> 16) & 255) << 24);
            let o3: u32 = ((a3 >> 8) & 255) | (((a3 >> 24) & 255) << 8) | (((b3 >> 8) & 255) << 16) | (((b3 >> 24) & 255) << 24);
            let dot_hi: i32 = gpu_dp4a(e2, xq1.x) + gpu_dp4a(o2, xq1.y) + gpu_dp4a(e3, xq1.z) + gpu_dp4a(o3, xq1.w);
            acc1 = acc1 + d * dx * ((dot_lo as f32) * (slo as f32) + (dot_hi as f32) * (shi as f32));
        }
        if row2 < N {
            let sbb: u32 = r2_base + sb_o;
            let d: f32 = gpu_unpack_f16_lo(W_q6k[sbb + 13].x);
            let scv: UVec4 = W_q6k[sbb + 12];
            let sc_w: u32 = if sc_lane == 0 { scv.x } else if sc_lane == 1 { scv.y } else if sc_lane == 2 { scv.z } else { scv.w };
            let slo_u: u32 = (sc_w >> sc_sh) & 255; let shi_u: u32 = (sc_w >> (sc_sh + 8)) & 255;
            let slo: i32 = if slo_u >= 128 { (slo_u as i32) - 256 } else { slo_u as i32 };
            let shi: i32 = if shi_u >= 128 { (shi_u as i32) - 256 } else { shi_u as i32 };
            let ql0: UVec4 = W_q6k[sbb + ql_v];     let ql1: UVec4 = W_q6k[sbb + ql_v + 1];
            let qh0: UVec4 = W_q6k[sbb + qh_v];     let qh1: UVec4 = W_q6k[sbb + qh_v + 1];
            let a0: u32 = ((((ql0.x >> ql_sh) & m4) | (((qh0.x >> qh_sh) & m2) << 4)) + c60) ^ c80;
            let b0: u32 = ((((ql0.y >> ql_sh) & m4) | (((qh0.y >> qh_sh) & m2) << 4)) + c60) ^ c80;
            let e0: u32 = (a0 & 255) | (((a0 >> 16) & 255) << 8) | ((b0 & 255) << 16) | (((b0 >> 16) & 255) << 24);
            let o0: u32 = ((a0 >> 8) & 255) | (((a0 >> 24) & 255) << 8) | (((b0 >> 8) & 255) << 16) | (((b0 >> 24) & 255) << 24);
            let a1: u32 = ((((ql0.z >> ql_sh) & m4) | (((qh0.z >> qh_sh) & m2) << 4)) + c60) ^ c80;
            let b1: u32 = ((((ql0.w >> ql_sh) & m4) | (((qh0.w >> qh_sh) & m2) << 4)) + c60) ^ c80;
            let e1: u32 = (a1 & 255) | (((a1 >> 16) & 255) << 8) | ((b1 & 255) << 16) | (((b1 >> 16) & 255) << 24);
            let o1: u32 = ((a1 >> 8) & 255) | (((a1 >> 24) & 255) << 8) | (((b1 >> 8) & 255) << 16) | (((b1 >> 24) & 255) << 24);
            let dot_lo: i32 = gpu_dp4a(e0, xq0.x) + gpu_dp4a(o0, xq0.y) + gpu_dp4a(e1, xq0.z) + gpu_dp4a(o1, xq0.w);
            let a2: u32 = ((((ql1.x >> ql_sh) & m4) | (((qh1.x >> qh_sh) & m2) << 4)) + c60) ^ c80;
            let b2: u32 = ((((ql1.y >> ql_sh) & m4) | (((qh1.y >> qh_sh) & m2) << 4)) + c60) ^ c80;
            let e2: u32 = (a2 & 255) | (((a2 >> 16) & 255) << 8) | ((b2 & 255) << 16) | (((b2 >> 16) & 255) << 24);
            let o2: u32 = ((a2 >> 8) & 255) | (((a2 >> 24) & 255) << 8) | (((b2 >> 8) & 255) << 16) | (((b2 >> 24) & 255) << 24);
            let a3: u32 = ((((ql1.z >> ql_sh) & m4) | (((qh1.z >> qh_sh) & m2) << 4)) + c60) ^ c80;
            let b3: u32 = ((((ql1.w >> ql_sh) & m4) | (((qh1.w >> qh_sh) & m2) << 4)) + c60) ^ c80;
            let e3: u32 = (a3 & 255) | (((a3 >> 16) & 255) << 8) | ((b3 & 255) << 16) | (((b3 >> 16) & 255) << 24);
            let o3: u32 = ((a3 >> 8) & 255) | (((a3 >> 24) & 255) << 8) | (((b3 >> 8) & 255) << 16) | (((b3 >> 24) & 255) << 24);
            let dot_hi: i32 = gpu_dp4a(e2, xq1.x) + gpu_dp4a(o2, xq1.y) + gpu_dp4a(e3, xq1.z) + gpu_dp4a(o3, xq1.w);
            acc2 = acc2 + d * dx * ((dot_lo as f32) * (slo as f32) + (dot_hi as f32) * (shi as f32));
        }
        if row3 < N {
            let sbb: u32 = r3_base + sb_o;
            let d: f32 = gpu_unpack_f16_lo(W_q6k[sbb + 13].x);
            let scv: UVec4 = W_q6k[sbb + 12];
            let sc_w: u32 = if sc_lane == 0 { scv.x } else if sc_lane == 1 { scv.y } else if sc_lane == 2 { scv.z } else { scv.w };
            let slo_u: u32 = (sc_w >> sc_sh) & 255; let shi_u: u32 = (sc_w >> (sc_sh + 8)) & 255;
            let slo: i32 = if slo_u >= 128 { (slo_u as i32) - 256 } else { slo_u as i32 };
            let shi: i32 = if shi_u >= 128 { (shi_u as i32) - 256 } else { shi_u as i32 };
            let ql0: UVec4 = W_q6k[sbb + ql_v];     let ql1: UVec4 = W_q6k[sbb + ql_v + 1];
            let qh0: UVec4 = W_q6k[sbb + qh_v];     let qh1: UVec4 = W_q6k[sbb + qh_v + 1];
            let a0: u32 = ((((ql0.x >> ql_sh) & m4) | (((qh0.x >> qh_sh) & m2) << 4)) + c60) ^ c80;
            let b0: u32 = ((((ql0.y >> ql_sh) & m4) | (((qh0.y >> qh_sh) & m2) << 4)) + c60) ^ c80;
            let e0: u32 = (a0 & 255) | (((a0 >> 16) & 255) << 8) | ((b0 & 255) << 16) | (((b0 >> 16) & 255) << 24);
            let o0: u32 = ((a0 >> 8) & 255) | (((a0 >> 24) & 255) << 8) | (((b0 >> 8) & 255) << 16) | (((b0 >> 24) & 255) << 24);
            let a1: u32 = ((((ql0.z >> ql_sh) & m4) | (((qh0.z >> qh_sh) & m2) << 4)) + c60) ^ c80;
            let b1: u32 = ((((ql0.w >> ql_sh) & m4) | (((qh0.w >> qh_sh) & m2) << 4)) + c60) ^ c80;
            let e1: u32 = (a1 & 255) | (((a1 >> 16) & 255) << 8) | ((b1 & 255) << 16) | (((b1 >> 16) & 255) << 24);
            let o1: u32 = ((a1 >> 8) & 255) | (((a1 >> 24) & 255) << 8) | (((b1 >> 8) & 255) << 16) | (((b1 >> 24) & 255) << 24);
            let dot_lo: i32 = gpu_dp4a(e0, xq0.x) + gpu_dp4a(o0, xq0.y) + gpu_dp4a(e1, xq0.z) + gpu_dp4a(o1, xq0.w);
            let a2: u32 = ((((ql1.x >> ql_sh) & m4) | (((qh1.x >> qh_sh) & m2) << 4)) + c60) ^ c80;
            let b2: u32 = ((((ql1.y >> ql_sh) & m4) | (((qh1.y >> qh_sh) & m2) << 4)) + c60) ^ c80;
            let e2: u32 = (a2 & 255) | (((a2 >> 16) & 255) << 8) | ((b2 & 255) << 16) | (((b2 >> 16) & 255) << 24);
            let o2: u32 = ((a2 >> 8) & 255) | (((a2 >> 24) & 255) << 8) | (((b2 >> 8) & 255) << 16) | (((b2 >> 24) & 255) << 24);
            let a3: u32 = ((((ql1.z >> ql_sh) & m4) | (((qh1.z >> qh_sh) & m2) << 4)) + c60) ^ c80;
            let b3: u32 = ((((ql1.w >> ql_sh) & m4) | (((qh1.w >> qh_sh) & m2) << 4)) + c60) ^ c80;
            let e3: u32 = (a3 & 255) | (((a3 >> 16) & 255) << 8) | ((b3 & 255) << 16) | (((b3 >> 16) & 255) << 24);
            let o3: u32 = ((a3 >> 8) & 255) | (((a3 >> 24) & 255) << 8) | (((b3 >> 8) & 255) << 16) | (((b3 >> 24) & 255) << 24);
            let dot_hi: i32 = gpu_dp4a(e2, xq1.x) + gpu_dp4a(o2, xq1.y) + gpu_dp4a(e3, xq1.z) + gpu_dp4a(o3, xq1.w);
            acc3 = acc3 + d * dx * ((dot_lo as f32) * (slo as f32) + (dot_hi as f32) * (shi as f32));
        }
        g = g + 32;
    }

    let s0: f32 = gpu_subgroup_add(acc0);
    let s1: f32 = gpu_subgroup_add(acc1);
    let s2: f32 = gpu_subgroup_add(acc2);
    let s3: f32 = gpu_subgroup_add(acc3);
    if lane == 0 {
        if row0 < N { let i0: u32 = y_off + row0; Y[i0] = if add_res != 0 { Res[i0] + s0 } else { s0 }; }
        if row1 < N { let i1: u32 = y_off + row1; Y[i1] = if add_res != 0 { Res[i1] + s1 } else { s1 }; }
        if row2 < N { let i2: u32 = y_off + row2; Y[i2] = if add_res != 0 { Res[i2] + s2 } else { s2 }; }
        if row3 < N { let i3: u32 = y_off + row3; Y[i3] = if add_res != 0 { Res[i3] + s3 } else { s3 }; }
    }
}

// 9g. VK_KHR_cooperative_matrix Tensor-Core Native Q4_K GEMM (Tile 32x64x32, 4 warps)!
//     cfg = [K, N, w_off, add_res, y_off, y_stride]; bcfg = [M, pos0].
//     Dispatch: ((N + 63) / 64, (M + 31) / 32, 1); wg_x = 128.
fn llama_gemm_q4k_coop(
    X: const f32[:],
    W_q4k: const u32[:],
    Res: const f32[:],
    cfg: const u32[:],      // [K, N, w_off, add_res, y_off, y_stride]
    bcfg: const u32[:],     // [M, pos0]
    Y: distinct f32[:],
) {
    gpu_workgroup(128, 1, 1);
    var sA: F16[1280] = [f16_from_f32(0.0); 1280];
    var sB: F16[2560] = [f16_from_f32(0.0); 2560];
    var sO: f32[2176] = [0.0; 2176];

    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let wm: u32 = wy >> 1;
    let wn: u32 = wy & 1;

    let K: u32 = cfg[0];
    let N: u32 = cfg[1];
    let w_off: u32 = cfg[2];
    let add_res: u32 = cfg[3];
    let y_off: u32 = cfg[4];
    let y_stride: u32 = cfg[5];
    let M: u32 = bcfg[0];

    let n0: u32 = gpu_wg_x() * 64;
    let m0: u32 = gpu_wg_y() * 32;
    let n_grps: u32 = K >> 5;
    let n_sb: u32 = K >> 8;

    var c0: CoopMatC = coop_zero_c();
    var c1: CoopMatC = coop_zero_c();

    let b_row: u32 = lx >> 1;
    let b_half: u32 = lx & 1;
    let n_row: u32 = n0 + b_row;
    let b_valid: u32 = if n_row < N { 1 } else { 0 };
    let r_base: u32 = w_off + n_row * (n_sb * 36);
    let sb_base_sm: u32 = b_row * 40 + b_half * 16;

    var g: u32 = 0;
    while g < n_grps {
        let k0: u32 = g << 5;
        var it: u32 = 0;
        while it < 8 {
            let idx: u32 = it * 128 + lx;
            let r: u32 = idx >> 5;
            let c: u32 = idx & 31;
            let m_row: u32 = m0 + r;
            let xv: f32 = if m_row < M { X[m_row * K + k0 + c] } else { 0.0 };
            sA[r * 40 + c] = f16_from_f32(xv);
            it = it + 1;
        }

        let sb: u32 = g >> 3;
        let is: u32 = g & 7;
        let j: u32 = is & 3;
        let jsh: u32 = j * 8;
        let chunk: u32 = is >> 1;
        let sh: u32 = (is & 1) * 4;
        let sbb: u32 = r_base + sb * 36;
        let w0: u32 = if b_valid != 0 { W_q4k[sbb] } else { 0 };
        let sc0: u32 = if b_valid != 0 { W_q4k[sbb + 1] } else { 0 };
        let sc1: u32 = if b_valid != 0 { W_q4k[sbb + 2] } else { 0 };
        let sc2: u32 = if b_valid != 0 { W_q4k[sbb + 3] } else { 0 };
        let bs: u32 = (sc0 >> jsh) & 255;
        let bm: u32 = (sc1 >> jsh) & 255;
        let bh: u32 = (sc2 >> jsh) & 255;
        let sc_u: u32 = if is < 4 { bs & 63 } else { (bh & 15) | ((bs >> 6) << 4) };
        let mn_u: u32 = if is < 4 { bm & 63 } else { (bh >> 4) | ((bm >> 6) << 4) };
        let d1: f32 = if b_valid != 0 { gpu_unpack_f16_lo(w0) * (sc_u as f32) } else { 0.0 };
        let m1: f32 = if b_valid != 0 { gpu_unpack_f16_hi(w0) * (mn_u as f32) } else { 0.0 };

        let qb: u32 = sbb + 4 + chunk * 8 + b_half * 4;
        let q0: u32 = if b_valid != 0 { W_q4k[qb + 0] } else { 0 };
        let q1: u32 = if b_valid != 0 { W_q4k[qb + 1] } else { 0 };
        let q2: u32 = if b_valid != 0 { W_q4k[qb + 2] } else { 0 };
        let q3: u32 = if b_valid != 0 { W_q4k[qb + 3] } else { 0 };

        sB[sb_base_sm + 0]  = f16_from_f32(d1 * (((q0 >> sh) & 15) as f32) - m1);
        sB[sb_base_sm + 1]  = f16_from_f32(d1 * (((q0 >> (8 + sh)) & 15) as f32) - m1);
        sB[sb_base_sm + 2]  = f16_from_f32(d1 * (((q0 >> (16 + sh)) & 15) as f32) - m1);
        sB[sb_base_sm + 3]  = f16_from_f32(d1 * (((q0 >> (24 + sh)) & 15) as f32) - m1);
        sB[sb_base_sm + 4]  = f16_from_f32(d1 * (((q1 >> sh) & 15) as f32) - m1);
        sB[sb_base_sm + 5]  = f16_from_f32(d1 * (((q1 >> (8 + sh)) & 15) as f32) - m1);
        sB[sb_base_sm + 6]  = f16_from_f32(d1 * (((q1 >> (16 + sh)) & 15) as f32) - m1);
        sB[sb_base_sm + 7]  = f16_from_f32(d1 * (((q1 >> (24 + sh)) & 15) as f32) - m1);
        sB[sb_base_sm + 8]  = f16_from_f32(d1 * (((q2 >> sh) & 15) as f32) - m1);
        sB[sb_base_sm + 9]  = f16_from_f32(d1 * (((q2 >> (8 + sh)) & 15) as f32) - m1);
        sB[sb_base_sm + 10] = f16_from_f32(d1 * (((q2 >> (16 + sh)) & 15) as f32) - m1);
        sB[sb_base_sm + 11] = f16_from_f32(d1 * (((q2 >> (24 + sh)) & 15) as f32) - m1);
        sB[sb_base_sm + 12] = f16_from_f32(d1 * (((q3 >> sh) & 15) as f32) - m1);
        sB[sb_base_sm + 13] = f16_from_f32(d1 * (((q3 >> (8 + sh)) & 15) as f32) - m1);
        sB[sb_base_sm + 14] = f16_from_f32(d1 * (((q3 >> (16 + sh)) & 15) as f32) - m1);
        sB[sb_base_sm + 15] = f16_from_f32(d1 * (((q3 >> (24 + sh)) & 15) as f32) - m1);

        gpu_barrier();

        var a0: CoopMatA = coop_init_a();
        var a1: CoopMatA = coop_init_a();
        var bM: CoopMatB = coop_init_b();
        let wa: u32 = wm * 16 * 40;
        let wb0: u32 = (wn * 32) * 40;
        let wb1: u32 = (wn * 32 + 16) * 40;
        coop_load_a_row(a0, sA, wa + 0, 40);
        coop_load_a_row(a1, sA, wa + 16, 40);
        coop_load_b_col(bM, sB, wb0 + 0, 40);  c0 = coop_mma(a0, bM, c0);
        coop_load_b_col(bM, sB, wb0 + 16, 40); c0 = coop_mma(a1, bM, c0);
        coop_load_b_col(bM, sB, wb1 + 0, 40);  c1 = coop_mma(a0, bM, c1);
        coop_load_b_col(bM, sB, wb1 + 16, 40); c1 = coop_mma(a1, bM, c1);

        gpu_barrier();
        g = g + 1;
    }

    coop_store_c_row(c0, sO, wm * 16 * 68 + wn * 32, 68);
    coop_store_c_row(c1, sO, wm * 16 * 68 + wn * 32 + 16, 68);
    gpu_barrier();

    var oi: u32 = 0;
    while oi < 16 {
        let idx: u32 = oi * 128 + lx;
        let r: u32 = idx >> 6;
        let c: u32 = idx & 63;
        let m_row: u32 = m0 + r;
        let n_col: u32 = n0 + c;
        if m_row < M && n_col < N {
            let v: f32 = sO[r * 68 + c];
            let out_idx: u32 = m_row * y_stride + y_off + n_col;
            Y[out_idx] = if add_res != 0 { Res[out_idx] + v } else { v };
        }
        oi = oi + 1;
    }
}

// 9h. VK_KHR_cooperative_matrix Tensor-Core Native Q6_K GEMM (Tile 32x64x32, 4 warps)!
//     cfg = [K, N, w_off, add_res, y_off, y_stride]; bcfg = [M, pos0].
//     Dispatch: ((N + 63) / 64, (M + 31) / 32, 1); wg_x = 128.
fn llama_gemm_q6k_coop(
    X: const f32[:],
    W_q6k: const u32[:],
    Res: const f32[:],
    cfg: const u32[:],      // [K, N, w_off, add_res, y_off, y_stride]
    bcfg: const u32[:],     // [M, pos0]
    Y: distinct f32[:],
) {
    gpu_workgroup(128, 1, 1);
    var sA: F16[1280] = [f16_from_f32(0.0); 1280];
    var sB: F16[2560] = [f16_from_f32(0.0); 2560];
    var sO: f32[2176] = [0.0; 2176];

    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let wm: u32 = wy >> 1;
    let wn: u32 = wy & 1;

    let K: u32 = cfg[0];
    let N: u32 = cfg[1];
    let w_off: u32 = cfg[2];
    let add_res: u32 = cfg[3];
    let y_off: u32 = cfg[4];
    let y_stride: u32 = cfg[5];
    let M: u32 = bcfg[0];

    let n0: u32 = gpu_wg_x() * 64;
    let m0: u32 = gpu_wg_y() * 32;
    let n_grps: u32 = K >> 5;
    let n_sb: u32 = K >> 8;

    var c0: CoopMatC = coop_zero_c();
    var c1: CoopMatC = coop_zero_c();

    let b_row: u32 = lx >> 1;
    let b_half: u32 = lx & 1;
    let n_row: u32 = n0 + b_row;
    let b_valid: u32 = if n_row < N { 1 } else { 0 };
    let r_base: u32 = w_off + n_row * (n_sb * 56);
    let sb_base_sm: u32 = b_row * 40 + b_half * 16;

    var g: u32 = 0;
    while g < n_grps {
        let k0: u32 = g << 5;
        var it: u32 = 0;
        while it < 8 {
            let idx: u32 = it * 128 + lx;
            let r: u32 = idx >> 5;
            let c: u32 = idx & 31;
            let m_row: u32 = m0 + r;
            let xv: f32 = if m_row < M { X[m_row * K + k0 + c] } else { 0.0 };
            sA[r * 40 + c] = f16_from_f32(xv);
            it = it + 1;
        }

        let sb: u32 = g >> 3;
        let g8: u32 = g & 7;
        let hf: u32 = g8 >> 2;
        let quad: u32 = g8 & 3;
        let ql_sh: u32 = (quad >> 1) * 4;
        let qh_sh: u32 = quad * 2;
        let sbb: u32 = r_base + sb * 56;
        let sc_idx: u32 = hf * 8 + quad * 2 + b_half;
        let sc_w: u32 = if b_valid != 0 { W_q6k[sbb + 48 + (sc_idx >> 2)] } else { 0 };
        let sc_u: u32 = (sc_w >> ((sc_idx & 3) * 8)) & 255;
        let sc_i: i32 = if sc_u >= 128 { (sc_u as i32) - 256 } else { sc_u as i32 };
        let dw: u32 = if b_valid != 0 { W_q6k[sbb + 52] } else { 0 };
        let ds: f32 = if b_valid != 0 { gpu_unpack_f16_lo(dw) * (sc_i as f32) } else { 0.0 };

        let qlb: u32 = sbb + hf * 16 + (quad & 1) * 8 + b_half * 4;
        let qhb: u32 = sbb + 32 + hf * 8 + b_half * 4;
        let l0: u32 = if b_valid != 0 { W_q6k[qlb + 0] } else { 0 };
        let l1: u32 = if b_valid != 0 { W_q6k[qlb + 1] } else { 0 };
        let l2: u32 = if b_valid != 0 { W_q6k[qlb + 2] } else { 0 };
        let l3: u32 = if b_valid != 0 { W_q6k[qlb + 3] } else { 0 };
        let h0: u32 = if b_valid != 0 { W_q6k[qhb + 0] } else { 0 };
        let h1: u32 = if b_valid != 0 { W_q6k[qhb + 1] } else { 0 };
        let h2: u32 = if b_valid != 0 { W_q6k[qhb + 2] } else { 0 };
        let h3: u32 = if b_valid != 0 { W_q6k[qhb + 3] } else { 0 };

        sB[sb_base_sm + 0]  = f16_from_f32(ds * ((((((l0 >> ql_sh) & 15) | (((h0 >> qh_sh) & 3) << 4)) as i32) - 32) as f32));
        sB[sb_base_sm + 1]  = f16_from_f32(ds * ((((((l0 >> (8 + ql_sh)) & 15) | (((h0 >> (8 + qh_sh)) & 3) << 4)) as i32) - 32) as f32));
        sB[sb_base_sm + 2]  = f16_from_f32(ds * ((((((l0 >> (16 + ql_sh)) & 15) | (((h0 >> (16 + qh_sh)) & 3) << 4)) as i32) - 32) as f32));
        sB[sb_base_sm + 3]  = f16_from_f32(ds * ((((((l0 >> (24 + ql_sh)) & 15) | (((h0 >> (24 + qh_sh)) & 3) << 4)) as i32) - 32) as f32));
        sB[sb_base_sm + 4]  = f16_from_f32(ds * ((((((l1 >> ql_sh) & 15) | (((h1 >> qh_sh) & 3) << 4)) as i32) - 32) as f32));
        sB[sb_base_sm + 5]  = f16_from_f32(ds * ((((((l1 >> (8 + ql_sh)) & 15) | (((h1 >> (8 + qh_sh)) & 3) << 4)) as i32) - 32) as f32));
        sB[sb_base_sm + 6]  = f16_from_f32(ds * ((((((l1 >> (16 + ql_sh)) & 15) | (((h1 >> (16 + qh_sh)) & 3) << 4)) as i32) - 32) as f32));
        sB[sb_base_sm + 7]  = f16_from_f32(ds * ((((((l1 >> (24 + ql_sh)) & 15) | (((h1 >> (24 + qh_sh)) & 3) << 4)) as i32) - 32) as f32));
        sB[sb_base_sm + 8]  = f16_from_f32(ds * ((((((l2 >> ql_sh) & 15) | (((h2 >> qh_sh) & 3) << 4)) as i32) - 32) as f32));
        sB[sb_base_sm + 9]  = f16_from_f32(ds * ((((((l2 >> (8 + ql_sh)) & 15) | (((h2 >> (8 + qh_sh)) & 3) << 4)) as i32) - 32) as f32));
        sB[sb_base_sm + 10] = f16_from_f32(ds * ((((((l2 >> (16 + ql_sh)) & 15) | (((h2 >> (16 + qh_sh)) & 3) << 4)) as i32) - 32) as f32));
        sB[sb_base_sm + 11] = f16_from_f32(ds * ((((((l2 >> (24 + ql_sh)) & 15) | (((h2 >> (24 + qh_sh)) & 3) << 4)) as i32) - 32) as f32));
        sB[sb_base_sm + 12] = f16_from_f32(ds * ((((((l3 >> ql_sh) & 15) | (((h3 >> qh_sh) & 3) << 4)) as i32) - 32) as f32));
        sB[sb_base_sm + 13] = f16_from_f32(ds * ((((((l3 >> (8 + ql_sh)) & 15) | (((h3 >> (8 + qh_sh)) & 3) << 4)) as i32) - 32) as f32));
        sB[sb_base_sm + 14] = f16_from_f32(ds * ((((((l3 >> (16 + ql_sh)) & 15) | (((h3 >> (16 + qh_sh)) & 3) << 4)) as i32) - 32) as f32));
        sB[sb_base_sm + 15] = f16_from_f32(ds * ((((((l3 >> (24 + ql_sh)) & 15) | (((h3 >> (24 + qh_sh)) & 3) << 4)) as i32) - 32) as f32));

        gpu_barrier();

        var a0: CoopMatA = coop_init_a();
        var a1: CoopMatA = coop_init_a();
        var bM: CoopMatB = coop_init_b();
        let wa: u32 = wm * 16 * 40;
        let wb0: u32 = (wn * 32) * 40;
        let wb1: u32 = (wn * 32 + 16) * 40;
        coop_load_a_row(a0, sA, wa + 0, 40);
        coop_load_a_row(a1, sA, wa + 16, 40);
        coop_load_b_col(bM, sB, wb0 + 0, 40);  c0 = coop_mma(a0, bM, c0);
        coop_load_b_col(bM, sB, wb0 + 16, 40); c0 = coop_mma(a1, bM, c0);
        coop_load_b_col(bM, sB, wb1 + 0, 40);  c1 = coop_mma(a0, bM, c1);
        coop_load_b_col(bM, sB, wb1 + 16, 40); c1 = coop_mma(a1, bM, c1);

        gpu_barrier();
        g = g + 1;
    }

    coop_store_c_row(c0, sO, wm * 16 * 68 + wn * 32, 68);
    coop_store_c_row(c1, sO, wm * 16 * 68 + wn * 32 + 16, 68);
    gpu_barrier();

    var oi: u32 = 0;
    while oi < 16 {
        let idx: u32 = oi * 128 + lx;
        let r: u32 = idx >> 6;
        let c: u32 = idx & 63;
        let m_row: u32 = m0 + r;
        let n_col: u32 = n0 + c;
        if m_row < M && n_col < N {
            let v: f32 = sO[r * 68 + c];
            let out_idx: u32 = m_row * y_stride + y_off + n_col;
            Y[out_idx] = if add_res != 0 { Res[out_idx] + v } else { v };
        }
        oi = oi + 1;
    }
}
