// llama.goose: Pure-Goose Vulkan 1.4 Compute Kernels for Loyal Puli 1.5 (Muse Glimmer 30B TQ1_G)!
//
// Zero hand-written GLSL; statically verified barrier-uniform and SMEM RAW/WAR race-free
// by `upstream/goose-antt/src/gpu_check.goose`. Imports zero-axiom AnTT-verified primitives
// from `core/llama_core.goose` (`llama_rmsnorm_denom`, `llama_softmax_shift`, `llama_rope_x0/x1`).
//
// Key architectural features:
//   - Bit-exact 2-bit unpacked `TQ1_G` ternary GEMV (32 B + 4 B FP16-scale/gains per 128 weights,
//     2.25 bpw) with 100%-coalesced 64-weight/lane `UVec4` loads and hardware `gpu_dp4a`
//     (`dotPacked4x8EXT`) against Group-16 `Q8_1` activations
//   - In-SMEM 512-point Fast Walsh-Hadamard Transform (FWHT_512) fused with `in_scale` + `Q8_1`
//   - Native `Q8_0 x Q8_1` (K/V projections) and `Q4_1 x Q8_1` (LM head) hardware DP4A GEMVs
//   - Fused QK-RMSNorm + conditional RoPE (SWA vs NoPE) + GQA (32:2) + Sigmoid Attention Gate
//   - Fused Post-RMSNorm (eps=1e-8) + Residual Add + Pre-RMSNorm (eps=1e-5)

import gpu_lang from "../upstream/goose-antt/gpu";
import llama_core from "../core";

// 1. Dequantize Q4_1 token embedding row `tok` + 512-pt FWHT + multiply by `tok_embd.in_scale`.
//    Dispatch: (C / 512, 1, 1); wg_x = 512.
fn puli_embed_q4_1_fwht(
    E_q4: const u32[:],      // [V * (C / 8)] Q4_1 nibbles (16 B / 32 elems)
    E_dm: const u32[:],      // [V * (C / 32)] packed FP16 (d, m)
    InScale: const f32[:],   // [C] token_embd.in_scale
    TokCfg: const u32[:],    // [tok, C]
    X_out: distinct f32[:],  // [C]
) {
    gpu_workgroup(512, 1, 1);
    var sX: f32[512] = [0.0; 512];
    let wg: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let lx: u32 = gpu_lx();
    let tok: u32 = TokCfg[b];
    let C: u32 = TokCfg[8];
    let c: u32 = wg * 512 + lx;

    let n_grps: u32 = C >> 5;
    let q_words: u32 = C >> 3;
    let g: u32 = c >> 5;
    let in_g: u32 = c & 31;
    let hi_half: u32 = in_g >> 4;
    let byte_i: u32 = in_g & 15;
    let w_i: u32 = byte_i >> 2;
    let sh: u32 = (byte_i & 3) * 8 + hi_half * 4;
    let pk: u32 = E_q4[tok * q_words + g * 4 + w_i];
    let q_v: f32 = ((pk >> sh) & 15) as f32;
    let dm: u32 = E_dm[tok * n_grps + g];
    let d: f32 = gpu_unpack_f16_lo(dm);
    let m: f32 = gpu_unpack_f16_hi(dm);
    sX[lx] = d * q_v + m;
    gpu_barrier();

    // 9-stage Sylvester FWHT_512 (normalized by 1/sqrt(512))
    var step: u32 = 1;
    while step < 512 {
        let pair: u32 = lx ^ step;
        let a: f32 = sX[lx];
        let b_v: f32 = sX[pair];
        gpu_barrier();
        sX[lx] = if (lx & step) == 0 { a + b_v } else { b_v - a };
        gpu_barrier();
        step = step << 1;
    }
    X_out[b * C + c] = sX[lx] * 0.0441941738 * InScale[c];
}

// 2. Standalone RMSNorm (1 WG per batch item, wg_x = 512).
//    cfg = [C, w_off, use_w]; eps_buf = [eps]. Dispatch: (1, B, 1).
fn puli_rmsnorm(
    X: const f32[:],
    W: const f32[:],
    eps_buf: const f32[:],
    cfg: const u32[:],       // [C, w_off, use_w]
    Y: distinct f32[:],
) {
    gpu_workgroup(512, 1, 1);
    var sWarp: f32[16] = [0.0; 16];
    let b: u32 = gpu_wg_y();
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let C: u32 = cfg[0];
    let w_off: u32 = cfg[1];
    let use_w: u32 = cfg[2];
    let eps: f32 = eps_buf[0];
    let b_off: u32 = b * C;

    var ss: f32 = 0.0;
    var i: u32 = lx;
    while i < C {
        let v: f32 = X[b_off + i];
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

    i = lx;
    while i < C {
        let base_v: f32 = X[b_off + i] * rstd;
        Y[b_off + i] = if use_w != 0 { base_v * W[w_off + i] } else { base_v };
        i = i + 512;
    }
}

// 3. Fused Post-RMSNorm (eps=1e-8) + Residual Add + Pre-RMSNorm (eps=1e-5)!
//    X_res = X_res + rmsnorm(Delta, PostW, 1e-8); Y_norm = rmsnorm(X_res, PreW, 1e-5).
//    cfg = [C, post_off, pre_off]. Dispatch: (1, 1, 1); wg_x = 512.
fn puli_postnorm_res_prenorm(
    Delta: const f32[:],
    PostW: const f32[:],
    PreW: const f32[:],
    cfg: const u32[:],          // [C, post_off, pre_off]
    X_res: distinct f32[:],
    Y_norm: distinct f32[:],
) {
    gpu_workgroup(1024, 1, 1);
    var sWarp: f32[32] = [0.0; 32];
    var sOut: f32[2] = [0.0; 2];
    let b: u32 = gpu_wg_y();
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let C: u32 = cfg[0];
    let post_off: u32 = cfg[1];
    let pre_off: u32 = cfg[2];
    let b_off: u32 = b * C;

    var ss1: f32 = 0.0;
    var i: u32 = lx;
    while i < C {
        let v: f32 = Delta[b_off + i];
        ss1 = ss1 + v * v;
        i = i + 1024;
    }
    let ws1: f32 = gpu_subgroup_add(ss1);
    if lane == 0 { sWarp[wy] = ws1; }
    gpu_barrier();
    let tot1: f32 = gpu_subgroup_add(sWarp[lane]);
    if lx == 0 { sOut[0] = 1.0 / sqrt(tot1 / C + 1.0e-8); }
    gpu_barrier();
    let rstd1: f32 = sOut[0];

    var ss2: f32 = 0.0;
    i = lx;
    while i < C {
        let upd: f32 = X_res[b_off + i] + Delta[b_off + i] * rstd1 * PostW[post_off + i];
        X_res[b_off + i] = upd;
        ss2 = ss2 + upd * upd;
        i = i + 1024;
    }
    let ws2: f32 = gpu_subgroup_add(ss2);
    gpu_barrier();
    if lane == 0 { sWarp[wy] = ws2; }
    gpu_barrier();
    let tot2: f32 = gpu_subgroup_add(sWarp[lane]);
    if lx == 0 {
        let raw_ms2: f32 = tot2 / C;
        sOut[1] = if raw_ms2 <= 255.0 { 1.0 / sqrt(llama_rmsnorm_denom(raw_ms2, 1.0e-5)) } else { 1.0 / sqrt(raw_ms2 + 1.0e-5) };
    }
    gpu_barrier();
    let rstd2: f32 = sOut[1];

    i = lx;
    while i < C {
        Y_norm[b_off + i] = X_res[b_off + i] * rstd2 * PreW[pre_off + i];
        i = i + 1024;
    }
}

// 4. Fused `X * InScale` -> 512-pt Sylvester FWHT -> Group-16 `Q8_1` Quantizer!
//    Writes X_q8[K/4 u32] (1 UVec4 per 16 elems) & X_db[K/8 f32] = (dx, -dx * sum(q_x)).
//    cfg = [in_off]. Dispatch: (K / 512, 1, 1); wg_x = 512.
fn puli_scale_fwht_q8(
    X: const f32[:],
    InScale: const f32[:],
    cfg: const u32[:],       // [in_off]
    X_q8: distinct u32[:],   // [K / 4]
    X_db: distinct f32[:],   // [K / 8]
) {
    gpu_workgroup(512, 1, 1);
    var sX: f32[512] = [0.0; 512];
    var sQ: u32[512] = [0; 512];
    var sDx: f32[32] = [0.0; 32];
    var sBx: f32[32] = [0.0; 32];
    let wg: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let lx: u32 = gpu_lx();
    let in_off: u32 = cfg[0];
    let K: u32 = cfg[1];
    let idx: u32 = wg * 512 + lx;

    sX[lx] = X[b * K + idx] * InScale[in_off + idx];
    gpu_barrier();

    var step: u32 = 1;
    while step < 512 {
        let pair: u32 = lx ^ step;
        let a: f32 = sX[lx];
        let b_v: f32 = sX[pair];
        gpu_barrier();
        sX[lx] = if (lx & step) == 0 { a + b_v } else { b_v - a };
        gpu_barrier();
        step = step << 1;
    }

    // Parallel 32-thread amax + 512-thread quantize + 128-thread pack!
    if lx < 32 {
        let base16: u32 = lx * 16;
        var amax: f32 = 0.0;
        var j: u32 = 0;
        while j < 16 {
            let av: f32 = gpu_abs(sX[base16 + j] * 0.0441941738);
            if av > amax { amax = av; }
            j = j + 1;
        }
        sDx[lx] = if amax > 1.0e-8 { amax / 127.0 } else { 0.0 };
        sBx[lx] = if amax > 1.0e-8 { 0.0441941738 * 127.0 / amax } else { 0.0 };
    }
    gpu_barrier();
    let grp16: u32 = lx >> 4;
    let f_val: f32 = sX[lx] * sBx[grp16];
    var qi: i32 = (if f_val >= 0.0 { f_val + 0.5 } else { f_val - 0.5 }) as i32;
    if qi < -127 { qi = -127; }
    if qi > 127 { qi = 127; }
    sQ[lx] = (qi as u32) & 255;
    sX[lx] = qi as f32;
    gpu_barrier();
    if lx < 128 {
        let o: u32 = lx * 4;
        X_q8[b * (K >> 2) + wg * 128 + lx] = sQ[o] | (sQ[o + 1] << 8) | (sQ[o + 2] << 16) | (sQ[o + 3] << 24);
    }
    if lx < 32 {
        let o: u32 = lx * 16;
        let qsum: f32 = sX[o] + sX[o + 1] + sX[o + 2] + sX[o + 3]
                      + sX[o + 4] + sX[o + 5] + sX[o + 6] + sX[o + 7]
                      + sX[o + 8] + sX[o + 9] + sX[o + 10] + sX[o + 11]
                      + sX[o + 12] + sX[o + 13] + sX[o + 14] + sX[o + 15];
        let g_glob: u32 = b * (K >> 4) + wg * 32 + lx;
        let dx: f32 = sDx[lx];
        X_db[g_glob * 2] = dx;
        X_db[g_glob * 2 + 1] = -dx * qsum;
    }
}

// 5. Fused SwiGLU (`silu(Gate) * Up * DownInScale`) -> 512-pt FWHT -> Group-16 `Q8_1`!
//    cfg = [in_off]. Dispatch: (H_ff / 512, 1, 1); wg_x = 512.
fn puli_swiglu_fwht_q8(
    Gate: const f32[:],
    Up: const f32[:],
    InScale: const f32[:],
    cfg: const u32[:],       // [in_off]
    H_q8: distinct u32[:],
    H_db: distinct f32[:],
) {
    gpu_workgroup(512, 1, 1);
    var sX: f32[512] = [0.0; 512];
    var sQ: u32[512] = [0; 512];
    var sDx: f32[32] = [0.0; 32];
    var sBx: f32[32] = [0.0; 32];
    let wg: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let lx: u32 = gpu_lx();
    let in_off: u32 = cfg[0];
    let K: u32 = cfg[1];
    let idx: u32 = wg * 512 + lx;

    let gv: f32 = Gate[b * K + idx];
    let uv: f32 = Up[b * K + idx];
    sX[lx] = (gv / (1.0 + exp(-gv))) * uv * InScale[in_off + idx];
    gpu_barrier();

    var step: u32 = 1;
    while step < 512 {
        let pair: u32 = lx ^ step;
        let a: f32 = sX[lx];
        let b_v: f32 = sX[pair];
        gpu_barrier();
        sX[lx] = if (lx & step) == 0 { a + b_v } else { b_v - a };
        gpu_barrier();
        step = step << 1;
    }

    if lx < 32 {
        let base16: u32 = lx * 16;
        var amax: f32 = 0.0;
        var j: u32 = 0;
        while j < 16 {
            let av: f32 = gpu_abs(sX[base16 + j] * 0.0441941738);
            if av > amax { amax = av; }
            j = j + 1;
        }
        sDx[lx] = if amax > 1.0e-8 { amax / 127.0 } else { 0.0 };
        sBx[lx] = if amax > 1.0e-8 { 0.0441941738 * 127.0 / amax } else { 0.0 };
    }
    gpu_barrier();
    let grp16: u32 = lx >> 4;
    let f_val: f32 = sX[lx] * sBx[grp16];
    var qi: i32 = (if f_val >= 0.0 { f_val + 0.5 } else { f_val - 0.5 }) as i32;
    if qi < -127 { qi = -127; }
    if qi > 127 { qi = 127; }
    sQ[lx] = (qi as u32) & 255;
    sX[lx] = qi as f32;
    gpu_barrier();
    if lx < 128 {
        let o: u32 = lx * 4;
        H_q8[b * (K >> 2) + wg * 128 + lx] = sQ[o] | (sQ[o + 1] << 8) | (sQ[o + 2] << 16) | (sQ[o + 3] << 24);
    }
    if lx < 32 {
        let o: u32 = lx * 16;
        let qsum: f32 = sX[o] + sX[o + 1] + sX[o + 2] + sX[o + 3]
                      + sX[o + 4] + sX[o + 5] + sX[o + 6] + sX[o + 7]
                      + sX[o + 8] + sX[o + 9] + sX[o + 10] + sX[o + 11]
                      + sX[o + 12] + sX[o + 13] + sX[o + 14] + sX[o + 15];
        let g_glob: u32 = b * (K >> 4) + wg * 32 + lx;
        let dx: f32 = sDx[lx];
        H_db[g_glob * 2] = dx;
        H_db[g_glob * 2 + 1] = -dx * qsum;
    }
}

// 6. 5-Output-Rows-Per-Byte (1.60 bpw, 6.81 GB/tok!) Coalesced Base-3 SWAR DP4A GEMV!
//    2 warps/WG (wg_x=64), 1 group of 5 rows per warp = 10 rows/WG. Dispatch: ((n_grp5 + 1) / 2, 1, 1).
//    1 UVec4 load (16 B) gives 16 cols x 5 rows = 80 weights, sharing 1 X_q8 load across all 5 rows!
//    Uses exact 4-byte SWAR div3: q = ((b * 171) >> 9), t = b - q * 3 (zero borrow/carry!).
//    cfg = [n_halves, N, q5_off_vec4, gs_off_u32, out_off].
fn puli_gemv_tq1g(
    X_q8: const UVec4[:],    // [n_halves * 8] Group-16 Q8_1 activations (L1-resident!)
    X_db: const f32[:],      // [n_halves * 16] = (dx, -dx * sum(q_x))
    W_q5: const UVec4[:],    // [n_grp5 * n_halves * 8] 5 output rows packed per byte (16 B = 80 weights)
    W_gs: const u32[:],      // [N * n_halves] bits 0..15 = 8x 2-bit gains, bits 16..31 = FP16 s
    OutSc: const f32[:],     // [out_off + N] fused output scale
    cfg: const u32[:],       // [n_halves, N, q5_off_vec4, gs_off_u32, out_off]
    Y: distinct f32[:],
) {
    gpu_workgroup(64, 1, 1);
    var sGain: f32[4] = [0.0; 4];
    let wg: u32 = gpu_wg_x();
    let lx: u32 = gpu_lx();
    if lx == 0 {
        sGain[0] = 0.62;
        sGain[1] = 0.86;
        sGain[2] = 1.12;
        sGain[3] = 1.48;
    }
    gpu_barrier();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;

    let n_halves: u32 = cfg[0];
    let n_chunks: u32 = n_halves << 3;
    let N: u32 = cfg[1];
    let q5_off: u32 = cfg[2];
    let gs_off: u32 = cfg[3];
    let out_off: u32 = cfg[4];

    let grp: u32 = wg * 2 + wy;
    let row0: u32 = grp * 5;
    let m_lo: u32 = 16711935; // 0x00FF00FF
    let m_q: u32 = 8323199;   // 0x007F007F (quotient <= 80 < 128, masks off bit 16>>9 = bit 7!)
    let g_sh: u32 = (lane & 7) << 1;

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;
    var acc4: f32 = 0.0;

    if row0 < N {
        let rq: u32 = q5_off + grp * n_chunks;
        let r0_g: u32 = gs_off + row0 * n_halves;
        let r1_g: u32 = gs_off + (if row0 + 1 < N { row0 + 1 } else { N - 1 }) * n_halves;
        let r2_g: u32 = gs_off + (if row0 + 2 < N { row0 + 2 } else { N - 1 }) * n_halves;
        let r3_g: u32 = gs_off + (if row0 + 3 < N { row0 + 3 } else { N - 1 }) * n_halves;
        let r4_g: u32 = gs_off + (if row0 + 4 < N { row0 + 4 } else { N - 1 }) * n_halves;

        var c: u32 = lane;
        while c < n_chunks {
            let x: UVec4 = X_q8[c];
            let dx: f32 = X_db[c * 2];
            let bx: f32 = X_db[c * 2 + 1];
            let gi: u32 = c >> 3;

            let p: UVec4 = W_q5[rq + c];
            var v0: u32 = p.x; var v1: u32 = p.y; var v2: u32 = p.z; var v3: u32 = p.w;

            // Row 0
            var q0: u32 = ((((v0 & m_lo) * 171) >> 9) & m_q) | ((((((v0 >> 8) & m_lo) * 171) >> 9) & m_q) << 8);
            var q1: u32 = ((((v1 & m_lo) * 171) >> 9) & m_q) | ((((((v1 >> 8) & m_lo) * 171) >> 9) & m_q) << 8);
            var q2: u32 = ((((v2 & m_lo) * 171) >> 9) & m_q) | ((((((v2 >> 8) & m_lo) * 171) >> 9) & m_q) << 8);
            var q3: u32 = ((((v3 & m_lo) * 171) >> 9) & m_q) | ((((((v3 >> 8) & m_lo) * 171) >> 9) & m_q) << 8);
            var gs: u32 = W_gs[r0_g + gi];
            var dot: i32 = gpu_dp4a(v0 - q0 * 3, x.x) + gpu_dp4a(v1 - q1 * 3, x.y) + gpu_dp4a(v2 - q2 * 3, x.z) + gpu_dp4a(v3 - q3 * 3, x.w);
            acc0 = acc0 + ((dot as f32) * dx + bx) * (sGain[(gs >> g_sh) & 3] * gpu_unpack_f16_hi(gs));
            v0 = q0; v1 = q1; v2 = q2; v3 = q3;

            // Row 1
            q0 = ((((v0 & m_lo) * 171) >> 9) & m_q) | ((((((v0 >> 8) & m_lo) * 171) >> 9) & m_q) << 8);
            q1 = ((((v1 & m_lo) * 171) >> 9) & m_q) | ((((((v1 >> 8) & m_lo) * 171) >> 9) & m_q) << 8);
            q2 = ((((v2 & m_lo) * 171) >> 9) & m_q) | ((((((v2 >> 8) & m_lo) * 171) >> 9) & m_q) << 8);
            q3 = ((((v3 & m_lo) * 171) >> 9) & m_q) | ((((((v3 >> 8) & m_lo) * 171) >> 9) & m_q) << 8);
            gs = W_gs[r1_g + gi];
            dot = gpu_dp4a(v0 - q0 * 3, x.x) + gpu_dp4a(v1 - q1 * 3, x.y) + gpu_dp4a(v2 - q2 * 3, x.z) + gpu_dp4a(v3 - q3 * 3, x.w);
            acc1 = acc1 + ((dot as f32) * dx + bx) * (sGain[(gs >> g_sh) & 3] * gpu_unpack_f16_hi(gs));
            v0 = q0; v1 = q1; v2 = q2; v3 = q3;

            // Row 2
            q0 = ((((v0 & m_lo) * 171) >> 9) & m_q) | ((((((v0 >> 8) & m_lo) * 171) >> 9) & m_q) << 8);
            q1 = ((((v1 & m_lo) * 171) >> 9) & m_q) | ((((((v1 >> 8) & m_lo) * 171) >> 9) & m_q) << 8);
            q2 = ((((v2 & m_lo) * 171) >> 9) & m_q) | ((((((v2 >> 8) & m_lo) * 171) >> 9) & m_q) << 8);
            q3 = ((((v3 & m_lo) * 171) >> 9) & m_q) | ((((((v3 >> 8) & m_lo) * 171) >> 9) & m_q) << 8);
            gs = W_gs[r2_g + gi];
            dot = gpu_dp4a(v0 - q0 * 3, x.x) + gpu_dp4a(v1 - q1 * 3, x.y) + gpu_dp4a(v2 - q2 * 3, x.z) + gpu_dp4a(v3 - q3 * 3, x.w);
            acc2 = acc2 + ((dot as f32) * dx + bx) * (sGain[(gs >> g_sh) & 3] * gpu_unpack_f16_hi(gs));
            v0 = q0; v1 = q1; v2 = q2; v3 = q3;

            // Row 3
            q0 = ((((v0 & m_lo) * 171) >> 9) & m_q) | ((((((v0 >> 8) & m_lo) * 171) >> 9) & m_q) << 8);
            q1 = ((((v1 & m_lo) * 171) >> 9) & m_q) | ((((((v1 >> 8) & m_lo) * 171) >> 9) & m_q) << 8);
            q2 = ((((v2 & m_lo) * 171) >> 9) & m_q) | ((((((v2 >> 8) & m_lo) * 171) >> 9) & m_q) << 8);
            q3 = ((((v3 & m_lo) * 171) >> 9) & m_q) | ((((((v3 >> 8) & m_lo) * 171) >> 9) & m_q) << 8);
            gs = W_gs[r3_g + gi];
            dot = gpu_dp4a(v0 - q0 * 3, x.x) + gpu_dp4a(v1 - q1 * 3, x.y) + gpu_dp4a(v2 - q2 * 3, x.z) + gpu_dp4a(v3 - q3 * 3, x.w);
            acc3 = acc3 + ((dot as f32) * dx + bx) * (sGain[(gs >> g_sh) & 3] * gpu_unpack_f16_hi(gs));

            // Row 4 (quotients q0..q3 are already in {0, 1, 2}!)
            gs = W_gs[r4_g + gi];
            dot = gpu_dp4a(q0, x.x) + gpu_dp4a(q1, x.y) + gpu_dp4a(q2, x.z) + gpu_dp4a(q3, x.w);
            acc4 = acc4 + ((dot as f32) * dx + bx) * (sGain[(gs >> g_sh) & 3] * gpu_unpack_f16_hi(gs));

            c = c + 32;
        }
    }

    let tot0: f32 = gpu_subgroup_add(acc0);
    let tot1: f32 = gpu_subgroup_add(acc1);
    let tot2: f32 = gpu_subgroup_add(acc2);
    let tot3: f32 = gpu_subgroup_add(acc3);
    let tot4: f32 = gpu_subgroup_add(acc4);
    if lane == 0 && row0 < N {
        Y[row0] = tot0 * OutSc[out_off + row0];
        if row0 + 1 < N { Y[row0 + 1] = tot1 * OutSc[out_off + row0 + 1]; }
        if row0 + 2 < N { Y[row0 + 2] = tot2 * OutSc[out_off + row0 + 2]; }
        if row0 + 3 < N { Y[row0 + 3] = tot3 * OutSc[out_off + row0 + 3]; }
        if row0 + 4 < N { Y[row0 + 4] = tot4 * OutSc[out_off + row0 + 4]; }
    }
}

// 7. Native `Q8_0 x Q8_1` Hardware DP4A GEMV (for K and V projections, N=256, K=6656).
//    2 warps/WG (wg_x=64), 1 row/warp = 2 rows/WG (128 WGs for N=256 -> saturates 84 SMs!).
//    Dispatch: ((N + 1) / 2, 1, 1). cfg = [n_grps, N, q_off_vec4, s_off_u32].
fn puli_gemv_q8_0(
    X_q8: const UVec4[:],    // [n_grps * 2] Group-16 Q8_1 activations
    X_db: const f32[:],      // [n_grps * 4]
    W_q8: const UVec4[:],    // [N * n_grps * 2] signed i8 weights (32 B / group)
    W_sc: const u32[:],      // [N * (n_grps / 2)] packed FP16 scales
    cfg: const u32[:],       // [n_grps, N, q_off, s_off]
    Y: distinct f32[:],
) {
    gpu_workgroup(64, 1, 1);
    let wg: u32 = gpu_wg_x();
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;

    let n_grps: u32 = cfg[0];
    let N: u32 = cfg[1];
    let q_off: u32 = cfg[2];
    let s_off: u32 = cfg[3];
    let row: u32 = wg * 2 + wy;
    let n_pairs: u32 = n_grps >> 1;
    let is_hi: u32 = lane & 1;

    var acc: f32 = 0.0;
    if row < N {
        let qr: u32 = q_off + row * n_grps * 2;
        let sr: u32 = s_off + row * n_pairs;
        var g: u32 = lane;
        while g < n_grps {
            let x0: UVec4 = X_q8[g * 2];
            let x1: UVec4 = X_q8[g * 2 + 1];
            let w0: UVec4 = W_q8[qr + g * 2];
            let w1: UVec4 = W_q8[qr + g * 2 + 1];
            let sp: u32 = W_sc[sr + (g >> 1)];
            let sc: f32 = if is_hi == 0 { gpu_unpack_f16_lo(sp) } else { gpu_unpack_f16_hi(sp) };
            let d0: i32 = gpu_dp4a(w0.x, x0.x) + gpu_dp4a(w0.y, x0.y)
                        + gpu_dp4a(w0.z, x0.z) + gpu_dp4a(w0.w, x0.w);
            let d1: i32 = gpu_dp4a(w1.x, x1.x) + gpu_dp4a(w1.y, x1.y)
                        + gpu_dp4a(w1.z, x1.z) + gpu_dp4a(w1.w, x1.w);
            acc = acc + ((d0 as f32) * X_db[g * 4] + (d1 as f32) * X_db[g * 4 + 2]) * sc;
            g = g + 32;
        }
    }
    let tot: f32 = gpu_subgroup_add(acc);
    if lane == 0 && row < N {
        Y[row] = tot;
    }
}

// 8. Native `Q4_1 x Q8_1` Hardware DP4A GEMV (for LM head, N=202048, K=6656).
//    2 warps/WG (wg_x=64), 4 rows/warp = 8 rows/WG. Dispatch: ((N + 7) / 8, 1, 1).
//    Exact 20.0 B/block (16 B UVec4 nibbles + 4 B packed FP16 (d, m)).
fn puli_gemv_q4_1(
    X_q8: const UVec4[:],    // [n_grps * 2] Group-16 Q8_1 activations
    X_db: const f32[:],      // [n_grps * 4] = (dx0, bx0, dx1, bx1)
    W_q4: const UVec4[:],    // [N * n_grps] Q4_1 nibbles (low=0..15, high=16..31)
    W_dm: const u32[:],      // [N * n_grps] packed FP16 (d, m)
    cfg: const u32[:],       // [n_grps, N]
    Y: distinct f32[:],
) {
    gpu_workgroup(64, 1, 1);
    let wg: u32 = gpu_wg_x();
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;

    let n_grps: u32 = cfg[0];
    let N: u32 = cfg[1];
    let row0: u32 = wg * 8 + wy * 4;
    let row1: u32 = row0 + 1;
    let row2: u32 = row0 + 2;
    let row3: u32 = row0 + 3;
    let mask: u32 = 252645135; // 0x0F0F0F0F

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;

    if row3 < N {
        let r0: u32 = row0 * n_grps;
        let r1: u32 = row1 * n_grps;
        let r2: u32 = row2 * n_grps;
        let r3: u32 = row3 * n_grps;
        var g: u32 = lane;
        while g < n_grps {
            let x0: UVec4 = X_q8[g * 2];
            let x1: UVec4 = X_q8[g * 2 + 1];
            let dx0: f32 = X_db[g * 4];
            let dx1: f32 = X_db[g * 4 + 2];
            let sx: f32 = -(X_db[g * 4 + 1] + X_db[g * 4 + 3]);

            let p0: UVec4 = W_q4[r0 + g]; let dm0: u32 = W_dm[r0 + g];
            let p1: UVec4 = W_q4[r1 + g]; let dm1: u32 = W_dm[r1 + g];
            let p2: UVec4 = W_q4[r2 + g]; let dm2: u32 = W_dm[r2 + g];
            let p3: UVec4 = W_q4[r3 + g]; let dm3: u32 = W_dm[r3 + g];

            let lo0: i32 = gpu_dp4a(p0.x & mask, x0.x) + gpu_dp4a(p0.y & mask, x0.y)
                         + gpu_dp4a(p0.z & mask, x0.z) + gpu_dp4a(p0.w & mask, x0.w);
            let hi0: i32 = gpu_dp4a((p0.x >> 4) & mask, x1.x) + gpu_dp4a((p0.y >> 4) & mask, x1.y)
                         + gpu_dp4a((p0.z >> 4) & mask, x1.z) + gpu_dp4a((p0.w >> 4) & mask, x1.w);
            acc0 = acc0 + gpu_unpack_f16_lo(dm0) * ((lo0 as f32) * dx0 + (hi0 as f32) * dx1)
                        + gpu_unpack_f16_hi(dm0) * sx;

            let lo1: i32 = gpu_dp4a(p1.x & mask, x0.x) + gpu_dp4a(p1.y & mask, x0.y)
                         + gpu_dp4a(p1.z & mask, x0.z) + gpu_dp4a(p1.w & mask, x0.w);
            let hi1: i32 = gpu_dp4a((p1.x >> 4) & mask, x1.x) + gpu_dp4a((p1.y >> 4) & mask, x1.y)
                         + gpu_dp4a((p1.z >> 4) & mask, x1.z) + gpu_dp4a((p1.w >> 4) & mask, x1.w);
            acc1 = acc1 + gpu_unpack_f16_lo(dm1) * ((lo1 as f32) * dx0 + (hi1 as f32) * dx1)
                        + gpu_unpack_f16_hi(dm1) * sx;

            let lo2: i32 = gpu_dp4a(p2.x & mask, x0.x) + gpu_dp4a(p2.y & mask, x0.y)
                         + gpu_dp4a(p2.z & mask, x0.z) + gpu_dp4a(p2.w & mask, x0.w);
            let hi2: i32 = gpu_dp4a((p2.x >> 4) & mask, x1.x) + gpu_dp4a((p2.y >> 4) & mask, x1.y)
                         + gpu_dp4a((p2.z >> 4) & mask, x1.z) + gpu_dp4a((p2.w >> 4) & mask, x1.w);
            acc2 = acc2 + gpu_unpack_f16_lo(dm2) * ((lo2 as f32) * dx0 + (hi2 as f32) * dx1)
                        + gpu_unpack_f16_hi(dm2) * sx;

            let lo3: i32 = gpu_dp4a(p3.x & mask, x0.x) + gpu_dp4a(p3.y & mask, x0.y)
                         + gpu_dp4a(p3.z & mask, x0.z) + gpu_dp4a(p3.w & mask, x0.w);
            let hi3: i32 = gpu_dp4a((p3.x >> 4) & mask, x1.x) + gpu_dp4a((p3.y >> 4) & mask, x1.y)
                         + gpu_dp4a((p3.z >> 4) & mask, x1.z) + gpu_dp4a((p3.w >> 4) & mask, x1.w);
            acc3 = acc3 + gpu_unpack_f16_lo(dm3) * ((lo3 as f32) * dx0 + (hi3 as f32) * dx1)
                        + gpu_unpack_f16_hi(dm3) * sx;

            g = g + 32;
        }
    } else {
        for r_off in 0..4 {
            let rr: u32 = row0 + (r_off as u32);
            if rr < N {
                var a: f32 = 0.0;
                let rb: u32 = rr * n_grps;
                var g: u32 = lane;
                while g < n_grps {
                    let x0: UVec4 = X_q8[g * 2];
                    let x1: UVec4 = X_q8[g * 2 + 1];
                    let p: UVec4 = W_q4[rb + g];
                    let dm: u32 = W_dm[rb + g];
                    let lo: i32 = gpu_dp4a(p.x & mask, x0.x) + gpu_dp4a(p.y & mask, x0.y)
                                + gpu_dp4a(p.z & mask, x0.z) + gpu_dp4a(p.w & mask, x0.w);
                    let hi: i32 = gpu_dp4a((p.x >> 4) & mask, x1.x) + gpu_dp4a((p.y >> 4) & mask, x1.y)
                                + gpu_dp4a((p.z >> 4) & mask, x1.z) + gpu_dp4a((p.w >> 4) & mask, x1.w);
                    a = a + gpu_unpack_f16_lo(dm) * ((lo as f32) * X_db[g * 4] + (hi as f32) * X_db[g * 4 + 2])
                          - gpu_unpack_f16_hi(dm) * (X_db[g * 4 + 1] + X_db[g * 4 + 3]);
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
        Y[row0] = tot0;
        if row1 < N { Y[row1] = tot1; }
        if row2 < N { Y[row2] = tot2; }
        if row3 < N { Y[row3] = tot3; }
    }
}

// 9. Fused QK-RMSNorm + Conditional RoPE (SWA vs NoPE) + GQA (32:2, d_h=128) + Sigmoid Gate!
//    cfg = [layer, H, KV_H, d_h, max_seq, use_rope].
//    Dispatch: (32, 1, 1); wg_x = 256.
fn puli_qk_rope_gqa_gate(
    Q_in: const f32[:],        // [H * 128]
    K_in: const f32[:],        // [KV_H * 128]
    V_in: const f32[:],        // [KV_H * 128]
    Gate: const f32[:],        // [H * 128]
    QKNorm: const f32[:],      // [n_layers * 256]: [l*256..l*256+128]=q_norm, [+128..+256]=k_norm
    CosSin: const f32[:],      // [max_seq * 128]
    cfg: const u32[:],         // [layer, H, KV_H, d_h, max_seq, use_rope]
    pos_buf: const u32[:],     // [pos, cur_len, ...]
    K_cache_ro: const u32[:],  // transposed [n_layers, KV_H, 64, max_seq] packed 2xF16
    V_cache_ro: const u32[:],  // row-major  [n_layers, max_seq, KV_H, 64] packed 2xF16
    K_cache: distinct u32[:],  // write-only at t == pos, packed 2xF16
    V_cache: distinct u32[:],  // write-only at t == pos, packed 2xF16
    Out: distinct f32[:],      // [H * 128] gated attention output
) {
    gpu_workgroup(512, 1, 1);
    var sQ: f32[128] = [0.0; 128];
    var sKcur: f32[128] = [0.0; 128];
    var sVcur: f32[128] = [0.0; 128];
    var sScore: f32[512] = [0.0; 512];
    var sWarp: f32[16] = [0.0; 16];
    var sVout: f32[512] = [0.0; 512];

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
    let use_rope: u32 = cfg[5];
    let n_layers: u32 = cfg[6];
    let pos: u32 = pos_buf[0];
    let cur_len: u32 = pos_buf[1];
    let kv_dim: u32 = KV_H * d_h;
    let kv_dim2: u32 = KV_H * 64;
    let n_q: u32 = H * d_h;
    let gqa_ratio: u32 = H / KV_H;
    let kvh: u32 = h / gqa_ratio;
    let b_layer: u32 = b * n_layers + layer;
    let kv_layer_base: u32 = b_layer * max_seq * kv_dim2 + kvh * 64;
    let k_layer_base: u32 = (b_layer * KV_H + kvh) * 64 * max_seq;
    let qn_off: u32 = layer * 256;
    let kn_off: u32 = layer * 256 + 128;

    // Step 1: Load Q[b, h], K[b, kvh], V[b, kvh] and apply per-head QK-RMSNorm (d_h = 128)
    var qv: f32 = 0.0;
    var kv: f32 = 0.0;
    if lx < 128 {
        qv = Q_in[b * n_q + h * 128 + lx];
        kv = K_in[b * kv_dim + kvh * 128 + lx];
        sVcur[lx] = V_in[b * kv_dim + kvh * 128 + lx];
    }
    let qss_w: f32 = gpu_subgroup_add(qv * qv);
    let kss_w: f32 = gpu_subgroup_add(kv * kv);
    if lane == 0 {
        if wy < 4 { sWarp[wy] = qss_w; sWarp[4 + wy] = kss_w; }
    }
    gpu_barrier();
    let q_rstd: f32 = 1.0 / sqrt((sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3]) / 128.0 + 1.0e-5);
    let k_rstd: f32 = 1.0 / sqrt((sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7]) / 128.0 + 1.0e-5);
    if lx < 128 {
        sQ[lx] = qv * q_rstd * QKNorm[qn_off + lx];
        sKcur[lx] = kv * k_rstd * QKNorm[kn_off + lx];
    }
    gpu_barrier();

    // Step 2: Conditional NORM RoPE (interleaved pairs) + write packed FP16 K/V cache
    if lx < 64 {
        let q0: f32 = sQ[2 * lx];
        let q1: f32 = sQ[2 * lx + 1];
        let k0: f32 = sKcur[2 * lx];
        let k1: f32 = sKcur[2 * lx + 1];
        var kr0: f32 = k0;
        var kr1: f32 = k1;
        if use_rope != 0 {
            let c_val: f32 = CosSin[pos * 128 + lx];
            let s_val: f32 = CosSin[pos * 128 + 64 + lx];
            sQ[2 * lx] = llama_rope_x0(q0, q1, c_val, s_val);
            sQ[2 * lx + 1] = llama_rope_x1(q0, q1, c_val, s_val);
            kr0 = llama_rope_x0(k0, k1, c_val, s_val);
            kr1 = llama_rope_x1(k0, k1, c_val, s_val);
            sKcur[2 * lx] = kr0;
            sKcur[2 * lx + 1] = kr1;
        }
        if h == kvh * gqa_ratio {
            K_cache[k_layer_base + lx * max_seq + pos] = gpu_pack_f16(kr0, kr1);
            V_cache[kv_layer_base + pos * kv_dim2 + lx] = gpu_pack_f16(sVcur[2 * lx], sVcur[2 * lx + 1]);
        }
    }
    gpu_barrier();

    // Step 3: Tiled online FlashAttention (512 tokens/tile, packed FP16 KV)
    let d_idx: u32 = lx & 127;
    let d_hi: u32 = d_idx & 1;
    let grp: u32 = lx >> 7;
    let vb0: u32 = kv_layer_base + (d_idx >> 1);
    var vacc: f32 = 0.0;
    var run_m: f32 = -64.0;
    var run_l: f32 = 0.0;
    var tile: u32 = 0;
    while tile < cur_len {
        let t_tok: u32 = tile + lx;
        let rem: u32 = cur_len - tile;
        let t_cnt: u32 = if rem > 512 { 512 } else { rem };
        var local_mx: f32 = -64.0;
        if lx < t_cnt {
            var dot: f32 = 0.0;
            if t_tok == pos {
                var d: u32 = 0;
                while d < 128 {
                    dot = dot + sQ[d] * sKcur[d] + sQ[d + 1] * sKcur[d + 1]
                              + sQ[d + 2] * sKcur[d + 2] + sQ[d + 3] * sKcur[d + 3];
                    d = d + 4;
                }
            } else {
                let kb: u32 = k_layer_base + t_tok;
                var d2: u32 = 0;
                while d2 < 64 {
                    let pk0: u32 = K_cache_ro[kb + d2 * max_seq];
                    let pk1: u32 = K_cache_ro[kb + (d2 + 1) * max_seq];
                    dot = dot + sQ[d2 * 2]     * gpu_unpack_f16_lo(pk0)
                              + sQ[d2 * 2 + 1] * gpu_unpack_f16_hi(pk0)
                              + sQ[d2 * 2 + 2] * gpu_unpack_f16_lo(pk1)
                              + sQ[d2 * 2 + 3] * gpu_unpack_f16_hi(pk1);
                    d2 = d2 + 2;
                }
            }
            let raw_sc: f32 = dot * 0.0883883476;
            let sc: f32 = if raw_sc < -64.0 { -64.0 } else if raw_sc > 64.0 { 64.0 } else { raw_sc };
            sScore[lx] = sc;
            local_mx = sc;
        }
        let wmx: f32 = gpu_subgroup_max(local_mx);
        gpu_barrier();
        if lane == 0 { sWarp[wy] = wmx; }
        gpu_barrier();

        let vm: f32 = if lane < 16 { sWarp[lane] } else { -64.0 };
        let tile_mx: f32 = gpu_subgroup_max(vm);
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
        let vs: f32 = if lane < 16 { sWarp[lane] } else { 0.0 };
        let tile_sum: f32 = gpu_subgroup_add(vs);

        vacc = vacc * alpha;
        var tp: u32 = grp;
        while tp < t_cnt {
            let t_abs: u32 = tile + tp;
            let pv: u32 = if t_abs == pos { 0 } else { V_cache_ro[vb0 + t_abs * kv_dim2] };
            let v_val: f32 = if t_abs == pos { sVcur[d_idx] } else if d_hi != 0 { gpu_unpack_f16_hi(pv) } else { gpu_unpack_f16_lo(pv) };
            vacc = vacc + sScore[tp] * v_val;
            tp = tp + 4;
        }
        run_l = run_l * alpha + tile_sum;
        run_m = new_m;
        gpu_barrier();
        tile = tile + 512;
    }

    // Step 4: Final normalize + sigmoid(Gate) multiply
    let inv_sum: f32 = 1.0 / (run_l + 1.0e-12);
    sVout[lx] = vacc;
    gpu_barrier();
    if lx < 128 {
        let att_v: f32 = (sVout[lx] + sVout[128 + lx] + sVout[256 + lx] + sVout[384 + lx]) * inv_sum;
        let g_v: f32 = Gate[b * n_q + h * 128 + lx];
        Out[b * n_q + h * 128 + lx] = att_v / (1.0 + exp(-g_v));
    }
}

// 10. Batched B=4/8 5-Output-Rows-Per-Byte (1.60 bpw) Base-3 SWAR DP4A GEMM!
//     2 warps/WG (wg_x=64), 5 rows/warp = 10 rows/WG. Dispatch: ((n_grp5 + 1) / 2, B / 4, 1).
//     Each warp reads W_q5 ONCE (16 B = 80 weights) for 5 rows x 4 batches (20 accs, zero spill!).
//     cfg = [n_halves, N, q5_off_vec4, gs_off_u32, out_off].
fn puli_gemm_tq1g_b4(
    X_q8: const UVec4[:],    // [B * n_halves * 8]
    X_db: const f32[:],      // [B * n_halves * 16]
    W_q5: const UVec4[:],    // [n_grp5 * n_halves * 8]
    W_gs: const u32[:],      // [N * n_halves]
    OutSc: const f32[:],     // [out_off + N]
    cfg: const u32[:],       // [n_halves, N, q5_off_vec4, gs_off_u32, out_off]
    Y: distinct f32[:],      // [B * N]
) {
    gpu_workgroup(64, 1, 1);
    var sGain: f32[4] = [0.0; 4];
    let wg: u32 = gpu_wg_x();
    let b_tile: u32 = gpu_wg_y() * 4;
    let lx: u32 = gpu_lx();
    if lx == 0 {
        sGain[0] = 0.62;
        sGain[1] = 0.86;
        sGain[2] = 1.12;
        sGain[3] = 1.48;
    }
    gpu_barrier();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;

    let n_halves: u32 = cfg[0];
    let n_chunks: u32 = n_halves << 3;
    let N: u32 = cfg[1];
    let q5_off: u32 = cfg[2];
    let gs_off: u32 = cfg[3];
    let out_off: u32 = cfg[4];

    let x_stride: u32 = n_chunks;
    let db_stride: u32 = n_chunks << 1;
    let xb0: u32 = b_tile * x_stride;
    let db0: u32 = b_tile * db_stride;
    let grp: u32 = wg * 2 + wy;
    let row0: u32 = grp * 5;
    let m_lo: u32 = 16711935;
    let m_q: u32 = 8323199;
    let g_sh: u32 = (lane & 7) << 1;

    var a00: f32 = 0.0; var a01: f32 = 0.0; var a02: f32 = 0.0; var a03: f32 = 0.0;
    var a10: f32 = 0.0; var a11: f32 = 0.0; var a12: f32 = 0.0; var a13: f32 = 0.0;
    var a20: f32 = 0.0; var a21: f32 = 0.0; var a22: f32 = 0.0; var a23: f32 = 0.0;
    var a30: f32 = 0.0; var a31: f32 = 0.0; var a32: f32 = 0.0; var a33: f32 = 0.0;
    var a40: f32 = 0.0; var a41: f32 = 0.0; var a42: f32 = 0.0; var a43: f32 = 0.0;

    if row0 < N {
        let rq: u32 = q5_off + grp * n_chunks;
        let r0_g: u32 = gs_off + row0 * n_halves;
        let r1_g: u32 = gs_off + (if row0 + 1 < N { row0 + 1 } else { N - 1 }) * n_halves;
        let r2_g: u32 = gs_off + (if row0 + 2 < N { row0 + 2 } else { N - 1 }) * n_halves;
        let r3_g: u32 = gs_off + (if row0 + 3 < N { row0 + 3 } else { N - 1 }) * n_halves;
        let r4_g: u32 = gs_off + (if row0 + 4 < N { row0 + 4 } else { N - 1 }) * n_halves;

        var c: u32 = lane;
        while c < n_chunks {
            let gi: u32 = c >> 3;
            let c2: u32 = c << 1;
            let p: UVec4 = W_q5[rq + c];
            var v0: u32 = p.x; var v1: u32 = p.y; var v2: u32 = p.z; var v3: u32 = p.w;

            // Row 0
            var q0: u32 = ((((v0 & m_lo) * 171) >> 9) & m_q) | ((((((v0 >> 8) & m_lo) * 171) >> 9) & m_q) << 8);
            var q1: u32 = ((((v1 & m_lo) * 171) >> 9) & m_q) | ((((((v1 >> 8) & m_lo) * 171) >> 9) & m_q) << 8);
            var q2: u32 = ((((v2 & m_lo) * 171) >> 9) & m_q) | ((((((v2 >> 8) & m_lo) * 171) >> 9) & m_q) << 8);
            var q3: u32 = ((((v3 & m_lo) * 171) >> 9) & m_q) | ((((((v3 >> 8) & m_lo) * 171) >> 9) & m_q) << 8);
            var t0: u32 = v0 - q0 * 3; var t1: u32 = v1 - q1 * 3; var t2: u32 = v2 - q2 * 3; var t3: u32 = v3 - q3 * 3;
            var gs: u32 = W_gs[r0_g + gi];
            var gn: f32 = sGain[(gs >> g_sh) & 3] * gpu_unpack_f16_hi(gs);
            var x: UVec4 = X_q8[xb0 + c];
            a00 = a00 + (((gpu_dp4a(t0, x.x) + gpu_dp4a(t1, x.y) + gpu_dp4a(t2, x.z) + gpu_dp4a(t3, x.w)) as f32) * X_db[db0 + c2] + X_db[db0 + c2 + 1]) * gn;
            x = X_q8[xb0 + x_stride + c];
            a01 = a01 + (((gpu_dp4a(t0, x.x) + gpu_dp4a(t1, x.y) + gpu_dp4a(t2, x.z) + gpu_dp4a(t3, x.w)) as f32) * X_db[db0 + db_stride + c2] + X_db[db0 + db_stride + c2 + 1]) * gn;
            x = X_q8[xb0 + x_stride * 2 + c];
            a02 = a02 + (((gpu_dp4a(t0, x.x) + gpu_dp4a(t1, x.y) + gpu_dp4a(t2, x.z) + gpu_dp4a(t3, x.w)) as f32) * X_db[db0 + db_stride * 2 + c2] + X_db[db0 + db_stride * 2 + c2 + 1]) * gn;
            x = X_q8[xb0 + x_stride * 3 + c];
            a03 = a03 + (((gpu_dp4a(t0, x.x) + gpu_dp4a(t1, x.y) + gpu_dp4a(t2, x.z) + gpu_dp4a(t3, x.w)) as f32) * X_db[db0 + db_stride * 3 + c2] + X_db[db0 + db_stride * 3 + c2 + 1]) * gn;
            v0 = q0; v1 = q1; v2 = q2; v3 = q3;

            // Row 1
            q0 = ((((v0 & m_lo) * 171) >> 9) & m_q) | ((((((v0 >> 8) & m_lo) * 171) >> 9) & m_q) << 8);
            q1 = ((((v1 & m_lo) * 171) >> 9) & m_q) | ((((((v1 >> 8) & m_lo) * 171) >> 9) & m_q) << 8);
            q2 = ((((v2 & m_lo) * 171) >> 9) & m_q) | ((((((v2 >> 8) & m_lo) * 171) >> 9) & m_q) << 8);
            q3 = ((((v3 & m_lo) * 171) >> 9) & m_q) | ((((((v3 >> 8) & m_lo) * 171) >> 9) & m_q) << 8);
            t0 = v0 - q0 * 3; t1 = v1 - q1 * 3; t2 = v2 - q2 * 3; t3 = v3 - q3 * 3;
            gs = W_gs[r1_g + gi]; gn = sGain[(gs >> g_sh) & 3] * gpu_unpack_f16_hi(gs);
            x = X_q8[xb0 + c];
            a10 = a10 + (((gpu_dp4a(t0, x.x) + gpu_dp4a(t1, x.y) + gpu_dp4a(t2, x.z) + gpu_dp4a(t3, x.w)) as f32) * X_db[db0 + c2] + X_db[db0 + c2 + 1]) * gn;
            x = X_q8[xb0 + x_stride + c];
            a11 = a11 + (((gpu_dp4a(t0, x.x) + gpu_dp4a(t1, x.y) + gpu_dp4a(t2, x.z) + gpu_dp4a(t3, x.w)) as f32) * X_db[db0 + db_stride + c2] + X_db[db0 + db_stride + c2 + 1]) * gn;
            x = X_q8[xb0 + x_stride * 2 + c];
            a12 = a12 + (((gpu_dp4a(t0, x.x) + gpu_dp4a(t1, x.y) + gpu_dp4a(t2, x.z) + gpu_dp4a(t3, x.w)) as f32) * X_db[db0 + db_stride * 2 + c2] + X_db[db0 + db_stride * 2 + c2 + 1]) * gn;
            x = X_q8[xb0 + x_stride * 3 + c];
            a13 = a13 + (((gpu_dp4a(t0, x.x) + gpu_dp4a(t1, x.y) + gpu_dp4a(t2, x.z) + gpu_dp4a(t3, x.w)) as f32) * X_db[db0 + db_stride * 3 + c2] + X_db[db0 + db_stride * 3 + c2 + 1]) * gn;
            v0 = q0; v1 = q1; v2 = q2; v3 = q3;

            // Row 2
            q0 = ((((v0 & m_lo) * 171) >> 9) & m_q) | ((((((v0 >> 8) & m_lo) * 171) >> 9) & m_q) << 8);
            q1 = ((((v1 & m_lo) * 171) >> 9) & m_q) | ((((((v1 >> 8) & m_lo) * 171) >> 9) & m_q) << 8);
            q2 = ((((v2 & m_lo) * 171) >> 9) & m_q) | ((((((v2 >> 8) & m_lo) * 171) >> 9) & m_q) << 8);
            q3 = ((((v3 & m_lo) * 171) >> 9) & m_q) | ((((((v3 >> 8) & m_lo) * 171) >> 9) & m_q) << 8);
            t0 = v0 - q0 * 3; t1 = v1 - q1 * 3; t2 = v2 - q2 * 3; t3 = v3 - q3 * 3;
            gs = W_gs[r2_g + gi]; gn = sGain[(gs >> g_sh) & 3] * gpu_unpack_f16_hi(gs);
            x = X_q8[xb0 + c];
            a20 = a20 + (((gpu_dp4a(t0, x.x) + gpu_dp4a(t1, x.y) + gpu_dp4a(t2, x.z) + gpu_dp4a(t3, x.w)) as f32) * X_db[db0 + c2] + X_db[db0 + c2 + 1]) * gn;
            x = X_q8[xb0 + x_stride + c];
            a21 = a21 + (((gpu_dp4a(t0, x.x) + gpu_dp4a(t1, x.y) + gpu_dp4a(t2, x.z) + gpu_dp4a(t3, x.w)) as f32) * X_db[db0 + db_stride + c2] + X_db[db0 + db_stride + c2 + 1]) * gn;
            x = X_q8[xb0 + x_stride * 2 + c];
            a22 = a22 + (((gpu_dp4a(t0, x.x) + gpu_dp4a(t1, x.y) + gpu_dp4a(t2, x.z) + gpu_dp4a(t3, x.w)) as f32) * X_db[db0 + db_stride * 2 + c2] + X_db[db0 + db_stride * 2 + c2 + 1]) * gn;
            x = X_q8[xb0 + x_stride * 3 + c];
            a23 = a23 + (((gpu_dp4a(t0, x.x) + gpu_dp4a(t1, x.y) + gpu_dp4a(t2, x.z) + gpu_dp4a(t3, x.w)) as f32) * X_db[db0 + db_stride * 3 + c2] + X_db[db0 + db_stride * 3 + c2 + 1]) * gn;
            v0 = q0; v1 = q1; v2 = q2; v3 = q3;

            // Row 3
            q0 = ((((v0 & m_lo) * 171) >> 9) & m_q) | ((((((v0 >> 8) & m_lo) * 171) >> 9) & m_q) << 8);
            q1 = ((((v1 & m_lo) * 171) >> 9) & m_q) | ((((((v1 >> 8) & m_lo) * 171) >> 9) & m_q) << 8);
            q2 = ((((v2 & m_lo) * 171) >> 9) & m_q) | ((((((v2 >> 8) & m_lo) * 171) >> 9) & m_q) << 8);
            q3 = ((((v3 & m_lo) * 171) >> 9) & m_q) | ((((((v3 >> 8) & m_lo) * 171) >> 9) & m_q) << 8);
            t0 = v0 - q0 * 3; t1 = v1 - q1 * 3; t2 = v2 - q2 * 3; t3 = v3 - q3 * 3;
            gs = W_gs[r3_g + gi]; gn = sGain[(gs >> g_sh) & 3] * gpu_unpack_f16_hi(gs);
            x = X_q8[xb0 + c];
            a30 = a30 + (((gpu_dp4a(t0, x.x) + gpu_dp4a(t1, x.y) + gpu_dp4a(t2, x.z) + gpu_dp4a(t3, x.w)) as f32) * X_db[db0 + c2] + X_db[db0 + c2 + 1]) * gn;
            x = X_q8[xb0 + x_stride + c];
            a31 = a31 + (((gpu_dp4a(t0, x.x) + gpu_dp4a(t1, x.y) + gpu_dp4a(t2, x.z) + gpu_dp4a(t3, x.w)) as f32) * X_db[db0 + db_stride + c2] + X_db[db0 + db_stride + c2 + 1]) * gn;
            x = X_q8[xb0 + x_stride * 2 + c];
            a32 = a32 + (((gpu_dp4a(t0, x.x) + gpu_dp4a(t1, x.y) + gpu_dp4a(t2, x.z) + gpu_dp4a(t3, x.w)) as f32) * X_db[db0 + db_stride * 2 + c2] + X_db[db0 + db_stride * 2 + c2 + 1]) * gn;
            x = X_q8[xb0 + x_stride * 3 + c];
            a33 = a33 + (((gpu_dp4a(t0, x.x) + gpu_dp4a(t1, x.y) + gpu_dp4a(t2, x.z) + gpu_dp4a(t3, x.w)) as f32) * X_db[db0 + db_stride * 3 + c2] + X_db[db0 + db_stride * 3 + c2 + 1]) * gn;

            // Row 4 (q0..q3 are already in {0, 1, 2}!)
            gs = W_gs[r4_g + gi]; gn = sGain[(gs >> g_sh) & 3] * gpu_unpack_f16_hi(gs);
            x = X_q8[xb0 + c];
            a40 = a40 + (((gpu_dp4a(q0, x.x) + gpu_dp4a(q1, x.y) + gpu_dp4a(q2, x.z) + gpu_dp4a(q3, x.w)) as f32) * X_db[db0 + c2] + X_db[db0 + c2 + 1]) * gn;
            x = X_q8[xb0 + x_stride + c];
            a41 = a41 + (((gpu_dp4a(q0, x.x) + gpu_dp4a(q1, x.y) + gpu_dp4a(q2, x.z) + gpu_dp4a(q3, x.w)) as f32) * X_db[db0 + db_stride + c2] + X_db[db0 + db_stride + c2 + 1]) * gn;
            x = X_q8[xb0 + x_stride * 2 + c];
            a42 = a42 + (((gpu_dp4a(q0, x.x) + gpu_dp4a(q1, x.y) + gpu_dp4a(q2, x.z) + gpu_dp4a(q3, x.w)) as f32) * X_db[db0 + db_stride * 2 + c2] + X_db[db0 + db_stride * 2 + c2 + 1]) * gn;
            x = X_q8[xb0 + x_stride * 3 + c];
            a43 = a43 + (((gpu_dp4a(q0, x.x) + gpu_dp4a(q1, x.y) + gpu_dp4a(q2, x.z) + gpu_dp4a(q3, x.w)) as f32) * X_db[db0 + db_stride * 3 + c2] + X_db[db0 + db_stride * 3 + c2 + 1]) * gn;

            c = c + 32;
        }
    }

    let yb: u32 = b_tile * N;
    let t00: f32 = gpu_subgroup_add(a00); let t01: f32 = gpu_subgroup_add(a01); let t02: f32 = gpu_subgroup_add(a02); let t03: f32 = gpu_subgroup_add(a03);
    let t10: f32 = gpu_subgroup_add(a10); let t11: f32 = gpu_subgroup_add(a11); let t12: f32 = gpu_subgroup_add(a12); let t13: f32 = gpu_subgroup_add(a13);
    let t20: f32 = gpu_subgroup_add(a20); let t21: f32 = gpu_subgroup_add(a21); let t22: f32 = gpu_subgroup_add(a22); let t23: f32 = gpu_subgroup_add(a23);
    let t30: f32 = gpu_subgroup_add(a30); let t31: f32 = gpu_subgroup_add(a31); let t32: f32 = gpu_subgroup_add(a32); let t33: f32 = gpu_subgroup_add(a33);
    let t40: f32 = gpu_subgroup_add(a40); let t41: f32 = gpu_subgroup_add(a41); let t42: f32 = gpu_subgroup_add(a42); let t43: f32 = gpu_subgroup_add(a43);
    if lane == 0 && row0 < N {
        var osc: f32 = OutSc[out_off + row0];
        Y[yb + row0] = t00 * osc; Y[yb + N + row0] = t01 * osc; Y[yb + 2 * N + row0] = t02 * osc; Y[yb + 3 * N + row0] = t03 * osc;
        if row0 + 1 < N { osc = OutSc[out_off + row0 + 1]; Y[yb + row0 + 1] = t10 * osc; Y[yb + N + row0 + 1] = t11 * osc; Y[yb + 2 * N + row0 + 1] = t12 * osc; Y[yb + 3 * N + row0 + 1] = t13 * osc; }
        if row0 + 2 < N { osc = OutSc[out_off + row0 + 2]; Y[yb + row0 + 2] = t20 * osc; Y[yb + N + row0 + 2] = t21 * osc; Y[yb + 2 * N + row0 + 2] = t22 * osc; Y[yb + 3 * N + row0 + 2] = t23 * osc; }
        if row0 + 3 < N { osc = OutSc[out_off + row0 + 3]; Y[yb + row0 + 3] = t30 * osc; Y[yb + N + row0 + 3] = t31 * osc; Y[yb + 2 * N + row0 + 3] = t32 * osc; Y[yb + 3 * N + row0 + 3] = t33 * osc; }
        if row0 + 4 < N { osc = OutSc[out_off + row0 + 4]; Y[yb + row0 + 4] = t40 * osc; Y[yb + N + row0 + 4] = t41 * osc; Y[yb + 2 * N + row0 + 4] = t42 * osc; Y[yb + 3 * N + row0 + 4] = t43 * osc; }
    }
}

// 11. Batched B=4 Q8_0 x Q8_1 DP4A GEMM (K/V projections). Dispatch: ((N + 1) / 2, 1, 1).
fn puli_gemm_q8_0_b4(
    X_q8: const UVec4[:],
    X_db: const f32[:],
    W_q8: const UVec4[:],
    W_sc: const u32[:],
    cfg: const u32[:],       // [n_grps, N, q_off, s_off]
    Y: distinct f32[:],      // [4 * N]
) {
    gpu_workgroup(64, 1, 1);
    let wg: u32 = gpu_wg_x();
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;

    let n_grps: u32 = cfg[0];
    let N: u32 = cfg[1];
    let q_off: u32 = cfg[2];
    let s_off: u32 = cfg[3];
    let row: u32 = wg * 2 + wy;
    let n_pairs: u32 = n_grps >> 1;
    let is_hi: u32 = lane & 1;
    let x_stride: u32 = n_grps << 1;
    let db_stride: u32 = n_grps << 2;

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;

    if row < N {
        let qr: u32 = q_off + row * n_grps * 2;
        let sr: u32 = s_off + row * n_pairs;
        var g: u32 = lane;
        while g < n_grps {
            let w0: UVec4 = W_q8[qr + g * 2];
            let w1: UVec4 = W_q8[qr + g * 2 + 1];
            let sp: u32 = W_sc[sr + (g >> 1)];
            let sc: f32 = if is_hi == 0 { gpu_unpack_f16_lo(sp) } else { gpu_unpack_f16_hi(sp) };

            var x0: UVec4 = X_q8[g * 2]; var x1: UVec4 = X_q8[g * 2 + 1];
            acc0 = acc0 + (((gpu_dp4a(w0.x, x0.x) + gpu_dp4a(w0.y, x0.y) + gpu_dp4a(w0.z, x0.z) + gpu_dp4a(w0.w, x0.w)) as f32) * X_db[g * 4]
                         + ((gpu_dp4a(w1.x, x1.x) + gpu_dp4a(w1.y, x1.y) + gpu_dp4a(w1.z, x1.z) + gpu_dp4a(w1.w, x1.w)) as f32) * X_db[g * 4 + 2]) * sc;

            x0 = X_q8[x_stride + g * 2]; x1 = X_q8[x_stride + g * 2 + 1];
            acc1 = acc1 + (((gpu_dp4a(w0.x, x0.x) + gpu_dp4a(w0.y, x0.y) + gpu_dp4a(w0.z, x0.z) + gpu_dp4a(w0.w, x0.w)) as f32) * X_db[db_stride + g * 4]
                         + ((gpu_dp4a(w1.x, x1.x) + gpu_dp4a(w1.y, x1.y) + gpu_dp4a(w1.z, x1.z) + gpu_dp4a(w1.w, x1.w)) as f32) * X_db[db_stride + g * 4 + 2]) * sc;

            x0 = X_q8[x_stride * 2 + g * 2]; x1 = X_q8[x_stride * 2 + g * 2 + 1];
            acc2 = acc2 + (((gpu_dp4a(w0.x, x0.x) + gpu_dp4a(w0.y, x0.y) + gpu_dp4a(w0.z, x0.z) + gpu_dp4a(w0.w, x0.w)) as f32) * X_db[db_stride * 2 + g * 4]
                         + ((gpu_dp4a(w1.x, x1.x) + gpu_dp4a(w1.y, x1.y) + gpu_dp4a(w1.z, x1.z) + gpu_dp4a(w1.w, x1.w)) as f32) * X_db[db_stride * 2 + g * 4 + 2]) * sc;

            x0 = X_q8[x_stride * 3 + g * 2]; x1 = X_q8[x_stride * 3 + g * 2 + 1];
            acc3 = acc3 + (((gpu_dp4a(w0.x, x0.x) + gpu_dp4a(w0.y, x0.y) + gpu_dp4a(w0.z, x0.z) + gpu_dp4a(w0.w, x0.w)) as f32) * X_db[db_stride * 3 + g * 4]
                         + ((gpu_dp4a(w1.x, x1.x) + gpu_dp4a(w1.y, x1.y) + gpu_dp4a(w1.z, x1.z) + gpu_dp4a(w1.w, x1.w)) as f32) * X_db[db_stride * 3 + g * 4 + 2]) * sc;

            g = g + 32;
        }
    }
    let tot0: f32 = gpu_subgroup_add(acc0);
    let tot1: f32 = gpu_subgroup_add(acc1);
    let tot2: f32 = gpu_subgroup_add(acc2);
    let tot3: f32 = gpu_subgroup_add(acc3);
    if lane == 0 && row < N {
        Y[row] = tot0;
        Y[N + row] = tot1;
        Y[2 * N + row] = tot2;
        Y[3 * N + row] = tot3;
    }
}

// 12. Batched B=4 Q4_1 x Q8_1 DP4A GEMM (LM head). Dispatch: ((N + 3) / 4, 1, 1).
fn puli_gemm_q4_1_b4(
    X_q8: const UVec4[:],
    X_db: const f32[:],
    W_q4: const UVec4[:],
    W_dm: const u32[:],
    cfg: const u32[:],       // [n_grps, N]
    Y: distinct f32[:],      // [4 * N]
) {
    gpu_workgroup(128, 1, 1);
    let wg: u32 = gpu_wg_x();
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;

    let n_grps: u32 = cfg[0];
    let N: u32 = cfg[1];
    let row: u32 = wg * 4 + wy;
    let mask: u32 = 252645135; // 0x0F0F0F0F
    let x_stride: u32 = n_grps << 1;
    let db_stride: u32 = n_grps << 2;

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;

    if row < N {
        let r0: u32 = row * n_grps;
        var g: u32 = lane;
        while g < n_grps {
            let p: UVec4 = W_q4[r0 + g];
            let dm: u32 = W_dm[r0 + g];
            let d: f32 = gpu_unpack_f16_lo(dm);
            let m: f32 = gpu_unpack_f16_hi(dm);
            let l0: u32 = p.x & mask; let l1: u32 = p.y & mask; let l2: u32 = p.z & mask; let l3: u32 = p.w & mask;
            let h0: u32 = (p.x >> 4) & mask; let h1: u32 = (p.y >> 4) & mask; let h2: u32 = (p.z >> 4) & mask; let h3: u32 = (p.w >> 4) & mask;

            var x0: UVec4 = X_q8[g * 2]; var x1: UVec4 = X_q8[g * 2 + 1];
            acc0 = acc0 + d * (((gpu_dp4a(l0, x0.x) + gpu_dp4a(l1, x0.y) + gpu_dp4a(l2, x0.z) + gpu_dp4a(l3, x0.w)) as f32) * X_db[g * 4]
                             + ((gpu_dp4a(h0, x1.x) + gpu_dp4a(h1, x1.y) + gpu_dp4a(h2, x1.z) + gpu_dp4a(h3, x1.w)) as f32) * X_db[g * 4 + 2])
                        - m * (X_db[g * 4 + 1] + X_db[g * 4 + 3]);

            x0 = X_q8[x_stride + g * 2]; x1 = X_q8[x_stride + g * 2 + 1];
            acc1 = acc1 + d * (((gpu_dp4a(l0, x0.x) + gpu_dp4a(l1, x0.y) + gpu_dp4a(l2, x0.z) + gpu_dp4a(l3, x0.w)) as f32) * X_db[db_stride + g * 4]
                             + ((gpu_dp4a(h0, x1.x) + gpu_dp4a(h1, x1.y) + gpu_dp4a(h2, x1.z) + gpu_dp4a(h3, x1.w)) as f32) * X_db[db_stride + g * 4 + 2])
                        - m * (X_db[db_stride + g * 4 + 1] + X_db[db_stride + g * 4 + 3]);

            x0 = X_q8[x_stride * 2 + g * 2]; x1 = X_q8[x_stride * 2 + g * 2 + 1];
            acc2 = acc2 + d * (((gpu_dp4a(l0, x0.x) + gpu_dp4a(l1, x0.y) + gpu_dp4a(l2, x0.z) + gpu_dp4a(l3, x0.w)) as f32) * X_db[db_stride * 2 + g * 4]
                             + ((gpu_dp4a(h0, x1.x) + gpu_dp4a(h1, x1.y) + gpu_dp4a(h2, x1.z) + gpu_dp4a(h3, x1.w)) as f32) * X_db[db_stride * 2 + g * 4 + 2])
                        - m * (X_db[db_stride * 2 + g * 4 + 1] + X_db[db_stride * 2 + g * 4 + 3]);

            x0 = X_q8[x_stride * 3 + g * 2]; x1 = X_q8[x_stride * 3 + g * 2 + 1];
            acc3 = acc3 + d * (((gpu_dp4a(l0, x0.x) + gpu_dp4a(l1, x0.y) + gpu_dp4a(l2, x0.z) + gpu_dp4a(l3, x0.w)) as f32) * X_db[db_stride * 3 + g * 4]
                             + ((gpu_dp4a(h0, x1.x) + gpu_dp4a(h1, x1.y) + gpu_dp4a(h2, x1.z) + gpu_dp4a(h3, x1.w)) as f32) * X_db[db_stride * 3 + g * 4 + 2])
                        - m * (X_db[db_stride * 3 + g * 4 + 1] + X_db[db_stride * 3 + g * 4 + 3]);

            g = g + 32;
        }
    }
    let tot0: f32 = gpu_subgroup_add(acc0);
    let tot1: f32 = gpu_subgroup_add(acc1);
    let tot2: f32 = gpu_subgroup_add(acc2);
    let tot3: f32 = gpu_subgroup_add(acc3);
    if lane == 0 && row < N {
        Y[row] = tot0;
        Y[N + row] = tot1;
        Y[2 * N + row] = tot2;
        Y[3 * N + row] = tot3;
    }
}

// 13. Batched Parallel Argmax Stage 1: Dispatch (64, B, 1), wg_x = 256.
fn puli_argmax_p1_b(
    Logits: const f32[:],     // [B * V]
    cfg: const u32[:],        // [V]
    PartVal: distinct f32[:], // [B * 64]
    PartIdx: distinct u32[:], // [B * 64]
) {
    gpu_workgroup(256, 1, 1);
    var sVal: f32[256] = [0.0; 256];
    var sIdx: u32[256] = [0; 256];
    let wg: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let lx: u32 = gpu_lx();
    let V: u32 = cfg[0];
    let base: u32 = b * V;

    var best_v: f32 = -1.0e9;
    var best_i: u32 = 0;
    var i: u32 = wg * 256 + lx;
    while i < V {
        let v: f32 = Logits[base + i];
        if v > best_v { best_v = v; best_i = i; }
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
        PartVal[b * 64 + wg] = sVal[0];
        PartIdx[b * 64 + wg] = sIdx[0];
    }
}

// 14. Batched Parallel Argmax Stage 2 (100% race-free single WG): Dispatch (1, 1, 1), wg_x = 512.
//     Handles up to B=8 batch items simultaneously (64 threads per batch item, b = lx >> 6).
//     TokCfg = [tok0..tok7, C, gen_stride, B]
//     PosBuf = [pos, cur_len, gidx, record_flag]
fn puli_argmax_p2_b(
    PartVal: const f32[:],
    PartIdx: const u32[:],
    TokCfg: distinct u32[:],
    PosBuf: distinct u32[:],
    GenIds: distinct u32[:],
) {
    gpu_workgroup(512, 1, 1);
    var sVal: f32[512] = [0.0; 512];
    var sIdx: u32[512] = [0; 512];
    let lx: u32 = gpu_lx();
    let b: u32 = lx >> 6;      // 0..7
    let in_b: u32 = lx & 63;   // 0..63
    let B: u32 = TokCfg[10];
    if b < B {
        sVal[lx] = PartVal[b * 64 + in_b];
        sIdx[lx] = PartIdx[b * 64 + in_b];
    } else {
        sVal[lx] = -1.0e9;
        sIdx[lx] = 0;
    }
    gpu_barrier();

    var st: u32 = 32;
    while st > 0 {
        if in_b < st {
            if sVal[lx + st] > sVal[lx] {
                sVal[lx] = sVal[lx + st];
                sIdx[lx] = sIdx[lx + st];
            }
        }
        gpu_barrier();
        st = st >> 1;
    }
    let rec: u32 = PosBuf[3];
    let gidx: u32 = PosBuf[2];
    let gstride: u32 = TokCfg[9];
    if in_b == 0 && b < B {
        let nxt: u32 = sIdx[lx];
        if rec != 0 {
            GenIds[b * gstride + gidx] = nxt;
            TokCfg[b] = nxt;
        } else {
            GenIds[b * gstride] = nxt;
        }
    }
    gpu_barrier();
    if lx == 0 && rec != 0 {
        PosBuf[2] = gidx + 1;
        PosBuf[0] = PosBuf[0] + 1;
        PosBuf[1] = PosBuf[1] + 1;
    }
}

// 15. Batched B=8 Q8_0 x Q8_1 DP4A GEMM (K/V projections). Dispatch: ((N + 1) / 2, 1, 1).
fn puli_gemm_q8_0_b8(
    X_q8: const UVec4[:],
    X_db: const f32[:],
    W_q8: const UVec4[:],
    W_sc: const u32[:],
    cfg: const u32[:],       // [n_grps, N, q_off, s_off]
    Y: distinct f32[:],      // [8 * N]
) {
    gpu_workgroup(64, 1, 1);
    let wg: u32 = gpu_wg_x();
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;

    let n_grps: u32 = cfg[0];
    let N: u32 = cfg[1];
    let q_off: u32 = cfg[2];
    let s_off: u32 = cfg[3];
    let row: u32 = wg * 2 + wy;
    let n_pairs: u32 = n_grps >> 1;
    let is_hi: u32 = lane & 1;
    let x_stride: u32 = n_grps << 1;
    let db_stride: u32 = n_grps << 2;

    var acc0: f32 = 0.0; var acc1: f32 = 0.0; var acc2: f32 = 0.0; var acc3: f32 = 0.0;
    var acc4: f32 = 0.0; var acc5: f32 = 0.0; var acc6: f32 = 0.0; var acc7: f32 = 0.0;

    if row < N {
        let qr: u32 = q_off + row * n_grps * 2;
        let sr: u32 = s_off + row * n_pairs;
        var g: u32 = lane;
        while g < n_grps {
            let w0: UVec4 = W_q8[qr + g * 2];
            let w1: UVec4 = W_q8[qr + g * 2 + 1];
            let sp: u32 = W_sc[sr + (g >> 1)];
            let sc: f32 = if is_hi == 0 { gpu_unpack_f16_lo(sp) } else { gpu_unpack_f16_hi(sp) };

            var x0: UVec4 = X_q8[g * 2]; var x1: UVec4 = X_q8[g * 2 + 1];
            acc0 = acc0 + (((gpu_dp4a(w0.x, x0.x) + gpu_dp4a(w0.y, x0.y) + gpu_dp4a(w0.z, x0.z) + gpu_dp4a(w0.w, x0.w)) as f32) * X_db[g * 4]
                         + ((gpu_dp4a(w1.x, x1.x) + gpu_dp4a(w1.y, x1.y) + gpu_dp4a(w1.z, x1.z) + gpu_dp4a(w1.w, x1.w)) as f32) * X_db[g * 4 + 2]) * sc;
            x0 = X_q8[x_stride + g * 2]; x1 = X_q8[x_stride + g * 2 + 1];
            acc1 = acc1 + (((gpu_dp4a(w0.x, x0.x) + gpu_dp4a(w0.y, x0.y) + gpu_dp4a(w0.z, x0.z) + gpu_dp4a(w0.w, x0.w)) as f32) * X_db[db_stride + g * 4]
                         + ((gpu_dp4a(w1.x, x1.x) + gpu_dp4a(w1.y, x1.y) + gpu_dp4a(w1.z, x1.z) + gpu_dp4a(w1.w, x1.w)) as f32) * X_db[db_stride + g * 4 + 2]) * sc;
            x0 = X_q8[x_stride * 2 + g * 2]; x1 = X_q8[x_stride * 2 + g * 2 + 1];
            acc2 = acc2 + (((gpu_dp4a(w0.x, x0.x) + gpu_dp4a(w0.y, x0.y) + gpu_dp4a(w0.z, x0.z) + gpu_dp4a(w0.w, x0.w)) as f32) * X_db[db_stride * 2 + g * 4]
                         + ((gpu_dp4a(w1.x, x1.x) + gpu_dp4a(w1.y, x1.y) + gpu_dp4a(w1.z, x1.z) + gpu_dp4a(w1.w, x1.w)) as f32) * X_db[db_stride * 2 + g * 4 + 2]) * sc;
            x0 = X_q8[x_stride * 3 + g * 2]; x1 = X_q8[x_stride * 3 + g * 2 + 1];
            acc3 = acc3 + (((gpu_dp4a(w0.x, x0.x) + gpu_dp4a(w0.y, x0.y) + gpu_dp4a(w0.z, x0.z) + gpu_dp4a(w0.w, x0.w)) as f32) * X_db[db_stride * 3 + g * 4]
                         + ((gpu_dp4a(w1.x, x1.x) + gpu_dp4a(w1.y, x1.y) + gpu_dp4a(w1.z, x1.z) + gpu_dp4a(w1.w, x1.w)) as f32) * X_db[db_stride * 3 + g * 4 + 2]) * sc;
            x0 = X_q8[x_stride * 4 + g * 2]; x1 = X_q8[x_stride * 4 + g * 2 + 1];
            acc4 = acc4 + (((gpu_dp4a(w0.x, x0.x) + gpu_dp4a(w0.y, x0.y) + gpu_dp4a(w0.z, x0.z) + gpu_dp4a(w0.w, x0.w)) as f32) * X_db[db_stride * 4 + g * 4]
                         + ((gpu_dp4a(w1.x, x1.x) + gpu_dp4a(w1.y, x1.y) + gpu_dp4a(w1.z, x1.z) + gpu_dp4a(w1.w, x1.w)) as f32) * X_db[db_stride * 4 + g * 4 + 2]) * sc;
            x0 = X_q8[x_stride * 5 + g * 2]; x1 = X_q8[x_stride * 5 + g * 2 + 1];
            acc5 = acc5 + (((gpu_dp4a(w0.x, x0.x) + gpu_dp4a(w0.y, x0.y) + gpu_dp4a(w0.z, x0.z) + gpu_dp4a(w0.w, x0.w)) as f32) * X_db[db_stride * 5 + g * 4]
                         + ((gpu_dp4a(w1.x, x1.x) + gpu_dp4a(w1.y, x1.y) + gpu_dp4a(w1.z, x1.z) + gpu_dp4a(w1.w, x1.w)) as f32) * X_db[db_stride * 5 + g * 4 + 2]) * sc;
            x0 = X_q8[x_stride * 6 + g * 2]; x1 = X_q8[x_stride * 6 + g * 2 + 1];
            acc6 = acc6 + (((gpu_dp4a(w0.x, x0.x) + gpu_dp4a(w0.y, x0.y) + gpu_dp4a(w0.z, x0.z) + gpu_dp4a(w0.w, x0.w)) as f32) * X_db[db_stride * 6 + g * 4]
                         + ((gpu_dp4a(w1.x, x1.x) + gpu_dp4a(w1.y, x1.y) + gpu_dp4a(w1.z, x1.z) + gpu_dp4a(w1.w, x1.w)) as f32) * X_db[db_stride * 6 + g * 4 + 2]) * sc;
            x0 = X_q8[x_stride * 7 + g * 2]; x1 = X_q8[x_stride * 7 + g * 2 + 1];
            acc7 = acc7 + (((gpu_dp4a(w0.x, x0.x) + gpu_dp4a(w0.y, x0.y) + gpu_dp4a(w0.z, x0.z) + gpu_dp4a(w0.w, x0.w)) as f32) * X_db[db_stride * 7 + g * 4]
                         + ((gpu_dp4a(w1.x, x1.x) + gpu_dp4a(w1.y, x1.y) + gpu_dp4a(w1.z, x1.z) + gpu_dp4a(w1.w, x1.w)) as f32) * X_db[db_stride * 7 + g * 4 + 2]) * sc;
            g = g + 32;
        }
    }
    let tot0: f32 = gpu_subgroup_add(acc0); let tot1: f32 = gpu_subgroup_add(acc1);
    let tot2: f32 = gpu_subgroup_add(acc2); let tot3: f32 = gpu_subgroup_add(acc3);
    let tot4: f32 = gpu_subgroup_add(acc4); let tot5: f32 = gpu_subgroup_add(acc5);
    let tot6: f32 = gpu_subgroup_add(acc6); let tot7: f32 = gpu_subgroup_add(acc7);
    if lane == 0 && row < N {
        Y[row] = tot0; Y[N + row] = tot1; Y[2 * N + row] = tot2; Y[3 * N + row] = tot3;
        Y[4 * N + row] = tot4; Y[5 * N + row] = tot5; Y[6 * N + row] = tot6; Y[7 * N + row] = tot7;
    }
}

// 17. Batched B=8 Q4_1 x Q8_1 DP4A GEMM (LM head). Dispatch: ((N + 3) / 4, 1, 1).
fn puli_gemm_q4_1_b8(
    X_q8: const UVec4[:],
    X_db: const f32[:],
    W_q4: const UVec4[:],
    W_dm: const u32[:],
    cfg: const u32[:],       // [n_grps, N]
    Y: distinct f32[:],      // [8 * N]
) {
    gpu_workgroup(128, 1, 1);
    let wg: u32 = gpu_wg_x();
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;

    let n_grps: u32 = cfg[0];
    let N: u32 = cfg[1];
    let row: u32 = wg * 4 + wy;
    let mask: u32 = 252645135;
    let x_stride: u32 = n_grps << 1;
    let db_stride: u32 = n_grps << 2;

    var acc0: f32 = 0.0; var acc1: f32 = 0.0; var acc2: f32 = 0.0; var acc3: f32 = 0.0;
    var acc4: f32 = 0.0; var acc5: f32 = 0.0; var acc6: f32 = 0.0; var acc7: f32 = 0.0;

    if row < N {
        let r0: u32 = row * n_grps;
        var g: u32 = lane;
        while g < n_grps {
            let p: UVec4 = W_q4[r0 + g];
            let dm: u32 = W_dm[r0 + g];
            let d: f32 = gpu_unpack_f16_lo(dm);
            let m: f32 = gpu_unpack_f16_hi(dm);
            let l0: u32 = p.x & mask; let l1: u32 = p.y & mask; let l2: u32 = p.z & mask; let l3: u32 = p.w & mask;
            let h0: u32 = (p.x >> 4) & mask; let h1: u32 = (p.y >> 4) & mask; let h2: u32 = (p.z >> 4) & mask; let h3: u32 = (p.w >> 4) & mask;

            var x0: UVec4 = X_q8[g * 2]; var x1: UVec4 = X_q8[g * 2 + 1];
            acc0 = acc0 + d * (((gpu_dp4a(l0, x0.x) + gpu_dp4a(l1, x0.y) + gpu_dp4a(l2, x0.z) + gpu_dp4a(l3, x0.w)) as f32) * X_db[g * 4]
                             + ((gpu_dp4a(h0, x1.x) + gpu_dp4a(h1, x1.y) + gpu_dp4a(h2, x1.z) + gpu_dp4a(h3, x1.w)) as f32) * X_db[g * 4 + 2])
                        - m * (X_db[g * 4 + 1] + X_db[g * 4 + 3]);
            x0 = X_q8[x_stride + g * 2]; x1 = X_q8[x_stride + g * 2 + 1];
            acc1 = acc1 + d * (((gpu_dp4a(l0, x0.x) + gpu_dp4a(l1, x0.y) + gpu_dp4a(l2, x0.z) + gpu_dp4a(l3, x0.w)) as f32) * X_db[db_stride + g * 4]
                             + ((gpu_dp4a(h0, x1.x) + gpu_dp4a(h1, x1.y) + gpu_dp4a(h2, x1.z) + gpu_dp4a(h3, x1.w)) as f32) * X_db[db_stride + g * 4 + 2])
                        - m * (X_db[db_stride + g * 4 + 1] + X_db[db_stride + g * 4 + 3]);
            x0 = X_q8[x_stride * 2 + g * 2]; x1 = X_q8[x_stride * 2 + g * 2 + 1];
            acc2 = acc2 + d * (((gpu_dp4a(l0, x0.x) + gpu_dp4a(l1, x0.y) + gpu_dp4a(l2, x0.z) + gpu_dp4a(l3, x0.w)) as f32) * X_db[db_stride * 2 + g * 4]
                             + ((gpu_dp4a(h0, x1.x) + gpu_dp4a(h1, x1.y) + gpu_dp4a(h2, x1.z) + gpu_dp4a(h3, x1.w)) as f32) * X_db[db_stride * 2 + g * 4 + 2])
                        - m * (X_db[db_stride * 2 + g * 4 + 1] + X_db[db_stride * 2 + g * 4 + 3]);
            x0 = X_q8[x_stride * 3 + g * 2]; x1 = X_q8[x_stride * 3 + g * 2 + 1];
            acc3 = acc3 + d * (((gpu_dp4a(l0, x0.x) + gpu_dp4a(l1, x0.y) + gpu_dp4a(l2, x0.z) + gpu_dp4a(l3, x0.w)) as f32) * X_db[db_stride * 3 + g * 4]
                             + ((gpu_dp4a(h0, x1.x) + gpu_dp4a(h1, x1.y) + gpu_dp4a(h2, x1.z) + gpu_dp4a(h3, x1.w)) as f32) * X_db[db_stride * 3 + g * 4 + 2])
                        - m * (X_db[db_stride * 3 + g * 4 + 1] + X_db[db_stride * 3 + g * 4 + 3]);
            x0 = X_q8[x_stride * 4 + g * 2]; x1 = X_q8[x_stride * 4 + g * 2 + 1];
            acc4 = acc4 + d * (((gpu_dp4a(l0, x0.x) + gpu_dp4a(l1, x0.y) + gpu_dp4a(l2, x0.z) + gpu_dp4a(l3, x0.w)) as f32) * X_db[db_stride * 4 + g * 4]
                             + ((gpu_dp4a(h0, x1.x) + gpu_dp4a(h1, x1.y) + gpu_dp4a(h2, x1.z) + gpu_dp4a(h3, x1.w)) as f32) * X_db[db_stride * 4 + g * 4 + 2])
                        - m * (X_db[db_stride * 4 + g * 4 + 1] + X_db[db_stride * 4 + g * 4 + 3]);
            x0 = X_q8[x_stride * 5 + g * 2]; x1 = X_q8[x_stride * 5 + g * 2 + 1];
            acc5 = acc5 + d * (((gpu_dp4a(l0, x0.x) + gpu_dp4a(l1, x0.y) + gpu_dp4a(l2, x0.z) + gpu_dp4a(l3, x0.w)) as f32) * X_db[db_stride * 5 + g * 4]
                             + ((gpu_dp4a(h0, x1.x) + gpu_dp4a(h1, x1.y) + gpu_dp4a(h2, x1.z) + gpu_dp4a(h3, x1.w)) as f32) * X_db[db_stride * 5 + g * 4 + 2])
                        - m * (X_db[db_stride * 5 + g * 4 + 1] + X_db[db_stride * 5 + g * 4 + 3]);
            x0 = X_q8[x_stride * 6 + g * 2]; x1 = X_q8[x_stride * 6 + g * 2 + 1];
            acc6 = acc6 + d * (((gpu_dp4a(l0, x0.x) + gpu_dp4a(l1, x0.y) + gpu_dp4a(l2, x0.z) + gpu_dp4a(l3, x0.w)) as f32) * X_db[db_stride * 6 + g * 4]
                             + ((gpu_dp4a(h0, x1.x) + gpu_dp4a(h1, x1.y) + gpu_dp4a(h2, x1.z) + gpu_dp4a(h3, x1.w)) as f32) * X_db[db_stride * 6 + g * 4 + 2])
                        - m * (X_db[db_stride * 6 + g * 4 + 1] + X_db[db_stride * 6 + g * 4 + 3]);
            x0 = X_q8[x_stride * 7 + g * 2]; x1 = X_q8[x_stride * 7 + g * 2 + 1];
            acc7 = acc7 + d * (((gpu_dp4a(l0, x0.x) + gpu_dp4a(l1, x0.y) + gpu_dp4a(l2, x0.z) + gpu_dp4a(l3, x0.w)) as f32) * X_db[db_stride * 7 + g * 4]
                             + ((gpu_dp4a(h0, x1.x) + gpu_dp4a(h1, x1.y) + gpu_dp4a(h2, x1.z) + gpu_dp4a(h3, x1.w)) as f32) * X_db[db_stride * 7 + g * 4 + 2])
                        - m * (X_db[db_stride * 7 + g * 4 + 1] + X_db[db_stride * 7 + g * 4 + 3]);
            g = g + 32;
        }
    }
    let tot0: f32 = gpu_subgroup_add(acc0); let tot1: f32 = gpu_subgroup_add(acc1);
    let tot2: f32 = gpu_subgroup_add(acc2); let tot3: f32 = gpu_subgroup_add(acc3);
    let tot4: f32 = gpu_subgroup_add(acc4); let tot5: f32 = gpu_subgroup_add(acc5);
    let tot6: f32 = gpu_subgroup_add(acc6); let tot7: f32 = gpu_subgroup_add(acc7);
    if lane == 0 && row < N {
        Y[row] = tot0; Y[N + row] = tot1; Y[2 * N + row] = tot2; Y[3 * N + row] = tot3;
        Y[4 * N + row] = tot4; Y[5 * N + row] = tot5; Y[6 * N + row] = tot6; Y[7 * N + row] = tot7;
    }
}

// 18. Speculative block-verify KV write for sequence 0 at consecutive positions pos..pos+B-1.
//     Applies per-head k_norm + conditional interleaved RoPE and writes K_cache/V_cache.
//     Dispatch: (KV_H, B, 1); wg_x = 128.
fn puli_kv_write_verify(
    K_in: const f32[:],        // [B * kv_dim]
    V_in: const f32[:],        // [B * kv_dim]
    QKNorm: const f32[:],      // [n_layers * 256]
    CosSin: const f32[:],      // [max_seq * 128]
    cfg: const u32[:],         // [layer, H, KV_H, d_h, max_seq, use_rope, n_layers]
    pos_buf: const u32[:],     // [pos, cur_len, ...]
    K_cache: distinct u32[:],  // transposed [n_layers, KV_H, 64, max_seq] packed 2xF16
    V_cache: distinct u32[:],  // row-major  [n_layers, max_seq, KV_H, 64] packed 2xF16
) {
    gpu_workgroup(128, 1, 1);
    var sK: f32[128] = [0.0; 128];
    var sWarp: f32[4] = [0.0; 4];

    let kvh: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let layer: u32 = cfg[0];
    let KV_H: u32 = cfg[2];
    let max_seq: u32 = cfg[4];
    let use_rope: u32 = cfg[5];
    let pos: u32 = pos_buf[0] + b;
    let kv_dim: u32 = KV_H * 128;
    let kv_dim2: u32 = KV_H * 64;

    let kv: f32 = K_in[b * kv_dim + kvh * 128 + lx];
    let kss_w: f32 = gpu_subgroup_add(kv * kv);
    if lane == 0 { sWarp[wy] = kss_w; }
    gpu_barrier();
    let k_rstd: f32 = 1.0 / sqrt((sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3]) / 128.0 + 1.0e-5);
    sK[lx] = kv * k_rstd * QKNorm[layer * 256 + 128 + lx];
    gpu_barrier();

    let kv_dst: u32 = layer * max_seq * kv_dim2 + pos * kv_dim2 + kvh * 64;
    let k_base: u32 = (layer * KV_H + kvh) * 64 * max_seq;
    if lx < 64 {
        let k0: f32 = sK[2 * lx];
        let k1: f32 = sK[2 * lx + 1];
        var kr0: f32 = k0;
        var kr1: f32 = k1;
        if use_rope != 0 {
            let c_val: f32 = CosSin[pos * 128 + lx];
            let s_val: f32 = CosSin[pos * 128 + 64 + lx];
            kr0 = llama_rope_x0(k0, k1, c_val, s_val);
            kr1 = llama_rope_x1(k0, k1, c_val, s_val);
        }
        let v_src: u32 = b * kv_dim + kvh * 128;
        let v0: f32 = V_in[v_src + 2 * lx];
        let v1: f32 = V_in[v_src + 2 * lx + 1];
        K_cache[k_base + lx * max_seq + pos] = gpu_pack_f16(kr0, kr1);
        V_cache[kv_dst + lx] = gpu_pack_f16(v0, v1);
    }
}

// 19. Speculative block-verify causal GQA + sigmoid gate for sequence 0 at pos..pos+B-1.
//     Reads packed FP16 K_cache_ro/V_cache_ro causally for t in 0..(pos + b) after puli_kv_write_verify.
//     Dispatch: (H, B, 1); wg_x = 512.
fn puli_q_rope_gqa_gate_verify(
    Q_in: const f32[:],        // [B * H * 128]
    Gate: const f32[:],        // [B * H * 128]
    QKNorm: const f32[:],      // [n_layers * 256]
    CosSin: const f32[:],      // [max_seq * 128]
    cfg: const u32[:],         // [layer, H, KV_H, d_h, max_seq, use_rope, n_layers]
    pos_buf: const u32[:],     // [pos, cur_len, ...]
    K_cache_ro: const u32[:],  // transposed [n_layers, KV_H, 64, max_seq] packed 2xF16
    V_cache_ro: const u32[:],  // row-major  [n_layers, max_seq, KV_H, 64] packed 2xF16
    Out: distinct f32[:],      // [B * H * 128]
) {
    gpu_workgroup(512, 1, 1);
    var sQ: f32[128] = [0.0; 128];
    var sScore: f32[512] = [0.0; 512];
    var sWarp: f32[16] = [0.0; 16];
    var sVout: f32[512] = [0.0; 512];

    let h: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let layer: u32 = cfg[0];
    let H: u32 = cfg[1];
    let KV_H: u32 = cfg[2];
    let max_seq: u32 = cfg[4];
    let use_rope: u32 = cfg[5];
    let pos: u32 = pos_buf[0] + b;
    let cur_len: u32 = pos + 1;
    let kv_dim2: u32 = KV_H * 64;
    let n_q: u32 = H * 128;
    let gqa_ratio: u32 = H / KV_H;
    let kvh: u32 = h / gqa_ratio;
    let kv_layer_base: u32 = layer * max_seq * kv_dim2 + kvh * 64;
    let k_layer_base: u32 = (layer * KV_H + kvh) * 64 * max_seq;
    let qn_off: u32 = layer * 256;

    var qv: f32 = 0.0;
    if lx < 128 {
        qv = Q_in[b * n_q + h * 128 + lx];
    }
    let qss_w: f32 = gpu_subgroup_add(qv * qv);
    if lane == 0 && wy < 4 { sWarp[wy] = qss_w; }
    gpu_barrier();
    let q_rstd: f32 = 1.0 / sqrt((sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3]) / 128.0 + 1.0e-5);
    if lx < 128 {
        sQ[lx] = qv * q_rstd * QKNorm[qn_off + lx];
    }
    gpu_barrier();

    if lx < 64 && use_rope != 0 {
        let q0: f32 = sQ[2 * lx];
        let q1: f32 = sQ[2 * lx + 1];
        let c_val: f32 = CosSin[pos * 128 + lx];
        let s_val: f32 = CosSin[pos * 128 + 64 + lx];
        sQ[2 * lx] = llama_rope_x0(q0, q1, c_val, s_val);
        sQ[2 * lx + 1] = llama_rope_x1(q0, q1, c_val, s_val);
    }
    gpu_barrier();

    let d_i: u32 = lx & 127;
    let d_hi: u32 = d_i & 1;
    let grp: u32 = lx >> 7;
    let vb0: u32 = kv_layer_base + (d_i >> 1);
    var acc: f32 = 0.0;
    var run_m: f32 = -64.0;
    var run_l: f32 = 0.0;
    var tile: u32 = 0;
    while tile < cur_len {
        let t_tok: u32 = tile + lx;
        let rem: u32 = cur_len - tile;
        let t_cnt: u32 = if rem > 512 { 512 } else { rem };
        var local_mx: f32 = -64.0;
        if lx < t_cnt {
            var dot: f32 = 0.0;
            let kb: u32 = k_layer_base + t_tok;
            var d2: u32 = 0;
            while d2 < 64 {
                let pk0: u32 = K_cache_ro[kb + d2 * max_seq];
                let pk1: u32 = K_cache_ro[kb + (d2 + 1) * max_seq];
                dot = dot + sQ[d2 * 2]     * gpu_unpack_f16_lo(pk0)
                          + sQ[d2 * 2 + 1] * gpu_unpack_f16_hi(pk0)
                          + sQ[d2 * 2 + 2] * gpu_unpack_f16_lo(pk1)
                          + sQ[d2 * 2 + 3] * gpu_unpack_f16_hi(pk1);
                d2 = d2 + 2;
            }
            var sc: f32 = dot * 0.0883883476;
            if sc < -64.0 { sc = -64.0; }
            if sc > 64.0 { sc = 64.0; }
            sScore[lx] = sc;
            local_mx = sc;
        }
        let w_mx: f32 = gpu_subgroup_max(local_mx);
        gpu_barrier();
        if lane == 0 { sWarp[wy] = w_mx; }
        gpu_barrier();

        var g_mx: f32 = -64.0;
        if lane < 16 { g_mx = sWarp[lane]; }
        let tile_mx: f32 = gpu_subgroup_max(g_mx);
        let new_m: f32 = if tile == 0 { tile_mx } else if tile_mx > run_m { tile_mx } else { run_m };
        let alpha: f32 = if tile == 0 { 0.0 } else { exp(run_m - new_m) };

        var local_ex: f32 = 0.0;
        if lx < t_cnt {
            local_ex = exp(llama_softmax_shift(sScore[lx], new_m));
            sScore[lx] = local_ex;
        }
        let w_ex: f32 = gpu_subgroup_add(local_ex);
        gpu_barrier();
        if lane == 0 { sWarp[wy] = w_ex; }
        gpu_barrier();

        var g_ex: f32 = 0.0;
        if lane < 16 { g_ex = sWarp[lane]; }
        let tile_sum: f32 = gpu_subgroup_add(g_ex);

        acc = acc * alpha;
        var t: u32 = grp;
        while t < t_cnt {
            let pv: u32 = V_cache_ro[vb0 + (tile + t) * kv_dim2];
            let v_val: f32 = if d_hi != 0 { gpu_unpack_f16_hi(pv) } else { gpu_unpack_f16_lo(pv) };
            acc = acc + sScore[t] * v_val;
            t = t + 4;
        }
        run_l = run_l * alpha + tile_sum;
        run_m = new_m;
        gpu_barrier();
        tile = tile + 512;
    }

    let inv_sum: f32 = 1.0 / (run_l + 1.0e-12);
    sVout[lx] = acc;
    gpu_barrier();

    if lx < 128 {
        let v_sum: f32 = (sVout[lx] + sVout[128 + lx] + sVout[256 + lx] + sVout[384 + lx]) * inv_sum;
        let out_i: u32 = b * n_q + h * 128 + lx;
        let g_val: f32 = Gate[out_i];
        let sig: f32 = 1.0 / (1.0 + exp(-g_val));
        Out[out_i] = v_sum * sig;
    }
}

// 20. Capture target layer residual features for DFlash-2 KV injection.
//     Copies X[b * C + c] -> Feats[b * (5 * C) + tap * C + c].
//     Dispatch: (C / 256, B, 1); wg_x = 256.
fn puli_save_target_feat(
    X: const f32[:],           // [B * C]
    cfg: const u32[:],         // [C, tap]
    Feats: distinct f32[:],    // [B * 5 * C]
) {
    gpu_workgroup(256, 1, 1);
    let c: u32 = gpu_wg_x() * 256 + gpu_lx();
    let b: u32 = gpu_wg_y();
    let C: u32 = cfg[0];
    let tap: u32 = cfg[1];
    if c < C {
        Feats[b * 5 * C + tap * C + c] = X[b * C + c];
    }
}
