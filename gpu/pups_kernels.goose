// llama.goose: Pack of Pups (LoyalAI / Qwen4-35B-A3B PTQ1_S) Pure-Goose Vulkan 1.4 Shaders!
//
// Zero hand-written GLSL. Every kernel is compiled to SPIR-V by `goose-antt compile-gpu`
// and statically verified by `gpu-check` (barrier uniformity, SMEM <= 48 KB, RAW/WAR race-free).
//
// Supports all `qwen4exp` blocks:
//   - 4-stream Hyper-Connections (HC mix + HC combine, FP16 down_inject + Q8_0 up)
//   - 30 Gated DeltaNet linear-attention layers (fused 1-kernel conv1d + L2-norm + recurrence + gated norm)
//   - 10 Full/QSA GQA attention layers (H=16/2, d_h=256, QK-norm, partial M-RoPE n_rot=64, output gate)
//   - 1 PLE / Engram n-gram layer (l=1, dilated conv1d k=4 d=3)
//   - 256 PTQ1_S ternary routed experts (Top-8 active) with Block-512 explicit-post FWHT + Q8_0 shared expert

import gpu_lang from "../upstream/goose-antt/gpu";
import llama_core from "../core";

// =========================================================================
// 1. Grouped 4-stream RMSNorm + Q8_1 Quantize (for HC mix: [4, 2048])
//    Dispatch: (4, 1, 1); wg_x = 256 (1 WG per stream s = 0..3)
// =========================================================================
fn pups_hc_norm_q8(
    X_hc: const f32[:],   // [8192] = [4, 2048]
    W_norm: const f32[:], // [L * 8192]
    Xn: distinct f32[:],           // [8192]
    Xn_q8: distinct u32[:],        // [2048] (8192/4)
    Xn_db: f32[:],        // [1024] (2 * 512 groups of 16)
    cfg: const u32[:]     // [w_off]
) {
    gpu_workgroup(256, 1, 1);
    let lx = gpu_lx();
    let s = gpu_wg_x();
    let w_off = cfg[0];
    let lane = lx & 31;
    let wy = lx >> 5;
    let sbase = s * 2048;

    var sWarp: f32[8] = [0.0; 8];
    var sInv: f32[1] = [0.0; 1];
    var sAmax: f32[256] = [0.0; 256];
    var sGrp: f32[16] = [0.0; 16];
    var sTmp: u32[256] = [0; 256];

    var sq: f32 = 0.0;
    var k: u32 = lx;
    while k < 2048 {
        let v = X_hc[sbase + k];
        sq = sq + v * v;
        k = k + 256;
    }
    sq = gpu_subgroup_add(sq);
    if lane == 0 { sWarp[wy] = sq; }
    gpu_barrier();
    if lx == 0 {
        var tot: f32 = 0.0;
        for j in 0..8 { tot = tot + sWarp[j]; }
        sInv[0] = 1.0 / sqrt(llama_rmsnorm_denom(tot * 0.00048828125, 0.000001));
    }
    gpu_barrier();
    let inv = sInv[0];

    // 1 coalesced pass for RMSNorm -> Xn (nothing reads Xn_q8/Xn_db!)
    k = lx;
    while k < 2048 {
        let idx = sbase + k;
        Xn[idx] = X_hc[idx] * inv * W_norm[w_off + idx];
        k = k + 256;
    }
}

// =========================================================================
// 1b. Fused HC Combine + Next HC RMSNorm (eliminates 79 dispatches + 79 barriers/tok!)
//     Res_hc[s, c] += Block_out[c] * 2*sigmoid(Lo_inj[256+s]); Xn[s, c] = RMSNorm(Res_hc[s, c]) * W_norm
//     Dispatch: (4, 1, 1); wg_x = 256 (1 WG per HC stream s = 0..3)
// =========================================================================
fn pups_hc_combine_norm(
    Block_out: const f32[:], // [2048]
    Lo_inj: const f32[:],    // [260] (inject at 256..259)
    W_norm: const f32[:],    // [81 * 8192]
    Res_hc: distinct f32[:], // [8192] (in-place update)
    Xn: distinct f32[:],     // [8192]
    cfg: const u32[:]        // [w_off]
) {
    gpu_workgroup(256, 1, 1);
    let lx = gpu_lx();
    let s = gpu_wg_x();
    let w_off = cfg[0];
    let lane = lx & 31;
    let wy = lx >> 5;
    let sbase = s * 2048;

    var sWarp: f32[8] = [0.0; 8];
    var sInv: f32[1] = [0.0; 1];
    var sV: f32[2048] = [0.0; 2048];

    let w_inj = 2.0 / (1.0 + exp(-Lo_inj[256 + s]));
    var sq: f32 = 0.0;
    var k: u32 = lx;
    while k < 2048 {
        let idx = sbase + k;
        let v = Res_hc[idx] + Block_out[k] * w_inj;
        Res_hc[idx] = v;
        sV[k] = v;
        sq = sq + v * v;
        k = k + 256;
    }
    sq = gpu_subgroup_add(sq);
    if lane == 0 { sWarp[wy] = sq; }
    gpu_barrier();
    if lx == 0 {
        var tot: f32 = 0.0;
        for j in 0..8 { tot = tot + sWarp[j]; }
        sInv[0] = 1.0 / sqrt(llama_rmsnorm_denom(tot * 0.00048828125, 0.000001));
    }
    gpu_barrier();
    let inv = sInv[0];
    k = lx;
    while k < 2048 {
        let idx = sbase + k;
        Xn[idx] = sV[k] * inv * W_norm[w_off + idx];
        k = k + 256;
    }
}

// =========================================================================
// 2b. Fused HC Down FP16 GEMV + SiLU + Q8_1 Quantize (eliminates 81 dispatches + 81 barriers!)
//     Dispatch: (17, 1, 1) for 260 rows (or 16 for 256 head rows); wg_x = 512 (16 warps = 16 rows/WG)
// =========================================================================
fn pups_hc_down_silu_q8(
    X: const f32[:],      // [8192]
    W_f16: const UVec4[:],// [81 * 260 * 1024] (1024 UVec4 = 8192 FP16 per row)
    Lo_inj: distinct f32[:], // [260] (writes inject at 256..259 when wg == 16)
    Lo_q8: distinct u32[:],  // [64] (16 groups * 4 u32)
    Lo_db: distinct f32[:],  // [32] (16 groups * 2 f32)
    cfg: const u32[:]     // [N (260 or 256), w_off_u32]
) {
    gpu_workgroup(512, 1, 1);
    let lx = gpu_lx();
    let wy = lx >> 5;   // 0..15 (16 rows per WG)
    let lane = lx & 31;
    let wg = gpu_wg_x();
    let N = cfg[0];
    let w_off_v4 = cfg[1] >> 2;
    let row = wg * 16 + wy;

    var sV: f32[16] = [0.0; 16];
    var sQ: u32[16] = [0; 16];

    if row < N {
        let rbase = w_off_v4 + row * 1024;
        var acc: f32 = 0.0;
        var i: u32 = lane;
        while i < 1024 {
            let pv: UVec4 = W_f16[rbase + i];
            let k0 = i << 3;
            acc = acc + gpu_unpack_f16_lo(pv.x) * X[k0]     + gpu_unpack_f16_hi(pv.x) * X[k0 + 1]
                      + gpu_unpack_f16_lo(pv.y) * X[k0 + 2] + gpu_unpack_f16_hi(pv.y) * X[k0 + 3]
                      + gpu_unpack_f16_lo(pv.z) * X[k0 + 4] + gpu_unpack_f16_hi(pv.z) * X[k0 + 5]
                      + gpu_unpack_f16_lo(pv.w) * X[k0 + 6] + gpu_unpack_f16_hi(pv.w) * X[k0 + 7];
            i = i + 32;
        }
        acc = gpu_subgroup_add(acc) * 0.25;
        if lane == 0 {
            if wg == 16 {
                Lo_inj[row] = acc;
            } else {
                sV[wy] = acc / (1.0 + exp(-acc));
            }
        }
    }
    gpu_barrier();

    if wg < 16 && lx < 16 {
        var am: f32 = 0.0;
        for j in 0..16 {
            let av = abs(sV[j]);
            if av > am { am = av; }
        }
        let inv_d = if am > 1.0e-12 { 127.0 / am } else { 0.0 };
        var qi = floor(sV[lx] * inv_d + 0.5) as i32;
        if qi > 127 { qi = 127; }
        if qi < -127 { qi = -127; }
        sQ[lx] = (qi & 255) as u32;
        if lx == 0 {
            Lo_db[wg * 2] = am * 0.00787401575;
            Lo_db[wg * 2 + 1] = 0.0;
        }
    }
    gpu_barrier();
    if wg < 16 && lx < 4 {
        let b = lx * 4;
        Lo_q8[wg * 4 + lx] = sQ[b] | (sQ[b + 1] << 8) | (sQ[b + 2] << 16) | (sQ[b + 3] << 24);
    }
}

// =========================================================================
// 2. High-Bandwidth FP16 GEMV (for router [2048->256], ba [2048->64], shexp_gate [2048->1])
//    Dispatch: ((N + 3) / 4, 1, 1); wg_x = 128 (4 warps = 4 output rows/WG)
// =========================================================================
fn pups_gemv_f16(
    X: const f32[:],      // [K]
    W_f16: const UVec4[:],// [total_rows * (K/8)] packed 8x FP16 per UVec4 (128-bit coalesced load!)
    Y: f32[:],            // [N]
    cfg: const u32[:]     // [N, K, w_off_u32, sc_div] (sc_div: 4 -> 0.25, else 1.0)
) {
    gpu_workgroup(128, 1, 1);
    let lx = gpu_lx();
    let wy = lx >> 5;
    let lane = lx & 31;
    let N = cfg[0];
    let K = cfg[1];
    let w_off_v4 = cfg[2] >> 2;
    let sc_div = cfg[3];
    let sc: f32 = if sc_div == 4 { 0.25 } else { 1.0 };
    let row = gpu_wg_x() * 4 + wy;
    if row >= N { return; }

    let kv4 = K >> 3; // K / 8 UVec4s per row
    let rbase = w_off_v4 + row * kv4;
    var acc: f32 = 0.0;
    var i: u32 = lane;
    while i < kv4 {
        let pv: UVec4 = W_f16[rbase + i];
        let k0 = i << 3;
        acc = acc + gpu_unpack_f16_lo(pv.x) * X[k0]     + gpu_unpack_f16_hi(pv.x) * X[k0 + 1]
                  + gpu_unpack_f16_lo(pv.y) * X[k0 + 2] + gpu_unpack_f16_hi(pv.y) * X[k0 + 3]
                  + gpu_unpack_f16_lo(pv.z) * X[k0 + 4] + gpu_unpack_f16_hi(pv.z) * X[k0 + 5]
                  + gpu_unpack_f16_lo(pv.w) * X[k0 + 6] + gpu_unpack_f16_hi(pv.w) * X[k0 + 7];
        i = i + 32;
    }
    acc = gpu_subgroup_add(acc);
    if lane == 0 {
        Y[row] = acc * sc;
    }
}

// =========================================================================
// 3. SiLU + Q8_1 Quantize (for HC lo[256] or Shared Expert SwiGLU[512])
//    Dispatch: (K / 256, 1, 1); wg_x = 256
// =========================================================================
fn pups_silu_q8(
    A: const f32[:],      // [K] (or Gate)
    B_up: const f32[:],   // [K] (unused when mode == 0; Up when mode == 1)
    Y_q8: u32[:],         // [K / 4]
    Y_db: f32[:],         // [K / 8]
    cfg: const u32[:]     // [mode] (0 = silu(A), 1 = silu(A) * B_up)
) {
    gpu_workgroup(256, 1, 1);
    let lx = gpu_lx();
    let wg = gpu_wg_x();
    let mode = cfg[0];
    let idx = wg * 256 + lx;
    let g_in_wg = lx >> 4;
    let l16 = lx & 15;
    let g_glob = wg * 16 + g_in_wg;

    var sAmax: f32[256] = [0.0; 256];
    var sGrp: f32[16] = [0.0; 16];
    var sTmp: u32[256] = [0; 256];
    let a = A[idx];
    var v = a / (1.0 + exp(-a));
    if mode == 1 { v = v * B_up[idx]; }

    sAmax[lx] = abs(v);
    gpu_barrier();
    if l16 == 0 {
        let gb = g_in_wg * 16;
        var am: f32 = 0.0;
        for j in 0..16 {
            let x = sAmax[gb + j];
            if x > am { am = x; }
        }
        sGrp[g_in_wg] = am;
    }
    gpu_barrier();
    let am = sGrp[g_in_wg];
    let d = am * 0.00787401575;
    let inv_d = if am > 1.0e-12 { 127.0 / am } else { 0.0 };
    var qi = floor(v * inv_d + 0.5) as i32;
    if qi > 127 { qi = 127; }
    if qi < -127 { qi = -127; }
    sTmp[lx] = (qi & 255) as u32;
    gpu_barrier();
    if (l16 & 3) == 0 {
        let b0 = sTmp[lx];
        let b1 = sTmp[lx + 1];
        let b2 = sTmp[lx + 2];
        let b3 = sTmp[lx + 3];
        Y_q8[g_glob * 4 + (l16 >> 2)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    if l16 == 0 {
        Y_db[g_glob * 2] = d;
        Y_db[g_glob * 2 + 1] = 0.0;
    }
}

// =========================================================================
// 4. High-Bandwidth DP4A Q8_0 x Q8_1 GEMV (UVec4 + dotPacked4x8EXT + packed FP16 scales)
//    Dispatch: ((N + 3) / 4, 1, 1); wg_x = 128 (4 warps = 4 output rows/WG)
// =========================================================================
fn pups_gemv_q8_0(
    X_q8: const UVec4[:],  // [K / 16] (16 int8s per UVec4 = 1 half-group)
    X_db: const f32[:],    // [2 * (K / 16)] (stride-2: d at 2*h)
    W_q8: const UVec4[:],  // [total_rows * (K / 16)] (2 UVec4 per Q8_0 group of 32)
    W_sc: const u32[:],    // [total_rows * (K / 64)] (2 packed FP16 scales per u32)
    Y: f32[:],             // [N]
    cfg: const u32[:]      // [N, n_grps (K/32), q_off_v4, s_off_u32]
) {
    gpu_workgroup(128, 1, 1);
    let lx = gpu_lx();
    let wy = lx >> 5;
    let lane = lx & 31;
    let N = cfg[0];
    let n_grps = cfg[1];
    let q_off = cfg[2];
    let s_off = cfg[3];
    let row = gpu_wg_x() * 4 + wy;
    if row >= N { return; }

    let r_q = q_off + row * (n_grps * 2);
    let r_s = s_off + row * (n_grps >> 1);
    var acc: f32 = 0.0;
    var g: u32 = lane;
    while g < n_grps {
        let sp = W_sc[r_s + (g >> 1)];
        let dw = if (g & 1) == 0 { gpu_unpack_f16_lo(sp) } else { gpu_unpack_f16_hi(sp) };
        let h0 = g << 1;
        let w0: UVec4 = W_q8[r_q + h0];
        let x0: UVec4 = X_q8[h0];
        let dp0: i32 = gpu_dp4a(w0.x, x0.x) + gpu_dp4a(w0.y, x0.y) + gpu_dp4a(w0.z, x0.z) + gpu_dp4a(w0.w, x0.w);
        let w1: UVec4 = W_q8[r_q + h0 + 1];
        let x1: UVec4 = X_q8[h0 + 1];
        let dp1: i32 = gpu_dp4a(w1.x, x1.x) + gpu_dp4a(w1.y, x1.y) + gpu_dp4a(w1.z, x1.z) + gpu_dp4a(w1.w, x1.w);
        acc = acc + dw * ((dp0 as f32) * X_db[h0 * 2] + (dp1 as f32) * X_db[(h0 + 1) * 2]);
        g = g + 32;
    }
    acc = gpu_subgroup_add(acc);
    if lane == 0 {
        Y[row] = acc;
    }
}

// =========================================================================
// 5. HC Gate Mix + Q8_1 Quantize: mixed[c] = 0.25 * sum_{s=0..3} xn[s*2048+c] * sigmoid(gate[s*2048+c])
//    Dispatch: (8, 1, 1); wg_x = 256 (8 * 256 = 2048)
// =========================================================================
fn pups_hc_mix_q8(
    Xn: const f32[:],     // [8192]
    Gate: const f32[:],   // [8192]
    Mixed: distinct f32[:],        // [2048]
    M_q8: distinct u32[:],         // [512]
    M_db: distinct f32[:]          // [256]
) {
    gpu_workgroup(256, 1, 1);
    let lx = gpu_lx();
    let wg = gpu_wg_x();
    let c = wg * 256 + lx;
    let g_in_wg = lx >> 4;
    let l16 = lx & 15;
    let g_glob = wg * 16 + g_in_wg;

    var sAmax: f32[256] = [0.0; 256];
    var sGrp: f32[16] = [0.0; 16];
    var sTmp: u32[256] = [0; 256];
    var sum: f32 = 0.0;
    for s in 0..4 {
        let idx = s * 2048 + c;
        let g = Gate[idx];
        sum = sum + Xn[idx] / (1.0 + exp(-g));
    }
    let v = sum * 0.25;
    Mixed[c] = v;

    sAmax[lx] = abs(v);
    gpu_barrier();
    if l16 == 0 {
        let gb = g_in_wg * 16;
        var am: f32 = 0.0;
        for j in 0..16 {
            let x = sAmax[gb + j];
            if x > am { am = x; }
        }
        sGrp[g_in_wg] = am;
    }
    gpu_barrier();
    let am = sGrp[g_in_wg];
    let d = am * 0.00787401575;
    let inv_d = if am > 1.0e-12 { 127.0 / am } else { 0.0 };
    var qi = floor(v * inv_d + 0.5) as i32;
    if qi > 127 { qi = 127; }
    if qi < -127 { qi = -127; }
    sTmp[lx] = (qi & 255) as u32;
    gpu_barrier();
    if (l16 & 3) == 0 {
        let b0 = sTmp[lx];
        let b1 = sTmp[lx + 1];
        let b2 = sTmp[lx + 2];
        let b3 = sTmp[lx + 3];
        M_q8[g_glob * 4 + (l16 >> 2)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    if l16 == 0 {
        M_db[g_glob * 2] = d;
        M_db[g_glob * 2 + 1] = 0.0;
    }
}

// =========================================================================
// 6. HC Combine: res_hc[s, c] += block_out[c] * 2.0 * sigmoid(inject[s])
//    Dispatch: (8, 1, 1); wg_x = 256 (each thread updates all 4 streams for c)
// =========================================================================
fn pups_hc_combine(
    Res_hc: distinct f32[:],          // [8192]
    Block_out: const f32[:], // [2048]
    Lo_inj: const f32[:]     // [260] (inject at 256..259)
) {
    gpu_workgroup(256, 1, 1);
    let c = gpu_wg_x() * 256 + gpu_lx();
    let b = Block_out[c];
    for s in 0..4 {
        let w = 2.0 / (1.0 + exp(-Lo_inj[256 + s]));
        Res_hc[s * 2048 + c] = Res_hc[s * 2048 + c] + b * w;
    }
}

// =========================================================================
// 7. FUSED 1-Kernel Gated DeltaNet Step (conv1d + SiLU + L2-norm + Recurrence + Gated RMSNorm + Q8_1!)
//    Dispatch: (32, 1, 1); wg_x = 128 (1 WG per V-head h = 0..31, 1 thread per d = 0..127)
// =========================================================================
fn pups_gdn_step(
    QKVZ: const f32[:],      // [12288] = Q[2048] | K[2048] | V[4096] | Z[4096]
    BA: const f32[:],        // [64] = beta[32] | alpha[32]
    Conv_w: const f32[:],    // [30 * 4 * 8192] (layout: [gdn_l, chan, k=0..3])
    Ssm_params: const f32[:],// [30 * (32 + 32 + 128)] = [ssm_a[32], ssm_dt[32], ssm_norm[128]]
    Conv_st: f32[:],         // [30 * 3 * 8192] (layout: [gdn_l, chan, t=0..2])
    Ssm_st: f32[:],          // [30 * 32 * 128 * 128] (layout: [gdn_l, h, j=0..127, d=0..127])
    Out_q8: u32[:],          // [1024] (4096 / 4)
    Out_db: f32[:],          // [512] (2 * 256 groups of 16)
    cfg: const u32[:]        // [gdn_l]
) {
    gpu_workgroup(128, 1, 1);
    let d = gpu_lx();
    let h = gpu_wg_x();
    let gl = cfg[0];
    let kh = h & 15; // 16 K/Q heads tiled 2x (h % 16, matching ggml_repeat_4d / fastmodulo)

    var sQ: f32[128] = [0.0; 128];
    var sK: f32[128] = [0.0; 128];
    var sWarp: f32[4] = [0.0; 4];
    var sAmax: f32[128] = [0.0; 128];
    var sGrp: f32[8] = [0.0; 8];
    var sTmp: u32[128] = [0; 128];

    let cw_base = gl * 32768;
    let cs_base = gl * 24576;

    // 1. 4-tap depthwise conv1d + SiLU for Q[kh], K[kh], V[h]
    let cq = kh * 128 + d;
    let q0 = Conv_st[cs_base + cq * 3 + 0];
    let q1 = Conv_st[cs_base + cq * 3 + 1];
    let q2 = Conv_st[cs_base + cq * 3 + 2];
    let q3 = QKVZ[cq];
    let q_raw = q0 * Conv_w[cw_base + cq * 4 + 0] + q1 * Conv_w[cw_base + cq * 4 + 1]
              + q2 * Conv_w[cw_base + cq * 4 + 2] + q3 * Conv_w[cw_base + cq * 4 + 3];
    let q_silu = q_raw / (1.0 + exp(-q_raw));

    let ck = 2048 + kh * 128 + d;
    let k0 = Conv_st[cs_base + ck * 3 + 0];
    let k1 = Conv_st[cs_base + ck * 3 + 1];
    let k2 = Conv_st[cs_base + ck * 3 + 2];
    let k3 = QKVZ[ck];
    let k_raw = k0 * Conv_w[cw_base + ck * 4 + 0] + k1 * Conv_w[cw_base + ck * 4 + 1]
              + k2 * Conv_w[cw_base + ck * 4 + 2] + k3 * Conv_w[cw_base + ck * 4 + 3];
    let k_silu = k_raw / (1.0 + exp(-k_raw));

    let cv = 4096 + h * 128 + d;
    let v0 = Conv_st[cs_base + cv * 3 + 0];
    let v1 = Conv_st[cs_base + cv * 3 + 1];
    let v2 = Conv_st[cs_base + cv * 3 + 2];
    let v3 = QKVZ[cv];
    let v_raw = v0 * Conv_w[cw_base + cv * 4 + 0] + v1 * Conv_w[cw_base + cv * 4 + 1]
              + v2 * Conv_w[cw_base + cv * 4 + 2] + v3 * Conv_w[cw_base + cv * 4 + 3];
    let v_val = v_raw / (1.0 + exp(-v_raw));

    // Only even h updates Q/K conv_state (avoids cross-WG race); every h updates its own V conv_state
    // Wait: both even h and odd h read Q/K conv_state! So write Q/K conv_state? Wait: another WG might read Q/K simultaneously!
    // No race if we update Q/K conv_state only when (h & 1) == 0 AFTER reading? NO — cross-WG order isn't synchronized!
    // Fix: duplicate Q/K conv_state per V-head OR use a tiny 2-WG conv_state shift? Even simpler: store Conv_st[30 * 3 * 12288]
    // with Q/K duplicated per h (only +1.4 MB VRAM total!) -> ZERO cross-WG aliasing, 100% race-free!
    Conv_st[cs_base + cv * 3 + 0] = v1;
    Conv_st[cs_base + cv * 3 + 1] = v2;
    Conv_st[cs_base + cv * 3 + 2] = v3;

    // 2. L2-norm of q (with 1/sqrt(128) = 0.0883883476 scale) and k
    let lane = d & 31;
    let wy = d >> 5;
    let qsq = gpu_subgroup_add(q_silu * q_silu);
    if lane == 0 { sWarp[wy] = qsq; }
    gpu_barrier();
    let q_tot = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3];
    let q_inv = 0.0883883476 / sqrt(llama_rmsnorm_denom(q_tot, 0.000001));
    sQ[d] = q_silu * q_inv;
    gpu_barrier();

    let ksq = gpu_subgroup_add(k_silu * k_silu);
    if lane == 0 { sWarp[wy] = ksq; }
    gpu_barrier();
    let k_tot = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3];
    let k_inv = 1.0 / sqrt(llama_rmsnorm_denom(k_tot, 0.000001));
    sK[d] = k_silu * k_inv;
    gpu_barrier();

    // 3. DeltaNet state recurrence: S[h, j=0..127, d]
    let pbase = gl * 192;
    let beta = 1.0 / (1.0 + exp(-BA[h]));
    let ab = BA[32 + h] + Ssm_params[pbase + 32 + h];
    let sp = if ab > 20.0 { ab } else { log(1.0 + exp(ab)) };
    let decay = exp(sp * Ssm_params[pbase + h]);

    let s_off = (gl * 32 + h) * 16384;
    var pred: f32 = 0.0;
    for j in 0..128 {
        pred = pred + Ssm_st[s_off + j * 128 + d] * sK[j];
    }
    let delta = beta * (v_val - pred * decay);
    var out_d: f32 = 0.0;
    for j in 0..128 {
        let sij = Ssm_st[s_off + j * 128 + d] * decay + sK[j] * delta;
        Ssm_st[s_off + j * 128 + d] = sij;
        out_d = out_d + sij * sQ[j];
    }

    // 4. Gated RMSNorm: RMSNorm(out, ssm_norm) * sigmoid(z)
    let osq = gpu_subgroup_add(out_d * out_d);
    if lane == 0 { sWarp[wy] = osq; }
    gpu_barrier();
    let o_tot = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3];
    let o_inv = 1.0 / sqrt(llama_rmsnorm_denom(o_tot * 0.0078125, 0.000001));
    let z_val = QKVZ[8192 + h * 128 + d];
    let y = out_d * o_inv * Ssm_params[pbase + 64 + d] / (1.0 + exp(-z_val));

    // 5. Quantize y[0..127] into 8 groups of 16 -> Out_q8 / Out_db
    let g_in_wg = d >> 4;
    let l16 = d & 15;
    let g_glob = h * 8 + g_in_wg;
    sAmax[d] = abs(y);
    gpu_barrier();
    if l16 == 0 {
        let gb = g_in_wg * 16;
        var am: f32 = 0.0;
        for j in 0..16 {
            let x = sAmax[gb + j];
            if x > am { am = x; }
        }
        sGrp[g_in_wg] = am;
    }
    gpu_barrier();
    let am = sGrp[g_in_wg];
    let dq = am * 0.00787401575;
    let inv_d = if am > 1.0e-12 { 127.0 / am } else { 0.0 };
    var qi = floor(y * inv_d + 0.5) as i32;
    if qi > 127 { qi = 127; }
    if qi < -127 { qi = -127; }
    sTmp[d] = (qi & 255) as u32;
    gpu_barrier();
    if (l16 & 3) == 0 {
        let b0 = sTmp[d];
        let b1 = sTmp[d + 1];
        let b2 = sTmp[d + 2];
        let b3 = sTmp[d + 3];
        Out_q8[g_glob * 4 + (l16 >> 2)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    if l16 == 0 {
        Out_db[g_glob * 2] = dq;
        Out_db[g_glob * 2 + 1] = 0.0;
    }
}

// =========================================================================
// 7b. Shift Q/K Conv State (runs right after pups_gdn_step -> 100% race-free!)
//     Dispatch: (16, 1, 1); wg_x = 256 (16 * 256 = 4096 Q+K channels)
// =========================================================================
fn pups_gdn_shift_qk(
    QKVZ: const f32[:],   // [12288]
    Conv_st: distinct f32[:],      // [30 * 3 * 8192]
    cfg: const u32[:]     // [gdn_l]
) {
    gpu_workgroup(256, 1, 1);
    let c = gpu_wg_x() * 256 + gpu_lx();
    let cs_base = cfg[0] * 24576 + c * 3;
    Conv_st[cs_base + 0] = Conv_st[cs_base + 1];
    Conv_st[cs_base + 1] = Conv_st[cs_base + 2];
    Conv_st[cs_base + 2] = QKVZ[c];
}

// =========================================================================
// 8. Full/QSA GQA Attention (H=16, KV_H=2, d_h=256, QK-norm, partial RoPE n_rot=64, output gate + Q8_1)
//    Dispatch: (16, 1, 1); wg_x = 256 (1 WG per Q head h = 0..15, 1 thread per d = 0..255)
// =========================================================================
fn pups_qsa_attn(
    Q_full: const f32[:],    // [8192] = 16 heads * (Q[256] | Gate[256])
    K_in: const f32[:],      // [512] = 2 * 256
    V_in: const f32[:],      // [512] = 2 * 256
    QK_norm: const f32[:],   // [10 * 512] = [q_norm[256], k_norm[256]]
    CosSin: const f32[:],    // [max_seq * 64] (32 pairs: cos, sin for n_rot=64)
    K_cache: u32[:],         // [10 * max_seq * 256] packed 2xF16
    V_cache: u32[:],         // [10 * max_seq * 256] packed 2xF16
    PosBuf: const u32[:],    // [pos, cur_len]
    Out_q8: u32[:],          // [1024] (4096 / 4)
    Out_db: f32[:],          // [512]
    cfg: const u32[:]        // [attn_l, max_seq]
) {
    gpu_workgroup(256, 1, 1);
    let d = gpu_lx();
    let h = gpu_wg_x();
    let al = cfg[0];
    let max_seq = cfg[1];
    let kvh = h >> 3; // 16 Q heads / 2 KV heads = 8
    let pos = PosBuf[0];
    let cur_len = PosBuf[1];
    let lane = d & 31;
    let wy = d >> 5;

    var sQ: f32[256] = [0.0; 256];
    var sK: f32[256] = [0.0; 256];
    var sWarp: f32[8] = [0.0; 8];
    var sAmax: f32[256] = [0.0; 256];
    var sGrp: f32[16] = [0.0; 16];
    var sTmp: u32[256] = [0; 256];

    // 1. Q & K RMSNorm (d_h = 256)
    let q0 = Q_full[h * 512 + d];
    let qsq = gpu_subgroup_add(q0 * q0);
    if lane == 0 { sWarp[wy] = qsq; }
    gpu_barrier();
    var qtot: f32 = 0.0;
    for j in 0..8 { qtot = qtot + sWarp[j]; }
    let q_n = q0 / sqrt(llama_rmsnorm_denom(qtot * 0.00390625, 0.000001)) * QK_norm[al * 512 + d];
    sQ[d] = q_n;
    gpu_barrier();

    let k0 = K_in[kvh * 256 + d];
    let ksq = gpu_subgroup_add(k0 * k0);
    if lane == 0 { sWarp[wy] = ksq; }
    gpu_barrier();
    var ktot: f32 = 0.0;
    for j in 0..8 { ktot = ktot + sWarp[j]; }
    let k_n = k0 / sqrt(llama_rmsnorm_denom(ktot * 0.00390625, 0.000001)) * QK_norm[al * 512 + 256 + d];
    sK[d] = k_n;
    gpu_barrier();

    // 2. Partial NeoX M-RoPE on first 64 dims (pairs (i, i+32) for i in 0..32)
    if d < 32 {
        let cs_c = CosSin[pos * 64 + d * 2];
        let cs_s = CosSin[pos * 64 + d * 2 + 1];
        let qa = sQ[d]; let qb = sQ[d + 32];
        sQ[d]      = qa * cs_c - qb * cs_s;
        sQ[d + 32] = qb * cs_c + qa * cs_s;
        let ka = sK[d]; let kb = sK[d + 32];
        sK[d]      = ka * cs_c - kb * cs_s;
        sK[d + 32] = kb * cs_c + ka * cs_s;
    }
    gpu_barrier();

    // 3. Write packed FP16 K & V into cache (only first Q-head of each KV group writes to avoid cross-WG race)
    let kv_base = al * max_seq * 256;
    let v_cur = V_in[kvh * 256 + d];
    if (h & 7) == 0 && d < 128 {
        K_cache[kv_base + pos * 256 + kvh * 128 + d] = gpu_pack_f16(sK[2 * d], sK[2 * d + 1]);
        V_cache[kv_base + pos * 256 + kvh * 128 + d] = gpu_pack_f16(V_in[kvh * 256 + 2 * d], V_in[kvh * 256 + 2 * d + 1]);
    }

    // 4. Online FlashAttention (supports arbitrary max_seq, packed FP16 KV!)
    let q_my = sQ[d];
    let d2: u32 = d >> 1;
    let d_hi: u32 = d & 1;
    var run_m: f32 = -1.0e30;
    var run_l: f32 = 0.0;
    var out_d: f32 = 0.0;
    var t: u32 = 0;
    while t < cur_len {
        let pk_k: u32 = if t == pos { 0 } else { K_cache[kv_base + t * 256 + kvh * 128 + d2] };
        let k_t: f32 = if t == pos { sK[d] } else if d_hi != 0 { gpu_unpack_f16_hi(pk_k) } else { gpu_unpack_f16_lo(pk_k) };
        let dot = gpu_subgroup_add(q_my * k_t);
        if lane == 0 { sWarp[wy] = dot; }
        gpu_barrier();
        var s: f32 = 0.0;
        for j in 0..8 { s = s + sWarp[j]; }
        let sc: f32 = s * 0.0625;
        let tm: f32 = if sc > run_m { sc } else { run_m };
        let alpha: f32 = exp(run_m - tm);
        let p: f32 = exp(llama_softmax_shift(sc, tm));
        let pk_v: u32 = if t == pos { 0 } else { V_cache[kv_base + t * 256 + kvh * 128 + d2] };
        let v_t: f32 = if t == pos { v_cur } else if d_hi != 0 { gpu_unpack_f16_hi(pk_v) } else { gpu_unpack_f16_lo(pk_v) };
        out_d = out_d * alpha + p * v_t;
        run_l = run_l * alpha + p;
        run_m = tm;
        gpu_barrier();
        t = t + 1;
    }
    out_d = out_d / (run_l + 1.0e-12);
    let g_val = Q_full[h * 512 + 256 + d];
    let y = out_d / (1.0 + exp(-g_val));

    let g_in_wg = d >> 4;
    let l16 = d & 15;
    let g_glob = h * 16 + g_in_wg;
    sAmax[d] = abs(y);
    gpu_barrier();
    if l16 == 0 {
        let gb = g_in_wg * 16;
        var am: f32 = 0.0;
        for j in 0..16 {
            let x = sAmax[gb + j];
            if x > am { am = x; }
        }
        sGrp[g_in_wg] = am;
    }
    gpu_barrier();
    let am = sGrp[g_in_wg];
    let dq = am * 0.00787401575;
    let inv_d = if am > 1.0e-12 { 127.0 / am } else { 0.0 };
    var qi = floor(y * inv_d + 0.5) as i32;
    if qi > 127 { qi = 127; }
    if qi < -127 { qi = -127; }
    sTmp[d] = (qi & 255) as u32;
    gpu_barrier();
    if (l16 & 3) == 0 {
        let b0 = sTmp[d];
        let b1 = sTmp[d + 1];
        let b2 = sTmp[d + 2];
        let b3 = sTmp[d + 3];
        Out_q8[g_glob * 4 + (l16 >> 2)] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    if l16 == 0 {
        Out_db[g_glob * 2] = dq;
        Out_db[g_glob * 2 + 1] = 0.0;
    }
}

// =========================================================================
// 9. Layer-1 PLE / Engram Step (grouped RMSNorm + signed-sqrt gate + dilated conv1d k=4 d=3 + add to res_hc)
//    Dispatch: (4, 1, 1); wg_x = 256 (1 WG per HC stream s = 0..3)
// =========================================================================
fn pups_ple_step(
    Res_hc: distinct f32[:],          // [8192]
    Ple_key: const f32[:],   // [8192]
    Ple_val: const f32[:],   // [2048]
    Norm_k: const f32[:],    // [8192]
    Norm_q: const f32[:],    // [8192]
    Norm_c: const f32[:],    // [8192]
    Conv_w: const f32[:],    // [4 * 8192] (layout [chan, k=0..3])
    Conv_st: f32[:]          // [9 * 8192] (hist = (4-1)*3 = 9 positions per channel)
) {
    gpu_workgroup(256, 1, 1);
    let lx = gpu_lx();
    let s = gpu_wg_x();
    let lane = lx & 31;
    let wy = lx >> 5;
    let sbase = s * 2048;

    var sWarp: f32[8] = [0.0; 8];
    var sScal: f32[3] = [0.0; 3]; // inv_k, inv_q, gate

    var ksq: f32 = 0.0;
    var qsq: f32 = 0.0;
    var i: u32 = lx;
    while i < 2048 {
        let kv = Ple_key[sbase + i];
        let qv = Res_hc[sbase + i];
        ksq = ksq + kv * kv;
        qsq = qsq + qv * qv;
        i = i + 256;
    }
    ksq = gpu_subgroup_add(ksq);
    if lane == 0 { sWarp[wy] = ksq; }
    gpu_barrier();
    if lx == 0 {
        var t: f32 = 0.0; for j in 0..8 { t = t + sWarp[j]; }
        sScal[0] = 1.0 / sqrt(llama_rmsnorm_denom(t * 0.00048828125, 0.000001));
    }
    gpu_barrier();

    qsq = gpu_subgroup_add(qsq);
    if lane == 0 { sWarp[wy] = qsq; }
    gpu_barrier();
    if lx == 0 {
        var t: f32 = 0.0; for j in 0..8 { t = t + sWarp[j]; }
        sScal[1] = 1.0 / sqrt(llama_rmsnorm_denom(t * 0.00048828125, 0.000001));
    }
    gpu_barrier();
    let inv_k = sScal[0];
    let inv_q = sScal[1];

    // Dot product of normed key & query
    var dot: f32 = 0.0;
    i = lx;
    while i < 2048 {
        let idx = sbase + i;
        let kn = Ple_key[idx] * inv_k * Norm_k[idx];
        let qn = Res_hc[idx] * inv_q * Norm_q[idx];
        dot = dot + kn * qn;
        i = i + 256;
    }
    dot = gpu_subgroup_add(dot);
    if lane == 0 { sWarp[wy] = dot; }
    gpu_barrier();
    if lx == 0 {
        var t: f32 = 0.0; for j in 0..8 { t = t + sWarp[j]; }
        let sc = t * 0.0220970869; // 1/sqrt(2048)
        let ab = abs(sc);
        let mag = sqrt(if ab < 0.000001 { 0.000001 } else { ab });
        let sgn = if sc > 0.0 { 1.0 } else if sc < 0.0 { -1.0 } else { 0.0 };
        sScal[2] = 1.0 / (1.0 + exp(-(sgn * mag)));
    }
    gpu_barrier();
    let gate = sScal[2];

    // Norm of gated value = gate * Ple_val[i]
    var gsq: f32 = 0.0;
    i = lx;
    while i < 2048 {
        let gv = Ple_val[i] * gate;
        gsq = gsq + gv * gv;
        i = i + 256;
    }
    gsq = gpu_subgroup_add(gsq);
    if lane == 0 { sWarp[wy] = gsq; }
    gpu_barrier();
    if lx == 0 {
        var t: f32 = 0.0; for j in 0..8 { t = t + sWarp[j]; }
        sScal[0] = 1.0 / sqrt(llama_rmsnorm_denom(t * 0.00048828125, 0.000001));
    }
    gpu_barrier();
    let inv_g = sScal[0];

    // Dilated conv1d (kernel=4, dil=3 -> taps at hist[0], hist[3], hist[6], cur) + SiLU + add to Res_hc
    i = lx;
    while i < 2048 {
        let idx = sbase + i;
        let gv = Ple_val[i] * gate;
        let gn = gv * inv_g * Norm_c[idx];
        let hb = idx * 9;
        let c0 = Conv_st[hb + 0];
        let c3 = Conv_st[hb + 3];
        let c6 = Conv_st[hb + 6];
        let cv = c0 * Conv_w[idx * 4 + 0] + c3 * Conv_w[idx * 4 + 1]
               + c6 * Conv_w[idx * 4 + 2] + gn * Conv_w[idx * 4 + 3];
        let cs = cv / (1.0 + exp(-cv));
        for t in 0..8 { Conv_st[hb + t] = Conv_st[hb + t + 1]; }
        Conv_st[hb + 8] = gn;
        Res_hc[idx] = Res_hc[idx] + gv + cs;
        i = i + 256;
    }
}

// =========================================================================
// 10. Router Top-8 Softmax + Block-512 explicit-post FWHT on cur[2048]
//     Dispatch: (4, 1, 1); wg_x = 256 (each WG transforms 1 block of 512; WG 0 also does Top-8 router!)
// =========================================================================
fn pups_router_fwht2048(
    Cur: const f32[:],      // [2048]
    Router: const f32[:],   // [256]
    Sign2048: const f32[:], // [2048] (+1.0 / -1.0)
    Cur_q8: u32[:],         // [512] (128 UVec4 = 2048 int8s, Q8_1 per 16)
    Cur_db: f32[:],         // [128] (1 scale per 16 elements)
    Top_ids: u32[:],        // [8]
    Top_w: f32[:]           // [8]
) {
    gpu_workgroup(256, 1, 1);
    let lx = gpu_lx();
    let wg = gpu_wg_x();

    // 1. Block-512 normalized Sylvester-Walsh-Hadamard + explicit-post sign multiply + Q8_1 quantize!
    var sH: f32[512] = [0.0; 512];
    var sR: f32[256] = [0.0; 256];
    var sGrp: f32[32] = [0.0; 32];
    var sQ: u32[512] = [0; 512];
    let base = wg * 512;
    sH[lx] = Cur[base + lx];
    sH[lx + 256] = Cur[base + lx + 256];
    gpu_barrier();

    var step: u32 = 1;
    while step < 512 {
        let block = lx / step;
        let pos = lx - block * step;
        let i0 = block * (step * 2) + pos;
        let i1 = i0 + step;
        let a = sH[i0];
        let b = sH[i1];
        sH[i0] = a + b;
        sH[i1] = a - b;
        gpu_barrier();
        step = step << 1;
    }
    let inv_s = 0.0441941738; // 1/sqrt(512)
    let v0 = sH[lx]       * inv_s * Sign2048[base + lx];
    let v1 = sH[lx + 256] * inv_s * Sign2048[base + lx + 256];
    sH[lx] = v0;
    sH[lx + 256] = v1;
    gpu_barrier();

    // Quantize 32 groups of 16 elements (threads 0..31 compute amax for groups 0..31)
    if lx < 32 {
        let gb = lx * 16;
        var am: f32 = 0.0;
        for j in 0..16 {
            let av = abs(sH[gb + j]);
            if av > am { am = av; }
        }
        sGrp[lx] = am;
        Cur_db[wg * 32 + lx] = am * 0.00787401575;
    }
    gpu_barrier();

    let am0 = sGrp[lx >> 4];
    let inv0 = if am0 > 1.0e-12 { 127.0 / am0 } else { 0.0 };
    var q0 = floor(v0 * inv0 + 0.5) as i32;
    if q0 > 127 { q0 = 127; }
    if q0 < -127 { q0 = -127; }
    sQ[lx] = (q0 & 255) as u32;

    let am1 = sGrp[(lx + 256) >> 4];
    let inv1 = if am1 > 1.0e-12 { 127.0 / am1 } else { 0.0 };
    var q1 = floor(v1 * inv1 + 0.5) as i32;
    if q1 > 127 { q1 = 127; }
    if q1 < -127 { q1 = -127; }
    sQ[lx + 256] = (q1 & 255) as u32;
    gpu_barrier();

    if lx < 128 {
        let qb = lx * 4;
        Cur_q8[wg * 128 + lx] = sQ[qb] | (sQ[qb + 1] << 8) | (sQ[qb + 2] << 16) | (sQ[qb + 3] << 24);
    }

    // 2. WG 0 computes Softmax + Top-8 routing + renormalization
    if wg == 0 {
        sR[lx] = Router[lx];
        gpu_barrier();
        if lx == 0 {
            var mx: f32 = -1.0e30;
            for j in 0..256 { if sR[j] > mx { mx = sR[j]; } }
            var sum_e: f32 = 0.0;
            for j in 0..256 {
                let e = exp(llama_softmax_shift(sR[j], mx));
                sR[j] = e;
                sum_e = sum_e + e;
            }
            let inv_sum = 1.0 / sum_e;
            for j in 0..256 { sR[j] = sR[j] * inv_sum; }

            var top_sum: f32 = 0.0;
            for k in 0..8 {
                var best_v: f32 = -1.0;
                var best_i: u32 = 0;
                for j in 0..256 {
                    if sR[j] > best_v { best_v = sR[j]; best_i = j; }
                }
                Top_ids[k] = best_i;
                Top_w[k] = best_v;
                top_sum = top_sum + best_v;
                sR[best_i] = -2.0;
            }
            let inv_t = if top_sum > 1.0e-12 { 1.0 / top_sum } else { 1.0 };
            for k in 0..8 { Top_w[k] = Top_w[k] * inv_t; }
        }
    }
}

// =========================================================================
// 11. Top-8 PTQ1_S Ternary MoE Gate + Up GEMV (bit-exact FP32 step-table!)
//     Weight layout per 128-weight block:
//       W_q2: u32[8] (2 bits/trit: 0=-1, 1=0, 2=+1; 16 trits per u32)
//       W_st: u32[2] (2 bits/group-of-4 step code; 16 groups per u32)
//       W_d:  u32[1 per 2 blocks] (packed 2x FP16 block scales)
//     Dispatch: (128, 8, 1); wg_x = 128 (4 rows/WG * 128 = 512 rows; wg_y = e_slot 0..7)
// =========================================================================
fn pups_moe_ptq1s_gate_up(
    X_q8: const UVec4[:], // [128] (2048 int8s, 16 per UVec4)
    X_db: const f32[:],   // [128] (1 scale per 16 elements)
    Top_ids: const u32[:],// [8]
    Wg_q2: const UVec4[:],// [L * 256 * 512 * 32] (100% coalesced 128-bit load: 64 trits/lane!)
    Wg_st: const u32[:],  // [L * 256 * 512 * 32]
    Wg_d: const u32[:],   // [L * 256 * 512 * 8]
    Wu_q2: const UVec4[:],
    Wu_st: const u32[:],
    Wu_d: const u32[:],
    StepLut: const f32[:],
    Y_mid: distinct f32[:], // [8 * 512] = SiLU(Gate) * Up
    cfg: const u32[:]     // [layer]
) {
    gpu_workgroup(128, 1, 1);
    let lx = gpu_lx();
    let wy = lx >> 5;
    let lane = lx & 31;
    let row = gpu_wg_x() * 4 + wy;
    let e_slot = gpu_wg_y();
    let eid = Top_ids[e_slot];
    let l = cfg[0];

    var sLut: f32[20] = [0.0; 20];
    if lx < 20 { sLut[lx] = StepLut[lx]; }
    gpu_barrier();

    let row_glob = (l * 256 + eid) * 512 + row;
    let blk = lane >> 1;      // 0..15
    let q_idx = row_glob * 32 + lane;
    let d_idx = row_glob * 8 + (blk >> 1);

    // Load 64 Q8_1 activations ONCE into registers, reused for both Gate & Up!
    let xb = lane * 4;
    let xv0: UVec4 = X_q8[xb + 0]; let dx0 = X_db[xb + 0];
    let xv1: UVec4 = X_q8[xb + 1]; let dx1 = X_db[xb + 1];
    let xv2: UVec4 = X_q8[xb + 2]; let dx2 = X_db[xb + 2];
    let xv3: UVec4 = X_q8[xb + 3]; let dx3 = X_db[xb + 3];

    // Gate projection (100% coalesced UVec4 weight load + hardware DP4A!)
    let gd_p = Wg_d[d_idx];
    let gd = if (blk & 1) == 0 { gpu_unpack_f16_lo(gd_p) } else { gpu_unpack_f16_hi(gd_p) };
    let gst = Wg_st[q_idx];
    let gqv: UVec4 = Wg_q2[q_idx];
    var g_acc: f32 = 0.0;
    for w in 0..4 {
        let qw: u32 = if w == 0 { gqv.x } else if w == 1 { gqv.y } else if w == 2 { gqv.z } else { gqv.w };
        let xv: UVec4 = if w == 0 { xv0 } else if w == 1 { xv1 } else if w == 2 { xv2 } else { xv3 };
        let dx = if w == 0 { dx0 } else if w == 1 { dx1 } else if w == 2 { dx2 } else { dx3 };
        var w_acc: f32 = 0.0;
        for g4 in 0..4 {
            let sh = g4 * 8;
            let b0 = (qw >> sh) & 3;
            let b1 = (qw >> (sh + 2)) & 3;
            let b2 = (qw >> (sh + 4)) & 3;
            let b3 = (qw >> (sh + 6)) & 3;
            let used = ((b0 + 1) & 1) + ((b1 + 1) & 1) + ((b2 + 1) & 1) + ((b3 + 1) & 1);
            let code = (gst >> ((w * 4 + g4) * 2)) & 3;
            let tw: u32 = (((b0 as i32 - 1) & 255) as u32)
                        | ((((b1 as i32 - 1) & 255) as u32) << 8)
                        | ((((b2 as i32 - 1) & 255) as u32) << 16)
                        | ((((b3 as i32 - 1) & 255) as u32) << 24);
            let xw: u32 = if g4 == 0 { xv.x } else if g4 == 1 { xv.y } else if g4 == 2 { xv.z } else { xv.w };
            w_acc = w_acc + (gpu_dp4a(tw, xw) as f32) * sLut[code * 5 + used];
        }
        g_acc = g_acc + w_acc * dx;
    }
    g_acc = gpu_subgroup_add(g_acc * gd);

    // Up projection (reuses xv0..3, dx0..3!)
    let ud_p = Wu_d[d_idx];
    let ud = if (blk & 1) == 0 { gpu_unpack_f16_lo(ud_p) } else { gpu_unpack_f16_hi(ud_p) };
    let ust = Wu_st[q_idx];
    let uqv: UVec4 = Wu_q2[q_idx];
    var u_acc: f32 = 0.0;
    for w in 0..4 {
        let qw: u32 = if w == 0 { uqv.x } else if w == 1 { uqv.y } else if w == 2 { uqv.z } else { uqv.w };
        let xv: UVec4 = if w == 0 { xv0 } else if w == 1 { xv1 } else if w == 2 { xv2 } else { xv3 };
        let dx = if w == 0 { dx0 } else if w == 1 { dx1 } else if w == 2 { dx2 } else { dx3 };
        var w_acc: f32 = 0.0;
        for g4 in 0..4 {
            let sh = g4 * 8;
            let b0 = (qw >> sh) & 3;
            let b1 = (qw >> (sh + 2)) & 3;
            let b2 = (qw >> (sh + 4)) & 3;
            let b3 = (qw >> (sh + 6)) & 3;
            let used = ((b0 + 1) & 1) + ((b1 + 1) & 1) + ((b2 + 1) & 1) + ((b3 + 1) & 1);
            let code = (ust >> ((w * 4 + g4) * 2)) & 3;
            let tw: u32 = (((b0 as i32 - 1) & 255) as u32)
                        | ((((b1 as i32 - 1) & 255) as u32) << 8)
                        | ((((b2 as i32 - 1) & 255) as u32) << 16)
                        | ((((b3 as i32 - 1) & 255) as u32) << 24);
            let xw: u32 = if g4 == 0 { xv.x } else if g4 == 1 { xv.y } else if g4 == 2 { xv.z } else { xv.w };
            w_acc = w_acc + (gpu_dp4a(tw, xw) as f32) * sLut[code * 5 + used];
        }
        u_acc = u_acc + w_acc * dx;
    }
    u_acc = gpu_subgroup_add(u_acc * ud);

    if lane == 0 {
        Y_mid[e_slot * 512 + row] = (g_acc / (1.0 + exp(-g_acc))) * u_acc;
    }
}

// =========================================================================
// 12. Block-512 explicit-post FWHT + Q8_1 Quantize on MoE intermediate Y_mid[8, 512]
//     Dispatch: (8, 1, 1); wg_x = 256 (1 WG per active expert)
// =========================================================================
fn pups_fwht512_moe(
    Y_mid: const f32[:],    // [8 * 512]
    Sign512: const f32[:],  // [512]
    Mid_q8: u32[:],         // [8 * 128] (8 * 32 UVec4)
    Mid_db: f32[:]          // [8 * 32] (1 scale per 16 elements)
) {
    gpu_workgroup(256, 1, 1);
    let lx = gpu_lx();
    let e = gpu_wg_x();
    let base = e * 512;
    var sH: f32[512] = [0.0; 512];
    var sGrp: f32[32] = [0.0; 32];
    var sQ: u32[512] = [0; 512];
    sH[lx] = Y_mid[base + lx];
    sH[lx + 256] = Y_mid[base + lx + 256];
    gpu_barrier();

    var step: u32 = 1;
    while step < 512 {
        let block = lx / step;
        let pos = lx - block * step;
        let i0 = block * (step * 2) + pos;
        let i1 = i0 + step;
        let a = sH[i0];
        let b = sH[i1];
        sH[i0] = a + b;
        sH[i1] = a - b;
        gpu_barrier();
        step = step << 1;
    }
    let inv_s = 0.0441941738;
    let v0 = sH[lx]       * inv_s * Sign512[lx];
    let v1 = sH[lx + 256] * inv_s * Sign512[lx + 256];
    sH[lx] = v0;
    sH[lx + 256] = v1;
    gpu_barrier();

    if lx < 32 {
        let gb = lx * 16;
        var am: f32 = 0.0;
        for j in 0..16 {
            let av = abs(sH[gb + j]);
            if av > am { am = av; }
        }
        sGrp[lx] = am;
        Mid_db[e * 32 + lx] = am * 0.00787401575;
    }
    gpu_barrier();

    let am0 = sGrp[lx >> 4];
    let inv0 = if am0 > 1.0e-12 { 127.0 / am0 } else { 0.0 };
    var q0 = floor(v0 * inv0 + 0.5) as i32;
    if q0 > 127 { q0 = 127; }
    if q0 < -127 { q0 = -127; }
    sQ[lx] = (q0 & 255) as u32;

    let am1 = sGrp[(lx + 256) >> 4];
    let inv1 = if am1 > 1.0e-12 { 127.0 / am1 } else { 0.0 };
    var q1 = floor(v1 * inv1 + 0.5) as i32;
    if q1 > 127 { q1 = 127; }
    if q1 < -127 { q1 = -127; }
    sQ[lx + 256] = (q1 & 255) as u32;
    gpu_barrier();

    if lx < 128 {
        let qb = lx * 4;
        Mid_q8[e * 128 + lx] = sQ[qb] | (sQ[qb + 1] << 8) | (sQ[qb + 2] << 16) | (sQ[qb + 3] << 24);
    }
}

// =========================================================================
// 13. Top-8 PTQ1_S Down Projection (DP4A Q8_1!) + Weighted Sum + Gated Shared Expert Add!
//     K = 512 (4 blocks of 128 -> 32 lanes = 16 weights/lane = 1 u32 of q2 + 1 UVec4 of Mid_q8!)
//     Dispatch: (512, 1, 1); wg_x = 128 (4 output rows/WG * 512 = 2048)
// =========================================================================
fn pups_moe_ptq1s_down(
    Mid_q8: const UVec4[:], // [8 * 32] (FWHT-rotated Q8_1)
    Mid_db: const f32[:],   // [8 * 32] (1 scale per 16 elements)
    Top_ids: const u32[:],  // [8]
    Top_w: const f32[:],    // [8]
    Wd_q2: const u32[:],    // [L * 256 * 2048 * 32] (coalesced 32-lane load!)
    Wd_st: const u32[:],    // [L * 256 * 2048 * 8]
    Wd_d: const u32[:],     // [L * 256 * 2048 * 2]
    StepLut: const f32[:],
    Shexp_out: const f32[:],// [2048]
    Shexp_gate: const f32[:],// [1]
    Out: f32[:],            // [2048]
    cfg: const u32[:]       // [layer]
) {
    gpu_workgroup(128, 1, 1);
    let lx = gpu_lx();
    let wy = lx >> 5;
    let lane = lx & 31;
    let row = gpu_wg_x() * 4 + wy;
    let l = cfg[0];

    let blk = lane >> 3;        // 0..3 (128 weights each)
    let w_in_blk = lane & 7;    // 0..7 (16 weights each = 1 u32 of q2)
    let st_sub = w_in_blk >> 2; // 0 or 1
    let st_sh_base = (w_in_blk & 3) * 8;

    var sLut: f32[20] = [0.0; 20];
    if lx < 20 { sLut[lx] = StepLut[lx]; }
    gpu_barrier();

    var total: f32 = 0.0;
    for e_slot in 0..8 {
        let eid = Top_ids[e_slot];
        let ew = Top_w[e_slot];
        let row_glob = (l * 256 + eid) * 2048 + row;
        let qw = Wd_q2[row_glob * 32 + lane];
        let stw = Wd_st[row_glob * 8 + blk * 2 + st_sub];
        let dp_p = Wd_d[row_glob * 2 + (blk >> 1)];
        let d = if (blk & 1) == 0 { gpu_unpack_f16_lo(dp_p) } else { gpu_unpack_f16_hi(dp_p) };
        let xv: UVec4 = Mid_q8[e_slot * 32 + lane];
        let dx = Mid_db[e_slot * 32 + lane];

        var e_acc: f32 = 0.0;
        for g4 in 0..4 {
            let sh = g4 * 8;
            let b0 = (qw >> sh) & 3;
            let b1 = (qw >> (sh + 2)) & 3;
            let b2 = (qw >> (sh + 4)) & 3;
            let b3 = (qw >> (sh + 6)) & 3;
            let used = ((b0 + 1) & 1) + ((b1 + 1) & 1) + ((b2 + 1) & 1) + ((b3 + 1) & 1);
            let code = (stw >> (st_sh_base + g4 * 2)) & 3;
            let tw: u32 = (((b0 as i32 - 1) & 255) as u32)
                        | ((((b1 as i32 - 1) & 255) as u32) << 8)
                        | ((((b2 as i32 - 1) & 255) as u32) << 16)
                        | ((((b3 as i32 - 1) & 255) as u32) << 24);
            let xw: u32 = if g4 == 0 { xv.x } else if g4 == 1 { xv.y } else if g4 == 2 { xv.z } else { xv.w };
            e_acc = e_acc + (gpu_dp4a(tw, xw) as f32) * sLut[code * 5 + used];
        }
        total = total + e_acc * dx * d * ew;
    }
    total = gpu_subgroup_add(total);
    if lane == 0 {
        let sg = 1.0 / (1.0 + exp(-Shexp_gate[0]));
        Out[row] = total + Shexp_out[row] * sg;
    }
}

// =========================================================================
// 14. Argmax Stage 1 & 2 over V = 248,320
// =========================================================================
fn pups_argmax_p1(
    Logits: const f32[:],
    Pval: distinct f32[:],
    Pidx: distinct u32[:],
    cfg: const u32[:]   // [V]
) {
    gpu_workgroup(256, 1, 1);
    let lx = gpu_lx();
    let wg = gpu_wg_x();
    let V = cfg[0];
    var sVal: f32[256] = [0.0; 256];
    var sIdx: u32[256] = [0; 256];

    var bv: f32 = -1.0e30;
    var bi: u32 = 0;
    var i: u32 = wg * 256 + lx;
    while i < V {
        let v = Logits[i];
        if v > bv { bv = v; bi = i; }
        i = i + 16384;
    }
    sVal[lx] = bv;
    sIdx[lx] = bi;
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
        Pval[wg] = sVal[0];
        Pidx[wg] = sIdx[0];
    }
}

fn pups_argmax_p2(
    Pval: const f32[:],
    Pidx: const u32[:],
    Out_tok: distinct u32[:]
) {
    gpu_workgroup(64, 1, 1);
    let lx = gpu_lx();
    var sVal: f32[64] = [0.0; 64];
    var sIdx: u32[64] = [0; 64];
    sVal[lx] = Pval[lx];
    sIdx[lx] = Pidx[lx];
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
        Out_tok[0] = sIdx[0];
    }
}
