// llama.goose: Batched B=8 Vulkan 1.4 Kernels for Inkling 2 Mini (.basalt NVFP4 Verify & Prefill).
//
// Runs 8 tokens (b = 0..7 at positions pos0..pos0+7) in a single pre-recorded command buffer (Slot 1):
//   - ink2_gemm_q8_b8: 128-bit UVec4 W_q8 loaded ONCE per 8 tokens + hardware gpu_dp4a (8 accumulators in registers!)
//   - ink2_gemm_f16_b8: packed 2xF16 loop controller weights loaded ONCE per 8 tokens
//   - ink2_attn_prep_b8 & ink2_post_conv_b8: exact 4-tap ShortConv with 16-slot rings (zero rollback on partial accept!)
//   - ink2_save_tap_b8: captures target taps [5, 23, 41, 48] directly into contiguous Taps_b8[b * 9216 + slot * 2304]
//   - ink2_moe_nvfp4_gu_b8 / dn_b8: 6-bank tiered NVFP4 DP4A MoE across all 8 tokens in parallel

import llama_core from "../core";

fn b8_tanh(x: f32) -> f32 {
    let xc: f32 = if x > 10.0 { 10.0 } else if x < -10.0 { -10.0 } else { x };
    let e2: f32 = exp(2.0 * xc);
    return (e2 - 1.0) / (e2 + 1.0);
}

// 1. Batched RMSNorm: Emb_b8[b * 2304] -> States_b8[(dst_slot * 8 + b) * 2304]
//    Dispatch: (8, 1, 1); wg_x = 256 (gx = b in 0..7)
fn ink2_rmsnorm_b8(
    X: const f32[:],
    W: const f32[:],
    cfg: const u32[:],     // [w_off_f32, dst_slot]
    States: f32[:]         // [9 * 8 * 2304]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let lane: u32 = lx & 31;
    let wy: u32 = lx >> 5;
    let b: u32 = gpu_wg_x();
    let w_off: u32 = cfg[0];
    let dst_off: u32 = (cfg[1] * 8 + b) * 2304;
    let xb: u32 = b * 2304;
    var sWarp: f32[8] = [0.0; 8];

    var ss: f32 = 0.0;
    var j: u32 = 0;
    while j < 9 {
        let c: u32 = lx + j * 256;
        let v: f32 = X[xb + c];
        ss = ss + v * v;
        j = j + 1;
    }
    let ws: f32 = gpu_subgroup_add(ss);
    if lane == 0 { sWarp[wy] = ws; }
    gpu_barrier();
    let tot: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7];
    let inv: f32 = 1.0 / sqrt(llama_rmsnorm_denom(tot / 2304.0, 0.000001));
    j = 0;
    while j < 9 {
        let c: u32 = lx + j * 256;
        States[dst_off + c] = X[xb + c] * inv * W[w_off + c];
        j = j + 1;
    }
}

// 2. Batched Block AttnRes Mix + Optional RMSNorm!
//    cfg = [n, nq, s0, s1, s2, s3, s4, q_base, n_base, do_norm, out_base]
//    Dispatch: (nq, 8, 1); wg_x = 256 (gx = q, gy = b in 0..7)
fn ink2_mix_norm_b8(
    States: const f32[:],   // [9 * 8 * 2304]
    Queries: const f32[:],
    Norms: const f32[:],
    cfg: const u32[:],
    Out: f32[:]             // [(out_base + q) * 8 + b] * 2304
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let lane: u32 = lx & 31;
    let wy: u32 = lx >> 5;
    let q: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let n: u32 = cfg[0];
    let q_base: u32 = cfg[7];
    let n_base: u32 = cfg[8];
    let do_norm: u32 = cfg[9];
    let out_base: u32 = cfg[10];

    var sWarp: f32[8] = [0.0; 8];
    var sInv: f32[5] = [0.0; 5];
    var sDot: f32[5] = [0.0; 5];
    var sSc: f32[5] = [0.0; 5];
    var sW: f32[5] = [0.0; 5];
    var sMix: f32[2304] = [0.0; 2304];

    if n == 1 {
        let sb: u32 = (cfg[2] * 8 + b) * 2304;
        var j: u32 = 0;
        while j < 9 {
            let c: u32 = lx + j * 256;
            sMix[c] = States[sb + c];
            j = j + 1;
        }
    } else {
        let qb: u32 = (q_base + q) * 2304;
        var si: u32 = 0;
        while si < n {
            let sb: u32 = (cfg[2 + si] * 8 + b) * 2304;
            var ss: f32 = 0.0;
            var dd: f32 = 0.0;
            var j: u32 = 0;
            while j < 9 {
                let c: u32 = lx + j * 256;
                let xv: f32 = States[sb + c];
                ss = ss + xv * xv;
                dd = dd + xv * Queries[qb + c];
                j = j + 1;
            }
            let ws: f32 = gpu_subgroup_add(ss);
            if lane == 0 { sWarp[wy] = ws; }
            gpu_barrier();
            if lx == 0 {
                let tot: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7];
                sInv[si] = 1.0 / sqrt(llama_rmsnorm_denom(tot / 2304.0, 0.000001));
            }
            gpu_barrier();
            let wd: f32 = gpu_subgroup_add(dd);
            if lane == 0 { sWarp[wy] = wd; }
            gpu_barrier();
            if lx == 0 {
                sDot[si] = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7];
            }
            gpu_barrier();
            si = si + 1;
        }
        if lx == 0 {
            let inv_sqrt_e: f32 = 1.0 / 48.0;
            var mx: f32 = -1.0e30;
            var i: u32 = 0;
            while i < n {
                sSc[i] = sDot[i] * sInv[i] * inv_sqrt_e;
                if sSc[i] > mx { mx = sSc[i]; }
                i = i + 1;
            }
            var den: f32 = 0.0;
            i = 0;
            while i < n {
                sSc[i] = exp(llama_softmax_shift(sSc[i], mx));
                den = den + sSc[i];
                i = i + 1;
            }
            let inv_den: f32 = 1.0 / den;
            i = 0;
            while i < n {
                sW[i] = (sSc[i] * inv_den) * sInv[i];
                i = i + 1;
            }
        }
        gpu_barrier();
        var j: u32 = 0;
        while j < 9 {
            let c: u32 = lx + j * 256;
            var acc: f32 = 0.0;
            var i: u32 = 0;
            while i < n {
                acc = acc + sW[i] * States[(cfg[2 + i] * 8 + b) * 2304 + c];
                i = i + 1;
            }
            sMix[c] = acc;
            j = j + 1;
        }
    }
    gpu_barrier();

    let ob: u32 = ((out_base + q) * 8 + b) * 2304;
    if do_norm != 0 {
        var ss: f32 = 0.0;
        var j: u32 = 0;
        while j < 9 {
            let v: f32 = sMix[lx + j * 256];
            ss = ss + v * v;
            j = j + 1;
        }
        let ws: f32 = gpu_subgroup_add(ss);
        if lane == 0 { sWarp[wy] = ws; }
        gpu_barrier();
        let tot: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7];
        let inv: f32 = 1.0 / sqrt(llama_rmsnorm_denom(tot / 2304.0, 0.000001));
        let nb: u32 = (n_base + q) * 2304;
        j = 0;
        while j < 9 {
            let c: u32 = lx + j * 256;
            Out[ob + c] = sMix[c] * inv * Norms[nb + c];
            j = j + 1;
        }
    } else {
        var j: u32 = 0;
        while j < 9 {
            let c: u32 = lx + j * 256;
            Out[ob + c] = sMix[c];
            j = j + 1;
        }
    }
}

// 3. Batched Loop Controller Pair Norm: Pair_b8[b * 4608 + 0..4608]
//    Dispatch: (8, 1, 1); wg_x = 256 (gx = b in 0..7)
fn ink2_ctrl_pair_b8(
    Dest: const f32[:],
    Msg: const f32[:],
    cfg: const u32[:],     // [dest_slot, msg_slot]
    Pair: f32[:]           // [8 * 4608]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let lane: u32 = lx & 31;
    let wy: u32 = lx >> 5;
    let b: u32 = gpu_wg_x();
    let db: u32 = (cfg[0] * 8 + b) * 2304;
    let mb: u32 = (cfg[1] * 8 + b) * 2304;
    let pb: u32 = b * 4608;
    var sWarp: f32[8] = [0.0; 8];

    var s0: f32 = 0.0; var s1: f32 = 0.0;
    var j: u32 = 0;
    while j < 9 {
        let c: u32 = lx + j * 256;
        let v0: f32 = Dest[db + c]; let v1: f32 = Msg[mb + c];
        s0 = s0 + v0 * v0; s1 = s1 + v1 * v1;
        j = j + 1;
    }
    let w0: f32 = gpu_subgroup_add(s0);
    if lane == 0 { sWarp[wy] = w0; }
    gpu_barrier();
    let inv0: f32 = 1.0 / sqrt(llama_rmsnorm_denom((sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7]) / 2304.0, 0.000001));
    gpu_barrier();
    let w1: f32 = gpu_subgroup_add(s1);
    if lane == 0 { sWarp[wy] = w1; }
    gpu_barrier();
    let inv1: f32 = 1.0 / sqrt(llama_rmsnorm_denom((sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7]) / 2304.0, 0.000001));

    j = 0;
    while j < 9 {
        let c: u32 = lx + j * 256;
        Pair[pb + c] = Dest[db + c] * inv0;
        Pair[pb + 2304 + c] = Msg[mb + c] * inv1;
        j = j + 1;
    }
}

// 4. Batched Loop Controller Blend + RMSNorm
//    Dispatch: (8, 1, 1); wg_x = 256 (gx = b in 0..7)
fn ink2_ctrl_blend_b8(
    Dest: const f32[:],
    Msg: const f32[:],
    Gain: const f32[:],    // [8 * 2304]
    Forget: const f32[:],  // [8 * 2304]
    Norms: const f32[:],
    cfg: const u32[:],     // [dest_slot, msg_slot, norm_idx, out_slot]
    Out: f32[:]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let lane: u32 = lx & 31;
    let wy: u32 = lx >> 5;
    let b: u32 = gpu_wg_x();
    let db: u32 = (cfg[0] * 8 + b) * 2304;
    let mb: u32 = (cfg[1] * 8 + b) * 2304;
    let nb: u32 = cfg[2] * 2304;
    let ob: u32 = (cfg[3] * 8 + b) * 2304;
    let gb: u32 = b * 2304;
    var sWarp: f32[8] = [0.0; 8];
    var sTmp: f32[2304] = [0.0; 2304];

    var ss: f32 = 0.0;
    var j: u32 = 0;
    while j < 9 {
        let c: u32 = lx + j * 256;
        let g: f32 = b8_tanh(Gain[gb + c]);
        let f: f32 = b8_tanh(Forget[gb + c]);
        let v: f32 = (1.0 - f) * Dest[db + c] + g * Msg[mb + c];
        sTmp[c] = v;
        ss = ss + v * v;
        j = j + 1;
    }
    let ws: f32 = gpu_subgroup_add(ss);
    if lane == 0 { sWarp[wy] = ws; }
    gpu_barrier();
    let inv: f32 = 1.0 / sqrt(llama_rmsnorm_denom((sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7]) / 2304.0, 0.000001));
    j = 0;
    while j < 9 {
        let c: u32 = lx + j * 256;
        Out[ob + c] = sTmp[c] * inv * Norms[nb + c];
        j = j + 1;
    }
}

// 5. Batched Packed F16 GEMM (B=8): W_f16 loaded ONCE for all 8 tokens!
//    cfg = [N, K, w_u32_off, x_stride, y_stride]
//    Dispatch: ((N + 3) / 4, 1, 1); wg_x = 128
fn ink2_gemm_f16_b8(
    X: const f32[:],
    W_f16: const u32[:],
    cfg: const u32[:],
    Y: f32[:]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let row: u32 = gpu_wg_x() * 4 + wy;
    let N: u32 = cfg[0];
    let K: u32 = cfg[1];
    let w_off: u32 = cfg[2];
    let x_str: u32 = cfg[3];
    let y_str: u32 = cfg[4];
    if row >= N { return; }

    let k2: u32 = K >> 1;
    let rb: u32 = w_off + row * k2;
    var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
    var a4: f32 = 0.0; var a5: f32 = 0.0; var a6: f32 = 0.0; var a7: f32 = 0.0;
    var p: u32 = lane;
    while p < k2 {
        let pk: u32 = W_f16[rb + p];
        let w0: f32 = gpu_unpack_f16_lo(pk);
        let w1: f32 = gpu_unpack_f16_hi(pk);
        let c: u32 = p * 2;
        a0 = a0 + w0 * X[0 * x_str + c] + w1 * X[0 * x_str + c + 1];
        a1 = a1 + w0 * X[1 * x_str + c] + w1 * X[1 * x_str + c + 1];
        a2 = a2 + w0 * X[2 * x_str + c] + w1 * X[2 * x_str + c + 1];
        a3 = a3 + w0 * X[3 * x_str + c] + w1 * X[3 * x_str + c + 1];
        a4 = a4 + w0 * X[4 * x_str + c] + w1 * X[4 * x_str + c + 1];
        a5 = a5 + w0 * X[5 * x_str + c] + w1 * X[5 * x_str + c + 1];
        a6 = a6 + w0 * X[6 * x_str + c] + w1 * X[6 * x_str + c + 1];
        a7 = a7 + w0 * X[7 * x_str + c] + w1 * X[7 * x_str + c + 1];
        p = p + 32;
    }
    let s0: f32 = gpu_subgroup_add(a0); let s1: f32 = gpu_subgroup_add(a1);
    let s2: f32 = gpu_subgroup_add(a2); let s3: f32 = gpu_subgroup_add(a3);
    let s4: f32 = gpu_subgroup_add(a4); let s5: f32 = gpu_subgroup_add(a5);
    let s6: f32 = gpu_subgroup_add(a6); let s7: f32 = gpu_subgroup_add(a7);
    if lane == 0 {
        Y[0 * y_str + row] = s0; Y[1 * y_str + row] = s1;
        Y[2 * y_str + row] = s2; Y[3 * y_str + row] = s3;
        Y[4 * y_str + row] = s4; Y[5 * y_str + row] = s5;
        Y[6 * y_str + row] = s6; Y[7 * y_str + row] = s7;
    }
}

// 5b. Loop Controller Down Projection (B=8): 64 rows x 4608, each row split over 8 warps with 128-bit loads.
//     Dispatch: (64, 1, 1); wg_x = 256 (gx = row)
fn ink2_ctrl_down_b8(
    X: const UVec4[:],       // [8 * 1152] (f32x4)
    W_f16: const UVec4[:],   // f16x8
    cfg: const u32[:],       // [w_vec4_off]
    Y: f32[:]                // [8 * 64]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let row: u32 = gpu_wg_x();
    let rb: u32 = cfg[0] + row * 576;
    var sSum: f32[64] = [0.0; 64];
    var a0: f32 = 0.0;
    var a1: f32 = 0.0;
    var a2: f32 = 0.0;
    var a3: f32 = 0.0;
    var a4: f32 = 0.0;
    var a5: f32 = 0.0;
    var a6: f32 = 0.0;
    var a7: f32 = 0.0;
    var p: u32 = lx;
    while p < 576 {
        let w: UVec4 = W_f16[rb + p];
        let w0: f32 = gpu_unpack_f16_lo(w.x); let w1: f32 = gpu_unpack_f16_hi(w.x);
        let w2: f32 = gpu_unpack_f16_lo(w.y); let w3: f32 = gpu_unpack_f16_hi(w.y);
        let w4: f32 = gpu_unpack_f16_lo(w.z); let w5: f32 = gpu_unpack_f16_hi(w.z);
        let w6: f32 = gpu_unpack_f16_lo(w.w); let w7: f32 = gpu_unpack_f16_hi(w.w);
        let x0: UVec4 = X[0 + p * 2]; let y0: UVec4 = X[0 + p * 2 + 1];
        a0 = a0 + w0 * uintBitsToFloat(x0.x) + w1 * uintBitsToFloat(x0.y) + w2 * uintBitsToFloat(x0.z) + w3 * uintBitsToFloat(x0.w) + w4 * uintBitsToFloat(y0.x) + w5 * uintBitsToFloat(y0.y) + w6 * uintBitsToFloat(y0.z) + w7 * uintBitsToFloat(y0.w);
        let x1: UVec4 = X[1152 + p * 2]; let y1: UVec4 = X[1152 + p * 2 + 1];
        a1 = a1 + w0 * uintBitsToFloat(x1.x) + w1 * uintBitsToFloat(x1.y) + w2 * uintBitsToFloat(x1.z) + w3 * uintBitsToFloat(x1.w) + w4 * uintBitsToFloat(y1.x) + w5 * uintBitsToFloat(y1.y) + w6 * uintBitsToFloat(y1.z) + w7 * uintBitsToFloat(y1.w);
        let x2: UVec4 = X[2304 + p * 2]; let y2: UVec4 = X[2304 + p * 2 + 1];
        a2 = a2 + w0 * uintBitsToFloat(x2.x) + w1 * uintBitsToFloat(x2.y) + w2 * uintBitsToFloat(x2.z) + w3 * uintBitsToFloat(x2.w) + w4 * uintBitsToFloat(y2.x) + w5 * uintBitsToFloat(y2.y) + w6 * uintBitsToFloat(y2.z) + w7 * uintBitsToFloat(y2.w);
        let x3: UVec4 = X[3456 + p * 2]; let y3: UVec4 = X[3456 + p * 2 + 1];
        a3 = a3 + w0 * uintBitsToFloat(x3.x) + w1 * uintBitsToFloat(x3.y) + w2 * uintBitsToFloat(x3.z) + w3 * uintBitsToFloat(x3.w) + w4 * uintBitsToFloat(y3.x) + w5 * uintBitsToFloat(y3.y) + w6 * uintBitsToFloat(y3.z) + w7 * uintBitsToFloat(y3.w);
        let x4: UVec4 = X[4608 + p * 2]; let y4: UVec4 = X[4608 + p * 2 + 1];
        a4 = a4 + w0 * uintBitsToFloat(x4.x) + w1 * uintBitsToFloat(x4.y) + w2 * uintBitsToFloat(x4.z) + w3 * uintBitsToFloat(x4.w) + w4 * uintBitsToFloat(y4.x) + w5 * uintBitsToFloat(y4.y) + w6 * uintBitsToFloat(y4.z) + w7 * uintBitsToFloat(y4.w);
        let x5: UVec4 = X[5760 + p * 2]; let y5: UVec4 = X[5760 + p * 2 + 1];
        a5 = a5 + w0 * uintBitsToFloat(x5.x) + w1 * uintBitsToFloat(x5.y) + w2 * uintBitsToFloat(x5.z) + w3 * uintBitsToFloat(x5.w) + w4 * uintBitsToFloat(y5.x) + w5 * uintBitsToFloat(y5.y) + w6 * uintBitsToFloat(y5.z) + w7 * uintBitsToFloat(y5.w);
        let x6: UVec4 = X[6912 + p * 2]; let y6: UVec4 = X[6912 + p * 2 + 1];
        a6 = a6 + w0 * uintBitsToFloat(x6.x) + w1 * uintBitsToFloat(x6.y) + w2 * uintBitsToFloat(x6.z) + w3 * uintBitsToFloat(x6.w) + w4 * uintBitsToFloat(y6.x) + w5 * uintBitsToFloat(y6.y) + w6 * uintBitsToFloat(y6.z) + w7 * uintBitsToFloat(y6.w);
        let x7: UVec4 = X[8064 + p * 2]; let y7: UVec4 = X[8064 + p * 2 + 1];
        a7 = a7 + w0 * uintBitsToFloat(x7.x) + w1 * uintBitsToFloat(x7.y) + w2 * uintBitsToFloat(x7.z) + w3 * uintBitsToFloat(x7.w) + w4 * uintBitsToFloat(y7.x) + w5 * uintBitsToFloat(y7.y) + w6 * uintBitsToFloat(y7.z) + w7 * uintBitsToFloat(y7.w);
        p = p + 256;
    }
    let s0: f32 = gpu_subgroup_add(a0); if lane == 0 { sSum[wy * 8 + 0] = s0; }
    let s1: f32 = gpu_subgroup_add(a1); if lane == 0 { sSum[wy * 8 + 1] = s1; }
    let s2: f32 = gpu_subgroup_add(a2); if lane == 0 { sSum[wy * 8 + 2] = s2; }
    let s3: f32 = gpu_subgroup_add(a3); if lane == 0 { sSum[wy * 8 + 3] = s3; }
    let s4: f32 = gpu_subgroup_add(a4); if lane == 0 { sSum[wy * 8 + 4] = s4; }
    let s5: f32 = gpu_subgroup_add(a5); if lane == 0 { sSum[wy * 8 + 5] = s5; }
    let s6: f32 = gpu_subgroup_add(a6); if lane == 0 { sSum[wy * 8 + 6] = s6; }
    let s7: f32 = gpu_subgroup_add(a7); if lane == 0 { sSum[wy * 8 + 7] = s7; }
    gpu_barrier();
    if lx < 8 {
        Y[lx * 64 + row] = sSum[lx] + sSum[8 + lx] + sSum[16 + lx] + sSum[24 + lx]
                         + sSum[32 + lx] + sSum[40 + lx] + sSum[48 + lx] + sSum[56 + lx];
    }
}

// 6. Hardware DP4A Packed Q8_0 GEMM (B=8): 128-bit UVec4 W_q8 loaded ONCE for all 8 tokens!
//    cfg = [N, K, w_u32_off, s_u32_off, xq_base_v4, y_off, y_stride]
//    Note: X_q8 is UVec4[:], X_d is f32[:]; token b is at xq_base_v4 + b * (K/16) (and X_d at same index!).
//    Dispatch: ((N + 3) / 4, 1, 1); wg_x = 128 (4 rows/WG, ZERO SMEM needed -> max occupancy!)
fn ink2_gemm_q8_b8(
    X_q8: const UVec4[:],
    X_d: const f32[:],
    W_q8: const UVec4[:],
    W_sc: const u32[:],
    cfg: const u32[:],     // [N, K, w_u32_off, s_u32_off, xq_base_v4, y_off, y_stride]
    Y: f32[:]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let row: u32 = gpu_wg_x() * 4 + wy;
    let N: u32 = cfg[0];
    if row >= N { return; }

    let K: u32 = cfg[1];
    let w_v4: u32 = cfg[2] >> 2;
    let s_off: u32 = cfg[3];
    let x_base: u32 = cfg[4];
    let y_off: u32 = cfg[5];
    let y_str: u32 = cfg[6];

    let ng16: u32 = K >> 4;
    let ng32_2: u32 = K >> 6;
    let rb4: u32 = w_v4 + row * ng16;
    let sb: u32 = s_off + row * ng32_2;

    var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
    var a4: f32 = 0.0; var a5: f32 = 0.0; var a6: f32 = 0.0; var a7: f32 = 0.0;

    var g16: u32 = lane;
    while g16 < ng16 {
        let g32: u32 = g16 >> 1;
        let sw: u32 = W_sc[sb + (g32 >> 1)];
        let wsc: f32 = if (g32 & 1) == 0 { gpu_unpack_f16_lo(sw) } else { gpu_unpack_f16_hi(sw) };
        let wv: UVec4 = W_q8[rb4 + g16];

        let i0: u32 = x_base + 0 * ng16 + g16; let x0: UVec4 = X_q8[i0];
        a0 = a0 + ((gpu_dp4a(wv.x, x0.x) + gpu_dp4a(wv.y, x0.y) + gpu_dp4a(wv.z, x0.z) + gpu_dp4a(wv.w, x0.w)) as f32) * (wsc * X_d[i0]);
        let i1: u32 = x_base + 1 * ng16 + g16; let x1: UVec4 = X_q8[i1];
        a1 = a1 + ((gpu_dp4a(wv.x, x1.x) + gpu_dp4a(wv.y, x1.y) + gpu_dp4a(wv.z, x1.z) + gpu_dp4a(wv.w, x1.w)) as f32) * (wsc * X_d[i1]);
        let i2: u32 = x_base + 2 * ng16 + g16; let x2: UVec4 = X_q8[i2];
        a2 = a2 + ((gpu_dp4a(wv.x, x2.x) + gpu_dp4a(wv.y, x2.y) + gpu_dp4a(wv.z, x2.z) + gpu_dp4a(wv.w, x2.w)) as f32) * (wsc * X_d[i2]);
        let i3: u32 = x_base + 3 * ng16 + g16; let x3: UVec4 = X_q8[i3];
        a3 = a3 + ((gpu_dp4a(wv.x, x3.x) + gpu_dp4a(wv.y, x3.y) + gpu_dp4a(wv.z, x3.z) + gpu_dp4a(wv.w, x3.w)) as f32) * (wsc * X_d[i3]);
        let i4: u32 = x_base + 4 * ng16 + g16; let x4: UVec4 = X_q8[i4];
        a4 = a4 + ((gpu_dp4a(wv.x, x4.x) + gpu_dp4a(wv.y, x4.y) + gpu_dp4a(wv.z, x4.z) + gpu_dp4a(wv.w, x4.w)) as f32) * (wsc * X_d[i4]);
        let i5: u32 = x_base + 5 * ng16 + g16; let x5: UVec4 = X_q8[i5];
        a5 = a5 + ((gpu_dp4a(wv.x, x5.x) + gpu_dp4a(wv.y, x5.y) + gpu_dp4a(wv.z, x5.z) + gpu_dp4a(wv.w, x5.w)) as f32) * (wsc * X_d[i5]);
        let i6: u32 = x_base + 6 * ng16 + g16; let x6: UVec4 = X_q8[i6];
        a6 = a6 + ((gpu_dp4a(wv.x, x6.x) + gpu_dp4a(wv.y, x6.y) + gpu_dp4a(wv.z, x6.z) + gpu_dp4a(wv.w, x6.w)) as f32) * (wsc * X_d[i6]);
        let i7: u32 = x_base + 7 * ng16 + g16; let x7: UVec4 = X_q8[i7];
        a7 = a7 + ((gpu_dp4a(wv.x, x7.x) + gpu_dp4a(wv.y, x7.y) + gpu_dp4a(wv.z, x7.z) + gpu_dp4a(wv.w, x7.w)) as f32) * (wsc * X_d[i7]);
        g16 = g16 + 32;
    }
    let s0: f32 = gpu_subgroup_add(a0); let s1: f32 = gpu_subgroup_add(a1);
    let s2: f32 = gpu_subgroup_add(a2); let s3: f32 = gpu_subgroup_add(a3);
    let s4: f32 = gpu_subgroup_add(a4); let s5: f32 = gpu_subgroup_add(a5);
    let s6: f32 = gpu_subgroup_add(a6); let s7: f32 = gpu_subgroup_add(a7);
    if lane == 0 {
        Y[0 * y_str + y_off + row] = s0; Y[1 * y_str + y_off + row] = s1;
        Y[2 * y_str + y_off + row] = s2; Y[3 * y_str + y_off + row] = s3;
        Y[4 * y_str + y_off + row] = s4; Y[5 * y_str + y_off + row] = s5;
        Y[6 * y_str + y_off + row] = s6; Y[7 * y_str + y_off + row] = s7;
    }
}

// 7. Batched Attention Prep (B=8): 4-tap ShortConv with 16-slot ring, Q/K/Rel clip, tau_of, KV write!
//    Dispatch: (8, 8, 1); wg_x = 128 (gx = KV head, gy = row). Rows read ring cells before pos0 and write cells from pos0
//    on, which never overlap in a 16-cell ring.
fn ink2_attn_prep_b8(
    Y_proj: const f32[:],    // [8 * 8664]
    K_conv: const f32[:],
    V_conv: const f32[:],
    Q_clip: const f32[:],
    R_clip: const f32[:],
    PosBuf: const u32[:],    // [pos0, rows]
    cfg: const u32[:],       // [layer, visit_slot, is_full, kv_cap, kv_base_u32]
    K_ring: f32[:],          // [48 * 16 * 1024]
    V_ring: f32[:],          // [48 * 16 * 1024]
    K_cache: u32[:],
    V_cache: u32[:],
    Q_out: f32[:],           // [8 * 3072]
    R_out: f32[:],           // [8 * 384]
    Sink_out: f32[:]         // [8 * 24]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let g: u32 = gpu_wg_x();
    let l: u32 = cfg[0];
    let vslot: u32 = cfg[1];
    let is_full: u32 = cfg[2];
    let kv_cap: u32 = cfg[3];
    let kv_base: u32 = cfg[4];
    let pos0: u32 = PosBuf[0];

    let qk_clip: f32 = 22.62741661;
    let rel_clip: f32 = 8.0;
    let eps: f32 = 0.000001;
    let inv_k: f32 = if is_full != 0 { 0.33333334 } else { 0.44721360 };
    let ring_base: u32 = vslot * 16384;
    let conv_base: u32 = l * 4096;

    let b: u32 = gpu_wg_y();
    if b < PosBuf[1] {
        let pos: u32 = pos0 + b;
        let yb: u32 = b * 8664;
        let ratio: f32 = ((pos + 1) as f32) / 8192.0;
        let tau: f32 = if is_full != 0 && ratio > 1.0 { 1.0 + 0.1 * log(ratio) } else { 1.0 };

        if wy < 2 {
            let is_v: bool = (wy == 1);
            let y_off: u32 = if is_v { 7608 } else { 6552 };
            let tap_off: u32 = yb + y_off + 1024 + g * 4;
            let dt0: f32 = if is_full != 0 { Y_proj[tap_off + 0] } else { 0.0 };
            let dt1: f32 = if is_full != 0 { Y_proj[tap_off + 1] } else { 0.0 };
            let dt2: f32 = if is_full != 0 { Y_proj[tap_off + 2] } else { 0.0 };
            let dt3: f32 = if is_full != 0 { Y_proj[tap_off + 3] } else { 0.0 };

            let p1_ok: bool = pos >= 1;
            let p2_ok: bool = pos >= 2;
            let p3_ok: bool = pos >= 3;
            let r1: u32 = if p1_ok { ((pos - 1) & 15) * 1024 } else { 0 };
            let r2: u32 = if p2_ok { ((pos - 2) & 15) * 1024 } else { 0 };
            let r3: u32 = if p3_ok { ((pos - 3) & 15) * 1024 } else { 0 };

            var v0: f32 = 0.0; var v1: f32 = 0.0; var v2: f32 = 0.0; var v3: f32 = 0.0;
            var raw0: f32 = 0.0; var raw1: f32 = 0.0; var raw2: f32 = 0.0; var raw3: f32 = 0.0;
            var ss: f32 = 0.0;
            var u: u32 = 0;
            while u < 4 {
                let c: u32 = g * 128 + lane * 4 + u;
                let x0: f32 = Y_proj[yb + y_off + c];
                let x1: f32 = if b >= 1 { Y_proj[(b - 1) * 8664 + y_off + c] }
                              else if p1_ok { (if is_v { V_ring[ring_base + r1 + c] } else { K_ring[ring_base + r1 + c] }) }
                              else { 0.0 };
                let x2: f32 = if b >= 2 { Y_proj[(b - 2) * 8664 + y_off + c] }
                              else if p2_ok { (if is_v { V_ring[ring_base + r2 + c] } else { K_ring[ring_base + r2 + c] }) }
                              else { 0.0 };
                let x3: f32 = if b >= 3 { Y_proj[(b - 3) * 8664 + y_off + c] }
                              else if p3_ok { (if is_v { V_ring[ring_base + r3 + c] } else { K_ring[ring_base + r3 + c] }) }
                              else { 0.0 };
                let tb: u32 = conv_base + c * 4;
                let w0: f32 = (if is_v { V_conv[tb + 3] } else { K_conv[tb + 3] }) + dt0;
                let w1: f32 = (if is_v { V_conv[tb + 2] } else { K_conv[tb + 2] }) + dt1;
                let w2: f32 = (if is_v { V_conv[tb + 1] } else { K_conv[tb + 1] }) + dt2;
                let w3: f32 = (if is_v { V_conv[tb + 0] } else { K_conv[tb + 0] }) + dt3;
                let v: f32 = (w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + x0) * inv_k;
                if u == 0 { v0 = v; raw0 = x0; }
                else if u == 1 { v1 = v; raw1 = x0; }
                else if u == 2 { v2 = v; raw2 = x0; }
                else { v3 = v; raw3 = x0; }
                ss = ss + v * v;
                u = u + 1;
            }
            let tot: f32 = gpu_subgroup_add(ss);
            let kr_val: f32 = qk_clip / (sqrt(tot) + 1.0e-6);
            let kf_sc: f32 = if kr_val < 1.0 { kr_val } else { 1.0 };
            let vf_sc: f32 = 1.0 / sqrt(llama_rmsnorm_denom(tot / 128.0, eps));
            let f_sc: f32 = if is_v { vf_sc } else { kf_sc };
            let cell: u32 = pos % kv_cap;
            let dst: u32 = kv_base + (cell * 8 + g) * 64 + lane * 2;
            let pk0: u32 = gpu_pack_f16(v0 * f_sc, v1 * f_sc);
            let pk1: u32 = gpu_pack_f16(v2 * f_sc, v3 * f_sc);
            let rw_off: u32 = ring_base + (pos & 15) * 1024 + g * 128 + lane * 4;
            if is_v {
                V_cache[dst + 0] = pk0; V_cache[dst + 1] = pk1;
                V_ring[rw_off + 0] = raw0; V_ring[rw_off + 1] = raw1;
                V_ring[rw_off + 2] = raw2; V_ring[rw_off + 3] = raw3;
            } else {
                K_cache[dst + 0] = pk0; K_cache[dst + 1] = pk1;
                K_ring[rw_off + 0] = raw0; K_ring[rw_off + 1] = raw1;
                K_ring[rw_off + 2] = raw2; K_ring[rw_off + 3] = raw3;
            }
        } else {
            let h0: u32 = g * 3 + (if wy == 2 { 0 } else { 2 });
            let nh: u32 = if wy == 2 { 2 } else { 1 };
            var k: u32 = 0;
            while k < nh {
                let h: u32 = h0 + k;
                let q_off: u32 = h * 128 + lane * 4;
                let qc_off: u32 = l * 3072 + q_off;
                let q0: f32 = Y_proj[yb + q_off + 0] * Q_clip[qc_off + 0];
                let q1: f32 = Y_proj[yb + q_off + 1] * Q_clip[qc_off + 1];
                let q2: f32 = Y_proj[yb + q_off + 2] * Q_clip[qc_off + 2];
                let q3: f32 = Y_proj[yb + q_off + 3] * Q_clip[qc_off + 3];
                let tot: f32 = gpu_subgroup_add(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
                let r: f32 = qk_clip / (sqrt(tot) + 1.0e-6);
                let f_sc: f32 = (if r < 1.0 { r } else { 1.0 }) * tau;
                Q_out[b * 3072 + q_off + 0] = q0 * f_sc;
                Q_out[b * 3072 + q_off + 1] = q1 * f_sc;
                Q_out[b * 3072 + q_off + 2] = q2 * f_sc;
                Q_out[b * 3072 + q_off + 3] = q3 * f_sc;
                k = k + 1;
            }
            if wy == 3 {
                var rk: u32 = 0;
                while rk < 3 {
                    let h: u32 = g * 3 + rk;
                    let rv: f32 = if lane < 16 { Y_proj[yb + 6144 + h * 16 + lane] * R_clip[l * 384 + h * 16 + lane] } else { 0.0 };
                    let rtot: f32 = gpu_subgroup_add(rv * rv);
                    let rr: f32 = rel_clip / (sqrt(rtot) + 1.0e-6);
                    let fr: f32 = (if rr < 1.0 { rr } else { 1.0 }) * tau;
                    if lane < 16 { R_out[b * 384 + h * 16 + lane] = rv * fr; }
                    if lane == 0 { Sink_out[b * 24 + h] = Y_proj[yb + 6528 + h]; }
                    rk = rk + 1;
                }
            }
        }
    }
}

// 8. Causal attention (B=8) in two steps. Each workgroup loads a chunk of the cache once per KV head and serves all
//    rows and query heads from shared memory, so the cost grows with the cache and not with cache x rows x heads.
//    A partial result is 132 f32: max score, sum of weights, 2 unused, and the 128 weighted values.
//    Dispatch: (8, nc_cap, 1); wg_x = 256 (gx = KV head, gy = chunk)
fn ink2_attn_part_b8(
    Q_in: const f32[:],      // [8 * 3072]
    R_in: const f32[:],      // [8 * 384]
    Rel: const f32[:],       // [24, 1024 (distance), 16]
    K_cache: const UVec4[:], // packed f16x8
    V_cache: const UVec4[:],
    PosBuf: const u32[:],    // [pos0, rows]
    cfg: const u32[:],       // [layer, is_full, kv_cap, kv_base_vec4, nc_cap]
    Part: f32[:]             // [8 * 24, nc_cap, 132]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let g: u32 = gpu_wg_x();
    let ch: u32 = gpu_wg_y();
    let is_full: bool = cfg[1] != 0;
    let kv_cap: u32 = cfg[2];
    let nc_cap: u32 = cfg[4];
    let pos0: u32 = PosBuf[0];
    let rows: u32 = PosBuf[1];
    let last: u32 = pos0 + rows - 1;
    let lo: u32 = if !is_full && pos0 >= 1024 { pos0 - 1023 } else { 0 };
    // Cells per chunk: the smallest multiple of 32 that fits the window into nc_cap chunks
    let span: u32 = ((last - lo) / (nc_cap * 32) + 1) * 32;
    let t0: u32 = lo + ch * span;
    if t0 > last { return; }
    let nq: u32 = rows * 3;
    let rel_b: u32 = cfg[0] * 16384 + lane;
    var sK: u32[2048] = [0; 2048];
    var sV: u32[2048] = [0; 2048];
    let q0: u32 = wy + 0; let b0: u32 = q0 % rows; let h0: u32 = g * 3 + q0 / rows;
    let qb0: u32 = if q0 < nq { b0 * 3072 + h0 * 128 } else { 0 };
    let x00: f32 = Q_in[qb0 + lane * 2]; let x01: f32 = Q_in[qb0 + lane * 2 + 1];
    let x02: f32 = Q_in[qb0 + 64 + lane * 2]; let x03: f32 = Q_in[qb0 + 64 + lane * 2 + 1];
    let r0: f32 = if lane < 16 && q0 < nq { R_in[b0 * 384 + h0 * 16 + lane] } else { 0.0 };
    var m0: f32 = -1.0e30; var l0: f32 = 0.0; var o00: f32 = 0.0; var o01: f32 = 0.0; var o02: f32 = 0.0; var o03: f32 = 0.0;
    let q1: u32 = wy + 8; let b1: u32 = q1 % rows; let h1: u32 = g * 3 + q1 / rows;
    let qb1: u32 = if q1 < nq { b1 * 3072 + h1 * 128 } else { 0 };
    let x10: f32 = Q_in[qb1 + lane * 2]; let x11: f32 = Q_in[qb1 + lane * 2 + 1];
    let x12: f32 = Q_in[qb1 + 64 + lane * 2]; let x13: f32 = Q_in[qb1 + 64 + lane * 2 + 1];
    let r1: f32 = if lane < 16 && q1 < nq { R_in[b1 * 384 + h1 * 16 + lane] } else { 0.0 };
    var m1: f32 = -1.0e30; var l1: f32 = 0.0; var o10: f32 = 0.0; var o11: f32 = 0.0; var o12: f32 = 0.0; var o13: f32 = 0.0;
    let q2: u32 = wy + 16; let b2: u32 = q2 % rows; let h2: u32 = g * 3 + q2 / rows;
    let qb2: u32 = if q2 < nq { b2 * 3072 + h2 * 128 } else { 0 };
    let x20: f32 = Q_in[qb2 + lane * 2]; let x21: f32 = Q_in[qb2 + lane * 2 + 1];
    let x22: f32 = Q_in[qb2 + 64 + lane * 2]; let x23: f32 = Q_in[qb2 + 64 + lane * 2 + 1];
    let r2: f32 = if lane < 16 && q2 < nq { R_in[b2 * 384 + h2 * 16 + lane] } else { 0.0 };
    var m2: f32 = -1.0e30; var l2: f32 = 0.0; var o20: f32 = 0.0; var o21: f32 = 0.0; var o22: f32 = 0.0; var o23: f32 = 0.0;
    var tile: u32 = t0;
    while tile < t0 + span && tile <= last {
        let cell: u32 = (tile + (lx >> 3)) % kv_cap;
        let src: u32 = cfg[3] + (cell * 8 + g) * 16 + (lx & 7) * 2;
        if tile + (lx >> 3) <= last {
            let ka: UVec4 = K_cache[src]; let kb: UVec4 = K_cache[src + 1];
            let va: UVec4 = V_cache[src]; let vb: UVec4 = V_cache[src + 1];
            let d: u32 = lx * 8;
            sK[d] = ka.x; sK[d + 1] = ka.y; sK[d + 2] = ka.z; sK[d + 3] = ka.w;
            sK[d + 4] = kb.x; sK[d + 5] = kb.y; sK[d + 6] = kb.z; sK[d + 7] = kb.w;
            sV[d] = va.x; sV[d + 1] = va.y; sV[d + 2] = va.z; sV[d + 3] = va.w;
            sV[d + 4] = vb.x; sV[d + 5] = vb.y; sV[d + 6] = vb.z; sV[d + 7] = vb.w;
        }
        gpu_barrier();
        if q0 < nq {
            var i: u32 = 0;
            while i < 32 {
                let t: u32 = tile + i;
                if t <= pos0 + b0 && (is_full || pos0 + b0 - t < 1024) {
                    let k0: u32 = sK[i * 64 + lane]; let k1: u32 = sK[i * 64 + 32 + lane];
                    let v0: u32 = sV[i * 64 + lane]; let v1: u32 = sV[i * 64 + 32 + lane];
                    let dot: f32 = x00 * gpu_unpack_f16_lo(k0) + x01 * gpu_unpack_f16_hi(k0)
                                 + x02 * gpu_unpack_f16_lo(k1) + x03 * gpu_unpack_f16_hi(k1);
                    let dist: u32 = pos0 + b0 - t;
                    let rb: f32 = if lane < 16 && dist < 1024 { r0 * Rel[rel_b + dist * 16] } else { 0.0 };
                    let sc: f32 = gpu_subgroup_add(dot * 0.08838835 + rb);
                    let new_m: f32 = if sc > m0 { sc } else { m0 };
                    let alpha: f32 = if l0 > 0.0 { exp(m0 - new_m) } else { 0.0 };
                    let p: f32 = exp(llama_softmax_shift(sc, new_m));
                    o00 = o00 * alpha + p * gpu_unpack_f16_lo(v0);
                    o01 = o01 * alpha + p * gpu_unpack_f16_hi(v0);
                    o02 = o02 * alpha + p * gpu_unpack_f16_lo(v1);
                    o03 = o03 * alpha + p * gpu_unpack_f16_hi(v1);
                    l0 = l0 * alpha + p;
                    m0 = new_m;
                }
                i = i + 1;
            }
        }
        if q1 < nq {
            var i: u32 = 0;
            while i < 32 {
                let t: u32 = tile + i;
                if t <= pos0 + b1 && (is_full || pos0 + b1 - t < 1024) {
                    let k0: u32 = sK[i * 64 + lane]; let k1: u32 = sK[i * 64 + 32 + lane];
                    let v0: u32 = sV[i * 64 + lane]; let v1: u32 = sV[i * 64 + 32 + lane];
                    let dot: f32 = x10 * gpu_unpack_f16_lo(k0) + x11 * gpu_unpack_f16_hi(k0)
                                 + x12 * gpu_unpack_f16_lo(k1) + x13 * gpu_unpack_f16_hi(k1);
                    let dist: u32 = pos0 + b1 - t;
                    let rb: f32 = if lane < 16 && dist < 1024 { r1 * Rel[rel_b + dist * 16] } else { 0.0 };
                    let sc: f32 = gpu_subgroup_add(dot * 0.08838835 + rb);
                    let new_m: f32 = if sc > m1 { sc } else { m1 };
                    let alpha: f32 = if l1 > 0.0 { exp(m1 - new_m) } else { 0.0 };
                    let p: f32 = exp(llama_softmax_shift(sc, new_m));
                    o10 = o10 * alpha + p * gpu_unpack_f16_lo(v0);
                    o11 = o11 * alpha + p * gpu_unpack_f16_hi(v0);
                    o12 = o12 * alpha + p * gpu_unpack_f16_lo(v1);
                    o13 = o13 * alpha + p * gpu_unpack_f16_hi(v1);
                    l1 = l1 * alpha + p;
                    m1 = new_m;
                }
                i = i + 1;
            }
        }
        if q2 < nq {
            var i: u32 = 0;
            while i < 32 {
                let t: u32 = tile + i;
                if t <= pos0 + b2 && (is_full || pos0 + b2 - t < 1024) {
                    let k0: u32 = sK[i * 64 + lane]; let k1: u32 = sK[i * 64 + 32 + lane];
                    let v0: u32 = sV[i * 64 + lane]; let v1: u32 = sV[i * 64 + 32 + lane];
                    let dot: f32 = x20 * gpu_unpack_f16_lo(k0) + x21 * gpu_unpack_f16_hi(k0)
                                 + x22 * gpu_unpack_f16_lo(k1) + x23 * gpu_unpack_f16_hi(k1);
                    let dist: u32 = pos0 + b2 - t;
                    let rb: f32 = if lane < 16 && dist < 1024 { r2 * Rel[rel_b + dist * 16] } else { 0.0 };
                    let sc: f32 = gpu_subgroup_add(dot * 0.08838835 + rb);
                    let new_m: f32 = if sc > m2 { sc } else { m2 };
                    let alpha: f32 = if l2 > 0.0 { exp(m2 - new_m) } else { 0.0 };
                    let p: f32 = exp(llama_softmax_shift(sc, new_m));
                    o20 = o20 * alpha + p * gpu_unpack_f16_lo(v0);
                    o21 = o21 * alpha + p * gpu_unpack_f16_hi(v0);
                    o22 = o22 * alpha + p * gpu_unpack_f16_lo(v1);
                    o23 = o23 * alpha + p * gpu_unpack_f16_hi(v1);
                    l2 = l2 * alpha + p;
                    m2 = new_m;
                }
                i = i + 1;
            }
        }
        gpu_barrier();
        tile = tile + 32;
    }
    if q0 < nq {
        let pb: u32 = ((b0 * 24 + h0) * nc_cap + ch) * 132;
        if lane == 0 { Part[pb] = m0; Part[pb + 1] = l0; }
        Part[pb + 4 + lane * 2] = o00; Part[pb + 5 + lane * 2] = o01;
        Part[pb + 68 + lane * 2] = o02; Part[pb + 69 + lane * 2] = o03;
    }
    if q1 < nq {
        let pb: u32 = ((b1 * 24 + h1) * nc_cap + ch) * 132;
        if lane == 0 { Part[pb] = m1; Part[pb + 1] = l1; }
        Part[pb + 4 + lane * 2] = o10; Part[pb + 5 + lane * 2] = o11;
        Part[pb + 68 + lane * 2] = o12; Part[pb + 69 + lane * 2] = o13;
    }
    if q2 < nq {
        let pb: u32 = ((b2 * 24 + h2) * nc_cap + ch) * 132;
        if lane == 0 { Part[pb] = m2; Part[pb + 1] = l2; }
        Part[pb + 4 + lane * 2] = o20; Part[pb + 5 + lane * 2] = o21;
        Part[pb + 68 + lane * 2] = o22; Part[pb + 69 + lane * 2] = o23;
    }
}

//    Merge the chunks, add the sink, apply the output gate and quantize to 8 bits per 16 values. Dispatch: (24, 8, 1); wg_x = 128 (gx = head, gy = row)
fn ink2_attn_merge_b8(
    Part: const f32[:],
    Sink_in: const f32[:],   // [8 * 24]
    Y_proj: const f32[:],    // [8 * 8664] (Gate at +3072)
    PosBuf: const u32[:],    // [pos0, rows]
    cfg: const u32[:],       // [layer, is_full, kv_cap, kv_base_vec4, nc_cap]
    Out_q8: u32[:],          // [8 * 768]
    Out_d: f32[:]            // [8 * 192]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let h: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let pos0: u32 = PosBuf[0];
    let rows: u32 = PosBuf[1];
    if b >= rows { return; }
    let lo: u32 = if cfg[1] == 0 && pos0 >= 1024 { pos0 - 1023 } else { 0 };
    let last: u32 = pos0 + rows - 1;
    let nc_cap: u32 = cfg[4];
    // Cells per chunk: the smallest multiple of 32 that fits the window into nc_cap chunks
    let span: u32 = ((last - lo) / (nc_cap * 32) + 1) * 32;
    let nc: u32 = (last - lo) / span + 1;
    let pb: u32 = (b * 24 + h) * nc_cap * 132;
    let sink_m: f32 = Sink_in[b * 24 + h];
    var sM: f32[4] = [0.0; 4];
    var sO: f32[512] = [0.0; 512];
    var sQ: u32[128] = [0; 128];
    var mm: f32 = -1.0e30;
    var i: u32 = lx;
    while i < nc {
        if Part[pb + i * 132 + 1] > 0.0 && Part[pb + i * 132] > mm { mm = Part[pb + i * 132]; }
        i = i + 128;
    }
    let wm: f32 = gpu_subgroup_max(mm);
    if lane == 0 { sM[wy] = wm; }
    gpu_barrier();
    var m_tot: f32 = sink_m;
    if sM[0] > m_tot { m_tot = sM[0]; }
    if sM[1] > m_tot { m_tot = sM[1]; }
    if sM[2] > m_tot { m_tot = sM[2]; }
    if sM[3] > m_tot { m_tot = sM[3]; }
    gpu_barrier();
    var o0: f32 = 0.0; var o1: f32 = 0.0; var o2: f32 = 0.0; var o3: f32 = 0.0; var ls: f32 = 0.0;
    i = wy;
    while i < nc {
        let cb: u32 = pb + i * 132;
        let l: f32 = Part[cb + 1];
        if l > 0.0 {
            let w: f32 = exp(Part[cb] - m_tot);
            o0 = o0 + w * Part[cb + 4 + lane * 2]; o1 = o1 + w * Part[cb + 5 + lane * 2];
            o2 = o2 + w * Part[cb + 68 + lane * 2]; o3 = o3 + w * Part[cb + 69 + lane * 2];
            ls = ls + w * l;
        }
        i = i + 4;
    }
    if lane == 0 { sM[wy] = ls; }
    let ob: u32 = wy * 128;
    sO[ob + lane * 2] = o0; sO[ob + lane * 2 + 1] = o1;
    sO[ob + 64 + lane * 2] = o2; sO[ob + 64 + lane * 2 + 1] = o3;
    gpu_barrier();
    let inv_l: f32 = 1.0 / (exp(sink_m - m_tot) + sM[0] + sM[1] + sM[2] + sM[3]);
    let gb: u32 = b * 8664 + 3072 + h * 128;
    let r: f32 = (sO[lx] + sO[128 + lx] + sO[256 + lx] + sO[384 + lx]) * inv_l;
    let v: f32 = r / (1.0 + exp(-Y_proj[gb + lx]));
    let g16: u32 = lx & 112;
    let l16: u32 = lx & 15;
    gpu_barrier();
    sO[lx] = if v < 0.0 { -v } else { v };
    gpu_barrier();
    if l16 < 8 { let u: f32 = sO[lx + 8]; if u > sO[lx] { sO[lx] = u; } }
    gpu_barrier();
    if l16 < 4 { let u: f32 = sO[lx + 4]; if u > sO[lx] { sO[lx] = u; } }
    gpu_barrier();
    if l16 < 2 { let u: f32 = sO[lx + 2]; if u > sO[lx] { sO[lx] = u; } }
    gpu_barrier();
    let amax: f32 = if sO[g16 + 1] > sO[g16] { sO[g16 + 1] } else { sO[g16] };
    let sc: f32 = amax / 127.0;
    let inv: f32 = if sc > 0.0 { 1.0 / sc } else { 0.0 };
    let xf: f32 = v * inv;
    var qi: i32 = if xf >= 0.0 { (xf + 0.5) as i32 } else { (xf - 0.5) as i32 };
    if qi > 127 { qi = 127; }
    if qi < -127 { qi = -127; }
    sQ[lx] = (qi as u32) & 255;
    gpu_barrier();
    let ob128: u32 = b * 24 + h;
    if lx < 32 {
        Out_q8[ob128 * 32 + lx] = sQ[lx * 4] | (sQ[lx * 4 + 1] << 8) | (sQ[lx * 4 + 2] << 16) | (sQ[lx * 4 + 3] << 24);
    }
    if l16 == 0 { Out_d[ob128 * 8 + (lx >> 4)] = sc; }
}

// 9. Attention output: 4-tap short convolution + residual + 16-cell ring store.
//    Dispatch: (9, 8, 1); wg_x = 256 (gy = row)
fn ink2_post_conv_b8(
    X_in: const f32[:],      // [8 * 2304]
    Taps: const f32[:],      // [24 * 2304 * 4]
    PosBuf: const u32[:],    // [pos0, rows]
    cfg: const u32[:],       // [layer, visit_slot, add_mode (0=none, 1=add States[src_slot]), src_slot, dst_slot]
    Ring: f32[:],            // [48 * 16 * 2304]
    States: f32[:]           // [9 * 8 * 2304]
) {
    gpu_workgroup(256, 1, 1);
    let c: u32 = gpu_gid_x();
    let b: u32 = gpu_wg_y();
    if c >= 2304 || b >= PosBuf[1] { return; }
    let pos: u32 = PosBuf[0] + b;
    let rb: u32 = cfg[1] * 36864 + c;
    let tb: u32 = (cfg[0] * 2304 + c) * 4;
    let x0: f32 = X_in[b * 2304 + c];
    let x1: f32 = if b >= 1 { X_in[(b - 1) * 2304 + c] } else if pos >= 1 { Ring[rb + ((pos - 1) & 15) * 2304] } else { 0.0 };
    let x2: f32 = if b >= 2 { X_in[(b - 2) * 2304 + c] } else if pos >= 2 { Ring[rb + ((pos - 2) & 15) * 2304] } else { 0.0 };
    let x3: f32 = if b >= 3 { X_in[(b - 3) * 2304 + c] } else if pos >= 3 { Ring[rb + ((pos - 3) & 15) * 2304] } else { 0.0 };
    var res: f32 = (Taps[tb + 3] * x0 + Taps[tb + 2] * x1 + Taps[tb + 1] * x2 + Taps[tb] * x3 + x0) * 0.44721360;
    Ring[rb + (pos & 15) * 2304] = x0;
    if cfg[2] == 1 { res = res + States[(cfg[3] * 8 + b) * 2304 + c]; }
    States[(cfg[4] * 8 + b) * 2304 + c] = res;
}

// 9b. Expert output: sum of a token's 8 experts, then the 4-tap short convolution + residual + 16-cell ring store.
//    Dispatch: (9, 8, 1); wg_x = 256 (gy = row)
fn ink2_moe_post_b8(
    X_in: const f32[:],      // [64 * 2304] one partial per (token, k)
    Taps: const f32[:],      // [24 * 2304 * 4]
    PosBuf: const u32[:],    // [pos0, rows]
    cfg: const u32[:],       // [layer, visit_slot, add_mode (0=none, 1=add States[src_slot]), src_slot, dst_slot]
    Ring: f32[:],            // [48 * 16 * 2304]
    States: f32[:]           // [9 * 8 * 2304]
) {
    gpu_workgroup(256, 1, 1);
    let c: u32 = gpu_gid_x();
    let b: u32 = gpu_wg_y();
    if c >= 2304 || b >= PosBuf[1] { return; }
    let pos: u32 = PosBuf[0] + b;
    let rb: u32 = cfg[1] * 36864 + c;
    let tb: u32 = (cfg[0] * 2304 + c) * 4;
    let x0: f32 = X_in[(b * 8 + 0) * 2304 + c] + X_in[(b * 8 + 1) * 2304 + c] + X_in[(b * 8 + 2) * 2304 + c] + X_in[(b * 8 + 3) * 2304 + c] + X_in[(b * 8 + 4) * 2304 + c] + X_in[(b * 8 + 5) * 2304 + c] + X_in[(b * 8 + 6) * 2304 + c] + X_in[(b * 8 + 7) * 2304 + c];
    let x1: f32 = if b >= 1 { X_in[((b - 1) * 8 + 0) * 2304 + c] + X_in[((b - 1) * 8 + 1) * 2304 + c] + X_in[((b - 1) * 8 + 2) * 2304 + c] + X_in[((b - 1) * 8 + 3) * 2304 + c] + X_in[((b - 1) * 8 + 4) * 2304 + c] + X_in[((b - 1) * 8 + 5) * 2304 + c] + X_in[((b - 1) * 8 + 6) * 2304 + c] + X_in[((b - 1) * 8 + 7) * 2304 + c] } else if pos >= 1 { Ring[rb + ((pos - 1) & 15) * 2304] } else { 0.0 };
    let x2: f32 = if b >= 2 { X_in[((b - 2) * 8 + 0) * 2304 + c] + X_in[((b - 2) * 8 + 1) * 2304 + c] + X_in[((b - 2) * 8 + 2) * 2304 + c] + X_in[((b - 2) * 8 + 3) * 2304 + c] + X_in[((b - 2) * 8 + 4) * 2304 + c] + X_in[((b - 2) * 8 + 5) * 2304 + c] + X_in[((b - 2) * 8 + 6) * 2304 + c] + X_in[((b - 2) * 8 + 7) * 2304 + c] } else if pos >= 2 { Ring[rb + ((pos - 2) & 15) * 2304] } else { 0.0 };
    let x3: f32 = if b >= 3 { X_in[((b - 3) * 8 + 0) * 2304 + c] + X_in[((b - 3) * 8 + 1) * 2304 + c] + X_in[((b - 3) * 8 + 2) * 2304 + c] + X_in[((b - 3) * 8 + 3) * 2304 + c] + X_in[((b - 3) * 8 + 4) * 2304 + c] + X_in[((b - 3) * 8 + 5) * 2304 + c] + X_in[((b - 3) * 8 + 6) * 2304 + c] + X_in[((b - 3) * 8 + 7) * 2304 + c] } else if pos >= 3 { Ring[rb + ((pos - 3) & 15) * 2304] } else { 0.0 };
    var res: f32 = (Taps[tb + 3] * x0 + Taps[tb + 2] * x1 + Taps[tb + 1] * x2 + Taps[tb] * x3 + x0) * 0.44721360;
    Ring[rb + (pos & 15) * 2304] = x0;
    if cfg[2] == 1 { res = res + States[(cfg[3] * 8 + b) * 2304 + c]; }
    States[(cfg[4] * 8 + b) * 2304 + c] = res;
}

// 10. Save DFlash-2 Tap (B=8): Src[(src_slot * 8 + b) * 2304 + c] -> Taps_b8[(b * 4 + tap_slot) * 2304 + c]
//     Dispatch: (9, 8, 1); wg_x = 256 (gx = c chunk, gy = b)
fn ink2_save_tap_b8(
    Src: const f32[:],
    cfg: const u32[:],       // [src_slot, tap_slot]
    Taps: f32[:]             // [8 * 9216]
) {
    gpu_workgroup(256, 1, 1);
    let c: u32 = gpu_gid_x();
    let b: u32 = gpu_wg_y();
    if c >= 2304 { return; }
    let src_slot: u32 = cfg[0];
    let tap_slot: u32 = cfg[1];
    Taps[(b * 4 + tap_slot) * 2304 + c] = Src[(src_slot * 8 + b) * 2304 + c];
}

// 11a. Batched Router Scores (B=8): reads each router row once for all 8 tokens, 4 warps per row.
//      Dispatch: (128, 1, 1); wg_x = 128 (gx = expert)
fn ink2_router_scores_b8(
    X_in: const UVec4[:],    // [8 * 576] (f32x4)
    Router: const UVec4[:],  // [24 * 128 * 576] (f32x4)
    Bias: const f32[:],      // [24 * 128]
    SlotMap: const u32[:],   // [24 * 128]
    cfg: const u32[:],       // [layer, route_prior_f32_bits]
    Scores: f32[:],          // [8 * 128]
    Biased: f32[:]           // [8 * 128]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let lane: u32 = lx & 31;
    let e: u32 = gpu_wg_x();
    let l: u32 = cfg[0];
    let r_prior: f32 = uintBitsToFloat(cfg[1]);
    let rb: u32 = (l * 128 + e) * 576;
    var sSum: f32[32] = [0.0; 32];

    var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
    var a4: f32 = 0.0; var a5: f32 = 0.0; var a6: f32 = 0.0; var a7: f32 = 0.0;
    var c: u32 = lx;
    while c < 576 {
        let rv: UVec4 = Router[rb + c];
        let r0: f32 = uintBitsToFloat(rv.x); let r1: f32 = uintBitsToFloat(rv.y);
        let r2: f32 = uintBitsToFloat(rv.z); let r3: f32 = uintBitsToFloat(rv.w);
        let x0: UVec4 = X_in[0 + c]; a0 = a0 + r0 * uintBitsToFloat(x0.x) + r1 * uintBitsToFloat(x0.y) + r2 * uintBitsToFloat(x0.z) + r3 * uintBitsToFloat(x0.w);
        let x1: UVec4 = X_in[576 + c]; a1 = a1 + r0 * uintBitsToFloat(x1.x) + r1 * uintBitsToFloat(x1.y) + r2 * uintBitsToFloat(x1.z) + r3 * uintBitsToFloat(x1.w);
        let x2: UVec4 = X_in[1152 + c]; a2 = a2 + r0 * uintBitsToFloat(x2.x) + r1 * uintBitsToFloat(x2.y) + r2 * uintBitsToFloat(x2.z) + r3 * uintBitsToFloat(x2.w);
        let x3: UVec4 = X_in[1728 + c]; a3 = a3 + r0 * uintBitsToFloat(x3.x) + r1 * uintBitsToFloat(x3.y) + r2 * uintBitsToFloat(x3.z) + r3 * uintBitsToFloat(x3.w);
        let x4: UVec4 = X_in[2304 + c]; a4 = a4 + r0 * uintBitsToFloat(x4.x) + r1 * uintBitsToFloat(x4.y) + r2 * uintBitsToFloat(x4.z) + r3 * uintBitsToFloat(x4.w);
        let x5: UVec4 = X_in[2880 + c]; a5 = a5 + r0 * uintBitsToFloat(x5.x) + r1 * uintBitsToFloat(x5.y) + r2 * uintBitsToFloat(x5.z) + r3 * uintBitsToFloat(x5.w);
        let x6: UVec4 = X_in[3456 + c]; a6 = a6 + r0 * uintBitsToFloat(x6.x) + r1 * uintBitsToFloat(x6.y) + r2 * uintBitsToFloat(x6.z) + r3 * uintBitsToFloat(x6.w);
        let x7: UVec4 = X_in[4032 + c]; a7 = a7 + r0 * uintBitsToFloat(x7.x) + r1 * uintBitsToFloat(x7.y) + r2 * uintBitsToFloat(x7.z) + r3 * uintBitsToFloat(x7.w);
        c = c + 128;
    }
    let sb: u32 = (lx >> 5) * 8;
    let p0: f32 = gpu_subgroup_add(a0); if lane == 0 { sSum[sb + 0] = p0; }
    let p1: f32 = gpu_subgroup_add(a1); if lane == 0 { sSum[sb + 1] = p1; }
    let p2: f32 = gpu_subgroup_add(a2); if lane == 0 { sSum[sb + 2] = p2; }
    let p3: f32 = gpu_subgroup_add(a3); if lane == 0 { sSum[sb + 3] = p3; }
    let p4: f32 = gpu_subgroup_add(a4); if lane == 0 { sSum[sb + 4] = p4; }
    let p5: f32 = gpu_subgroup_add(a5); if lane == 0 { sSum[sb + 5] = p5; }
    let p6: f32 = gpu_subgroup_add(a6); if lane == 0 { sSum[sb + 6] = p6; }
    let p7: f32 = gpu_subgroup_add(a7); if lane == 0 { sSum[sb + 7] = p7; }
    gpu_barrier();
    if lx < 8 {
        let d: f32 = sSum[lx] + sSum[8 + lx] + sSum[16 + lx] + sSum[24 + lx];
        let sc: f32 = 1.0 / (1.0 + exp(-d));
        let in_vram: bool = (SlotMap[l * 128 + e] >> 16) < 4;
        Scores[lx * 128 + e] = sc;
        Biased[lx * 128 + e] = sc + Bias[l * 128 + e] + (if in_vram { r_prior } else { 0.0 });
    }
}

// 11b. Batched Router Top-8 Select (B=8): Dispatch (8, 1, 1); wg_x = 128 (gx = b in 0..7)
fn ink2_router_select_b8(
    Scores: const f32[:],    // [8 * 128]
    Biased: const f32[:],    // [8 * 128]
    Top_ids: u32[:],         // [8 * 8]
    Top_w: f32[:]            // [8 * 8]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let b: u32 = gpu_wg_x();
    var sSc: f32[128] = [0.0; 128];
    var sBias: f32[128] = [0.0; 128];
    var sSel: f32[8] = [0.0; 8];

    sSc[lx] = Scores[b * 128 + lx];
    sBias[lx] = Biased[b * 128 + lx];
    gpu_barrier();

    let my_b: f32 = sBias[lx];
    let my_sc: f32 = sSc[lx];
    var rank: u32 = 0;
    var j: u32 = 0;
    while j < 128 {
        let bj: f32 = sBias[j];
        if bj > my_b || (bj == my_b && j < lx) { rank = rank + 1; }
        j = j + 1;
    }
    if rank < 8 {
        Top_ids[b * 8 + rank] = lx;
        sSel[rank] = my_sc;
    }
    gpu_barrier();
    if lx == 0 {
        let sum: f32 = sSel[0] + sSel[1] + sSel[2] + sSel[3] + sSel[4] + sSel[5] + sSel[6] + sSel[7] + 1.0e-20;
        let fac: f32 = 8.0 / sum;
        var k: u32 = 0;
        while k < 8 { Top_w[b * 8 + k] = sSel[k] * fac; k = k + 1; }
    }
}

// 12. Expert-Grouped MoE Planner (B=8): groups the (token, k) picks by expert, one thread per expert.
//     Only the first Win[1] tokens are planned: the other rows of a short window cost no expert work.
//     Dispatch: (1, 1, 1); wg_x = 128
fn ink2_moe_plan_b8(
    Top_ids: const u32[:],   // [64]
    Win: const u32[:],       // [pos0, rows]
    cfg: const u32[:],       // [layer]
    Uniq_n: u32[:],          // [1]
    Uniq_eid: u32[:],        // [64]
    Uniq_cnt: u32[:],        // [64]
    Uniq_bk: u32[:],         // [64 * 8]
    Uses: u32[:]             // [24 * 128] visits that needed each expert, never reset
) {
    gpu_workgroup(128, 1, 1);
    let e: u32 = gpu_lx();
    let rows: u32 = Win[1];
    let lim: u32 = if rows < 8 { rows * 8 } else { 64 };
    var sTop: u32[64] = [0; 64];
    var sUsed: u32[128] = [0; 128];
    if e < 64 { sTop[e] = if e < lim { Top_ids[e] } else { 128 }; }
    gpu_barrier();
    var cnt: u32 = 0;
    var i: u32 = 0;
    while i < 64 {
        if sTop[i] == e { cnt = cnt + 1; }
        i = i + 1;
    }
    sUsed[e] = if cnt > 0 { 1 } else { 0 };
    gpu_barrier();
    var before: u32 = 0;
    i = 0;
    while i < e { before = before + sUsed[i]; i = i + 1; }
    if cnt > 0 && before < 64 {
        Uniq_eid[before] = e;
        Uniq_cnt[before] = if cnt < 8 { cnt } else { 8 };
        var c: u32 = 0;
        i = 0;
        while i < 64 {
            if sTop[i] == e && c < 8 { Uniq_bk[before * 8 + c] = i; c = c + 1; }
            i = i + 1;
        }
        let ui: u32 = cfg[0] * 128 + e;
        Uses[ui] = Uses[ui] + 1;
    }
    if e == 127 { Uniq_n[0] = before + sUsed[127]; }
}

// 12b. Expert-Grouped 6-Bank Tiered NVFP4 MoE Gate+Up + Softcapped SwiGLU (B=8)
//      128-bit UVec4 coalesced loads + g16-parallel (144/32 = 4.5/lane!) + sG register split!
//      Dispatch: (288, 64, 1); wg_x = 128 (gx = row/4, gy = unique expert slot u in 0..63)
fn ink2_moe_nvfp4_gu_b8(
    X_q8: const UVec4[:],    // [8 * 144]
    X_d: const f32[:],       // [8 * 144]
    Uniq_n: const u32[:],    // [1]
    Uniq_eid: const u32[:],  // [64]
    Uniq_cnt: const u32[:],  // [64]
    Uniq_bk: const u32[:],   // [64 * 8]
    SlotMap: const u32[:],
    Exp0: const UVec4[:], Exp1: const UVec4[:], Exp2: const UVec4[:], Exp3: const UVec4[:],
    Exp4: const UVec4[:], Exp5: const UVec4[:],
    Ue4m3: const f32[:],
    PairLut: const u32[:],
    cfg: const u32[:],       // [layer]
    Mid: f32[:]              // [64 * 1152]
) {
    gpu_workgroup(128, 1, 1);
    let u: u32 = gpu_wg_y();
    if u >= Uniq_n[0] { return; }

    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let row: u32 = gpu_wg_x() * 4 + wy;

    var sU8: f32[256] = [0.0; 256];
    var sPair: u32[256] = [0; 256];
    var sRow: u32[1296] = [0; 1296]; // 4 warps x 324 u32 = 5,184 B
    var sBk: u32[8] = [0; 8];
    var sG: f32[32] = [0.0; 32];     // 4 warps x 8 tokens Gate results

    sU8[lx] = Ue4m3[lx]; sU8[lx + 128] = Ue4m3[lx + 128];
    sPair[lx] = PairLut[lx]; sPair[lx + 128] = PairLut[lx + 128];
    let cnt: u32 = Uniq_cnt[u];
    if lx < 8 { sBk[lx] = if lx < cnt { Uniq_bk[u * 8 + lx] } else { 0 }; }
    gpu_barrier();

    let l: u32 = cfg[0];
    let eid: u32 = Uniq_eid[u];
    let sm: u32 = SlotMap[l * 128 + eid];
    let bank: u32 = sm >> 16;
    let lslot: u32 = sm & 65535;
    let eb4: u32 = lslot * 279937;
    let w_sm: u32 = wy * 324;

    var tv: UVec4 = Exp0[0];
    if bank == 0 { tv = Exp0[eb4 + 279936]; }
    else if bank == 1 { tv = Exp1[eb4 + 279936]; }
    else if bank == 2 { tv = Exp2[eb4 + 279936]; }
    else if bank == 3 { tv = Exp3[eb4 + 279936]; }
    else if bank == 4 { tv = Exp4[eb4 + 279936]; }
    else { tv = Exp5[eb4 + 279936]; }
    let sg: f32 = uintBitsToFloat(tv.x) * 0.5;
    let su: f32 = uintBitsToFloat(tv.y) * 0.5;

    // 1. Load Gate row ONCE (81 UVec4) into sRow
    let g_row4: u32 = eb4 + row * 81;
    var v0: UVec4 = tv; var v1: UVec4 = tv; var v2: UVec4 = tv;
    if bank == 0 { v0 = Exp0[g_row4 + lane]; v1 = Exp0[g_row4 + 32 + lane]; if lane < 17 { v2 = Exp0[g_row4 + 64 + lane]; } }
    else if bank == 1 { v0 = Exp1[g_row4 + lane]; v1 = Exp1[g_row4 + 32 + lane]; if lane < 17 { v2 = Exp1[g_row4 + 64 + lane]; } }
    else if bank == 2 { v0 = Exp2[g_row4 + lane]; v1 = Exp2[g_row4 + 32 + lane]; if lane < 17 { v2 = Exp2[g_row4 + 64 + lane]; } }
    else if bank == 3 { v0 = Exp3[g_row4 + lane]; v1 = Exp3[g_row4 + 32 + lane]; if lane < 17 { v2 = Exp3[g_row4 + 64 + lane]; } }
    else if bank == 4 { v0 = Exp4[g_row4 + lane]; v1 = Exp4[g_row4 + 32 + lane]; if lane < 17 { v2 = Exp4[g_row4 + 64 + lane]; } }
    else { v0 = Exp5[g_row4 + lane]; v1 = Exp5[g_row4 + 32 + lane]; if lane < 17 { v2 = Exp5[g_row4 + 64 + lane]; } }
    let o0: u32 = w_sm + lane * 4;
    sRow[o0] = v0.x; sRow[o0 + 1] = v0.y; sRow[o0 + 2] = v0.z; sRow[o0 + 3] = v0.w;
    let o1: u32 = w_sm + 128 + lane * 4;
    sRow[o1] = v1.x; sRow[o1 + 1] = v1.y; sRow[o1 + 2] = v1.z; sRow[o1 + 3] = v1.w;
    if lane < 17 {
        let o2: u32 = w_sm + 256 + lane * 4;
        sRow[o2] = v2.x; sRow[o2 + 1] = v2.y; sRow[o2 + 2] = v2.z; sRow[o2 + 3] = v2.w;
    }
    gpu_barrier();

    let b0: u32 = (sBk[0] >> 3) * 144; let b1: u32 = (sBk[1] >> 3) * 144;
    let b2: u32 = (sBk[2] >> 3) * 144; let b3: u32 = (sBk[3] >> 3) * 144;
    let b4: u32 = (sBk[4] >> 3) * 144; let b5: u32 = (sBk[5] >> 3) * 144;
    let b6: u32 = (sBk[6] >> 3) * 144; let b7: u32 = (sBk[7] >> 3) * 144;

    var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
    var a4: f32 = 0.0; var a5: f32 = 0.0; var a6: f32 = 0.0; var a7: f32 = 0.0;
    var g16: u32 = lane;
    while g16 < 144 {
        let sb: u32 = g16 >> 2;
        let sub: u32 = g16 & 3;
        let gb: u32 = w_sm + sb * 9;
        let gd: u32 = sRow[gb];
        let q0: u32 = sRow[gb + 1 + sub * 2]; let q1: u32 = sRow[gb + 2 + sub * 2];
        let p0: u32 = sPair[q0 & 255]; let p1: u32 = sPair[(q0 >> 8) & 255]; let p2: u32 = sPair[(q0 >> 16) & 255]; let p3: u32 = sPair[(q0 >> 24) & 255];
        let p4: u32 = sPair[q1 & 255]; let p5: u32 = sPair[(q1 >> 8) & 255]; let p6: u32 = sPair[(q1 >> 16) & 255]; let p7: u32 = sPair[(q1 >> 24) & 255];
        let w0: u32 = (p0 & 255) | ((p1 & 255) << 8) | ((p2 & 255) << 16) | ((p3 & 255) << 24);
        let w1: u32 = (p4 & 255) | ((p5 & 255) << 8) | ((p6 & 255) << 16) | ((p7 & 255) << 24);
        let w2: u32 = (p0 >> 8)  | ((p1 >> 8)  << 8) | ((p2 >> 8)  << 16) | ((p3 >> 8)  << 24);
        let w3: u32 = (p4 >> 8)  | ((p5 >> 8)  << 8) | ((p6 >> 8)  << 16) | ((p7 >> 8)  << 24);
        let ws: f32 = sU8[(gd >> (sub * 8)) & 255];
        let x0: UVec4 = X_q8[b0 + g16]; a0 = a0 + ((gpu_dp4a(w0, x0.x) + gpu_dp4a(w1, x0.y) + gpu_dp4a(w2, x0.z) + gpu_dp4a(w3, x0.w)) as f32) * (ws * X_d[b0 + g16]);
        if cnt > 1 { let x1: UVec4 = X_q8[b1 + g16]; a1 = a1 + ((gpu_dp4a(w0, x1.x) + gpu_dp4a(w1, x1.y) + gpu_dp4a(w2, x1.z) + gpu_dp4a(w3, x1.w)) as f32) * (ws * X_d[b1 + g16]); }
        if cnt > 2 { let x2: UVec4 = X_q8[b2 + g16]; a2 = a2 + ((gpu_dp4a(w0, x2.x) + gpu_dp4a(w1, x2.y) + gpu_dp4a(w2, x2.z) + gpu_dp4a(w3, x2.w)) as f32) * (ws * X_d[b2 + g16]); }
        if cnt > 3 { let x3: UVec4 = X_q8[b3 + g16]; a3 = a3 + ((gpu_dp4a(w0, x3.x) + gpu_dp4a(w1, x3.y) + gpu_dp4a(w2, x3.z) + gpu_dp4a(w3, x3.w)) as f32) * (ws * X_d[b3 + g16]); }
        if cnt > 4 { let x4: UVec4 = X_q8[b4 + g16]; a4 = a4 + ((gpu_dp4a(w0, x4.x) + gpu_dp4a(w1, x4.y) + gpu_dp4a(w2, x4.z) + gpu_dp4a(w3, x4.w)) as f32) * (ws * X_d[b4 + g16]); }
        if cnt > 5 { let x5: UVec4 = X_q8[b5 + g16]; a5 = a5 + ((gpu_dp4a(w0, x5.x) + gpu_dp4a(w1, x5.y) + gpu_dp4a(w2, x5.z) + gpu_dp4a(w3, x5.w)) as f32) * (ws * X_d[b5 + g16]); }
        if cnt > 6 { let x6: UVec4 = X_q8[b6 + g16]; a6 = a6 + ((gpu_dp4a(w0, x6.x) + gpu_dp4a(w1, x6.y) + gpu_dp4a(w2, x6.z) + gpu_dp4a(w3, x6.w)) as f32) * (ws * X_d[b6 + g16]); }
        if cnt > 7 { let x7: UVec4 = X_q8[b7 + g16]; a7 = a7 + ((gpu_dp4a(w0, x7.x) + gpu_dp4a(w1, x7.y) + gpu_dp4a(w2, x7.z) + gpu_dp4a(w3, x7.w)) as f32) * (ws * X_d[b7 + g16]); }
        g16 = g16 + 32;
    }
    let sg_b: u32 = wy * 8;
    a0 = gpu_subgroup_add(a0) * sg;
    if cnt > 1 { a1 = gpu_subgroup_add(a1) * sg; }
    if cnt > 2 { a2 = gpu_subgroup_add(a2) * sg; }
    if cnt > 3 { a3 = gpu_subgroup_add(a3) * sg; }
    if cnt > 4 { a4 = gpu_subgroup_add(a4) * sg; }
    if cnt > 5 { a5 = gpu_subgroup_add(a5) * sg; }
    if cnt > 6 { a6 = gpu_subgroup_add(a6) * sg; }
    if cnt > 7 { a7 = gpu_subgroup_add(a7) * sg; }
    if lane == 0 {
        sG[sg_b + 0] = a0; sG[sg_b + 1] = a1; sG[sg_b + 2] = a2; sG[sg_b + 3] = a3;
        sG[sg_b + 4] = a4; sG[sg_b + 5] = a5; sG[sg_b + 6] = a6; sG[sg_b + 7] = a7;
    }
    gpu_barrier();

    // 2. Load Up row ONCE (81 UVec4) into sRow
    let u_row4: u32 = eb4 + 93312 + row * 81;
    if bank == 0 { v0 = Exp0[u_row4 + lane]; v1 = Exp0[u_row4 + 32 + lane]; if lane < 17 { v2 = Exp0[u_row4 + 64 + lane]; } }
    else if bank == 1 { v0 = Exp1[u_row4 + lane]; v1 = Exp1[u_row4 + 32 + lane]; if lane < 17 { v2 = Exp1[u_row4 + 64 + lane]; } }
    else if bank == 2 { v0 = Exp2[u_row4 + lane]; v1 = Exp2[u_row4 + 32 + lane]; if lane < 17 { v2 = Exp2[u_row4 + 64 + lane]; } }
    else if bank == 3 { v0 = Exp3[u_row4 + lane]; v1 = Exp3[u_row4 + 32 + lane]; if lane < 17 { v2 = Exp3[u_row4 + 64 + lane]; } }
    else if bank == 4 { v0 = Exp4[u_row4 + lane]; v1 = Exp4[u_row4 + 32 + lane]; if lane < 17 { v2 = Exp4[u_row4 + 64 + lane]; } }
    else { v0 = Exp5[u_row4 + lane]; v1 = Exp5[u_row4 + 32 + lane]; if lane < 17 { v2 = Exp5[u_row4 + 64 + lane]; } }
    sRow[o0] = v0.x; sRow[o0 + 1] = v0.y; sRow[o0 + 2] = v0.z; sRow[o0 + 3] = v0.w;
    sRow[o1] = v1.x; sRow[o1 + 1] = v1.y; sRow[o1 + 2] = v1.z; sRow[o1 + 3] = v1.w;
    if lane < 17 {
        let o2: u32 = w_sm + 256 + lane * 4;
        sRow[o2] = v2.x; sRow[o2 + 1] = v2.y; sRow[o2 + 2] = v2.z; sRow[o2 + 3] = v2.w;
    }
    gpu_barrier();

    a0 = 0.0; a1 = 0.0; a2 = 0.0; a3 = 0.0;
    a4 = 0.0; a5 = 0.0; a6 = 0.0; a7 = 0.0;
    g16 = lane;
    while g16 < 144 {
        let sb: u32 = g16 >> 2;
        let sub: u32 = g16 & 3;
        let ub: u32 = w_sm + sb * 9;
        let ud: u32 = sRow[ub];
        let q0: u32 = sRow[ub + 1 + sub * 2]; let q1: u32 = sRow[ub + 2 + sub * 2];
        let p0: u32 = sPair[q0 & 255]; let p1: u32 = sPair[(q0 >> 8) & 255]; let p2: u32 = sPair[(q0 >> 16) & 255]; let p3: u32 = sPair[(q0 >> 24) & 255];
        let p4: u32 = sPair[q1 & 255]; let p5: u32 = sPair[(q1 >> 8) & 255]; let p6: u32 = sPair[(q1 >> 16) & 255]; let p7: u32 = sPair[(q1 >> 24) & 255];
        let w0: u32 = (p0 & 255) | ((p1 & 255) << 8) | ((p2 & 255) << 16) | ((p3 & 255) << 24);
        let w1: u32 = (p4 & 255) | ((p5 & 255) << 8) | ((p6 & 255) << 16) | ((p7 & 255) << 24);
        let w2: u32 = (p0 >> 8)  | ((p1 >> 8)  << 8) | ((p2 >> 8)  << 16) | ((p3 >> 8)  << 24);
        let w3: u32 = (p4 >> 8)  | ((p5 >> 8)  << 8) | ((p6 >> 8)  << 16) | ((p7 >> 8)  << 24);
        let ws: f32 = sU8[(ud >> (sub * 8)) & 255];
        let x0: UVec4 = X_q8[b0 + g16]; a0 = a0 + ((gpu_dp4a(w0, x0.x) + gpu_dp4a(w1, x0.y) + gpu_dp4a(w2, x0.z) + gpu_dp4a(w3, x0.w)) as f32) * (ws * X_d[b0 + g16]);
        if cnt > 1 { let x1: UVec4 = X_q8[b1 + g16]; a1 = a1 + ((gpu_dp4a(w0, x1.x) + gpu_dp4a(w1, x1.y) + gpu_dp4a(w2, x1.z) + gpu_dp4a(w3, x1.w)) as f32) * (ws * X_d[b1 + g16]); }
        if cnt > 2 { let x2: UVec4 = X_q8[b2 + g16]; a2 = a2 + ((gpu_dp4a(w0, x2.x) + gpu_dp4a(w1, x2.y) + gpu_dp4a(w2, x2.z) + gpu_dp4a(w3, x2.w)) as f32) * (ws * X_d[b2 + g16]); }
        if cnt > 3 { let x3: UVec4 = X_q8[b3 + g16]; a3 = a3 + ((gpu_dp4a(w0, x3.x) + gpu_dp4a(w1, x3.y) + gpu_dp4a(w2, x3.z) + gpu_dp4a(w3, x3.w)) as f32) * (ws * X_d[b3 + g16]); }
        if cnt > 4 { let x4: UVec4 = X_q8[b4 + g16]; a4 = a4 + ((gpu_dp4a(w0, x4.x) + gpu_dp4a(w1, x4.y) + gpu_dp4a(w2, x4.z) + gpu_dp4a(w3, x4.w)) as f32) * (ws * X_d[b4 + g16]); }
        if cnt > 5 { let x5: UVec4 = X_q8[b5 + g16]; a5 = a5 + ((gpu_dp4a(w0, x5.x) + gpu_dp4a(w1, x5.y) + gpu_dp4a(w2, x5.z) + gpu_dp4a(w3, x5.w)) as f32) * (ws * X_d[b5 + g16]); }
        if cnt > 6 { let x6: UVec4 = X_q8[b6 + g16]; a6 = a6 + ((gpu_dp4a(w0, x6.x) + gpu_dp4a(w1, x6.y) + gpu_dp4a(w2, x6.z) + gpu_dp4a(w3, x6.w)) as f32) * (ws * X_d[b6 + g16]); }
        if cnt > 7 { let x7: UVec4 = X_q8[b7 + g16]; a7 = a7 + ((gpu_dp4a(w0, x7.x) + gpu_dp4a(w1, x7.y) + gpu_dp4a(w2, x7.z) + gpu_dp4a(w3, x7.w)) as f32) * (ws * X_d[b7 + g16]); }
        g16 = g16 + 32;
    }
    a0 = gpu_subgroup_add(a0) * su;
    if cnt > 1 { a1 = gpu_subgroup_add(a1) * su; }
    if cnt > 2 { a2 = gpu_subgroup_add(a2) * su; }
    if cnt > 3 { a3 = gpu_subgroup_add(a3) * su; }
    if cnt > 4 { a4 = gpu_subgroup_add(a4) * su; }
    if cnt > 5 { a5 = gpu_subgroup_add(a5) * su; }
    if cnt > 6 { a6 = gpu_subgroup_add(a6) * su; }
    if cnt > 7 { a7 = gpu_subgroup_add(a7) * su; }

    if lane == 0 {
        let g0: f32 = sG[sg_b + 0]; Mid[sBk[0] * 1152 + row] = ((4.0 * b8_tanh(g0 * 0.25)) / (1.0 + exp(-g0))) * (25.0 * b8_tanh(a0 * 0.04));
        if cnt > 1 { let g1: f32 = sG[sg_b + 1]; Mid[sBk[1] * 1152 + row] = ((4.0 * b8_tanh(g1 * 0.25)) / (1.0 + exp(-g1))) * (25.0 * b8_tanh(a1 * 0.04)); }
        if cnt > 2 { let g2: f32 = sG[sg_b + 2]; Mid[sBk[2] * 1152 + row] = ((4.0 * b8_tanh(g2 * 0.25)) / (1.0 + exp(-g2))) * (25.0 * b8_tanh(a2 * 0.04)); }
        if cnt > 3 { let g3: f32 = sG[sg_b + 3]; Mid[sBk[3] * 1152 + row] = ((4.0 * b8_tanh(g3 * 0.25)) / (1.0 + exp(-g3))) * (25.0 * b8_tanh(a3 * 0.04)); }
        if cnt > 4 { let g4: f32 = sG[sg_b + 4]; Mid[sBk[4] * 1152 + row] = ((4.0 * b8_tanh(g4 * 0.25)) / (1.0 + exp(-g4))) * (25.0 * b8_tanh(a4 * 0.04)); }
        if cnt > 5 { let g5: f32 = sG[sg_b + 5]; Mid[sBk[5] * 1152 + row] = ((4.0 * b8_tanh(g5 * 0.25)) / (1.0 + exp(-g5))) * (25.0 * b8_tanh(a5 * 0.04)); }
        if cnt > 6 { let g6: f32 = sG[sg_b + 6]; Mid[sBk[6] * 1152 + row] = ((4.0 * b8_tanh(g6 * 0.25)) / (1.0 + exp(-g6))) * (25.0 * b8_tanh(a6 * 0.04)); }
        if cnt > 7 { let g7: f32 = sG[sg_b + 7]; Mid[sBk[7] * 1152 + row] = ((4.0 * b8_tanh(g7 * 0.25)) / (1.0 + exp(-g7))) * (25.0 * b8_tanh(a7 * 0.04)); }
    }
}

// 13. Expert-Grouped 6-Bank Tiered NVFP4 MoE Down (B=8):
//     Cooperative 4-row 128-bit UVec4 coalesced load (162 UVec4 / 128 threads = 2 loads!) + g16-parallel!
//     Dispatch: (576, 64, 1); wg_x = 128 (gx = row/4, gy = unique expert slot u in 0..63)
fn ink2_moe_nvfp4_dn_b8(
    Mid_q8: const UVec4[:],  // [64 * 72]
    Mid_d: const f32[:],     // [64 * 72]
    Top_w: const f32[:],     // [64]
    Uniq_n: const u32[:],    // [1]
    Uniq_eid: const u32[:],  // [64]
    Uniq_cnt: const u32[:],  // [64]
    Uniq_bk: const u32[:],   // [64 * 8]
    SlotMap: const u32[:],
    Exp0: const UVec4[:], Exp1: const UVec4[:], Exp2: const UVec4[:], Exp3: const UVec4[:],
    Exp4: const UVec4[:], Exp5: const UVec4[:],
    Ue4m3: const f32[:],
    PairLut: const u32[:],
    cfg: const u32[:],       // [layer]
    Dn_part: f32[:]          // [64 * 2304]
) {
    gpu_workgroup(128, 1, 1);
    let u: u32 = gpu_wg_y();
    if u >= Uniq_n[0] { return; }

    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let wg_x: u32 = gpu_wg_x();
    let row: u32 = wg_x * 4 + wy;

    var sU8: f32[256] = [0.0; 256];
    var sPair: u32[256] = [0; 256];
    var sRow: u32[648] = [0; 648]; // 4 warps x 162 u32 = 162 UVec4 = 2,592 B
    var sBk: u32[8] = [0; 8];

    sU8[lx] = Ue4m3[lx]; sU8[lx + 128] = Ue4m3[lx + 128];
    sPair[lx] = PairLut[lx]; sPair[lx + 128] = PairLut[lx + 128];
    let cnt: u32 = Uniq_cnt[u];
    if lx < 8 { sBk[lx] = if lx < cnt { Uniq_bk[u * 8 + lx] } else { 0 }; }

    let l: u32 = cfg[0];
    let eid: u32 = Uniq_eid[u];
    let sm: u32 = SlotMap[l * 128 + eid];
    let bank: u32 = sm >> 16;
    let lslot: u32 = sm & 65535;
    let eb4: u32 = lslot * 279937;
    let d_base4: u32 = eb4 + 186624 + wg_x * 162;

    var tv: UVec4 = Exp0[0];
    var v0: UVec4 = tv; var v1: UVec4 = tv;
    if bank == 0 { tv = Exp0[eb4 + 279936]; v0 = Exp0[d_base4 + lx]; if lx < 34 { v1 = Exp0[d_base4 + 128 + lx]; } }
    else if bank == 1 { tv = Exp1[eb4 + 279936]; v0 = Exp1[d_base4 + lx]; if lx < 34 { v1 = Exp1[d_base4 + 128 + lx]; } }
    else if bank == 2 { tv = Exp2[eb4 + 279936]; v0 = Exp2[d_base4 + lx]; if lx < 34 { v1 = Exp2[d_base4 + 128 + lx]; } }
    else if bank == 3 { tv = Exp3[eb4 + 279936]; v0 = Exp3[d_base4 + lx]; if lx < 34 { v1 = Exp3[d_base4 + 128 + lx]; } }
    else if bank == 4 { tv = Exp4[eb4 + 279936]; v0 = Exp4[d_base4 + lx]; if lx < 34 { v1 = Exp4[d_base4 + 128 + lx]; } }
    else { tv = Exp5[eb4 + 279936]; v0 = Exp5[d_base4 + lx]; if lx < 34 { v1 = Exp5[d_base4 + 128 + lx]; } }
    let sd: f32 = uintBitsToFloat(tv.z) * 0.5;
    let o0: u32 = lx * 4;
    sRow[o0] = v0.x; sRow[o0 + 1] = v0.y; sRow[o0 + 2] = v0.z; sRow[o0 + 3] = v0.w;
    if lx < 34 {
        let o1: u32 = 512 + lx * 4;
        sRow[o1] = v1.x; sRow[o1 + 1] = v1.y; sRow[o1 + 2] = v1.z; sRow[o1 + 3] = v1.w;
    }
    gpu_barrier();
    let w_sm: u32 = wy * 162;

    let m0: u32 = sBk[0] * 72; let m1: u32 = sBk[1] * 72;
    let m2: u32 = sBk[2] * 72; let m3: u32 = sBk[3] * 72;
    let m4: u32 = sBk[4] * 72; let m5: u32 = sBk[5] * 72;
    let m6: u32 = sBk[6] * 72; let m7: u32 = sBk[7] * 72;

    var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
    var a4: f32 = 0.0; var a5: f32 = 0.0; var a6: f32 = 0.0; var a7: f32 = 0.0;
    var g16: u32 = lane;
    while g16 < 72 {
        let sb: u32 = g16 >> 2;
        let sub: u32 = g16 & 3;
        let db: u32 = w_sm + sb * 9;
        let dd: u32 = sRow[db];
        let q0: u32 = sRow[db + 1 + sub * 2]; let q1: u32 = sRow[db + 2 + sub * 2];
        let p0: u32 = sPair[q0 & 255]; let p1: u32 = sPair[(q0 >> 8) & 255]; let p2: u32 = sPair[(q0 >> 16) & 255]; let p3: u32 = sPair[(q0 >> 24) & 255];
        let p4: u32 = sPair[q1 & 255]; let p5: u32 = sPair[(q1 >> 8) & 255]; let p6: u32 = sPair[(q1 >> 16) & 255]; let p7: u32 = sPair[(q1 >> 24) & 255];
        let w0: u32 = (p0 & 255) | ((p1 & 255) << 8) | ((p2 & 255) << 16) | ((p3 & 255) << 24);
        let w1: u32 = (p4 & 255) | ((p5 & 255) << 8) | ((p6 & 255) << 16) | ((p7 & 255) << 24);
        let w2: u32 = (p0 >> 8)  | ((p1 >> 8)  << 8) | ((p2 >> 8)  << 16) | ((p3 >> 8)  << 24);
        let w3: u32 = (p4 >> 8)  | ((p5 >> 8)  << 8) | ((p6 >> 8)  << 16) | ((p7 >> 8)  << 24);
        let ws: f32 = sU8[(dd >> (sub * 8)) & 255];
        let x0: UVec4 = Mid_q8[m0 + g16]; a0 = a0 + ((gpu_dp4a(w0, x0.x) + gpu_dp4a(w1, x0.y) + gpu_dp4a(w2, x0.z) + gpu_dp4a(w3, x0.w)) as f32) * (ws * Mid_d[m0 + g16]);
        if cnt > 1 { let x1: UVec4 = Mid_q8[m1 + g16]; a1 = a1 + ((gpu_dp4a(w0, x1.x) + gpu_dp4a(w1, x1.y) + gpu_dp4a(w2, x1.z) + gpu_dp4a(w3, x1.w)) as f32) * (ws * Mid_d[m1 + g16]); }
        if cnt > 2 { let x2: UVec4 = Mid_q8[m2 + g16]; a2 = a2 + ((gpu_dp4a(w0, x2.x) + gpu_dp4a(w1, x2.y) + gpu_dp4a(w2, x2.z) + gpu_dp4a(w3, x2.w)) as f32) * (ws * Mid_d[m2 + g16]); }
        if cnt > 3 { let x3: UVec4 = Mid_q8[m3 + g16]; a3 = a3 + ((gpu_dp4a(w0, x3.x) + gpu_dp4a(w1, x3.y) + gpu_dp4a(w2, x3.z) + gpu_dp4a(w3, x3.w)) as f32) * (ws * Mid_d[m3 + g16]); }
        if cnt > 4 { let x4: UVec4 = Mid_q8[m4 + g16]; a4 = a4 + ((gpu_dp4a(w0, x4.x) + gpu_dp4a(w1, x4.y) + gpu_dp4a(w2, x4.z) + gpu_dp4a(w3, x4.w)) as f32) * (ws * Mid_d[m4 + g16]); }
        if cnt > 5 { let x5: UVec4 = Mid_q8[m5 + g16]; a5 = a5 + ((gpu_dp4a(w0, x5.x) + gpu_dp4a(w1, x5.y) + gpu_dp4a(w2, x5.z) + gpu_dp4a(w3, x5.w)) as f32) * (ws * Mid_d[m5 + g16]); }
        if cnt > 6 { let x6: UVec4 = Mid_q8[m6 + g16]; a6 = a6 + ((gpu_dp4a(w0, x6.x) + gpu_dp4a(w1, x6.y) + gpu_dp4a(w2, x6.z) + gpu_dp4a(w3, x6.w)) as f32) * (ws * Mid_d[m6 + g16]); }
        if cnt > 7 { let x7: UVec4 = Mid_q8[m7 + g16]; a7 = a7 + ((gpu_dp4a(w0, x7.x) + gpu_dp4a(w1, x7.y) + gpu_dp4a(w2, x7.z) + gpu_dp4a(w3, x7.w)) as f32) * (ws * Mid_d[m7 + g16]); }
        g16 = g16 + 32;
    }
    a0 = gpu_subgroup_add(a0) * sd;
    if cnt > 1 { a1 = gpu_subgroup_add(a1) * sd; }
    if cnt > 2 { a2 = gpu_subgroup_add(a2) * sd; }
    if cnt > 3 { a3 = gpu_subgroup_add(a3) * sd; }
    if cnt > 4 { a4 = gpu_subgroup_add(a4) * sd; }
    if cnt > 5 { a5 = gpu_subgroup_add(a5) * sd; }
    if cnt > 6 { a6 = gpu_subgroup_add(a6) * sd; }
    if cnt > 7 { a7 = gpu_subgroup_add(a7) * sd; }

    if lane == 0 {
        Dn_part[sBk[0] * 2304 + row] = a0 * Top_w[sBk[0]];
        if cnt > 1 { Dn_part[sBk[1] * 2304 + row] = a1 * Top_w[sBk[1]]; }
        if cnt > 2 { Dn_part[sBk[2] * 2304 + row] = a2 * Top_w[sBk[2]]; }
        if cnt > 3 { Dn_part[sBk[3] * 2304 + row] = a3 * Top_w[sBk[3]]; }
        if cnt > 4 { Dn_part[sBk[4] * 2304 + row] = a4 * Top_w[sBk[4]]; }
        if cnt > 5 { Dn_part[sBk[5] * 2304 + row] = a5 * Top_w[sBk[5]]; }
        if cnt > 6 { Dn_part[sBk[6] * 2304 + row] = a6 * Top_w[sBk[6]]; }
        if cnt > 7 { Dn_part[sBk[7] * 2304 + row] = a7 * Top_w[sBk[7]]; }
    }
}

// 14. Batched Argmax P1 (B=8): Dispatch (64, 8, 1); wg_x = 128 (gx = chunk, gy = b)
fn ink2_argmax_p1_b8(
    Logits: const f32[:],    // [8 * V]
    cfg: const u32[:],       // [V]
    Pval: f32[:],            // [8 * 64]
    Pidx: u32[:]             // [8 * 64]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let wg: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let V: u32 = cfg[0];
    let lb: u32 = b * V;
    var sVal: f32[128] = [-1.0e30; 128];
    var sIdx: u32[128] = [0; 128];

    var bv: f32 = -1.0e30;
    var bi: u32 = 0;
    var i: u32 = wg * 128 + lx;
    while i < V {
        let v: f32 = Logits[lb + i];
        if v > bv { bv = v; bi = i; }
        i = i + 8192;
    }
    sVal[lx] = bv; sIdx[lx] = bi;
    gpu_barrier();
    var st: u32 = 64;
    while st > 0 {
        if lx < st && sVal[lx + st] > sVal[lx] {
            sVal[lx] = sVal[lx + st]; sIdx[lx] = sIdx[lx + st];
        }
        gpu_barrier();
        st = st >> 1;
    }
    if lx == 0 { Pval[b * 64 + wg] = sVal[0]; Pidx[b * 64 + wg] = sIdx[0]; }
}

// 15. Batched Argmax P2 (B=8): Dispatch (8, 1, 1); wg_x = 64 (gx = b) -> OutTok[8]
fn ink2_argmax_p2_b8(
    Pval: const f32[:],
    Pidx: const u32[:],
    OutTok: u32[:]
) {
    gpu_workgroup(64, 1, 1);
    let lx: u32 = gpu_lx();
    let b: u32 = gpu_wg_x();
    var sVal: f32[64] = [-1.0e30; 64];
    var sIdx: u32[64] = [0; 64];
    sVal[lx] = Pval[b * 64 + lx];
    sIdx[lx] = Pidx[b * 64 + lx];
    gpu_barrier();
    var st: u32 = 32;
    while st > 0 {
        if lx < st && sVal[lx + st] > sVal[lx] {
            sVal[lx] = sVal[lx + st]; sIdx[lx] = sIdx[lx + st];
        }
        gpu_barrier();
        st = st >> 1;
    }
    if lx == 0 { OutTok[b] = sIdx[0]; }
}
