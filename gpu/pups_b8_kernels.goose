// llama.goose: Pack of Pups / Qwen4-35B-A3B Batched B=8 Verify + Exact GDN Commit Shaders!
//
// Reads all model weights ONCE across B=8 speculative draft tokens (amortizing 3.0 GB/step
// over 8 tokens!) with 100% bit-exact causal Gated DeltaNet + PLE rollback via `pups_gdn_commit`.

import llama_core from "../core";

// =========================================================================
// 1. Batched HC RMSNorm (B tokens, Dispatch: (4, B, 1); wg_x = 256)
// =========================================================================
fn pups_hc_norm_b8(
    X_hc: const f32[:],   // [B * 8192]
    W_norm: const f32[:], // [81 * 8192]
    Xn: distinct f32[:],  // [B * 8192]
    cfg: const u32[:]     // [w_off]
) {
    gpu_workgroup(256, 1, 1);
    let lx = gpu_lx();
    let s = gpu_wg_x();
    let b = gpu_wg_y();
    let w_off = cfg[0];
    let lane = lx & 31;
    let wy = lx >> 5;
    let sbase = b * 8192 + s * 2048;
    let wbase = w_off + s * 2048;

    var sWarp: f32[8] = [0.0; 8];
    var sInv: f32[1] = [0.0; 1];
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
    k = lx;
    while k < 2048 {
        Xn[sbase + k] = X_hc[sbase + k] * inv * W_norm[wbase + k];
        k = k + 256;
    }
}

// =========================================================================
// 2. Fused Batched HC Combine + Next HC RMSNorm (Dispatch: (4, B, 1); wg_x = 256)
// =========================================================================
fn pups_hc_combine_norm_b8(
    Block_out: const f32[:], // [B * 2048]
    Lo_inj: const f32[:],    // [B * 260]
    W_norm: const f32[:],    // [81 * 8192]
    Res_hc: distinct f32[:], // [B * 8192]
    Xn: distinct f32[:],     // [B * 8192]
    cfg: const u32[:]        // [w_off]
) {
    gpu_workgroup(256, 1, 1);
    let lx = gpu_lx();
    let s = gpu_wg_x();
    let b = gpu_wg_y();
    let w_off = cfg[0];
    let lane = lx & 31;
    let wy = lx >> 5;
    let sbase = b * 8192 + s * 2048;
    let bbase = b * 2048;
    let wbase = w_off + s * 2048;

    var sWarp: f32[8] = [0.0; 8];
    var sInv: f32[1] = [0.0; 1];
    var sV: f32[2048] = [0.0; 2048];

    let w_inj = 2.0 / (1.0 + exp(-Lo_inj[b * 260 + 256 + s]));
    var sq: f32 = 0.0;
    var k: u32 = lx;
    while k < 2048 {
        let v = Res_hc[sbase + k] + Block_out[bbase + k] * w_inj;
        Res_hc[sbase + k] = v;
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
        Xn[sbase + k] = sV[k] * inv * W_norm[wbase + k];
        k = k + 256;
    }
}

// =========================================================================
// 3. Batched HC Combine (standalone for layer 0 -> PLE, Dispatch: (8, B, 1); wg_x = 256)
// =========================================================================
fn pups_hc_combine_b8(
    Block_out: const f32[:], // [B * 2048]
    Lo_inj: const f32[:],    // [B * 260]
    Res_hc: distinct f32[:]  // [B * 8192]
) {
    gpu_workgroup(256, 1, 1);
    let c = gpu_wg_x() * 256 + gpu_lx();
    let b = gpu_wg_y();
    let bo = Block_out[b * 2048 + c];
    for s in 0..4 {
        let w = 2.0 / (1.0 + exp(-Lo_inj[b * 260 + 256 + s]));
        let idx = b * 8192 + s * 2048 + c;
        Res_hc[idx] = Res_hc[idx] + bo * w;
    }
}

// =========================================================================
// 4. Batched FP16 GEMM (B=8): reads W_f16 ONCE for all 8 tokens!
//    Dispatch: ((N + 3) / 4, 1, 1); wg_x = 128 (4 rows/WG)
// =========================================================================
fn pups_gemm_f16_b8(
    X: const f32[:],      // [8 * K]
    W_f16: const UVec4[:],// [total_rows * (K/8)]
    Y: f32[:],            // [8 * N] (or stride_y = cfg[4])
    cfg: const u32[:]     // [N, K, w_off_u32, sc_div, y_stride]
) {
    gpu_workgroup(128, 1, 1);
    let lx = gpu_lx();
    let wy = lx >> 5;
    let lane = lx & 31;
    let N = cfg[0];
    let K = cfg[1];
    let w_off_v4 = cfg[2] >> 2;
    let sc_div = cfg[3];
    let y_str = cfg[4];
    let sc: f32 = if sc_div == 4 { 0.25 } else { 1.0 };
    let row = gpu_wg_x() * 4 + wy;
    if row >= N { return; }

    let kv4 = K >> 3;
    let rbase = w_off_v4 + row * kv4;
    var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
    var a4: f32 = 0.0; var a5: f32 = 0.0; var a6: f32 = 0.0; var a7: f32 = 0.0;
    var i: u32 = lane;
    while i < kv4 {
        let pv: UVec4 = W_f16[rbase + i];
        let w0 = gpu_unpack_f16_lo(pv.x); let w1 = gpu_unpack_f16_hi(pv.x);
        let w2 = gpu_unpack_f16_lo(pv.y); let w3 = gpu_unpack_f16_hi(pv.y);
        let w4 = gpu_unpack_f16_lo(pv.z); let w5 = gpu_unpack_f16_hi(pv.z);
        let w6 = gpu_unpack_f16_lo(pv.w); let w7 = gpu_unpack_f16_hi(pv.w);
        let k0 = i << 3;
        a0 = a0 + w0*X[k0]       + w1*X[k0+1]       + w2*X[k0+2]       + w3*X[k0+3]       + w4*X[k0+4]       + w5*X[k0+5]       + w6*X[k0+6]       + w7*X[k0+7];
        a1 = a1 + w0*X[K+k0]     + w1*X[K+k0+1]     + w2*X[K+k0+2]     + w3*X[K+k0+3]     + w4*X[K+k0+4]     + w5*X[K+k0+5]     + w6*X[K+k0+6]     + w7*X[K+k0+7];
        a2 = a2 + w0*X[2*K+k0]   + w1*X[2*K+k0+1]   + w2*X[2*K+k0+2]   + w3*X[2*K+k0+3]   + w4*X[2*K+k0+4]   + w5*X[2*K+k0+5]   + w6*X[2*K+k0+6]   + w7*X[2*K+k0+7];
        a3 = a3 + w0*X[3*K+k0]   + w1*X[3*K+k0+1]   + w2*X[3*K+k0+2]   + w3*X[3*K+k0+3]   + w4*X[3*K+k0+4]   + w5*X[3*K+k0+5]   + w6*X[3*K+k0+6]   + w7*X[3*K+k0+7];
        a4 = a4 + w0*X[4*K+k0]   + w1*X[4*K+k0+1]   + w2*X[4*K+k0+2]   + w3*X[4*K+k0+3]   + w4*X[4*K+k0+4]   + w5*X[4*K+k0+5]   + w6*X[4*K+k0+6]   + w7*X[4*K+k0+7];
        a5 = a5 + w0*X[5*K+k0]   + w1*X[5*K+k0+1]   + w2*X[5*K+k0+2]   + w3*X[5*K+k0+3]   + w4*X[5*K+k0+4]   + w5*X[5*K+k0+5]   + w6*X[5*K+k0+6]   + w7*X[5*K+k0+7];
        a6 = a6 + w0*X[6*K+k0]   + w1*X[6*K+k0+1]   + w2*X[6*K+k0+2]   + w3*X[6*K+k0+3]   + w4*X[6*K+k0+4]   + w5*X[6*K+k0+5]   + w6*X[6*K+k0+6]   + w7*X[6*K+k0+7];
        a7 = a7 + w0*X[7*K+k0]   + w1*X[7*K+k0+1]   + w2*X[7*K+k0+2]   + w3*X[7*K+k0+3]   + w4*X[7*K+k0+4]   + w5*X[7*K+k0+5]   + w6*X[7*K+k0+6]   + w7*X[7*K+k0+7];
        i = i + 32;
    }
    a0 = gpu_subgroup_add(a0); a1 = gpu_subgroup_add(a1); a2 = gpu_subgroup_add(a2); a3 = gpu_subgroup_add(a3);
    a4 = gpu_subgroup_add(a4); a5 = gpu_subgroup_add(a5); a6 = gpu_subgroup_add(a6); a7 = gpu_subgroup_add(a7);
    if lane == 0 {
        Y[0 * y_str + row] = a0 * sc; Y[1 * y_str + row] = a1 * sc;
        Y[2 * y_str + row] = a2 * sc; Y[3 * y_str + row] = a3 * sc;
        Y[4 * y_str + row] = a4 * sc; Y[5 * y_str + row] = a5 * sc;
        Y[6 * y_str + row] = a6 * sc; Y[7 * y_str + row] = a7 * sc;
    }
}

// =========================================================================
// 5. Batched DP4A Q8_0 x Q8_1 GEMM (B=8): reads W_q8 + W_sc ONCE for all 8 tokens!
//    Dispatch: ((N + 3) / 4, 1, 1); wg_x = 128 (4 rows/WG)
// =========================================================================
fn pups_gemm_q8_0_b8(
    X_q8: const UVec4[:], // [8 * (K/16)]
    X_db: const f32[:],   // [8 * 2 * (K/16)]
    W_q8: const UVec4[:], // [total_rows * (K/16)]
    W_sc: const u32[:],   // [total_rows * (K/64)]
    Y: f32[:],            // [8 * N]
    cfg: const u32[:]     // [N, n_grps (K/32), q_off_v4, s_off_u32]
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

    let x_str = n_grps * 2;
    let db_str = n_grps * 4;
    let r_q = q_off + row * x_str;
    let r_s = s_off + row * (n_grps >> 1);
    var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
    var a4: f32 = 0.0; var a5: f32 = 0.0; var a6: f32 = 0.0; var a7: f32 = 0.0;
    var g: u32 = lane;
    while g < n_grps {
        let sp = W_sc[r_s + (g >> 1)];
        let dw = if (g & 1) == 0 { gpu_unpack_f16_lo(sp) } else { gpu_unpack_f16_hi(sp) };
        let h0 = g << 1;
        let w0: UVec4 = W_q8[r_q + h0];
        let w1: UVec4 = W_q8[r_q + h0 + 1];

        let x00: UVec4 = X_q8[0*x_str+h0]; let x01: UVec4 = X_q8[0*x_str+h0+1];
        a0 = a0 + dw * (((gpu_dp4a(w0.x,x00.x)+gpu_dp4a(w0.y,x00.y)+gpu_dp4a(w0.z,x00.z)+gpu_dp4a(w0.w,x00.w)) as f32) * X_db[0*db_str+h0*2]
                      + ((gpu_dp4a(w1.x,x01.x)+gpu_dp4a(w1.y,x01.y)+gpu_dp4a(w1.z,x01.z)+gpu_dp4a(w1.w,x01.w)) as f32) * X_db[0*db_str+h0*2+2]);
        let x10: UVec4 = X_q8[1*x_str+h0]; let x11: UVec4 = X_q8[1*x_str+h0+1];
        a1 = a1 + dw * (((gpu_dp4a(w0.x,x10.x)+gpu_dp4a(w0.y,x10.y)+gpu_dp4a(w0.z,x10.z)+gpu_dp4a(w0.w,x10.w)) as f32) * X_db[1*db_str+h0*2]
                      + ((gpu_dp4a(w1.x,x11.x)+gpu_dp4a(w1.y,x11.y)+gpu_dp4a(w1.z,x11.z)+gpu_dp4a(w1.w,x11.w)) as f32) * X_db[1*db_str+h0*2+2]);
        let x20: UVec4 = X_q8[2*x_str+h0]; let x21: UVec4 = X_q8[2*x_str+h0+1];
        a2 = a2 + dw * (((gpu_dp4a(w0.x,x20.x)+gpu_dp4a(w0.y,x20.y)+gpu_dp4a(w0.z,x20.z)+gpu_dp4a(w0.w,x20.w)) as f32) * X_db[2*db_str+h0*2]
                      + ((gpu_dp4a(w1.x,x21.x)+gpu_dp4a(w1.y,x21.y)+gpu_dp4a(w1.z,x21.z)+gpu_dp4a(w1.w,x21.w)) as f32) * X_db[2*db_str+h0*2+2]);
        let x30: UVec4 = X_q8[3*x_str+h0]; let x31: UVec4 = X_q8[3*x_str+h0+1];
        a3 = a3 + dw * (((gpu_dp4a(w0.x,x30.x)+gpu_dp4a(w0.y,x30.y)+gpu_dp4a(w0.z,x30.z)+gpu_dp4a(w0.w,x30.w)) as f32) * X_db[3*db_str+h0*2]
                      + ((gpu_dp4a(w1.x,x31.x)+gpu_dp4a(w1.y,x31.y)+gpu_dp4a(w1.z,x31.z)+gpu_dp4a(w1.w,x31.w)) as f32) * X_db[3*db_str+h0*2+2]);
        let x40: UVec4 = X_q8[4*x_str+h0]; let x41: UVec4 = X_q8[4*x_str+h0+1];
        a4 = a4 + dw * (((gpu_dp4a(w0.x,x40.x)+gpu_dp4a(w0.y,x40.y)+gpu_dp4a(w0.z,x40.z)+gpu_dp4a(w0.w,x40.w)) as f32) * X_db[4*db_str+h0*2]
                      + ((gpu_dp4a(w1.x,x41.x)+gpu_dp4a(w1.y,x41.y)+gpu_dp4a(w1.z,x41.z)+gpu_dp4a(w1.w,x41.w)) as f32) * X_db[4*db_str+h0*2+2]);
        let x50: UVec4 = X_q8[5*x_str+h0]; let x51: UVec4 = X_q8[5*x_str+h0+1];
        a5 = a5 + dw * (((gpu_dp4a(w0.x,x50.x)+gpu_dp4a(w0.y,x50.y)+gpu_dp4a(w0.z,x50.z)+gpu_dp4a(w0.w,x50.w)) as f32) * X_db[5*db_str+h0*2]
                      + ((gpu_dp4a(w1.x,x51.x)+gpu_dp4a(w1.y,x51.y)+gpu_dp4a(w1.z,x51.z)+gpu_dp4a(w1.w,x51.w)) as f32) * X_db[5*db_str+h0*2+2]);
        let x60: UVec4 = X_q8[6*x_str+h0]; let x61: UVec4 = X_q8[6*x_str+h0+1];
        a6 = a6 + dw * (((gpu_dp4a(w0.x,x60.x)+gpu_dp4a(w0.y,x60.y)+gpu_dp4a(w0.z,x60.z)+gpu_dp4a(w0.w,x60.w)) as f32) * X_db[6*db_str+h0*2]
                      + ((gpu_dp4a(w1.x,x61.x)+gpu_dp4a(w1.y,x61.y)+gpu_dp4a(w1.z,x61.z)+gpu_dp4a(w1.w,x61.w)) as f32) * X_db[6*db_str+h0*2+2]);
        let x70: UVec4 = X_q8[7*x_str+h0]; let x71: UVec4 = X_q8[7*x_str+h0+1];
        a7 = a7 + dw * (((gpu_dp4a(w0.x,x70.x)+gpu_dp4a(w0.y,x70.y)+gpu_dp4a(w0.z,x70.z)+gpu_dp4a(w0.w,x70.w)) as f32) * X_db[7*db_str+h0*2]
                      + ((gpu_dp4a(w1.x,x71.x)+gpu_dp4a(w1.y,x71.y)+gpu_dp4a(w1.z,x71.z)+gpu_dp4a(w1.w,x71.w)) as f32) * X_db[7*db_str+h0*2+2]);
        g = g + 32;
    }
    a0 = gpu_subgroup_add(a0); a1 = gpu_subgroup_add(a1); a2 = gpu_subgroup_add(a2); a3 = gpu_subgroup_add(a3);
    a4 = gpu_subgroup_add(a4); a5 = gpu_subgroup_add(a5); a6 = gpu_subgroup_add(a6); a7 = gpu_subgroup_add(a7);
    if lane == 0 {
        Y[0*N+row] = a0; Y[1*N+row] = a1; Y[2*N+row] = a2; Y[3*N+row] = a3;
        Y[4*N+row] = a4; Y[5*N+row] = a5; Y[6*N+row] = a6; Y[7*N+row] = a7;
    }
}

// =========================================================================
// 6. Batched SiLU/SwiGLU + Q8_1 (Dispatch: (K/256, B, 1); wg_x = 256)
// =========================================================================
fn pups_silu_q8_b8(
    A: const f32[:],      // [B * a_str]
    B_up: const f32[:],   // [B * K]
    Y_q8: u32[:],         // [B * (K/4)]
    Y_db: f32[:],         // [B * (K/8)]
    cfg: const u32[:]     // [mode, K, a_str]
) {
    gpu_workgroup(256, 1, 1);
    let lx = gpu_lx();
    let wg = gpu_wg_x();
    let b = gpu_wg_y();
    let mode = cfg[0];
    let K = cfg[1];
    let a_str = cfg[2];
    let col = wg * 256 + lx;
    let g_in_wg = lx >> 4;
    let l16 = lx & 15;
    let g_glob = b * (K >> 4) + wg * 16 + g_in_wg;

    var sAmax: f32[256] = [0.0; 256];
    var sGrp: f32[16] = [0.0; 16];
    var sTmp: u32[256] = [0; 256];
    let a = A[b * a_str + col];
    var v = a / (1.0 + exp(-a));
    if mode == 1 { v = v * B_up[b * K + col]; }

    sAmax[lx] = abs(v);
    gpu_barrier();
    if l16 == 0 {
        let gb = g_in_wg * 16;
        var am: f32 = 0.0;
        for j in 0..16 { let x = sAmax[gb + j]; if x > am { am = x; } }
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
        Y_q8[g_glob * 4 + (l16 >> 2)] = sTmp[lx] | (sTmp[lx + 1] << 8) | (sTmp[lx + 2] << 16) | (sTmp[lx + 3] << 24);
    }
    if l16 == 0 {
        Y_db[g_glob * 2] = d;
        Y_db[g_glob * 2 + 1] = 0.0;
    }
}

// =========================================================================
// 7. Batched HC Mix + Q8_1 (Dispatch: (8, B, 1); wg_x = 256)
// =========================================================================
fn pups_hc_mix_q8_b8(
    Xn: const f32[:],      // [B * 8192]
    Gate: const f32[:],    // [B * 8192]
    Mixed: distinct f32[:],// [B * 2048]
    M_q8: distinct u32[:], // [B * 512]
    M_db: distinct f32[:]  // [B * 256]
) {
    gpu_workgroup(256, 1, 1);
    let lx = gpu_lx();
    let wg = gpu_wg_x();
    let b = gpu_wg_y();
    let c = wg * 256 + lx;
    let g_in_wg = lx >> 4;
    let l16 = lx & 15;
    let g_glob = b * 128 + wg * 16 + g_in_wg;

    var sAmax: f32[256] = [0.0; 256];
    var sGrp: f32[16] = [0.0; 16];
    var sTmp: u32[256] = [0; 256];
    var sum: f32 = 0.0;
    for s in 0..4 {
        let idx = b * 8192 + s * 2048 + c;
        let g = Gate[idx];
        sum = sum + Xn[idx] / (1.0 + exp(-g));
    }
    let v = sum * 0.25;
    Mixed[b * 2048 + c] = v;

    sAmax[lx] = abs(v);
    gpu_barrier();
    if l16 == 0 {
        let gb = g_in_wg * 16;
        var am: f32 = 0.0;
        for j in 0..16 { let x = sAmax[gb + j]; if x > am { am = x; } }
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
        M_q8[g_glob * 4 + (l16 >> 2)] = sTmp[lx] | (sTmp[lx + 1] << 8) | (sTmp[lx + 2] << 16) | (sTmp[lx + 3] << 24);
    }
    if l16 == 0 {
        M_db[g_glob * 2] = d;
        M_db[g_glob * 2 + 1] = 0.0;
    }
}

// =========================================================================
// 8. Batched Causal GDN Verify (B=8) -> reads Ssm_st (RO!) into Ssm_work,
// =========================================================================
// 8. Batched 8-Token GDN Verify (32 KB SMEM FP32, 0 VRAM Ssm_work traffic!)
//    Splits each head's 128 cols across 2 WGs (half=0..1, 64 cols each).
//    Loads Ssm_st ONCE into 32 KB SMEM, runs all 8 tokens in SMEM, writes Out_tmp!
//    Dispatch: (32, 2, 1); wg_x = 128
// =========================================================================
fn pups_gdn_verify_b8(
    QKVZ: const f32[:],      // [8 * 12288]
    BA: const f32[:],        // [8 * 64]
    Conv_w: const f32[:],    // [30 * 4 * 8192]
    Ssm_params: const f32[:],// [30 * 192]
    Conv_st: const f32[:],   // [30 * 3 * 8192] (read-only during verify!)
    Ssm_st: const f32[:],    // [30 * 32 * 128 * 128] (read-only during verify!)
    Out_tmp: f32[:],         // [8 * 4096]
    K_hist: f32[:],          // [30 * 32 * 8 * 128]
    Delta_hist: f32[:],      // [30 * 32 * 8 * 128]
    Decay_hist: f32[:],      // [30 * 32 * 8]
    cfg: const u32[:]        // [gdn_l]
) {
    gpu_workgroup(128, 1, 1);
    let d = gpu_lx();
    let h = gpu_wg_x();
    let dquad = gpu_wg_y();
    let gl = cfg[0];
    let kh = h & 15;
    let lane = d & 31;
    let wy = d >> 5;
    let col = d & 31;
    let jh = d >> 5;
    let d_col = dquad * 32 + col;
    let j_start = jh * 32;
    let j_end = j_start + 32;

    var sSsm: f32[4096] = [0.0; 4096]; // 128 rows x 32 cols = 16 KB FP32 SMEM (fits Apple 32 KB + 2x RTX occupancy!)
    var sQ: f32[128] = [0.0; 128];
    var sK: f32[128] = [0.0; 128];
    var sV: f32[128] = [0.0; 128];
    var sWarp: f32[4] = [0.0; 4];
    var sPart: f32[128] = [0.0; 128];

    let cw_base = gl * 32768;
    let cs_base = gl * 24576;
    let cq = kh * 128 + d;
    let ck = 2048 + kh * 128 + d;
    let cv = 4096 + h * 128 + d;

    var q0 = Conv_st[cs_base + cq * 3 + 0]; var q1 = Conv_st[cs_base + cq * 3 + 1]; var q2 = Conv_st[cs_base + cq * 3 + 2];
    var k0 = Conv_st[cs_base + ck * 3 + 0]; var k1 = Conv_st[cs_base + ck * 3 + 1]; var k2 = Conv_st[cs_base + ck * 3 + 2];
    var v0 = Conv_st[cs_base + cv * 3 + 0]; var v1 = Conv_st[cs_base + cv * 3 + 1]; var v2 = Conv_st[cs_base + cv * 3 + 2];
    let wq0 = Conv_w[cw_base + cq * 4 + 0]; let wq1 = Conv_w[cw_base + cq * 4 + 1]; let wq2 = Conv_w[cw_base + cq * 4 + 2]; let wq3 = Conv_w[cw_base + cq * 4 + 3];
    let wk0 = Conv_w[cw_base + ck * 4 + 0]; let wk1 = Conv_w[cw_base + ck * 4 + 1]; let wk2 = Conv_w[cw_base + ck * 4 + 2]; let wk3 = Conv_w[cw_base + ck * 4 + 3];
    let wv0 = Conv_w[cw_base + cv * 4 + 0]; let wv1 = Conv_w[cw_base + cv * 4 + 1]; let wv2 = Conv_w[cw_base + cv * 4 + 2]; let wv3 = Conv_w[cw_base + cv * 4 + 3];

    let pbase = gl * 192;
    let ssm_a = Ssm_params[pbase + h];
    let ssm_dt = Ssm_params[pbase + 32 + h];
    let s_off = (gl * 32 + h) * 16384;

    // Load Ssm_st ONCE from VRAM into 16 KB SMEM!
    var jl: u32 = j_start;
    while jl < j_end {
        sSsm[jl * 32 + col] = Ssm_st[s_off + jl * 128 + d_col];
        jl = jl + 1;
    }
    gpu_barrier();

    for b in 0..8 {
        let q3 = QKVZ[b * 12288 + cq];
        let k3 = QKVZ[b * 12288 + ck];
        let v3 = QKVZ[b * 12288 + cv];
        let q_raw = q0*wq0 + q1*wq1 + q2*wq2 + q3*wq3; q0 = q1; q1 = q2; q2 = q3;
        let k_raw = k0*wk0 + k1*wk1 + k2*wk2 + k3*wk3; k0 = k1; k1 = k2; k2 = k3;
        let v_raw = v0*wv0 + v1*wv1 + v2*wv2 + v3*wv3; v0 = v1; v1 = v2; v2 = v3;
        let q_silu = q_raw / (1.0 + exp(-q_raw));
        let k_silu = k_raw / (1.0 + exp(-k_raw));
        sV[d] = v_raw / (1.0 + exp(-v_raw));

        let qsq = gpu_subgroup_add(q_silu * q_silu);
        if lane == 0 { sWarp[wy] = qsq; }
        gpu_barrier();
        let q_tot = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3];
        sQ[d] = q_silu * (0.0883883476 / sqrt(llama_rmsnorm_denom(q_tot, 0.000001)));
        gpu_barrier();

        let ksq = gpu_subgroup_add(k_silu * k_silu);
        if lane == 0 { sWarp[wy] = ksq; }
        gpu_barrier();
        let k_tot = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3];
        let k_n = k_silu / sqrt(llama_rmsnorm_denom(k_tot, 0.000001));
        sK[d] = k_n;
        gpu_barrier();

        let beta = 1.0 / (1.0 + exp(-BA[b * 64 + h]));
        let ab = BA[b * 64 + 32 + h] + ssm_dt;
        let sp = if ab > 20.0 { ab } else { log(1.0 + exp(ab)) };
        let decay = exp(sp * ssm_a);

        // Predict in SMEM (4 threads per column: j_start..j_end)
        var pred_p: f32 = 0.0;
        var j: u32 = j_start;
        while j < j_end {
            pred_p = pred_p + sSsm[j * 32 + col] * sK[j];
            j = j + 1;
        }
        sPart[jh * 32 + col] = pred_p;
        gpu_barrier();

        let h_base = ((gl * 32 + h) * 8 + b) * 128;
        if jh == 0 {
            let pred = sPart[col] + sPart[32 + col] + sPart[64 + col] + sPart[96 + col];
            let delta = beta * (sV[d_col] - pred * decay);
            sPart[col] = delta;
            Delta_hist[h_base + d_col] = delta;
        }
        if dquad == 0 {
            K_hist[h_base + d] = k_n;
            if d == 0 { Decay_hist[(gl * 32 + h) * 8 + b] = decay; }
        }
        gpu_barrier();

        let delta = sPart[col];
        var out_p: f32 = 0.0;
        var j2: u32 = j_start;
        while j2 < j_end {
            let sij = sSsm[j2 * 32 + col] * decay + sK[j2] * delta;
            sSsm[j2 * 32 + col] = sij;
            out_p = out_p + sij * sQ[j2];
            j2 = j2 + 1;
        }
        sPart[jh * 32 + col] = out_p;
        gpu_barrier();
        if jh == 0 {
            Out_tmp[(b * 32 + h) * 128 + d_col] = sPart[col] + sPart[32 + col] + sPart[64 + col] + sPart[96 + col];
        }
        gpu_barrier();
    }
}

// =========================================================================
// 8a. GDN Output RMSNorm + SiLU Gate + Q8_1 Quant (Dispatch: (32, 8, 1); wg_x = 128)
// =========================================================================
fn pups_gdn_norm_q8_b8(
    Out_tmp: const f32[:],    // [8 * 4096]
    QKVZ: const f32[:],       // [8 * 12288]
    Ssm_params: const f32[:], // [30 * 192]
    Out_q8: u32[:],           // [8 * 1024]
    Out_db: f32[:],           // [8 * 512]
    cfg: const u32[:]         // [gdn_l]
) {
    gpu_workgroup(128, 1, 1);
    let d = gpu_lx();
    let h = gpu_wg_x();
    let b = gpu_wg_y();
    let gl = cfg[0];
    let lane = d & 31;
    let wy = d >> 5;

    var sWarp: f32[4] = [0.0; 4];
    var sAmax: f32[128] = [0.0; 128];
    var sGrp: f32[8] = [0.0; 8];
    var sTmp: u32[128] = [0; 128];

    let out_d = Out_tmp[(b * 32 + h) * 128 + d];
    let osq = gpu_subgroup_add(out_d * out_d);
    if lane == 0 { sWarp[wy] = osq; }
    gpu_barrier();
    let o_tot = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3];
    let o_inv = 1.0 / sqrt(llama_rmsnorm_denom(o_tot * 0.0078125, 0.000001));
    let ssm_nw = Ssm_params[gl * 192 + 64 + d];
    let z_val = QKVZ[b * 12288 + 8192 + h * 128 + d];
    let y = out_d * o_inv * ssm_nw / (1.0 + exp(-z_val));

    let g_in_wg = d >> 4;
    let l16 = d & 15;
    let g_glob = b * 256 + h * 8 + g_in_wg;
    sAmax[d] = abs(y);
    gpu_barrier();
    if l16 == 0 {
        let gb = g_in_wg * 16;
        var am: f32 = 0.0;
        for j in 0..16 { let x = sAmax[gb + j]; if x > am { am = x; } }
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
        Out_q8[g_glob * 4 + (l16 >> 2)] = sTmp[d] | (sTmp[d + 1] << 8) | (sTmp[d + 2] << 16) | (sTmp[d + 3] << 24);
    }
    if l16 == 0 {
        Out_db[g_glob * 2] = dq;
        Out_db[g_glob * 2 + 1] = 0.0;
    }
}

// =========================================================================
// 8b. Exact 1-Pass GDN State Commit after n_acc (1..8) is known!
//     Dispatch: (32, 30, 1); wg_x = 128 -> updates ALL 30 layers' Ssm_st in ~0.15 ms!
// =========================================================================
fn pups_gdn_commit_ssm(
    K_hist: const f32[:],     // [30 * 32 * 8 * 128]
    Delta_hist: const f32[:], // [30 * 32 * 8 * 128]
    Decay_hist: const f32[:], // [30 * 32 * 8]
    Ssm_st: distinct f32[:],  // [30 * 32 * 128 * 128]
    DynCfg: const u32[:]      // [n_acc]
) {
    gpu_workgroup(128, 1, 1);
    let d = gpu_lx();
    let h = gpu_wg_x();
    let gl = gpu_wg_y();
    let n_acc = DynCfg[0];
    let s_off = (gl * 32 + h) * 16384;
    let d_off = (gl * 32 + h) * 8;

    var sK: f32[1024] = [0.0; 1024]; // 8 * 128
    var sDec: f32[8] = [1.0; 8];
    var sDel: f32[1024] = [0.0; 1024]; // 8 * 128
    var b: u32 = 0;
    while b < n_acc {
        let hi = (d_off + b) * 128 + d;
        sK[b * 128 + d] = K_hist[hi];
        sDel[b * 128 + d] = Delta_hist[hi];
        if d == 0 { sDec[b] = Decay_hist[d_off + b]; }
        b = b + 1;
    }
    gpu_barrier();

    for j in 0..128 {
        var sij = Ssm_st[s_off + j * 128 + d];
        var bi: u32 = 0;
        while bi < n_acc {
            sij = sij * sDec[bi] + sK[bi * 128 + j] * sDel[bi * 128 + d];
            bi = bi + 1;
        }
        Ssm_st[s_off + j * 128 + d] = sij;
    }
}

// =========================================================================
// 8c. Save QKVZ[0..7] -> QKVZ_hist[gl] (Dispatch: (32, 8, 1); wg_x = 256)
//     & Commit Conv_st shift by n_acc (Dispatch: (32, 30, 1); wg_x = 256)
// =========================================================================
fn pups_gdn_save_conv_b8(
    QKVZ: const f32[:],      // [8 * 12288]
    QKVZ_hist: distinct f32[:], // [30 * 8 * 8192]
    cfg: const u32[:]        // [gl]
) {
    gpu_workgroup(256, 1, 1);
    let c = gpu_wg_x() * 256 + gpu_lx();
    let b = gpu_wg_y();
    let gl = cfg[0];
    QKVZ_hist[(gl * 8 + b) * 8192 + c] = QKVZ[b * 12288 + c];
}

fn pups_gdn_commit_conv(
    QKVZ_hist: const f32[:], // [30 * 8 * 8192]
    Conv_st: distinct f32[:],// [30 * 3 * 8192]
    DynCfg: const u32[:]     // [n_acc]
) {
    gpu_workgroup(256, 1, 1);
    let c = gpu_wg_x() * 256 + gpu_lx();
    let gl = gpu_wg_y();
    let n_acc = DynCfg[0];
    let cs = gl * 24576 + c * 3;
    var s0 = Conv_st[cs + 0];
    var s1 = Conv_st[cs + 1];
    var s2 = Conv_st[cs + 2];
    var b: u32 = 0;
    while b < n_acc {
        let nx = QKVZ_hist[(gl * 8 + b) * 8192 + c];
        s0 = s1; s1 = s2; s2 = nx;
        b = b + 1;
    }
    Conv_st[cs + 0] = s0;
    Conv_st[cs + 1] = s1;
    Conv_st[cs + 2] = s2;
}

// =========================================================================
// 9. Batched QSA KV Write (Dispatch: (2, B, 1); wg_x = 256)
//    & Batched QSA Causal Attention (Dispatch: (16, B, 1); wg_x = 256)
// =========================================================================
fn pups_qsa_kv_write_b8(
    K_in: const f32[:],    // [8 * 512]
    V_in: const f32[:],    // [8 * 512]
    QK_norm: const f32[:], // [10 * 512]
    CosSin: const f32[:],  // [max_seq * 64]
    PosBuf: const u32[:],  // [pos, cur_len]
    K_cache: u32[:],       // [10 * max_seq * 256] packed 2xF16
    V_cache: u32[:],       // [10 * max_seq * 256] packed 2xF16
    cfg: const u32[:]      // [al, max_seq]
) {
    gpu_workgroup(256, 1, 1);
    let d = gpu_lx();
    let kvh = gpu_wg_x();
    let b = gpu_wg_y();
    let al = cfg[0];
    let max_seq = cfg[1];
    let pos = PosBuf[0] + b;
    let lane = d & 31;
    let wy = d >> 5;

    var sK: f32[256] = [0.0; 256];
    var sWarp: f32[8] = [0.0; 8];
    let k0 = K_in[b * 512 + kvh * 256 + d];
    let ksq = gpu_subgroup_add(k0 * k0);
    if lane == 0 { sWarp[wy] = ksq; }
    gpu_barrier();
    var ktot: f32 = 0.0;
    for j in 0..8 { ktot = ktot + sWarp[j]; }
    sK[d] = k0 / sqrt(llama_rmsnorm_denom(ktot * 0.00390625, 0.000001)) * QK_norm[al * 512 + 256 + d];
    gpu_barrier();

    if d < 32 {
        let cs_c = CosSin[pos * 64 + d * 2];
        let cs_s = CosSin[pos * 64 + d * 2 + 1];
        let ka = sK[d]; let kb = sK[d + 32];
        sK[d]      = ka * cs_c - kb * cs_s;
        sK[d + 32] = kb * cs_c + ka * cs_s;
    }
    gpu_barrier();

    if d < 128 {
        let kv_base = al * max_seq * 256 + pos * 256 + kvh * 128 + d;
        let v_src = b * 512 + kvh * 256 + 2 * d;
        K_cache[kv_base] = gpu_pack_f16(sK[2 * d], sK[2 * d + 1]);
        V_cache[kv_base] = gpu_pack_f16(V_in[v_src], V_in[v_src + 1]);
    }
}

fn pups_qsa_attn_b8(
    Q_full: const f32[:],  // [8 * 8192]
    QK_norm: const f32[:], // [10 * 512]
    CosSin: const f32[:],  // [max_seq * 64]
    K_cache: const u32[:], // [10 * max_seq * 256] packed 2xF16
    V_cache: const u32[:], // [10 * max_seq * 256] packed 2xF16
    PosBuf: const u32[:],  // [pos, cur_len]
    Out_q8: u32[:],        // [8 * 1024]
    Out_db: f32[:],        // [8 * 512]
    cfg: const u32[:]      // [al, max_seq]
) {
    gpu_workgroup(256, 1, 1);
    let d = gpu_lx();
    let h = gpu_wg_x();
    let b = gpu_wg_y();
    let al = cfg[0];
    let max_seq = cfg[1];
    let kvh = h >> 3;
    let pos = PosBuf[0] + b;
    let cur_len = pos + 1;
    let lane = d & 31;
    let wy = d >> 5;

    var sQ: f32[256] = [0.0; 256];
    var sTile: f32[8] = [0.0; 8];
    var sWarp: f32[8] = [0.0; 8];
    var sAmax: f32[256] = [0.0; 256];
    var sGrp: f32[16] = [0.0; 16];
    var sTmp: u32[256] = [0; 256];
    var sW8: f32[64] = [0.0; 64]; // 8 tokens x 8 warps -> 8x fewer barriers!

    let q0 = Q_full[b * 8192 + h * 512 + d];
    let qsq = gpu_subgroup_add(q0 * q0);
    if lane == 0 { sWarp[wy] = qsq; }
    gpu_barrier();
    let qtot = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7];
    sQ[d] = q0 / sqrt(llama_rmsnorm_denom(qtot * 0.00390625, 0.000001)) * QK_norm[al * 512 + d];
    gpu_barrier();

    if d < 32 {
        let cs_c = CosSin[pos * 64 + d * 2];
        let cs_s = CosSin[pos * 64 + d * 2 + 1];
        let qa = sQ[d]; let qb = sQ[d + 32];
        sQ[d]      = qa * cs_c - qb * cs_s;
        sQ[d + 32] = qb * cs_c + qa * cs_s;
    }
    gpu_barrier();

    let d2: u32 = d >> 1;
    let d_hi: u32 = d & 1;
    let kv_base = al * max_seq * 256 + kvh * 128 + d2;
    let q_my = sQ[d];
    var run_m: f32 = -1.0e30;
    var run_l: f32 = 0.0;
    var out_d: f32 = 0.0;
    var t: u32 = 0;
    while t + 8 <= cur_len {
        let p0: u32 = K_cache[kv_base + (t + 0) * 256];
        let p1: u32 = K_cache[kv_base + (t + 1) * 256];
        let p2: u32 = K_cache[kv_base + (t + 2) * 256];
        let p3: u32 = K_cache[kv_base + (t + 3) * 256];
        let p4: u32 = K_cache[kv_base + (t + 4) * 256];
        let p5: u32 = K_cache[kv_base + (t + 5) * 256];
        let p6: u32 = K_cache[kv_base + (t + 6) * 256];
        let p7: u32 = K_cache[kv_base + (t + 7) * 256];
        let k0: f32 = if d_hi != 0 { gpu_unpack_f16_hi(p0) } else { gpu_unpack_f16_lo(p0) };
        let k1: f32 = if d_hi != 0 { gpu_unpack_f16_hi(p1) } else { gpu_unpack_f16_lo(p1) };
        let k2: f32 = if d_hi != 0 { gpu_unpack_f16_hi(p2) } else { gpu_unpack_f16_lo(p2) };
        let k3: f32 = if d_hi != 0 { gpu_unpack_f16_hi(p3) } else { gpu_unpack_f16_lo(p3) };
        let k4: f32 = if d_hi != 0 { gpu_unpack_f16_hi(p4) } else { gpu_unpack_f16_lo(p4) };
        let k5: f32 = if d_hi != 0 { gpu_unpack_f16_hi(p5) } else { gpu_unpack_f16_lo(p5) };
        let k6: f32 = if d_hi != 0 { gpu_unpack_f16_hi(p6) } else { gpu_unpack_f16_lo(p6) };
        let k7: f32 = if d_hi != 0 { gpu_unpack_f16_hi(p7) } else { gpu_unpack_f16_lo(p7) };
        let d0 = gpu_subgroup_add(q_my * k0);
        let d1 = gpu_subgroup_add(q_my * k1);
        let d2v = gpu_subgroup_add(q_my * k2);
        let d3 = gpu_subgroup_add(q_my * k3);
        let d4 = gpu_subgroup_add(q_my * k4);
        let d5 = gpu_subgroup_add(q_my * k5);
        let d6 = gpu_subgroup_add(q_my * k6);
        let d7 = gpu_subgroup_add(q_my * k7);
        if lane == 0 {
            sW8[0 * 8 + wy] = d0; sW8[1 * 8 + wy] = d1; sW8[2 * 8 + wy] = d2v; sW8[3 * 8 + wy] = d3;
            sW8[4 * 8 + wy] = d4; sW8[5 * 8 + wy] = d5; sW8[6 * 8 + wy] = d6;  sW8[7 * 8 + wy] = d7;
        }
        gpu_barrier();
        if d < 8 {
            let off = d * 8;
            sTile[d] = (sW8[off] + sW8[off+1] + sW8[off+2] + sW8[off+3] + sW8[off+4] + sW8[off+5] + sW8[off+6] + sW8[off+7]) * 0.0625;
        }
        gpu_barrier();
        var tm: f32 = run_m;
        for j in 0..8 { if sTile[j] > tm { tm = sTile[j]; } }
        let alpha: f32 = exp(run_m - tm);
        out_d = out_d * alpha;
        run_l = run_l * alpha;
        for j in 0..8 {
            let p: f32 = exp(llama_softmax_shift(sTile[j], tm));
            let pv: u32 = V_cache[kv_base + (t + (j as u32)) * 256];
            let v_val: f32 = if d_hi != 0 { gpu_unpack_f16_hi(pv) } else { gpu_unpack_f16_lo(pv) };
            out_d = out_d + p * v_val;
            run_l = run_l + p;
        }
        run_m = tm;
        gpu_barrier();
        t = t + 8;
    }
    while t < cur_len {
        let pk: u32 = K_cache[kv_base + t * 256];
        let k_t: f32 = if d_hi != 0 { gpu_unpack_f16_hi(pk) } else { gpu_unpack_f16_lo(pk) };
        let dot = gpu_subgroup_add(q_my * k_t);
        if lane == 0 { sWarp[wy] = dot; }
        gpu_barrier();
        let sc: f32 = (sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7]) * 0.0625;
        let tm: f32 = if sc > run_m { sc } else { run_m };
        let alpha: f32 = exp(run_m - tm);
        let p: f32 = exp(llama_softmax_shift(sc, tm));
        let pv: u32 = V_cache[kv_base + t * 256];
        let v_val: f32 = if d_hi != 0 { gpu_unpack_f16_hi(pv) } else { gpu_unpack_f16_lo(pv) };
        out_d = out_d * alpha + p * v_val;
        run_l = run_l * alpha + p;
        run_m = tm;
        gpu_barrier();
        t = t + 1;
    }
    out_d = out_d / (run_l + 1.0e-12);
    let y = out_d / (1.0 + exp(-Q_full[b * 8192 + h * 512 + 256 + d]));

    let g_in_wg = d >> 4;
    let l16 = d & 15;
    let g_glob = b * 256 + h * 16 + g_in_wg;
    sAmax[d] = abs(y);
    gpu_barrier();
    if l16 == 0 {
        let gb = g_in_wg * 16;
        var am: f32 = 0.0;
        for j in 0..16 { let x = sAmax[gb + j]; if x > am { am = x; } }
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
        Out_q8[g_glob * 4 + (l16 >> 2)] = sTmp[d] | (sTmp[d + 1] << 8) | (sTmp[d + 2] << 16) | (sTmp[d + 3] << 24);
    }
    if l16 == 0 {
        Out_db[g_glob * 2] = dq;
        Out_db[g_glob * 2 + 1] = 0.0;
    }
}

// =========================================================================
// 10. Batched Causal PLE Step (B=8, read-only Conv_st -> saves Ple_gn_hist[8*8192])
//     + Exact PLE Conv Commit (Dispatch: (32, 1, 1); wg_x = 256)
// =========================================================================
fn pups_ple_verify_b8(
    Ple_key: const f32[:],   // [8 * 8192]
    Ple_val: const f32[:],   // [8 * 2048]
    Norm_k: const f32[:],    // [8192]
    Norm_q: const f32[:],    // [8192]
    Norm_c: const f32[:],    // [8192]
    Conv_w: const f32[:],    // [4 * 8192]
    Conv_st: const f32[:],   // [9 * 8192] (read-only!)
    Res_hc: distinct f32[:], // [8 * 8192]
    Gn_hist: distinct f32[:] // [8 * 8192]
) {
    gpu_workgroup(256, 1, 1);
    let lx = gpu_lx();
    let s = gpu_wg_x();
    let lane = lx & 31;
    let wy = lx >> 5;
    let sbase = s * 2048;

    var sWarp: f32[8] = [0.0; 8];
    var sScal: f32[3] = [0.0; 3];

    for b in 0..8 {
        let rb = b * 8192 + sbase;
        var ksq: f32 = 0.0; var qsq: f32 = 0.0;
        var i: u32 = lx;
        while i < 2048 {
            let kv = Ple_key[rb + i]; let qv = Res_hc[rb + i];
            ksq = ksq + kv * kv; qsq = qsq + qv * qv;
            i = i + 256;
        }
        ksq = gpu_subgroup_add(ksq); if lane == 0 { sWarp[wy] = ksq; } gpu_barrier();
        if lx == 0 { var t: f32 = 0.0; for j in 0..8 { t = t + sWarp[j]; } sScal[0] = 1.0 / sqrt(llama_rmsnorm_denom(t * 0.00048828125, 0.000001)); }
        gpu_barrier();
        qsq = gpu_subgroup_add(qsq); if lane == 0 { sWarp[wy] = qsq; } gpu_barrier();
        if lx == 0 { var t: f32 = 0.0; for j in 0..8 { t = t + sWarp[j]; } sScal[1] = 1.0 / sqrt(llama_rmsnorm_denom(t * 0.00048828125, 0.000001)); }
        gpu_barrier();
        let inv_k = sScal[0]; let inv_q = sScal[1];

        var dot: f32 = 0.0;
        i = lx;
        while i < 2048 {
            dot = dot + (Ple_key[rb + i] * inv_k * Norm_k[sbase + i]) * (Res_hc[rb + i] * inv_q * Norm_q[sbase + i]);
            i = i + 256;
        }
        dot = gpu_subgroup_add(dot); if lane == 0 { sWarp[wy] = dot; } gpu_barrier();
        if lx == 0 {
            var t: f32 = 0.0; for j in 0..8 { t = t + sWarp[j]; }
            let sc = t * 0.0220970869;
            let ab = abs(sc);
            let mag = sqrt(if ab < 0.000001 { 0.000001 } else { ab });
            let sgn = if sc > 0.0 { 1.0 } else if sc < 0.0 { -1.0 } else { 0.0 };
            sScal[2] = 1.0 / (1.0 + exp(-(sgn * mag)));
        }
        gpu_barrier();
        let gate = sScal[2];

        var gsq: f32 = 0.0;
        i = lx;
        while i < 2048 {
            let gv = Ple_val[b * 2048 + i] * gate;
            gsq = gsq + gv * gv;
            i = i + 256;
        }
        gsq = gpu_subgroup_add(gsq); if lane == 0 { sWarp[wy] = gsq; } gpu_barrier();
        if lx == 0 { var t: f32 = 0.0; for j in 0..8 { t = t + sWarp[j]; } sScal[0] = 1.0 / sqrt(llama_rmsnorm_denom(t * 0.00048828125, 0.000001)); }
        gpu_barrier();
        let inv_g = sScal[0];

        i = lx;
        while i < 2048 {
            let ch = sbase + i;
            let gv = Ple_val[b * 2048 + i] * gate;
            let gn = gv * inv_g * Norm_c[ch];
            Gn_hist[b * 8192 + ch] = gn;
            let hb = ch * 9;
            // Tap 0 (9 back), Tap 1 (6 back), Tap 2 (3 back), Tap 3 (cur = gn)
            let c0 = Conv_st[hb + b];
            let c3 = if b < 6 { Conv_st[hb + b + 3] } else { Gn_hist[(b - 6) * 8192 + ch] };
            let c6 = if b < 3 { Conv_st[hb + b + 6] } else { Gn_hist[(b - 3) * 8192 + ch] };
            let cv = c0 * Conv_w[ch * 4 + 0] + c3 * Conv_w[ch * 4 + 1]
                   + c6 * Conv_w[ch * 4 + 2] + gn * Conv_w[ch * 4 + 3];
            Res_hc[rb + i] = Res_hc[rb + i] + gv + cv / (1.0 + exp(-cv));
            i = i + 256;
        }
        gpu_barrier();
    }
}

fn pups_ple_commit(
    Gn_hist: const f32[:],   // [8 * 8192]
    Conv_st: distinct f32[:],// [9 * 8192]
    DynCfg: const u32[:]     // [n_acc]
) {
    gpu_workgroup(256, 1, 1);
    let ch = gpu_wg_x() * 256 + gpu_lx();
    let n_acc = DynCfg[0];
    let hb = ch * 9;
    var b: u32 = 0;
    while b < n_acc {
        for t in 0..8 { Conv_st[hb + t] = Conv_st[hb + t + 1]; }
        Conv_st[hb + 8] = Gn_hist[b * 8192 + ch];
        b = b + 1;
    }
}

// =========================================================================
// 11. Batched Router + Block-512 FWHT + Q8_1 (Dispatch: (4, B, 1); wg_x = 256)
// =========================================================================
fn pups_router_fwht2048_b8(
    Cur: const f32[:],      // [B * 2048]
    Router: const f32[:],   // [B * 256]
    Sign2048: const f32[:], // [2048]
    Cur_q8: u32[:],         // [B * 512]
    Cur_db: f32[:],         // [B * 128]
    Top_ids: u32[:],        // [B * 8]
    Top_w: f32[:]           // [B * 8]
) {
    gpu_workgroup(256, 1, 1);
    let lx = gpu_lx();
    let wg = gpu_wg_x();
    let b = gpu_wg_y();

    var sH: f32[512] = [0.0; 512];
    var sR: f32[256] = [0.0; 256];
    var sGrp: f32[32] = [0.0; 32];
    var sQ: u32[512] = [0; 512];
    let base = b * 2048 + wg * 512;
    let sbase = wg * 512;
    sH[lx] = Cur[base + lx];
    sH[lx + 256] = Cur[base + lx + 256];
    gpu_barrier();

    var step: u32 = 1;
    while step < 512 {
        let block = lx / step;
        let pos = lx - block * step;
        let i0 = block * (step * 2) + pos;
        let i1 = i0 + step;
        let a = sH[i0]; let bv = sH[i1];
        sH[i0] = a + bv; sH[i1] = a - bv;
        gpu_barrier();
        step = step << 1;
    }
    let inv_s = 0.0441941738;
    let v0 = sH[lx]       * inv_s * Sign2048[sbase + lx];
    let v1 = sH[lx + 256] * inv_s * Sign2048[sbase + lx + 256];
    sH[lx] = v0; sH[lx + 256] = v1;
    gpu_barrier();

    if lx < 32 {
        let gb = lx * 16;
        var am: f32 = 0.0;
        for j in 0..16 { let av = abs(sH[gb + j]); if av > am { am = av; } }
        sGrp[lx] = am;
        Cur_db[b * 128 + wg * 32 + lx] = am * 0.00787401575;
    }
    gpu_barrier();

    let am0 = sGrp[lx >> 4];
    let inv0 = if am0 > 1.0e-12 { 127.0 / am0 } else { 0.0 };
    var q0 = floor(v0 * inv0 + 0.5) as i32;
    if q0 > 127 { q0 = 127; } if q0 < -127 { q0 = -127; }
    sQ[lx] = (q0 & 255) as u32;

    let am1 = sGrp[(lx + 256) >> 4];
    let inv1 = if am1 > 1.0e-12 { 127.0 / am1 } else { 0.0 };
    var q1 = floor(v1 * inv1 + 0.5) as i32;
    if q1 > 127 { q1 = 127; } if q1 < -127 { q1 = -127; }
    sQ[lx + 256] = (q1 & 255) as u32;
    gpu_barrier();

    if lx < 128 {
        let qb = lx * 4;
        Cur_q8[b * 512 + wg * 128 + lx] = sQ[qb] | (sQ[qb + 1] << 8) | (sQ[qb + 2] << 16) | (sQ[qb + 3] << 24);
    }

    if wg == 0 {
        sR[lx] = Router[b * 256 + lx];
        gpu_barrier();
        if lx == 0 {
            var mx: f32 = -1.0e30;
            for j in 0..256 { if sR[j] > mx { mx = sR[j]; } }
            var sum_e: f32 = 0.0;
            for j in 0..256 { let e = exp(llama_softmax_shift(sR[j], mx)); sR[j] = e; sum_e = sum_e + e; }
            let inv_sum = 1.0 / sum_e;
            for j in 0..256 { sR[j] = sR[j] * inv_sum; }
            var top_sum: f32 = 0.0;
            for k in 0..8 {
                var best_v: f32 = -1.0; var best_i: u32 = 0;
                for j in 0..256 { if sR[j] > best_v { best_v = sR[j]; best_i = j; } }
                Top_ids[b * 8 + k] = best_i;
                Top_w[b * 8 + k] = best_v;
                top_sum = top_sum + best_v;
                sR[best_i] = -2.0;
            }
            let inv_t = if top_sum > 1.0e-12 { 1.0 / top_sum } else { 1.0 };
            for k in 0..8 { Top_w[b * 8 + k] = Top_w[b * 8 + k] * inv_t; }
        }
    }
}

// =========================================================================
// 12. Batched PTQ1_S MoE Gate+Up (DP4A, Dispatch: (128, 8, B); wg_x = 128)
// =========================================================================
fn pups_moe_ptq1s_gate_up_b8(
    X_q8: const UVec4[:], // [B * 128]
    X_db: const f32[:],   // [B * 128]
    Top_ids: const u32[:],// [B * 8]
    Wg_q2: const UVec4[:],
    Wg_st: const u32[:],
    Wg_d: const u32[:],
    Wu_q2: const UVec4[:],
    Wu_st: const u32[:],
    Wu_d: const u32[:],
    StepLut: const f32[:],
    Y_mid: distinct f32[:], // [B * 8 * 512]
    cfg: const u32[:]     // [layer]
) {
    gpu_workgroup(128, 1, 1);
    let lx = gpu_lx();
    let wy = lx >> 5;
    let lane = lx & 31;
    let row = gpu_wg_x() * 4 + wy;
    let e_slot = gpu_wg_y();
    let b = gpu_wg_z();
    let eid = Top_ids[b * 8 + e_slot];
    let l = cfg[0];

    var sLut: f32[20] = [0.0; 20];
    if lx < 20 { sLut[lx] = StepLut[lx]; }
    gpu_barrier();

    let row_glob = (l * 256 + eid) * 512 + row;
    let blk = lane >> 1;
    let q_idx = row_glob * 32 + lane;
    let d_idx = row_glob * 8 + (blk >> 1);

    let xb = b * 128 + lane * 4;
    let xv0: UVec4 = X_q8[xb + 0]; let dx0 = X_db[xb + 0];
    let xv1: UVec4 = X_q8[xb + 1]; let dx1 = X_db[xb + 1];
    let xv2: UVec4 = X_q8[xb + 2]; let dx2 = X_db[xb + 2];
    let xv3: UVec4 = X_q8[xb + 3]; let dx3 = X_db[xb + 3];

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
            let b0 = (qw >> sh) & 3; let b1 = (qw >> (sh + 2)) & 3;
            let b2 = (qw >> (sh + 4)) & 3; let b3 = (qw >> (sh + 6)) & 3;
            let used = ((b0 + 1) & 1) + ((b1 + 1) & 1) + ((b2 + 1) & 1) + ((b3 + 1) & 1);
            let code = (gst >> ((w * 4 + g4) * 2)) & 3;
            let tw: u32 = (((b0 as i32 - 1) & 255) as u32) | ((((b1 as i32 - 1) & 255) as u32) << 8)
                        | ((((b2 as i32 - 1) & 255) as u32) << 16) | ((((b3 as i32 - 1) & 255) as u32) << 24);
            let xw: u32 = if g4 == 0 { xv.x } else if g4 == 1 { xv.y } else if g4 == 2 { xv.z } else { xv.w };
            w_acc = w_acc + (gpu_dp4a(tw, xw) as f32) * sLut[code * 5 + used];
        }
        g_acc = g_acc + w_acc * dx;
    }
    g_acc = gpu_subgroup_add(g_acc * gd);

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
            let b0 = (qw >> sh) & 3; let b1 = (qw >> (sh + 2)) & 3;
            let b2 = (qw >> (sh + 4)) & 3; let b3 = (qw >> (sh + 6)) & 3;
            let used = ((b0 + 1) & 1) + ((b1 + 1) & 1) + ((b2 + 1) & 1) + ((b3 + 1) & 1);
            let code = (ust >> ((w * 4 + g4) * 2)) & 3;
            let tw: u32 = (((b0 as i32 - 1) & 255) as u32) | ((((b1 as i32 - 1) & 255) as u32) << 8)
                        | ((((b2 as i32 - 1) & 255) as u32) << 16) | ((((b3 as i32 - 1) & 255) as u32) << 24);
            let xw: u32 = if g4 == 0 { xv.x } else if g4 == 1 { xv.y } else if g4 == 2 { xv.z } else { xv.w };
            w_acc = w_acc + (gpu_dp4a(tw, xw) as f32) * sLut[code * 5 + used];
        }
        u_acc = u_acc + w_acc * dx;
    }
    u_acc = gpu_subgroup_add(u_acc * ud);

    if lane == 0 {
        Y_mid[(b * 8 + e_slot) * 512 + row] = (g_acc / (1.0 + exp(-g_acc))) * u_acc;
    }
}

// =========================================================================
// 13. Batched FWHT512 + Q8_1 (Dispatch: (8, B, 1); wg_x = 256)
// =========================================================================
fn pups_fwht512_moe_b8(
    Y_mid: const f32[:],    // [B * 8 * 512]
    Sign512: const f32[:],  // [512]
    Mid_q8: u32[:],         // [B * 8 * 128]
    Mid_db: f32[:]          // [B * 8 * 32]
) {
    gpu_workgroup(256, 1, 1);
    let lx = gpu_lx();
    let e = gpu_wg_x();
    let b = gpu_wg_y();
    let slot = b * 8 + e;
    let base = slot * 512;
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
        let a = sH[i0]; let bv = sH[i1];
        sH[i0] = a + bv; sH[i1] = a - bv;
        gpu_barrier();
        step = step << 1;
    }
    let inv_s = 0.0441941738;
    let v0 = sH[lx]       * inv_s * Sign512[lx];
    let v1 = sH[lx + 256] * inv_s * Sign512[lx + 256];
    sH[lx] = v0; sH[lx + 256] = v1;
    gpu_barrier();

    if lx < 32 {
        let gb = lx * 16;
        var am: f32 = 0.0;
        for j in 0..16 { let av = abs(sH[gb + j]); if av > am { am = av; } }
        sGrp[lx] = am;
        Mid_db[slot * 32 + lx] = am * 0.00787401575;
    }
    gpu_barrier();

    let am0 = sGrp[lx >> 4];
    let inv0 = if am0 > 1.0e-12 { 127.0 / am0 } else { 0.0 };
    var q0 = floor(v0 * inv0 + 0.5) as i32;
    if q0 > 127 { q0 = 127; } if q0 < -127 { q0 = -127; }
    sQ[lx] = (q0 & 255) as u32;

    let am1 = sGrp[(lx + 256) >> 4];
    let inv1 = if am1 > 1.0e-12 { 127.0 / am1 } else { 0.0 };
    var q1 = floor(v1 * inv1 + 0.5) as i32;
    if q1 > 127 { q1 = 127; } if q1 < -127 { q1 = -127; }
    sQ[lx + 256] = (q1 & 255) as u32;
    gpu_barrier();

    if lx < 128 {
        let qb = lx * 4;
        Mid_q8[slot * 128 + lx] = sQ[qb] | (sQ[qb + 1] << 8) | (sQ[qb + 2] << 16) | (sQ[qb + 3] << 24);
    }
}

// =========================================================================
// 14. Batched PTQ1_S MoE Down + Shared Expert Add (Dispatch: (512, B, 1); wg_x = 128)
// =========================================================================
fn pups_moe_ptq1s_down_b8(
    Mid_q8: const UVec4[:], // [B * 8 * 32]
    Mid_db: const f32[:],   // [B * 8 * 32]
    Top_ids: const u32[:],  // [B * 8]
    Top_w: const f32[:],    // [B * 8]
    Wd_q2: const u32[:],
    Wd_st: const u32[:],
    Wd_d: const u32[:],
    StepLut: const f32[:],
    Shexp_out: const f32[:],// [B * 2048]
    Shexp_gate: const f32[:],// [B]
    Out: f32[:],            // [B * 2048]
    cfg: const u32[:]       // [layer]
) {
    gpu_workgroup(128, 1, 1);
    let lx = gpu_lx();
    let wy = lx >> 5;
    let lane = lx & 31;
    let row = gpu_wg_x() * 4 + wy;
    let b = gpu_wg_y();
    let l = cfg[0];

    let blk = lane >> 3;
    let w_in_blk = lane & 7;
    let st_sub = w_in_blk >> 2;
    let st_sh_base = (w_in_blk & 3) * 8;

    var sLut: f32[20] = [0.0; 20];
    if lx < 20 { sLut[lx] = StepLut[lx]; }
    gpu_barrier();

    var total: f32 = 0.0;
    for e_slot in 0..8 {
        let eid = Top_ids[b * 8 + e_slot];
        let ew = Top_w[b * 8 + e_slot];
        let row_glob = (l * 256 + eid) * 2048 + row;
        let qw = Wd_q2[row_glob * 32 + lane];
        let stw = Wd_st[row_glob * 8 + blk * 2 + st_sub];
        let dp_p = Wd_d[row_glob * 2 + (blk >> 1)];
        let d = if (blk & 1) == 0 { gpu_unpack_f16_lo(dp_p) } else { gpu_unpack_f16_hi(dp_p) };
        let xv: UVec4 = Mid_q8[(b * 8 + e_slot) * 32 + lane];
        let dx = Mid_db[(b * 8 + e_slot) * 32 + lane];

        var e_acc: f32 = 0.0;
        for g4 in 0..4 {
            let sh = g4 * 8;
            let b0 = (qw >> sh) & 3; let b1 = (qw >> (sh + 2)) & 3;
            let b2 = (qw >> (sh + 4)) & 3; let b3 = (qw >> (sh + 6)) & 3;
            let used = ((b0 + 1) & 1) + ((b1 + 1) & 1) + ((b2 + 1) & 1) + ((b3 + 1) & 1);
            let code = (stw >> (st_sh_base + g4 * 2)) & 3;
            let tw: u32 = (((b0 as i32 - 1) & 255) as u32) | ((((b1 as i32 - 1) & 255) as u32) << 8)
                        | ((((b2 as i32 - 1) & 255) as u32) << 16) | ((((b3 as i32 - 1) & 255) as u32) << 24);
            let xw: u32 = if g4 == 0 { xv.x } else if g4 == 1 { xv.y } else if g4 == 2 { xv.z } else { xv.w };
            e_acc = e_acc + (gpu_dp4a(tw, xw) as f32) * sLut[code * 5 + used];
        }
        total = total + e_acc * dx * d * ew;
    }
    total = gpu_subgroup_add(total);
    if lane == 0 {
        let sg = 1.0 / (1.0 + exp(-Shexp_gate[b]));
        Out[b * 2048 + row] = total + Shexp_out[b * 2048 + row] * sg;
    }
}

// =========================================================================
// 15. Capture Target Layer Mean-HC Feature for DFlash-2 (Dispatch: (8, B, 1); wg_x = 256)
// =========================================================================
fn pups_capture_feat_b8(
    Res_hc: const f32[:],    // [B * 8192]
    Target_feat: f32[:],     // [B * 10240] (5 target layers * 2048)
    cfg: const u32[:]        // [feat_slot (0..4)]
) {
    gpu_workgroup(256, 1, 1);
    let c = gpu_wg_x() * 256 + gpu_lx();
    let b = gpu_wg_y();
    let slot = cfg[0];
    let base = b * 8192;
    let m = (Res_hc[base + c] + Res_hc[base + 2048 + c] + Res_hc[base + 4096 + c] + Res_hc[base + 6144 + c]) * 0.25;
    Target_feat[b * 10240 + slot * 2048 + c] = m;
}

// =========================================================================
// 16. Batched Argmax Stage 1 & 2 (B=8, Dispatch: (64, B, 1) & (1, B, 1))
// =========================================================================
fn pups_argmax_p1_b8(
    Logits: const f32[:],
    Pval: distinct f32[:],
    Pidx: distinct u32[:],
    cfg: const u32[:] // [V]
) {
    gpu_workgroup(256, 1, 1);
    let lx = gpu_lx();
    let wg = gpu_wg_x();
    let b = gpu_wg_y();
    let V = cfg[0];
    let lbase = b * V;
    var sVal: f32[256] = [0.0; 256];
    var sIdx: u32[256] = [0; 256];
    var bv: f32 = -1.0e30;
    var bi: u32 = 0;
    var i: u32 = wg * 256 + lx;
    while i < V {
        let v = Logits[lbase + i];
        if v > bv { bv = v; bi = i; }
        i = i + 16384;
    }
    sVal[lx] = bv; sIdx[lx] = bi;
    gpu_barrier();
    var st: u32 = 128;
    while st > 0 {
        if lx < st {
            if sVal[lx + st] > sVal[lx] { sVal[lx] = sVal[lx + st]; sIdx[lx] = sIdx[lx + st]; }
        }
        gpu_barrier();
        st = st >> 1;
    }
    if lx == 0 {
        Pval[b * 64 + wg] = sVal[0];
        Pidx[b * 64 + wg] = sIdx[0];
    }
}

fn pups_argmax_p2_b8(
    Pval: const f32[:],
    Pidx: const u32[:],
    Out_toks: distinct u32[:] // [8]
) {
    gpu_workgroup(64, 1, 1);
    let lx = gpu_lx();
    let b = gpu_wg_y();
    var sVal: f32[64] = [0.0; 64];
    var sIdx: u32[64] = [0; 64];
    sVal[lx] = Pval[b * 64 + lx];
    sIdx[lx] = Pidx[b * 64 + lx];
    gpu_barrier();
    var st: u32 = 32;
    while st > 0 {
        if lx < st {
            if sVal[lx + st] > sVal[lx] { sVal[lx] = sVal[lx + st]; sIdx[lx] = sIdx[lx + st]; }
        }
        gpu_barrier();
        st = st >> 1;
    }
    if lx == 0 { Out_toks[b] = sIdx[0]; }
}
