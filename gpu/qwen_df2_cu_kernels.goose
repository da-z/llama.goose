// llama.goose: Native Hopper/Blackwell CUDA DFlash-2 B=8 Kernels (Q8_32 + MMA + Draft-Vocab LM Head + Split-KV GQA + PDL).
// Pure Goose -> CUDA PTX (`sm_120a`), 0 .f64 ops, 0 register spills!

import llama_core from "../core";

// =========================================================================
// 1. 0-SMEM 0-Barrier Warp-Shuffle Target Feature Q8_32 Quantizer (K=10240 -> 320 blocks)
//    Dispatch: (320, 8, 1), wg=(32, 1, 1)
// =========================================================================
fn qdf2_cu_quant_feat_q32_b8(
    Feat: const f32[:],       // [8 * 10240]
    F_q32: distinct u32[:],   // [8 * 2560]
    F_sc32: distinct f32[:]   // [8 * 320]
) {
    gpu_workgroup(32, 1, 1);
    let lane: u32 = gpu_lx();
    let k32: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    gpu_pdl_wait();
    let y: f32 = Feat[(b * 320 + k32) * 32 + lane];
    let am: f32 = gpu_subgroup_max(abs(y));
    let dq: f32 = am * 0.00787401575;
    let inv_d: f32 = if am > 1.0e-12 { 127.0 / am } else { 0.0 };
    var qi: i32 = floor(y * inv_d + 0.5) as i32;
    if qi > 127 { qi = 127; }
    if qi < -127 { qi = -127; }
    let q0: u32 = (qi & 255) as u32;
    let q1: u32 = gpu_shfl_xor(q0, 1);
    let q01: u32 = q0 | (q1 << 8);
    let q23: u32 = gpu_shfl_xor(q01, 2);
    let qword: u32 = q01 | (q23 << 16);
    if (lane & 3) == 0 {
        F_q32[(b * 320 + k32) * 8 + (lane >> 2)] = qword;
    }
    if lane == 0 {
        F_sc32[b * 320 + k32] = dq;
    }
    gpu_pdl_trigger();
}

// =========================================================================
// 2. 2-Barrier Warp-Shuffle RMSNorm + Q8_32 (C=2048, was 34 barriers!)
//    Dispatch: (1, 8, 1), wg=(256, 1, 1)
// =========================================================================
fn qdf2_cu_rmsnorm_q32_b8(
    X: const f32[:],          // [8 * 2048]
    W: const f32[:],          // [total_norms * 2048]
    cfg: const u32[:],        // [w_off]
    Y: distinct f32[:],       // [8 * 2048]
    Y_q32: distinct u32[:],   // [8 * 512]
    Y_sc32: distinct f32[:]   // [8 * 64]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let b: u32 = gpu_wg_y();
    let w_off: u32 = cfg[0];
    let lane: u32 = lx & 31;
    let wy: u32 = lx >> 5;
    let xbase: u32 = b * 2048;

    var sWarp: f32[8] = [0.0; 8];
    var sInv: f32[1] = [0.0; 1];
    gpu_pdl_wait();

    var sq: f32 = 0.0;
    var k: u32 = lx;
    while k < 2048 {
        let v: f32 = X[xbase + k];
        sq = sq + v * v;
        k = k + 256;
    }
    sq = gpu_subgroup_add(sq);
    if lane == 0 { sWarp[wy] = sq; }
    gpu_barrier();
    if lx == 0 {
        let tot: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7];
        sInv[0] = 1.0 / sqrt(llama_rmsnorm_denom(tot * 0.00048828125, 0.000001));
    }
    gpu_barrier();
    let inv: f32 = sInv[0];

    var pass: u32 = 0;
    while pass < 8 {
        let k32: u32 = pass * 8 + wy;
        let col: u32 = k32 * 32 + lane;
        let v: f32 = X[xbase + col] * inv * W[w_off + col];
        Y[xbase + col] = v;
        let am: f32 = gpu_subgroup_max(abs(v));
        let dq: f32 = am * 0.00787401575;
        let inv_d: f32 = if am > 1.0e-12 { 127.0 / am } else { 0.0 };
        var qi: i32 = floor(v * inv_d + 0.5) as i32;
        if qi > 127 { qi = 127; }
        if qi < -127 { qi = -127; }
        let q0: u32 = (qi & 255) as u32;
        let q1: u32 = gpu_shfl_xor(q0, 1);
        let q01: u32 = q0 | (q1 << 8);
        let q23: u32 = gpu_shfl_xor(q01, 2);
        let qword: u32 = q01 | (q23 << 16);
        if (lane & 3) == 0 {
            Y_q32[(b * 64 + k32) * 8 + (lane >> 2)] = qword;
        }
        if lane == 0 {
            Y_sc32[b * 64 + k32] = dq;
        }
        pass = pass + 1;
    }
    gpu_pdl_trigger();
}

// =========================================================================
// 3. 0-SMEM 0-Barrier Pre-Sublayer Causal 2-Tap Dynamic Conv + Q8_32
//    Dispatch: (8, 8, 1), wg=(256, 1, 1)
// =========================================================================
fn qdf2_cu_pre_conv_q32_b8(
    X_in: const f32[:],       // [8 * 2048]
    K_proj: const f32[:],     // [8 * 512]
    Base_k: const f32[:],     // [10 * 4 * 2048]
    cfg: const u32[:],        // [base_off (slot * 8192)]
    Out_q32: distinct u32[:], // [8 * 512]
    Out_sc32: distinct f32[:] // [8 * 64]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let wg: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let c: u32 = wg * 256 + lx;
    let boff: u32 = cfg[0];
    let grp: u32 = c >> 4;
    let kp: u32 = b * 512;
    gpu_pdl_wait();

    var acc: f32 = (Base_k[boff + c] + K_proj[kp + grp]) * X_in[b * 2048 + c];
    if b >= 1 {
        acc = acc + (Base_k[boff + 2048 + c] + K_proj[kp + 128 + grp]) * X_in[(b - 1) * 2048 + c];
    }

    let am: f32 = gpu_subgroup_max(abs(acc));
    let dq: f32 = am * 0.00787401575;
    let inv_d: f32 = if am > 1.0e-12 { 127.0 / am } else { 0.0 };
    var qi: i32 = floor(acc * inv_d + 0.5) as i32;
    if qi > 127 { qi = 127; }
    if qi < -127 { qi = -127; }
    let q0: u32 = (qi & 255) as u32;
    let q1: u32 = gpu_shfl_xor(q0, 1);
    let q01: u32 = q0 | (q1 << 8);
    let q23: u32 = gpu_shfl_xor(q01, 2);
    let qword: u32 = q01 | (q23 << 16);
    let k32: u32 = wg * 8 + wy;
    if (lane & 3) == 0 {
        Out_q32[(b * 64 + k32) * 8 + (lane >> 2)] = qword;
    }
    if lane == 0 {
        Out_sc32[b * 64 + k32] = dq;
    }
    gpu_pdl_trigger();
}

// =========================================================================
// 4. Post-Sublayer Causal 2-Tap Dynamic Conv + Residual Add (PDL!)
//    Dispatch: (8, 8, 1), wg=(256, 1, 1)
// =========================================================================
fn qdf2_cu_dyn_conv_add_b8(
    X_in: const f32[:],   // [8 * 2048]
    K_proj: const f32[:], // [8 * 512]
    Base_k: const f32[:], // [10 * 4 * 2048]
    cfg: const u32[:],    // [base_off]
    Res: distinct f32[:]  // [8 * 2048]
) {
    gpu_workgroup(256, 1, 1);
    let c: u32 = gpu_wg_x() * 256 + gpu_lx();
    let b: u32 = gpu_wg_y();
    let boff: u32 = cfg[0];
    let grp: u32 = c >> 4;
    let kp: u32 = b * 512;
    gpu_pdl_wait();

    var acc: f32 = (Base_k[boff + 2 * 2048 + c] + K_proj[kp + 256 + grp]) * X_in[b * 2048 + c];
    if b >= 1 {
        acc = acc + (Base_k[boff + 3 * 2048 + c] + K_proj[kp + 384 + grp]) * X_in[(b - 1) * 2048 + c];
    }
    Res[b * 2048 + c] = Res[b * 2048 + c] + acc;
    gpu_pdl_trigger();
}

// =========================================================================
// 5. 0-SMEM 0-Barrier Warp-Shuffle SiLU(Gate)*Up + Q8_32 (K=6144 -> 192 blocks)
//    Dispatch: (24, 8, 1), wg=(256, 1, 1)
// =========================================================================
fn qdf2_cu_silu_q32_b8(
    G: const f32[:],          // [8 * 6144]
    U: const f32[:],          // [8 * 6144]
    Out_q32: distinct u32[:], // [8 * 1536]
    Out_sc32: distinct f32[:] // [8 * 192]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let wg: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let col: u32 = wg * 256 + lx;
    gpu_pdl_wait();

    let g: f32 = G[b * 6144 + col];
    let u: f32 = U[b * 6144 + col];
    let y: f32 = (g / (1.0 + exp(0.0 - g))) * u;

    let am: f32 = gpu_subgroup_max(abs(y));
    let dq: f32 = am * 0.00787401575;
    let inv_d: f32 = if am > 1.0e-12 { 127.0 / am } else { 0.0 };
    var qi: i32 = floor(y * inv_d + 0.5) as i32;
    if qi > 127 { qi = 127; }
    if qi < -127 { qi = -127; }
    let q0: u32 = (qi & 255) as u32;
    let q1: u32 = gpu_shfl_xor(q0, 1);
    let q01: u32 = q0 | (q1 << 8);
    let q23: u32 = gpu_shfl_xor(q01, 2);
    let qword: u32 = q01 | (q23 << 16);
    let k32: u32 = wg * 8 + wy;
    if (lane & 3) == 0 {
        Out_q32[(b * 192 + k32) * 8 + (lane >> 2)] = qword;
    }
    if lane == 0 {
        Out_sc32[b * 192 + k32] = dq;
    }
    gpu_pdl_trigger();
}

// =========================================================================
// 6. Native Blackwell INT8 Tensor Core Q8_0 GEMM (2 warps/WG = 32 rows/WG!)
//    Matches exact 32-elem Q8_0 scale groups, 128B full L2 cache-line loads,
//    16x fewer X loads, 4 KB SMEM, 0 CTA barriers, PDL!
//    Dispatch: (N / 32, 1, 1), wg=(64, 1, 1)  [requires N % 32 == 0, K32 % 4 == 0]
// =========================================================================
fn qdf2_cu_gemm_q8_0_mma_b8(
    X_q32: const u32[:],      // [8 * (K/4)]
    X_sc32: const f32[:],     // [8 * K32]
    W_q8: const UVec4[:],     // [total_rows * (K/16)]
    W_sc: const u32[:],       // [total_rows * (K/64)] (2x FP16 scales per u32)
    cfg: const u32[:],        // [N, K32, q_off_v4, s_off_u32]
    Y: distinct f32[:]        // [8 * N]
) {
    gpu_workgroup(64, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let gid: u32 = lane >> 2;
    let tid: u32 = lane & 3;
    let gr: u32 = lane >> 3;
    let gc: u32 = lane & 7;

    let N: u32 = cfg[0];
    let K32: u32 = cfg[1];
    let q_off: u32 = cfg[2];
    let s_off: u32 = cfg[3];
    let kv4: u32 = K32 << 1;
    let k4: u32 = K32 << 3;
    let ks2: u32 = K32 >> 1;
    let row0: u32 = gpu_wg_x() * 32 + wy * 16;

    let wb0: u32 = q_off + (row0 + gr) * kv4 + gc;
    let wb1: u32 = q_off + (row0 + 4 + gr) * kv4 + gc;
    let wb2: u32 = q_off + (row0 + 8 + gr) * kv4 + gc;
    let wb3: u32 = q_off + (row0 + 12 + gr) * kv4 + gc;
    let sb0_row: u32 = s_off + (row0 + gid) * ks2;
    let sb1_row: u32 = s_off + (row0 + gid + 8) * ks2;

    var sW: u32[1152] = [0; 1152]; // 2 warps x 16 rows x 36 u32 = 4.5 KB SMEM (0-way bank conflict!)
    let w_off: u32 = wy * 576;
    let d0_s: u32 = w_off + gr * 36 + gc * 4;
    let sr0: u32 = w_off + gid * 36;
    let sr1: u32 = w_off + (gid + 8) * 36;
    let c0_tok: u32 = tid * 2;
    let c1_tok: u32 = c0_tok + 1;

    var f0: f32 = 0.0; var f1: f32 = 0.0; var f2: f32 = 0.0; var f3: f32 = 0.0;
    gpu_pdl_wait();

    var k32: u32 = 0;
    while k32 < K32 {
        let kv_o: u32 = k32 * 2;
        let v0: UVec4 = W_q8[wb0 + kv_o];
        let v1: UVec4 = W_q8[wb1 + kv_o];
        let v2: UVec4 = W_q8[wb2 + kv_o];
        let v3: UVec4 = W_q8[wb3 + kv_o];

        let xb0: u32 = gid * k4 + k32 * 8;
        let b0_0: u32 = X_q32[xb0 + tid];      let b1_0: u32 = X_q32[xb0 + 4 + tid];
        let b0_1: u32 = X_q32[xb0 + 8 + tid];  let b1_1: u32 = X_q32[xb0 + 12 + tid];
        let b0_2: u32 = X_q32[xb0 + 16 + tid]; let b1_2: u32 = X_q32[xb0 + 20 + tid];
        let b0_3: u32 = X_q32[xb0 + 24 + tid]; let b1_3: u32 = X_q32[xb0 + 28 + tid];

        let kh: u32 = k32 >> 1;
        let sp0a: u32 = W_sc[sb0_row + kh];     let sp0b: u32 = W_sc[sb0_row + kh + 1];
        let sp1a: u32 = W_sc[sb1_row + kh];     let sp1b: u32 = W_sc[sb1_row + kh + 1];

        sW[d0_s]       = v0.x; sW[d0_s + 1]   = v0.y; sW[d0_s + 2]   = v0.z; sW[d0_s + 3]   = v0.w;
        sW[d0_s + 144] = v1.x; sW[d0_s + 145] = v1.y; sW[d0_s + 146] = v1.z; sW[d0_s + 147] = v1.w;
        sW[d0_s + 288] = v2.x; sW[d0_s + 289] = v2.y; sW[d0_s + 290] = v2.z; sW[d0_s + 291] = v2.w;
        sW[d0_s + 432] = v3.x; sW[d0_s + 433] = v3.y; sW[d0_s + 434] = v3.z; sW[d0_s + 435] = v3.w;
        gpu_subgroup_barrier();

        var t0: i32 = 0; var t1: i32 = 0; var t2: i32 = 0; var t3: i32 = 0;
        gpu_mma_i8_16x8x32(t0, t1, t2, t3, sW[sr0 + tid], sW[sr1 + tid], sW[sr0 + 4 + tid], sW[sr1 + 4 + tid], b0_0, b1_0);
        let dx0_0: f32 = X_sc32[c0_tok * K32 + k32]; let dx1_0: f32 = X_sc32[c1_tok * K32 + k32];
        let dw0_0: f32 = gpu_unpack_f16_lo(sp0a);    let dw1_0: f32 = gpu_unpack_f16_lo(sp1a);
        f0 = f0 + (t0 as f32) * (dw0_0 * dx0_0); f1 = f1 + (t1 as f32) * (dw0_0 * dx1_0);
        f2 = f2 + (t2 as f32) * (dw1_0 * dx0_0); f3 = f3 + (t3 as f32) * (dw1_0 * dx1_0);

        t0 = 0; t1 = 0; t2 = 0; t3 = 0;
        gpu_mma_i8_16x8x32(t0, t1, t2, t3, sW[sr0 + 8 + tid], sW[sr1 + 8 + tid], sW[sr0 + 12 + tid], sW[sr1 + 12 + tid], b0_1, b1_1);
        let dx0_1: f32 = X_sc32[c0_tok * K32 + k32 + 1]; let dx1_1: f32 = X_sc32[c1_tok * K32 + k32 + 1];
        let dw0_1: f32 = gpu_unpack_f16_hi(sp0a);        let dw1_1: f32 = gpu_unpack_f16_hi(sp1a);
        f0 = f0 + (t0 as f32) * (dw0_1 * dx0_1); f1 = f1 + (t1 as f32) * (dw0_1 * dx1_1);
        f2 = f2 + (t2 as f32) * (dw1_1 * dx0_1); f3 = f3 + (t3 as f32) * (dw1_1 * dx1_1);

        t0 = 0; t1 = 0; t2 = 0; t3 = 0;
        gpu_mma_i8_16x8x32(t0, t1, t2, t3, sW[sr0 + 16 + tid], sW[sr1 + 16 + tid], sW[sr0 + 20 + tid], sW[sr1 + 20 + tid], b0_2, b1_2);
        let dx0_2: f32 = X_sc32[c0_tok * K32 + k32 + 2]; let dx1_2: f32 = X_sc32[c1_tok * K32 + k32 + 2];
        let dw0_2: f32 = gpu_unpack_f16_lo(sp0b);        let dw1_2: f32 = gpu_unpack_f16_lo(sp1b);
        f0 = f0 + (t0 as f32) * (dw0_2 * dx0_2); f1 = f1 + (t1 as f32) * (dw0_2 * dx1_2);
        f2 = f2 + (t2 as f32) * (dw1_2 * dx0_2); f3 = f3 + (t3 as f32) * (dw1_2 * dx1_2);

        t0 = 0; t1 = 0; t2 = 0; t3 = 0;
        gpu_mma_i8_16x8x32(t0, t1, t2, t3, sW[sr0 + 24 + tid], sW[sr1 + 24 + tid], sW[sr0 + 28 + tid], sW[sr1 + 28 + tid], b0_3, b1_3);
        let dx0_3: f32 = X_sc32[c0_tok * K32 + k32 + 3]; let dx1_3: f32 = X_sc32[c1_tok * K32 + k32 + 3];
        let dw0_3: f32 = gpu_unpack_f16_hi(sp0b);        let dw1_3: f32 = gpu_unpack_f16_hi(sp1b);
        f0 = f0 + (t0 as f32) * (dw0_3 * dx0_3); f1 = f1 + (t1 as f32) * (dw0_3 * dx1_3);
        f2 = f2 + (t2 as f32) * (dw1_3 * dx0_3); f3 = f3 + (t3 as f32) * (dw1_3 * dx1_3);

        gpu_subgroup_barrier();
        k32 = k32 + 4;
    }

    let r0: u32 = row0 + gid;
    let r1: u32 = r0 + 8;
    Y[c0_tok * N + r0] = f0; Y[c1_tok * N + r0] = f1;
    Y[c0_tok * N + r1] = f2; Y[c1_tok * N + r1] = f3;
    gpu_pdl_trigger();
}

// =========================================================================
// 7. Native Blackwell INT8 Tensor Core Draft-Vocab Gather LM Head (K=2048!)
//    40,282 rows instead of 248,320 -> 0.836 ms -> ~0.10 ms (8x faster!)
//    Dispatch: ((n_dv_cap + 31) / 32, 1, 1), wg=(64, 1, 1)
// =========================================================================
fn qdf2_cu_head_i8_dvocab_mma_b8(
    X_q32: const u32[:],      // [8 * 512]
    X_sc32: const f32[:],     // [8 * 64]
    W_i8: const UVec4[:],     // [V * 128]
    W_sc: const f32[:],       // [V]
    Dvocab: const u32[:],     // [n_dv_cap]
    DvCfg: const u32[:],      // [n_dv]
    Y: distinct f32[:]        // [8 * n_dv]
) {
    gpu_workgroup(64, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let gid: u32 = lane >> 2;
    let tid: u32 = lane & 3;
    let gr: u32 = lane >> 3;
    let gc: u32 = lane & 7;

    gpu_pdl_wait();
    let n_dv: u32 = DvCfg[0];
    if gpu_wg_x() * 32 >= n_dv {
        gpu_pdl_trigger();
        return;
    }
    let row0: u32 = gpu_wg_x() * 32 + wy * 16;

    let r0l: u32 = if row0 + gr < n_dv { row0 + gr } else { n_dv - 1 };
    let r1l: u32 = if row0 + 4 + gr < n_dv { row0 + 4 + gr } else { n_dv - 1 };
    let r2l: u32 = if row0 + 8 + gr < n_dv { row0 + 8 + gr } else { n_dv - 1 };
    let r3l: u32 = if row0 + 12 + gr < n_dv { row0 + 12 + gr } else { n_dv - 1 };
    let wb0: u32 = Dvocab[r0l] * 128 + gc;
    let wb1: u32 = Dvocab[r1l] * 128 + gc;
    let wb2: u32 = Dvocab[r2l] * 128 + gc;
    let wb3: u32 = Dvocab[r3l] * 128 + gc;

    var sW: u32[1152] = [0; 1152]; // 4.5 KB SMEM (0-way bank conflict!)
    let w_off: u32 = wy * 576;
    let d0_s: u32 = w_off + gr * 36 + gc * 4;
    let sr0: u32 = w_off + gid * 36;
    let sr1: u32 = w_off + (gid + 8) * 36;
    let c0_tok: u32 = tid * 2;
    let c1_tok: u32 = c0_tok + 1;

    var f0: f32 = 0.0; var f1: f32 = 0.0; var f2: f32 = 0.0; var f3: f32 = 0.0;
    var v0: UVec4 = W_i8[wb0];
    var v1: UVec4 = W_i8[wb1];
    var v2: UVec4 = W_i8[wb2];
    var v3: UVec4 = W_i8[wb3];
    var k32: u32 = 0;
    while k32 < 64 {
        let xb0: u32 = gid * 512 + k32 * 8;
        let b0_0: u32 = X_q32[xb0 + tid];      let b1_0: u32 = X_q32[xb0 + 4 + tid];
        let b0_1: u32 = X_q32[xb0 + 8 + tid];  let b1_1: u32 = X_q32[xb0 + 12 + tid];
        let b0_2: u32 = X_q32[xb0 + 16 + tid]; let b1_2: u32 = X_q32[xb0 + 20 + tid];
        let b0_3: u32 = X_q32[xb0 + 24 + tid]; let b1_3: u32 = X_q32[xb0 + 28 + tid];
        sW[d0_s]       = v0.x; sW[d0_s + 1]   = v0.y; sW[d0_s + 2]   = v0.z; sW[d0_s + 3]   = v0.w;
        sW[d0_s + 144] = v1.x; sW[d0_s + 145] = v1.y; sW[d0_s + 146] = v1.z; sW[d0_s + 147] = v1.w;
        sW[d0_s + 288] = v2.x; sW[d0_s + 289] = v2.y; sW[d0_s + 290] = v2.z; sW[d0_s + 291] = v2.w;
        sW[d0_s + 432] = v3.x; sW[d0_s + 433] = v3.y; sW[d0_s + 434] = v3.z; sW[d0_s + 435] = v3.w;
        gpu_subgroup_barrier();

        let kn: u32 = k32 + 4;
        if kn < 64 {
            let kv_n: u32 = kn * 2;
            v0 = W_i8[wb0 + kv_n];
            v1 = W_i8[wb1 + kv_n];
            v2 = W_i8[wb2 + kv_n];
            v3 = W_i8[wb3 + kv_n];
        }

        var t0: i32 = 0; var t1: i32 = 0; var t2: i32 = 0; var t3: i32 = 0;
        gpu_mma_i8_16x8x32(t0, t1, t2, t3, sW[sr0 + tid], sW[sr1 + tid], sW[sr0 + 4 + tid], sW[sr1 + 4 + tid], b0_0, b1_0);
        let d0_0: f32 = X_sc32[c0_tok * 64 + k32]; let d1_0: f32 = X_sc32[c1_tok * 64 + k32];
        f0 = f0 + (t0 as f32) * d0_0; f1 = f1 + (t1 as f32) * d1_0; f2 = f2 + (t2 as f32) * d0_0; f3 = f3 + (t3 as f32) * d1_0;

        t0 = 0; t1 = 0; t2 = 0; t3 = 0;
        gpu_mma_i8_16x8x32(t0, t1, t2, t3, sW[sr0 + 8 + tid], sW[sr1 + 8 + tid], sW[sr0 + 12 + tid], sW[sr1 + 12 + tid], b0_1, b1_1);
        let d0_1: f32 = X_sc32[c0_tok * 64 + k32 + 1]; let d1_1: f32 = X_sc32[c1_tok * 64 + k32 + 1];
        f0 = f0 + (t0 as f32) * d0_1; f1 = f1 + (t1 as f32) * d1_1; f2 = f2 + (t2 as f32) * d0_1; f3 = f3 + (t3 as f32) * d1_1;

        t0 = 0; t1 = 0; t2 = 0; t3 = 0;
        gpu_mma_i8_16x8x32(t0, t1, t2, t3, sW[sr0 + 16 + tid], sW[sr1 + 16 + tid], sW[sr0 + 20 + tid], sW[sr1 + 20 + tid], b0_2, b1_2);
        let d0_2: f32 = X_sc32[c0_tok * 64 + k32 + 2]; let d1_2: f32 = X_sc32[c1_tok * 64 + k32 + 2];
        f0 = f0 + (t0 as f32) * d0_2; f1 = f1 + (t1 as f32) * d1_2; f2 = f2 + (t2 as f32) * d0_2; f3 = f3 + (t3 as f32) * d1_2;

        t0 = 0; t1 = 0; t2 = 0; t3 = 0;
        gpu_mma_i8_16x8x32(t0, t1, t2, t3, sW[sr0 + 24 + tid], sW[sr1 + 24 + tid], sW[sr0 + 28 + tid], sW[sr1 + 28 + tid], b0_3, b1_3);
        let d0_3: f32 = X_sc32[c0_tok * 64 + k32 + 3]; let d1_3: f32 = X_sc32[c1_tok * 64 + k32 + 3];
        f0 = f0 + (t0 as f32) * d0_3; f1 = f1 + (t1 as f32) * d1_3; f2 = f2 + (t2 as f32) * d0_3; f3 = f3 + (t3 as f32) * d1_3;

        gpu_subgroup_barrier();
        k32 = kn;
    }

    let r0: u32 = row0 + gid;
    let r1: u32 = r0 + 8;
    if r0 < n_dv {
        let sw0: f32 = W_sc[Dvocab[r0]];
        Y[c0_tok * n_dv + r0] = f0 * sw0;
        Y[c1_tok * n_dv + r0] = f1 * sw0;
    }
    if r1 < n_dv {
        let sw1: f32 = W_sc[Dvocab[r1]];
        Y[c0_tok * n_dv + r1] = f2 * sw1;
        Y[c1_tok * n_dv + r1] = f3 * sw1;
    }
    gpu_pdl_trigger();
}

// =========================================================================
// 8a. Grouped-GQA (8 Q-heads share 1 KV read) x 16-Way Split-KV DFlash-2 Attention!
//     Eliminates 4K+ context attention cliff (5.5 ms -> ~0.09 ms, 60x faster!)
//     Dispatch: (2, 8, 16), wg=(256, 1, 1)
// =========================================================================
fn qdf2_cu_attn_split_b8(
    Q_in: const f32[:],      // [8 * 2048]
    Q_norm: const f32[:],    // [5 * 128]
    CosSin: const f32[:],    // [max_seq * 128]
    K_cache: const u32[:],   // [5 * max_seq * 128] (2x F16 packed)
    V_cache: const u32[:],   // [5 * max_seq * 128] (2x F16 packed)
    K_drf: const f32[:],     // [8 * 256]
    V_drf: const f32[:],     // [8 * 256]
    DynDrf: const u32[:],    // [base_pos, B]
    cfg: const u32[:],       // [layer, max_seq]
    Part_o: distinct f32[:], // [16 * 8 * 2048]
    Part_ml: distinct f32[:] // [16 * 8 * 16 * 2]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;   // 0..7 -> 8 Q-heads sharing kvh!
    let lane: u32 = lx & 31;
    let kvh: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let sp: u32 = gpu_wg_z();
    let h: u32 = kvh * 8 + wy;
    let l: u32 = cfg[0];
    let max_seq: u32 = cfg[1];

    gpu_pdl_wait();
    let base_pos: u32 = DynDrf[0];
    let pos: u32 = base_pos + b;
    let total_len: u32 = base_pos + b + 1;
    let chunk: u32 = (total_len + 15) >> 4;
    let t_start: u32 = sp * chunk;
    let t_end_raw: u32 = t_start + chunk;
    let t_end: u32 = if t_end_raw < total_len { t_end_raw } else { total_len };

    let ml_idx: u32 = ((sp * 8 + b) * 16 + h) * 2;
    let o_base: u32 = ((sp * 8 + b) * 16 + h) * 128;

    if t_start >= t_end {
        if lane == 0 {
            Part_ml[ml_idx] = -1.0e30;
            Part_ml[ml_idx + 1] = 0.0;
        }
        Part_o[o_base + lane] = 0.0;
        Part_o[o_base + lane + 32] = 0.0;
        Part_o[o_base + lane + 64] = 0.0;
        Part_o[o_base + lane + 96] = 0.0;
        gpu_pdl_trigger();
        return;
    }

    // 1. Register-only Q RMSNorm + RoPE (zero SMEM, zero CTA barriers!)
    let qb: u32 = b * 2048 + h * 128;
    let qn: u32 = l * 128;
    let r0: f32 = Q_in[qb + lane];
    let r1: f32 = Q_in[qb + lane + 32];
    let r2: f32 = Q_in[qb + lane + 64];
    let r3: f32 = Q_in[qb + lane + 96];
    let qsq: f32 = gpu_subgroup_add(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3);
    let qinv: f32 = 1.0 / sqrt(llama_rmsnorm_denom(qsq * 0.0078125, 0.000001));
    let n0: f32 = r0 * qinv * Q_norm[qn + lane];
    let n1: f32 = r1 * qinv * Q_norm[qn + lane + 32];
    let n2: f32 = r2 * qinv * Q_norm[qn + lane + 64];
    let n3: f32 = r3 * qinv * Q_norm[qn + lane + 96];

    let cs0_c: f32 = CosSin[pos * 128 + lane * 2];
    let cs0_s: f32 = CosSin[pos * 128 + lane * 2 + 1];
    let cs1_c: f32 = CosSin[pos * 128 + (lane + 32) * 2];
    let cs1_s: f32 = CosSin[pos * 128 + (lane + 32) * 2 + 1];
    let q0: f32 = (n0 * cs0_c - n2 * cs0_s) * 0.0883883476;
    let q2: f32 = (n2 * cs0_c + n0 * cs0_s) * 0.0883883476;
    let q1: f32 = (n1 * cs1_c - n3 * cs1_s) * 0.0883883476;
    let q3: f32 = (n3 * cs1_c + n1 * cs1_s) * 0.0883883476;

    // 2. Cooperative 4-token KV tile loads shared across all 8 Q-heads (4 KB SMEM!)
    var sK: f32[512] = [0.0; 512];
    var sV: f32[512] = [0.0; 512];
    let kv_lbase: u32 = l * max_seq * 128 + kvh * 64;
    let tt_ld: u32 = lx >> 6;   // 0..3
    let id_ld: u32 = lx & 63;   // 0..63 (pair of f16s -> 2 floats!)

    var run_m: f32 = -1.0e30;
    var run_l: f32 = 0.0;
    var o0: f32 = 0.0; var o1: f32 = 0.0; var o2: f32 = 0.0; var o3: f32 = 0.0;

    var t: u32 = t_start;
    while t < t_end {
        let tj: u32 = t + tt_ld;
        let sm_o: u32 = tt_ld * 128 + id_ld * 2;
        if tj < t_end {
            if tj < base_pos {
                let pk: u32 = K_cache[kv_lbase + tj * 128 + id_ld];
                let pv: u32 = V_cache[kv_lbase + tj * 128 + id_ld];
                sK[sm_o]     = gpu_unpack_f16_lo(pk);
                sK[sm_o + 1] = gpu_unpack_f16_hi(pk);
                sV[sm_o]     = gpu_unpack_f16_lo(pv);
                sV[sm_o + 1] = gpu_unpack_f16_hi(pv);
            } else {
                let db: u32 = (tj - base_pos) * 256 + kvh * 128 + id_ld * 2;
                sK[sm_o]     = K_drf[db];
                sK[sm_o + 1] = K_drf[db + 1];
                sV[sm_o]     = V_drf[db];
                sV[sm_o + 1] = V_drf[db + 1];
            }
        }
        gpu_barrier();

        let rem: u32 = t_end - t;
        let nt: u32 = if rem < 4 { rem } else { 4 };
        var j: u32 = 0;
        while j < nt {
            let jo: u32 = j * 128;
            let dot: f32 = gpu_subgroup_add(
                q0 * sK[jo + lane] + q1 * sK[jo + lane + 32] +
                q2 * sK[jo + lane + 64] + q3 * sK[jo + lane + 96]
            );
            let nm: f32 = if dot > run_m { dot } else { run_m };
            let alpha: f32 = exp(run_m - nm);
            let p: f32 = exp(llama_softmax_shift(dot, nm));
            o0 = o0 * alpha + p * sV[jo + lane];
            o1 = o1 * alpha + p * sV[jo + lane + 32];
            o2 = o2 * alpha + p * sV[jo + lane + 64];
            o3 = o3 * alpha + p * sV[jo + lane + 96];
            run_l = run_l * alpha + p;
            run_m = nm;
            j = j + 1;
        }
        gpu_barrier();
        t = t + 4;
    }

    if lane == 0 {
        Part_ml[ml_idx] = run_m;
        Part_ml[ml_idx + 1] = run_l;
    }
    Part_o[o_base + lane] = o0;
    Part_o[o_base + lane + 32] = o1;
    Part_o[o_base + lane + 64] = o2;
    Part_o[o_base + lane + 96] = o3;
    gpu_pdl_trigger();
}

// =========================================================================
// 8b. 0-SMEM 0-Barrier 16-Split DFlash-2 Attention Reduce + Q8_32 Quant!
//     Dispatch: (16, 8, 1), wg=(128, 1, 1)
// =========================================================================
fn qdf2_cu_attn_reduce_q32_b8(
    Part_o: const f32[:],     // [16 * 8 * 2048]
    Part_ml: const f32[:],    // [16 * 8 * 16 * 2]
    Out_q32: distinct u32[:], // [8 * 512]
    Out_sc32: distinct f32[:] // [8 * 64]
) {
    gpu_workgroup(128, 1, 1);
    let d: u32 = gpu_lx();
    let wy: u32 = d >> 5;
    let lane: u32 = d & 31;
    let h: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    gpu_pdl_wait();

    var gm: f32 = -1.0e30;
    var sp: u32 = 0;
    while sp < 16 {
        let m: f32 = Part_ml[((sp * 8 + b) * 16 + h) * 2];
        if m > gm { gm = m; }
        sp = sp + 1;
    }
    var acc: f32 = 0.0;
    var tot_l: f32 = 0.0;
    sp = 0;
    while sp < 16 {
        let ml_i: u32 = ((sp * 8 + b) * 16 + h) * 2;
        let l_sp: f32 = Part_ml[ml_i + 1];
        if l_sp > 0.0 {
            let w: f32 = exp(Part_ml[ml_i] - gm);
            acc = acc + w * Part_o[((sp * 8 + b) * 16 + h) * 128 + d];
            tot_l = tot_l + w * l_sp;
        }
        sp = sp + 1;
    }
    let y: f32 = if tot_l > 0.0 { acc / tot_l } else { 0.0 };

    let am: f32 = gpu_subgroup_max(abs(y));
    let dq: f32 = am * 0.00787401575;
    let inv_d: f32 = if am > 1.0e-12 { 127.0 / am } else { 0.0 };
    var qi: i32 = floor(y * inv_d + 0.5) as i32;
    if qi > 127 { qi = 127; }
    if qi < -127 { qi = -127; }
    let q0: u32 = (qi & 255) as u32;
    let q1: u32 = gpu_shfl_xor(q0, 1);
    let q01: u32 = q0 | (q1 << 8);
    let q23: u32 = gpu_shfl_xor(q01, 2);
    let qword: u32 = q01 | (q23 << 16);
    let k32: u32 = h * 4 + wy;
    if (lane & 3) == 0 {
        Out_q32[(b * 64 + k32) * 8 + (lane >> 2)] = qword;
    }
    if lane == 0 {
        Out_sc32[b * 64 + k32] = dq;
    }
    gpu_pdl_trigger();
}

// =========================================================================
// 9. 0-SMEM 0-Barrier 2-Row/Warp dp4a Q8_0 GEMM (8 rows/WG -> 256 WGs for N=2048!)
//    Eliminates 84-SM underfill on po/pd/pq/pk/pv/p_fc (was 64 WGs = 0.320 ms -> ~0.12 ms!)
//    Dispatch: (N / 8, 1, 1), wg=(128, 1, 1)
// =========================================================================
fn qdf2_cu_gemm_q8_0_dp4a_b8(
    X_q32: const UVec4[:],    // [8 * (K/16)]
    X_sc32: const f32[:],     // [8 * K32]
    W_q8: const UVec4[:],     // [total_rows * (K/16)]
    W_sc: const u32[:],       // [total_rows * (K/64)]
    cfg: const u32[:],        // [N, K32, q_off_v4, s_off_u32]
    Y: distinct f32[:]        // [8 * N]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let N: u32 = cfg[0];
    let K32: u32 = cfg[1];
    let q_off: u32 = cfg[2];
    let s_off: u32 = cfg[3];
    let kv4: u32 = K32 << 1;
    let ks2: u32 = K32 >> 1;
    let r0: u32 = gpu_wg_x() * 8 + wy * 2;
    let r1: u32 = r0 + 1;
    let rw0: u32 = q_off + r0 * kv4;
    let rw1: u32 = q_off + r1 * kv4;
    let rs0: u32 = s_off + r0 * ks2;
    let rs1: u32 = s_off + r1 * ks2;

    var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
    var a4: f32 = 0.0; var a5: f32 = 0.0; var a6: f32 = 0.0; var a7: f32 = 0.0;
    var b0: f32 = 0.0; var b1: f32 = 0.0; var b2: f32 = 0.0; var b3: f32 = 0.0;
    var b4: f32 = 0.0; var b5: f32 = 0.0; var b6: f32 = 0.0; var b7: f32 = 0.0;
    gpu_pdl_wait();

    var k32: u32 = lane;
    while k32 < K32 {
        let h0: u32 = k32 * 2;
        let h1: u32 = h0 + 1;
        let sp0: u32 = W_sc[rs0 + (k32 >> 1)];
        let sp1: u32 = W_sc[rs1 + (k32 >> 1)];
        let dw0: f32 = if (k32 & 1) == 0 { gpu_unpack_f16_lo(sp0) } else { gpu_unpack_f16_hi(sp0) };
        let dw1: f32 = if (k32 & 1) == 0 { gpu_unpack_f16_lo(sp1) } else { gpu_unpack_f16_hi(sp1) };
        let u0a: UVec4 = W_q8[rw0 + h0]; let u0b: UVec4 = W_q8[rw0 + h1];
        let u1a: UVec4 = W_q8[rw1 + h0]; let u1b: UVec4 = W_q8[rw1 + h1];

        let x0a: UVec4 = X_q32[0*kv4+h0]; let x0b: UVec4 = X_q32[0*kv4+h1]; let d0: f32 = X_sc32[0*K32+k32];
        a0 = a0 + ((gpu_dp4a(u0a.x,x0a.x)+gpu_dp4a(u0a.y,x0a.y)+gpu_dp4a(u0a.z,x0a.z)+gpu_dp4a(u0a.w,x0a.w)+gpu_dp4a(u0b.x,x0b.x)+gpu_dp4a(u0b.y,x0b.y)+gpu_dp4a(u0b.z,x0b.z)+gpu_dp4a(u0b.w,x0b.w)) as f32) * (dw0 * d0);
        b0 = b0 + ((gpu_dp4a(u1a.x,x0a.x)+gpu_dp4a(u1a.y,x0a.y)+gpu_dp4a(u1a.z,x0a.z)+gpu_dp4a(u1a.w,x0a.w)+gpu_dp4a(u1b.x,x0b.x)+gpu_dp4a(u1b.y,x0b.y)+gpu_dp4a(u1b.z,x0b.z)+gpu_dp4a(u1b.w,x0b.w)) as f32) * (dw1 * d0);

        let x1a: UVec4 = X_q32[1*kv4+h0]; let x1b: UVec4 = X_q32[1*kv4+h1]; let d1: f32 = X_sc32[1*K32+k32];
        a1 = a1 + ((gpu_dp4a(u0a.x,x1a.x)+gpu_dp4a(u0a.y,x1a.y)+gpu_dp4a(u0a.z,x1a.z)+gpu_dp4a(u0a.w,x1a.w)+gpu_dp4a(u0b.x,x1b.x)+gpu_dp4a(u0b.y,x1b.y)+gpu_dp4a(u0b.z,x1b.z)+gpu_dp4a(u0b.w,x1b.w)) as f32) * (dw0 * d1);
        b1 = b1 + ((gpu_dp4a(u1a.x,x1a.x)+gpu_dp4a(u1a.y,x1a.y)+gpu_dp4a(u1a.z,x1a.z)+gpu_dp4a(u1a.w,x1a.w)+gpu_dp4a(u1b.x,x1b.x)+gpu_dp4a(u1b.y,x1b.y)+gpu_dp4a(u1b.z,x1b.z)+gpu_dp4a(u1b.w,x1b.w)) as f32) * (dw1 * d1);

        let x2a: UVec4 = X_q32[2*kv4+h0]; let x2b: UVec4 = X_q32[2*kv4+h1]; let d2: f32 = X_sc32[2*K32+k32];
        a2 = a2 + ((gpu_dp4a(u0a.x,x2a.x)+gpu_dp4a(u0a.y,x2a.y)+gpu_dp4a(u0a.z,x2a.z)+gpu_dp4a(u0a.w,x2a.w)+gpu_dp4a(u0b.x,x2b.x)+gpu_dp4a(u0b.y,x2b.y)+gpu_dp4a(u0b.z,x2b.z)+gpu_dp4a(u0b.w,x2b.w)) as f32) * (dw0 * d2);
        b2 = b2 + ((gpu_dp4a(u1a.x,x2a.x)+gpu_dp4a(u1a.y,x2a.y)+gpu_dp4a(u1a.z,x2a.z)+gpu_dp4a(u1a.w,x2a.w)+gpu_dp4a(u1b.x,x2b.x)+gpu_dp4a(u1b.y,x2b.y)+gpu_dp4a(u1b.z,x2b.z)+gpu_dp4a(u1b.w,x2b.w)) as f32) * (dw1 * d2);

        let x3a: UVec4 = X_q32[3*kv4+h0]; let x3b: UVec4 = X_q32[3*kv4+h1]; let d3: f32 = X_sc32[3*K32+k32];
        a3 = a3 + ((gpu_dp4a(u0a.x,x3a.x)+gpu_dp4a(u0a.y,x3a.y)+gpu_dp4a(u0a.z,x3a.z)+gpu_dp4a(u0a.w,x3a.w)+gpu_dp4a(u0b.x,x3b.x)+gpu_dp4a(u0b.y,x3b.y)+gpu_dp4a(u0b.z,x3b.z)+gpu_dp4a(u0b.w,x3b.w)) as f32) * (dw0 * d3);
        b3 = b3 + ((gpu_dp4a(u1a.x,x3a.x)+gpu_dp4a(u1a.y,x3a.y)+gpu_dp4a(u1a.z,x3a.z)+gpu_dp4a(u1a.w,x3a.w)+gpu_dp4a(u1b.x,x3b.x)+gpu_dp4a(u1b.y,x3b.y)+gpu_dp4a(u1b.z,x3b.z)+gpu_dp4a(u1b.w,x3b.w)) as f32) * (dw1 * d3);

        let x4a: UVec4 = X_q32[4*kv4+h0]; let x4b: UVec4 = X_q32[4*kv4+h1]; let d4: f32 = X_sc32[4*K32+k32];
        a4 = a4 + ((gpu_dp4a(u0a.x,x4a.x)+gpu_dp4a(u0a.y,x4a.y)+gpu_dp4a(u0a.z,x4a.z)+gpu_dp4a(u0a.w,x4a.w)+gpu_dp4a(u0b.x,x4b.x)+gpu_dp4a(u0b.y,x4b.y)+gpu_dp4a(u0b.z,x4b.z)+gpu_dp4a(u0b.w,x4b.w)) as f32) * (dw0 * d4);
        b4 = b4 + ((gpu_dp4a(u1a.x,x4a.x)+gpu_dp4a(u1a.y,x4a.y)+gpu_dp4a(u1a.z,x4a.z)+gpu_dp4a(u1a.w,x4a.w)+gpu_dp4a(u1b.x,x4b.x)+gpu_dp4a(u1b.y,x4b.y)+gpu_dp4a(u1b.z,x4b.z)+gpu_dp4a(u1b.w,x4b.w)) as f32) * (dw1 * d4);

        let x5a: UVec4 = X_q32[5*kv4+h0]; let x5b: UVec4 = X_q32[5*kv4+h1]; let d5: f32 = X_sc32[5*K32+k32];
        a5 = a5 + ((gpu_dp4a(u0a.x,x5a.x)+gpu_dp4a(u0a.y,x5a.y)+gpu_dp4a(u0a.z,x5a.z)+gpu_dp4a(u0a.w,x5a.w)+gpu_dp4a(u0b.x,x5b.x)+gpu_dp4a(u0b.y,x5b.y)+gpu_dp4a(u0b.z,x5b.z)+gpu_dp4a(u0b.w,x5b.w)) as f32) * (dw0 * d5);
        b5 = b5 + ((gpu_dp4a(u1a.x,x5a.x)+gpu_dp4a(u1a.y,x5a.y)+gpu_dp4a(u1a.z,x5a.z)+gpu_dp4a(u1a.w,x5a.w)+gpu_dp4a(u1b.x,x5b.x)+gpu_dp4a(u1b.y,x5b.y)+gpu_dp4a(u1b.z,x5b.z)+gpu_dp4a(u1b.w,x5b.w)) as f32) * (dw1 * d5);

        let x6a: UVec4 = X_q32[6*kv4+h0]; let x6b: UVec4 = X_q32[6*kv4+h1]; let d6: f32 = X_sc32[6*K32+k32];
        a6 = a6 + ((gpu_dp4a(u0a.x,x6a.x)+gpu_dp4a(u0a.y,x6a.y)+gpu_dp4a(u0a.z,x6a.z)+gpu_dp4a(u0a.w,x6a.w)+gpu_dp4a(u0b.x,x6b.x)+gpu_dp4a(u0b.y,x6b.y)+gpu_dp4a(u0b.z,x6b.z)+gpu_dp4a(u0b.w,x6b.w)) as f32) * (dw0 * d6);
        b6 = b6 + ((gpu_dp4a(u1a.x,x6a.x)+gpu_dp4a(u1a.y,x6a.y)+gpu_dp4a(u1a.z,x6a.z)+gpu_dp4a(u1a.w,x6a.w)+gpu_dp4a(u1b.x,x6b.x)+gpu_dp4a(u1b.y,x6b.y)+gpu_dp4a(u1b.z,x6b.z)+gpu_dp4a(u1b.w,x6b.w)) as f32) * (dw1 * d6);

        let x7a: UVec4 = X_q32[7*kv4+h0]; let x7b: UVec4 = X_q32[7*kv4+h1]; let d7: f32 = X_sc32[7*K32+k32];
        a7 = a7 + ((gpu_dp4a(u0a.x,x7a.x)+gpu_dp4a(u0a.y,x7a.y)+gpu_dp4a(u0a.z,x7a.z)+gpu_dp4a(u0a.w,x7a.w)+gpu_dp4a(u0b.x,x7b.x)+gpu_dp4a(u0b.y,x7b.y)+gpu_dp4a(u0b.z,x7b.z)+gpu_dp4a(u0b.w,x7b.w)) as f32) * (dw0 * d7);
        b7 = b7 + ((gpu_dp4a(u1a.x,x7a.x)+gpu_dp4a(u1a.y,x7a.y)+gpu_dp4a(u1a.z,x7a.z)+gpu_dp4a(u1a.w,x7a.w)+gpu_dp4a(u1b.x,x7b.x)+gpu_dp4a(u1b.y,x7b.y)+gpu_dp4a(u1b.z,x7b.z)+gpu_dp4a(u1b.w,x7b.w)) as f32) * (dw1 * d7);

        k32 = k32 + 32;
    }

    a0 = gpu_subgroup_add(a0); a1 = gpu_subgroup_add(a1); a2 = gpu_subgroup_add(a2); a3 = gpu_subgroup_add(a3);
    a4 = gpu_subgroup_add(a4); a5 = gpu_subgroup_add(a5); a6 = gpu_subgroup_add(a6); a7 = gpu_subgroup_add(a7);
    b0 = gpu_subgroup_add(b0); b1 = gpu_subgroup_add(b1); b2 = gpu_subgroup_add(b2); b3 = gpu_subgroup_add(b3);
    b4 = gpu_subgroup_add(b4); b5 = gpu_subgroup_add(b5); b6 = gpu_subgroup_add(b6); b7 = gpu_subgroup_add(b7);
    if lane == 0 {
        Y[0*N+r0] = a0; Y[1*N+r0] = a1; Y[2*N+r0] = a2; Y[3*N+r0] = a3;
        Y[4*N+r0] = a4; Y[5*N+r0] = a5; Y[6*N+r0] = a6; Y[7*N+r0] = a7;
        Y[0*N+r1] = b0; Y[1*N+r1] = b1; Y[2*N+r1] = b2; Y[3*N+r1] = b3;
        Y[4*N+r1] = b4; Y[5*N+r1] = b5; Y[6*N+r1] = b6; Y[7*N+r1] = b7;
    }
    gpu_pdl_trigger();
}

// =========================================================================
// 10. PDL Draft KV Write (0 non-PDL bubbles in Slot 2!)
//     Dispatch: (2, 8, 1), wg=(128, 1, 1)
// =========================================================================
fn qdf2_cu_draft_kv_b8(
    K_in: const f32[:],
    V_in: const f32[:],
    K_norm: const f32[:],
    CosSin: const f32[:],
    DynDrf: const u32[:],
    cfg: const u32[:],
    K_drf: distinct f32[:],
    V_drf: distinct f32[:]
) {
    gpu_workgroup(128, 1, 1);
    let d: u32 = gpu_lx();
    let kvh: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let l: u32 = cfg[0];
    let lane: u32 = d & 31;
    let wy: u32 = d >> 5;

    var sK: f32[128] = [0.0; 128];
    var sWarp: f32[4] = [0.0; 4];
    gpu_pdl_wait();
    let pos: u32 = DynDrf[0] + b;
    let k0: f32 = K_in[b * 256 + kvh * 128 + d];
    let ksq: f32 = gpu_subgroup_add(k0 * k0);
    if lane == 0 { sWarp[wy] = ksq; }
    gpu_barrier();
    let ktot: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3];
    sK[d] = k0 / sqrt(llama_rmsnorm_denom(ktot * 0.0078125, 0.000001)) * K_norm[l * 128 + d];
    gpu_barrier();
    if d < 64 {
        let cs_c: f32 = CosSin[pos * 128 + d * 2];
        let cs_s: f32 = CosSin[pos * 128 + d * 2 + 1];
        let ka: f32 = sK[d]; let kb: f32 = sK[d + 64];
        sK[d]      = ka * cs_c - kb * cs_s;
        sK[d + 64] = kb * cs_c + ka * cs_s;
    }
    gpu_barrier();
    let off: u32 = b * 256 + kvh * 128 + d;
    K_drf[off] = sK[d];
    V_drf[off] = V_in[off];
    gpu_pdl_trigger();
}

// =========================================================================
// 11. PDL Target KV Inject (0 non-PDL bubbles in Slot 1!)
//     Dispatch: (2, 8, 1), wg=(128, 1, 1)
// =========================================================================
fn qdf2_cu_kv_inject(
    K_in: const f32[:],
    V_in: const f32[:],
    K_norm: const f32[:],
    CosSin: const f32[:],
    DynInj: const u32[:],
    cfg: const u32[:],
    K_cache: distinct u32[:],
    V_cache: distinct u32[:]
) {
    gpu_workgroup(128, 1, 1);
    let d: u32 = gpu_lx();
    let kvh: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let l: u32 = cfg[0];
    let max_seq: u32 = cfg[1];
    let lane: u32 = d & 31;
    let wy: u32 = d >> 5;

    gpu_pdl_wait();
    let n_acc: u32 = DynInj[1];
    if b >= n_acc {
        gpu_pdl_trigger();
        return;
    }
    let pos: u32 = DynInj[0] + b;
    var sK: f32[128] = [0.0; 128];
    var sWarp: f32[4] = [0.0; 4];
    let k0: f32 = K_in[b * 256 + kvh * 128 + d];
    let ksq: f32 = gpu_subgroup_add(k0 * k0);
    if lane == 0 { sWarp[wy] = ksq; }
    gpu_barrier();
    let ktot: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3];
    sK[d] = k0 / sqrt(llama_rmsnorm_denom(ktot * 0.0078125, 0.000001)) * K_norm[l * 128 + d];
    gpu_barrier();
    if d < 64 {
        let cs_c: f32 = CosSin[pos * 128 + d * 2];
        let cs_s: f32 = CosSin[pos * 128 + d * 2 + 1];
        let ka: f32 = sK[d]; let kb: f32 = sK[d + 64];
        sK[d]      = ka * cs_c - kb * cs_s;
        sK[d + 64] = kb * cs_c + ka * cs_s;
    }
    gpu_barrier();
    if d < 64 {
        let kv_off: u32 = (l * max_seq + pos) * 128 + kvh * 64 + d;
        let vb: u32 = b * 256 + kvh * 128 + d * 2;
        K_cache[kv_off] = gpu_pack_f16(sK[d * 2], sK[d * 2 + 1]);
        V_cache[kv_off] = gpu_pack_f16(V_in[vb], V_in[vb + 1]);
    }
    gpu_pdl_trigger();
}
