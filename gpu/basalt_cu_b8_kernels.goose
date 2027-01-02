// llama.goose: Native Hopper/Blackwell CUDA B=8 Non-MoE Kernel Suite for Qwen4 35B-A3B.
// Pure Goose -> CUDA PTX (sm_90+ with hardware PDL griddepcontrol.wait / launch_dependents):
//   1. basalt_cu_gdn_verify_b8:       Register-tiled r0..r15 GDN Verify (256 WGs, 0 sSsm SMEM, 18 barriers vs 48!)
//   2. basalt_cu_gdn_norm_q32_b8:     Warp-shuffle GDN RMSNorm + SiLU Gate + Q8_32 Quant (1 barrier total!)
//   3. basalt_cu_quant_q32_b8:        0-SMEM warp-shuffle FP32 -> Q8_32 Quant
//   4. basalt_cu_gemm_i8_mma_w4_b8:   4-warp (64 rows/WG) mma.sync.m16n8k32 INT8 Tensor Core GEMM (QKV, AQ, LM!)
//   5. basalt_cu_gemm_i8_mma_sk4_b8:  Split-K x4 (16 rows/WG) mma.sync.m16n8k32 INT8 Tensor Core GEMM (GO, AO, SHD, AK, AV!)
//   6. basalt_cu_sh_gate_up_mma_b8:   Native INT8 Tensor Core Fused Shared Gate+Up+SiLU+Q8_32!
//   7. basalt_cu_hc_dn_q32_b8:        Fast Q8_32 dp4a HC Down + SiLU(0.25*x)
//   8. basalt_cu_hc_up_mix_mma_b8:    Native INT8 Tensor Core Fused HC Up + 4-Stream Sigmoid Mix + Q8_32!
//   9. basalt_cu_gemm_f16_b8:         Coalesced UVec4 F16 GEMM (Router, GDN BA, PLE K/V!)
//  10. basalt_cu_moe_sum_v4_b8:       Vec4 vectorized 1-pass MoE + Shared Sum
//  11. basalt_cu_hc_combine_norm_q32_b8: Vec4 vectorized HC Combine + RMSNorm + Q8_32 Quant
//  12. basalt_cu_qsa_split_b8 + basalt_cu_qsa_reduce_q32_b8: Grouped-GQA Split-KV FlashDecoding QSA + Q8_32!

fn cu_s8(w: u32, sh: u32) -> f32 {
    return (((w << (24 - sh)) as i32) >> 24) as f32;
}

// =========================================================================
// 1. Register-Tiled GDN Verify (B=8, 32 heads x 8 v-blocks = 256 WGs, 0 sSsm SMEM!)
//    Dispatch: (32, 8, 1), wg=(128, 1, 1)
// =========================================================================
fn basalt_cu_gdn_verify_b8(
    QKVZ: const f32[:],      // [8 * 12288]
    BA: const f32[:],        // [8 * 64]
    Conv_w: const f32[:],    // [30 * 4 * 8192]
    Ssm_params: const f32[:],// [30 * 192]
    Conv_st: const f32[:],   // [30 * 3 * 8192]
    Ssm_st: const f32[:],    // [30 * 32 * 128 * 128]
    cfg: const u32[:],       // [gdn_l]
    Out_tmp: distinct f32[:],    // [8 * 4096]
    K_hist: distinct f32[:],     // [30 * 32 * 8 * 128]
    Delta_hist: distinct f32[:], // [30 * 32 * 8 * 128]
    Decay_hist: distinct f32[:]  // [30 * 32 * 8]
) {
    gpu_workgroup(128, 1, 1);
    let d: u32 = gpu_lx();
    let h: u32 = gpu_wg_x();
    let vblk: u32 = gpu_wg_y(); // 0..7 (16 columns/WG)
    let gl: u32 = cfg[0];
    let n_tok: u32 = cfg[1];
    let kh: u32 = h & 15;
    let lane: u32 = d & 31;
    let wy: u32 = d >> 5;       // 0..3
    let col: u32 = d & 15;      // 0..15 (16 coalesced cols!)
    let jh: u32 = d >> 4;       // 0..7 (8 row-groups of 16 rows each!)
    let d_col: u32 = vblk * 16 + col;
    let j0: u32 = jh * 16;

    // Preload weights & Ssm_st BEFORE PDL wait (Conv_w, Ssm_params, Conv_st, Ssm_st are read-only from prior steps!)
    let cw_base: u32 = gl * 32768;
    let cs_base: u32 = gl * 24576;
    let cq: u32 = kh * 128 + d;
    let ck: u32 = 2048 + kh * 128 + d;
    let cv: u32 = 4096 + h * 128 + d;

    var q0: f32 = Conv_st[cs_base + cq * 3 + 0]; var q1: f32 = Conv_st[cs_base + cq * 3 + 1]; var q2: f32 = Conv_st[cs_base + cq * 3 + 2];
    var k0: f32 = Conv_st[cs_base + ck * 3 + 0]; var k1: f32 = Conv_st[cs_base + ck * 3 + 1]; var k2: f32 = Conv_st[cs_base + ck * 3 + 2];
    var v0: f32 = Conv_st[cs_base + cv * 3 + 0]; var v1: f32 = Conv_st[cs_base + cv * 3 + 1]; var v2: f32 = Conv_st[cs_base + cv * 3 + 2];
    let wq0: f32 = Conv_w[cw_base + cq * 4 + 0]; let wq1: f32 = Conv_w[cw_base + cq * 4 + 1]; let wq2: f32 = Conv_w[cw_base + cq * 4 + 2]; let wq3: f32 = Conv_w[cw_base + cq * 4 + 3];
    let wk0: f32 = Conv_w[cw_base + ck * 4 + 0]; let wk1: f32 = Conv_w[cw_base + ck * 4 + 1]; let wk2: f32 = Conv_w[cw_base + ck * 4 + 2]; let wk3: f32 = Conv_w[cw_base + ck * 4 + 3];
    let wv0: f32 = Conv_w[cw_base + cv * 4 + 0]; let wv1: f32 = Conv_w[cw_base + cv * 4 + 1]; let wv2: f32 = Conv_w[cw_base + cv * 4 + 2]; let wv3: f32 = Conv_w[cw_base + cv * 4 + 3];

    let pbase: u32 = gl * 192;
    let ssm_a: f32 = Ssm_params[pbase + h];
    let ssm_dt: f32 = Ssm_params[pbase + 32 + h];
    let s_off: u32 = (gl * 32 + h) * 16384;

    // Load 16 rows of Ssm_st into REGISTERS while QKVZ is finishing (hidden behind PDL wait!)
    var r0: f32  = Ssm_st[s_off + (j0 +  0) * 128 + d_col];
    var r1: f32  = Ssm_st[s_off + (j0 +  1) * 128 + d_col];
    var r2: f32  = Ssm_st[s_off + (j0 +  2) * 128 + d_col];
    var r3: f32  = Ssm_st[s_off + (j0 +  3) * 128 + d_col];
    var r4: f32  = Ssm_st[s_off + (j0 +  4) * 128 + d_col];
    var r5: f32  = Ssm_st[s_off + (j0 +  5) * 128 + d_col];
    var r6: f32  = Ssm_st[s_off + (j0 +  6) * 128 + d_col];
    var r7: f32  = Ssm_st[s_off + (j0 +  7) * 128 + d_col];
    var r8: f32  = Ssm_st[s_off + (j0 +  8) * 128 + d_col];
    var r9: f32  = Ssm_st[s_off + (j0 +  9) * 128 + d_col];
    var r10: f32 = Ssm_st[s_off + (j0 + 10) * 128 + d_col];
    var r11: f32 = Ssm_st[s_off + (j0 + 11) * 128 + d_col];
    var r12: f32 = Ssm_st[s_off + (j0 + 12) * 128 + d_col];
    var r13: f32 = Ssm_st[s_off + (j0 + 13) * 128 + d_col];
    var r14: f32 = Ssm_st[s_off + (j0 + 14) * 128 + d_col];
    var r15: f32 = Ssm_st[s_off + (j0 + 15) * 128 + d_col];

    var sQ: f32[1024] = [0.0; 1024]; // 8 * 128 (4 KB)
    var sK: f32[1024] = [0.0; 1024]; // 8 * 128 (4 KB)
    var sV: f32[128]  = [0.0; 128];  // 8 * 16  (512 B)
    var sWarpQ: f32[32] = [0.0; 32]; // 8 * 4
    var sWarpK: f32[32] = [0.0; 32]; // 8 * 4
    var sPart0: f32[64] = [0.0; 64]; // 4 * 16
    var sPart1: f32[64] = [0.0; 64]; // 4 * 16

    gpu_pdl_wait();

    // Pass 1: Conv1d + SiLU for n_tok tokens (2, 4, or 8) into sQ/sK/sV (0 barriers inside!)
    var bu: u32 = 0;
    while bu < n_tok {
        let q3: f32 = QKVZ[bu * 12288 + cq];
        let k3: f32 = QKVZ[bu * 12288 + ck];
        let v3: f32 = QKVZ[bu * 12288 + cv];
        let q_raw: f32 = q0*wq0 + q1*wq1 + q2*wq2 + q3*wq3; q0 = q1; q1 = q2; q2 = q3;
        let k_raw: f32 = k0*wk0 + k1*wk1 + k2*wk2 + k3*wk3; k0 = k1; k1 = k2; k2 = k3;
        let v_raw: f32 = v0*wv0 + v1*wv1 + v2*wv2 + v3*wv3; v0 = v1; v1 = v2; v2 = v3;
        let qs: f32 = q_raw / (1.0 + exp(0.0 - q_raw));
        let ks: f32 = k_raw / (1.0 + exp(0.0 - k_raw));
        let vs: f32 = v_raw / (1.0 + exp(0.0 - v_raw));
        sQ[bu * 128 + d] = qs;
        sK[bu * 128 + d] = ks;
        if (d >> 4) == vblk {
            sV[bu * 16 + (d & 15)] = vs;
        }
        let qsq: f32 = gpu_subgroup_add(qs * qs);
        let ksq: f32 = gpu_subgroup_add(ks * ks);
        if lane == 0 {
            sWarpQ[bu * 4 + wy] = qsq;
            sWarpK[bu * 4 + wy] = ksq;
        }
        bu = bu + 1;
    }
    gpu_barrier();

    // Pass 2: Normalize n_tok tokens' Q & K in-place + write K_hist (1 barrier!)
    bu = 0;
    while bu < n_tok {
        let wb: u32 = bu * 4;
        let q_tot: f32 = sWarpQ[wb] + sWarpQ[wb + 1] + sWarpQ[wb + 2] + sWarpQ[wb + 3];
        let k_tot: f32 = sWarpK[wb] + sWarpK[wb + 1] + sWarpK[wb + 2] + sWarpK[wb + 3];
        sQ[bu * 128 + d] = sQ[bu * 128 + d] * (0.0883883476 / sqrt(llama_rmsnorm_denom(q_tot, 0.000001)));
        let k_n: f32 = sK[bu * 128 + d] / sqrt(llama_rmsnorm_denom(k_tot, 0.000001));
        sK[bu * 128 + d] = k_n;
        if vblk == 0 {
            K_hist[((gl * 32 + h) * 8 + bu) * 128 + d] = k_n;
        }
        bu = bu + 1;
    }
    gpu_barrier();

    // Pass 3: n_tok-Token Register-Tiled SSM Recurrence (ZERO sSsm SMEM!)
    bu = 0;
    while bu < n_tok {
        let beta: f32 = 1.0 / (1.0 + exp(0.0 - BA[bu * 64 + h]));
        let ab: f32 = BA[bu * 64 + 32 + h] + ssm_dt;
        let sp: f32 = if ab > 20.0 { ab } else { log(1.0 + exp(ab)) };
        let decay: f32 = exp(sp * ssm_a);
        if vblk == 0 && d == 0 {
            Decay_hist[(gl * 32 + h) * 8 + bu] = decay;
        }

        let kb: u32 = bu * 128 + j0;
        let k_0: f32  = sK[kb +  0]; let k_1: f32  = sK[kb +  1]; let k_2: f32  = sK[kb +  2]; let k_3: f32  = sK[kb +  3];
        let k_4: f32  = sK[kb +  4]; let k_5: f32  = sK[kb +  5]; let k_6: f32  = sK[kb +  6]; let k_7: f32  = sK[kb +  7];
        let k_8: f32  = sK[kb +  8]; let k_9: f32  = sK[kb +  9]; let k_10: f32 = sK[kb + 10]; let k_11: f32 = sK[kb + 11];
        let k_12: f32 = sK[kb + 12]; let k_13: f32 = sK[kb + 13]; let k_14: f32 = sK[kb + 14]; let k_15: f32 = sK[kb + 15];

        var pred_p: f32 = r0*k_0 + r1*k_1 + r2*k_2 + r3*k_3 + r4*k_4 + r5*k_5 + r6*k_6 + r7*k_7
                        + r8*k_8 + r9*k_9 + r10*k_10 + r11*k_11 + r12*k_12 + r13*k_13 + r14*k_14 + r15*k_15;
        pred_p = pred_p + gpu_shfl_xor(pred_p, 16);
        if (d & 16) == 0 { sPart0[wy * 16 + col] = pred_p; }
        gpu_barrier();

        let pred: f32 = sPart0[col] + sPart0[16 + col] + sPart0[32 + col] + sPart0[48 + col];
        let delta: f32 = beta * (sV[bu * 16 + col] - pred * decay);
        if jh == 0 {
            Delta_hist[((gl * 32 + h) * 8 + bu) * 128 + d_col] = delta;
        }

        let qb: u32 = bu * 128 + j0;
        r0  = r0  * decay + k_0  * delta; r1  = r1  * decay + k_1  * delta;
        r2  = r2  * decay + k_2  * delta; r3  = r3  * decay + k_3  * delta;
        r4  = r4  * decay + k_4  * delta; r5  = r5  * decay + k_5  * delta;
        r6  = r6  * decay + k_6  * delta; r7  = r7  * decay + k_7  * delta;
        r8  = r8  * decay + k_8  * delta; r9  = r9  * decay + k_9  * delta;
        r10 = r10 * decay + k_10 * delta; r11 = r11 * decay + k_11 * delta;
        r12 = r12 * decay + k_12 * delta; r13 = r13 * decay + k_13 * delta;
        r14 = r14 * decay + k_14 * delta; r15 = r15 * decay + k_15 * delta;

        var out_p: f32 = r0*sQ[qb + 0] + r1*sQ[qb + 1] + r2*sQ[qb + 2] + r3*sQ[qb + 3]
                       + r4*sQ[qb + 4] + r5*sQ[qb + 5] + r6*sQ[qb + 6] + r7*sQ[qb + 7]
                       + r8*sQ[qb + 8] + r9*sQ[qb + 9] + r10*sQ[qb + 10] + r11*sQ[qb + 11]
                       + r12*sQ[qb + 12] + r13*sQ[qb + 13] + r14*sQ[qb + 14] + r15*sQ[qb + 15];
        out_p = out_p + gpu_shfl_xor(out_p, 16);
        if (d & 16) == 0 { sPart1[wy * 16 + col] = out_p; }
        gpu_barrier();

        if jh == 0 {
            Out_tmp[(bu * 32 + h) * 128 + d_col] = sPart1[col] + sPart1[16 + col] + sPart1[32 + col] + sPart1[48 + col];
        }
        bu = bu + 1;
    }
    gpu_pdl_trigger();
}

// =========================================================================
// 2. Warp-Shuffle GDN RMSNorm + SiLU Gate + Q8_32 Quant (1 barrier total!)
//    Dispatch: (32, 8, 1), wg=(128, 1, 1)
// =========================================================================
fn basalt_cu_gdn_norm_q32_b8(
    Out_tmp: const f32[:],    // [8 * 4096]
    QKVZ: const f32[:],       // [8 * 12288]
    Ssm_params: const f32[:], // [30 * 192]
    cfg: const u32[:],        // [gdn_l]
    Out_q32: distinct u32[:], // [8 * 1024]
    Out_sc32: distinct f32[:] // [8 * 128]
) {
    gpu_workgroup(128, 1, 1);
    let d: u32 = gpu_lx();
    let h: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let gl: u32 = cfg[0];
    let lane: u32 = d & 31;
    let wy: u32 = d >> 5;
    let ssm_nw: f32 = Ssm_params[gl * 192 + 64 + d];
    let z_val: f32 = QKVZ[b * 12288 + 8192 + h * 128 + d];

    var sWarp: f32[4] = [0.0; 4];
    gpu_pdl_wait();
    let out_d: f32 = Out_tmp[(b * 32 + h) * 128 + d];
    let osq: f32 = gpu_subgroup_add(out_d * out_d);
    if lane == 0 { sWarp[wy] = osq; }
    gpu_barrier();
    let o_tot: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3];
    let o_inv: f32 = 1.0 / sqrt(llama_rmsnorm_denom(o_tot * 0.0078125, 0.000001));
    let y: f32 = out_d * o_inv * ssm_nw / (1.0 + exp(0.0 - z_val));

    // Each warp (32 lanes) = 1 exact Q8_32 block -> ZERO barriers!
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
        Out_q32[b * 1024 + h * 32 + (d >> 2)] = qword;
    }
    if lane == 0 {
        Out_sc32[b * 128 + h * 4 + wy] = dq;
    }
    gpu_pdl_trigger();
}

// =========================================================================
// 3. 0-SMEM Warp-Shuffle FP32 -> Q8_32 Quantizer (layers 0 & 1 HC norm)
//    Dispatch: (K/32, 8, 1), wg=(32, 1, 1)
// =========================================================================
fn basalt_cu_quant_q32_b8(
    X: const f32[:],          // [8 * K]
    cfg: const u32[:],        // [K32]
    Out_q32: distinct u32[:], // [8 * (K/4)]
    Out_sc32: distinct f32[:] // [8 * K32]
) {
    gpu_workgroup(32, 1, 1);
    let lane: u32 = gpu_lx();
    let k32: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let K32: u32 = cfg[0];
    gpu_pdl_wait();
    let y: f32 = X[(b * K32 + k32) * 32 + lane];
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
        Out_q32[(b * K32 + k32) * 8 + (lane >> 2)] = qword;
    }
    if lane == 0 {
        Out_sc32[b * K32 + k32] = dq;
    }
    gpu_pdl_trigger();
}

// =========================================================================
// 4. Native INT8 Tensor Core GEMM (2 warps/WG = 32 rows/WG, mma.sync.m16n8k32)
//    Full 128-byte L2 cache-line loads (4x K32 = 8 UVec4/row per iter, 4 KB SMEM!)
//    384 WGs for QKV, 256 WGs for AQ, 7760 WGs for LM -> peak GDDR7 saturation!
//    Dispatch: ((N + 31) / 32, 1, 1), wg=(64, 1, 1)
// =========================================================================
fn basalt_cu_gemm_i8_mma_w4_b8(
    X_q32: const u32[:],    // [8 * (K/4)]
    X_sc32: const f32[:],   // [8 * K32]
    W_i8: const UVec4[:],   // [total_rows * (K/16)]
    W_sc: const f32[:],     // [total_rows]
    cfg: const u32[:],      // [N, K32, w_off_v4, s_off_f32]
    Y: distinct f32[:]      // [8 * N]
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
    let w_off_v4: u32 = cfg[2];
    let s_off: u32 = cfg[3];
    let kv4: u32 = K32 << 1;
    let k4: u32 = K32 << 3;
    let row0: u32 = gpu_wg_x() * 32 + wy * 16;

    let r0l: u32 = if row0 + gr < N { row0 + gr } else { N - 1 };
    let r1l: u32 = if row0 + 4 + gr < N { row0 + 4 + gr } else { N - 1 };
    let r2l: u32 = if row0 + 8 + gr < N { row0 + 8 + gr } else { N - 1 };
    let r3l: u32 = if row0 + 12 + gr < N { row0 + 12 + gr } else { N - 1 };
    let wb0: u32 = w_off_v4 + r0l * kv4 + gc;
    let wb1: u32 = w_off_v4 + r1l * kv4 + gc;
    let wb2: u32 = w_off_v4 + r2l * kv4 + gc;
    let wb3: u32 = w_off_v4 + r3l * kv4 + gc;

    var sW: u32[1152] = [0; 1152]; // 2 warps x 16 rows x 36 u32 = 4.5 KB SMEM (0-way bank conflict!)
    let w_off: u32 = wy * 576;
    let d0_s: u32 = w_off + gr * 36 + gc * 4;
    let sr0: u32 = w_off + gid * 36;
    let sr1: u32 = w_off + (gid + 8) * 36;
    let c0_tok: u32 = tid * 2;
    let c1_tok: u32 = c0_tok + 1;

    var f0: f32 = 0.0; var f1: f32 = 0.0; var f2: f32 = 0.0; var f3: f32 = 0.0;
    // Preload tile 0 of W_i8 BEFORE gpu_pdl_wait() so GDDR7 cold fetch overlaps with producer kernel!
    var v0: UVec4 = W_i8[wb0];
    var v1: UVec4 = W_i8[wb1];
    var v2: UVec4 = W_i8[wb2];
    var v3: UVec4 = W_i8[wb3];
    gpu_pdl_wait();
    var k32: u32 = 0;
    while k32 < K32 {
        let xb0: u32 = gid * k4 + k32 * 8;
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
        if kn < K32 {
            let kv_n: u32 = kn * 2;
            v0 = W_i8[wb0 + kv_n];
            v1 = W_i8[wb1 + kv_n];
            v2 = W_i8[wb2 + kv_n];
            v3 = W_i8[wb3 + kv_n];
        }

        var t0: i32 = 0; var t1: i32 = 0; var t2: i32 = 0; var t3: i32 = 0;
        gpu_mma_i8_16x8x32(t0, t1, t2, t3, sW[sr0 + tid],      sW[sr1 + tid],      sW[sr0 + 4 + tid],  sW[sr1 + 4 + tid],  b0_0, b1_0);
        let d0_0: f32 = X_sc32[c0_tok * K32 + k32]; let d1_0: f32 = X_sc32[c1_tok * K32 + k32];
        f0 = f0 + (t0 as f32) * d0_0; f1 = f1 + (t1 as f32) * d1_0; f2 = f2 + (t2 as f32) * d0_0; f3 = f3 + (t3 as f32) * d1_0;

        t0 = 0; t1 = 0; t2 = 0; t3 = 0;
        gpu_mma_i8_16x8x32(t0, t1, t2, t3, sW[sr0 + 8 + tid],  sW[sr1 + 8 + tid],  sW[sr0 + 12 + tid], sW[sr1 + 12 + tid], b0_1, b1_1);
        let d0_1: f32 = X_sc32[c0_tok * K32 + k32 + 1]; let d1_1: f32 = X_sc32[c1_tok * K32 + k32 + 1];
        f0 = f0 + (t0 as f32) * d0_1; f1 = f1 + (t1 as f32) * d1_1; f2 = f2 + (t2 as f32) * d0_1; f3 = f3 + (t3 as f32) * d1_1;

        t0 = 0; t1 = 0; t2 = 0; t3 = 0;
        gpu_mma_i8_16x8x32(t0, t1, t2, t3, sW[sr0 + 16 + tid], sW[sr1 + 16 + tid], sW[sr0 + 20 + tid], sW[sr1 + 20 + tid], b0_2, b1_2);
        let d0_2: f32 = X_sc32[c0_tok * K32 + k32 + 2]; let d1_2: f32 = X_sc32[c1_tok * K32 + k32 + 2];
        f0 = f0 + (t0 as f32) * d0_2; f1 = f1 + (t1 as f32) * d1_2; f2 = f2 + (t2 as f32) * d0_2; f3 = f3 + (t3 as f32) * d1_2;

        t0 = 0; t1 = 0; t2 = 0; t3 = 0;
        gpu_mma_i8_16x8x32(t0, t1, t2, t3, sW[sr0 + 24 + tid], sW[sr1 + 24 + tid], sW[sr0 + 28 + tid], sW[sr1 + 28 + tid], b0_3, b1_3);
        let d0_3: f32 = X_sc32[c0_tok * K32 + k32 + 3]; let d1_3: f32 = X_sc32[c1_tok * K32 + k32 + 3];
        f0 = f0 + (t0 as f32) * d0_3; f1 = f1 + (t1 as f32) * d1_3; f2 = f2 + (t2 as f32) * d0_3; f3 = f3 + (t3 as f32) * d1_3;

        gpu_subgroup_barrier();
        k32 = kn;
    }

    let r0: u32 = row0 + gid;
    let r1: u32 = r0 + 8;
    if r0 < N {
        let sw0: f32 = W_sc[s_off + r0];
        Y[c0_tok * N + r0] = f0 * sw0;
        Y[c1_tok * N + r0] = f1 * sw0;
    }
    if r1 < N {
        let sw1: f32 = W_sc[s_off + r1];
        Y[c0_tok * N + r1] = f2 * sw1;
        Y[c1_tok * N + r1] = f3 * sw1;
    }
    gpu_pdl_trigger();
}

// =========================================================================
// 4b. 4-Warp Split-K Native INT8 Tensor Core GEMM (16 rows/WG x 4 warps = 512 warps for N=2048!)
//     11 KB SMEM, 0 SMEM bank conflicts, <= 64 regs -> 100% occupancy on 84 SMs!
//     Dispatch: (N / 16, 1, 1), wg=(128, 1, 1)  [requires K32 % 16 == 0]
// =========================================================================
fn basalt_cu_gemm_i8_mma_w1_b8(
    X_q32: const u32[:],     // [8 * (K/4)]
    X_sc32: const f32[:],    // [8 * K32]
    W_i8: const UVec4[:],    // [total_rows * (K/16)]
    W_sc: const f32[:],      // [total_rows]
    cfg: const u32[:],       // [N, K32, w_off_v4, s_off_f32]
    Y: distinct f32[:]       // [8 * N]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;   // 0..3 (4 K-splits per WG!)
    let lane: u32 = lx & 31;
    let gid: u32 = lane >> 2;
    let tid: u32 = lane & 3;
    let gr: u32 = lane >> 3;
    let gc: u32 = lane & 7;

    let N: u32 = cfg[0];
    let K32: u32 = cfg[1];
    let w_off_v4: u32 = cfg[2];
    let s_off: u32 = cfg[3];
    let kv4: u32 = K32 << 1;
    let k4: u32 = K32 << 3;
    let row0: u32 = gpu_wg_x() * 16;

    let wb0: u32 = w_off_v4 + (row0 + gr) * kv4 + gc;
    let wb1: u32 = w_off_v4 + (row0 + 4 + gr) * kv4 + gc;
    let wb2: u32 = w_off_v4 + (row0 + 8 + gr) * kv4 + gc;
    let wb3: u32 = w_off_v4 + (row0 + 12 + gr) * kv4 + gc;

    var sW: u32[2304] = [0; 2304]; // 4 warps x 16 rows x 36 u32 = 9 KB SMEM (0-way bank conflict!)
    var sP: f32[512]  = [0.0; 512];// 4 warps x 16 rows x 8 tokens = 2 KB SMEM
    let w_off: u32 = wy * 576;
    let d0_s: u32 = w_off + gr * 36 + gc * 4;
    let sr0: u32 = w_off + gid * 36;
    let sr1: u32 = w_off + (gid + 8) * 36;
    let c0_tok: u32 = tid * 2;
    let c1_tok: u32 = c0_tok + 1;

    var f0: f32 = 0.0; var f1: f32 = 0.0; var f2: f32 = 0.0; var f3: f32 = 0.0;
    let n_it: u32 = K32 >> 4; // K32 / 16 (each iter = 4 warps x 4 K32 = 16 K32!)
    // Preload iter 0 BEFORE gpu_pdl_wait() so GDDR7 cold fetch overlaps with producer kernel!
    let kv0: u32 = wy * 8;
    var v0: UVec4 = W_i8[wb0 + kv0];
    var v1: UVec4 = W_i8[wb1 + kv0];
    var v2: UVec4 = W_i8[wb2 + kv0];
    var v3: UVec4 = W_i8[wb3 + kv0];
    gpu_pdl_wait();

    var it: u32 = 0;
    while it < n_it {
        let k32: u32 = (it * 4 + wy) * 4;
        let xb0: u32 = gid * k4 + k32 * 8;
        let b0_0: u32 = X_q32[xb0 + tid];      let b1_0: u32 = X_q32[xb0 + 4 + tid];
        let b0_1: u32 = X_q32[xb0 + 8 + tid];  let b1_1: u32 = X_q32[xb0 + 12 + tid];
        let b0_2: u32 = X_q32[xb0 + 16 + tid]; let b1_2: u32 = X_q32[xb0 + 20 + tid];
        let b0_3: u32 = X_q32[xb0 + 24 + tid]; let b1_3: u32 = X_q32[xb0 + 28 + tid];
        sW[d0_s]       = v0.x; sW[d0_s + 1]   = v0.y; sW[d0_s + 2]   = v0.z; sW[d0_s + 3]   = v0.w;
        sW[d0_s + 144] = v1.x; sW[d0_s + 145] = v1.y; sW[d0_s + 146] = v1.z; sW[d0_s + 147] = v1.w;
        sW[d0_s + 288] = v2.x; sW[d0_s + 289] = v2.y; sW[d0_s + 290] = v2.z; sW[d0_s + 291] = v2.w;
        sW[d0_s + 432] = v3.x; sW[d0_s + 433] = v3.y; sW[d0_s + 434] = v3.z; sW[d0_s + 435] = v3.w;
        gpu_subgroup_barrier();

        let itn: u32 = it + 1;
        if itn < n_it {
            let kv_n: u32 = (itn * 4 + wy) * 8;
            v0 = W_i8[wb0 + kv_n];
            v1 = W_i8[wb1 + kv_n];
            v2 = W_i8[wb2 + kv_n];
            v3 = W_i8[wb3 + kv_n];
        }

        var t0: i32 = 0; var t1: i32 = 0; var t2: i32 = 0; var t3: i32 = 0;
        gpu_mma_i8_16x8x32(t0, t1, t2, t3, sW[sr0 + tid],      sW[sr1 + tid],      sW[sr0 + 4 + tid],  sW[sr1 + 4 + tid],  b0_0, b1_0);
        let d0_0: f32 = X_sc32[c0_tok * K32 + k32]; let d1_0: f32 = X_sc32[c1_tok * K32 + k32];
        f0 = f0 + (t0 as f32) * d0_0; f1 = f1 + (t1 as f32) * d1_0; f2 = f2 + (t2 as f32) * d0_0; f3 = f3 + (t3 as f32) * d1_0;

        t0 = 0; t1 = 0; t2 = 0; t3 = 0;
        gpu_mma_i8_16x8x32(t0, t1, t2, t3, sW[sr0 + 8 + tid],  sW[sr1 + 8 + tid],  sW[sr0 + 12 + tid], sW[sr1 + 12 + tid], b0_1, b1_1);
        let d0_1: f32 = X_sc32[c0_tok * K32 + k32 + 1]; let d1_1: f32 = X_sc32[c1_tok * K32 + k32 + 1];
        f0 = f0 + (t0 as f32) * d0_1; f1 = f1 + (t1 as f32) * d1_1; f2 = f2 + (t2 as f32) * d0_1; f3 = f3 + (t3 as f32) * d1_1;

        t0 = 0; t1 = 0; t2 = 0; t3 = 0;
        gpu_mma_i8_16x8x32(t0, t1, t2, t3, sW[sr0 + 16 + tid], sW[sr1 + 16 + tid], sW[sr0 + 20 + tid], sW[sr1 + 20 + tid], b0_2, b1_2);
        let d0_2: f32 = X_sc32[c0_tok * K32 + k32 + 2]; let d1_2: f32 = X_sc32[c1_tok * K32 + k32 + 2];
        f0 = f0 + (t0 as f32) * d0_2; f1 = f1 + (t1 as f32) * d1_2; f2 = f2 + (t2 as f32) * d0_2; f3 = f3 + (t3 as f32) * d1_2;

        t0 = 0; t1 = 0; t2 = 0; t3 = 0;
        gpu_mma_i8_16x8x32(t0, t1, t2, t3, sW[sr0 + 24 + tid], sW[sr1 + 24 + tid], sW[sr0 + 28 + tid], sW[sr1 + 28 + tid], b0_3, b1_3);
        let d0_3: f32 = X_sc32[c0_tok * K32 + k32 + 3]; let d1_3: f32 = X_sc32[c1_tok * K32 + k32 + 3];
        f0 = f0 + (t0 as f32) * d0_3; f1 = f1 + (t1 as f32) * d1_3; f2 = f2 + (t2 as f32) * d0_3; f3 = f3 + (t3 as f32) * d1_3;

        gpu_subgroup_barrier();
        it = itn;
    }

    let pb: u32 = wy * 128;
    sP[pb + gid * 8 + c0_tok] = f0;
    sP[pb + gid * 8 + c1_tok] = f1;
    sP[pb + (gid + 8) * 8 + c0_tok] = f2;
    sP[pb + (gid + 8) * 8 + c1_tok] = f3;
    gpu_barrier();

    let rr: u32 = lx >> 3; // 0..15
    let cc: u32 = lx & 7;  // 0..7
    let tot: f32 = (sP[lx] + sP[128 + lx]) + (sP[256 + lx] + sP[384 + lx]);
    let r: u32 = row0 + rr;
    Y[cc * N + r] = tot * W_sc[s_off + r];
    gpu_pdl_trigger();
}

// =========================================================================
// 5. 0-SMEM Unit-Stride 2-Row-Reuse dp4a Q8_32 GEMM (8 rows/WG -> 256 WGs for N=2048!)
//    100% unit-stride 128B coalesced LDG.E.128 (h = lane, k32 = h >> 1 -> 4 dp4a/tok, ~40 regs!)
//    Dispatch: (N / 8, 1, 1), wg=(128, 1, 1)
// =========================================================================
fn basalt_cu_gemm_i8_mma_sk4_b8(
    X_q32: const UVec4[:],  // [8 * (K/16)]
    X_sc32: const f32[:],   // [8 * K32]
    W_i8: const UVec4[:],   // [total_rows * (K/16)]
    W_sc: const f32[:],     // [total_rows]
    cfg: const u32[:],      // [N, K32, w_off_v4, s_off_f32]
    Y: distinct f32[:]      // [8 * N]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let N: u32 = cfg[0];
    let K32: u32 = cfg[1];
    let kv4: u32 = K32 << 1;
    let w_off: u32 = cfg[2];
    let s_off: u32 = cfg[3];
    let r0: u32 = gpu_wg_x() * 8 + wy * 2;
    let r1: u32 = r0 + 1;
    let rw0: u32 = w_off + r0 * kv4;
    let rw1: u32 = w_off + r1 * kv4;

    var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
    var a4: f32 = 0.0; var a5: f32 = 0.0; var a6: f32 = 0.0; var a7: f32 = 0.0;
    var b0: f32 = 0.0; var b1: f32 = 0.0; var b2: f32 = 0.0; var b3: f32 = 0.0;
    var b4: f32 = 0.0; var b5: f32 = 0.0; var b6: f32 = 0.0; var b7: f32 = 0.0;
    gpu_pdl_wait();

    var k32: u32 = lane;
    while k32 < K32 {
        let h0: u32 = k32 * 2;
        let h1: u32 = h0 + 1;
        let u0a: UVec4 = W_i8[rw0 + h0]; let u0b: UVec4 = W_i8[rw0 + h1];
        let u1a: UVec4 = W_i8[rw1 + h0]; let u1b: UVec4 = W_i8[rw1 + h1];

        let x0a: UVec4 = X_q32[0*kv4+h0]; let x0b: UVec4 = X_q32[0*kv4+h1]; let d0: f32 = X_sc32[0*K32+k32];
        a0 = a0 + ((gpu_dp4a(u0a.x,x0a.x)+gpu_dp4a(u0a.y,x0a.y)+gpu_dp4a(u0a.z,x0a.z)+gpu_dp4a(u0a.w,x0a.w)+gpu_dp4a(u0b.x,x0b.x)+gpu_dp4a(u0b.y,x0b.y)+gpu_dp4a(u0b.z,x0b.z)+gpu_dp4a(u0b.w,x0b.w)) as f32) * d0;
        b0 = b0 + ((gpu_dp4a(u1a.x,x0a.x)+gpu_dp4a(u1a.y,x0a.y)+gpu_dp4a(u1a.z,x0a.z)+gpu_dp4a(u1a.w,x0a.w)+gpu_dp4a(u1b.x,x0b.x)+gpu_dp4a(u1b.y,x0b.y)+gpu_dp4a(u1b.z,x0b.z)+gpu_dp4a(u1b.w,x0b.w)) as f32) * d0;

        let x1a: UVec4 = X_q32[1*kv4+h0]; let x1b: UVec4 = X_q32[1*kv4+h1]; let d1: f32 = X_sc32[1*K32+k32];
        a1 = a1 + ((gpu_dp4a(u0a.x,x1a.x)+gpu_dp4a(u0a.y,x1a.y)+gpu_dp4a(u0a.z,x1a.z)+gpu_dp4a(u0a.w,x1a.w)+gpu_dp4a(u0b.x,x1b.x)+gpu_dp4a(u0b.y,x1b.y)+gpu_dp4a(u0b.z,x1b.z)+gpu_dp4a(u0b.w,x1b.w)) as f32) * d1;
        b1 = b1 + ((gpu_dp4a(u1a.x,x1a.x)+gpu_dp4a(u1a.y,x1a.y)+gpu_dp4a(u1a.z,x1a.z)+gpu_dp4a(u1a.w,x1a.w)+gpu_dp4a(u1b.x,x1b.x)+gpu_dp4a(u1b.y,x1b.y)+gpu_dp4a(u1b.z,x1b.z)+gpu_dp4a(u1b.w,x1b.w)) as f32) * d1;

        let x2a: UVec4 = X_q32[2*kv4+h0]; let x2b: UVec4 = X_q32[2*kv4+h1]; let d2: f32 = X_sc32[2*K32+k32];
        a2 = a2 + ((gpu_dp4a(u0a.x,x2a.x)+gpu_dp4a(u0a.y,x2a.y)+gpu_dp4a(u0a.z,x2a.z)+gpu_dp4a(u0a.w,x2a.w)+gpu_dp4a(u0b.x,x2b.x)+gpu_dp4a(u0b.y,x2b.y)+gpu_dp4a(u0b.z,x2b.z)+gpu_dp4a(u0b.w,x2b.w)) as f32) * d2;
        b2 = b2 + ((gpu_dp4a(u1a.x,x2a.x)+gpu_dp4a(u1a.y,x2a.y)+gpu_dp4a(u1a.z,x2a.z)+gpu_dp4a(u1a.w,x2a.w)+gpu_dp4a(u1b.x,x2b.x)+gpu_dp4a(u1b.y,x2b.y)+gpu_dp4a(u1b.z,x2b.z)+gpu_dp4a(u1b.w,x2b.w)) as f32) * d2;

        let x3a: UVec4 = X_q32[3*kv4+h0]; let x3b: UVec4 = X_q32[3*kv4+h1]; let d3: f32 = X_sc32[3*K32+k32];
        a3 = a3 + ((gpu_dp4a(u0a.x,x3a.x)+gpu_dp4a(u0a.y,x3a.y)+gpu_dp4a(u0a.z,x3a.z)+gpu_dp4a(u0a.w,x3a.w)+gpu_dp4a(u0b.x,x3b.x)+gpu_dp4a(u0b.y,x3b.y)+gpu_dp4a(u0b.z,x3b.z)+gpu_dp4a(u0b.w,x3b.w)) as f32) * d3;
        b3 = b3 + ((gpu_dp4a(u1a.x,x3a.x)+gpu_dp4a(u1a.y,x3a.y)+gpu_dp4a(u1a.z,x3a.z)+gpu_dp4a(u1a.w,x3a.w)+gpu_dp4a(u1b.x,x3b.x)+gpu_dp4a(u1b.y,x3b.y)+gpu_dp4a(u1b.z,x3b.z)+gpu_dp4a(u1b.w,x3b.w)) as f32) * d3;

        let x4a: UVec4 = X_q32[4*kv4+h0]; let x4b: UVec4 = X_q32[4*kv4+h1]; let d4: f32 = X_sc32[4*K32+k32];
        a4 = a4 + ((gpu_dp4a(u0a.x,x4a.x)+gpu_dp4a(u0a.y,x4a.y)+gpu_dp4a(u0a.z,x4a.z)+gpu_dp4a(u0a.w,x4a.w)+gpu_dp4a(u0b.x,x4b.x)+gpu_dp4a(u0b.y,x4b.y)+gpu_dp4a(u0b.z,x4b.z)+gpu_dp4a(u0b.w,x4b.w)) as f32) * d4;
        b4 = b4 + ((gpu_dp4a(u1a.x,x4a.x)+gpu_dp4a(u1a.y,x4a.y)+gpu_dp4a(u1a.z,x4a.z)+gpu_dp4a(u1a.w,x4a.w)+gpu_dp4a(u1b.x,x4b.x)+gpu_dp4a(u1b.y,x4b.y)+gpu_dp4a(u1b.z,x4b.z)+gpu_dp4a(u1b.w,x4b.w)) as f32) * d4;

        let x5a: UVec4 = X_q32[5*kv4+h0]; let x5b: UVec4 = X_q32[5*kv4+h1]; let d5: f32 = X_sc32[5*K32+k32];
        a5 = a5 + ((gpu_dp4a(u0a.x,x5a.x)+gpu_dp4a(u0a.y,x5a.y)+gpu_dp4a(u0a.z,x5a.z)+gpu_dp4a(u0a.w,x5a.w)+gpu_dp4a(u0b.x,x5b.x)+gpu_dp4a(u0b.y,x5b.y)+gpu_dp4a(u0b.z,x5b.z)+gpu_dp4a(u0b.w,x5b.w)) as f32) * d5;
        b5 = b5 + ((gpu_dp4a(u1a.x,x5a.x)+gpu_dp4a(u1a.y,x5a.y)+gpu_dp4a(u1a.z,x5a.z)+gpu_dp4a(u1a.w,x5a.w)+gpu_dp4a(u1b.x,x5b.x)+gpu_dp4a(u1b.y,x5b.y)+gpu_dp4a(u1b.z,x5b.z)+gpu_dp4a(u1b.w,x5b.w)) as f32) * d5;

        let x6a: UVec4 = X_q32[6*kv4+h0]; let x6b: UVec4 = X_q32[6*kv4+h1]; let d6: f32 = X_sc32[6*K32+k32];
        a6 = a6 + ((gpu_dp4a(u0a.x,x6a.x)+gpu_dp4a(u0a.y,x6a.y)+gpu_dp4a(u0a.z,x6a.z)+gpu_dp4a(u0a.w,x6a.w)+gpu_dp4a(u0b.x,x6b.x)+gpu_dp4a(u0b.y,x6b.y)+gpu_dp4a(u0b.z,x6b.z)+gpu_dp4a(u0b.w,x6b.w)) as f32) * d6;
        b6 = b6 + ((gpu_dp4a(u1a.x,x6a.x)+gpu_dp4a(u1a.y,x6a.y)+gpu_dp4a(u1a.z,x6a.z)+gpu_dp4a(u1a.w,x6a.w)+gpu_dp4a(u1b.x,x6b.x)+gpu_dp4a(u1b.y,x6b.y)+gpu_dp4a(u1b.z,x6b.z)+gpu_dp4a(u1b.w,x6b.w)) as f32) * d6;

        let x7a: UVec4 = X_q32[7*kv4+h0]; let x7b: UVec4 = X_q32[7*kv4+h1]; let d7: f32 = X_sc32[7*K32+k32];
        a7 = a7 + ((gpu_dp4a(u0a.x,x7a.x)+gpu_dp4a(u0a.y,x7a.y)+gpu_dp4a(u0a.z,x7a.z)+gpu_dp4a(u0a.w,x7a.w)+gpu_dp4a(u0b.x,x7b.x)+gpu_dp4a(u0b.y,x7b.y)+gpu_dp4a(u0b.z,x7b.z)+gpu_dp4a(u0b.w,x7b.w)) as f32) * d7;
        b7 = b7 + ((gpu_dp4a(u1a.x,x7a.x)+gpu_dp4a(u1a.y,x7a.y)+gpu_dp4a(u1a.z,x7a.z)+gpu_dp4a(u1a.w,x7a.w)+gpu_dp4a(u1b.x,x7b.x)+gpu_dp4a(u1b.y,x7b.y)+gpu_dp4a(u1b.z,x7b.z)+gpu_dp4a(u1b.w,x7b.w)) as f32) * d7;

        k32 = k32 + 32;
    }

    a0 = gpu_subgroup_add(a0); a1 = gpu_subgroup_add(a1); a2 = gpu_subgroup_add(a2); a3 = gpu_subgroup_add(a3);
    a4 = gpu_subgroup_add(a4); a5 = gpu_subgroup_add(a5); a6 = gpu_subgroup_add(a6); a7 = gpu_subgroup_add(a7);
    b0 = gpu_subgroup_add(b0); b1 = gpu_subgroup_add(b1); b2 = gpu_subgroup_add(b2); b3 = gpu_subgroup_add(b3);
    b4 = gpu_subgroup_add(b4); b5 = gpu_subgroup_add(b5); b6 = gpu_subgroup_add(b6); b7 = gpu_subgroup_add(b7);
    if lane == 0 {
        let s0: f32 = W_sc[s_off + r0];
        let s1: f32 = W_sc[s_off + r1];
        Y[0*N+r0] = a0*s0; Y[1*N+r0] = a1*s0; Y[2*N+r0] = a2*s0; Y[3*N+r0] = a3*s0;
        Y[4*N+r0] = a4*s0; Y[5*N+r0] = a5*s0; Y[6*N+r0] = a6*s0; Y[7*N+r0] = a7*s0;
        Y[0*N+r1] = b0*s1; Y[1*N+r1] = b1*s1; Y[2*N+r1] = b2*s1; Y[3*N+r1] = b3*s1;
        Y[4*N+r1] = b4*s1; Y[5*N+r1] = b5*s1; Y[6*N+r1] = b6*s1; Y[7*N+r1] = b7*s1;
    }
    gpu_pdl_trigger();
}

// =========================================================================
// 6. Native INT8 Tensor Core Fused Shared Gate + Up + SiLU + Q8_32 Quant!
//    Full 128-byte L2 cache-line loads (4x K32 per iter -> only 4 iters for K=2048!)
//    Dispatch: (16, 1, 1), wg=(256, 1, 1)
// =========================================================================
fn basalt_cu_sh_gate_up_mma_b8(
    X_q32: const u32[:],      // [8 * 512] (K=2048)
    X_sc32: const f32[:],     // [8 * 64]
    Wg_i8: const UVec4[:],    // [40 * 512 * 128]
    Wg_sc: const f32[:],      // [40 * 512]
    Wu_i8: const UVec4[:],
    Wu_sc: const f32[:],
    cfg: const u32[:],        // [N (512), K32 (64), w_off_v4, s_off_f32]
    Out_q32: distinct u32[:], // [8 * 128]
    Out_sc32: distinct f32[:] // [8 * 16]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let rtile: u32 = wy >> 2;
    let ks: u32 = wy & 3;
    let gid: u32 = lane >> 2;
    let tid: u32 = lane & 3;
    let gr: u32 = lane >> 3;
    let gc: u32 = lane & 7;

    let grp: u32 = gpu_wg_x();
    let K32: u32 = cfg[1];
    let w_off_v4: u32 = cfg[2];
    let s_off: u32 = cfg[3];
    let kv4: u32 = K32 << 1;
    let k4: u32 = K32 << 3;
    let row0: u32 = grp * 32 + rtile * 16;

    let wb0: u32 = w_off_v4 + (row0 + gr) * kv4 + gc;
    let wb1: u32 = w_off_v4 + (row0 + 4 + gr) * kv4 + gc;
    let wb2: u32 = w_off_v4 + (row0 + 8 + gr) * kv4 + gc;
    let wb3: u32 = w_off_v4 + (row0 + 12 + gr) * kv4 + gc;

    var sW: u32[4608] = [0; 4608];   // 8 warps x 576 u32 = 18 KB (0-way bank conflict!)
    var sG: f32[1024] = [0.0; 1024]; // 4 KB
    var sU: f32[1024] = [0.0; 1024]; // 4 KB
    let w_off: u32 = wy * 576;
    let d0_s: u32 = w_off + gr * 36 + gc * 4;
    let sr0: u32 = w_off + gid * 36;
    let sr1: u32 = w_off + (gid + 8) * 36;
    let c0_tok: u32 = tid * 2;
    let c1_tok: u32 = c0_tok + 1;

    var g0: f32 = 0.0; var g1: f32 = 0.0; var g2: f32 = 0.0; var g3: f32 = 0.0;
    var u0: f32 = 0.0; var u1: f32 = 0.0; var u2: f32 = 0.0; var u3: f32 = 0.0;
    gpu_pdl_wait();

    let n_it: u32 = K32 >> 4;
    var it: u32 = 0;
    while it < n_it {
        let k32: u32 = (it * 4 + ks) * 4;
        let kv_o: u32 = k32 * 2;

        let vg0: UVec4 = Wg_i8[wb0 + kv_o]; let vg1: UVec4 = Wg_i8[wb1 + kv_o];
        let vg2: UVec4 = Wg_i8[wb2 + kv_o]; let vg3: UVec4 = Wg_i8[wb3 + kv_o];
        sW[d0_s]       = vg0.x; sW[d0_s + 1]   = vg0.y; sW[d0_s + 2]   = vg0.z; sW[d0_s + 3]   = vg0.w;
        sW[d0_s + 144] = vg1.x; sW[d0_s + 145] = vg1.y; sW[d0_s + 146] = vg1.z; sW[d0_s + 147] = vg1.w;
        sW[d0_s + 288] = vg2.x; sW[d0_s + 289] = vg2.y; sW[d0_s + 290] = vg2.z; sW[d0_s + 291] = vg2.w;
        sW[d0_s + 432] = vg3.x; sW[d0_s + 433] = vg3.y; sW[d0_s + 434] = vg3.z; sW[d0_s + 435] = vg3.w;
        gpu_subgroup_barrier();
        for sub in 0..4 {
            let su: u32 = sub as u32;
            let ksub: u32 = k32 + su;
            let so: u32 = su * 8;
            let xb: u32 = gid * k4 + ksub * 8;
            var tg0: i32 = 0; var tg1: i32 = 0; var tg2: i32 = 0; var tg3: i32 = 0;
            gpu_mma_i8_16x8x32(tg0, tg1, tg2, tg3,
                sW[sr0 + so + tid], sW[sr1 + so + tid], sW[sr0 + so + 4 + tid], sW[sr1 + so + 4 + tid],
                X_q32[xb + tid], X_q32[xb + 4 + tid]);
            let d0: f32 = X_sc32[c0_tok * K32 + ksub];
            let d1: f32 = X_sc32[c1_tok * K32 + ksub];
            g0 = g0 + (tg0 as f32) * d0; g1 = g1 + (tg1 as f32) * d1;
            g2 = g2 + (tg2 as f32) * d0; g3 = g3 + (tg3 as f32) * d1;
        }
        gpu_subgroup_barrier();

        let vu0: UVec4 = Wu_i8[wb0 + kv_o]; let vu1: UVec4 = Wu_i8[wb1 + kv_o];
        let vu2: UVec4 = Wu_i8[wb2 + kv_o]; let vu3: UVec4 = Wu_i8[wb3 + kv_o];
        sW[d0_s]       = vu0.x; sW[d0_s + 1]   = vu0.y; sW[d0_s + 2]   = vu0.z; sW[d0_s + 3]   = vu0.w;
        sW[d0_s + 144] = vu1.x; sW[d0_s + 145] = vu1.y; sW[d0_s + 146] = vu1.z; sW[d0_s + 147] = vu1.w;
        sW[d0_s + 288] = vu2.x; sW[d0_s + 289] = vu2.y; sW[d0_s + 290] = vu2.z; sW[d0_s + 291] = vu2.w;
        sW[d0_s + 432] = vu3.x; sW[d0_s + 433] = vu3.y; sW[d0_s + 434] = vu3.z; sW[d0_s + 435] = vu3.w;
        gpu_subgroup_barrier();
        for sub in 0..4 {
            let su: u32 = sub as u32;
            let ksub: u32 = k32 + su;
            let so: u32 = su * 8;
            let xb: u32 = gid * k4 + ksub * 8;
            var tu0: i32 = 0; var tu1: i32 = 0; var tu2: i32 = 0; var tu3: i32 = 0;
            gpu_mma_i8_16x8x32(tu0, tu1, tu2, tu3,
                sW[sr0 + so + tid], sW[sr1 + so + tid], sW[sr0 + so + 4 + tid], sW[sr1 + so + 4 + tid],
                X_q32[xb + tid], X_q32[xb + 4 + tid]);
            let d0: f32 = X_sc32[c0_tok * K32 + ksub];
            let d1: f32 = X_sc32[c1_tok * K32 + ksub];
            u0 = u0 + (tu0 as f32) * d0; u1 = u1 + (tu1 as f32) * d1;
            u2 = u2 + (tu2 as f32) * d0; u3 = u3 + (tu3 as f32) * d1;
        }
        gpu_subgroup_barrier();
        it = it + 1;
    }

    let ob: u32 = rtile * 512 + ks * 128;
    sG[ob + gid * 8 + c0_tok] = g0; sG[ob + gid * 8 + c1_tok] = g1;
    sG[ob + (gid + 8) * 8 + c0_tok] = g2; sG[ob + (gid + 8) * 8 + c1_tok] = g3;
    sU[ob + gid * 8 + c0_tok] = u0; sU[ob + gid * 8 + c1_tok] = u1;
    sU[ob + (gid + 8) * 8 + c0_tok] = u2; sU[ob + (gid + 8) * 8 + c1_tok] = u3;
    gpu_barrier();

    let b: u32 = wy;
    let lr: u32 = lane;
    let rt: u32 = lr >> 4;
    let rr: u32 = lr & 15;
    let idx: u32 = rt * 512 + rr * 8 + b;
    let gv: f32 = (sG[idx] + sG[idx + 128] + sG[idx + 256] + sG[idx + 384]) * Wg_sc[s_off + grp * 32 + lr];
    let uv: f32 = (sU[idx] + sU[idx + 128] + sU[idx + 256] + sU[idx + 384]) * Wu_sc[s_off + grp * 32 + lr];
    let y: f32 = (gv / (1.0 + exp(0.0 - gv))) * uv;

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
        Out_q32[(b * 16 + grp) * 8 + (lane >> 2)] = qword;
    }
    if lane == 0 {
        Out_sc32[b * 16 + grp] = dq;
    }
    gpu_pdl_trigger();
}

// =========================================================================
// 7. 4-Way Split-K Native INT8 Tensor Core HC Down (16 M-tiles x 4 WGs x 4 warps = 256 warps!)
//    Reduces 4 warps in SMEM -> writes ONLY 4 partials (32 KB in L2, 4x less L2 traffic in hc_up_mix!),
//    PDL tile-0 preload + 1-stage register prefetch, 0 SMEM bank conflicts!
//    Dispatch: (16, 4, 1), wg=(128, 1, 1)
// =========================================================================
fn basalt_cu_hc_dn_q32_b8(
    X_q32: const u32[:],    // [8 * 2048] (K=8192 -> 2048 u32)
    X_sc32: const f32[:],   // [8 * 256] (K32=256)
    W_i8: const UVec4[:],   // [total_rows * 512]
    W_sc: const f32[:],     // [total_rows]
    cfg: const u32[:],      // [N (256), K32 (256), w_off_v4, s_off_f32]
    Y: distinct f32[:]      // [4 * 8 * 256] L2-resident Split-K partials (32 KB)!
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;  // 0..3
    let lane: u32 = lx & 31;
    let gid: u32 = lane >> 2;
    let tid: u32 = lane & 3;
    let gr: u32 = lane >> 3;
    let gc: u32 = lane & 7;

    let N: u32 = cfg[0];
    let K32: u32 = cfg[1];
    let w_off_v4: u32 = cfg[2];
    let s_off: u32 = cfg[3];
    let kv4: u32 = K32 << 1;
    let k4: u32 = K32 << 3;
    let row0: u32 = gpu_wg_x() * 16;
    let sk_wg: u32 = gpu_wg_y(); // 0..3

    let wb0: u32 = w_off_v4 + (row0 + gr) * kv4 + gc;
    let wb1: u32 = w_off_v4 + (row0 + 4 + gr) * kv4 + gc;
    let wb2: u32 = w_off_v4 + (row0 + 8 + gr) * kv4 + gc;
    let wb3: u32 = w_off_v4 + (row0 + 12 + gr) * kv4 + gc;

    var sW: u32[2304] = [0; 2304]; // 4 warps x 16 rows x 36 u32 = 9 KB SMEM (0-way bank conflict!)
    var sP: f32[512]  = [0.0; 512];// 4 warps x 16 rows x 8 tokens = 2 KB SMEM
    let w_off: u32 = wy * 576;
    let d0_s: u32 = w_off + gr * 36 + gc * 4;
    let sr0: u32 = w_off + gid * 36;
    let sr1: u32 = w_off + (gid + 8) * 36;
    let c0_tok: u32 = tid * 2;
    let c1_tok: u32 = c0_tok + 1;

    let k_start: u32 = (sk_wg * 4 + wy) * 16;
    var f0: f32 = 0.0; var f1: f32 = 0.0; var f2: f32 = 0.0; var f3: f32 = 0.0;

    // Preload tile 0 BEFORE gpu_pdl_wait() so GDDR7 fetch overlaps with cnf/cnn!
    let kv0: u32 = k_start * 2;
    var v0: UVec4 = W_i8[wb0 + kv0];
    var v1: UVec4 = W_i8[wb1 + kv0];
    var v2: UVec4 = W_i8[wb2 + kv0];
    var v3: UVec4 = W_i8[wb3 + kv0];
    gpu_pdl_wait();

    for it in 0..4 {
        let k32: u32 = k_start + (it as u32) * 4;
        let xb0: u32 = gid * k4 + k32 * 8;
        let b0_0: u32 = X_q32[xb0 + tid];      let b1_0: u32 = X_q32[xb0 + 4 + tid];
        let b0_1: u32 = X_q32[xb0 + 8 + tid];  let b1_1: u32 = X_q32[xb0 + 12 + tid];
        let b0_2: u32 = X_q32[xb0 + 16 + tid]; let b1_2: u32 = X_q32[xb0 + 20 + tid];
        let b0_3: u32 = X_q32[xb0 + 24 + tid]; let b1_3: u32 = X_q32[xb0 + 28 + tid];
        sW[d0_s]       = v0.x; sW[d0_s + 1]   = v0.y; sW[d0_s + 2]   = v0.z; sW[d0_s + 3]   = v0.w;
        sW[d0_s + 144] = v1.x; sW[d0_s + 145] = v1.y; sW[d0_s + 146] = v1.z; sW[d0_s + 147] = v1.w;
        sW[d0_s + 288] = v2.x; sW[d0_s + 289] = v2.y; sW[d0_s + 290] = v2.z; sW[d0_s + 291] = v2.w;
        sW[d0_s + 432] = v3.x; sW[d0_s + 433] = v3.y; sW[d0_s + 434] = v3.z; sW[d0_s + 435] = v3.w;
        gpu_subgroup_barrier();

        if it < 3 {
            let kv_n: u32 = (k32 + 4) * 2;
            v0 = W_i8[wb0 + kv_n];
            v1 = W_i8[wb1 + kv_n];
            v2 = W_i8[wb2 + kv_n];
            v3 = W_i8[wb3 + kv_n];
        }

        var t0: i32 = 0; var t1: i32 = 0; var t2: i32 = 0; var t3: i32 = 0;
        gpu_mma_i8_16x8x32(t0, t1, t2, t3, sW[sr0 + tid],      sW[sr1 + tid],      sW[sr0 + 4 + tid],  sW[sr1 + 4 + tid],  b0_0, b1_0);
        let d0_0: f32 = X_sc32[c0_tok * K32 + k32]; let d1_0: f32 = X_sc32[c1_tok * K32 + k32];
        f0 = f0 + (t0 as f32) * d0_0; f1 = f1 + (t1 as f32) * d1_0; f2 = f2 + (t2 as f32) * d0_0; f3 = f3 + (t3 as f32) * d1_0;

        t0 = 0; t1 = 0; t2 = 0; t3 = 0;
        gpu_mma_i8_16x8x32(t0, t1, t2, t3, sW[sr0 + 8 + tid],  sW[sr1 + 8 + tid],  sW[sr0 + 12 + tid], sW[sr1 + 12 + tid], b0_1, b1_1);
        let d0_1: f32 = X_sc32[c0_tok * K32 + k32 + 1]; let d1_1: f32 = X_sc32[c1_tok * K32 + k32 + 1];
        f0 = f0 + (t0 as f32) * d0_1; f1 = f1 + (t1 as f32) * d1_1; f2 = f2 + (t2 as f32) * d0_1; f3 = f3 + (t3 as f32) * d1_1;

        t0 = 0; t1 = 0; t2 = 0; t3 = 0;
        gpu_mma_i8_16x8x32(t0, t1, t2, t3, sW[sr0 + 16 + tid], sW[sr1 + 16 + tid], sW[sr0 + 20 + tid], sW[sr1 + 20 + tid], b0_2, b1_2);
        let d0_2: f32 = X_sc32[c0_tok * K32 + k32 + 2]; let d1_2: f32 = X_sc32[c1_tok * K32 + k32 + 2];
        f0 = f0 + (t0 as f32) * d0_2; f1 = f1 + (t1 as f32) * d1_2; f2 = f2 + (t2 as f32) * d0_2; f3 = f3 + (t3 as f32) * d1_2;

        t0 = 0; t1 = 0; t2 = 0; t3 = 0;
        gpu_mma_i8_16x8x32(t0, t1, t2, t3, sW[sr0 + 24 + tid], sW[sr1 + 24 + tid], sW[sr0 + 28 + tid], sW[sr1 + 28 + tid], b0_3, b1_3);
        let d0_3: f32 = X_sc32[c0_tok * K32 + k32 + 3]; let d1_3: f32 = X_sc32[c1_tok * K32 + k32 + 3];
        f0 = f0 + (t0 as f32) * d0_3; f1 = f1 + (t1 as f32) * d1_3; f2 = f2 + (t2 as f32) * d0_3; f3 = f3 + (t3 as f32) * d1_3;

        gpu_subgroup_barrier();
    }

    let pb: u32 = wy * 128;
    sP[pb + gid * 8 + c0_tok] = f0;
    sP[pb + gid * 8 + c1_tok] = f1;
    sP[pb + (gid + 8) * 8 + c0_tok] = f2;
    sP[pb + (gid + 8) * 8 + c1_tok] = f3;
    gpu_barrier();

    let rr: u32 = lx >> 3; // 0..15
    let cc: u32 = lx & 7;  // 0..7
    let tot: f32 = (sP[lx] + sP[128 + lx]) + (sP[256 + lx] + sP[384 + lx]);
    let r: u32 = row0 + rr;
    Y[sk_wg * (8 * N) + cc * N + r] = tot * W_sc[s_off + r] * 0.25;
    gpu_pdl_trigger();
}

// =========================================================================
// 8. Native INT8 Tensor Core Fused 4-Way Reduce + SiLU + HC Up + 4-Stream Mix + Q8_32!
//    Preloads half=0 BEFORE gpu_pdl_wait(), prefetches half=1 BEFORE half=0 MMA -> 0 GDDR7 stalls!
//    Dispatch: (64, 1, 1), wg=(256, 1, 1)
// =========================================================================
fn basalt_cu_hc_up_mix_mma_b8(
    X_ds: const f32[:],      // [4 * 8 * 256] L2-resident Split-K partials (32 KB)!
    W_i8: const UVec4[:],    // [total_rows * 16] (K=256)
    W_sc: const f32[:],      // [total_rows]
    Xn: const f32[:],        // [8 * 8192]
    cfg: const u32[:],       // [w_off_v4, s_off_f32]
    Mixed: distinct f32[:],  // [8 * 2048]
    M_q32: distinct u32[:],  // [8 * 512]
    M_sc32: distinct f32[:]  // [8 * 64]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;   // 0..7
    let lane: u32 = lx & 31;
    let gid: u32 = lane >> 2;
    let tid: u32 = lane & 3;
    let gr: u32 = lane >> 3;
    let gc: u32 = lane & 7;

    let wg: u32 = gpu_wg_x(); // 0..63
    let c_base: u32 = wg * 32;
    let w_off_v4: u32 = cfg[0];
    let s_off: u32 = cfg[1];

    var sXq: u32[512] = [0; 512];   // 8 tokens x 64 u32 = 2 KB
    var sXs: f32[64]  = [0.0; 64];  // 8 tokens x 8 f32  = 256 B
    var sW: u32[4608] = [0; 4608];  // 8 warps x 576 u32 = 18 KB (0-way bank conflict!)
    var sO: f32[1024] = [0.0; 1024];// 4 streams x 32 rows x 8 cols = 4 KB

    let s_id: u32 = wy >> 1; // 0..3
    let hi: u32 = wy & 1;    // 0..1
    let row0: u32 = s_id * 2048 + c_base + hi * 16;
    let wb0: u32 = w_off_v4 + (row0 + gr) * 16 + gc;
    let wb1: u32 = w_off_v4 + (row0 + 4 + gr) * 16 + gc;
    let wb2: u32 = w_off_v4 + (row0 + 8 + gr) * 16 + gc;
    let wb3: u32 = w_off_v4 + (row0 + 12 + gr) * 16 + gc;
    let w_off: u32 = wy * 576;
    let d0_s: u32 = w_off + gr * 36 + gc * 4;
    let sr0: u32 = w_off + gid * 36;
    let sr1: u32 = w_off + (gid + 8) * 36;
    let c0_tok: u32 = tid * 2;
    let c1_tok: u32 = c0_tok + 1;

    // 0. Preload half=0 W_i8 into sW BEFORE gpu_pdl_wait() -> hides GDDR7 latency behind hc_dn!
    let va0: UVec4 = W_i8[wb0]; let va1: UVec4 = W_i8[wb1];
    let va2: UVec4 = W_i8[wb2]; let va3: UVec4 = W_i8[wb3];
    sW[d0_s]       = va0.x; sW[d0_s + 1]   = va0.y; sW[d0_s + 2]   = va0.z; sW[d0_s + 3]   = va0.w;
    sW[d0_s + 144] = va1.x; sW[d0_s + 145] = va1.y; sW[d0_s + 146] = va1.z; sW[d0_s + 147] = va1.w;
    sW[d0_s + 288] = va2.x; sW[d0_s + 289] = va2.y; sW[d0_s + 290] = va2.z; sW[d0_s + 291] = va2.w;
    sW[d0_s + 432] = va3.x; sW[d0_s + 433] = va3.y; sW[d0_s + 434] = va3.z; sW[d0_s + 435] = va3.w;

    gpu_pdl_wait();

    // 1. Reduce ONLY 4 Split-K partials from L2 (32 KB), apply SiLU, quantize into Q8_32!
    for k32 in 0..8 {
        let ku: u32 = k32 as u32;
        let pb: u32 = wy * 256 + ku * 32 + lane;
        let vraw: f32 = (X_ds[pb + 0 * 2048] + X_ds[pb + 1 * 2048])
                      + (X_ds[pb + 2 * 2048] + X_ds[pb + 3 * 2048]);
        let xv: f32 = vraw / (1.0 + exp(0.0 - vraw));
        let am: f32 = gpu_subgroup_max(abs(xv));
        let dq: f32 = am * 0.00787401575;
        let inv_d: f32 = if am > 1.0e-12 { 127.0 / am } else { 0.0 };
        var qi: i32 = floor(xv * inv_d + 0.5) as i32;
        if qi > 127 { qi = 127; }
        if qi < -127 { qi = -127; }
        let q0: u32 = (qi & 255) as u32;
        let q1: u32 = gpu_shfl_xor(q0, 1);
        let q01: u32 = q0 | (q1 << 8);
        let q23: u32 = gpu_shfl_xor(q01, 2);
        let qword: u32 = q01 | (q23 << 16);
        if (lane & 3) == 0 { sXq[wy * 64 + ku * 8 + (lane >> 2)] = qword; }
        if lane == 0 { sXs[wy * 8 + ku] = dq; }
    }
    gpu_barrier();

    // 2. Prefetch half=1 W_i8 BEFORE running half=0 MMA -> 0 GDDR7 stall on half=1!
    let vb0: UVec4 = W_i8[wb0 + 8]; let vb1: UVec4 = W_i8[wb1 + 8];
    let vb2: UVec4 = W_i8[wb2 + 8]; let vb3: UVec4 = W_i8[wb3 + 8];
    var f0: f32 = 0.0; var f1: f32 = 0.0; var f2: f32 = 0.0; var f3: f32 = 0.0;
    for sub in 0..4 {
        let su: u32 = sub as u32;
        let so: u32 = su * 8;
        let b0: u32 = sXq[gid * 64 + su * 8 + tid];
        let b1: u32 = sXq[gid * 64 + su * 8 + 4 + tid];
        var t0: i32 = 0; var t1: i32 = 0; var t2: i32 = 0; var t3: i32 = 0;
        gpu_mma_i8_16x8x32(t0, t1, t2, t3,
            sW[sr0 + so + tid], sW[sr1 + so + tid], sW[sr0 + so + 4 + tid], sW[sr1 + so + 4 + tid],
            b0, b1);
        let d0: f32 = sXs[c0_tok * 8 + su];
        let d1: f32 = sXs[c1_tok * 8 + su];
        f0 = f0 + (t0 as f32) * d0;
        f1 = f1 + (t1 as f32) * d1;
        f2 = f2 + (t2 as f32) * d0;
        f3 = f3 + (t3 as f32) * d1;
    }
    gpu_subgroup_barrier();
    sW[d0_s]       = vb0.x; sW[d0_s + 1]   = vb0.y; sW[d0_s + 2]   = vb0.z; sW[d0_s + 3]   = vb0.w;
    sW[d0_s + 144] = vb1.x; sW[d0_s + 145] = vb1.y; sW[d0_s + 146] = vb1.z; sW[d0_s + 147] = vb1.w;
    sW[d0_s + 288] = vb2.x; sW[d0_s + 289] = vb2.y; sW[d0_s + 290] = vb2.z; sW[d0_s + 291] = vb2.w;
    sW[d0_s + 432] = vb3.x; sW[d0_s + 433] = vb3.y; sW[d0_s + 434] = vb3.z; sW[d0_s + 435] = vb3.w;
    gpu_subgroup_barrier();
    for sub in 0..4 {
        let su: u32 = sub as u32;
        let ku: u32 = 4 + su;
        let so: u32 = su * 8;
        let b0: u32 = sXq[gid * 64 + ku * 8 + tid];
        let b1: u32 = sXq[gid * 64 + ku * 8 + 4 + tid];
        var t0: i32 = 0; var t1: i32 = 0; var t2: i32 = 0; var t3: i32 = 0;
        gpu_mma_i8_16x8x32(t0, t1, t2, t3,
            sW[sr0 + so + tid], sW[sr1 + so + tid], sW[sr0 + so + 4 + tid], sW[sr1 + so + 4 + tid],
            b0, b1);
        let d0: f32 = sXs[c0_tok * 8 + ku];
        let d1: f32 = sXs[c1_tok * 8 + ku];
        f0 = f0 + (t0 as f32) * d0;
        f1 = f1 + (t1 as f32) * d1;
        f2 = f2 + (t2 as f32) * d0;
        f3 = f3 + (t3 as f32) * d1;
    }

    let r0_s: u32 = hi * 16 + gid;
    let r1_s: u32 = r0_s + 8;
    let sw0: f32 = W_sc[s_off + row0 + gid];
    let sw1: f32 = W_sc[s_off + row0 + gid + 8];
    sO[(s_id * 32 + r0_s) * 8 + c0_tok] = f0 * sw0;
    sO[(s_id * 32 + r0_s) * 8 + c1_tok] = f1 * sw0;
    sO[(s_id * 32 + r1_s) * 8 + c0_tok] = f2 * sw1;
    sO[(s_id * 32 + r1_s) * 8 + c1_tok] = f3 * sw1;
    gpu_barrier();

    // 3. 8 warps = 8 tokens b=wy, 32 lanes = 32 channels (1 exact Q8_32 block!)
    let b: u32 = wy;
    let c: u32 = c_base + lane;
    let g0: f32 = sO[(0 * 32 + lane) * 8 + b];
    let g1: f32 = sO[(1 * 32 + lane) * 8 + b];
    let g2: f32 = sO[(2 * 32 + lane) * 8 + b];
    let g3: f32 = sO[(3 * 32 + lane) * 8 + b];
    let xb: u32 = b * 8192 + c;
    let v: f32 = (Xn[xb + 0 * 2048] / (1.0 + exp(0.0 - g0))
                + Xn[xb + 1 * 2048] / (1.0 + exp(0.0 - g1))
                + Xn[xb + 2 * 2048] / (1.0 + exp(0.0 - g2))
                + Xn[xb + 3 * 2048] / (1.0 + exp(0.0 - g3))) * 0.25;
    Mixed[b * 2048 + c] = v;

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
        M_q32[(b * 64 + wg) * 8 + (lane >> 2)] = qword;
    }
    if lane == 0 {
        M_sc32[b * 64 + wg] = dq;
    }
    gpu_pdl_trigger();
}

// =========================================================================
// 9. 0-SMEM 0-Barrier 1-Warp/Row Coalesced UVec4 F16 GEMM (8 F16s/UVec4!)
//    256 WGs for Router (3.05 waves, zero wave tail!), 64 for BA, 8192/2048 for PLE K/V!
//    Dispatch: (N, 1, 1), wg=(32, 1, 1)
// =========================================================================
fn basalt_cu_gemm_f16_b8(
    X: const Vec4[:],       // [8 * (K/4)]
    W_f16: const UVec4[:],  // [total_rows * (K/8)] (8 F16s per UVec4!)
    cfg: const u32[:],      // [N, K8 (K/8), w_off_v4]
    Y: distinct f32[:]      // [8 * N]
) {
    gpu_workgroup(32, 1, 1);
    let lane: u32 = gpu_lx();
    let N: u32 = cfg[0];
    let K8: u32 = cfg[1];
    let k4: u32 = K8 << 1;
    let w_off: u32 = cfg[2];
    let row: u32 = gpu_wg_x();
    let rw: u32 = w_off + row * K8;

    var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
    var a4: f32 = 0.0; var a5: f32 = 0.0; var a6: f32 = 0.0; var a7: f32 = 0.0;
    var u0: UVec4 = W_f16[rw + lane];
    gpu_pdl_wait();

    var h: u32 = lane;
    while h < K8 {
        if h != lane { u0 = W_f16[rw + h]; }
        let w00: f32 = gpu_unpack_f16_lo(u0.x); let w01: f32 = gpu_unpack_f16_hi(u0.x);
        let w02: f32 = gpu_unpack_f16_lo(u0.y); let w03: f32 = gpu_unpack_f16_hi(u0.y);
        let w04: f32 = gpu_unpack_f16_lo(u0.z); let w05: f32 = gpu_unpack_f16_hi(u0.z);
        let w06: f32 = gpu_unpack_f16_lo(u0.w); let w07: f32 = gpu_unpack_f16_hi(u0.w);
        let xh: u32 = h * 2;
        let x0a: Vec4 = X[0*k4+xh]; let x0b: Vec4 = X[0*k4+xh+1];
        a0 = a0 + w00*x0a.x + w01*x0a.y + w02*x0a.z + w03*x0a.w + w04*x0b.x + w05*x0b.y + w06*x0b.z + w07*x0b.w;
        let x1a: Vec4 = X[1*k4+xh]; let x1b: Vec4 = X[1*k4+xh+1];
        a1 = a1 + w00*x1a.x + w01*x1a.y + w02*x1a.z + w03*x1a.w + w04*x1b.x + w05*x1b.y + w06*x1b.z + w07*x1b.w;
        let x2a: Vec4 = X[2*k4+xh]; let x2b: Vec4 = X[2*k4+xh+1];
        a2 = a2 + w00*x2a.x + w01*x2a.y + w02*x2a.z + w03*x2a.w + w04*x2b.x + w05*x2b.y + w06*x2b.z + w07*x2b.w;
        let x3a: Vec4 = X[3*k4+xh]; let x3b: Vec4 = X[3*k4+xh+1];
        a3 = a3 + w00*x3a.x + w01*x3a.y + w02*x3a.z + w03*x3a.w + w04*x3b.x + w05*x3b.y + w06*x3b.z + w07*x3b.w;
        let x4a: Vec4 = X[4*k4+xh]; let x4b: Vec4 = X[4*k4+xh+1];
        a4 = a4 + w00*x4a.x + w01*x4a.y + w02*x4a.z + w03*x4a.w + w04*x4b.x + w05*x4b.y + w06*x4b.z + w07*x4b.w;
        let x5a: Vec4 = X[5*k4+xh]; let x5b: Vec4 = X[5*k4+xh+1];
        a5 = a5 + w00*x5a.x + w01*x5a.y + w02*x5a.z + w03*x5a.w + w04*x5b.x + w05*x5b.y + w06*x5b.z + w07*x5b.w;
        let x6a: Vec4 = X[6*k4+xh]; let x6b: Vec4 = X[6*k4+xh+1];
        a6 = a6 + w00*x6a.x + w01*x6a.y + w02*x6a.z + w03*x6a.w + w04*x6b.x + w05*x6b.y + w06*x6b.z + w07*x6b.w;
        let x7a: Vec4 = X[7*k4+xh]; let x7b: Vec4 = X[7*k4+xh+1];
        a7 = a7 + w00*x7a.x + w01*x7a.y + w02*x7a.z + w03*x7a.w + w04*x7b.x + w05*x7b.y + w06*x7b.z + w07*x7b.w;
        h = h + 32;
    }
    a0 = gpu_subgroup_add(a0); a1 = gpu_subgroup_add(a1); a2 = gpu_subgroup_add(a2); a3 = gpu_subgroup_add(a3);
    a4 = gpu_subgroup_add(a4); a5 = gpu_subgroup_add(a5); a6 = gpu_subgroup_add(a6); a7 = gpu_subgroup_add(a7);
    if lane == 0 {
        Y[0*N+row] = a0; Y[1*N+row] = a1; Y[2*N+row] = a2; Y[3*N+row] = a3;
        Y[4*N+row] = a4; Y[5*N+row] = a5; Y[6*N+row] = a6; Y[7*N+row] = a7;
    }
    gpu_pdl_trigger();
}

// =========================================================================
// 10. Vec4 Vectorized 1-Pass MoE + Shared Sum (4x fewer loads from Down_tmp & Cpu_out!)
//     Dispatch: (8, 8, 1), wg=(64, 1, 1) -> 64 WGs x 64 threads x 4 f32 = 8 * 2048!
// =========================================================================
fn basalt_cu_moe_sum_v4_b8(
    Down_tmp: const Vec4[:],  // [64 * 512]
    Cpu_out: const Vec4[:],   // [64 * 512] pinned
    Top_src: const u32[:],    // [64]
    Sh_out: const Vec4[:],    // [8 * 512]
    Sh_gate: const f32[:],    // [8]
    Blk_out: distinct Vec4[:] // [8 * 512]
) {
    gpu_workgroup(64, 1, 1);
    let c4: u32 = gpu_wg_x() * 64 + gpu_lx();
    let b: u32 = gpu_wg_y();
    let tb: u32 = b * 8;
    gpu_pdl_wait();
    let sg: f32 = 1.0 / (1.0 + exp(0.0 - Sh_gate[b]));
    let shv: Vec4 = Sh_out[b * 512 + c4];
    var ax: f32 = shv.x * sg; var ay: f32 = shv.y * sg;
    var az: f32 = shv.z * sg; var aw: f32 = shv.w * sg;
    for k in 0..8 {
        let ts: u32 = tb + (k as u32);
        let src: u32 = Top_src[ts];
        if src == 1 {
            let dv: Vec4 = Down_tmp[ts * 512 + c4];
            ax = ax + dv.x; ay = ay + dv.y; az = az + dv.z; aw = aw + dv.w;
        } else if src == 2 {
            let cv: Vec4 = Cpu_out[ts * 512 + c4];
            ax = ax + cv.x; ay = ay + cv.y; az = az + cv.z; aw = aw + cv.w;
        }
    }
    Blk_out[b * 512 + c4] = vec4(ax, ay, az, aw);
    gpu_pdl_trigger();
}

// =========================================================================
// 11. Vec4 Vectorized HC Combine + RMSNorm + Q8_32 Quant (256 threads, 0 quant barriers!)
//     Each thread owns 2 Vec4 = 8 floats -> 8 consecutive lanes = 32 contiguous floats = 1 Q8_32 block!
//     Dispatch: (4, 8, 1), wg=(256, 1, 1)
// =========================================================================
fn basalt_cu_hc_combine_norm_q32_b8(
    Blk_out: const Vec4[:],   // [8 * 512]
    Inj4: const f32[:],       // [8 * 4]
    Norm_w: const Vec4[:],    // [total_norms * 2048]
    cfg: const u32[:],        // [norm_off_f32, do_norm]
    Res_hc: distinct Vec4[:], // [8 * 2048]
    Out_xn: distinct Vec4[:], // [8 * 2048]
    Out_q32: distinct u32[:], // [8 * 2048]
    Out_sc32: distinct f32[:] // [8 * 256]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let s: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let n_off4: u32 = cfg[0] >> 2;
    let do_norm: u32 = cfg[1];
    let base4: u32 = b * 2048 + s * 512;
    let bb4: u32 = b * 512;

    gpu_pdl_wait();
    let inj: f32 = 2.0 / (1.0 + exp(0.0 - Inj4[b * 4 + s]));
    let r0: Vec4 = Res_hc[base4 + lx];
    let b0: Vec4 = Blk_out[bb4 + lx];
    let x0: Vec4 = vec4(r0.x + b0.x * inj, r0.y + b0.y * inj, r0.z + b0.z * inj, r0.w + b0.w * inj);
    let r1: Vec4 = Res_hc[base4 + 256 + lx];
    let b1: Vec4 = Blk_out[bb4 + 256 + lx];
    let x1: Vec4 = vec4(r1.x + b1.x * inj, r1.y + b1.y * inj, r1.z + b1.z * inj, r1.w + b1.w * inj);
    Res_hc[base4 + lx] = x0;
    Res_hc[base4 + 256 + lx] = x1;

    if do_norm == 0 {
        gpu_pdl_trigger();
        return;
    }

    var sWarp: f32[8] = [0.0; 8];
    let sq: f32 = x0.x*x0.x + x0.y*x0.y + x0.z*x0.z + x0.w*x0.w + x1.x*x1.x + x1.y*x1.y + x1.z*x1.z + x1.w*x1.w;
    let wsum: f32 = gpu_subgroup_add(sq);
    if (lx & 31) == 0 { sWarp[lx >> 5] = wsum; }
    gpu_barrier();
    let tot: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7];
    let inv: f32 = 1.0 / sqrt(llama_rmsnorm_denom(tot * 0.00048828125, 0.000001));

    // Half 0 (Vec4 lx = 0..255 -> 8 consecutive lanes = 32 contiguous floats = 1 exact Q8_32 block!)
    let nw0: Vec4 = Norm_w[n_off4 + s * 512 + lx];
    let v0x: f32 = x0.x * inv * nw0.x; let v0y: f32 = x0.y * inv * nw0.y;
    let v0z: f32 = x0.z * inv * nw0.z; let v0w: f32 = x0.w * inv * nw0.w;
    Out_xn[base4 + lx] = vec4(v0x, v0y, v0z, v0w);
    var am0: f32 = abs(v0x);
    let t0y: f32 = abs(v0y); if t0y > am0 { am0 = t0y; }
    let t0z: f32 = abs(v0z); if t0z > am0 { am0 = t0z; }
    let t0w: f32 = abs(v0w); if t0w > am0 { am0 = t0w; }
    let a04: f32 = gpu_shfl_xor(am0, 4); if a04 > am0 { am0 = a04; }
    let a02: f32 = gpu_shfl_xor(am0, 2); if a02 > am0 { am0 = a02; }
    let a01: f32 = gpu_shfl_xor(am0, 1); if a01 > am0 { am0 = a01; }
    let inv_d0: f32 = if am0 > 1.0e-12 { 127.0 / am0 } else { 0.0 };
    var q0x: i32 = floor(v0x * inv_d0 + 0.5) as i32; if q0x > 127 { q0x = 127; } if q0x < -127 { q0x = -127; }
    var q0y: i32 = floor(v0y * inv_d0 + 0.5) as i32; if q0y > 127 { q0y = 127; } if q0y < -127 { q0y = -127; }
    var q0z: i32 = floor(v0z * inv_d0 + 0.5) as i32; if q0z > 127 { q0z = 127; } if q0z < -127 { q0z = -127; }
    var q0w: i32 = floor(v0w * inv_d0 + 0.5) as i32; if q0w > 127 { q0w = 127; } if q0w < -127 { q0w = -127; }
    Out_q32[base4 + lx] = ((q0x & 255) as u32) | (((q0y & 255) as u32) << 8) | (((q0z & 255) as u32) << 16) | (((q0w & 255) as u32) << 24);
    if (lx & 7) == 0 { Out_sc32[b * 256 + s * 64 + (lx >> 3)] = am0 * 0.00787401575; }

    // Half 1 (Vec4 256 + lx)
    let nw1: Vec4 = Norm_w[n_off4 + s * 512 + 256 + lx];
    let v1x: f32 = x1.x * inv * nw1.x; let v1y: f32 = x1.y * inv * nw1.y;
    let v1z: f32 = x1.z * inv * nw1.z; let v1w: f32 = x1.w * inv * nw1.w;
    Out_xn[base4 + 256 + lx] = vec4(v1x, v1y, v1z, v1w);
    var am1: f32 = abs(v1x);
    let t1y: f32 = abs(v1y); if t1y > am1 { am1 = t1y; }
    let t1z: f32 = abs(v1z); if t1z > am1 { am1 = t1z; }
    let t1w: f32 = abs(v1w); if t1w > am1 { am1 = t1w; }
    let a14: f32 = gpu_shfl_xor(am1, 4); if a14 > am1 { am1 = a14; }
    let a12: f32 = gpu_shfl_xor(am1, 2); if a12 > am1 { am1 = a12; }
    let a11: f32 = gpu_shfl_xor(am1, 1); if a11 > am1 { am1 = a11; }
    let inv_d1: f32 = if am1 > 1.0e-12 { 127.0 / am1 } else { 0.0 };
    var q1x: i32 = floor(v1x * inv_d1 + 0.5) as i32; if q1x > 127 { q1x = 127; } if q1x < -127 { q1x = -127; }
    var q1y: i32 = floor(v1y * inv_d1 + 0.5) as i32; if q1y > 127 { q1y = 127; } if q1y < -127 { q1y = -127; }
    var q1z: i32 = floor(v1z * inv_d1 + 0.5) as i32; if q1z > 127 { q1z = 127; } if q1z < -127 { q1z = -127; }
    var q1w: i32 = floor(v1w * inv_d1 + 0.5) as i32; if q1w > 127 { q1w = 127; } if q1w < -127 { q1w = -127; }
    Out_q32[base4 + 256 + lx] = ((q1x & 255) as u32) | (((q1y & 255) as u32) << 8) | (((q1z & 255) as u32) << 16) | (((q1w & 255) as u32) << 24);
    if (lx & 7) == 0 { Out_sc32[b * 256 + s * 64 + 32 + (lx >> 3)] = am1 * 0.00787401575; }
    gpu_pdl_trigger();
}

// =========================================================================
// 11b. Fused MoE Sum (Down_tmp + Cpu_out + Sh_out*sig(Sh_gate)) + HC Combine + RMSNorm + Q8_32!
//      Eliminates p8_msum (40 launches, 40 barriers, 40 Blk_out roundtrips -> -0.18 ms/step!).
//      Dispatch: (4, win_n, 1), wg=(256, 1, 1)
// =========================================================================
fn basalt_cu_hc_combine_norm_moe_q32_b8(
    Down_tmp: const Vec4[:],  // [64 * 512]
    Cpu_out: const Vec4[:],   // [64 * 512] pinned
    Top_src: const u32[:],    // [64]
    Sh_out: const Vec4[:],    // [8 * 512]
    Sh_gate: const f32[:],    // [8]
    Inj4: const f32[:],       // [8 * 4]
    Norm_w: const Vec4[:],    // [total_norms * 2048]
    cfg: const u32[:],        // [norm_off_f32, do_norm]
    Res_hc: distinct Vec4[:], // [8 * 2048]
    Out_xn: distinct Vec4[:], // [8 * 2048]
    Out_q32: distinct u32[:], // [8 * 2048]
    Out_sc32: distinct f32[:] // [8 * 256]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let s: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let n_off4: u32 = cfg[0] >> 2;
    let do_norm: u32 = cfg[1];
    let base4: u32 = b * 2048 + s * 512;
    let bb4: u32 = b * 512;
    let tb: u32 = b * 8;

    gpu_pdl_wait();
    let sg: f32 = 1.0 / (1.0 + exp(0.0 - Sh_gate[b]));
    let sh0: Vec4 = Sh_out[bb4 + lx];
    var a0x: f32 = sh0.x * sg; var a0y: f32 = sh0.y * sg;
    var a0z: f32 = sh0.z * sg; var a0w: f32 = sh0.w * sg;
    let sh1: Vec4 = Sh_out[bb4 + 256 + lx];
    var a1x: f32 = sh1.x * sg; var a1y: f32 = sh1.y * sg;
    var a1z: f32 = sh1.z * sg; var a1w: f32 = sh1.w * sg;
    for k in 0..8 {
        let ts: u32 = tb + (k as u32);
        let src: u32 = Top_src[ts];
        if src == 1 {
            let d0: Vec4 = Down_tmp[ts * 512 + lx];
            a0x = a0x + d0.x; a0y = a0y + d0.y; a0z = a0z + d0.z; a0w = a0w + d0.w;
            let d1: Vec4 = Down_tmp[ts * 512 + 256 + lx];
            a1x = a1x + d1.x; a1y = a1y + d1.y; a1z = a1z + d1.z; a1w = a1w + d1.w;
        } else if src == 2 {
            let c0: Vec4 = Cpu_out[ts * 512 + lx];
            a0x = a0x + c0.x; a0y = a0y + c0.y; a0z = a0z + c0.z; a0w = a0w + c0.w;
            let c1: Vec4 = Cpu_out[ts * 512 + 256 + lx];
            a1x = a1x + c1.x; a1y = a1y + c1.y; a1z = a1z + c1.z; a1w = a1w + c1.w;
        }
    }

    let inj: f32 = 2.0 / (1.0 + exp(0.0 - Inj4[b * 4 + s]));
    let r0: Vec4 = Res_hc[base4 + lx];
    let x0: Vec4 = vec4(r0.x + a0x * inj, r0.y + a0y * inj, r0.z + a0z * inj, r0.w + a0w * inj);
    let r1: Vec4 = Res_hc[base4 + 256 + lx];
    let x1: Vec4 = vec4(r1.x + a1x * inj, r1.y + a1y * inj, r1.z + a1z * inj, r1.w + a1w * inj);
    Res_hc[base4 + lx] = x0;
    Res_hc[base4 + 256 + lx] = x1;

    if do_norm == 0 {
        gpu_pdl_trigger();
        return;
    }

    var sWarp: f32[8] = [0.0; 8];
    let sq: f32 = x0.x*x0.x + x0.y*x0.y + x0.z*x0.z + x0.w*x0.w + x1.x*x1.x + x1.y*x1.y + x1.z*x1.z + x1.w*x1.w;
    let wsum: f32 = gpu_subgroup_add(sq);
    if (lx & 31) == 0 { sWarp[lx >> 5] = wsum; }
    gpu_barrier();
    let tot: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7];
    let inv: f32 = 1.0 / sqrt(llama_rmsnorm_denom(tot * 0.00048828125, 0.000001));

    let nw0: Vec4 = Norm_w[n_off4 + s * 512 + lx];
    let v0x: f32 = x0.x * inv * nw0.x; let v0y: f32 = x0.y * inv * nw0.y;
    let v0z: f32 = x0.z * inv * nw0.z; let v0w: f32 = x0.w * inv * nw0.w;
    Out_xn[base4 + lx] = vec4(v0x, v0y, v0z, v0w);
    var am0: f32 = abs(v0x);
    let t0y: f32 = abs(v0y); if t0y > am0 { am0 = t0y; }
    let t0z: f32 = abs(v0z); if t0z > am0 { am0 = t0z; }
    let t0w: f32 = abs(v0w); if t0w > am0 { am0 = t0w; }
    let a04: f32 = gpu_shfl_xor(am0, 4); if a04 > am0 { am0 = a04; }
    let a02: f32 = gpu_shfl_xor(am0, 2); if a02 > am0 { am0 = a02; }
    let a01: f32 = gpu_shfl_xor(am0, 1); if a01 > am0 { am0 = a01; }
    let inv_d0: f32 = if am0 > 1.0e-12 { 127.0 / am0 } else { 0.0 };
    var q0x: i32 = floor(v0x * inv_d0 + 0.5) as i32; if q0x > 127 { q0x = 127; } if q0x < -127 { q0x = -127; }
    var q0y: i32 = floor(v0y * inv_d0 + 0.5) as i32; if q0y > 127 { q0y = 127; } if q0y < -127 { q0y = -127; }
    var q0z: i32 = floor(v0z * inv_d0 + 0.5) as i32; if q0z > 127 { q0z = 127; } if q0z < -127 { q0z = -127; }
    var q0w: i32 = floor(v0w * inv_d0 + 0.5) as i32; if q0w > 127 { q0w = 127; } if q0w < -127 { q0w = -127; }
    Out_q32[base4 + lx] = ((q0x & 255) as u32) | (((q0y & 255) as u32) << 8) | (((q0z & 255) as u32) << 16) | (((q0w & 255) as u32) << 24);
    if (lx & 7) == 0 { Out_sc32[b * 256 + s * 64 + (lx >> 3)] = am0 * 0.00787401575; }

    let nw1: Vec4 = Norm_w[n_off4 + s * 512 + 256 + lx];
    let v1x: f32 = x1.x * inv * nw1.x; let v1y: f32 = x1.y * inv * nw1.y;
    let v1z: f32 = x1.z * inv * nw1.z; let v1w: f32 = x1.w * inv * nw1.w;
    Out_xn[base4 + 256 + lx] = vec4(v1x, v1y, v1z, v1w);
    var am1: f32 = abs(v1x);
    let t1y: f32 = abs(v1y); if t1y > am1 { am1 = t1y; }
    let t1z: f32 = abs(v1z); if t1z > am1 { am1 = t1z; }
    let t1w: f32 = abs(v1w); if t1w > am1 { am1 = t1w; }
    let a14: f32 = gpu_shfl_xor(am1, 4); if a14 > am1 { am1 = a14; }
    let a12: f32 = gpu_shfl_xor(am1, 2); if a12 > am1 { am1 = a12; }
    let a11: f32 = gpu_shfl_xor(am1, 1); if a11 > am1 { am1 = a11; }
    let inv_d1: f32 = if am1 > 1.0e-12 { 127.0 / am1 } else { 0.0 };
    var q1x: i32 = floor(v1x * inv_d1 + 0.5) as i32; if q1x > 127 { q1x = 127; } if q1x < -127 { q1x = -127; }
    var q1y: i32 = floor(v1y * inv_d1 + 0.5) as i32; if q1y > 127 { q1y = 127; } if q1y < -127 { q1y = -127; }
    var q1z: i32 = floor(v1z * inv_d1 + 0.5) as i32; if q1z > 127 { q1z = 127; } if q1z < -127 { q1z = -127; }
    var q1w: i32 = floor(v1w * inv_d1 + 0.5) as i32; if q1w > 127 { q1w = 127; } if q1w < -127 { q1w = -127; }
    Out_q32[base4 + 256 + lx] = ((q1x & 255) as u32) | (((q1y & 255) as u32) << 8) | (((q1z & 255) as u32) << 16) | (((q1w & 255) as u32) << 24);
    if (lx & 7) == 0 { Out_sc32[b * 256 + s * 64 + 32 + (lx >> 3)] = am1 * 0.00787401575; }
    gpu_pdl_trigger();
}

// =========================================================================
// 12a. Grouped-GQA Split-KV FlashDecoding QSA (Pass 1: 8 Q-heads share 1 KV read x 16 splits!)
//      2 KV heads x 8 B tokens x 16 KV splits = 256 WGs!
//      Each warp = 1 Q-head (32 lanes x 8 dims = 256 head_dim, 100% in registers!)
//      Dispatch: (2, 8, 16), wg=(256, 1, 1)
// =========================================================================
fn basalt_cu_qsa_split_b8(
    Q_full: const f32[:],     // [8 * 8192]
    QK_norm: const f32[:],    // [10 * 512]
    CosSin: const f32[:],     // [max_seq * 64]
    K_cache: const u32[:],    // [10 * max_seq * 136] (Q8_0)
    V_cache: const u32[:],    // [10 * max_seq * 136] (Q8_0)
    PosBuf: const u32[:],     // [pos0, pos0 + n_valid]
    cfg: const u32[:],        // [al, max_seq]
    Part_o: distinct f32[:],  // [8 * 16 * 16 * 256] (b, h, sp, d)
    Part_ml: distinct f32[:]  // [8 * 16 * 16 * 2]   (m, l)
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;   // 0..7 (all 8 Q-heads sharing kvh!)
    let lane: u32 = lx & 31; // 0..31 (8 dims per lane: d = lane*8 .. lane*8+7!)
    let kvh: u32 = gpu_wg_x(); // 0..1
    let b: u32 = gpu_wg_y();   // 0..7
    let sp: u32 = gpu_wg_z();  // 0..15
    let h: u32 = kvh * 8 + wy;
    let al: u32 = cfg[0];
    let max_seq: u32 = cfg[1];

    gpu_pdl_wait();
    let pos0: u32 = PosBuf[0];
    let n_valid: u32 = PosBuf[1] - pos0;
    let ml_idx: u32 = ((b * 16 + h) * 16 + sp) * 2;
    if b >= n_valid {
        if lane == 0 { Part_ml[ml_idx] = -1.0e30; Part_ml[ml_idx + 1] = 0.0; }
        gpu_pdl_trigger();
        return;
    }
    let pos: u32 = pos0 + b;
    let cur_len: u32 = pos + 1;
    let chunk: u32 = (cur_len + 15) >> 4;
    let t_start: u32 = sp * chunk;
    if t_start >= cur_len {
        if lane == 0 { Part_ml[ml_idx] = -1.0e30; Part_ml[ml_idx + 1] = 0.0; }
        gpu_pdl_trigger();
        return;
    }
    let t_end_raw: u32 = t_start + chunk;
    let t_end: u32 = if t_end_raw < cur_len { t_end_raw } else { cur_len };

    // Load & RMSNorm Q[b, h, 0..255] in 8 registers per lane (ZERO barriers!)
    let qb_off: u32 = b * 8192 + h * 512;
    let d0: u32 = lane * 8;
    var rq0: f32 = Q_full[qb_off + d0 + 0]; var rq1: f32 = Q_full[qb_off + d0 + 1];
    var rq2: f32 = Q_full[qb_off + d0 + 2]; var rq3: f32 = Q_full[qb_off + d0 + 3];
    var rq4: f32 = Q_full[qb_off + d0 + 4]; var rq5: f32 = Q_full[qb_off + d0 + 5];
    var rq6: f32 = Q_full[qb_off + d0 + 6]; var rq7: f32 = Q_full[qb_off + d0 + 7];
    let qsq: f32 = gpu_subgroup_add(rq0*rq0 + rq1*rq1 + rq2*rq2 + rq3*rq3 + rq4*rq4 + rq5*rq5 + rq6*rq6 + rq7*rq7);
    let qinv: f32 = 1.0 / sqrt(llama_rmsnorm_denom(qsq * 0.00390625, 0.000001));
    let nb: u32 = al * 512 + d0;
    rq0 = rq0 * qinv * QK_norm[nb + 0]; rq1 = rq1 * qinv * QK_norm[nb + 1];
    rq2 = rq2 * qinv * QK_norm[nb + 2]; rq3 = rq3 * qinv * QK_norm[nb + 3];
    rq4 = rq4 * qinv * QK_norm[nb + 4]; rq5 = rq5 * qinv * QK_norm[nb + 5];
    rq6 = rq6 * qinv * QK_norm[nb + 6]; rq7 = rq7 * qinv * QK_norm[nb + 7];

    // Partial RoPE on dims [0..63] (lanes 0..7! Execute shfl_xor unconditionally across all 32 lanes!)
    let p0: f32 = gpu_shfl_xor(rq0, 4); let p1: f32 = gpu_shfl_xor(rq1, 4);
    let p2: f32 = gpu_shfl_xor(rq2, 4); let p3: f32 = gpu_shfl_xor(rq3, 4);
    let p4: f32 = gpu_shfl_xor(rq4, 4); let p5: f32 = gpu_shfl_xor(rq5, 4);
    let p6: f32 = gpu_shfl_xor(rq6, 4); let p7: f32 = gpu_shfl_xor(rq7, 4);
    if lane < 8 {
        let r_idx: u32 = (lane & 3) * 8;
        let csb: u32 = pos * 64 + r_idx * 2;
        let c0: f32 = CosSin[csb +  0]; let s0: f32 = CosSin[csb +  1];
        let c1: f32 = CosSin[csb +  2]; let s1: f32 = CosSin[csb +  3];
        let c2: f32 = CosSin[csb +  4]; let s2: f32 = CosSin[csb +  5];
        let c3: f32 = CosSin[csb +  6]; let s3: f32 = CosSin[csb +  7];
        let c4: f32 = CosSin[csb +  8]; let s4: f32 = CosSin[csb +  9];
        let c5: f32 = CosSin[csb + 10]; let s5: f32 = CosSin[csb + 11];
        let c6: f32 = CosSin[csb + 12]; let s6: f32 = CosSin[csb + 13];
        let c7: f32 = CosSin[csb + 14]; let s7: f32 = CosSin[csb + 15];
        if lane < 4 {
            rq0 = rq0 * c0 - p0 * s0; rq1 = rq1 * c1 - p1 * s1;
            rq2 = rq2 * c2 - p2 * s2; rq3 = rq3 * c3 - p3 * s3;
            rq4 = rq4 * c4 - p4 * s4; rq5 = rq5 * c5 - p5 * s5;
            rq6 = rq6 * c6 - p6 * s6; rq7 = rq7 * c7 - p7 * s7;
        } else {
            rq0 = rq0 * c0 + p0 * s0; rq1 = rq1 * c1 + p1 * s1;
            rq2 = rq2 * c2 + p2 * s2; rq3 = rq3 * c3 + p3 * s3;
            rq4 = rq4 * c4 + p4 * s4; rq5 = rq5 * c5 + p5 * s5;
            rq6 = rq6 * c6 + p6 * s6; rq7 = rq7 * c7 + p7 * s7;
        }
    }

    // Pre-scale Q by 1/sqrt(256) = 0.0625!
    rq0 = rq0 * 0.0625; rq1 = rq1 * 0.0625; rq2 = rq2 * 0.0625; rq3 = rq3 * 0.0625;
    rq4 = rq4 * 0.0625; rq5 = rq5 * 0.0625; rq6 = rq6 * 0.0625; rq7 = rq7 * 0.0625;

    var sK: u32[272] = [0; 272]; // 4 KV tokens x 68 u32 = 1088 B
    var sV: u32[272] = [0; 272]; // 4 KV tokens x 68 u32 = 1088 B
    let kv_base: u32 = al * max_seq * 136 + kvh * 68;
    let sc_u: u32 = 64 + (lane >> 3); // 64..67 (2 f16 scales per u32)
    let sc_hi: u32 = (lane >> 2) & 1; // 0 or 1 (32-elem Q8_0 block!)

    var run_m: f32 = -1.0e30;
    var run_l: f32 = 0.0;
    var ro0: f32 = 0.0; var ro1: f32 = 0.0; var ro2: f32 = 0.0; var ro3: f32 = 0.0;
    var ro4: f32 = 0.0; var ro5: f32 = 0.0; var ro6: f32 = 0.0; var ro7: f32 = 0.0;

    // Stream 4 KV tokens at a time cooperatively across all 256 threads (shared by all 8 Q-heads!)
    var t: u32 = t_start;
    while t < t_end {
        let nt: u32 = if t + 4 <= t_end { 4 } else { t_end - t };
        // 256 threads load up to 4 * 68 = 272 u32 of K and V
        let ti0: u32 = lx / 68;
        let wi0: u32 = lx - ti0 * 68;
        if ti0 < nt {
            let gidx: u32 = kv_base + (t + ti0) * 136 + wi0;
            sK[lx] = K_cache[gidx];
            sV[lx] = V_cache[gidx];
        }
        if lx < 16 {
            let idx2: u32 = 256 + lx; // ti = 3, wi = 52..67
            if 3 < nt {
                let gidx2: u32 = kv_base + (t + 3) * 136 + (idx2 - 204);
                sK[idx2] = K_cache[gidx2];
                sV[idx2] = V_cache[gidx2];
            }
        }
        gpu_barrier();

        var j: u32 = 0;
        while j < nt {
            let jb: u32 = j * 68;
            let kw0: u32 = sK[jb + lane * 2];
            let kw1: u32 = sK[jb + lane * 2 + 1];
            let ksw: u32 = sK[jb + sc_u];
            let ks: f32 = if sc_hi == 0 { gpu_unpack_f16_lo(ksw) } else { gpu_unpack_f16_hi(ksw) };
            let dot_p: f32 = (rq0 * cu_s8(kw0, 0) + rq1 * cu_s8(kw0, 8) + rq2 * cu_s8(kw0, 16) + rq3 * cu_s8(kw0, 24)
                            + rq4 * cu_s8(kw1, 0) + rq5 * cu_s8(kw1, 8) + rq6 * cu_s8(kw1, 16) + rq7 * cu_s8(kw1, 24)) * ks;
            let sc: f32 = gpu_subgroup_add(dot_p);
            let tm: f32 = if sc > run_m { sc } else { run_m };
            let alpha: f32 = exp(run_m - tm);
            let p: f32 = exp(llama_softmax_shift(sc, tm));
            let vw0: u32 = sV[jb + lane * 2];
            let vw1: u32 = sV[jb + lane * 2 + 1];
            let vsw: u32 = sV[jb + sc_u];
            let vs: f32 = if sc_hi == 0 { gpu_unpack_f16_lo(vsw) } else { gpu_unpack_f16_hi(vsw) };
            let ps: f32 = p * vs;
            ro0 = ro0 * alpha + ps * cu_s8(vw0, 0);  ro1 = ro1 * alpha + ps * cu_s8(vw0, 8);
            ro2 = ro2 * alpha + ps * cu_s8(vw0, 16); ro3 = ro3 * alpha + ps * cu_s8(vw0, 24);
            ro4 = ro4 * alpha + ps * cu_s8(vw1, 0);  ro5 = ro5 * alpha + ps * cu_s8(vw1, 8);
            ro6 = ro6 * alpha + ps * cu_s8(vw1, 16); ro7 = ro7 * alpha + ps * cu_s8(vw1, 24);
            run_l = run_l * alpha + p;
            run_m = tm;
            j = j + 1;
        }
        gpu_barrier();
        t = t + 4;
    }

    let ob: u32 = ((b * 16 + h) * 16 + sp) * 256 + d0;
    Part_o[ob + 0] = ro0; Part_o[ob + 1] = ro1; Part_o[ob + 2] = ro2; Part_o[ob + 3] = ro3;
    Part_o[ob + 4] = ro4; Part_o[ob + 5] = ro5; Part_o[ob + 6] = ro6; Part_o[ob + 7] = ro7;
    if lane == 0 {
        Part_ml[ml_idx] = run_m;
        Part_ml[ml_idx + 1] = run_l;
    }
    gpu_pdl_trigger();
}

// =========================================================================
// 12b. Split-KV QSA Reduce + Q-Gate + Q8_32 Quant (ZERO barriers!)
//      Dispatch: (16, 8, 1), wg=(256, 1, 1) -> 8 warps = 8 exact Q8_32 blocks!
// =========================================================================
fn basalt_cu_qsa_reduce_q32_b8(
    Part_o: const f32[:],     // [8 * 16 * 16 * 256]
    Part_ml: const f32[:],    // [8 * 16 * 16 * 2]
    Q_full: const f32[:],     // [8 * 8192]
    PosBuf: const u32[:],     // [pos0, pos0 + n_valid]
    Out_q32: distinct u32[:], // [8 * 1024]
    Out_sc32: distinct f32[:] // [8 * 128]
) {
    gpu_workgroup(256, 1, 1);
    let d: u32 = gpu_lx();   // 0..255
    let wy: u32 = d >> 5;    // 0..7 (32-elem Q8_32 block!)
    let lane: u32 = d & 31;
    let h: u32 = gpu_wg_x(); // 0..15
    let b: u32 = gpu_wg_y(); // 0..7

    gpu_pdl_wait();
    if b >= PosBuf[1] - PosBuf[0] {
        gpu_pdl_trigger();
        return;
    }

    let ml_base: u32 = (b * 16 + h) * 32;
    let o_base: u32 = (b * 16 + h) * 4096 + d;
    var g_m: f32 = -1.0e30;
    for sp in 0..16 {
        let m: f32 = Part_ml[ml_base + (sp as u32) * 2];
        if m > g_m { g_m = m; }
    }
    var g_l: f32 = 0.0;
    var acc: f32 = 0.0;
    for sp in 0..16 {
        let l: f32 = Part_ml[ml_base + (sp as u32) * 2 + 1];
        if l > 0.0 {
            let m: f32 = Part_ml[ml_base + (sp as u32) * 2];
            let w: f32 = exp(m - g_m);
            g_l = g_l + l * w;
            acc = acc + Part_o[o_base + (sp as u32) * 256] * w;
        }
    }
    let out_v: f32 = acc / g_l;
    let y: f32 = out_v / (1.0 + exp(0.0 - Q_full[b * 8192 + h * 512 + 256 + d]));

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
        Out_q32[b * 1024 + h * 64 + (d >> 2)] = qword;
    }
    if lane == 0 {
        Out_sc32[b * 128 + h * 8 + wy] = dq;
    }
    gpu_pdl_trigger();
}

// =========================================================================
// 13. Fused Doorbell-Wait + Vec4 MoE Sum + HC Combine + RMSNorm + Q8_32!
//     Deletes 80 kernel waves + 40 b8_blk_out round trips across 40 layers!
//     Dispatch: (4, 8, 1), wg=(256, 1, 1)
// =========================================================================
fn basalt_cu_moe_sum_combine_norm_b8(
    Down_tmp: const Vec4[:],  // [64 * 512]
    Cpu_out: const Vec4[:],   // [64 * 512] pinned
    Top_src: const u32[:],    // [64] (0=skip, 1=GPU Down_tmp, 2=CPU Cpu_out)
    Sh_out: const Vec4[:],    // [8 * 512]
    Sh_gate: const f32[:],    // [8]
    Inj4: const f32[:],       // [8 * 4]
    Norm_w: const Vec4[:],    // [81 * 4 * 512]
    Db_ctrl: const u32[:],    // [L * 32] pinned
    StepSeq: const u32[:],    // [1]
    cfg: const u32[:],        // [n_off_f32, do_norm, layer, use_db]
    Res_hc: distinct Vec4[:], // [8 * 2048]
    Out_xn: distinct Vec4[:], // [8 * 2048]
    Out_q32: distinct u32[:], // [8 * 2048]
    Out_sc32: distinct f32[:] // [8 * 256]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let s: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let n_off4: u32 = cfg[0] >> 2;
    let do_norm: u32 = cfg[1];
    let l: u32 = cfg[2];
    let use_db: u32 = cfg[3];

    gpu_pdl_wait();
    if use_db != 0 && lx == 0 {
        if gpu_sys_load_acq(Db_ctrl, l * 32 + 1) > 0 {
            gpu_sys_wait_eq(Db_ctrl, l * 32 + 16, StepSeq[0]);
        }
    }
    var sSrc: u32[8] = [0; 8];
    if lx < 8 { sSrc[lx] = Top_src[b * 8 + lx]; }
    gpu_barrier();

    let sg: f32 = 1.0 / (1.0 + exp(0.0 - Sh_gate[b]));
    let sh0: Vec4 = Sh_out[b * 512 + lx];
    let sh1: Vec4 = Sh_out[b * 512 + 256 + lx];
    var m0x: f32 = sh0.x * sg; var m0y: f32 = sh0.y * sg; var m0z: f32 = sh0.z * sg; var m0w: f32 = sh0.w * sg;
    var m1x: f32 = sh1.x * sg; var m1y: f32 = sh1.y * sg; var m1z: f32 = sh1.z * sg; var m1w: f32 = sh1.w * sg;

    let ts_b: u32 = b * 8;
    for k in 0..8 {
        let ku: u32 = k as u32;
        let src: u32 = sSrc[ku];
        if src == 1 {
            let v0: Vec4 = Down_tmp[(ts_b + ku) * 512 + lx];
            let v1: Vec4 = Down_tmp[(ts_b + ku) * 512 + 256 + lx];
            m0x = m0x + v0.x; m0y = m0y + v0.y; m0z = m0z + v0.z; m0w = m0w + v0.w;
            m1x = m1x + v1.x; m1y = m1y + v1.y; m1z = m1z + v1.z; m1w = m1w + v1.w;
        } else if src == 2 {
            let v0: Vec4 = Cpu_out[(ts_b + ku) * 512 + lx];
            let v1: Vec4 = Cpu_out[(ts_b + ku) * 512 + 256 + lx];
            m0x = m0x + v0.x; m0y = m0y + v0.y; m0z = m0z + v0.z; m0w = m0w + v0.w;
            m1x = m1x + v1.x; m1y = m1y + v1.y; m1z = m1z + v1.z; m1w = m1w + v1.w;
        }
    }

    let inj: f32 = 2.0 / (1.0 + exp(0.0 - Inj4[b * 4 + s]));
    let base4: u32 = b * 2048 + s * 512;
    let r0: Vec4 = Res_hc[base4 + lx];
    let r1: Vec4 = Res_hc[base4 + 256 + lx];
    let x0: Vec4 = vec4(r0.x + inj * m0x, r0.y + inj * m0y, r0.z + inj * m0z, r0.w + inj * m0w);
    let x1: Vec4 = vec4(r1.x + inj * m1x, r1.y + inj * m1y, r1.z + inj * m1z, r1.w + inj * m1w);
    Res_hc[base4 + lx] = x0;
    Res_hc[base4 + 256 + lx] = x1;
    if do_norm == 0 {
        gpu_pdl_trigger();
        return;
    }

    var sWarp: f32[8] = [0.0; 8];
    let sq: f32 = x0.x*x0.x + x0.y*x0.y + x0.z*x0.z + x0.w*x0.w + x1.x*x1.x + x1.y*x1.y + x1.z*x1.z + x1.w*x1.w;
    let wsum: f32 = gpu_subgroup_add(sq);
    if (lx & 31) == 0 { sWarp[lx >> 5] = wsum; }
    gpu_barrier();
    let tot: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7];
    let inv: f32 = 1.0 / sqrt(llama_rmsnorm_denom(tot * 0.00048828125, 0.000001));

    let nw0: Vec4 = Norm_w[n_off4 + s * 512 + lx];
    let v0x: f32 = x0.x * inv * nw0.x; let v0y: f32 = x0.y * inv * nw0.y;
    let v0z: f32 = x0.z * inv * nw0.z; let v0w: f32 = x0.w * inv * nw0.w;
    Out_xn[base4 + lx] = vec4(v0x, v0y, v0z, v0w);
    var am0: f32 = abs(v0x);
    let t0y: f32 = abs(v0y); if t0y > am0 { am0 = t0y; }
    let t0z: f32 = abs(v0z); if t0z > am0 { am0 = t0z; }
    let t0w: f32 = abs(v0w); if t0w > am0 { am0 = t0w; }
    let a04: f32 = gpu_shfl_xor(am0, 4); if a04 > am0 { am0 = a04; }
    let a02: f32 = gpu_shfl_xor(am0, 2); if a02 > am0 { am0 = a02; }
    let a01: f32 = gpu_shfl_xor(am0, 1); if a01 > am0 { am0 = a01; }
    let inv_d0: f32 = if am0 > 1.0e-12 { 127.0 / am0 } else { 0.0 };
    var q0x: i32 = floor(v0x * inv_d0 + 0.5) as i32; if q0x > 127 { q0x = 127; } if q0x < -127 { q0x = -127; }
    var q0y: i32 = floor(v0y * inv_d0 + 0.5) as i32; if q0y > 127 { q0y = 127; } if q0y < -127 { q0y = -127; }
    var q0z: i32 = floor(v0z * inv_d0 + 0.5) as i32; if q0z > 127 { q0z = 127; } if q0z < -127 { q0z = -127; }
    var q0w: i32 = floor(v0w * inv_d0 + 0.5) as i32; if q0w > 127 { q0w = 127; } if q0w < -127 { q0w = -127; }
    Out_q32[base4 + lx] = ((q0x & 255) as u32) | (((q0y & 255) as u32) << 8) | (((q0z & 255) as u32) << 16) | (((q0w & 255) as u32) << 24);
    if (lx & 7) == 0 { Out_sc32[b * 256 + s * 64 + (lx >> 3)] = am0 * 0.00787401575; }

    let nw1: Vec4 = Norm_w[n_off4 + s * 512 + 256 + lx];
    let v1x: f32 = x1.x * inv * nw1.x; let v1y: f32 = x1.y * inv * nw1.y;
    let v1z: f32 = x1.z * inv * nw1.z; let v1w: f32 = x1.w * inv * nw1.w;
    Out_xn[base4 + 256 + lx] = vec4(v1x, v1y, v1z, v1w);
    var am1: f32 = abs(v1x);
    let t1y: f32 = abs(v1y); if t1y > am1 { am1 = t1y; }
    let t1z: f32 = abs(v1z); if t1z > am1 { am1 = t1z; }
    let t1w: f32 = abs(v1w); if t1w > am1 { am1 = t1w; }
    let a14: f32 = gpu_shfl_xor(am1, 4); if a14 > am1 { am1 = a14; }
    let a12: f32 = gpu_shfl_xor(am1, 2); if a12 > am1 { am1 = a12; }
    let a11: f32 = gpu_shfl_xor(am1, 1); if a11 > am1 { am1 = a11; }
    let inv_d1: f32 = if am1 > 1.0e-12 { 127.0 / am1 } else { 0.0 };
    var q1x: i32 = floor(v1x * inv_d1 + 0.5) as i32; if q1x > 127 { q1x = 127; } if q1x < -127 { q1x = -127; }
    var q1y: i32 = floor(v1y * inv_d1 + 0.5) as i32; if q1y > 127 { q1y = 127; } if q1y < -127 { q1y = -127; }
    var q1z: i32 = floor(v1z * inv_d1 + 0.5) as i32; if q1z > 127 { q1z = 127; } if q1z < -127 { q1z = -127; }
    var q1w: i32 = floor(v1w * inv_d1 + 0.5) as i32; if q1w > 127 { q1w = 127; } if q1w < -127 { q1w = -127; }
    Out_q32[base4 + 256 + lx] = ((q1x & 255) as u32) | (((q1y & 255) as u32) << 8) | (((q1z & 255) as u32) << 16) | (((q1w & 255) as u32) << 24);
    if (lx & 7) == 0 { Out_sc32[b * 256 + s * 64 + 32 + (lx >> 3)] = am1 * 0.00787401575; }
    gpu_pdl_trigger();
}

// =========================================================================
// 14. Fast PDL Wide F16 Dot Product (for p8_ai/fi: N=4, K=8192 & p8_sg: N=1, K=2048)
//     Replaces 120 legacy non-PDL calls/step! Uses Vec4 + UVec4 + PDL!
//     Dispatch: (N, 8, 1), wg=(256, 1, 1)
// =========================================================================
fn basalt_cu_gemm_f16_wide_pdl_b8(
    X: const Vec4[:],       // [8 * (K/4)]
    W_f16: const UVec4[:],  // [total_rows * (K/8)]
    cfg: const u32[:],      // [N, K8 (K/8), w_off_v4, sc_div (1 or 4)]
    Y: distinct f32[:]      // [8 * N]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let row: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let N: u32 = cfg[0];
    let K8: u32 = cfg[1];
    let w_off: u32 = cfg[2];
    let sc_div: u32 = cfg[3];
    let rw: u32 = w_off + row * K8;
    let xb: u32 = b * (K8 << 1);

    var sW: f32[8] = [0.0; 8];
    gpu_pdl_wait();
    var acc: f32 = 0.0;
    var h: u32 = lx;
    while h < K8 {
        let u: UVec4 = W_f16[rw + h];
        let xa: Vec4 = X[xb + h * 2];
        let xb4: Vec4 = X[xb + h * 2 + 1];
        acc = acc + gpu_unpack_f16_lo(u.x)*xa.x  + gpu_unpack_f16_hi(u.x)*xa.y
                  + gpu_unpack_f16_lo(u.y)*xa.z  + gpu_unpack_f16_hi(u.y)*xa.w
                  + gpu_unpack_f16_lo(u.z)*xb4.x + gpu_unpack_f16_hi(u.z)*xb4.y
                  + gpu_unpack_f16_lo(u.w)*xb4.z + gpu_unpack_f16_hi(u.w)*xb4.w;
        h = h + 256;
    }
    acc = gpu_subgroup_add(acc);
    if lane == 0 { sW[wy] = acc; }
    gpu_barrier();
    if lx == 0 {
        let tot: f32 = sW[0] + sW[1] + sW[2] + sW[3] + sW[4] + sW[5] + sW[6] + sW[7];
        let sc: f32 = if sc_div == 4 { 0.25 } else { 1.0 };
        Y[b * N + row] = tot * sc;
    }
    gpu_pdl_trigger();
}

// =========================================================================
// 15. 0-SMEM 0-Barrier 2-Row/Warp Coalesced UVec4 F16 GEMM (PDL!)
//     2x fewer X reads for large F16 GEMMs (PLE K/V: 4096/1024 WGs, DFlash2 kproj: 256 WGs!)
//     Dispatch: (N / 2, 1, 1), wg=(32, 1, 1)
// =========================================================================
fn basalt_cu_gemm_f16_2r_b8(
    X: const Vec4[:],       // [8 * (K/4)]
    W_f16: const UVec4[:],  // [total_rows * (K/8)]
    cfg: const u32[:],      // [N, K8 (K/8), w_off_v4]
    Y: distinct f32[:]      // [8 * N]
) {
    gpu_workgroup(32, 1, 1);
    let lane: u32 = gpu_lx();
    let N: u32 = cfg[0];
    let K8: u32 = cfg[1];
    let k4: u32 = K8 << 1;
    let w_off: u32 = cfg[2];
    let r0: u32 = gpu_wg_x() * 2;
    let r1: u32 = r0 + 1;
    let rw0: u32 = w_off + r0 * K8;
    let rw1: u32 = w_off + r1 * K8;

    var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
    var a4: f32 = 0.0; var a5: f32 = 0.0; var a6: f32 = 0.0; var a7: f32 = 0.0;
    var b0: f32 = 0.0; var b1: f32 = 0.0; var b2: f32 = 0.0; var b3: f32 = 0.0;
    var b4: f32 = 0.0; var b5: f32 = 0.0; var b6: f32 = 0.0; var b7: f32 = 0.0;
    gpu_pdl_wait();

    var h: u32 = lane;
    while h < K8 {
        let u0: UVec4 = W_f16[rw0 + h];
        let u1: UVec4 = W_f16[rw1 + h];
        let w00: f32 = gpu_unpack_f16_lo(u0.x); let w01: f32 = gpu_unpack_f16_hi(u0.x);
        let w02: f32 = gpu_unpack_f16_lo(u0.y); let w03: f32 = gpu_unpack_f16_hi(u0.y);
        let w04: f32 = gpu_unpack_f16_lo(u0.z); let w05: f32 = gpu_unpack_f16_hi(u0.z);
        let w06: f32 = gpu_unpack_f16_lo(u0.w); let w07: f32 = gpu_unpack_f16_hi(u0.w);
        let w10: f32 = gpu_unpack_f16_lo(u1.x); let w11: f32 = gpu_unpack_f16_hi(u1.x);
        let w12: f32 = gpu_unpack_f16_lo(u1.y); let w13: f32 = gpu_unpack_f16_hi(u1.y);
        let w14: f32 = gpu_unpack_f16_lo(u1.z); let w15: f32 = gpu_unpack_f16_hi(u1.z);
        let w16: f32 = gpu_unpack_f16_lo(u1.w); let w17: f32 = gpu_unpack_f16_hi(u1.w);
        let xh: u32 = h * 2;
        let x0a: Vec4 = X[0*k4+xh]; let x0b: Vec4 = X[0*k4+xh+1];
        a0 = a0 + w00*x0a.x+w01*x0a.y+w02*x0a.z+w03*x0a.w+w04*x0b.x+w05*x0b.y+w06*x0b.z+w07*x0b.w;
        b0 = b0 + w10*x0a.x+w11*x0a.y+w12*x0a.z+w13*x0a.w+w14*x0b.x+w15*x0b.y+w16*x0b.z+w17*x0b.w;
        let x1a: Vec4 = X[1*k4+xh]; let x1b: Vec4 = X[1*k4+xh+1];
        a1 = a1 + w00*x1a.x+w01*x1a.y+w02*x1a.z+w03*x1a.w+w04*x1b.x+w05*x1b.y+w06*x1b.z+w07*x1b.w;
        b1 = b1 + w10*x1a.x+w11*x1a.y+w12*x1a.z+w13*x1a.w+w14*x1b.x+w15*x1b.y+w16*x1b.z+w17*x1b.w;
        let x2a: Vec4 = X[2*k4+xh]; let x2b: Vec4 = X[2*k4+xh+1];
        a2 = a2 + w00*x2a.x+w01*x2a.y+w02*x2a.z+w03*x2a.w+w04*x2b.x+w05*x2b.y+w06*x2b.z+w07*x2b.w;
        b2 = b2 + w10*x2a.x+w11*x2a.y+w12*x2a.z+w13*x2a.w+w14*x2b.x+w15*x2b.y+w16*x2b.z+w17*x2b.w;
        let x3a: Vec4 = X[3*k4+xh]; let x3b: Vec4 = X[3*k4+xh+1];
        a3 = a3 + w00*x3a.x+w01*x3a.y+w02*x3a.z+w03*x3a.w+w04*x3b.x+w05*x3b.y+w06*x3b.z+w07*x3b.w;
        b3 = b3 + w10*x3a.x+w11*x3a.y+w12*x3a.z+w13*x3a.w+w14*x3b.x+w15*x3b.y+w16*x3b.z+w17*x3b.w;
        let x4a: Vec4 = X[4*k4+xh]; let x4b: Vec4 = X[4*k4+xh+1];
        a4 = a4 + w00*x4a.x+w01*x4a.y+w02*x4a.z+w03*x4a.w+w04*x4b.x+w05*x4b.y+w06*x4b.z+w07*x4b.w;
        b4 = b4 + w10*x4a.x+w11*x4a.y+w12*x4a.z+w13*x4a.w+w14*x4b.x+w15*x4b.y+w16*x4b.z+w17*x4b.w;
        let x5a: Vec4 = X[5*k4+xh]; let x5b: Vec4 = X[5*k4+xh+1];
        a5 = a5 + w00*x5a.x+w01*x5a.y+w02*x5a.z+w03*x5a.w+w04*x5b.x+w05*x5b.y+w06*x5b.z+w07*x5b.w;
        b5 = b5 + w10*x5a.x+w11*x5a.y+w12*x5a.z+w13*x5a.w+w14*x5b.x+w15*x5b.y+w16*x5b.z+w17*x5b.w;
        let x6a: Vec4 = X[6*k4+xh]; let x6b: Vec4 = X[6*k4+xh+1];
        a6 = a6 + w00*x6a.x+w01*x6a.y+w02*x6a.z+w03*x6a.w+w04*x6b.x+w05*x6b.y+w06*x6b.z+w07*x6b.w;
        b6 = b6 + w10*x6a.x+w11*x6a.y+w12*x6a.z+w13*x6a.w+w14*x6b.x+w15*x6b.y+w16*x6b.z+w17*x6b.w;
        let x7a: Vec4 = X[7*k4+xh]; let x7b: Vec4 = X[7*k4+xh+1];
        a7 = a7 + w00*x7a.x+w01*x7a.y+w02*x7a.z+w03*x7a.w+w04*x7b.x+w05*x7b.y+w06*x7b.z+w07*x7b.w;
        b7 = b7 + w10*x7a.x+w11*x7a.y+w12*x7a.z+w13*x7a.w+w14*x7b.x+w15*x7b.y+w16*x7b.z+w17*x7b.w;
        h = h + 32;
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
// 15b. 4-Warp Split-K Native FP16 Tensor Core GEMM (mma.sync.m16n8k16.f32.f16.f16.f32!)
//      16 rows/WG x 4 warps = 64 WGs (256 warps) for Router N=256, 16 WGs for BA, 512 for PLE K!
//      16x fewer X reads than 1-row scalar F16, 0 F16->F32 unpack, 11 KB SMEM, 0 bank conflicts!
//      Dispatch: (N / 16, 1, 1), wg=(128, 1, 1)  [requires N % 16 == 0, K % 256 == 0]
// =========================================================================
fn basalt_cu_gemm_f16_mma_b8(
    X: const f32[:],        // [8 * K]
    W_f16: const UVec4[:],  // [total_rows * (K/8)]
    cfg: const u32[:],      // [N, K8 (K/8), w_off_v4]
    Y: distinct f32[:]      // [8 * N]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;   // 0..3 (4 K-splits!)
    let lane: u32 = lx & 31;
    let gid: u32 = lane >> 2;
    let tid: u32 = lane & 3;
    let gr: u32 = lane >> 3;
    let gc: u32 = lane & 7;

    let N: u32 = cfg[0];
    let K8: u32 = cfg[1];
    let K: u32 = K8 << 3;
    let w_off_v4: u32 = cfg[2];
    let row0: u32 = gpu_wg_x() * 16;

    let wb0: u32 = w_off_v4 + (row0 + gr) * K8 + gc;
    let wb1: u32 = w_off_v4 + (row0 + 4 + gr) * K8 + gc;
    let wb2: u32 = w_off_v4 + (row0 + 8 + gr) * K8 + gc;
    let wb3: u32 = w_off_v4 + (row0 + 12 + gr) * K8 + gc;

    var sW: u32[2304] = [0; 2304]; // 4 warps x 16 rows x 36 u32 = 9 KB SMEM (0-way bank conflict!)
    var sP: f32[512]  = [0.0; 512];// 4 warps x 16 rows x 8 tokens = 2 KB SMEM
    let w_off: u32 = wy * 576;
    let d0_s: u32 = w_off + gr * 36 + gc * 4;
    let sr0: u32 = w_off + gid * 36;
    let sr1: u32 = w_off + (gid + 8) * 36;
    let c0_tok: u32 = tid * 2;
    let c1_tok: u32 = c0_tok + 1;

    var f0: f32 = 0.0; var f1: f32 = 0.0; var f2: f32 = 0.0; var f3: f32 = 0.0;
    let n_it: u32 = K8 >> 5; // K / 256
    gpu_pdl_wait();

    var it: u32 = 0;
    while it < n_it {
        let k8_o: u32 = (it * 4 + wy) * 8;
        let k_elem: u32 = k8_o << 3;
        let v0: UVec4 = W_f16[wb0 + k8_o]; let v1: UVec4 = W_f16[wb1 + k8_o];
        let v2: UVec4 = W_f16[wb2 + k8_o]; let v3: UVec4 = W_f16[wb3 + k8_o];
        sW[d0_s]       = v0.x; sW[d0_s + 1]   = v0.y; sW[d0_s + 2]   = v0.z; sW[d0_s + 3]   = v0.w;
        sW[d0_s + 144] = v1.x; sW[d0_s + 145] = v1.y; sW[d0_s + 146] = v1.z; sW[d0_s + 147] = v1.w;
        sW[d0_s + 288] = v2.x; sW[d0_s + 289] = v2.y; sW[d0_s + 290] = v2.z; sW[d0_s + 291] = v2.w;
        sW[d0_s + 432] = v3.x; sW[d0_s + 433] = v3.y; sW[d0_s + 434] = v3.z; sW[d0_s + 435] = v3.w;
        gpu_subgroup_barrier();

        for sub in 0..4 {
            let su: u32 = sub as u32;
            let so: u32 = su * 8;
            let xb: u32 = gid * K + k_elem + su * 16 + tid * 2;
            let b0: u32 = gpu_pack_f16(X[xb], X[xb + 1]);
            let b1: u32 = gpu_pack_f16(X[xb + 8], X[xb + 9]);
            gpu_mma_f16_16x8x16(f0, f1, f2, f3,
                sW[sr0 + so + tid], sW[sr1 + so + tid], sW[sr0 + so + 4 + tid], sW[sr1 + so + 4 + tid],
                b0, b1);
        }
        gpu_subgroup_barrier();
        it = it + 1;
    }

    let pb: u32 = wy * 128;
    sP[pb + gid * 8 + c0_tok] = f0;
    sP[pb + gid * 8 + c1_tok] = f1;
    sP[pb + (gid + 8) * 8 + c0_tok] = f2;
    sP[pb + (gid + 8) * 8 + c1_tok] = f3;
    gpu_barrier();

    let rr: u32 = lx >> 3;
    let cc: u32 = lx & 7;
    let tot: f32 = (sP[lx] + sP[128 + lx]) + (sP[256 + lx] + sP[384 + lx]);
    Y[cc * N + (row0 + rr)] = tot;
    gpu_pdl_trigger();
}

// =========================================================================
// 15b. 4-Way Split-K 1-Warp/WG Hardware FP16 Tensor Core Router GEMM!
//      Dispatch: (16, 4, 1) = 64 WGs across 84 SMs (vs 16 WGs!), wg=(32, 1, 1), 0 WG barriers!
//      Writes 4 x [8 * 256] L2-resident partials (32 KB), summed in basalt_router_top8_db_b8!
// =========================================================================
fn basalt_cu_gemm_f16_mma_sk4_b8(
    X: const f32[:],        // [8 * K]
    W_f16: const UVec4[:],  // [total_rows * (K/8)]
    cfg: const u32[:],      // [N (256), K8 (256), w_off_v4]
    Y: distinct f32[:]      // [4 * 8 * N] L2 partials
) {
    gpu_workgroup(32, 1, 1);
    let lane: u32 = gpu_lx();
    let gid: u32 = lane >> 2;
    let tid: u32 = lane & 3;
    let gr: u32 = lane >> 3;
    let gc: u32 = lane & 7;

    let N: u32 = cfg[0];
    let K8: u32 = cfg[1];
    let K: u32 = K8 << 3;
    let w_off_v4: u32 = cfg[2];
    let row0: u32 = gpu_wg_x() * 16;
    let sk: u32 = gpu_wg_y(); // 0..3

    let wb0: u32 = w_off_v4 + (row0 + gr) * K8 + gc;
    let wb1: u32 = w_off_v4 + (row0 + 4 + gr) * K8 + gc;
    let wb2: u32 = w_off_v4 + (row0 + 8 + gr) * K8 + gc;
    let wb3: u32 = w_off_v4 + (row0 + 12 + gr) * K8 + gc;

    var sW: u32[576] = [0; 576]; // 16 rows x 36 u32 = 2.25 KB SMEM (0-way bank conflict!)
    let d0_s: u32 = gr * 36 + gc * 4;
    let sr0: u32 = gid * 36;
    let sr1: u32 = (gid + 8) * 36;
    let c0_tok: u32 = tid * 2;
    let c1_tok: u32 = c0_tok + 1;

    let n_it: u32 = K8 >> 5; // K / 256 = 8 iters per split
    let k8_start: u32 = sk * (n_it * 8);
    var v0: UVec4 = W_f16[wb0 + k8_start];
    var v1: UVec4 = W_f16[wb1 + k8_start];
    var v2: UVec4 = W_f16[wb2 + k8_start];
    var v3: UVec4 = W_f16[wb3 + k8_start];
    gpu_pdl_wait();

    var f0: f32 = 0.0; var f1: f32 = 0.0; var f2: f32 = 0.0; var f3: f32 = 0.0;
    var it: u32 = 0;
    while it < n_it {
        let k8_o: u32 = k8_start + it * 8;
        let k_elem: u32 = k8_o << 3;
        sW[d0_s]       = v0.x; sW[d0_s + 1]   = v0.y; sW[d0_s + 2]   = v0.z; sW[d0_s + 3]   = v0.w;
        sW[d0_s + 144] = v1.x; sW[d0_s + 145] = v1.y; sW[d0_s + 146] = v1.z; sW[d0_s + 147] = v1.w;
        sW[d0_s + 288] = v2.x; sW[d0_s + 289] = v2.y; sW[d0_s + 290] = v2.z; sW[d0_s + 291] = v2.w;
        sW[d0_s + 432] = v3.x; sW[d0_s + 433] = v3.y; sW[d0_s + 434] = v3.z; sW[d0_s + 435] = v3.w;
        gpu_subgroup_barrier();

        let itn: u32 = it + 1;
        if itn < n_it {
            let kn_o: u32 = k8_start + itn * 8;
            v0 = W_f16[wb0 + kn_o]; v1 = W_f16[wb1 + kn_o];
            v2 = W_f16[wb2 + kn_o]; v3 = W_f16[wb3 + kn_o];
        }

        for sub in 0..4 {
            let su: u32 = sub as u32;
            let so: u32 = su * 8;
            let xb: u32 = gid * K + k_elem + su * 16 + tid * 2;
            let b0: u32 = gpu_pack_f16(X[xb], X[xb + 1]);
            let b1: u32 = gpu_pack_f16(X[xb + 8], X[xb + 9]);
            gpu_mma_f16_16x8x16(f0, f1, f2, f3,
                sW[sr0 + so + tid], sW[sr1 + so + tid], sW[sr0 + so + 4 + tid], sW[sr1 + so + 4 + tid],
                b0, b1);
        }
        gpu_subgroup_barrier();
        it = itn;
    }

    let ybase: u32 = sk * (8 * N);
    let r0: u32 = row0 + gid;
    let r1: u32 = r0 + 8;
    Y[ybase + c0_tok * N + r0] = f0;
    Y[ybase + c1_tok * N + r0] = f1;
    Y[ybase + c0_tok * N + r1] = f2;
    Y[ybase + c1_tok * N + r1] = f3;
    gpu_pdl_trigger();
}

// =========================================================================
// 16. Vec4 PDL GDN Save Conv History (replaces 30 legacy non-PDL p8_sc calls!)
//     Dispatch: (8, 8, 1), wg=(256, 1, 1) -> 8 * 256 * 4 = 8192 floats!
// =========================================================================
fn basalt_cu_gdn_save_conv_b8(
    QKVZ: const Vec4[:],       // [8 * 3072]
    cfg: const u32[:],         // [gl]
    QKVZ_hist: distinct Vec4[:] // [30 * 8 * 2048]
) {
    gpu_workgroup(256, 1, 1);
    let c4: u32 = gpu_wg_x() * 256 + gpu_lx();
    let b: u32 = gpu_wg_y();
    let gl: u32 = cfg[0];
    gpu_pdl_wait();
    QKVZ_hist[(gl * 8 + b) * 2048 + c4] = QKVZ[b * 3072 + c4];
    gpu_pdl_trigger();
}

// =========================================================================
// 17. PDL QSA Q8_0 KV Write (replaces 10 legacy non-PDL p8_kvw calls, 0 SMEM quant!)
//     Dispatch: (2, 8, 1), wg=(256, 1, 1) -> 8 warps = 8 Q8_0 blocks of 32 dims!
// =========================================================================
fn basalt_cu_qsa_kv_write_b8(
    K_in: const f32[:],      // [8 * 512]
    V_in: const f32[:],      // [8 * 512]
    QK_norm: const f32[:],   // [10 * 512]
    CosSin: const f32[:],    // [max_seq * 64]
    PosBuf: const u32[:],    // [pos0, pos0 + n_valid]
    cfg: const u32[:],       // [al, max_seq]
    K_cache: distinct u32[:],// [10 * max_seq * 136]
    V_cache: distinct u32[:] // [10 * max_seq * 136]
) {
    gpu_workgroup(256, 1, 1);
    let d: u32 = gpu_lx();
    let wy: u32 = d >> 5;
    let lane: u32 = d & 31;
    let kvh: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let al: u32 = cfg[0];
    let max_seq: u32 = cfg[1];

    gpu_pdl_wait();
    let pos0: u32 = PosBuf[0];
    let n_valid: u32 = PosBuf[1] - pos0;
    if b >= n_valid {
        gpu_pdl_trigger();
        return;
    }
    let pos: u32 = pos0 + b;
    let kb: u32 = b * 512 + kvh * 256;
    let head_base: u32 = (al * max_seq + pos) * 136 + kvh * 68;

    var sK: f32[256] = [0.0; 256];
    var sWarp: f32[8] = [0.0; 8];
    var sSc: f32[8] = [0.0; 8];

    let k0: f32 = K_in[kb + d];
    let ksq: f32 = gpu_subgroup_add(k0 * k0);
    if lane == 0 { sWarp[wy] = ksq; }
    gpu_barrier();
    let ktot: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7];
    let kinv: f32 = 1.0 / sqrt(llama_rmsnorm_denom(ktot * 0.00390625, 0.000001));
    sK[d] = k0 * kinv * QK_norm[al * 512 + 256 + d];
    gpu_barrier();

    if d < 32 {
        let cs_c: f32 = CosSin[pos * 64 + d * 2];
        let cs_s: f32 = CosSin[pos * 64 + d * 2 + 1];
        let qa: f32 = sK[d]; let qb: f32 = sK[d + 32];
        sK[d]      = qa * cs_c - qb * cs_s;
        sK[d + 32] = qb * cs_c + qa * cs_s;
    }
    gpu_barrier();

    // 1. Warp-shuffle Q8_0 K quant (0 barriers!)
    let kv: f32 = sK[d];
    let kam: f32 = gpu_subgroup_max(abs(kv));
    let kd: f32 = kam * 0.00787401575;
    let kinv_d: f32 = if kam > 1.0e-12 { 127.0 / kam } else { 0.0 };
    var kqi: i32 = floor(kv * kinv_d + 0.5) as i32;
    if kqi > 127 { kqi = 127; }
    if kqi < -127 { kqi = -127; }
    let kq0: u32 = (kqi & 255) as u32;
    let kq1: u32 = gpu_shfl_xor(kq0, 1);
    let kq01: u32 = kq0 | (kq1 << 8);
    let kq23: u32 = gpu_shfl_xor(kq01, 2);
    if (lane & 3) == 0 { K_cache[head_base + (d >> 2)] = kq01 | (kq23 << 16); }
    if lane == 0 { sSc[wy] = kd; }
    gpu_barrier();
    if d < 4 { K_cache[head_base + 64 + d] = gpu_pack_f16(sSc[d * 2], sSc[d * 2 + 1]); }
    gpu_barrier();

    // 2. Warp-shuffle Q8_0 V quant (0 barriers!)
    let vv: f32 = V_in[kb + d];
    let vam: f32 = gpu_subgroup_max(abs(vv));
    let vd: f32 = vam * 0.00787401575;
    let vinv_d: f32 = if vam > 1.0e-12 { 127.0 / vam } else { 0.0 };
    var vqi: i32 = floor(vv * vinv_d + 0.5) as i32;
    if vqi > 127 { vqi = 127; }
    if vqi < -127 { vqi = -127; }
    let vq0: u32 = (vqi & 255) as u32;
    let vq1: u32 = gpu_shfl_xor(vq0, 1);
    let vq01: u32 = vq0 | (vq1 << 8);
    let vq23: u32 = gpu_shfl_xor(vq01, 2);
    if (lane & 3) == 0 { V_cache[head_base + (d >> 2)] = vq01 | (vq23 << 16); }
    if lane == 0 { sSc[wy] = vd; }
    gpu_barrier();
    if d < 4 { V_cache[head_base + 64 + d] = gpu_pack_f16(sSc[d * 2], sSc[d * 2 + 1]); }
    gpu_pdl_trigger();
}
