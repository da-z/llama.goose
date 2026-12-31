// llama.goose: Native Blackwell sm_120a FP4 Tensor Core (OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X) B=8 MoE for Qwen4 35B-A3B.
// Pure Goose -> CUDA PTX: 4 warps/WG, 0 bytes SMEM, 0 barriers, 46-58 regs, 0 spill!

// 1. Hardware FP32 -> NVFP4 Superblock Quantizer (1 warp = 1 superblock of 64 elements = 4 x 16-elem UE4M3 blocks).
//    Dispatch: (n_sb_per_row, rows, 1), wg=(32, 1, 1)
fn basalt_quant_nvfp4_b8(
    X_f32: const f32[:],
    cfg: const u32[:],
    X_nv: distinct u32[:]
) {
    gpu_workgroup(32, 1, 1);
    let lx: u32 = gpu_lx();
    let sb: u32 = gpu_wg_x();
    let row: u32 = gpu_wg_y();
    let n_sb: u32 = cfg[0];

    let sub: u32 = lx >> 3; // 0..3 (each sub-block = 8 threads = 16 floats)
    let t: u32 = lx & 7;
    let xbase: u32 = (row * n_sb + sb) * 64 + sub * 16 + t;
    let v0: f32 = X_f32[xbase];
    let v1: f32 = X_f32[xbase + 8];
    let a0: f32 = abs(v0);
    let a1: f32 = abs(v1);
    let my_max: f32 = if a0 > a1 { a0 } else { a1 };

    var sM: f32[32] = [0.0; 32];
    var sB: u32[32] = [0; 32];
    var sS: u32[4] = [0; 4];

    sM[lx] = my_max;
    gpu_subgroup_barrier();

    let sub0: u32 = sub * 8;
    var amax: f32 = sM[sub0];
    if sM[sub0 + 1] > amax { amax = sM[sub0 + 1]; }
    if sM[sub0 + 2] > amax { amax = sM[sub0 + 2]; }
    if sM[sub0 + 3] > amax { amax = sM[sub0 + 3]; }
    if sM[sub0 + 4] > amax { amax = sM[sub0 + 4]; }
    if sM[sub0 + 5] > amax { amax = sM[sub0 + 5]; }
    if sM[sub0 + 6] > amax { amax = sM[sub0 + 6]; }
    if sM[sub0 + 7] > amax { amax = sM[sub0 + 7]; }

    let s_u8: u32 = gpu_f32_to_ue4m3(amax * 0.16666667);
    let s_f: f32 = gpu_ue4m3_to_f32(s_u8);
    let rcp: f32 = if s_f > 0.0 { 1.0 / s_f } else { 0.0 };
    if t == 0 { sS[sub] = s_u8; }

    sB[lx] = gpu_f32x2_to_e2m1x2(v1 * rcp, v0 * rcp);
    gpu_subgroup_barrier();

    let obase: u32 = (row * n_sb + sb) * 9;
    if lx == 0 {
        X_nv[obase] = sS[0] | (sS[1] << 8) | (sS[2] << 16) | (sS[3] << 24);
    }
    if lx < 8 {
        let bi: u32 = lx * 4;
        X_nv[obase + 1 + lx] = sB[bi] | (sB[bi + 1] << 8) | (sB[bi + 2] << 16) | (sB[bi + 3] << 24);
    }
}

// 2. Native Blackwell OMMA.SF.16864 Fused Gate + Up + SiLU (B=8, K=2048, N=512):
//    4 warps/WG = 64 output rows/WG -> Dispatch (8, 64, 1) (0 SMEM, 0 barriers, 100% occupancy!)
fn basalt_moe_fp4_gu_b8(
    X_nv: const u32[:],       // [8 * 288] pre-quantized NVFP4 tokens
    Plan_eid: const u32[:],   // [G]
    Plan_cnt: const u32[:],   // [G]
    Plan_ts: const u32[:],    // [G * 8]
    Plan_n: const u32[:],     // [1]
    SlotMap: const u32[:],    // [L * 256]
    Exp0: const u32[:],
    Exp1: const u32[:],
    Exp2: const u32[:],
    Exp3: const u32[:],
    Exp4: const u32[:],
    Exp5: const u32[:],
    UE4M3Lut: const f32[:],   // unused (kept for ABI compat)
    cfg: const u32[:],        // [layer, blob_v4, up_off_v4, tail_off_v4]
    Y_mid: distinct f32[:]    // [64 * 512] fused SiLU(Gate) * Up
) {
    gpu_workgroup(128, 1, 1);
    let g: u32 = gpu_wg_y();
    if g >= Plan_n[0] { return; }

    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let gid: u32 = lane >> 2;
    let tid: u32 = lane & 3;

    let cnt: u32 = Plan_cnt[g];
    let ts_gid: u32 = if gid < cnt { Plan_ts[g * 8 + gid] } else { Plan_ts[g * 8] };
    let tok_b: u32 = (ts_gid >> 3) * 288;

    let l: u32 = cfg[0];
    let blob_u32: u32 = cfg[1] << 2;
    let up_off: u32 = cfg[2] << 2;
    let tail_off: u32 = cfg[3] << 2;

    let eid: u32 = Plan_eid[g];
    let entry: u32 = SlotMap[l * 256 + eid];
    let bank: u32 = entry >> 16;
    let lslot: u32 = entry & 65535;
    let ebase: u32 = lslot * blob_u32;
    let tb: u32 = ebase + tail_off;

    let row0: u32 = gpu_wg_x() * 64 + wy * 16;
    let r0_base: u32 = ebase + (row0 + gid) * 288;
    let r1_base: u32 = ebase + (row0 + gid + 8) * 288;

    var sg_u: u32 = 0; var su_u: u32 = 0;
    if bank == 0 { sg_u = Exp0[tb]; su_u = Exp0[tb + 1]; }
    else if bank == 1 { sg_u = Exp1[tb]; su_u = Exp1[tb + 1]; }
    else if bank == 2 { sg_u = Exp2[tb]; su_u = Exp2[tb + 1]; }
    else if bank == 3 { sg_u = Exp3[tb]; su_u = Exp3[tb + 1]; }
    else if bank == 4 { sg_u = Exp4[tb]; su_u = Exp4[tb + 1]; }
    else { sg_u = Exp5[tb]; su_u = Exp5[tb + 1]; }
    let sg: f32 = uintBitsToFloat(sg_u);
    let su: f32 = uintBitsToFloat(su_u);

    var g0: f32 = 0.0; var g1: f32 = 0.0; var g2: f32 = 0.0; var g3: f32 = 0.0;
    var u0: f32 = 0.0; var u1: f32 = 0.0; var u2: f32 = 0.0; var u3: f32 = 0.0;

    var sb: u32 = 0;
    while sb < 32 {
        let sbo: u32 = sb * 9;
        let xb: u32 = tok_b + sbo;
        let b0: u32 = X_nv[xb + 1 + tid];
        let b1: u32 = X_nv[xb + 5 + tid];
        let sb_sc: u32 = if tid == 0 { X_nv[xb] } else { 0 };

        let gr0: u32 = r0_base + sbo;
        let gr1: u32 = r1_base + sbo;
        let ur0: u32 = gr0 + up_off;
        let ur1: u32 = gr1 + up_off;

        var ga0: u32 = 0; var ga1: u32 = 0; var ga2: u32 = 0; var ga3: u32 = 0; var gsa: u32 = 0;
        var ua0: u32 = 0; var ua1: u32 = 0; var ua2: u32 = 0; var ua3: u32 = 0; var usa: u32 = 0;
        if bank == 0 {
            ga0 = Exp0[gr0 + 1 + tid]; ga1 = Exp0[gr1 + 1 + tid]; ga2 = Exp0[gr0 + 5 + tid]; ga3 = Exp0[gr1 + 5 + tid];
            gsa = if tid == 0 { Exp0[gr0] } else if tid == 1 { Exp0[gr1] } else { 0 };
            ua0 = Exp0[ur0 + 1 + tid]; ua1 = Exp0[ur1 + 1 + tid]; ua2 = Exp0[ur0 + 5 + tid]; ua3 = Exp0[ur1 + 5 + tid];
            usa = if tid == 0 { Exp0[ur0] } else if tid == 1 { Exp0[ur1] } else { 0 };
        } else if bank == 1 {
            ga0 = Exp1[gr0 + 1 + tid]; ga1 = Exp1[gr1 + 1 + tid]; ga2 = Exp1[gr0 + 5 + tid]; ga3 = Exp1[gr1 + 5 + tid];
            gsa = if tid == 0 { Exp1[gr0] } else if tid == 1 { Exp1[gr1] } else { 0 };
            ua0 = Exp1[ur0 + 1 + tid]; ua1 = Exp1[ur1 + 1 + tid]; ua2 = Exp1[ur0 + 5 + tid]; ua3 = Exp1[ur1 + 5 + tid];
            usa = if tid == 0 { Exp1[ur0] } else if tid == 1 { Exp1[ur1] } else { 0 };
        } else if bank == 2 {
            ga0 = Exp2[gr0 + 1 + tid]; ga1 = Exp2[gr1 + 1 + tid]; ga2 = Exp2[gr0 + 5 + tid]; ga3 = Exp2[gr1 + 5 + tid];
            gsa = if tid == 0 { Exp2[gr0] } else if tid == 1 { Exp2[gr1] } else { 0 };
            ua0 = Exp2[ur0 + 1 + tid]; ua1 = Exp2[ur1 + 1 + tid]; ua2 = Exp2[ur0 + 5 + tid]; ua3 = Exp2[ur1 + 5 + tid];
            usa = if tid == 0 { Exp2[ur0] } else if tid == 1 { Exp2[ur1] } else { 0 };
        } else if bank == 3 {
            ga0 = Exp3[gr0 + 1 + tid]; ga1 = Exp3[gr1 + 1 + tid]; ga2 = Exp3[gr0 + 5 + tid]; ga3 = Exp3[gr1 + 5 + tid];
            gsa = if tid == 0 { Exp3[gr0] } else if tid == 1 { Exp3[gr1] } else { 0 };
            ua0 = Exp3[ur0 + 1 + tid]; ua1 = Exp3[ur1 + 1 + tid]; ua2 = Exp3[ur0 + 5 + tid]; ua3 = Exp3[ur1 + 5 + tid];
            usa = if tid == 0 { Exp3[ur0] } else if tid == 1 { Exp3[ur1] } else { 0 };
        } else if bank == 4 {
            ga0 = Exp4[gr0 + 1 + tid]; ga1 = Exp4[gr1 + 1 + tid]; ga2 = Exp4[gr0 + 5 + tid]; ga3 = Exp4[gr1 + 5 + tid];
            gsa = if tid == 0 { Exp4[gr0] } else if tid == 1 { Exp4[gr1] } else { 0 };
            ua0 = Exp4[ur0 + 1 + tid]; ua1 = Exp4[ur1 + 1 + tid]; ua2 = Exp4[ur0 + 5 + tid]; ua3 = Exp4[ur1 + 5 + tid];
            usa = if tid == 0 { Exp4[ur0] } else if tid == 1 { Exp4[ur1] } else { 0 };
        } else {
            ga0 = Exp5[gr0 + 1 + tid]; ga1 = Exp5[gr1 + 1 + tid]; ga2 = Exp5[gr0 + 5 + tid]; ga3 = Exp5[gr1 + 5 + tid];
            gsa = if tid == 0 { Exp5[gr0] } else if tid == 1 { Exp5[gr1] } else { 0 };
            ua0 = Exp5[ur0 + 1 + tid]; ua1 = Exp5[ur1 + 1 + tid]; ua2 = Exp5[ur0 + 5 + tid]; ua3 = Exp5[ur1 + 5 + tid];
            usa = if tid == 0 { Exp5[ur0] } else if tid == 1 { Exp5[ur1] } else { 0 };
        }

        gpu_mma_nvfp4_16x8x64(g0, g1, g2, g3, ga0, ga1, ga2, ga3, b0, b1, gsa, sb_sc);
        gpu_mma_nvfp4_16x8x64(u0, u1, u2, u3, ua0, ua1, ua2, ua3, b0, b1, usa, sb_sc);
        sb = sb + 1;
    }

    let c0: u32 = tid * 2;
    let c1: u32 = c0 + 1;
    let r0: u32 = row0 + gid;
    let r1: u32 = r0 + 8;
    if c0 < cnt {
        let ts0: u32 = Plan_ts[g * 8 + c0];
        let gv0: f32 = g0 * sg;
        let gv2: f32 = g2 * sg;
        Y_mid[ts0 * 512 + r0] = (gv0 / (1.0 + exp(0.0 - gv0))) * (u0 * su);
        Y_mid[ts0 * 512 + r1] = (gv2 / (1.0 + exp(0.0 - gv2))) * (u2 * su);
    }
    if c1 < cnt {
        let ts1: u32 = Plan_ts[g * 8 + c1];
        let gv1: f32 = g1 * sg;
        let gv3: f32 = g3 * sg;
        Y_mid[ts1 * 512 + r0] = (gv1 / (1.0 + exp(0.0 - gv1))) * (u1 * su);
        Y_mid[ts1 * 512 + r1] = (gv3 / (1.0 + exp(0.0 - gv3))) * (u3 * su);
    }
}

// 3. Native Blackwell OMMA.SF.16864 Down Projection (B=8, K=512, N=2048):
//    4 warps/WG = 64 output rows/WG -> Dispatch (32, 64, 1), 8 K-superblocks!
fn basalt_moe_fp4_dn_b8(
    Y_nv: const u32[:],       // [64 * 72] pre-quantized NVFP4 Y_mid
    TopW: const f32[:],       // [64]
    Plan_eid: const u32[:],   // [G]
    Plan_cnt: const u32[:],   // [G]
    Plan_ts: const u32[:],    // [G * 8]
    Plan_n: const u32[:],     // [1]
    SlotMap: const u32[:],    // [L * 256]
    Exp0: const u32[:],
    Exp1: const u32[:],
    Exp2: const u32[:],
    Exp3: const u32[:],
    Exp4: const u32[:],
    Exp5: const u32[:],
    UE4M3Lut: const f32[:],   // unused (kept for ABI compat)
    cfg: const u32[:],        // [layer, blob_v4, dn_off_v4, tail_off_v4]
    Y_dn: distinct f32[:]     // [64 * 2048]
) {
    gpu_workgroup(128, 1, 1);
    let g: u32 = gpu_wg_y();
    if g >= Plan_n[0] { return; }

    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let gid: u32 = lane >> 2;
    let tid: u32 = lane & 3;

    let cnt: u32 = Plan_cnt[g];
    let ts_gid: u32 = if gid < cnt { Plan_ts[g * 8 + gid] } else { Plan_ts[g * 8] };
    let y_base: u32 = ts_gid * 72;

    let l: u32 = cfg[0];
    let blob_u32: u32 = cfg[1] << 2;
    let dn_off: u32 = cfg[2] << 2;
    let tail_off: u32 = cfg[3] << 2;

    let eid: u32 = Plan_eid[g];
    let entry: u32 = SlotMap[l * 256 + eid];
    let bank: u32 = entry >> 16;
    let lslot: u32 = entry & 65535;
    let ebase: u32 = lslot * blob_u32;
    let tb: u32 = ebase + tail_off;

    let row0: u32 = gpu_wg_x() * 64 + wy * 16;
    let r0_base: u32 = ebase + dn_off + (row0 + gid) * 72;
    let r1_base: u32 = ebase + dn_off + (row0 + gid + 8) * 72;

    var sd_u: u32 = 0;
    if bank == 0 { sd_u = Exp0[tb + 2]; }
    else if bank == 1 { sd_u = Exp1[tb + 2]; }
    else if bank == 2 { sd_u = Exp2[tb + 2]; }
    else if bank == 3 { sd_u = Exp3[tb + 2]; }
    else if bank == 4 { sd_u = Exp4[tb + 2]; }
    else { sd_u = Exp5[tb + 2]; }
    let sd: f32 = uintBitsToFloat(sd_u);

    var d0: f32 = 0.0; var d1: f32 = 0.0; var d2: f32 = 0.0; var d3: f32 = 0.0;

    var sb: u32 = 0;
    while sb < 8 {
        let sbo: u32 = sb * 9;
        let yb: u32 = y_base + sbo;
        let b0: u32 = Y_nv[yb + 1 + tid];
        let b1: u32 = Y_nv[yb + 5 + tid];
        let sb_sc: u32 = if tid == 0 { Y_nv[yb] } else { 0 };

        let dr0: u32 = r0_base + sbo;
        let dr1: u32 = r1_base + sbo;

        var a0: u32 = 0; var a1: u32 = 0; var a2: u32 = 0; var a3: u32 = 0; var sa: u32 = 0;
        if bank == 0 {
            a0 = Exp0[dr0 + 1 + tid]; a1 = Exp0[dr1 + 1 + tid]; a2 = Exp0[dr0 + 5 + tid]; a3 = Exp0[dr1 + 5 + tid];
            sa = if tid == 0 { Exp0[dr0] } else if tid == 1 { Exp0[dr1] } else { 0 };
        } else if bank == 1 {
            a0 = Exp1[dr0 + 1 + tid]; a1 = Exp1[dr1 + 1 + tid]; a2 = Exp1[dr0 + 5 + tid]; a3 = Exp1[dr1 + 5 + tid];
            sa = if tid == 0 { Exp1[dr0] } else if tid == 1 { Exp1[dr1] } else { 0 };
        } else if bank == 2 {
            a0 = Exp2[dr0 + 1 + tid]; a1 = Exp2[dr1 + 1 + tid]; a2 = Exp2[dr0 + 5 + tid]; a3 = Exp2[dr1 + 5 + tid];
            sa = if tid == 0 { Exp2[dr0] } else if tid == 1 { Exp2[dr1] } else { 0 };
        } else if bank == 3 {
            a0 = Exp3[dr0 + 1 + tid]; a1 = Exp3[dr1 + 1 + tid]; a2 = Exp3[dr0 + 5 + tid]; a3 = Exp3[dr1 + 5 + tid];
            sa = if tid == 0 { Exp3[dr0] } else if tid == 1 { Exp3[dr1] } else { 0 };
        } else if bank == 4 {
            a0 = Exp4[dr0 + 1 + tid]; a1 = Exp4[dr1 + 1 + tid]; a2 = Exp4[dr0 + 5 + tid]; a3 = Exp4[dr1 + 5 + tid];
            sa = if tid == 0 { Exp4[dr0] } else if tid == 1 { Exp4[dr1] } else { 0 };
        } else {
            a0 = Exp5[dr0 + 1 + tid]; a1 = Exp5[dr1 + 1 + tid]; a2 = Exp5[dr0 + 5 + tid]; a3 = Exp5[dr1 + 5 + tid];
            sa = if tid == 0 { Exp5[dr0] } else if tid == 1 { Exp5[dr1] } else { 0 };
        }

        gpu_mma_nvfp4_16x8x64(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sa, sb_sc);
        sb = sb + 1;
    }

    let c0: u32 = tid * 2;
    let c1: u32 = c0 + 1;
    let r0: u32 = row0 + gid;
    let r1: u32 = r0 + 8;
    if c0 < cnt {
        let ts0: u32 = Plan_ts[g * 8 + c0];
        let w0: f32 = sd * TopW[ts0];
        Y_dn[ts0 * 2048 + r0] = d0 * w0;
        Y_dn[ts0 * 2048 + r1] = d2 * w0;
    }
    if c1 < cnt {
        let ts1: u32 = Plan_ts[g * 8 + c1];
        let w1: f32 = sd * TopW[ts1];
        Y_dn[ts1 * 2048 + r0] = d1 * w1;
        Y_dn[ts1 * 2048 + r1] = d3 * w1;
    }
}
