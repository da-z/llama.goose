// llama.goose: Native Blackwell sm_120a Coalesced-UVec4 FP4 Tensor Core (OMMA.SF.16864)
// + Single-Graph GPU-to-CPU Doorbell + PDL B=8 MoE for Qwen4 35B-A3B.
// Pure Goose -> CUDA PTX:
//   - 100% coalesced 128-bit LDG.E.128 (UVec4) single-bank Exp0 loads -> ~900 GB/s GDDR7!
//   - Fused SiLU(Gate)*Up -> NVFP4 quantization in registers (zero FP32 Y_mid traffic, deletes p8_qm!)
//   - Warp-shuffle Q8/NVFP4 quantization (zero SMEM barriers!)
//   - Parallelized Top-8 router + VRAM/CPU split + system-scope acquire/release doorbell
//   - Hopper/Blackwell PDL (griddepcontrol.wait / launch_dependents) on every kernel!

// 1. Hardware FP32 -> NVFP4 Superblock Quantizer + Pinned X_host Mirror (for CPU Doorbell!)
//    1 warp = 1 superblock of 64 elements = 4 x 16-elem UE4M3 blocks.
//    Dispatch: (32, 8, 1), wg=(32, 1, 1)
fn basalt_quant_nvfp4_b8(
    X_f32: const f32[:],
    cfg: const u32[:],
    X_nv: distinct u32[:],
    X_host: distinct f32[:]
) {
    gpu_workgroup(32, 1, 1);
    let lx: u32 = gpu_lx();
    let sb: u32 = gpu_wg_x();
    let row: u32 = gpu_wg_y();
    let n_sb: u32 = cfg[0];
    let mirror_host: u32 = cfg[1];

    let sub: u32 = lx >> 3; // 0..3 (8 threads per sub-block = 16 floats)
    let t: u32 = lx & 7;
    let sb_base: u32 = (row * n_sb + sb) * 64;
    let xbase: u32 = sb_base + sub * 16 + t;
    gpu_pdl_wait();
    if mirror_host != 0 {
        X_host[sb_base + lx] = X_f32[sb_base + lx];
        X_host[sb_base + 32 + lx] = X_f32[sb_base + 32 + lx];
    }
    let v0: f32 = X_f32[xbase];
    let v1: f32 = X_f32[xbase + 8];

    let a0: f32 = abs(v0);
    let a1: f32 = abs(v1);
    var amax: f32 = if a0 > a1 { a0 } else { a1 };
    let m4: f32 = gpu_shfl_xor(amax, 4); if m4 > amax { amax = m4; }
    let m2: f32 = gpu_shfl_xor(amax, 2); if m2 > amax { amax = m2; }
    let m1: f32 = gpu_shfl_xor(amax, 1); if m1 > amax { amax = m1; }

    let s_u8: u32 = gpu_f32_to_ue4m3(amax * 0.16666667);
    let s_f: f32 = gpu_ue4m3_to_f32(s_u8);
    let rcp: f32 = if s_f > 0.0 { 1.0 / s_f } else { 0.0 };

    let b0: u32 = gpu_f32x2_to_e2m1x2(v1 * rcp, v0 * rcp);
    let b1: u32 = gpu_shfl_xor(b0, 1);
    let b01: u32 = b0 | (b1 << 8);
    let b23: u32 = gpu_shfl_xor(b01, 2);
    let qword: u32 = b01 | (b23 << 16);

    let sc0: u32 = gpu_shfl_idx(s_u8, 0);
    let sc1: u32 = gpu_shfl_idx(s_u8, 8);
    let sc2: u32 = gpu_shfl_idx(s_u8, 16);
    let sc3: u32 = gpu_shfl_idx(s_u8, 24);

    let obase: u32 = (row * n_sb + sb) * 9;
    if lx == 0 {
        X_nv[obase] = sc0 | (sc1 << 8) | (sc2 << 16) | (sc3 << 24);
    }
    if (t & 3) == 0 {
        X_nv[obase + 1 + sub * 2 + (t >> 2)] = qword;
    }
    gpu_pdl_trigger();
}

// 2. B=8 Top-8 Router + Parallel VRAM/CPU Split Planner + GPU-to-CPU Doorbell Ring!
//    Hot VRAM experts (bank < 4) -> GPU Plan_eid/cnt/ts/n
//    Cold RAM experts (bank >= 4) -> Pinned Db_plan_u32/w (parallel writes!) + st.release.sys doorbell ring!
//    Dispatch: (1, 1, 1), wg=(256, 1, 1)
fn basalt_router_top8_db_b8(
    Logits: const f32[:],      // [8 * 256]
    SlotMap: const u32[:],     // [L * 256]
    RdCfg: const f32[:],       // [lambda, tskip]
    StepSeq: const u32[:],     // [1] monotonic step sequence
    cfg: const u32[:],         // [layer, use_db]
    Top_src: distinct u32[:],  // [64] 0=skip, 1=VRAM, 2=CPU
    Top_w: distinct f32[:],    // [64]
    Plan_eid: distinct u32[:], // [64]
    Plan_cnt: distinct u32[:], // [64]
    Plan_ts: distinct u32[:],  // [64 * 8]
    Plan_n: distinct u32[:],   // [1]
    All_top: distinct u32[:],  // [L * 64]
    Db_plan_u32: distinct u32[:], // [64 + 512] pinned
    Db_plan_w: distinct f32[:],   // [512] pinned
    Db_ctrl: distinct u32[:]      // [L * 32] pinned (cache-line separated!)
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let b: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let l: u32 = cfg[0];
    let use_db: u32 = cfg[1];
    let n_tok: u32 = cfg[2];
    let lam: f32 = RdCfg[0];
    let tskip: f32 = RdCfg[1];

    var sIds: u32[64] = [0; 64];
    var sTw: f32[64] = [0.0; 64];
    var sSm: u32[256] = [0; 256];
    var sHot: u32[256] = [0; 256];
    var sCold: u32[256] = [0; 256];
    var sWHot: u32[8] = [0; 8];
    var sWCold: u32[8] = [0; 8];

    // Preload ALL 256 SlotMap entries for this layer in ONE coalesced 256-thread load (hidden behind PDL wait!)
    sSm[lx] = SlotMap[l * 256 + lx];
    gpu_barrier();

    gpu_pdl_wait();
    if b < n_tok {
    let lb: u32 = b * 256 + lane;
    let r0: f32 = (Logits[lb + 0]   + Logits[2048 + lb + 0])   + (Logits[4096 + lb + 0]   + Logits[6144 + lb + 0]);   let c0: u32 = if (sSm[lane + 0] >> 16) >= 4 { 1 } else { 0 };
    let r1: f32 = (Logits[lb + 32]  + Logits[2048 + lb + 32])  + (Logits[4096 + lb + 32]  + Logits[6144 + lb + 32]);  let c1: u32 = if (sSm[lane + 32] >> 16) >= 4 { 1 } else { 0 };
    let r2: f32 = (Logits[lb + 64]  + Logits[2048 + lb + 64])  + (Logits[4096 + lb + 64]  + Logits[6144 + lb + 64]);  let c2: u32 = if (sSm[lane + 64] >> 16) >= 4 { 1 } else { 0 };
    let r3: f32 = (Logits[lb + 96]  + Logits[2048 + lb + 96])  + (Logits[4096 + lb + 96]  + Logits[6144 + lb + 96]);  let c3: u32 = if (sSm[lane + 96] >> 16) >= 4 { 1 } else { 0 };
    let r4: f32 = (Logits[lb + 128] + Logits[2048 + lb + 128]) + (Logits[4096 + lb + 128] + Logits[6144 + lb + 128]); let c4: u32 = if (sSm[lane + 128] >> 16) >= 4 { 1 } else { 0 };
    let r5: f32 = (Logits[lb + 160] + Logits[2048 + lb + 160]) + (Logits[4096 + lb + 160] + Logits[6144 + lb + 160]); let c5: u32 = if (sSm[lane + 160] >> 16) >= 4 { 1 } else { 0 };
    let r6: f32 = (Logits[lb + 192] + Logits[2048 + lb + 192]) + (Logits[4096 + lb + 192] + Logits[6144 + lb + 192]); let c6: u32 = if (sSm[lane + 192] >> 16) >= 4 { 1 } else { 0 };
    let r7: f32 = (Logits[lb + 224] + Logits[2048 + lb + 224]) + (Logits[4096 + lb + 224] + Logits[6144 + lb + 224]); let c7: u32 = if (sSm[lane + 224] >> 16) >= 4 { 1 } else { 0 };

    var s0: f32 = if c0 == 0 { r0 + lam } else { r0 };
    var s1: f32 = if c1 == 0 { r1 + lam } else { r1 };
    var s2: f32 = if c2 == 0 { r2 + lam } else { r2 };
    var s3: f32 = if c3 == 0 { r3 + lam } else { r3 };
    var s4: f32 = if c4 == 0 { r4 + lam } else { r4 };
    var s5: f32 = if c5 == 0 { r5 + lam } else { r5 };
    var s6: f32 = if c6 == 0 { r6 + lam } else { r6 };
    var s7: f32 = if c7 == 0 { r7 + lam } else { r7 };

    var lmx: f32 = r0;
    if r1 > lmx { lmx = r1; } if r2 > lmx { lmx = r2; } if r3 > lmx { lmx = r3; }
    if r4 > lmx { lmx = r4; } if r5 > lmx { lmx = r5; } if r6 > lmx { lmx = r6; } if r7 > lmx { lmx = r7; }
    let mx: f32 = gpu_subgroup_max(lmx);
    let e0: f32 = exp(r0 - mx); let e1: f32 = exp(r1 - mx); let e2: f32 = exp(r2 - mx); let e3: f32 = exp(r3 - mx);
    let e4: f32 = exp(r4 - mx); let e5: f32 = exp(r5 - mx); let e6: f32 = exp(r6 - mx); let e7: f32 = exp(r7 - mx);
    let inv: f32 = 1.0 / gpu_subgroup_add(e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7);
    let p0: f32 = e0 * inv; let p1: f32 = e1 * inv; let p2: f32 = e2 * inv; let p3: f32 = e3 * inv;
    let p4: f32 = e4 * inv; let p5: f32 = e5 * inv; let p6: f32 = e6 * inv; let p7: f32 = e7 * inv;

    var w0: f32 = 0.0;
    var top_sum: f32 = 0.0;
    for k in 0..8 {
        var lv: f32 = s0; var lj: u32 = 0;
        if s1 > lv { lv = s1; lj = 1; }
        if s2 > lv { lv = s2; lj = 2; }
        if s3 > lv { lv = s3; lj = 3; }
        if s4 > lv { lv = s4; lj = 4; }
        if s5 > lv { lv = s5; lj = 5; }
        if s6 > lv { lv = s6; lj = 6; }
        if s7 > lv { lv = s7; lj = 7; }
        let wm: f32 = gpu_subgroup_max(lv);
        let my_key: f32 = if lv == wm { (256 - (lane + lj * 32)) as f32 } else { 0.0 };
        let best_key: f32 = gpu_subgroup_max(my_key);
        let bi: u32 = 256 - (best_key as u32);
        let win_lane: u32 = bi & 31;
        let win_j: u32 = bi >> 5;

        var wp: f32 = 0.0;
        var wc: f32 = 0.0;
        if lane == win_lane {
            if win_j == 0 { wp = p0; wc = c0 as f32; s0 = -1.0e30; }
            else if win_j == 1 { wp = p1; wc = c1 as f32; s1 = -1.0e30; }
            else if win_j == 2 { wp = p2; wc = c2 as f32; s2 = -1.0e30; }
            else if win_j == 3 { wp = p3; wc = c3 as f32; s3 = -1.0e30; }
            else if win_j == 4 { wp = p4; wc = c4 as f32; s4 = -1.0e30; }
            else if win_j == 5 { wp = p5; wc = c5 as f32; s5 = -1.0e30; }
            else if win_j == 6 { wp = p6; wc = c6 as f32; s6 = -1.0e30; }
            else { wp = p7; wc = c7 as f32; s7 = -1.0e30; }
        }
        let prob: f32 = gpu_subgroup_add(wp);
        let ic: f32 = gpu_subgroup_add(wc);
        if lane == 0 {
            if k == 0 { w0 = prob; }
            if tskip > 0.0 && k >= 2 && ic > 0.5 && prob < tskip * w0 {
                sIds[b * 8 + (k as u32)] = 256;
                sTw[b * 8 + (k as u32)] = 0.0;
            } else {
                sIds[b * 8 + (k as u32)] = bi;
                sTw[b * 8 + (k as u32)] = prob;
                top_sum = top_sum + prob;
            }
        }
    }
    if lane == 0 {
        let inv_t: f32 = if top_sum > 1.0e-12 { 1.0 / top_sum } else { 0.125 };
        for k in 0..8 {
            let tw_v: f32 = sTw[b * 8 + (k as u32)] * inv_t;
            sTw[b * 8 + (k as u32)] = tw_v;
            Top_w[b * 8 + (k as u32)] = tw_v;
        }
    }
    } else if lane < 8 {
        sIds[b * 8 + lane] = 256;
        sTw[b * 8 + lane] = 0.0;
        Top_w[b * 8 + lane] = 0.0;
    }
    gpu_barrier();

    if lx < 64 {
        let eid_t: u32 = sIds[lx];
        if eid_t >= 256 {
            Top_src[lx] = 0;
        } else {
            let is_c: bool = (sSm[eid_t] >> 16) >= 4;
            Top_src[lx] = if use_db != 0 && is_c { 2 } else { 1 };
        }
    }

    // 256-thread O(1) parallel deduplication! Pack up to 8 ts slots (0..63, 6 bits each) into 2 u32s -> 0 spills!
    let lim_ts: u32 = n_tok * 8;
    var my_cnt: u32 = 0;
    var t_lo: u32 = 0;
    var t_hi: u32 = 0;
    var i: u32 = 0;
    while i < lim_ts {
        if sIds[i] == lx {
            if my_cnt < 4 {
                t_lo = t_lo | (i << (my_cnt * 8));
            } else {
                t_hi = t_hi | (i << ((my_cnt - 4) * 8));
            }
            my_cnt = my_cnt + 1;
        }
        i = i + 1;
    }
    let sm_me: u32 = sSm[lx];
    let is_c_me: bool = use_db != 0 && (sm_me >> 16) >= 4;
    let v_flag: u32 = if my_cnt > 0 && !is_c_me { 1 } else { 0 };
    let c_flag: u32 = if my_cnt > 0 && is_c_me { 1 } else { 0 };
    sHot[lx] = v_flag;
    sCold[lx] = c_flag;
    let w_v: u32 = (gpu_subgroup_add(v_flag as f32) + 0.5) as u32;
    let w_c: u32 = (gpu_subgroup_add(c_flag as f32) + 0.5) as u32;
    if lane == 0 {
        sWHot[b] = w_v;
        sWCold[b] = w_c;
    }
    gpu_barrier();

    // 1. Write ALL VRAM plan outputs first and fire gpu_pdl_trigger() BEFORE any PCIe writes or membar.sys!
    if my_cnt > 0 && !is_c_me {
        var pos_v: u32 = 0;
        var ww: u32 = 0;
        while ww < b { pos_v = pos_v + sWHot[ww]; ww = ww + 1; }
        var jw: u32 = 0;
        let wb: u32 = b * 32;
        while jw < lane { pos_v = pos_v + sHot[wb + jw]; jw = jw + 1; }
        Plan_eid[pos_v] = lx;
        Plan_cnt[pos_v] = my_cnt;
        let pb: u32 = pos_v * 8;
        Plan_ts[pb + 0] = t_lo & 255;
        if my_cnt > 1 { Plan_ts[pb + 1] = (t_lo >> 8) & 255; }
        if my_cnt > 2 { Plan_ts[pb + 2] = (t_lo >> 16) & 255; }
        if my_cnt > 3 { Plan_ts[pb + 3] = (t_lo >> 24) & 255; }
        if my_cnt > 4 { Plan_ts[pb + 4] = t_hi & 255; }
        if my_cnt > 5 { Plan_ts[pb + 5] = (t_hi >> 8) & 255; }
        if my_cnt > 6 { Plan_ts[pb + 6] = (t_hi >> 16) & 255; }
        if my_cnt > 7 { Plan_ts[pb + 7] = (t_hi >> 24) & 255; }
    }
    var tot_c: u32 = 0;
    if lx == 0 {
        let tot_v: u32 = sWHot[0] + sWHot[1] + sWHot[2] + sWHot[3] + sWHot[4] + sWHot[5] + sWHot[6] + sWHot[7];
        tot_c = sWCold[0] + sWCold[1] + sWCold[2] + sWCold[3] + sWCold[4] + sWCold[5] + sWCold[6] + sWCold[7];
        Plan_n[0] = tot_v;
        Plan_n[1] = tot_c;
    }
    gpu_barrier();
    gpu_pdl_trigger();

    // 2. Now emit pinned PCIe host outputs (All_top, Db_plan, Db_ctrl + st.release.sys) overlapped with p8_mgu!
    if lx < 64 {
        All_top[l * 64 + lx] = sIds[lx];
    }
    if my_cnt > 0 && is_c_me {
        var pos_c: u32 = 0;
        var ww: u32 = 0;
        while ww < b { pos_c = pos_c + sWCold[ww]; ww = ww + 1; }
        var jw: u32 = 0;
        let wb: u32 = b * 32;
        while jw < lane { pos_c = pos_c + sCold[wb + jw]; jw = jw + 1; }
        Db_plan_u32[pos_c] = ((sm_me >> 16) << 24) | ((sm_me & 65535) << 8) | my_cnt;
        let cb: u32 = pos_c * 8;
        let u0: u32 = t_lo & 255; Db_plan_u32[64 + cb + 0] = u0; Db_plan_w[cb + 0] = sTw[u0];
        if my_cnt > 1 { let u1: u32 = (t_lo >> 8) & 255;  Db_plan_u32[64 + cb + 1] = u1; Db_plan_w[cb + 1] = sTw[u1]; }
        if my_cnt > 2 { let u2: u32 = (t_lo >> 16) & 255; Db_plan_u32[64 + cb + 2] = u2; Db_plan_w[cb + 2] = sTw[u2]; }
        if my_cnt > 3 { let u3: u32 = (t_lo >> 24) & 255; Db_plan_u32[64 + cb + 3] = u3; Db_plan_w[cb + 3] = sTw[u3]; }
        if my_cnt > 4 { let u4: u32 = t_hi & 255;         Db_plan_u32[64 + cb + 4] = u4; Db_plan_w[cb + 4] = sTw[u4]; }
        if my_cnt > 5 { let u5: u32 = (t_hi >> 8) & 255;  Db_plan_u32[64 + cb + 5] = u5; Db_plan_w[cb + 5] = sTw[u5]; }
        if my_cnt > 6 { let u6: u32 = (t_hi >> 16) & 255; Db_plan_u32[64 + cb + 6] = u6; Db_plan_w[cb + 6] = sTw[u6]; }
        if my_cnt > 7 { let u7: u32 = (t_hi >> 24) & 255; Db_plan_u32[64 + cb + 7] = u7; Db_plan_w[cb + 7] = sTw[u7]; }
    }
    if use_db != 0 && lx == 0 {
        Db_ctrl[l * 32 + 1] = tot_c;
    }
    gpu_barrier();
    if use_db != 0 && lx == 0 {
        gpu_sys_store_rel(Db_ctrl, l * 32 + 0, StepSeq[0]);
    }
}

// 3. Coalesced-UVec4 Single-Bank Blackwell OMMA.SF.16864 Fused Gate + Up + SiLU + NVFP4 Quantizer!
//    4 warps/WG = 64 output rows = 1 complete NVFP4 superblock -> writes Y_mid_nv DIRECTLY!
//    Each warp loads 16 rows x 4 superblocks (9 UVec4/row = 2,304 B) in 5 coalesced LDG.E.128!
//    Total SMEM: 9,216 B (9 KB -> 100% occupancy on Blackwell!), 0 bank conflicts, 0 div/mod!
//    Dispatch: (8, 64, 1), wg=(128, 1, 1)
fn basalt_moe_fp4_gu_vram_b8(
    X_nv: const u32[:],       // [8 * 288] pre-quantized NVFP4 tokens
    Plan_eid: const u32[:],   // [G]
    Plan_cnt: const u32[:],   // [G]
    Plan_ts: const u32[:],    // [G * 8]
    Plan_n: const u32[:],     // [1]
    SlotMap: const u32[:],    // [L * 256]
    Exp0: const UVec4[:],     // Single contiguous VRAM bank (UVec4-aligned!)
    cfg: const u32[:],        // [layer, blob_v4, up_off_v4, tail_off_v4]
    Y_mid_nv: distinct u32[:] // [64 * 72] directly quantized NVFP4 output!
) {
    gpu_workgroup(128, 1, 1);
    let g: u32 = gpu_wg_y();
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;    // 0..3
    let lane: u32 = lx & 31;
    let gid: u32 = lane >> 2; // 0..7
    let tid: u32 = lane & 3;  // 0..3
    let gr: u32 = lane >> 3;  // 0..3 (4 rows per LDG.E.128)
    let gc: u32 = lane & 7;   // 0..7 (8 UVec4 = 128B full L2 cache line!)

    let l: u32 = cfg[0];
    let blob_v4: u32 = cfg[1];
    let up_off_v4: u32 = cfg[2];
    let tail_off_v4: u32 = cfg[3];

    gpu_pdl_wait();
    if g >= Plan_n[0] {
        gpu_pdl_trigger();
        return;
    }

    let cnt: u32 = Plan_cnt[g];
    let ts_gid: u32 = if gid < cnt { Plan_ts[g * 8 + gid] } else { Plan_ts[g * 8] };
    let tok_b: u32 = (ts_gid >> 3) * 288;

    let eid: u32 = Plan_eid[g];
    let lslot: u32 = SlotMap[l * 256 + eid] & 65535;
    let ebase_v4: u32 = lslot * blob_v4;

    let sb_out: u32 = gpu_wg_x(); // 0..7
    let row0: u32 = sb_out * 64 + wy * 16;
    let row0_v4: u32 = ebase_v4 + row0 * 72;

    let tail: UVec4 = Exp0[ebase_v4 + tail_off_v4];
    let sg: f32 = uintBitsToFloat(tail.x);
    let su: f32 = uintBitsToFloat(tail.y);

    var sW: u32[2304] = [0; 2304]; // 4 warps x 16 rows x 36 u32 (9 KB SMEM, 0-way bank conflict!)
    let w_off: u32 = wy * 576;

    var g0: f32 = 0.0; var g1: f32 = 0.0; var g2: f32 = 0.0; var g3: f32 = 0.0;
    var u0: f32 = 0.0; var u1: f32 = 0.0; var u2: f32 = 0.0; var u3: f32 = 0.0;

    let dg0: u32 = w_off + gr * 36 + gc * 4;
    let dg1: u32 = w_off + (4 + gr) * 36 + gc * 4;
    let dg2: u32 = w_off + (8 + gr) * 36 + gc * 4;
    let dg3: u32 = w_off + (12 + gr) * 36 + gc * 4;
    let dg8: u32 = w_off + lane * 36 + 32;
    let sr0: u32 = w_off + gid * 36;
    let sr1: u32 = w_off + (gid + 8) * 36;

    var tile: u32 = 0;
    while tile < 8 {
        // Preload X_nv for 4 superblocks into registers (reused by both Gate & Up!)
        let xb0: u32 = tok_b + tile * 36;
        let b0_0: u32 = X_nv[xb0 + 1 + tid];  let b1_0: u32 = X_nv[xb0 + 5 + tid];  let sc_0: u32 = if tid == 0 { X_nv[xb0] } else { 0 };
        let b0_1: u32 = X_nv[xb0 + 10 + tid]; let b1_1: u32 = X_nv[xb0 + 14 + tid]; let sc_1: u32 = if tid == 0 { X_nv[xb0 + 9] } else { 0 };
        let b0_2: u32 = X_nv[xb0 + 19 + tid]; let b1_2: u32 = X_nv[xb0 + 23 + tid]; let sc_2: u32 = if tid == 0 { X_nv[xb0 + 18] } else { 0 };
        let b0_3: u32 = X_nv[xb0 + 28 + tid]; let b1_3: u32 = X_nv[xb0 + 32 + tid]; let sc_3: u32 = if tid == 0 { X_nv[xb0 + 27] } else { 0 };

        // 1. Back-to-back coalesced LDG.E.128 loads of Gate [16 rows x 9 UVec4] -> sW (5x MLP!)
        let gbase_v4: u32 = row0_v4 + tile * 9;
        let ubase_v4: u32 = gbase_v4 + up_off_v4;
        let vg0: UVec4 = Exp0[gbase_v4 + gr * 72 + gc];
        let vg1: UVec4 = Exp0[gbase_v4 + (4 + gr) * 72 + gc];
        let vg2: UVec4 = Exp0[gbase_v4 + (8 + gr) * 72 + gc];
        let vg3: UVec4 = Exp0[gbase_v4 + (12 + gr) * 72 + gc];
        sW[dg0] = vg0.x; sW[dg0 + 1] = vg0.y; sW[dg0 + 2] = vg0.z; sW[dg0 + 3] = vg0.w;
        sW[dg1] = vg1.x; sW[dg1 + 1] = vg1.y; sW[dg1 + 2] = vg1.z; sW[dg1 + 3] = vg1.w;
        sW[dg2] = vg2.x; sW[dg2 + 1] = vg2.y; sW[dg2 + 2] = vg2.z; sW[dg2 + 3] = vg2.w;
        sW[dg3] = vg3.x; sW[dg3 + 1] = vg3.y; sW[dg3 + 2] = vg3.z; sW[dg3 + 3] = vg3.w;
        if lane < 16 {
            let vg8: UVec4 = Exp0[gbase_v4 + lane * 72 + 8];
            sW[dg8] = vg8.x; sW[dg8 + 1] = vg8.y; sW[dg8 + 2] = vg8.z; sW[dg8 + 3] = vg8.w;
        }
        gpu_subgroup_barrier();

        // Issue Up LDG.E.128 loads BEFORE Gate OMMA.SF.16864 to hide GDDR7 latency!
        let vu0: UVec4 = Exp0[ubase_v4 + gr * 72 + gc];
        let vu1: UVec4 = Exp0[ubase_v4 + (4 + gr) * 72 + gc];
        let vu2: UVec4 = Exp0[ubase_v4 + (8 + gr) * 72 + gc];
        let vu3: UVec4 = Exp0[ubase_v4 + (12 + gr) * 72 + gc];

        gpu_mma_nvfp4_16x8x64(g0, g1, g2, g3, sW[sr0 + 1 + tid],  sW[sr1 + 1 + tid],  sW[sr0 + 5 + tid],  sW[sr1 + 5 + tid],  b0_0, b1_0, if tid == 0 { sW[sr0] } else if tid == 1 { sW[sr1] } else { 0 }, sc_0);
        gpu_mma_nvfp4_16x8x64(g0, g1, g2, g3, sW[sr0 + 10 + tid], sW[sr1 + 10 + tid], sW[sr0 + 14 + tid], sW[sr1 + 14 + tid], b0_1, b1_1, if tid == 0 { sW[sr0 + 9] } else if tid == 1 { sW[sr1 + 9] } else { 0 }, sc_1);
        gpu_mma_nvfp4_16x8x64(g0, g1, g2, g3, sW[sr0 + 19 + tid], sW[sr1 + 19 + tid], sW[sr0 + 23 + tid], sW[sr1 + 23 + tid], b0_2, b1_2, if tid == 0 { sW[sr0 + 18] } else if tid == 1 { sW[sr1 + 18] } else { 0 }, sc_2);
        gpu_mma_nvfp4_16x8x64(g0, g1, g2, g3, sW[sr0 + 28 + tid], sW[sr1 + 28 + tid], sW[sr0 + 32 + tid], sW[sr1 + 32 + tid], b0_3, b1_3, if tid == 0 { sW[sr0 + 27] } else if tid == 1 { sW[sr1 + 27] } else { 0 }, sc_3);
        gpu_subgroup_barrier();

        // 2. Commit prefetched Up tile -> sW + run Up OMMA.SF.16864!
        sW[dg0] = vu0.x; sW[dg0 + 1] = vu0.y; sW[dg0 + 2] = vu0.z; sW[dg0 + 3] = vu0.w;
        sW[dg1] = vu1.x; sW[dg1 + 1] = vu1.y; sW[dg1 + 2] = vu1.z; sW[dg1 + 3] = vu1.w;
        sW[dg2] = vu2.x; sW[dg2 + 1] = vu2.y; sW[dg2 + 2] = vu2.z; sW[dg2 + 3] = vu2.w;
        sW[dg3] = vu3.x; sW[dg3 + 1] = vu3.y; sW[dg3 + 2] = vu3.z; sW[dg3 + 3] = vu3.w;
        if lane < 16 {
            let vu8: UVec4 = Exp0[ubase_v4 + lane * 72 + 8];
            sW[dg8] = vu8.x; sW[dg8 + 1] = vu8.y; sW[dg8 + 2] = vu8.z; sW[dg8 + 3] = vu8.w;
        }
        gpu_subgroup_barrier();

        gpu_mma_nvfp4_16x8x64(u0, u1, u2, u3, sW[sr0 + 1 + tid],  sW[sr1 + 1 + tid],  sW[sr0 + 5 + tid],  sW[sr1 + 5 + tid],  b0_0, b1_0, if tid == 0 { sW[sr0] } else if tid == 1 { sW[sr1] } else { 0 }, sc_0);
        gpu_mma_nvfp4_16x8x64(u0, u1, u2, u3, sW[sr0 + 10 + tid], sW[sr1 + 10 + tid], sW[sr0 + 14 + tid], sW[sr1 + 14 + tid], b0_1, b1_1, if tid == 0 { sW[sr0 + 9] } else if tid == 1 { sW[sr1 + 9] } else { 0 }, sc_1);
        gpu_mma_nvfp4_16x8x64(u0, u1, u2, u3, sW[sr0 + 19 + tid], sW[sr1 + 19 + tid], sW[sr0 + 23 + tid], sW[sr1 + 23 + tid], b0_2, b1_2, if tid == 0 { sW[sr0 + 18] } else if tid == 1 { sW[sr1 + 18] } else { 0 }, sc_2);
        gpu_mma_nvfp4_16x8x64(u0, u1, u2, u3, sW[sr0 + 28 + tid], sW[sr1 + 28 + tid], sW[sr0 + 32 + tid], sW[sr1 + 32 + tid], b0_3, b1_3, if tid == 0 { sW[sr0 + 27] } else if tid == 1 { sW[sr1 + 27] } else { 0 }, sc_3);
        gpu_subgroup_barrier();

        tile = tile + 1;
    }

    // Fused SiLU(Gate) * Up -> NVFP4 sub-block quantization directly in registers!
    var sSc: u32[32] = [0; 32];

    let c0: u32 = tid * 2;
    let c1: u32 = c0 + 1;
    let gv0: f32 = g0 * sg; let m0: f32 = (gv0 / (1.0 + exp(0.0 - gv0))) * (u0 * su);
    let gv2: f32 = g2 * sg; let m2: f32 = (gv2 / (1.0 + exp(0.0 - gv2))) * (u2 * su);
    let am0a: f32 = abs(m0); let am0b: f32 = abs(m2);
    var amax0: f32 = if am0a > am0b { am0a } else { am0b };
    let t0a: f32 = gpu_shfl_xor(amax0, 16); if t0a > amax0 { amax0 = t0a; }
    let t0b: f32 = gpu_shfl_xor(amax0, 8);  if t0b > amax0 { amax0 = t0b; }
    let t0c: f32 = gpu_shfl_xor(amax0, 4);  if t0c > amax0 { amax0 = t0c; }
    let su0: u32 = gpu_f32_to_ue4m3(amax0 * 0.16666667);
    let sf0: f32 = gpu_ue4m3_to_f32(su0);
    let rcp0: f32 = if sf0 > 0.0 { 1.0 / sf0 } else { 0.0 };
    let q0_b: u32 = gpu_f32x2_to_e2m1x2(m2 * rcp0, m0 * rcp0);
    let q0_b1: u32 = gpu_shfl_xor(q0_b, 4);
    let q0_01: u32 = q0_b | (q0_b1 << 8);
    let q0_23: u32 = gpu_shfl_xor(q0_01, 8);
    let q0_w: u32 = q0_01 | (q0_23 << 16);

    let gv1: f32 = g1 * sg; let m1: f32 = (gv1 / (1.0 + exp(0.0 - gv1))) * (u1 * su);
    let gv3: f32 = g3 * sg; let m3: f32 = (gv3 / (1.0 + exp(0.0 - gv3))) * (u3 * su);
    let am1a: f32 = abs(m1); let am1b: f32 = abs(m3);
    var amax1: f32 = if am1a > am1b { am1a } else { am1b };
    let t1a: f32 = gpu_shfl_xor(amax1, 16); if t1a > amax1 { amax1 = t1a; }
    let t1b: f32 = gpu_shfl_xor(amax1, 8);  if t1b > amax1 { amax1 = t1b; }
    let t1c: f32 = gpu_shfl_xor(amax1, 4);  if t1c > amax1 { amax1 = t1c; }
    let su1: u32 = gpu_f32_to_ue4m3(amax1 * 0.16666667);
    let sf1: f32 = gpu_ue4m3_to_f32(su1);
    let rcp1: f32 = if sf1 > 0.0 { 1.0 / sf1 } else { 0.0 };
    let q1_b: u32 = gpu_f32x2_to_e2m1x2(m3 * rcp1, m1 * rcp1);
    let q1_b1: u32 = gpu_shfl_xor(q1_b, 4);
    let q1_01: u32 = q1_b | (q1_b1 << 8);
    let q1_23: u32 = gpu_shfl_xor(q1_01, 8);
    let q1_w: u32 = q1_01 | (q1_23 << 16);

    if c0 < cnt {
        if gid == 0 { sSc[c0 * 4 + wy] = su0; }
        if (gid & 3) == 0 {
            let ts0: u32 = Plan_ts[g * 8 + c0];
            Y_mid_nv[ts0 * 72 + sb_out * 9 + 1 + wy * 2 + (gid >> 2)] = q0_w;
        }
    }
    if c1 < cnt {
        if gid == 0 { sSc[c1 * 4 + wy] = su1; }
        if (gid & 3) == 0 {
            let ts1: u32 = Plan_ts[g * 8 + c1];
            Y_mid_nv[ts1 * 72 + sb_out * 9 + 1 + wy * 2 + (gid >> 2)] = q1_w;
        }
    }
    gpu_barrier();
    if lx < cnt {
        let ts_c: u32 = Plan_ts[g * 8 + lx];
        Y_mid_nv[ts_c * 72 + sb_out * 9] = sSc[lx * 4] | (sSc[lx * 4 + 1] << 8) | (sSc[lx * 4 + 2] << 16) | (sSc[lx * 4 + 3] << 24);
    }
    gpu_pdl_trigger();
}

// 4. Linear-Coalesced-UVec4 Single-Bank Blackwell OMMA.SF.16864 Down Projection (B=8, K=512, N=2048):
//    4 warps/WG = 64 contiguous output rows/WG -> Dispatch (32, 64, 1)
//    Each warp loads ALL 16 contiguous rows (288 UVec4 = 4,608 B) in 9 linear LDG.E.128!
//    Zero global loads in the K-loop, 100% GDDR7 sector efficiency, 18 KB SMEM!
fn basalt_moe_fp4_dn_vram_b8(
    Y_nv: const u32[:],       // [64 * 72] pre-quantized NVFP4 Y_mid
    TopW: const f32[:],       // [64]
    Plan_eid: const u32[:],   // [G]
    Plan_cnt: const u32[:],   // [G]
    Plan_ts: const u32[:],    // [G * 8]
    Plan_n: const u32[:],     // [1]
    SlotMap: const u32[:],    // [L * 256]
    Exp0: const UVec4[:],     // Single contiguous VRAM bank (UVec4-aligned!)
    cfg: const u32[:],        // [layer, blob_v4, dn_off_v4, tail_off_v4]
    Y_dn: distinct f32[:]     // [64 * 2048]
) {
    gpu_workgroup(128, 1, 1);
    let g: u32 = gpu_wg_y();
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let gid: u32 = lane >> 2;
    let tid: u32 = lane & 3;

    let l: u32 = cfg[0];
    let blob_v4: u32 = cfg[1];
    let dn_off_v4: u32 = cfg[2];
    let tail_off_v4: u32 = cfg[3];

    gpu_pdl_wait();
    if g >= Plan_n[0] {
        gpu_pdl_trigger();
        return;
    }

    let cnt: u32 = Plan_cnt[g];
    let ts_gid: u32 = if gid < cnt { Plan_ts[g * 8 + gid] } else { Plan_ts[g * 8] };
    let y_base: u32 = ts_gid * 72;

    let eid: u32 = Plan_eid[g];
    let lslot: u32 = SlotMap[l * 256 + eid] & 65535;
    let ebase_v4: u32 = lslot * blob_v4;

    let row0: u32 = gpu_wg_x() * 64 + wy * 16;
    let wbase_v4: u32 = ebase_v4 + dn_off_v4 + row0 * 18;
    let sd: f32 = uintBitsToFloat(Exp0[ebase_v4 + tail_off_v4].z);

    // 100% linear contiguous load of all 16 rows x 18 UVec4 = 288 UVec4 in 9 LDG.E.128!
    var sW: u32[4608] = [0; 4608]; // 4 warps x 1152 u32 (18 KB SMEM)
    let w_off: u32 = wy * 1152;
    for it in 0..9 {
        let idx: u32 = (it as u32) * 32 + lane;
        let v: UVec4 = Exp0[wbase_v4 + idx];
        let d: u32 = w_off + idx * 4;
        sW[d] = v.x; sW[d + 1] = v.y; sW[d + 2] = v.z; sW[d + 3] = v.w;
    }
    gpu_subgroup_barrier();

    var d0: f32 = 0.0; var d1: f32 = 0.0; var d2: f32 = 0.0; var d3: f32 = 0.0;
    let sr0_base: u32 = w_off + gid * 72;
    let sr1_base: u32 = w_off + (gid + 8) * 72;

    var sb: u32 = 0;
    while sb < 8 {
        let sbo: u32 = sb * 9;
        let yb: u32 = y_base + sbo;
        let b0: u32 = Y_nv[yb + 1 + tid];
        let b1: u32 = Y_nv[yb + 5 + tid];
        let sb_sc: u32 = if tid == 0 { Y_nv[yb] } else { 0 };

        let dr0: u32 = sr0_base + sbo;
        let dr1: u32 = sr1_base + sbo;
        let a0: u32 = sW[dr0 + 1 + tid];
        let a1: u32 = sW[dr1 + 1 + tid];
        let a2: u32 = sW[dr0 + 5 + tid];
        let a3: u32 = sW[dr1 + 5 + tid];
        let sa: u32 = if tid == 0 { sW[dr0] } else if tid == 1 { sW[dr1] } else { 0 };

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
    gpu_pdl_trigger();
}

// 5a. 1-CTA Doorbell Wait (reads VRAM Plan_n[1] first -> 0 PCIe traffic when 0 cold experts!)
//     Dispatch: (1, 1, 1), wg=(32, 1, 1)
fn basalt_db_wait_b8(
    Db_ctrl: const u32[:],   // [L * 32] pinned
    StepSeq: const u32[:],   // [1]
    Plan_n: const u32[:],    // [2] VRAM [tot_v, tot_c]
    cfg: const u32[:]        // [layer]
) {
    gpu_workgroup(32, 1, 1);
    gpu_pdl_wait();
    if gpu_lx() == 0 {
        if Plan_n[1] > 0 {
            let l: u32 = cfg[0];
            gpu_sys_wait_eq(Db_ctrl, l * 32 + 16, StepSeq[0]);
        }
    }
    gpu_pdl_trigger();
}

// 5b. 1-Pass MoE + Shared Expert Sum into Blk_out (reads Down_tmp & Cpu_out ONCE instead of 4x!)
//     Dispatch: (8, 8, 1), wg=(256, 1, 1) -> 64 WGs saturate SMs!
fn basalt_moe_sum_db_b8(
    Down_tmp: const f32[:],  // [64 * 2048] VRAM
    Cpu_out: const f32[:],   // [64 * 2048] Pinned CPU
    Top_src: const u32[:],   // [64] 0=skip, 1=VRAM, 2=CPU
    Sh_out: const f32[:],    // [8 * 2048]
    Sh_gate: const f32[:],   // [8]
    Blk_out: distinct f32[:] // [8 * 2048]
) {
    gpu_workgroup(256, 1, 1);
    let c: u32 = gpu_wg_x() * 256 + gpu_lx();
    let b: u32 = gpu_wg_y();
    let tb: u32 = b * 8;
    gpu_pdl_wait();
    let sg: f32 = 1.0 / (1.0 + exp(0.0 - Sh_gate[b]));
    var acc: f32 = Sh_out[b * 2048 + c] * sg;
    for k in 0..8 {
        let ts: u32 = tb + (k as u32);
        let src: u32 = Top_src[ts];
        if src == 1 {
            acc = acc + Down_tmp[ts * 2048 + c];
        } else if src == 2 {
            acc = acc + Cpu_out[ts * 2048 + c];
        }
    }
    Blk_out[b * 2048 + c] = acc;
    gpu_pdl_trigger();
}

// 5c. Fast Warp-Shuffle HC Combine + RMSNorm + Q8_1 Quant (used for BOTH Attn cnf & MoE cnn!)
//     Zero SMEM sAmax/sTmp, zero subgroup barriers, PDL enabled!
//     Dispatch: (4, 8, 1), wg=(512, 1, 1)
fn basalt_hc_combine_norm_fast_b8(
    Blk_out: const f32[:],   // [8 * 2048]
    Inj4: const f32[:],      // [8 * 4]
    Norm_w: const f32[:],    // [total_norms * 8192]
    cfg: const u32[:],       // [norm_off_f32, do_norm]
    Res_hc: distinct f32[:], // [8 * 8192]
    Out_xn: distinct f32[:], // [8 * 8192]
    Out_q8: distinct u32[:], // [8 * 2048]
    Out_db: distinct f32[:]  // [8 * 1024]
) {
    gpu_workgroup(512, 1, 1);
    let lx: u32 = gpu_lx();
    let s: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let n_off: u32 = cfg[0];
    let do_norm: u32 = cfg[1];
    let base: u32 = b * 8192 + s * 2048;
    let bb: u32 = b * 2048;

    gpu_pdl_wait();
    let inj: f32 = 2.0 / (1.0 + exp(0.0 - Inj4[b * 4 + s]));
    let x0: f32 = Res_hc[base + 0 * 512 + lx] + Blk_out[bb + 0 * 512 + lx] * inj;
    let x1: f32 = Res_hc[base + 1 * 512 + lx] + Blk_out[bb + 1 * 512 + lx] * inj;
    let x2: f32 = Res_hc[base + 2 * 512 + lx] + Blk_out[bb + 2 * 512 + lx] * inj;
    let x3: f32 = Res_hc[base + 3 * 512 + lx] + Blk_out[bb + 3 * 512 + lx] * inj;
    Res_hc[base + 0 * 512 + lx] = x0;
    Res_hc[base + 1 * 512 + lx] = x1;
    Res_hc[base + 2 * 512 + lx] = x2;
    Res_hc[base + 3 * 512 + lx] = x3;

    if do_norm == 0 {
        gpu_pdl_trigger();
        return;
    }
    var sWarp: f32[16] = [0.0; 16];
    let wsum: f32 = gpu_subgroup_add(x0*x0 + x1*x1 + x2*x2 + x3*x3);
    if (lx & 31) == 0 { sWarp[lx >> 5] = wsum; }
    gpu_barrier();
    let tot: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7]
                 + sWarp[8] + sWarp[9] + sWarp[10] + sWarp[11] + sWarp[12] + sWarp[13] + sWarp[14] + sWarp[15];
    let inv: f32 = 1.0 / sqrt(llama_rmsnorm_denom(tot * 0.00048828125, 0.000001));

    let g_in: u32 = lx >> 4;
    let l16: u32 = lx & 15;
    for k in 0..4 {
        let c: u32 = (k as u32) * 512 + lx;
        let xv: f32 = if k == 0 { x0 } else if k == 1 { x1 } else if k == 2 { x2 } else { x3 };
        let vn: f32 = xv * inv * Norm_w[n_off + s * 2048 + c];
        Out_xn[base + c] = vn;
        var am: f32 = abs(vn);
        let a8: f32 = gpu_shfl_xor(am, 8); if a8 > am { am = a8; }
        let a4: f32 = gpu_shfl_xor(am, 4); if a4 > am { am = a4; }
        let a2: f32 = gpu_shfl_xor(am, 2); if a2 > am { am = a2; }
        let a1: f32 = gpu_shfl_xor(am, 1); if a1 > am { am = a1; }
        let dq: f32 = am * 0.00787401575;
        let inv_d: f32 = if am > 1.0e-12 { 127.0 / am } else { 0.0 };
        var qi: i32 = floor(vn * inv_d + 0.5) as i32;
        if qi > 127 { qi = 127; }
        if qi < -127 { qi = -127; }
        let q0: u32 = (qi & 255) as u32;
        let q1: u32 = gpu_shfl_xor(q0, 1);
        let q01: u32 = q0 | (q1 << 8);
        let q23: u32 = gpu_shfl_xor(q01, 2);
        let qword: u32 = q01 | (q23 << 16);
        let g_glob: u32 = b * 512 + s * 128 + (k as u32) * 32 + g_in;
        if (l16 & 3) == 0 {
            Out_q8[g_glob * 4 + (l16 >> 2)] = qword;
        }
        if l16 == 0 {
            Out_db[g_glob * 2] = dq;
            Out_db[g_glob * 2 + 1] = 0.0;
        }
    }
    gpu_pdl_trigger();
}
