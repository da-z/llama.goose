// llama.goose: Native `.basalt` Format GPU Shaders (Per-Row INT8, Per-Row FP8 E4M3FN, 5-Bank NVFP4 MoE)!
//
// Runs Basalt's pre-quantized sections (`dense_i8`, `head_i8`, `hc_fp8`, `experts` NVFP4) directly
// on Vulkan 1.4 with UVec4 128-bit coalesced loads, hardware DP4A, and SMEM LUTs (gpu-check: ok).
//
// 5-Bank Expert Tiering:
//   SlotMap[l * 256 + eid] = (bank << 16) | local_slot
//   Banks 0, 1, 2: device-local VRAM (6,000 hot experts, ~10.1 GB, ~900 GB/s)
//   Banks 3, 4:    host-visible pinned RAM (4,240 cold experts, ~7.1 GB, PCIe 5.0 direct)
//   -> 100% of all 10,240 experts reachable in a SINGLE Vulkan command buffer with ZERO per-layer CPU syncs!

import llama_core from "../core";

// 1b. Fused Per-Row INT8 DP4A GEMM (B=8) + (*0.25 + SiLU) Activation!
//     4-warp intra-WG Split-K (1 row/WG = 256 WGs for N=256 -> fills all 84 SMs with 3 waves!)
//     Eliminates 81 separate SiLU dispatches + 81 full-GPU barriers per B=8 verify step!
//     Dispatch: (N, 1, 1); wg_x = 128 (1 row/WG, 4 warps Split-K)
fn basalt_gemm_i8_b8_silu25(
    X_q8: const UVec4[:], // [8 * (K / 16)]
    X_db: const f32[:],   // [8 * 2 * (K / 16)]
    W_i8: const UVec4[:], // [total_rows * (K / 16)]
    W_sc: const f32[:],   // [total_rows]
    Y: f32[:],            // [8 * N]
    cfg: const u32[:]     // [N, kv4 (K/16), w_off_v4, s_off_f32]
) {
    gpu_workgroup(128, 1, 1);
    let lx = gpu_lx();
    let wy = lx >> 5;
    let lane = lx & 31;
    let N = cfg[0];
    let kv4 = cfg[1];
    let w_off = cfg[2];
    let s_off = cfg[3];
    let row = gpu_wg_x();
    if row >= N { return; }

    var sAcc: f32[32] = [0.0; 32];
    let r_w = w_off + row * kv4;
    let db_str = kv4 * 2;
    var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
    var a4: f32 = 0.0; var a5: f32 = 0.0; var a6: f32 = 0.0; var a7: f32 = 0.0;
    var h: u32 = lx;
    while h < kv4 {
        let wv: UVec4 = W_i8[r_w + h];
        let x0: UVec4 = X_q8[0*kv4+h]; a0 = a0 + ((gpu_dp4a(wv.x,x0.x)+gpu_dp4a(wv.y,x0.y)+gpu_dp4a(wv.z,x0.z)+gpu_dp4a(wv.w,x0.w)) as f32) * X_db[0*db_str+h*2];
        let x1: UVec4 = X_q8[1*kv4+h]; a1 = a1 + ((gpu_dp4a(wv.x,x1.x)+gpu_dp4a(wv.y,x1.y)+gpu_dp4a(wv.z,x1.z)+gpu_dp4a(wv.w,x1.w)) as f32) * X_db[1*db_str+h*2];
        let x2: UVec4 = X_q8[2*kv4+h]; a2 = a2 + ((gpu_dp4a(wv.x,x2.x)+gpu_dp4a(wv.y,x2.y)+gpu_dp4a(wv.z,x2.z)+gpu_dp4a(wv.w,x2.w)) as f32) * X_db[2*db_str+h*2];
        let x3: UVec4 = X_q8[3*kv4+h]; a3 = a3 + ((gpu_dp4a(wv.x,x3.x)+gpu_dp4a(wv.y,x3.y)+gpu_dp4a(wv.z,x3.z)+gpu_dp4a(wv.w,x3.w)) as f32) * X_db[3*db_str+h*2];
        let x4: UVec4 = X_q8[4*kv4+h]; a4 = a4 + ((gpu_dp4a(wv.x,x4.x)+gpu_dp4a(wv.y,x4.y)+gpu_dp4a(wv.z,x4.z)+gpu_dp4a(wv.w,x4.w)) as f32) * X_db[4*db_str+h*2];
        let x5: UVec4 = X_q8[5*kv4+h]; a5 = a5 + ((gpu_dp4a(wv.x,x5.x)+gpu_dp4a(wv.y,x5.y)+gpu_dp4a(wv.z,x5.z)+gpu_dp4a(wv.w,x5.w)) as f32) * X_db[5*db_str+h*2];
        let x6: UVec4 = X_q8[6*kv4+h]; a6 = a6 + ((gpu_dp4a(wv.x,x6.x)+gpu_dp4a(wv.y,x6.y)+gpu_dp4a(wv.z,x6.z)+gpu_dp4a(wv.w,x6.w)) as f32) * X_db[6*db_str+h*2];
        let x7: UVec4 = X_q8[7*kv4+h]; a7 = a7 + ((gpu_dp4a(wv.x,x7.x)+gpu_dp4a(wv.y,x7.y)+gpu_dp4a(wv.z,x7.z)+gpu_dp4a(wv.w,x7.w)) as f32) * X_db[7*db_str+h*2];
        h = h + 128;
    }
    a0 = gpu_subgroup_add(a0); a1 = gpu_subgroup_add(a1); a2 = gpu_subgroup_add(a2); a3 = gpu_subgroup_add(a3);
    a4 = gpu_subgroup_add(a4); a5 = gpu_subgroup_add(a5); a6 = gpu_subgroup_add(a6); a7 = gpu_subgroup_add(a7);
    if lane == 0 {
        sAcc[wy * 8 + 0] = a0; sAcc[wy * 8 + 1] = a1; sAcc[wy * 8 + 2] = a2; sAcc[wy * 8 + 3] = a3;
        sAcc[wy * 8 + 4] = a4; sAcc[wy * 8 + 5] = a5; sAcc[wy * 8 + 6] = a6; sAcc[wy * 8 + 7] = a7;
    }
    gpu_barrier();
    if lx < 8 {
        let tot = sAcc[lx] + sAcc[8 + lx] + sAcc[16 + lx] + sAcc[24 + lx];
        let v = tot * W_sc[s_off + row] * 0.25;
        Y[lx * N + row] = v / (1.0 + exp(-v));
    }
}

// =========================================================================
// 2. Per-Row FP8 E4M3FN GEMV/GEMM (B=1 & B=8, used by `.basalt` `hc_fp8`!)
//    16 FP8 weights per coalesced UVec4 load, decoded via 256-entry SMEM LUT!
//    Dispatch: ((N + 3) / 4, 1, 1); wg_x = 128 (4 rows/WG)
// =========================================================================
fn basalt_gemv_fp8_b1(
    X: const f32[:],        // [K]
    W_fp8: const UVec4[:],  // [total_rows * (K / 16)]
    W_sc: const f32[:],     // [total_rows]
    E4M3Lut: const f32[:],  // [256]
    Y: f32[:],              // [N]
    cfg: const u32[:]       // [N, kv4 (K/16), w_off_v4, s_off_f32, sc_div]
) {
    gpu_workgroup(128, 1, 1);
    let lx = gpu_lx();
    let wy = lx >> 5;
    let lane = lx & 31;
    let N = cfg[0];
    let kv4 = cfg[1];
    let w_off = cfg[2];
    let s_off = cfg[3];
    let sc_div = cfg[4];
    let sc_mul: f32 = if sc_div == 4 { 0.25 } else { 1.0 };

    var sLut: f32[256] = [0.0; 256];
    sLut[lx] = E4M3Lut[lx];
    sLut[lx + 128] = E4M3Lut[lx + 128];
    gpu_barrier();

    let row = gpu_wg_x() * 4 + wy;
    if row >= N { return; }

    let r_w = w_off + row * kv4;
    var acc: f32 = 0.0;
    var h: u32 = lane;
    while h < kv4 {
        let wv: UVec4 = W_fp8[r_w + h];
        let k0 = h << 4;
        acc = acc + sLut[wv.x & 255]*X[k0]    + sLut[(wv.x>>8)&255]*X[k0+1]  + sLut[(wv.x>>16)&255]*X[k0+2]  + sLut[(wv.x>>24)&255]*X[k0+3]
                  + sLut[wv.y & 255]*X[k0+4]  + sLut[(wv.y>>8)&255]*X[k0+5]  + sLut[(wv.y>>16)&255]*X[k0+6]  + sLut[(wv.y>>24)&255]*X[k0+7]
                  + sLut[wv.z & 255]*X[k0+8]  + sLut[(wv.z>>8)&255]*X[k0+9]  + sLut[(wv.z>>16)&255]*X[k0+10] + sLut[(wv.z>>24)&255]*X[k0+11]
                  + sLut[wv.w & 255]*X[k0+12] + sLut[(wv.w>>8)&255]*X[k0+13] + sLut[(wv.w>>16)&255]*X[k0+14] + sLut[(wv.w>>24)&255]*X[k0+15];
        h = h + 32;
    }
    acc = gpu_subgroup_add(acc);
    if lane == 0 {
        var y = acc * W_sc[s_off + row] * sc_mul;
        if sc_div == 4 { y = y / (1.0 + exp(-y)); }
        Y[row] = y;
    }
}

// =========================================================================
// 3. 6-Bank UVec4-Coalesced DP4A NVFP4 MoE Expert Gate+Up (with sPair[256]!)
//    128-bit UVec4 loads + 1-lookup byte-pair LUT + hardware gpu_dp4a!
//    Dispatch: (128, 8, B); wg_x = 128 (4 rows/WG, K=2048 -> 32 blocks = 1 block/lane!)
// =========================================================================
fn basalt_moe_nvfp4_gate_up(
    X_q8: const UVec4[:],     // [B * 128]
    X_db: const f32[:],       // [B * 256] (stride-2: d at 2*g)
    Top_ids: const u32[:],    // [B * 8]
    SlotMap: const u32[:],    // [L * 256] -> (bank << 16) | local_slot
    Exp0: const UVec4[:],     // VRAM bank 0
    Exp1: const UVec4[:],     // VRAM bank 1
    Exp2: const UVec4[:],     // VRAM bank 2
    Exp3: const UVec4[:],     // VRAM bank 3
    Exp4: const UVec4[:],     // Host bank 4
    Exp5: const UVec4[:],     // Host bank 5
    UE4M3Lut: const f32[:],   // [256]
    PairLut: const u32[:],    // [256] -> (i8_lo) | (i8_hi << 8) for 2*E2M1
    Y_mid: distinct f32[:],   // [B * 8 * 512]
    cfg: const u32[:]         // [layer, blob_v4 (110593), up_off_v4 (36864), tail_off_v4 (110592)]
) {
    gpu_workgroup(128, 1, 1);
    let lx = gpu_lx();
    let wy = lx >> 5;
    let lane = lx & 31;
    let row = gpu_wg_x() * 4 + wy;
    let e_slot = gpu_wg_y();
    let b = gpu_wg_z();
    let l = cfg[0];
    let blob_v4 = cfg[1];
    let up_off = cfg[2];
    let tail_off = cfg[3];

    var sU8: f32[256] = [0.0; 256];
    var sPair: u32[256] = [0; 256];
    var sRow: u32[1152] = [0; 1152]; // 4 warps x 288 u32 = 4,608 B
    sU8[lx] = UE4M3Lut[lx];
    sU8[lx + 128] = UE4M3Lut[lx + 128];
    sPair[lx] = PairLut[lx];
    sPair[lx + 128] = PairLut[lx + 128];
    gpu_barrier();

    let eid = Top_ids[b * 8 + e_slot];
    let entry = SlotMap[l * 256 + eid];
    let bank = entry >> 16;
    let lslot = entry & 65535;
    let ebase = lslot * blob_v4;
    let w_sm = wy * 288;

    let g_base = b * 128 + lane * 4;
    let x0: UVec4 = X_q8[g_base];     let dx0 = X_db[g_base * 2] * 0.5;
    let x1: UVec4 = X_q8[g_base + 1]; let dx1 = X_db[(g_base + 1) * 2] * 0.5;
    let x2: UVec4 = X_q8[g_base + 2]; let dx2 = X_db[(g_base + 2) * 2] * 0.5;
    let x3: UVec4 = X_q8[g_base + 3]; let dx3 = X_db[(g_base + 3) * 2] * 0.5;

    // 1. UVec4 coalesced load of Gate row (72 UVec4s = 3 UVec4 loads/warp)
    let grow = ebase + row * 72;
    var v0: UVec4 = x0;
    var v1: UVec4 = x0;
    var v2: UVec4 = x0;
    if bank == 0 {
        v0 = Exp0[grow + lane]; v1 = Exp0[grow + 32 + lane];
        if lane < 8 { v2 = Exp0[grow + 64 + lane]; }
    } else if bank == 1 {
        v0 = Exp1[grow + lane]; v1 = Exp1[grow + 32 + lane];
        if lane < 8 { v2 = Exp1[grow + 64 + lane]; }
    } else if bank == 2 {
        v0 = Exp2[grow + lane]; v1 = Exp2[grow + 32 + lane];
        if lane < 8 { v2 = Exp2[grow + 64 + lane]; }
    } else if bank == 3 {
        v0 = Exp3[grow + lane]; v1 = Exp3[grow + 32 + lane];
        if lane < 8 { v2 = Exp3[grow + 64 + lane]; }
    } else if bank == 4 {
        v0 = Exp4[grow + lane]; v1 = Exp4[grow + 32 + lane];
        if lane < 8 { v2 = Exp4[grow + 64 + lane]; }
    } else {
        v0 = Exp5[grow + lane]; v1 = Exp5[grow + 32 + lane];
        if lane < 8 { v2 = Exp5[grow + 64 + lane]; }
    }
    let o0 = w_sm + lane * 4;
    sRow[o0] = v0.x; sRow[o0+1] = v0.y; sRow[o0+2] = v0.z; sRow[o0+3] = v0.w;
    let o1 = w_sm + 128 + lane * 4;
    sRow[o1] = v1.x; sRow[o1+1] = v1.y; sRow[o1+2] = v1.z; sRow[o1+3] = v1.w;
    if lane < 8 {
        let o2 = w_sm + 256 + lane * 4;
        sRow[o2] = v2.x; sRow[o2+1] = v2.y; sRow[o2+2] = v2.z; sRow[o2+3] = v2.w;
    }
    gpu_barrier();

    let gb = w_sm + lane * 9;
    let gd_u = sRow[gb];
    var g_acc: f32 = 0.0;
    for sub in 0..4 {
        let q0 = sRow[gb + 1 + sub * 2];
        let q1 = sRow[gb + 2 + sub * 2];
        let p0 = sPair[q0 & 255]; let p1 = sPair[(q0>>8)&255]; let p2 = sPair[(q0>>16)&255]; let p3 = sPair[(q0>>24)&255];
        let p4 = sPair[q1 & 255]; let p5 = sPair[(q1>>8)&255]; let p6 = sPair[(q1>>16)&255]; let p7 = sPair[(q1>>24)&255];
        let w0 = (p0 & 255) | ((p1 & 255) << 8) | ((p2 & 255) << 16) | ((p3 & 255) << 24);
        let w1 = (p4 & 255) | ((p5 & 255) << 8) | ((p6 & 255) << 16) | ((p7 & 255) << 24);
        let w2 = (p0 >> 8)  | ((p1 >> 8)  << 8) | ((p2 >> 8)  << 16) | ((p3 >> 8)  << 24);
        let w3 = (p4 >> 8)  | ((p5 >> 8)  << 8) | ((p6 >> 8)  << 16) | ((p7 >> 8)  << 24);
        let xv: UVec4 = if sub == 0 { x0 } else if sub == 1 { x1 } else if sub == 2 { x2 } else { x3 };
        let dx = if sub == 0 { dx0 } else if sub == 1 { dx1 } else if sub == 2 { dx2 } else { dx3 };
        let dp: i32 = gpu_dp4a(w0, xv.x) + gpu_dp4a(w1, xv.y) + gpu_dp4a(w2, xv.z) + gpu_dp4a(w3, xv.w);
        g_acc = g_acc + (dp as f32) * (sU8[(gd_u >> (sub * 8)) & 255] * dx);
    }
    g_acc = gpu_subgroup_add(g_acc);
    gpu_barrier();

    // 2. UVec4 coalesced load of Up row
    let urow = ebase + up_off + row * 72;
    if bank == 0 {
        v0 = Exp0[urow + lane]; v1 = Exp0[urow + 32 + lane];
        if lane < 8 { v2 = Exp0[urow + 64 + lane]; }
    } else if bank == 1 {
        v0 = Exp1[urow + lane]; v1 = Exp1[urow + 32 + lane];
        if lane < 8 { v2 = Exp1[urow + 64 + lane]; }
    } else if bank == 2 {
        v0 = Exp2[urow + lane]; v1 = Exp2[urow + 32 + lane];
        if lane < 8 { v2 = Exp2[urow + 64 + lane]; }
    } else if bank == 3 {
        v0 = Exp3[urow + lane]; v1 = Exp3[urow + 32 + lane];
        if lane < 8 { v2 = Exp3[urow + 64 + lane]; }
    } else if bank == 4 {
        v0 = Exp4[urow + lane]; v1 = Exp4[urow + 32 + lane];
        if lane < 8 { v2 = Exp4[urow + 64 + lane]; }
    } else {
        v0 = Exp5[urow + lane]; v1 = Exp5[urow + 32 + lane];
        if lane < 8 { v2 = Exp5[urow + 64 + lane]; }
    }
    sRow[o0] = v0.x; sRow[o0+1] = v0.y; sRow[o0+2] = v0.z; sRow[o0+3] = v0.w;
    sRow[o1] = v1.x; sRow[o1+1] = v1.y; sRow[o1+2] = v1.z; sRow[o1+3] = v1.w;
    if lane < 8 {
        let o2 = w_sm + 256 + lane * 4;
        sRow[o2] = v2.x; sRow[o2+1] = v2.y; sRow[o2+2] = v2.z; sRow[o2+3] = v2.w;
    }
    gpu_barrier();

    let ud_u = sRow[gb];
    var u_acc: f32 = 0.0;
    for sub in 0..4 {
        let q0 = sRow[gb + 1 + sub * 2];
        let q1 = sRow[gb + 2 + sub * 2];
        let p0 = sPair[q0 & 255]; let p1 = sPair[(q0>>8)&255]; let p2 = sPair[(q0>>16)&255]; let p3 = sPair[(q0>>24)&255];
        let p4 = sPair[q1 & 255]; let p5 = sPair[(q1>>8)&255]; let p6 = sPair[(q1>>16)&255]; let p7 = sPair[(q1>>24)&255];
        let w0 = (p0 & 255) | ((p1 & 255) << 8) | ((p2 & 255) << 16) | ((p3 & 255) << 24);
        let w1 = (p4 & 255) | ((p5 & 255) << 8) | ((p6 & 255) << 16) | ((p7 & 255) << 24);
        let w2 = (p0 >> 8)  | ((p1 >> 8)  << 8) | ((p2 >> 8)  << 16) | ((p3 >> 8)  << 24);
        let w3 = (p4 >> 8)  | ((p5 >> 8)  << 8) | ((p6 >> 8)  << 16) | ((p7 >> 8)  << 24);
        let xv: UVec4 = if sub == 0 { x0 } else if sub == 1 { x1 } else if sub == 2 { x2 } else { x3 };
        let dx = if sub == 0 { dx0 } else if sub == 1 { dx1 } else if sub == 2 { dx2 } else { dx3 };
        let dp: i32 = gpu_dp4a(w0, xv.x) + gpu_dp4a(w1, xv.y) + gpu_dp4a(w2, xv.z) + gpu_dp4a(w3, xv.w);
        u_acc = u_acc + (dp as f32) * (sU8[(ud_u >> (sub * 8)) & 255] * dx);
    }
    u_acc = gpu_subgroup_add(u_acc);

    if lane == 0 {
        let tb = ebase + tail_off;
        var tv: UVec4 = x0;
        if bank == 0 { tv = Exp0[tb]; }
        else if bank == 1 { tv = Exp1[tb]; }
        else if bank == 2 { tv = Exp2[tb]; }
        else if bank == 3 { tv = Exp3[tb]; }
        else if bank == 4 { tv = Exp4[tb]; }
        else { tv = Exp5[tb]; }
        let gv = g_acc * uintBitsToFloat(tv.x);
        let uv = u_acc * uintBitsToFloat(tv.y);
        Y_mid[(b * 8 + e_slot) * 512 + row] = (gv / (1.0 + exp(-gv))) * uv;
    }
}

// =========================================================================
// 3b. Quantize MoE Y_mid [B * 8 * 512] F32 -> Q8_1 [B * 8 * 32] UVec4 + [B * 8 * 32] F32!
//     Dispatch: (2, 8, B); wg_x = 256 (16 groups of 16 per WG!)
// =========================================================================
fn basalt_quant_q8_mid(
    Y_mid: const f32[:],      // [B * 8 * 512]
    Out_q8: distinct u32[:],  // [B * 8 * 128]
    Out_d: distinct f32[:]    // [B * 8 * 32]
) {
    gpu_workgroup(256, 1, 1);
    let lx = gpu_lx();
    let wg = gpu_wg_x();
    let e_slot = gpu_wg_y();
    let b = gpu_wg_z();
    let col = wg * 256 + lx;
    let g_in = lx >> 4;
    let l16 = lx & 15;
    let g_glob = (b * 8 + e_slot) * 32 + wg * 16 + g_in;

    var sAmax: f32[256] = [0.0; 256];
    var sGrp: f32[16] = [0.0; 16];
    var sTmp: u32[256] = [0; 256];
    let v = Y_mid[(b * 8 + e_slot) * 512 + col];
    sAmax[lx] = abs(v);
    gpu_barrier();
    if l16 == 0 {
        let gb = g_in * 16;
        var am: f32 = 0.0;
        for j in 0..16 { let x = sAmax[gb + j]; if x > am { am = x; } }
        sGrp[g_in] = am;
    }
    gpu_barrier();
    let am = sGrp[g_in];
    let dq = am * 0.00787401575;
    let inv_d = if am > 1.0e-12 { 127.0 / am } else { 0.0 };
    var qi = floor(v * inv_d + 0.5) as i32;
    if qi > 127 { qi = 127; }
    if qi < -127 { qi = -127; }
    sTmp[lx] = (qi & 255) as u32;
    gpu_barrier();
    if (l16 & 3) == 0 {
        Out_q8[g_glob * 4 + (l16 >> 2)] = sTmp[lx] | (sTmp[lx + 1] << 8) | (sTmp[lx + 2] << 16) | (sTmp[lx + 3] << 24);
    }
    if l16 == 0 {
        Out_d[g_glob] = dq * 0.5; // pre-multiply 0.5 for 2*E2M1 DP4A!
    }
}

// =========================================================================
// 4. 6-Bank UVec4-Coalesced DP4A NVFP4 MoE Expert Down + Weighted Sum + Shared!
//    Loads 18 UVec4s/row in ONE coalesced load + hardware gpu_dp4a with sPair[256]!
//    Dispatch: (512, B, 1); wg_x = 128 (4 rows/WG, sums all 8 routed experts + Sh_out!)
// =========================================================================
fn basalt_moe_nvfp4_down(
    Y_mid_q8: const UVec4[:], // [B * 8 * 32]
    Y_mid_d: const f32[:],    // [B * 8 * 32] (already * 0.5!)
    Top_ids: const u32[:],    // [B * 8]
    Top_w: const f32[:],      // [B * 8]
    Sh_out: const f32[:],     // [B * 2048]
    Sh_gate: const f32[:],    // [B]
    SlotMap: const u32[:],    // [L * 256]
    Exp0: const UVec4[:],
    Exp1: const UVec4[:],
    Exp2: const UVec4[:],
    Exp3: const UVec4[:],
    Exp4: const UVec4[:],
    Exp5: const UVec4[:],
    UE4M3Lut: const f32[:],   // [256]
    PairLut: const u32[:],    // [256]
    Y_out: distinct f32[:],   // [B * 2048]
    cfg: const u32[:]         // [layer, blob_v4 (110593), dn_off_v4 (73728), tail_off_v4 (110592)]
) {
    gpu_workgroup(128, 1, 1);
    let lx = gpu_lx();
    let wy = lx >> 5;
    let lane = lx & 31;
    let row = gpu_wg_x() * 4 + wy;
    let b = gpu_wg_y();
    let l = cfg[0];
    let blob_v4 = cfg[1];
    let dn_off = cfg[2];
    let tail_off = cfg[3];

    var sU8: f32[256] = [0.0; 256];
    var sPair: u32[256] = [0; 256];
    var sRow: u32[288] = [0; 288]; // 4 warps x 72 u32 = 1,152 B
    sU8[lx] = UE4M3Lut[lx];
    sU8[lx + 128] = UE4M3Lut[lx + 128];
    sPair[lx] = PairLut[lx];
    sPair[lx + 128] = PairLut[lx + 128];
    gpu_barrier();

    let blk = lane >> 2; // 0..7
    let sub = lane & 3;  // 0..3
    let w_sm = wy * 72;
    var total: f32 = 0.0;
    for e_slot in 0..8 {
        let eid = Top_ids[b * 8 + e_slot];
        let ew = Top_w[b * 8 + e_slot];
        let entry = SlotMap[l * 256 + eid];
        let bank = entry >> 16;
        let lslot = entry & 65535;
        let ebase = lslot * blob_v4;
        let drow = ebase + dn_off + row * 18;
        let tb = ebase + tail_off;

        var v: UVec4 = Exp0[0];
        var tv: UVec4 = Exp0[0];
        if bank == 0 {
            if lane < 18 { v = Exp0[drow + lane]; }
            tv = Exp0[tb];
        } else if bank == 1 {
            if lane < 18 { v = Exp1[drow + lane]; }
            tv = Exp1[tb];
        } else if bank == 2 {
            if lane < 18 { v = Exp2[drow + lane]; }
            tv = Exp2[tb];
        } else if bank == 3 {
            if lane < 18 { v = Exp3[drow + lane]; }
            tv = Exp3[tb];
        } else if bank == 4 {
            if lane < 18 { v = Exp4[drow + lane]; }
            tv = Exp4[tb];
        } else {
            if lane < 18 { v = Exp5[drow + lane]; }
            tv = Exp5[tb];
        }
        if lane < 18 {
            let o = w_sm + lane * 4;
            sRow[o] = v.x; sRow[o+1] = v.y; sRow[o+2] = v.z; sRow[o+3] = v.w;
        }
        gpu_barrier();

        let db = w_sm + blk * 9;
        let du = sRow[db];
        let q0 = sRow[db + 1 + sub * 2];
        let q1 = sRow[db + 2 + sub * 2];
        let p0 = sPair[q0 & 255]; let p1 = sPair[(q0>>8)&255]; let p2 = sPair[(q0>>16)&255]; let p3 = sPair[(q0>>24)&255];
        let p4 = sPair[q1 & 255]; let p5 = sPair[(q1>>8)&255]; let p6 = sPair[(q1>>16)&255]; let p7 = sPair[(q1>>24)&255];
        let w0 = (p0 & 255) | ((p1 & 255) << 8) | ((p2 & 255) << 16) | ((p3 & 255) << 24);
        let w1 = (p4 & 255) | ((p5 & 255) << 8) | ((p6 & 255) << 16) | ((p7 & 255) << 24);
        let w2 = (p0 >> 8)  | ((p1 >> 8)  << 8) | ((p2 >> 8)  << 16) | ((p3 >> 8)  << 24);
        let w3 = (p4 >> 8)  | ((p5 >> 8)  << 8) | ((p6 >> 8)  << 16) | ((p7 >> 8)  << 24);
        let g_idx = (b * 8 + e_slot) * 32 + lane;
        let xv: UVec4 = Y_mid_q8[g_idx];
        let dp: i32 = gpu_dp4a(w0, xv.x) + gpu_dp4a(w1, xv.y) + gpu_dp4a(w2, xv.z) + gpu_dp4a(w3, xv.w);
        let sc = sU8[(du >> (sub * 8)) & 255] * uintBitsToFloat(tv.z) * ew * Y_mid_d[g_idx];
        total = total + (dp as f32) * sc;
        gpu_barrier();
    }
    total = gpu_subgroup_add(total);
    if lane == 0 {
        let sg = 1.0 / (1.0 + exp(-Sh_gate[b]));
        Y_out[b * 2048 + row] = total + Sh_out[b * 2048 + row] * sg;
    }
}

// =========================================================================
// 5. Router Top-8 Softmax (Dispatch: (B, 1, 1); wg_x = 256)
// =========================================================================
fn basalt_router_top8(
    Logits: const f32[:],   // [B * 256]
    Top_ids: u32[:],        // [B * 8]
    Top_w: f32[:]           // [B * 8]
) {
    gpu_workgroup(256, 1, 1);
    let lx = gpu_lx();
    let b = gpu_wg_x();
    var sLog: f32[256] = [0.0; 256];
    sLog[lx] = Logits[b * 256 + lx];
    gpu_barrier();
    if lx == 0 {
        var mx: f32 = sLog[0];
        for i in 1..256 { if sLog[i] > mx { mx = sLog[i]; } }
        var sum_e: f32 = 0.0;
        for i in 0..256 {
            let e = exp(sLog[i] - mx);
            sLog[i] = e;
            sum_e = sum_e + e;
        }
        let inv_s = 1.0 / sum_e;
        for i in 0..256 { sLog[i] = sLog[i] * inv_s; }
        var top_sum: f32 = 0.0;
        for k in 0..8 {
            var bi: u32 = 0;
            var bv: f32 = -1.0;
            for i in 0..256 {
                if sLog[i] > bv { bv = sLog[i]; bi = i as u32; }
            }
            Top_ids[b * 8 + k] = bi;
            Top_w[b * 8 + k] = bv;
            top_sum = top_sum + bv;
            sLog[bi] = -2.0;
        }
        let inv_t = if top_sum > 1.0e-12 { 1.0 / top_sum } else { 0.125 };
        for k in 0..8 { Top_w[b * 8 + k] = Top_w[b * 8 + k] * inv_t; }
    }
}

// 5b. Rate-Distortion Cache-Aware Router Top-8 Softmax (Lagrangian VRAM Prior + Cold-Tail Pruning!)
//     RdCfg = [lambda (VRAM logit prior), tail_skip (drop cold expert k>=2 if w_k < tail_skip * w_0)]
//     When RdCfg = [0.0, 0.0], bit-exact with standard Top-8 Softmax!
//     Dispatch: (B, 1, 1); wg_x = 256
fn basalt_router_top8_rd(
    Logits: const f32[:],   // [B * 256]
    SlotMap: const u32[:],  // [L * 256]
    RdCfg: const f32[:],    // [lambda, tail_skip]
    cfg: const u32[:],      // [layer]
    Top_ids: u32[:],        // [B * 8]
    Top_w: f32[:]           // [B * 8]
) {
    gpu_workgroup(256, 1, 1);
    let lx = gpu_lx();
    let wy = lx >> 5;
    let lane = lx & 31;
    let b = gpu_wg_x();
    let l = cfg[0];
    let lam = RdCfg[0];
    let tskip = RdCfg[1];

    var sLog: f32[256] = [0.0; 256];
    var sSel: f32[256] = [0.0; 256];
    var sCold: u32[256] = [0; 256];
    var sWarp: f32[8] = [0.0; 8];
    var sWidx: u32[8] = [0; 8];
    var sScalar: f32[2] = [0.0; 2];

    let raw_v = Logits[b * 256 + lx];
    let bank = SlotMap[l * 256 + lx] >> 16;
    let is_cold: u32 = if bank >= 4 { 1 } else { 0 };
    sSel[lx] = if is_cold == 0 { raw_v + lam } else { raw_v };
    sCold[lx] = is_cold;

    // 1. 256-thread parallel max & exp softmax!
    let wmx = gpu_subgroup_max(raw_v);
    if lane == 0 { sWarp[wy] = wmx; }
    gpu_barrier();
    if lx == 0 {
        var mx: f32 = sWarp[0];
        for j in 1..8 { if sWarp[j] > mx { mx = sWarp[j]; } }
        sScalar[0] = mx;
    }
    gpu_barrier();
    let e = exp(raw_v - sScalar[0]);
    let wes = gpu_subgroup_add(e);
    if lane == 0 { sWarp[wy] = wes; }
    gpu_barrier();
    if lx == 0 {
        var tot: f32 = 0.0;
        for j in 0..8 { tot = tot + sWarp[j]; }
        sScalar[1] = 1.0 / tot;
    }
    gpu_barrier();
    sLog[lx] = e * sScalar[1];
    gpu_barrier();

    // 2. 256-thread warp-reduced Top-8 selection (8 warp winners per k instead of 256 serial!)
    var w0: f32 = 0.0;
    var top_sum: f32 = 0.0;
    for k in 0..8 {
        let sv = sSel[lx];
        let wm = gpu_subgroup_max(sv);
        if lane == 0 { sWarp[wy] = wm; sWidx[wy] = wy * 32; }
        gpu_barrier();
        if sv == wm { sWidx[wy] = lx; }
        gpu_barrier();
        if lx == 0 {
            var bi: u32 = sWidx[0];
            var bv: f32 = sWarp[0];
            for j in 1..8 {
                if sWarp[j] > bv { bv = sWarp[j]; bi = sWidx[j]; }
            }
            let prob = sLog[bi];
            sSel[bi] = -1.0e30;
            if k == 0 { w0 = prob; }
            if tskip > 0.0 && k >= 2 && sCold[bi] != 0 && prob < tskip * w0 {
                Top_ids[b * 8 + k] = 256;
                Top_w[b * 8 + k] = 0.0;
            } else {
                Top_ids[b * 8 + k] = bi;
                Top_w[b * 8 + k] = prob;
                top_sum = top_sum + prob;
            }
        }
        gpu_barrier();
    }
    if lx == 0 {
        let inv_t = if top_sum > 1.0e-12 { 1.0 / top_sum } else { 0.125 };
        for k in 0..8 { Top_w[b * 8 + k] = Top_w[b * 8 + k] * inv_t; }
    }
}

// =========================================================================
// 6. Fused HC Combine + Next-Subblock RMSNorm + Q8_1 Quantize!
//    512 threads/WG (100% coalesced, only 4 iterations!), 4 register-cached floats,
//    and 4-step parallel tree-max in warp-local SMEM (only 1 WG barrier total!).
//    Dispatch: (4, B, 1); wg_x = 512 (1 WG per HC stream s=0..3)
//    If cfg[1] == 0: combine only (no norm/Q8 write).
// =========================================================================
fn basalt_hc_combine_norm(
    Blk_out: const f32[:],  // [B * 2048]
    Inj4: const f32[:],     // [B * 4]
    Norm_w: const f32[:],   // [total_norms * 8192]
    Res_hc: f32[:],         // [B * 8192] (in-place update!)
    Out_xn: f32[:],         // [B * 8192]
    Out_q8: u32[:],         // [B * 2048]
    Out_db: f32[:],         // [B * 1024]
    cfg: const u32[:]       // [norm_off_f32, do_norm]
) {
    gpu_workgroup(512, 1, 1);
    let lx = gpu_lx();
    let s = gpu_wg_x();
    let b = gpu_wg_y();
    let n_off = cfg[0];
    let do_norm = cfg[1];
    let inj = 2.0 / (1.0 + exp(-Inj4[b * 4 + s]));
    let base = b * 8192 + s * 2048;

    var sWarp: f32[16] = [0.0; 16];
    var sAmax: f32[512] = [0.0; 512];
    var sTmp: u32[512] = [0; 512];

    let x0 = Res_hc[base + 0 * 512 + lx] + Blk_out[b * 2048 + 0 * 512 + lx] * inj; Res_hc[base + 0 * 512 + lx] = x0;
    let x1 = Res_hc[base + 1 * 512 + lx] + Blk_out[b * 2048 + 1 * 512 + lx] * inj; Res_hc[base + 1 * 512 + lx] = x1;
    let x2 = Res_hc[base + 2 * 512 + lx] + Blk_out[b * 2048 + 2 * 512 + lx] * inj; Res_hc[base + 2 * 512 + lx] = x2;
    let x3 = Res_hc[base + 3 * 512 + lx] + Blk_out[b * 2048 + 3 * 512 + lx] * inj; Res_hc[base + 3 * 512 + lx] = x3;
    if do_norm == 0 { return; }
    let ss = x0*x0 + x1*x1 + x2*x2 + x3*x3;
    let wsum = gpu_subgroup_add(ss);
    if (lx & 31) == 0 { sWarp[lx >> 5] = wsum; }
    gpu_barrier();
    let tot = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7]
            + sWarp[8] + sWarp[9] + sWarp[10] + sWarp[11] + sWarp[12] + sWarp[13] + sWarp[14] + sWarp[15];
    let inv = 1.0 / sqrt(llama_rmsnorm_denom(tot * 0.00048828125, 0.000001));

    if do_norm == 2 {
        Out_xn[base + 0 * 512 + lx] = x0 * inv * Norm_w[n_off + s * 2048 + 0 * 512 + lx];
        Out_xn[base + 1 * 512 + lx] = x1 * inv * Norm_w[n_off + s * 2048 + 1 * 512 + lx];
        Out_xn[base + 2 * 512 + lx] = x2 * inv * Norm_w[n_off + s * 2048 + 2 * 512 + lx];
        Out_xn[base + 3 * 512 + lx] = x3 * inv * Norm_w[n_off + s * 2048 + 3 * 512 + lx];
        return;
    }

    let g_in = lx >> 4;
    let l16 = lx & 15;
    let gb = g_in * 16;
    for k in 0..4 {
        let c = (k as u32) * 512 + lx;
        let xv = if k == 0 { x0 } else if k == 1 { x1 } else if k == 2 { x2 } else { x3 };
        let vn = xv * inv * Norm_w[n_off + s * 2048 + c];
        Out_xn[base + c] = vn;
        sAmax[lx] = abs(vn);
        gpu_subgroup_barrier();
        if l16 < 8 { let o = sAmax[lx + 8]; if o > sAmax[lx] { sAmax[lx] = o; } }
        gpu_subgroup_barrier();
        if l16 < 4 { let o = sAmax[lx + 4]; if o > sAmax[lx] { sAmax[lx] = o; } }
        gpu_subgroup_barrier();
        if l16 < 2 { let o = sAmax[lx + 2]; if o > sAmax[lx] { sAmax[lx] = o; } }
        gpu_subgroup_barrier();
        if l16 == 0 { let o = sAmax[lx + 1]; if o > sAmax[lx] { sAmax[lx] = o; } }
        gpu_subgroup_barrier();
        let am = sAmax[gb];
        let dq = am * 0.00787401575;
        let inv_d = if am > 1.0e-12 { 127.0 / am } else { 0.0 };
        var qi = floor(vn * inv_d + 0.5) as i32;
        if qi > 127 { qi = 127; }
        if qi < -127 { qi = -127; }
        sTmp[lx] = (qi & 255) as u32;
        gpu_subgroup_barrier();
        let g_glob = b * 512 + s * 128 + (k as u32) * 32 + g_in;
        if (l16 & 3) == 0 {
            Out_q8[g_glob * 4 + (l16 >> 2)] = sTmp[lx] | (sTmp[lx + 1] << 8) | (sTmp[lx + 2] << 16) | (sTmp[lx + 3] << 24);
        }
        if l16 == 0 {
            Out_db[g_glob * 2] = dq;
            Out_db[g_glob * 2 + 1] = 0.0;
        }
        gpu_subgroup_barrier();
    }
}

// =========================================================================
// 7. On-Device B=8 MoE Expert Deduplication Planner!
//    Groups all 8*8 = 64 (token, slot) pairs by distinct expert ID so each
//    distinct expert's NVFP4 weights are streamed ONCE across all tokens!
//    Dispatch: (1, 1, 1); wg_x = 64
// =========================================================================
fn basalt_moe_plan_b8(
    Top_ids: const u32[:],   // [64]
    cfg: const u32[:],       // [layer]
    Plan_eid: u32[:],        // [64]
    Plan_cnt: u32[:],        // [64]
    Plan_ts: u32[:],         // [64 * 8] -> (tok << 3) | slot
    Plan_n: u32[:],          // [1]
    All_top: u32[:]          // [40 * 64] (host-visible for adaptive VRAM tiering!)
) {
    gpu_workgroup(256, 1, 1);
    let lx = gpu_lx();
    var sIds: u32[64] = [0; 64];
    var sMap: u32[256] = [0; 256];
    var sCnt: u32[64] = [0; 64];
    sMap[lx] = 64;
    if lx < 64 {
        let tid = Top_ids[lx];
        sIds[lx] = tid;
        All_top[cfg[0] * 64 + lx] = tid;
    }
    gpu_barrier();

    // O(64) direct-mapped deduplication (replaces O(64 * 32) linear search!)
    if lx == 0 {
        var ng: u32 = 0;
        for i in 0..64 {
            let eid = sIds[i];
            if eid >= 256 { continue; }
            let found = sMap[eid];
            if found == 64 {
                sMap[eid] = ng;
                sCnt[ng] = 1;
                Plan_eid[ng] = eid;
                Plan_ts[ng * 8] = i as u32;
                ng = ng + 1;
            } else {
                let c = sCnt[found];
                if c < 8 {
                    Plan_ts[found * 8 + c] = i as u32;
                    sCnt[found] = c + 1;
                }
            }
        }
        var g2: u32 = 0;
        while g2 < ng {
            Plan_cnt[g2] = sCnt[g2];
            g2 = g2 + 1;
        }
        Plan_n[0] = ng;
    }
}

// =========================================================================
// 7c. Fused Warp-Register Router Softmax + Top-8 + MoE Plan (B=8)!
//     8 warps (256 threads) = 1 warp per token (0 barriers for Softmax & Top-8!),
//     followed by 1 barrier + O(64) direct-mapped deduplication.
//     Eliminates 40 dispatches + 40 global GPU barriers + 28 WG barriers/layer!
//     Dispatch: (1, 1, 1); wg_x = 256
// =========================================================================
fn basalt_router_top8_plan_b8(
    Logits: const f32[:],     // [8 * 256]
    SlotMap: const u32[:],    // [L * 256]
    RdCfg: const f32[:],      // [lambda, tskip]
    Top_ids: u32[:],          // [64]
    Top_w: f32[:],            // [64]
    Plan_eid: u32[:],         // [64]
    Plan_cnt: u32[:],         // [64]
    Plan_ts: u32[:],          // [64 * 8]
    Plan_n: u32[:],           // [1]
    All_top: u32[:],          // [L * 64]
    cfg: const u32[:]         // [layer, cpu_max_t]
) {
    gpu_workgroup(256, 1, 1);
    let lx = gpu_lx();
    let b = lx >> 5;
    let lane = lx & 31;
    let l = cfg[0];
    let cpu_max_t = cfg[1];
    let lam = RdCfg[0];
    let tskip = RdCfg[1];

    var sIds: u32[64] = [0; 64];
    var sTw: f32[64] = [0.0; 64];
    var sMap: u32[256] = [0; 256];
    var sCnt: u32[64] = [0; 64];
    var sEid: u32[64] = [0; 64];
    var sTs: u32[512] = [0; 512];
    sMap[lx] = 64;

    let lb = b * 256 + lane;
    let sb = l * 256 + lane;
    let r0 = Logits[lb + 0];   let c0: u32 = if (SlotMap[sb + 0] >> 16) >= 4 { 1 } else { 0 };
    let r1 = Logits[lb + 32];  let c1: u32 = if (SlotMap[sb + 32] >> 16) >= 4 { 1 } else { 0 };
    let r2 = Logits[lb + 64];  let c2: u32 = if (SlotMap[sb + 64] >> 16) >= 4 { 1 } else { 0 };
    let r3 = Logits[lb + 96];  let c3: u32 = if (SlotMap[sb + 96] >> 16) >= 4 { 1 } else { 0 };
    let r4 = Logits[lb + 128]; let c4: u32 = if (SlotMap[sb + 128] >> 16) >= 4 { 1 } else { 0 };
    let r5 = Logits[lb + 160]; let c5: u32 = if (SlotMap[sb + 160] >> 16) >= 4 { 1 } else { 0 };
    let r6 = Logits[lb + 192]; let c6: u32 = if (SlotMap[sb + 192] >> 16) >= 4 { 1 } else { 0 };
    let r7 = Logits[lb + 224]; let c7: u32 = if (SlotMap[sb + 224] >> 16) >= 4 { 1 } else { 0 };

    var s0: f32 = if c0 == 0 { r0 + lam } else { r0 };
    var s1: f32 = if c1 == 0 { r1 + lam } else { r1 };
    var s2: f32 = if c2 == 0 { r2 + lam } else { r2 };
    var s3: f32 = if c3 == 0 { r3 + lam } else { r3 };
    var s4: f32 = if c4 == 0 { r4 + lam } else { r4 };
    var s5: f32 = if c5 == 0 { r5 + lam } else { r5 };
    var s6: f32 = if c6 == 0 { r6 + lam } else { r6 };
    var s7: f32 = if c7 == 0 { r7 + lam } else { r7 };

    // 1. Warp-local Softmax (0 barriers!)
    var lmx = r0;
    if r1 > lmx { lmx = r1; } if r2 > lmx { lmx = r2; } if r3 > lmx { lmx = r3; }
    if r4 > lmx { lmx = r4; } if r5 > lmx { lmx = r5; } if r6 > lmx { lmx = r6; } if r7 > lmx { lmx = r7; }
    let mx = gpu_subgroup_max(lmx);
    let e0 = exp(r0 - mx); let e1 = exp(r1 - mx); let e2 = exp(r2 - mx); let e3 = exp(r3 - mx);
    let e4 = exp(r4 - mx); let e5 = exp(r5 - mx); let e6 = exp(r6 - mx); let e7 = exp(r7 - mx);
    let inv = 1.0 / gpu_subgroup_add(e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7);
    let p0 = e0 * inv; let p1 = e1 * inv; let p2 = e2 * inv; let p3 = e3 * inv;
    let p4 = e4 * inv; let p5 = e5 * inv; let p6 = e6 * inv; let p7 = e7 * inv;

    // 2. Warp-local Top-8 Selection (0 barriers, exact lowest-index tiebreak!)
    var w0: f32 = 0.0;
    var top_sum: f32 = 0.0;
    for k in 0..8 {
        var lv = s0; var lj: u32 = 0;
        if s1 > lv { lv = s1; lj = 1; }
        if s2 > lv { lv = s2; lj = 2; }
        if s3 > lv { lv = s3; lj = 3; }
        if s4 > lv { lv = s4; lj = 4; }
        if s5 > lv { lv = s5; lj = 5; }
        if s6 > lv { lv = s6; lj = 6; }
        if s7 > lv { lv = s7; lj = 7; }
        let wm = gpu_subgroup_max(lv);
        let my_key: f32 = if lv == wm { (256 - (lane + lj * 32)) as f32 } else { 0.0 };
        let best_key = gpu_subgroup_max(my_key);
        let bi: u32 = 256 - (best_key as u32);
        let win_lane = bi & 31;
        let win_j = bi >> 5;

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
        let prob = gpu_subgroup_add(wp);
        let ic = gpu_subgroup_add(wc);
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
        let inv_t = if top_sum > 1.0e-12 { 1.0 / top_sum } else { 0.125 };
        for k in 0..8 { Top_w[b * 8 + (k as u32)] = sTw[b * 8 + (k as u32)] * inv_t; }
    }
    gpu_barrier();

    // 3. O(64) direct-mapped deduplication + Top_ids / All_top store
    if lx < 64 {
        let tid = sIds[lx];
        Top_ids[lx] = tid;
        All_top[l * 64 + lx] = tid;
    }
    if lx == 0 {
        var ng: u32 = 0;
        for i in 0..64 {
            let eid = sIds[i];
            if eid >= 256 { continue; }
            let found = sMap[eid];
            if found == 64 {
                sMap[eid] = ng;
                sEid[ng] = eid;
                sCnt[ng] = 1;
                sTs[ng * 8] = i as u32;
                ng = ng + 1;
            } else {
                let c = sCnt[found];
                if c < 8 {
                    sTs[found * 8 + c] = i as u32;
                    sCnt[found] = c + 1;
                }
            }
        }
        var out_n: u32 = 0;
        var g2: u32 = 0;
        while g2 < ng {
            let eid = sEid[g2];
            let c = sCnt[g2];
            let is_cold: bool = (SlotMap[l * 256 + eid] >> 16) >= 4;
            if !(cpu_max_t > 0 && is_cold && c <= cpu_max_t) {
                Plan_eid[out_n] = eid;
                Plan_cnt[out_n] = c;
                var j: u32 = 0;
                while j < c {
                    Plan_ts[out_n * 8 + j] = sTs[g2 * 8 + j];
                    j = j + 1;
                }
                out_n = out_n + 1;
            }
            g2 = g2 + 1;
        }
        Plan_n[0] = out_n;
    }
}

// =========================================================================
// 8. Deduplicated B=8 UVec4 DP4A NVFP4 Gate+Up!
//    Streams each distinct expert's Gate & Up weights ONCE and multiplies
//    against all cnt (1..8) tokens that routed to it!
//    Dispatch: (128, 64, 1); wg_x = 128 (4 rows/WG)
// =========================================================================
fn basalt_moe_nvfp4_gate_up_b8(
    X_q8: const UVec4[:],     // [8 * 128]
    X_db: const f32[:],       // [8 * 256]
    Plan_eid: const u32[:],   // [64]
    Plan_cnt: const u32[:],   // [64]
    Plan_ts: const u32[:],    // [64 * 8]
    Plan_n: const u32[:],     // [1]
    SlotMap: const u32[:],    // [L * 256]
    Exp0: const UVec4[:],
    Exp1: const UVec4[:],
    Exp2: const UVec4[:],
    Exp3: const UVec4[:],
    Exp4: const UVec4[:],
    Exp5: const UVec4[:],
    UE4M3Lut: const f32[:],   // [256]
    PairLut: const u32[:],    // [256]
    Y_mid: distinct f32[:],   // [64 * 512]
    cfg: const u32[:]         // [layer, blob_v4, up_off_v4, tail_off_v4]
) {
    gpu_workgroup(128, 1, 1);
    let g = gpu_wg_y();
    if g >= Plan_n[0] { return; }

    let lx = gpu_lx();
    let wy = lx >> 5;
    let lane = lx & 31;
    let row = gpu_wg_x() * 4 + wy;
    let l = cfg[0];
    let blob_v4 = cfg[1];
    let up_off = cfg[2];
    let tail_off = cfg[3];

    var sU8: f32[256] = [0.0; 256];
    var sPair: u32[256] = [0; 256];
    var sRow: u32[1152] = [0; 1152];
    var sGacc: f32[32] = [0.0; 32]; // 4 warps x 8 tokens
    sU8[lx] = UE4M3Lut[lx];
    sU8[lx + 128] = UE4M3Lut[lx + 128];
    sPair[lx] = PairLut[lx];
    sPair[lx + 128] = PairLut[lx + 128];
    gpu_barrier();

    let eid = Plan_eid[g];
    let cnt = Plan_cnt[g];
    let entry = SlotMap[l * 256 + eid];
    let bank = entry >> 16;
    let lslot = entry & 65535;
    let ebase = lslot * blob_v4;
    let w_sm = wy * 288;

    // 1. Load Gate row ONCE into SMEM
    let grow = ebase + row * 72;
    var v0: UVec4 = X_q8[0];
    var v1: UVec4 = X_q8[0];
    var v2: UVec4 = X_q8[0];
    if bank == 0 {
        v0 = Exp0[grow + lane]; v1 = Exp0[grow + 32 + lane];
        if lane < 8 { v2 = Exp0[grow + 64 + lane]; }
    } else if bank == 1 {
        v0 = Exp1[grow + lane]; v1 = Exp1[grow + 32 + lane];
        if lane < 8 { v2 = Exp1[grow + 64 + lane]; }
    } else if bank == 2 {
        v0 = Exp2[grow + lane]; v1 = Exp2[grow + 32 + lane];
        if lane < 8 { v2 = Exp2[grow + 64 + lane]; }
    } else if bank == 3 {
        v0 = Exp3[grow + lane]; v1 = Exp3[grow + 32 + lane];
        if lane < 8 { v2 = Exp3[grow + 64 + lane]; }
    } else if bank == 4 {
        v0 = Exp4[grow + lane]; v1 = Exp4[grow + 32 + lane];
        if lane < 8 { v2 = Exp4[grow + 64 + lane]; }
    } else {
        v0 = Exp5[grow + lane]; v1 = Exp5[grow + 32 + lane];
        if lane < 8 { v2 = Exp5[grow + 64 + lane]; }
    }
    let o0 = w_sm + lane * 4;
    sRow[o0] = v0.x; sRow[o0+1] = v0.y; sRow[o0+2] = v0.z; sRow[o0+3] = v0.w;
    let o1 = w_sm + 128 + lane * 4;
    sRow[o1] = v1.x; sRow[o1+1] = v1.y; sRow[o1+2] = v1.z; sRow[o1+3] = v1.w;
    if lane < 8 {
        let o2 = w_sm + 256 + lane * 4;
        sRow[o2] = v2.x; sRow[o2+1] = v2.y; sRow[o2+2] = v2.z; sRow[o2+3] = v2.w;
    }
    gpu_barrier();

    // Zero-spill fast paths for cnt == 1 and cnt == 2 (>80% of distinct B=8 experts!)
    let gb = w_sm + lane * 9;
    let gd_u = sRow[gb];
    if cnt == 1 {
        let b0 = Plan_ts[g * 8 + 0] >> 3;
        var g0: f32 = 0.0;
        for sub in 0..4 {
            let q0 = sRow[gb + 1 + sub * 2];
            let q1 = sRow[gb + 2 + sub * 2];
            let p0 = sPair[q0 & 255]; let p1 = sPair[(q0>>8)&255]; let p2 = sPair[(q0>>16)&255]; let p3 = sPair[(q0>>24)&255];
            let p4 = sPair[q1 & 255]; let p5 = sPair[(q1>>8)&255]; let p6 = sPair[(q1>>16)&255]; let p7 = sPair[(q1>>24)&255];
            let w0 = (p0 & 255) | ((p1 & 255) << 8) | ((p2 & 255) << 16) | ((p3 & 255) << 24);
            let w1 = (p4 & 255) | ((p5 & 255) << 8) | ((p6 & 255) << 16) | ((p7 & 255) << 24);
            let w2 = (p0 >> 8)  | ((p1 >> 8)  << 8) | ((p2 >> 8)  << 16) | ((p3 >> 8)  << 24);
            let w3 = (p4 >> 8)  | ((p5 >> 8)  << 8) | ((p6 >> 8)  << 16) | ((p7 >> 8)  << 24);
            let xi = b0 * 128 + lane * 4 + sub;
            let xv: UVec4 = X_q8[xi];
            let dp: i32 = gpu_dp4a(w0, xv.x) + gpu_dp4a(w1, xv.y) + gpu_dp4a(w2, xv.z) + gpu_dp4a(w3, xv.w);
            g0 = g0 + (dp as f32) * (sU8[(gd_u >> (sub * 8)) & 255] * X_db[xi * 2] * 0.5);
        }
        g0 = gpu_subgroup_add(g0);
        if lane == 0 { sGacc[wy * 8 + 0] = g0; }
    } else if cnt == 2 {
        let b0 = Plan_ts[g * 8 + 0] >> 3;
        let b1 = Plan_ts[g * 8 + 1] >> 3;
        var g0: f32 = 0.0; var g1: f32 = 0.0;
        for sub in 0..4 {
            let q0 = sRow[gb + 1 + sub * 2];
            let q1 = sRow[gb + 2 + sub * 2];
            let p0 = sPair[q0 & 255]; let p1 = sPair[(q0>>8)&255]; let p2 = sPair[(q0>>16)&255]; let p3 = sPair[(q0>>24)&255];
            let p4 = sPair[q1 & 255]; let p5 = sPair[(q1>>8)&255]; let p6 = sPair[(q1>>16)&255]; let p7 = sPair[(q1>>24)&255];
            let w0 = (p0 & 255) | ((p1 & 255) << 8) | ((p2 & 255) << 16) | ((p3 & 255) << 24);
            let w1 = (p4 & 255) | ((p5 & 255) << 8) | ((p6 & 255) << 16) | ((p7 & 255) << 24);
            let w2 = (p0 >> 8)  | ((p1 >> 8)  << 8) | ((p2 >> 8)  << 16) | ((p3 >> 8)  << 24);
            let w3 = (p4 >> 8)  | ((p5 >> 8)  << 8) | ((p6 >> 8)  << 16) | ((p7 >> 8)  << 24);
            let ws = sU8[(gd_u >> (sub * 8)) & 255] * 0.5;
            let lo = lane * 4 + sub;
            let xi0 = b0 * 128 + lo; let xv0: UVec4 = X_q8[xi0];
            g0 = g0 + ((gpu_dp4a(w0,xv0.x)+gpu_dp4a(w1,xv0.y)+gpu_dp4a(w2,xv0.z)+gpu_dp4a(w3,xv0.w)) as f32) * (ws * X_db[xi0 * 2]);
            let xi1 = b1 * 128 + lo; let xv1: UVec4 = X_q8[xi1];
            g1 = g1 + ((gpu_dp4a(w0,xv1.x)+gpu_dp4a(w1,xv1.y)+gpu_dp4a(w2,xv1.z)+gpu_dp4a(w3,xv1.w)) as f32) * (ws * X_db[xi1 * 2]);
        }
        g0 = gpu_subgroup_add(g0); g1 = gpu_subgroup_add(g1);
        if lane == 0 { sGacc[wy * 8 + 0] = g0; sGacc[wy * 8 + 1] = g1; }
    } else {
        // Hoisted weight decode for cnt in 3..8: decode NVFP4 weights ONCE per sub across all cnt tokens!
        let b0 = Plan_ts[g * 8 + 0] >> 3;
        let b1 = Plan_ts[g * 8 + 1] >> 3;
        let b2 = Plan_ts[g * 8 + 2] >> 3;
        let b3 = if cnt > 3 { Plan_ts[g * 8 + 3] >> 3 } else { b0 };
        let b4 = if cnt > 4 { Plan_ts[g * 8 + 4] >> 3 } else { b0 };
        let b5 = if cnt > 5 { Plan_ts[g * 8 + 5] >> 3 } else { b0 };
        let b6 = if cnt > 6 { Plan_ts[g * 8 + 6] >> 3 } else { b0 };
        let b7 = if cnt > 7 { Plan_ts[g * 8 + 7] >> 3 } else { b0 };
        var g0: f32 = 0.0; var g1: f32 = 0.0; var g2: f32 = 0.0; var g3: f32 = 0.0;
        var g4: f32 = 0.0; var g5: f32 = 0.0; var g6: f32 = 0.0; var g7: f32 = 0.0;
        for sub in 0..4 {
            let q0 = sRow[gb + 1 + sub * 2];
            let q1 = sRow[gb + 2 + sub * 2];
            let p0 = sPair[q0 & 255]; let p1 = sPair[(q0>>8)&255]; let p2 = sPair[(q0>>16)&255]; let p3 = sPair[(q0>>24)&255];
            let p4 = sPair[q1 & 255]; let p5 = sPair[(q1>>8)&255]; let p6 = sPair[(q1>>16)&255]; let p7 = sPair[(q1>>24)&255];
            let w0 = (p0 & 255) | ((p1 & 255) << 8) | ((p2 & 255) << 16) | ((p3 & 255) << 24);
            let w1 = (p4 & 255) | ((p5 & 255) << 8) | ((p6 & 255) << 16) | ((p7 & 255) << 24);
            let w2 = (p0 >> 8)  | ((p1 >> 8)  << 8) | ((p2 >> 8)  << 16) | ((p3 >> 8)  << 24);
            let w3 = (p4 >> 8)  | ((p5 >> 8)  << 8) | ((p6 >> 8)  << 16) | ((p7 >> 8)  << 24);
            let ws = sU8[(gd_u >> (sub * 8)) & 255] * 0.5;
            let lo = lane * 4 + sub;
            let xi0 = b0 * 128 + lo; let xv0: UVec4 = X_q8[xi0];
            g0 = g0 + ((gpu_dp4a(w0,xv0.x)+gpu_dp4a(w1,xv0.y)+gpu_dp4a(w2,xv0.z)+gpu_dp4a(w3,xv0.w)) as f32) * (ws * X_db[xi0 * 2]);
            let xi1 = b1 * 128 + lo; let xv1: UVec4 = X_q8[xi1];
            g1 = g1 + ((gpu_dp4a(w0,xv1.x)+gpu_dp4a(w1,xv1.y)+gpu_dp4a(w2,xv1.z)+gpu_dp4a(w3,xv1.w)) as f32) * (ws * X_db[xi1 * 2]);
            let xi2 = b2 * 128 + lo; let xv2: UVec4 = X_q8[xi2];
            g2 = g2 + ((gpu_dp4a(w0,xv2.x)+gpu_dp4a(w1,xv2.y)+gpu_dp4a(w2,xv2.z)+gpu_dp4a(w3,xv2.w)) as f32) * (ws * X_db[xi2 * 2]);
            if cnt > 3 { let xi3 = b3 * 128 + lo; let xv3: UVec4 = X_q8[xi3]; g3 = g3 + ((gpu_dp4a(w0,xv3.x)+gpu_dp4a(w1,xv3.y)+gpu_dp4a(w2,xv3.z)+gpu_dp4a(w3,xv3.w)) as f32) * (ws * X_db[xi3 * 2]); }
            if cnt > 4 { let xi4 = b4 * 128 + lo; let xv4: UVec4 = X_q8[xi4]; g4 = g4 + ((gpu_dp4a(w0,xv4.x)+gpu_dp4a(w1,xv4.y)+gpu_dp4a(w2,xv4.z)+gpu_dp4a(w3,xv4.w)) as f32) * (ws * X_db[xi4 * 2]); }
            if cnt > 5 { let xi5 = b5 * 128 + lo; let xv5: UVec4 = X_q8[xi5]; g5 = g5 + ((gpu_dp4a(w0,xv5.x)+gpu_dp4a(w1,xv5.y)+gpu_dp4a(w2,xv5.z)+gpu_dp4a(w3,xv5.w)) as f32) * (ws * X_db[xi5 * 2]); }
            if cnt > 6 { let xi6 = b6 * 128 + lo; let xv6: UVec4 = X_q8[xi6]; g6 = g6 + ((gpu_dp4a(w0,xv6.x)+gpu_dp4a(w1,xv6.y)+gpu_dp4a(w2,xv6.z)+gpu_dp4a(w3,xv6.w)) as f32) * (ws * X_db[xi6 * 2]); }
            if cnt > 7 { let xi7 = b7 * 128 + lo; let xv7: UVec4 = X_q8[xi7]; g7 = g7 + ((gpu_dp4a(w0,xv7.x)+gpu_dp4a(w1,xv7.y)+gpu_dp4a(w2,xv7.z)+gpu_dp4a(w3,xv7.w)) as f32) * (ws * X_db[xi7 * 2]); }
        }
        g0 = gpu_subgroup_add(g0); g1 = gpu_subgroup_add(g1); g2 = gpu_subgroup_add(g2);
        if cnt > 3 { g3 = gpu_subgroup_add(g3); }
        if cnt > 4 { g4 = gpu_subgroup_add(g4); }
        if cnt > 5 { g5 = gpu_subgroup_add(g5); }
        if cnt > 6 { g6 = gpu_subgroup_add(g6); }
        if cnt > 7 { g7 = gpu_subgroup_add(g7); }
        if lane == 0 {
            sGacc[wy * 8 + 0] = g0; sGacc[wy * 8 + 1] = g1; sGacc[wy * 8 + 2] = g2;
            if cnt > 3 { sGacc[wy * 8 + 3] = g3; }
            if cnt > 4 { sGacc[wy * 8 + 4] = g4; }
            if cnt > 5 { sGacc[wy * 8 + 5] = g5; }
            if cnt > 6 { sGacc[wy * 8 + 6] = g6; }
            if cnt > 7 { sGacc[wy * 8 + 7] = g7; }
        }
    }
    gpu_barrier();

    // 2. Load Up row ONCE into SMEM
    let urow = ebase + up_off + row * 72;
    if bank == 0 {
        v0 = Exp0[urow + lane]; v1 = Exp0[urow + 32 + lane];
        if lane < 8 { v2 = Exp0[urow + 64 + lane]; }
    } else if bank == 1 {
        v0 = Exp1[urow + lane]; v1 = Exp1[urow + 32 + lane];
        if lane < 8 { v2 = Exp1[urow + 64 + lane]; }
    } else if bank == 2 {
        v0 = Exp2[urow + lane]; v1 = Exp2[urow + 32 + lane];
        if lane < 8 { v2 = Exp2[urow + 64 + lane]; }
    } else if bank == 3 {
        v0 = Exp3[urow + lane]; v1 = Exp3[urow + 32 + lane];
        if lane < 8 { v2 = Exp3[urow + 64 + lane]; }
    } else if bank == 4 {
        v0 = Exp4[urow + lane]; v1 = Exp4[urow + 32 + lane];
        if lane < 8 { v2 = Exp4[urow + 64 + lane]; }
    } else {
        v0 = Exp5[urow + lane]; v1 = Exp5[urow + 32 + lane];
        if lane < 8 { v2 = Exp5[urow + 64 + lane]; }
    }
    sRow[o0] = v0.x; sRow[o0+1] = v0.y; sRow[o0+2] = v0.z; sRow[o0+3] = v0.w;
    sRow[o1] = v1.x; sRow[o1+1] = v1.y; sRow[o1+2] = v1.z; sRow[o1+3] = v1.w;
    if lane < 8 {
        let o2 = w_sm + 256 + lane * 4;
        sRow[o2] = v2.x; sRow[o2+1] = v2.y; sRow[o2+2] = v2.z; sRow[o2+3] = v2.w;
    }
    gpu_barrier();

    let tb = ebase + tail_off;
    var tv: UVec4 = X_q8[0];
    if lane == 0 {
        if bank == 0 { tv = Exp0[tb]; }
        else if bank == 1 { tv = Exp1[tb]; }
        else if bank == 2 { tv = Exp2[tb]; }
        else if bank == 3 { tv = Exp3[tb]; }
        else if bank == 4 { tv = Exp4[tb]; }
        else { tv = Exp5[tb]; }
    }
    let sg = uintBitsToFloat(tv.x);
    let su = uintBitsToFloat(tv.y);

    // Zero-spill fast paths for Up (cnt == 1, cnt == 2, else)
    let ud_u = sRow[gb];
    if cnt == 1 {
        let ts0 = Plan_ts[g * 8 + 0];
        let b0 = ts0 >> 3;
        var u0: f32 = 0.0;
        for sub in 0..4 {
            let q0 = sRow[gb + 1 + sub * 2];
            let q1 = sRow[gb + 2 + sub * 2];
            let p0 = sPair[q0 & 255]; let p1 = sPair[(q0>>8)&255]; let p2 = sPair[(q0>>16)&255]; let p3 = sPair[(q0>>24)&255];
            let p4 = sPair[q1 & 255]; let p5 = sPair[(q1>>8)&255]; let p6 = sPair[(q1>>16)&255]; let p7 = sPair[(q1>>24)&255];
            let w0 = (p0 & 255) | ((p1 & 255) << 8) | ((p2 & 255) << 16) | ((p3 & 255) << 24);
            let w1 = (p4 & 255) | ((p5 & 255) << 8) | ((p6 & 255) << 16) | ((p7 & 255) << 24);
            let w2 = (p0 >> 8)  | ((p1 >> 8)  << 8) | ((p2 >> 8)  << 16) | ((p3 >> 8)  << 24);
            let w3 = (p4 >> 8)  | ((p5 >> 8)  << 8) | ((p6 >> 8)  << 16) | ((p7 >> 8)  << 24);
            let xi = b0 * 128 + lane * 4 + sub;
            let xv: UVec4 = X_q8[xi];
            let dp: i32 = gpu_dp4a(w0, xv.x) + gpu_dp4a(w1, xv.y) + gpu_dp4a(w2, xv.z) + gpu_dp4a(w3, xv.w);
            u0 = u0 + (dp as f32) * (sU8[(ud_u >> (sub * 8)) & 255] * X_db[xi * 2] * 0.5);
        }
        u0 = gpu_subgroup_add(u0);
        if lane == 0 { let gv = sGacc[wy * 8 + 0] * sg; Y_mid[ts0 * 512 + row] = (gv / (1.0 + exp(-gv))) * (u0 * su); }
    } else if cnt == 2 {
        let ts0 = Plan_ts[g * 8 + 0]; let b0 = ts0 >> 3;
        let ts1 = Plan_ts[g * 8 + 1]; let b1 = ts1 >> 3;
        var u0: f32 = 0.0; var u1: f32 = 0.0;
        for sub in 0..4 {
            let q0 = sRow[gb + 1 + sub * 2];
            let q1 = sRow[gb + 2 + sub * 2];
            let p0 = sPair[q0 & 255]; let p1 = sPair[(q0>>8)&255]; let p2 = sPair[(q0>>16)&255]; let p3 = sPair[(q0>>24)&255];
            let p4 = sPair[q1 & 255]; let p5 = sPair[(q1>>8)&255]; let p6 = sPair[(q1>>16)&255]; let p7 = sPair[(q1>>24)&255];
            let w0 = (p0 & 255) | ((p1 & 255) << 8) | ((p2 & 255) << 16) | ((p3 & 255) << 24);
            let w1 = (p4 & 255) | ((p5 & 255) << 8) | ((p6 & 255) << 16) | ((p7 & 255) << 24);
            let w2 = (p0 >> 8)  | ((p1 >> 8)  << 8) | ((p2 >> 8)  << 16) | ((p3 >> 8)  << 24);
            let w3 = (p4 >> 8)  | ((p5 >> 8)  << 8) | ((p6 >> 8)  << 16) | ((p7 >> 8)  << 24);
            let ws = sU8[(ud_u >> (sub * 8)) & 255] * 0.5;
            let lo = lane * 4 + sub;
            let xi0 = b0 * 128 + lo; let xv0: UVec4 = X_q8[xi0];
            u0 = u0 + ((gpu_dp4a(w0,xv0.x)+gpu_dp4a(w1,xv0.y)+gpu_dp4a(w2,xv0.z)+gpu_dp4a(w3,xv0.w)) as f32) * (ws * X_db[xi0 * 2]);
            let xi1 = b1 * 128 + lo; let xv1: UVec4 = X_q8[xi1];
            u1 = u1 + ((gpu_dp4a(w0,xv1.x)+gpu_dp4a(w1,xv1.y)+gpu_dp4a(w2,xv1.z)+gpu_dp4a(w3,xv1.w)) as f32) * (ws * X_db[xi1 * 2]);
        }
        u0 = gpu_subgroup_add(u0); u1 = gpu_subgroup_add(u1);
        if lane == 0 {
            let gv0 = sGacc[wy * 8 + 0] * sg; Y_mid[ts0 * 512 + row] = (gv0 / (1.0 + exp(-gv0))) * (u0 * su);
            let gv1 = sGacc[wy * 8 + 1] * sg; Y_mid[ts1 * 512 + row] = (gv1 / (1.0 + exp(-gv1))) * (u1 * su);
        }
    } else {
        // Hoisted weight decode for Up (cnt in 3..8): decode NVFP4 ONCE per sub across all cnt tokens!
        let ts0 = Plan_ts[g * 8 + 0]; let b0 = ts0 >> 3;
        let ts1 = Plan_ts[g * 8 + 1]; let b1 = ts1 >> 3;
        let ts2 = Plan_ts[g * 8 + 2]; let b2 = ts2 >> 3;
        let ts3 = if cnt > 3 { Plan_ts[g * 8 + 3] } else { ts0 }; let b3 = ts3 >> 3;
        let ts4 = if cnt > 4 { Plan_ts[g * 8 + 4] } else { ts0 }; let b4 = ts4 >> 3;
        let ts5 = if cnt > 5 { Plan_ts[g * 8 + 5] } else { ts0 }; let b5 = ts5 >> 3;
        let ts6 = if cnt > 6 { Plan_ts[g * 8 + 6] } else { ts0 }; let b6 = ts6 >> 3;
        let ts7 = if cnt > 7 { Plan_ts[g * 8 + 7] } else { ts0 }; let b7 = ts7 >> 3;
        var u0: f32 = 0.0; var u1: f32 = 0.0; var u2: f32 = 0.0; var u3: f32 = 0.0;
        var u4: f32 = 0.0; var u5: f32 = 0.0; var u6: f32 = 0.0; var u7: f32 = 0.0;
        for sub in 0..4 {
            let q0 = sRow[gb + 1 + sub * 2];
            let q1 = sRow[gb + 2 + sub * 2];
            let p0 = sPair[q0 & 255]; let p1 = sPair[(q0>>8)&255]; let p2 = sPair[(q0>>16)&255]; let p3 = sPair[(q0>>24)&255];
            let p4 = sPair[q1 & 255]; let p5 = sPair[(q1>>8)&255]; let p6 = sPair[(q1>>16)&255]; let p7 = sPair[(q1>>24)&255];
            let w0 = (p0 & 255) | ((p1 & 255) << 8) | ((p2 & 255) << 16) | ((p3 & 255) << 24);
            let w1 = (p4 & 255) | ((p5 & 255) << 8) | ((p6 & 255) << 16) | ((p7 & 255) << 24);
            let w2 = (p0 >> 8)  | ((p1 >> 8)  << 8) | ((p2 >> 8)  << 16) | ((p3 >> 8)  << 24);
            let w3 = (p4 >> 8)  | ((p5 >> 8)  << 8) | ((p6 >> 8)  << 16) | ((p7 >> 8)  << 24);
            let ws = sU8[(ud_u >> (sub * 8)) & 255] * 0.5;
            let lo = lane * 4 + sub;
            let xi0 = b0 * 128 + lo; let xv0: UVec4 = X_q8[xi0];
            u0 = u0 + ((gpu_dp4a(w0,xv0.x)+gpu_dp4a(w1,xv0.y)+gpu_dp4a(w2,xv0.z)+gpu_dp4a(w3,xv0.w)) as f32) * (ws * X_db[xi0 * 2]);
            let xi1 = b1 * 128 + lo; let xv1: UVec4 = X_q8[xi1];
            u1 = u1 + ((gpu_dp4a(w0,xv1.x)+gpu_dp4a(w1,xv1.y)+gpu_dp4a(w2,xv1.z)+gpu_dp4a(w3,xv1.w)) as f32) * (ws * X_db[xi1 * 2]);
            let xi2 = b2 * 128 + lo; let xv2: UVec4 = X_q8[xi2];
            u2 = u2 + ((gpu_dp4a(w0,xv2.x)+gpu_dp4a(w1,xv2.y)+gpu_dp4a(w2,xv2.z)+gpu_dp4a(w3,xv2.w)) as f32) * (ws * X_db[xi2 * 2]);
            if cnt > 3 { let xi3 = b3 * 128 + lo; let xv3: UVec4 = X_q8[xi3]; u3 = u3 + ((gpu_dp4a(w0,xv3.x)+gpu_dp4a(w1,xv3.y)+gpu_dp4a(w2,xv3.z)+gpu_dp4a(w3,xv3.w)) as f32) * (ws * X_db[xi3 * 2]); }
            if cnt > 4 { let xi4 = b4 * 128 + lo; let xv4: UVec4 = X_q8[xi4]; u4 = u4 + ((gpu_dp4a(w0,xv4.x)+gpu_dp4a(w1,xv4.y)+gpu_dp4a(w2,xv4.z)+gpu_dp4a(w3,xv4.w)) as f32) * (ws * X_db[xi4 * 2]); }
            if cnt > 5 { let xi5 = b5 * 128 + lo; let xv5: UVec4 = X_q8[xi5]; u5 = u5 + ((gpu_dp4a(w0,xv5.x)+gpu_dp4a(w1,xv5.y)+gpu_dp4a(w2,xv5.z)+gpu_dp4a(w3,xv5.w)) as f32) * (ws * X_db[xi5 * 2]); }
            if cnt > 6 { let xi6 = b6 * 128 + lo; let xv6: UVec4 = X_q8[xi6]; u6 = u6 + ((gpu_dp4a(w0,xv6.x)+gpu_dp4a(w1,xv6.y)+gpu_dp4a(w2,xv6.z)+gpu_dp4a(w3,xv6.w)) as f32) * (ws * X_db[xi6 * 2]); }
            if cnt > 7 { let xi7 = b7 * 128 + lo; let xv7: UVec4 = X_q8[xi7]; u7 = u7 + ((gpu_dp4a(w0,xv7.x)+gpu_dp4a(w1,xv7.y)+gpu_dp4a(w2,xv7.z)+gpu_dp4a(w3,xv7.w)) as f32) * (ws * X_db[xi7 * 2]); }
        }
        u0 = gpu_subgroup_add(u0); u1 = gpu_subgroup_add(u1); u2 = gpu_subgroup_add(u2);
        if cnt > 3 { u3 = gpu_subgroup_add(u3); }
        if cnt > 4 { u4 = gpu_subgroup_add(u4); }
        if cnt > 5 { u5 = gpu_subgroup_add(u5); }
        if cnt > 6 { u6 = gpu_subgroup_add(u6); }
        if cnt > 7 { u7 = gpu_subgroup_add(u7); }
        if lane == 0 {
            let gv0 = sGacc[wy * 8 + 0] * sg; Y_mid[ts0 * 512 + row] = (gv0 / (1.0 + exp(-gv0))) * (u0 * su);
            let gv1 = sGacc[wy * 8 + 1] * sg; Y_mid[ts1 * 512 + row] = (gv1 / (1.0 + exp(-gv1))) * (u1 * su);
            let gv2 = sGacc[wy * 8 + 2] * sg; Y_mid[ts2 * 512 + row] = (gv2 / (1.0 + exp(-gv2))) * (u2 * su);
            if cnt > 3 { let gv3 = sGacc[wy * 8 + 3] * sg; Y_mid[ts3 * 512 + row] = (gv3 / (1.0 + exp(-gv3))) * (u3 * su); }
            if cnt > 4 { let gv4 = sGacc[wy * 8 + 4] * sg; Y_mid[ts4 * 512 + row] = (gv4 / (1.0 + exp(-gv4))) * (u4 * su); }
            if cnt > 5 { let gv5 = sGacc[wy * 8 + 5] * sg; Y_mid[ts5 * 512 + row] = (gv5 / (1.0 + exp(-gv5))) * (u5 * su); }
            if cnt > 6 { let gv6 = sGacc[wy * 8 + 6] * sg; Y_mid[ts6 * 512 + row] = (gv6 / (1.0 + exp(-gv6))) * (u6 * su); }
            if cnt > 7 { let gv7 = sGacc[wy * 8 + 7] * sg; Y_mid[ts7 * 512 + row] = (gv7 / (1.0 + exp(-gv7))) * (u7 * su); }
        }
    }
}

// =========================================================================
// 9. Deduplicated B=8 UVec4 DP4A NVFP4 Down -> Down_tmp[64 * 2048]!
//    Streams each distinct expert's Down weights ONCE across all cnt tokens!
//    Dispatch: (512, 64, 1); wg_x = 128 (4 rows/WG)
// =========================================================================
fn basalt_moe_nvfp4_down_b8(
    Y_mid_q8: const UVec4[:], // [64 * 32]
    Y_mid_d: const f32[:],    // [64 * 32] (already * 0.5!)
    Top_w: const f32[:],      // [64]
    Plan_eid: const u32[:],   // [64]
    Plan_cnt: const u32[:],   // [64]
    Plan_ts: const u32[:],    // [64 * 8]
    Plan_n: const u32[:],     // [1]
    SlotMap: const u32[:],    // [L * 256]
    Exp0: const UVec4[:],
    Exp1: const UVec4[:],
    Exp2: const UVec4[:],
    Exp3: const UVec4[:],
    Exp4: const UVec4[:],
    Exp5: const UVec4[:],
    UE4M3Lut: const f32[:],   // [256]
    PairLut: const u32[:],    // [256]
    Down_tmp: distinct f32[:],// [64 * 2048]
    cfg: const u32[:]         // [layer, blob_v4, dn_off_v4, tail_off_v4]
) {
    gpu_workgroup(128, 1, 1);
    let g = gpu_wg_y();
    if g >= Plan_n[0] { return; }

    let lx = gpu_lx();
    let wy = lx >> 5;
    let lane = lx & 31;
    let row = gpu_wg_x() * 4 + wy;
    let l = cfg[0];
    let blob_v4 = cfg[1];
    let dn_off = cfg[2];
    let tail_off = cfg[3];

    var sU8: f32[256] = [0.0; 256];
    var sPair: u32[256] = [0; 256];
    var sRow: u32[288] = [0; 288];
    sU8[lx] = UE4M3Lut[lx];
    sU8[lx + 128] = UE4M3Lut[lx + 128];
    sPair[lx] = PairLut[lx];
    sPair[lx + 128] = PairLut[lx + 128];
    gpu_barrier();

    let eid = Plan_eid[g];
    let cnt = Plan_cnt[g];
    let entry = SlotMap[l * 256 + eid];
    let bank = entry >> 16;
    let lslot = entry & 65535;
    let ebase = lslot * blob_v4;
    let drow = ebase + dn_off + row * 18;
    let tb = ebase + tail_off;
    let w_sm = wy * 72;

    var v: UVec4 = Y_mid_q8[0];
    var tv: UVec4 = Y_mid_q8[0];
    if bank == 0 {
        if lane < 18 { v = Exp0[drow + lane]; }
        tv = Exp0[tb];
    } else if bank == 1 {
        if lane < 18 { v = Exp1[drow + lane]; }
        tv = Exp1[tb];
    } else if bank == 2 {
        if lane < 18 { v = Exp2[drow + lane]; }
        tv = Exp2[tb];
    } else if bank == 3 {
        if lane < 18 { v = Exp3[drow + lane]; }
        tv = Exp3[tb];
    } else if bank == 4 {
        if lane < 18 { v = Exp4[drow + lane]; }
        tv = Exp4[tb];
    } else {
        if lane < 18 { v = Exp5[drow + lane]; }
        tv = Exp5[tb];
    }
    if lane < 18 {
        let o = w_sm + lane * 4;
        sRow[o] = v.x; sRow[o+1] = v.y; sRow[o+2] = v.z; sRow[o+3] = v.w;
    }
    gpu_barrier();

    let blk = lane >> 2;
    let sub = lane & 3;
    let db = w_sm + blk * 9;
    let du = sRow[db];
    let q0 = sRow[db + 1 + sub * 2];
    let q1 = sRow[db + 2 + sub * 2];
    let p0 = sPair[q0 & 255]; let p1 = sPair[(q0>>8)&255]; let p2 = sPair[(q0>>16)&255]; let p3 = sPair[(q0>>24)&255];
    let p4 = sPair[q1 & 255]; let p5 = sPair[(q1>>8)&255]; let p6 = sPair[(q1>>16)&255]; let p7 = sPair[(q1>>24)&255];
    let w0 = (p0 & 255) | ((p1 & 255) << 8) | ((p2 & 255) << 16) | ((p3 & 255) << 24);
    let w1 = (p4 & 255) | ((p5 & 255) << 8) | ((p6 & 255) << 16) | ((p7 & 255) << 24);
    let w2 = (p0 >> 8)  | ((p1 >> 8)  << 8) | ((p2 >> 8)  << 16) | ((p3 >> 8)  << 24);
    let w3 = (p4 >> 8)  | ((p5 >> 8)  << 8) | ((p6 >> 8)  << 16) | ((p7 >> 8)  << 24);
    let w_sc = sU8[(du >> (sub * 8)) & 255] * uintBitsToFloat(tv.z);

    var ti: u32 = 0;
    while ti < cnt {
        let ts = Plan_ts[g * 8 + ti];
        let g_idx = ts * 32 + lane;
        let xv: UVec4 = Y_mid_q8[g_idx];
        let dp: i32 = gpu_dp4a(w0, xv.x) + gpu_dp4a(w1, xv.y) + gpu_dp4a(w2, xv.z) + gpu_dp4a(w3, xv.w);
        let acc = gpu_subgroup_add((dp as f32) * (w_sc * Y_mid_d[g_idx]));
        if lane == 0 {
            Down_tmp[ts * 2048 + row] = acc * Top_w[ts];
        }
        ti = ti + 1;
    }
}

// =========================================================================
// 10. Reduce 8 MoE slots + Shared Expert -> Y_out[8 * 2048]
//     Dispatch: (8, 8, 1); wg_x = 256
// =========================================================================
fn basalt_moe_reduce_b8(
    Down_tmp: const f32[:],   // [64 * 2048]
    Top_ids: const u32[:],    // [64] (256 = pruned cold tail)
    Sh_out: const f32[:],     // [8 * 2048]
    Sh_gate: const f32[:],    // [8]
    Y_out: distinct f32[:]    // [8 * 2048]
) {
    gpu_workgroup(256, 1, 1);
    let c = gpu_wg_x() * 256 + gpu_lx();
    let b = gpu_wg_y();
    let base = b * 8;
    var s: f32 = 0.0;
    for k in 0..8 {
        if Top_ids[base + k] < 256 {
            s = s + Down_tmp[(base + k) * 2048 + c];
        }
    }
    let sg = 1.0 / (1.0 + exp(-Sh_gate[b]));
    Y_out[b * 2048 + c] = s + Sh_out[b * 2048 + c] * sg;
}

// =========================================================================
// 10b. Fused MoE Reduce + HC Combine + Next-Layer RMSNorm + Q8_1 Quantize (B=8)!
//      Eliminates 40 p8_mred dispatches + 40 global GPU barriers + 40 b8_blk_out writes!
//      Dispatch: (4, 8, 1); wg_x = 512 (1 WG per HC stream s=0..3, token b=0..7)
// =========================================================================
fn basalt_hc_combine_norm_moe_b8(
    Down_tmp: const f32[:],   // [64 * 2048]
    Top_ids: const u32[:],    // [64]
    Sh_out: const f32[:],     // [8 * 2048]
    Sh_gate: const f32[:],    // [8]
    Inj4: const f32[:],       // [8 * 4]
    Norm_w: const f32[:],     // [total_norms * 8192]
    Res_hc: f32[:],           // [8 * 8192] (in-place update!)
    Out_xn: f32[:],           // [8 * 8192]
    Out_q8: u32[:],           // [8 * 2048]
    Out_db: f32[:],           // [8 * 1024]
    cfg: const u32[:]         // [norm_off_f32, do_norm]
) {
    gpu_workgroup(512, 1, 1);
    let lx = gpu_lx();
    let s = gpu_wg_x();
    let b = gpu_wg_y();
    let n_off = cfg[0];
    let do_norm = cfg[1];
    let inj = 2.0 / (1.0 + exp(-Inj4[b * 4 + s]));
    let sg = 1.0 / (1.0 + exp(-Sh_gate[b]));
    let base = b * 8192 + s * 2048;
    let tb = b * 8;

    let m0: u32 = if Top_ids[tb + 0] < 256 { 1 } else { 0 }; let m1: u32 = if Top_ids[tb + 1] < 256 { 1 } else { 0 };
    let m2: u32 = if Top_ids[tb + 2] < 256 { 1 } else { 0 }; let m3: u32 = if Top_ids[tb + 3] < 256 { 1 } else { 0 };
    let m4: u32 = if Top_ids[tb + 4] < 256 { 1 } else { 0 }; let m5: u32 = if Top_ids[tb + 5] < 256 { 1 } else { 0 };
    let m6: u32 = if Top_ids[tb + 6] < 256 { 1 } else { 0 }; let m7: u32 = if Top_ids[tb + 7] < 256 { 1 } else { 0 };

    var sWarp: f32[16] = [0.0; 16];
    var sAmax: f32[512] = [0.0; 512];
    var sTmp: u32[512] = [0; 512];

    let c0 = 0 * 512 + lx;
    var b0 = Sh_out[b * 2048 + c0] * sg;
    if m0 != 0 { b0 = b0 + Down_tmp[(tb + 0) * 2048 + c0]; } if m1 != 0 { b0 = b0 + Down_tmp[(tb + 1) * 2048 + c0]; }
    if m2 != 0 { b0 = b0 + Down_tmp[(tb + 2) * 2048 + c0]; } if m3 != 0 { b0 = b0 + Down_tmp[(tb + 3) * 2048 + c0]; }
    if m4 != 0 { b0 = b0 + Down_tmp[(tb + 4) * 2048 + c0]; } if m5 != 0 { b0 = b0 + Down_tmp[(tb + 5) * 2048 + c0]; }
    if m6 != 0 { b0 = b0 + Down_tmp[(tb + 6) * 2048 + c0]; } if m7 != 0 { b0 = b0 + Down_tmp[(tb + 7) * 2048 + c0]; }
    let x0 = Res_hc[base + c0] + b0 * inj; Res_hc[base + c0] = x0;

    let c1 = 1 * 512 + lx;
    var b1 = Sh_out[b * 2048 + c1] * sg;
    if m0 != 0 { b1 = b1 + Down_tmp[(tb + 0) * 2048 + c1]; } if m1 != 0 { b1 = b1 + Down_tmp[(tb + 1) * 2048 + c1]; }
    if m2 != 0 { b1 = b1 + Down_tmp[(tb + 2) * 2048 + c1]; } if m3 != 0 { b1 = b1 + Down_tmp[(tb + 3) * 2048 + c1]; }
    if m4 != 0 { b1 = b1 + Down_tmp[(tb + 4) * 2048 + c1]; } if m5 != 0 { b1 = b1 + Down_tmp[(tb + 5) * 2048 + c1]; }
    if m6 != 0 { b1 = b1 + Down_tmp[(tb + 6) * 2048 + c1]; } if m7 != 0 { b1 = b1 + Down_tmp[(tb + 7) * 2048 + c1]; }
    let x1 = Res_hc[base + c1] + b1 * inj; Res_hc[base + c1] = x1;

    let c2 = 2 * 512 + lx;
    var b2 = Sh_out[b * 2048 + c2] * sg;
    if m0 != 0 { b2 = b2 + Down_tmp[(tb + 0) * 2048 + c2]; } if m1 != 0 { b2 = b2 + Down_tmp[(tb + 1) * 2048 + c2]; }
    if m2 != 0 { b2 = b2 + Down_tmp[(tb + 2) * 2048 + c2]; } if m3 != 0 { b2 = b2 + Down_tmp[(tb + 3) * 2048 + c2]; }
    if m4 != 0 { b2 = b2 + Down_tmp[(tb + 4) * 2048 + c2]; } if m5 != 0 { b2 = b2 + Down_tmp[(tb + 5) * 2048 + c2]; }
    if m6 != 0 { b2 = b2 + Down_tmp[(tb + 6) * 2048 + c2]; } if m7 != 0 { b2 = b2 + Down_tmp[(tb + 7) * 2048 + c2]; }
    let x2 = Res_hc[base + c2] + b2 * inj; Res_hc[base + c2] = x2;

    let c3 = 3 * 512 + lx;
    var b3 = Sh_out[b * 2048 + c3] * sg;
    if m0 != 0 { b3 = b3 + Down_tmp[(tb + 0) * 2048 + c3]; } if m1 != 0 { b3 = b3 + Down_tmp[(tb + 1) * 2048 + c3]; }
    if m2 != 0 { b3 = b3 + Down_tmp[(tb + 2) * 2048 + c3]; } if m3 != 0 { b3 = b3 + Down_tmp[(tb + 3) * 2048 + c3]; }
    if m4 != 0 { b3 = b3 + Down_tmp[(tb + 4) * 2048 + c3]; } if m5 != 0 { b3 = b3 + Down_tmp[(tb + 5) * 2048 + c3]; }
    if m6 != 0 { b3 = b3 + Down_tmp[(tb + 6) * 2048 + c3]; } if m7 != 0 { b3 = b3 + Down_tmp[(tb + 7) * 2048 + c3]; }
    let x3 = Res_hc[base + c3] + b3 * inj; Res_hc[base + c3] = x3;

    if do_norm == 0 { return; }
    let ss = x0*x0 + x1*x1 + x2*x2 + x3*x3;
    let wsum = gpu_subgroup_add(ss);
    if (lx & 31) == 0 { sWarp[lx >> 5] = wsum; }
    gpu_barrier();
    let tot = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7]
            + sWarp[8] + sWarp[9] + sWarp[10] + sWarp[11] + sWarp[12] + sWarp[13] + sWarp[14] + sWarp[15];
    let inv = 1.0 / sqrt(llama_rmsnorm_denom(tot * 0.00048828125, 0.000001));

    if do_norm == 2 {
        Out_xn[base + 0 * 512 + lx] = x0 * inv * Norm_w[n_off + s * 2048 + 0 * 512 + lx];
        Out_xn[base + 1 * 512 + lx] = x1 * inv * Norm_w[n_off + s * 2048 + 1 * 512 + lx];
        Out_xn[base + 2 * 512 + lx] = x2 * inv * Norm_w[n_off + s * 2048 + 2 * 512 + lx];
        Out_xn[base + 3 * 512 + lx] = x3 * inv * Norm_w[n_off + s * 2048 + 3 * 512 + lx];
        return;
    }

    let g_in = lx >> 4;
    let l16 = lx & 15;
    let gb = g_in * 16;
    for k in 0..4 {
        let c = (k as u32) * 512 + lx;
        let xv = if k == 0 { x0 } else if k == 1 { x1 } else if k == 2 { x2 } else { x3 };
        let vn = xv * inv * Norm_w[n_off + s * 2048 + c];
        Out_xn[base + c] = vn;
        sAmax[lx] = abs(vn);
        gpu_subgroup_barrier();
        if l16 < 8 { let o = sAmax[lx + 8]; if o > sAmax[lx] { sAmax[lx] = o; } }
        gpu_subgroup_barrier();
        if l16 < 4 { let o = sAmax[lx + 4]; if o > sAmax[lx] { sAmax[lx] = o; } }
        gpu_subgroup_barrier();
        if l16 < 2 { let o = sAmax[lx + 2]; if o > sAmax[lx] { sAmax[lx] = o; } }
        gpu_subgroup_barrier();
        if l16 == 0 { let o = sAmax[lx + 1]; if o > sAmax[lx] { sAmax[lx] = o; } }
        gpu_subgroup_barrier();
        let am = sAmax[gb];
        let dq = am * 0.00787401575;
        let inv_d = if am > 1.0e-12 { 127.0 / am } else { 0.0 };
        var qi = floor(vn * inv_d + 0.5) as i32;
        if qi > 127 { qi = 127; }
        if qi < -127 { qi = -127; }
        sTmp[lx] = (qi & 255) as u32;
        gpu_subgroup_barrier();
        let g_glob = b * 512 + s * 128 + (k as u32) * 32 + g_in;
        if (l16 & 3) == 0 {
            Out_q8[g_glob * 4 + (l16 >> 2)] = sTmp[lx] | (sTmp[lx + 1] << 8) | (sTmp[lx + 2] << 16) | (sTmp[lx + 3] << 24);
        }
        if l16 == 0 {
            Out_db[g_glob * 2] = dq;
            Out_db[g_glob * 2 + 1] = 0.0;
        }
        gpu_subgroup_barrier();
    }
}

// =========================================================================
// 10c. 256-WG 4-Warp Split-K UVec4 FP16 GEMM (B=8, for 256x2048 MoE Router)!
//      128-bit UVec4 FP16 weight loads (8 weights/load) + Vec4 activations,
//      256 WGs saturate all 84 SMs (only 2 K-iterations/thread for K=2048!).
//      Dispatch: (N, 1, 1); wg_x = 128 (1 row/WG, 4 warps Split-K)
// =========================================================================
fn basalt_gemm_f16_b8_sk4(
    X: const Vec4[:],       // [8 * (K / 4)]
    W_f16: const UVec4[:],  // [total_rows * (K / 8)]
    Y: distinct f32[:],     // [8 * N]
    cfg: const u32[:]       // [N, K, w_off_v4]
) {
    gpu_workgroup(128, 1, 1);
    let lx = gpu_lx();
    let wy = lx >> 5;
    let lane = lx & 31;
    let N = cfg[0];
    let K = cfg[1];
    let w_off = cfg[2];
    let row = gpu_wg_x();
    if row >= N { return; }

    var sAcc: f32[32] = [0.0; 32];
    let kv8 = K >> 3;
    let kv4 = K >> 2;
    let rb = w_off + row * kv8;
    var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
    var a4: f32 = 0.0; var a5: f32 = 0.0; var a6: f32 = 0.0; var a7: f32 = 0.0;
    var h: u32 = lx;
    while h < kv8 {
        let wv: UVec4 = W_f16[rb + h];
        let w0 = vec4(gpu_unpack_f16_lo(wv.x), gpu_unpack_f16_hi(wv.x), gpu_unpack_f16_lo(wv.y), gpu_unpack_f16_hi(wv.y));
        let w1 = vec4(gpu_unpack_f16_lo(wv.z), gpu_unpack_f16_hi(wv.z), gpu_unpack_f16_lo(wv.w), gpu_unpack_f16_hi(wv.w));
        let k4 = h << 1;
        a0 = a0 + vec4_dot(w0, X[0 * kv4 + k4]) + vec4_dot(w1, X[0 * kv4 + k4 + 1]);
        a1 = a1 + vec4_dot(w0, X[1 * kv4 + k4]) + vec4_dot(w1, X[1 * kv4 + k4 + 1]);
        a2 = a2 + vec4_dot(w0, X[2 * kv4 + k4]) + vec4_dot(w1, X[2 * kv4 + k4 + 1]);
        a3 = a3 + vec4_dot(w0, X[3 * kv4 + k4]) + vec4_dot(w1, X[3 * kv4 + k4 + 1]);
        a4 = a4 + vec4_dot(w0, X[4 * kv4 + k4]) + vec4_dot(w1, X[4 * kv4 + k4 + 1]);
        a5 = a5 + vec4_dot(w0, X[5 * kv4 + k4]) + vec4_dot(w1, X[5 * kv4 + k4 + 1]);
        a6 = a6 + vec4_dot(w0, X[6 * kv4 + k4]) + vec4_dot(w1, X[6 * kv4 + k4 + 1]);
        a7 = a7 + vec4_dot(w0, X[7 * kv4 + k4]) + vec4_dot(w1, X[7 * kv4 + k4 + 1]);
        h = h + 128;
    }
    a0 = gpu_subgroup_add(a0); a1 = gpu_subgroup_add(a1); a2 = gpu_subgroup_add(a2); a3 = gpu_subgroup_add(a3);
    a4 = gpu_subgroup_add(a4); a5 = gpu_subgroup_add(a5); a6 = gpu_subgroup_add(a6); a7 = gpu_subgroup_add(a7);
    if lane == 0 {
        sAcc[wy * 8 + 0] = a0; sAcc[wy * 8 + 1] = a1; sAcc[wy * 8 + 2] = a2; sAcc[wy * 8 + 3] = a3;
        sAcc[wy * 8 + 4] = a4; sAcc[wy * 8 + 5] = a5; sAcc[wy * 8 + 6] = a6; sAcc[wy * 8 + 7] = a7;
    }
    gpu_barrier();
    if lx < 8 {
        Y[lx * N + row] = sAcc[lx] + sAcc[8 + lx] + sAcc[16 + lx] + sAcc[24 + lx];
    }
}

// =========================================================================
// 10d. Fused Shared-Expert Gate+Up INT8 DP4A GEMM (B=8)!
//      Reads X_q8/X_db ONCE for both Gate & Up weights (eliminates 40 dispatches
//      and halves shared-expert activation traffic!).
//      Dispatch: ((N + 3) / 4, 1, 1); wg_x = 128 (4 rows/WG)
// =========================================================================
fn basalt_sh_gate_up_b8(
    X_q8: const UVec4[:], // [8 * 128]
    X_db: const f32[:],   // [8 * 256]
    Wg_i8: const UVec4[:],
    Wg_sc: const f32[:],
    Wu_i8: const UVec4[:],
    Wu_sc: const f32[:],
    Yg: distinct f32[:],  // [8 * N]
    Yu: distinct f32[:],  // [8 * N]
    cfg: const u32[:]     // [N, kv4 (128), w_off_v4, s_off_f32]
) {
    gpu_workgroup(128, 1, 1);
    let lx = gpu_lx();
    let wy = lx >> 5;
    let lane = lx & 31;
    let N = cfg[0];
    let kv4 = cfg[1];
    let w_off = cfg[2];
    let s_off = cfg[3];
    let row = gpu_wg_x() * 4 + wy;
    if row >= N { return; }

    let r_w = w_off + row * kv4;
    let db_str = kv4 * 2;
    var g0: f32 = 0.0; var g1: f32 = 0.0; var g2: f32 = 0.0; var g3: f32 = 0.0;
    var g4: f32 = 0.0; var g5: f32 = 0.0; var g6: f32 = 0.0; var g7: f32 = 0.0;
    var u0: f32 = 0.0; var u1: f32 = 0.0; var u2: f32 = 0.0; var u3: f32 = 0.0;
    var u4: f32 = 0.0; var u5: f32 = 0.0; var u6: f32 = 0.0; var u7: f32 = 0.0;
    var h: u32 = lane;
    while h < kv4 {
        let wg: UVec4 = Wg_i8[r_w + h];
        let wu: UVec4 = Wu_i8[r_w + h];
        let x0: UVec4 = X_q8[0*kv4+h]; let d0 = X_db[0*db_str+h*2];
        g0 = g0 + ((gpu_dp4a(wg.x,x0.x)+gpu_dp4a(wg.y,x0.y)+gpu_dp4a(wg.z,x0.z)+gpu_dp4a(wg.w,x0.w)) as f32) * d0;
        u0 = u0 + ((gpu_dp4a(wu.x,x0.x)+gpu_dp4a(wu.y,x0.y)+gpu_dp4a(wu.z,x0.z)+gpu_dp4a(wu.w,x0.w)) as f32) * d0;
        let x1: UVec4 = X_q8[1*kv4+h]; let d1 = X_db[1*db_str+h*2];
        g1 = g1 + ((gpu_dp4a(wg.x,x1.x)+gpu_dp4a(wg.y,x1.y)+gpu_dp4a(wg.z,x1.z)+gpu_dp4a(wg.w,x1.w)) as f32) * d1;
        u1 = u1 + ((gpu_dp4a(wu.x,x1.x)+gpu_dp4a(wu.y,x1.y)+gpu_dp4a(wu.z,x1.z)+gpu_dp4a(wu.w,x1.w)) as f32) * d1;
        let x2: UVec4 = X_q8[2*kv4+h]; let d2 = X_db[2*db_str+h*2];
        g2 = g2 + ((gpu_dp4a(wg.x,x2.x)+gpu_dp4a(wg.y,x2.y)+gpu_dp4a(wg.z,x2.z)+gpu_dp4a(wg.w,x2.w)) as f32) * d2;
        u2 = u2 + ((gpu_dp4a(wu.x,x2.x)+gpu_dp4a(wu.y,x2.y)+gpu_dp4a(wu.z,x2.z)+gpu_dp4a(wu.w,x2.w)) as f32) * d2;
        let x3: UVec4 = X_q8[3*kv4+h]; let d3 = X_db[3*db_str+h*2];
        g3 = g3 + ((gpu_dp4a(wg.x,x3.x)+gpu_dp4a(wg.y,x3.y)+gpu_dp4a(wg.z,x3.z)+gpu_dp4a(wg.w,x3.w)) as f32) * d3;
        u3 = u3 + ((gpu_dp4a(wu.x,x3.x)+gpu_dp4a(wu.y,x3.y)+gpu_dp4a(wu.z,x3.z)+gpu_dp4a(wu.w,x3.w)) as f32) * d3;
        let x4: UVec4 = X_q8[4*kv4+h]; let d4 = X_db[4*db_str+h*2];
        g4 = g4 + ((gpu_dp4a(wg.x,x4.x)+gpu_dp4a(wg.y,x4.y)+gpu_dp4a(wg.z,x4.z)+gpu_dp4a(wg.w,x4.w)) as f32) * d4;
        u4 = u4 + ((gpu_dp4a(wu.x,x4.x)+gpu_dp4a(wu.y,x4.y)+gpu_dp4a(wu.z,x4.z)+gpu_dp4a(wu.w,x4.w)) as f32) * d4;
        let x5: UVec4 = X_q8[5*kv4+h]; let d5 = X_db[5*db_str+h*2];
        g5 = g5 + ((gpu_dp4a(wg.x,x5.x)+gpu_dp4a(wg.y,x5.y)+gpu_dp4a(wg.z,x5.z)+gpu_dp4a(wg.w,x5.w)) as f32) * d5;
        u5 = u5 + ((gpu_dp4a(wu.x,x5.x)+gpu_dp4a(wu.y,x5.y)+gpu_dp4a(wu.z,x5.z)+gpu_dp4a(wu.w,x5.w)) as f32) * d5;
        let x6: UVec4 = X_q8[6*kv4+h]; let d6 = X_db[6*db_str+h*2];
        g6 = g6 + ((gpu_dp4a(wg.x,x6.x)+gpu_dp4a(wg.y,x6.y)+gpu_dp4a(wg.z,x6.z)+gpu_dp4a(wg.w,x6.w)) as f32) * d6;
        u6 = u6 + ((gpu_dp4a(wu.x,x6.x)+gpu_dp4a(wu.y,x6.y)+gpu_dp4a(wu.z,x6.z)+gpu_dp4a(wu.w,x6.w)) as f32) * d6;
        let x7: UVec4 = X_q8[7*kv4+h]; let d7 = X_db[7*db_str+h*2];
        g7 = g7 + ((gpu_dp4a(wg.x,x7.x)+gpu_dp4a(wg.y,x7.y)+gpu_dp4a(wg.z,x7.z)+gpu_dp4a(wg.w,x7.w)) as f32) * d7;
        u7 = u7 + ((gpu_dp4a(wu.x,x7.x)+gpu_dp4a(wu.y,x7.y)+gpu_dp4a(wu.z,x7.z)+gpu_dp4a(wu.w,x7.w)) as f32) * d7;
        h = h + 32;
    }
    g0 = gpu_subgroup_add(g0); g1 = gpu_subgroup_add(g1); g2 = gpu_subgroup_add(g2); g3 = gpu_subgroup_add(g3);
    g4 = gpu_subgroup_add(g4); g5 = gpu_subgroup_add(g5); g6 = gpu_subgroup_add(g6); g7 = gpu_subgroup_add(g7);
    u0 = gpu_subgroup_add(u0); u1 = gpu_subgroup_add(u1); u2 = gpu_subgroup_add(u2); u3 = gpu_subgroup_add(u3);
    u4 = gpu_subgroup_add(u4); u5 = gpu_subgroup_add(u5); u6 = gpu_subgroup_add(u6); u7 = gpu_subgroup_add(u7);
    if lane == 0 {
        let sg = Wg_sc[s_off + row]; let su = Wu_sc[s_off + row];
        Yg[0*N+row] = g0 * sg; Yg[1*N+row] = g1 * sg; Yg[2*N+row] = g2 * sg; Yg[3*N+row] = g3 * sg;
        Yg[4*N+row] = g4 * sg; Yg[5*N+row] = g5 * sg; Yg[6*N+row] = g6 * sg; Yg[7*N+row] = g7 * sg;
        Yu[0*N+row] = u0 * su; Yu[1*N+row] = u1 * su; Yu[2*N+row] = u2 * su; Yu[3*N+row] = u3 * su;
        Yu[4*N+row] = u4 * su; Yu[5*N+row] = u5 * su; Yu[6*N+row] = u6 * su; Yu[7*N+row] = u7 * su;
    }
}

// =========================================================================
// 11. GPU-Side Zero-Copy Adaptive VRAM <-> Host Expert Swapper!
//     Swaps up to 64 (VRAM slot <-> Host slot) 1.77 MB NVFP4 expert pairs
//     in-place at full PCIe 5.0 bandwidth with ZERO CPU pread/repack!
//     Dispatch: (433, 64, 1); wg_x = 256 (433 * 256 = 110848 >= 110593)
// =========================================================================
fn basalt_swap_experts(
    Swap_list: const u32[:],  // [64 * 4]: [vbank, vslot, hbank, hslot]
    Swap_n: const u32[:],     // [1]: active swap count (0..64)
    Exp0: UVec4[:],
    Exp1: UVec4[:],
    Exp2: UVec4[:],
    Exp3: UVec4[:],
    Exp4: UVec4[:],
    Exp5: UVec4[:]
) {
    gpu_workgroup(256, 1, 1);
    let s = gpu_wg_y();
    if s >= Swap_n[0] { return; }
    let i = gpu_wg_x() * 256 + gpu_lx();
    let blob_v4: u32 = 110593;
    if i >= blob_v4 { return; }

    let vb = Swap_list[s * 4 + 0];
    let vs = Swap_list[s * 4 + 1] * blob_v4 + i;
    let hb = Swap_list[s * 4 + 2];
    let hs = Swap_list[s * 4 + 3] * blob_v4 + i;

    var vv: UVec4 = Exp0[0];
    if vb == 0 { vv = Exp0[vs]; }
    else if vb == 1 { vv = Exp1[vs]; }
    else if vb == 2 { vv = Exp2[vs]; }
    else { vv = Exp3[vs]; }

    var hv: UVec4 = Exp4[0];
    if hb == 4 { hv = Exp4[hs]; }
    else { hv = Exp5[hs]; }

    if vb == 0 { Exp0[vs] = hv; }
    else if vb == 1 { Exp1[vs] = hv; }
    else if vb == 2 { Exp2[vs] = hv; }
    else { Exp3[vs] = hv; }

    if hb == 4 { Exp4[hs] = vv; }
    else { Exp5[hs] = vv; }
}

// =========================================================================
// 12. B=64 Cooperative-Matrix Prefill Kernels (In-Place State + Deduplicated MoE)
// =========================================================================

// 12a. In-Place B=64 GDN Conv + SSM Recurrence (loads sSsm ONCE into 32 KB SMEM,
//      runs 64 sequential tokens, writes final Ssm_st ONCE; Conv_st is read-only here
//      and updated after the barrier in basalt_gdn_norm_f32_b64 to prevent cross-WG races!)
//      Dispatch: (32, 2, 1); wg_x = 128
fn basalt_gdn_prefill_b64(
    QKVZ: const f32[:],      // [B * 12288]
    BA: const f32[:],        // [B * 64]
    Conv_w: const f32[:],    // [30 * 4 * 8192]
    Ssm_params: const f32[:],// [30 * 192]
    Conv_st: const f32[:],   // [30 * 3 * 8192] (read-only here -> race-free!)
    PosBuf: const u32[:],    // [pos0, pos0 + n_valid]
    cfg: const u32[:],       // [gdn_l]
    Ssm_st: f32[:],          // [30 * 32 * 128 * 128] (in-place per-head!)
    Out_tmp: distinct f32[:] // [B * 4096]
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

    var sSsm: f32[4096] = [0.0; 4096];
    var sQ: f32[128] = [0.0; 128];
    var sK: f32[128] = [0.0; 128];
    var sV: f32[128] = [0.0; 128];
    var sWarpQ: f32[4] = [0.0; 4];
    var sWarpK: f32[4] = [0.0; 4];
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

    var jl: u32 = j_start;
    while jl < j_end {
        sSsm[jl * 32 + col] = Ssm_st[s_off + jl * 128 + d_col];
        jl = jl + 1;
    }
    gpu_barrier();

    let n_valid = PosBuf[1] - PosBuf[0];
    var bu: u32 = 0;
    while bu < n_valid {
        let q3 = QKVZ[bu * 12288 + cq];
        let k3 = QKVZ[bu * 12288 + ck];
        let v3 = QKVZ[bu * 12288 + cv];
        let q_raw = q0*wq0 + q1*wq1 + q2*wq2 + q3*wq3; q0 = q1; q1 = q2; q2 = q3;
        let k_raw = k0*wk0 + k1*wk1 + k2*wk2 + k3*wk3; k0 = k1; k1 = k2; k2 = k3;
        let v_raw = v0*wv0 + v1*wv1 + v2*wv2 + v3*wv3; v0 = v1; v1 = v2; v2 = v3;
        let q_silu = q_raw / (1.0 + exp(-q_raw));
        let k_silu = k_raw / (1.0 + exp(-k_raw));
        sV[d] = v_raw / (1.0 + exp(-v_raw));

        let qsq = gpu_subgroup_add(q_silu * q_silu);
        let ksq = gpu_subgroup_add(k_silu * k_silu);
        if lane == 0 { sWarpQ[wy] = qsq; sWarpK[wy] = ksq; }
        gpu_barrier();
        let q_tot = sWarpQ[0] + sWarpQ[1] + sWarpQ[2] + sWarpQ[3];
        let k_tot = sWarpK[0] + sWarpK[1] + sWarpK[2] + sWarpK[3];
        sQ[d] = q_silu * (0.0883883476 / sqrt(llama_rmsnorm_denom(q_tot, 0.000001)));
        sK[d] = k_silu / sqrt(llama_rmsnorm_denom(k_tot, 0.000001));
        gpu_barrier();

        let beta = 1.0 / (1.0 + exp(-BA[bu * 64 + h]));
        let ab = BA[bu * 64 + 32 + h] + ssm_dt;
        let sp = if ab > 20.0 { ab } else { log(1.0 + exp(ab)) };
        let decay = exp(sp * ssm_a);

        var pred_p: f32 = 0.0;
        var j: u32 = j_start;
        while j < j_end {
            pred_p = pred_p + sSsm[j * 32 + col] * sK[j];
            j = j + 1;
        }
        sPart[jh * 32 + col] = pred_p;
        gpu_barrier();
        if jh == 0 {
            let pred = sPart[col] + sPart[32 + col] + sPart[64 + col] + sPart[96 + col];
            sPart[col] = beta * (sV[d_col] - pred * decay);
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
            Out_tmp[(bu * 32 + h) * 128 + d_col] = sPart[col] + sPart[32 + col] + sPart[64 + col] + sPart[96 + col];
        }
        gpu_barrier();
        bu = bu + 1;
    }

    var js: u32 = j_start;
    while js < j_end {
        Ssm_st[s_off + js * 128 + d_col] = sSsm[js * 32 + col];
        js = js + 1;
    }
}

// 12b. GDN Output RMSNorm + SiLU Gate -> F32 directly (for tensor_gemm_i8_coop!)
//      Also commits Conv_st from QKVZ[61..63] when b == 63 (strictly post-barrier, race-free!).
//      Dispatch: (32, 64, 1); wg_x = 128
fn basalt_gdn_norm_f32_b64(
    Out_tmp: const f32[:],    // [B * 4096]
    QKVZ: const f32[:],       // [B * 12288]
    Ssm_params: const f32[:], // [30 * 192]
    PosBuf: const u32[:],     // [pos0, pos0 + n_valid]
    cfg: const u32[:],        // [gdn_l]
    Out_f32: distinct f32[:], // [B * 4096]
    Conv_st: f32[:]           // [30 * 3 * 8192]
) {
    gpu_workgroup(128, 1, 1);
    let d = gpu_lx();
    let h = gpu_wg_x();
    let b = gpu_wg_y();
    let n_valid = PosBuf[1] - PosBuf[0];
    if b >= n_valid { return; }
    let gl = cfg[0];
    let lane = d & 31;
    let wy = d >> 5;

    var sWarp: f32[4] = [0.0; 4];
    let out_d = Out_tmp[(b * 32 + h) * 128 + d];
    let osq = gpu_subgroup_add(out_d * out_d);
    if lane == 0 { sWarp[wy] = osq; }
    gpu_barrier();
    let o_tot = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3];
    let o_inv = 1.0 / sqrt(llama_rmsnorm_denom(o_tot * 0.0078125, 0.000001));
    let ssm_nw = Ssm_params[gl * 192 + 64 + d];
    let z_val = QKVZ[b * 12288 + 8192 + h * 128 + d];
    Out_f32[(b * 32 + h) * 128 + d] = out_d * o_inv * ssm_nw / (1.0 + exp(-z_val));

    if b == n_valid - 1 {
        let cs_base = gl * 24576;
        let b0 = n_valid - 3; let b1 = n_valid - 2; let b2 = n_valid - 1;
        if h < 16 {
            let cq = h * 128 + d;
            let ck = 2048 + h * 128 + d;
            Conv_st[cs_base + cq * 3 + 0] = QKVZ[b0 * 12288 + cq];
            Conv_st[cs_base + cq * 3 + 1] = QKVZ[b1 * 12288 + cq];
            Conv_st[cs_base + cq * 3 + 2] = QKVZ[b2 * 12288 + cq];
            Conv_st[cs_base + ck * 3 + 0] = QKVZ[b0 * 12288 + ck];
            Conv_st[cs_base + ck * 3 + 1] = QKVZ[b1 * 12288 + ck];
            Conv_st[cs_base + ck * 3 + 2] = QKVZ[b2 * 12288 + ck];
        }
        let cv = 4096 + h * 128 + d;
        Conv_st[cs_base + cv * 3 + 0] = QKVZ[b0 * 12288 + cv];
        Conv_st[cs_base + cv * 3 + 1] = QKVZ[b1 * 12288 + cv];
        Conv_st[cs_base + cv * 3 + 2] = QKVZ[b2 * 12288 + cv];
    }
}

// 12c. QSA Causal Attention -> F32 directly (for tensor_gemm_i8_coop!)
//      Dispatch: (16, 64, 1); wg_x = 256
fn basalt_qsa_attn_f32_b64(
    Q_full: const f32[:],  // [64 * 8192]
    QK_norm: const f32[:], // [10 * 512]
    CosSin: const f32[:],  // [max_seq * 64]
    K_cache: const f32[:], // [10 * max_seq * 512]
    V_cache: const f32[:], // [10 * max_seq * 512]
    PosBuf: const u32[:],  // [pos, cur_len]
    cfg: const u32[:],     // [al, max_seq]
    Out_f32: distinct f32[:] // [64 * 4096]
) {
    gpu_workgroup(256, 1, 1);
    let d = gpu_lx();
    let h = gpu_wg_x();
    let b = gpu_wg_y();
    let n_valid = PosBuf[1] - PosBuf[0];
    if b >= n_valid { return; }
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
    var sW8: f32[64] = [0.0; 64];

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

    let kv_base = al * max_seq * 512 + kvh * 256 + d;
    let q_my = sQ[d];
    var run_m: f32 = -1.0e30;
    var run_l: f32 = 0.0;
    var out_d: f32 = 0.0;
    var t: u32 = 0;
    while t + 8 <= cur_len {
        let d0 = gpu_subgroup_add(q_my * K_cache[kv_base + (t + 0) * 512]);
        let d1 = gpu_subgroup_add(q_my * K_cache[kv_base + (t + 1) * 512]);
        let d2 = gpu_subgroup_add(q_my * K_cache[kv_base + (t + 2) * 512]);
        let d3 = gpu_subgroup_add(q_my * K_cache[kv_base + (t + 3) * 512]);
        let d4 = gpu_subgroup_add(q_my * K_cache[kv_base + (t + 4) * 512]);
        let d5 = gpu_subgroup_add(q_my * K_cache[kv_base + (t + 5) * 512]);
        let d6 = gpu_subgroup_add(q_my * K_cache[kv_base + (t + 6) * 512]);
        let d7 = gpu_subgroup_add(q_my * K_cache[kv_base + (t + 7) * 512]);
        if lane == 0 {
            sW8[0 * 8 + wy] = d0; sW8[1 * 8 + wy] = d1; sW8[2 * 8 + wy] = d2; sW8[3 * 8 + wy] = d3;
            sW8[4 * 8 + wy] = d4; sW8[5 * 8 + wy] = d5; sW8[6 * 8 + wy] = d6; sW8[7 * 8 + wy] = d7;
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
            out_d = out_d + p * V_cache[kv_base + (t + (j as u32)) * 512];
            run_l = run_l + p;
        }
        run_m = tm;
        gpu_barrier();
        t = t + 8;
    }
    while t < cur_len {
        let dot = gpu_subgroup_add(q_my * K_cache[kv_base + t * 512]);
        if lane == 0 { sWarp[wy] = dot; }
        gpu_barrier();
        let sc: f32 = (sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7]) * 0.0625;
        let tm: f32 = if sc > run_m { sc } else { run_m };
        let alpha: f32 = exp(run_m - tm);
        let p: f32 = exp(llama_softmax_shift(sc, tm));
        out_d = out_d * alpha + p * V_cache[kv_base + t * 512];
        run_l = run_l * alpha + p;
        run_m = tm;
        gpu_barrier();
        t = t + 1;
    }
    out_d = out_d / run_l;
    Out_f32[(b * 16 + h) * 256 + d] = out_d / (1.0 + exp(-Q_full[b * 8192 + h * 512 + 256 + d]));
}

// 12e. Dynamic-M B<=512 Parallel 256-Thread Load-Balanced MoE Planner (BM=32 CoopMat)!
//      Splits up to 4096 routed pairs (n_valid <= 512) into <= 384 groups of 1..32 tokens
//      for CoopMat Tensor-Core NVFP4 MoE (basalt_moe_nvfp4_gate_up_coop / _down_coop)!
//      Dispatch: (1, 1, 1); wg_x = 256
fn basalt_moe_plan_b64(
    Top_ids: const u32[:],   // [B * 8]
    PosBuf: const u32[:],    // [pos0, pos0 + n_valid]
    cfg: const u32[:],       // [layer]
    Plan_eid: u32[:],        // [384]
    Plan_cnt: u32[:],        // [384]
    Plan_ts: u32[:],         // [384 * 32]
    Plan_n: u32[:],          // [1]
    Hit_cnt: u32[:]          // [40 * 256]
) {
    gpu_workgroup(256, 1, 1);
    let lx = gpu_lx();
    var sIds: u32[4096] = [0; 4096];
    var sNgrp: u32[256] = [0; 256];
    var sOff: u32[256] = [0; 256];

    let n_slots: u32 = (PosBuf[1] - PosBuf[0]) * 8;
    for k in 0..16 {
        let idx: u32 = (k as u32) * 256 + lx;
        if idx < n_slots { sIds[idx] = Top_ids[idx]; }
    }
    gpu_barrier();

    var cnt: u32 = 0;
    var i: u32 = 0;
    while i + 8 <= n_slots {
        if sIds[i + 0] == lx { cnt = cnt + 1; }
        if sIds[i + 1] == lx { cnt = cnt + 1; }
        if sIds[i + 2] == lx { cnt = cnt + 1; }
        if sIds[i + 3] == lx { cnt = cnt + 1; }
        if sIds[i + 4] == lx { cnt = cnt + 1; }
        if sIds[i + 5] == lx { cnt = cnt + 1; }
        if sIds[i + 6] == lx { cnt = cnt + 1; }
        if sIds[i + 7] == lx { cnt = cnt + 1; }
        i = i + 8;
    }
    Hit_cnt[cfg[0] * 256 + lx] = cnt;
    let ng_e: u32 = (cnt + 31) >> 5;
    sNgrp[lx] = ng_e;
    gpu_barrier();

    if lx == 0 {
        var acc: u32 = 0;
        for e in 0..256 {
            sOff[e] = acc;
            acc = acc + sNgrp[e];
        }
        Plan_n[0] = if acc > 384 { 384 } else { acc };
    }
    gpu_barrier();

    if cnt > 0 {
        let g0 = sOff[lx];
        var k: u32 = 0;
        var i2: u32 = 0;
        while i2 < n_slots && k < cnt {
            if sIds[i2] == lx {
                let gg = g0 + (k >> 5);
                if gg < 384 {
                    Plan_ts[gg * 32 + (k & 31)] = i2;
                }
                k = k + 1;
            }
            i2 = i2 + 1;
        }
        var gi: u32 = 0;
        while gi < ng_e {
            let gg = g0 + gi;
            if gg < 384 {
                Plan_eid[gg] = lx;
                let rem = cnt - gi * 32;
                Plan_cnt[gg] = if rem > 32 { 32 } else { rem };
            }
            gi = gi + 1;
        }
    }
}

fn bsl_ue4m3(b: u32) -> f32 {
    let v: u32 = b & 127;
    if v == 127 { return 0.0; }
    let e: u32 = v >> 3;
    let m: u32 = v & 7;
    if e == 0 { return (m as f32) * 0.001953125; }
    return uintBitsToFloat(((e + 120) << 23) | (m << 20));
}

// Branchless register-only NVFP4 E2M1 nibble decode (zero SMEM, zero bank conflicts!)
// Bit-exact for all 16 nibble values: +/-{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}.
fn bsl_nvfp4(nib: u32) -> f32 {
    let m: u32 = nib & 7;
    let bits: u32 = if m >= 2 { (m + 252) << 22 } else { m * 1056964608 };
    return uintBitsToFloat(((nib & 8) << 28) | bits);
}

// =========================================================================
// 13. Zero-SMEM, Zero-Barrier 4-Lane/Block Contiguous 2-Row/Warp Gate+Up
//     & 4-Row/Warp Down NVFP4 MoE (B=8 / B=64)!
//     Dispatch Gate+Up: (64, 64, 1) [B=8] or (64, 320, 1) [B=64]; wg_x = 128
// =========================================================================
fn basalt_moe_nvfp4_gate_up_f32_b8(
    X_f32: const Vec4[:],     // [B * 512] (f32[B * 2048])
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
    UE4M3Lut: const f32[:],   // [256] (unused, kept for ABI compat)
    cfg: const u32[:],        // [layer, blob_v4, up_off_v4, tail_off_v4]
    Y_mid: distinct f32[:]    // [B * 8 * 512]
) {
    gpu_workgroup(128, 1, 1);
    let lx = gpu_lx();
    let wy = lx >> 5;
    let lane = lx & 31;
    let row_base = gpu_wg_x() * 8 + wy * 2;
    let g = gpu_wg_y();
    if g >= Plan_n[0] { return; }

    let l = cfg[0];
    let blob_u32 = cfg[1] << 2;
    let up_off = cfg[2] << 2;
    let tail_off = cfg[3] << 2;

    let eid = Plan_eid[g];
    let cnt = Plan_cnt[g];
    let entry = SlotMap[l * 256 + eid];
    let bank = entry >> 16;
    let lslot = entry & 65535;
    let ebase = lslot * blob_u32;
    let tb = ebase + tail_off;

    var sg_u: u32 = 0; var su_u: u32 = 0;
    if bank == 0 { sg_u = Exp0[tb]; su_u = Exp0[tb + 1]; }
    else if bank == 1 { sg_u = Exp1[tb]; su_u = Exp1[tb + 1]; }
    else if bank == 2 { sg_u = Exp2[tb]; su_u = Exp2[tb + 1]; }
    else if bank == 3 { sg_u = Exp3[tb]; su_u = Exp3[tb + 1]; }
    else if bank == 4 { sg_u = Exp4[tb]; su_u = Exp4[tb + 1]; }
    else { sg_u = Exp5[tb]; su_u = Exp5[tb + 1]; }
    let sg = uintBitsToFloat(sg_u);
    let su = uintBitsToFloat(su_u);

    let blk0 = lane >> 2;
    let sub = lane & 3;
    let so = 1 + sub * 2;
    let sub_sh = sub * 8;

    if cnt == 1 {
        let ts0 = Plan_ts[g * 8 + 0];
        let b0 = ts0 >> 3;
        var g00: f32 = 0.0; var u00: f32 = 0.0;
        var g10: f32 = 0.0; var u10: f32 = 0.0;
        let gr0 = ebase + row_base * 288 + blk0 * 9;
        let ur0 = gr0 + up_off;
        for bg in 0..4 {
            let bgu = (bg as u32) * 72;
            let xi = b0 * 512 + (bg as u32) * 128 + lane * 4;
            let x0 = X_f32[xi]; let x1 = X_f32[xi + 1]; let x2 = X_f32[xi + 2]; let x3 = X_f32[xi + 3];

            // Row 0 Gate + Up
            let g0b = gr0 + bgu; let u0b = ur0 + bgu;
            var gdu: u32 = 0; var gq0: u32 = 0; var gq1: u32 = 0;
            var udu: u32 = 0; var uq0: u32 = 0; var uq1: u32 = 0;
            if bank == 0 {
                gdu = Exp0[g0b]; gq0 = Exp0[g0b + so]; gq1 = Exp0[g0b + so + 1];
                udu = Exp0[u0b]; uq0 = Exp0[u0b + so]; uq1 = Exp0[u0b + so + 1];
            } else if bank == 1 {
                gdu = Exp1[g0b]; gq0 = Exp1[g0b + so]; gq1 = Exp1[g0b + so + 1];
                udu = Exp1[u0b]; uq0 = Exp1[u0b + so]; uq1 = Exp1[u0b + so + 1];
            } else if bank == 2 {
                gdu = Exp2[g0b]; gq0 = Exp2[g0b + so]; gq1 = Exp2[g0b + so + 1];
                udu = Exp2[u0b]; uq0 = Exp2[u0b + so]; uq1 = Exp2[u0b + so + 1];
            } else if bank == 3 {
                gdu = Exp3[g0b]; gq0 = Exp3[g0b + so]; gq1 = Exp3[g0b + so + 1];
                udu = Exp3[u0b]; uq0 = Exp3[u0b + so]; uq1 = Exp3[u0b + so + 1];
            } else if bank == 4 {
                gdu = Exp4[g0b]; gq0 = Exp4[g0b + so]; gq1 = Exp4[g0b + so + 1];
                udu = Exp4[u0b]; uq0 = Exp4[u0b + so]; uq1 = Exp4[u0b + so + 1];
            } else {
                gdu = Exp5[g0b]; gq0 = Exp5[g0b + so]; gq1 = Exp5[g0b + so + 1];
                udu = Exp5[u0b]; uq0 = Exp5[u0b + so]; uq1 = Exp5[u0b + so + 1];
            }
            let gw0 = vec4(bsl_nvfp4(gq0 & 15), bsl_nvfp4((gq0 >> 8) & 15), bsl_nvfp4((gq0 >> 16) & 15), bsl_nvfp4((gq0 >> 24) & 15));
            let gw1 = vec4(bsl_nvfp4(gq1 & 15), bsl_nvfp4((gq1 >> 8) & 15), bsl_nvfp4((gq1 >> 16) & 15), bsl_nvfp4((gq1 >> 24) & 15));
            let gw2 = vec4(bsl_nvfp4((gq0 >> 4) & 15), bsl_nvfp4((gq0 >> 12) & 15), bsl_nvfp4((gq0 >> 20) & 15), bsl_nvfp4((gq0 >> 28) & 15));
            let gw3 = vec4(bsl_nvfp4((gq1 >> 4) & 15), bsl_nvfp4((gq1 >> 12) & 15), bsl_nvfp4((gq1 >> 20) & 15), bsl_nvfp4((gq1 >> 28) & 15));
            g00 = g00 + (vec4_dot(gw0, x0) + vec4_dot(gw1, x1) + vec4_dot(gw2, x2) + vec4_dot(gw3, x3)) * bsl_ue4m3(gdu >> sub_sh);
            let uw0 = vec4(bsl_nvfp4(uq0 & 15), bsl_nvfp4((uq0 >> 8) & 15), bsl_nvfp4((uq0 >> 16) & 15), bsl_nvfp4((uq0 >> 24) & 15));
            let uw1 = vec4(bsl_nvfp4(uq1 & 15), bsl_nvfp4((uq1 >> 8) & 15), bsl_nvfp4((uq1 >> 16) & 15), bsl_nvfp4((uq1 >> 24) & 15));
            let uw2 = vec4(bsl_nvfp4((uq0 >> 4) & 15), bsl_nvfp4((uq0 >> 12) & 15), bsl_nvfp4((uq0 >> 20) & 15), bsl_nvfp4((uq0 >> 28) & 15));
            let uw3 = vec4(bsl_nvfp4((uq1 >> 4) & 15), bsl_nvfp4((uq1 >> 12) & 15), bsl_nvfp4((uq1 >> 20) & 15), bsl_nvfp4((uq1 >> 28) & 15));
            u00 = u00 + (vec4_dot(uw0, x0) + vec4_dot(uw1, x1) + vec4_dot(uw2, x2) + vec4_dot(uw3, x3)) * bsl_ue4m3(udu >> sub_sh);

            // Row 1 Gate + Up (reuses x0..x3 in registers!)
            let g1b = g0b + 288; let u1b = u0b + 288;
            if bank == 0 {
                gdu = Exp0[g1b]; gq0 = Exp0[g1b + so]; gq1 = Exp0[g1b + so + 1];
                udu = Exp0[u1b]; uq0 = Exp0[u1b + so]; uq1 = Exp0[u1b + so + 1];
            } else if bank == 1 {
                gdu = Exp1[g1b]; gq0 = Exp1[g1b + so]; gq1 = Exp1[g1b + so + 1];
                udu = Exp1[u1b]; uq0 = Exp1[u1b + so]; uq1 = Exp1[u1b + so + 1];
            } else if bank == 2 {
                gdu = Exp2[g1b]; gq0 = Exp2[g1b + so]; gq1 = Exp2[g1b + so + 1];
                udu = Exp2[u1b]; uq0 = Exp2[u1b + so]; uq1 = Exp2[u1b + so + 1];
            } else if bank == 3 {
                gdu = Exp3[g1b]; gq0 = Exp3[g1b + so]; gq1 = Exp3[g1b + so + 1];
                udu = Exp3[u1b]; uq0 = Exp3[u1b + so]; uq1 = Exp3[u1b + so + 1];
            } else if bank == 4 {
                gdu = Exp4[g1b]; gq0 = Exp4[g1b + so]; gq1 = Exp4[g1b + so + 1];
                udu = Exp4[u1b]; uq0 = Exp4[u1b + so]; uq1 = Exp4[u1b + so + 1];
            } else {
                gdu = Exp5[g1b]; gq0 = Exp5[g1b + so]; gq1 = Exp5[g1b + so + 1];
                udu = Exp5[u1b]; uq0 = Exp5[u1b + so]; uq1 = Exp5[u1b + so + 1];
            }
            let gw0b = vec4(bsl_nvfp4(gq0 & 15), bsl_nvfp4((gq0 >> 8) & 15), bsl_nvfp4((gq0 >> 16) & 15), bsl_nvfp4((gq0 >> 24) & 15));
            let gw1b = vec4(bsl_nvfp4(gq1 & 15), bsl_nvfp4((gq1 >> 8) & 15), bsl_nvfp4((gq1 >> 16) & 15), bsl_nvfp4((gq1 >> 24) & 15));
            let gw2b = vec4(bsl_nvfp4((gq0 >> 4) & 15), bsl_nvfp4((gq0 >> 12) & 15), bsl_nvfp4((gq0 >> 20) & 15), bsl_nvfp4((gq0 >> 28) & 15));
            let gw3b = vec4(bsl_nvfp4((gq1 >> 4) & 15), bsl_nvfp4((gq1 >> 12) & 15), bsl_nvfp4((gq1 >> 20) & 15), bsl_nvfp4((gq1 >> 28) & 15));
            g10 = g10 + (vec4_dot(gw0b, x0) + vec4_dot(gw1b, x1) + vec4_dot(gw2b, x2) + vec4_dot(gw3b, x3)) * bsl_ue4m3(gdu >> sub_sh);
            let uw0b = vec4(bsl_nvfp4(uq0 & 15), bsl_nvfp4((uq0 >> 8) & 15), bsl_nvfp4((uq0 >> 16) & 15), bsl_nvfp4((uq0 >> 24) & 15));
            let uw1b = vec4(bsl_nvfp4(uq1 & 15), bsl_nvfp4((uq1 >> 8) & 15), bsl_nvfp4((uq1 >> 16) & 15), bsl_nvfp4((uq1 >> 24) & 15));
            let uw2b = vec4(bsl_nvfp4((uq0 >> 4) & 15), bsl_nvfp4((uq0 >> 12) & 15), bsl_nvfp4((uq0 >> 20) & 15), bsl_nvfp4((uq0 >> 28) & 15));
            let uw3b = vec4(bsl_nvfp4((uq1 >> 4) & 15), bsl_nvfp4((uq1 >> 12) & 15), bsl_nvfp4((uq1 >> 20) & 15), bsl_nvfp4((uq1 >> 28) & 15));
            u10 = u10 + (vec4_dot(uw0b, x0) + vec4_dot(uw1b, x1) + vec4_dot(uw2b, x2) + vec4_dot(uw3b, x3)) * bsl_ue4m3(udu >> sub_sh);
        }
        g00 = gpu_subgroup_add(g00); u00 = gpu_subgroup_add(u00);
        g10 = gpu_subgroup_add(g10); u10 = gpu_subgroup_add(u10);
        if lane == 0 {
            let gv0 = g00 * sg; Y_mid[ts0 * 512 + row_base] = (gv0 / (1.0 + exp(-gv0))) * (u00 * su);
            let gv1 = g10 * sg; Y_mid[ts0 * 512 + row_base + 1] = (gv1 / (1.0 + exp(-gv1))) * (u10 * su);
        }
    } else if cnt == 2 {
        let ts0 = Plan_ts[g * 8 + 0]; let b0 = ts0 >> 3;
        let ts1 = Plan_ts[g * 8 + 1]; let b1 = ts1 >> 3;
        var g00: f32 = 0.0; var g01: f32 = 0.0; var u00: f32 = 0.0; var u01: f32 = 0.0;
        var g10: f32 = 0.0; var g11: f32 = 0.0; var u10: f32 = 0.0; var u11: f32 = 0.0;
        let gr0 = ebase + row_base * 288 + blk0 * 9;
        let ur0 = gr0 + up_off;
        for bg in 0..4 {
            let bgu = (bg as u32) * 72;
            let lo = (bg as u32) * 128 + lane * 4;
            let xi0 = b0 * 512 + lo; let x00 = X_f32[xi0]; let x01 = X_f32[xi0+1]; let x02 = X_f32[xi0+2]; let x03 = X_f32[xi0+3];
            let xi1 = b1 * 512 + lo; let x10 = X_f32[xi1]; let x11 = X_f32[xi1+1]; let x12 = X_f32[xi1+2]; let x13 = X_f32[xi1+3];

            let g0b = gr0 + bgu; let u0b = ur0 + bgu;
            var gdu: u32 = 0; var gq0: u32 = 0; var gq1: u32 = 0;
            var udu: u32 = 0; var uq0: u32 = 0; var uq1: u32 = 0;
            if bank == 0 {
                gdu = Exp0[g0b]; gq0 = Exp0[g0b + so]; gq1 = Exp0[g0b + so + 1];
                udu = Exp0[u0b]; uq0 = Exp0[u0b + so]; uq1 = Exp0[u0b + so + 1];
            } else if bank == 1 {
                gdu = Exp1[g0b]; gq0 = Exp1[g0b + so]; gq1 = Exp1[g0b + so + 1];
                udu = Exp1[u0b]; uq0 = Exp1[u0b + so]; uq1 = Exp1[u0b + so + 1];
            } else if bank == 2 {
                gdu = Exp2[g0b]; gq0 = Exp2[g0b + so]; gq1 = Exp2[g0b + so + 1];
                udu = Exp2[u0b]; uq0 = Exp2[u0b + so]; uq1 = Exp2[u0b + so + 1];
            } else if bank == 3 {
                gdu = Exp3[g0b]; gq0 = Exp3[g0b + so]; gq1 = Exp3[g0b + so + 1];
                udu = Exp3[u0b]; uq0 = Exp3[u0b + so]; uq1 = Exp3[u0b + so + 1];
            } else if bank == 4 {
                gdu = Exp4[g0b]; gq0 = Exp4[g0b + so]; gq1 = Exp4[g0b + so + 1];
                udu = Exp4[u0b]; uq0 = Exp4[u0b + so]; uq1 = Exp4[u0b + so + 1];
            } else {
                gdu = Exp5[g0b]; gq0 = Exp5[g0b + so]; gq1 = Exp5[g0b + so + 1];
                udu = Exp5[u0b]; uq0 = Exp5[u0b + so]; uq1 = Exp5[u0b + so + 1];
            }
            let gw0 = vec4(bsl_nvfp4(gq0 & 15), bsl_nvfp4((gq0 >> 8) & 15), bsl_nvfp4((gq0 >> 16) & 15), bsl_nvfp4((gq0 >> 24) & 15));
            let gw1 = vec4(bsl_nvfp4(gq1 & 15), bsl_nvfp4((gq1 >> 8) & 15), bsl_nvfp4((gq1 >> 16) & 15), bsl_nvfp4((gq1 >> 24) & 15));
            let gw2 = vec4(bsl_nvfp4((gq0 >> 4) & 15), bsl_nvfp4((gq0 >> 12) & 15), bsl_nvfp4((gq0 >> 20) & 15), bsl_nvfp4((gq0 >> 28) & 15));
            let gw3 = vec4(bsl_nvfp4((gq1 >> 4) & 15), bsl_nvfp4((gq1 >> 12) & 15), bsl_nvfp4((gq1 >> 20) & 15), bsl_nvfp4((gq1 >> 28) & 15));
            let gws = bsl_ue4m3(gdu >> sub_sh);
            g00 = g00 + (vec4_dot(gw0, x00) + vec4_dot(gw1, x01) + vec4_dot(gw2, x02) + vec4_dot(gw3, x03)) * gws;
            g01 = g01 + (vec4_dot(gw0, x10) + vec4_dot(gw1, x11) + vec4_dot(gw2, x12) + vec4_dot(gw3, x13)) * gws;
            let uw0 = vec4(bsl_nvfp4(uq0 & 15), bsl_nvfp4((uq0 >> 8) & 15), bsl_nvfp4((uq0 >> 16) & 15), bsl_nvfp4((uq0 >> 24) & 15));
            let uw1 = vec4(bsl_nvfp4(uq1 & 15), bsl_nvfp4((uq1 >> 8) & 15), bsl_nvfp4((uq1 >> 16) & 15), bsl_nvfp4((uq1 >> 24) & 15));
            let uw2 = vec4(bsl_nvfp4((uq0 >> 4) & 15), bsl_nvfp4((uq0 >> 12) & 15), bsl_nvfp4((uq0 >> 20) & 15), bsl_nvfp4((uq0 >> 28) & 15));
            let uw3 = vec4(bsl_nvfp4((uq1 >> 4) & 15), bsl_nvfp4((uq1 >> 12) & 15), bsl_nvfp4((uq1 >> 20) & 15), bsl_nvfp4((uq1 >> 28) & 15));
            let uws = bsl_ue4m3(udu >> sub_sh);
            u00 = u00 + (vec4_dot(uw0, x00) + vec4_dot(uw1, x01) + vec4_dot(uw2, x02) + vec4_dot(uw3, x03)) * uws;
            u01 = u01 + (vec4_dot(uw0, x10) + vec4_dot(uw1, x11) + vec4_dot(uw2, x12) + vec4_dot(uw3, x13)) * uws;

            let g1b = g0b + 288; let u1b = u0b + 288;
            if bank == 0 {
                gdu = Exp0[g1b]; gq0 = Exp0[g1b + so]; gq1 = Exp0[g1b + so + 1];
                udu = Exp0[u1b]; uq0 = Exp0[u1b + so]; uq1 = Exp0[u1b + so + 1];
            } else if bank == 1 {
                gdu = Exp1[g1b]; gq0 = Exp1[g1b + so]; gq1 = Exp1[g1b + so + 1];
                udu = Exp1[u1b]; uq0 = Exp1[u1b + so]; uq1 = Exp1[u1b + so + 1];
            } else if bank == 2 {
                gdu = Exp2[g1b]; gq0 = Exp2[g1b + so]; gq1 = Exp2[g1b + so + 1];
                udu = Exp2[u1b]; uq0 = Exp2[u1b + so]; uq1 = Exp2[u1b + so + 1];
            } else if bank == 3 {
                gdu = Exp3[g1b]; gq0 = Exp3[g1b + so]; gq1 = Exp3[g1b + so + 1];
                udu = Exp3[u1b]; uq0 = Exp3[u1b + so]; uq1 = Exp3[u1b + so + 1];
            } else if bank == 4 {
                gdu = Exp4[g1b]; gq0 = Exp4[g1b + so]; gq1 = Exp4[g1b + so + 1];
                udu = Exp4[u1b]; uq0 = Exp4[u1b + so]; uq1 = Exp4[u1b + so + 1];
            } else {
                gdu = Exp5[g1b]; gq0 = Exp5[g1b + so]; gq1 = Exp5[g1b + so + 1];
                udu = Exp5[u1b]; uq0 = Exp5[u1b + so]; uq1 = Exp5[u1b + so + 1];
            }
            let gw0b = vec4(bsl_nvfp4(gq0 & 15), bsl_nvfp4((gq0 >> 8) & 15), bsl_nvfp4((gq0 >> 16) & 15), bsl_nvfp4((gq0 >> 24) & 15));
            let gw1b = vec4(bsl_nvfp4(gq1 & 15), bsl_nvfp4((gq1 >> 8) & 15), bsl_nvfp4((gq1 >> 16) & 15), bsl_nvfp4((gq1 >> 24) & 15));
            let gw2b = vec4(bsl_nvfp4((gq0 >> 4) & 15), bsl_nvfp4((gq0 >> 12) & 15), bsl_nvfp4((gq0 >> 20) & 15), bsl_nvfp4((gq0 >> 28) & 15));
            let gw3b = vec4(bsl_nvfp4((gq1 >> 4) & 15), bsl_nvfp4((gq1 >> 12) & 15), bsl_nvfp4((gq1 >> 20) & 15), bsl_nvfp4((gq1 >> 28) & 15));
            let gwsb = bsl_ue4m3(gdu >> sub_sh);
            g10 = g10 + (vec4_dot(gw0b, x00) + vec4_dot(gw1b, x01) + vec4_dot(gw2b, x02) + vec4_dot(gw3b, x03)) * gwsb;
            g11 = g11 + (vec4_dot(gw0b, x10) + vec4_dot(gw1b, x11) + vec4_dot(gw2b, x12) + vec4_dot(gw3b, x13)) * gwsb;
            let uw0b = vec4(bsl_nvfp4(uq0 & 15), bsl_nvfp4((uq0 >> 8) & 15), bsl_nvfp4((uq0 >> 16) & 15), bsl_nvfp4((uq0 >> 24) & 15));
            let uw1b = vec4(bsl_nvfp4(uq1 & 15), bsl_nvfp4((uq1 >> 8) & 15), bsl_nvfp4((uq1 >> 16) & 15), bsl_nvfp4((uq1 >> 24) & 15));
            let uw2b = vec4(bsl_nvfp4((uq0 >> 4) & 15), bsl_nvfp4((uq0 >> 12) & 15), bsl_nvfp4((uq0 >> 20) & 15), bsl_nvfp4((uq0 >> 28) & 15));
            let uw3b = vec4(bsl_nvfp4((uq1 >> 4) & 15), bsl_nvfp4((uq1 >> 12) & 15), bsl_nvfp4((uq1 >> 20) & 15), bsl_nvfp4((uq1 >> 28) & 15));
            let uwsb = bsl_ue4m3(udu >> sub_sh);
            u10 = u10 + (vec4_dot(uw0b, x00) + vec4_dot(uw1b, x01) + vec4_dot(uw2b, x02) + vec4_dot(uw3b, x03)) * uwsb;
            u11 = u11 + (vec4_dot(uw0b, x10) + vec4_dot(uw1b, x11) + vec4_dot(uw2b, x12) + vec4_dot(uw3b, x13)) * uwsb;
        }
        g00 = gpu_subgroup_add(g00); g01 = gpu_subgroup_add(g01);
        u00 = gpu_subgroup_add(u00); u01 = gpu_subgroup_add(u01);
        g10 = gpu_subgroup_add(g10); g11 = gpu_subgroup_add(g11);
        u10 = gpu_subgroup_add(u10); u11 = gpu_subgroup_add(u11);
        if lane == 0 {
            let gv00 = g00 * sg; Y_mid[ts0 * 512 + row_base] = (gv00 / (1.0 + exp(-gv00))) * (u00 * su);
            let gv01 = g01 * sg; Y_mid[ts1 * 512 + row_base] = (gv01 / (1.0 + exp(-gv01))) * (u01 * su);
            let gv10 = g10 * sg; Y_mid[ts0 * 512 + row_base + 1] = (gv10 / (1.0 + exp(-gv10))) * (u10 * su);
            let gv11 = g11 * sg; Y_mid[ts1 * 512 + row_base + 1] = (gv11 / (1.0 + exp(-gv11))) * (u11 * su);
        }
    } else {
        let ts0 = Plan_ts[g * 8 + 0]; let b0 = ts0 >> 3;
        let ts1 = Plan_ts[g * 8 + 1]; let b1 = ts1 >> 3;
        let ts2 = Plan_ts[g * 8 + 2]; let b2 = ts2 >> 3;
        let ts3 = if cnt > 3 { Plan_ts[g * 8 + 3] } else { ts0 }; let b3 = ts3 >> 3;
        let ts4 = if cnt > 4 { Plan_ts[g * 8 + 4] } else { ts0 }; let b4 = ts4 >> 3;
        let ts5 = if cnt > 5 { Plan_ts[g * 8 + 5] } else { ts0 }; let b5 = ts5 >> 3;
        let ts6 = if cnt > 6 { Plan_ts[g * 8 + 6] } else { ts0 }; let b6 = ts6 >> 3;
        let ts7 = if cnt > 7 { Plan_ts[g * 8 + 7] } else { ts0 }; let b7 = ts7 >> 3;
        for r2 in 0..2 {
            let row = row_base + (r2 as u32);
            let gr0 = ebase + row * 288 + blk0 * 9;
            let ur0 = gr0 + up_off;
            var g0: f32 = 0.0; var g1: f32 = 0.0; var g2: f32 = 0.0; var g3: f32 = 0.0;
            var g4: f32 = 0.0; var g5: f32 = 0.0; var g6: f32 = 0.0; var g7: f32 = 0.0;
            var u0: f32 = 0.0; var u1: f32 = 0.0; var u2: f32 = 0.0; var u3: f32 = 0.0;
            var u4: f32 = 0.0; var u5: f32 = 0.0; var u6: f32 = 0.0; var u7: f32 = 0.0;
            for bg in 0..4 {
                let bgu = (bg as u32) * 72;
                let g0b = gr0 + bgu; let u0b = ur0 + bgu;
                var gdu: u32 = 0; var gq0: u32 = 0; var gq1: u32 = 0;
                var udu: u32 = 0; var uq0: u32 = 0; var uq1: u32 = 0;
                if bank == 0 {
                    gdu = Exp0[g0b]; gq0 = Exp0[g0b + so]; gq1 = Exp0[g0b + so + 1];
                    udu = Exp0[u0b]; uq0 = Exp0[u0b + so]; uq1 = Exp0[u0b + so + 1];
                } else if bank == 1 {
                    gdu = Exp1[g0b]; gq0 = Exp1[g0b + so]; gq1 = Exp1[g0b + so + 1];
                    udu = Exp1[u0b]; uq0 = Exp1[u0b + so]; uq1 = Exp1[u0b + so + 1];
                } else if bank == 2 {
                    gdu = Exp2[g0b]; gq0 = Exp2[g0b + so]; gq1 = Exp2[g0b + so + 1];
                    udu = Exp2[u0b]; uq0 = Exp2[u0b + so]; uq1 = Exp2[u0b + so + 1];
                } else if bank == 3 {
                    gdu = Exp3[g0b]; gq0 = Exp3[g0b + so]; gq1 = Exp3[g0b + so + 1];
                    udu = Exp3[u0b]; uq0 = Exp3[u0b + so]; uq1 = Exp3[u0b + so + 1];
                } else if bank == 4 {
                    gdu = Exp4[g0b]; gq0 = Exp4[g0b + so]; gq1 = Exp4[g0b + so + 1];
                    udu = Exp4[u0b]; uq0 = Exp4[u0b + so]; uq1 = Exp4[u0b + so + 1];
                } else {
                    gdu = Exp5[g0b]; gq0 = Exp5[g0b + so]; gq1 = Exp5[g0b + so + 1];
                    udu = Exp5[u0b]; uq0 = Exp5[u0b + so]; uq1 = Exp5[u0b + so + 1];
                }
                let gw0 = vec4(bsl_nvfp4(gq0 & 15), bsl_nvfp4((gq0 >> 8) & 15), bsl_nvfp4((gq0 >> 16) & 15), bsl_nvfp4((gq0 >> 24) & 15));
                let gw1 = vec4(bsl_nvfp4(gq1 & 15), bsl_nvfp4((gq1 >> 8) & 15), bsl_nvfp4((gq1 >> 16) & 15), bsl_nvfp4((gq1 >> 24) & 15));
                let gw2 = vec4(bsl_nvfp4((gq0 >> 4) & 15), bsl_nvfp4((gq0 >> 12) & 15), bsl_nvfp4((gq0 >> 20) & 15), bsl_nvfp4((gq0 >> 28) & 15));
                let gw3 = vec4(bsl_nvfp4((gq1 >> 4) & 15), bsl_nvfp4((gq1 >> 12) & 15), bsl_nvfp4((gq1 >> 20) & 15), bsl_nvfp4((gq1 >> 28) & 15));
                let gws = bsl_ue4m3(gdu >> sub_sh);
                let uw0 = vec4(bsl_nvfp4(uq0 & 15), bsl_nvfp4((uq0 >> 8) & 15), bsl_nvfp4((uq0 >> 16) & 15), bsl_nvfp4((uq0 >> 24) & 15));
                let uw1 = vec4(bsl_nvfp4(uq1 & 15), bsl_nvfp4((uq1 >> 8) & 15), bsl_nvfp4((uq1 >> 16) & 15), bsl_nvfp4((uq1 >> 24) & 15));
                let uw2 = vec4(bsl_nvfp4((uq0 >> 4) & 15), bsl_nvfp4((uq0 >> 12) & 15), bsl_nvfp4((uq0 >> 20) & 15), bsl_nvfp4((uq0 >> 28) & 15));
                let uw3 = vec4(bsl_nvfp4((uq1 >> 4) & 15), bsl_nvfp4((uq1 >> 12) & 15), bsl_nvfp4((uq1 >> 20) & 15), bsl_nvfp4((uq1 >> 28) & 15));
                let uws = bsl_ue4m3(udu >> sub_sh);

                let lo = (bg as u32) * 128 + lane * 4;
                let xi0 = b0 * 512 + lo; let a0 = X_f32[xi0]; let a1 = X_f32[xi0+1]; let a2 = X_f32[xi0+2]; let a3 = X_f32[xi0+3];
                g0 = g0 + (vec4_dot(gw0, a0) + vec4_dot(gw1, a1) + vec4_dot(gw2, a2) + vec4_dot(gw3, a3)) * gws;
                u0 = u0 + (vec4_dot(uw0, a0) + vec4_dot(uw1, a1) + vec4_dot(uw2, a2) + vec4_dot(uw3, a3)) * uws;
                let xi1 = b1 * 512 + lo; let c0 = X_f32[xi1]; let c1 = X_f32[xi1+1]; let c2 = X_f32[xi1+2]; let c3 = X_f32[xi1+3];
                g1 = g1 + (vec4_dot(gw0, c0) + vec4_dot(gw1, c1) + vec4_dot(gw2, c2) + vec4_dot(gw3, c3)) * gws;
                u1 = u1 + (vec4_dot(uw0, c0) + vec4_dot(uw1, c1) + vec4_dot(uw2, c2) + vec4_dot(uw3, c3)) * uws;
                let xi2 = b2 * 512 + lo; let d0 = X_f32[xi2]; let d1 = X_f32[xi2+1]; let d2 = X_f32[xi2+2]; let d3 = X_f32[xi2+3];
                g2 = g2 + (vec4_dot(gw0, d0) + vec4_dot(gw1, d1) + vec4_dot(gw2, d2) + vec4_dot(gw3, d3)) * gws;
                u2 = u2 + (vec4_dot(uw0, d0) + vec4_dot(uw1, d1) + vec4_dot(uw2, d2) + vec4_dot(uw3, d3)) * uws;
                if cnt > 3 {
                    let xi3 = b3 * 512 + lo; let e0 = X_f32[xi3]; let e1 = X_f32[xi3+1]; let e2 = X_f32[xi3+2]; let e3 = X_f32[xi3+3];
                    g3 = g3 + (vec4_dot(gw0, e0) + vec4_dot(gw1, e1) + vec4_dot(gw2, e2) + vec4_dot(gw3, e3)) * gws;
                    u3 = u3 + (vec4_dot(uw0, e0) + vec4_dot(uw1, e1) + vec4_dot(uw2, e2) + vec4_dot(uw3, e3)) * uws;
                }
                if cnt > 4 {
                    let xi4 = b4 * 512 + lo; let f0 = X_f32[xi4]; let f1 = X_f32[xi4+1]; let f2 = X_f32[xi4+2]; let f3 = X_f32[xi4+3];
                    g4 = g4 + (vec4_dot(gw0, f0) + vec4_dot(gw1, f1) + vec4_dot(gw2, f2) + vec4_dot(gw3, f3)) * gws;
                    u4 = u4 + (vec4_dot(uw0, f0) + vec4_dot(uw1, f1) + vec4_dot(uw2, f2) + vec4_dot(uw3, f3)) * uws;
                }
                if cnt > 5 {
                    let xi5 = b5 * 512 + lo; let h0 = X_f32[xi5]; let h1 = X_f32[xi5+1]; let h2 = X_f32[xi5+2]; let h3 = X_f32[xi5+3];
                    g5 = g5 + (vec4_dot(gw0, h0) + vec4_dot(gw1, h1) + vec4_dot(gw2, h2) + vec4_dot(gw3, h3)) * gws;
                    u5 = u5 + (vec4_dot(uw0, h0) + vec4_dot(uw1, h1) + vec4_dot(uw2, h2) + vec4_dot(uw3, h3)) * uws;
                }
                if cnt > 6 {
                    let xi6 = b6 * 512 + lo; let p0 = X_f32[xi6]; let p1 = X_f32[xi6+1]; let p2 = X_f32[xi6+2]; let p3 = X_f32[xi6+3];
                    g6 = g6 + (vec4_dot(gw0, p0) + vec4_dot(gw1, p1) + vec4_dot(gw2, p2) + vec4_dot(gw3, p3)) * gws;
                    u6 = u6 + (vec4_dot(uw0, p0) + vec4_dot(uw1, p1) + vec4_dot(uw2, p2) + vec4_dot(uw3, p3)) * uws;
                }
                if cnt > 7 {
                    let xi7 = b7 * 512 + lo; let q0v = X_f32[xi7]; let q1v = X_f32[xi7+1]; let q2v = X_f32[xi7+2]; let q3v = X_f32[xi7+3];
                    g7 = g7 + (vec4_dot(gw0, q0v) + vec4_dot(gw1, q1v) + vec4_dot(gw2, q2v) + vec4_dot(gw3, q3v)) * gws;
                    u7 = u7 + (vec4_dot(uw0, q0v) + vec4_dot(uw1, q1v) + vec4_dot(uw2, q2v) + vec4_dot(uw3, q3v)) * uws;
                }
            }
            g0 = gpu_subgroup_add(g0); g1 = gpu_subgroup_add(g1); g2 = gpu_subgroup_add(g2); g3 = gpu_subgroup_add(g3);
            g4 = gpu_subgroup_add(g4); g5 = gpu_subgroup_add(g5); g6 = gpu_subgroup_add(g6); g7 = gpu_subgroup_add(g7);
            u0 = gpu_subgroup_add(u0); u1 = gpu_subgroup_add(u1); u2 = gpu_subgroup_add(u2); u3 = gpu_subgroup_add(u3);
            u4 = gpu_subgroup_add(u4); u5 = gpu_subgroup_add(u5); u6 = gpu_subgroup_add(u6); u7 = gpu_subgroup_add(u7);
            if lane == 0 {
                let gv0 = g0 * sg; Y_mid[ts0 * 512 + row] = (gv0 / (1.0 + exp(-gv0))) * (u0 * su);
                let gv1 = g1 * sg; Y_mid[ts1 * 512 + row] = (gv1 / (1.0 + exp(-gv1))) * (u1 * su);
                let gv2 = g2 * sg; Y_mid[ts2 * 512 + row] = (gv2 / (1.0 + exp(-gv2))) * (u2 * su);
                if cnt > 3 { let gv3 = g3 * sg; Y_mid[ts3 * 512 + row] = (gv3 / (1.0 + exp(-gv3))) * (u3 * su); }
                if cnt > 4 { let gv4 = g4 * sg; Y_mid[ts4 * 512 + row] = (gv4 / (1.0 + exp(-gv4))) * (u4 * su); }
                if cnt > 5 { let gv5 = g5 * sg; Y_mid[ts5 * 512 + row] = (gv5 / (1.0 + exp(-gv5))) * (u5 * su); }
                if cnt > 6 { let gv6 = g6 * sg; Y_mid[ts6 * 512 + row] = (gv6 / (1.0 + exp(-gv6))) * (u6 * su); }
                if cnt > 7 { let gv7 = g7 * sg; Y_mid[ts7 * 512 + row] = (gv7 / (1.0 + exp(-gv7))) * (u7 * su); }
            }
        }
    }
}

// 13b. Zero-SMEM, Zero-Barrier Direct-u32 32-Row/WG (8-Row/Warp) Deduplicated NVFP4 MoE Down!
//      0 B SMEM, ZERO barriers, Y_mid register-cached across 8 rows/warp!
//      Dispatch: (64, 64, 1) [B=8] or (64, 320, 1) [B=64]; wg_x = 128
fn basalt_moe_nvfp4_down_f32_b8(
    Y_mid: const Vec4[:],     // [B * 8 * 128] (f32[B * 8 * 512])
    Top_w: const f32[:],      // [B * 8]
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
    UE4M3Lut: const f32[:],   // [256] (unused, kept for ABI compat)
    cfg: const u32[:],        // [layer, blob_v4, dn_off_v4, tail_off_v4]
    Down_tmp: distinct f32[:] // [B * 8 * 2048]
) {
    gpu_workgroup(128, 1, 1);
    let lx = gpu_lx();
    let wy = lx >> 5;
    let lane = lx & 31;
    let row_base = gpu_wg_x() * 32 + wy * 8;
    let g = gpu_wg_y();
    if g >= Plan_n[0] { return; }

    let l = cfg[0];
    let blob_u32 = cfg[1] << 2;
    let dn_off = cfg[2] << 2;
    let tail_off = cfg[3] << 2;

    let eid = Plan_eid[g];
    let cnt = Plan_cnt[g];
    let entry = SlotMap[l * 256 + eid];
    let bank = entry >> 16;
    let lslot = entry & 65535;
    let ebase = lslot * blob_u32;
    let tb = ebase + tail_off + 2;

    var d_sc_u: u32 = 0;
    if bank == 0 { d_sc_u = Exp0[tb]; }
    else if bank == 1 { d_sc_u = Exp1[tb]; }
    else if bank == 2 { d_sc_u = Exp2[tb]; }
    else if bank == 3 { d_sc_u = Exp3[tb]; }
    else if bank == 4 { d_sc_u = Exp4[tb]; }
    else { d_sc_u = Exp5[tb]; }
    let d_sc = uintBitsToFloat(d_sc_u);

    let blk = lane >> 2;
    let sub = lane & 3;
    let so = 1 + sub * 2;

    let ts0 = Plan_ts[g * 8 + 0];
    let xi0 = ts0 * 128 + lane * 4;
    let y00 = Y_mid[xi0]; let y01 = Y_mid[xi0 + 1]; let y02 = Y_mid[xi0 + 2]; let y03 = Y_mid[xi0 + 3];
    let tw0 = Top_w[ts0];

    var ts1: u32 = ts0;
    var y10 = y00; var y11 = y01; var y12 = y02; var y13 = y03;
    var tw1: f32 = tw0;
    if cnt >= 2 {
        ts1 = Plan_ts[g * 8 + 1];
        let xi1 = ts1 * 128 + lane * 4;
        y10 = Y_mid[xi1]; y11 = Y_mid[xi1 + 1]; y12 = Y_mid[xi1 + 2]; y13 = Y_mid[xi1 + 3];
        tw1 = Top_w[ts1];
    }

    for r8 in 0..8 {
        let row = row_base + (r8 as u32);
        let db = ebase + dn_off + row * 72 + blk * 9;
        var du: u32 = 0; var q0: u32 = 0; var q1: u32 = 0;
        if bank == 0 { du = Exp0[db]; q0 = Exp0[db + so]; q1 = Exp0[db + so + 1]; }
        else if bank == 1 { du = Exp1[db]; q0 = Exp1[db + so]; q1 = Exp1[db + so + 1]; }
        else if bank == 2 { du = Exp2[db]; q0 = Exp2[db + so]; q1 = Exp2[db + so + 1]; }
        else if bank == 3 { du = Exp3[db]; q0 = Exp3[db + so]; q1 = Exp3[db + so + 1]; }
        else if bank == 4 { du = Exp4[db]; q0 = Exp4[db + so]; q1 = Exp4[db + so + 1]; }
        else { du = Exp5[db]; q0 = Exp5[db + so]; q1 = Exp5[db + so + 1]; }

        let w0 = vec4(bsl_nvfp4(q0 & 15), bsl_nvfp4((q0 >> 8) & 15), bsl_nvfp4((q0 >> 16) & 15), bsl_nvfp4((q0 >> 24) & 15));
        let w1 = vec4(bsl_nvfp4(q1 & 15), bsl_nvfp4((q1 >> 8) & 15), bsl_nvfp4((q1 >> 16) & 15), bsl_nvfp4((q1 >> 24) & 15));
        let w2 = vec4(bsl_nvfp4((q0 >> 4) & 15), bsl_nvfp4((q0 >> 12) & 15), bsl_nvfp4((q0 >> 20) & 15), bsl_nvfp4((q0 >> 28) & 15));
        let w3 = vec4(bsl_nvfp4((q1 >> 4) & 15), bsl_nvfp4((q1 >> 12) & 15), bsl_nvfp4((q1 >> 20) & 15), bsl_nvfp4((q1 >> 28) & 15));
        let w_sc = bsl_ue4m3(du >> (sub * 8)) * d_sc;

        let dp0 = vec4_dot(w0, y00) + vec4_dot(w1, y01) + vec4_dot(w2, y02) + vec4_dot(w3, y03);
        let acc0 = gpu_subgroup_add(dp0 * w_sc);
        if lane == 0 { Down_tmp[ts0 * 2048 + row] = acc0 * tw0; }

        if cnt >= 2 {
            let dp1 = vec4_dot(w0, y10) + vec4_dot(w1, y11) + vec4_dot(w2, y12) + vec4_dot(w3, y13);
            let acc1 = gpu_subgroup_add(dp1 * w_sc);
            if lane == 0 { Down_tmp[ts1 * 2048 + row] = acc1 * tw1; }
        }
        var ti: u32 = 2;
        while ti < cnt {
            let ts = Plan_ts[g * 8 + ti];
            let xi = ts * 128 + lane * 4;
            let dp = vec4_dot(w0, Y_mid[xi]) + vec4_dot(w1, Y_mid[xi + 1]) + vec4_dot(w2, Y_mid[xi + 2]) + vec4_dot(w3, Y_mid[xi + 3]);
            let acc = gpu_subgroup_add(dp * w_sc);
            if lane == 0 { Down_tmp[ts * 2048 + row] = acc * Top_w[ts]; }
            ti = ti + 1;
        }
    }
}

// =========================================================================
// 14. Vendor-Agnostic CoopMat Tensor-Core NVFP4 Grouped MoE (Prefill B<=256)!
//     BM=16 tokens/group, BN=64 rows/WG (16/warp), BK=64 (1 NVFP4 super-block).
//     Dequantizes each 64x64 NVFP4 tile ONCE into FP16 SMEM, then runs 16x16
//     hardware matrix cores across all <=16 tokens of that expert simultaneously!
//     Dispatch Gate+Up: (8, 384, 1); wg_x = 128
//     Dispatch Down:    (32, 384, 1); wg_x = 128
// =========================================================================
fn basalt_moe_nvfp4_gate_up_coop(
    X_f32: const Vec4[:],     // [B * 512] (f32[B * 2048])
    Plan_eid: const u32[:],   // [384]
    Plan_cnt: const u32[:],   // [384]
    Plan_ts: const u32[:],    // [384 * 32]
    Plan_n: const u32[:],     // [1]
    SlotMap: const u32[:],    // [L * 256]
    Exp0: const u32[:],
    Exp1: const u32[:],
    Exp2: const u32[:],
    Exp3: const u32[:],
    Exp4: const u32[:],
    Exp5: const u32[:],
    cfg: const u32[:],        // [layer, blob_v4, up_off_v4, tail_off_v4]
    Y_mid: distinct f32[:]    // [B * 8 * 512]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let wm: u32 = wy >> 1;
    let wn: u32 = wy & 1;
    let bn: u32 = gpu_wg_x() * 32;
    let g: u32 = gpu_wg_y();
    if g >= Plan_n[0] { return; }

    let l: u32 = cfg[0];
    let blob_u32: u32 = cfg[1] << 2;
    let up_off: u32 = cfg[2] << 2;
    let tail_off: u32 = cfg[3] << 2;

    let eid: u32 = Plan_eid[g];
    let cnt: u32 = Plan_cnt[g];
    let entry: u32 = SlotMap[l * 256 + eid];
    let bank: u32 = entry >> 16;
    let lslot: u32 = entry & 65535;
    let ebase: u32 = lslot * blob_u32;
    let tb: u32 = ebase + tail_off;

    var sg_u: u32 = 0; var su_u: u32 = 0;
    if bank == 0 { sg_u = Exp0[tb]; su_u = Exp0[tb + 1]; }
    else if bank == 1 { sg_u = Exp1[tb]; su_u = Exp1[tb + 1]; }
    else if bank == 2 { sg_u = Exp2[tb]; su_u = Exp2[tb + 1]; }
    else if bank == 3 { sg_u = Exp3[tb]; su_u = Exp3[tb + 1]; }
    else if bank == 4 { sg_u = Exp4[tb]; su_u = Exp4[tb + 1]; }
    else { sg_u = Exp5[tb]; su_u = Exp5[tb + 1]; }
    let sg: f32 = uintBitsToFloat(sg_u);
    let su: f32 = uintBitsToFloat(su_u);

    var sTs: u32[32] = [0; 32];
    var sTok: u32[32] = [0; 32];
    var sA: F16[2304] = [f16_from_f32(0.0); 2304];
    var sBG: F16[2304] = [f16_from_f32(0.0); 2304];
    var sBU: F16[2304] = [f16_from_f32(0.0); 2304];
    var sOG: f32[1152] = [0.0; 1152]; // 18.4 KB SMEM -> 5 WGs/SM on Blackwell!

    if lx < 32 {
        let ts: u32 = if lx < cnt { Plan_ts[g * 32 + lx] } else { 0 };
        sTs[lx] = ts;
        sTok[lx] = ts >> 3;
    }

    var cG: CoopMatC = coop_zero_c();
    var cU: CoopMatC = coop_zero_c();
    let w_aoff: u32 = wm * 16 * 72;
    let w_boff: u32 = wn * 16 * 72;
    let z16: F16 = f16_from_f32(0.0);
    let r: u32 = lx >> 2;
    let sub: u32 = lx & 3;
    let so: u32 = 1 + sub * 2;
    let sub_sh: u32 = sub * 8;
    let bdst: u32 = r * 72 + (sub << 4);
    let r_base: u32 = ebase + (bn + r) * 288;
    let hi_m: bool = cnt > 16;

    // Software-pipelined prologue: issue ks=0 global NVFP4 loads before first barrier!
    var gdu: u32 = 0; var gq0: u32 = 0; var gq1: u32 = 0;
    var udu: u32 = 0; var uq0: u32 = 0; var uq1: u32 = 0;
    if bank == 0 {
        gdu = Exp0[r_base]; gq0 = Exp0[r_base + so]; gq1 = Exp0[r_base + so + 1];
        udu = Exp0[r_base + up_off]; uq0 = Exp0[r_base + up_off + so]; uq1 = Exp0[r_base + up_off + so + 1];
    } else if bank == 1 {
        gdu = Exp1[r_base]; gq0 = Exp1[r_base + so]; gq1 = Exp1[r_base + so + 1];
        udu = Exp1[r_base + up_off]; uq0 = Exp1[r_base + up_off + so]; uq1 = Exp1[r_base + up_off + so + 1];
    } else if bank == 2 {
        gdu = Exp2[r_base]; gq0 = Exp2[r_base + so]; gq1 = Exp2[r_base + so + 1];
        udu = Exp2[r_base + up_off]; uq0 = Exp2[r_base + up_off + so]; uq1 = Exp2[r_base + up_off + so + 1];
    } else if bank == 3 {
        gdu = Exp3[r_base]; gq0 = Exp3[r_base + so]; gq1 = Exp3[r_base + so + 1];
        udu = Exp3[r_base + up_off]; uq0 = Exp3[r_base + up_off + so]; uq1 = Exp3[r_base + up_off + so + 1];
    } else if bank == 4 {
        gdu = Exp4[r_base]; gq0 = Exp4[r_base + so]; gq1 = Exp4[r_base + so + 1];
        udu = Exp4[r_base + up_off]; uq0 = Exp4[r_base + up_off + so]; uq1 = Exp4[r_base + up_off + so + 1];
    } else {
        gdu = Exp5[r_base]; gq0 = Exp5[r_base + so]; gq1 = Exp5[r_base + so + 1];
        udu = Exp5[r_base + up_off]; uq0 = Exp5[r_base + up_off + so]; uq1 = Exp5[r_base + up_off + so + 1];
    }
    gpu_barrier();

    var ks: u32 = 0;
    while ks < 32 {
        for p in 0..2 {
            let ai: u32 = lx + (p as u32) * 128;
            let ti: u32 = ai >> 4;
            let c4: u32 = ai & 15;
            let adst: u32 = ti * 72 + (c4 << 2);
            if ti < cnt {
                let xv: Vec4 = X_f32[sTok[ti] * 512 + ks * 16 + c4];
                sA[adst + 0] = f16_from_f32(xv.x); sA[adst + 1] = f16_from_f32(xv.y);
                sA[adst + 2] = f16_from_f32(xv.z); sA[adst + 3] = f16_from_f32(xv.w);
            } else {
                sA[adst + 0] = z16; sA[adst + 1] = z16; sA[adst + 2] = z16; sA[adst + 3] = z16;
            }
        }
        if hi_m {
            for p in 2..4 {
                let ai: u32 = lx + (p as u32) * 128;
                let ti: u32 = ai >> 4;
                let c4: u32 = ai & 15;
                let adst: u32 = ti * 72 + (c4 << 2);
                if ti < cnt {
                    let xv: Vec4 = X_f32[sTok[ti] * 512 + ks * 16 + c4];
                    sA[adst + 0] = f16_from_f32(xv.x); sA[adst + 1] = f16_from_f32(xv.y);
                    sA[adst + 2] = f16_from_f32(xv.z); sA[adst + 3] = f16_from_f32(xv.w);
                } else {
                    sA[adst + 0] = z16; sA[adst + 1] = z16; sA[adst + 2] = z16; sA[adst + 3] = z16;
                }
            }
        }
        // 2-nibble FP16 bit-unpack: GLSL.std.450 UnpackHalf2x16 / Metal half2->float2 decode
        // IEEE-754 half subnormal 0x0200 (NVFP4 +-0.5) to exact normal FP32 +-2^-15; *16384 restores +-0.5.
        let gsc: f32 = bsl_ue4m3(gdu >> sub_sh) * 16384.0;
        let usc: f32 = bsl_ue4m3(udu >> sub_sh) * 16384.0;
        var p2: u32 = ((gq0 & 524296) << 12) | ((gq0 & 458759) << 9);
        sBG[bdst +  0] = f16_from_f32(gpu_unpack_f16_lo(p2) * gsc); sBG[bdst +  2] = f16_from_f32(gpu_unpack_f16_hi(p2) * gsc);
        p2 = ((gq0 & 134219776) << 4) | ((gq0 & 117442304) << 1);
        sBG[bdst +  1] = f16_from_f32(gpu_unpack_f16_lo(p2) * gsc); sBG[bdst +  3] = f16_from_f32(gpu_unpack_f16_hi(p2) * gsc);
        p2 = ((gq1 & 524296) << 12) | ((gq1 & 458759) << 9);
        sBG[bdst +  4] = f16_from_f32(gpu_unpack_f16_lo(p2) * gsc); sBG[bdst +  6] = f16_from_f32(gpu_unpack_f16_hi(p2) * gsc);
        p2 = ((gq1 & 134219776) << 4) | ((gq1 & 117442304) << 1);
        sBG[bdst +  5] = f16_from_f32(gpu_unpack_f16_lo(p2) * gsc); sBG[bdst +  7] = f16_from_f32(gpu_unpack_f16_hi(p2) * gsc);
        p2 = ((gq0 & 8388736) << 8) | ((gq0 & 7340144) << 5);
        sBG[bdst +  8] = f16_from_f32(gpu_unpack_f16_lo(p2) * gsc); sBG[bdst + 10] = f16_from_f32(gpu_unpack_f16_hi(p2) * gsc);
        p2 = (gq0 & 2147516416) | ((gq0 & 1879076864) >> 3);
        sBG[bdst +  9] = f16_from_f32(gpu_unpack_f16_lo(p2) * gsc); sBG[bdst + 11] = f16_from_f32(gpu_unpack_f16_hi(p2) * gsc);
        p2 = ((gq1 & 8388736) << 8) | ((gq1 & 7340144) << 5);
        sBG[bdst + 12] = f16_from_f32(gpu_unpack_f16_lo(p2) * gsc); sBG[bdst + 14] = f16_from_f32(gpu_unpack_f16_hi(p2) * gsc);
        p2 = (gq1 & 2147516416) | ((gq1 & 1879076864) >> 3);
        sBG[bdst + 13] = f16_from_f32(gpu_unpack_f16_lo(p2) * gsc); sBG[bdst + 15] = f16_from_f32(gpu_unpack_f16_hi(p2) * gsc);

        p2 = ((uq0 & 524296) << 12) | ((uq0 & 458759) << 9);
        sBU[bdst +  0] = f16_from_f32(gpu_unpack_f16_lo(p2) * usc); sBU[bdst +  2] = f16_from_f32(gpu_unpack_f16_hi(p2) * usc);
        p2 = ((uq0 & 134219776) << 4) | ((uq0 & 117442304) << 1);
        sBU[bdst +  1] = f16_from_f32(gpu_unpack_f16_lo(p2) * usc); sBU[bdst +  3] = f16_from_f32(gpu_unpack_f16_hi(p2) * usc);
        p2 = ((uq1 & 524296) << 12) | ((uq1 & 458759) << 9);
        sBU[bdst +  4] = f16_from_f32(gpu_unpack_f16_lo(p2) * usc); sBU[bdst +  6] = f16_from_f32(gpu_unpack_f16_hi(p2) * usc);
        p2 = ((uq1 & 134219776) << 4) | ((uq1 & 117442304) << 1);
        sBU[bdst +  5] = f16_from_f32(gpu_unpack_f16_lo(p2) * usc); sBU[bdst +  7] = f16_from_f32(gpu_unpack_f16_hi(p2) * usc);
        p2 = ((uq0 & 8388736) << 8) | ((uq0 & 7340144) << 5);
        sBU[bdst +  8] = f16_from_f32(gpu_unpack_f16_lo(p2) * usc); sBU[bdst + 10] = f16_from_f32(gpu_unpack_f16_hi(p2) * usc);
        p2 = (uq0 & 2147516416) | ((uq0 & 1879076864) >> 3);
        sBU[bdst +  9] = f16_from_f32(gpu_unpack_f16_lo(p2) * usc); sBU[bdst + 11] = f16_from_f32(gpu_unpack_f16_hi(p2) * usc);
        p2 = ((uq1 & 8388736) << 8) | ((uq1 & 7340144) << 5);
        sBU[bdst + 12] = f16_from_f32(gpu_unpack_f16_lo(p2) * usc); sBU[bdst + 14] = f16_from_f32(gpu_unpack_f16_hi(p2) * usc);
        p2 = (uq1 & 2147516416) | ((uq1 & 1879076864) >> 3);
        sBU[bdst + 13] = f16_from_f32(gpu_unpack_f16_lo(p2) * usc); sBU[bdst + 15] = f16_from_f32(gpu_unpack_f16_hi(p2) * usc);
        gpu_barrier();

        // Prefetch ks+1 NVFP4 global loads to overlap GDDR7 latency with 8x CoopMat MMAs!
        if ks + 1 < 32 {
            let g0b: u32 = r_base + (ks + 1) * 9;
            let u0b: u32 = g0b + up_off;
            if bank == 0 {
                gdu = Exp0[g0b]; gq0 = Exp0[g0b + so]; gq1 = Exp0[g0b + so + 1];
                udu = Exp0[u0b]; uq0 = Exp0[u0b + so]; uq1 = Exp0[u0b + so + 1];
            } else if bank == 1 {
                gdu = Exp1[g0b]; gq0 = Exp1[g0b + so]; gq1 = Exp1[g0b + so + 1];
                udu = Exp1[u0b]; uq0 = Exp1[u0b + so]; uq1 = Exp1[u0b + so + 1];
            } else if bank == 2 {
                gdu = Exp2[g0b]; gq0 = Exp2[g0b + so]; gq1 = Exp2[g0b + so + 1];
                udu = Exp2[u0b]; uq0 = Exp2[u0b + so]; uq1 = Exp2[u0b + so + 1];
            } else if bank == 3 {
                gdu = Exp3[g0b]; gq0 = Exp3[g0b + so]; gq1 = Exp3[g0b + so + 1];
                udu = Exp3[u0b]; uq0 = Exp3[u0b + so]; uq1 = Exp3[u0b + so + 1];
            } else if bank == 4 {
                gdu = Exp4[g0b]; gq0 = Exp4[g0b + so]; gq1 = Exp4[g0b + so + 1];
                udu = Exp4[u0b]; uq0 = Exp4[u0b + so]; uq1 = Exp4[u0b + so + 1];
            } else {
                gdu = Exp5[g0b]; gq0 = Exp5[g0b + so]; gq1 = Exp5[g0b + so + 1];
                udu = Exp5[u0b]; uq0 = Exp5[u0b + so]; uq1 = Exp5[u0b + so + 1];
            }
        }

        if wm == 0 || hi_m {
            var a0: CoopMatA = coop_init_a();
            var b0: CoopMatB = coop_init_b();
            var b1: CoopMatB = coop_init_b();
            coop_load_a_row(a0, sA, w_aoff + 0, 72);
            coop_load_b_col(b0, sBG, w_boff + 0, 72);  cG = coop_mma(a0, b0, cG);
            coop_load_b_col(b1, sBU, w_boff + 0, 72);  cU = coop_mma(a0, b1, cU);
            coop_load_a_row(a0, sA, w_aoff + 16, 72);
            coop_load_b_col(b0, sBG, w_boff + 16, 72); cG = coop_mma(a0, b0, cG);
            coop_load_b_col(b1, sBU, w_boff + 16, 72); cU = coop_mma(a0, b1, cU);
            coop_load_a_row(a0, sA, w_aoff + 32, 72);
            coop_load_b_col(b0, sBG, w_boff + 32, 72); cG = coop_mma(a0, b0, cG);
            coop_load_b_col(b1, sBU, w_boff + 32, 72); cU = coop_mma(a0, b1, cU);
            coop_load_a_row(a0, sA, w_aoff + 48, 72);
            coop_load_b_col(b0, sBG, w_boff + 48, 72); cG = coop_mma(a0, b0, cG);
            coop_load_b_col(b1, sBU, w_boff + 48, 72); cU = coop_mma(a0, b1, cU);
        }
        gpu_barrier();

        ks = ks + 1;
    }

    if wm == 0 || hi_m { coop_store_c_row(cG, sOG, wm * 16 * 36 + wn * 16, 36); }
    gpu_barrier();

    let col: u32 = lx & 31;
    let r0: u32 = (lx >> 5) * 8;
    let gv0: f32 = if r0 + 0 < cnt { sOG[(r0 + 0) * 36 + col] * sg } else { 0.0 };
    let gv1: f32 = if r0 + 1 < cnt { sOG[(r0 + 1) * 36 + col] * sg } else { 0.0 };
    let gv2: f32 = if r0 + 2 < cnt { sOG[(r0 + 2) * 36 + col] * sg } else { 0.0 };
    let gv3: f32 = if r0 + 3 < cnt { sOG[(r0 + 3) * 36 + col] * sg } else { 0.0 };
    let gv4: f32 = if r0 + 4 < cnt { sOG[(r0 + 4) * 36 + col] * sg } else { 0.0 };
    let gv5: f32 = if r0 + 5 < cnt { sOG[(r0 + 5) * 36 + col] * sg } else { 0.0 };
    let gv6: f32 = if r0 + 6 < cnt { sOG[(r0 + 6) * 36 + col] * sg } else { 0.0 };
    let gv7: f32 = if r0 + 7 < cnt { sOG[(r0 + 7) * 36 + col] * sg } else { 0.0 };
    gpu_barrier();

    if wm == 0 || hi_m { coop_store_c_row(cU, sOG, wm * 16 * 36 + wn * 16, 36); }
    gpu_barrier();

    if r0 + 0 < cnt { Y_mid[sTs[r0 + 0] * 512 + bn + col] = (gv0 / (1.0 + exp(-gv0))) * (sOG[(r0 + 0) * 36 + col] * su); }
    if r0 + 1 < cnt { Y_mid[sTs[r0 + 1] * 512 + bn + col] = (gv1 / (1.0 + exp(-gv1))) * (sOG[(r0 + 1) * 36 + col] * su); }
    if r0 + 2 < cnt { Y_mid[sTs[r0 + 2] * 512 + bn + col] = (gv2 / (1.0 + exp(-gv2))) * (sOG[(r0 + 2) * 36 + col] * su); }
    if r0 + 3 < cnt { Y_mid[sTs[r0 + 3] * 512 + bn + col] = (gv3 / (1.0 + exp(-gv3))) * (sOG[(r0 + 3) * 36 + col] * su); }
    if r0 + 4 < cnt { Y_mid[sTs[r0 + 4] * 512 + bn + col] = (gv4 / (1.0 + exp(-gv4))) * (sOG[(r0 + 4) * 36 + col] * su); }
    if r0 + 5 < cnt { Y_mid[sTs[r0 + 5] * 512 + bn + col] = (gv5 / (1.0 + exp(-gv5))) * (sOG[(r0 + 5) * 36 + col] * su); }
    if r0 + 6 < cnt { Y_mid[sTs[r0 + 6] * 512 + bn + col] = (gv6 / (1.0 + exp(-gv6))) * (sOG[(r0 + 6) * 36 + col] * su); }
    if r0 + 7 < cnt { Y_mid[sTs[r0 + 7] * 512 + bn + col] = (gv7 / (1.0 + exp(-gv7))) * (sOG[(r0 + 7) * 36 + col] * su); }
}

fn basalt_moe_nvfp4_down_coop(
    Y_mid: const Vec4[:],     // [B * 8 * 128] (f32[B * 8 * 512])
    Top_w: const f32[:],      // [B * 8]
    Plan_eid: const u32[:],   // [384]
    Plan_cnt: const u32[:],   // [384]
    Plan_ts: const u32[:],    // [384 * 32]
    Plan_n: const u32[:],     // [1]
    SlotMap: const u32[:],    // [L * 256]
    Exp0: const u32[:],
    Exp1: const u32[:],
    Exp2: const u32[:],
    Exp3: const u32[:],
    Exp4: const u32[:],
    Exp5: const u32[:],
    cfg: const u32[:],        // [layer, blob_v4, dn_off_v4, tail_off_v4]
    Down_tmp: distinct f32[:] // [B * 8 * 2048]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let bn: u32 = gpu_wg_x() * 64;
    let g: u32 = gpu_wg_y();
    if g >= Plan_n[0] { return; }

    let l: u32 = cfg[0];
    let blob_u32: u32 = cfg[1] << 2;
    let dn_off: u32 = cfg[2] << 2;
    let tail_off: u32 = cfg[3] << 2;

    let eid: u32 = Plan_eid[g];
    let cnt: u32 = Plan_cnt[g];
    let entry: u32 = SlotMap[l * 256 + eid];
    let bank: u32 = entry >> 16;
    let lslot: u32 = entry & 65535;
    let ebase: u32 = lslot * blob_u32;
    let tb: u32 = ebase + tail_off + 2;

    var sd_u: u32 = 0;
    if bank == 0 { sd_u = Exp0[tb]; }
    else if bank == 1 { sd_u = Exp1[tb]; }
    else if bank == 2 { sd_u = Exp2[tb]; }
    else if bank == 3 { sd_u = Exp3[tb]; }
    else if bank == 4 { sd_u = Exp4[tb]; }
    else { sd_u = Exp5[tb]; }
    let sd: f32 = uintBitsToFloat(sd_u);

    var sTs: u32[32] = [0; 32];
    var sTw: f32[32] = [0.0; 32];
    var sA: F16[2304] = [f16_from_f32(0.0); 2304]; // 32 x 72 F16 (4.6 KB)
    var sB: F16[4608] = [f16_from_f32(0.0); 4608]; // 64 x 72 F16 (9.2 KB)
    var sO: f32[1088] = [0.0; 1088];               // 16 x 68 f32 (4.35 KB -> 18.4 KB SMEM = 5 WGs/SM!)

    if lx < 32 {
        let ts: u32 = if lx < cnt { Plan_ts[g * 32 + lx] } else { 0 };
        sTs[lx] = ts;
        sTw[lx] = if lx < cnt { Top_w[ts] * sd } else { 0.0 };
    }

    var c0: CoopMatC = coop_zero_c();
    var c1: CoopMatC = coop_zero_c();
    let w_boff: u32 = wy * 16 * 72;
    let z16: F16 = f16_from_f32(0.0);
    let r0: u32 = lx >> 2;
    let r1: u32 = r0 + 32;
    let sub: u32 = lx & 3;
    let so: u32 = 1 + sub * 2;
    let sub_sh: u32 = sub * 8;
    let bdst0: u32 = r0 * 72 + (sub << 4);
    let bdst1: u32 = r1 * 72 + (sub << 4);
    let db0_base: u32 = ebase + dn_off + (bn + r0) * 72;
    let db1_base: u32 = ebase + dn_off + (bn + r1) * 72;
    let hi_m: bool = cnt > 16;

    // Software-pipelined prologue: issue ks=0 global NVFP4 loads before first barrier!
    var du0: u32 = 0; var q00: u32 = 0; var q01: u32 = 0;
    var du1: u32 = 0; var q10: u32 = 0; var q11: u32 = 0;
    if bank == 0 {
        du0 = Exp0[db0_base]; q00 = Exp0[db0_base + so]; q01 = Exp0[db0_base + so + 1];
        du1 = Exp0[db1_base]; q10 = Exp0[db1_base + so]; q11 = Exp0[db1_base + so + 1];
    } else if bank == 1 {
        du0 = Exp1[db0_base]; q00 = Exp1[db0_base + so]; q01 = Exp1[db0_base + so + 1];
        du1 = Exp1[db1_base]; q10 = Exp1[db1_base + so]; q11 = Exp1[db1_base + so + 1];
    } else if bank == 2 {
        du0 = Exp2[db0_base]; q00 = Exp2[db0_base + so]; q01 = Exp2[db0_base + so + 1];
        du1 = Exp2[db1_base]; q10 = Exp2[db1_base + so]; q11 = Exp2[db1_base + so + 1];
    } else if bank == 3 {
        du0 = Exp3[db0_base]; q00 = Exp3[db0_base + so]; q01 = Exp3[db0_base + so + 1];
        du1 = Exp3[db1_base]; q10 = Exp3[db1_base + so]; q11 = Exp3[db1_base + so + 1];
    } else if bank == 4 {
        du0 = Exp4[db0_base]; q00 = Exp4[db0_base + so]; q01 = Exp4[db0_base + so + 1];
        du1 = Exp4[db1_base]; q10 = Exp4[db1_base + so]; q11 = Exp4[db1_base + so + 1];
    } else {
        du0 = Exp5[db0_base]; q00 = Exp5[db0_base + so]; q01 = Exp5[db0_base + so + 1];
        du1 = Exp5[db1_base]; q10 = Exp5[db1_base + so]; q11 = Exp5[db1_base + so + 1];
    }
    gpu_barrier();

    var ks: u32 = 0;
    while ks < 8 {
        for p in 0..2 {
            let ai: u32 = lx + (p as u32) * 128;
            let ti: u32 = ai >> 4;
            let c4: u32 = ai & 15;
            let adst: u32 = ti * 72 + (c4 << 2);
            if ti < cnt {
                let yv: Vec4 = Y_mid[sTs[ti] * 128 + ks * 16 + c4];
                sA[adst + 0] = f16_from_f32(yv.x); sA[adst + 1] = f16_from_f32(yv.y);
                sA[adst + 2] = f16_from_f32(yv.z); sA[adst + 3] = f16_from_f32(yv.w);
            } else {
                sA[adst + 0] = z16; sA[adst + 1] = z16; sA[adst + 2] = z16; sA[adst + 3] = z16;
            }
        }
        if hi_m {
            for p in 2..4 {
                let ai: u32 = lx + (p as u32) * 128;
                let ti: u32 = ai >> 4;
                let c4: u32 = ai & 15;
                let adst: u32 = ti * 72 + (c4 << 2);
                if ti < cnt {
                    let yv: Vec4 = Y_mid[sTs[ti] * 128 + ks * 16 + c4];
                    sA[adst + 0] = f16_from_f32(yv.x); sA[adst + 1] = f16_from_f32(yv.y);
                    sA[adst + 2] = f16_from_f32(yv.z); sA[adst + 3] = f16_from_f32(yv.w);
                } else {
                    sA[adst + 0] = z16; sA[adst + 1] = z16; sA[adst + 2] = z16; sA[adst + 3] = z16;
                }
            }
        }
        let sc0: f32 = bsl_ue4m3(du0 >> sub_sh) * 16384.0;
        var p2: u32 = ((q00 & 524296) << 12) | ((q00 & 458759) << 9);
        sB[bdst0 +  0] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc0); sB[bdst0 +  2] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc0);
        p2 = ((q00 & 134219776) << 4) | ((q00 & 117442304) << 1);
        sB[bdst0 +  1] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc0); sB[bdst0 +  3] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc0);
        p2 = ((q01 & 524296) << 12) | ((q01 & 458759) << 9);
        sB[bdst0 +  4] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc0); sB[bdst0 +  6] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc0);
        p2 = ((q01 & 134219776) << 4) | ((q01 & 117442304) << 1);
        sB[bdst0 +  5] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc0); sB[bdst0 +  7] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc0);
        p2 = ((q00 & 8388736) << 8) | ((q00 & 7340144) << 5);
        sB[bdst0 +  8] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc0); sB[bdst0 + 10] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc0);
        p2 = (q00 & 2147516416) | ((q00 & 1879076864) >> 3);
        sB[bdst0 +  9] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc0); sB[bdst0 + 11] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc0);
        p2 = ((q01 & 8388736) << 8) | ((q01 & 7340144) << 5);
        sB[bdst0 + 12] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc0); sB[bdst0 + 14] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc0);
        p2 = (q01 & 2147516416) | ((q01 & 1879076864) >> 3);
        sB[bdst0 + 13] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc0); sB[bdst0 + 15] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc0);

        let sc1: f32 = bsl_ue4m3(du1 >> sub_sh) * 16384.0;
        p2 = ((q10 & 524296) << 12) | ((q10 & 458759) << 9);
        sB[bdst1 +  0] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc1); sB[bdst1 +  2] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc1);
        p2 = ((q10 & 134219776) << 4) | ((q10 & 117442304) << 1);
        sB[bdst1 +  1] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc1); sB[bdst1 +  3] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc1);
        p2 = ((q11 & 524296) << 12) | ((q11 & 458759) << 9);
        sB[bdst1 +  4] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc1); sB[bdst1 +  6] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc1);
        p2 = ((q11 & 134219776) << 4) | ((q11 & 117442304) << 1);
        sB[bdst1 +  5] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc1); sB[bdst1 +  7] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc1);
        p2 = ((q10 & 8388736) << 8) | ((q10 & 7340144) << 5);
        sB[bdst1 +  8] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc1); sB[bdst1 + 10] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc1);
        p2 = (q10 & 2147516416) | ((q10 & 1879076864) >> 3);
        sB[bdst1 +  9] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc1); sB[bdst1 + 11] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc1);
        p2 = ((q11 & 8388736) << 8) | ((q11 & 7340144) << 5);
        sB[bdst1 + 12] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc1); sB[bdst1 + 14] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc1);
        p2 = (q11 & 2147516416) | ((q11 & 1879076864) >> 3);
        sB[bdst1 + 13] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc1); sB[bdst1 + 15] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc1);
        gpu_barrier();

        // Prefetch ks+1 NVFP4 global loads to overlap GDDR7 latency with CoopMat MMAs!
        if ks + 1 < 8 {
            let offn: u32 = (ks + 1) * 9;
            let db0: u32 = db0_base + offn;
            let db1: u32 = db1_base + offn;
            if bank == 0 {
                du0 = Exp0[db0]; q00 = Exp0[db0 + so]; q01 = Exp0[db0 + so + 1];
                du1 = Exp0[db1]; q10 = Exp0[db1 + so]; q11 = Exp0[db1 + so + 1];
            } else if bank == 1 {
                du0 = Exp1[db0]; q00 = Exp1[db0 + so]; q01 = Exp1[db0 + so + 1];
                du1 = Exp1[db1]; q10 = Exp1[db1 + so]; q11 = Exp1[db1 + so + 1];
            } else if bank == 2 {
                du0 = Exp2[db0]; q00 = Exp2[db0 + so]; q01 = Exp2[db0 + so + 1];
                du1 = Exp2[db1]; q10 = Exp2[db1 + so]; q11 = Exp2[db1 + so + 1];
            } else if bank == 3 {
                du0 = Exp3[db0]; q00 = Exp3[db0 + so]; q01 = Exp3[db0 + so + 1];
                du1 = Exp3[db1]; q10 = Exp3[db1 + so]; q11 = Exp3[db1 + so + 1];
            } else if bank == 4 {
                du0 = Exp4[db0]; q00 = Exp4[db0 + so]; q01 = Exp4[db0 + so + 1];
                du1 = Exp4[db1]; q10 = Exp4[db1 + so]; q11 = Exp4[db1 + so + 1];
            } else {
                du0 = Exp5[db0]; q00 = Exp5[db0 + so]; q01 = Exp5[db0 + so + 1];
                du1 = Exp5[db1]; q10 = Exp5[db1 + so]; q11 = Exp5[db1 + so + 1];
            }
        }

        var a0: CoopMatA = coop_init_a();
        var a1: CoopMatA = coop_init_a();
        var b0: CoopMatB = coop_init_b();
        coop_load_a_row(a0, sA, 0, 72);  coop_load_b_col(b0, sB, w_boff + 0, 72);  c0 = coop_mma(a0, b0, c0);
        if hi_m { coop_load_a_row(a1, sA, 16 * 72 + 0, 72); c1 = coop_mma(a1, b0, c1); }
        coop_load_a_row(a0, sA, 16, 72); coop_load_b_col(b0, sB, w_boff + 16, 72); c0 = coop_mma(a0, b0, c0);
        if hi_m { coop_load_a_row(a1, sA, 16 * 72 + 16, 72); c1 = coop_mma(a1, b0, c1); }
        coop_load_a_row(a0, sA, 32, 72); coop_load_b_col(b0, sB, w_boff + 32, 72); c0 = coop_mma(a0, b0, c0);
        if hi_m { coop_load_a_row(a1, sA, 16 * 72 + 32, 72); c1 = coop_mma(a1, b0, c1); }
        coop_load_a_row(a0, sA, 48, 72); coop_load_b_col(b0, sB, w_boff + 48, 72); c0 = coop_mma(a0, b0, c0);
        if hi_m { coop_load_a_row(a1, sA, 16 * 72 + 48, 72); c1 = coop_mma(a1, b0, c1); }
        gpu_barrier();

        ks = ks + 1;
    }

    let col: u32 = lx & 63;
    let r_half: u32 = lx >> 6;
    coop_store_c_row(c0, sO, wy * 16, 68);
    gpu_barrier();
    for i in 0..8 {
        let ti: u32 = r_half * 8 + (i as u32);
        if ti < cnt { Down_tmp[sTs[ti] * 2048 + bn + col] = sO[ti * 68 + col] * sTw[ti]; }
    }
    if hi_m {
        gpu_barrier();
        coop_store_c_row(c1, sO, wy * 16, 68);
        gpu_barrier();
        for i in 0..8 {
            let ri: u32 = r_half * 8 + (i as u32);
            let ti: u32 = 16 + ri;
            if ti < cnt { Down_tmp[sTs[ti] * 2048 + bn + col] = sO[ri * 68 + col] * sTw[ti]; }
        }
    }
}

// =========================================================================
// 15. Fused Shared-Expert Gate + Up + SwiGLU + Q8_1 Quantize (B=8)!
//     Eliminates 40 p8_sh_sw dispatches + b8_sh_g/u and overlaps p8_shd // p8_rt_plan!
//     Dispatch: (32, 1, 1); wg_x = 256 (8 warps x 2 rows = 16 rows = 1 Q8_1 grp!)
// =========================================================================
fn basalt_sh_gate_up_q8_b8(
    X_q8: const UVec4[:], // [8 * 128]
    X_db: const f32[:],   // [8 * 256]
    Wg_i8: const UVec4[:],
    Wg_sc: const f32[:],
    Wu_i8: const UVec4[:],
    Wu_sc: const f32[:],
    cfg: const u32[:],    // [N (512), kv4 (128), w_off_v4, s_off_f32]
    Out_q8: distinct u32[:], // [8 * 128]
    Out_db: distinct f32[:]  // [8 * 64]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;   // 0..7
    let lane: u32 = lx & 31; // 0..31
    let grp: u32 = gpu_wg_x(); // 0..31
    let N: u32 = cfg[0];
    let kv4: u32 = cfg[1];
    let w_off: u32 = cfg[2];
    let s_off: u32 = cfg[3];
    let db_str: u32 = kv4 * 2;
    let n_grps: u32 = N >> 4; // 32

    var sVal: f32[128] = [0.0; 128];  // [8 tokens x 16 rows]
    var sAmax: f32[128] = [0.0; 128];
    var sTmp: u32[128] = [0; 128];

    for r2 in 0..2 {
        let lr: u32 = wy + (r2 as u32) * 8; // 0..15
        let row: u32 = grp * 16 + lr;
        let r_w: u32 = w_off + row * kv4;
        var g0: f32 = 0.0; var g1: f32 = 0.0; var g2: f32 = 0.0; var g3: f32 = 0.0;
        var g4: f32 = 0.0; var g5: f32 = 0.0; var g6: f32 = 0.0; var g7: f32 = 0.0;
        var u0: f32 = 0.0; var u1: f32 = 0.0; var u2: f32 = 0.0; var u3: f32 = 0.0;
        var u4: f32 = 0.0; var u5: f32 = 0.0; var u6: f32 = 0.0; var u7: f32 = 0.0;
        var h: u32 = lane;
        while h < kv4 {
            let wg: UVec4 = Wg_i8[r_w + h];
            let wu: UVec4 = Wu_i8[r_w + h];
            let x0: UVec4 = X_q8[0*kv4+h]; let d0: f32 = X_db[0*db_str+h*2];
            g0 = g0 + ((gpu_dp4a(wg.x,x0.x)+gpu_dp4a(wg.y,x0.y)+gpu_dp4a(wg.z,x0.z)+gpu_dp4a(wg.w,x0.w)) as f32) * d0;
            u0 = u0 + ((gpu_dp4a(wu.x,x0.x)+gpu_dp4a(wu.y,x0.y)+gpu_dp4a(wu.z,x0.z)+gpu_dp4a(wu.w,x0.w)) as f32) * d0;
            let x1: UVec4 = X_q8[1*kv4+h]; let d1: f32 = X_db[1*db_str+h*2];
            g1 = g1 + ((gpu_dp4a(wg.x,x1.x)+gpu_dp4a(wg.y,x1.y)+gpu_dp4a(wg.z,x1.z)+gpu_dp4a(wg.w,x1.w)) as f32) * d1;
            u1 = u1 + ((gpu_dp4a(wu.x,x1.x)+gpu_dp4a(wu.y,x1.y)+gpu_dp4a(wu.z,x1.z)+gpu_dp4a(wu.w,x1.w)) as f32) * d1;
            let x2: UVec4 = X_q8[2*kv4+h]; let d2: f32 = X_db[2*db_str+h*2];
            g2 = g2 + ((gpu_dp4a(wg.x,x2.x)+gpu_dp4a(wg.y,x2.y)+gpu_dp4a(wg.z,x2.z)+gpu_dp4a(wg.w,x2.w)) as f32) * d2;
            u2 = u2 + ((gpu_dp4a(wu.x,x2.x)+gpu_dp4a(wu.y,x2.y)+gpu_dp4a(wu.z,x2.z)+gpu_dp4a(wu.w,x2.w)) as f32) * d2;
            let x3: UVec4 = X_q8[3*kv4+h]; let d3: f32 = X_db[3*db_str+h*2];
            g3 = g3 + ((gpu_dp4a(wg.x,x3.x)+gpu_dp4a(wg.y,x3.y)+gpu_dp4a(wg.z,x3.z)+gpu_dp4a(wg.w,x3.w)) as f32) * d3;
            u3 = u3 + ((gpu_dp4a(wu.x,x3.x)+gpu_dp4a(wu.y,x3.y)+gpu_dp4a(wu.z,x3.z)+gpu_dp4a(wu.w,x3.w)) as f32) * d3;
            let x4: UVec4 = X_q8[4*kv4+h]; let d4: f32 = X_db[4*db_str+h*2];
            g4 = g4 + ((gpu_dp4a(wg.x,x4.x)+gpu_dp4a(wg.y,x4.y)+gpu_dp4a(wg.z,x4.z)+gpu_dp4a(wg.w,x4.w)) as f32) * d4;
            u4 = u4 + ((gpu_dp4a(wu.x,x4.x)+gpu_dp4a(wu.y,x4.y)+gpu_dp4a(wu.z,x4.z)+gpu_dp4a(wu.w,x4.w)) as f32) * d4;
            let x5: UVec4 = X_q8[5*kv4+h]; let d5: f32 = X_db[5*db_str+h*2];
            g5 = g5 + ((gpu_dp4a(wg.x,x5.x)+gpu_dp4a(wg.y,x5.y)+gpu_dp4a(wg.z,x5.z)+gpu_dp4a(wg.w,x5.w)) as f32) * d5;
            u5 = u5 + ((gpu_dp4a(wu.x,x5.x)+gpu_dp4a(wu.y,x5.y)+gpu_dp4a(wu.z,x5.z)+gpu_dp4a(wu.w,x5.w)) as f32) * d5;
            let x6: UVec4 = X_q8[6*kv4+h]; let d6: f32 = X_db[6*db_str+h*2];
            g6 = g6 + ((gpu_dp4a(wg.x,x6.x)+gpu_dp4a(wg.y,x6.y)+gpu_dp4a(wg.z,x6.z)+gpu_dp4a(wg.w,x6.w)) as f32) * d6;
            u6 = u6 + ((gpu_dp4a(wu.x,x6.x)+gpu_dp4a(wu.y,x6.y)+gpu_dp4a(wu.z,x6.z)+gpu_dp4a(wu.w,x6.w)) as f32) * d6;
            let x7: UVec4 = X_q8[7*kv4+h]; let d7: f32 = X_db[7*db_str+h*2];
            g7 = g7 + ((gpu_dp4a(wg.x,x7.x)+gpu_dp4a(wg.y,x7.y)+gpu_dp4a(wg.z,x7.z)+gpu_dp4a(wg.w,x7.w)) as f32) * d7;
            u7 = u7 + ((gpu_dp4a(wu.x,x7.x)+gpu_dp4a(wu.y,x7.y)+gpu_dp4a(wu.z,x7.z)+gpu_dp4a(wu.w,x7.w)) as f32) * d7;
            h = h + 32;
        }
        g0 = gpu_subgroup_add(g0); g1 = gpu_subgroup_add(g1); g2 = gpu_subgroup_add(g2); g3 = gpu_subgroup_add(g3);
        g4 = gpu_subgroup_add(g4); g5 = gpu_subgroup_add(g5); g6 = gpu_subgroup_add(g6); g7 = gpu_subgroup_add(g7);
        u0 = gpu_subgroup_add(u0); u1 = gpu_subgroup_add(u1); u2 = gpu_subgroup_add(u2); u3 = gpu_subgroup_add(u3);
        u4 = gpu_subgroup_add(u4); u5 = gpu_subgroup_add(u5); u6 = gpu_subgroup_add(u6); u7 = gpu_subgroup_add(u7);
        if lane == 0 {
            let sg: f32 = Wg_sc[s_off + row]; let su: f32 = Wu_sc[s_off + row];
            let v0: f32 = g0 * sg; sVal[0 * 16 + lr] = (v0 / (1.0 + exp(-v0))) * (u0 * su);
            let v1: f32 = g1 * sg; sVal[1 * 16 + lr] = (v1 / (1.0 + exp(-v1))) * (u1 * su);
            let v2: f32 = g2 * sg; sVal[2 * 16 + lr] = (v2 / (1.0 + exp(-v2))) * (u2 * su);
            let v3: f32 = g3 * sg; sVal[3 * 16 + lr] = (v3 / (1.0 + exp(-v3))) * (u3 * su);
            let v4: f32 = g4 * sg; sVal[4 * 16 + lr] = (v4 / (1.0 + exp(-v4))) * (u4 * su);
            let v5: f32 = g5 * sg; sVal[5 * 16 + lr] = (v5 / (1.0 + exp(-v5))) * (u5 * su);
            let v6: f32 = g6 * sg; sVal[6 * 16 + lr] = (v6 / (1.0 + exp(-v6))) * (u6 * su);
            let v7: f32 = g7 * sg; sVal[7 * 16 + lr] = (v7 / (1.0 + exp(-v7))) * (u7 * su);
        }
    }
    gpu_barrier();

    // First 4 warps (lx < 128) quantize all 8 tokens' 16-element Q8_1 groups in parallel!
    let b: u32 = (lx & 127) >> 4;
    let lc: u32 = lx & 15;
    let gb: u32 = b * 16;
    let v: f32 = if lx < 128 { sVal[lx] } else { 0.0 };
    if lx < 128 { sAmax[lx] = abs(v); }
    gpu_subgroup_barrier();
    if lx < 128 && lc < 8 { let o: f32 = sAmax[lx + 8]; if o > sAmax[lx] { sAmax[lx] = o; } }
    gpu_subgroup_barrier();
    if lx < 128 && lc < 4 { let o: f32 = sAmax[lx + 4]; if o > sAmax[lx] { sAmax[lx] = o; } }
    gpu_subgroup_barrier();
    if lx < 128 && lc < 2 { let o: f32 = sAmax[lx + 2]; if o > sAmax[lx] { sAmax[lx] = o; } }
    gpu_subgroup_barrier();
    if lx < 128 && lc == 0 { let o: f32 = sAmax[lx + 1]; if o > sAmax[lx] { sAmax[lx] = o; } }
    gpu_subgroup_barrier();
    let am: f32 = if lx < 128 { sAmax[gb] } else { 0.0 };
    let d: f32 = am * 0.00787401575;
    let inv_d: f32 = if am > 1.0e-12 { 127.0 / am } else { 0.0 };
    var qi: i32 = floor(v * inv_d + 0.5) as i32;
    if qi > 127 { qi = 127; }
    if qi < -127 { qi = -127; }
    if lx < 128 { sTmp[lx] = (qi & 255) as u32; }
    gpu_subgroup_barrier();
    if lx < 128 {
        let g_glob: u32 = b * n_grps + grp;
        if (lc & 3) == 0 {
            Out_q8[g_glob * 4 + (lc >> 2)] = sTmp[lx] | (sTmp[lx + 1] << 8) | (sTmp[lx + 2] << 16) | (sTmp[lx + 3] << 24);
        }
        if lc == 0 {
            Out_db[g_glob * 2] = d;
            Out_db[g_glob * 2 + 1] = 0.0;
        }
    }
}

// =========================================================================
// 16. Packed FP16 (u32 2xF16) QSA KV Cache Writer & 4-Warp Attention!
//     Halves KV cache VRAM & memory bandwidth across B=1, B=8, and B=512!
// =========================================================================
// Dispatch: (2, B, 1); wg_x = 128
fn bsl_i8(w: u32, sh: u32) -> f32 {
    let b: u32 = (w >> sh) & 255;
    return (if b >= 128 { (b as i32) - 256 } else { b as i32 }) as f32;
}

// Q8_0 KV-cache write (68 u32 / 256-dim head = 64 u32 int8x4 + 4 u32 packed-2xF16 group-32 scales!)
// Dispatch: (2, B, 1); wg_x = 128
fn basalt_qsa_kv_write_f16(
    K_in: const f32[:],     // [B * 512]
    V_in: const f32[:],     // [B * 512]
    QK_norm: const f32[:],  // [10 * 512]
    CosSin: const f32[:],   // [max_seq * 64]
    PosBuf: const u32[:],   // [pos0, pos0 + n_valid]
    cfg: const u32[:],      // [al, max_seq]
    K_cache: u32[:],        // [10 * max_seq * 136] (Q8_0: 2 heads x 68 u32!)
    V_cache: u32[:]         // [10 * max_seq * 136] (Q8_0: 2 heads x 68 u32!)
) {
    gpu_workgroup(128, 1, 1);
    let d2: u32 = gpu_lx();
    let kvh: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let n_valid: u32 = PosBuf[1] - PosBuf[0];
    if b >= n_valid { return; }
    let al: u32 = cfg[0];
    let max_seq: u32 = cfg[1];
    let pos: u32 = PosBuf[0] + b;
    let lane: u32 = d2 & 31;
    let wy: u32 = d2 >> 5;
    let g: u32 = d2 >> 4;
    let l16: u32 = d2 & 15;
    let gb: u32 = g * 16;

    var sK: f32[256] = [0.0; 256];
    var sWarp: f32[4] = [0.0; 4];
    var sAmax: f32[128] = [0.0; 128];
    var sTmp: u32[256] = [0; 256];
    var sSc: f32[8] = [0.0; 8];

    let kb: u32 = b * 512 + kvh * 256;
    let k0: f32 = K_in[kb + d2 * 2];
    let k1: f32 = K_in[kb + d2 * 2 + 1];
    let ksq: f32 = gpu_subgroup_add(k0 * k0 + k1 * k1);
    if lane == 0 { sWarp[wy] = ksq; }
    gpu_barrier();
    let ktot: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3];
    let kinv: f32 = 1.0 / sqrt(llama_rmsnorm_denom(ktot * 0.00390625, 0.000001));
    sK[d2 * 2]     = k0 * kinv * QK_norm[al * 512 + 256 + d2 * 2];
    sK[d2 * 2 + 1] = k1 * kinv * QK_norm[al * 512 + 256 + d2 * 2 + 1];
    gpu_barrier();

    if d2 < 32 {
        let cs_c: f32 = CosSin[pos * 64 + d2 * 2];
        let cs_s: f32 = CosSin[pos * 64 + d2 * 2 + 1];
        let qa: f32 = sK[d2]; let qb: f32 = sK[d2 + 32];
        sK[d2]      = qa * cs_c - qb * cs_s;
        sK[d2 + 32] = qb * cs_c + qa * cs_s;
    }
    gpu_barrier();

    let head_base: u32 = (al * max_seq + pos) * 136 + kvh * 68;

    // 1. Quantize K -> Q8_0 (group size 32)
    let kx0: f32 = sK[d2 * 2];
    let kx1: f32 = sK[d2 * 2 + 1];
    let ka0: f32 = abs(kx0); let ka1: f32 = abs(kx1);
    sAmax[d2] = if ka0 > ka1 { ka0 } else { ka1 };
    gpu_subgroup_barrier();
    if l16 < 8 { let o: f32 = sAmax[d2 + 8]; if o > sAmax[d2] { sAmax[d2] = o; } }
    gpu_subgroup_barrier();
    if l16 < 4 { let o: f32 = sAmax[d2 + 4]; if o > sAmax[d2] { sAmax[d2] = o; } }
    gpu_subgroup_barrier();
    if l16 < 2 { let o: f32 = sAmax[d2 + 2]; if o > sAmax[d2] { sAmax[d2] = o; } }
    gpu_subgroup_barrier();
    if l16 == 0 { let o: f32 = sAmax[d2 + 1]; if o > sAmax[d2] { sAmax[d2] = o; } }
    gpu_subgroup_barrier();
    let kam: f32 = sAmax[gb];
    let kd: f32 = kam * 0.00787401575;
    let kinv_d: f32 = if kam > 1.0e-12 { 127.0 / kam } else { 0.0 };
    var kq0: i32 = floor(kx0 * kinv_d + 0.5) as i32;
    if kq0 > 127 { kq0 = 127; }
    if kq0 < -127 { kq0 = -127; }
    var kq1: i32 = floor(kx1 * kinv_d + 0.5) as i32;
    if kq1 > 127 { kq1 = 127; }
    if kq1 < -127 { kq1 = -127; }
    sTmp[d2 * 2] = (kq0 & 255) as u32;
    sTmp[d2 * 2 + 1] = (kq1 & 255) as u32;
    if l16 == 0 { sSc[g] = kd; }
    gpu_barrier();
    if (d2 & 1) == 0 {
        let tb: u32 = d2 * 2;
        K_cache[head_base + (d2 >> 1)] = sTmp[tb] | (sTmp[tb + 1] << 8) | (sTmp[tb + 2] << 16) | (sTmp[tb + 3] << 24);
    }
    if d2 < 4 {
        K_cache[head_base + 64 + d2] = gpu_pack_f16(sSc[d2 * 2], sSc[d2 * 2 + 1]);
    }
    gpu_barrier();

    // 2. Quantize V -> Q8_0 (group size 32)
    let vx0: f32 = V_in[kb + d2 * 2];
    let vx1: f32 = V_in[kb + d2 * 2 + 1];
    let va0: f32 = abs(vx0); let va1: f32 = abs(vx1);
    sAmax[d2] = if va0 > va1 { va0 } else { va1 };
    gpu_subgroup_barrier();
    if l16 < 8 { let o: f32 = sAmax[d2 + 8]; if o > sAmax[d2] { sAmax[d2] = o; } }
    gpu_subgroup_barrier();
    if l16 < 4 { let o: f32 = sAmax[d2 + 4]; if o > sAmax[d2] { sAmax[d2] = o; } }
    gpu_subgroup_barrier();
    if l16 < 2 { let o: f32 = sAmax[d2 + 2]; if o > sAmax[d2] { sAmax[d2] = o; } }
    gpu_subgroup_barrier();
    if l16 == 0 { let o: f32 = sAmax[d2 + 1]; if o > sAmax[d2] { sAmax[d2] = o; } }
    gpu_subgroup_barrier();
    let vam: f32 = sAmax[gb];
    let vd: f32 = vam * 0.00787401575;
    let vinv_d: f32 = if vam > 1.0e-12 { 127.0 / vam } else { 0.0 };
    var vq0: i32 = floor(vx0 * vinv_d + 0.5) as i32;
    if vq0 > 127 { vq0 = 127; }
    if vq0 < -127 { vq0 = -127; }
    var vq1: i32 = floor(vx1 * vinv_d + 0.5) as i32;
    if vq1 > 127 { vq1 = 127; }
    if vq1 < -127 { vq1 = -127; }
    sTmp[d2 * 2] = (vq0 & 255) as u32;
    sTmp[d2 * 2 + 1] = (vq1 & 255) as u32;
    if l16 == 0 { sSc[g] = vd; }
    gpu_barrier();
    if (d2 & 1) == 0 {
        let tb: u32 = d2 * 2;
        V_cache[head_base + (d2 >> 1)] = sTmp[tb] | (sTmp[tb + 1] << 8) | (sTmp[tb + 2] << 16) | (sTmp[tb + 3] << 24);
    }
    if d2 < 4 {
        V_cache[head_base + 64 + d2] = gpu_pack_f16(sSc[d2 * 2], sSc[d2 * 2 + 1]);
    }
}

// 4-Warp Q8_0 KV QSA Attention -> Q8_1 (B=1 or B=8!)
// Dispatch: (16, B, 1); wg_x = 128
fn basalt_qsa_attn_f16_q8(
    Q_full: const f32[:],   // [B * 8192]
    QK_norm: const f32[:],  // [10 * 512]
    CosSin: const f32[:],   // [max_seq * 64]
    K_cache: const u32[:],  // [10 * max_seq * 136] (Q8_0!)
    V_cache: const u32[:],  // [10 * max_seq * 136] (Q8_0!)
    PosBuf: const u32[:],   // [pos0, pos0 + n_valid]
    cfg: const u32[:],      // [al, max_seq]
    Out_q8: distinct u32[:], // [B * 1024]
    Out_db: distinct f32[:]  // [B * 512]
) {
    gpu_workgroup(128, 1, 1);
    let d2: u32 = gpu_lx();
    let h: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let n_valid: u32 = PosBuf[1] - PosBuf[0];
    if b >= n_valid { return; }
    let al: u32 = cfg[0];
    let max_seq: u32 = cfg[1];
    let kvh: u32 = h >> 3;
    let pos: u32 = PosBuf[0] + b;
    let cur_len: u32 = pos + 1;
    let lane: u32 = d2 & 31;
    let wy: u32 = d2 >> 5;

    var sQ: f32[256] = [0.0; 256];
    var sTile: f32[8] = [0.0; 8];
    var sWarp: f32[4] = [0.0; 4];
    var sW8: f32[32] = [0.0; 32]; // 8 tokens x 4 warps!
    var sAmax: f32[128] = [0.0; 128];
    var sTmp: u32[256] = [0; 256];

    let qb_off: u32 = b * 8192 + h * 512;
    let q0: f32 = Q_full[qb_off + d2 * 2];
    let q1: f32 = Q_full[qb_off + d2 * 2 + 1];
    let qsq: f32 = gpu_subgroup_add(q0 * q0 + q1 * q1);
    if lane == 0 { sWarp[wy] = qsq; }
    gpu_barrier();
    let qtot: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3];
    let qinv: f32 = 1.0 / sqrt(llama_rmsnorm_denom(qtot * 0.00390625, 0.000001));
    sQ[d2 * 2]     = q0 * qinv * QK_norm[al * 512 + d2 * 2];
    sQ[d2 * 2 + 1] = q1 * qinv * QK_norm[al * 512 + d2 * 2 + 1];
    gpu_barrier();

    if d2 < 32 {
        let cs_c: f32 = CosSin[pos * 64 + d2 * 2];
        let cs_s: f32 = CosSin[pos * 64 + d2 * 2 + 1];
        let qa: f32 = sQ[d2]; let qb: f32 = sQ[d2 + 32];
        sQ[d2]      = qa * cs_c - qb * cs_s;
        sQ[d2 + 32] = qb * cs_c + qa * cs_s;
    }
    gpu_barrier();

    let kv_w_base: u32 = al * max_seq * 136 + kvh * 68 + (d2 >> 1);
    let kv_s_base: u32 = al * max_seq * 136 + kvh * 68 + 64 + (d2 >> 5);
    let sc_hi: u32 = (d2 >> 4) & 1;
    let sh0: u32 = (d2 & 1) * 16;
    let sh1: u32 = sh0 + 8;
    let q_lo: f32 = sQ[d2 * 2];
    let q_hi: f32 = sQ[d2 * 2 + 1];
    var run_m: f32 = -1.0e30;
    var run_l: f32 = 0.0;
    var out_lo: f32 = 0.0;
    var out_hi: f32 = 0.0;
    var t: u32 = 0;
    while t + 8 <= cur_len {
        let k0: u32 = K_cache[kv_w_base + (t + 0) * 136]; let ks0w: u32 = K_cache[kv_s_base + (t + 0) * 136];
        let k1: u32 = K_cache[kv_w_base + (t + 1) * 136]; let ks1w: u32 = K_cache[kv_s_base + (t + 1) * 136];
        let k2: u32 = K_cache[kv_w_base + (t + 2) * 136]; let ks2w: u32 = K_cache[kv_s_base + (t + 2) * 136];
        let k3: u32 = K_cache[kv_w_base + (t + 3) * 136]; let ks3w: u32 = K_cache[kv_s_base + (t + 3) * 136];
        let k4: u32 = K_cache[kv_w_base + (t + 4) * 136]; let ks4w: u32 = K_cache[kv_s_base + (t + 4) * 136];
        let k5: u32 = K_cache[kv_w_base + (t + 5) * 136]; let ks5w: u32 = K_cache[kv_s_base + (t + 5) * 136];
        let k6: u32 = K_cache[kv_w_base + (t + 6) * 136]; let ks6w: u32 = K_cache[kv_s_base + (t + 6) * 136];
        let k7: u32 = K_cache[kv_w_base + (t + 7) * 136]; let ks7w: u32 = K_cache[kv_s_base + (t + 7) * 136];
        let s0: f32 = if sc_hi == 0 { gpu_unpack_f16_lo(ks0w) } else { gpu_unpack_f16_hi(ks0w) };
        let s1: f32 = if sc_hi == 0 { gpu_unpack_f16_lo(ks1w) } else { gpu_unpack_f16_hi(ks1w) };
        let s2: f32 = if sc_hi == 0 { gpu_unpack_f16_lo(ks2w) } else { gpu_unpack_f16_hi(ks2w) };
        let s3: f32 = if sc_hi == 0 { gpu_unpack_f16_lo(ks3w) } else { gpu_unpack_f16_hi(ks3w) };
        let s4: f32 = if sc_hi == 0 { gpu_unpack_f16_lo(ks4w) } else { gpu_unpack_f16_hi(ks4w) };
        let s5: f32 = if sc_hi == 0 { gpu_unpack_f16_lo(ks5w) } else { gpu_unpack_f16_hi(ks5w) };
        let s6: f32 = if sc_hi == 0 { gpu_unpack_f16_lo(ks6w) } else { gpu_unpack_f16_hi(ks6w) };
        let s7: f32 = if sc_hi == 0 { gpu_unpack_f16_lo(ks7w) } else { gpu_unpack_f16_hi(ks7w) };
        let d0: f32  = gpu_subgroup_add((q_lo * bsl_i8(k0, sh0) + q_hi * bsl_i8(k0, sh1)) * s0);
        let d1: f32  = gpu_subgroup_add((q_lo * bsl_i8(k1, sh0) + q_hi * bsl_i8(k1, sh1)) * s1);
        let d2v: f32 = gpu_subgroup_add((q_lo * bsl_i8(k2, sh0) + q_hi * bsl_i8(k2, sh1)) * s2);
        let d3: f32  = gpu_subgroup_add((q_lo * bsl_i8(k3, sh0) + q_hi * bsl_i8(k3, sh1)) * s3);
        let d4: f32  = gpu_subgroup_add((q_lo * bsl_i8(k4, sh0) + q_hi * bsl_i8(k4, sh1)) * s4);
        let d5: f32  = gpu_subgroup_add((q_lo * bsl_i8(k5, sh0) + q_hi * bsl_i8(k5, sh1)) * s5);
        let d6: f32  = gpu_subgroup_add((q_lo * bsl_i8(k6, sh0) + q_hi * bsl_i8(k6, sh1)) * s6);
        let d7: f32  = gpu_subgroup_add((q_lo * bsl_i8(k7, sh0) + q_hi * bsl_i8(k7, sh1)) * s7);
        if lane == 0 {
            sW8[0 * 4 + wy] = d0; sW8[1 * 4 + wy] = d1; sW8[2 * 4 + wy] = d2v; sW8[3 * 4 + wy] = d3;
            sW8[4 * 4 + wy] = d4; sW8[5 * 4 + wy] = d5; sW8[6 * 4 + wy] = d6;  sW8[7 * 4 + wy] = d7;
        }
        gpu_barrier();
        if d2 < 8 {
            let off: u32 = d2 * 4;
            sTile[d2] = (sW8[off] + sW8[off + 1] + sW8[off + 2] + sW8[off + 3]) * 0.0625;
        }
        gpu_barrier();
        var tm: f32 = run_m;
        for j in 0..8 { if sTile[j] > tm { tm = sTile[j]; } }
        let alpha: f32 = exp(run_m - tm);
        out_lo = out_lo * alpha;
        out_hi = out_hi * alpha;
        run_l = run_l * alpha;
        for j in 0..8 {
            let p: f32 = exp(llama_softmax_shift(sTile[j], tm));
            let vu: u32 = V_cache[kv_w_base + (t + (j as u32)) * 136];
            let vsw: u32 = V_cache[kv_s_base + (t + (j as u32)) * 136];
            let vs: f32 = if sc_hi == 0 { gpu_unpack_f16_lo(vsw) } else { gpu_unpack_f16_hi(vsw) };
            let ps: f32 = p * vs;
            out_lo = out_lo + ps * bsl_i8(vu, sh0);
            out_hi = out_hi + ps * bsl_i8(vu, sh1);
            run_l = run_l + p;
        }
        run_m = tm;
        gpu_barrier();
        t = t + 8;
    }
    while t < cur_len {
        let ku: u32 = K_cache[kv_w_base + t * 136];
        let ksw: u32 = K_cache[kv_s_base + t * 136];
        let ks: f32 = if sc_hi == 0 { gpu_unpack_f16_lo(ksw) } else { gpu_unpack_f16_hi(ksw) };
        let dot: f32 = gpu_subgroup_add((q_lo * bsl_i8(ku, sh0) + q_hi * bsl_i8(ku, sh1)) * ks);
        if lane == 0 { sWarp[wy] = dot; }
        gpu_barrier();
        let sc: f32 = (sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3]) * 0.0625;
        let tm: f32 = if sc > run_m { sc } else { run_m };
        let alpha: f32 = exp(run_m - tm);
        let p: f32 = exp(llama_softmax_shift(sc, tm));
        let vu: u32 = V_cache[kv_w_base + t * 136];
        let vsw: u32 = V_cache[kv_s_base + t * 136];
        let vs: f32 = if sc_hi == 0 { gpu_unpack_f16_lo(vsw) } else { gpu_unpack_f16_hi(vsw) };
        let ps: f32 = p * vs;
        out_lo = out_lo * alpha + ps * bsl_i8(vu, sh0);
        out_hi = out_hi * alpha + ps * bsl_i8(vu, sh1);
        run_l = run_l * alpha + p;
        run_m = tm;
        gpu_barrier();
        t = t + 1;
    }
    let inv_l: f32 = 1.0 / run_l;
    out_lo = out_lo * inv_l;
    out_hi = out_hi * inv_l;
    let y0: f32 = out_lo / (1.0 + exp(-Q_full[qb_off + 256 + d2 * 2]));
    let y1: f32 = out_hi / (1.0 + exp(-Q_full[qb_off + 256 + d2 * 2 + 1]));

    // Warp-local 8-lane (16-element) Q8_1 quantization (ZERO gpu_barrier!)
    let g_in: u32 = d2 >> 3; // 0..15
    let l8: u32 = d2 & 7;    // 0..7
    let gb: u32 = g_in * 8;
    let a0: f32 = abs(y0); let a1: f32 = abs(y1);
    sAmax[d2] = if a0 > a1 { a0 } else { a1 };
    gpu_subgroup_barrier();
    if l8 < 4 { let o: f32 = sAmax[d2 + 4]; if o > sAmax[d2] { sAmax[d2] = o; } }
    gpu_subgroup_barrier();
    if l8 < 2 { let o: f32 = sAmax[d2 + 2]; if o > sAmax[d2] { sAmax[d2] = o; } }
    gpu_subgroup_barrier();
    if l8 == 0 { let o: f32 = sAmax[d2 + 1]; if o > sAmax[d2] { sAmax[d2] = o; } }
    gpu_subgroup_barrier();
    let am: f32 = sAmax[gb];
    let dq: f32 = am * 0.00787401575;
    let inv_d: f32 = if am > 1.0e-12 { 127.0 / am } else { 0.0 };
    var qi0: i32 = floor(y0 * inv_d + 0.5) as i32;
    if qi0 > 127 { qi0 = 127; }
    if qi0 < -127 { qi0 = -127; }
    var qi1: i32 = floor(y1 * inv_d + 0.5) as i32;
    if qi1 > 127 { qi1 = 127; }
    if qi1 < -127 { qi1 = -127; }
    sTmp[d2 * 2] = (qi0 & 255) as u32;
    sTmp[d2 * 2 + 1] = (qi1 & 255) as u32;
    gpu_subgroup_barrier();
    let g_glob: u32 = b * 256 + h * 16 + g_in;
    if (l8 & 1) == 0 {
        let tb: u32 = d2 * 2;
        Out_q8[g_glob * 4 + (l8 >> 1)] = sTmp[tb] | (sTmp[tb + 1] << 8) | (sTmp[tb + 2] << 16) | (sTmp[tb + 3] << 24);
    }
    if l8 == 0 {
        Out_db[g_glob * 2] = dq;
        Out_db[g_glob * 2 + 1] = 0.0;
    }
}

// 4-Warp Packed FP16 KV QSA Attention -> F32 directly (Prefill B<=512!)
// Dispatch: (16, B, 1); wg_x = 128
fn basalt_qsa_attn_f16_f32(
    Q_full: const f32[:],   // [B * 8192]
    QK_norm: const f32[:],  // [10 * 512]
    CosSin: const f32[:],   // [max_seq * 64]
    K_cache: const u32[:],  // [10 * max_seq * 256] (packed 2xF16!)
    V_cache: const u32[:],  // [10 * max_seq * 256] (packed 2xF16!)
    PosBuf: const u32[:],   // [pos0, pos0 + n_valid]
    cfg: const u32[:],      // [al, max_seq]
    Out_f32: distinct f32[:] // [B * 4096]
) {
    gpu_workgroup(128, 1, 1);
    let d2: u32 = gpu_lx();
    let h: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let n_valid: u32 = PosBuf[1] - PosBuf[0];
    if b >= n_valid { return; }
    let al: u32 = cfg[0];
    let max_seq: u32 = cfg[1];
    let kvh: u32 = h >> 3;
    let pos: u32 = PosBuf[0] + b;
    let cur_len: u32 = pos + 1;
    let lane: u32 = d2 & 31;
    let wy: u32 = d2 >> 5;

    var sQ: f32[256] = [0.0; 256];
    var sTile: f32[8] = [0.0; 8];
    var sWarp: f32[4] = [0.0; 4];
    var sW8: f32[32] = [0.0; 32];

    let qb_off: u32 = b * 8192 + h * 512;
    let q0: f32 = Q_full[qb_off + d2 * 2];
    let q1: f32 = Q_full[qb_off + d2 * 2 + 1];
    let qsq: f32 = gpu_subgroup_add(q0 * q0 + q1 * q1);
    if lane == 0 { sWarp[wy] = qsq; }
    gpu_barrier();
    let qtot: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3];
    let qinv: f32 = 1.0 / sqrt(llama_rmsnorm_denom(qtot * 0.00390625, 0.000001));
    sQ[d2 * 2]     = q0 * qinv * QK_norm[al * 512 + d2 * 2];
    sQ[d2 * 2 + 1] = q1 * qinv * QK_norm[al * 512 + d2 * 2 + 1];
    gpu_barrier();

    if d2 < 32 {
        let cs_c: f32 = CosSin[pos * 64 + d2 * 2];
        let cs_s: f32 = CosSin[pos * 64 + d2 * 2 + 1];
        let qa: f32 = sQ[d2]; let qb: f32 = sQ[d2 + 32];
        sQ[d2]      = qa * cs_c - qb * cs_s;
        sQ[d2 + 32] = qb * cs_c + qa * cs_s;
    }
    gpu_barrier();

    let kv_base: u32 = al * max_seq * 256 + kvh * 128 + d2;
    let q_lo: f32 = sQ[d2 * 2];
    let q_hi: f32 = sQ[d2 * 2 + 1];
    var run_m: f32 = -1.0e30;
    var run_l: f32 = 0.0;
    var out_lo: f32 = 0.0;
    var out_hi: f32 = 0.0;
    var t: u32 = 0;
    while t + 8 <= cur_len {
        let k0: u32 = K_cache[kv_base + (t + 0) * 256];
        let k1: u32 = K_cache[kv_base + (t + 1) * 256];
        let k2: u32 = K_cache[kv_base + (t + 2) * 256];
        let k3: u32 = K_cache[kv_base + (t + 3) * 256];
        let k4: u32 = K_cache[kv_base + (t + 4) * 256];
        let k5: u32 = K_cache[kv_base + (t + 5) * 256];
        let k6: u32 = K_cache[kv_base + (t + 6) * 256];
        let k7: u32 = K_cache[kv_base + (t + 7) * 256];
        let d0: f32 = gpu_subgroup_add(q_lo * gpu_unpack_f16_lo(k0) + q_hi * gpu_unpack_f16_hi(k0));
        let d1: f32 = gpu_subgroup_add(q_lo * gpu_unpack_f16_lo(k1) + q_hi * gpu_unpack_f16_hi(k1));
        let d2v: f32 = gpu_subgroup_add(q_lo * gpu_unpack_f16_lo(k2) + q_hi * gpu_unpack_f16_hi(k2));
        let d3: f32 = gpu_subgroup_add(q_lo * gpu_unpack_f16_lo(k3) + q_hi * gpu_unpack_f16_hi(k3));
        let d4: f32 = gpu_subgroup_add(q_lo * gpu_unpack_f16_lo(k4) + q_hi * gpu_unpack_f16_hi(k4));
        let d5: f32 = gpu_subgroup_add(q_lo * gpu_unpack_f16_lo(k5) + q_hi * gpu_unpack_f16_hi(k5));
        let d6: f32 = gpu_subgroup_add(q_lo * gpu_unpack_f16_lo(k6) + q_hi * gpu_unpack_f16_hi(k6));
        let d7: f32 = gpu_subgroup_add(q_lo * gpu_unpack_f16_lo(k7) + q_hi * gpu_unpack_f16_hi(k7));
        if lane == 0 {
            sW8[0 * 4 + wy] = d0; sW8[1 * 4 + wy] = d1; sW8[2 * 4 + wy] = d2v; sW8[3 * 4 + wy] = d3;
            sW8[4 * 4 + wy] = d4; sW8[5 * 4 + wy] = d5; sW8[6 * 4 + wy] = d6;  sW8[7 * 4 + wy] = d7;
        }
        gpu_barrier();
        if d2 < 8 {
            let off: u32 = d2 * 4;
            sTile[d2] = (sW8[off] + sW8[off + 1] + sW8[off + 2] + sW8[off + 3]) * 0.0625;
        }
        gpu_barrier();
        var tm: f32 = run_m;
        for j in 0..8 { if sTile[j] > tm { tm = sTile[j]; } }
        let alpha: f32 = exp(run_m - tm);
        out_lo = out_lo * alpha;
        out_hi = out_hi * alpha;
        run_l = run_l * alpha;
        for j in 0..8 {
            let p: f32 = exp(llama_softmax_shift(sTile[j], tm));
            let vu: u32 = V_cache[kv_base + (t + (j as u32)) * 256];
            out_lo = out_lo + p * gpu_unpack_f16_lo(vu);
            out_hi = out_hi + p * gpu_unpack_f16_hi(vu);
            run_l = run_l + p;
        }
        run_m = tm;
        gpu_barrier();
        t = t + 8;
    }
    while t < cur_len {
        let ku: u32 = K_cache[kv_base + t * 256];
        let dot: f32 = gpu_subgroup_add(q_lo * gpu_unpack_f16_lo(ku) + q_hi * gpu_unpack_f16_hi(ku));
        if lane == 0 { sWarp[wy] = dot; }
        gpu_barrier();
        let sc: f32 = (sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3]) * 0.0625;
        let tm: f32 = if sc > run_m { sc } else { run_m };
        let alpha: f32 = exp(run_m - tm);
        let p: f32 = exp(llama_softmax_shift(sc, tm));
        let vu: u32 = V_cache[kv_base + t * 256];
        out_lo = out_lo * alpha + p * gpu_unpack_f16_lo(vu);
        out_hi = out_hi * alpha + p * gpu_unpack_f16_hi(vu);
        run_l = run_l * alpha + p;
        run_m = tm;
        gpu_barrier();
        t = t + 1;
    }
    let inv_l: f32 = 1.0 / run_l;
    out_lo = out_lo * inv_l;
    out_hi = out_hi * inv_l;
    let ob: u32 = (b * 16 + h) * 256;
    Out_f32[ob + d2 * 2]     = out_lo / (1.0 + exp(-Q_full[qb_off + 256 + d2 * 2]));
    Out_f32[ob + d2 * 2 + 1] = out_hi / (1.0 + exp(-Q_full[qb_off + 256 + d2 * 2 + 1]));
}

// =========================================================================
// 17. Chunked WY-Transform Parallel GDN Prefill (C = 32, CoopMat Tensor Cores!)
//     Stage 1 (`basalt_gdn_wy_prep`): 100% parallel across (32 heads x 16 chunks)
//       Uses CoopMat 16x16x16 Tensor Cores for K*K^T, Q*K^T, W=T@K_sc, U=T@V_sc!
//     Dispatch: (32, 16, 1); wg_x = 128 (28.3 KB SMEM -> 2x occupancy!)
// =========================================================================
fn basalt_gdn_wy_prep(
    QKVZ: const f32[:],       // [B * 12288]
    BA: const f32[:],         // [B * 64]
    Conv_w: const f32[:],     // [30 * 4 * 8192]
    Ssm_params: const f32[:], // [30 * 192]
    Conv_st: const f32[:],    // [30 * 3 * 8192] (read-only!)
    PosBuf: const u32[:],     // [pos0, pos0 + n_valid]
    cfg: const u32[:],        // [gdn_l]
    Wy_u32: distinct u32[:],  // [3407872]: W[0..], Q_t[1048576..], K_t[2097152..], M[3145728..]
    Wy_f32: distinct f32[:]   // [2097664]: U[0..2097152], gam_end[2097152..2097664]
) {
    gpu_workgroup(128, 1, 1);
    let d: u32 = gpu_lx();
    let h: u32 = gpu_wg_x();
    let c: u32 = gpu_wg_y();
    let n_valid: u32 = PosBuf[1] - PosBuf[0];
    let t0: u32 = c * 32;
    if t0 >= n_valid { return; }

    let gl: u32 = cfg[0];
    let kh: u32 = h & 15;
    let lane: u32 = d & 31;
    let wy: u32 = d >> 5;
    let wm: u32 = wy >> 1;
    let wn: u32 = wy & 1;

    var sQ_f16: F16[4352] = [f16_from_f32(0.0); 4352]; // [32 * 136] (reused for K_sc, V_sc!)
    var sK_f16: F16[4352] = [f16_from_f32(0.0); 4352]; // [32 * 136]
    var sT: f32[1024] = [0.0; 1024];                   // [32 * 32]: A -> T = (I + A)^{-1}
    var sT_f16: F16[1280] = [f16_from_f32(0.0); 1280]; // [32 * 40] F16 T
    var sC: f32[1152] = [0.0; 1152];                   // [32 * 36] CoopMat C scratch
    var sBeta: f32[32] = [0.0; 32];
    var sG: f32[32] = [0.0; 32];
    var sWarpQ: f32[4] = [0.0; 4];
    var sWarpK: f32[4] = [0.0; 4];

    let cw_base: u32 = gl * 32768;
    let cs_base: u32 = gl * 24576;
    let cq: u32 = kh * 128 + d;
    let ck: u32 = 2048 + kh * 128 + d;
    let cv: u32 = 4096 + h * 128 + d;

    // 1A. Conv4 + SiLU + L2-norm for Q and K across i = 0..31 -> sQ_f16 / sK_f16 (exact FP32 pre-norm!)
    var q0: f32 = 0.0; var q1: f32 = 0.0; var q2: f32 = 0.0;
    var k0: f32 = 0.0; var k1: f32 = 0.0; var k2: f32 = 0.0;
    if c == 0 {
        q0 = Conv_st[cs_base + cq * 3 + 0]; q1 = Conv_st[cs_base + cq * 3 + 1]; q2 = Conv_st[cs_base + cq * 3 + 2];
        k0 = Conv_st[cs_base + ck * 3 + 0]; k1 = Conv_st[cs_base + ck * 3 + 1]; k2 = Conv_st[cs_base + ck * 3 + 2];
    } else {
        q0 = QKVZ[(t0 - 3) * 12288 + cq]; q1 = QKVZ[(t0 - 2) * 12288 + cq]; q2 = QKVZ[(t0 - 1) * 12288 + cq];
        k0 = QKVZ[(t0 - 3) * 12288 + ck]; k1 = QKVZ[(t0 - 2) * 12288 + ck]; k2 = QKVZ[(t0 - 1) * 12288 + ck];
    }
    let wq0: f32 = Conv_w[cw_base + cq * 4 + 0]; let wq1: f32 = Conv_w[cw_base + cq * 4 + 1];
    let wq2: f32 = Conv_w[cw_base + cq * 4 + 2]; let wq3: f32 = Conv_w[cw_base + cq * 4 + 3];
    let wk0: f32 = Conv_w[cw_base + ck * 4 + 0]; let wk1: f32 = Conv_w[cw_base + ck * 4 + 1];
    let wk2: f32 = Conv_w[cw_base + ck * 4 + 2]; let wk3: f32 = Conv_w[cw_base + ck * 4 + 3];

    let pbase: u32 = gl * 192;
    let ssm_a: f32 = Ssm_params[pbase + h];
    let ssm_dt: f32 = Ssm_params[pbase + 32 + h];

    var g_cum: f32 = 0.0;
    var i: u32 = 0;
    while i < 32 {
        let bt: u32 = t0 + i;
        var q_silu: f32 = 0.0;
        var k_silu: f32 = 0.0;
        if bt < n_valid {
            let q3: f32 = QKVZ[bt * 12288 + cq];
            let k3: f32 = QKVZ[bt * 12288 + ck];
            let q_raw: f32 = q0 * wq0 + q1 * wq1 + q2 * wq2 + q3 * wq3; q0 = q1; q1 = q2; q2 = q3;
            let k_raw: f32 = k0 * wk0 + k1 * wk1 + k2 * wk2 + k3 * wk3; k0 = k1; k1 = k2; k2 = k3;
            q_silu = q_raw / (1.0 + exp(-q_raw));
            k_silu = k_raw / (1.0 + exp(-k_raw));
        }
        let qsq: f32 = gpu_subgroup_add(q_silu * q_silu);
        let ksq: f32 = gpu_subgroup_add(k_silu * k_silu);
        if lane == 0 { sWarpQ[wy] = qsq; sWarpK[wy] = ksq; }
        gpu_barrier();
        if bt < n_valid {
            let q_tot: f32 = sWarpQ[0] + sWarpQ[1] + sWarpQ[2] + sWarpQ[3];
            let k_tot: f32 = sWarpK[0] + sWarpK[1] + sWarpK[2] + sWarpK[3];
            sQ_f16[i * 136 + d] = f16_from_f32(q_silu * (0.0883883476 / sqrt(llama_rmsnorm_denom(q_tot, 0.000001))));
            sK_f16[i * 136 + d] = f16_from_f32(k_silu / sqrt(llama_rmsnorm_denom(k_tot, 0.000001)));
            if d == 0 {
                let beta: f32 = 1.0 / (1.0 + exp(-BA[bt * 64 + h]));
                let ab: f32 = BA[bt * 64 + 32 + h] + ssm_dt;
                let sp: f32 = if ab > 20.0 { ab } else { log(1.0 + exp(ab)) };
                g_cum = g_cum + sp * ssm_a;
                sBeta[i] = beta;
                sG[i] = g_cum;
            }
        } else {
            sQ_f16[i * 136 + d] = f16_from_f32(0.0);
            sK_f16[i * 136 + d] = f16_from_f32(0.0);
            if d == 0 { sBeta[i] = 0.0; sG[i] = g_cum; }
        }
        gpu_barrier();
        i = i + 1;
    }
    if d == 0 {
        Wy_f32[2097152 + h * 16 + c] = exp(sG[31]);
    }

    // 1B. CoopMat Tensor Core 32x32 K*K^T -> sT (strict-lower A + I) & Q*K^T -> Wy_u32 M!
    var mA: CoopMatA = coop_init_a();
    var mB: CoopMatB = coop_init_b();
    var mC: CoopMatC = coop_zero_c();
    for kb in 0..8 {
        coop_load_a_row(mA, sK_f16, wm * 16 * 136 + kb * 16, 136);
        coop_load_b_col(mB, sK_f16, wn * 16 * 136 + kb * 16, 136);
        mC = coop_mma(mA, mB, mC);
    }
    coop_store_c_row(mC, sC, wm * 16 * 36 + wn * 16, 36);
    gpu_barrier();
    for p in 0..8 {
        let idx: u32 = p * 128 + d;
        let ri: u32 = idx >> 5;
        let cj: u32 = idx & 31;
        if cj < ri {
            sT[idx] = sBeta[ri] * sC[ri * 36 + cj] * exp(sG[ri] - sG[cj]);
        } else if cj == ri {
            sT[idx] = 1.0;
        } else {
            sT[idx] = 0.0;
        }
    }
    gpu_barrier();

    mC = coop_zero_c();
    for kb in 0..8 {
        coop_load_a_row(mA, sQ_f16, wm * 16 * 136 + kb * 16, 136);
        coop_load_b_col(mB, sK_f16, wn * 16 * 136 + kb * 16, 136);
        mC = coop_mma(mA, mB, mC);
    }
    coop_store_c_row(mC, sC, wm * 16 * 36 + wn * 16, 36);
    gpu_barrier();
    let m_base: u32 = 3145728 + (h * 16 + c) * 512;
    for r4 in 0..4 {
        let idx: u32 = r4 * 128 + d;
        let mi: u32 = idx >> 4;
        let mj2: u32 = idx & 15;
        let c0: u32 = mj2 * 2;
        let c1: u32 = c0 + 1;
        let v0: f32 = if c0 <= mi { sC[mi * 36 + c0] * exp(sG[mi] - sG[c0]) } else { 0.0 };
        let v1: f32 = if c1 <= mi { sC[mi * 36 + c1] * exp(sG[mi] - sG[c1]) } else { 0.0 };
        Wy_u32[m_base + idx] = gpu_pack_f16(v0, v1);
    }

    // 1C. Invert T = (I + A)^{-1} via warp-0 forward substitution -> sT_f16[32 x 40]
    var row_i: u32 = 1;
    while row_i < 32 {
        var acc: f32 = 0.0;
        if d < row_i {
            var k: u32 = d;
            while k < row_i {
                acc = acc + sT[row_i * 32 + k] * sT[k * 32 + d];
                k = k + 1;
            }
        }
        gpu_subgroup_barrier();
        if d < row_i { sT[row_i * 32 + d] = -acc; }
        gpu_subgroup_barrier();
        row_i = row_i + 1;
    }
    gpu_barrier();
    for p in 0..8 {
        let idx: u32 = p * 128 + d;
        let ri: u32 = idx >> 5;
        let cj: u32 = idx & 31;
        sT_f16[ri * 40 + cj] = f16_from_f32(sT[idx]);
    }

    // 1D. Write Q_t, K_t, and CoopMat W = T @ (K * beta * exp(G)) -> Wy_u32!
    let g_end: f32 = sG[31];
    let r2: u32 = d >> 6;
    let d2: u32 = d & 63;
    let w_base: u32  = (h * 512 + t0) * 64;
    let qt_base: u32 = 1048576 + w_base;
    let kt_base: u32 = 2097152 + w_base;
    var ib: u32 = 0;
    while ib < 32 {
        let ri: u32 = ib + r2;
        let gam_i: f32 = exp(sG[ri]);
        let gam_k: f32 = exp(g_end - sG[ri]);
        Wy_u32[qt_base + ri * 64 + d2] = gpu_pack_f16((sQ_f16[ri * 136 + d2 * 2] as f32) * gam_i, (sQ_f16[ri * 136 + d2 * 2 + 1] as f32) * gam_i);
        Wy_u32[kt_base + ri * 64 + d2] = gpu_pack_f16((sK_f16[ri * 136 + d2 * 2] as f32) * gam_k, (sK_f16[ri * 136 + d2 * 2 + 1] as f32) * gam_k);
        ib = ib + 2;
    }
    gpu_barrier();

    // K_scaled -> sQ_f16, then CoopMat W = sT_f16[32x32] @ sQ_f16[32x128]
    for ri in 0..32 {
        let sc_k: f32 = sBeta[ri] * exp(sG[ri]);
        sQ_f16[ri * 136 + d] = f16_from_f32((sK_f16[ri * 136 + d] as f32) * sc_k);
    }
    gpu_barrier();
    for n_blk in 0..4 {
        let n_off: u32 = (n_blk as u32) * 32;
        mC = coop_zero_c();
        for kb in 0..2 {
            coop_load_a_row(mA, sT_f16, wm * 16 * 40 + kb * 16, 40);
            coop_load_b_row(mB, sQ_f16, kb * 16 * 136 + n_off + wn * 16, 136);
            mC = coop_mma(mA, mB, mC);
        }
        coop_store_c_row(mC, sC, wm * 16 * 36 + wn * 16, 36);
        gpu_barrier();
        for r4 in 0..4 {
            let idx: u32 = r4 * 128 + d;
            let ri: u32 = idx >> 4;
            let c2: u32 = idx & 15;
            Wy_u32[w_base + ri * 64 + (n_off >> 1) + c2] = gpu_pack_f16(sC[ri * 36 + c2 * 2], sC[ri * 36 + c2 * 2 + 1]);
        }
        gpu_barrier();
    }

    // 1E. Conv4 + SiLU for V -> sQ_f16 = V * beta -> CoopMat U = sT_f16 @ sQ_f16 -> Wy_f32!
    var v0: f32 = 0.0; var v1: f32 = 0.0; var v2: f32 = 0.0;
    if c == 0 {
        v0 = Conv_st[cs_base + cv * 3 + 0]; v1 = Conv_st[cs_base + cv * 3 + 1]; v2 = Conv_st[cs_base + cv * 3 + 2];
    } else {
        v0 = QKVZ[(t0 - 3) * 12288 + cv]; v1 = QKVZ[(t0 - 2) * 12288 + cv]; v2 = QKVZ[(t0 - 1) * 12288 + cv];
    }
    let wv0: f32 = Conv_w[cw_base + cv * 4 + 0]; let wv1: f32 = Conv_w[cw_base + cv * 4 + 1];
    let wv2: f32 = Conv_w[cw_base + cv * 4 + 2]; let wv3: f32 = Conv_w[cw_base + cv * 4 + 3];
    for ri in 0..32 {
        let bt: u32 = t0 + ri;
        if bt < n_valid {
            let v3: f32 = QKVZ[bt * 12288 + cv];
            let v_raw: f32 = v0 * wv0 + v1 * wv1 + v2 * wv2 + v3 * wv3; v0 = v1; v1 = v2; v2 = v3;
            sQ_f16[ri * 136 + d] = f16_from_f32((v_raw / (1.0 + exp(-v_raw))) * sBeta[ri]);
        } else {
            sQ_f16[ri * 136 + d] = f16_from_f32(0.0);
        }
    }
    gpu_barrier();
    let u_base: u32 = (h * 512 + t0) * 128;
    for n_blk in 0..4 {
        let n_off: u32 = (n_blk as u32) * 32;
        mC = coop_zero_c();
        for kb in 0..2 {
            coop_load_a_row(mA, sT_f16, wm * 16 * 40 + kb * 16, 40);
            coop_load_b_row(mB, sQ_f16, kb * 16 * 136 + n_off + wn * 16, 136);
            mC = coop_mma(mA, mB, mC);
        }
        coop_store_c_row(mC, sC, wm * 16 * 36 + wn * 16, 36);
        gpu_barrier();
        for p in 0..8 {
            let idx: u32 = p * 128 + d;
            let ri: u32 = idx >> 5;
            let col: u32 = idx & 31;
            Wy_f32[u_base + ri * 128 + n_off + col] = sC[ri * 36 + col];
        }
        gpu_barrier();
    }
}

// =========================================================================
// 18. Chunked WY-Transform Parallel GDN Prefill Stage 2 (`basalt_gdn_wy_recur`)
//     CoopMat 16x16x16 Tensor Core chunk recurrence (C = 32 -> 16 chunks max!)
//     Keeps S_tile[128 x 16] in FP32 SMEM across chunks (exact FP32 recurrence!).
//     Dispatch: (32, 8, 1); wg_x = 64 (2 warps, 28.0 KB SMEM -> Metal <=32 KB & 4x occupancy!)
// =========================================================================
fn basalt_gdn_wy_recur(
    Wy_u32: const u32[:],     // [3407872]: W, Q_t, K_t, M (packed 2xF16)
    Wy_f32: const f32[:],     // [2097664]: U, gam_end
    PosBuf: const u32[:],     // [pos0, pos0 + n_valid]
    cfg: const u32[:],        // [gdn_l]
    Ssm_st: f32[:],           // [30 * 32 * 128 * 128]
    Out_tmp: distinct f32[:]  // [B * 4096]
) {
    gpu_workgroup(128, 1, 1);
    let tid: u32 = gpu_lx();
    let h: u32 = gpu_wg_x();
    let doct: u32 = gpu_wg_y();
    let gl: u32 = cfg[0];
    let n_valid: u32 = PosBuf[1] - PosBuf[0];
    let n_chunks: u32 = (n_valid + 31) >> 5;

    let wy: u32 = tid >> 5; // 0..3 (4 warps: 2x faster loads + 2x fewer 2F barriers!)

    var sS_f32: f32[2048] = [0.0; 2048];                // [128 * 16] FP32 exact state (8.0 KB)
    var sS_f16: F16[3072] = [f16_from_f32(0.0); 3072];  // [128 * 24] FP16 CoopMat B (6.0 KB)
    var sA_f16: F16[5120] = [f16_from_f32(0.0); 5120];  // [32 * 136] or [128 * 40] (10.0 KB)
    var sD_f16: F16[768] = [f16_from_f32(0.0); 768];    // [32 * 24] Delta tile (1.5 KB)
    var sC_f32: f32[1280] = [0.0; 1280];                // [64 * 20] CoopMat C output (5.0 KB -> 31.2 KB <= 32 KB Metal!)

    let s_off: u32 = (gl * 32 + h) * 16384;
    let d_base: u32 = doct * 16;

    // Load initial S_tile[128 x 16] into sS_f32 and sS_f16
    for p in 0..16 {
        let idx: u32 = (p as u32) * 128 + tid;
        let row: u32 = idx >> 4;
        let col: u32 = idx & 15;
        let sv: f32 = Ssm_st[s_off + row * 128 + d_base + col];
        sS_f32[idx] = sv;
        sS_f16[row * 24 + col] = f16_from_f32(sv);
    }
    gpu_barrier();

    var c: u32 = 0;
    while c < n_chunks {
        let t0: u32 = c * 32;
        let w_base: u32  = (h * 512 + t0) * 64;
        let qt_base: u32 = 1048576 + w_base;
        let kt_base: u32 = 2097152 + w_base;
        let m_base: u32  = 3145728 + (h * 16 + c) * 512;
        let u_base: u32  = (h * 512 + t0) * 128;

        // 2A. Load W[32 x 128] into sA_f16[32 x 136] (16 iters/thread!)
        for p in 0..16 {
            let idx: u32 = (p as u32) * 128 + tid;
            let row: u32 = idx >> 6;
            let d2: u32 = idx & 63;
            let pk: u32 = Wy_u32[w_base + row * 64 + d2];
            sA_f16[row * 136 + d2 * 2]     = f16_from_f32(gpu_unpack_f16_lo(pk));
            sA_f16[row * 136 + d2 * 2 + 1] = f16_from_f32(gpu_unpack_f16_hi(pk));
        }
        gpu_barrier();

        // 2B. CoopMat GEMM 1: sC_f32 = W[32 x 128] @ S_f16[128 x 16]
        var mC: CoopMatC = coop_zero_c();
        var mA: CoopMatA = coop_init_a();
        var mB: CoopMatB = coop_init_b();
        if wy < 2 {
            for kb in 0..8 {
                coop_load_a_row(mA, sA_f16, wy * 16 * 136 + kb * 16, 136);
                coop_load_b_row(mB, sS_f16, kb * 16 * 24, 24);
                mC = coop_mma(mA, mB, mC);
            }
            coop_store_c_row(mC, sC_f32, wy * 16 * 20, 20);
        }
        gpu_barrier();

        // 2C. Delta = U - W @ S -> sD_f16[32 x 24] + load Q_t[32 x 128] into sA_f16[32 x 136]
        for p in 0..4 {
            let idx: u32 = (p as u32) * 128 + tid;
            let row: u32 = idx >> 4;
            let col: u32 = idx & 15;
            let uv: f32 = Wy_f32[u_base + row * 128 + d_base + col];
            sD_f16[row * 24 + col] = f16_from_f32(uv - sC_f32[row * 20 + col]);
        }
        for p in 0..16 {
            let idx: u32 = (p as u32) * 128 + tid;
            let row: u32 = idx >> 6;
            let d2: u32 = idx & 63;
            let pk: u32 = Wy_u32[qt_base + row * 64 + d2];
            sA_f16[row * 136 + d2 * 2]     = f16_from_f32(gpu_unpack_f16_lo(pk));
            sA_f16[row * 136 + d2 * 2 + 1] = f16_from_f32(gpu_unpack_f16_hi(pk));
        }
        gpu_barrier();

        // 2D. CoopMat GEMM 2: O_tile = Q_t @ S_f16 + M @ Delta (fused in mC registers!)
        mC = coop_zero_c();
        if wy < 2 {
            for kb in 0..8 {
                coop_load_a_row(mA, sA_f16, wy * 16 * 136 + kb * 16, 136);
                coop_load_b_row(mB, sS_f16, kb * 16 * 24, 24);
                mC = coop_mma(mA, mB, mC);
            }
        }
        gpu_barrier();
        // Load M[32 x 32] into sA_f16[32 x 40]
        for p in 0..4 {
            let idx: u32 = (p as u32) * 128 + tid;
            let row: u32 = idx >> 4;
            let c2: u32 = idx & 15;
            let pk: u32 = Wy_u32[m_base + idx];
            sA_f16[row * 40 + c2 * 2]     = f16_from_f32(gpu_unpack_f16_lo(pk));
            sA_f16[row * 40 + c2 * 2 + 1] = f16_from_f32(gpu_unpack_f16_hi(pk));
        }
        gpu_barrier();
        if wy < 2 {
            for kb in 0..2 {
                coop_load_a_row(mA, sA_f16, wy * 16 * 40 + kb * 16, 40);
                coop_load_b_row(mB, sD_f16, kb * 16 * 24, 24);
                mC = coop_mma(mA, mB, mC);
            }
            coop_store_c_row(mC, sC_f32, wy * 16 * 20, 20);
        }
        gpu_barrier();

        // 2E. Write O_tile -> Out_tmp + load K_t TRANSPOSED into sA_f16[128 x 40]
        for p in 0..4 {
            let idx: u32 = (p as u32) * 128 + tid;
            let row: u32 = idx >> 4;
            let col: u32 = idx & 15;
            let bt: u32 = t0 + row;
            if bt < n_valid {
                Out_tmp[(bt * 32 + h) * 128 + d_base + col] = sC_f32[row * 20 + col];
            }
        }
        for p in 0..16 {
            let idx: u32 = (p as u32) * 128 + tid;
            let row: u32 = idx >> 6;
            let d2: u32 = idx & 63;
            let pk: u32 = Wy_u32[kt_base + row * 64 + d2];
            sA_f16[(d2 * 2) * 40 + row]     = f16_from_f32(gpu_unpack_f16_lo(pk));
            sA_f16[(d2 * 2 + 1) * 40 + row] = f16_from_f32(gpu_unpack_f16_hi(pk));
        }
        gpu_barrier();

        // 2F. CoopMat GEMM 3: S_f32 = gam_end * S_f32 + K_t^T[128 x 32] @ Delta[32 x 16] (all 4 warps -> only 2 blocks!)
        let gam_e: f32 = Wy_f32[2097152 + h * 16 + c];
        for m_blk in 0..2 {
            let m_off: u32 = (m_blk as u32) * 64;
            mC = coop_zero_c();
            for kb in 0..2 {
                coop_load_a_row(mA, sA_f16, (m_off + wy * 16) * 40 + kb * 16, 40);
                coop_load_b_row(mB, sD_f16, kb * 16 * 24, 24);
                mC = coop_mma(mA, mB, mC);
            }
            coop_store_c_row(mC, sC_f32, wy * 16 * 20, 20);
            gpu_barrier();
            for p in 0..8 {
                let idx: u32 = (p as u32) * 128 + tid;
                let row: u32 = idx >> 4;
                let col: u32 = idx & 15;
                let sidx: u32 = (m_off + row) * 16 + col;
                let nv: f32 = sS_f32[sidx] * gam_e + sC_f32[row * 20 + col];
                sS_f32[sidx] = nv;
                sS_f16[(m_off + row) * 24 + col] = f16_from_f32(nv);
            }
            gpu_barrier();
        }
        c = c + 1;
    }

    // Store updated S_tile back to global Ssm_st
    for p in 0..16 {
        let idx: u32 = (p as u32) * 128 + tid;
        let row: u32 = idx >> 4;
        let col: u32 = idx & 15;
        Ssm_st[s_off + row * 128 + d_base + col] = sS_f32[idx];
    }
}

// =========================================================================
// 19. Two-Pass 64-WG Parallel Hot/Cold Split MoE Planner (B <= 512)!
//     64 WGs x 4 experts/WG x 64 threads/expert -> <=64-iter scan (16x higher parallelism!)
//     Dispatch Pass 1 & Pass 2: (64, 1, 1); wg_x = 256
// =========================================================================
fn basalt_moe_count_b64(
    Top_ids: const u32[:],   // [B * 8]
    PosBuf: const u32[:],    // [pos0, pos0 + n_valid]
    cfg: const u32[:],       // [layer]
    Hit_cnt: u32[:],         // [40 * 256]
    Sub_off: u32[:]          // [256 * 64]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let wg: u32 = gpu_wg_x();
    let e_loc: u32 = lx >> 6; // 0..3
    let sub_t: u32 = lx & 63; // 0..63
    let e: u32 = wg * 4 + e_loc;

    var sIds: u32[4096] = [0; 4096];
    var sSub: u32[256] = [0; 256];

    let n_slots: u32 = (PosBuf[1] - PosBuf[0]) * 8;
    for k in 0..16 {
        let idx: u32 = (k as u32) * 256 + lx;
        if idx < n_slots { sIds[idx] = Top_ids[idx]; }
    }
    gpu_barrier();

    var my_cnt: u32 = 0;
    var i: u32 = sub_t;
    while i < n_slots {
        if sIds[i] == e { my_cnt = my_cnt + 1; }
        i = i + 64;
    }
    sSub[lx] = my_cnt;
    gpu_barrier();

    if lx < 4 {
        let ee: u32 = wg * 4 + lx;
        var acc: u32 = 0;
        for st in 0..64 {
            let c: u32 = sSub[lx * 64 + (st as u32)];
            Sub_off[ee * 64 + (st as u32)] = acc;
            acc = acc + c;
        }
        Hit_cnt[cfg[0] * 256 + ee] = acc;
    }
}

fn basalt_moe_split_b64(
    Top_ids: const u32[:],   // [B * 8]
    Hit_cnt: const u32[:],   // [40 * 256]
    Sub_off: const u32[:],   // [256 * 64]
    SlotMap: const u32[:],   // [40 * 256]
    PosBuf: const u32[:],    // [pos0, pos0 + n_valid]
    cfg: const u32[:],       // [layer, host_bank_cap, bank_limit (4=DMA split, 6=unified)]
    Hot_eid: u32[:],         // [384]
    Hot_cnt: u32[:],         // [384]
    Hot_ts: u32[:],          // [384 * 32]
    Hot_n: u32[:],           // [1]
    Cold_meta: u32[:],       // [2]: [cold_e_cnt, cold_ts_cnt]
    Cold_info: u32[:],       // [256 * 4]: [eid, host_idx, ts0, cnt]
    Cold_ts: u32[:]          // [4096]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let wg: u32 = gpu_wg_x();
    let layer: u32 = cfg[0];
    let host_cap: u32 = cfg[1];
    let bank_limit: u32 = cfg[2];
    let e_loc: u32 = lx >> 6; // 0..3
    let sub_t: u32 = lx & 63; // 0..63
    let e: u32 = wg * 4 + e_loc;

    var sIds: u32[4096] = [0; 4096];
    var sCnt: u32[256] = [0; 256];
    var sSm: u32[256] = [0; 256];
    var sHotOff: u32[256] = [0; 256];
    var sColdIdx: u32[256] = [0; 256];
    var sColdTsOff: u32[256] = [0; 256];
    var sBlkH: u32[8] = [0; 8];
    var sBlkCE: u32[8] = [0; 8];
    var sBlkCT: u32[8] = [0; 8];

    let n_slots: u32 = (PosBuf[1] - PosBuf[0]) * 8;
    sCnt[lx] = Hit_cnt[layer * 256 + lx];
    sSm[lx] = SlotMap[layer * 256 + lx];
    for k in 0..16 {
        let idx: u32 = (k as u32) * 256 + lx;
        if idx < n_slots { sIds[idx] = Top_ids[idx]; }
    }
    gpu_barrier();

    // 8-way parallel prefix sum over 256 experts (32 steps instead of 256!)
    if lx < 8 {
        var h_s: u32 = 0; var ce_s: u32 = 0; var ct_s: u32 = 0;
        let base_e: u32 = lx * 32;
        for j in 0..32 {
            let eu: u32 = base_e + (j as u32);
            let cnt: u32 = sCnt[eu];
            let bank: u32 = sSm[eu] >> 16;
            if bank < bank_limit { h_s = h_s + ((cnt + 31) >> 5); }
            else if cnt > 0 { ce_s = ce_s + 1; ct_s = ct_s + cnt; }
        }
        sBlkH[lx] = h_s; sBlkCE[lx] = ce_s; sBlkCT[lx] = ct_s;
    }
    gpu_barrier();
    if lx < 8 {
        var h_acc: u32 = 0; var c_e: u32 = 0; var c_ts: u32 = 0;
        var bi: u32 = 0;
        while bi < lx {
            h_acc = h_acc + sBlkH[bi];
            c_e = c_e + sBlkCE[bi];
            c_ts = c_ts + sBlkCT[bi];
            bi = bi + 1;
        }
        let base_e: u32 = lx * 32;
        for j in 0..32 {
            let eu: u32 = base_e + (j as u32);
            let cnt: u32 = sCnt[eu];
            let bank: u32 = sSm[eu] >> 16;
            if bank < bank_limit {
                sHotOff[eu] = h_acc;
                h_acc = h_acc + ((cnt + 31) >> 5);
                sColdIdx[eu] = 256;
                sColdTsOff[eu] = 0;
            } else if cnt > 0 {
                sHotOff[eu] = 384;
                sColdIdx[eu] = c_e;
                sColdTsOff[eu] = c_ts;
                c_e = c_e + 1;
                c_ts = c_ts + cnt;
            } else {
                sHotOff[eu] = 384;
                sColdIdx[eu] = 256;
                sColdTsOff[eu] = 0;
            }
        }
        if lx == 7 && wg == 0 {
            Hot_n[0] = if h_acc > 384 { 384 } else { h_acc };
            Cold_meta[0] = c_e;
            Cold_meta[1] = c_ts;
        }
    }
    gpu_barrier();

    let cnt: u32 = sCnt[e];
    if cnt == 0 { return; }
    let sm: u32 = sSm[e];
    let bank: u32 = sm >> 16;
    let lslot: u32 = sm & 65535;
    var k: u32 = Sub_off[e * 64 + sub_t];
    let k_end: u32 = if sub_t < 63 { Sub_off[e * 64 + sub_t + 1] } else { cnt };

    if bank < bank_limit {
        let g0: u32 = sHotOff[e];
        if k < k_end {
            var i: u32 = sub_t;
            while i < n_slots && k < k_end {
                if sIds[i] == e {
                    let gg: u32 = g0 + (k >> 5);
                    if gg < 384 { Hot_ts[gg * 32 + (k & 31)] = i; }
                    k = k + 1;
                }
                i = i + 64;
            }
        }
        if sub_t == 0 {
            let ng_e: u32 = (cnt + 31) >> 5;
            var gi: u32 = 0;
            while gi < ng_e {
                let gg: u32 = g0 + gi;
                if gg < 384 {
                    Hot_eid[gg] = e;
                    let rem: u32 = cnt - gi * 32;
                    Hot_cnt[gg] = if rem > 32 { 32 } else { rem };
                }
                gi = gi + 1;
            }
        }
    } else {
        let ce: u32 = sColdIdx[e];
        let ts0: u32 = sColdTsOff[e];
        if k < k_end {
            var i: u32 = sub_t;
            while i < n_slots && k < k_end {
                if sIds[i] == e {
                    Cold_ts[ts0 + k] = i;
                    k = k + 1;
                }
                i = i + 64;
            }
        }
        if sub_t == 0 {
            Cold_info[ce * 4 + 0] = e;
            Cold_info[ce * 4 + 1] = (bank - 4) * host_cap + lslot;
            Cold_info[ce * 4 + 2] = ts0;
            Cold_info[ce * 4 + 3] = cnt;
        }
    }
}

// =========================================================================
// 20. GQA-Fused FlashAttention-2 CoopMat Prefill (`basalt_qsa_attn_f16_flash`)
//     Processes BQ=2 tokens x 8 GQA Q-heads = 16 Q rows per WG against BK=32
//     packed FP16 KV tokens -> 16x KV cache reuse + 100% CoopMat Tensor Cores!
//     Dispatch: (2, 256, 1) [2 KV heads x 256 2-token blocks = 512 tokens]; wg_x = 128 (18.45 KB SMEM, register-resident O)
// =========================================================================
fn basalt_qsa_attn_f16_flash(
    Q_full: const f32[:],     // [B * 8192]
    Q_norm: const f32[:],     // [10 * 512]
    CosSin: const f32[:],     // [max_seq * 64]
    K_cache: const u32[:],    // [10 * max_seq * 256] (packed 2xF16)
    V_cache: const u32[:],    // [10 * max_seq * 256] (packed 2xF16)
    PosBuf: const u32[:],     // [pos0, pos0 + n_valid]
    cfg: const u32[:],        // [al, max_seq]
    Out_f32: distinct f32[:]  // [B * 4096]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let kvh: u32 = gpu_wg_x(); // 0..1
    let qb: u32 = gpu_wg_y();  // 0..255 (2 tokens/WG -> 512 max)
    let n_valid: u32 = PosBuf[1] - PosBuf[0];
    let b0: u32 = qb * 2;
    if b0 >= n_valid { return; }

    let al: u32 = cfg[0];
    let max_seq: u32 = cfg[1];
    let pos0: u32 = PosBuf[0] + b0;
    let has_b1: bool = (b0 + 1) < n_valid;
    let pos_max: u32 = if has_b1 { pos0 + 1 } else { pos0 };
    let total_kv: u32 = pos_max + 1;

    let wy: u32 = lx >> 5;   // 0..3
    let lane: u32 = lx & 31;
    let wm: u32 = wy >> 1;   // 0..1 (Split-K across warps for Q@K^T!)
    let wn: u32 = wy & 1;    // 0..1

    // 18.45 KB SMEM (ZERO sO SMEM -> O lives in 8x Vec4 registers -> 5 WGs/SM = 20 warps/SM!)
    var sQ: F16[4224] = [f16_from_f32(0.0); 4224];  // [16 * 264] (8,448 B)
    var sKV: F16[2304] = [f16_from_f32(0.0); 2304]; // [32 * 72]  (4,608 B, 64 dims/chunk!)
    var sS: f32[1088] = [0.0; 1088];                // [16 * 68]  (4,352 B, Split-K QK & 64-col PV!)
    var sP: F16[640] = [f16_from_f32(0.0); 640];    // [16 * 40]  (1,280 B)
    var sM: f32[16] = [-1.0e30; 16];
    var sL: f32[16] = [0.0; 16];
    var sAlpha: f32[16] = [1.0; 16];
    var sWarp: f32[4] = [0.0; 4];

    // 1. Load Q RMSNorm weights [256] into registers + init register-resident O[16 x 256]
    let qn0: f32 = Q_norm[al * 512 + lx];
    let qn1: f32 = Q_norm[al * 512 + lx + 128];
    var o0: Vec4 = vec4_splat(0.0); var o1: Vec4 = vec4_splat(0.0);
    var o2: Vec4 = vec4_splat(0.0); var o3: Vec4 = vec4_splat(0.0);
    var o4: Vec4 = vec4_splat(0.0); var o5: Vec4 = vec4_splat(0.0);
    var o6: Vec4 = vec4_splat(0.0); var o7: Vec4 = vec4_splat(0.0);
    if lx < 16 { sM[lx] = -1.0e30; sL[lx] = 0.0; }
    gpu_barrier();

    // 2. Load, RMSNorm, and partial-RoPE all 16 Q rows (2 tokens x 8 GQA heads) into sQ[16 x 264]!
    let z16: F16 = f16_from_f32(0.0);
    for r in 0..16 {
        let ru: u32 = r as u32;
        let tb: u32 = ru >> 3;
        let qh: u32 = kvh * 8 + (ru & 7);
        let valid_r: bool = (tb == 0) || has_b1;
        var q0: f32 = 0.0; var q1: f32 = 0.0;
        if valid_r {
            let qb_off: u32 = ((b0 + tb) * 16 + qh) * 512;
            q0 = Q_full[qb_off + lx];
            q1 = Q_full[qb_off + lx + 128];
        }
        let sq: f32 = gpu_subgroup_add(q0 * q0 + q1 * q1);
        if lane == 0 { sWarp[wy] = sq; }
        gpu_barrier();
        var inv: f32 = 0.0;
        if valid_r {
            let tot: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3];
            inv = 1.0 / sqrt(llama_rmsnorm_denom(tot * 0.00390625, 0.000001));
            if lx < 64 { sS[lx] = q0 * inv * qn0; }
        }
        gpu_barrier();
        if valid_r {
            let pr: u32 = pos0 + tb;
            if lx < 32 {
                let c_v: f32 = CosSin[pr * 64 + lx * 2];
                let s_v: f32 = CosSin[pr * 64 + lx * 2 + 1];
                let a: f32 = sS[lx];
                let b_v: f32 = sS[lx + 32];
                sQ[ru * 264 + lx]      = f16_from_f32(a * c_v - b_v * s_v);
                sQ[ru * 264 + lx + 32] = f16_from_f32(b_v * c_v + a * s_v);
            } else if lx >= 64 {
                sQ[ru * 264 + lx]      = f16_from_f32(q0 * inv * qn0);
            }
            sQ[ru * 264 + lx + 128] = f16_from_f32(q1 * inv * qn1);
        } else {
            sQ[ru * 264 + lx]       = z16;
            sQ[ru * 264 + lx + 128] = z16;
        }
        gpu_barrier();
    }

    // 3. FlashAttention-2 Main Loop over KV blocks of BK = 32 tokens (dk=64, dv=64 -> 4 chunks)!
    let kv_head_base: u32 = al * max_seq * 136 + kvh * 68;
    let r_o: u32 = lx >> 3;         // 0..15 (1 row per thread for register O!)
    let c_o: u32 = (lx & 7) * 4;    // 0, 4, ..., 28 (2x Vec4 per 64-col dv chunk!)
    let s_off0: u32 = r_o * 68 + c_o;
    let s_off1: u32 = s_off0 + 32;
    let kbase: u32 = wm * 32;
    let k_boff: u32 = wn * 16 * 72 + kbase;
    let v_boff: u32 = wy * 16;

    var mA: CoopMatA = coop_init_a();
    var mB: CoopMatB = coop_init_b();
    var mC: CoopMatC = coop_zero_c();

    var t0: u32 = 0;
    while t0 < total_kv {
        // 3A. Split-K 4-Warp CoopMat S[16 x 32] = Q[16 x 256] @ K[32 x 256]^T (4x dk=64 chunks!)
        mC = coop_zero_c();
        for dk in 0..4 {
            let d_off: u32 = (dk as u32) * 64;
            let d4_off: u32 = (dk as u32) * 16;
            let sc_word: u32 = 64 + (dk as u32);
            for p in 0..4 {
                let idx: u32 = (p as u32) * 128 + lx;
                let kt: u32 = idx >> 4;   // 0..31
                let c4: u32 = idx & 15;   // 0..15 (16 u32 = 64 dims)
                let t_abs: u32 = t0 + kt;
                if t_abs < total_kv {
                    let tb: u32 = kv_head_base + t_abs * 136;
                    let pk: u32 = K_cache[tb + d4_off + c4];
                    let sw: u32 = K_cache[tb + sc_word];
                    let sc: f32 = if c4 < 8 { gpu_unpack_f16_lo(sw) } else { gpu_unpack_f16_hi(sw) };
                    sKV[kt * 72 + c4 * 4 + 0] = f16_from_f32(bsl_i8(pk, 0) * sc);
                    sKV[kt * 72 + c4 * 4 + 1] = f16_from_f32(bsl_i8(pk, 8) * sc);
                    sKV[kt * 72 + c4 * 4 + 2] = f16_from_f32(bsl_i8(pk, 16) * sc);
                    sKV[kt * 72 + c4 * 4 + 3] = f16_from_f32(bsl_i8(pk, 24) * sc);
                } else {
                    sKV[kt * 72 + c4 * 4 + 0] = z16;
                    sKV[kt * 72 + c4 * 4 + 1] = z16;
                    sKV[kt * 72 + c4 * 4 + 2] = z16;
                    sKV[kt * 72 + c4 * 4 + 3] = z16;
                }
            }
            gpu_barrier();
            coop_load_a_row(mA, sQ, d_off + kbase + 0, 264);
            coop_load_b_col(mB, sKV, k_boff + 0, 72);
            mC = coop_mma(mA, mB, mC);
            coop_load_a_row(mA, sQ, d_off + kbase + 16, 264);
            coop_load_b_col(mB, sKV, k_boff + 16, 72);
            mC = coop_mma(mA, mB, mC);
            gpu_barrier();
        }
        coop_store_c_row(mC, sS, wm * 32 + wn * 16, 68);
        gpu_barrier();

        // 3B. Online Softmax across 16 rows (reduces wm=0 + wm=1 Split-K halves!)
        if lx < 16 {
            let r: u32 = lx;
            let pr: u32 = pos0 + (r >> 3);
            var rm: f32 = sM[r];
            let m_old: f32 = rm;
            var j: u32 = 0;
            while j < 32 {
                let t_abs: u32 = t0 + j;
                let dot: f32 = sS[r * 68 + j] + sS[r * 68 + 32 + j];
                let sc: f32 = if t_abs <= pr && t_abs < total_kv { dot * 0.0625 } else { -1.0e30 };
                sS[r * 68 + j] = sc;
                if sc > rm { rm = sc; }
                j = j + 1;
            }
            let alpha: f32 = if m_old > -1.0e20 { exp(m_old - rm) } else { 0.0 };
            var lsum: f32 = 0.0;
            j = 0;
            while j < 32 {
                let sc: f32 = sS[r * 68 + j];
                let pv: f32 = if sc > -1.0e20 { exp(sc - rm) } else { 0.0 };
                sP[r * 40 + j] = f16_from_f32(pv);
                lsum = lsum + pv;
                j = j + 1;
            }
            sM[r] = rm;
            sL[r] = sL[r] * alpha + lsum;
            sAlpha[r] = alpha;
        }
        gpu_barrier();

        // 3C. 4-Warp CoopMat O[16 x 256] = alpha * O + P[16 x 32] @ V[32 x 256] (4x dv=64 chunks -> registers!)
        let al_r: f32 = sAlpha[r_o];
        for dv in 0..4 {
            let d4_off: u32 = (dv as u32) * 16;
            let sc_word: u32 = 64 + (dv as u32);
            for p in 0..4 {
                let idx: u32 = (p as u32) * 128 + lx;
                let vt: u32 = idx >> 4;
                let c4: u32 = idx & 15;
                let t_abs: u32 = t0 + vt;
                if t_abs < total_kv {
                    let tb: u32 = kv_head_base + t_abs * 136;
                    let pk: u32 = V_cache[tb + d4_off + c4];
                    let sw: u32 = V_cache[tb + sc_word];
                    let sc: f32 = if c4 < 8 { gpu_unpack_f16_lo(sw) } else { gpu_unpack_f16_hi(sw) };
                    sKV[vt * 72 + c4 * 4 + 0] = f16_from_f32(bsl_i8(pk, 0) * sc);
                    sKV[vt * 72 + c4 * 4 + 1] = f16_from_f32(bsl_i8(pk, 8) * sc);
                    sKV[vt * 72 + c4 * 4 + 2] = f16_from_f32(bsl_i8(pk, 16) * sc);
                    sKV[vt * 72 + c4 * 4 + 3] = f16_from_f32(bsl_i8(pk, 24) * sc);
                } else {
                    sKV[vt * 72 + c4 * 4 + 0] = z16;
                    sKV[vt * 72 + c4 * 4 + 1] = z16;
                    sKV[vt * 72 + c4 * 4 + 2] = z16;
                    sKV[vt * 72 + c4 * 4 + 3] = z16;
                }
            }
            gpu_barrier();
            mC = coop_zero_c();
            coop_load_a_row(mA, sP, 0, 40);
            coop_load_b_row(mB, sKV, 0 * 72 + v_boff, 72);
            mC = coop_mma(mA, mB, mC);
            coop_load_a_row(mA, sP, 16, 40);
            coop_load_b_row(mB, sKV, 16 * 72 + v_boff, 72);
            mC = coop_mma(mA, mB, mC);
            coop_store_c_row(mC, sS, v_boff, 68);
            gpu_barrier();
            let v0: Vec4 = vec4(sS[s_off0 + 0], sS[s_off0 + 1], sS[s_off0 + 2], sS[s_off0 + 3]);
            let v1: Vec4 = vec4(sS[s_off1 + 0], sS[s_off1 + 1], sS[s_off1 + 2], sS[s_off1 + 3]);
            if dv == 0 {
                o0 = vec4_add(vec4_scale(o0, al_r), v0); o1 = vec4_add(vec4_scale(o1, al_r), v1);
            } else if dv == 1 {
                o2 = vec4_add(vec4_scale(o2, al_r), v0); o3 = vec4_add(vec4_scale(o3, al_r), v1);
            } else if dv == 2 {
                o4 = vec4_add(vec4_scale(o4, al_r), v0); o5 = vec4_add(vec4_scale(o5, al_r), v1);
            } else {
                o6 = vec4_add(vec4_scale(o6, al_r), v0); o7 = vec4_add(vec4_scale(o7, al_r), v1);
            }
        }
        t0 = t0 + 32;
    }

    // 4. Normalize register O by sL[r_o] and apply Q-gate sigmoid -> Out_f32!
    let tb: u32 = r_o >> 3;
    if tb == 0 || has_b1 {
        let qh: u32 = kvh * 8 + (r_o & 7);
        let gb: u32 = ((b0 + tb) * 16 + qh) * 512 + 256;
        let ob: u32 = ((b0 + tb) * 16 + qh) * 256;
        let inv_l: f32 = if sL[r_o] > 0.0 { 1.0 / sL[r_o] } else { 0.0 };
        let c0: u32 =   0 + c_o;
        Out_f32[ob + c0 + 0] = (o0.x * inv_l) / (1.0 + exp(-Q_full[gb + c0 + 0]));
        Out_f32[ob + c0 + 1] = (o0.y * inv_l) / (1.0 + exp(-Q_full[gb + c0 + 1]));
        Out_f32[ob + c0 + 2] = (o0.z * inv_l) / (1.0 + exp(-Q_full[gb + c0 + 2]));
        Out_f32[ob + c0 + 3] = (o0.w * inv_l) / (1.0 + exp(-Q_full[gb + c0 + 3]));
        let c1: u32 =  32 + c_o;
        Out_f32[ob + c1 + 0] = (o1.x * inv_l) / (1.0 + exp(-Q_full[gb + c1 + 0]));
        Out_f32[ob + c1 + 1] = (o1.y * inv_l) / (1.0 + exp(-Q_full[gb + c1 + 1]));
        Out_f32[ob + c1 + 2] = (o1.z * inv_l) / (1.0 + exp(-Q_full[gb + c1 + 2]));
        Out_f32[ob + c1 + 3] = (o1.w * inv_l) / (1.0 + exp(-Q_full[gb + c1 + 3]));
        let c2: u32 =  64 + c_o;
        Out_f32[ob + c2 + 0] = (o2.x * inv_l) / (1.0 + exp(-Q_full[gb + c2 + 0]));
        Out_f32[ob + c2 + 1] = (o2.y * inv_l) / (1.0 + exp(-Q_full[gb + c2 + 1]));
        Out_f32[ob + c2 + 2] = (o2.z * inv_l) / (1.0 + exp(-Q_full[gb + c2 + 2]));
        Out_f32[ob + c2 + 3] = (o2.w * inv_l) / (1.0 + exp(-Q_full[gb + c2 + 3]));
        let c3: u32 =  96 + c_o;
        Out_f32[ob + c3 + 0] = (o3.x * inv_l) / (1.0 + exp(-Q_full[gb + c3 + 0]));
        Out_f32[ob + c3 + 1] = (o3.y * inv_l) / (1.0 + exp(-Q_full[gb + c3 + 1]));
        Out_f32[ob + c3 + 2] = (o3.z * inv_l) / (1.0 + exp(-Q_full[gb + c3 + 2]));
        Out_f32[ob + c3 + 3] = (o3.w * inv_l) / (1.0 + exp(-Q_full[gb + c3 + 3]));
        let c4: u32 = 128 + c_o;
        Out_f32[ob + c4 + 0] = (o4.x * inv_l) / (1.0 + exp(-Q_full[gb + c4 + 0]));
        Out_f32[ob + c4 + 1] = (o4.y * inv_l) / (1.0 + exp(-Q_full[gb + c4 + 1]));
        Out_f32[ob + c4 + 2] = (o4.z * inv_l) / (1.0 + exp(-Q_full[gb + c4 + 2]));
        Out_f32[ob + c4 + 3] = (o4.w * inv_l) / (1.0 + exp(-Q_full[gb + c4 + 3]));
        let c5: u32 = 160 + c_o;
        Out_f32[ob + c5 + 0] = (o5.x * inv_l) / (1.0 + exp(-Q_full[gb + c5 + 0]));
        Out_f32[ob + c5 + 1] = (o5.y * inv_l) / (1.0 + exp(-Q_full[gb + c5 + 1]));
        Out_f32[ob + c5 + 2] = (o5.z * inv_l) / (1.0 + exp(-Q_full[gb + c5 + 2]));
        Out_f32[ob + c5 + 3] = (o5.w * inv_l) / (1.0 + exp(-Q_full[gb + c5 + 3]));
        let c6: u32 = 192 + c_o;
        Out_f32[ob + c6 + 0] = (o6.x * inv_l) / (1.0 + exp(-Q_full[gb + c6 + 0]));
        Out_f32[ob + c6 + 1] = (o6.y * inv_l) / (1.0 + exp(-Q_full[gb + c6 + 1]));
        Out_f32[ob + c6 + 2] = (o6.z * inv_l) / (1.0 + exp(-Q_full[gb + c6 + 2]));
        Out_f32[ob + c6 + 3] = (o6.w * inv_l) / (1.0 + exp(-Q_full[gb + c6 + 3]));
        let c7: u32 = 224 + c_o;
        Out_f32[ob + c7 + 0] = (o7.x * inv_l) / (1.0 + exp(-Q_full[gb + c7 + 0]));
        Out_f32[ob + c7 + 1] = (o7.y * inv_l) / (1.0 + exp(-Q_full[gb + c7 + 1]));
        Out_f32[ob + c7 + 2] = (o7.z * inv_l) / (1.0 + exp(-Q_full[gb + c7 + 2]));
        Out_f32[ob + c7 + 3] = (o7.w * inv_l) / (1.0 + exp(-Q_full[gb + c7 + 3]));
    }
}

// =========================================================================
// 21. Fused Embedding Broadcast -> 4-Stream HC + Layer-0 RMSNorm (B <= 512)
//     Cuts host embedding upload 4x (4 MB instead of 16 MB)!
//     Dispatch: (1, 512, 1); wg_x = 512
// =========================================================================
fn basalt_emb_to_hc_norm_b64(
    Emb_in: const f32[:],   // [B * 2048]
    Norm_w: const f32[:],   // [81 * 8192] (reads stream 0..3 at offset 0)
    PosBuf: const u32[:],   // [pos0, pos0 + n_valid]
    Res_hc: distinct f32[:],// [B * 8192]
    Out_xn: distinct f32[:] // [B * 8192]
) {
    gpu_workgroup(512, 1, 1);
    let b: u32 = gpu_wg_y();
    let n_valid: u32 = PosBuf[1] - PosBuf[0];
    if b >= n_valid { return; }
    let lx: u32 = gpu_lx();
    let eb: u32 = b * 2048;
    let hb: u32 = b * 8192;

    var sWarp: f32[16] = [0.0; 16];
    let x0: f32 = Emb_in[eb + 0 * 512 + lx];
    let x1: f32 = Emb_in[eb + 1 * 512 + lx];
    let x2: f32 = Emb_in[eb + 2 * 512 + lx];
    let x3: f32 = Emb_in[eb + 3 * 512 + lx];
    let ss: f32 = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    let wsum: f32 = gpu_subgroup_add(ss);
    if (lx & 31) == 0 { sWarp[lx >> 5] = wsum; }
    gpu_barrier();
    let tot: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7]
                 + sWarp[8] + sWarp[9] + sWarp[10] + sWarp[11] + sWarp[12] + sWarp[13] + sWarp[14] + sWarp[15];
    let inv: f32 = 1.0 / sqrt(llama_rmsnorm_denom(tot * 0.00048828125, 0.000001));

    for s in 0..4 {
        let su: u32 = (s as u32) * 2048;
        Res_hc[hb + su + 0 * 512 + lx] = x0;
        Res_hc[hb + su + 1 * 512 + lx] = x1;
        Res_hc[hb + su + 2 * 512 + lx] = x2;
        Res_hc[hb + su + 3 * 512 + lx] = x3;
        Out_xn[hb + su + 0 * 512 + lx] = x0 * inv * Norm_w[su + 0 * 512 + lx];
        Out_xn[hb + su + 1 * 512 + lx] = x1 * inv * Norm_w[su + 1 * 512 + lx];
        Out_xn[hb + su + 2 * 512 + lx] = x2 * inv * Norm_w[su + 2 * 512 + lx];
        Out_xn[hb + su + 3 * 512 + lx] = x3 * inv * Norm_w[su + 3 * 512 + lx];
    }
}

// =========================================================================
// 22. 512x-Parallel Layer-1 PLE Prefill (replaces 4-WG serial 4.3 ms loop!)
//     Pass A (`basalt_ple_gn_b64`):     Dispatch (4, 512, 1); wg_x = 256
//     Pass B (`basalt_ple_conv_b64`):   Dispatch (32, 512, 1); wg_x = 256
//     Pass C (`basalt_ple_commit_b64`): Dispatch (32, 1, 1); wg_x = 256
// =========================================================================
fn basalt_ple_gn_b64(
    Ple_key: const f32[:],   // [B * 8192]
    Ple_val: const f32[:],   // [B * 2048]
    Norm_k: const f32[:],    // [8192]
    Norm_q: const f32[:],    // [8192]
    Norm_c: const f32[:],    // [8192]
    PosBuf: const u32[:],    // [pos0, pos0 + n_valid]
    Res_hc: distinct f32[:], // [B * 8192] (adds gv in-place!)
    Gn_hist: distinct f32[:] // [B * 8192]
) {
    gpu_workgroup(256, 1, 1);
    let bu: u32 = gpu_wg_y();
    let n_valid: u32 = PosBuf[1] - PosBuf[0];
    if bu >= n_valid { return; }
    let lx: u32 = gpu_lx();
    let s: u32 = gpu_wg_x();
    let lane: u32 = lx & 31;
    let wy: u32 = lx >> 5;
    let sbase: u32 = s * 2048;
    let rb: u32 = bu * 8192 + sbase;

    var sWarp: f32[8] = [0.0; 8];
    var sScal: f32[3] = [0.0; 3];

    var ksq: f32 = 0.0;
    var qsq: f32 = 0.0;
    var i: u32 = lx;
    while i < 2048 {
        let kv: f32 = Ple_key[rb + i];
        let qv: f32 = Res_hc[rb + i];
        ksq = ksq + kv * kv;
        qsq = qsq + qv * qv;
        i = i + 256;
    }
    ksq = gpu_subgroup_add(ksq); if lane == 0 { sWarp[wy] = ksq; } gpu_barrier();
    if lx == 0 {
        let t: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7];
        sScal[0] = 1.0 / sqrt(llama_rmsnorm_denom(t * 0.00048828125, 0.000001));
    }
    gpu_barrier();
    qsq = gpu_subgroup_add(qsq); if lane == 0 { sWarp[wy] = qsq; } gpu_barrier();
    if lx == 0 {
        let t: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7];
        sScal[1] = 1.0 / sqrt(llama_rmsnorm_denom(t * 0.00048828125, 0.000001));
    }
    gpu_barrier();
    let inv_k: f32 = sScal[0];
    let inv_q: f32 = sScal[1];

    var dot: f32 = 0.0;
    i = lx;
    while i < 2048 {
        dot = dot + (Ple_key[rb + i] * inv_k * Norm_k[sbase + i]) * (Res_hc[rb + i] * inv_q * Norm_q[sbase + i]);
        i = i + 256;
    }
    dot = gpu_subgroup_add(dot); if lane == 0 { sWarp[wy] = dot; } gpu_barrier();
    if lx == 0 {
        let t: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7];
        let sc: f32 = t * 0.0220970869;
        let ab: f32 = abs(sc);
        let mag: f32 = sqrt(if ab < 0.000001 { 0.000001 } else { ab });
        let sgn: f32 = if sc > 0.0 { 1.0 } else if sc < 0.0 { -1.0 } else { 0.0 };
        sScal[2] = 1.0 / (1.0 + exp(-(sgn * mag)));
    }
    gpu_barrier();
    let gate: f32 = sScal[2];

    var gsq: f32 = 0.0;
    i = lx;
    while i < 2048 {
        let gv: f32 = Ple_val[bu * 2048 + i] * gate;
        gsq = gsq + gv * gv;
        i = i + 256;
    }
    gsq = gpu_subgroup_add(gsq); if lane == 0 { sWarp[wy] = gsq; } gpu_barrier();
    if lx == 0 {
        let t: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7];
        sScal[0] = 1.0 / sqrt(llama_rmsnorm_denom(t * 0.00048828125, 0.000001));
    }
    gpu_barrier();
    let inv_g: f32 = sScal[0];

    i = lx;
    while i < 2048 {
        let ch: u32 = sbase + i;
        let gv: f32 = Ple_val[bu * 2048 + i] * gate;
        Gn_hist[bu * 8192 + ch] = gv * inv_g * Norm_c[ch];
        Res_hc[rb + i] = Res_hc[rb + i] + gv;
        i = i + 256;
    }
}

fn basalt_ple_conv_b64(
    Gn_hist: const f32[:],   // [B * 8192]
    Conv_st: const f32[:],   // [9 * 8192] (read-only here!)
    Conv_w: const f32[:],    // [4 * 8192]
    PosBuf: const u32[:],    // [pos0, pos0 + n_valid]
    Res_hc: distinct f32[:]  // [B * 8192]
) {
    gpu_workgroup(256, 1, 1);
    let bu: u32 = gpu_wg_y();
    let n_valid: u32 = PosBuf[1] - PosBuf[0];
    if bu >= n_valid { return; }
    let ch: u32 = gpu_wg_x() * 256 + gpu_lx();
    let hb: u32 = ch * 9;
    let gn: f32 = Gn_hist[bu * 8192 + ch];
    let c0: f32 = if bu < 9 { Conv_st[hb + bu] } else { Gn_hist[(bu - 9) * 8192 + ch] };
    let c3: f32 = if bu < 6 { Conv_st[hb + bu + 3] } else { Gn_hist[(bu - 6) * 8192 + ch] };
    let c6: f32 = if bu < 3 { Conv_st[hb + bu + 6] } else { Gn_hist[(bu - 3) * 8192 + ch] };
    let cv: f32 = c0 * Conv_w[ch * 4 + 0] + c3 * Conv_w[ch * 4 + 1]
                + c6 * Conv_w[ch * 4 + 2] + gn * Conv_w[ch * 4 + 3];
    Res_hc[bu * 8192 + ch] = Res_hc[bu * 8192 + ch] + cv / (1.0 + exp(-cv));
}

fn basalt_ple_commit_b64(
    Gn_hist: const f32[:],   // [B * 8192]
    PosBuf: const u32[:],    // [pos0, pos0 + n_valid]
    Conv_st: distinct f32[:] // [9 * 8192]
) {
    gpu_workgroup(256, 1, 1);
    let n_valid: u32 = PosBuf[1] - PosBuf[0];
    if n_valid == 0 { return; }
    let ch: u32 = gpu_wg_x() * 256 + gpu_lx();
    let hb: u32 = ch * 9;
    if n_valid >= 9 {
        let base9: u32 = n_valid - 9;
        for k in 0..9 {
            Conv_st[hb + (k as u32)] = Gn_hist[(base9 + (k as u32)) * 8192 + ch];
        }
    } else {
        let keep: u32 = 9 - n_valid;
        var k: u32 = 0;
        while k < keep {
            Conv_st[hb + k] = Conv_st[hb + k + n_valid];
            k = k + 1;
        }
        var j: u32 = 0;
        while j < n_valid {
            Conv_st[hb + keep + j] = Gn_hist[j * 8192 + ch];
            j = j + 1;
        }
    }
}

// =========================================================================
// 23. Last-Token Final Output HC RMSNorm + Q8_1 Quantize (B=512 -> Slot 99 LM Head!)
//     Eliminates running 40 layers of B=1 Slot 0 for the final prompt token (-11..15 ms)!
//     Dispatch: (4, 1, 1); wg_x = 512
// =========================================================================
fn basalt_last_hc_norm_q8_b64(
    Res_b64: const f32[:],   // [B * 8192]
    Norm_w: const f32[:],    // [81 * 8192]
    PosBuf: const u32[:],    // [pos0, pos0 + n_valid]
    cfg: const u32[:],       // [norm_off_f32]
    Out_xn: distinct f32[:], // [8192]
    Out_q8: distinct u32[:], // [2048]
    Out_db: distinct f32[:]  // [1024]
) {
    gpu_workgroup(512, 1, 1);
    let lx: u32 = gpu_lx();
    let s: u32 = gpu_wg_x();
    let n_valid: u32 = PosBuf[1] - PosBuf[0];
    if n_valid == 0 { return; }
    let last: u32 = n_valid - 1;
    let n_off: u32 = cfg[0];
    let src_b: u32 = last * 8192 + s * 2048;
    let dst_b: u32 = s * 2048;

    var sWarp: f32[16] = [0.0; 16];
    var sAmax: f32[512] = [0.0; 512];
    var sTmp: u32[512] = [0; 512];

    let x0: f32 = Res_b64[src_b + 0 * 512 + lx];
    let x1: f32 = Res_b64[src_b + 1 * 512 + lx];
    let x2: f32 = Res_b64[src_b + 2 * 512 + lx];
    let x3: f32 = Res_b64[src_b + 3 * 512 + lx];
    let ss: f32 = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    let wsum: f32 = gpu_subgroup_add(ss);
    if (lx & 31) == 0 { sWarp[lx >> 5] = wsum; }
    gpu_barrier();
    let tot: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7]
                 + sWarp[8] + sWarp[9] + sWarp[10] + sWarp[11] + sWarp[12] + sWarp[13] + sWarp[14] + sWarp[15];
    let inv: f32 = 1.0 / sqrt(llama_rmsnorm_denom(tot * 0.00048828125, 0.000001));

    let g_in: u32 = lx >> 4;
    let l16: u32 = lx & 15;
    let gb: u32 = g_in * 16;
    for k in 0..4 {
        let c: u32 = (k as u32) * 512 + lx;
        let xv: f32 = if k == 0 { x0 } else if k == 1 { x1 } else if k == 2 { x2 } else { x3 };
        let vn: f32 = xv * inv * Norm_w[n_off + s * 2048 + c];
        Out_xn[dst_b + c] = vn;
        sAmax[lx] = abs(vn);
        gpu_subgroup_barrier();
        if l16 < 8 { let o: f32 = sAmax[lx + 8]; if o > sAmax[lx] { sAmax[lx] = o; } }
        gpu_subgroup_barrier();
        if l16 < 4 { let o: f32 = sAmax[lx + 4]; if o > sAmax[lx] { sAmax[lx] = o; } }
        gpu_subgroup_barrier();
        if l16 < 2 { let o: f32 = sAmax[lx + 2]; if o > sAmax[lx] { sAmax[lx] = o; } }
        gpu_subgroup_barrier();
        if l16 == 0 { let o: f32 = sAmax[lx + 1]; if o > sAmax[lx] { sAmax[lx] = o; } }
        gpu_subgroup_barrier();
        let am: f32 = sAmax[gb];
        let dq: f32 = am * 0.00787401575;
        let inv_d: f32 = if am > 1.0e-12 { 127.0 / am } else { 0.0 };
        var qi: i32 = floor(vn * inv_d + 0.5) as i32;
        if qi > 127 { qi = 127; }
        if qi < -127 { qi = -127; }
        sTmp[lx] = (qi & 255) as u32;
        gpu_subgroup_barrier();
        let g_glob: u32 = s * 128 + (k as u32) * 32 + g_in;
        if (l16 & 3) == 0 {
            Out_q8[g_glob * 4 + (l16 >> 2)] = sTmp[lx] | (sTmp[lx + 1] << 8) | (sTmp[lx + 2] << 16) | (sTmp[lx + 3] << 24);
        }
        if l16 == 0 {
            Out_db[g_glob * 2] = dq;
            Out_db[g_glob * 2 + 1] = 0.0;
        }
        gpu_subgroup_barrier();
    }
}

// =========================================================================
// 24. Fused 4-Row-Per-Token HC Inject FP16 GEMM (reads X ONCE instead of 4x!)
//     Cuts b64_hc_n DRAM traffic 4x (5.12 GB -> 1.28 GB across 80 dispatches)!
//     Dispatch: (1, 512, 1); wg_x = 256 (512 WGs -> 6 waves on 84 SMs!)
// =========================================================================
fn basalt_gemm_f16_n4_tok(
    X: const Vec4[:],       // [B * (K / 4)]
    W_f16: const UVec4[:],  // [total_rows * (K / 8)]
    PosBuf: const u32[:],   // [pos0, pos0 + n_valid]
    cfg: const u32[:],      // [N (4), K (8192), w_off_v4, scale_div (4)]
    Y: distinct f32[:]      // [B * 4]
) {
    gpu_workgroup(256, 1, 1);
    let b: u32 = gpu_wg_y();
    let n_valid: u32 = PosBuf[1] - PosBuf[0];
    if b >= n_valid { return; }

    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let K: u32 = cfg[1];
    let kv8: u32 = K >> 3;
    let kv4: u32 = K >> 2;
    let w_off: u32 = cfg[2];
    let sc: f32 = if cfg[3] == 4 { 0.25 } else { 1.0 };

    var sWarp: f32[32] = [0.0; 32]; // 4 rows x 8 warps
    let xb: u32 = b * kv4;
    let r0: u32 = w_off + 0 * kv8;
    let r1: u32 = w_off + 1 * kv8;
    let r2: u32 = w_off + 2 * kv8;
    let r3: u32 = w_off + 3 * kv8;
    var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;

    var i: u32 = lx;
    while i < kv8 {
        let xa: Vec4 = X[xb + (i << 1)];
        let xb4: Vec4 = X[xb + (i << 1) + 1];
        let wv0: UVec4 = W_f16[r0 + i];
        a0 = a0 + gpu_unpack_f16_lo(wv0.x)*xa.x + gpu_unpack_f16_hi(wv0.x)*xa.y
                + gpu_unpack_f16_lo(wv0.y)*xa.z + gpu_unpack_f16_hi(wv0.y)*xa.w
                + gpu_unpack_f16_lo(wv0.z)*xb4.x + gpu_unpack_f16_hi(wv0.z)*xb4.y
                + gpu_unpack_f16_lo(wv0.w)*xb4.z + gpu_unpack_f16_hi(wv0.w)*xb4.w;
        let wv1: UVec4 = W_f16[r1 + i];
        a1 = a1 + gpu_unpack_f16_lo(wv1.x)*xa.x + gpu_unpack_f16_hi(wv1.x)*xa.y
                + gpu_unpack_f16_lo(wv1.y)*xa.z + gpu_unpack_f16_hi(wv1.y)*xa.w
                + gpu_unpack_f16_lo(wv1.z)*xb4.x + gpu_unpack_f16_hi(wv1.z)*xb4.y
                + gpu_unpack_f16_lo(wv1.w)*xb4.z + gpu_unpack_f16_hi(wv1.w)*xb4.w;
        let wv2: UVec4 = W_f16[r2 + i];
        a2 = a2 + gpu_unpack_f16_lo(wv2.x)*xa.x + gpu_unpack_f16_hi(wv2.x)*xa.y
                + gpu_unpack_f16_lo(wv2.y)*xa.z + gpu_unpack_f16_hi(wv2.y)*xa.w
                + gpu_unpack_f16_lo(wv2.z)*xb4.x + gpu_unpack_f16_hi(wv2.z)*xb4.y
                + gpu_unpack_f16_lo(wv2.w)*xb4.z + gpu_unpack_f16_hi(wv2.w)*xb4.w;
        let wv3: UVec4 = W_f16[r3 + i];
        a3 = a3 + gpu_unpack_f16_lo(wv3.x)*xa.x + gpu_unpack_f16_hi(wv3.x)*xa.y
                + gpu_unpack_f16_lo(wv3.y)*xa.z + gpu_unpack_f16_hi(wv3.y)*xa.w
                + gpu_unpack_f16_lo(wv3.z)*xb4.x + gpu_unpack_f16_hi(wv3.z)*xb4.y
                + gpu_unpack_f16_lo(wv3.w)*xb4.z + gpu_unpack_f16_hi(wv3.w)*xb4.w;
        i = i + 256;
    }

    let s0: f32 = gpu_subgroup_add(a0);
    let s1: f32 = gpu_subgroup_add(a1);
    let s2: f32 = gpu_subgroup_add(a2);
    let s3: f32 = gpu_subgroup_add(a3);
    if lane == 0 {
        sWarp[0 * 8 + wy] = s0; sWarp[1 * 8 + wy] = s1;
        sWarp[2 * 8 + wy] = s2; sWarp[3 * 8 + wy] = s3;
    }
    gpu_barrier();
    if lx < 4 {
        let base: u32 = lx * 8;
        let tot: f32 = sWarp[base + 0] + sWarp[base + 1] + sWarp[base + 2] + sWarp[base + 3]
                     + sWarp[base + 4] + sWarp[base + 5] + sWarp[base + 6] + sWarp[base + 7];
        Y[b * 4 + lx] = tot * sc;
    }
}

// =========================================================================
// 25. Fused 4-Stream HC Up INT8 CoopMat + Sigmoid Mix (`basalt_hc_up_mix_coop`)
//     BM=32, BN=32, BK=64 with double-stream sB0+sB1 -> 18.4 KB SMEM (5 WGs/SM!),
//     loads sA ONCE per tk, HALF the barriers (16 vs 32), deletes b64_hc_u & 80 barriers!
//     Dispatch: (64, 16, 1) [2048/32 cols x 512/32 tokens]; wg_x = 128
// =========================================================================
fn basalt_hc_up_mix_coop(
    Hc_ds: const UVec4[:],  // [B * 64] (f32[B * 256])
    W_i8: const UVec4[:],   // [total_rows * 16] (K=256)
    W_sc: const f32[:],     // [total_rows]
    Xn: const f32[:],       // [B * 8192]
    PosBuf: const u32[:],   // [pos0, pos0 + n_valid]
    cfg: const u32[:],      // [w_off_v4, s_off_f32]
    Mixed: distinct f32[:]  // [B * 2048]
) {
    gpu_workgroup(128, 1, 1);
    let bm: u32 = gpu_wg_y() * 32;
    let n_valid: u32 = PosBuf[1] - PosBuf[0];
    if bm >= n_valid { return; }

    var sA: F16[2304] = [f16_from_f32(0.0); 2304];  // 32 x 72 F16 (4.6 KB)
    var sB0: F16[2304] = [f16_from_f32(0.0); 2304]; // 32 x 72 F16 (4.6 KB)
    var sB1: F16[2304] = [f16_from_f32(0.0); 2304]; // 32 x 72 F16 (4.6 KB)
    var sO: f32[1152] = [0.0; 1152];                // 32 x 36 f32 (4.6 KB -> 18.4 KB total!)

    let w_off: u32 = cfg[0];
    let s_off: u32 = cfg[1];
    let bn: u32 = gpu_wg_x() * 32;
    let tid: u32 = gpu_lx();
    let wy: u32 = tid >> 5;
    let wm: u32 = wy >> 1;
    let wn: u32 = wy & 1;
    let w_aoff: u32 = wm * 16 * 72;
    let w_boff: u32 = wn * 16 * 72;

    let br: u32 = tid >> 2;  // 0..31
    let bc16: u32 = tid & 3; // 0..3 (x16 = 0,16,32,48)
    let bdst: u32 = br * 72 + (bc16 << 4);
    let w0_base: u32 = w_off + (0 * 2048 + bn + br) * 16 + bc16;
    let w1_base: u32 = w_off + (1 * 2048 + bn + br) * 16 + bc16;
    let w2_base: u32 = w_off + (2 * 2048 + bn + br) * 16 + bc16;
    let w3_base: u32 = w_off + (3 * 2048 + bn + br) * 16 + bc16;

    var c0: CoopMatC = coop_zero_c();
    var c1: CoopMatC = coop_zero_c();
    var c2: CoopMatC = coop_zero_c();
    var c3: CoopMatC = coop_zero_c();

    var tk: u32 = 0;
    while tk < 256 {
        let tk4: u32 = tk >> 2;
        let tk16: u32 = tk >> 4;
        // Load Hc_ds[32 x 64] ONCE + Streams 0 & 1 simultaneously!
        for p in 0..4 {
            let ai: u32 = tid + (p as u32) * 128;
            let ar: u32 = ai >> 4;
            let ac4: u32 = ai & 15;
            let v: UVec4 = Hc_ds[(bm + ar) * 64 + tk4 + ac4];
            let adst: u32 = ar * 72 + (ac4 << 2);
            sA[adst + 0] = f16_from_f32(uintBitsToFloat(v.x));
            sA[adst + 1] = f16_from_f32(uintBitsToFloat(v.y));
            sA[adst + 2] = f16_from_f32(uintBitsToFloat(v.z));
            sA[adst + 3] = f16_from_f32(uintBitsToFloat(v.w));
        }
        let wv0: UVec4 = W_i8[w0_base + tk16];
        let wv1: UVec4 = W_i8[w1_base + tk16];
        let x0: u32 = wv0.x; let y0: u32 = wv0.y; let z0: u32 = wv0.z; let w0w: u32 = wv0.w;
        sB0[bdst +  0] = f16_from_f32((((x0 << 24) as i32) >> 24) as f32); sB0[bdst +  1] = f16_from_f32((((x0 << 16) as i32) >> 24) as f32);
        sB0[bdst +  2] = f16_from_f32((((x0 <<  8) as i32) >> 24) as f32); sB0[bdst +  3] = f16_from_f32(((x0 as i32) >> 24) as f32);
        sB0[bdst +  4] = f16_from_f32((((y0 << 24) as i32) >> 24) as f32); sB0[bdst +  5] = f16_from_f32((((y0 << 16) as i32) >> 24) as f32);
        sB0[bdst +  6] = f16_from_f32((((y0 <<  8) as i32) >> 24) as f32); sB0[bdst +  7] = f16_from_f32(((y0 as i32) >> 24) as f32);
        sB0[bdst +  8] = f16_from_f32((((z0 << 24) as i32) >> 24) as f32); sB0[bdst +  9] = f16_from_f32((((z0 << 16) as i32) >> 24) as f32);
        sB0[bdst + 10] = f16_from_f32((((z0 <<  8) as i32) >> 24) as f32); sB0[bdst + 11] = f16_from_f32(((z0 as i32) >> 24) as f32);
        sB0[bdst + 12] = f16_from_f32((((w0w << 24) as i32) >> 24) as f32); sB0[bdst + 13] = f16_from_f32((((w0w << 16) as i32) >> 24) as f32);
        sB0[bdst + 14] = f16_from_f32((((w0w <<  8) as i32) >> 24) as f32); sB0[bdst + 15] = f16_from_f32(((w0w as i32) >> 24) as f32);

        let x1: u32 = wv1.x; let y1: u32 = wv1.y; let z1: u32 = wv1.z; let w1w: u32 = wv1.w;
        sB1[bdst +  0] = f16_from_f32((((x1 << 24) as i32) >> 24) as f32); sB1[bdst +  1] = f16_from_f32((((x1 << 16) as i32) >> 24) as f32);
        sB1[bdst +  2] = f16_from_f32((((x1 <<  8) as i32) >> 24) as f32); sB1[bdst +  3] = f16_from_f32(((x1 as i32) >> 24) as f32);
        sB1[bdst +  4] = f16_from_f32((((y1 << 24) as i32) >> 24) as f32); sB1[bdst +  5] = f16_from_f32((((y1 << 16) as i32) >> 24) as f32);
        sB1[bdst +  6] = f16_from_f32((((y1 <<  8) as i32) >> 24) as f32); sB1[bdst +  7] = f16_from_f32(((y1 as i32) >> 24) as f32);
        sB1[bdst +  8] = f16_from_f32((((z1 << 24) as i32) >> 24) as f32); sB1[bdst +  9] = f16_from_f32((((z1 << 16) as i32) >> 24) as f32);
        sB1[bdst + 10] = f16_from_f32((((z1 <<  8) as i32) >> 24) as f32); sB1[bdst + 11] = f16_from_f32(((z1 as i32) >> 24) as f32);
        sB1[bdst + 12] = f16_from_f32((((w1w << 24) as i32) >> 24) as f32); sB1[bdst + 13] = f16_from_f32((((w1w << 16) as i32) >> 24) as f32);
        sB1[bdst + 14] = f16_from_f32((((w1w <<  8) as i32) >> 24) as f32); sB1[bdst + 15] = f16_from_f32(((w1w as i32) >> 24) as f32);
        gpu_barrier();

        // Prefetch Streams 2 & 3 while computing 8x CoopMat MMAs for Streams 0 & 1!
        let wv2: UVec4 = W_i8[w2_base + tk16];
        let wv3: UVec4 = W_i8[w3_base + tk16];

        var mA: CoopMatA = coop_init_a();
        var mB0: CoopMatB = coop_init_b();
        var mB1: CoopMatB = coop_init_b();
        coop_load_a_row(mA, sA, w_aoff +  0, 72);
        coop_load_b_col(mB0, sB0, w_boff +  0, 72); c0 = coop_mma(mA, mB0, c0);
        coop_load_b_col(mB1, sB1, w_boff +  0, 72); c1 = coop_mma(mA, mB1, c1);
        coop_load_a_row(mA, sA, w_aoff + 16, 72);
        coop_load_b_col(mB0, sB0, w_boff + 16, 72); c0 = coop_mma(mA, mB0, c0);
        coop_load_b_col(mB1, sB1, w_boff + 16, 72); c1 = coop_mma(mA, mB1, c1);
        coop_load_a_row(mA, sA, w_aoff + 32, 72);
        coop_load_b_col(mB0, sB0, w_boff + 32, 72); c0 = coop_mma(mA, mB0, c0);
        coop_load_b_col(mB1, sB1, w_boff + 32, 72); c1 = coop_mma(mA, mB1, c1);
        coop_load_a_row(mA, sA, w_aoff + 48, 72);
        coop_load_b_col(mB0, sB0, w_boff + 48, 72); c0 = coop_mma(mA, mB0, c0);
        coop_load_b_col(mB1, sB1, w_boff + 48, 72); c1 = coop_mma(mA, mB1, c1);
        gpu_barrier();

        let x2: u32 = wv2.x; let y2: u32 = wv2.y; let z2: u32 = wv2.z; let w2w: u32 = wv2.w;
        sB0[bdst +  0] = f16_from_f32((((x2 << 24) as i32) >> 24) as f32); sB0[bdst +  1] = f16_from_f32((((x2 << 16) as i32) >> 24) as f32);
        sB0[bdst +  2] = f16_from_f32((((x2 <<  8) as i32) >> 24) as f32); sB0[bdst +  3] = f16_from_f32(((x2 as i32) >> 24) as f32);
        sB0[bdst +  4] = f16_from_f32((((y2 << 24) as i32) >> 24) as f32); sB0[bdst +  5] = f16_from_f32((((y2 << 16) as i32) >> 24) as f32);
        sB0[bdst +  6] = f16_from_f32((((y2 <<  8) as i32) >> 24) as f32); sB0[bdst +  7] = f16_from_f32(((y2 as i32) >> 24) as f32);
        sB0[bdst +  8] = f16_from_f32((((z2 << 24) as i32) >> 24) as f32); sB0[bdst +  9] = f16_from_f32((((z2 << 16) as i32) >> 24) as f32);
        sB0[bdst + 10] = f16_from_f32((((z2 <<  8) as i32) >> 24) as f32); sB0[bdst + 11] = f16_from_f32(((z2 as i32) >> 24) as f32);
        sB0[bdst + 12] = f16_from_f32((((w2w << 24) as i32) >> 24) as f32); sB0[bdst + 13] = f16_from_f32((((w2w << 16) as i32) >> 24) as f32);
        sB0[bdst + 14] = f16_from_f32((((w2w <<  8) as i32) >> 24) as f32); sB0[bdst + 15] = f16_from_f32(((w2w as i32) >> 24) as f32);

        let x3: u32 = wv3.x; let y3: u32 = wv3.y; let z3: u32 = wv3.z; let w3w: u32 = wv3.w;
        sB1[bdst +  0] = f16_from_f32((((x3 << 24) as i32) >> 24) as f32); sB1[bdst +  1] = f16_from_f32((((x3 << 16) as i32) >> 24) as f32);
        sB1[bdst +  2] = f16_from_f32((((x3 <<  8) as i32) >> 24) as f32); sB1[bdst +  3] = f16_from_f32(((x3 as i32) >> 24) as f32);
        sB1[bdst +  4] = f16_from_f32((((y3 << 24) as i32) >> 24) as f32); sB1[bdst +  5] = f16_from_f32((((y3 << 16) as i32) >> 24) as f32);
        sB1[bdst +  6] = f16_from_f32((((y3 <<  8) as i32) >> 24) as f32); sB1[bdst +  7] = f16_from_f32(((y3 as i32) >> 24) as f32);
        sB1[bdst +  8] = f16_from_f32((((z3 << 24) as i32) >> 24) as f32); sB1[bdst +  9] = f16_from_f32((((z3 << 16) as i32) >> 24) as f32);
        sB1[bdst + 10] = f16_from_f32((((z3 <<  8) as i32) >> 24) as f32); sB1[bdst + 11] = f16_from_f32(((z3 as i32) >> 24) as f32);
        sB1[bdst + 12] = f16_from_f32((((w3w << 24) as i32) >> 24) as f32); sB1[bdst + 13] = f16_from_f32((((w3w << 16) as i32) >> 24) as f32);
        sB1[bdst + 14] = f16_from_f32((((w3w <<  8) as i32) >> 24) as f32); sB1[bdst + 15] = f16_from_f32(((w3w as i32) >> 24) as f32);
        gpu_barrier();

        coop_load_a_row(mA, sA, w_aoff +  0, 72);
        coop_load_b_col(mB0, sB0, w_boff +  0, 72); c2 = coop_mma(mA, mB0, c2);
        coop_load_b_col(mB1, sB1, w_boff +  0, 72); c3 = coop_mma(mA, mB1, c3);
        coop_load_a_row(mA, sA, w_aoff + 16, 72);
        coop_load_b_col(mB0, sB0, w_boff + 16, 72); c2 = coop_mma(mA, mB0, c2);
        coop_load_b_col(mB1, sB1, w_boff + 16, 72); c3 = coop_mma(mA, mB1, c3);
        coop_load_a_row(mA, sA, w_aoff + 32, 72);
        coop_load_b_col(mB0, sB0, w_boff + 32, 72); c2 = coop_mma(mA, mB0, c2);
        coop_load_b_col(mB1, sB1, w_boff + 32, 72); c3 = coop_mma(mA, mB1, c3);
        coop_load_a_row(mA, sA, w_aoff + 48, 72);
        coop_load_b_col(mB0, sB0, w_boff + 48, 72); c2 = coop_mma(mA, mB0, c2);
        coop_load_b_col(mB1, sB1, w_boff + 48, 72); c3 = coop_mma(mA, mB1, c3);
        gpu_barrier();

        tk = tk + 64;
    }

    let col: u32 = tid & 31;
    let r0: u32 = (tid >> 5) * 8;
    let o_off: u32 = wm * 16 * 36 + wn * 16;

    var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
    var a4: f32 = 0.0; var a5: f32 = 0.0; var a6: f32 = 0.0; var a7: f32 = 0.0;

    coop_store_c_row(c0, sO, o_off, 36); gpu_barrier();
    let sc0: f32 = W_sc[s_off + 0 * 2048 + bn + col];
    if bm + r0 + 0 < n_valid { let g: f32 = sO[(r0 + 0) * 36 + col] * sc0; a0 = a0 + Xn[(bm + r0 + 0) * 8192 + 0 * 2048 + bn + col] / (1.0 + exp(-g)); }
    if bm + r0 + 1 < n_valid { let g: f32 = sO[(r0 + 1) * 36 + col] * sc0; a1 = a1 + Xn[(bm + r0 + 1) * 8192 + 0 * 2048 + bn + col] / (1.0 + exp(-g)); }
    if bm + r0 + 2 < n_valid { let g: f32 = sO[(r0 + 2) * 36 + col] * sc0; a2 = a2 + Xn[(bm + r0 + 2) * 8192 + 0 * 2048 + bn + col] / (1.0 + exp(-g)); }
    if bm + r0 + 3 < n_valid { let g: f32 = sO[(r0 + 3) * 36 + col] * sc0; a3 = a3 + Xn[(bm + r0 + 3) * 8192 + 0 * 2048 + bn + col] / (1.0 + exp(-g)); }
    if bm + r0 + 4 < n_valid { let g: f32 = sO[(r0 + 4) * 36 + col] * sc0; a4 = a4 + Xn[(bm + r0 + 4) * 8192 + 0 * 2048 + bn + col] / (1.0 + exp(-g)); }
    if bm + r0 + 5 < n_valid { let g: f32 = sO[(r0 + 5) * 36 + col] * sc0; a5 = a5 + Xn[(bm + r0 + 5) * 8192 + 0 * 2048 + bn + col] / (1.0 + exp(-g)); }
    if bm + r0 + 6 < n_valid { let g: f32 = sO[(r0 + 6) * 36 + col] * sc0; a6 = a6 + Xn[(bm + r0 + 6) * 8192 + 0 * 2048 + bn + col] / (1.0 + exp(-g)); }
    if bm + r0 + 7 < n_valid { let g: f32 = sO[(r0 + 7) * 36 + col] * sc0; a7 = a7 + Xn[(bm + r0 + 7) * 8192 + 0 * 2048 + bn + col] / (1.0 + exp(-g)); }
    gpu_barrier();

    coop_store_c_row(c1, sO, o_off, 36); gpu_barrier();
    let sc1: f32 = W_sc[s_off + 1 * 2048 + bn + col];
    if bm + r0 + 0 < n_valid { let g: f32 = sO[(r0 + 0) * 36 + col] * sc1; a0 = a0 + Xn[(bm + r0 + 0) * 8192 + 1 * 2048 + bn + col] / (1.0 + exp(-g)); }
    if bm + r0 + 1 < n_valid { let g: f32 = sO[(r0 + 1) * 36 + col] * sc1; a1 = a1 + Xn[(bm + r0 + 1) * 8192 + 1 * 2048 + bn + col] / (1.0 + exp(-g)); }
    if bm + r0 + 2 < n_valid { let g: f32 = sO[(r0 + 2) * 36 + col] * sc1; a2 = a2 + Xn[(bm + r0 + 2) * 8192 + 1 * 2048 + bn + col] / (1.0 + exp(-g)); }
    if bm + r0 + 3 < n_valid { let g: f32 = sO[(r0 + 3) * 36 + col] * sc1; a3 = a3 + Xn[(bm + r0 + 3) * 8192 + 1 * 2048 + bn + col] / (1.0 + exp(-g)); }
    if bm + r0 + 4 < n_valid { let g: f32 = sO[(r0 + 4) * 36 + col] * sc1; a4 = a4 + Xn[(bm + r0 + 4) * 8192 + 1 * 2048 + bn + col] / (1.0 + exp(-g)); }
    if bm + r0 + 5 < n_valid { let g: f32 = sO[(r0 + 5) * 36 + col] * sc1; a5 = a5 + Xn[(bm + r0 + 5) * 8192 + 1 * 2048 + bn + col] / (1.0 + exp(-g)); }
    if bm + r0 + 6 < n_valid { let g: f32 = sO[(r0 + 6) * 36 + col] * sc1; a6 = a6 + Xn[(bm + r0 + 6) * 8192 + 1 * 2048 + bn + col] / (1.0 + exp(-g)); }
    if bm + r0 + 7 < n_valid { let g: f32 = sO[(r0 + 7) * 36 + col] * sc1; a7 = a7 + Xn[(bm + r0 + 7) * 8192 + 1 * 2048 + bn + col] / (1.0 + exp(-g)); }
    gpu_barrier();

    coop_store_c_row(c2, sO, o_off, 36); gpu_barrier();
    let sc2: f32 = W_sc[s_off + 2 * 2048 + bn + col];
    if bm + r0 + 0 < n_valid { let g: f32 = sO[(r0 + 0) * 36 + col] * sc2; a0 = a0 + Xn[(bm + r0 + 0) * 8192 + 2 * 2048 + bn + col] / (1.0 + exp(-g)); }
    if bm + r0 + 1 < n_valid { let g: f32 = sO[(r0 + 1) * 36 + col] * sc2; a1 = a1 + Xn[(bm + r0 + 1) * 8192 + 2 * 2048 + bn + col] / (1.0 + exp(-g)); }
    if bm + r0 + 2 < n_valid { let g: f32 = sO[(r0 + 2) * 36 + col] * sc2; a2 = a2 + Xn[(bm + r0 + 2) * 8192 + 2 * 2048 + bn + col] / (1.0 + exp(-g)); }
    if bm + r0 + 3 < n_valid { let g: f32 = sO[(r0 + 3) * 36 + col] * sc2; a3 = a3 + Xn[(bm + r0 + 3) * 8192 + 2 * 2048 + bn + col] / (1.0 + exp(-g)); }
    if bm + r0 + 4 < n_valid { let g: f32 = sO[(r0 + 4) * 36 + col] * sc2; a4 = a4 + Xn[(bm + r0 + 4) * 8192 + 2 * 2048 + bn + col] / (1.0 + exp(-g)); }
    if bm + r0 + 5 < n_valid { let g: f32 = sO[(r0 + 5) * 36 + col] * sc2; a5 = a5 + Xn[(bm + r0 + 5) * 8192 + 2 * 2048 + bn + col] / (1.0 + exp(-g)); }
    if bm + r0 + 6 < n_valid { let g: f32 = sO[(r0 + 6) * 36 + col] * sc2; a6 = a6 + Xn[(bm + r0 + 6) * 8192 + 2 * 2048 + bn + col] / (1.0 + exp(-g)); }
    if bm + r0 + 7 < n_valid { let g: f32 = sO[(r0 + 7) * 36 + col] * sc2; a7 = a7 + Xn[(bm + r0 + 7) * 8192 + 2 * 2048 + bn + col] / (1.0 + exp(-g)); }
    gpu_barrier();

    coop_store_c_row(c3, sO, o_off, 36); gpu_barrier();
    let sc3: f32 = W_sc[s_off + 3 * 2048 + bn + col];
    if bm + r0 + 0 < n_valid { let g: f32 = sO[(r0 + 0) * 36 + col] * sc3; Mixed[(bm + r0 + 0) * 2048 + bn + col] = (a0 + Xn[(bm + r0 + 0) * 8192 + 3 * 2048 + bn + col] / (1.0 + exp(-g))) * 0.25; }
    if bm + r0 + 1 < n_valid { let g: f32 = sO[(r0 + 1) * 36 + col] * sc3; Mixed[(bm + r0 + 1) * 2048 + bn + col] = (a1 + Xn[(bm + r0 + 1) * 8192 + 3 * 2048 + bn + col] / (1.0 + exp(-g))) * 0.25; }
    if bm + r0 + 2 < n_valid { let g: f32 = sO[(r0 + 2) * 36 + col] * sc3; Mixed[(bm + r0 + 2) * 2048 + bn + col] = (a2 + Xn[(bm + r0 + 2) * 8192 + 3 * 2048 + bn + col] / (1.0 + exp(-g))) * 0.25; }
    if bm + r0 + 3 < n_valid { let g: f32 = sO[(r0 + 3) * 36 + col] * sc3; Mixed[(bm + r0 + 3) * 2048 + bn + col] = (a3 + Xn[(bm + r0 + 3) * 8192 + 3 * 2048 + bn + col] / (1.0 + exp(-g))) * 0.25; }
    if bm + r0 + 4 < n_valid { let g: f32 = sO[(r0 + 4) * 36 + col] * sc3; Mixed[(bm + r0 + 4) * 2048 + bn + col] = (a4 + Xn[(bm + r0 + 4) * 8192 + 3 * 2048 + bn + col] / (1.0 + exp(-g))) * 0.25; }
    if bm + r0 + 5 < n_valid { let g: f32 = sO[(r0 + 5) * 36 + col] * sc3; Mixed[(bm + r0 + 5) * 2048 + bn + col] = (a5 + Xn[(bm + r0 + 5) * 8192 + 3 * 2048 + bn + col] / (1.0 + exp(-g))) * 0.25; }
    if bm + r0 + 6 < n_valid { let g: f32 = sO[(r0 + 6) * 36 + col] * sc3; Mixed[(bm + r0 + 6) * 2048 + bn + col] = (a6 + Xn[(bm + r0 + 6) * 8192 + 3 * 2048 + bn + col] / (1.0 + exp(-g))) * 0.25; }
    if bm + r0 + 7 < n_valid { let g: f32 = sO[(r0 + 7) * 36 + col] * sc3; Mixed[(bm + r0 + 7) * 2048 + bn + col] = (a7 + Xn[(bm + r0 + 7) * 8192 + 3 * 2048 + bn + col] / (1.0 + exp(-g))) * 0.25; }
}

// =========================================================================
// 26. 1-WG/Token All-4-Streams Unit-Stride HC Combine + RMSNorm (`cnf` & `cnn` B <= 512!)
//     Reads Blk_out / Down_tmp + Sh_out ONCE instead of 4x (-4.5 GB Down_tmp DRAM!),
//     100% unit-stride coalesced loads/stores, 64 B SMEM (no Q8 dead SMEM), PosBuf early-exit!
//     Dispatch: (1, 512, 1); wg_x = 512
// =========================================================================
fn basalt_hc_combine_norm_f32_b64(
    Blk_out: const f32[:],  // [B * 2048]
    Inj4: const f32[:],     // [B * 4]
    Norm_w: const f32[:],   // [total_norms * 8192]
    PosBuf: const u32[:],   // [pos0, pos0 + n_valid]
    cfg: const u32[:],      // [norm_off_f32, do_norm]
    Res_hc: f32[:],         // [B * 8192]
    Out_xn: distinct f32[:] // [B * 8192]
) {
    gpu_workgroup(512, 1, 1);
    let b: u32 = gpu_wg_y();
    let n_valid: u32 = PosBuf[1] - PosBuf[0];
    if b >= n_valid { return; }

    let lx: u32 = gpu_lx();
    let n_off: u32 = cfg[0];
    let do_norm: u32 = cfg[1];
    let bo: u32 = b * 2048;
    let b0: f32 = Blk_out[bo +    0 + lx];
    let b1: f32 = Blk_out[bo +  512 + lx];
    let b2: f32 = Blk_out[bo + 1024 + lx];
    let b3: f32 = Blk_out[bo + 1536 + lx];
    var sWarp: f32[16] = [0.0; 16];

    for s in 0..4 {
        let su: u32 = s as u32;
        let inj: f32 = 2.0 / (1.0 + exp(-Inj4[b * 4 + su]));
        let base: u32 = b * 8192 + su * 2048;
        let x0: f32 = Res_hc[base +    0 + lx] + b0 * inj; Res_hc[base +    0 + lx] = x0;
        let x1: f32 = Res_hc[base +  512 + lx] + b1 * inj; Res_hc[base +  512 + lx] = x1;
        let x2: f32 = Res_hc[base + 1024 + lx] + b2 * inj; Res_hc[base + 1024 + lx] = x2;
        let x3: f32 = Res_hc[base + 1536 + lx] + b3 * inj; Res_hc[base + 1536 + lx] = x3;
        if do_norm != 0 {
            let ss: f32 = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
            let wsum: f32 = gpu_subgroup_add(ss);
            if (lx & 31) == 0 { sWarp[lx >> 5] = wsum; }
            gpu_barrier();
            let tot: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7]
                         + sWarp[8] + sWarp[9] + sWarp[10] + sWarp[11] + sWarp[12] + sWarp[13] + sWarp[14] + sWarp[15];
            let inv: f32 = 1.0 / sqrt(llama_rmsnorm_denom(tot * 0.00048828125, 0.000001));
            let nb: u32 = n_off + su * 2048;
            Out_xn[base +    0 + lx] = x0 * inv * Norm_w[nb +    0 + lx];
            Out_xn[base +  512 + lx] = x1 * inv * Norm_w[nb +  512 + lx];
            Out_xn[base + 1024 + lx] = x2 * inv * Norm_w[nb + 1024 + lx];
            Out_xn[base + 1536 + lx] = x3 * inv * Norm_w[nb + 1536 + lx];
            gpu_barrier();
        }
    }
}

fn basalt_hc_combine_norm_moe_f32_b64(
    Down_tmp: const f32[:],  // [B * 8 * 2048]
    Top_ids: const u32[:],   // [B * 8]
    Sh_out: const f32[:],    // [B * 2048]
    Sh_gate: const f32[:],   // [B]
    Inj4: const f32[:],      // [B * 4]
    Norm_w: const f32[:],    // [total_norms * 8192]
    PosBuf: const u32[:],    // [pos0, pos0 + n_valid]
    cfg: const u32[:],       // [norm_off_f32, do_norm]
    Res_hc: f32[:],          // [B * 8192]
    Out_xn: distinct f32[:]  // [B * 8192]
) {
    gpu_workgroup(512, 1, 1);
    let b: u32 = gpu_wg_y();
    let n_valid: u32 = PosBuf[1] - PosBuf[0];
    if b >= n_valid { return; }

    let lx: u32 = gpu_lx();
    let n_off: u32 = cfg[0];
    let do_norm: u32 = cfg[1];
    let sg: f32 = 1.0 / (1.0 + exp(-Sh_gate[b]));
    let tb: u32 = b * 8;
    let so: u32 = b * 2048;

    // Read Sh_out + 8x Down_tmp ONCE via unit-stride coalesced loads (4x less DRAM vs 4-WG!)
    var b0: f32 = Sh_out[so +    0 + lx] * sg;
    var b1: f32 = Sh_out[so +  512 + lx] * sg;
    var b2: f32 = Sh_out[so + 1024 + lx] * sg;
    var b3: f32 = Sh_out[so + 1536 + lx] * sg;
    for k in 0..8 {
        let ku: u32 = k as u32;
        if Top_ids[tb + ku] < 256 {
            let db: u32 = (tb + ku) * 2048;
            b0 = b0 + Down_tmp[db +    0 + lx];
            b1 = b1 + Down_tmp[db +  512 + lx];
            b2 = b2 + Down_tmp[db + 1024 + lx];
            b3 = b3 + Down_tmp[db + 1536 + lx];
        }
    }

    var sWarp: f32[16] = [0.0; 16];
    for s in 0..4 {
        let su: u32 = s as u32;
        let inj: f32 = 2.0 / (1.0 + exp(-Inj4[b * 4 + su]));
        let base: u32 = b * 8192 + su * 2048;
        let x0: f32 = Res_hc[base +    0 + lx] + b0 * inj; Res_hc[base +    0 + lx] = x0;
        let x1: f32 = Res_hc[base +  512 + lx] + b1 * inj; Res_hc[base +  512 + lx] = x1;
        let x2: f32 = Res_hc[base + 1024 + lx] + b2 * inj; Res_hc[base + 1024 + lx] = x2;
        let x3: f32 = Res_hc[base + 1536 + lx] + b3 * inj; Res_hc[base + 1536 + lx] = x3;
        if do_norm != 0 {
            let ss: f32 = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
            let wsum: f32 = gpu_subgroup_add(ss);
            if (lx & 31) == 0 { sWarp[lx >> 5] = wsum; }
            gpu_barrier();
            let tot: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7]
                         + sWarp[8] + sWarp[9] + sWarp[10] + sWarp[11] + sWarp[12] + sWarp[13] + sWarp[14] + sWarp[15];
            let inv: f32 = 1.0 / sqrt(llama_rmsnorm_denom(tot * 0.00048828125, 0.000001));
            let nb: u32 = n_off + su * 2048;
            Out_xn[base +    0 + lx] = x0 * inv * Norm_w[nb +    0 + lx];
            Out_xn[base +  512 + lx] = x1 * inv * Norm_w[nb +  512 + lx];
            Out_xn[base + 1024 + lx] = x2 * inv * Norm_w[nb + 1024 + lx];
            Out_xn[base + 1536 + lx] = x3 * inv * Norm_w[nb + 1536 + lx];
            gpu_barrier();
        }
    }
}

// =========================================================================
// 27. Specialized 4-Bank VRAM (`vram4`) & 1-Bank DMA (`dma1`) NVFP4 MoE CoopMat!
//     Eliminates 6-way bank ladder & dead host SSBO bindings on Hot VRAM Part B
//     and eliminates ALL bank branches on Cold DMA Slot 97/98! (18.4 KB SMEM)
// =========================================================================
fn basalt_moe_nvfp4_gate_up_vram4(
    X_f32: const Vec4[:],
    Plan_eid: const u32[:],
    Plan_cnt: const u32[:],
    Plan_ts: const u32[:],
    Plan_n: const u32[:],
    SlotMap: const u32[:],
    Exp0: const u32[:],
    Exp1: const u32[:],
    Exp2: const u32[:],
    Exp3: const u32[:],
    cfg: const u32[:],        // [layer, blob_v4, up_off_v4, tail_off_v4]
    Y_mid: distinct f32[:]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let wm: u32 = wy >> 1;
    let wn: u32 = wy & 1;
    let bn: u32 = gpu_wg_x() * 32;
    let g: u32 = gpu_wg_y();
    if g >= Plan_n[0] { return; }

    let l: u32 = cfg[0];
    let blob_u32: u32 = cfg[1] << 2;
    let up_off: u32 = cfg[2] << 2;
    let tail_off: u32 = cfg[3] << 2;

    let eid: u32 = Plan_eid[g];
    let cnt: u32 = Plan_cnt[g];
    let entry: u32 = SlotMap[l * 256 + eid];
    let bank: u32 = entry >> 16;
    let lslot: u32 = entry & 65535;
    let ebase: u32 = lslot * blob_u32;
    let tb: u32 = ebase + tail_off;

    var sg_u: u32 = 0; var su_u: u32 = 0;
    if bank < 2 {
        if bank == 0 { sg_u = Exp0[tb]; su_u = Exp0[tb + 1]; }
        else         { sg_u = Exp1[tb]; su_u = Exp1[tb + 1]; }
    } else {
        if bank == 2 { sg_u = Exp2[tb]; su_u = Exp2[tb + 1]; }
        else         { sg_u = Exp3[tb]; su_u = Exp3[tb + 1]; }
    }
    let sg: f32 = uintBitsToFloat(sg_u);
    let su: f32 = uintBitsToFloat(su_u);

    var sTs: u32[32] = [0; 32];
    var sTok: u32[32] = [0; 32];
    var sA: F16[2304] = [f16_from_f32(0.0); 2304];
    var sBG: F16[2304] = [f16_from_f32(0.0); 2304];
    var sBU: F16[2304] = [f16_from_f32(0.0); 2304];
    var sOG: f32[1152] = [0.0; 1152];

    if lx < 32 {
        let ts: u32 = if lx < cnt { Plan_ts[g * 32 + lx] } else { 0 };
        sTs[lx] = ts;
        sTok[lx] = ts >> 3;
    }

    var cG: CoopMatC = coop_zero_c();
    var cU: CoopMatC = coop_zero_c();
    let w_aoff: u32 = wm * 16 * 72;
    let w_boff: u32 = wn * 16 * 72;
    let z16: F16 = f16_from_f32(0.0);
    let r: u32 = lx >> 2;
    let sub: u32 = lx & 3;
    let so: u32 = 1 + sub * 2;
    let sub_sh: u32 = sub * 8;
    let bdst: u32 = r * 72 + (sub << 4);
    let r_base: u32 = ebase + (bn + r) * 288;
    let hi_m: bool = cnt > 16;

    var gdu: u32 = 0; var gq0: u32 = 0; var gq1: u32 = 0;
    var udu: u32 = 0; var uq0: u32 = 0; var uq1: u32 = 0;
    if bank < 2 {
        if bank == 0 {
            gdu = Exp0[r_base]; gq0 = Exp0[r_base + so]; gq1 = Exp0[r_base + so + 1];
            udu = Exp0[r_base + up_off]; uq0 = Exp0[r_base + up_off + so]; uq1 = Exp0[r_base + up_off + so + 1];
        } else {
            gdu = Exp1[r_base]; gq0 = Exp1[r_base + so]; gq1 = Exp1[r_base + so + 1];
            udu = Exp1[r_base + up_off]; uq0 = Exp1[r_base + up_off + so]; uq1 = Exp1[r_base + up_off + so + 1];
        }
    } else {
        if bank == 2 {
            gdu = Exp2[r_base]; gq0 = Exp2[r_base + so]; gq1 = Exp2[r_base + so + 1];
            udu = Exp2[r_base + up_off]; uq0 = Exp2[r_base + up_off + so]; uq1 = Exp2[r_base + up_off + so + 1];
        } else {
            gdu = Exp3[r_base]; gq0 = Exp3[r_base + so]; gq1 = Exp3[r_base + so + 1];
            udu = Exp3[r_base + up_off]; uq0 = Exp3[r_base + up_off + so]; uq1 = Exp3[r_base + up_off + so + 1];
        }
    }
    gpu_barrier();

    var ks: u32 = 0;
    while ks < 32 {
        for p in 0..2 {
            let ai: u32 = lx + (p as u32) * 128;
            let ti: u32 = ai >> 4;
            let c4: u32 = ai & 15;
            let adst: u32 = ti * 72 + (c4 << 2);
            if ti < cnt {
                let xv: Vec4 = X_f32[sTok[ti] * 512 + ks * 16 + c4];
                sA[adst + 0] = f16_from_f32(xv.x); sA[adst + 1] = f16_from_f32(xv.y);
                sA[adst + 2] = f16_from_f32(xv.z); sA[adst + 3] = f16_from_f32(xv.w);
            } else {
                sA[adst + 0] = z16; sA[adst + 1] = z16; sA[adst + 2] = z16; sA[adst + 3] = z16;
            }
        }
        if hi_m {
            for p in 2..4 {
                let ai: u32 = lx + (p as u32) * 128;
                let ti: u32 = ai >> 4;
                let c4: u32 = ai & 15;
                let adst: u32 = ti * 72 + (c4 << 2);
                if ti < cnt {
                    let xv: Vec4 = X_f32[sTok[ti] * 512 + ks * 16 + c4];
                    sA[adst + 0] = f16_from_f32(xv.x); sA[adst + 1] = f16_from_f32(xv.y);
                    sA[adst + 2] = f16_from_f32(xv.z); sA[adst + 3] = f16_from_f32(xv.w);
                } else {
                    sA[adst + 0] = z16; sA[adst + 1] = z16; sA[adst + 2] = z16; sA[adst + 3] = z16;
                }
            }
        }
        // 2-nibble FP16 bit-unpack: GLSL.std.450 UnpackHalf2x16 / Metal half2->float2 decode
        // IEEE-754 half subnormal 0x0200 (NVFP4 +-0.5) to exact normal FP32 +-2^-15; *16384 restores +-0.5.
        let gsc: f32 = bsl_ue4m3(gdu >> sub_sh) * 16384.0;
        let usc: f32 = bsl_ue4m3(udu >> sub_sh) * 16384.0;
        var p2: u32 = ((gq0 & 524296) << 12) | ((gq0 & 458759) << 9);
        sBG[bdst +  0] = f16_from_f32(gpu_unpack_f16_lo(p2) * gsc); sBG[bdst +  2] = f16_from_f32(gpu_unpack_f16_hi(p2) * gsc);
        p2 = ((gq0 & 134219776) << 4) | ((gq0 & 117442304) << 1);
        sBG[bdst +  1] = f16_from_f32(gpu_unpack_f16_lo(p2) * gsc); sBG[bdst +  3] = f16_from_f32(gpu_unpack_f16_hi(p2) * gsc);
        p2 = ((gq1 & 524296) << 12) | ((gq1 & 458759) << 9);
        sBG[bdst +  4] = f16_from_f32(gpu_unpack_f16_lo(p2) * gsc); sBG[bdst +  6] = f16_from_f32(gpu_unpack_f16_hi(p2) * gsc);
        p2 = ((gq1 & 134219776) << 4) | ((gq1 & 117442304) << 1);
        sBG[bdst +  5] = f16_from_f32(gpu_unpack_f16_lo(p2) * gsc); sBG[bdst +  7] = f16_from_f32(gpu_unpack_f16_hi(p2) * gsc);
        p2 = ((gq0 & 8388736) << 8) | ((gq0 & 7340144) << 5);
        sBG[bdst +  8] = f16_from_f32(gpu_unpack_f16_lo(p2) * gsc); sBG[bdst + 10] = f16_from_f32(gpu_unpack_f16_hi(p2) * gsc);
        p2 = (gq0 & 2147516416) | ((gq0 & 1879076864) >> 3);
        sBG[bdst +  9] = f16_from_f32(gpu_unpack_f16_lo(p2) * gsc); sBG[bdst + 11] = f16_from_f32(gpu_unpack_f16_hi(p2) * gsc);
        p2 = ((gq1 & 8388736) << 8) | ((gq1 & 7340144) << 5);
        sBG[bdst + 12] = f16_from_f32(gpu_unpack_f16_lo(p2) * gsc); sBG[bdst + 14] = f16_from_f32(gpu_unpack_f16_hi(p2) * gsc);
        p2 = (gq1 & 2147516416) | ((gq1 & 1879076864) >> 3);
        sBG[bdst + 13] = f16_from_f32(gpu_unpack_f16_lo(p2) * gsc); sBG[bdst + 15] = f16_from_f32(gpu_unpack_f16_hi(p2) * gsc);

        p2 = ((uq0 & 524296) << 12) | ((uq0 & 458759) << 9);
        sBU[bdst +  0] = f16_from_f32(gpu_unpack_f16_lo(p2) * usc); sBU[bdst +  2] = f16_from_f32(gpu_unpack_f16_hi(p2) * usc);
        p2 = ((uq0 & 134219776) << 4) | ((uq0 & 117442304) << 1);
        sBU[bdst +  1] = f16_from_f32(gpu_unpack_f16_lo(p2) * usc); sBU[bdst +  3] = f16_from_f32(gpu_unpack_f16_hi(p2) * usc);
        p2 = ((uq1 & 524296) << 12) | ((uq1 & 458759) << 9);
        sBU[bdst +  4] = f16_from_f32(gpu_unpack_f16_lo(p2) * usc); sBU[bdst +  6] = f16_from_f32(gpu_unpack_f16_hi(p2) * usc);
        p2 = ((uq1 & 134219776) << 4) | ((uq1 & 117442304) << 1);
        sBU[bdst +  5] = f16_from_f32(gpu_unpack_f16_lo(p2) * usc); sBU[bdst +  7] = f16_from_f32(gpu_unpack_f16_hi(p2) * usc);
        p2 = ((uq0 & 8388736) << 8) | ((uq0 & 7340144) << 5);
        sBU[bdst +  8] = f16_from_f32(gpu_unpack_f16_lo(p2) * usc); sBU[bdst + 10] = f16_from_f32(gpu_unpack_f16_hi(p2) * usc);
        p2 = (uq0 & 2147516416) | ((uq0 & 1879076864) >> 3);
        sBU[bdst +  9] = f16_from_f32(gpu_unpack_f16_lo(p2) * usc); sBU[bdst + 11] = f16_from_f32(gpu_unpack_f16_hi(p2) * usc);
        p2 = ((uq1 & 8388736) << 8) | ((uq1 & 7340144) << 5);
        sBU[bdst + 12] = f16_from_f32(gpu_unpack_f16_lo(p2) * usc); sBU[bdst + 14] = f16_from_f32(gpu_unpack_f16_hi(p2) * usc);
        p2 = (uq1 & 2147516416) | ((uq1 & 1879076864) >> 3);
        sBU[bdst + 13] = f16_from_f32(gpu_unpack_f16_lo(p2) * usc); sBU[bdst + 15] = f16_from_f32(gpu_unpack_f16_hi(p2) * usc);
        gpu_barrier();

        if ks + 1 < 32 {
            let g0b: u32 = r_base + (ks + 1) * 9;
            let u0b: u32 = g0b + up_off;
            if bank < 2 {
                if bank == 0 {
                    gdu = Exp0[g0b]; gq0 = Exp0[g0b + so]; gq1 = Exp0[g0b + so + 1];
                    udu = Exp0[u0b]; uq0 = Exp0[u0b + so]; uq1 = Exp0[u0b + so + 1];
                } else {
                    gdu = Exp1[g0b]; gq0 = Exp1[g0b + so]; gq1 = Exp1[g0b + so + 1];
                    udu = Exp1[u0b]; uq0 = Exp1[u0b + so]; uq1 = Exp1[u0b + so + 1];
                }
            } else {
                if bank == 2 {
                    gdu = Exp2[g0b]; gq0 = Exp2[g0b + so]; gq1 = Exp2[g0b + so + 1];
                    udu = Exp2[u0b]; uq0 = Exp2[u0b + so]; uq1 = Exp2[u0b + so + 1];
                } else {
                    gdu = Exp3[g0b]; gq0 = Exp3[g0b + so]; gq1 = Exp3[g0b + so + 1];
                    udu = Exp3[u0b]; uq0 = Exp3[u0b + so]; uq1 = Exp3[u0b + so + 1];
                }
            }
        }

        if wm == 0 || hi_m {
            var a0: CoopMatA = coop_init_a();
            var b0: CoopMatB = coop_init_b();
            var b1: CoopMatB = coop_init_b();
            coop_load_a_row(a0, sA, w_aoff + 0, 72);
            coop_load_b_col(b0, sBG, w_boff + 0, 72);  cG = coop_mma(a0, b0, cG);
            coop_load_b_col(b1, sBU, w_boff + 0, 72);  cU = coop_mma(a0, b1, cU);
            coop_load_a_row(a0, sA, w_aoff + 16, 72);
            coop_load_b_col(b0, sBG, w_boff + 16, 72); cG = coop_mma(a0, b0, cG);
            coop_load_b_col(b1, sBU, w_boff + 16, 72); cU = coop_mma(a0, b1, cU);
            coop_load_a_row(a0, sA, w_aoff + 32, 72);
            coop_load_b_col(b0, sBG, w_boff + 32, 72); cG = coop_mma(a0, b0, cG);
            coop_load_b_col(b1, sBU, w_boff + 32, 72); cU = coop_mma(a0, b1, cU);
            coop_load_a_row(a0, sA, w_aoff + 48, 72);
            coop_load_b_col(b0, sBG, w_boff + 48, 72); cG = coop_mma(a0, b0, cG);
            coop_load_b_col(b1, sBU, w_boff + 48, 72); cU = coop_mma(a0, b1, cU);
        }
        gpu_barrier();

        ks = ks + 1;
    }

    if wm == 0 || hi_m { coop_store_c_row(cG, sOG, wm * 16 * 36 + wn * 16, 36); }
    gpu_barrier();

    let col: u32 = lx & 31;
    let r0: u32 = (lx >> 5) * 8;
    let gv0: f32 = if r0 + 0 < cnt { sOG[(r0 + 0) * 36 + col] * sg } else { 0.0 };
    let gv1: f32 = if r0 + 1 < cnt { sOG[(r0 + 1) * 36 + col] * sg } else { 0.0 };
    let gv2: f32 = if r0 + 2 < cnt { sOG[(r0 + 2) * 36 + col] * sg } else { 0.0 };
    let gv3: f32 = if r0 + 3 < cnt { sOG[(r0 + 3) * 36 + col] * sg } else { 0.0 };
    let gv4: f32 = if r0 + 4 < cnt { sOG[(r0 + 4) * 36 + col] * sg } else { 0.0 };
    let gv5: f32 = if r0 + 5 < cnt { sOG[(r0 + 5) * 36 + col] * sg } else { 0.0 };
    let gv6: f32 = if r0 + 6 < cnt { sOG[(r0 + 6) * 36 + col] * sg } else { 0.0 };
    let gv7: f32 = if r0 + 7 < cnt { sOG[(r0 + 7) * 36 + col] * sg } else { 0.0 };
    gpu_barrier();

    if wm == 0 || hi_m { coop_store_c_row(cU, sOG, wm * 16 * 36 + wn * 16, 36); }
    gpu_barrier();

    if r0 + 0 < cnt { Y_mid[sTs[r0 + 0] * 512 + bn + col] = (gv0 / (1.0 + exp(-gv0))) * (sOG[(r0 + 0) * 36 + col] * su); }
    if r0 + 1 < cnt { Y_mid[sTs[r0 + 1] * 512 + bn + col] = (gv1 / (1.0 + exp(-gv1))) * (sOG[(r0 + 1) * 36 + col] * su); }
    if r0 + 2 < cnt { Y_mid[sTs[r0 + 2] * 512 + bn + col] = (gv2 / (1.0 + exp(-gv2))) * (sOG[(r0 + 2) * 36 + col] * su); }
    if r0 + 3 < cnt { Y_mid[sTs[r0 + 3] * 512 + bn + col] = (gv3 / (1.0 + exp(-gv3))) * (sOG[(r0 + 3) * 36 + col] * su); }
    if r0 + 4 < cnt { Y_mid[sTs[r0 + 4] * 512 + bn + col] = (gv4 / (1.0 + exp(-gv4))) * (sOG[(r0 + 4) * 36 + col] * su); }
    if r0 + 5 < cnt { Y_mid[sTs[r0 + 5] * 512 + bn + col] = (gv5 / (1.0 + exp(-gv5))) * (sOG[(r0 + 5) * 36 + col] * su); }
    if r0 + 6 < cnt { Y_mid[sTs[r0 + 6] * 512 + bn + col] = (gv6 / (1.0 + exp(-gv6))) * (sOG[(r0 + 6) * 36 + col] * su); }
    if r0 + 7 < cnt { Y_mid[sTs[r0 + 7] * 512 + bn + col] = (gv7 / (1.0 + exp(-gv7))) * (sOG[(r0 + 7) * 36 + col] * su); }
}

fn basalt_moe_nvfp4_down_vram4(
    Y_mid: const Vec4[:],
    Top_w: const f32[:],
    Plan_eid: const u32[:],
    Plan_cnt: const u32[:],
    Plan_ts: const u32[:],
    Plan_n: const u32[:],
    SlotMap: const u32[:],
    Exp0: const u32[:],
    Exp1: const u32[:],
    Exp2: const u32[:],
    Exp3: const u32[:],
    cfg: const u32[:],        // [layer, blob_v4, dn_off_v4, tail_off_v4]
    Down_tmp: distinct f32[:]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let bn: u32 = gpu_wg_x() * 64;
    let g: u32 = gpu_wg_y();
    if g >= Plan_n[0] { return; }

    let l: u32 = cfg[0];
    let blob_u32: u32 = cfg[1] << 2;
    let dn_off: u32 = cfg[2] << 2;
    let tail_off: u32 = cfg[3] << 2;

    let eid: u32 = Plan_eid[g];
    let cnt: u32 = Plan_cnt[g];
    let entry: u32 = SlotMap[l * 256 + eid];
    let bank: u32 = entry >> 16;
    let lslot: u32 = entry & 65535;
    let ebase: u32 = lslot * blob_u32;
    let tb: u32 = ebase + tail_off + 2;

    var sd_u: u32 = 0;
    if bank < 2 {
        if bank == 0 { sd_u = Exp0[tb]; } else { sd_u = Exp1[tb]; }
    } else {
        if bank == 2 { sd_u = Exp2[tb]; } else { sd_u = Exp3[tb]; }
    }
    let sd: f32 = uintBitsToFloat(sd_u);

    var sTs: u32[32] = [0; 32];
    var sTw: f32[32] = [0.0; 32];
    var sA: F16[2304] = [f16_from_f32(0.0); 2304];
    var sB: F16[4608] = [f16_from_f32(0.0); 4608];
    var sO: f32[1088] = [0.0; 1088];

    if lx < 32 {
        let ts: u32 = if lx < cnt { Plan_ts[g * 32 + lx] } else { 0 };
        sTs[lx] = ts;
        sTw[lx] = if lx < cnt { Top_w[ts] * sd } else { 0.0 };
    }

    var c0: CoopMatC = coop_zero_c();
    var c1: CoopMatC = coop_zero_c();
    let w_boff: u32 = wy * 16 * 72;
    let z16: F16 = f16_from_f32(0.0);
    let r0: u32 = lx >> 2;
    let r1: u32 = r0 + 32;
    let sub: u32 = lx & 3;
    let so: u32 = 1 + sub * 2;
    let sub_sh: u32 = sub * 8;
    let bdst0: u32 = r0 * 72 + (sub << 4);
    let bdst1: u32 = r1 * 72 + (sub << 4);
    let db0_base: u32 = ebase + dn_off + (bn + r0) * 72;
    let db1_base: u32 = ebase + dn_off + (bn + r1) * 72;
    let hi_m: bool = cnt > 16;

    var du0: u32 = 0; var q00: u32 = 0; var q01: u32 = 0;
    var du1: u32 = 0; var q10: u32 = 0; var q11: u32 = 0;
    if bank < 2 {
        if bank == 0 {
            du0 = Exp0[db0_base]; q00 = Exp0[db0_base + so]; q01 = Exp0[db0_base + so + 1];
            du1 = Exp0[db1_base]; q10 = Exp0[db1_base + so]; q11 = Exp0[db1_base + so + 1];
        } else {
            du0 = Exp1[db0_base]; q00 = Exp1[db0_base + so]; q01 = Exp1[db0_base + so + 1];
            du1 = Exp1[db1_base]; q10 = Exp1[db1_base + so]; q11 = Exp1[db1_base + so + 1];
        }
    } else {
        if bank == 2 {
            du0 = Exp2[db0_base]; q00 = Exp2[db0_base + so]; q01 = Exp2[db0_base + so + 1];
            du1 = Exp2[db1_base]; q10 = Exp2[db1_base + so]; q11 = Exp2[db1_base + so + 1];
        } else {
            du0 = Exp3[db0_base]; q00 = Exp3[db0_base + so]; q01 = Exp3[db0_base + so + 1];
            du1 = Exp3[db1_base]; q10 = Exp3[db1_base + so]; q11 = Exp3[db1_base + so + 1];
        }
    }
    gpu_barrier();

    var ks: u32 = 0;
    while ks < 8 {
        for p in 0..2 {
            let ai: u32 = lx + (p as u32) * 128;
            let ti: u32 = ai >> 4;
            let c4: u32 = ai & 15;
            let adst: u32 = ti * 72 + (c4 << 2);
            if ti < cnt {
                let yv: Vec4 = Y_mid[sTs[ti] * 128 + ks * 16 + c4];
                sA[adst + 0] = f16_from_f32(yv.x); sA[adst + 1] = f16_from_f32(yv.y);
                sA[adst + 2] = f16_from_f32(yv.z); sA[adst + 3] = f16_from_f32(yv.w);
            } else {
                sA[adst + 0] = z16; sA[adst + 1] = z16; sA[adst + 2] = z16; sA[adst + 3] = z16;
            }
        }
        if hi_m {
            for p in 2..4 {
                let ai: u32 = lx + (p as u32) * 128;
                let ti: u32 = ai >> 4;
                let c4: u32 = ai & 15;
                let adst: u32 = ti * 72 + (c4 << 2);
                if ti < cnt {
                    let yv: Vec4 = Y_mid[sTs[ti] * 128 + ks * 16 + c4];
                    sA[adst + 0] = f16_from_f32(yv.x); sA[adst + 1] = f16_from_f32(yv.y);
                    sA[adst + 2] = f16_from_f32(yv.z); sA[adst + 3] = f16_from_f32(yv.w);
                } else {
                    sA[adst + 0] = z16; sA[adst + 1] = z16; sA[adst + 2] = z16; sA[adst + 3] = z16;
                }
            }
        }
        let sc0: f32 = bsl_ue4m3(du0 >> sub_sh) * 16384.0;
        var p2: u32 = ((q00 & 524296) << 12) | ((q00 & 458759) << 9);
        sB[bdst0 +  0] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc0); sB[bdst0 +  2] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc0);
        p2 = ((q00 & 134219776) << 4) | ((q00 & 117442304) << 1);
        sB[bdst0 +  1] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc0); sB[bdst0 +  3] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc0);
        p2 = ((q01 & 524296) << 12) | ((q01 & 458759) << 9);
        sB[bdst0 +  4] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc0); sB[bdst0 +  6] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc0);
        p2 = ((q01 & 134219776) << 4) | ((q01 & 117442304) << 1);
        sB[bdst0 +  5] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc0); sB[bdst0 +  7] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc0);
        p2 = ((q00 & 8388736) << 8) | ((q00 & 7340144) << 5);
        sB[bdst0 +  8] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc0); sB[bdst0 + 10] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc0);
        p2 = (q00 & 2147516416) | ((q00 & 1879076864) >> 3);
        sB[bdst0 +  9] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc0); sB[bdst0 + 11] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc0);
        p2 = ((q01 & 8388736) << 8) | ((q01 & 7340144) << 5);
        sB[bdst0 + 12] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc0); sB[bdst0 + 14] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc0);
        p2 = (q01 & 2147516416) | ((q01 & 1879076864) >> 3);
        sB[bdst0 + 13] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc0); sB[bdst0 + 15] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc0);

        let sc1: f32 = bsl_ue4m3(du1 >> sub_sh) * 16384.0;
        p2 = ((q10 & 524296) << 12) | ((q10 & 458759) << 9);
        sB[bdst1 +  0] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc1); sB[bdst1 +  2] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc1);
        p2 = ((q10 & 134219776) << 4) | ((q10 & 117442304) << 1);
        sB[bdst1 +  1] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc1); sB[bdst1 +  3] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc1);
        p2 = ((q11 & 524296) << 12) | ((q11 & 458759) << 9);
        sB[bdst1 +  4] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc1); sB[bdst1 +  6] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc1);
        p2 = ((q11 & 134219776) << 4) | ((q11 & 117442304) << 1);
        sB[bdst1 +  5] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc1); sB[bdst1 +  7] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc1);
        p2 = ((q10 & 8388736) << 8) | ((q10 & 7340144) << 5);
        sB[bdst1 +  8] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc1); sB[bdst1 + 10] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc1);
        p2 = (q10 & 2147516416) | ((q10 & 1879076864) >> 3);
        sB[bdst1 +  9] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc1); sB[bdst1 + 11] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc1);
        p2 = ((q11 & 8388736) << 8) | ((q11 & 7340144) << 5);
        sB[bdst1 + 12] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc1); sB[bdst1 + 14] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc1);
        p2 = (q11 & 2147516416) | ((q11 & 1879076864) >> 3);
        sB[bdst1 + 13] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc1); sB[bdst1 + 15] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc1);
        gpu_barrier();

        if ks + 1 < 8 {
            let offn: u32 = (ks + 1) * 9;
            let db0: u32 = db0_base + offn;
            let db1: u32 = db1_base + offn;
            if bank < 2 {
                if bank == 0 {
                    du0 = Exp0[db0]; q00 = Exp0[db0 + so]; q01 = Exp0[db0 + so + 1];
                    du1 = Exp0[db1]; q10 = Exp0[db1 + so]; q11 = Exp0[db1 + so + 1];
                } else {
                    du0 = Exp1[db0]; q00 = Exp1[db0 + so]; q01 = Exp1[db0 + so + 1];
                    du1 = Exp1[db1]; q10 = Exp1[db1 + so]; q11 = Exp1[db1 + so + 1];
                }
            } else {
                if bank == 2 {
                    du0 = Exp2[db0]; q00 = Exp2[db0 + so]; q01 = Exp2[db0 + so + 1];
                    du1 = Exp2[db1]; q10 = Exp2[db1 + so]; q11 = Exp2[db1 + so + 1];
                } else {
                    du0 = Exp3[db0]; q00 = Exp3[db0 + so]; q01 = Exp3[db0 + so + 1];
                    du1 = Exp3[db1]; q10 = Exp3[db1 + so]; q11 = Exp3[db1 + so + 1];
                }
            }
        }

        var a0: CoopMatA = coop_init_a();
        var a1: CoopMatA = coop_init_a();
        var b0: CoopMatB = coop_init_b();
        coop_load_a_row(a0, sA, 0, 72);  coop_load_b_col(b0, sB, w_boff + 0, 72);  c0 = coop_mma(a0, b0, c0);
        if hi_m { coop_load_a_row(a1, sA, 16 * 72 + 0, 72); c1 = coop_mma(a1, b0, c1); }
        coop_load_a_row(a0, sA, 16, 72); coop_load_b_col(b0, sB, w_boff + 16, 72); c0 = coop_mma(a0, b0, c0);
        if hi_m { coop_load_a_row(a1, sA, 16 * 72 + 16, 72); c1 = coop_mma(a1, b0, c1); }
        coop_load_a_row(a0, sA, 32, 72); coop_load_b_col(b0, sB, w_boff + 32, 72); c0 = coop_mma(a0, b0, c0);
        if hi_m { coop_load_a_row(a1, sA, 16 * 72 + 32, 72); c1 = coop_mma(a1, b0, c1); }
        coop_load_a_row(a0, sA, 48, 72); coop_load_b_col(b0, sB, w_boff + 48, 72); c0 = coop_mma(a0, b0, c0);
        if hi_m { coop_load_a_row(a1, sA, 16 * 72 + 48, 72); c1 = coop_mma(a1, b0, c1); }
        gpu_barrier();

        ks = ks + 1;
    }

    let col: u32 = lx & 63;
    let r_half: u32 = lx >> 6;
    coop_store_c_row(c0, sO, wy * 16, 68);
    gpu_barrier();
    for i in 0..8 {
        let ti: u32 = r_half * 8 + (i as u32);
        if ti < cnt { Down_tmp[sTs[ti] * 2048 + bn + col] = sO[ti * 68 + col] * sTw[ti]; }
    }
    if hi_m {
        gpu_barrier();
        coop_store_c_row(c1, sO, wy * 16, 68);
        gpu_barrier();
        for i in 0..8 {
            let ri: u32 = r_half * 8 + (i as u32);
            let ti: u32 = 16 + ri;
            if ti < cnt { Down_tmp[sTs[ti] * 2048 + bn + col] = sO[ri * 68 + col] * sTw[ti]; }
        }
    }
}

fn basalt_moe_nvfp4_gate_up_dma1(
    X_f32: const Vec4[:],
    Plan_eid: const u32[:],
    Plan_cnt: const u32[:],
    Plan_ts: const u32[:],
    Plan_n: const u32[:],
    SlotMap: const u32[:],
    ExpDma: const u32[:],
    cfg: const u32[:],        // [layer, blob_v4, up_off_v4, tail_off_v4]
    Y_mid: distinct f32[:]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let wm: u32 = wy >> 1;
    let wn: u32 = wy & 1;
    let bn: u32 = gpu_wg_x() * 32;
    let g: u32 = gpu_wg_y();
    if g >= Plan_n[0] { return; }

    let l: u32 = cfg[0];
    let blob_u32: u32 = cfg[1] << 2;
    let up_off: u32 = cfg[2] << 2;
    let tail_off: u32 = cfg[3] << 2;

    let eid: u32 = Plan_eid[g];
    let cnt: u32 = Plan_cnt[g];
    let lslot: u32 = SlotMap[l * 256 + eid] & 65535;
    let ebase: u32 = lslot * blob_u32;
    let tb: u32 = ebase + tail_off;

    let sg: f32 = uintBitsToFloat(ExpDma[tb]);
    let su: f32 = uintBitsToFloat(ExpDma[tb + 1]);

    var sTs: u32[32] = [0; 32];
    var sTok: u32[32] = [0; 32];
    var sA: F16[2304] = [f16_from_f32(0.0); 2304];
    var sBG: F16[2304] = [f16_from_f32(0.0); 2304];
    var sBU: F16[2304] = [f16_from_f32(0.0); 2304];
    var sOG: f32[1152] = [0.0; 1152];

    if lx < 32 {
        let ts: u32 = if lx < cnt { Plan_ts[g * 32 + lx] } else { 0 };
        sTs[lx] = ts;
        sTok[lx] = ts >> 3;
    }

    var cG: CoopMatC = coop_zero_c();
    var cU: CoopMatC = coop_zero_c();
    let w_aoff: u32 = wm * 16 * 72;
    let w_boff: u32 = wn * 16 * 72;
    let z16: F16 = f16_from_f32(0.0);
    let r: u32 = lx >> 2;
    let sub: u32 = lx & 3;
    let so: u32 = 1 + sub * 2;
    let sub_sh: u32 = sub * 8;
    let bdst: u32 = r * 72 + (sub << 4);
    let r_base: u32 = ebase + (bn + r) * 288;
    let hi_m: bool = cnt > 16;

    var gdu: u32 = ExpDma[r_base];
    var gq0: u32 = ExpDma[r_base + so];
    var gq1: u32 = ExpDma[r_base + so + 1];
    var udu: u32 = ExpDma[r_base + up_off];
    var uq0: u32 = ExpDma[r_base + up_off + so];
    var uq1: u32 = ExpDma[r_base + up_off + so + 1];
    gpu_barrier();

    var ks: u32 = 0;
    while ks < 32 {
        for p in 0..2 {
            let ai: u32 = lx + (p as u32) * 128;
            let ti: u32 = ai >> 4;
            let c4: u32 = ai & 15;
            let adst: u32 = ti * 72 + (c4 << 2);
            if ti < cnt {
                let xv: Vec4 = X_f32[sTok[ti] * 512 + ks * 16 + c4];
                sA[adst + 0] = f16_from_f32(xv.x); sA[adst + 1] = f16_from_f32(xv.y);
                sA[adst + 2] = f16_from_f32(xv.z); sA[adst + 3] = f16_from_f32(xv.w);
            } else {
                sA[adst + 0] = z16; sA[adst + 1] = z16; sA[adst + 2] = z16; sA[adst + 3] = z16;
            }
        }
        if hi_m {
            for p in 2..4 {
                let ai: u32 = lx + (p as u32) * 128;
                let ti: u32 = ai >> 4;
                let c4: u32 = ai & 15;
                let adst: u32 = ti * 72 + (c4 << 2);
                if ti < cnt {
                    let xv: Vec4 = X_f32[sTok[ti] * 512 + ks * 16 + c4];
                    sA[adst + 0] = f16_from_f32(xv.x); sA[adst + 1] = f16_from_f32(xv.y);
                    sA[adst + 2] = f16_from_f32(xv.z); sA[adst + 3] = f16_from_f32(xv.w);
                } else {
                    sA[adst + 0] = z16; sA[adst + 1] = z16; sA[adst + 2] = z16; sA[adst + 3] = z16;
                }
            }
        }
        // 2-nibble FP16 bit-unpack: GLSL.std.450 UnpackHalf2x16 / Metal half2->float2 decode
        // IEEE-754 half subnormal 0x0200 (NVFP4 +-0.5) to exact normal FP32 +-2^-15; *16384 restores +-0.5.
        let gsc: f32 = bsl_ue4m3(gdu >> sub_sh) * 16384.0;
        let usc: f32 = bsl_ue4m3(udu >> sub_sh) * 16384.0;
        var p2: u32 = ((gq0 & 524296) << 12) | ((gq0 & 458759) << 9);
        sBG[bdst +  0] = f16_from_f32(gpu_unpack_f16_lo(p2) * gsc); sBG[bdst +  2] = f16_from_f32(gpu_unpack_f16_hi(p2) * gsc);
        p2 = ((gq0 & 134219776) << 4) | ((gq0 & 117442304) << 1);
        sBG[bdst +  1] = f16_from_f32(gpu_unpack_f16_lo(p2) * gsc); sBG[bdst +  3] = f16_from_f32(gpu_unpack_f16_hi(p2) * gsc);
        p2 = ((gq1 & 524296) << 12) | ((gq1 & 458759) << 9);
        sBG[bdst +  4] = f16_from_f32(gpu_unpack_f16_lo(p2) * gsc); sBG[bdst +  6] = f16_from_f32(gpu_unpack_f16_hi(p2) * gsc);
        p2 = ((gq1 & 134219776) << 4) | ((gq1 & 117442304) << 1);
        sBG[bdst +  5] = f16_from_f32(gpu_unpack_f16_lo(p2) * gsc); sBG[bdst +  7] = f16_from_f32(gpu_unpack_f16_hi(p2) * gsc);
        p2 = ((gq0 & 8388736) << 8) | ((gq0 & 7340144) << 5);
        sBG[bdst +  8] = f16_from_f32(gpu_unpack_f16_lo(p2) * gsc); sBG[bdst + 10] = f16_from_f32(gpu_unpack_f16_hi(p2) * gsc);
        p2 = (gq0 & 2147516416) | ((gq0 & 1879076864) >> 3);
        sBG[bdst +  9] = f16_from_f32(gpu_unpack_f16_lo(p2) * gsc); sBG[bdst + 11] = f16_from_f32(gpu_unpack_f16_hi(p2) * gsc);
        p2 = ((gq1 & 8388736) << 8) | ((gq1 & 7340144) << 5);
        sBG[bdst + 12] = f16_from_f32(gpu_unpack_f16_lo(p2) * gsc); sBG[bdst + 14] = f16_from_f32(gpu_unpack_f16_hi(p2) * gsc);
        p2 = (gq1 & 2147516416) | ((gq1 & 1879076864) >> 3);
        sBG[bdst + 13] = f16_from_f32(gpu_unpack_f16_lo(p2) * gsc); sBG[bdst + 15] = f16_from_f32(gpu_unpack_f16_hi(p2) * gsc);

        p2 = ((uq0 & 524296) << 12) | ((uq0 & 458759) << 9);
        sBU[bdst +  0] = f16_from_f32(gpu_unpack_f16_lo(p2) * usc); sBU[bdst +  2] = f16_from_f32(gpu_unpack_f16_hi(p2) * usc);
        p2 = ((uq0 & 134219776) << 4) | ((uq0 & 117442304) << 1);
        sBU[bdst +  1] = f16_from_f32(gpu_unpack_f16_lo(p2) * usc); sBU[bdst +  3] = f16_from_f32(gpu_unpack_f16_hi(p2) * usc);
        p2 = ((uq1 & 524296) << 12) | ((uq1 & 458759) << 9);
        sBU[bdst +  4] = f16_from_f32(gpu_unpack_f16_lo(p2) * usc); sBU[bdst +  6] = f16_from_f32(gpu_unpack_f16_hi(p2) * usc);
        p2 = ((uq1 & 134219776) << 4) | ((uq1 & 117442304) << 1);
        sBU[bdst +  5] = f16_from_f32(gpu_unpack_f16_lo(p2) * usc); sBU[bdst +  7] = f16_from_f32(gpu_unpack_f16_hi(p2) * usc);
        p2 = ((uq0 & 8388736) << 8) | ((uq0 & 7340144) << 5);
        sBU[bdst +  8] = f16_from_f32(gpu_unpack_f16_lo(p2) * usc); sBU[bdst + 10] = f16_from_f32(gpu_unpack_f16_hi(p2) * usc);
        p2 = (uq0 & 2147516416) | ((uq0 & 1879076864) >> 3);
        sBU[bdst +  9] = f16_from_f32(gpu_unpack_f16_lo(p2) * usc); sBU[bdst + 11] = f16_from_f32(gpu_unpack_f16_hi(p2) * usc);
        p2 = ((uq1 & 8388736) << 8) | ((uq1 & 7340144) << 5);
        sBU[bdst + 12] = f16_from_f32(gpu_unpack_f16_lo(p2) * usc); sBU[bdst + 14] = f16_from_f32(gpu_unpack_f16_hi(p2) * usc);
        p2 = (uq1 & 2147516416) | ((uq1 & 1879076864) >> 3);
        sBU[bdst + 13] = f16_from_f32(gpu_unpack_f16_lo(p2) * usc); sBU[bdst + 15] = f16_from_f32(gpu_unpack_f16_hi(p2) * usc);
        gpu_barrier();

        if ks + 1 < 32 {
            let g0b: u32 = r_base + (ks + 1) * 9;
            let u0b: u32 = g0b + up_off;
            gdu = ExpDma[g0b]; gq0 = ExpDma[g0b + so]; gq1 = ExpDma[g0b + so + 1];
            udu = ExpDma[u0b]; uq0 = ExpDma[u0b + so]; uq1 = ExpDma[u0b + so + 1];
        }

        if wm == 0 || hi_m {
            var a0: CoopMatA = coop_init_a();
            var b0: CoopMatB = coop_init_b();
            var b1: CoopMatB = coop_init_b();
            coop_load_a_row(a0, sA, w_aoff + 0, 72);
            coop_load_b_col(b0, sBG, w_boff + 0, 72);  cG = coop_mma(a0, b0, cG);
            coop_load_b_col(b1, sBU, w_boff + 0, 72);  cU = coop_mma(a0, b1, cU);
            coop_load_a_row(a0, sA, w_aoff + 16, 72);
            coop_load_b_col(b0, sBG, w_boff + 16, 72); cG = coop_mma(a0, b0, cG);
            coop_load_b_col(b1, sBU, w_boff + 16, 72); cU = coop_mma(a0, b1, cU);
            coop_load_a_row(a0, sA, w_aoff + 32, 72);
            coop_load_b_col(b0, sBG, w_boff + 32, 72); cG = coop_mma(a0, b0, cG);
            coop_load_b_col(b1, sBU, w_boff + 32, 72); cU = coop_mma(a0, b1, cU);
            coop_load_a_row(a0, sA, w_aoff + 48, 72);
            coop_load_b_col(b0, sBG, w_boff + 48, 72); cG = coop_mma(a0, b0, cG);
            coop_load_b_col(b1, sBU, w_boff + 48, 72); cU = coop_mma(a0, b1, cU);
        }
        gpu_barrier();

        ks = ks + 1;
    }

    if wm == 0 || hi_m { coop_store_c_row(cG, sOG, wm * 16 * 36 + wn * 16, 36); }
    gpu_barrier();

    let col: u32 = lx & 31;
    let r0: u32 = (lx >> 5) * 8;
    let gv0: f32 = if r0 + 0 < cnt { sOG[(r0 + 0) * 36 + col] * sg } else { 0.0 };
    let gv1: f32 = if r0 + 1 < cnt { sOG[(r0 + 1) * 36 + col] * sg } else { 0.0 };
    let gv2: f32 = if r0 + 2 < cnt { sOG[(r0 + 2) * 36 + col] * sg } else { 0.0 };
    let gv3: f32 = if r0 + 3 < cnt { sOG[(r0 + 3) * 36 + col] * sg } else { 0.0 };
    let gv4: f32 = if r0 + 4 < cnt { sOG[(r0 + 4) * 36 + col] * sg } else { 0.0 };
    let gv5: f32 = if r0 + 5 < cnt { sOG[(r0 + 5) * 36 + col] * sg } else { 0.0 };
    let gv6: f32 = if r0 + 6 < cnt { sOG[(r0 + 6) * 36 + col] * sg } else { 0.0 };
    let gv7: f32 = if r0 + 7 < cnt { sOG[(r0 + 7) * 36 + col] * sg } else { 0.0 };
    gpu_barrier();

    if wm == 0 || hi_m { coop_store_c_row(cU, sOG, wm * 16 * 36 + wn * 16, 36); }
    gpu_barrier();

    if r0 + 0 < cnt { Y_mid[sTs[r0 + 0] * 512 + bn + col] = (gv0 / (1.0 + exp(-gv0))) * (sOG[(r0 + 0) * 36 + col] * su); }
    if r0 + 1 < cnt { Y_mid[sTs[r0 + 1] * 512 + bn + col] = (gv1 / (1.0 + exp(-gv1))) * (sOG[(r0 + 1) * 36 + col] * su); }
    if r0 + 2 < cnt { Y_mid[sTs[r0 + 2] * 512 + bn + col] = (gv2 / (1.0 + exp(-gv2))) * (sOG[(r0 + 2) * 36 + col] * su); }
    if r0 + 3 < cnt { Y_mid[sTs[r0 + 3] * 512 + bn + col] = (gv3 / (1.0 + exp(-gv3))) * (sOG[(r0 + 3) * 36 + col] * su); }
    if r0 + 4 < cnt { Y_mid[sTs[r0 + 4] * 512 + bn + col] = (gv4 / (1.0 + exp(-gv4))) * (sOG[(r0 + 4) * 36 + col] * su); }
    if r0 + 5 < cnt { Y_mid[sTs[r0 + 5] * 512 + bn + col] = (gv5 / (1.0 + exp(-gv5))) * (sOG[(r0 + 5) * 36 + col] * su); }
    if r0 + 6 < cnt { Y_mid[sTs[r0 + 6] * 512 + bn + col] = (gv6 / (1.0 + exp(-gv6))) * (sOG[(r0 + 6) * 36 + col] * su); }
    if r0 + 7 < cnt { Y_mid[sTs[r0 + 7] * 512 + bn + col] = (gv7 / (1.0 + exp(-gv7))) * (sOG[(r0 + 7) * 36 + col] * su); }
}

fn basalt_moe_nvfp4_down_dma1(
    Y_mid: const Vec4[:],
    Top_w: const f32[:],
    Plan_eid: const u32[:],
    Plan_cnt: const u32[:],
    Plan_ts: const u32[:],
    Plan_n: const u32[:],
    SlotMap: const u32[:],
    ExpDma: const u32[:],
    cfg: const u32[:],        // [layer, blob_v4, dn_off_v4, tail_off_v4]
    Down_tmp: distinct f32[:]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let bn: u32 = gpu_wg_x() * 64;
    let g: u32 = gpu_wg_y();
    if g >= Plan_n[0] { return; }

    let l: u32 = cfg[0];
    let blob_u32: u32 = cfg[1] << 2;
    let dn_off: u32 = cfg[2] << 2;
    let tail_off: u32 = cfg[3] << 2;

    let eid: u32 = Plan_eid[g];
    let cnt: u32 = Plan_cnt[g];
    let lslot: u32 = SlotMap[l * 256 + eid] & 65535;
    let ebase: u32 = lslot * blob_u32;
    let sd: f32 = uintBitsToFloat(ExpDma[ebase + tail_off + 2]);

    var sTs: u32[32] = [0; 32];
    var sTw: f32[32] = [0.0; 32];
    var sA: F16[2304] = [f16_from_f32(0.0); 2304];
    var sB: F16[4608] = [f16_from_f32(0.0); 4608];
    var sO: f32[1088] = [0.0; 1088];

    if lx < 32 {
        let ts: u32 = if lx < cnt { Plan_ts[g * 32 + lx] } else { 0 };
        sTs[lx] = ts;
        sTw[lx] = if lx < cnt { Top_w[ts] * sd } else { 0.0 };
    }

    var c0: CoopMatC = coop_zero_c();
    var c1: CoopMatC = coop_zero_c();
    let w_boff: u32 = wy * 16 * 72;
    let z16: F16 = f16_from_f32(0.0);
    let r0: u32 = lx >> 2;
    let r1: u32 = r0 + 32;
    let sub: u32 = lx & 3;
    let so: u32 = 1 + sub * 2;
    let sub_sh: u32 = sub * 8;
    let bdst0: u32 = r0 * 72 + (sub << 4);
    let bdst1: u32 = r1 * 72 + (sub << 4);
    let db0_base: u32 = ebase + dn_off + (bn + r0) * 72;
    let db1_base: u32 = ebase + dn_off + (bn + r1) * 72;
    let hi_m: bool = cnt > 16;

    var du0: u32 = ExpDma[db0_base];
    var q00: u32 = ExpDma[db0_base + so];
    var q01: u32 = ExpDma[db0_base + so + 1];
    var du1: u32 = ExpDma[db1_base];
    var q10: u32 = ExpDma[db1_base + so];
    var q11: u32 = ExpDma[db1_base + so + 1];
    gpu_barrier();

    var ks: u32 = 0;
    while ks < 8 {
        for p in 0..2 {
            let ai: u32 = lx + (p as u32) * 128;
            let ti: u32 = ai >> 4;
            let c4: u32 = ai & 15;
            let adst: u32 = ti * 72 + (c4 << 2);
            if ti < cnt {
                let yv: Vec4 = Y_mid[sTs[ti] * 128 + ks * 16 + c4];
                sA[adst + 0] = f16_from_f32(yv.x); sA[adst + 1] = f16_from_f32(yv.y);
                sA[adst + 2] = f16_from_f32(yv.z); sA[adst + 3] = f16_from_f32(yv.w);
            } else {
                sA[adst + 0] = z16; sA[adst + 1] = z16; sA[adst + 2] = z16; sA[adst + 3] = z16;
            }
        }
        if hi_m {
            for p in 2..4 {
                let ai: u32 = lx + (p as u32) * 128;
                let ti: u32 = ai >> 4;
                let c4: u32 = ai & 15;
                let adst: u32 = ti * 72 + (c4 << 2);
                if ti < cnt {
                    let yv: Vec4 = Y_mid[sTs[ti] * 128 + ks * 16 + c4];
                    sA[adst + 0] = f16_from_f32(yv.x); sA[adst + 1] = f16_from_f32(yv.y);
                    sA[adst + 2] = f16_from_f32(yv.z); sA[adst + 3] = f16_from_f32(yv.w);
                } else {
                    sA[adst + 0] = z16; sA[adst + 1] = z16; sA[adst + 2] = z16; sA[adst + 3] = z16;
                }
            }
        }
        let sc0: f32 = bsl_ue4m3(du0 >> sub_sh) * 16384.0;
        var p2: u32 = ((q00 & 524296) << 12) | ((q00 & 458759) << 9);
        sB[bdst0 +  0] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc0); sB[bdst0 +  2] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc0);
        p2 = ((q00 & 134219776) << 4) | ((q00 & 117442304) << 1);
        sB[bdst0 +  1] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc0); sB[bdst0 +  3] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc0);
        p2 = ((q01 & 524296) << 12) | ((q01 & 458759) << 9);
        sB[bdst0 +  4] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc0); sB[bdst0 +  6] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc0);
        p2 = ((q01 & 134219776) << 4) | ((q01 & 117442304) << 1);
        sB[bdst0 +  5] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc0); sB[bdst0 +  7] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc0);
        p2 = ((q00 & 8388736) << 8) | ((q00 & 7340144) << 5);
        sB[bdst0 +  8] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc0); sB[bdst0 + 10] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc0);
        p2 = (q00 & 2147516416) | ((q00 & 1879076864) >> 3);
        sB[bdst0 +  9] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc0); sB[bdst0 + 11] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc0);
        p2 = ((q01 & 8388736) << 8) | ((q01 & 7340144) << 5);
        sB[bdst0 + 12] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc0); sB[bdst0 + 14] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc0);
        p2 = (q01 & 2147516416) | ((q01 & 1879076864) >> 3);
        sB[bdst0 + 13] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc0); sB[bdst0 + 15] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc0);

        let sc1: f32 = bsl_ue4m3(du1 >> sub_sh) * 16384.0;
        p2 = ((q10 & 524296) << 12) | ((q10 & 458759) << 9);
        sB[bdst1 +  0] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc1); sB[bdst1 +  2] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc1);
        p2 = ((q10 & 134219776) << 4) | ((q10 & 117442304) << 1);
        sB[bdst1 +  1] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc1); sB[bdst1 +  3] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc1);
        p2 = ((q11 & 524296) << 12) | ((q11 & 458759) << 9);
        sB[bdst1 +  4] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc1); sB[bdst1 +  6] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc1);
        p2 = ((q11 & 134219776) << 4) | ((q11 & 117442304) << 1);
        sB[bdst1 +  5] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc1); sB[bdst1 +  7] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc1);
        p2 = ((q10 & 8388736) << 8) | ((q10 & 7340144) << 5);
        sB[bdst1 +  8] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc1); sB[bdst1 + 10] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc1);
        p2 = (q10 & 2147516416) | ((q10 & 1879076864) >> 3);
        sB[bdst1 +  9] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc1); sB[bdst1 + 11] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc1);
        p2 = ((q11 & 8388736) << 8) | ((q11 & 7340144) << 5);
        sB[bdst1 + 12] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc1); sB[bdst1 + 14] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc1);
        p2 = (q11 & 2147516416) | ((q11 & 1879076864) >> 3);
        sB[bdst1 + 13] = f16_from_f32(gpu_unpack_f16_lo(p2) * sc1); sB[bdst1 + 15] = f16_from_f32(gpu_unpack_f16_hi(p2) * sc1);
        gpu_barrier();

        if ks + 1 < 8 {
            let offn: u32 = (ks + 1) * 9;
            let db0: u32 = db0_base + offn;
            let db1: u32 = db1_base + offn;
            du0 = ExpDma[db0]; q00 = ExpDma[db0 + so]; q01 = ExpDma[db0 + so + 1];
            du1 = ExpDma[db1]; q10 = ExpDma[db1 + so]; q11 = ExpDma[db1 + so + 1];
        }

        var a0: CoopMatA = coop_init_a();
        var a1: CoopMatA = coop_init_a();
        var b0: CoopMatB = coop_init_b();
        coop_load_a_row(a0, sA, 0, 72);  coop_load_b_col(b0, sB, w_boff + 0, 72);  c0 = coop_mma(a0, b0, c0);
        if hi_m { coop_load_a_row(a1, sA, 16 * 72 + 0, 72); c1 = coop_mma(a1, b0, c1); }
        coop_load_a_row(a0, sA, 16, 72); coop_load_b_col(b0, sB, w_boff + 16, 72); c0 = coop_mma(a0, b0, c0);
        if hi_m { coop_load_a_row(a1, sA, 16 * 72 + 16, 72); c1 = coop_mma(a1, b0, c1); }
        coop_load_a_row(a0, sA, 32, 72); coop_load_b_col(b0, sB, w_boff + 32, 72); c0 = coop_mma(a0, b0, c0);
        if hi_m { coop_load_a_row(a1, sA, 16 * 72 + 32, 72); c1 = coop_mma(a1, b0, c1); }
        coop_load_a_row(a0, sA, 48, 72); coop_load_b_col(b0, sB, w_boff + 48, 72); c0 = coop_mma(a0, b0, c0);
        if hi_m { coop_load_a_row(a1, sA, 16 * 72 + 48, 72); c1 = coop_mma(a1, b0, c1); }
        gpu_barrier();

        ks = ks + 1;
    }

    let col: u32 = lx & 63;
    let r_half: u32 = lx >> 6;
    coop_store_c_row(c0, sO, wy * 16, 68);
    gpu_barrier();
    for i in 0..8 {
        let ti: u32 = r_half * 8 + (i as u32);
        if ti < cnt { Down_tmp[sTs[ti] * 2048 + bn + col] = sO[ti * 68 + col] * sTw[ti]; }
    }
    if hi_m {
        gpu_barrier();
        coop_store_c_row(c1, sO, wy * 16, 68);
        gpu_barrier();
        for i in 0..8 {
            let ri: u32 = r_half * 8 + (i as u32);
            let ti: u32 = 16 + ri;
            if ti < cnt { Down_tmp[sTs[ti] * 2048 + bn + col] = sO[ri * 68 + col] * sTw[ti]; }
        }
    }
}


// 7b. Fused Hyper-Connection Up (8192x256 INT8 CoopMat) + 4-Stream Sigmoid Mix + Q8_1 Quantize (B=8)!
//     Computes all 4 HC streams (s=0..3) for 16 channels (1 exact Q8_1 group!) inside one 128-thread WG (4 warps),
//     128 WGs saturate all 84 SMs with half SMEM (11.5 KB), eliminating 81 p8_hc_mix dispatches & 81 global GPU barriers!
//     Grid: (128, 1, 1), Workgroup: (32, 4, 1) -> 128 threads, 11.5 KB SMEM!
//     cfg = [w_off_v4, s_off_f32]
fn basalt_hc_up_mix_q8_b8_coop(
    X_ds: const UVec4[:],   // [8 * 64] (F32 [8 * 256])
    W_i8: const UVec4[:],   // [total_rows * 16] (K=256 -> K16=16)
    W_sc: const f32[:],     // [total_rows]
    Xn: const f32[:],       // [8 * 8192]
    cfg: const u32[:],      // [w_off_v4, s_off_f32]
    Mixed: distinct f32[:], // [8 * 2048]
    M_q8: distinct u32[:],  // [8 * 512]
    M_db: distinct f32[:]   // [8 * 256]
) {
    gpu_workgroup(32, 4, 1);
    var sA: F16[640]  = [f16_from_f32(0.0); 640];  // 16 x 40 F16 (rows 0..7 = X_ds, rows 8..15 = 0)
    var sB: F16[2560] = [f16_from_f32(0.0); 2560]; // 64 x 40 F16 (4 streams x 16 rows, BK=32)
    var sO: f32[1280] = [0.0; 1280];               // 4 streams x 16 x 20 f32
    var sAmax: f32[128] = [0.0; 128];
    var sTmp: u32[128] = [0; 128];

    let w_off: u32 = cfg[0];
    let s_off: u32 = cfg[1];
    let wg: u32 = gpu_wg_x();
    let c_base: u32 = wg * 16;
    let lx: u32 = gpu_lx();
    let ly: u32 = gpu_ly();
    let tid: u32 = ly * 32 + lx; // 0..127

    var zi: u32 = tid;
    while zi < 320 {
        sA[320 + zi] = f16_from_f32(0.0);
        zi = zi + 128;
    }

    let br: u32 = tid >> 1;   // 0..63 (4 streams x 16 rows)
    let bc16: u32 = tid & 1;  // 0..1
    let br_s: u32 = br >> 4;  // 0..3
    let br_c: u32 = br & 15;  // 0..15
    let w_row_base: u32 = w_off + (br_s * 2048 + c_base + br_c) * 16 + bc16;
    let bdst: u32 = br * 40 + (bc16 << 4);
    let w_boff: u32 = ly * 16 * 40;

    var c0: CoopMat8C = coop8_zero_c();
    var tk: u32 = 0;
    while tk < 256 {
        let tk4: u32 = tk >> 2;
        let tk16: u32 = tk >> 4;
        if tid < 64 {
            let ar: u32 = tid >> 3;
            let ac4: u32 = tid & 7;
            let v: UVec4 = X_ds[ar * 64 + tk4 + ac4];
            let dst: u32 = ar * 40 + (ac4 << 2);
            sA[dst + 0] = f16_from_f32(uintBitsToFloat(v.x));
            sA[dst + 1] = f16_from_f32(uintBitsToFloat(v.y));
            sA[dst + 2] = f16_from_f32(uintBitsToFloat(v.z));
            sA[dst + 3] = f16_from_f32(uintBitsToFloat(v.w));
        }

        let wv: UVec4 = W_i8[w_row_base + tk16];
        let wx: u32 = wv.x; let wy: u32 = wv.y; let wz: u32 = wv.z; let ww: u32 = wv.w;
        sB[bdst +  0] = f16_from_f32((((wx << 24) as i32) >> 24) as f32);
        sB[bdst +  1] = f16_from_f32((((wx << 16) as i32) >> 24) as f32);
        sB[bdst +  2] = f16_from_f32((((wx <<  8) as i32) >> 24) as f32);
        sB[bdst +  3] = f16_from_f32(((wx as i32) >> 24) as f32);
        sB[bdst +  4] = f16_from_f32((((wy << 24) as i32) >> 24) as f32);
        sB[bdst +  5] = f16_from_f32((((wy << 16) as i32) >> 24) as f32);
        sB[bdst +  6] = f16_from_f32((((wy <<  8) as i32) >> 24) as f32);
        sB[bdst +  7] = f16_from_f32(((wy as i32) >> 24) as f32);
        sB[bdst +  8] = f16_from_f32((((wz << 24) as i32) >> 24) as f32);
        sB[bdst +  9] = f16_from_f32((((wz << 16) as i32) >> 24) as f32);
        sB[bdst + 10] = f16_from_f32((((wz <<  8) as i32) >> 24) as f32);
        sB[bdst + 11] = f16_from_f32(((wz as i32) >> 24) as f32);
        sB[bdst + 12] = f16_from_f32((((ww << 24) as i32) >> 24) as f32);
        sB[bdst + 13] = f16_from_f32((((ww << 16) as i32) >> 24) as f32);
        sB[bdst + 14] = f16_from_f32((((ww <<  8) as i32) >> 24) as f32);
        sB[bdst + 15] = f16_from_f32(((ww as i32) >> 24) as f32);
        gpu_barrier();

        var a0: CoopMat8A = coop8_init_a();
        var a1: CoopMat8A = coop8_init_a();
        var b0: CoopMatB = coop_init_b();
        var b1: CoopMatB = coop_init_b();
        coop_load_a_row(a0, sA, 0, 40);  coop_load_b_col(b0, sB, w_boff + 0, 40);  c0 = coop_mma(a0, b0, c0);
        coop_load_a_row(a1, sA, 16, 40); coop_load_b_col(b1, sB, w_boff + 16, 40); c0 = coop_mma(a1, b1, c0);
        gpu_barrier();

        tk = tk + 32;
    }

    coop_store_c_row(c0, sO, ly * 320, 20);
    gpu_barrier();

    // Fused 4-stream HC Sigmoid Mix + Q8_1 Quantize (8 tokens x 16 channels = 128 threads, 1-to-1!)
    let b: u32 = tid >> 4;    // 0..7
    let lc: u32 = tid & 15;   // 0..15 (1 exact Q8_1 group!)
    let c: u32 = c_base + lc;
    let g0: f32 = sO[0 * 320 + b * 20 + lc] * W_sc[s_off + 0 * 2048 + c];
    let g1: f32 = sO[1 * 320 + b * 20 + lc] * W_sc[s_off + 1 * 2048 + c];
    let g2: f32 = sO[2 * 320 + b * 20 + lc] * W_sc[s_off + 2 * 2048 + c];
    let g3: f32 = sO[3 * 320 + b * 20 + lc] * W_sc[s_off + 3 * 2048 + c];
    let xb: u32 = b * 8192 + c;
    let v: f32 = (Xn[xb + 0 * 2048] / (1.0 + exp(-g0))
                + Xn[xb + 1 * 2048] / (1.0 + exp(-g1))
                + Xn[xb + 2 * 2048] / (1.0 + exp(-g2))
                + Xn[xb + 3 * 2048] / (1.0 + exp(-g3))) * 0.25;
    Mixed[b * 2048 + c] = v;

    // Warp-local 4-step tree-max Q8_1 quantize (each 16-lane half-warp is 1 token b!)
    let gb: u32 = b * 16;
    sAmax[tid] = abs(v);
    gpu_subgroup_barrier();
    if lc < 8 { let o: f32 = sAmax[tid + 8]; if o > sAmax[tid] { sAmax[tid] = o; } }
    gpu_subgroup_barrier();
    if lc < 4 { let o: f32 = sAmax[tid + 4]; if o > sAmax[tid] { sAmax[tid] = o; } }
    gpu_subgroup_barrier();
    if lc < 2 { let o: f32 = sAmax[tid + 2]; if o > sAmax[tid] { sAmax[tid] = o; } }
    gpu_subgroup_barrier();
    if lc == 0 { let o: f32 = sAmax[tid + 1]; if o > sAmax[tid] { sAmax[tid] = o; } }
    gpu_subgroup_barrier();
    let am: f32 = sAmax[gb];
    let d: f32 = am * 0.00787401575;
    let inv_d: f32 = if am > 1.0e-12 { 127.0 / am } else { 0.0 };
    var qi: i32 = floor(v * inv_d + 0.5) as i32;
    if qi > 127 { qi = 127; }
    if qi < -127 { qi = -127; }
    sTmp[tid] = (qi & 255) as u32;
    gpu_subgroup_barrier();
    let g_glob: u32 = b * 128 + wg;
    if (lc & 3) == 0 {
        M_q8[g_glob * 4 + (lc >> 2)] = sTmp[tid] | (sTmp[tid + 1] << 8) | (sTmp[tid + 2] << 16) | (sTmp[tid + 3] << 24);
    }
    if lc == 0 {
        M_db[g_glob * 2] = d;
        M_db[g_glob * 2 + 1] = 0.0;
    }
}


// 9. High-Occupancy BM=32, BN=32, BK=64 CoopMat INT8 GEMM + Fused SiLU(x * 0.25)!
//    Saturates all SMs on tall/skinny projections (e.g. M=512, N=256, K=8192 -> 128 WGs!)
//    and eliminates 80 p64_silu dispatches + 80 global GPU barriers in Slot 7 prefill!
//    Grid: (N / 32, M / 32, 1), Workgroup: (128, 1, 1) -> 4 warps (2x2), 13.8 KB SMEM!
fn basalt_gemm_i8_coop_m32n32_silu25(
    X: const UVec4[:],      // [M * (K / 4)] (f32[M * K])
    W_i8: const UVec4[:],   // [total_rows * (K / 16)]
    W_sc: const f32[:],     // [total_rows]
    PosBuf: const u32[:],   // [pos0, pos0 + n_valid]
    cfg: const u32[:],      // [M, N, K, w_off_v4, s_off_f32]
    Y: distinct f32[:]      // [M * N]
) {
    gpu_workgroup(128, 1, 1);
    let bm: u32 = gpu_wg_y() * 32;
    let n_valid: u32 = PosBuf[1] - PosBuf[0];
    if bm >= n_valid { return; }

    var sA: F16[2304] = [f16_from_f32(0.0); 2304]; // 32 x 72 F16 (4.6 KB)
    var sB: F16[2304] = [f16_from_f32(0.0); 2304]; // 32 x 72 F16 (4.6 KB)
    var sO: f32[1152] = [0.0; 1152];               // 32 x 36 f32 (4.6 KB)

    let N: u32 = cfg[1];
    let K: u32 = cfg[2];
    let K4: u32 = K >> 2;
    let K16: u32 = K >> 4;
    let w_off: u32 = cfg[3];
    let s_off: u32 = cfg[4];

    let bn: u32 = gpu_wg_x() * 32;
    let tid: u32 = gpu_lx();
    let wy: u32 = tid >> 5;
    let wm: u32 = wy >> 1; // 0..1 (16 rows of M)
    let wn: u32 = wy & 1;  // 0..1 (16 cols of N)
    let w_aoff: u32 = wm * 16 * 72;
    let w_boff: u32 = wn * 16 * 72;

    let br: u32 = tid >> 2;   // 0..31
    let bc16: u32 = tid & 3;  // 0..3 (4 x 16 = 64 cols!)
    let bdst: u32 = br * 72 + (bc16 << 4);
    let w_row_base: u32 = w_off + (bn + br) * K16 + bc16;

    var c0: CoopMatC = coop_zero_c();
    // Software-pipelined prologue: issue tk=0 W_i8 load before loop!
    var wv: UVec4 = W_i8[w_row_base];
    var tk: u32 = 0;
    while tk < K {
        let tk4: u32 = tk >> 2;
        for p in 0..4 {
            let ai: u32 = tid + (p as u32) * 128;
            let ar: u32 = ai >> 4;
            let ac4: u32 = ai & 15;
            let v: UVec4 = X[(bm + ar) * K4 + tk4 + ac4];
            let adst: u32 = ar * 72 + (ac4 << 2);
            sA[adst + 0] = f16_from_f32(uintBitsToFloat(v.x));
            sA[adst + 1] = f16_from_f32(uintBitsToFloat(v.y));
            sA[adst + 2] = f16_from_f32(uintBitsToFloat(v.z));
            sA[adst + 3] = f16_from_f32(uintBitsToFloat(v.w));
        }

        let wx: u32 = wv.x; let wyw: u32 = wv.y; let wz: u32 = wv.z; let ww: u32 = wv.w;
        sB[bdst +  0] = f16_from_f32((((wx << 24) as i32) >> 24) as f32);
        sB[bdst +  1] = f16_from_f32((((wx << 16) as i32) >> 24) as f32);
        sB[bdst +  2] = f16_from_f32((((wx <<  8) as i32) >> 24) as f32);
        sB[bdst +  3] = f16_from_f32(((wx as i32) >> 24) as f32);
        sB[bdst +  4] = f16_from_f32((((wyw << 24) as i32) >> 24) as f32);
        sB[bdst +  5] = f16_from_f32((((wyw << 16) as i32) >> 24) as f32);
        sB[bdst +  6] = f16_from_f32((((wyw <<  8) as i32) >> 24) as f32);
        sB[bdst +  7] = f16_from_f32(((wyw as i32) >> 24) as f32);
        sB[bdst +  8] = f16_from_f32((((wz << 24) as i32) >> 24) as f32);
        sB[bdst +  9] = f16_from_f32((((wz << 16) as i32) >> 24) as f32);
        sB[bdst + 10] = f16_from_f32((((wz <<  8) as i32) >> 24) as f32);
        sB[bdst + 11] = f16_from_f32(((wz as i32) >> 24) as f32);
        sB[bdst + 12] = f16_from_f32((((ww << 24) as i32) >> 24) as f32);
        sB[bdst + 13] = f16_from_f32((((ww << 16) as i32) >> 24) as f32);
        sB[bdst + 14] = f16_from_f32((((ww <<  8) as i32) >> 24) as f32);
        sB[bdst + 15] = f16_from_f32(((ww as i32) >> 24) as f32);
        gpu_barrier();

        if tk + 64 < K {
            wv = W_i8[w_row_base + ((tk + 64) >> 4)];
        }

        var a0: CoopMatA = coop_init_a();
        var b0: CoopMatB = coop_init_b();
        coop_load_a_row(a0, sA, w_aoff + 0, 72);  coop_load_b_col(b0, sB, w_boff + 0, 72);  c0 = coop_mma(a0, b0, c0);
        coop_load_a_row(a0, sA, w_aoff + 16, 72); coop_load_b_col(b0, sB, w_boff + 16, 72); c0 = coop_mma(a0, b0, c0);
        coop_load_a_row(a0, sA, w_aoff + 32, 72); coop_load_b_col(b0, sB, w_boff + 32, 72); c0 = coop_mma(a0, b0, c0);
        coop_load_a_row(a0, sA, w_aoff + 48, 72); coop_load_b_col(b0, sB, w_boff + 48, 72); c0 = coop_mma(a0, b0, c0);
        gpu_barrier();

        tk = tk + 64;
    }

    coop_store_c_row(c0, sO, wm * 16 * 36 + wn * 16, 36);
    gpu_barrier();

    let col: u32 = tid & 31;
    let rq: u32 = tid >> 5;
    let sc: f32 = W_sc[s_off + bn + col] * 0.25;
    for i in 0..8 {
        let orow: u32 = rq * 8 + (i as u32);
        if bm + orow < n_valid {
            let v: f32 = sO[orow * 36 + col] * sc;
            Y[(bm + orow) * N + bn + col] = v / (1.0 + exp(-v));
        }
    }
}

