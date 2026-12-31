// llama.goose: Native Blackwell FP4 (cvt.rn.f16x2.e2m1x2 + hfma2) B=8 MoE Kernels for Inkling 2 Mini.
// 100% pure Goose -> compiled via `goose-antt compile-gpu --target cuda` to sm_120a PTX!

fn fp4_act(g: f32, u: f32) -> f32 {
    let gc: f32 = if g > 40.0 { 10.0 } else if g < -40.0 { -10.0 } else { g * 0.25 };
    let eg: f32 = exp(2.0 * gc);
    let tg: f32 = (eg - 1.0) / (eg + 1.0);
    let uc: f32 = if u > 250.0 { 10.0 } else if u < -250.0 { -10.0 } else { u * 0.04 };
    let eu: f32 = exp(2.0 * uc);
    let tu: f32 = (eu - 1.0) / (eu + 1.0);
    return ((4.0 * tg) / (1.0 + exp(-g))) * (25.0 * tu);
}

// Pack X_f32[8 * 2304] -> X_f16[8 * 288 UVec4] (split-half nibble layout: low=0..7, high=8..15)
// Dispatch: (1, 8, 1); wg_x = 288
fn ink2_pack_f16_b8(
    X: const f32[:],        // [8 * 2304]
    X_f16: UVec4[:]         // [8 * 288]
) {
    gpu_workgroup(288, 1, 1);
    let u4: u32 = gpu_lx();
    let b: u32 = gpu_wg_y();
    let g16: u32 = u4 >> 1;
    let hi: u32 = (u4 & 1) * 4;
    let base: u32 = b * 2304 + g16 * 16 + hi;
    let p0: u32 = gpu_pack_f16(X[base + 0], X[base + 8]);
    let p1: u32 = gpu_pack_f16(X[base + 1], X[base + 9]);
    let p2: u32 = gpu_pack_f16(X[base + 2], X[base + 10]);
    let p3: u32 = gpu_pack_f16(X[base + 3], X[base + 11]);
    X_f16[b * 288 + u4] = uvec4(p0, p1, p2, p3);
}

// Fused Softcapped SwiGLU + Pack GU_out[2 * 64 * 1152] -> Mid_f16[64 * 144 UVec4]
// Dispatch: (1, 64, 1); wg_x = 144
fn ink2_pack_mid_f16_b8(
    GU: const f32[:],       // [2 * 64 * 1152] (Gate=[0..], Up=[64*1152..])
    Mid_f16: UVec4[:]       // [64 * 144]
) {
    gpu_workgroup(144, 1, 1);
    let u4: u32 = gpu_lx();
    let bk: u32 = gpu_wg_y();
    let g16: u32 = u4 >> 1;
    let hi: u32 = (u4 & 1) * 4;
    let gb: u32 = bk * 1152 + g16 * 16 + hi;
    let ub: u32 = 73728 + gb;
    let p0: u32 = gpu_pack_f16(fp4_act(GU[gb + 0], GU[ub + 0]), fp4_act(GU[gb + 8], GU[ub + 8]));
    let p1: u32 = gpu_pack_f16(fp4_act(GU[gb + 1], GU[ub + 1]), fp4_act(GU[gb + 9], GU[ub + 9]));
    let p2: u32 = gpu_pack_f16(fp4_act(GU[gb + 2], GU[ub + 2]), fp4_act(GU[gb + 10], GU[ub + 10]));
    let p3: u32 = gpu_pack_f16(fp4_act(GU[gb + 3], GU[ub + 3]), fp4_act(GU[gb + 11], GU[ub + 11]));
    Mid_f16[bk * 144 + u4] = uvec4(p0, p1, p2, p3);
}

// Native Blackwell FP4 Gate+Up MoE (B=8):
//   - wg_z = 0 (Gate) and wg_z = 1 (Up) run in PARALLEL across all SMs (36,864 blocks!)
//   - Single pass, 1 barrier, ~1,200 SASS instructions (100% L1 I-cache resident!)
//   - Dispatch: (288, 64, 2); wg_x = 128
fn ink2_moe_fp4_gu_b8(
    X_f16: const UVec4[:],   // [8 * 288]
    Uniq_n: const u32[:],    // [1]
    Uniq_eid: const u32[:],  // [64]
    Uniq_cnt: const u32[:],  // [64]
    Uniq_bk: const u32[:],   // [64 * 8]
    SlotMap: const u32[:],
    Exp0: const UVec4[:], Exp1: const UVec4[:], Exp2: const UVec4[:], Exp3: const UVec4[:],
    Exp4: const UVec4[:], Exp5: const UVec4[:],
    Ue4m3: const f32[:],
    cfg: const u32[:],       // [layer]
    GU_out: f32[:]           // [2 * 64 * 1152]
) {
    gpu_workgroup(128, 1, 1);
    let u: u32 = gpu_wg_y();
    if u >= Uniq_n[0] { return; }

    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let wg_x: u32 = gpu_wg_x();
    let is_up: u32 = gpu_wg_z();
    let row: u32 = wg_x * 4 + wy;

    var sU8: f32[256] = [0.0; 256];
    var sRow: u32[1296] = [0; 1296]; // 4 warps x 324 u32 = 5,184 B
    var sBk: u32[8] = [0; 8];

    sU8[lx] = Ue4m3[lx]; sU8[lx + 128] = Ue4m3[lx + 128];
    let cnt: u32 = Uniq_cnt[u];
    if lx < 8 { sBk[lx] = if lx < cnt { Uniq_bk[u * 8 + lx] } else { 0 }; }

    let l: u32 = cfg[0];
    let eid: u32 = Uniq_eid[u];
    let sm: u32 = SlotMap[l * 128 + eid];
    let bank: u32 = sm >> 16;
    let lslot: u32 = sm & 65535;
    let eb4: u32 = lslot * 279937;
    let base4: u32 = eb4 + is_up * 93312 + wg_x * 324;

    var tv: UVec4 = Exp0[0];
    var v0: UVec4 = tv; var v1: UVec4 = tv; var v2: UVec4 = tv;
    if bank == 0 { tv = Exp0[eb4 + 279936]; v0 = Exp0[base4 + lx]; v1 = Exp0[base4 + 128 + lx]; if lx < 68 { v2 = Exp0[base4 + 256 + lx]; } }
    else if bank == 1 { tv = Exp1[eb4 + 279936]; v0 = Exp1[base4 + lx]; v1 = Exp1[base4 + 128 + lx]; if lx < 68 { v2 = Exp1[base4 + 256 + lx]; } }
    else if bank == 2 { tv = Exp2[eb4 + 279936]; v0 = Exp2[base4 + lx]; v1 = Exp2[base4 + 128 + lx]; if lx < 68 { v2 = Exp2[base4 + 256 + lx]; } }
    else if bank == 3 { tv = Exp3[eb4 + 279936]; v0 = Exp3[base4 + lx]; v1 = Exp3[base4 + 128 + lx]; if lx < 68 { v2 = Exp3[base4 + 256 + lx]; } }
    else if bank == 4 { tv = Exp4[eb4 + 279936]; v0 = Exp4[base4 + lx]; v1 = Exp4[base4 + 128 + lx]; if lx < 68 { v2 = Exp4[base4 + 256 + lx]; } }
    else { tv = Exp5[eb4 + 279936]; v0 = Exp5[base4 + lx]; v1 = Exp5[base4 + 128 + lx]; if lx < 68 { v2 = Exp5[base4 + 256 + lx]; } }
    let sc: f32 = if is_up == 0 { uintBitsToFloat(tv.x) } else { uintBitsToFloat(tv.y) };

    let o0: u32 = lx * 4;
    sRow[o0] = v0.x; sRow[o0 + 1] = v0.y; sRow[o0 + 2] = v0.z; sRow[o0 + 3] = v0.w;
    let o1: u32 = 512 + lx * 4;
    sRow[o1] = v1.x; sRow[o1 + 1] = v1.y; sRow[o1 + 2] = v1.z; sRow[o1 + 3] = v1.w;
    if lx < 68 {
        let o2: u32 = 1024 + lx * 4;
        sRow[o2] = v2.x; sRow[o2 + 1] = v2.y; sRow[o2 + 2] = v2.z; sRow[o2 + 3] = v2.w;
    }
    gpu_barrier();
    let w_sm: u32 = wy * 324;

    let b0: u32 = (sBk[0] >> 3) * 288; let b1: u32 = (sBk[1] >> 3) * 288;
    let b2: u32 = (sBk[2] >> 3) * 288; let b3: u32 = (sBk[3] >> 3) * 288;
    let b4: u32 = (sBk[4] >> 3) * 288; let b5: u32 = (sBk[5] >> 3) * 288;
    let b6: u32 = (sBk[6] >> 3) * 288; let b7: u32 = (sBk[7] >> 3) * 288;

    var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
    var a4: f32 = 0.0; var a5: f32 = 0.0; var a6: f32 = 0.0; var a7: f32 = 0.0;
    var g16: u32 = lane;
    while g16 < 144 {
        let sb: u32 = g16 >> 2;
        let sub: u32 = g16 & 3;
        let gb: u32 = w_sm + sb * 9;
        let gd: u32 = sRow[gb];
        let q0: u32 = sRow[gb + 1 + sub * 2]; let q1: u32 = sRow[gb + 2 + sub * 2];
        let h0: u32 = gpu_e2m1x2(q0 & 255);
        let h1: u32 = gpu_e2m1x2((q0 >> 8) & 255);
        let h2: u32 = gpu_e2m1x2((q0 >> 16) & 255);
        let h3: u32 = gpu_e2m1x2(q0 >> 24);
        let h4: u32 = gpu_e2m1x2(q1 & 255);
        let h5: u32 = gpu_e2m1x2((q1 >> 8) & 255);
        let h6: u32 = gpu_e2m1x2((q1 >> 16) & 255);
        let h7: u32 = gpu_e2m1x2(q1 >> 24);
        let ws: f32 = sU8[(gd >> (sub * 8)) & 255];
        let g2: u32 = g16 * 2;
        let x0a: UVec4 = X_f16[b0 + g2]; let x0b: UVec4 = X_f16[b0 + g2 + 1];
        var p: u32 = gpu_hfma2(h0, x0a.x, 0); p = gpu_hfma2(h1, x0a.y, p); p = gpu_hfma2(h2, x0a.z, p); p = gpu_hfma2(h3, x0a.w, p);
        p = gpu_hfma2(h4, x0b.x, p); p = gpu_hfma2(h5, x0b.y, p); p = gpu_hfma2(h6, x0b.z, p); p = gpu_hfma2(h7, x0b.w, p);
        a0 = a0 + gpu_h2sum(p) * ws;
        if cnt > 1 { let xa: UVec4 = X_f16[b1 + g2]; let xb: UVec4 = X_f16[b1 + g2 + 1]; var q: u32 = gpu_hfma2(h0, xa.x, 0); q = gpu_hfma2(h1, xa.y, q); q = gpu_hfma2(h2, xa.z, q); q = gpu_hfma2(h3, xa.w, q); q = gpu_hfma2(h4, xb.x, q); q = gpu_hfma2(h5, xb.y, q); q = gpu_hfma2(h6, xb.z, q); q = gpu_hfma2(h7, xb.w, q); a1 = a1 + gpu_h2sum(q) * ws; }
        if cnt > 2 { let xa: UVec4 = X_f16[b2 + g2]; let xb: UVec4 = X_f16[b2 + g2 + 1]; var q: u32 = gpu_hfma2(h0, xa.x, 0); q = gpu_hfma2(h1, xa.y, q); q = gpu_hfma2(h2, xa.z, q); q = gpu_hfma2(h3, xa.w, q); q = gpu_hfma2(h4, xb.x, q); q = gpu_hfma2(h5, xb.y, q); q = gpu_hfma2(h6, xb.z, q); q = gpu_hfma2(h7, xb.w, q); a2 = a2 + gpu_h2sum(q) * ws; }
        if cnt > 3 { let xa: UVec4 = X_f16[b3 + g2]; let xb: UVec4 = X_f16[b3 + g2 + 1]; var q: u32 = gpu_hfma2(h0, xa.x, 0); q = gpu_hfma2(h1, xa.y, q); q = gpu_hfma2(h2, xa.z, q); q = gpu_hfma2(h3, xa.w, q); q = gpu_hfma2(h4, xb.x, q); q = gpu_hfma2(h5, xb.y, q); q = gpu_hfma2(h6, xb.z, q); q = gpu_hfma2(h7, xb.w, q); a3 = a3 + gpu_h2sum(q) * ws; }
        if cnt > 4 { let xa: UVec4 = X_f16[b4 + g2]; let xb: UVec4 = X_f16[b4 + g2 + 1]; var q: u32 = gpu_hfma2(h0, xa.x, 0); q = gpu_hfma2(h1, xa.y, q); q = gpu_hfma2(h2, xa.z, q); q = gpu_hfma2(h3, xa.w, q); q = gpu_hfma2(h4, xb.x, q); q = gpu_hfma2(h5, xb.y, q); q = gpu_hfma2(h6, xb.z, q); q = gpu_hfma2(h7, xb.w, q); a4 = a4 + gpu_h2sum(q) * ws; }
        if cnt > 5 { let xa: UVec4 = X_f16[b5 + g2]; let xb: UVec4 = X_f16[b5 + g2 + 1]; var q: u32 = gpu_hfma2(h0, xa.x, 0); q = gpu_hfma2(h1, xa.y, q); q = gpu_hfma2(h2, xa.z, q); q = gpu_hfma2(h3, xa.w, q); q = gpu_hfma2(h4, xb.x, q); q = gpu_hfma2(h5, xb.y, q); q = gpu_hfma2(h6, xb.z, q); q = gpu_hfma2(h7, xb.w, q); a5 = a5 + gpu_h2sum(q) * ws; }
        if cnt > 6 { let xa: UVec4 = X_f16[b6 + g2]; let xb: UVec4 = X_f16[b6 + g2 + 1]; var q: u32 = gpu_hfma2(h0, xa.x, 0); q = gpu_hfma2(h1, xa.y, q); q = gpu_hfma2(h2, xa.z, q); q = gpu_hfma2(h3, xa.w, q); q = gpu_hfma2(h4, xb.x, q); q = gpu_hfma2(h5, xb.y, q); q = gpu_hfma2(h6, xb.z, q); q = gpu_hfma2(h7, xb.w, q); a6 = a6 + gpu_h2sum(q) * ws; }
        if cnt > 7 { let xa: UVec4 = X_f16[b7 + g2]; let xb: UVec4 = X_f16[b7 + g2 + 1]; var q: u32 = gpu_hfma2(h0, xa.x, 0); q = gpu_hfma2(h1, xa.y, q); q = gpu_hfma2(h2, xa.z, q); q = gpu_hfma2(h3, xa.w, q); q = gpu_hfma2(h4, xb.x, q); q = gpu_hfma2(h5, xb.y, q); q = gpu_hfma2(h6, xb.z, q); q = gpu_hfma2(h7, xb.w, q); a7 = a7 + gpu_h2sum(q) * ws; }
        g16 = g16 + 32;
    }
    a0 = gpu_subgroup_add(a0) * sc;
    if cnt > 1 { a1 = gpu_subgroup_add(a1) * sc; }
    if cnt > 2 { a2 = gpu_subgroup_add(a2) * sc; }
    if cnt > 3 { a3 = gpu_subgroup_add(a3) * sc; }
    if cnt > 4 { a4 = gpu_subgroup_add(a4) * sc; }
    if cnt > 5 { a5 = gpu_subgroup_add(a5) * sc; }
    if cnt > 6 { a6 = gpu_subgroup_add(a6) * sc; }
    if cnt > 7 { a7 = gpu_subgroup_add(a7) * sc; }

    let out_off: u32 = is_up * 73728;
    if lane == 0 {
        GU_out[out_off + sBk[0] * 1152 + row] = a0;
        if cnt > 1 { GU_out[out_off + sBk[1] * 1152 + row] = a1; }
        if cnt > 2 { GU_out[out_off + sBk[2] * 1152 + row] = a2; }
        if cnt > 3 { GU_out[out_off + sBk[3] * 1152 + row] = a3; }
        if cnt > 4 { GU_out[out_off + sBk[4] * 1152 + row] = a4; }
        if cnt > 5 { GU_out[out_off + sBk[5] * 1152 + row] = a5; }
        if cnt > 6 { GU_out[out_off + sBk[6] * 1152 + row] = a6; }
        if cnt > 7 { GU_out[out_off + sBk[7] * 1152 + row] = a7; }
    }
}

// Native Blackwell FP4 Down MoE (B=8):
//   Dispatch: (576, 64, 1); wg_x = 128
fn ink2_moe_fp4_dn_b8(
    Mid_f16: const UVec4[:], // [64 * 144]
    Top_w: const f32[:],     // [64]
    Uniq_n: const u32[:],    // [1]
    Uniq_eid: const u32[:],  // [64]
    Uniq_cnt: const u32[:],  // [64]
    Uniq_bk: const u32[:],   // [64 * 8]
    SlotMap: const u32[:],
    Exp0: const UVec4[:], Exp1: const UVec4[:], Exp2: const UVec4[:], Exp3: const UVec4[:],
    Exp4: const UVec4[:], Exp5: const UVec4[:],
    Ue4m3: const f32[:],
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
    var sRow: u32[648] = [0; 648];
    var sBk: u32[8] = [0; 8];

    sU8[lx] = Ue4m3[lx]; sU8[lx + 128] = Ue4m3[lx + 128];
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
    let sd: f32 = uintBitsToFloat(tv.z);

    let o0: u32 = lx * 4;
    sRow[o0] = v0.x; sRow[o0 + 1] = v0.y; sRow[o0 + 2] = v0.z; sRow[o0 + 3] = v0.w;
    if lx < 34 {
        let o1: u32 = 512 + lx * 4;
        sRow[o1] = v1.x; sRow[o1 + 1] = v1.y; sRow[o1 + 2] = v1.z; sRow[o1 + 3] = v1.w;
    }
    gpu_barrier();
    let w_sm: u32 = wy * 162;

    let m0: u32 = sBk[0] * 144; let m1: u32 = sBk[1] * 144;
    let m2: u32 = sBk[2] * 144; let m3: u32 = sBk[3] * 144;
    let m4: u32 = sBk[4] * 144; let m5: u32 = sBk[5] * 144;
    let m6: u32 = sBk[6] * 144; let m7: u32 = sBk[7] * 144;

    var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
    var a4: f32 = 0.0; var a5: f32 = 0.0; var a6: f32 = 0.0; var a7: f32 = 0.0;
    var g16: u32 = lane;
    while g16 < 72 {
        let sb: u32 = g16 >> 2;
        let sub: u32 = g16 & 3;
        let db: u32 = w_sm + sb * 9;
        let dd: u32 = sRow[db];
        let q0: u32 = sRow[db + 1 + sub * 2]; let q1: u32 = sRow[db + 2 + sub * 2];
        let h0: u32 = gpu_e2m1x2(q0 & 255);
        let h1: u32 = gpu_e2m1x2((q0 >> 8) & 255);
        let h2: u32 = gpu_e2m1x2((q0 >> 16) & 255);
        let h3: u32 = gpu_e2m1x2(q0 >> 24);
        let h4: u32 = gpu_e2m1x2(q1 & 255);
        let h5: u32 = gpu_e2m1x2((q1 >> 8) & 255);
        let h6: u32 = gpu_e2m1x2((q1 >> 16) & 255);
        let h7: u32 = gpu_e2m1x2(q1 >> 24);
        let ws: f32 = sU8[(dd >> (sub * 8)) & 255];
        let g2: u32 = g16 * 2;
        let x0a: UVec4 = Mid_f16[m0 + g2]; let x0b: UVec4 = Mid_f16[m0 + g2 + 1];
        var p: u32 = gpu_hfma2(h0, x0a.x, 0); p = gpu_hfma2(h1, x0a.y, p); p = gpu_hfma2(h2, x0a.z, p); p = gpu_hfma2(h3, x0a.w, p);
        p = gpu_hfma2(h4, x0b.x, p); p = gpu_hfma2(h5, x0b.y, p); p = gpu_hfma2(h6, x0b.z, p); p = gpu_hfma2(h7, x0b.w, p);
        a0 = a0 + gpu_h2sum(p) * ws;
        if cnt > 1 { let xa: UVec4 = Mid_f16[m1 + g2]; let xb: UVec4 = Mid_f16[m1 + g2 + 1]; var q: u32 = gpu_hfma2(h0, xa.x, 0); q = gpu_hfma2(h1, xa.y, q); q = gpu_hfma2(h2, xa.z, q); q = gpu_hfma2(h3, xa.w, q); q = gpu_hfma2(h4, xb.x, q); q = gpu_hfma2(h5, xb.y, q); q = gpu_hfma2(h6, xb.z, q); q = gpu_hfma2(h7, xb.w, q); a1 = a1 + gpu_h2sum(q) * ws; }
        if cnt > 2 { let xa: UVec4 = Mid_f16[m2 + g2]; let xb: UVec4 = Mid_f16[m2 + g2 + 1]; var q: u32 = gpu_hfma2(h0, xa.x, 0); q = gpu_hfma2(h1, xa.y, q); q = gpu_hfma2(h2, xa.z, q); q = gpu_hfma2(h3, xa.w, q); q = gpu_hfma2(h4, xb.x, q); q = gpu_hfma2(h5, xb.y, q); q = gpu_hfma2(h6, xb.z, q); q = gpu_hfma2(h7, xb.w, q); a2 = a2 + gpu_h2sum(q) * ws; }
        if cnt > 3 { let xa: UVec4 = Mid_f16[m3 + g2]; let xb: UVec4 = Mid_f16[m3 + g2 + 1]; var q: u32 = gpu_hfma2(h0, xa.x, 0); q = gpu_hfma2(h1, xa.y, q); q = gpu_hfma2(h2, xa.z, q); q = gpu_hfma2(h3, xa.w, q); q = gpu_hfma2(h4, xb.x, q); q = gpu_hfma2(h5, xb.y, q); q = gpu_hfma2(h6, xb.z, q); q = gpu_hfma2(h7, xb.w, q); a3 = a3 + gpu_h2sum(q) * ws; }
        if cnt > 4 { let xa: UVec4 = Mid_f16[m4 + g2]; let xb: UVec4 = Mid_f16[m4 + g2 + 1]; var q: u32 = gpu_hfma2(h0, xa.x, 0); q = gpu_hfma2(h1, xa.y, q); q = gpu_hfma2(h2, xa.z, q); q = gpu_hfma2(h3, xa.w, q); q = gpu_hfma2(h4, xb.x, q); q = gpu_hfma2(h5, xb.y, q); q = gpu_hfma2(h6, xb.z, q); q = gpu_hfma2(h7, xb.w, q); a4 = a4 + gpu_h2sum(q) * ws; }
        if cnt > 5 { let xa: UVec4 = Mid_f16[m5 + g2]; let xb: UVec4 = Mid_f16[m5 + g2 + 1]; var q: u32 = gpu_hfma2(h0, xa.x, 0); q = gpu_hfma2(h1, xa.y, q); q = gpu_hfma2(h2, xa.z, q); q = gpu_hfma2(h3, xa.w, q); q = gpu_hfma2(h4, xb.x, q); q = gpu_hfma2(h5, xb.y, q); q = gpu_hfma2(h6, xb.z, q); q = gpu_hfma2(h7, xb.w, q); a5 = a5 + gpu_h2sum(q) * ws; }
        if cnt > 6 { let xa: UVec4 = Mid_f16[m6 + g2]; let xb: UVec4 = Mid_f16[m6 + g2 + 1]; var q: u32 = gpu_hfma2(h0, xa.x, 0); q = gpu_hfma2(h1, xa.y, q); q = gpu_hfma2(h2, xa.z, q); q = gpu_hfma2(h3, xa.w, q); q = gpu_hfma2(h4, xb.x, q); q = gpu_hfma2(h5, xb.y, q); q = gpu_hfma2(h6, xb.z, q); q = gpu_hfma2(h7, xb.w, q); a6 = a6 + gpu_h2sum(q) * ws; }
        if cnt > 7 { let xa: UVec4 = Mid_f16[m7 + g2]; let xb: UVec4 = Mid_f16[m7 + g2 + 1]; var q: u32 = gpu_hfma2(h0, xa.x, 0); q = gpu_hfma2(h1, xa.y, q); q = gpu_hfma2(h2, xa.z, q); q = gpu_hfma2(h3, xa.w, q); q = gpu_hfma2(h4, xb.x, q); q = gpu_hfma2(h5, xb.y, q); q = gpu_hfma2(h6, xb.z, q); q = gpu_hfma2(h7, xb.w, q); a7 = a7 + gpu_h2sum(q) * ws; }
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
