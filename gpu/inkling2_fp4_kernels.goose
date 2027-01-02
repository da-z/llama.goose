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

// Expert gate and up products (B=8) on FP16 tensor cores. A workgroup takes 32 rows of one expert (16 per warp) for the
// up to 8 tokens that picked it. Each weight times its block scale is exact in FP16.
// Banks 4 and 5 are in RAM: plain loads, because 16-byte async copies over PCIe are several times slower.
// Dispatch: (36, 64, 2); wg_x = 64 (gx = rows / 32, gy = unique expert, gz = gate or up)
fn ink2_moe_fp4_gu_b8(
    X_f16: const UVec4[:],   // [8 * 288]
    Uniq_n: const u32[:],    // [1]
    Uniq_eid: const u32[:],  // [64]
    Uniq_cnt: const u32[:],  // [64]
    Uniq_bk: const u32[:],   // [64 * 8]
    SlotMap: const u32[:],
    Exp0: const UVec4[:], Exp1: const UVec4[:], Exp2: const UVec4[:], Exp3: const UVec4[:],
    Exp4: const UVec4[:], Exp5: const UVec4[:],
    cfg: const u32[:],       // [layer]
    GU_out: f32[:]           // [2 * 64 * 1152]
) {
    gpu_workgroup(64, 1, 1);
    let u: u32 = gpu_wg_y();
    if u >= Uniq_n[0] { return; }
    let lx: u32 = gpu_lx();
    let lane: u32 = lx & 31;
    let tok: u32 = lane >> 2;  // also the row within each half of the warp's 16 rows
    let c: u32 = lane & 3;     // which 16 of every 64 columns
    let w0: u32 = (lx >> 5) * 16;
    let cnt: u32 = Uniq_cnt[u];
    let sm: u32 = SlotMap[cfg[0] * 128 + Uniq_eid[u]];
    let bank: u32 = sm >> 16;
    let eb4: u32 = (sm & 65535) * 279937;
    let part: u32 = gpu_wg_z();
    let src: u32 = eb4 + part * 93312 + gpu_wg_x() * 2592;

    // Rows are 1296 bytes: 36 blocks of [4 scales, 64 4-bit weights].
    var sW: u32[10368] = [0; 10368];
    var i: u32 = lx;
    if bank == 0 { while i < 2592 { gpu_cp_async16(sW, i * 4, Exp0, src + i); i = i + 64; } }
    else if bank == 1 { while i < 2592 { gpu_cp_async16(sW, i * 4, Exp1, src + i); i = i + 64; } }
    else if bank == 2 { while i < 2592 { gpu_cp_async16(sW, i * 4, Exp2, src + i); i = i + 64; } }
    else if bank == 3 { while i < 2592 { gpu_cp_async16(sW, i * 4, Exp3, src + i); i = i + 64; } }
    else if bank == 4 { while i < 2592 { let v: UVec4 = Exp4[src + i]; sW[i * 4] = v.x; sW[i * 4 + 1] = v.y; sW[i * 4 + 2] = v.z; sW[i * 4 + 3] = v.w; i = i + 64; } }
    else { while i < 2592 { let v: UVec4 = Exp5[src + i]; sW[i * 4] = v.x; sW[i * 4 + 1] = v.y; sW[i * 4 + 2] = v.z; sW[i * 4 + 3] = v.w; i = i + 64; } }
    gpu_cp_async_commit();
    var tv: UVec4 = Exp0[if bank == 0 { eb4 + 279936 } else { 0 }];
    if bank == 1 { tv = Exp1[eb4 + 279936]; }
    else if bank == 2 { tv = Exp2[eb4 + 279936]; }
    else if bank == 3 { tv = Exp3[eb4 + 279936]; }
    else if bank == 4 { tv = Exp4[eb4 + 279936]; }
    else if bank == 5 { tv = Exp5[eb4 + 279936]; }
    let sc: f32 = if part == 0 { uintBitsToFloat(tv.x) } else { uintBitsToFloat(tv.y) };
    let has: bool = tok < cnt;
    let xb0: u32 = if has { (Uniq_bk[u * 8 + tok] >> 3) * 288 } else { 0 };
    gpu_cp_async_wait0();
    gpu_barrier();

    var m00: f32 = 0.0; var m01: f32 = 0.0; var m02: f32 = 0.0; var m03: f32 = 0.0;
    var m10: f32 = 0.0; var m11: f32 = 0.0; var m12: f32 = 0.0; var m13: f32 = 0.0;
    var m20: f32 = 0.0; var m21: f32 = 0.0; var m22: f32 = 0.0; var m23: f32 = 0.0;
    var m30: f32 = 0.0; var m31: f32 = 0.0; var m32: f32 = 0.0; var m33: f32 = 0.0;
    let r0: u32 = (w0 + tok) * 324;
    let r1: u32 = r0 + 8 * 324;
    var xa: UVec4 = uvec4(0, 0, 0, 0);
    var xb: UVec4 = uvec4(0, 0, 0, 0);
    var b: u32 = 0;
    while b < 36 {
        let h0: u32 = r0 + b * 9; let h1: u32 = r1 + b * 9;
        let e0: f32 = gpu_ue4m3_to_f32((sW[h0] >> (c * 8)) & 255);
        let e1: f32 = gpu_ue4m3_to_f32((sW[h1] >> (c * 8)) & 255);
        let s0: u32 = gpu_pack_f16(e0, e0); let s1: u32 = gpu_pack_f16(e1, e1);
        let q0: u32 = sW[h0 + 1 + c * 2]; let p0: u32 = sW[h0 + 2 + c * 2];
        let q1: u32 = sW[h1 + 1 + c * 2]; let p1: u32 = sW[h1 + 2 + c * 2];
        if has { xa = X_f16[xb0 + b * 8 + c * 2]; xb = X_f16[xb0 + b * 8 + c * 2 + 1]; }
        gpu_mma_f16_16x8x16(m00, m01, m02, m03,
            gpu_hmul2(gpu_e2m1x2((q0 >> 0) & 255), s0), gpu_hmul2(gpu_e2m1x2((q1 >> 0) & 255), s1),
            gpu_hmul2(gpu_e2m1x2((q0 >> 8) & 255), s0), gpu_hmul2(gpu_e2m1x2((q1 >> 8) & 255), s1), xa.x, xa.y);
        gpu_mma_f16_16x8x16(m10, m11, m12, m13,
            gpu_hmul2(gpu_e2m1x2((q0 >> 16) & 255), s0), gpu_hmul2(gpu_e2m1x2((q1 >> 16) & 255), s1),
            gpu_hmul2(gpu_e2m1x2((q0 >> 24) & 255), s0), gpu_hmul2(gpu_e2m1x2((q1 >> 24) & 255), s1), xa.z, xa.w);
        gpu_mma_f16_16x8x16(m20, m21, m22, m23,
            gpu_hmul2(gpu_e2m1x2((p0 >> 0) & 255), s0), gpu_hmul2(gpu_e2m1x2((p1 >> 0) & 255), s1),
            gpu_hmul2(gpu_e2m1x2((p0 >> 8) & 255), s0), gpu_hmul2(gpu_e2m1x2((p1 >> 8) & 255), s1), xb.x, xb.y);
        gpu_mma_f16_16x8x16(m30, m31, m32, m33,
            gpu_hmul2(gpu_e2m1x2((p0 >> 16) & 255), s0), gpu_hmul2(gpu_e2m1x2((p1 >> 16) & 255), s1),
            gpu_hmul2(gpu_e2m1x2((p0 >> 24) & 255), s0), gpu_hmul2(gpu_e2m1x2((p1 >> 24) & 255), s1), xb.z, xb.w);
        b = b + 1;
    }
    let f0: f32 = ((m00 + m10) + (m20 + m30)) * sc;
    let f1: f32 = ((m01 + m11) + (m21 + m31)) * sc;
    let f2: f32 = ((m02 + m12) + (m22 + m32)) * sc;
    let f3: f32 = ((m03 + m13) + (m23 + m33)) * sc;
    let row0: u32 = gpu_wg_x() * 32 + w0 + tok;
    let t0: u32 = c * 2;
    if t0 < cnt { GU_out[part * 73728 + Uniq_bk[u * 8 + t0] * 1152 + row0] = f0; }
    if t0 + 1 < cnt { GU_out[part * 73728 + Uniq_bk[u * 8 + t0 + 1] * 1152 + row0] = f1; }
    if t0 < cnt { GU_out[part * 73728 + Uniq_bk[u * 8 + t0] * 1152 + row0 + 8] = f2; }
    if t0 + 1 < cnt { GU_out[part * 73728 + Uniq_bk[u * 8 + t0 + 1] * 1152 + row0 + 8] = f3; }
}

// Expert down product (B=8) on FP16 tensor cores, 32 rows of one expert per workgroup, times each token's expert weight.
// Dispatch: (72, 64, 1); wg_x = 64 (gx = rows / 32, gy = unique expert)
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
    cfg: const u32[:],       // [layer]
    Dn_part: f32[:]          // [64 * 2304]
) {
    gpu_workgroup(64, 1, 1);
    let u: u32 = gpu_wg_y();
    if u >= Uniq_n[0] { return; }
    let lx: u32 = gpu_lx();
    let lane: u32 = lx & 31;
    let tok: u32 = lane >> 2;  // also the row within each half of the warp's 16 rows
    let c: u32 = lane & 3;     // which 16 of every 64 columns
    let w0: u32 = (lx >> 5) * 16;
    let cnt: u32 = Uniq_cnt[u];
    let sm: u32 = SlotMap[cfg[0] * 128 + Uniq_eid[u]];
    let bank: u32 = sm >> 16;
    let eb4: u32 = (sm & 65535) * 279937;
    let src: u32 = eb4 + 186624 + gpu_wg_x() * 1296;

    // Rows are 648 bytes: 18 blocks of [4 scales, 64 4-bit weights].
    var sW: u32[5184] = [0; 5184];
    var i: u32 = lx;
    if bank == 0 { while i < 1296 { gpu_cp_async16(sW, i * 4, Exp0, src + i); i = i + 64; } }
    else if bank == 1 { while i < 1296 { gpu_cp_async16(sW, i * 4, Exp1, src + i); i = i + 64; } }
    else if bank == 2 { while i < 1296 { gpu_cp_async16(sW, i * 4, Exp2, src + i); i = i + 64; } }
    else if bank == 3 { while i < 1296 { gpu_cp_async16(sW, i * 4, Exp3, src + i); i = i + 64; } }
    else if bank == 4 { while i < 1296 { let v: UVec4 = Exp4[src + i]; sW[i * 4] = v.x; sW[i * 4 + 1] = v.y; sW[i * 4 + 2] = v.z; sW[i * 4 + 3] = v.w; i = i + 64; } }
    else { while i < 1296 { let v: UVec4 = Exp5[src + i]; sW[i * 4] = v.x; sW[i * 4 + 1] = v.y; sW[i * 4 + 2] = v.z; sW[i * 4 + 3] = v.w; i = i + 64; } }
    gpu_cp_async_commit();
    var tv: UVec4 = Exp0[if bank == 0 { eb4 + 279936 } else { 0 }];
    if bank == 1 { tv = Exp1[eb4 + 279936]; }
    else if bank == 2 { tv = Exp2[eb4 + 279936]; }
    else if bank == 3 { tv = Exp3[eb4 + 279936]; }
    else if bank == 4 { tv = Exp4[eb4 + 279936]; }
    else if bank == 5 { tv = Exp5[eb4 + 279936]; }
    let sc: f32 = uintBitsToFloat(tv.z);
    let has: bool = tok < cnt;
    let xb0: u32 = if has { Uniq_bk[u * 8 + tok] * 144 } else { 0 };
    gpu_cp_async_wait0();
    gpu_barrier();

    var m00: f32 = 0.0; var m01: f32 = 0.0; var m02: f32 = 0.0; var m03: f32 = 0.0;
    var m10: f32 = 0.0; var m11: f32 = 0.0; var m12: f32 = 0.0; var m13: f32 = 0.0;
    var m20: f32 = 0.0; var m21: f32 = 0.0; var m22: f32 = 0.0; var m23: f32 = 0.0;
    var m30: f32 = 0.0; var m31: f32 = 0.0; var m32: f32 = 0.0; var m33: f32 = 0.0;
    let r0: u32 = (w0 + tok) * 162;
    let r1: u32 = r0 + 8 * 162;
    var xa: UVec4 = uvec4(0, 0, 0, 0);
    var xb: UVec4 = uvec4(0, 0, 0, 0);
    var b: u32 = 0;
    while b < 18 {
        let h0: u32 = r0 + b * 9; let h1: u32 = r1 + b * 9;
        let e0: f32 = gpu_ue4m3_to_f32((sW[h0] >> (c * 8)) & 255);
        let e1: f32 = gpu_ue4m3_to_f32((sW[h1] >> (c * 8)) & 255);
        let s0: u32 = gpu_pack_f16(e0, e0); let s1: u32 = gpu_pack_f16(e1, e1);
        let q0: u32 = sW[h0 + 1 + c * 2]; let p0: u32 = sW[h0 + 2 + c * 2];
        let q1: u32 = sW[h1 + 1 + c * 2]; let p1: u32 = sW[h1 + 2 + c * 2];
        if has { xa = Mid_f16[xb0 + b * 8 + c * 2]; xb = Mid_f16[xb0 + b * 8 + c * 2 + 1]; }
        gpu_mma_f16_16x8x16(m00, m01, m02, m03,
            gpu_hmul2(gpu_e2m1x2((q0 >> 0) & 255), s0), gpu_hmul2(gpu_e2m1x2((q1 >> 0) & 255), s1),
            gpu_hmul2(gpu_e2m1x2((q0 >> 8) & 255), s0), gpu_hmul2(gpu_e2m1x2((q1 >> 8) & 255), s1), xa.x, xa.y);
        gpu_mma_f16_16x8x16(m10, m11, m12, m13,
            gpu_hmul2(gpu_e2m1x2((q0 >> 16) & 255), s0), gpu_hmul2(gpu_e2m1x2((q1 >> 16) & 255), s1),
            gpu_hmul2(gpu_e2m1x2((q0 >> 24) & 255), s0), gpu_hmul2(gpu_e2m1x2((q1 >> 24) & 255), s1), xa.z, xa.w);
        gpu_mma_f16_16x8x16(m20, m21, m22, m23,
            gpu_hmul2(gpu_e2m1x2((p0 >> 0) & 255), s0), gpu_hmul2(gpu_e2m1x2((p1 >> 0) & 255), s1),
            gpu_hmul2(gpu_e2m1x2((p0 >> 8) & 255), s0), gpu_hmul2(gpu_e2m1x2((p1 >> 8) & 255), s1), xb.x, xb.y);
        gpu_mma_f16_16x8x16(m30, m31, m32, m33,
            gpu_hmul2(gpu_e2m1x2((p0 >> 16) & 255), s0), gpu_hmul2(gpu_e2m1x2((p1 >> 16) & 255), s1),
            gpu_hmul2(gpu_e2m1x2((p0 >> 24) & 255), s0), gpu_hmul2(gpu_e2m1x2((p1 >> 24) & 255), s1), xb.z, xb.w);
        b = b + 1;
    }
    let f0: f32 = ((m00 + m10) + (m20 + m30)) * sc;
    let f1: f32 = ((m01 + m11) + (m21 + m31)) * sc;
    let f2: f32 = ((m02 + m12) + (m22 + m32)) * sc;
    let f3: f32 = ((m03 + m13) + (m23 + m33)) * sc;
    let row0: u32 = gpu_wg_x() * 32 + w0 + tok;
    let t0: u32 = c * 2;
    if t0 < cnt { let k: u32 = Uniq_bk[u * 8 + t0]; Dn_part[k * 2304 + row0] = f0 * Top_w[k]; }
    if t0 + 1 < cnt { let k: u32 = Uniq_bk[u * 8 + t0 + 1]; Dn_part[k * 2304 + row0] = f1 * Top_w[k]; }
    if t0 < cnt { let k: u32 = Uniq_bk[u * 8 + t0]; Dn_part[k * 2304 + row0 + 8] = f2 * Top_w[k]; }
    if t0 + 1 < cnt { let k: u32 = Uniq_bk[u * 8 + t0 + 1]; Dn_part[k * 2304 + row0 + 8] = f3 * Top_w[k]; }
}
