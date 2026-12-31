// llama.goose: Native Blackwell FP4 (128-bit Coalesced UVec4 + cvt.rn.f16x2.e2m1x2 + hfma2) B=8 MoE for Qwen4 35B-A3B.
// Zero nested loops: Gate/Up split across wg_z=0/1 (128, G, 2) and Down at (256, G, 1) -> ~900 SASS, 1 barrier total!

fn bfp4_dot_x(h0: u32, h1: u32, h2: u32, h3: u32, h4: u32, h5: u32, h6: u32, h7: u32, x0: Vec4, x1: Vec4, x2: Vec4, x3: Vec4) -> f32 {
    var p: u32 = gpu_hfma2(h0, gpu_pack_f16(x0.x, x2.x), 0);
    p = gpu_hfma2(h1, gpu_pack_f16(x0.y, x2.y), p);
    p = gpu_hfma2(h2, gpu_pack_f16(x0.z, x2.z), p);
    p = gpu_hfma2(h3, gpu_pack_f16(x0.w, x2.w), p);
    p = gpu_hfma2(h4, gpu_pack_f16(x1.x, x3.x), p);
    p = gpu_hfma2(h5, gpu_pack_f16(x1.y, x3.y), p);
    p = gpu_hfma2(h6, gpu_pack_f16(x1.z, x3.z), p);
    p = gpu_hfma2(h7, gpu_pack_f16(x1.w, x3.w), p);
    return gpu_h2sum(p);
}

// 1. Native Blackwell FP4 Gate+Up (B=8, K=2048, N=512):
//    Dispatch: (128, G, 2); wg_x = 128 (4 rows/WG, wg_z = 0 Gate / 1 Up; 1 barrier, ~1,000 SASS!)
fn basalt_moe_fp4_gu_b8(
    X_f32: const Vec4[:],     // [B * 512]
    Plan_eid: const u32[:],   // [G]
    Plan_cnt: const u32[:],   // [G]
    Plan_ts: const u32[:],    // [G * 8]
    Plan_n: const u32[:],     // [1]
    SlotMap: const u32[:],    // [L * 256]
    Exp0: const UVec4[:],
    Exp1: const UVec4[:],
    Exp2: const UVec4[:],
    Exp3: const UVec4[:],
    Exp4: const UVec4[:],
    Exp5: const UVec4[:],
    UE4M3Lut: const f32[:],   // [256]
    cfg: const u32[:],        // [layer, blob_v4, up_off_v4, tail_off_v4]
    GU_out: distinct f32[:]   // [2 * 64 * 512]
) {
    gpu_workgroup(128, 1, 1);
    let g: u32 = gpu_wg_y();
    if g >= Plan_n[0] { return; }

    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let is_up: u32 = gpu_wg_z();
    let row0: u32 = gpu_wg_x() * 4;
    let row: u32 = row0 + wy;

    var sU8: f32[256] = [0.0; 256];
    var sRow: u32[1152] = [0; 1152]; // 4 rows x 288 u32 = 288 UVec4 = 4,608 B
    var sTs: u32[8] = [0; 8];

    sU8[lx] = UE4M3Lut[lx];
    sU8[lx + 128] = UE4M3Lut[lx + 128];
    let cnt: u32 = Plan_cnt[g];
    if lx < 8 { sTs[lx] = if lx < cnt { Plan_ts[g * 8 + lx] } else { 0 }; }

    let l: u32 = cfg[0];
    let blob_v4: u32 = cfg[1];
    let up_v4: u32 = cfg[2];
    let tail_v4: u32 = cfg[3];

    let eid: u32 = Plan_eid[g];
    let entry: u32 = SlotMap[l * 256 + eid];
    let bank: u32 = entry >> 16;
    let lslot: u32 = entry & 65535;
    let eb4: u32 = lslot * blob_v4;
    let base4: u32 = eb4 + is_up * up_v4 + row0 * 72;

    var tv: UVec4 = Exp0[0];
    var v0: UVec4 = tv; var v1: UVec4 = tv; var v2: UVec4 = tv;
    if bank == 0 { tv = Exp0[eb4 + tail_v4]; v0 = Exp0[base4 + lx]; v1 = Exp0[base4 + 128 + lx]; if lx < 32 { v2 = Exp0[base4 + 256 + lx]; } }
    else if bank == 1 { tv = Exp1[eb4 + tail_v4]; v0 = Exp1[base4 + lx]; v1 = Exp1[base4 + 128 + lx]; if lx < 32 { v2 = Exp1[base4 + 256 + lx]; } }
    else if bank == 2 { tv = Exp2[eb4 + tail_v4]; v0 = Exp2[base4 + lx]; v1 = Exp2[base4 + 128 + lx]; if lx < 32 { v2 = Exp2[base4 + 256 + lx]; } }
    else if bank == 3 { tv = Exp3[eb4 + tail_v4]; v0 = Exp3[base4 + lx]; v1 = Exp3[base4 + 128 + lx]; if lx < 32 { v2 = Exp3[base4 + 256 + lx]; } }
    else if bank == 4 { tv = Exp4[eb4 + tail_v4]; v0 = Exp4[base4 + lx]; v1 = Exp4[base4 + 128 + lx]; if lx < 32 { v2 = Exp4[base4 + 256 + lx]; } }
    else { tv = Exp5[eb4 + tail_v4]; v0 = Exp5[base4 + lx]; v1 = Exp5[base4 + 128 + lx]; if lx < 32 { v2 = Exp5[base4 + 256 + lx]; } }
    let sc: f32 = if is_up == 0 { uintBitsToFloat(tv.x) } else { uintBitsToFloat(tv.y) };

    let o0: u32 = lx * 4;
    sRow[o0] = v0.x; sRow[o0 + 1] = v0.y; sRow[o0 + 2] = v0.z; sRow[o0 + 3] = v0.w;
    let o1: u32 = 512 + lx * 4;
    sRow[o1] = v1.x; sRow[o1 + 1] = v1.y; sRow[o1 + 2] = v1.z; sRow[o1 + 3] = v1.w;
    if lx < 32 {
        let o2: u32 = 1024 + lx * 4;
        sRow[o2] = v2.x; sRow[o2 + 1] = v2.y; sRow[o2 + 2] = v2.z; sRow[o2 + 3] = v2.w;
    }
    gpu_barrier();

    let w_sm: u32 = wy * 288;
    let blk0: u32 = lane >> 2;
    let sub: u32 = lane & 3;
    let so: u32 = 1 + sub * 2;
    let sub_sh: u32 = sub * 8;

    let b0: u32 = (sTs[0] >> 3) * 512; let b1: u32 = (sTs[1] >> 3) * 512;
    let b2: u32 = (sTs[2] >> 3) * 512; let b3: u32 = (sTs[3] >> 3) * 512;
    let b4: u32 = (sTs[4] >> 3) * 512; let b5: u32 = (sTs[5] >> 3) * 512;
    let b6: u32 = (sTs[6] >> 3) * 512; let b7: u32 = (sTs[7] >> 3) * 512;

    var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;
    var a4: f32 = 0.0; var a5: f32 = 0.0; var a6: f32 = 0.0; var a7: f32 = 0.0;
    var bg: u32 = 0;
    while bg < 4 {
        let sb_off: u32 = w_sm + (bg * 8 + blk0) * 9;
        let du: u32 = sRow[sb_off];
        let q0: u32 = sRow[sb_off + so];
        let q1: u32 = sRow[sb_off + so + 1];
        let h0: u32 = gpu_e2m1x2(q0 & 255);
        let h1: u32 = gpu_e2m1x2((q0 >> 8) & 255);
        let h2: u32 = gpu_e2m1x2((q0 >> 16) & 255);
        let h3: u32 = gpu_e2m1x2(q0 >> 24);
        let h4: u32 = gpu_e2m1x2(q1 & 255);
        let h5: u32 = gpu_e2m1x2((q1 >> 8) & 255);
        let h6: u32 = gpu_e2m1x2((q1 >> 16) & 255);
        let h7: u32 = gpu_e2m1x2(q1 >> 24);
        let ws: f32 = sU8[(du >> sub_sh) & 255];
        let xoff: u32 = bg * 128 + lane * 4;
        a0 = a0 + bfp4_dot_x(h0, h1, h2, h3, h4, h5, h6, h7, X_f32[b0 + xoff], X_f32[b0 + xoff + 1], X_f32[b0 + xoff + 2], X_f32[b0 + xoff + 3]) * ws;
        if cnt > 1 { a1 = a1 + bfp4_dot_x(h0, h1, h2, h3, h4, h5, h6, h7, X_f32[b1 + xoff], X_f32[b1 + xoff + 1], X_f32[b1 + xoff + 2], X_f32[b1 + xoff + 3]) * ws; }
        if cnt > 2 { a2 = a2 + bfp4_dot_x(h0, h1, h2, h3, h4, h5, h6, h7, X_f32[b2 + xoff], X_f32[b2 + xoff + 1], X_f32[b2 + xoff + 2], X_f32[b2 + xoff + 3]) * ws; }
        if cnt > 3 { a3 = a3 + bfp4_dot_x(h0, h1, h2, h3, h4, h5, h6, h7, X_f32[b3 + xoff], X_f32[b3 + xoff + 1], X_f32[b3 + xoff + 2], X_f32[b3 + xoff + 3]) * ws; }
        if cnt > 4 { a4 = a4 + bfp4_dot_x(h0, h1, h2, h3, h4, h5, h6, h7, X_f32[b4 + xoff], X_f32[b4 + xoff + 1], X_f32[b4 + xoff + 2], X_f32[b4 + xoff + 3]) * ws; }
        if cnt > 5 { a5 = a5 + bfp4_dot_x(h0, h1, h2, h3, h4, h5, h6, h7, X_f32[b5 + xoff], X_f32[b5 + xoff + 1], X_f32[b5 + xoff + 2], X_f32[b5 + xoff + 3]) * ws; }
        if cnt > 6 { a6 = a6 + bfp4_dot_x(h0, h1, h2, h3, h4, h5, h6, h7, X_f32[b6 + xoff], X_f32[b6 + xoff + 1], X_f32[b6 + xoff + 2], X_f32[b6 + xoff + 3]) * ws; }
        if cnt > 7 { a7 = a7 + bfp4_dot_x(h0, h1, h2, h3, h4, h5, h6, h7, X_f32[b7 + xoff], X_f32[b7 + xoff + 1], X_f32[b7 + xoff + 2], X_f32[b7 + xoff + 3]) * ws; }
        bg = bg + 1;
    }

    a0 = gpu_subgroup_add(a0) * sc;
    if cnt > 1 { a1 = gpu_subgroup_add(a1) * sc; }
    if cnt > 2 { a2 = gpu_subgroup_add(a2) * sc; }
    if cnt > 3 { a3 = gpu_subgroup_add(a3) * sc; }
    if cnt > 4 { a4 = gpu_subgroup_add(a4) * sc; }
    if cnt > 5 { a5 = gpu_subgroup_add(a5) * sc; }
    if cnt > 6 { a6 = gpu_subgroup_add(a6) * sc; }
    if cnt > 7 { a7 = gpu_subgroup_add(a7) * sc; }

    let out_off: u32 = is_up * 32768;
    if lane == 0 {
        GU_out[out_off + sTs[0] * 512 + row] = a0;
        if cnt > 1 { GU_out[out_off + sTs[1] * 512 + row] = a1; }
        if cnt > 2 { GU_out[out_off + sTs[2] * 512 + row] = a2; }
        if cnt > 3 { GU_out[out_off + sTs[3] * 512 + row] = a3; }
        if cnt > 4 { GU_out[out_off + sTs[4] * 512 + row] = a4; }
        if cnt > 5 { GU_out[out_off + sTs[5] * 512 + row] = a5; }
        if cnt > 6 { GU_out[out_off + sTs[6] * 512 + row] = a6; }
        if cnt > 7 { GU_out[out_off + sTs[7] * 512 + row] = a7; }
    }
}

// 1b. SwiGLU(GU_out[2 * 64 * 512]) -> Y_mid[64 * 512]: Dispatch (2, 64, 1); wg_x = 256
fn basalt_moe_fp4_swiglu_b8(
    GU_out: const f32[:],     // [2 * 64 * 512]
    Y_mid: distinct f32[:]    // [64 * 512]
) {
    gpu_workgroup(256, 1, 1);
    let c: u32 = gpu_gid_x();
    let ts: u32 = gpu_wg_y();
    let i: u32 = ts * 512 + c;
    let g: f32 = GU_out[i];
    let u: f32 = GU_out[32768 + i];
    Y_mid[i] = (g / (1.0 + exp(-g))) * u;
}

// 2. Native Blackwell FP4 Down (B=8, K=512, N=2048):
//    Dispatch: (256, G, 1); wg_x = 128 (8 rows/WG, 144 UVec4 coalesced, 1 barrier total!)
fn basalt_moe_fp4_dn_b8(
    Y_mid: const Vec4[:],     // [B * 8 * 128]
    Top_w: const f32[:],      // [B * 8]
    Plan_eid: const u32[:],   // [G]
    Plan_cnt: const u32[:],   // [G]
    Plan_ts: const u32[:],    // [G * 8]
    Plan_n: const u32[:],     // [1]
    SlotMap: const u32[:],    // [L * 256]
    Exp0: const UVec4[:],
    Exp1: const UVec4[:],
    Exp2: const UVec4[:],
    Exp3: const UVec4[:],
    Exp4: const UVec4[:],
    Exp5: const UVec4[:],
    UE4M3Lut: const f32[:],   // [256]
    cfg: const u32[:],        // [layer, blob_v4, dn_off_v4, tail_off_v4]
    Down_tmp: distinct f32[:] // [B * 8 * 2048]
) {
    gpu_workgroup(128, 1, 1);
    let g: u32 = gpu_wg_y();
    if g >= Plan_n[0] { return; }

    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let row0: u32 = gpu_wg_x() * 8;

    var sU8: f32[256] = [0.0; 256];
    var sRow: u32[576] = [0; 576]; // 8 rows x 72 u32 = 144 UVec4 = 2,304 B
    var sTs: u32[8] = [0; 8];

    sU8[lx] = UE4M3Lut[lx];
    sU8[lx + 128] = UE4M3Lut[lx + 128];
    let cnt: u32 = Plan_cnt[g];
    if lx < 8 { sTs[lx] = if lx < cnt { Plan_ts[g * 8 + lx] } else { 0 }; }

    let l: u32 = cfg[0];
    let blob_v4: u32 = cfg[1];
    let dn_v4: u32 = cfg[2];
    let tail_v4: u32 = cfg[3];

    let eid: u32 = Plan_eid[g];
    let entry: u32 = SlotMap[l * 256 + eid];
    let bank: u32 = entry >> 16;
    let lslot: u32 = entry & 65535;
    let eb4: u32 = lslot * blob_v4;
    let base4: u32 = eb4 + dn_v4 + row0 * 18;

    var tv: UVec4 = Exp0[0];
    var v0: UVec4 = tv; var v1: UVec4 = tv;
    if bank == 0 { tv = Exp0[eb4 + tail_v4]; v0 = Exp0[base4 + lx]; if lx < 16 { v1 = Exp0[base4 + 128 + lx]; } }
    else if bank == 1 { tv = Exp1[eb4 + tail_v4]; v0 = Exp1[base4 + lx]; if lx < 16 { v1 = Exp1[base4 + 128 + lx]; } }
    else if bank == 2 { tv = Exp2[eb4 + tail_v4]; v0 = Exp2[base4 + lx]; if lx < 16 { v1 = Exp2[base4 + 128 + lx]; } }
    else if bank == 3 { tv = Exp3[eb4 + tail_v4]; v0 = Exp3[base4 + lx]; if lx < 16 { v1 = Exp3[base4 + 128 + lx]; } }
    else if bank == 4 { tv = Exp4[eb4 + tail_v4]; v0 = Exp4[base4 + lx]; if lx < 16 { v1 = Exp4[base4 + 128 + lx]; } }
    else { tv = Exp5[eb4 + tail_v4]; v0 = Exp5[base4 + lx]; if lx < 16 { v1 = Exp5[base4 + 128 + lx]; } }
    let d_sc: f32 = uintBitsToFloat(tv.z);

    let o0: u32 = lx * 4;
    sRow[o0] = v0.x; sRow[o0 + 1] = v0.y; sRow[o0 + 2] = v0.z; sRow[o0 + 3] = v0.w;
    if lx < 16 {
        let o1: u32 = 512 + lx * 4;
        sRow[o1] = v1.x; sRow[o1 + 1] = v1.y; sRow[o1 + 2] = v1.z; sRow[o1 + 3] = v1.w;
    }
    gpu_barrier();

    let blk: u32 = lane >> 2;
    let sub: u32 = lane & 3;
    let so: u32 = 1 + sub * 2;
    let sub_sh: u32 = sub * 8;

    let ts0: u32 = sTs[0];
    let xi0: u32 = ts0 * 128 + lane * 4;
    let y00 = Y_mid[xi0]; let y01 = Y_mid[xi0 + 1]; let y02 = Y_mid[xi0 + 2]; let y03 = Y_mid[xi0 + 3];
    let tw0: f32 = Top_w[ts0];

    var ts1: u32 = ts0;
    var y10 = y00; var y11 = y01; var y12 = y02; var y13 = y03;
    var tw1: f32 = tw0;
    if cnt >= 2 {
        ts1 = sTs[1];
        let xi1: u32 = ts1 * 128 + lane * 4;
        y10 = Y_mid[xi1]; y11 = Y_mid[xi1 + 1]; y12 = Y_mid[xi1 + 2]; y13 = Y_mid[xi1 + 3];
        tw1 = Top_w[ts1];
    }

    var r2: u32 = 0;
    while r2 < 2 {
        let local_r: u32 = wy * 2 + r2;
        let row: u32 = row0 + local_r;
        let sb_off: u32 = local_r * 72 + blk * 9;
        let du: u32 = sRow[sb_off];
        let q0: u32 = sRow[sb_off + so];
        let q1: u32 = sRow[sb_off + so + 1];
        let h0: u32 = gpu_e2m1x2(q0 & 255);
        let h1: u32 = gpu_e2m1x2((q0 >> 8) & 255);
        let h2: u32 = gpu_e2m1x2((q0 >> 16) & 255);
        let h3: u32 = gpu_e2m1x2(q0 >> 24);
        let h4: u32 = gpu_e2m1x2(q1 & 255);
        let h5: u32 = gpu_e2m1x2((q1 >> 8) & 255);
        let h6: u32 = gpu_e2m1x2((q1 >> 16) & 255);
        let h7: u32 = gpu_e2m1x2(q1 >> 24);
        let w_sc: f32 = sU8[(du >> sub_sh) & 255] * d_sc;

        let acc0: f32 = gpu_subgroup_add(bfp4_dot_x(h0, h1, h2, h3, h4, h5, h6, h7, y00, y01, y02, y03) * w_sc);
        if lane == 0 { Down_tmp[ts0 * 2048 + row] = acc0 * tw0; }
        if cnt >= 2 {
            let acc1: f32 = gpu_subgroup_add(bfp4_dot_x(h0, h1, h2, h3, h4, h5, h6, h7, y10, y11, y12, y13) * w_sc);
            if lane == 0 { Down_tmp[ts1 * 2048 + row] = acc1 * tw1; }
        }
        var ti: u32 = 2;
        while ti < cnt {
            let ts: u32 = sTs[ti];
            let xi: u32 = ts * 128 + lane * 4;
            let acc: f32 = gpu_subgroup_add(bfp4_dot_x(h0, h1, h2, h3, h4, h5, h6, h7, Y_mid[xi], Y_mid[xi + 1], Y_mid[xi + 2], Y_mid[xi + 3]) * w_sc);
            if lane == 0 { Down_tmp[ts * 2048 + row] = acc * Top_w[ts]; }
            ti = ti + 1;
        }
        r2 = r2 + 1;
    }
}
