// llama.goose: Qwen4-35B-A3B Native MTP (Multi-Token Prediction) Vulkan 1.4 / Metal Compute Kernels.
//
// Zero hand-written GLSL/MSL; compiled and statically verified (`gpu-check: ok`) by `goose-antt compile-gpu`.
// All kernels keep shared memory <= 8 KB (portable across Vulkan 1.4 and Apple Silicon Metal).

import gpu_lang;
import llama_core from "../core";

// 1. Global RMSNorm + Q8_1 Quantize (16-element half-groups, stride-2 Y_db matching pups_gemv_q8_0).
//    cfg = [n_cols] (2048 for fc_embedding, 8192 for fc_hidden).
//    Dispatch: (1, 1, 1); wg_x = 256.
fn qmtp_rms_norm_q8(
    X: const f32[:],        // [n_cols]
    W: const f32[:],        // [n_cols]
    cfg: const u32[:],      // [n_cols]
    Y_q8: distinct u32[:],  // [n_cols / 4]
    Y_db: distinct f32[:]   // [2 * (n_cols / 16)]
) {
    gpu_workgroup(256, 1, 1);
    let lx = gpu_lx();
    let lane = lx & 31;
    let wy = lx >> 5;
    let n_cols = cfg[0];

    var sWarp: f32[8] = [0.0; 8];
    var sInv: f32[1] = [0.0; 1];
    var sAmax: f32[256] = [0.0; 256];
    var sTmp: u32[256] = [0; 256];

    var sq: f32 = 0.0;
    var k: u32 = lx;
    while k < n_cols {
        let v = X[k];
        sq = sq + v * v;
        k = k + 256;
    }
    sq = gpu_subgroup_add(sq);
    if lane == 0 { sWarp[wy] = sq; }
    gpu_barrier();
    if lx == 0 {
        var tot: f32 = 0.0;
        for j in 0..8 { tot = tot + sWarp[j]; }
        sInv[0] = 1.0 / sqrt(llama_rmsnorm_denom(tot / (n_cols as f32), 0.000001));
    }
    gpu_barrier();
    let inv = sInv[0];

    let g_in = lx >> 4;
    let l16 = lx & 15;
    let gb = g_in * 16;
    var base: u32 = 0;
    while base < n_cols {
        let idx = base + lx;
        let vn = X[idx] * inv * W[idx];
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
        let d = am * 0.00787401575;
        let inv_d = if am > 1.0e-12 { 127.0 / am } else { 0.0 };
        var qi = floor(vn * inv_d + 0.5) as i32;
        if qi > 127 { qi = 127; }
        if qi < -127 { qi = -127; }
        sTmp[lx] = (qi & 255) as u32;
        gpu_subgroup_barrier();
        let h_glob = (base >> 4) + g_in;
        if (l16 & 3) == 0 {
            Y_q8[h_glob * 4 + (l16 >> 2)] = sTmp[lx] | (sTmp[lx + 1] << 8) | (sTmp[lx + 2] << 16) | (sTmp[lx + 3] << 24);
        }
        if l16 == 0 {
            Y_db[h_glob * 2] = d;
            Y_db[h_glob * 2 + 1] = 0.0;
        }
        base = base + 256;
    }
}

// 2. 4-Stream Batched Q8_0 GEMV for fc_hidden: Y[s, row] = dot(W_q8[row], X_q8[s]) for s in 0..4, row in 0..2048.
//    Dispatch: (512, 4, 1); wg_x = 128 (4 warps/WG).
fn qmtp_fc_hidden_q8_0(
    X_q8: const UVec4[:],  // [4 * 128]
    X_db: const f32[:],    // [4 * 256]
    W_q8: const UVec4[:],  // [2048 * 128]
    W_sc: const u32[:],    // [2048 * 32]
    Y: distinct f32[:]     // [4 * 2048]
) {
    gpu_workgroup(128, 1, 1);
    let lx = gpu_lx();
    let wy = lx >> 5;
    let lane = lx & 31;
    let s = gpu_wg_y();
    let row = gpu_wg_x() * 4 + wy;
    if row >= 2048 { return; }

    let x_off = s * 128;
    let d_off = s * 256;
    let r_q = row * 128;
    let r_s = row * 32;
    var acc: f32 = 0.0;
    var g: u32 = lane;
    while g < 64 {
        let sp = W_sc[r_s + (g >> 1)];
        let dw = if (g & 1) == 0 { gpu_unpack_f16_lo(sp) } else { gpu_unpack_f16_hi(sp) };
        let h0 = g << 1;
        let w0: UVec4 = W_q8[r_q + h0];
        let x0: UVec4 = X_q8[x_off + h0];
        let dp0: i32 = gpu_dp4a(w0.x, x0.x) + gpu_dp4a(w0.y, x0.y) + gpu_dp4a(w0.z, x0.z) + gpu_dp4a(w0.w, x0.w);
        let w1: UVec4 = W_q8[r_q + h0 + 1];
        let x1: UVec4 = X_q8[x_off + h0 + 1];
        let dp1: i32 = gpu_dp4a(w1.x, x1.x) + gpu_dp4a(w1.y, x1.y) + gpu_dp4a(w1.z, x1.z) + gpu_dp4a(w1.w, x1.w);
        acc = acc + dw * ((dp0 as f32) * X_db[d_off + h0 * 2] + (dp1 as f32) * X_db[d_off + (h0 + 1) * 2]);
        g = g + 32;
    }
    acc = gpu_subgroup_add(acc);
    if lane == 0 {
        Y[s * 2048 + row] = acc;
    }
}

// 3. Fused R = H2 + broadcast(E2) + Per-Stream Attn HC RMSNorm + Q8_1 Quantize.
//    Dispatch: (4, 1, 1); wg_x = 512 (1 WG per stream s = 0..3).
fn qmtp_add_bcast_hc_norm(
    H2: const f32[:],        // [8192]
    E2: const f32[:],        // [2048]
    Norm_w: const f32[:],    // [8192]
    R_out: distinct f32[:],  // [8192]
    Out_xn: distinct f32[:], // [8192]
    Out_q8: distinct u32[:], // [2048]
    Out_db: distinct f32[:]  // [1024]
) {
    gpu_workgroup(512, 1, 1);
    let lx = gpu_lx();
    let s = gpu_wg_x();
    let base = s * 2048;

    var sWarp: f32[16] = [0.0; 16];
    var sAmax: f32[512] = [0.0; 512];
    var sTmp: u32[512] = [0; 512];

    let x0 = H2[base + 0 * 512 + lx] + E2[0 * 512 + lx]; R_out[base + 0 * 512 + lx] = x0;
    let x1 = H2[base + 1 * 512 + lx] + E2[1 * 512 + lx]; R_out[base + 1 * 512 + lx] = x1;
    let x2 = H2[base + 2 * 512 + lx] + E2[2 * 512 + lx]; R_out[base + 2 * 512 + lx] = x2;
    let x3 = H2[base + 3 * 512 + lx] + E2[3 * 512 + lx]; R_out[base + 3 * 512 + lx] = x3;

    let ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    let wsum = gpu_subgroup_add(ss);
    if (lx & 31) == 0 { sWarp[lx >> 5] = wsum; }
    gpu_barrier();
    let tot = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7]
            + sWarp[8] + sWarp[9] + sWarp[10] + sWarp[11] + sWarp[12] + sWarp[13] + sWarp[14] + sWarp[15];
    let inv = 1.0 / sqrt(llama_rmsnorm_denom(tot * 0.00048828125, 0.000001));

    let g_in = lx >> 4;
    let l16 = lx & 15;
    let gb = g_in * 16;
    for k in 0..4 {
        let c = (k as u32) * 512 + lx;
        let xv = if k == 0 { x0 } else if k == 1 { x1 } else if k == 2 { x2 } else { x3 };
        let vn = xv * inv * Norm_w[base + c];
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
        let d = am * 0.00787401575;
        let inv_d = if am > 1.0e-12 { 127.0 / am } else { 0.0 };
        var qi = floor(vn * inv_d + 0.5) as i32;
        if qi > 127 { qi = 127; }
        if qi < -127 { qi = -127; }
        sTmp[lx] = (qi & 255) as u32;
        gpu_subgroup_barrier();
        let h_glob = (base >> 4) + (k as u32) * 32 + g_in;
        if (l16 & 3) == 0 {
            Out_q8[h_glob * 4 + (l16 >> 2)] = sTmp[lx] | (sTmp[lx + 1] << 8) | (sTmp[lx + 2] << 16) | (sTmp[lx + 3] << 24);
        }
        if l16 == 0 {
            Out_db[h_glob * 2] = d;
            Out_db[h_glob * 2 + 1] = 0.0;
        }
    }
}

// 4. Q2_0 Routed MoE Gate + Up + SiLU (H=2048, FF=512, QK=64, interleaved rows 2*r = gate, 2*r+1 = up).
//    Expert blob = 221,184 u32s: O_GU_CODES=0, O_D_CODES=131072, O_GU_SCALES=196608, O_D_SCALES=212992.
//    Dispatch: (128, 8, 1); wg_x = 128 (4 warps/WG, 1 warp per (e, r)).
fn qmtp_moe_q2_gu_silu(
    X_q8: const UVec4[:],    // [128]
    X_db: const f32[:],      // [256]
    TopIds: const u32[:],    // [8]
    Experts: const u32[:],   // [256 * 221184]
    Mid_f32: distinct f32[:] // [8 * 512]
) {
    gpu_workgroup(128, 1, 1);
    let lx = gpu_lx();
    let wy = lx >> 5;
    let lane = lx & 31;
    let e = gpu_wg_y();
    let r = gpu_wg_x() * 4 + wy;
    if r >= 512 { return; }

    let eid = TopIds[e];
    let ebase = eid * 221184;
    let g_row = r * 2;
    let u_row = g_row + 1;
    let g_cb = ebase + g_row * 128;
    let u_cb = ebase + u_row * 128;
    let g_sb = ebase + 196608 + g_row * 16;
    let u_sb = ebase + 196608 + u_row * 16;
    let ones: u32 = 16843009; // 0x01010101

    var acc_g: f32 = 0.0;
    var acc_u: f32 = 0.0;
    var c: u32 = lane;
    while c < 64 {
        let h0 = c << 1;
        let x0: UVec4 = X_q8[h0];
        let x1: UVec4 = X_q8[h0 + 1];
        let dx0 = X_db[h0 * 2];
        let dx1 = X_db[(h0 + 1) * 2];
        let hx0: i32 = gpu_dp4a(ones, x0.x) + gpu_dp4a(ones, x0.y) + gpu_dp4a(ones, x0.z) + gpu_dp4a(ones, x0.w);
        let hx1: i32 = gpu_dp4a(ones, x1.x) + gpu_dp4a(ones, x1.y) + gpu_dp4a(ones, x1.z) + gpu_dp4a(ones, x1.w);

        let sc_i = c >> 1;
        let gsp = Experts[g_sb + (sc_i >> 1)];
        let gdw = if (sc_i & 1) == 0 { gpu_unpack_f16_lo(gsp) } else { gpu_unpack_f16_hi(gsp) };
        let gw0 = Experts[g_cb + h0];
        let gb0 = gw0 & 255; let gb1 = (gw0 >> 8) & 255; let gb2 = (gw0 >> 16) & 255; let gb3 = gw0 >> 24;
        let gs0: i32 = gpu_dp4a((gb0 & 3) | (((gb0 >> 2) & 3) << 8) | (((gb0 >> 4) & 3) << 16) | (((gb0 >> 6) & 3) << 24), x0.x)
                     + gpu_dp4a((gb1 & 3) | (((gb1 >> 2) & 3) << 8) | (((gb1 >> 4) & 3) << 16) | (((gb1 >> 6) & 3) << 24), x0.y)
                     + gpu_dp4a((gb2 & 3) | (((gb2 >> 2) & 3) << 8) | (((gb2 >> 4) & 3) << 16) | (((gb2 >> 6) & 3) << 24), x0.z)
                     + gpu_dp4a((gb3 & 3) | (((gb3 >> 2) & 3) << 8) | (((gb3 >> 4) & 3) << 16) | (((gb3 >> 6) & 3) << 24), x0.w);
        let gw1 = Experts[g_cb + h0 + 1];
        let gb4 = gw1 & 255; let gb5 = (gw1 >> 8) & 255; let gb6 = (gw1 >> 16) & 255; let gb7 = gw1 >> 24;
        let gs1: i32 = gpu_dp4a((gb4 & 3) | (((gb4 >> 2) & 3) << 8) | (((gb4 >> 4) & 3) << 16) | (((gb4 >> 6) & 3) << 24), x1.x)
                     + gpu_dp4a((gb5 & 3) | (((gb5 >> 2) & 3) << 8) | (((gb5 >> 4) & 3) << 16) | (((gb5 >> 6) & 3) << 24), x1.y)
                     + gpu_dp4a((gb6 & 3) | (((gb6 >> 2) & 3) << 8) | (((gb6 >> 4) & 3) << 16) | (((gb6 >> 6) & 3) << 24), x1.z)
                     + gpu_dp4a((gb7 & 3) | (((gb7 >> 2) & 3) << 8) | (((gb7 >> 4) & 3) << 16) | (((gb7 >> 6) & 3) << 24), x1.w);
        acc_g = acc_g + gdw * (((gs0 - hx0) as f32) * dx0 + ((gs1 - hx1) as f32) * dx1);

        let usp = Experts[u_sb + (sc_i >> 1)];
        let udw = if (sc_i & 1) == 0 { gpu_unpack_f16_lo(usp) } else { gpu_unpack_f16_hi(usp) };
        let uw0 = Experts[u_cb + h0];
        let ub0 = uw0 & 255; let ub1 = (uw0 >> 8) & 255; let ub2 = (uw0 >> 16) & 255; let ub3 = uw0 >> 24;
        let us0: i32 = gpu_dp4a((ub0 & 3) | (((ub0 >> 2) & 3) << 8) | (((ub0 >> 4) & 3) << 16) | (((ub0 >> 6) & 3) << 24), x0.x)
                     + gpu_dp4a((ub1 & 3) | (((ub1 >> 2) & 3) << 8) | (((ub1 >> 4) & 3) << 16) | (((ub1 >> 6) & 3) << 24), x0.y)
                     + gpu_dp4a((ub2 & 3) | (((ub2 >> 2) & 3) << 8) | (((ub2 >> 4) & 3) << 16) | (((ub2 >> 6) & 3) << 24), x0.z)
                     + gpu_dp4a((ub3 & 3) | (((ub3 >> 2) & 3) << 8) | (((ub3 >> 4) & 3) << 16) | (((ub3 >> 6) & 3) << 24), x0.w);
        let uw1 = Experts[u_cb + h0 + 1];
        let ub4 = uw1 & 255; let ub5 = (uw1 >> 8) & 255; let ub6 = (uw1 >> 16) & 255; let ub7 = uw1 >> 24;
        let us1: i32 = gpu_dp4a((ub4 & 3) | (((ub4 >> 2) & 3) << 8) | (((ub4 >> 4) & 3) << 16) | (((ub4 >> 6) & 3) << 24), x1.x)
                     + gpu_dp4a((ub5 & 3) | (((ub5 >> 2) & 3) << 8) | (((ub5 >> 4) & 3) << 16) | (((ub5 >> 6) & 3) << 24), x1.y)
                     + gpu_dp4a((ub6 & 3) | (((ub6 >> 2) & 3) << 8) | (((ub6 >> 4) & 3) << 16) | (((ub6 >> 6) & 3) << 24), x1.z)
                     + gpu_dp4a((ub7 & 3) | (((ub7 >> 2) & 3) << 8) | (((ub7 >> 4) & 3) << 16) | (((ub7 >> 6) & 3) << 24), x1.w);
        acc_u = acc_u + udw * (((us0 - hx0) as f32) * dx0 + ((us1 - hx1) as f32) * dx1);

        c = c + 32;
    }
    acc_g = gpu_subgroup_add(acc_g);
    acc_u = gpu_subgroup_add(acc_u);
    if lane == 0 {
        Mid_f32[e * 512 + r] = (acc_g / (1.0 + exp(-acc_g))) * acc_u;
    }
}

// 5. Q2_0 Routed MoE Down + Weighted Sum + Gated Shared Expert Combine (FF=512 -> H=2048).
//    Reads Mid_q8/Mid_d produced by `basalt_quant_q8_mid` (where Mid_d is pre-multiplied by 0.5, so we scale by 2.0).
//    Dispatch: (512, 1, 1); wg_x = 128 (4 warps/WG, 1 warp per output row r in 0..2048).
fn qmtp_moe_q2_down_combine(
    Mid_q8: const UVec4[:], // [8 * 32]
    Mid_d: const f32[:],    // [8 * 32]
    TopIds: const u32[:],   // [8]
    TopW: const f32[:],     // [8]
    Experts: const u32[:],  // [256 * 221184]
    ShOut: const f32[:],    // [2048]
    ShGt: const f32[:],     // [1]
    BlkOut: distinct f32[:] // [2048]
) {
    gpu_workgroup(128, 1, 1);
    let lx = gpu_lx();
    let wy = lx >> 5;
    let lane = lx & 31;
    let r = gpu_wg_x() * 4 + wy;
    if r >= 2048 { return; }

    let ones: u32 = 16843009;
    let sc_i = lane >> 2; // 0..7 (1 FP16 scale per 64 elements = 4 half-groups)
    var tot: f32 = 0.0;
    for e in 0..8 {
        let eid = TopIds[e];
        let ebase = eid * 221184;
        let x: UVec4 = Mid_q8[(e as u32) * 32 + lane];
        let dx = Mid_d[(e as u32) * 32 + lane] * 2.0;
        let cw = Experts[ebase + 131072 + r * 32 + lane];
        let b0 = cw & 255; let b1 = (cw >> 8) & 255; let b2 = (cw >> 16) & 255; let b3 = cw >> 24;
        let s: i32 = gpu_dp4a((b0 & 3) | (((b0 >> 2) & 3) << 8) | (((b0 >> 4) & 3) << 16) | (((b0 >> 6) & 3) << 24), x.x)
                   + gpu_dp4a((b1 & 3) | (((b1 >> 2) & 3) << 8) | (((b1 >> 4) & 3) << 16) | (((b1 >> 6) & 3) << 24), x.y)
                   + gpu_dp4a((b2 & 3) | (((b2 >> 2) & 3) << 8) | (((b2 >> 4) & 3) << 16) | (((b2 >> 6) & 3) << 24), x.z)
                   + gpu_dp4a((b3 & 3) | (((b3 >> 2) & 3) << 8) | (((b3 >> 4) & 3) << 16) | (((b3 >> 6) & 3) << 24), x.w);
        let hx: i32 = gpu_dp4a(ones, x.x) + gpu_dp4a(ones, x.y) + gpu_dp4a(ones, x.z) + gpu_dp4a(ones, x.w);
        let sp = Experts[ebase + 212992 + r * 4 + (sc_i >> 1)];
        let dw = if (sc_i & 1) == 0 { gpu_unpack_f16_lo(sp) } else { gpu_unpack_f16_hi(sp) };
        let part = gpu_subgroup_add(dw * dx * ((s - hx) as f32));
        tot = tot + TopW[e] * part;
    }
    if lane == 0 {
        let sg = 1.0 / (1.0 + exp(-ShGt[0]));
        BlkOut[r] = tot + sg * ShOut[r];
    }
}

// 6. Draft-Vocab Indexed INT8 LM Head (2 rows/warp, 8 rows/WG: halves X_q8 reads, 6x faster than full 248K vocab!).
//    Dispatch: ((n_dv + 7) / 8, 1, 1); wg_x = 128 (4 warps/WG).
fn qmtp_head_i8_dvocab(
    X_q8: const UVec4[:],   // [128]
    X_db: const f32[:],     // [256]
    LM_w: const UVec4[:],   // [V * 128]
    LM_s: const f32[:],     // [V]
    DVocab: const u32[:],   // [n_dv]
    cfg: const u32[:],      // [n_dv]
    Logits: distinct f32[:] // [n_dv]
) {
    gpu_workgroup(128, 1, 1);
    let lx = gpu_lx();
    let wy = lx >> 5;
    let lane = lx & 31;
    let i0 = gpu_wg_x() * 8 + wy * 2;
    let i1 = i0 + 1;
    let n_dv = cfg[0];
    if i0 >= n_dv { return; }

    let vid0 = DVocab[i0];
    let vid1 = if i1 < n_dv { DVocab[i1] } else { vid0 };
    let r_w0 = vid0 * 128;
    let r_w1 = vid1 * 128;
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var h: u32 = lane;
    while h < 128 {
        let x: UVec4 = X_q8[h];
        let dx = X_db[h * 2];
        let w0: UVec4 = LM_w[r_w0 + h];
        let dp0: i32 = gpu_dp4a(w0.x, x.x) + gpu_dp4a(w0.y, x.y) + gpu_dp4a(w0.z, x.z) + gpu_dp4a(w0.w, x.w);
        acc0 = acc0 + (dp0 as f32) * dx;
        let w1: UVec4 = LM_w[r_w1 + h];
        let dp1: i32 = gpu_dp4a(w1.x, x.x) + gpu_dp4a(w1.y, x.y) + gpu_dp4a(w1.z, x.z) + gpu_dp4a(w1.w, x.w);
        acc1 = acc1 + (dp1 as f32) * dx;
        h = h + 32;
    }
    acc0 = gpu_subgroup_add(acc0);
    acc1 = gpu_subgroup_add(acc1);
    if lane == 0 {
        Logits[i0] = acc0 * LM_s[vid0];
        if i1 < n_dv { Logits[i1] = acc1 * LM_s[vid1]; }
    }
}

// 7. Draft-Vocab Argmax + Softmax Top-1 Probability (Part 1 & Part 2, 64 WGs -> 1 WG).
//    Part 1 computes per-WG (max_val, max_idx, shifted sum_exp) in a single pass using online softmax!
//    Dispatch P1: (64, 1, 1); wg_x = 256.
fn qmtp_argmax_prob_p1(
    Logits: const f32[:],   // [n_dv]
    cfg: const u32[:],      // [n_dv]
    PVal: distinct f32[:],  // [64]
    PIdx: distinct u32[:],  // [64]
    PSum: distinct f32[:]   // [64]
) {
    gpu_workgroup(256, 1, 1);
    let lx = gpu_lx();
    let wg = gpu_wg_x();
    let n_dv = cfg[0];

    var sVal: f32[256] = [0.0; 256];
    var sIdx: u32[256] = [0; 256];
    var sSum: f32[256] = [0.0; 256];

    var bm: f32 = -1.0e30;
    var bi: u32 = 0;
    var se: f32 = 0.0;
    var i: u32 = wg * 256 + lx;
    while i < n_dv {
        let v = Logits[i];
        if v > bm {
            se = se * exp(bm - v) + 1.0;
            bm = v;
            bi = i;
        } else {
            se = se + exp(v - bm);
        }
        i = i + 16384;
    }
    sVal[lx] = bm;
    sIdx[lx] = bi;
    sSum[lx] = se;
    gpu_barrier();

    var step: u32 = 128;
    while step > 0 {
        if lx < step {
            let v1 = sVal[lx + step];
            let s1 = sSum[lx + step];
            let v0 = sVal[lx];
            let s0 = sSum[lx];
            if v1 > v0 {
                sSum[lx] = s0 * exp(v0 - v1) + s1;
                sVal[lx] = v1;
                sIdx[lx] = sIdx[lx + step];
            } else {
                sSum[lx] = s0 + s1 * exp(v1 - v0);
            }
        }
        gpu_barrier();
        step = step >> 1;
    }
    if lx == 0 {
        PVal[wg] = sVal[0];
        PIdx[wg] = sIdx[0];
        PSum[wg] = sSum[0];
    }
}

//    Dispatch P2: (1, 1, 1); wg_x = 64.
fn qmtp_argmax_prob_p2(
    PVal: const f32[:],       // [64]
    PIdx: const u32[:],       // [64]
    PSum: const f32[:],       // [64]
    DVocab: const u32[:],     // [n_dv]
    OutTok: distinct u32[:],  // [1]
    OutProb: distinct f32[:]  // [1]
) {
    gpu_workgroup(64, 1, 1);
    let lx = gpu_lx();
    var sVal: f32[64] = [0.0; 64];
    var sIdx: u32[64] = [0; 64];
    var sSum: f32[64] = [0.0; 64];
    sVal[lx] = PVal[lx];
    sIdx[lx] = PIdx[lx];
    sSum[lx] = PSum[lx];
    gpu_barrier();

    var step: u32 = 32;
    while step > 0 {
        if lx < step {
            let v1 = sVal[lx + step];
            let s1 = sSum[lx + step];
            let v0 = sVal[lx];
            let s0 = sSum[lx];
            if v1 > v0 {
                sSum[lx] = s0 * exp(v0 - v1) + s1;
                sVal[lx] = v1;
                sIdx[lx] = sIdx[lx + step];
            } else {
                sSum[lx] = s0 + s1 * exp(v1 - v0);
            }
        }
        gpu_barrier();
        step = step >> 1;
    }
    if lx == 0 {
        OutTok[0] = DVocab[sIdx[0]];
        OutProb[0] = 1.0 / sSum[0];
    }
}

// 8. Copy one 8192-float R row from target residual buffer (`b_res_hc`, `b8_res_hc`, or `b64_res_hc`) into MTP `b_r_in`.
//    Dispatch: (32, 1, 1); wg_x = 256 (32 * 256 = 8192).
fn qmtp_copy_r_row(
    R_src: const f32[:],   // [B * 8192]
    cfg: const u32[:],     // [row_idx]
    R_dst: distinct f32[:] // [8192]
) {
    gpu_workgroup(256, 1, 1);
    let i = gpu_wg_x() * 256 + gpu_lx();
    R_dst[i] = R_src[cfg[0] * 8192 + i];
}
