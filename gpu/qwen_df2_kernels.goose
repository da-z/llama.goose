// llama.goose: Qwen4-35B-A3B / Pack of Pups 5-Layer DFlash-2 Drafter Shaders (C=2048, Q8_0, B=8).
//
// Loads directly from `.basalt`'s `dflash2` section (only 294 MB VRAM -> ~0.5 ms per 8-token draft!).
// Reuses `pups_gemm_q8_0_b8` for all Q8_0 matmuls (fc, q/k/v/o, gate/up/down, lm_head).

import llama_core from "../core";

// 1. Quantize 5-layer concatenated target features [B * 10240] -> Q8_1 (Dispatch: (40, B, 1); wg_x = 256)
fn qdf2_quant_feat_b8(
    Feat: const f32[:],   // [B * 10240]
    F_q8: u32[:],         // [B * 2560]
    F_db: f32[:]          // [B * 1280]
) {
    gpu_workgroup(256, 1, 1);
    let lx = gpu_lx();
    let wg = gpu_wg_x();
    let b = gpu_wg_y();
    let col = wg * 256 + lx;
    let g_in_wg = lx >> 4;
    let l16 = lx & 15;
    let g_glob = b * 640 + wg * 16 + g_in_wg;

    var sAmax: f32[256] = [0.0; 256];
    var sGrp: f32[16] = [0.0; 16];
    var sTmp: u32[256] = [0; 256];
    let v = Feat[b * 10240 + col];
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
    if qi > 127 { qi = 127; } if qi < -127 { qi = -127; }
    sTmp[lx] = (qi & 255) as u32;
    gpu_barrier();
    if (l16 & 3) == 0 {
        F_q8[g_glob * 4 + (l16 >> 2)] = sTmp[lx] | (sTmp[lx + 1] << 8) | (sTmp[lx + 2] << 16) | (sTmp[lx + 3] << 24);
    }
    if l16 == 0 {
        F_db[g_glob * 2] = d;
        F_db[g_glob * 2 + 1] = 0.0;
    }
}

// 2. RMSNorm + Q8_1 (C=2048, Dispatch: (1, B, 1); wg_x = 256)
fn qdf2_rmsnorm_q8_b8(
    X: const f32[:],      // [B * 2048]
    W: const f32[:],      // [total_norms * 2048]
    Y: distinct f32[:],   // [B * 2048]
    Y_q8: distinct u32[:],// [B * 512]
    Y_db: distinct f32[:],// [B * 256]
    cfg: const u32[:]     // [w_off]
) {
    gpu_workgroup(256, 1, 1);
    let lx = gpu_lx();
    let b = gpu_wg_y();
    let w_off = cfg[0];
    let lane = lx & 31;
    let wy = lx >> 5;
    let xbase = b * 2048;

    var sWarp: f32[8] = [0.0; 8];
    var sInv: f32[1] = [0.0; 1];
    var sAmax: f32[256] = [0.0; 256];
    var sGrp: f32[16] = [0.0; 16];
    var sTmp: u32[256] = [0; 256];

    var sq: f32 = 0.0;
    var k: u32 = lx;
    while k < 2048 { let v = X[xbase + k]; sq = sq + v * v; k = k + 256; }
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

    let g_in_wg = lx >> 4;
    let l16 = lx & 15;
    var pass: u32 = 0;
    while pass < 8 {
        let g = pass * 16 + g_in_wg;
        let col = g * 16 + l16;
        let v = X[xbase + col] * inv * W[w_off + col];
        Y[xbase + col] = v;
        sAmax[lx] = abs(v);
        gpu_barrier();
        if l16 == 0 {
            let gb = g_in_wg * 16;
            var am: f32 = 0.0;
            for j in 0..16 { let xv = sAmax[gb + j]; if xv > am { am = xv; } }
            sGrp[g_in_wg] = am;
        }
        gpu_barrier();
        let am = sGrp[g_in_wg];
        let d = am * 0.00787401575;
        let inv_d = if am > 1.0e-12 { 127.0 / am } else { 0.0 };
        var qi = floor(v * inv_d + 0.5) as i32;
        if qi > 127 { qi = 127; } if qi < -127 { qi = -127; }
        sTmp[lx] = (qi & 255) as u32;
        gpu_barrier();
        let g_glob = b * 128 + g;
        if (l16 & 3) == 0 {
            Y_q8[g_glob * 4 + (l16 >> 2)] = sTmp[lx] | (sTmp[lx + 1] << 8) | (sTmp[lx + 2] << 16) | (sTmp[lx + 3] << 24);
        }
        if l16 == 0 {
            Y_db[g_glob * 2] = d;
            Y_db[g_glob * 2 + 1] = 0.0;
        }
        gpu_barrier();
        pass = pass + 1;
    }
}

// 3. Inject Target KV into DFlash-2 KV Cache (Dispatch: (2, 8, 1); wg_x = 128)
//    Only active when b < n_acc (workgroup-uniform early exit!)
fn qdf2_kv_inject(
    K_in: const f32[:],    // [8 * 256]
    V_in: const f32[:],    // [8 * 256]
    K_norm: const f32[:],  // [5 * 128]
    CosSin: const f32[:],  // [max_seq * 128] (64 pairs, full RoPE d_h=128, theta=1e7)
    DynInj: const u32[:],  // [inj_pos, n_acc]
    K_cache: u32[:],       // [5 * max_seq * 128] (packed 2xF16!)
    V_cache: u32[:],       // [5 * max_seq * 128] (packed 2xF16!)
    cfg: const u32[:]      // [layer, max_seq]
) {
    gpu_workgroup(128, 1, 1);
    let d = gpu_lx();
    let kvh = gpu_wg_x();
    let b = gpu_wg_y();
    let n_acc = DynInj[1];
    if b >= n_acc { return; }

    let l = cfg[0];
    let max_seq = cfg[1];
    let pos = DynInj[0] + b;
    let lane = d & 31;
    let wy = d >> 5;

    var sK: f32[128] = [0.0; 128];
    var sWarp: f32[4] = [0.0; 4];
    let k0 = K_in[b * 256 + kvh * 128 + d];
    let ksq = gpu_subgroup_add(k0 * k0);
    if lane == 0 { sWarp[wy] = ksq; }
    gpu_barrier();
    let ktot = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3];
    sK[d] = k0 / sqrt(llama_rmsnorm_denom(ktot * 0.0078125, 0.000001)) * K_norm[l * 128 + d];
    gpu_barrier();

    if d < 64 {
        let cs_c = CosSin[pos * 128 + d * 2];
        let cs_s = CosSin[pos * 128 + d * 2 + 1];
        let ka = sK[d]; let kb = sK[d + 64];
        sK[d]      = ka * cs_c - kb * cs_s;
        sK[d + 64] = kb * cs_c + ka * cs_s;
    }
    gpu_barrier();

    if d < 64 {
        let kv_off = (l * max_seq + pos) * 128 + kvh * 64 + d;
        let vb = b * 256 + kvh * 128 + d * 2;
        K_cache[kv_off] = gpu_pack_f16(sK[d * 2], sK[d * 2 + 1]);
        V_cache[kv_off] = gpu_pack_f16(V_in[vb], V_in[vb + 1]);
    }
}

// 4. Draft KV Write into scratch [8 * 256] (Dispatch: (2, 8, 1); wg_x = 128)
fn qdf2_draft_kv_b8(
    K_in: const f32[:],    // [8 * 256]
    V_in: const f32[:],    // [8 * 256]
    K_norm: const f32[:],  // [5 * 128]
    CosSin: const f32[:],  // [max_seq * 128]
    DynDrf: const u32[:],  // [pos, B]
    K_drf: f32[:],         // [8 * 256]
    V_drf: f32[:],         // [8 * 256]
    cfg: const u32[:]      // [layer]
) {
    gpu_workgroup(128, 1, 1);
    let d = gpu_lx();
    let kvh = gpu_wg_x();
    let b = gpu_wg_y();
    let l = cfg[0];
    let pos = DynDrf[0] + b;
    let lane = d & 31;
    let wy = d >> 5;

    var sK: f32[128] = [0.0; 128];
    var sWarp: f32[4] = [0.0; 4];
    let k0 = K_in[b * 256 + kvh * 128 + d];
    let ksq = gpu_subgroup_add(k0 * k0);
    if lane == 0 { sWarp[wy] = ksq; }
    gpu_barrier();
    let ktot = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3];
    sK[d] = k0 / sqrt(llama_rmsnorm_denom(ktot * 0.0078125, 0.000001)) * K_norm[l * 128 + d];
    gpu_barrier();

    if d < 64 {
        let cs_c = CosSin[pos * 128 + d * 2];
        let cs_s = CosSin[pos * 128 + d * 2 + 1];
        let ka = sK[d]; let kb = sK[d + 64];
        sK[d]      = ka * cs_c - kb * cs_s;
        sK[d + 64] = kb * cs_c + ka * cs_s;
    }
    gpu_barrier();

    let off = b * 256 + kvh * 128 + d;
    K_drf[off] = sK[d];
    V_drf[off] = V_in[off];
}

// 5. Causal DFlash-2 Attention (context [0..pos-1] + draft [0..b], Dispatch: (16, 8, 1); wg_x = 128)
fn qdf2_attn_b8(
    Q_in: const f32[:],    // [8 * 2048]
    Q_norm: const f32[:],  // [5 * 128]
    CosSin: const f32[:],  // [max_seq * 128]
    K_cache: const u32[:], // [5 * max_seq * 128] (packed 2xF16!)
    V_cache: const u32[:], // [5 * max_seq * 128] (packed 2xF16!)
    K_drf: const f32[:],   // [8 * 256]
    V_drf: const f32[:],   // [8 * 256]
    DynDrf: const u32[:],  // [pos, B]
    Out_q8: u32[:],        // [8 * 512]
    Out_db: f32[:],        // [8 * 256]
    cfg: const u32[:]      // [layer, max_seq]
) {
    gpu_workgroup(128, 1, 1);
    let d = gpu_lx();
    let h = gpu_wg_x();
    let b = gpu_wg_y();
    let l = cfg[0];
    let max_seq = cfg[1];
    let kvh = h >> 3;
    let base_pos = DynDrf[0];
    let pos = base_pos + b;
    let total_len = base_pos + b + 1;
    let lane = d & 31;
    let wy = d >> 5;

    var sQ: f32[128] = [0.0; 128];
    var sTile: f32[4] = [0.0; 4];
    var sWarp: f32[4] = [0.0; 4];
    var sAmax: f32[128] = [0.0; 128];
    var sGrp: f32[8] = [0.0; 8];
    var sTmp: u32[128] = [0; 128];

    let q0 = Q_in[b * 2048 + h * 128 + d];
    let qsq = gpu_subgroup_add(q0 * q0);
    if lane == 0 { sWarp[wy] = qsq; }
    gpu_barrier();
    let qtot = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3];
    sQ[d] = q0 / sqrt(llama_rmsnorm_denom(qtot * 0.0078125, 0.000001)) * Q_norm[l * 128 + d];
    gpu_barrier();

    if d < 64 {
        let cs_c = CosSin[pos * 128 + d * 2];
        let cs_s = CosSin[pos * 128 + d * 2 + 1];
        let qa = sQ[d]; let qb = sQ[d + 64];
        sQ[d]      = qa * cs_c - qb * cs_s;
        sQ[d + 64] = qb * cs_c + qa * cs_s;
    }
    gpu_barrier();

    let kv_base: u32 = l * max_seq * 128 + kvh * 64 + (d >> 1);
    let is_hi: u32 = d & 1;
    let q_my = sQ[d];
    var sW4: f32[16] = [0.0; 16]; // 4 tokens x 4 warps -> 4x fewer barriers!
    var run_m: f32 = -1.0e30;
    var run_l: f32 = 0.0;
    var y: f32 = 0.0;
    var t: u32 = 0;
    while t + 4 <= total_len {
        let pk0: u32 = if t < base_pos { K_cache[kv_base + t * 128] } else { 0 };
        let pk1: u32 = if (t + 1) < base_pos { K_cache[kv_base + (t + 1) * 128] } else { 0 };
        let pk2: u32 = if (t + 2) < base_pos { K_cache[kv_base + (t + 2) * 128] } else { 0 };
        let pk3: u32 = if (t + 3) < base_pos { K_cache[kv_base + (t + 3) * 128] } else { 0 };
        let k0: f32 = if t < base_pos { if is_hi != 0 { gpu_unpack_f16_hi(pk0) } else { gpu_unpack_f16_lo(pk0) } } else { K_drf[(t - base_pos) * 256 + kvh * 128 + d] };
        let k1: f32 = if (t + 1) < base_pos { if is_hi != 0 { gpu_unpack_f16_hi(pk1) } else { gpu_unpack_f16_lo(pk1) } } else { K_drf[(t + 1 - base_pos) * 256 + kvh * 128 + d] };
        let k2: f32 = if (t + 2) < base_pos { if is_hi != 0 { gpu_unpack_f16_hi(pk2) } else { gpu_unpack_f16_lo(pk2) } } else { K_drf[(t + 2 - base_pos) * 256 + kvh * 128 + d] };
        let k3: f32 = if (t + 3) < base_pos { if is_hi != 0 { gpu_unpack_f16_hi(pk3) } else { gpu_unpack_f16_lo(pk3) } } else { K_drf[(t + 3 - base_pos) * 256 + kvh * 128 + d] };
        let d0 = gpu_subgroup_add(q_my * k0);
        let d1 = gpu_subgroup_add(q_my * k1);
        let d2 = gpu_subgroup_add(q_my * k2);
        let d3 = gpu_subgroup_add(q_my * k3);
        if lane == 0 {
            sW4[0 * 4 + wy] = d0;
            sW4[1 * 4 + wy] = d1;
            sW4[2 * 4 + wy] = d2;
            sW4[3 * 4 + wy] = d3;
        }
        gpu_barrier();
        if d < 4 {
            let off = d * 4;
            sTile[d] = (sW4[off] + sW4[off + 1] + sW4[off + 2] + sW4[off + 3]) * 0.0883883476;
        }
        gpu_barrier();
        var tm: f32 = run_m;
        for j in 0..4 { if sTile[j] > tm { tm = sTile[j]; } }
        let alpha: f32 = exp(run_m - tm);
        y = y * alpha;
        run_l = run_l * alpha;
        for j in 0..4 {
            let tj: u32 = t + (j as u32);
            let p: f32 = exp(llama_softmax_shift(sTile[j], tm));
            let pv: u32 = if tj < base_pos { V_cache[kv_base + tj * 128] } else { 0 };
            let v_t: f32 = if tj < base_pos { if is_hi != 0 { gpu_unpack_f16_hi(pv) } else { gpu_unpack_f16_lo(pv) } } else { V_drf[(tj - base_pos) * 256 + kvh * 128 + d] };
            y = y + p * v_t;
            run_l = run_l + p;
        }
        run_m = tm;
        gpu_barrier();
        t = t + 4;
    }
    while t < total_len {
        let pkt: u32 = if t < base_pos { K_cache[kv_base + t * 128] } else { 0 };
        let k_t: f32 = if t < base_pos { if is_hi != 0 { gpu_unpack_f16_hi(pkt) } else { gpu_unpack_f16_lo(pkt) } } else { K_drf[(t - base_pos) * 256 + kvh * 128 + d] };
        let dot = gpu_subgroup_add(q_my * k_t);
        if lane == 0 { sWarp[wy] = dot; }
        gpu_barrier();
        let sc: f32 = (sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3]) * 0.0883883476;
        let tm: f32 = if sc > run_m { sc } else { run_m };
        let alpha: f32 = exp(run_m - tm);
        let p: f32 = exp(llama_softmax_shift(sc, tm));
        let pvt: u32 = if t < base_pos { V_cache[kv_base + t * 128] } else { 0 };
        let v_t: f32 = if t < base_pos { if is_hi != 0 { gpu_unpack_f16_hi(pvt) } else { gpu_unpack_f16_lo(pvt) } } else { V_drf[(t - base_pos) * 256 + kvh * 128 + d] };
        y = y * alpha + p * v_t;
        run_l = run_l * alpha + p;
        run_m = tm;
        gpu_barrier();
        t = t + 1;
    }
    y = y / run_l;

    let g_in_wg = d >> 4;
    let l16 = d & 15;
    let g_glob = b * 128 + h * 8 + g_in_wg;
    sAmax[d] = abs(y);
    gpu_barrier();
    if l16 == 0 {
        let gb = g_in_wg * 16;
        var am: f32 = 0.0;
        for j in 0..16 { let xv = sAmax[gb + j]; if xv > am { am = xv; } }
        sGrp[g_in_wg] = am;
    }
    gpu_barrier();
    let am = sGrp[g_in_wg];
    let dq = am * 0.00787401575;
    let inv_d = if am > 1.0e-12 { 127.0 / am } else { 0.0 };
    var qi = floor(y * inv_d + 0.5) as i32;
    if qi > 127 { qi = 127; } if qi < -127 { qi = -127; }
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

// 6a. Pre-Sublayer Causal 2-Tap Dynamic Conv + Q8_1 Quantize (Dispatch: (8, 8, 1); wg_x = 256)
//     acc[b, c] = (Base_k[0,c] + K_proj[b, 0, g]) * X_in[b, c] + (b>0 ? (Base_k[1,c] + K_proj[b, 1, g]) * X_in[b-1, c] : 0)
fn qdf2_pre_conv_q8_b8(
    X_in: const f32[:],   // [8 * 2048] (RMSNormed input)
    K_proj: const f32[:], // [8 * 512] ([4, 128])
    Base_k: const f32[:], // [10 * 4 * 2048]
    Out_q8: u32[:],       // [8 * 512]
    Out_db: f32[:],       // [8 * 256]
    cfg: const u32[:]     // [base_off (slot * 8192)]
) {
    gpu_workgroup(256, 1, 1);
    let lx = gpu_lx();
    let wg = gpu_wg_x();
    let b = gpu_wg_y();
    let c = wg * 256 + lx;
    let boff = cfg[0];
    let grp = c >> 4;
    let kp = b * 512;

    var acc = (Base_k[boff + c] + K_proj[kp + grp]) * X_in[b * 2048 + c];
    if b >= 1 {
        acc = acc + (Base_k[boff + 2048 + c] + K_proj[kp + 128 + grp]) * X_in[(b - 1) * 2048 + c];
    }

    let g_in_wg = lx >> 4;
    let l16 = lx & 15;
    let g_glob = b * 128 + wg * 16 + g_in_wg;
    var sAmax: f32[256] = [0.0; 256];
    var sGrp: f32[16] = [0.0; 16];
    var sTmp: u32[256] = [0; 256];
    sAmax[lx] = abs(acc);
    gpu_barrier();
    if l16 == 0 {
        let gb = g_in_wg * 16;
        var am: f32 = 0.0;
        for j in 0..16 { let xv = sAmax[gb + j]; if xv > am { am = xv; } }
        sGrp[g_in_wg] = am;
    }
    gpu_barrier();
    let am = sGrp[g_in_wg];
    let d = am * 0.00787401575;
    let inv_d = if am > 1.0e-12 { 127.0 / am } else { 0.0 };
    var qi = floor(acc * inv_d + 0.5) as i32;
    if qi > 127 { qi = 127; } if qi < -127 { qi = -127; }
    sTmp[lx] = (qi & 255) as u32;
    gpu_barrier();
    if (l16 & 3) == 0 {
        Out_q8[g_glob * 4 + (l16 >> 2)] = sTmp[lx] | (sTmp[lx + 1] << 8) | (sTmp[lx + 2] << 16) | (sTmp[lx + 3] << 24);
    }
    if l16 == 0 {
        Out_db[g_glob * 2] = d;
        Out_db[g_glob * 2 + 1] = 0.0;
    }
}

// 6b. Post-Sublayer Causal 2-Tap Dynamic Conv + Residual Add! (Dispatch: (8, 8, 1); wg_x = 256)
//     Res[b, c] += (Base_k[2,c] + K_proj[b, 2, g]) * X_in[b, c] + (b>0 ? (Base_k[3,c] + K_proj[b, 3, g]) * X_in[b-1, c] : 0)
fn qdf2_dyn_conv_add_b8(
    X_in: const f32[:],   // [8 * 2048] (sublayer output)
    K_proj: const f32[:], // [8 * 512]
    Base_k: const f32[:], // [10 * 4 * 2048]
    Res: distinct f32[:], // [8 * 2048] (in-place residual add)
    cfg: const u32[:]     // [base_off (slot * 8192)]
) {
    gpu_workgroup(256, 1, 1);
    let c = gpu_wg_x() * 256 + gpu_lx();
    let b = gpu_wg_y();
    let boff = cfg[0];
    let grp = c >> 4;
    let kp = b * 512;

    var acc = (Base_k[boff + 2 * 2048 + c] + K_proj[kp + 256 + grp]) * X_in[b * 2048 + c];
    if b >= 1 {
        acc = acc + (Base_k[boff + 3 * 2048 + c] + K_proj[kp + 384 + grp]) * X_in[(b - 1) * 2048 + c];
    }
    Res[b * 2048 + c] = Res[b * 2048 + c] + acc;
}

// 7. Copy HC-mixed block input Cur [B * 2048] into Target_feat [B * 10240] at slot 0..4
//    Matches Basalt's `target_layers` tap (layer l's block input = output of layer l-1!).
//    Dispatch: (8, B, 1); wg_x = 256
fn qdf2_copy_tap_b8(
    Cur: const f32[:],       // [B * 2048]
    Target_feat: f32[:],     // [B * 10240]
    cfg: const u32[:]        // [feat_slot (0..4)]
) {
    gpu_workgroup(256, 1, 1);
    let c = gpu_wg_x() * 256 + gpu_lx();
    let b = gpu_wg_y();
    let slot = cfg[0];
    Target_feat[b * 10240 + slot * 2048 + c] = Cur[b * 2048 + c];
}

// 8. Batched F32-only RMSNorm for B <= 512 DFlash-2 KV prefill injection (Dispatch: (1, B, 1); wg_x = 256)
fn qdf2_rmsnorm_f32_b512(
    X: const f32[:],      // [B * 2048]
    W: const f32[:],      // [total_norms * 2048]
    DynInj: const u32[:], // [pos0, n_valid]
    cfg: const u32[:],    // [w_off]
    Y: distinct f32[:]    // [B * 2048]
) {
    gpu_workgroup(256, 1, 1);
    let b = gpu_wg_y();
    if b >= DynInj[1] { return; }
    let lx = gpu_lx();
    let w_off = cfg[0];
    let lane = lx & 31;
    let wy = lx >> 5;
    let xbase = b * 2048;

    var sWarp: f32[8] = [0.0; 8];
    var sInv: f32[1] = [0.0; 1];

    var sq: f32 = 0.0;
    var k: u32 = lx;
    while k < 2048 { let v = X[xbase + k]; sq = sq + v * v; k = k + 256; }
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
        Y[xbase + k] = X[xbase + k] * inv * W[w_off + k];
        k = k + 256;
    }
}
