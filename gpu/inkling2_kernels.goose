// llama.goose: Native Inkling 2 Mini (.basalt NVFP4 / MXFP8) Vulkan 1.4 GPU Kernels!
//
// Architecture: 24 physical layers -> 48 visits (prelude 0..5, loop 6..17 x 3, coda 18..23),
// C = 2304, H = 24, KV_H = 8, d_h = 128, H_ff_exp = 1152, 128 experts (Top-8 sigmoid + bias),
// Block AttnRes (block_size = 6), 4-tap causal ShortConv, relative bias + attention sink + gate,
// softcapped SwiGLU (gate=4.0, up=25.0), and 6-bank tiered NVFP4/MXFP8 MoE.

import llama_core;

fn ink2_tanh(x: f32) -> f32 {
    let ax: f32 = abs(x);
    if ax > 10.0 { return if x < 0.0 { -1.0 } else { 1.0 }; }
    let e: f32 = exp(-2.0 * ax);
    let r: f32 = (1.0 - e) / (1.0 + e);
    return if x < 0.0 { -r } else { r };
}

fn ink2_i8(w: u32, sh: u32) -> f32 {
    let b: u32 = (w >> sh) & 255;
    return (if b >= 128 { (b as i32) - 256 } else { b as i32 }) as f32;
}

fn ink2_nvfp4(nib: u32) -> f32 {
    let mag: u32 = nib & 7;
    var v: f32 = 0.0;
    if mag == 1 { v = 0.5; }
    else if mag == 2 { v = 1.0; }
    else if mag == 3 { v = 1.5; }
    else if mag == 4 { v = 2.0; }
    else if mag == 5 { v = 3.0; }
    else if mag == 6 { v = 4.0; }
    else if mag == 7 { v = 6.0; }
    return if (nib & 8) != 0 { -v } else { v };
}

// 1. RMSNorm: Y[0..2304] = rmsnorm(X[0..2304], W[w_off..], eps=1e-6)
//    Dispatch: (1, 1, 1); wg_x = 256 (9 elems/thread)
fn ink2_rmsnorm(
    X: const f32[:],
    W: const f32[:],
    cfg: const u32[:],     // [w_off_f32, dst_slot]
    States: f32[:]         // [8 * 2304]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let lane: u32 = lx & 31;
    let wy: u32 = lx >> 5;
    let w_off: u32 = cfg[0];
    let dst_off: u32 = cfg[1] * 2304;
    var sWarp: f32[8] = [0.0; 8];

    var ss: f32 = 0.0;
    var j: u32 = 0;
    while j < 9 {
        let c: u32 = lx + j * 256;
        let v: f32 = X[c];
        ss = ss + v * v;
        j = j + 1;
    }
    let ws: f32 = gpu_subgroup_add(ss);
    if lane == 0 { sWarp[wy] = ws; }
    gpu_barrier();
    let tot: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7];
    let inv: f32 = 1.0 / sqrt(llama_rmsnorm_denom(tot / 2304.0, 0.000001));
    j = 0;
    while j < 9 {
        let c: u32 = lx + j * 256;
        States[dst_off + c] = X[c] * inv * W[w_off + c];
        j = j + 1;
    }
}

// 2. Block AttnRes Mix + Optional RMSNorm!
//    Reads `n` state slots from States[slot * 2304], mixes with Queries[(q_base + q) * 2304],
//    optionally applies RMSNorm with Norms[(n_base + q) * 2304], writes Out[(out_base + q) * 2304].
//    cfg = [n, nq, s0, s1, s2, s3, s4, q_base, n_base, do_norm, out_base]
//    Dispatch: (nq, 1, 1); wg_x = 256
fn ink2_mix_norm(
    States: const f32[:],
    Queries: const f32[:],
    Norms: const f32[:],
    cfg: const u32[:],
    Out: f32[:]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let lane: u32 = lx & 31;
    let wy: u32 = lx >> 5;
    let q: u32 = gpu_wg_x();
    let n: u32 = cfg[0];
    let q_base: u32 = cfg[7];
    let n_base: u32 = cfg[8];
    let do_norm: u32 = cfg[9];
    let out_base: u32 = cfg[10];

    var sWarp: f32[8] = [0.0; 8];
    var sInv: f32[5] = [0.0; 5];
    var sDot: f32[5] = [0.0; 5];
    var sSc: f32[5] = [0.0; 5];
    var sW: f32[5] = [0.0; 5];
    var sMix: f32[2304] = [0.0; 2304];

    if n == 1 {
        let sb: u32 = cfg[2] * 2304;
        var j: u32 = 0;
        while j < 9 {
            let c: u32 = lx + j * 256;
            sMix[c] = States[sb + c];
            j = j + 1;
        }
    } else {
        let qb: u32 = (q_base + q) * 2304;
        var si: u32 = 0;
        while si < n {
            let sb: u32 = cfg[2 + si] * 2304;
            var ss: f32 = 0.0;
            var dd: f32 = 0.0;
            var j: u32 = 0;
            while j < 9 {
                let c: u32 = lx + j * 256;
                let xv: f32 = States[sb + c];
                ss = ss + xv * xv;
                dd = dd + xv * Queries[qb + c];
                j = j + 1;
            }
            let ws: f32 = gpu_subgroup_add(ss);
            if lane == 0 { sWarp[wy] = ws; }
            gpu_barrier();
            if lx == 0 {
                let tot: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7];
                sInv[si] = 1.0 / sqrt(llama_rmsnorm_denom(tot / 2304.0, 0.000001));
            }
            gpu_barrier();
            let wd: f32 = gpu_subgroup_add(dd);
            if lane == 0 { sWarp[wy] = wd; }
            gpu_barrier();
            if lx == 0 {
                sDot[si] = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7];
            }
            gpu_barrier();
            si = si + 1;
        }
        if lx == 0 {
            let inv_sqrt_e: f32 = 1.0 / 48.0; // sqrt(2304) = 48.0
            var mx: f32 = -1.0e30;
            var i: u32 = 0;
            while i < n {
                sSc[i] = sDot[i] * sInv[i] * inv_sqrt_e;
                if sSc[i] > mx { mx = sSc[i]; }
                i = i + 1;
            }
            var den: f32 = 0.0;
            i = 0;
            while i < n {
                sSc[i] = exp(llama_softmax_shift(sSc[i], mx));
                den = den + sSc[i];
                i = i + 1;
            }
            let inv_den: f32 = 1.0 / den;
            i = 0;
            while i < n {
                sW[i] = (sSc[i] * inv_den) * sInv[i];
                i = i + 1;
            }
        }
        gpu_barrier();
        var j: u32 = 0;
        while j < 9 {
            let c: u32 = lx + j * 256;
            var acc: f32 = 0.0;
            var i: u32 = 0;
            while i < n {
                acc = acc + sW[i] * States[cfg[2 + i] * 2304 + c];
                i = i + 1;
            }
            sMix[c] = acc;
            j = j + 1;
        }
    }
    gpu_barrier();

    let ob: u32 = (out_base + q) * 2304;
    if do_norm != 0 {
        var ss: f32 = 0.0;
        var j: u32 = 0;
        while j < 9 {
            let v: f32 = sMix[lx + j * 256];
            ss = ss + v * v;
            j = j + 1;
        }
        let ws: f32 = gpu_subgroup_add(ss);
        if lane == 0 { sWarp[wy] = ws; }
        gpu_barrier();
        let tot: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7];
        let inv: f32 = 1.0 / sqrt(llama_rmsnorm_denom(tot / 2304.0, 0.000001));
        let nb: u32 = (n_base + q) * 2304;
        j = 0;
        while j < 9 {
            let c: u32 = lx + j * 256;
            Out[ob + c] = sMix[c] * inv * Norms[nb + c];
            j = j + 1;
        }
    } else {
        var j: u32 = 0;
        while j < 9 {
            let c: u32 = lx + j * 256;
            Out[ob + c] = sMix[c];
            j = j + 1;
        }
    }
}

// 3. Loop Controller Pair Norm: pair[0..2304] = rmsnorm(dest), pair[2304..4608] = rmsnorm(msg)
//    cfg = [dest_slot, msg_slot]
//    Dispatch: (1, 1, 1); wg_x = 256
fn ink2_ctrl_pair_norm(
    Dest: const f32[:],
    Msg: const f32[:],
    cfg: const u32[:],
    Pair: f32[:]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let lane: u32 = lx & 31;
    let wy: u32 = lx >> 5;
    let db: u32 = cfg[0] * 2304;
    let mb: u32 = cfg[1] * 2304;
    var sW0: f32[8] = [0.0; 8];
    var sW1: f32[8] = [0.0; 8];

    var ss0: f32 = 0.0;
    var ss1: f32 = 0.0;
    var j: u32 = 0;
    while j < 9 {
        let c: u32 = lx + j * 256;
        let a: f32 = Dest[db + c];
        let b: f32 = Msg[mb + c];
        ss0 = ss0 + a * a;
        ss1 = ss1 + b * b;
        j = j + 1;
    }
    let w0: f32 = gpu_subgroup_add(ss0);
    let w1: f32 = gpu_subgroup_add(ss1);
    if lane == 0 { sW0[wy] = w0; sW1[wy] = w1; }
    gpu_barrier();
    let inv0: f32 = 1.0 / sqrt(llama_rmsnorm_denom((sW0[0] + sW0[1] + sW0[2] + sW0[3] + sW0[4] + sW0[5] + sW0[6] + sW0[7]) / 2304.0, 0.000001));
    let inv1: f32 = 1.0 / sqrt(llama_rmsnorm_denom((sW1[0] + sW1[1] + sW1[2] + sW1[3] + sW1[4] + sW1[5] + sW1[6] + sW1[7]) / 2304.0, 0.000001));
    j = 0;
    while j < 9 {
        let c: u32 = lx + j * 256;
        Pair[c] = Dest[db + c] * inv0;
        Pair[2304 + c] = Msg[mb + c] * inv1;
        j = j + 1;
    }
}

// 4. Loop Controller Blend + RMSNorm:
//    out[out_slot] = rmsnorm((1 - tanh(forget)) * dest + tanh(gain) * msg, norm_w, eps)
//    cfg = [dest_slot, msg_slot, norm_idx, out_slot]
//    Dispatch: (1, 1, 1); wg_x = 256
fn ink2_ctrl_blend_norm(
    Dest: const f32[:],
    Msg: const f32[:],
    Gain: const f32[:],
    Forget: const f32[:],
    Norms: const f32[:],
    cfg: const u32[:],
    Out: f32[:]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let lane: u32 = lx & 31;
    let wy: u32 = lx >> 5;
    let db: u32 = cfg[0] * 2304;
    let mb: u32 = cfg[1] * 2304;
    let nb: u32 = cfg[2] * 2304;
    let ob: u32 = cfg[3] * 2304;
    var sWarp: f32[8] = [0.0; 8];
    var sTmp: f32[2304] = [0.0; 2304];

    var ss: f32 = 0.0;
    var j: u32 = 0;
    while j < 9 {
        let c: u32 = lx + j * 256;
        let g: f32 = ink2_tanh(Gain[c]);
        let f: f32 = ink2_tanh(Forget[c]);
        let v: f32 = (1.0 - f) * Dest[db + c] + g * Msg[mb + c];
        sTmp[c] = v;
        ss = ss + v * v;
        j = j + 1;
    }
    let ws: f32 = gpu_subgroup_add(ss);
    if lane == 0 { sWarp[wy] = ws; }
    gpu_barrier();
    let inv: f32 = 1.0 / sqrt(llama_rmsnorm_denom((sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7]) / 2304.0, 0.000001));
    j = 0;
    while j < 9 {
        let c: u32 = lx + j * 256;
        Out[ob + c] = sTmp[c] * inv * Norms[nb + c];
        j = j + 1;
    }
}

// 5. Packed F16 GEMV (for loop controllers: W_f16 [N, K/2] packed 2xF16 -> Y[N])
//    cfg = [N, K, w_u32_off, x_off, y_off]
//    Dispatch: ((N + 3) / 4, 1, 1); wg_x = 128 (4 warps = 4 rows/WG)
fn ink2_gemv_f16(
    X: const f32[:],
    W_f16: const u32[:],
    cfg: const u32[:],
    Y: f32[:]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let row: u32 = gpu_wg_x() * 4 + wy;
    let N: u32 = cfg[0];
    let K: u32 = cfg[1];
    let w_off: u32 = cfg[2];
    let x_off: u32 = cfg[3];
    let y_off: u32 = cfg[4];
    if row >= N { return; }

    let k2: u32 = K >> 1;
    let rb: u32 = w_off + row * k2;
    var acc: f32 = 0.0;
    var p: u32 = lane;
    while p < k2 {
        let pk: u32 = W_f16[rb + p];
        acc = acc + gpu_unpack_f16_lo(pk) * X[x_off + p * 2] + gpu_unpack_f16_hi(pk) * X[x_off + p * 2 + 1];
        p = p + 32;
    }
    let sum: f32 = gpu_subgroup_add(acc);
    if lane == 0 { Y[y_off + row] = sum; }
}

// 6. Packed Q8_0 GEMV (group-32 int8x4 + packed 2xF16 scales): Y[y_off + row] = W[row] @ X[x_off..]
//    cfg = [N, K, w_u32_off, s_u32_off, x_off, y_off]
//    Dispatch: ((N + 3) / 4, 1, 1); wg_x = 128 (4 warps = 4 rows/WG)
fn ink2_gemv_q8(
    X: const f32[:],
    W_q8: const u32[:],
    W_sc: const u32[:],
    cfg: const u32[:],
    Y: f32[:]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let row: u32 = gpu_wg_x() * 4 + wy;
    let N: u32 = cfg[0];
    let K: u32 = cfg[1];
    let w_off: u32 = cfg[2];
    let s_off: u32 = cfg[3];
    let x_off: u32 = cfg[4];
    let y_off: u32 = cfg[5];
    if row >= N { return; }

    let k4: u32 = K >> 2;
    let ng: u32 = K >> 5;
    let ng2: u32 = ng >> 1;
    let rb: u32 = w_off + row * k4;
    let sb: u32 = s_off + row * ng2;
    var acc: f32 = 0.0;
    var widx: u32 = lane;
    while widx < k4 {
        let g: u32 = widx >> 3;
        let sw: u32 = W_sc[sb + (g >> 1)];
        let sc: f32 = if (g & 1) == 0 { gpu_unpack_f16_lo(sw) } else { gpu_unpack_f16_hi(sw) };
        let pk: u32 = W_q8[rb + widx];
        let xb: u32 = x_off + widx * 4;
        let d: f32 = ink2_i8(pk, 0) * X[xb + 0] + ink2_i8(pk, 8) * X[xb + 1]
                   + ink2_i8(pk, 16) * X[xb + 2] + ink2_i8(pk, 24) * X[xb + 3];
        acc = acc + d * sc;
        widx = widx + 32;
    }
    let sum: f32 = gpu_subgroup_add(acc);
    if lane == 0 { Y[y_off + row] = sum; }
}

// 7. Attention Prep (4-tap ShortConv on K & V, Q/K/Rel clips, tau_of, FP16 KV write, Conv-ring store)
//    Y_proj layout: [Q(3072), Gate(3072), Rel(384), Sink(24), K(1024), Ktaps(32), V(1024), Vtaps(32)]
//    cfg = [layer, visit_slot, is_full, kv_cap, kv_base_u32]
//    Dispatch: (8, 1, 1); wg_x = 128 (1 WG per KV head g=0..7; warp 0=K, warp 1=V, warp 2=Q0..1, warp 3=Q2+Rel+Sink)
fn ink2_attn_prep(
    Y_proj: const f32[:],
    K_conv: const f32[:],    // [24 * 1024 * 4]
    V_conv: const f32[:],    // [24 * 1024 * 4]
    Q_clip: const f32[:],    // [24 * 24 * 128]
    R_clip: const f32[:],    // [24 * 24 * 16]
    PosBuf: const u32[:],    // [pos]
    cfg: const u32[:],       // [layer, visit_slot, is_full, kv_cap, kv_base_u32]
    K_ring: f32[:],          // [48 * 4 * 1024]
    V_ring: f32[:],          // [48 * 4 * 1024]
    K_cache: u32[:],         // packed 2xF16
    V_cache: u32[:],         // packed 2xF16
    Q_out: f32[:],           // [24 * 128]
    R_out: f32[:],           // [24 * 16]
    Sink_out: f32[:]         // [24]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let g: u32 = gpu_wg_x();
    let l: u32 = cfg[0];
    let vslot: u32 = cfg[1];
    let is_full: u32 = cfg[2];
    let kv_cap: u32 = cfg[3];
    let kv_base: u32 = cfg[4];
    let pos: u32 = PosBuf[0];

    let qk_clip: f32 = 22.62741661;
    let rel_clip: f32 = 8.0;
    let eps: f32 = 0.000001;
    let ratio: f32 = ((pos + 1) as f32) / 8192.0;
    let tau: f32 = if is_full != 0 && ratio > 1.0 { 1.0 + 0.1 * log(ratio) } else { 1.0 };
    let inv_k: f32 = if is_full != 0 { 0.33333334 } else { 0.44721360 }; // 1/3 or 1/sqrt(5)

    if wy < 2 {
        let is_v: bool = (wy == 1);
        let y_off: u32 = if is_v { 7608 } else { 6552 }; // Q(3072)+Gate(3072)+Rel(384)+Sink(24)=6552; +K(1024)+Ktaps(32)=7608
        let tap_off: u32 = y_off + 1024 + g * 4;
        let ring_base: u32 = vslot * 4096;
        let conv_base: u32 = l * 4096;

        let dt0: f32 = if is_full != 0 { Y_proj[tap_off + 0] } else { 0.0 };
        let dt1: f32 = if is_full != 0 { Y_proj[tap_off + 1] } else { 0.0 };
        let dt2: f32 = if is_full != 0 { Y_proj[tap_off + 2] } else { 0.0 };
        let dt3: f32 = if is_full != 0 { Y_proj[tap_off + 3] } else { 0.0 };

        let p1_ok: bool = pos >= 1;
        let p2_ok: bool = pos >= 2;
        let p3_ok: bool = pos >= 3;
        let r1: u32 = if p1_ok { ((pos - 1) & 3) * 1024 } else { 0 };
        let r2: u32 = if p2_ok { ((pos - 2) & 3) * 1024 } else { 0 };
        let r3: u32 = if p3_ok { ((pos - 3) & 3) * 1024 } else { 0 };

        var v0: f32 = 0.0; var v1: f32 = 0.0; var v2: f32 = 0.0; var v3: f32 = 0.0;
        var raw0: f32 = 0.0; var raw1: f32 = 0.0; var raw2: f32 = 0.0; var raw3: f32 = 0.0;
        var ss: f32 = 0.0;
        var u: u32 = 0;
        while u < 4 {
            let c: u32 = g * 128 + lane * 4 + u;
            let x0: f32 = Y_proj[y_off + c];
            let x1: f32 = if p1_ok { (if is_v { V_ring[ring_base + r1 + c] } else { K_ring[ring_base + r1 + c] }) } else { 0.0 };
            let x2: f32 = if p2_ok { (if is_v { V_ring[ring_base + r2 + c] } else { K_ring[ring_base + r2 + c] }) } else { 0.0 };
            let x3: f32 = if p3_ok { (if is_v { V_ring[ring_base + r3 + c] } else { K_ring[ring_base + r3 + c] }) } else { 0.0 };
            let tb: u32 = conv_base + c * 4;
            let w0: f32 = (if is_v { V_conv[tb + 3] } else { K_conv[tb + 3] }) + dt0;
            let w1: f32 = (if is_v { V_conv[tb + 2] } else { K_conv[tb + 2] }) + dt1;
            let w2: f32 = (if is_v { V_conv[tb + 1] } else { K_conv[tb + 1] }) + dt2;
            let w3: f32 = (if is_v { V_conv[tb + 0] } else { K_conv[tb + 0] }) + dt3;
            let v: f32 = (w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + x0) * inv_k;
            if u == 0 { v0 = v; raw0 = x0; }
            else if u == 1 { v1 = v; raw1 = x0; }
            else if u == 2 { v2 = v; raw2 = x0; }
            else { v3 = v; raw3 = x0; }
            ss = ss + v * v;
            u = u + 1;
        }
        let tot: f32 = gpu_subgroup_add(ss);
        let kr_val: f32 = qk_clip / (sqrt(tot) + 1.0e-6);
        let kf_sc: f32 = if kr_val < 1.0 { kr_val } else { 1.0 };
        let vf_sc: f32 = 1.0 / sqrt(llama_rmsnorm_denom(tot / 128.0, eps));
        let f_sc: f32 = if is_v { vf_sc } else { kf_sc };
        let cell: u32 = pos % kv_cap;
        let dst: u32 = kv_base + (cell * 8 + g) * 64 + lane * 2;
        let pk0: u32 = gpu_pack_f16(v0 * f_sc, v1 * f_sc);
        let pk1: u32 = gpu_pack_f16(v2 * f_sc, v3 * f_sc);
        let rw_off: u32 = ring_base + (pos & 3) * 1024 + g * 128 + lane * 4;
        if is_v {
            V_cache[dst + 0] = pk0;
            V_cache[dst + 1] = pk1;
            V_ring[rw_off + 0] = raw0; V_ring[rw_off + 1] = raw1;
            V_ring[rw_off + 2] = raw2; V_ring[rw_off + 3] = raw3;
        } else {
            K_cache[dst + 0] = pk0;
            K_cache[dst + 1] = pk1;
            K_ring[rw_off + 0] = raw0; K_ring[rw_off + 1] = raw1;
            K_ring[rw_off + 2] = raw2; K_ring[rw_off + 3] = raw3;
        }
    } else {
        // Warp 2: Q heads 3g, 3g+1; Warp 3: Q head 3g+2 + Rel + Sink
        let h0: u32 = g * 3 + (if wy == 2 { 0 } else { 2 });
        let nh: u32 = if wy == 2 { 2 } else { 1 };
        var k: u32 = 0;
        while k < nh {
            let h: u32 = h0 + k;
            let q_off: u32 = h * 128 + lane * 4;
            let qc_off: u32 = l * 3072 + q_off;
            let q0: f32 = Y_proj[q_off + 0] * Q_clip[qc_off + 0];
            let q1: f32 = Y_proj[q_off + 1] * Q_clip[qc_off + 1];
            let q2: f32 = Y_proj[q_off + 2] * Q_clip[qc_off + 2];
            let q3: f32 = Y_proj[q_off + 3] * Q_clip[qc_off + 3];
            let tot: f32 = gpu_subgroup_add(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
            let r: f32 = qk_clip / (sqrt(tot) + 1.0e-6);
            let f_sc: f32 = (if r < 1.0 { r } else { 1.0 }) * tau;
            Q_out[q_off + 0] = q0 * f_sc;
            Q_out[q_off + 1] = q1 * f_sc;
            Q_out[q_off + 2] = q2 * f_sc;
            Q_out[q_off + 3] = q3 * f_sc;
            k = k + 1;
        }
        if wy == 3 {
            var rk: u32 = 0;
            while rk < 3 {
                let h: u32 = g * 3 + rk;
                let rv: f32 = if lane < 16 { Y_proj[6144 + h * 16 + lane] * R_clip[l * 384 + h * 16 + lane] } else { 0.0 };
                let rtot: f32 = gpu_subgroup_add(rv * rv);
                let rr: f32 = rel_clip / (sqrt(rtot) + 1.0e-6);
                let fr: f32 = (if rr < 1.0 { rr } else { 1.0 }) * tau;
                if lane < 16 { R_out[h * 16 + lane] = rv * fr; }
                if lane == 0 { Sink_out[h] = Y_proj[6528 + h]; }
                rk = rk + 1;
            }
        }
    }
}

// 8. Inkling 2 Attention Decode (24 Q heads, 8 KV heads, d_h=128, SWA=1024 or full, Rel bias, Sink, Output Gate!)
//    Dispatch: (24, 1, 1); wg_x = 64 (2 warps = 64 pairs of 2 dims = 128 dims!)
fn ink2_attn_decode(
    Q_in: const f32[:],      // [24 * 128]
    R_in: const f32[:],      // [24 * 16]
    Sink_in: const f32[:],   // [24]
    Y_proj: const f32[:],    // Gate at offset 3072
    Rel_tbl: const f32[:],   // [24 * 16 * 1024]
    K_cache: const u32[:],
    V_cache: const u32[:],
    PosBuf: const u32[:],    // [pos]
    cfg: const u32[:],       // [layer, is_full, kv_cap, kv_base_u32]
    Out: f32[:]              // [24 * 128]
) {
    gpu_workgroup(64, 1, 1);
    let d2: u32 = gpu_lx();
    let wy: u32 = d2 >> 5;
    let lane: u32 = d2 & 31;
    let h: u32 = gpu_wg_x();
    let g: u32 = h / 3;
    let l: u32 = cfg[0];
    let is_full: u32 = cfg[1];
    let kv_cap: u32 = cfg[2];
    let kv_base: u32 = cfg[3];
    let pos: u32 = PosBuf[0];

    let lo: u32 = if is_full == 0 && pos >= 1024 { pos - 1023 } else { 0 };
    let q_lo: f32 = Q_in[h * 128 + d2 * 2];
    let q_hi: f32 = Q_in[h * 128 + d2 * 2 + 1];
    let r_val: f32 = if d2 < 16 { R_in[h * 16 + d2] } else { 0.0 };
    let rel_lbase: u32 = l * 16384;

    var sWarp: f32[2] = [0.0; 2];
    var sRel: f32[1] = [0.0; 1];

    var run_m: f32 = Sink_in[h];
    var run_l: f32 = 1.0;
    var out_lo: f32 = 0.0;
    var out_hi: f32 = 0.0;

    var t: u32 = lo;
    while t <= pos {
        let cell: u32 = t % kv_cap;
        let k_pk: u32 = K_cache[kv_base + (cell * 8 + g) * 64 + d2];
        let dot_w: f32 = gpu_subgroup_add(q_lo * gpu_unpack_f16_lo(k_pk) + q_hi * gpu_unpack_f16_hi(k_pk));
        if lane == 0 { sWarp[wy] = dot_w; }
        let dist: u32 = pos - t;
        if wy == 0 {
            let rv: f32 = if lane < 16 && dist < 1024 { r_val * Rel_tbl[rel_lbase + lane * 1024 + dist] } else { 0.0 };
            let rsum: f32 = gpu_subgroup_add(rv);
            if lane == 0 { sRel[0] = rsum; }
        }
        gpu_barrier();
        let sc: f32 = (sWarp[0] + sWarp[1]) * 0.0883883476 + sRel[0];
        let tm: f32 = if sc > run_m { sc } else { run_m };
        let alpha: f32 = exp(run_m - tm);
        let p: f32 = exp(llama_softmax_shift(sc, tm));
        let v_pk: u32 = V_cache[kv_base + (cell * 8 + g) * 64 + d2];
        out_lo = out_lo * alpha + p * gpu_unpack_f16_lo(v_pk);
        out_hi = out_hi * alpha + p * gpu_unpack_f16_hi(v_pk);
        run_l = run_l * alpha + p;
        run_m = tm;
        gpu_barrier();
        t = t + 1;
    }

    let inv_l: f32 = 1.0 / run_l;
    let g_lo: f32 = Y_proj[3072 + h * 128 + d2 * 2];
    let g_hi: f32 = Y_proj[3072 + h * 128 + d2 * 2 + 1];
    Out[h * 128 + d2 * 2]     = (out_lo * inv_l) / (1.0 + exp(-g_lo));
    Out[h * 128 + d2 * 2 + 1] = (out_hi * inv_l) / (1.0 + exp(-g_hi));
}

// 9. Post-Sublayer 4-tap ShortConv + Residual Add + Ring Store!
//    cfg = [layer, visit_slot, add_mode (0=none/boundary, 1=add States[src_slot], 2=add Resid), src_slot, dst_mode (0=Resid, 1=States[dst_slot]), dst_slot]
//    Dispatch: (9, 1, 1); wg_x = 256 (2304 dims)
fn ink2_post_conv(
    X_in: const f32[:],      // [2304]
    Taps: const f32[:],      // [24 * 2304 * 4]
    PosBuf: const u32[:],    // [pos]
    cfg: const u32[:],
    Ring: f32[:],            // [48 * 4 * 2304]
    States: f32[:],          // [8 * 2304]
    Resid: f32[:]            // [2304]
) {
    gpu_workgroup(256, 1, 1);
    let c: u32 = gpu_gid_x();
    if c >= 2304 { return; }
    let l: u32 = cfg[0];
    let vslot: u32 = cfg[1];
    let add_mode: u32 = cfg[2];
    let src_slot: u32 = cfg[3];
    let dst_mode: u32 = cfg[4];
    let dst_slot: u32 = cfg[5];
    let pos: u32 = PosBuf[0];

    let ring_base: u32 = vslot * 9216;
    let x0: f32 = X_in[c];
    let x1: f32 = if pos >= 1 { Ring[ring_base + ((pos - 1) & 3) * 2304 + c] } else { 0.0 };
    let x2: f32 = if pos >= 2 { Ring[ring_base + ((pos - 2) & 3) * 2304 + c] } else { 0.0 };
    let x3: f32 = if pos >= 3 { Ring[ring_base + ((pos - 3) & 3) * 2304 + c] } else { 0.0 };
    let tb: u32 = (l * 2304 + c) * 4;
    let conv: f32 = (Taps[tb + 3] * x0 + Taps[tb + 2] * x1 + Taps[tb + 1] * x2 + Taps[tb + 0] * x3 + x0) * 0.44721360;
    Ring[ring_base + (pos & 3) * 2304 + c] = x0;

    var res: f32 = conv;
    if add_mode == 1 { res = res + States[src_slot * 2304 + c]; }
    else if add_mode == 2 { res = res + Resid[c]; }

    if dst_mode == 0 {
        Resid[c] = res;
    } else {
        States[dst_slot * 2304 + c] = res;
    }
}

// 10. Inkling 2 Router Top-8 (128 experts, F32 router [24 * 128 * 2304] + bias [24 * 128], sigmoid, scale=8.0)
//     Dispatch: (1, 1, 1); wg_x = 128 (1 thread per expert)
fn ink2_router_top8(
    X_in: const f32[:],      // [2304]
    Router: const f32[:],    // [24 * 128 * 2304]
    Bias: const f32[:],      // [24 * 128]
    cfg: const u32[:],       // [layer]
    Top_ids: u32[:],         // [8]
    Top_w: f32[:]            // [8]
) {
    gpu_workgroup(128, 1, 1);
    let e: u32 = gpu_lx();
    let l: u32 = cfg[0];
    let rb: u32 = (l * 128 + e) * 2304;
    var sSc: f32[128] = [0.0; 128];
    var sBias: f32[128] = [0.0; 128];
    var sSel: f32[8] = [0.0; 8];

    var acc: f32 = 0.0;
    var c: u32 = 0;
    while c < 2304 {
        acc = acc + Router[rb + c] * X_in[c];
        c = c + 1;
    }
    let sc: f32 = 1.0 / (1.0 + exp(-acc));
    let b: f32 = sc + Bias[l * 128 + e];
    sSc[e] = sc;
    sBias[e] = b;
    gpu_barrier();

    var rank: u32 = 0;
    var j: u32 = 0;
    while j < 128 {
        let bj: f32 = sBias[j];
        if bj > b || (bj == b && j < e) { rank = rank + 1; }
        j = j + 1;
    }
    if rank < 8 {
        Top_ids[rank] = e;
        sSel[rank] = sc;
    }
    gpu_barrier();
    if e == 0 {
        let sum: f32 = sSel[0] + sSel[1] + sSel[2] + sSel[3] + sSel[4] + sSel[5] + sSel[6] + sSel[7] + 1.0e-20;
        let fac: f32 = 8.0 / sum;
        var k: u32 = 0;
        while k < 8 {
            Top_w[k] = sSel[k] * fac;
            k = k + 1;
        }
    }
}

// 11. 6-Bank Tiered NVFP4 MoE Gate+Up + Softcapped SwiGLU (C=2304, H_ff=1152, 36 SB/row, blob=1119748 u32)
//     Dispatch: (288, 8, 1); wg_x = 128 (4 rows/WG x 288 WGs = 1152 rows; gy = k in 0..7)
fn ink2_moe_nvfp4_gu(
    X_in: const f32[:],      // [2304]
    Top_ids: const u32[:],   // [8]
    SlotMap: const u32[:],   // [24 * 128]
    Exp0: const u32[:], Exp1: const u32[:], Exp2: const u32[:], Exp3: const u32[:],
    Exp4: const u32[:], Exp5: const u32[:],
    Ue4m3: const f32[:],     // [256]
    cfg: const u32[:],       // [layer]
    Mid: f32[:]              // [8 * 1152]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let row: u32 = gpu_wg_x() * 4 + wy;
    let k: u32 = gpu_wg_y();
    if row >= 1152 { return; }

    let l: u32 = cfg[0];
    let eid: u32 = Top_ids[k];
    let sm: u32 = SlotMap[l * 128 + eid];
    let bank: u32 = sm >> 16;
    let lslot: u32 = sm & 65535;
    let blob_u32: u32 = 1119748; // 4,478,992 / 4
    let eb: u32 = lslot * blob_u32;
    let g_row: u32 = eb + row * 324;             // 36 SB * 9 u32 = 324 u32/row
    let u_row: u32 = eb + 373248 + row * 324;    // 1152 * 324 = 373,248

    var sg: f32 = 0.0; var su: f32 = 0.0;
    if bank == 0 { sg = uintBitsToFloat(Exp0[eb + 1119744]); su = uintBitsToFloat(Exp0[eb + 1119745]); }
    else if bank == 1 { sg = uintBitsToFloat(Exp1[eb + 1119744]); su = uintBitsToFloat(Exp1[eb + 1119745]); }
    else if bank == 2 { sg = uintBitsToFloat(Exp2[eb + 1119744]); su = uintBitsToFloat(Exp2[eb + 1119745]); }
    else if bank == 3 { sg = uintBitsToFloat(Exp3[eb + 1119744]); su = uintBitsToFloat(Exp3[eb + 1119745]); }
    else if bank == 4 { sg = uintBitsToFloat(Exp4[eb + 1119744]); su = uintBitsToFloat(Exp4[eb + 1119745]); }
    else { sg = uintBitsToFloat(Exp5[eb + 1119744]); su = uintBitsToFloat(Exp5[eb + 1119745]); }

    var ag: f32 = 0.0;
    var au: f32 = 0.0;
    // 36 superblocks x 4 sub-blocks = 144 sub-blocks; stride 32 across warp lanes
    var sub: u32 = lane;
    while sub < 144 {
        let sb: u32 = sub >> 2;
        let sb_i: u32 = sub & 3;
        let sh: u32 = sb_i * 8;
        let g_off: u32 = g_row + sb * 9;
        let u_off: u32 = u_row + sb * 9;
        var gd: u32 = 0; var gq0: u32 = 0; var gq1: u32 = 0;
        var ud: u32 = 0; var uq0: u32 = 0; var uq1: u32 = 0;
        if bank == 0 {
            gd = Exp0[g_off]; gq0 = Exp0[g_off + 1 + sb_i * 2]; gq1 = Exp0[g_off + 2 + sb_i * 2];
            ud = Exp0[u_off]; uq0 = Exp0[u_off + 1 + sb_i * 2]; uq1 = Exp0[u_off + 2 + sb_i * 2];
        } else if bank == 1 {
            gd = Exp1[g_off]; gq0 = Exp1[g_off + 1 + sb_i * 2]; gq1 = Exp1[g_off + 2 + sb_i * 2];
            ud = Exp1[u_off]; uq0 = Exp1[u_off + 1 + sb_i * 2]; uq1 = Exp1[u_off + 2 + sb_i * 2];
        } else if bank == 2 {
            gd = Exp2[g_off]; gq0 = Exp2[g_off + 1 + sb_i * 2]; gq1 = Exp2[g_off + 2 + sb_i * 2];
            ud = Exp2[u_off]; uq0 = Exp2[u_off + 1 + sb_i * 2]; uq1 = Exp2[u_off + 2 + sb_i * 2];
        } else if bank == 3 {
            gd = Exp3[g_off]; gq0 = Exp3[g_off + 1 + sb_i * 2]; gq1 = Exp3[g_off + 2 + sb_i * 2];
            ud = Exp3[u_off]; uq0 = Exp3[u_off + 1 + sb_i * 2]; uq1 = Exp3[u_off + 2 + sb_i * 2];
        } else if bank == 4 {
            gd = Exp4[g_off]; gq0 = Exp4[g_off + 1 + sb_i * 2]; gq1 = Exp4[g_off + 2 + sb_i * 2];
            ud = Exp4[u_off]; uq0 = Exp4[u_off + 1 + sb_i * 2]; uq1 = Exp4[u_off + 2 + sb_i * 2];
        } else {
            gd = Exp5[g_off]; gq0 = Exp5[g_off + 1 + sb_i * 2]; gq1 = Exp5[g_off + 2 + sb_i * 2];
            ud = Exp5[u_off]; uq0 = Exp5[u_off + 1 + sb_i * 2]; uq1 = Exp5[u_off + 2 + sb_i * 2];
        }
        let gsc: f32 = Ue4m3[(gd >> sh) & 255];
        let usc: f32 = Ue4m3[(ud >> sh) & 255];
        let xb: u32 = sub * 16;
        var gdot: f32 = 0.0; var udot: f32 = 0.0;
        var j: u32 = 0;
        while j < 4 {
            let bsh: u32 = j * 8;
            let x_lo: f32 = X_in[xb + j];
            let x_hi: f32 = X_in[xb + 8 + j];
            gdot = gdot + ink2_nvfp4((gq0 >> bsh) & 15) * x_lo + ink2_nvfp4((gq0 >> (bsh + 4)) & 15) * x_hi;
            udot = udot + ink2_nvfp4((uq0 >> bsh) & 15) * x_lo + ink2_nvfp4((uq0 >> (bsh + 4)) & 15) * x_hi;
            let x_lo2: f32 = X_in[xb + 4 + j];
            let x_hi2: f32 = X_in[xb + 12 + j];
            gdot = gdot + ink2_nvfp4((gq1 >> bsh) & 15) * x_lo2 + ink2_nvfp4((gq1 >> (bsh + 4)) & 15) * x_hi2;
            udot = udot + ink2_nvfp4((uq1 >> bsh) & 15) * x_lo2 + ink2_nvfp4((uq1 >> (bsh + 4)) & 15) * x_hi2;
            j = j + 1;
        }
        ag = ag + gdot * gsc;
        au = au + udot * usc;
        sub = sub + 32;
    }
    let g_val: f32 = gpu_subgroup_add(ag) * sg;
    let u_val: f32 = gpu_subgroup_add(au) * su;
    if lane == 0 {
        // Softcapped SwiGLU: 4*tanh(g/4) * sigmoid(g) * 25*tanh(u/25)
        let gc: f32 = 4.0 * ink2_tanh(g_val * 0.25);
        let uc: f32 = 25.0 * ink2_tanh(u_val * 0.04);
        Mid[k * 1152 + row] = (gc / (1.0 + exp(-g_val))) * uc;
    }
}

// 12. 6-Bank Tiered NVFP4 MoE Down + Weighted Sum across Top-8 -> Out[2304]
//     Dispatch: (576, 1, 1); wg_x = 128 (4 rows/WG x 576 WGs = 2304 rows)
fn ink2_moe_nvfp4_dn(
    Mid: const f32[:],       // [8 * 1152]
    Top_ids: const u32[:],   // [8]
    Top_w: const f32[:],     // [8]
    SlotMap: const u32[:],   // [24 * 128]
    Exp0: const u32[:], Exp1: const u32[:], Exp2: const u32[:], Exp3: const u32[:],
    Exp4: const u32[:], Exp5: const u32[:],
    Ue4m3: const f32[:],     // [256]
    cfg: const u32[:],       // [layer]
    Out: f32[:]              // [2304]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let row: u32 = gpu_wg_x() * 4 + wy;
    if row >= 2304 { return; }

    let l: u32 = cfg[0];
    let blob_u32: u32 = 1119748;
    var tot_out: f32 = 0.0;

    var k: u32 = 0;
    while k < 8 {
        let eid: u32 = Top_ids[k];
        let tw: f32 = Top_w[k];
        let sm: u32 = SlotMap[l * 128 + eid];
        let bank: u32 = sm >> 16;
        let lslot: u32 = sm & 65535;
        let eb: u32 = lslot * blob_u32;
        let d_row: u32 = eb + 746496 + row * 162; // 18 SB * 9 u32 = 162 u32/row

        var sd: f32 = 0.0;
        if bank == 0 { sd = uintBitsToFloat(Exp0[eb + 1119746]); }
        else if bank == 1 { sd = uintBitsToFloat(Exp1[eb + 1119746]); }
        else if bank == 2 { sd = uintBitsToFloat(Exp2[eb + 1119746]); }
        else if bank == 3 { sd = uintBitsToFloat(Exp3[eb + 1119746]); }
        else if bank == 4 { sd = uintBitsToFloat(Exp4[eb + 1119746]); }
        else { sd = uintBitsToFloat(Exp5[eb + 1119746]); }

        // 18 superblocks x 4 sub-blocks = 72 sub-blocks
        let mb: u32 = k * 1152;
        var ad: f32 = 0.0;
        var sub: u32 = lane;
        while sub < 72 {
            let sb: u32 = sub >> 2;
            let sb_i: u32 = sub & 3;
            let sh: u32 = sb_i * 8;
            let d_off: u32 = d_row + sb * 9;
            var dd: u32 = 0; var dq0: u32 = 0; var dq1: u32 = 0;
            if bank == 0 { dd = Exp0[d_off]; dq0 = Exp0[d_off + 1 + sb_i * 2]; dq1 = Exp0[d_off + 2 + sb_i * 2]; }
            else if bank == 1 { dd = Exp1[d_off]; dq0 = Exp1[d_off + 1 + sb_i * 2]; dq1 = Exp1[d_off + 2 + sb_i * 2]; }
            else if bank == 2 { dd = Exp2[d_off]; dq0 = Exp2[d_off + 1 + sb_i * 2]; dq1 = Exp2[d_off + 2 + sb_i * 2]; }
            else if bank == 3 { dd = Exp3[d_off]; dq0 = Exp3[d_off + 1 + sb_i * 2]; dq1 = Exp3[d_off + 2 + sb_i * 2]; }
            else if bank == 4 { dd = Exp4[d_off]; dq0 = Exp4[d_off + 1 + sb_i * 2]; dq1 = Exp4[d_off + 2 + sb_i * 2]; }
            else { dd = Exp5[d_off]; dq0 = Exp5[d_off + 1 + sb_i * 2]; dq1 = Exp5[d_off + 2 + sb_i * 2]; }
            let dsc: f32 = Ue4m3[(dd >> sh) & 255];
            let xb: u32 = mb + sub * 16;
            var ddot: f32 = 0.0;
            var j: u32 = 0;
            while j < 4 {
                let bsh: u32 = j * 8;
                ddot = ddot + ink2_nvfp4((dq0 >> bsh) & 15) * Mid[xb + j]
                            + ink2_nvfp4((dq0 >> (bsh + 4)) & 15) * Mid[xb + 8 + j]
                            + ink2_nvfp4((dq1 >> bsh) & 15) * Mid[xb + 4 + j]
                            + ink2_nvfp4((dq1 >> (bsh + 4)) & 15) * Mid[xb + 12 + j];
                j = j + 1;
            }
            ad = ad + ddot * dsc;
            sub = sub + 32;
        }
        tot_out = tot_out + gpu_subgroup_add(ad) * (sd * tw);
        k = k + 1;
    }
    if lane == 0 { Out[row] = tot_out; }
}

// 13. Argmax P1 (64 WGs x 128 threads over V logits)
fn ink2_argmax_p1(
    Logits: const f32[:],
    cfg: const u32[:],       // [V]
    Pval: f32[:],
    Pidx: u32[:]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let wg: u32 = gpu_wg_x();
    let V: u32 = cfg[0];
    var sVal: f32[128] = [-1.0e30; 128];
    var sIdx: u32[128] = [0; 128];

    var bv: f32 = -1.0e30;
    var bi: u32 = 0;
    var i: u32 = wg * 128 + lx;
    while i < V {
        let v: f32 = Logits[i];
        if v > bv { bv = v; bi = i; }
        i = i + 8192;
    }
    sVal[lx] = bv; sIdx[lx] = bi;
    gpu_barrier();
    var st: u32 = 64;
    while st > 0 {
        if lx < st && sVal[lx + st] > sVal[lx] {
            sVal[lx] = sVal[lx + st];
            sIdx[lx] = sIdx[lx + st];
        }
        gpu_barrier();
        st = st >> 1;
    }
    if lx == 0 { Pval[wg] = sVal[0]; Pidx[wg] = sIdx[0]; }
}

// 14. Argmax P2 (1 WG x 64 threads -> OutTok[1])
fn ink2_argmax_p2(
    Pval: const f32[:],
    Pidx: const u32[:],
    OutTok: u32[:]
) {
    gpu_workgroup(64, 1, 1);
    let lx: u32 = gpu_lx();
    var sVal: f32[64] = [-1.0e30; 64];
    var sIdx: u32[64] = [0; 64];
    sVal[lx] = Pval[lx]; sIdx[lx] = Pidx[lx];
    gpu_barrier();
    var st: u32 = 32;
    while st > 0 {
        if lx < st && sVal[lx + st] > sVal[lx] {
            sVal[lx] = sVal[lx + st];
            sIdx[lx] = sIdx[lx + st];
        }
        gpu_barrier();
        st = st >> 1;
    }
    if lx == 0 { OutTok[0] = sIdx[0]; }
}
