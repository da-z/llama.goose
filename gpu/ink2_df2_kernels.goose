// llama.goose: Vulkan 1.4 Kernels for Inkling 2 Mini Embedded DFlash-2 Block-Diffusion Drafter.
//
// 5 layers, C=2304, H=32, KV_H=8 (4:1 GQA), d_h=128, H_ff=6912, block_size=8, SWA=2048, RoPE theta=10000.
// Context commit (Slot 2):
//   h_ctx = rmsnorm(dflash2.fc @ Taps_b8[0..n_acc-1], hidden_norm, 1e-6)
//   for l in 0..4: K = rope(rmsnorm_head(wk @ h_ctx, k_norm), p), V = wv @ h_ctx -> ring cell p % 2048
// Block draft (Slot 3):
//   x[0] = rmsnorm(embed(anchor), embed_norm), x[1..7] = mask_vec
//   5 layers: pre-conv2 -> Q/K/V -> QK-norm + RoPE -> non-causal SWA-2048 attn -> O -> post-conv2 + norm
//             -> pre-conv2 -> SwiGLU (6912) -> Down -> post-conv2
//   Final norm on x[1..7] -> target Q8_0 LM head (ink2_gemm_q8_b8) -> 7 draft tokens!

import llama_core from "../core";

// 1. Context RMSNorm (for n_acc in 1..8 rows of [8 * 2304]): Y[b] = rmsnorm(X[b], W, 1e-6)
//    Dispatch: (8, 1, 1); wg_x = 256 (gx = b)
fn df2_rmsnorm_b8(
    X: const f32[:],
    W: const f32[:],
    cfg: const u32[:],     // [w_off_f32]
    Out: f32[:]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let lane: u32 = lx & 31;
    let wy: u32 = lx >> 5;
    let b: u32 = gpu_wg_x();
    let w_off: u32 = cfg[0];
    let xb: u32 = b * 2304;
    var sWarp: f32[8] = [0.0; 8];

    var ss: f32 = 0.0;
    var j: u32 = 0;
    while j < 9 {
        let v: f32 = X[xb + lx + j * 256];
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
        Out[xb + c] = X[xb + c] * inv * W[w_off + c];
        j = j + 1;
    }
}

// 2. Context KV Prep (for n_acc in 1..8 accepted tokens at pos0..pos0+n_acc-1):
//    K_raw [8 * 1024] -> head RMSNorm (k_norm[128]) + NeoX RoPE (theta=10000) -> packed 2xF16 df2_K_cache
//    V_raw [8 * 1024] -> packed 2xF16 df2_V_cache
//    Dispatch: (8, 8, 1); wg_x = 128 (gx = kv_head in 0..7, gy = b in 0..7)
fn df2_ctx_kv_prep(
    K_raw: const f32[:],   // [8 * 1024]
    V_raw: const f32[:],   // [8 * 1024]
    K_norm: const f32[:],  // [5 * 128]
    PosBuf: const u32[:],  // [pos0, n_acc]
    cfg: const u32[:],     // [layer]
    K_cache: u32[:],       // [5 * 2048 * 8 * 64] packed 2xF16
    V_cache: u32[:]        // [5 * 2048 * 8 * 64] packed 2xF16
) {
    gpu_workgroup(128, 1, 1);
    let d: u32 = gpu_lx();
    let wy: u32 = d >> 5;
    let lane: u32 = d & 31;
    let h: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let pos0: u32 = PosBuf[0];
    let n_acc: u32 = PosBuf[1];
    let l: u32 = cfg[0];

    var sWarp: f32[4] = [0.0; 4];
    var sY: f32[128] = [0.0; 128];
    var sV: f32[128] = [0.0; 128];

    let ok: bool = b < n_acc;
    let off: u32 = (b * 8 + h) * 128 + d;
    let kv: f32 = if ok { K_raw[off] } else { 0.0 };
    sV[d] = if ok { V_raw[off] } else { 0.0 };
    let ws: f32 = gpu_subgroup_add(kv * kv);
    if lane == 0 { sWarp[wy] = ws; }
    gpu_barrier();
    let inv: f32 = 1.0 / sqrt(llama_rmsnorm_denom((sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3]) / 128.0, 0.000001));
    sY[d] = kv * inv * K_norm[l * 128 + d];
    gpu_barrier();

    if ok {
        let p: u32 = pos0 + b;
        let pair: u32 = d & 63;
        let ang: f32 = (p as f32) * pow(10000.0, (-2.0 * (pair as f32)) / 128.0);
        let cs: f32 = cos(ang);
        let sn: f32 = sin(ang);
        let rot: f32 = if d < 64 { sY[pair] * cs - sY[pair + 64] * sn } else { sY[pair] * sn + sY[pair + 64] * cs };
        sY[d] = rot;
    }
    gpu_barrier();

    if ok && d < 64 {
        let cell: u32 = (pos0 + b) & 2047;
        let dst: u32 = ((l * 2048 + cell) * 8 + h) * 64 + d;
        K_cache[dst] = gpu_pack_f16(sY[d * 2], sY[d * 2 + 1]);
        V_cache[dst] = gpu_pack_f16(sV[d * 2], sV[d * 2 + 1]);
    }
}

// 3. Block Input Init (x[0] = rmsnorm(anchor_emb, embed_norm), x[1..7] = mask_vec)
//    Dispatch: (8, 1, 1); wg_x = 256 (gx = t in 0..7)
fn df2_block_init(
    AnchorEmb: const f32[:], // [2304]
    EmbNorm: const f32[:],   // [2304]
    MaskVec: const f32[:],   // [2304] (already rmsnorm'd embed(200056) * embed_norm!)
    X_out: f32[:]            // [8 * 2304]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let lane: u32 = lx & 31;
    let wy: u32 = lx >> 5;
    let t: u32 = gpu_wg_x();
    let xb: u32 = t * 2304;
    var sWarp: f32[8] = [0.0; 8];

    var ss: f32 = 0.0;
    var j: u32 = 0;
    while j < 9 {
        let c: u32 = lx + j * 256;
        let v: f32 = if t == 0 { AnchorEmb[c] } else { 0.0 };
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
        X_out[xb + c] = if t == 0 { AnchorEmb[c] * inv * EmbNorm[c] } else { MaskVec[c] };
        j = j + 1;
    }
}

// 4. Dynamic 2-tap Group-16 Pre-Conv (B=8):
//    Z[t, c] = (Base[0, c] + Dyn[t, g]) * Xn[t, c] + (t > 0 ? (Base[1, c] + Dyn[t, 144 + g]) * Xn[t - 1, c] : 0)
//    Dispatch: (8, 1, 1); wg_x = 256 (gx = t in 0..7)
fn df2_conv2_pre_b8(
    Xn: const f32[:],      // [8 * 2304]
    Dyn: const f32[:],     // [8 * 576]
    Base: const f32[:],    // [10 * 4 * 2304] (5 layers x 2 convs x 4 * 2304)
    cfg: const u32[:],     // [conv_idx] (0..9)
    Z_out: f32[:]          // [8 * 2304]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let t: u32 = gpu_wg_x();
    let bb: u32 = cfg[0] * 9216;
    let db: u32 = t * 576;
    let xb: u32 = t * 2304;
    let xp: u32 = if t > 0 { (t - 1) * 2304 } else { 0 };
    var j: u32 = 0;
    while j < 9 {
        let c: u32 = lx + j * 256;
        let g: u32 = c >> 4; // c / 16
        var acc: f32 = (Base[bb + c] + Dyn[db + g]) * Xn[xb + c];
        if t > 0 {
            acc = acc + (Base[bb + 2304 + c] + Dyn[db + 144 + g]) * Xn[xp + c];
        }
        Z_out[xb + c] = acc;
        j = j + 1;
    }
}

// 5. Dynamic 2-tap Group-16 Post-Conv + Residual Add + Optional Next RMSNorm (B=8):
//    X[t, c] += (Base[2, c] + Dyn[t, 288 + g]) * O[t, c] + (t > 0 ? (Base[3, c] + Dyn[t, 432 + g]) * O[t - 1, c] : 0)
//    If do_norm != 0: Xn_out[t] = rmsnorm(X[t], Norms[norm_idx], 1e-6)
//    Dispatch: (8, 1, 1); wg_x = 256 (gx = t in 0..7)
fn df2_conv2_post_b8(
    O_in: const f32[:],    // [8 * 2304]
    Dyn: const f32[:],     // [8 * 576]
    Base: const f32[:],    // [10 * 9216]
    Norms: const f32[:],   // [12 * 2304]
    cfg: const u32[:],     // [conv_idx, do_norm, norm_idx]
    X_io: f32[:],          // [8 * 2304]
    Xn_out: f32[:]         // [8 * 2304]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let lane: u32 = lx & 31;
    let wy: u32 = lx >> 5;
    let t: u32 = gpu_wg_x();
    let bb: u32 = cfg[0] * 9216 + 4608;
    let do_norm: u32 = cfg[1];
    let nb: u32 = cfg[2] * 2304;
    let db: u32 = t * 576 + 288;
    let xb: u32 = t * 2304;
    let xp: u32 = if t > 0 { (t - 1) * 2304 } else { 0 };

    var sWarp: f32[8] = [0.0; 8];
    var sX: f32[2304] = [0.0; 2304];

    var ss: f32 = 0.0;
    var j: u32 = 0;
    while j < 9 {
        let c: u32 = lx + j * 256;
        let g: u32 = c >> 4;
        var acc: f32 = (Base[bb + c] + Dyn[db + g]) * O_in[xb + c];
        if t > 0 {
            acc = acc + (Base[bb + 2304 + c] + Dyn[db + 144 + g]) * O_in[xp + c];
        }
        let v: f32 = X_io[xb + c] + acc;
        X_io[xb + c] = v;
        sX[c] = v;
        ss = ss + v * v;
        j = j + 1;
    }
    let ws: f32 = gpu_subgroup_add(ss);
    if lane == 0 { sWarp[wy] = ws; }
    gpu_barrier();
    if do_norm != 0 {
        let inv: f32 = 1.0 / sqrt(llama_rmsnorm_denom((sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7]) / 2304.0, 0.000001));
        j = 0;
        while j < 9 {
            let c: u32 = lx + j * 256;
            Xn_out[xb + c] = sX[c] * inv * Norms[nb + c];
            j = j + 1;
        }
    }
}

// 6. Block QK RMSNorm + NeoX RoPE + Ring KV Write (32 Q heads, 8 KV heads, d_h=128, B=8)
//    Dispatch: (8, 40, 1); wg_x = 128 (gx = t in 0..7, gy = h in 0..39: 0..31=Q, 32..39=KV)
fn df2_block_qk_prep_b8(
    Q_in: const f32[:],    // [8 * 4096]
    K_in: const f32[:],    // [8 * 1024]
    V_in: const f32[:],    // [8 * 1024]
    Q_norm: const f32[:],  // [5 * 128]
    K_norm: const f32[:],  // [5 * 128]
    PosBuf: const u32[:],  // [pos0]
    cfg: const u32[:],     // [layer]
    Q_out: f32[:],         // [8 * 4096]
    K_cache: u32[:],       // [5 * 2048 * 8 * 64] packed 2xF16
    V_cache: u32[:]        // [5 * 2048 * 8 * 64] packed 2xF16
) {
    gpu_workgroup(128, 1, 1);
    let d: u32 = gpu_lx();
    let wy: u32 = d >> 5;
    let lane: u32 = d & 31;
    let t: u32 = gpu_wg_x();
    let h: u32 = gpu_wg_y();
    let l: u32 = cfg[0];
    let p: u32 = PosBuf[0] + t;
    let is_q: bool = h < 32;
    let head: u32 = if is_q { h } else { h - 32 };

    var sWarp: f32[4] = [0.0; 4];
    var sY: f32[128] = [0.0; 128];
    var sV: f32[128] = [0.0; 128];

    let xv: f32 = if is_q { Q_in[(t * 32 + head) * 128 + d] } else { K_in[(t * 8 + head) * 128 + d] };
    if !is_q { sV[d] = V_in[(t * 8 + head) * 128 + d]; }
    let ws: f32 = gpu_subgroup_add(xv * xv);
    if lane == 0 { sWarp[wy] = ws; }
    gpu_barrier();
    let inv: f32 = 1.0 / sqrt(llama_rmsnorm_denom((sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3]) / 128.0, 0.000001));
    let nw: f32 = if is_q { Q_norm[l * 128 + d] } else { K_norm[l * 128 + d] };
    sY[d] = xv * inv * nw;
    gpu_barrier();

    let pair: u32 = d & 63;
    let ang: f32 = (p as f32) * pow(10000.0, (-2.0 * (pair as f32)) / 128.0);
    let cs: f32 = cos(ang);
    let sn: f32 = sin(ang);
    let rot: f32 = if d < 64 { sY[pair] * cs - sY[pair + 64] * sn } else { sY[pair] * sn + sY[pair + 64] * cs };
    if is_q {
        Q_out[(t * 32 + head) * 128 + d] = rot;
    } else {
        sY[d] = rot;
        gpu_barrier();
        if d < 64 {
            let cell: u32 = p & 2047;
            let dst: u32 = ((l * 2048 + cell) * 8 + head) * 64 + d;
            K_cache[dst] = gpu_pack_f16(sY[d * 2], sY[d * 2 + 1]);
            V_cache[dst] = gpu_pack_f16(sV[d * 2], sV[d * 2 + 1]);
        }
    }
}

// 7. Non-Causal Sliding-Window Attention (SWA=2048, 32 Q heads, 8 KV heads, d_h=128, B=8)
//    Query at pos0 + t attends to ALL keys in [max(0, pos0 + t - 2047) .. pos0 + 7]!
//    Dispatch: (32, 8, 1); wg_x = 64 (gx = h in 0..31, gy = t in 0..7)
fn df2_attn_b8(
    Q_in: const f32[:],    // [8 * 4096]
    K_cache: const u32[:], // [5 * 2048 * 8 * 64]
    V_cache: const u32[:], // [5 * 2048 * 8 * 64]
    PosBuf: const u32[:],  // [pos0]
    cfg: const u32[:],     // [layer]
    Out: f32[:]            // [8 * 4096]
) {
    gpu_workgroup(64, 1, 1);
    let d2: u32 = gpu_lx();
    let wy: u32 = d2 >> 5;
    let lane: u32 = d2 & 31;
    let h: u32 = gpu_wg_x();
    let t: u32 = gpu_wg_y();
    let g: u32 = h >> 2; // 32 / 8 = 4
    let l: u32 = cfg[0];
    let pos0: u32 = PosBuf[0];
    let qp: u32 = pos0 + t;
    let lo: u32 = if qp >= 2048 { qp - 2047 } else { 0 };
    let hi: u32 = pos0 + 7; // non-causal across the 8-token draft block!

    let q_lo: f32 = Q_in[(t * 32 + h) * 128 + d2 * 2];
    let q_hi: f32 = Q_in[(t * 32 + h) * 128 + d2 * 2 + 1];
    let lbase: u32 = l * 2048 * 8 * 64;

    var sWarp: f32[2] = [0.0; 2];
    var run_m: f32 = -1.0e30;
    var run_l: f32 = 0.0;
    var out_lo: f32 = 0.0;
    var out_hi: f32 = 0.0;

    var kp: u32 = lo;
    while kp <= hi {
        let cell: u32 = kp & 2047;
        let kpk: u32 = K_cache[lbase + (cell * 8 + g) * 64 + d2];
        let vpk: u32 = V_cache[lbase + (cell * 8 + g) * 64 + d2];
        let dot: f32 = q_lo * gpu_unpack_f16_lo(kpk) + q_hi * gpu_unpack_f16_hi(kpk);
        let wd: f32 = gpu_subgroup_add(dot);
        if lane == 0 { sWarp[wy] = wd; }
        gpu_barrier();

        let sc: f32 = (sWarp[0] + sWarp[1]) * 0.08838835;
        let new_m: f32 = if sc > run_m { sc } else { run_m };
        let alpha: f32 = if run_l > 0.0 { exp(run_m - new_m) } else { 0.0 };
        let p: f32 = exp(llama_softmax_shift(sc, new_m));
        out_lo = out_lo * alpha + p * gpu_unpack_f16_lo(vpk);
        out_hi = out_hi * alpha + p * gpu_unpack_f16_hi(vpk);
        run_l = run_l * alpha + p;
        run_m = new_m;
        gpu_barrier();
        kp = kp + 1;
    }
    let inv_l: f32 = 1.0 / run_l;
    Out[(t * 32 + h) * 128 + d2 * 2]     = out_lo * inv_l;
    Out[(t * 32 + h) * 128 + d2 * 2 + 1] = out_hi * inv_l;
}

// 8. Standard SwiGLU (B=8, H_ff=6912): Mid[b, i] = silu(Gate[b, i]) * Up[b, i]
//    Dispatch: (27, 8, 1); wg_x = 256 (27 * 256 = 6912)
fn df2_swiglu_b8(
    Gate: const f32[:],
    Up: const f32[:],
    Mid: f32[:]
) {
    gpu_workgroup(256, 1, 1);
    let i: u32 = gpu_gid_x();
    let b: u32 = gpu_wg_y();
    if i >= 6912 { return; }
    let idx: u32 = b * 6912 + i;
    let g: f32 = Gate[idx];
    Mid[idx] = (g / (1.0 + exp(-g))) * Up[idx];
}
