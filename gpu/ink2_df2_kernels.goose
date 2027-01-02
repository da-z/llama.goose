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

// 7. Non-causal sliding-window attention (SWA=2048, 32 Q heads, 8 KV heads, d_h=128, B=8) in two steps.
//    All 8 rows attend to [max(0, pos0 - 2040) .. pos0 + 7]: the block overwrote the ring cells before that.
//    Each workgroup loads 64 cells once per KV head and serves 8 rows x 4 heads from shared memory.
//    Dispatch: (8, 32, 1); wg_x = 256 (gx = KV head, gy = chunk)
fn df2_attn_part_b8(
    Q_in: const f32[:],      // [8 * 4096]
    K_cache: const UVec4[:], // [5 * 2048 * 8 * 16]
    V_cache: const UVec4[:],
    PosBuf: const u32[:],    // [pos0]
    cfg: const u32[:],       // [layer]
    Part: f32[:]             // [8 * 32, 32, 132]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let g: u32 = gpu_wg_x();
    let ch: u32 = gpu_wg_y();
    let pos0: u32 = PosBuf[0];
    let last: u32 = pos0 + 7;
    let lo: u32 = if pos0 > 2040 { pos0 - 2040 } else { 0 };
    let span: u32 = 64;
    let nc_cap: u32 = 32;
    let t0: u32 = lo + ch * span;
    if t0 > last { return; }
    let nq: u32 = 32;
    let kb0: u32 = cfg[0] * 262144;
    var sK: u32[2048] = [0; 2048];
    var sV: u32[2048] = [0; 2048];
    let q0: u32 = wy + 0; let b0: u32 = q0 % 8; let h0: u32 = g * 4 + q0 / 8;
    let qb0: u32 = if q0 < nq { (b0 * 32 + h0) * 128 } else { 0 };
    let x00: f32 = Q_in[qb0 + lane * 2]; let x01: f32 = Q_in[qb0 + lane * 2 + 1];
    let x02: f32 = Q_in[qb0 + 64 + lane * 2]; let x03: f32 = Q_in[qb0 + 64 + lane * 2 + 1];
    var m0: f32 = -1.0e30; var l0: f32 = 0.0; var o00: f32 = 0.0; var o01: f32 = 0.0; var o02: f32 = 0.0; var o03: f32 = 0.0;
    let q1: u32 = wy + 8; let b1: u32 = q1 % 8; let h1: u32 = g * 4 + q1 / 8;
    let qb1: u32 = if q1 < nq { (b1 * 32 + h1) * 128 } else { 0 };
    let x10: f32 = Q_in[qb1 + lane * 2]; let x11: f32 = Q_in[qb1 + lane * 2 + 1];
    let x12: f32 = Q_in[qb1 + 64 + lane * 2]; let x13: f32 = Q_in[qb1 + 64 + lane * 2 + 1];
    var m1: f32 = -1.0e30; var l1: f32 = 0.0; var o10: f32 = 0.0; var o11: f32 = 0.0; var o12: f32 = 0.0; var o13: f32 = 0.0;
    let q2: u32 = wy + 16; let b2: u32 = q2 % 8; let h2: u32 = g * 4 + q2 / 8;
    let qb2: u32 = if q2 < nq { (b2 * 32 + h2) * 128 } else { 0 };
    let x20: f32 = Q_in[qb2 + lane * 2]; let x21: f32 = Q_in[qb2 + lane * 2 + 1];
    let x22: f32 = Q_in[qb2 + 64 + lane * 2]; let x23: f32 = Q_in[qb2 + 64 + lane * 2 + 1];
    var m2: f32 = -1.0e30; var l2: f32 = 0.0; var o20: f32 = 0.0; var o21: f32 = 0.0; var o22: f32 = 0.0; var o23: f32 = 0.0;
    let q3: u32 = wy + 24; let b3: u32 = q3 % 8; let h3: u32 = g * 4 + q3 / 8;
    let qb3: u32 = if q3 < nq { (b3 * 32 + h3) * 128 } else { 0 };
    let x30: f32 = Q_in[qb3 + lane * 2]; let x31: f32 = Q_in[qb3 + lane * 2 + 1];
    let x32: f32 = Q_in[qb3 + 64 + lane * 2]; let x33: f32 = Q_in[qb3 + 64 + lane * 2 + 1];
    var m3: f32 = -1.0e30; var l3: f32 = 0.0; var o30: f32 = 0.0; var o31: f32 = 0.0; var o32: f32 = 0.0; var o33: f32 = 0.0;
    var tile: u32 = t0;
    while tile < t0 + span && tile <= last {
        let cell: u32 = (tile + (lx >> 3)) & 2047;
        let src: u32 = kb0 + (cell * 8 + g) * 16 + (lx & 7) * 2;
        if tile + (lx >> 3) <= last {
            let ka: UVec4 = K_cache[src]; let kb: UVec4 = K_cache[src + 1];
            let va: UVec4 = V_cache[src]; let vb: UVec4 = V_cache[src + 1];
            let d: u32 = lx * 8;
            sK[d] = ka.x; sK[d + 1] = ka.y; sK[d + 2] = ka.z; sK[d + 3] = ka.w;
            sK[d + 4] = kb.x; sK[d + 5] = kb.y; sK[d + 6] = kb.z; sK[d + 7] = kb.w;
            sV[d] = va.x; sV[d + 1] = va.y; sV[d + 2] = va.z; sV[d + 3] = va.w;
            sV[d + 4] = vb.x; sV[d + 5] = vb.y; sV[d + 6] = vb.z; sV[d + 7] = vb.w;
        }
        gpu_barrier();
        if q0 < nq {
            var i: u32 = 0;
            while i < 32 {
                let t: u32 = tile + i;
                if t <= last {
                    let k0: u32 = sK[i * 64 + lane]; let k1: u32 = sK[i * 64 + 32 + lane];
                    let v0: u32 = sV[i * 64 + lane]; let v1: u32 = sV[i * 64 + 32 + lane];
                    let dot: f32 = x00 * gpu_unpack_f16_lo(k0) + x01 * gpu_unpack_f16_hi(k0)
                                 + x02 * gpu_unpack_f16_lo(k1) + x03 * gpu_unpack_f16_hi(k1);
                    let sc: f32 = gpu_subgroup_add(dot) * 0.08838835;
                    let new_m: f32 = if sc > m0 { sc } else { m0 };
                    let alpha: f32 = if l0 > 0.0 { exp(m0 - new_m) } else { 0.0 };
                    let p: f32 = exp(llama_softmax_shift(sc, new_m));
                    o00 = o00 * alpha + p * gpu_unpack_f16_lo(v0);
                    o01 = o01 * alpha + p * gpu_unpack_f16_hi(v0);
                    o02 = o02 * alpha + p * gpu_unpack_f16_lo(v1);
                    o03 = o03 * alpha + p * gpu_unpack_f16_hi(v1);
                    l0 = l0 * alpha + p;
                    m0 = new_m;
                }
                i = i + 1;
            }
        }
        if q1 < nq {
            var i: u32 = 0;
            while i < 32 {
                let t: u32 = tile + i;
                if t <= last {
                    let k0: u32 = sK[i * 64 + lane]; let k1: u32 = sK[i * 64 + 32 + lane];
                    let v0: u32 = sV[i * 64 + lane]; let v1: u32 = sV[i * 64 + 32 + lane];
                    let dot: f32 = x10 * gpu_unpack_f16_lo(k0) + x11 * gpu_unpack_f16_hi(k0)
                                 + x12 * gpu_unpack_f16_lo(k1) + x13 * gpu_unpack_f16_hi(k1);
                    let sc: f32 = gpu_subgroup_add(dot) * 0.08838835;
                    let new_m: f32 = if sc > m1 { sc } else { m1 };
                    let alpha: f32 = if l1 > 0.0 { exp(m1 - new_m) } else { 0.0 };
                    let p: f32 = exp(llama_softmax_shift(sc, new_m));
                    o10 = o10 * alpha + p * gpu_unpack_f16_lo(v0);
                    o11 = o11 * alpha + p * gpu_unpack_f16_hi(v0);
                    o12 = o12 * alpha + p * gpu_unpack_f16_lo(v1);
                    o13 = o13 * alpha + p * gpu_unpack_f16_hi(v1);
                    l1 = l1 * alpha + p;
                    m1 = new_m;
                }
                i = i + 1;
            }
        }
        if q2 < nq {
            var i: u32 = 0;
            while i < 32 {
                let t: u32 = tile + i;
                if t <= last {
                    let k0: u32 = sK[i * 64 + lane]; let k1: u32 = sK[i * 64 + 32 + lane];
                    let v0: u32 = sV[i * 64 + lane]; let v1: u32 = sV[i * 64 + 32 + lane];
                    let dot: f32 = x20 * gpu_unpack_f16_lo(k0) + x21 * gpu_unpack_f16_hi(k0)
                                 + x22 * gpu_unpack_f16_lo(k1) + x23 * gpu_unpack_f16_hi(k1);
                    let sc: f32 = gpu_subgroup_add(dot) * 0.08838835;
                    let new_m: f32 = if sc > m2 { sc } else { m2 };
                    let alpha: f32 = if l2 > 0.0 { exp(m2 - new_m) } else { 0.0 };
                    let p: f32 = exp(llama_softmax_shift(sc, new_m));
                    o20 = o20 * alpha + p * gpu_unpack_f16_lo(v0);
                    o21 = o21 * alpha + p * gpu_unpack_f16_hi(v0);
                    o22 = o22 * alpha + p * gpu_unpack_f16_lo(v1);
                    o23 = o23 * alpha + p * gpu_unpack_f16_hi(v1);
                    l2 = l2 * alpha + p;
                    m2 = new_m;
                }
                i = i + 1;
            }
        }
        if q3 < nq {
            var i: u32 = 0;
            while i < 32 {
                let t: u32 = tile + i;
                if t <= last {
                    let k0: u32 = sK[i * 64 + lane]; let k1: u32 = sK[i * 64 + 32 + lane];
                    let v0: u32 = sV[i * 64 + lane]; let v1: u32 = sV[i * 64 + 32 + lane];
                    let dot: f32 = x30 * gpu_unpack_f16_lo(k0) + x31 * gpu_unpack_f16_hi(k0)
                                 + x32 * gpu_unpack_f16_lo(k1) + x33 * gpu_unpack_f16_hi(k1);
                    let sc: f32 = gpu_subgroup_add(dot) * 0.08838835;
                    let new_m: f32 = if sc > m3 { sc } else { m3 };
                    let alpha: f32 = if l3 > 0.0 { exp(m3 - new_m) } else { 0.0 };
                    let p: f32 = exp(llama_softmax_shift(sc, new_m));
                    o30 = o30 * alpha + p * gpu_unpack_f16_lo(v0);
                    o31 = o31 * alpha + p * gpu_unpack_f16_hi(v0);
                    o32 = o32 * alpha + p * gpu_unpack_f16_lo(v1);
                    o33 = o33 * alpha + p * gpu_unpack_f16_hi(v1);
                    l3 = l3 * alpha + p;
                    m3 = new_m;
                }
                i = i + 1;
            }
        }
        gpu_barrier();
        tile = tile + 32;
    }
    if q0 < nq {
        let pb: u32 = ((b0 * 32 + h0) * nc_cap + ch) * 132;
        if lane == 0 { Part[pb] = m0; Part[pb + 1] = l0; }
        Part[pb + 4 + lane * 2] = o00; Part[pb + 5 + lane * 2] = o01;
        Part[pb + 68 + lane * 2] = o02; Part[pb + 69 + lane * 2] = o03;
    }
    if q1 < nq {
        let pb: u32 = ((b1 * 32 + h1) * nc_cap + ch) * 132;
        if lane == 0 { Part[pb] = m1; Part[pb + 1] = l1; }
        Part[pb + 4 + lane * 2] = o10; Part[pb + 5 + lane * 2] = o11;
        Part[pb + 68 + lane * 2] = o12; Part[pb + 69 + lane * 2] = o13;
    }
    if q2 < nq {
        let pb: u32 = ((b2 * 32 + h2) * nc_cap + ch) * 132;
        if lane == 0 { Part[pb] = m2; Part[pb + 1] = l2; }
        Part[pb + 4 + lane * 2] = o20; Part[pb + 5 + lane * 2] = o21;
        Part[pb + 68 + lane * 2] = o22; Part[pb + 69 + lane * 2] = o23;
    }
    if q3 < nq {
        let pb: u32 = ((b3 * 32 + h3) * nc_cap + ch) * 132;
        if lane == 0 { Part[pb] = m3; Part[pb + 1] = l3; }
        Part[pb + 4 + lane * 2] = o30; Part[pb + 5 + lane * 2] = o31;
        Part[pb + 68 + lane * 2] = o32; Part[pb + 69 + lane * 2] = o33;
    }
}

//    Merge the chunks. Dispatch: (32, 8, 1); wg_x = 128 (gx = head, gy = row)
fn df2_attn_merge_b8(
    Part: const f32[:],
    PosBuf: const u32[:],    // [pos0]
    Out: f32[:]              // [8 * 4096]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let h: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let pos0: u32 = PosBuf[0];
    let lo: u32 = if pos0 > 2040 { pos0 - 2040 } else { 0 };
    let nc: u32 = (pos0 + 7 - lo) / 64 + 1;
    let pb: u32 = (b * 32 + h) * 32 * 132;
    var sM: f32[4] = [0.0; 4];
    var sO: f32[512] = [0.0; 512];
    var mm: f32 = -1.0e30;
    var i: u32 = lx;
    while i < nc {
        if Part[pb + i * 132 + 1] > 0.0 && Part[pb + i * 132] > mm { mm = Part[pb + i * 132]; }
        i = i + 128;
    }
    let wm: f32 = gpu_subgroup_max(mm);
    if lane == 0 { sM[wy] = wm; }
    gpu_barrier();
    var m_tot: f32 = -1.0e30;
    if sM[0] > m_tot { m_tot = sM[0]; }
    if sM[1] > m_tot { m_tot = sM[1]; }
    if sM[2] > m_tot { m_tot = sM[2]; }
    if sM[3] > m_tot { m_tot = sM[3]; }
    gpu_barrier();
    var o0: f32 = 0.0; var o1: f32 = 0.0; var o2: f32 = 0.0; var o3: f32 = 0.0; var ls: f32 = 0.0;
    i = wy;
    while i < nc {
        let cb: u32 = pb + i * 132;
        let l: f32 = Part[cb + 1];
        if l > 0.0 {
            let w: f32 = exp(Part[cb] - m_tot);
            o0 = o0 + w * Part[cb + 4 + lane * 2]; o1 = o1 + w * Part[cb + 5 + lane * 2];
            o2 = o2 + w * Part[cb + 68 + lane * 2]; o3 = o3 + w * Part[cb + 69 + lane * 2];
            ls = ls + w * l;
        }
        i = i + 4;
    }
    if lane == 0 { sM[wy] = ls; }
    let ob: u32 = wy * 128;
    sO[ob + lane * 2] = o0; sO[ob + lane * 2 + 1] = o1;
    sO[ob + 64 + lane * 2] = o2; sO[ob + 64 + lane * 2 + 1] = o3;
    gpu_barrier();
    let inv_l: f32 = 1.0 / (sM[0] + sM[1] + sM[2] + sM[3]);
    Out[(b * 32 + h) * 128 + lx] = (sO[lx] + sO[128 + lx] + sO[256 + lx] + sO[384 + lx]) * inv_l;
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
