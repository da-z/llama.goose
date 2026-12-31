// llama.goose: Pure-Goose Vulkan 1.4 Compute Kernels for DFlash-2 (Muse-Glimmer-30B-DFlash2)!
//
// Zero hand-written GLSL; statically verified barrier-uniform and SMEM RAW/WAR race-free
// by `upstream/goose-antt/src/gpu_check.goose`.
//
// Implements the 5-layer block-diffusion speculative drafter:
//   - Group-32 Q4_0 x Group-16 Q8_1 DP4A batched GEMM (4 tokens/tile, supports B=1..8)
//   - Fused RMSNorm + Group-16 Q8_1 quantization
//   - GroupedDynamicCausalConv (kernel=2, group_size=16, side=0 fused with Q8_1, side=1 fused with residual)
//   - NeoX split-half RoPE (d, d+64) + QK-RMSNorm + Bidirectional GQA (32:8, d_h=128) over [K_ctx, K_blk]
//   - Context KV injection from fused target features (fc + hidden_norm -> wk/wv -> k_norm + NeoX RoPE)

import gpu_lang from "../upstream/goose-antt/gpu";
import llama_core from "../core";

// 1. Standalone batched f32 -> Group-16 Q8_1 quantizer.
//    cfg = [K]; Dispatch: (K / 256, B, 1); wg_x = 256.
fn df2_q8_quant_b(
    X: const f32[:],           // [B * K]
    cfg: const u32[:],         // [K]
    Out_q8: distinct u32[:],   // [B * (K / 4)]
    Out_db: distinct f32[:],   // [B * (K / 8)]
) {
    gpu_workgroup(256, 1, 1);
    var sV: f32[256] = [0.0; 256];

    let wg: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let lx: u32 = gpu_lx();
    let K: u32 = cfg[0];
    let c: u32 = wg * 256 + lx;
    sV[lx] = if c < K { X[b * K + c] } else { 0.0 };
    gpu_barrier();

    if (lx & 15) == 0 && c < K {
        let base: u32 = lx;
        var amax: f32 = 0.0;
        var j: u32 = 0;
        while j < 16 {
            let v: f32 = sV[base + j];
            let av: f32 = if v < 0.0 { -v } else { v };
            if av > amax { amax = av; }
            j = j + 1;
        }
        let d: f32 = if amax > 1.0e-8 { amax / 127.0 } else { 0.0 };
        let id: f32 = if amax > 1.0e-8 { 127.0 / amax } else { 0.0 };
        let g_glob: u32 = c >> 4;
        let q_dst: u32 = b * (K >> 2) + g_glob * 4;
        var qsum: i32 = 0;
        var w: u32 = 0;
        while w < 4 {
            var pk: u32 = 0;
            var k: u32 = 0;
            while k < 4 {
                let qf: f32 = sV[base + w * 4 + k] * id;
                var qi: i32 = (if qf >= 0.0 { qf + 0.5 } else { qf - 0.5 }) as i32;
                if qi < -127 { qi = -127; }
                if qi > 127 { qi = 127; }
                qsum = qsum + qi;
                let qb: u32 = (qi as u32) & 255;
                pk = pk | (qb << (k * 8));
                k = k + 1;
            }
            Out_q8[q_dst + w] = pk;
            w = w + 1;
        }
        let db_dst: u32 = b * (K >> 3) + g_glob * 2;
        Out_db[db_dst] = d;
        Out_db[db_dst + 1] = -(d * (qsum as f32));
    }
}

// 2. Batched RMSNorm (eps=1e-5) + optional Group-16 Q8_1 quantization.
//    cfg = [C, w_off]; Dispatch: (1, B, 1); wg_x = 512.
fn df2_rmsnorm_q8_b(
    X: const f32[:],           // [B * C]
    W: const f32[:],           // [w_off + C]
    cfg: const u32[:],         // [C, w_off]
    Y_f32: distinct f32[:],    // [B * C]
    Y_q8: distinct u32[:],     // [B * (C / 4)]
    Y_db: distinct f32[:],     // [B * (C / 8)]
) {
    gpu_workgroup(512, 1, 1);
    var sWarp: f32[16] = [0.0; 16];
    var sV: f32[512] = [0.0; 512];

    let b: u32 = gpu_wg_y();
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let C: u32 = cfg[0];
    let w_off: u32 = cfg[1];
    let b_off: u32 = b * C;

    var ss: f32 = 0.0;
    var i: u32 = lx;
    while i < C {
        let v: f32 = X[b_off + i];
        ss = ss + v * v;
        i = i + 512;
    }
    let wsum: f32 = gpu_subgroup_add(ss);
    if lane == 0 { sWarp[wy] = wsum; }
    gpu_barrier();
    let total_ss: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3]
                      + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7]
                      + sWarp[8] + sWarp[9] + sWarp[10] + sWarp[11]
                      + sWarp[12] + sWarp[13] + sWarp[14] + sWarp[15];
    let rstd: f32 = 1.0 / sqrt(total_ss / (C as f32) + 1.0e-5);

    var base: u32 = 0;
    while base < C {
        let c: u32 = base + lx;
        var v: f32 = 0.0;
        if c < C {
            v = X[b_off + c] * rstd * W[w_off + c];
            Y_f32[b_off + c] = v;
        }
        sV[lx] = v;
        gpu_barrier();

        if (lx & 15) == 0 && c < C {
            var amax: f32 = 0.0;
            var j: u32 = 0;
            while j < 16 {
                let sv: f32 = sV[lx + j];
                let av: f32 = if sv < 0.0 { -sv } else { sv };
                if av > amax { amax = av; }
                j = j + 1;
            }
            let d: f32 = if amax > 1.0e-8 { amax / 127.0 } else { 0.0 };
            let id: f32 = if amax > 1.0e-8 { 127.0 / amax } else { 0.0 };
            let g_glob: u32 = c >> 4;
            let q_dst: u32 = b * (C >> 2) + g_glob * 4;
            var qsum: i32 = 0;
            var w: u32 = 0;
            while w < 4 {
                var pk: u32 = 0;
                var k: u32 = 0;
                while k < 4 {
                    let qf: f32 = sV[lx + w * 4 + k] * id;
                    var qi: i32 = (if qf >= 0.0 { qf + 0.5 } else { qf - 0.5 }) as i32;
                    if qi < -127 { qi = -127; }
                    if qi > 127 { qi = 127; }
                    qsum = qsum + qi;
                    let qb: u32 = (qi as u32) & 255;
                    pk = pk | (qb << (k * 8));
                    k = k + 1;
                }
                Y_q8[q_dst + w] = pk;
                w = w + 1;
            }
            let db_dst: u32 = b * (C >> 3) + g_glob * 2;
            Y_db[db_dst] = d;
            Y_db[db_dst + 1] = -(d * (qsum as f32));
        }
        gpu_barrier();
        base = base + 512;
    }
}

// 3. Batched Q4_0 x Q8_1 DP4A GEMM (4 tokens per wg_y tile, 4 output rows per WG).
//    Supports B=1..8 (gy = (B + 3) / 4); reads B_active from dyn_cfg[1] so inject (n_acc=1..4)
//    and draft (B=4 or 8) reuse the exact same kernel without re-recording.
//    cfg = [n_grps, N, q_off_uvec4, s_off_u32]; Dispatch: ((N + 3) / 4, B_tiles, 1); wg_x = 128.
fn df2_gemm_q4_b4(
    X_q8: const UVec4[:],      // [B_alloc * (2 * n_grps)]
    X_db: const f32[:],        // [B_alloc * (4 * n_grps)]
    W_q4: const UVec4[:],      // [q_off + N * n_grps]
    W_sc: const u32[:],        // [s_off + N * (n_grps / 2)] packed FP16 pairs
    cfg: const u32[:],         // [n_grps, N, q_off, s_off]
    dyn_cfg: const u32[:],     // [pos, B_active]
    Y: distinct f32[:],        // [B_alloc * N]
) {
    gpu_workgroup(128, 1, 1);
    let wg: u32 = gpu_wg_x();
    let b_base: u32 = gpu_wg_y() * 4;
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;

    let n_grps: u32 = cfg[0];
    let N: u32 = cfg[1];
    let q_off: u32 = cfg[2];
    let s_off: u32 = cfg[3];
    let B_act: u32 = dyn_cfg[1];
    let row: u32 = wg * 4 + wy;
    let n_pairs: u32 = n_grps >> 1;
    let is_hi: u32 = lane & 1;
    let mask: u32 = 252645135; // 0x0F0F0F0F
    let x_stride: u32 = n_grps << 1;
    let db_stride: u32 = n_grps << 2;

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;

    if row < N && b_base < B_act {
        let qr: u32 = q_off + row * n_grps;
        let sr: u32 = s_off + row * n_pairs;
        let xb0: u32 = b_base * x_stride;
        let xb1: u32 = (b_base + 1) * x_stride;
        let xb2: u32 = (b_base + 2) * x_stride;
        let xb3: u32 = (b_base + 3) * x_stride;
        let db0: u32 = b_base * db_stride;
        let db1: u32 = (b_base + 1) * db_stride;
        let db2: u32 = (b_base + 2) * db_stride;
        let db3: u32 = (b_base + 3) * db_stride;

        var g: u32 = lane;
        while g < n_grps {
            let p: UVec4 = W_q4[qr + g];
            let sp: u32 = W_sc[sr + (g >> 1)];
            let d: f32 = if is_hi == 0 { gpu_unpack_f16_lo(sp) } else { gpu_unpack_f16_hi(sp) };
            let l0: u32 = p.x & mask; let l1: u32 = p.y & mask; let l2: u32 = p.z & mask; let l3: u32 = p.w & mask;
            let h0: u32 = (p.x >> 4) & mask; let h1: u32 = (p.y >> 4) & mask; let h2: u32 = (p.z >> 4) & mask; let h3: u32 = (p.w >> 4) & mask;

            let g2: u32 = g << 1;
            let g4: u32 = g << 2;

            var x0: UVec4 = X_q8[xb0 + g2];
            var x1: UVec4 = X_q8[xb0 + g2 + 1];
            acc0 = acc0 + d * (((gpu_dp4a(l0, x0.x) + gpu_dp4a(l1, x0.y) + gpu_dp4a(l2, x0.z) + gpu_dp4a(l3, x0.w)) as f32) * X_db[db0 + g4]
                             + ((gpu_dp4a(h0, x1.x) + gpu_dp4a(h1, x1.y) + gpu_dp4a(h2, x1.z) + gpu_dp4a(h3, x1.w)) as f32) * X_db[db0 + g4 + 2]
                             + 8.0 * (X_db[db0 + g4 + 1] + X_db[db0 + g4 + 3]));

            x0 = X_q8[xb1 + g2]; x1 = X_q8[xb1 + g2 + 1];
            acc1 = acc1 + d * (((gpu_dp4a(l0, x0.x) + gpu_dp4a(l1, x0.y) + gpu_dp4a(l2, x0.z) + gpu_dp4a(l3, x0.w)) as f32) * X_db[db1 + g4]
                             + ((gpu_dp4a(h0, x1.x) + gpu_dp4a(h1, x1.y) + gpu_dp4a(h2, x1.z) + gpu_dp4a(h3, x1.w)) as f32) * X_db[db1 + g4 + 2]
                             + 8.0 * (X_db[db1 + g4 + 1] + X_db[db1 + g4 + 3]));

            x0 = X_q8[xb2 + g2]; x1 = X_q8[xb2 + g2 + 1];
            acc2 = acc2 + d * (((gpu_dp4a(l0, x0.x) + gpu_dp4a(l1, x0.y) + gpu_dp4a(l2, x0.z) + gpu_dp4a(l3, x0.w)) as f32) * X_db[db2 + g4]
                             + ((gpu_dp4a(h0, x1.x) + gpu_dp4a(h1, x1.y) + gpu_dp4a(h2, x1.z) + gpu_dp4a(h3, x1.w)) as f32) * X_db[db2 + g4 + 2]
                             + 8.0 * (X_db[db2 + g4 + 1] + X_db[db2 + g4 + 3]));

            x0 = X_q8[xb3 + g2]; x1 = X_q8[xb3 + g2 + 1];
            acc3 = acc3 + d * (((gpu_dp4a(l0, x0.x) + gpu_dp4a(l1, x0.y) + gpu_dp4a(l2, x0.z) + gpu_dp4a(l3, x0.w)) as f32) * X_db[db3 + g4]
                             + ((gpu_dp4a(h0, x1.x) + gpu_dp4a(h1, x1.y) + gpu_dp4a(h2, x1.z) + gpu_dp4a(h3, x1.w)) as f32) * X_db[db3 + g4 + 2]
                             + 8.0 * (X_db[db3 + g4 + 1] + X_db[db3 + g4 + 3]));

            g = g + 32;
        }
    }

    let tot0: f32 = gpu_subgroup_add(acc0);
    let tot1: f32 = gpu_subgroup_add(acc1);
    let tot2: f32 = gpu_subgroup_add(acc2);
    let tot3: f32 = gpu_subgroup_add(acc3);
    if lane == 0 && row < N {
        if b_base < B_act { Y[b_base * N + row] = tot0; }
        if b_base + 1 < B_act { Y[(b_base + 1) * N + row] = tot1; }
        if b_base + 2 < B_act { Y[(b_base + 2) * N + row] = tot2; }
        if b_base + 3 < B_act { Y[(b_base + 3) * N + row] = tot3; }
    }
}

// 4. Side-0 GroupedDynamicCausalConv (kernel=2, group_size=16) fused with Group-16 Q8_1 quant.
//    Base layout: [side(2), tap(2), C] -> side 0 uses [0..2*C].
//    Dyn layout:  [B, side(2), tap(2), n_groups(416)] -> side 0 uses [0..2*416].
//    cfg = [C, base_off]; Dispatch: (C / 256, B, 1); wg_x = 256.
fn df2_conv_in_q8_b(
    H_in: const f32[:],        // [B * C]
    Dyn: const f32[:],         // [B * 1664]
    Base: const f32[:],        // [n_layers * 4 * C]
    cfg: const u32[:],         // [C, base_off]
    Out_q8: distinct u32[:],   // [B * (C / 4)]
    Out_db: distinct f32[:],   // [B * (C / 8)]
) {
    gpu_workgroup(256, 1, 1);
    var sV: f32[256] = [0.0; 256];

    let wg: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let lx: u32 = gpu_lx();
    let C: u32 = cfg[0];
    let base_off: u32 = cfg[1];
    let n_groups: u32 = C >> 4;
    let c: u32 = wg * 256 + lx;

    var v: f32 = 0.0;
    if c < C {
        let g: u32 = c >> 4;
        let dyn_b: u32 = b * (4 * n_groups);
        let w0: f32 = Base[base_off + c] + Dyn[dyn_b + g];
        v = w0 * H_in[b * C + c];
        if b > 0 {
            let w1: f32 = Base[base_off + C + c] + Dyn[dyn_b + n_groups + g];
            v = v + w1 * H_in[(b - 1) * C + c];
        }
    }
    sV[lx] = v;
    gpu_barrier();

    if (lx & 15) == 0 && c < C {
        var amax: f32 = 0.0;
        var j: u32 = 0;
        while j < 16 {
            let sv: f32 = sV[lx + j];
            let av: f32 = if sv < 0.0 { -sv } else { sv };
            if av > amax { amax = av; }
            j = j + 1;
        }
        let d: f32 = if amax > 1.0e-8 { amax / 127.0 } else { 0.0 };
        let id: f32 = if amax > 1.0e-8 { 127.0 / amax } else { 0.0 };
        let g_glob: u32 = c >> 4;
        let q_dst: u32 = b * (C >> 2) + g_glob * 4;
        var qsum: i32 = 0;
        var w: u32 = 0;
        while w < 4 {
            var pk: u32 = 0;
            var k: u32 = 0;
            while k < 4 {
                let qf: f32 = sV[lx + w * 4 + k] * id;
                var qi: i32 = (if qf >= 0.0 { qf + 0.5 } else { qf - 0.5 }) as i32;
                if qi < -127 { qi = -127; }
                if qi > 127 { qi = 127; }
                qsum = qsum + qi;
                let qb: u32 = (qi as u32) & 255;
                pk = pk | (qb << (k * 8));
                k = k + 1;
            }
            Out_q8[q_dst + w] = pk;
            w = w + 1;
        }
        let db_dst: u32 = b * (C >> 3) + g_glob * 2;
        Out_db[db_dst] = d;
        Out_db[db_dst + 1] = -(d * (qsum as f32));
    }
}

// 5. Side-1 GroupedDynamicCausalConv (kernel=2, group_size=16) fused with Residual Add.
//    Res[b, c] += conv_side1(H_in, Dyn, Base)[b, c].
//    cfg = [C, base_off]; Dispatch: (C / 256, B, 1); wg_x = 256.
fn df2_conv_out_res_b(
    H_in: const f32[:],        // [B * C]
    Dyn: const f32[:],         // [B * 1664]
    Base: const f32[:],        // [n_layers * 4 * C]
    cfg: const u32[:],         // [C, base_off]
    Res: distinct f32[:],      // [B * C]
) {
    gpu_workgroup(256, 1, 1);
    let c: u32 = gpu_wg_x() * 256 + gpu_lx();
    let b: u32 = gpu_wg_y();
    let C: u32 = cfg[0];
    let base_off: u32 = cfg[1];
    let n_groups: u32 = C >> 4;
    if c < C {
        let g: u32 = c >> 4;
        let dyn_b: u32 = b * (4 * n_groups) + 2 * n_groups;
        let w0: f32 = Base[base_off + 2 * C + c] + Dyn[dyn_b + g];
        var v: f32 = w0 * H_in[b * C + c];
        if b > 0 {
            let w1: f32 = Base[base_off + 3 * C + c] + Dyn[dyn_b + n_groups + g];
            v = v + w1 * H_in[(b - 1) * C + c];
        }
        Res[b * C + c] = Res[b * C + c] + v;
    }
}

// 6. DFlash-2 KV cache injection (per-head k_norm + NeoX split-half RoPE at pos + b).
//    dyn_cfg = [pos_start, n_acc]; cfg = [layer, KV_H, max_seq].
//    Dispatch: (KV_H, B_max, 1); wg_x = 128.
fn df2_kv_inject(
    K_in: const f32[:],        // [B_max * kv_dim]
    V_in: const f32[:],        // [B_max * kv_dim]
    KNorm: const f32[:],       // [n_layers * 128]
    CosSin: const f32[:],      // [max_seq * 128]
    cfg: const u32[:],         // [layer, KV_H, max_seq]
    dyn_cfg: const u32[:],     // [pos_start, n_acc]
    K_cache: distinct u32[:],  // transposed [n_layers, KV_H, 64, max_seq] packed 2xF16 (split-half pairs (d, d+64))
    V_cache: distinct u32[:],  // row-major  [n_layers, max_seq, KV_H, 64] packed 2xF16 (adjacent pairs (2d, 2d+1))
) {
    gpu_workgroup(128, 1, 1);
    var sK: f32[128] = [0.0; 128];
    var sWarp: f32[4] = [0.0; 4];

    let kvh: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let n_acc: u32 = dyn_cfg[1];
    if b >= n_acc { return; }

    let layer: u32 = cfg[0];
    let KV_H: u32 = cfg[1];
    let max_seq: u32 = cfg[2];
    let pos: u32 = dyn_cfg[0] + b;
    let kv_dim: u32 = KV_H * 128;
    let kv_dim2: u32 = KV_H * 64;

    let kv: f32 = K_in[b * kv_dim + kvh * 128 + lx];
    let kss_w: f32 = gpu_subgroup_add(kv * kv);
    if lane == 0 { sWarp[wy] = kss_w; }
    gpu_barrier();
    let k_rstd: f32 = 1.0 / sqrt((sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3]) / 128.0 + 1.0e-5);
    sK[lx] = kv * k_rstd * KNorm[layer * 128 + lx];
    gpu_barrier();

    let kv_dst: u32 = layer * max_seq * kv_dim2 + pos * kv_dim2 + kvh * 64;
    let k_base: u32 = (layer * KV_H + kvh) * 64 * max_seq;
    if lx < 64 {
        let k0: f32 = sK[lx];
        let k1: f32 = sK[lx + 64];
        let c_val: f32 = CosSin[pos * 128 + lx];
        let s_val: f32 = CosSin[pos * 128 + 64 + lx];
        let kr0: f32 = llama_rope_x0(k0, k1, c_val, s_val);
        let kr1: f32 = llama_rope_x1(k0, k1, c_val, s_val);
        K_cache[k_base + lx * max_seq + pos] = gpu_pack_f16(kr0, kr1);

        let v_src: u32 = b * kv_dim + kvh * 128;
        V_cache[kv_dst + lx] = gpu_pack_f16(V_in[v_src + 2 * lx], V_in[v_src + 2 * lx + 1]);
    }
}

// 7. Draft-block K_blk prep: per-head k_norm + NeoX split-half RoPE at pos + b -> K_blk_rot.
//    Dispatch: (KV_H, B_blk, 1); wg_x = 128.
fn df2_kv_blk_prep(
    K_in: const f32[:],          // [B_blk * kv_dim]
    KNorm: const f32[:],         // [n_layers * 128]
    CosSin: const f32[:],        // [max_seq * 128]
    cfg: const u32[:],           // [layer, KV_H, max_seq]
    dyn_cfg: const u32[:],       // [pos, B_blk]
    K_blk_rot: distinct f32[:],  // [B_blk * kv_dim]
) {
    gpu_workgroup(128, 1, 1);
    var sK: f32[128] = [0.0; 128];
    var sWarp: f32[4] = [0.0; 4];

    let kvh: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let layer: u32 = cfg[0];
    let KV_H: u32 = cfg[1];
    let pos: u32 = dyn_cfg[0] + b;
    let kv_dim: u32 = KV_H * 128;
    let k_off: u32 = b * kv_dim + kvh * 128;

    let kv: f32 = K_in[k_off + lx];
    let kss_w: f32 = gpu_subgroup_add(kv * kv);
    if lane == 0 { sWarp[wy] = kss_w; }
    gpu_barrier();
    let k_rstd: f32 = 1.0 / sqrt((sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3]) / 128.0 + 1.0e-5);
    sK[lx] = kv * k_rstd * KNorm[layer * 128 + lx];
    gpu_barrier();

    if lx < 64 {
        let k0: f32 = sK[lx];
        let k1: f32 = sK[lx + 64];
        let c_val: f32 = CosSin[pos * 128 + lx];
        let s_val: f32 = CosSin[pos * 128 + 64 + lx];
        K_blk_rot[k_off + lx] = llama_rope_x0(k0, k1, c_val, s_val);
        K_blk_rot[k_off + lx + 64] = llama_rope_x1(k0, k1, c_val, s_val);
    }
}

// 8. DFlash-2 Bidirectional GQA (32:8, d_h=128) over [K_ctx[0..pos-1], K_blk_rot[0..B_blk-1]].
//    Applies per-head q_norm + NeoX split-half RoPE at pos + b.
//    Dispatch: (H, B_blk, 1); wg_x = 512.
fn df2_bidir_attn_b(
    Q_in: const f32[:],          // [B_blk * H * 128]
    K_blk_rot: const f32[:],     // [B_blk * KV_H * 128]
    V_blk: const f32[:],         // [B_blk * KV_H * 128]
    QNorm: const f32[:],         // [n_layers * 128]
    CosSin: const f32[:],        // [max_seq * 128]
    cfg: const u32[:],           // [layer, H, KV_H, max_seq]
    dyn_cfg: const u32[:],       // [pos, B_blk]
    K_cache_ro: const u32[:],    // transposed [n_layers, KV_H, 64, max_seq] packed 2xF16 (d, d+64)
    V_cache_ro: const u32[:],    // row-major  [n_layers, max_seq, KV_H, 64] packed 2xF16 (2d, 2d+1)
    Out: distinct f32[:],        // [B_blk * H * 128]
) {
    gpu_workgroup(512, 1, 1);
    var sQ: f32[128] = [0.0; 128];
    var sScore: f32[512] = [0.0; 512];
    var sWarp: f32[16] = [0.0; 16];
    var sVout: f32[512] = [0.0; 512];

    let h: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let layer: u32 = cfg[0];
    let H: u32 = cfg[1];
    let KV_H: u32 = cfg[2];
    let max_seq: u32 = cfg[3];
    let pos_base: u32 = dyn_cfg[0];
    let B_blk: u32 = dyn_cfg[1];
    let total_len: u32 = pos_base + B_blk;
    let q_pos: u32 = pos_base + b;
    let kv_dim: u32 = KV_H * 128;
    let kv_dim2: u32 = KV_H * 64;
    let n_q: u32 = H * 128;
    let kvh: u32 = h / (H / KV_H);
    let kv_layer_base: u32 = layer * max_seq * kv_dim2 + kvh * 64;
    let k_layer_base: u32 = (layer * KV_H + kvh) * 64 * max_seq;

    var qv: f32 = 0.0;
    if lx < 128 {
        qv = Q_in[b * n_q + h * 128 + lx];
    }
    let qss_w: f32 = gpu_subgroup_add(qv * qv);
    if lane == 0 && wy < 4 { sWarp[wy] = qss_w; }
    gpu_barrier();
    let q_rstd: f32 = 1.0 / sqrt((sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3]) / 128.0 + 1.0e-5);
    if lx < 128 {
        sQ[lx] = qv * q_rstd * QNorm[layer * 128 + lx];
    }
    gpu_barrier();

    // NeoX split-half RoPE on Q
    if lx < 64 {
        let q0: f32 = sQ[lx];
        let q1: f32 = sQ[lx + 64];
        let c_val: f32 = CosSin[q_pos * 128 + lx];
        let s_val: f32 = CosSin[q_pos * 128 + 64 + lx];
        sQ[lx] = llama_rope_x0(q0, q1, c_val, s_val);
        sQ[lx + 64] = llama_rope_x1(q0, q1, c_val, s_val);
    }
    gpu_barrier();

    let d_i: u32 = lx & 127;
    let d_hi: u32 = d_i & 1;
    let grp: u32 = lx >> 7;
    let vb0: u32 = kv_layer_base + (d_i >> 1);
    var acc: f32 = 0.0;
    var run_m: f32 = -64.0;
    var run_l: f32 = 0.0;
    var tile: u32 = 0;
    while tile < total_len {
        let t_tok: u32 = tile + lx;
        let rem: u32 = total_len - tile;
        let t_cnt: u32 = if rem > 512 { 512 } else { rem };
        var local_mx: f32 = -64.0;
        if lx < t_cnt {
            var dot: f32 = 0.0;
            if t_tok < pos_base {
                let kb: u32 = k_layer_base + t_tok;
                var d: u32 = 0;
                while d < 64 {
                    let pk0: u32 = K_cache_ro[kb + d * max_seq];
                    let pk1: u32 = K_cache_ro[kb + (d + 1) * max_seq];
                    dot = dot + sQ[d]      * gpu_unpack_f16_lo(pk0)
                              + sQ[d + 64] * gpu_unpack_f16_hi(pk0)
                              + sQ[d + 1]  * gpu_unpack_f16_lo(pk1)
                              + sQ[d + 65] * gpu_unpack_f16_hi(pk1);
                    d = d + 2;
                }
            } else {
                let bj: u32 = t_tok - pos_base;
                let kb_off: u32 = bj * kv_dim + kvh * 128;
                var d: u32 = 0;
                while d < 128 {
                    dot = dot + sQ[d] * K_blk_rot[kb_off + d];
                    d = d + 1;
                }
            }
            var sc: f32 = dot * 0.0883883476;
            if sc < -64.0 { sc = -64.0; }
            if sc > 64.0 { sc = 64.0; }
            sScore[lx] = sc;
            local_mx = sc;
        }
        let w_mx: f32 = gpu_subgroup_max(local_mx);
        gpu_barrier();
        if lane == 0 { sWarp[wy] = w_mx; }
        gpu_barrier();

        var g_mx: f32 = -64.0;
        if lane < 16 { g_mx = sWarp[lane]; }
        let tile_mx: f32 = gpu_subgroup_max(g_mx);
        let new_m: f32 = if tile == 0 { tile_mx } else if tile_mx > run_m { tile_mx } else { run_m };
        let alpha: f32 = if tile == 0 { 0.0 } else { exp(run_m - new_m) };

        var local_ex: f32 = 0.0;
        if lx < t_cnt {
            local_ex = exp(llama_softmax_shift(sScore[lx], new_m));
            sScore[lx] = local_ex;
        }
        let w_ex: f32 = gpu_subgroup_add(local_ex);
        gpu_barrier();
        if lane == 0 { sWarp[wy] = w_ex; }
        gpu_barrier();

        var g_ex: f32 = 0.0;
        if lane < 16 { g_ex = sWarp[lane]; }
        let tile_sum: f32 = gpu_subgroup_add(g_ex);

        acc = acc * alpha;
        var t: u32 = grp;
        while t < t_cnt {
            let t_abs: u32 = tile + t;
            let pv: u32 = if t_abs < pos_base { V_cache_ro[vb0 + t_abs * kv_dim2] } else { 0 };
            let v_val: f32 = if t_abs < pos_base {
                if d_hi != 0 { gpu_unpack_f16_hi(pv) } else { gpu_unpack_f16_lo(pv) }
            } else {
                V_blk[(t_abs - pos_base) * kv_dim + kvh * 128 + d_i]
            };
            acc = acc + sScore[t] * v_val;
            t = t + 4;
        }
        run_l = run_l * alpha + tile_sum;
        run_m = new_m;
        gpu_barrier();
        tile = tile + 512;
    }

    let inv_sum: f32 = 1.0 / (run_l + 1.0e-12);
    sVout[lx] = acc;
    gpu_barrier();

    if lx < 128 {
        let v_sum: f32 = (sVout[lx] + sVout[128 + lx] + sVout[256 + lx] + sVout[384 + lx]) * inv_sum;
        Out[b * n_q + h * 128 + lx] = v_sum;
    }
}

// 9. Fused SwiGLU (silu(Gate) * Up) + Group-16 Q8_1 quantization.
//    cfg = [H_ff]; Dispatch: (H_ff / 256, B, 1); wg_x = 256.
fn df2_swiglu_q8_b(
    Gate: const f32[:],        // [B * H_ff]
    Up: const f32[:],          // [B * H_ff]
    cfg: const u32[:],         // [H_ff]
    Out_q8: distinct u32[:],   // [B * (H_ff / 4)]
    Out_db: distinct f32[:],   // [B * (H_ff / 8)]
) {
    gpu_workgroup(256, 1, 1);
    var sV: f32[256] = [0.0; 256];

    let wg: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let lx: u32 = gpu_lx();
    let H_ff: u32 = cfg[0];
    let c: u32 = wg * 256 + lx;

    var v: f32 = 0.0;
    if c < H_ff {
        let g: f32 = Gate[b * H_ff + c];
        let u: f32 = Up[b * H_ff + c];
        v = (g / (1.0 + exp(-g))) * u;
    }
    sV[lx] = v;
    gpu_barrier();

    if (lx & 15) == 0 && c < H_ff {
        var amax: f32 = 0.0;
        var j: u32 = 0;
        while j < 16 {
            let sv: f32 = sV[lx + j];
            let av: f32 = if sv < 0.0 { -sv } else { sv };
            if av > amax { amax = av; }
            j = j + 1;
        }
        let d: f32 = if amax > 1.0e-8 { amax / 127.0 } else { 0.0 };
        let id: f32 = if amax > 1.0e-8 { 127.0 / amax } else { 0.0 };
        let g_glob: u32 = c >> 4;
        let q_dst: u32 = b * (H_ff >> 2) + g_glob * 4;
        var qsum: i32 = 0;
        var w: u32 = 0;
        while w < 4 {
            var pk: u32 = 0;
            var k: u32 = 0;
            while k < 4 {
                let qf: f32 = sV[lx + w * 4 + k] * id;
                var qi: i32 = (if qf >= 0.0 { qf + 0.5 } else { qf - 0.5 }) as i32;
                if qi < -127 { qi = -127; }
                if qi > 127 { qi = 127; }
                qsum = qsum + qi;
                let qb: u32 = (qi as u32) & 255;
                pk = pk | (qb << (k * 8));
                k = k + 1;
            }
            Out_q8[q_dst + w] = pk;
            w = w + 1;
        }
        let db_dst: u32 = b * (H_ff >> 3) + g_glob * 2;
        Out_db[db_dst] = d;
        Out_db[db_dst + 1] = -(d * (qsum as f32));
    }
}

// 10. Top-16 Stage 1 for DFlash-2 candidate_selector: Dispatch (64, B, 1), wg_x = 256.
//     Finds top-4 raw logits per WG (256 candidates/token total, approximate global top-16;
//     exact global top-1). Uses raw logits matching Muse-Glimmer-1.5-30B-assistant config.
fn df2_topk16_p1(
    Logits: const f32[:],      // [B * V]
    cfg: const u32[:],         // [V]
    PartVal: distinct f32[:],  // [B * 256]
    PartIdx: distinct u32[:],  // [B * 256]
) {
    gpu_workgroup(256, 1, 1);
    var sVal: f32[256] = [0.0; 256];
    var sIdx: u32[256] = [0; 256];
    var sRVal: f32[256] = [0.0; 256];
    var sRIdx: u32[256] = [0; 256];
    var sWin: u32[1] = [0; 1];

    let wg: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let lx: u32 = gpu_lx();
    let V: u32 = cfg[0];
    let base: u32 = b * V;

    var best_v: f32 = -1.0e9;
    var best_i: u32 = 0;
    var i: u32 = wg * 256 + lx;
    while i < V {
        let v: f32 = Logits[base + i];
        if v > best_v { best_v = v; best_i = i; }
        i = i + 16384;
    }
    sVal[lx] = best_v;
    sIdx[lx] = best_i;
    gpu_barrier();

    var k: u32 = 0;
    while k < 4 {
        sRVal[lx] = sVal[lx];
        sRIdx[lx] = lx;
        gpu_barrier();

        var st: u32 = 128;
        while st > 0 {
            if lx < st {
                if sRVal[lx + st] > sRVal[lx] {
                    sRVal[lx] = sRVal[lx + st];
                    sRIdx[lx] = sRIdx[lx + st];
                }
            }
            gpu_barrier();
            st = st >> 1;
        }
        if lx == 0 {
            let win_t: u32 = sRIdx[0];
            sWin[0] = win_t;
            PartVal[(b * 64 + wg) * 4 + k] = sRVal[0];
            PartIdx[(b * 64 + wg) * 4 + k] = sIdx[win_t];
        }
        gpu_barrier();
        if lx == sWin[0] { sVal[lx] = -1.0e9; }
        gpu_barrier();
        k = k + 1;
    }
}

// 11. Top-16 Stage 2 for DFlash-2 candidate_selector: Dispatch (1, B, 1), wg_x = 256.
//     Extracts exact top-16 (val, idx) from the 256 per-token candidates.
fn df2_topk16_p2(
    PartVal: const f32[:],     // [B * 256]
    PartIdx: const u32[:],     // [B * 256]
    TopVal: distinct f32[:],   // [B * 16]
    TopIdx: distinct u32[:],   // [B * 16]
) {
    gpu_workgroup(256, 1, 1);
    var sVal: f32[256] = [0.0; 256];
    var sIdx: u32[256] = [0; 256];
    var sRVal: f32[256] = [0.0; 256];
    var sRIdx: u32[256] = [0; 256];
    var sWin: u32[1] = [0; 1];

    let b: u32 = gpu_wg_y();
    let lx: u32 = gpu_lx();
    sVal[lx] = PartVal[b * 256 + lx];
    sIdx[lx] = PartIdx[b * 256 + lx];
    gpu_barrier();

    var k: u32 = 0;
    while k < 16 {
        sRVal[lx] = sVal[lx];
        sRIdx[lx] = lx;
        gpu_barrier();

        var st: u32 = 128;
        while st > 0 {
            if lx < st {
                if sRVal[lx + st] > sRVal[lx] {
                    sRVal[lx] = sRVal[lx + st];
                    sRIdx[lx] = sRIdx[lx + st];
                }
            }
            gpu_barrier();
            st = st >> 1;
        }
        if lx == 0 {
            let win_t: u32 = sRIdx[0];
            sWin[0] = win_t;
            TopVal[b * 16 + k] = sRVal[0];
            TopIdx[b * 16 + k] = sIdx[win_t];
        }
        gpu_barrier();
        if lx == sWin[0] { sVal[lx] = -1.0e9; }
        gpu_barrier();
        k = k + 1;
    }
}
