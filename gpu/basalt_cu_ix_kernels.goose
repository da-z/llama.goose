// llama.goose: Sparse attention ("indexer") kernels for Qwen4 35B-A3B on CUDA (sm_120a).
// Every 4 consecutive cells form a block with one pooled key. A query scores each complete block as
// sum over 4 heads of relu(q_head . pooled_key) and attends to its best 512 complete blocks, plus the
// 1-3 cells of the unfinished block. With 512 complete blocks or fewer this is dense attention.
//
//   1. basalt_cu_ix_append:     raw keys -> ring of recent raw keys + pooled key of each finished block
//   2. basalt_cu_ix_qnorm:      raw queries -> RMSNorm, gamma, RoPE, f16
//   3. basalt_cu_ix_score:      prompt scores, 64 queries x a span of blocks (f16 tensor cores)
//   4. basalt_cu_ix_score_b8:   decode scores, up to 8 queries
//   5. basalt_cu_ix_select:     exact top 512 per query as a block bitmask (ties go to the lower block)
//   6. basalt_cu_ix_union:      bitmasks of 1 or 16 adjacent queries -> ascending (block, query mask) list
//   7. basalt_cu_ix_attn_list:  attention over one query's list on the Q8_0 cache (decode and legacy prefill)
//   8. basalt_cu_ix_reduce_b1: partial sums of a B=1 step -> gated Q8 output
//   9. basalt_cu_ix_flash:      prompt attention, 16 queries over the union of their blocks

fn ix_relu(x: f32) -> f32 {
    return if x > 0.0 { x } else { 0.0 };
}

fn ix_s8(w: u32, sh: u32) -> f32 {
    let b: u32 = (w >> sh) & 255;
    return (if b >= 128 { (b as i32) - 256 } else { b as i32 }) as f32;
}

fn ix_popc(v: u32) -> u32 {
    var x: u32 = v;
    x = x - ((x >> 1) & 0x55555555);
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333);
    x = (x + (x >> 4)) & 0x0F0F0F0F;
    return (x * 0x01010101) >> 24;
}

// Warp-wide OR of a u32.
fn ix_or32(v: u32) -> u32 {
    var x: u32 = v;
    x = x | gpu_shfl_xor(x, 16);
    x = x | gpu_shfl_xor(x, 8);
    x = x | gpu_shfl_xor(x, 4);
    x = x | gpu_shfl_xor(x, 2);
    x = x | gpu_shfl_xor(x, 1);
    return x;
}

// Warp-wide inclusive prefix sum of a u32.
fn ix_scan32(v: u32, lane: u32) -> u32 {
    var x: u32 = v;
    let o1: u32 = gpu_shfl_idx(x, lane - 1);   if lane >= 1 { x = x + o1; }
    let o2: u32 = gpu_shfl_idx(x, lane - 2);   if lane >= 2 { x = x + o2; }
    let o4: u32 = gpu_shfl_idx(x, lane - 4);   if lane >= 4 { x = x + o4; }
    let o8: u32 = gpu_shfl_idx(x, lane - 8);   if lane >= 8 { x = x + o8; }
    let o16: u32 = gpu_shfl_idx(x, lane - 16); if lane >= 16 { x = x + o16; }
    return x;
}

// =========================================================================
// 1. Raw key -> ring + pooled key
//    Raw keys are kept as f16. When the 4th cell of a block is written, its pooled key is
//    rope(rms_norm(mean of 4 raw keys) * gamma) at the block's first position. A rejected draft needs
//    no rollback: writing the cell again recomputes the block.
//    mode bit 0: write pooled keys; bit 1: write the ring (last 8 rows). A batch longer than 8 rows
//    must use two dispatches (pool, then ring), because the ring rows it writes may still be read.
//    Dispatch: (1, B, 1), wg=(32, 1, 1)
// =========================================================================
fn basalt_cu_ix_append(
    K_raw: const f32[:],       // [B * 128]
    Gamma: const f32[:],       // [10 * 256] q_norm[128] | k_norm[128]
    CosSin: const f32[:],      // [max_seq * 64]
    PosBuf: const u32[:],      // [pos0, pos0 + n_valid]
    cfg: const u32[:],         // [al, max_blk, mode]
    Ring: u32[:],              // [10 * 16 * 64] f16x2
    Pool: distinct u32[:]      // [10 * max_blk * 64] f16x2
) {
    gpu_workgroup(32, 1, 1);
    let lane: u32 = gpu_lx();
    let b: u32 = gpu_wg_y();
    gpu_pdl_wait();
    let pos0: u32 = PosBuf[0];
    let n_valid: u32 = PosBuf[1] - pos0;
    if b >= n_valid { return; }
    let al: u32 = cfg[0];
    let mode: u32 = cfg[2];
    let pos: u32 = pos0 + b;
    let w: u32 = lane * 2;
    let d: u32 = lane * 4;
    let ring_b: u32 = al * 1024;
    let u0: u32 = gpu_pack_f16(K_raw[b * 128 + d], K_raw[b * 128 + d + 1]);
    let u1: u32 = gpu_pack_f16(K_raw[b * 128 + d + 2], K_raw[b * 128 + d + 3]);

    if (mode & 1) != 0 && (pos & 3) == 3 {
        var x0: f32 = 0.0; var x1: f32 = 0.0; var x2: f32 = 0.0; var x3: f32 = 0.0;
        for j in 0..3 {
            let back: u32 = 3 - (j as u32);
            var p0: u32 = 0; var p1: u32 = 0;
            if b >= back {
                let rb: u32 = (b - back) * 128 + d;
                p0 = gpu_pack_f16(K_raw[rb], K_raw[rb + 1]);
                p1 = gpu_pack_f16(K_raw[rb + 2], K_raw[rb + 3]);
            } else {
                let rb: u32 = ring_b + ((pos - back) & 15) * 64 + w;
                p0 = Ring[rb];
                p1 = Ring[rb + 1];
            }
            x0 = x0 + gpu_unpack_f16_lo(p0); x1 = x1 + gpu_unpack_f16_hi(p0);
            x2 = x2 + gpu_unpack_f16_lo(p1); x3 = x3 + gpu_unpack_f16_hi(p1);
        }
        x0 = (x0 + gpu_unpack_f16_lo(u0)) * 0.25; x1 = (x1 + gpu_unpack_f16_hi(u0)) * 0.25;
        x2 = (x2 + gpu_unpack_f16_lo(u1)) * 0.25; x3 = (x3 + gpu_unpack_f16_hi(u1)) * 0.25;
        let sq: f32 = gpu_subgroup_add(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
        let inv: f32 = gpu_rsqrt(sq * 0.0078125 + 0.000001);
        let gb: u32 = al * 256 + 128 + d;
        x0 = x0 * inv * Gamma[gb];     x1 = x1 * inv * Gamma[gb + 1];
        x2 = x2 * inv * Gamma[gb + 2]; x3 = x3 * inv * Gamma[gb + 3];
        let r0: f32 = gpu_shfl_xor(x0, 8); let r1: f32 = gpu_shfl_xor(x1, 8);
        let r2: f32 = gpu_shfl_xor(x2, 8); let r3: f32 = gpu_shfl_xor(x3, 8);
        if lane < 16 {
            let cb: u32 = (pos - 3) * 64 + (lane & 7) * 8;
            let sg: f32 = if lane < 8 { -1.0 } else { 1.0 };
            x0 = x0 * CosSin[cb]     + sg * r0 * CosSin[cb + 1];
            x1 = x1 * CosSin[cb + 2] + sg * r1 * CosSin[cb + 3];
            x2 = x2 * CosSin[cb + 4] + sg * r2 * CosSin[cb + 5];
            x3 = x3 * CosSin[cb + 6] + sg * r3 * CosSin[cb + 7];
        }
        let pb: u32 = (al * cfg[1] + (pos >> 2)) * 64 + w;
        Pool[pb]     = gpu_pack_f16(x0, x1);
        Pool[pb + 1] = gpu_pack_f16(x2, x3);
    }
    if (mode & 2) != 0 && b + 8 >= n_valid {
        let rb: u32 = ring_b + (pos & 15) * 64 + w;
        Ring[rb]     = u0;
        Ring[rb + 1] = u1;
    }
    gpu_pdl_trigger();
}

// =========================================================================
// 2. Query norm: RMSNorm per 128-dim head, gamma, RoPE at the token's position, f16
//    Dispatch: (1, B, 1), wg=(128, 1, 1) -> one warp per head
// =========================================================================
fn basalt_cu_ix_qnorm(
    Q_raw: const f32[:],       // [B * 512]
    Gamma: const f32[:],       // [10 * 256]
    CosSin: const f32[:],      // [max_seq * 64]
    PosBuf: const u32[:],      // [pos0, pos0 + n_valid]
    cfg: const u32[:],         // [al]
    Q_n: distinct u32[:]       // [B * 4 * 64] f16x2
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let lane: u32 = lx & 31;
    let h: u32 = lx >> 5;
    let b: u32 = gpu_wg_y();
    gpu_pdl_wait();
    let pos0: u32 = PosBuf[0];
    if b >= PosBuf[1] - pos0 { return; }
    let d: u32 = lane * 4;
    let qb: u32 = b * 512 + h * 128 + d;
    var x0: f32 = Q_raw[qb];     var x1: f32 = Q_raw[qb + 1];
    var x2: f32 = Q_raw[qb + 2]; var x3: f32 = Q_raw[qb + 3];
    let sq: f32 = gpu_subgroup_add(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
    let inv: f32 = gpu_rsqrt(sq * 0.0078125 + 0.000001);
    let gb: u32 = cfg[0] * 256 + d;
    x0 = x0 * inv * Gamma[gb];     x1 = x1 * inv * Gamma[gb + 1];
    x2 = x2 * inv * Gamma[gb + 2]; x3 = x3 * inv * Gamma[gb + 3];
    let r0: f32 = gpu_shfl_xor(x0, 8); let r1: f32 = gpu_shfl_xor(x1, 8);
    let r2: f32 = gpu_shfl_xor(x2, 8); let r3: f32 = gpu_shfl_xor(x3, 8);
    if lane < 16 {
        let cb: u32 = (pos0 + b) * 64 + (lane & 7) * 8;
        let sg: f32 = if lane < 8 { -1.0 } else { 1.0 };
        x0 = x0 * CosSin[cb]     + sg * r0 * CosSin[cb + 1];
        x1 = x1 * CosSin[cb + 2] + sg * r1 * CosSin[cb + 3];
        x2 = x2 * CosSin[cb + 4] + sg * r2 * CosSin[cb + 5];
        x3 = x3 * CosSin[cb + 6] + sg * r3 * CosSin[cb + 7];
    }
    let ob: u32 = (b * 4 + h) * 64 + lane * 2;
    Q_n[ob]     = gpu_pack_f16(x0, x1);
    Q_n[ob + 1] = gpu_pack_f16(x2, x3);
    gpu_pdl_trigger();
}

// =========================================================================
// 3. Prompt scores. Each warp holds 8 queries x 4 heads in registers; 8 warps share 32-block key tiles.
//    Writes only the complete blocks of each query.
//    Dispatch: (ceil(stride / split), ceil(rows / 64), 1), wg=(256, 1, 1)
// =========================================================================
fn basalt_cu_ix_score(
    Q_n: const u32[:],         // [B * 4 * 64] f16x2
    Pool: const UVec4[:],      // [10 * max_blk * 16] f16x8
    PosBuf: const u32[:],      // [pos0, pos0 + n_valid]
    cfg: const u32[:],         // [al, max_blk, row0, rows, stride, split]
    S: distinct f32[:]         // [rows * stride]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let lane: u32 = lx & 31;
    let gid: u32 = lane >> 2;
    let tid: u32 = lane & 3;
    let row0: u32 = cfg[2];
    let n_valid: u32 = PosBuf[1] - PosBuf[0];
    let rows: u32 = if row0 >= n_valid { 0 } else if n_valid - row0 < cfg[3] { n_valid - row0 } else { cfg[3] };
    let g0: u32 = gpu_wg_y() * 64;
    if g0 >= rows { return; }
    let n_row: u32 = if rows - g0 < 64 { rows - g0 } else { 64 };
    let pos_g: u32 = PosBuf[0] + row0 + g0;
    let bid0: u32 = gpu_wg_x() * cfg[5];
    let nb_wg: u32 = (pos_g + n_row) >> 2;
    if bid0 >= nb_wg { return; }
    let bid1: u32 = if nb_wg < bid0 + cfg[5] { nb_wg } else { bid0 + cfg[5] };

    let tk: u32 = (lx >> 5) * 8 + gid;
    let row_ok: bool = tk < n_row;
    let nb: u32 = if row_ok { (pos_g + tk + 1) >> 2 } else { 0 };
    let nb_wp: u32 = gpu_shfl_idx(nb, 28);
    var nb_w: u32 = nb_wp;
    if (lx >> 5) * 8 + 8 > n_row { nb_w = nb_wg; }

    var sK: u32[4096] = [0; 4096]; // 2 x 32 blocks x 64 words
    var qa: u32[64] = [0; 64];     // 4 heads x 8 steps x 2
    if row_ok {
        let qb: u32 = (row0 + g0 + tk) * 256 + tid;
        for h in 0..4 {
            for k in 0..8 {
                qa[h * 16 + k * 2]     = Q_n[qb + (h as u32) * 64 + (k as u32) * 8];
                qa[h * 16 + k * 2 + 1] = Q_n[qb + (h as u32) * 64 + (k as u32) * 8 + 4];
            }
        }
    }

    // Tile loads: 512 vectors per tile, 2 per thread, swizzled so 8 keys never share a bank
    let kb0: u32 = lx >> 4; let kb1: u32 = kb0 + 16; let kv: u32 = lx & 15;
    let kd0: u32 = kb0 * 64 + ((kv ^ (kb0 & 7)) << 2);
    let kd1: u32 = kb1 * 64 + ((kv ^ (kb1 & 7)) << 2);
    let pool_b: u32 = cfg[0] * cfg[1] * 16;
    let sw: u32 = gid << 2;
    let sb: u32 = (g0 + tk) * cfg[4];

    gpu_cp_async16(sK, kd0, Pool, pool_b + (bid0 + kb0) * 16 + kv);
    gpu_cp_async16(sK, kd1, Pool, pool_b + (bid0 + kb1) * 16 + kv);
    gpu_cp_async_commit();
    var bt: u32 = bid0;
    var buf: u32 = 0;
    while bt < bid1 {
        let nx: u32 = bt + 32;
        if nx < bid1 {
            gpu_cp_async16(sK, (2048 - buf) + kd0, Pool, pool_b + (nx + kb0) * 16 + kv);
            gpu_cp_async16(sK, (2048 - buf) + kd1, Pool, pool_b + (nx + kb1) * 16 + kv);
        }
        gpu_cp_async_commit();
        gpu_cp_async_wait1();
        gpu_barrier();
        if bt < nb_w {
            for n8 in 0..4 {
                let kr: u32 = buf + ((n8 as u32) * 8 + gid) * 64;
                var c0: f32 = 0.0; var c1: f32 = 0.0; var c2: f32 = 0.0; var c3: f32 = 0.0;
                var e0: f32 = 0.0; var e1: f32 = 0.0; var e2: f32 = 0.0; var e3: f32 = 0.0;
                for k in 0..8 {
                    let b0: u32 = sK[kr + (((k as u32) * 8 + tid) ^ sw)];
                    let b1: u32 = sK[kr + (((k as u32) * 8 + 4 + tid) ^ sw)];
                    gpu_mma_f16_16x8x16(c0, c1, c2, c3, qa[k * 2], qa[16 + k * 2], qa[k * 2 + 1], qa[16 + k * 2 + 1], b0, b1);
                    gpu_mma_f16_16x8x16(e0, e1, e2, e3, qa[32 + k * 2], qa[48 + k * 2], qa[32 + k * 2 + 1], qa[48 + k * 2 + 1], b0, b1);
                }
                let blk: u32 = bt + (n8 as u32) * 8 + tid * 2;
                if blk < nb { S[sb + blk] = ix_relu(c0) + ix_relu(c2) + ix_relu(e0) + ix_relu(e2); }
                if blk + 1 < nb { S[sb + blk + 1] = ix_relu(c1) + ix_relu(c3) + ix_relu(e1) + ix_relu(e3); }
            }
        }
        gpu_barrier();
        bt = nx;
        buf = 2048 - buf;
    }
    gpu_cp_async_wait0();
}

// =========================================================================
// 4. Decode scores: the same arithmetic for up to 8 queries; each warp scores 32 blocks.
//    Dispatch: (max_blk / 128, 1, 1), wg=(128, 1, 1)
// =========================================================================
fn basalt_cu_ix_score_b8(
    Q_n: const u32[:],         // [8 * 4 * 64] f16x2
    Pool: const u32[:],        // [10 * max_blk * 64] f16x2
    PosBuf: const u32[:],      // [pos0, pos0 + n_valid]
    cfg: const u32[:],         // [al, max_blk]
    S: distinct f32[:]         // [8 * max_blk]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let lane: u32 = lx & 31;
    let gid: u32 = lane >> 2;
    let tid: u32 = lane & 3;
    gpu_pdl_wait();
    let n_valid: u32 = PosBuf[1] - PosBuf[0];
    let bt: u32 = gpu_wg_x() * 128 + (lx >> 5) * 32;
    if n_valid == 0 || bt >= (PosBuf[1] >> 2) { return; }
    let nb: u32 = if gid < n_valid { (PosBuf[0] + gid + 1) >> 2 } else { 0 };
    let max_blk: u32 = cfg[1];

    var qa: u32[64] = [0; 64];
    if gid < n_valid {
        for h in 0..4 {
            for k in 0..8 {
                qa[h * 16 + k * 2]     = Q_n[gid * 256 + (h as u32) * 64 + (k as u32) * 8 + tid];
                qa[h * 16 + k * 2 + 1] = Q_n[gid * 256 + (h as u32) * 64 + (k as u32) * 8 + 4 + tid];
            }
        }
    }
    for n8 in 0..4 {
        let kr: u32 = (cfg[0] * max_blk + bt + (n8 as u32) * 8 + gid) * 64 + tid;
        var kw: u32[16] = [0; 16];
        for k in 0..16 { kw[k] = Pool[kr + (k as u32) * 4]; }
        var c0: f32 = 0.0; var c1: f32 = 0.0; var c2: f32 = 0.0; var c3: f32 = 0.0;
        var e0: f32 = 0.0; var e1: f32 = 0.0; var e2: f32 = 0.0; var e3: f32 = 0.0;
        for k in 0..8 {
            gpu_mma_f16_16x8x16(c0, c1, c2, c3, qa[k * 2], qa[16 + k * 2], qa[k * 2 + 1], qa[16 + k * 2 + 1], kw[k * 2], kw[k * 2 + 1]);
            gpu_mma_f16_16x8x16(e0, e1, e2, e3, qa[32 + k * 2], qa[48 + k * 2], qa[32 + k * 2 + 1], qa[48 + k * 2 + 1], kw[k * 2], kw[k * 2 + 1]);
        }
        let blk: u32 = bt + (n8 as u32) * 8 + tid * 2;
        if blk < nb { S[gid * max_blk + blk] = ix_relu(c0) + ix_relu(c2) + ix_relu(e0) + ix_relu(e2); }
        if blk + 1 < nb { S[gid * max_blk + blk + 1] = ix_relu(c1) + ix_relu(c3) + ix_relu(e1) + ix_relu(e3); }
    }
    gpu_pdl_trigger();
}

// =========================================================================
// 5. Exact top 512 of one query's scores, as a bitmask over blocks.
//    Scores are >= 0, so their bit patterns sort like the values: a 3-digit radix select (11 + 11 + 9
//    bits, high to low) finds the 512th largest score exactly. Equal scores at the cut keep the lowest
//    block ids, found with one more histogram over block ids.
//    Dispatch: (1, rows, 1), wg=(256, 1, 1)
// =========================================================================
fn basalt_cu_ix_select(
    S: const Vec4[:],          // [rows * stride / 4]
    PosBuf: const u32[:],      // [pos0, pos0 + n_valid]
    cfg: const u32[:],         // [row0, rows, stride, words per row]
    Bits: distinct u32[:]      // [B * words]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let lane: u32 = lx & 31;
    let wy: u32 = lx >> 5;
    let r: u32 = gpu_wg_y();
    gpu_pdl_wait();
    let b: u32 = cfg[0] + r;
    if r >= cfg[1] || b >= PosBuf[1] - PosBuf[0] { return; }
    let nb: u32 = (PosBuf[0] + b + 1) >> 2;
    let nw: u32 = (nb + 31) >> 5;
    let bb: u32 = b * cfg[3];
    if nb <= 512 {
        if lx < nw {
            let left: u32 = nb - lx * 32;
            Bits[bb + lx] = if left >= 32 { 0xFFFFFFFF } else { (1 << left) - 1 };
        }
        return;
    }

    var sH: u32[2048] = [0; 2048];
    var sW: u32[8] = [0; 8];
    var sR: u32[4] = [0; 4];       // bin, count before it, count in it, last equal block to keep
    let s4: u32 = r * (cfg[2] >> 2);
    let n4: u32 = (nb + 3) >> 2;
    var need: u32 = 512;
    var pre: u32 = 0;
    var cut: u32 = 0xFFFFFFFF;
    // Passes 0-2: digits of the threshold. Pass 3: block ids, only if equal scores straddle the cut.
    for ps in 0..4 {
        if ps == 3 {
            if need == sR[2] { continue; }
        }
        for j in 0..8 { sH[lx * 8 + (j as u32)] = 0; }
        gpu_barrier();
        let sh: u32 = if ps == 0 { 20 } else if ps == 1 { 9 } else { 0 };
        let up: u32 = if ps == 0 { 31 } else if ps == 1 { 20 } else if ps == 2 { 9 } else { 0 };
        let msk: u32 = if ps == 2 { 511 } else { 2047 };
        var i: u32 = lx;
        while i < n4 {
            let v: Vec4 = S[s4 + i];
            let i2: u32 = i + 256;
            let has2: bool = i2 < n4;
            let v2: Vec4 = S[s4 + (if has2 { i2 } else { i })];
            for c in 0..8 {
                let cu: u32 = (c as u32) & 3;
                let hi: bool = c >= 4;
                let xf: f32 = if hi {
                    (if cu == 0 { v2.x } else if cu == 1 { v2.y } else if cu == 2 { v2.z } else { v2.w })
                } else {
                    (if cu == 0 { v.x } else if cu == 1 { v.y } else if cu == 2 { v.z } else { v.w })
                };
                let id: u32 = (if hi { i2 } else { i }) * 4 + cu;
                let x: u32 = gpu_f32_to_u32(xf);
                if id < nb && (x >> up) == pre {
                    let bin: u32 = if ps == 3 { id >> 4 } else { 2047 - ((x >> sh) & msk) };
                    let _ = gpu_atomic_add_u32(sH, bin, 1);
                }
            }
            i = i + 512;
        }
        gpu_barrier();

        // Find the bin where the running count reaches `need`
        var g: u32 = 0;
        for j in 0..8 { g = g + sH[lx * 8 + (j as u32)]; }
        let inc: u32 = ix_scan32(g, lane);
        if lane == 31 { sW[wy] = inc; }
        gpu_barrier();
        var c0: u32 = inc - g;
        for w in 0..8 { if (w as u32) < wy { c0 = c0 + sW[w]; } }
        if c0 < need && need <= c0 + g {
            for j in 0..8 {
                let h: u32 = sH[lx * 8 + (j as u32)];
                if c0 < need && need <= c0 + h { sR[0] = lx * 8 + (j as u32); sR[1] = c0; sR[2] = h; }
                c0 = c0 + h;
            }
        }
        gpu_barrier();
        need = need - sR[1];
        if ps < 2 { pre = (pre << 11) | (2047 - sR[0]); }
        if ps == 2 { pre = (pre << 9) | (2047 - sR[0]); }
        if ps == 3 {
            let id0: u32 = sR[0] * 16;
            gpu_barrier();
            if lx == 0 {
                var left: u32 = need;
                for q in 0..16 {
                    let id: u32 = id0 + (q as u32);
                    if id < nb && left > 0 {
                        let v: Vec4 = S[s4 + (id >> 2)];
                        let cu: u32 = id & 3;
                        let xf: f32 = if cu == 0 { v.x } else if cu == 1 { v.y } else if cu == 2 { v.z } else { v.w };
                        if gpu_f32_to_u32(xf) == pre { left = left - 1; if left == 0 { sR[3] = id; } }
                    }
                }
            }
            gpu_barrier();
            cut = sR[3];
        }
        gpu_barrier();
    }

    var w: u32 = wy;
    while w < nw {
        let id: u32 = w * 32 + lane;
        var bit: u32 = 0;
        if id < nb {
            let v: Vec4 = S[s4 + (id >> 2)];
            let cu: u32 = id & 3;
            let xf: f32 = if cu == 0 { v.x } else if cu == 1 { v.y } else if cu == 2 { v.z } else { v.w };
            let x: u32 = gpu_f32_to_u32(xf);
            if x > pre || (x == pre && id <= cut) { bit = 1 << lane; }
        }
        let m: u32 = ix_or32(bit);
        if lane == 0 { Bits[bb + w] = m; }
        w = w + 8;
    }
    gpu_pdl_trigger();
}

// =========================================================================
// 6. Union of the selections of G adjacent queries (G = 1 or 16), each with its unfinished block added.
//    Entry = block | (query mask << 16), ascending, padded with empty entries to a multiple of 16.
//    Dispatch: (1, ceil(B / G), 1), wg=(256, 1, 1)
// =========================================================================
fn basalt_cu_ix_union(
    Bits: const u32[:],        // [B * words]
    PosBuf: const u32[:],      // [pos0, pos0 + n_valid]
    cfg: const u32[:],         // [G, words per row, entries per group]
    Ent: distinct u32[:],      // [groups * entries]
    Cnt: distinct u32[:]       // [groups]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let lane: u32 = lx & 31;
    let wy: u32 = lx >> 5;
    let grp: u32 = gpu_wg_y();
    gpu_pdl_wait();
    let pos0: u32 = PosBuf[0];
    let n_valid: u32 = PosBuf[1] - pos0;
    let gsz: u32 = cfg[0];
    let b0: u32 = grp * gsz;
    if b0 >= n_valid { return; }
    let nr: u32 = if n_valid - b0 < gsz { n_valid - b0 } else { gsz };
    let nw: u32 = (((pos0 + b0 + nr + 3) >> 2) + 31) >> 5;
    let eb: u32 = grp * cfg[2];
    var sW: u32[8] = [0; 8];
    var base: u32 = 0;
    var w0: u32 = 0;
    while w0 < nw {
        let w: u32 = w0 + lx;
        var rw: u32[16] = [0; 16];
        var u: u32 = 0;
        if w < nw {
            for q in 0..16 {
                let qu: u32 = q as u32;
                if qu < nr {
                    let n_kv: u32 = pos0 + b0 + qu + 1;
                    let nb: u32 = n_kv >> 2;
                    var m: u32 = 0;
                    if w < ((nb + 31) >> 5) { m = Bits[(b0 + qu) * cfg[1] + w]; }
                    if (n_kv & 3) != 0 && (nb >> 5) == w { m = m | (1 << (nb & 31)); }
                    rw[q] = m;
                    u = u | m;
                }
            }
        }
        let g: u32 = ix_popc(u);
        let inc: u32 = ix_scan32(g, lane);
        if lane == 31 { sW[wy] = inc; }
        gpu_barrier();
        var o: u32 = base + inc - g;
        for k in 0..8 {
            if (k as u32) < wy { o = o + sW[k]; }
            base = base + sW[k];
        }
        while u != 0 {
            let low: u32 = u & (0 - u);
            let bit: u32 = ix_popc(low - 1);
            var mask: u32 = 0;
            for q in 0..16 { mask = mask | (((rw[q] >> bit) & 1) << (q as u32)); }
            Ent[eb + o] = (w * 32 + bit) | (mask << 16);
            o = o + 1;
            u = u ^ low;
        }
        gpu_barrier();
        w0 = w0 + 256;
    }
    if lx < 16 && base + lx < ((base + 15) >> 4) * 16 { Ent[eb + base + lx] = 0; }
    if lx == 0 { Cnt[grp] = base; }
    gpu_pdl_trigger();
}

// =========================================================================
// 7. Attention over one query's block list on the Q8_0 cache. One warp per head, 8 heads share a KV read.
//    splits = 1:  Out_f = normalized, gated f32 [B * 4096]
//    splits = 16: partial sums for basalt_cu_qsa_reduce_q32_b8 or basalt_cu_ix_reduce_b1,
//                 Out_f = [B * 16 * 16 * 256], Out_s = max and sum [B * 16 * 16 * 2]
//    Dispatch: (2, B, splits), wg=(256, 1, 1)
// =========================================================================
fn basalt_cu_ix_attn_list(
    Q_full: const f32[:],      // [B * 8192]
    QK_norm: const f32[:],     // [10 * 512]
    CosSin: const f32[:],      // [max_seq * 64]
    K_cache: const u32[:],     // [10 * max_seq * 136] (Q8_0)
    V_cache: const u32[:],     // [10 * max_seq * 136] (Q8_0)
    Ent: const u32[:],         // [B * entries]
    Cnt: const u32[:],         // [B]
    PosBuf: const u32[:],      // [pos0, pos0 + n_valid]
    cfg: const u32[:],         // [al, max_seq, entries, splits]
    Out_f: distinct f32[:],
    Out_s: distinct f32[:]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let kvh: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let h: u32 = kvh * 8 + wy;
    let al: u32 = cfg[0];
    gpu_pdl_wait();
    let pos0: u32 = PosBuf[0];
    if b >= PosBuf[1] - pos0 { return; }
    let pos: u32 = pos0 + b;
    let nsp: u32 = cfg[3];
    let sp: u32 = gpu_wg_z();
    let n_ent: u32 = Cnt[b];
    let per: u32 = (n_ent + nsp - 1) / nsp;
    let e0: u32 = sp * per;
    let e1: u32 = if e0 + per < n_ent { e0 + per } else { n_ent };

    let qb: u32 = b * 8192 + h * 512 + lane * 8;
    var rq: f32[8] = [0.0; 8];
    var sq: f32 = 0.0;
    for i in 0..8 { let v: f32 = Q_full[qb + (i as u32)]; rq[i] = v; sq = sq + v * v; }
    let qinv: f32 = gpu_rsqrt(gpu_subgroup_add(sq) * 0.00390625 + 0.000001);
    for i in 0..8 {
        let v: f32 = rq[i] * qinv * QK_norm[al * 512 + lane * 8 + (i as u32)];
        let p: f32 = gpu_shfl_xor(v, 4);
        var y: f32 = v;
        if lane < 8 {
            let cb: u32 = pos * 64 + (lane & 3) * 16 + (i as u32) * 2;
            y = v * CosSin[cb] + (if lane < 4 { -p } else { p }) * CosSin[cb + 1];
        }
        rq[i] = y * 0.0625;
    }

    var sK: u32[272] = [0; 272];
    var sV: u32[272] = [0; 272];
    let kv_base: u32 = al * cfg[1] * 136 + kvh * 68;
    let sc_u: u32 = 64 + (lane >> 3);
    let sc_hi: bool = ((lane >> 2) & 1) != 0;
    var run_m: f32 = -1.0e30;
    var run_l: f32 = 0.0;
    var ro: f32[8] = [0.0; 8];
    let eb: u32 = b * cfg[2];
    var e: u32 = e0;
    var cur: u32 = if e0 < e1 { Ent[eb + e0] } else { 0 };
    while e < e1 {
        let nxt: u32 = Ent[eb + (if e + 1 < e1 { e + 1 } else { e })];
        let t: u32 = (cur & 0xFFFF) * 4;
        let nt: u32 = if t + 4 <= pos + 1 { 4 } else { pos + 1 - t };
        let ti0: u32 = lx / 68;
        if ti0 < nt {
            let gi: u32 = kv_base + (t + ti0) * 136 + (lx - ti0 * 68);
            sK[lx] = K_cache[gi];
            sV[lx] = V_cache[gi];
        }
        if lx < 16 && nt == 4 {
            let gi: u32 = kv_base + (t + 3) * 136 + 52 + lx;
            sK[256 + lx] = K_cache[gi];
            sV[256 + lx] = V_cache[gi];
        }
        gpu_barrier();
        var j: u32 = 0;
        while j < nt {
            let jb: u32 = j * 68;
            let kw0: u32 = sK[jb + lane * 2];
            let kw1: u32 = sK[jb + lane * 2 + 1];
            let ksw: u32 = sK[jb + sc_u];
            let ks: f32 = if sc_hi { gpu_unpack_f16_hi(ksw) } else { gpu_unpack_f16_lo(ksw) };
            let dot: f32 = (rq[0] * ix_s8(kw0, 0) + rq[1] * ix_s8(kw0, 8) + rq[2] * ix_s8(kw0, 16) + rq[3] * ix_s8(kw0, 24)
                          + rq[4] * ix_s8(kw1, 0) + rq[5] * ix_s8(kw1, 8) + rq[6] * ix_s8(kw1, 16) + rq[7] * ix_s8(kw1, 24)) * ks;
            let sc: f32 = gpu_subgroup_add(dot);
            let tm: f32 = if sc > run_m { sc } else { run_m };
            let alpha: f32 = exp(run_m - tm);
            let p: f32 = exp(sc - tm);
            let vw0: u32 = sV[jb + lane * 2];
            let vw1: u32 = sV[jb + lane * 2 + 1];
            let vsw: u32 = sV[jb + sc_u];
            let ps: f32 = p * (if sc_hi { gpu_unpack_f16_hi(vsw) } else { gpu_unpack_f16_lo(vsw) });
            for i in 0..4 {
                ro[i]     = ro[i] * alpha + ps * ix_s8(vw0, (i as u32) * 8);
                ro[i + 4] = ro[i + 4] * alpha + ps * ix_s8(vw1, (i as u32) * 8);
            }
            run_l = run_l * alpha + p;
            run_m = tm;
            j = j + 1;
        }
        gpu_barrier();
        cur = nxt;
        e = e + 1;
    }
    if nsp > 1 {
        let ob: u32 = (b * 16 + h) * nsp + sp;
        for i in 0..8 { Out_f[ob * 256 + lane * 8 + (i as u32)] = ro[i]; }
        if lane == 0 { Out_s[ob * 2] = run_m; Out_s[ob * 2 + 1] = run_l; }
    } else {
        let il: f32 = 1.0 / run_l;
        for i in 0..8 {
            Out_f[(b * 16 + h) * 256 + lane * 8 + (i as u32)] = ro[i] * il / (1.0 + exp(0.0 - Q_full[qb + 256 + (i as u32)]));
        }
    }
    gpu_pdl_trigger();
}

// =========================================================================
// 8. Sum the 16 partial results of one query, apply the sigmoid gate, quantize to Q8_1 blocks of 16
//    Dispatch: (16, 1, 1), wg=(256, 1, 1)
// =========================================================================
fn basalt_cu_ix_reduce_b1(
    Part_o: const f32[:],      // [16 * 16 * 256]
    Part_ml: const f32[:],     // [16 * 16 * 2]
    Q_full: const f32[:],      // [8192]
    Out_u: distinct u32[:],    // [1024]
    Out_s: distinct f32[:]     // [512]
) {
    gpu_workgroup(256, 1, 1);
    let d: u32 = gpu_lx();
    let h: u32 = gpu_wg_x();
    gpu_pdl_wait();
    var g_m: f32 = -1.0e30;
    for sp in 0..16 {
        let m: f32 = Part_ml[h * 32 + (sp as u32) * 2];
        if m > g_m { g_m = m; }
    }
    var g_l: f32 = 0.0;
    var acc: f32 = 0.0;
    for sp in 0..16 {
        let si: u32 = h * 16 + (sp as u32);
        let l: f32 = Part_ml[si * 2 + 1];
        if l > 0.0 {
            let w: f32 = exp(Part_ml[si * 2] - g_m);
            g_l = g_l + l * w;
            acc = acc + Part_o[si * 256 + d] * w;
        }
    }
    let y: f32 = acc / g_l / (1.0 + exp(0.0 - Q_full[h * 512 + 256 + d]));
    var am: f32 = abs(y);
    let a1: f32 = gpu_shfl_xor(am, 1); if a1 > am { am = a1; }
    let a2: f32 = gpu_shfl_xor(am, 2); if a2 > am { am = a2; }
    let a4: f32 = gpu_shfl_xor(am, 4); if a4 > am { am = a4; }
    let a8: f32 = gpu_shfl_xor(am, 8); if a8 > am { am = a8; }
    let inv: f32 = if am > 1.0e-12 { 127.0 / am } else { 0.0 };
    var q: i32 = floor(y * inv + 0.5) as i32; if q > 127 { q = 127; } if q < -127 { q = -127; }
    let q0: u32 = (q & 255) as u32;
    let q01: u32 = q0 | (gpu_shfl_xor(q0, 1) << 8);
    let qw: u32 = q01 | (gpu_shfl_xor(q01, 2) << 16);
    if (d & 3) == 0 { Out_u[h * 64 + (d >> 2)] = qw; }
    if (d & 15) == 0 {
        let g: u32 = h * 16 + (d >> 4);
        Out_s[g * 2] = am * 0.00787401575; Out_s[g * 2 + 1] = 0.0;
    }
    gpu_pdl_trigger();
}

// =========================================================================
// 9. Prompt attention: 16 adjacent queries x 8 heads over the union of their selected blocks.
//    INT8 tensor cores as in basalt_cu_pf_qsa_flash, but each 64-cell tile is gathered from 16 listed
//    blocks, and every query masks the blocks it did not select. Needs the block-major V layout
//    (cfg[4] = 1 in basalt_cu_pf_kvw / basalt_cu_pf_q8_to_kvi8): word [half][block][dim] = 4 cells.
//    Tile slot order: block w = 4g + i sits at slots 16g + {2i, 2i + 1, 2i + 8, 2i + 9}.
//    Dispatch: (2, ceil(B / 16), 1), wg=(256, 1, 1)
// =========================================================================
fn basalt_cu_ix_flash(
    Q_full: const u32[:],      // [B * 4096] bf16x2
    Q_norm: const f32[:],      // [10 * 512]
    CosSin: const f32[:],      // [max_seq * 64]
    K_i8: const UVec4[:],      // [2 * n_blk64 * 1040]
    V_i8: const UVec4[:],      // [2 * n_blk64 * 1040]
    Ent: const u32[:],         // [groups * entries]
    Cnt: const u32[:],         // [groups]
    PosBuf: const u32[:],      // [pos0, pos0 + n_valid]
    cfg: const u32[:],         // [al, n_blk64, entries per group]
    Out_f32: distinct f32[:]   // [B * 4096]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let kvh: u32 = gpu_wg_x();
    let n_valid: u32 = PosBuf[1] - PosBuf[0];
    let n_qb: u32 = (n_valid + 15) >> 4;
    if gpu_wg_y() >= n_qb { return; }
    let qb: u32 = n_qb - 1 - gpu_wg_y(); // latest queries first: they have the longest lists
    let b0: u32 = qb * 16;
    let n_tok: u32 = if n_valid - b0 > 16 { 16 } else { n_valid - b0 };
    let pos0: u32 = PosBuf[0] + b0;
    let al: u32 = cfg[0];
    let n_kb: u32 = (Cnt[qb] + 15) >> 4;
    let eb: u32 = qb * cfg[2];

    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let gid: u32 = lane >> 2;
    let tid: u32 = lane & 3;

    var sQ: u32[8192] = [0; 8192];  // 128 query rows x 64 words
    var sKV: u32[4096] = [0; 4096]; // 2 x 8 KB tiles

    // 1. Queries: RMSNorm, gamma, RoPE, one INT8 scale per row
    let is_lo16: bool = lane < 16;
    let is_ev: bool = (lane & 1) == 0;
    var qsr0: f32 = 0.0;
    var qsr1: f32 = 0.0;
    for ri in 0..16 {
        let riu: u32 = ri as u32;
        let ru: u32 = wy * 16 + riu;
        let tb: u32 = ru >> 3;
        let r7: u32 = ru & 7;
        if tb < n_tok {
            let qbo: u32 = ((b0 + tb) * 16 + kvh * 8 + r7) * 256 + lane;
            var x: f32[8] = [0.0; 8];
            var sq: f32 = 0.0;
            for j in 0..4 {
                let u: u32 = Q_full[qbo + (j as u32) * 32];
                let xl: f32 = gpu_unpack_bf16_lo(u); let xh: f32 = gpu_unpack_bf16_hi(u);
                x[j * 2] = xl; x[j * 2 + 1] = xh;
                sq = sq + xl * xl + xh * xh;
            }
            let inv: f32 = gpu_rsqrt(gpu_subgroup_add(sq) * 0.00390625 + 0.000001);
            for j in 0..4 {
                let nb: u32 = al * 512 + (j as u32) * 64 + lane * 2;
                x[j * 2] = x[j * 2] * inv * Q_norm[nb];
                x[j * 2 + 1] = x[j * 2 + 1] * inv * Q_norm[nb + 1];
            }
            let rp0: f32 = gpu_shfl_xor(x[0], 16);
            let rp1: f32 = gpu_shfl_xor(x[1], 16);
            let cb: u32 = (pos0 + tb) * 64 + (lane & 15) * 4;
            let sg: f32 = if is_lo16 { -1.0 } else { 1.0 };
            x[0] = x[0] * CosSin[cb]     + sg * rp0 * CosSin[cb + 1];
            x[1] = x[1] * CosSin[cb + 2] + sg * rp1 * CosSin[cb + 3];
            var am: f32 = 0.0;
            for j in 0..8 { let a: f32 = abs(x[j]); if a > am { am = a; } }
            am = gpu_subgroup_max(am);
            let qi: f32 = if am > 1.0e-12 { 127.0 / am } else { 0.0 };
            for j in 0..4 {
                var q0: i32 = floor(x[j * 2] * qi + 0.5) as i32; if q0 > 127 { q0 = 127; } if q0 < -127 { q0 = -127; }
                var q1: i32 = floor(x[j * 2 + 1] * qi + 0.5) as i32; if q1 > 127 { q1 = 127; } if q1 < -127 { q1 = -127; }
                let lo: u32 = ((q0 & 255) as u32) | (((q1 & 255) as u32) << 8);
                let hi: u32 = gpu_shfl_xor(lo, 1);
                if is_ev { sQ[ru * 64 + ((((j as u32) * 4 + (lane >> 3)) ^ r7) << 2) + ((lane >> 1) & 3)] = lo | (hi << 16); }
            }
            let sc: f32 = am * 0.000709987717; // log2(e) / (16 * 127)
            if riu == gid { qsr0 = sc; }
            if riu == gid + 8 { qsr1 = sc; }
        } else {
            sQ[ru * 64 + lane] = 0; sQ[ru * 64 + 32 + lane] = 0;
        }
    }

    var o: f32[128] = [0.0; 128];   // 32 tiles of 8 dims x 4
    var m0: f32 = -1.0e30; var l0: f32 = 0.0;
    var m1: f32 = -1.0e30; var l1: f32 = 0.0;
    let r0: u32 = wy * 16 + gid;
    let t0: u32 = wy * 2;           // this lane's two queries within the group
    let t1: u32 = t0 + 1;
    let pr0: u32 = pos0 + t0;
    let pr1: u32 = pos0 + t1;
    let kv_b: u32 = kvh * cfg[1] * 1040;

    // Tile loads: 2 of the 64 K rows (8 vectors each) and 2 of the 16 V blocks (32 vectors each) per thread
    let kr: u32 = lx >> 3; let kc: u32 = lx & 7;
    let ks16: u32 = kr & 15;
    let kw: u32 = (kr >> 4) * 4 + ((ks16 & 7) >> 1);
    let kv: u32 = ((ks16 & 1) + (ks16 >> 3) * 2) * 8 + kc;
    let kd: u32 = kr * 32 + ((kc ^ (kr & 7)) << 2);
    let vw: u32 = lx >> 5; let vc: u32 = lx & 31;
    let vd: u32 = vw * 128 + ((vc ^ ((vw & 3) << 1)) << 2);

    let qa_row: u32 = wy * 16 + (lane & 15);
    let qa_r7: u32 = qa_row & 7;
    let qa_ch: u32 = (lane >> 4) & 1;
    let kb_row: u32 = (lane & 7) + (((lane >> 4) & 1) << 3);
    let kb_r7: u32 = kb_row & 7;
    let kb_ch: u32 = (lane >> 3) & 1;
    let vsw: u32 = tid << 3;

    // Entries of the current and next tile that this thread needs (loads and masks)
    var ck0: u32 = Ent[eb + kw] & 0xFFFF; var ck1: u32 = Ent[eb + kw + 8] & 0xFFFF;
    var cv0: u32 = Ent[eb + vw] & 0xFFFF; var cv1: u32 = Ent[eb + vw + 8] & 0xFFFF;
    var cm: u32[4] = [0; 4];
    var nm: u32[4] = [0; 4];
    for g in 0..4 { cm[g] = Ent[eb + (g as u32) * 4 + tid]; }

    gpu_cp_async16(sKV, kd, K_i8, kv_b + (ck0 >> 4) * 1040 + (ck0 & 15) * 32 + kv);
    gpu_cp_async16(sKV, 1024 + kd, K_i8, kv_b + (ck1 >> 4) * 1040 + (ck1 & 15) * 32 + kv);
    gpu_cp_async_commit();

    var kb: u32 = 0;
    while kb < n_kb {
        let nb: u32 = if kb + 1 < n_kb { eb + kb * 16 + 16 } else { eb + kb * 16 };
        let nk0: u32 = Ent[nb + kw] & 0xFFFF; let nk1: u32 = Ent[nb + kw + 8] & 0xFFFF;
        let nv0: u32 = Ent[nb + vw] & 0xFFFF; let nv1: u32 = Ent[nb + vw + 8] & 0xFFFF;
        for g in 0..4 { nm[g] = Ent[nb + (g as u32) * 4 + tid]; }
        var am: u32 = cm[0] | cm[1] | cm[2] | cm[3];
        am = am | gpu_shfl_xor(am, 1);
        am = am | gpu_shfl_xor(am, 2);
        let act: bool = ((am >> (16 + t0)) & 3) != 0;

        // 0x4B400000 is 12582912.0 as an integer, so an accumulated s32 reads back as a biased f32
        var s: i32[32] = [1262485504; 32];
        for hf in 0..2 {
            gpu_cp_async_wait0();
            gpu_barrier();
            if hf == 0 {
                gpu_cp_async16(sKV, 2048 + kd, K_i8, kv_b + (ck0 >> 4) * 1040 + 512 + (ck0 & 15) * 32 + kv);
                gpu_cp_async16(sKV, 3072 + kd, K_i8, kv_b + (ck1 >> 4) * 1040 + 512 + (ck1 & 15) * 32 + kv);
            } else {
                gpu_cp_async16(sKV, vd, V_i8, kv_b + (cv0 >> 4) * 1040 + (cv0 & 15) * 32 + vc);
                gpu_cp_async16(sKV, 1024 + vd, V_i8, kv_b + (cv1 >> 4) * 1040 + (cv1 & 15) * 32 + vc);
            }
            gpu_cp_async_commit();
            if act {
                let st: u32 = (hf as u32) * 2048;
                for k in 0..4 {
                    let k2: u32 = (k as u32) * 2;
                    var a0: u32 = 0; var a1: u32 = 0; var a2: u32 = 0; var a3: u32 = 0;
                    gpu_ldmatrix_x4(a0, a1, a2, a3, sQ, qa_row * 64 + ((((hf as u32) * 8 + k2 + qa_ch) ^ qa_r7) << 2));
                    for g in 0..4 {
                        var b0_: u32 = 0; var b1_: u32 = 0; var b2_: u32 = 0; var b3_: u32 = 0;
                        gpu_ldmatrix_x4(b0_, b1_, b2_, b3_, sKV, st + ((g as u32) * 16 + kb_row) * 32 + (((k2 + kb_ch) ^ kb_r7) << 2));
                        gpu_mma_i8_16x8x32(s[g * 8], s[g * 8 + 1], s[g * 8 + 2], s[g * 8 + 3], a0, a1, a2, a3, b0_, b1_);
                        gpu_mma_i8_16x8x32(s[g * 8 + 4], s[g * 8 + 5], s[g * 8 + 6], s[g * 8 + 7], a0, a1, a2, a3, b2_, b3_);
                    }
                }
            }
        }

        var al0: f32 = 1.0; var al1: f32 = 1.0;
        var st0: f32 = 0.0; var st1: f32 = 0.0;
        var pa: u32[8] = [0; 8];
        if act {
            // f[g * 8 + {0..3}] = query 0 cells 0..3 of block g, {4..7} = query 1
            var f: f32[32] = [0.0; 32];
            var bm0: f32 = -1.0e30; var bm1: f32 = -1.0e30;
            for g in 0..4 {
                let bk: u32 = cm[g] & 0xFFFF;
                let on0: bool = ((cm[g] >> (16 + t0)) & 1) != 0;
                let on1: bool = ((cm[g] >> (16 + t1)) & 1) != 0;
                let ks: UVec4 = K_i8[kv_b + (bk >> 4) * 1040 + 1024 + (bk & 15)];
                for c in 0..4 {
                    let cu: u32 = c as u32;
                    let cell: u32 = bk * 4 + cu;
                    let si: u32 = (g as u32) * 8 + (cu >> 1) * 4 + (cu & 1);
                    let sc: f32 = gpu_u32_to_f32(if cu == 0 { ks.x } else if cu == 1 { ks.y } else if cu == 2 { ks.z } else { ks.w });
                    let v0: f32 = if on0 && cell <= pr0 { (gpu_u32_to_f32(s[si] as u32) - 12582912.0) * (qsr0 * sc) } else { -1.0e30 };
                    let v1: f32 = if on1 && cell <= pr1 { (gpu_u32_to_f32(s[si + 2] as u32) - 12582912.0) * (qsr1 * sc) } else { -1.0e30 };
                    f[g * 8 + c] = v0; f[g * 8 + 4 + c] = v1;
                    if v0 > bm0 { bm0 = v0; }
                    if v1 > bm1 { bm1 = v1; }
                }
            }
            let x1: f32 = gpu_shfl_xor(bm0, 1); if x1 > bm0 { bm0 = x1; }
            let x2: f32 = gpu_shfl_xor(bm0, 2); if x2 > bm0 { bm0 = x2; }
            let y1: f32 = gpu_shfl_xor(bm1, 1); if y1 > bm1 { bm1 = y1; }
            let y2: f32 = gpu_shfl_xor(bm1, 2); if y2 > bm1 { bm1 = y2; }
            let mn0: f32 = if bm0 > m0 { bm0 } else { m0 };
            let mn1: f32 = if bm1 > m1 { bm1 } else { m1 };
            al0 = if m0 > -1.0e20 { gpu_exp2(m0 - mn0) } else { 0.0 };
            al1 = if m1 > -1.0e20 { gpu_exp2(m1 - mn1) } else { 0.0 };
            m0 = mn0; m1 = mn1;
            var ls0: f32 = 0.0; var ls1: f32 = 0.0;
            var rm0: f32 = 0.0; var rm1: f32 = 0.0;
            for g in 0..4 {
                let bk: u32 = cm[g] & 0xFFFF;
                let vs: UVec4 = V_i8[kv_b + (bk >> 4) * 1040 + 1024 + (bk & 15)];
                for c in 0..4 {
                    let cu: u32 = c as u32;
                    let sc: f32 = gpu_u32_to_f32(if cu == 0 { vs.x } else if cu == 1 { vs.y } else if cu == 2 { vs.z } else { vs.w });
                    let w0: f32 = f[g * 8 + c]; let w1: f32 = f[g * 8 + 4 + c];
                    let p0: f32 = if w0 > -1.0e20 { gpu_exp2(w0 - mn0) } else { 0.0 };
                    let p1: f32 = if w1 > -1.0e20 { gpu_exp2(w1 - mn1) } else { 0.0 };
                    ls0 = ls0 + p0; ls1 = ls1 + p1;
                    f[g * 8 + c] = p0 * sc; f[g * 8 + 4 + c] = p1 * sc;
                    if p0 * sc > rm0 { rm0 = p0 * sc; }
                    if p1 * sc > rm1 { rm1 = p1 * sc; }
                }
            }
            l0 = l0 * al0 + ls0;
            l1 = l1 * al1 + ls1;
            let z1: f32 = gpu_shfl_xor(rm0, 1); if z1 > rm0 { rm0 = z1; }
            let z2: f32 = gpu_shfl_xor(rm0, 2); if z2 > rm0 { rm0 = z2; }
            let u1: f32 = gpu_shfl_xor(rm1, 1); if u1 > rm1 { rm1 = u1; }
            let u2: f32 = gpu_shfl_xor(rm1, 2); if u2 > rm1 { rm1 = u2; }
            let iv0: f32 = if rm0 > 1.0e-30 { 254.95 / rm0 } else { 0.0 };
            let iv1: f32 = if rm1 > 1.0e-30 { 254.95 / rm1 } else { 0.0 };
            st0 = rm0 * 0.003922337713; // 1 / 254.95
            st1 = rm1 * 0.003922337713;
            for g in 0..4 {
                pa[g * 2]     = gpu_pack_u8x4_f32(f[g * 8], f[g * 8 + 1], f[g * 8 + 2], f[g * 8 + 3], iv0);
                pa[g * 2 + 1] = gpu_pack_u8x4_f32(f[g * 8 + 4], f[g * 8 + 5], f[g * 8 + 6], f[g * 8 + 7], iv1);
            }
            if al0 < 0.9999 { for i in 0..32 { o[i * 4] = o[i * 4] * al0; o[i * 4 + 1] = o[i * 4 + 1] * al0; } }
            if al1 < 0.9999 { for i in 0..32 { o[i * 4 + 2] = o[i * 4 + 2] * al1; o[i * 4 + 3] = o[i * 4 + 3] * al1; } }
        }

        for hf in 0..2 {
            gpu_cp_async_wait0();
            gpu_barrier();
            if hf == 0 {
                gpu_cp_async16(sKV, 2048 + vd, V_i8, kv_b + (cv0 >> 4) * 1040 + 512 + (cv0 & 15) * 32 + vc);
                gpu_cp_async16(sKV, 3072 + vd, V_i8, kv_b + (cv1 >> 4) * 1040 + 512 + (cv1 & 15) * 32 + vc);
            } else if kb + 1 < n_kb {
                gpu_cp_async16(sKV, kd, K_i8, kv_b + (nk0 >> 4) * 1040 + (nk0 & 15) * 32 + kv);
                gpu_cp_async16(sKV, 1024 + kd, K_i8, kv_b + (nk1 >> 4) * 1040 + (nk1 & 15) * 32 + kv);
            }
            gpu_cp_async_commit();
            if act {
                for d8 in 0..16 {
                    let vr: u32 = (hf as u32) * 2048 + tid * 128 + (((d8 as u32) * 8 + gid) ^ vsw);
                    let oi: u32 = ((hf as u32) * 16 + (d8 as u32)) * 4;
                    var c0: i32 = 1262485504; var c1: i32 = 1262485504; var c2: i32 = 1262485504; var c3: i32 = 1262485504;
                    gpu_mma_u8s8_16x8x32(c0, c1, c2, c3, pa[0], pa[1], pa[2], pa[3], sKV[vr], sKV[vr + 512]);
                    gpu_mma_u8s8_16x8x32(c0, c1, c2, c3, pa[4], pa[5], pa[6], pa[7], sKV[vr + 1024], sKV[vr + 1536]);
                    o[oi]     = o[oi]     + (gpu_u32_to_f32(c0 as u32) - 12582912.0) * st0;
                    o[oi + 1] = o[oi + 1] + (gpu_u32_to_f32(c1 as u32) - 12582912.0) * st0;
                    o[oi + 2] = o[oi + 2] + (gpu_u32_to_f32(c2 as u32) - 12582912.0) * st1;
                    o[oi + 3] = o[oi + 3] + (gpu_u32_to_f32(c3 as u32) - 12582912.0) * st1;
                }
            }
        }
        ck0 = nk0; ck1 = nk1; cv0 = nv0; cv1 = nv1;
        for g in 0..4 { cm[g] = nm[g]; }
        kb = kb + 1;
    }

    // 4. Normalize, apply the sigmoid gate, write
    l0 = l0 + gpu_shfl_xor(l0, 1); l0 = l0 + gpu_shfl_xor(l0, 2);
    l1 = l1 + gpu_shfl_xor(l1, 1); l1 = l1 + gpu_shfl_xor(l1, 2);
    let il0: f32 = if l0 > 0.0 { 1.0 / l0 } else { 0.0 };
    let il1: f32 = if l1 > 0.0 { 1.0 / l1 } else { 0.0 };
    for i in 0..32 {
        let iu: u32 = i as u32;
        if t0 < n_tok {
            let ob: u32 = ((b0 + t0) * 16 + kvh * 8 + (r0 & 7)) * 256;
            let gt: u32 = Q_full[ob + 128 + iu * 4 + tid];
            Out_f32[ob + iu * 8 + tid * 2]     = (o[i * 4] * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(gt)));
            Out_f32[ob + iu * 8 + tid * 2 + 1] = (o[i * 4 + 1] * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(gt)));
        }
        if t1 < n_tok {
            let ob: u32 = ((b0 + t1) * 16 + kvh * 8 + (r0 & 7)) * 256;
            let gt: u32 = Q_full[ob + 128 + iu * 4 + tid];
            Out_f32[ob + iu * 8 + tid * 2]     = (o[i * 4 + 2] * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(gt)));
            Out_f32[ob + iu * 8 + tid * 2 + 1] = (o[i * 4 + 3] * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(gt)));
        }
    }
}
