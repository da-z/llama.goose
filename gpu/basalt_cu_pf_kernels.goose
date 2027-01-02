// llama.goose: Native Blackwell sm_120a Tensor Core Prefill Engine for Qwen4 35B-A3B!
// Pure Goose -> CUDA PTX:
//   - Universal INT8 Tensor Core GEMM (mma.sync.m16n8k32.s8, BM=64, BN=64, BK=64, ~280 TOP/s)
//   - Universal FP16 Tensor Core GEMM (mma.sync.m16n8k16.f16, BM=64, BN=64, BK=32)
//   - 1-Pass Full-Batch B_big (<= 16,896 tok) MoE Planner (count + prefix/tile-build + scatter)
//   - Native Blackwell OMMA.SF.16864 Grouped FP4 Prefill MoE (BM=64, BN=32, fused SiLU->NVFP4 + atomicAdd Down!)

// =========================================================================
// 1. Vec4 Warp-Shuffle FP32 -> Q8_32 Quantizer (0 barriers!)
//    Dispatch: ((K32 + 31) / 32, n_tok, 1), wg=(256, 1, 1)
// =========================================================================
fn basalt_cu_pf_quant_q32(
    X: const Vec4[:],         // [n_tok * (K/4)]
    cfg: const u32[:],        // [n_tok, K32]
    X_q32: distinct u32[:],   // [n_tok * (K/4)]
    X_sc32: distinct f32[:]   // [n_tok * K32]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let b: u32 = gpu_wg_y();
    let n_tok: u32 = cfg[0];
    if b >= n_tok { return; }
    let K32: u32 = cfg[1];
    let k32: u32 = gpu_wg_x() * 32 + (lx >> 3);
    if k32 >= K32 { return; }
    let c4: u32 = gpu_wg_x() * 256 + lx;
    let kv4: u32 = K32 << 3;
    let xv: Vec4 = X[b * kv4 + c4];

    var am: f32 = abs(xv.x);
    let ay: f32 = abs(xv.y); if ay > am { am = ay; }
    let az: f32 = abs(xv.z); if az > am { am = az; }
    let aw: f32 = abs(xv.w); if aw > am { am = aw; }
    let a4: f32 = gpu_shfl_xor(am, 4); if a4 > am { am = a4; }
    let a2: f32 = gpu_shfl_xor(am, 2); if a2 > am { am = a2; }
    let a1: f32 = gpu_shfl_xor(am, 1); if a1 > am { am = a1; }

    let inv_d: f32 = if am > 1.0e-12 { 127.0 / am } else { 0.0 };
    var qx: i32 = floor(xv.x * inv_d + 0.5) as i32; if qx > 127 { qx = 127; } if qx < -127 { qx = -127; }
    var qy: i32 = floor(xv.y * inv_d + 0.5) as i32; if qy > 127 { qy = 127; } if qy < -127 { qy = -127; }
    var qz: i32 = floor(xv.z * inv_d + 0.5) as i32; if qz > 127 { qz = 127; } if qz < -127 { qz = -127; }
    var qw: i32 = floor(xv.w * inv_d + 0.5) as i32; if qw > 127 { qw = 127; } if qw < -127 { qw = -127; }
    X_q32[b * kv4 + c4] = ((qx & 255) as u32) | (((qy & 255) as u32) << 8) | (((qz & 255) as u32) << 16) | (((qw & 255) as u32) << 24);
    if (lx & 7) == 0 {
        X_sc32[b * K32 + k32] = am * 0.00787401575;
    }
}

// =========================================================================
// 2. Universal Blackwell INT8 Tensor Core Prefill GEMM (mma.sync.m16n8k32.s8)
//    Tile: BM=64 rows x BN=64 tokens x BK=64 (2 K32 blocks), 4 warps (2x2), 10.5 KB SMEM!
//    flags==0: Y[tok*N + row] = val; flags==1: SiLU(val * 0.25) for hc_dn!
//    Dispatch: (N / 64, (n_tok + 63) / 64, 1), wg=(128, 1, 1)
// =========================================================================
fn basalt_cu_pf_gemm_i8_mma(
    X_q32: const UVec4[:],    // [n_tok * (K/16)]
    X_sc32: const f32[:],     // [n_tok * K32]
    W_i8: const UVec4[:],     // [total_rows * (K/16)]
    W_sc: const f32[:],       // [total_rows]
    cfg: const u32[:],        // [n_tok, N, K32, w_off_v4, s_off_f32, flags]
    Y: distinct f32[:]        // [n_tok * N]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;    // 0..3
    let wm: u32 = wy >> 1;    // 0..1 (32 rows/warp)
    let wn: u32 = wy & 1;     // 0..1 (32 tokens/warp)
    let lane: u32 = lx & 31;
    let gid: u32 = lane >> 2;
    let tid: u32 = lane & 3;

    let n_tok: u32 = cfg[0];
    let N: u32 = cfg[1];
    let K32: u32 = cfg[2];
    let w_off_v4: u32 = cfg[3];
    let s_off: u32 = cfg[4];
    let flags: u32 = cfg[5];
    let kv4: u32 = K32 << 1;

    let row0: u32 = gpu_wg_x() * 64;
    let tok0: u32 = gpu_wg_y() * 64;
    if tok0 >= n_tok { return; }

    var sW: u32[1280] = [0; 1280]; // 64 rows x 20 u32 (0-way bank conflict!)
    var sX: u32[1280] = [0; 1280]; // 64 toks x 20 u32
    var sXs: f32[128] = [0.0; 128];// 64 toks x 2 f32

    // 2x4 = 8 MMA tiles of (16x8) per warp = 32 f32 accumulators (<= 64 regs, 0 spills!)
    var c00_0: f32 = 0.0; var c00_1: f32 = 0.0; var c00_2: f32 = 0.0; var c00_3: f32 = 0.0;
    var c01_0: f32 = 0.0; var c01_1: f32 = 0.0; var c01_2: f32 = 0.0; var c01_3: f32 = 0.0;
    var c02_0: f32 = 0.0; var c02_1: f32 = 0.0; var c02_2: f32 = 0.0; var c02_3: f32 = 0.0;
    var c03_0: f32 = 0.0; var c03_1: f32 = 0.0; var c03_2: f32 = 0.0; var c03_3: f32 = 0.0;
    var c10_0: f32 = 0.0; var c10_1: f32 = 0.0; var c10_2: f32 = 0.0; var c10_3: f32 = 0.0;
    var c11_0: f32 = 0.0; var c11_1: f32 = 0.0; var c11_2: f32 = 0.0; var c11_3: f32 = 0.0;
    var c12_0: f32 = 0.0; var c12_1: f32 = 0.0; var c12_2: f32 = 0.0; var c12_3: f32 = 0.0;
    var c13_0: f32 = 0.0; var c13_1: f32 = 0.0; var c13_2: f32 = 0.0; var c13_3: f32 = 0.0;

    let lr0: u32 = lx >> 2;         // 0..31
    let lr1: u32 = lr0 + 32;        // 32..63
    let lc: u32 = lx & 3;           // 0..3 (4 UVec4 = 16 u32 = 64 bytes)
    let sw_d0: u32 = lr0 * 20 + lc * 4;
    let sw_d1: u32 = lr1 * 20 + lc * 4;
    let wb0: u32 = w_off_v4 + (row0 + lr0) * kv4 + lc;
    let wb1: u32 = w_off_v4 + (row0 + lr1) * kv4 + lc;
    let xt0_ok: bool = (tok0 + lr0) < n_tok;
    let xt1_ok: bool = (tok0 + lr1) < n_tok;
    let xb0: u32 = (tok0 + lr0) * kv4 + lc;
    let xb1: u32 = (tok0 + lr1) * kv4 + lc;

    let sr_m0a: u32 = (wm * 32 + gid) * 20;
    let sr_m0b: u32 = (wm * 32 + gid + 8) * 20;
    let sr_m1a: u32 = (wm * 32 + 16 + gid) * 20;
    let sr_m1b: u32 = (wm * 32 + 24 + gid) * 20;
    let sx_n0: u32 = (wn * 32 + gid) * 20;
    let sx_n1: u32 = (wn * 32 + 8 + gid) * 20;
    let sx_n2: u32 = (wn * 32 + 16 + gid) * 20;
    let sx_n3: u32 = (wn * 32 + 24 + gid) * 20;
    let sc_t0: u32 = wn * 32 + tid * 2;
    let sc_t1: u32 = sc_t0 + 1;
    let xst: u32 = lx >> 1;
    let xsk: u32 = lx & 1;
    let xst_ok: bool = (tok0 + xst) < n_tok;

    var k32: u32 = 0;
    while k32 < K32 {
        let k_v4: u32 = k32 * 2;
        let vw0: UVec4 = W_i8[wb0 + k_v4];
        let vw1: UVec4 = W_i8[wb1 + k_v4];
        sW[sw_d0] = vw0.x; sW[sw_d0 + 1] = vw0.y; sW[sw_d0 + 2] = vw0.z; sW[sw_d0 + 3] = vw0.w;
        sW[sw_d1] = vw1.x; sW[sw_d1 + 1] = vw1.y; sW[sw_d1 + 2] = vw1.z; sW[sw_d1 + 3] = vw1.w;

        if xt0_ok {
            let vx0: UVec4 = X_q32[xb0 + k_v4];
            sX[sw_d0] = vx0.x; sX[sw_d0 + 1] = vx0.y; sX[sw_d0 + 2] = vx0.z; sX[sw_d0 + 3] = vx0.w;
        } else {
            sX[sw_d0] = 0; sX[sw_d0 + 1] = 0; sX[sw_d0 + 2] = 0; sX[sw_d0 + 3] = 0;
        }
        if xt1_ok {
            let vx1: UVec4 = X_q32[xb1 + k_v4];
            sX[sw_d1] = vx1.x; sX[sw_d1 + 1] = vx1.y; sX[sw_d1 + 2] = vx1.z; sX[sw_d1 + 3] = vx1.w;
        } else {
            sX[sw_d1] = 0; sX[sw_d1 + 1] = 0; sX[sw_d1 + 2] = 0; sX[sw_d1 + 3] = 0;
        }
        sXs[lx] = if xst_ok { X_sc32[(tok0 + xst) * K32 + k32 + xsk] } else { 0.0 };
        gpu_barrier();

        for ks in 0..2 {
            let ksu: u32 = ks as u32;
            let so: u32 = ksu * 8;
            let a00: u32 = sW[sr_m0a + so + tid]; let a01: u32 = sW[sr_m0b + so + tid];
            let a02: u32 = sW[sr_m0a + so + 4 + tid]; let a03: u32 = sW[sr_m0b + so + 4 + tid];
            let a10: u32 = sW[sr_m1a + so + tid]; let a11: u32 = sW[sr_m1b + so + tid];
            let a12: u32 = sW[sr_m1a + so + 4 + tid]; let a13: u32 = sW[sr_m1b + so + 4 + tid];

            // N-tile 0
            let b00: u32 = sX[sx_n0 + so + tid]; let b01: u32 = sX[sx_n0 + so + 4 + tid];
            let d0a: f32 = sXs[sc_t0 * 2 + ksu]; let d0b: f32 = sXs[sc_t1 * 2 + ksu];
            var t0: i32 = 0; var t1: i32 = 0; var t2: i32 = 0; var t3: i32 = 0;
            gpu_mma_i8_16x8x32(t0, t1, t2, t3, a00, a01, a02, a03, b00, b01);
            c00_0 = c00_0 + (t0 as f32) * d0a; c00_1 = c00_1 + (t1 as f32) * d0b;
            c00_2 = c00_2 + (t2 as f32) * d0a; c00_3 = c00_3 + (t3 as f32) * d0b;
            t0 = 0; t1 = 0; t2 = 0; t3 = 0;
            gpu_mma_i8_16x8x32(t0, t1, t2, t3, a10, a11, a12, a13, b00, b01);
            c10_0 = c10_0 + (t0 as f32) * d0a; c10_1 = c10_1 + (t1 as f32) * d0b;
            c10_2 = c10_2 + (t2 as f32) * d0a; c10_3 = c10_3 + (t3 as f32) * d0b;

            // N-tile 1
            let b10: u32 = sX[sx_n1 + so + tid]; let b11: u32 = sX[sx_n1 + so + 4 + tid];
            let d1a: f32 = sXs[(sc_t0 + 8) * 2 + ksu]; let d1b: f32 = sXs[(sc_t1 + 8) * 2 + ksu];
            t0 = 0; t1 = 0; t2 = 0; t3 = 0;
            gpu_mma_i8_16x8x32(t0, t1, t2, t3, a00, a01, a02, a03, b10, b11);
            c01_0 = c01_0 + (t0 as f32) * d1a; c01_1 = c01_1 + (t1 as f32) * d1b;
            c01_2 = c01_2 + (t2 as f32) * d1a; c01_3 = c01_3 + (t3 as f32) * d1b;
            t0 = 0; t1 = 0; t2 = 0; t3 = 0;
            gpu_mma_i8_16x8x32(t0, t1, t2, t3, a10, a11, a12, a13, b10, b11);
            c11_0 = c11_0 + (t0 as f32) * d1a; c11_1 = c11_1 + (t1 as f32) * d1b;
            c11_2 = c11_2 + (t2 as f32) * d1a; c11_3 = c11_3 + (t3 as f32) * d1b;

            // N-tile 2
            let b20: u32 = sX[sx_n2 + so + tid]; let b21: u32 = sX[sx_n2 + so + 4 + tid];
            let d2a: f32 = sXs[(sc_t0 + 16) * 2 + ksu]; let d2b: f32 = sXs[(sc_t1 + 16) * 2 + ksu];
            t0 = 0; t1 = 0; t2 = 0; t3 = 0;
            gpu_mma_i8_16x8x32(t0, t1, t2, t3, a00, a01, a02, a03, b20, b21);
            c02_0 = c02_0 + (t0 as f32) * d2a; c02_1 = c02_1 + (t1 as f32) * d2b;
            c02_2 = c02_2 + (t2 as f32) * d2a; c02_3 = c02_3 + (t3 as f32) * d2b;
            t0 = 0; t1 = 0; t2 = 0; t3 = 0;
            gpu_mma_i8_16x8x32(t0, t1, t2, t3, a10, a11, a12, a13, b20, b21);
            c12_0 = c12_0 + (t0 as f32) * d2a; c12_1 = c12_1 + (t1 as f32) * d2b;
            c12_2 = c12_2 + (t2 as f32) * d2a; c12_3 = c12_3 + (t3 as f32) * d2b;

            // N-tile 3
            let b30: u32 = sX[sx_n3 + so + tid]; let b31: u32 = sX[sx_n3 + so + 4 + tid];
            let d3a: f32 = sXs[(sc_t0 + 24) * 2 + ksu]; let d3b: f32 = sXs[(sc_t1 + 24) * 2 + ksu];
            t0 = 0; t1 = 0; t2 = 0; t3 = 0;
            gpu_mma_i8_16x8x32(t0, t1, t2, t3, a00, a01, a02, a03, b30, b31);
            c03_0 = c03_0 + (t0 as f32) * d3a; c03_1 = c03_1 + (t1 as f32) * d3b;
            c03_2 = c03_2 + (t2 as f32) * d3a; c03_3 = c03_3 + (t3 as f32) * d3b;
            t0 = 0; t1 = 0; t2 = 0; t3 = 0;
            gpu_mma_i8_16x8x32(t0, t1, t2, t3, a10, a11, a12, a13, b30, b31);
            c13_0 = c13_0 + (t0 as f32) * d3a; c13_1 = c13_1 + (t1 as f32) * d3b;
            c13_2 = c13_2 + (t2 as f32) * d3a; c13_3 = c13_3 + (t3 as f32) * d3b;
        }
        gpu_barrier();
        k32 = k32 + 2;
    }

    let r0: u32 = row0 + wm * 32 + gid;
    let r1: u32 = r0 + 8;
    let r2: u32 = r0 + 16;
    let r3: u32 = r0 + 24;
    let mul: f32 = if flags == 1 { 0.25 } else { 1.0 };
    let sw0: f32 = W_sc[s_off + r0] * mul;
    let sw1: f32 = W_sc[s_off + r1] * mul;
    let sw2: f32 = W_sc[s_off + r2] * mul;
    let sw3: f32 = W_sc[s_off + r3] * mul;

    let tb0: u32 = tok0 + sc_t0; let tb1: u32 = tok0 + sc_t1;
    if flags == 1 {
        if tb0 < n_tok {
            let v0: f32 = c00_0 * sw0; Y[tb0 * N + r0] = v0 / (1.0 + exp(0.0 - v0));
            let v1: f32 = c00_2 * sw1; Y[tb0 * N + r1] = v1 / (1.0 + exp(0.0 - v1));
            let v2: f32 = c10_0 * sw2; Y[tb0 * N + r2] = v2 / (1.0 + exp(0.0 - v2));
            let v3: f32 = c10_2 * sw3; Y[tb0 * N + r3] = v3 / (1.0 + exp(0.0 - v3));
        }
        if tb1 < n_tok {
            let v0: f32 = c00_1 * sw0; Y[tb1 * N + r0] = v0 / (1.0 + exp(0.0 - v0));
            let v1: f32 = c00_3 * sw1; Y[tb1 * N + r1] = v1 / (1.0 + exp(0.0 - v1));
            let v2: f32 = c10_1 * sw2; Y[tb1 * N + r2] = v2 / (1.0 + exp(0.0 - v2));
            let v3: f32 = c10_3 * sw3; Y[tb1 * N + r3] = v3 / (1.0 + exp(0.0 - v3));
        }
        if tb0 + 8 < n_tok {
            let v0: f32 = c01_0 * sw0; Y[(tb0 + 8) * N + r0] = v0 / (1.0 + exp(0.0 - v0));
            let v1: f32 = c01_2 * sw1; Y[(tb0 + 8) * N + r1] = v1 / (1.0 + exp(0.0 - v1));
            let v2: f32 = c11_0 * sw2; Y[(tb0 + 8) * N + r2] = v2 / (1.0 + exp(0.0 - v2));
            let v3: f32 = c11_2 * sw3; Y[(tb0 + 8) * N + r3] = v3 / (1.0 + exp(0.0 - v3));
        }
        if tb1 + 8 < n_tok {
            let v0: f32 = c01_1 * sw0; Y[(tb1 + 8) * N + r0] = v0 / (1.0 + exp(0.0 - v0));
            let v1: f32 = c01_3 * sw1; Y[(tb1 + 8) * N + r1] = v1 / (1.0 + exp(0.0 - v1));
            let v2: f32 = c11_1 * sw2; Y[(tb1 + 8) * N + r2] = v2 / (1.0 + exp(0.0 - v2));
            let v3: f32 = c11_3 * sw3; Y[(tb1 + 8) * N + r3] = v3 / (1.0 + exp(0.0 - v3));
        }
        if tb0 + 16 < n_tok {
            let v0: f32 = c02_0 * sw0; Y[(tb0 + 16) * N + r0] = v0 / (1.0 + exp(0.0 - v0));
            let v1: f32 = c02_2 * sw1; Y[(tb0 + 16) * N + r1] = v1 / (1.0 + exp(0.0 - v1));
            let v2: f32 = c12_0 * sw2; Y[(tb0 + 16) * N + r2] = v2 / (1.0 + exp(0.0 - v2));
            let v3: f32 = c12_2 * sw3; Y[(tb0 + 16) * N + r3] = v3 / (1.0 + exp(0.0 - v3));
        }
        if tb1 + 16 < n_tok {
            let v0: f32 = c02_1 * sw0; Y[(tb1 + 16) * N + r0] = v0 / (1.0 + exp(0.0 - v0));
            let v1: f32 = c02_3 * sw1; Y[(tb1 + 16) * N + r1] = v1 / (1.0 + exp(0.0 - v1));
            let v2: f32 = c12_1 * sw2; Y[(tb1 + 16) * N + r2] = v2 / (1.0 + exp(0.0 - v2));
            let v3: f32 = c12_3 * sw3; Y[(tb1 + 16) * N + r3] = v3 / (1.0 + exp(0.0 - v3));
        }
        if tb0 + 24 < n_tok {
            let v0: f32 = c03_0 * sw0; Y[(tb0 + 24) * N + r0] = v0 / (1.0 + exp(0.0 - v0));
            let v1: f32 = c03_2 * sw1; Y[(tb0 + 24) * N + r1] = v1 / (1.0 + exp(0.0 - v1));
            let v2: f32 = c13_0 * sw2; Y[(tb0 + 24) * N + r2] = v2 / (1.0 + exp(0.0 - v2));
            let v3: f32 = c13_2 * sw3; Y[(tb0 + 24) * N + r3] = v3 / (1.0 + exp(0.0 - v3));
        }
        if tb1 + 24 < n_tok {
            let v0: f32 = c03_1 * sw0; Y[(tb1 + 24) * N + r0] = v0 / (1.0 + exp(0.0 - v0));
            let v1: f32 = c03_3 * sw1; Y[(tb1 + 24) * N + r1] = v1 / (1.0 + exp(0.0 - v1));
            let v2: f32 = c13_1 * sw2; Y[(tb1 + 24) * N + r2] = v2 / (1.0 + exp(0.0 - v2));
            let v3: f32 = c13_3 * sw3; Y[(tb1 + 24) * N + r3] = v3 / (1.0 + exp(0.0 - v3));
        }
    } else {
        if tb0 < n_tok { Y[tb0 * N + r0] = c00_0 * sw0; Y[tb0 * N + r1] = c00_2 * sw1; Y[tb0 * N + r2] = c10_0 * sw2; Y[tb0 * N + r3] = c10_2 * sw3; }
        if tb1 < n_tok { Y[tb1 * N + r0] = c00_1 * sw0; Y[tb1 * N + r1] = c00_3 * sw1; Y[tb1 * N + r2] = c10_1 * sw2; Y[tb1 * N + r3] = c10_3 * sw3; }
        if tb0 + 8 < n_tok { Y[(tb0 + 8) * N + r0] = c01_0 * sw0; Y[(tb0 + 8) * N + r1] = c01_2 * sw1; Y[(tb0 + 8) * N + r2] = c11_0 * sw2; Y[(tb0 + 8) * N + r3] = c11_2 * sw3; }
        if tb1 + 8 < n_tok { Y[(tb1 + 8) * N + r0] = c01_1 * sw0; Y[(tb1 + 8) * N + r1] = c01_3 * sw1; Y[(tb1 + 8) * N + r2] = c11_1 * sw2; Y[(tb1 + 8) * N + r3] = c11_3 * sw3; }
        if tb0 + 16 < n_tok { Y[(tb0 + 16) * N + r0] = c02_0 * sw0; Y[(tb0 + 16) * N + r1] = c02_2 * sw1; Y[(tb0 + 16) * N + r2] = c12_0 * sw2; Y[(tb0 + 16) * N + r3] = c12_2 * sw3; }
        if tb1 + 16 < n_tok { Y[(tb1 + 16) * N + r0] = c02_1 * sw0; Y[(tb1 + 16) * N + r1] = c02_3 * sw1; Y[(tb1 + 16) * N + r2] = c12_1 * sw2; Y[(tb1 + 16) * N + r3] = c12_3 * sw3; }
        if tb0 + 24 < n_tok { Y[(tb0 + 24) * N + r0] = c03_0 * sw0; Y[(tb0 + 24) * N + r1] = c03_2 * sw1; Y[(tb0 + 24) * N + r2] = c13_0 * sw2; Y[(tb0 + 24) * N + r3] = c13_2 * sw3; }
        if tb1 + 24 < n_tok { Y[(tb1 + 24) * N + r0] = c03_1 * sw0; Y[(tb1 + 24) * N + r1] = c03_3 * sw1; Y[(tb1 + 24) * N + r2] = c13_1 * sw2; Y[(tb1 + 24) * N + r3] = c13_3 * sw3; }
    }
}

// =========================================================================
// 3. Universal Blackwell FP16 Tensor Core Prefill GEMM (mma.sync.m16n8k16.f16)
//    Used for PLE K/V, GDN BA, and MoE Router! BM=64 x BN=64 x BK=32, 10 KB SMEM!
//    Dispatch: (N / 64, (n_tok + 63) / 64, 1), wg=(128, 1, 1)
// =========================================================================
fn basalt_cu_pf_gemm_f16_mma(
    X: const Vec4[:],         // [n_tok * (K/4)]
    W_f16: const UVec4[:],    // [total_rows * (K/8)]
    cfg: const u32[:],        // [n_tok, N, K8 (K/8), w_off_v4]
    Y: distinct f32[:]        // [n_tok * N]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let wm: u32 = wy >> 1;
    let wn: u32 = wy & 1;
    let lane: u32 = lx & 31;
    let gid: u32 = lane >> 2;
    let tid: u32 = lane & 3;

    let n_tok: u32 = cfg[0];
    let N: u32 = cfg[1];
    let K8: u32 = cfg[2];
    let K4: u32 = K8 << 1;
    let w_off_v4: u32 = cfg[3];

    let row0: u32 = gpu_wg_x() * 64;
    let tok0: u32 = gpu_wg_y() * 64;
    if tok0 >= n_tok { return; }

    var sW: u32[1280] = [0; 1280]; // 64 rows x 20 u32 (16 u32 active = 32 F16)
    var sX: u32[1280] = [0; 1280]; // 64 toks x 20 u32

    var c00_0: f32 = 0.0; var c00_1: f32 = 0.0; var c00_2: f32 = 0.0; var c00_3: f32 = 0.0;
    var c01_0: f32 = 0.0; var c01_1: f32 = 0.0; var c01_2: f32 = 0.0; var c01_3: f32 = 0.0;
    var c02_0: f32 = 0.0; var c02_1: f32 = 0.0; var c02_2: f32 = 0.0; var c02_3: f32 = 0.0;
    var c03_0: f32 = 0.0; var c03_1: f32 = 0.0; var c03_2: f32 = 0.0; var c03_3: f32 = 0.0;
    var c10_0: f32 = 0.0; var c10_1: f32 = 0.0; var c10_2: f32 = 0.0; var c10_3: f32 = 0.0;
    var c11_0: f32 = 0.0; var c11_1: f32 = 0.0; var c11_2: f32 = 0.0; var c11_3: f32 = 0.0;
    var c12_0: f32 = 0.0; var c12_1: f32 = 0.0; var c12_2: f32 = 0.0; var c12_3: f32 = 0.0;
    var c13_0: f32 = 0.0; var c13_1: f32 = 0.0; var c13_2: f32 = 0.0; var c13_3: f32 = 0.0;

    let lr0: u32 = lx >> 2;         // 0..31
    let lr1: u32 = lr0 + 32;        // 32..63
    let lc: u32 = lx & 3;           // 0..3
    let sw_d0: u32 = lr0 * 20 + lc * 4;
    let sw_d1: u32 = lr1 * 20 + lc * 4;
    let wb0: u32 = w_off_v4 + (row0 + lr0) * K8 + lc;
    let wb1: u32 = w_off_v4 + (row0 + lr1) * K8 + lc;

    // For X (FP32 Vec4 -> packed 2xF16): 64 toks x 8 Vec4 = 512 Vec4 -> 128 threads x 4 loads!
    let xr0: u32 = lx >> 3;         // 0..15
    let xc: u32 = lx & 7;           // 0..7 (8 Vec4 = 32 floats = 16 u32 packed F16)
    let sx_d: u32 = xc * 2;

    let sr_m0a: u32 = (wm * 32 + gid) * 20;
    let sr_m0b: u32 = (wm * 32 + gid + 8) * 20;
    let sr_m1a: u32 = (wm * 32 + 16 + gid) * 20;
    let sr_m1b: u32 = (wm * 32 + 24 + gid) * 20;
    let sx_n0: u32 = (wn * 32 + gid) * 20;
    let sx_n1: u32 = (wn * 32 + 8 + gid) * 20;
    let sx_n2: u32 = (wn * 32 + 16 + gid) * 20;
    let sx_n3: u32 = (wn * 32 + 24 + gid) * 20;
    let sc_t0: u32 = wn * 32 + tid * 2;
    let sc_t1: u32 = sc_t0 + 1;

    var k8: u32 = 0;
    while k8 < K8 {
        let vw0: UVec4 = W_f16[wb0 + k8];
        let vw1: UVec4 = W_f16[wb1 + k8];
        sW[sw_d0] = vw0.x; sW[sw_d0 + 1] = vw0.y; sW[sw_d0 + 2] = vw0.z; sW[sw_d0 + 3] = vw0.w;
        sW[sw_d1] = vw1.x; sW[sw_d1 + 1] = vw1.y; sW[sw_d1 + 2] = vw1.z; sW[sw_d1 + 3] = vw1.w;

        let k4_o: u32 = k8 * 2 + xc;
        for q in 0..4 {
            let tr: u32 = (q as u32) * 16 + xr0;
            let dst_x: u32 = tr * 20 + sx_d;
            if tok0 + tr < n_tok {
                let vx: Vec4 = X[(tok0 + tr) * K4 + k4_o];
                sX[dst_x]     = gpu_pack_f16(vx.x, vx.y);
                sX[dst_x + 1] = gpu_pack_f16(vx.z, vx.w);
            } else {
                sX[dst_x] = 0; sX[dst_x + 1] = 0;
            }
        }
        gpu_barrier();

        for ks in 0..2 {
            let so: u32 = (ks as u32) * 8;
            let a00: u32 = sW[sr_m0a + so + tid]; let a01: u32 = sW[sr_m0b + so + tid];
            let a02: u32 = sW[sr_m0a + so + 4 + tid]; let a03: u32 = sW[sr_m0b + so + 4 + tid];
            let a10: u32 = sW[sr_m1a + so + tid]; let a11: u32 = sW[sr_m1b + so + tid];
            let a12: u32 = sW[sr_m1a + so + 4 + tid]; let a13: u32 = sW[sr_m1b + so + 4 + tid];

            let b00: u32 = sX[sx_n0 + so + tid]; let b01: u32 = sX[sx_n0 + so + 4 + tid];
            gpu_mma_f16_16x8x16(c00_0, c00_1, c00_2, c00_3, a00, a01, a02, a03, b00, b01);
            gpu_mma_f16_16x8x16(c10_0, c10_1, c10_2, c10_3, a10, a11, a12, a13, b00, b01);

            let b10: u32 = sX[sx_n1 + so + tid]; let b11: u32 = sX[sx_n1 + so + 4 + tid];
            gpu_mma_f16_16x8x16(c01_0, c01_1, c01_2, c01_3, a00, a01, a02, a03, b10, b11);
            gpu_mma_f16_16x8x16(c11_0, c11_1, c11_2, c11_3, a10, a11, a12, a13, b10, b11);

            let b20: u32 = sX[sx_n2 + so + tid]; let b21: u32 = sX[sx_n2 + so + 4 + tid];
            gpu_mma_f16_16x8x16(c02_0, c02_1, c02_2, c02_3, a00, a01, a02, a03, b20, b21);
            gpu_mma_f16_16x8x16(c12_0, c12_1, c12_2, c12_3, a10, a11, a12, a13, b20, b21);

            let b30: u32 = sX[sx_n3 + so + tid]; let b31: u32 = sX[sx_n3 + so + 4 + tid];
            gpu_mma_f16_16x8x16(c03_0, c03_1, c03_2, c03_3, a00, a01, a02, a03, b30, b31);
            gpu_mma_f16_16x8x16(c13_0, c13_1, c13_2, c13_3, a10, a11, a12, a13, b30, b31);
        }
        gpu_barrier();
        k8 = k8 + 4;
    }

    let r0: u32 = row0 + wm * 32 + gid;
    let r1: u32 = r0 + 8;
    let r2: u32 = r0 + 16;
    let r3: u32 = r0 + 24;
    let tb0: u32 = tok0 + sc_t0; let tb1: u32 = tok0 + sc_t1;
    if tb0 < n_tok { Y[tb0 * N + r0] = c00_0; Y[tb0 * N + r1] = c00_2; Y[tb0 * N + r2] = c10_0; Y[tb0 * N + r3] = c10_2; }
    if tb1 < n_tok { Y[tb1 * N + r0] = c00_1; Y[tb1 * N + r1] = c00_3; Y[tb1 * N + r2] = c10_1; Y[tb1 * N + r3] = c10_3; }
    if tb0 + 8 < n_tok { Y[(tb0 + 8) * N + r0] = c01_0; Y[(tb0 + 8) * N + r1] = c01_2; Y[(tb0 + 8) * N + r2] = c11_0; Y[(tb0 + 8) * N + r3] = c11_2; }
    if tb1 + 8 < n_tok { Y[(tb1 + 8) * N + r0] = c01_1; Y[(tb1 + 8) * N + r1] = c01_3; Y[(tb1 + 8) * N + r2] = c11_1; Y[(tb1 + 8) * N + r3] = c11_3; }
    if tb0 + 16 < n_tok { Y[(tb0 + 16) * N + r0] = c02_0; Y[(tb0 + 16) * N + r1] = c02_2; Y[(tb0 + 16) * N + r2] = c12_0; Y[(tb0 + 16) * N + r3] = c12_2; }
    if tb1 + 16 < n_tok { Y[(tb1 + 16) * N + r0] = c02_1; Y[(tb1 + 16) * N + r1] = c02_3; Y[(tb1 + 16) * N + r2] = c12_1; Y[(tb1 + 16) * N + r3] = c12_3; }
    if tb0 + 24 < n_tok { Y[(tb0 + 24) * N + r0] = c03_0; Y[(tb0 + 24) * N + r1] = c03_2; Y[(tb0 + 24) * N + r2] = c13_0; Y[(tb0 + 24) * N + r3] = c13_2; }
    if tb1 + 24 < n_tok { Y[(tb1 + 24) * N + r0] = c03_1; Y[(tb1 + 24) * N + r1] = c03_3; Y[(tb1 + 24) * N + r2] = c13_1; Y[(tb1 + 24) * N + r3] = c13_3; }
}

// =========================================================================
// 3b. Native Blackwell Double-Buffered Thin-N F16 MMA GEMM (`router` N=256 & `gdn_ba` N=64)
//     BM=32 toks x BN=64 rows x BK=64, wg=128 (4 warps), 24 KB double-buffered SMEM (4 blks/SM!),
//     cp.async16 on BOTH packed F16x2 X and W + XOR-swizzled ldmatrix.x4 + 1 barrier/K64 step!
//     Dispatch: (N / 64, (n_tok + 31) / 32, 1), wg=(128, 1, 1)
// =========================================================================
fn basalt_cu_pf_gemm_f16_thin(
    X: const UVec4[:],        // [n_tok * (K/8)] packed F16x2 directly from hc_up_mix!
    W_f16: const UVec4[:],    // [total_rows * (K/8)]
    cfg: const u32[:],        // [n_tok, N, K8 (K/8), w_off_v4]
    Y: distinct f32[:]        // [n_tok * N]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let wm: u32 = wy >> 1; // 0..1 -> 32 rows/warp
    let wn: u32 = wy & 1;  // 0..1 -> 16 toks/warp
    let lane: u32 = lx & 31;
    let gid: u32 = lane >> 2;
    let tid: u32 = lane & 3;

    let n_tok: u32 = cfg[0];
    let N: u32 = cfg[1];
    let K8: u32 = cfg[2];
    let K64: u32 = K8 >> 3;
    let w_off_v4: u32 = cfg[3];

    let row0: u32 = gpu_wg_x() * 64;
    let tok0: u32 = gpu_wg_y() * 32;
    if tok0 >= n_tok { return; }

    var sW0: u32[2048] = [0; 2048]; // 64 rows x 32 u32 = 8 KB (stage 0)
    var sW1: u32[2048] = [0; 2048]; // 64 rows x 32 u32 = 8 KB (stage 1)
    var sX0: u32[1024] = [0; 1024]; // 32 toks x 32 u32 = 4 KB (stage 0)
    var sX1: u32[1024] = [0; 1024]; // 32 toks x 32 u32 = 4 KB (stage 1)

    var c00_0: f32 = 0.0; var c00_1: f32 = 0.0; var c00_2: f32 = 0.0; var c00_3: f32 = 0.0;
    var c01_0: f32 = 0.0; var c01_1: f32 = 0.0; var c01_2: f32 = 0.0; var c01_3: f32 = 0.0;
    var c10_0: f32 = 0.0; var c10_1: f32 = 0.0; var c10_2: f32 = 0.0; var c10_3: f32 = 0.0;
    var c11_0: f32 = 0.0; var c11_1: f32 = 0.0; var c11_2: f32 = 0.0; var c11_3: f32 = 0.0;

    let wr: u32 = lx >> 3; // 0..15
    let wc: u32 = lx & 7;  // 0..7
    let wsw: u32 = (wc ^ (wr & 7)) << 2;
    let wd0: u32 = wr * 32 + wsw;
    let wd1: u32 = (wr + 16) * 32 + wsw;
    let wd2: u32 = (wr + 32) * 32 + wsw;
    let wd3: u32 = (wr + 48) * 32 + wsw;
    let wb0: u32 = w_off_v4 + (row0 + wr) * K8 + wc;
    let wb1: u32 = w_off_v4 + (row0 + wr + 16) * K8 + wc;
    let wb2: u32 = w_off_v4 + (row0 + wr + 32) * K8 + wc;
    let wb3: u32 = w_off_v4 + (row0 + wr + 48) * K8 + wc;

    let xby0: u32 = if (tok0 + wr) < n_tok { 16 } else { 0 };
    let xby1: u32 = if (tok0 + wr + 16) < n_tok { 16 } else { 0 };
    let xb0: u32 = (tok0 + wr) * K8 + wc;
    let xb1: u32 = (tok0 + wr + 16) * K8 + wc;

    let wa_r: u32 = lane & 15;
    let wa_c: u32 = (lane >> 4) & 1;
    let wa_r7: u32 = wa_r & 7;
    let wa_b0: u32 = (wm * 32 + wa_r) * 32;
    let wa_b1: u32 = (wm * 32 + 16 + wa_r) * 32;

    let xb_r: u32 = (lane & 7) + (((lane >> 4) & 1) << 3);
    let xb_c: u32 = (lane >> 3) & 1;
    let xb_r7: u32 = xb_r & 7;
    let xb_b: u32 = (wn * 16 + xb_r) * 32;

    // Prologue: load k = 0 into stage 0 (100% cp.async16 -> 0 prefetch regs!)
    gpu_cp_async16(sW0, wd0, W_f16, wb0);
    gpu_cp_async16(sW0, wd1, W_f16, wb1);
    gpu_cp_async16(sW0, wd2, W_f16, wb2);
    gpu_cp_async16(sW0, wd3, W_f16, wb3);
    gpu_cp_async16_z(sX0, wd0, X, xb0, xby0);
    gpu_cp_async16_z(sX0, wd1, X, xb1, xby1);
    gpu_cp_async_commit();
    gpu_cp_async_wait0();
    gpu_barrier();

    var k: u32 = 0;
    while k < K64 {
        if k + 1 < K64 {
            let ko8: u32 = (k + 1) * 8;
            gpu_cp_async16(sW1, wd0, W_f16, wb0 + ko8);
            gpu_cp_async16(sW1, wd1, W_f16, wb1 + ko8);
            gpu_cp_async16(sW1, wd2, W_f16, wb2 + ko8);
            gpu_cp_async16(sW1, wd3, W_f16, wb3 + ko8);
            gpu_cp_async16_z(sX1, wd0, X, xb0 + ko8, xby0);
            gpu_cp_async16_z(sX1, wd1, X, xb1 + ko8, xby1);
            gpu_cp_async_commit();
        }
        for ks in 0..4 {
            let ksu: u32 = (ks as u32) * 2;
            let ac: u32 = ((ksu + wa_c) ^ wa_r7) << 2;
            let bc: u32 = ((ksu + xb_c) ^ xb_r7) << 2;
            var a00: u32 = 0; var a01: u32 = 0; var a02: u32 = 0; var a03: u32 = 0;
            var a10: u32 = 0; var a11: u32 = 0; var a12: u32 = 0; var a13: u32 = 0;
            var b00: u32 = 0; var b01: u32 = 0; var b10: u32 = 0; var b11: u32 = 0;
            gpu_ldmatrix_x4(a00, a01, a02, a03, sW0, wa_b0 + ac);
            gpu_ldmatrix_x4(a10, a11, a12, a13, sW0, wa_b1 + ac);
            gpu_ldmatrix_x4(b00, b01, b10, b11, sX0, xb_b + bc);
            gpu_mma_f16_16x8x16(c00_0, c00_1, c00_2, c00_3, a00, a01, a02, a03, b00, b01);
            gpu_mma_f16_16x8x16(c10_0, c10_1, c10_2, c10_3, a10, a11, a12, a13, b00, b01);
            gpu_mma_f16_16x8x16(c01_0, c01_1, c01_2, c01_3, a00, a01, a02, a03, b10, b11);
            gpu_mma_f16_16x8x16(c11_0, c11_1, c11_2, c11_3, a10, a11, a12, a13, b10, b11);
        }
        if k + 1 < K64 {
            gpu_cp_async_wait0();
            gpu_barrier();
            if k + 2 < K64 {
                let ko8: u32 = (k + 2) * 8;
                gpu_cp_async16(sW0, wd0, W_f16, wb0 + ko8);
                gpu_cp_async16(sW0, wd1, W_f16, wb1 + ko8);
                gpu_cp_async16(sW0, wd2, W_f16, wb2 + ko8);
                gpu_cp_async16(sW0, wd3, W_f16, wb3 + ko8);
                gpu_cp_async16_z(sX0, wd0, X, xb0 + ko8, xby0);
                gpu_cp_async16_z(sX0, wd1, X, xb1 + ko8, xby1);
                gpu_cp_async_commit();
            }
            for ks in 0..4 {
                let ksu: u32 = (ks as u32) * 2;
                let ac: u32 = ((ksu + wa_c) ^ wa_r7) << 2;
                let bc: u32 = ((ksu + xb_c) ^ xb_r7) << 2;
                var a00: u32 = 0; var a01: u32 = 0; var a02: u32 = 0; var a03: u32 = 0;
                var a10: u32 = 0; var a11: u32 = 0; var a12: u32 = 0; var a13: u32 = 0;
                var b00: u32 = 0; var b01: u32 = 0; var b10: u32 = 0; var b11: u32 = 0;
                gpu_ldmatrix_x4(a00, a01, a02, a03, sW1, wa_b0 + ac);
                gpu_ldmatrix_x4(a10, a11, a12, a13, sW1, wa_b1 + ac);
                gpu_ldmatrix_x4(b00, b01, b10, b11, sX1, xb_b + bc);
                gpu_mma_f16_16x8x16(c00_0, c00_1, c00_2, c00_3, a00, a01, a02, a03, b00, b01);
                gpu_mma_f16_16x8x16(c10_0, c10_1, c10_2, c10_3, a10, a11, a12, a13, b00, b01);
                gpu_mma_f16_16x8x16(c01_0, c01_1, c01_2, c01_3, a00, a01, a02, a03, b10, b11);
                gpu_mma_f16_16x8x16(c11_0, c11_1, c11_2, c11_3, a10, a11, a12, a13, b10, b11);
            }
            if k + 2 < K64 {
                gpu_cp_async_wait0();
                gpu_barrier();
            }
        }
        k = k + 2;
    }

    let r0: u32 = row0 + wm * 32 + gid;
    let r1: u32 = r0 + 8;
    let r2: u32 = r0 + 16;
    let r3: u32 = r0 + 24;
    let tb0: u32 = tok0 + wn * 16 + tid * 2;
    let tb1: u32 = tb0 + 1;
    if tb0 < n_tok { Y[tb0 * N + r0] = c00_0; Y[tb0 * N + r1] = c00_2; Y[tb0 * N + r2] = c10_0; Y[tb0 * N + r3] = c10_2; }
    if tb1 < n_tok { Y[tb1 * N + r0] = c00_1; Y[tb1 * N + r1] = c00_3; Y[tb1 * N + r2] = c10_1; Y[tb1 * N + r3] = c10_3; }
    if tb0 + 8 < n_tok { Y[(tb0 + 8) * N + r0] = c01_0; Y[(tb0 + 8) * N + r1] = c01_2; Y[(tb0 + 8) * N + r2] = c11_0; Y[(tb0 + 8) * N + r3] = c11_2; }
    if tb1 + 8 < n_tok { Y[(tb1 + 8) * N + r0] = c01_1; Y[(tb1 + 8) * N + r1] = c01_3; Y[(tb1 + 8) * N + r2] = c11_1; Y[(tb1 + 8) * N + r3] = c11_3; }
}

// =========================================================================
// 4. Fused 4-Stream HC Sigmoid-Mix + Q8_32 Quant (0 barriers!)
//    Dispatch: (2, n_tok, 1), wg=(256, 1, 1)  [256 Vec4 = 1024 floats/WG -> 2048]
// =========================================================================
fn basalt_cu_pf_hc_mix_q32(
    Hc_up: const Vec4[:],     // [n_tok * 2048] (4 streams x 512 Vec4)
    Xn: const Vec4[:],        // [n_tok * 2048]
    cfg: const u32[:],        // [n_tok]
    Cur: distinct Vec4[:],    // [n_tok * 512]
    Cur_q32: distinct u32[:], // [n_tok * 512]
    Cur_sc32: distinct f32[:] // [n_tok * 64]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let b: u32 = gpu_wg_y();
    if b >= cfg[0] { return; }
    let c4: u32 = gpu_wg_x() * 256 + lx;
    let base: u32 = b * 2048 + c4;

    let g0: Vec4 = Hc_up[base];        let x0: Vec4 = Xn[base];
    let g1: Vec4 = Hc_up[base + 512];  let x1: Vec4 = Xn[base + 512];
    let g2: Vec4 = Hc_up[base + 1024]; let x2: Vec4 = Xn[base + 1024];
    let g3: Vec4 = Hc_up[base + 1536]; let x3: Vec4 = Xn[base + 1536];

    let vx: f32 = (x0.x / (1.0 + exp(0.0 - g0.x)) + x1.x / (1.0 + exp(0.0 - g1.x)) + x2.x / (1.0 + exp(0.0 - g2.x)) + x3.x / (1.0 + exp(0.0 - g3.x))) * 0.25;
    let vy: f32 = (x0.y / (1.0 + exp(0.0 - g0.y)) + x1.y / (1.0 + exp(0.0 - g1.y)) + x2.y / (1.0 + exp(0.0 - g2.y)) + x3.y / (1.0 + exp(0.0 - g3.y))) * 0.25;
    let vz: f32 = (x0.z / (1.0 + exp(0.0 - g0.z)) + x1.z / (1.0 + exp(0.0 - g1.z)) + x2.z / (1.0 + exp(0.0 - g2.z)) + x3.z / (1.0 + exp(0.0 - g3.z))) * 0.25;
    let vw: f32 = (x0.w / (1.0 + exp(0.0 - g0.w)) + x1.w / (1.0 + exp(0.0 - g1.w)) + x2.w / (1.0 + exp(0.0 - g2.w)) + x3.w / (1.0 + exp(0.0 - g3.w))) * 0.25;
    Cur[b * 512 + c4] = vec4(vx, vy, vz, vw);

    var am: f32 = abs(vx);
    let ay: f32 = abs(vy); if ay > am { am = ay; }
    let az: f32 = abs(vz); if az > am { am = az; }
    let aw: f32 = abs(vw); if aw > am { am = aw; }
    let a4: f32 = gpu_shfl_xor(am, 4); if a4 > am { am = a4; }
    let a2: f32 = gpu_shfl_xor(am, 2); if a2 > am { am = a2; }
    let a1: f32 = gpu_shfl_xor(am, 1); if a1 > am { am = a1; }

    let inv_d: f32 = if am > 1.0e-12 { 127.0 / am } else { 0.0 };
    var qx: i32 = floor(vx * inv_d + 0.5) as i32; if qx > 127 { qx = 127; } if qx < -127 { qx = -127; }
    var qy: i32 = floor(vy * inv_d + 0.5) as i32; if qy > 127 { qy = 127; } if qy < -127 { qy = -127; }
    var qz: i32 = floor(vz * inv_d + 0.5) as i32; if qz > 127 { qz = 127; } if qz < -127 { qz = -127; }
    var qw: i32 = floor(vw * inv_d + 0.5) as i32; if qw > 127 { qw = 127; } if qw < -127 { qw = -127; }
    Cur_q32[b * 512 + c4] = ((qx & 255) as u32) | (((qy & 255) as u32) << 8) | (((qz & 255) as u32) << 16) | (((qw & 255) as u32) << 24);
    if (lx & 7) == 0 { Cur_sc32[b * 64 + (c4 >> 3)] = am * 0.00787401575; }
}

// =========================================================================
// 5. Fused Shared-Expert SiLU(Gate) * Up -> Q8_32 Quant (N=512, 0 barriers!)
//    Dispatch: (1, n_tok, 1), wg=(128, 1, 1)
// =========================================================================
fn basalt_cu_pf_sh_swiglu_q32(
    Gate: const Vec4[:],      // [n_tok * 128]
    Up: const Vec4[:],        // [n_tok * 128]
    cfg: const u32[:],        // [n_tok]
    Out_q32: distinct u32[:], // [n_tok * 128]
    Out_sc32: distinct f32[:] // [n_tok * 16]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let b: u32 = gpu_wg_y();
    if b >= cfg[0] { return; }
    let idx: u32 = b * 128 + lx;
    let gv: Vec4 = Gate[idx];
    let uv: Vec4 = Up[idx];
    let vx: f32 = (gv.x / (1.0 + exp(0.0 - gv.x))) * uv.x;
    let vy: f32 = (gv.y / (1.0 + exp(0.0 - gv.y))) * uv.y;
    let vz: f32 = (gv.z / (1.0 + exp(0.0 - gv.z))) * uv.z;
    let vw: f32 = (gv.w / (1.0 + exp(0.0 - gv.w))) * uv.w;

    var am: f32 = abs(vx);
    let ay: f32 = abs(vy); if ay > am { am = ay; }
    let az: f32 = abs(vz); if az > am { am = az; }
    let aw: f32 = abs(vw); if aw > am { am = aw; }
    let a4: f32 = gpu_shfl_xor(am, 4); if a4 > am { am = a4; }
    let a2: f32 = gpu_shfl_xor(am, 2); if a2 > am { am = a2; }
    let a1: f32 = gpu_shfl_xor(am, 1); if a1 > am { am = a1; }

    let inv_d: f32 = if am > 1.0e-12 { 127.0 / am } else { 0.0 };
    var qx: i32 = floor(vx * inv_d + 0.5) as i32; if qx > 127 { qx = 127; } if qx < -127 { qx = -127; }
    var qy: i32 = floor(vy * inv_d + 0.5) as i32; if qy > 127 { qy = 127; } if qy < -127 { qy = -127; }
    var qz: i32 = floor(vz * inv_d + 0.5) as i32; if qz > 127 { qz = 127; } if qz < -127 { qz = -127; }
    var qw: i32 = floor(vw * inv_d + 0.5) as i32; if qw > 127 { qw = 127; } if qw < -127 { qw = -127; }
    Out_q32[idx] = ((qx & 255) as u32) | (((qy & 255) as u32) << 8) | (((qz & 255) as u32) << 16) | (((qw & 255) as u32) << 24);
    if (lx & 7) == 0 { Out_sc32[b * 16 + (lx >> 3)] = am * 0.00787401575; }
}

// =========================================================================
// 6. Initialize Blk_out_big[tok_off + b] = Sh_out[b] * sigmoid(Sh_gate[b])
//    (MoE Down then atomicAdds into Blk_out_big directly -> ZERO Dn_tmp buffer!)
//    Dispatch: (2, n_tok, 1), wg=(256, 1, 1)
// =========================================================================
fn basalt_cu_pf_init_blk_sh(
    Sh_out: const Vec4[:],       // [n_tok * 512]
    Sh_gate: const f32[:],       // [n_tok]
    cfg: const u32[:],           // [n_tok, tok_off]
    Blk_out_big: distinct Vec4[:] // [B_big * 512]
) {
    gpu_workgroup(256, 1, 1);
    let b: u32 = gpu_wg_y();
    if b >= cfg[0] { return; }
    let c4: u32 = gpu_wg_x() * 256 + gpu_lx();
    let sg: f32 = 1.0 / (1.0 + exp(0.0 - Sh_gate[b]));
    let sv: Vec4 = Sh_out[b * 512 + c4];
    Blk_out_big[(cfg[1] + b) * 512 + c4] = vec4(sv.x * sg, sv.y * sg, sv.z * sg, sv.w * sg);
}

// =========================================================================
// 7. Offset-Aware HC Combine + RMSNorm + Q8_32 Quant (for B_big Res_hc & Blk_out!)
//    cfg: [n_tok, res_tok_off, blk_tok_off, inj_tok_off, norm_off_f32, do_norm]
//    Dispatch: (4, n_tok, 1), wg=(256, 1, 1)
// =========================================================================
fn basalt_cu_pf_hc_combine_norm_q32(
    Blk_out: const Vec4[:],   // [B_blk * 512]
    Inj4: const f32[:],       // [B_inj * 4]
    Norm_w: const Vec4[:],    // [total_norms * 2048]
    cfg: const u32[:],        // [n_tok, res_off, blk_off, inj_off, norm_off_f32, do_norm]
    Res_hc: distinct Vec4[:], // [B_big * 2048]
    Out_xn: distinct Vec4[:], // [n_tok * 2048]
    Out_q32: distinct u32[:], // [n_tok * 2048]
    Out_sc32: distinct f32[:] // [n_tok * 256]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let s: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    if b >= cfg[0] { return; }
    let rbase4: u32 = (cfg[1] + b) * 2048 + s * 512;
    let bbase4: u32 = (cfg[2] + b) * 512;
    let inj_idx: u32 = (cfg[3] + b) * 4 + s;
    let n_off4: u32 = cfg[4] >> 2;
    let do_norm: u32 = cfg[5];
    let obase4: u32 = b * 2048 + s * 512;

    let inj: f32 = 2.0 / (1.0 + exp(0.0 - Inj4[inj_idx]));
    let r0: Vec4 = Res_hc[rbase4 + lx];
    let b0: Vec4 = Blk_out[bbase4 + lx];
    let x0: Vec4 = vec4(r0.x + b0.x * inj, r0.y + b0.y * inj, r0.z + b0.z * inj, r0.w + b0.w * inj);
    let r1: Vec4 = Res_hc[rbase4 + 256 + lx];
    let b1: Vec4 = Blk_out[bbase4 + 256 + lx];
    let x1: Vec4 = vec4(r1.x + b1.x * inj, r1.y + b1.y * inj, r1.z + b1.z * inj, r1.w + b1.w * inj);
    Res_hc[rbase4 + lx] = x0;
    Res_hc[rbase4 + 256 + lx] = x1;
    if do_norm == 0 { return; }

    var sWarp: f32[8] = [0.0; 8];
    let sq: f32 = x0.x*x0.x + x0.y*x0.y + x0.z*x0.z + x0.w*x0.w + x1.x*x1.x + x1.y*x1.y + x1.z*x1.z + x1.w*x1.w;
    let wsum: f32 = gpu_subgroup_add(sq);
    if (lx & 31) == 0 { sWarp[lx >> 5] = wsum; }
    gpu_barrier();
    let tot: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7];
    let inv: f32 = 1.0 / sqrt(llama_rmsnorm_denom(tot * 0.00048828125, 0.000001));

    let nw0: Vec4 = Norm_w[n_off4 + s * 512 + lx];
    let v0x: f32 = x0.x * inv * nw0.x; let v0y: f32 = x0.y * inv * nw0.y;
    let v0z: f32 = x0.z * inv * nw0.z; let v0w: f32 = x0.w * inv * nw0.w;
    Out_xn[obase4 + lx] = vec4(v0x, v0y, v0z, v0w);
    var am0: f32 = abs(v0x);
    let t0y: f32 = abs(v0y); if t0y > am0 { am0 = t0y; }
    let t0z: f32 = abs(v0z); if t0z > am0 { am0 = t0z; }
    let t0w: f32 = abs(v0w); if t0w > am0 { am0 = t0w; }
    let a04: f32 = gpu_shfl_xor(am0, 4); if a04 > am0 { am0 = a04; }
    let a02: f32 = gpu_shfl_xor(am0, 2); if a02 > am0 { am0 = a02; }
    let a01: f32 = gpu_shfl_xor(am0, 1); if a01 > am0 { am0 = a01; }
    let inv_d0: f32 = if am0 > 1.0e-12 { 127.0 / am0 } else { 0.0 };
    var q0x: i32 = floor(v0x * inv_d0 + 0.5) as i32; if q0x > 127 { q0x = 127; } if q0x < -127 { q0x = -127; }
    var q0y: i32 = floor(v0y * inv_d0 + 0.5) as i32; if q0y > 127 { q0y = 127; } if q0y < -127 { q0y = -127; }
    var q0z: i32 = floor(v0z * inv_d0 + 0.5) as i32; if q0z > 127 { q0z = 127; } if q0z < -127 { q0z = -127; }
    var q0w: i32 = floor(v0w * inv_d0 + 0.5) as i32; if q0w > 127 { q0w = 127; } if q0w < -127 { q0w = -127; }
    Out_q32[obase4 + lx] = ((q0x & 255) as u32) | (((q0y & 255) as u32) << 8) | (((q0z & 255) as u32) << 16) | (((q0w & 255) as u32) << 24);
    if (lx & 7) == 0 { Out_sc32[b * 256 + s * 64 + (lx >> 3)] = am0 * 0.00787401575; }

    let nw1: Vec4 = Norm_w[n_off4 + s * 512 + 256 + lx];
    let v1x: f32 = x1.x * inv * nw1.x; let v1y: f32 = x1.y * inv * nw1.y;
    let v1z: f32 = x1.z * inv * nw1.z; let v1w: f32 = x1.w * inv * nw1.w;
    Out_xn[obase4 + 256 + lx] = vec4(v1x, v1y, v1z, v1w);
    var am1: f32 = abs(v1x);
    let t1y: f32 = abs(v1y); if t1y > am1 { am1 = t1y; }
    let t1z: f32 = abs(v1z); if t1z > am1 { am1 = t1z; }
    let t1w: f32 = abs(v1w); if t1w > am1 { am1 = t1w; }
    let a14: f32 = gpu_shfl_xor(am1, 4); if a14 > am1 { am1 = a14; }
    let a12: f32 = gpu_shfl_xor(am1, 2); if a12 > am1 { am1 = a12; }
    let a11: f32 = gpu_shfl_xor(am1, 1); if a11 > am1 { am1 = a11; }
    let inv_d1: f32 = if am1 > 1.0e-12 { 127.0 / am1 } else { 0.0 };
    var q1x: i32 = floor(v1x * inv_d1 + 0.5) as i32; if q1x > 127 { q1x = 127; } if q1x < -127 { q1x = -127; }
    var q1y: i32 = floor(v1y * inv_d1 + 0.5) as i32; if q1y > 127 { q1y = 127; } if q1y < -127 { q1y = -127; }
    var q1z: i32 = floor(v1z * inv_d1 + 0.5) as i32; if q1z > 127 { q1z = 127; } if q1z < -127 { q1z = -127; }
    var q1w: i32 = floor(v1w * inv_d1 + 0.5) as i32; if q1w > 127 { q1w = 127; } if q1w < -127 { q1w = -127; }
    Out_q32[obase4 + 256 + lx] = ((q1x & 255) as u32) | (((q1y & 255) as u32) << 8) | (((q1z & 255) as u32) << 16) | (((q1w & 255) as u32) << 24);
    if (lx & 7) == 0 { Out_sc32[b * 256 + s * 64 + 32 + (lx >> 3)] = am1 * 0.00787401575; }
}

// =========================================================================
// 7b. Offset-Aware HC RMSNorm + Q8_32 Quant ONLY (for Layer 0 Emb init + Layer 1 post-PLE!)
//     mode==0: broadcast Emb[b*512..] -> Res_hc[(res_off+b)*2048 + s*512..] + RMSNorm+Q8_32
//     mode==1: RMSNorm+Q8_32 existing Res_hc[(res_off+b)*2048 + s*512..]
//     Dispatch: (4, n_tok, 1), wg=(256, 1, 1)
// =========================================================================
fn basalt_cu_pf_hc_norm_q32(
    Emb: const Vec4[:],       // [n_tok * 512] (used when mode==0)
    Norm_w: const Vec4[:],    // [total_norms * 2048]
    cfg: const u32[:],        // [n_tok, res_off, norm_off_f32, mode]
    Res_hc: distinct Vec4[:], // [B_big * 2048]
    Out_xn: distinct Vec4[:], // [n_tok * 2048]
    Out_q32: distinct u32[:], // [n_tok * 2048]
    Out_sc32: distinct f32[:] // [n_tok * 256]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let s: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    if b >= cfg[0] { return; }
    let rbase4: u32 = (cfg[1] + b) * 2048 + s * 512;
    let n_off4: u32 = cfg[2] >> 2;
    let mode: u32 = cfg[3];
    let obase4: u32 = b * 2048 + s * 512;

    var x0: Vec4 = vec4_splat(0.0);
    var x1: Vec4 = vec4_splat(0.0);
    if mode == 0 {
        x0 = Emb[b * 512 + lx];
        x1 = Emb[b * 512 + 256 + lx];
        Res_hc[rbase4 + lx] = x0;
        Res_hc[rbase4 + 256 + lx] = x1;
    } else {
        x0 = Res_hc[rbase4 + lx];
        x1 = Res_hc[rbase4 + 256 + lx];
    }

    var sWarp: f32[8] = [0.0; 8];
    let sq: f32 = x0.x*x0.x + x0.y*x0.y + x0.z*x0.z + x0.w*x0.w + x1.x*x1.x + x1.y*x1.y + x1.z*x1.z + x1.w*x1.w;
    let wsum: f32 = gpu_subgroup_add(sq);
    if (lx & 31) == 0 { sWarp[lx >> 5] = wsum; }
    gpu_barrier();
    let tot: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3] + sWarp[4] + sWarp[5] + sWarp[6] + sWarp[7];
    let inv: f32 = 1.0 / sqrt(llama_rmsnorm_denom(tot * 0.00048828125, 0.000001));

    let nw0: Vec4 = Norm_w[n_off4 + s * 512 + lx];
    let v0x: f32 = x0.x * inv * nw0.x; let v0y: f32 = x0.y * inv * nw0.y;
    let v0z: f32 = x0.z * inv * nw0.z; let v0w: f32 = x0.w * inv * nw0.w;
    Out_xn[obase4 + lx] = vec4(v0x, v0y, v0z, v0w);
    var am0: f32 = abs(v0x);
    let t0y: f32 = abs(v0y); if t0y > am0 { am0 = t0y; }
    let t0z: f32 = abs(v0z); if t0z > am0 { am0 = t0z; }
    let t0w: f32 = abs(v0w); if t0w > am0 { am0 = t0w; }
    let a04: f32 = gpu_shfl_xor(am0, 4); if a04 > am0 { am0 = a04; }
    let a02: f32 = gpu_shfl_xor(am0, 2); if a02 > am0 { am0 = a02; }
    let a01: f32 = gpu_shfl_xor(am0, 1); if a01 > am0 { am0 = a01; }
    let inv_d0: f32 = if am0 > 1.0e-12 { 127.0 / am0 } else { 0.0 };
    var q0x: i32 = floor(v0x * inv_d0 + 0.5) as i32; if q0x > 127 { q0x = 127; } if q0x < -127 { q0x = -127; }
    var q0y: i32 = floor(v0y * inv_d0 + 0.5) as i32; if q0y > 127 { q0y = 127; } if q0y < -127 { q0y = -127; }
    var q0z: i32 = floor(v0z * inv_d0 + 0.5) as i32; if q0z > 127 { q0z = 127; } if q0z < -127 { q0z = -127; }
    var q0w: i32 = floor(v0w * inv_d0 + 0.5) as i32; if q0w > 127 { q0w = 127; } if q0w < -127 { q0w = -127; }
    Out_q32[obase4 + lx] = ((q0x & 255) as u32) | (((q0y & 255) as u32) << 8) | (((q0z & 255) as u32) << 16) | (((q0w & 255) as u32) << 24);
    if (lx & 7) == 0 { Out_sc32[b * 256 + s * 64 + (lx >> 3)] = am0 * 0.00787401575; }

    let nw1: Vec4 = Norm_w[n_off4 + s * 512 + 256 + lx];
    let v1x: f32 = x1.x * inv * nw1.x; let v1y: f32 = x1.y * inv * nw1.y;
    let v1z: f32 = x1.z * inv * nw1.z; let v1w: f32 = x1.w * inv * nw1.w;
    Out_xn[obase4 + 256 + lx] = vec4(v1x, v1y, v1z, v1w);
    var am1: f32 = abs(v1x);
    let t1y: f32 = abs(v1y); if t1y > am1 { am1 = t1y; }
    let t1z: f32 = abs(v1z); if t1z > am1 { am1 = t1z; }
    let t1w: f32 = abs(v1w); if t1w > am1 { am1 = t1w; }
    let a14: f32 = gpu_shfl_xor(am1, 4); if a14 > am1 { am1 = a14; }
    let a12: f32 = gpu_shfl_xor(am1, 2); if a12 > am1 { am1 = a12; }
    let a11: f32 = gpu_shfl_xor(am1, 1); if a11 > am1 { am1 = a11; }
    let inv_d1: f32 = if am1 > 1.0e-12 { 127.0 / am1 } else { 0.0 };
    var q1x: i32 = floor(v1x * inv_d1 + 0.5) as i32; if q1x > 127 { q1x = 127; } if q1x < -127 { q1x = -127; }
    var q1y: i32 = floor(v1y * inv_d1 + 0.5) as i32; if q1y > 127 { q1y = 127; } if q1y < -127 { q1y = -127; }
    var q1z: i32 = floor(v1z * inv_d1 + 0.5) as i32; if q1z > 127 { q1z = 127; } if q1z < -127 { q1z = -127; }
    var q1w: i32 = floor(v1w * inv_d1 + 0.5) as i32; if q1w > 127 { q1w = 127; } if q1w < -127 { q1w = -127; }
    Out_q32[obase4 + 256 + lx] = ((q1x & 255) as u32) | (((q1y & 255) as u32) << 8) | (((q1z & 255) as u32) << 16) | (((q1w & 255) as u32) << 24);
    if (lx & 7) == 0 { Out_sc32[b * 256 + s * 64 + 32 + (lx >> 3)] = am1 * 0.00787401575; }
}

// =========================================================================
// 7c. Offset-Aware Hardware FP32 -> NVFP4 Superblock Quantizer (K=2048 -> 32 sb/row)
//     Dispatch: (32, n_tok, 1), wg=(32, 1, 1)
// =========================================================================
fn basalt_cu_pf_quant_nvfp4(
    X_f32: const f32[:],      // [n_tok * 2048]
    cfg: const u32[:],        // [n_tok, dst_tok_off]
    X_nv: distinct u32[:]     // [B_big * 288]
) {
    gpu_workgroup(32, 1, 1);
    let lx: u32 = gpu_lx();
    let sb: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    if b >= cfg[0] { return; }

    let sub: u32 = lx >> 3;
    let t: u32 = lx & 7;
    let xbase: u32 = (b * 32 + sb) * 64 + sub * 16 + t;
    let v0: f32 = X_f32[xbase];
    let v1: f32 = X_f32[xbase + 8];
    let a0: f32 = abs(v0);
    let a1: f32 = abs(v1);
    var am: f32 = if a0 > a1 { a0 } else { a1 };
    let m4: f32 = gpu_shfl_xor(am, 4); if m4 > am { am = m4; }
    let m2: f32 = gpu_shfl_xor(am, 2); if m2 > am { am = m2; }
    let m1: f32 = gpu_shfl_xor(am, 1); if m1 > am { am = m1; }

    let su: u32 = gpu_f32_to_ue4m3(am * 0.16666667);
    let sf: f32 = gpu_ue4m3_to_f32(su);
    let inv: f32 = if sf > 1.0e-12 { 1.0 / sf } else { 0.0 };
    let my_b: u32 = gpu_f32x2_to_e2m1x2(v1 * inv, v0 * inv);
    let b1: u32 = gpu_shfl_xor(my_b, 1);
    let b01: u32 = my_b | (b1 << 8);
    let b23: u32 = gpu_shfl_xor(b01, 2);
    let qword: u32 = b01 | (b23 << 16);

    let su0: u32 = gpu_shfl_idx(su, 0);
    let su1: u32 = gpu_shfl_idx(su, 8);
    let su2: u32 = gpu_shfl_idx(su, 16);
    let su3: u32 = gpu_shfl_idx(su, 24);

    let obase: u32 = ((cfg[1] + b) * 32 + sb) * 9;
    if lx == 0 {
        X_nv[obase] = su0 | (su1 << 8) | (su2 << 16) | (su3 << 24);
    }
    if (t & 3) == 0 {
        X_nv[obase + 1 + sub * 2 + (t >> 2)] = qword;
    }
}

// =========================================================================
// 7d. Offset-Aware Router Top-8 Softmax (writes into Top_ids_big[tok_off + b])
//     Dispatch: (n_tok, 1, 1), wg=(32, 1, 1)
// =========================================================================
fn basalt_cu_pf_router_top8(
    Logits: const f32[:],      // [n_tok * 256]
    SlotMap: const u32[:],     // [L * 256]
    RdCfg: const f32[:],       // [lam, tskip]
    cfg: const u32[:],         // [n_tok, tok_off, layer]
    Top_ids: distinct u32[:],  // [B_big * 8]
    Top_w: distinct f32[:]     // [B_big * 8]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let b: u32 = gpu_wg_x() * 4 + wy;
    if b >= cfg[0] { return; }
    let tok_abs: u32 = cfg[1] + b;
    let l: u32 = cfg[2];
    let lam: f32 = RdCfg[0];
    let tskip: f32 = RdCfg[1];

    let lb: u32 = b * 256 + lane;
    let sb: u32 = l * 256 + lane;
    let r0: f32 = Logits[lb + 0];   let c0: u32 = if (SlotMap[sb + 0] >> 16) >= 4 { 1 } else { 0 };
    let r1: f32 = Logits[lb + 32];  let c1: u32 = if (SlotMap[sb + 32] >> 16) >= 4 { 1 } else { 0 };
    let r2: f32 = Logits[lb + 64];  let c2: u32 = if (SlotMap[sb + 64] >> 16) >= 4 { 1 } else { 0 };
    let r3: f32 = Logits[lb + 96];  let c3: u32 = if (SlotMap[sb + 96] >> 16) >= 4 { 1 } else { 0 };
    let r4: f32 = Logits[lb + 128]; let c4: u32 = if (SlotMap[sb + 128] >> 16) >= 4 { 1 } else { 0 };
    let r5: f32 = Logits[lb + 160]; let c5: u32 = if (SlotMap[sb + 160] >> 16) >= 4 { 1 } else { 0 };
    let r6: f32 = Logits[lb + 192]; let c6: u32 = if (SlotMap[sb + 192] >> 16) >= 4 { 1 } else { 0 };
    let r7: f32 = Logits[lb + 224]; let c7: u32 = if (SlotMap[sb + 224] >> 16) >= 4 { 1 } else { 0 };

    var s0: f32 = if c0 == 0 { r0 + lam } else { r0 };
    var s1: f32 = if c1 == 0 { r1 + lam } else { r1 };
    var s2: f32 = if c2 == 0 { r2 + lam } else { r2 };
    var s3: f32 = if c3 == 0 { r3 + lam } else { r3 };
    var s4: f32 = if c4 == 0 { r4 + lam } else { r4 };
    var s5: f32 = if c5 == 0 { r5 + lam } else { r5 };
    var s6: f32 = if c6 == 0 { r6 + lam } else { r6 };
    var s7: f32 = if c7 == 0 { r7 + lam } else { r7 };

    var lmx: f32 = r0;
    if r1 > lmx { lmx = r1; } if r2 > lmx { lmx = r2; } if r3 > lmx { lmx = r3; }
    if r4 > lmx { lmx = r4; } if r5 > lmx { lmx = r5; } if r6 > lmx { lmx = r6; } if r7 > lmx { lmx = r7; }
    let mx: f32 = gpu_subgroup_max(lmx);
    let e0: f32 = exp(r0 - mx); let e1: f32 = exp(r1 - mx); let e2: f32 = exp(r2 - mx); let e3: f32 = exp(r3 - mx);
    let e4: f32 = exp(r4 - mx); let e5: f32 = exp(r5 - mx); let e6: f32 = exp(r6 - mx); let e7: f32 = exp(r7 - mx);
    let inv: f32 = 1.0 / gpu_subgroup_add(e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7);
    let p0: f32 = e0 * inv; let p1: f32 = e1 * inv; let p2: f32 = e2 * inv; let p3: f32 = e3 * inv;
    let p4: f32 = e4 * inv; let p5: f32 = e5 * inv; let p6: f32 = e6 * inv; let p7: f32 = e7 * inv;

    var sId: u32[32] = [256; 32];
    var sTw: f32[32] = [0.0; 32];
    let sb_w: u32 = wy * 8;
    var w0: f32 = 0.0;
    var top_sum: f32 = 0.0;
    for k in 0..8 {
        var lv: f32 = s0; var lj: u32 = 0;
        if s1 > lv { lv = s1; lj = 1; } if s2 > lv { lv = s2; lj = 2; } if s3 > lv { lv = s3; lj = 3; }
        if s4 > lv { lv = s4; lj = 4; } if s5 > lv { lv = s5; lj = 5; } if s6 > lv { lv = s6; lj = 6; } if s7 > lv { lv = s7; lj = 7; }
        let wm: f32 = gpu_subgroup_max(lv);
        let my_key: f32 = if lv == wm { (256 - (lane + lj * 32)) as f32 } else { 0.0 };
        let bi: u32 = 256 - (gpu_subgroup_max(my_key) as u32);
        let win_lane: u32 = bi & 31;
        let win_j: u32 = bi >> 5;
        var wp: f32 = 0.0; var wc: f32 = 0.0;
        if lane == win_lane {
            if win_j == 0 { wp = p0; wc = c0 as f32; s0 = -1.0e30; }
            else if win_j == 1 { wp = p1; wc = c1 as f32; s1 = -1.0e30; }
            else if win_j == 2 { wp = p2; wc = c2 as f32; s2 = -1.0e30; }
            else if win_j == 3 { wp = p3; wc = c3 as f32; s3 = -1.0e30; }
            else if win_j == 4 { wp = p4; wc = c4 as f32; s4 = -1.0e30; }
            else if win_j == 5 { wp = p5; wc = c5 as f32; s5 = -1.0e30; }
            else if win_j == 6 { wp = p6; wc = c6 as f32; s6 = -1.0e30; }
            else { wp = p7; wc = c7 as f32; s7 = -1.0e30; }
        }
        let prob: f32 = gpu_subgroup_add(wp);
        let ic: f32 = gpu_subgroup_add(wc);
        if lane == 0 {
            if k == 0 { w0 = prob; }
            if tskip > 0.0 && k >= 2 && ic > 0.5 && prob < tskip * w0 {
                sId[sb_w + (k as u32)] = 256; sTw[sb_w + (k as u32)] = 0.0;
            } else {
                sId[sb_w + (k as u32)] = bi; sTw[sb_w + (k as u32)] = prob; top_sum = top_sum + prob;
            }
        }
    }
    if lane == 0 {
        let inv_t: f32 = if top_sum > 1.0e-12 { 1.0 / top_sum } else { 0.125 };
        for k in 0..8 {
            Top_ids[tok_abs * 8 + (k as u32)] = sId[sb_w + (k as u32)];
            Top_w[tok_abs * 8 + (k as u32)] = sTw[sb_w + (k as u32)] * inv_t;
        }
    }
}

// =========================================================================
// 8a. 1-Pass Full-Batch B_big MoE Planner Step 1: Count per-expert routed pairs
//     Dispatch: ((B_big * 8 + 255) / 256, 1, 1), wg=(256, 1, 1)
// =========================================================================
fn basalt_cu_pf_moe_count(
    Top_ids: const u32[:],   // [B_big * 8]
    cfg: const u32[:],       // [total_ts (B_big * 8), layer]
    ExpCnt: distinct u32[:], // [256] (zeroed before launch!)
    HitCnt: distinct u32[:]  // [L * 256] (accumulated for Belady prefill prewarm!)
) {
    gpu_workgroup(256, 1, 1);
    let idx: u32 = gpu_wg_x() * 256 + gpu_lx();
    if idx >= cfg[0] { return; }
    let eid: u32 = Top_ids[idx];
    if eid < 256 {
        let _ = gpu_atomic_add_u32(ExpCnt, eid, 1);
        let _ = gpu_atomic_add_u32(HitCnt, cfg[1] * 256 + eid, 1);
    }
}

// =========================================================================
// 8b. 1-Pass Full-Batch B_big MoE Planner Step 2: Prefix sum + Hot BN=32 tiles + Cold metadata!
//     Dispatch: (1, 1, 1), wg=(256, 1, 1)
// =========================================================================
fn basalt_cu_pf_moe_build(
    ExpCnt: const u32[:],      // [256]
    SlotMap: const u32[:],     // [L * 256]
    cfg: const u32[:],         // [layer, host_bank_cap]
    ExpOff: distinct u32[:],   // [256]
    ExpCur: distinct u32[:],   // [256]
    HotEid: distinct u32[:],   // [max_tiles]
    HotOff: distinct u32[:],   // [max_tiles]
    HotCnt: distinct u32[:],   // [max_tiles]
    HotMeta: distinct u32[:],  // [2]: [n_hot_tiles, n_cold_exps]
    ColdInfo: distinct u32[:]  // [256 * 4]: [eid, h_idx, off, cnt]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let l: u32 = cfg[0];
    let hcap: u32 = cfg[1];

    var sCnt: u32[256] = [0; 256];
    var sHT: u32[256]  = [0; 256];
    var sCE: u32[256]  = [0; 256];
    var sOff: u32[256] = [0; 256];
    var sHOff: u32[256] = [0; 256];
    var sCOff: u32[256] = [0; 256];

    let c: u32 = ExpCnt[lx];
    let sm: u32 = SlotMap[l * 256 + lx];
    let bank: u32 = sm >> 16;
    let is_cold: bool = bank >= 4;
    sCnt[lx] = c;
    sHT[lx] = if c > 0 && !is_cold { (c + 127) >> 7 } else { 0 };
    sCE[lx] = if c > 0 && is_cold { 1 } else { 0 };
    gpu_barrier();

    if lx == 0 {
        var o: u32 = 0; var ho: u32 = 0; var co: u32 = 0;
        for i in 0..256 {
            sOff[i] = o;   o  = o  + sCnt[i];
            sHOff[i] = ho; ho = ho + sHT[i];
            sCOff[i] = co; co = co + sCE[i];
        }
        HotMeta[0] = ho;
        HotMeta[1] = co;
    }
    gpu_barrier();

    let off: u32 = sOff[lx];
    ExpOff[lx] = off;
    ExpCur[lx] = off;

    let nt: u32 = sHT[lx];
    if nt > 0 {
        let h0: u32 = sHOff[lx];
        var t: u32 = 0;
        while t < nt {
            let rem: u32 = c - t * 128;
            HotEid[h0 + t] = lx;
            HotOff[h0 + t] = off + t * 128;
            HotCnt[h0 + t] = if rem > 128 { 128 } else { rem };
            t = t + 1;
        }
    }
    if sCE[lx] != 0 {
        let ci: u32 = sCOff[lx];
        let lslot: u32 = sm & 65535;
        let h_idx: u32 = if bank == 4 { lslot } else if bank == 5 { hcap + lslot } else { (bank << 16) | lslot };
        ColdInfo[ci * 4 + 0] = lx;
        ColdInfo[ci * 4 + 1] = h_idx;
        ColdInfo[ci * 4 + 2] = off;
        ColdInfo[ci * 4 + 3] = c;
    }
}

// =========================================================================
// 8c. 1-Pass Full-Batch B_big MoE Planner Step 3: Scatter (tok, top_w) contiguously by expert!
//     Dispatch: ((B_big * 8 + 255) / 256, 1, 1), wg=(256, 1, 1)
// =========================================================================
fn basalt_cu_pf_moe_scatter(
    Top_ids: const u32[:],     // [B_big * 8]
    Top_w: const f32[:],       // [B_big * 8]
    cfg: const u32[:],         // [total_ts (B_big * 8)]
    ExpCur: distinct u32[:],   // [256]
    SortedTok: distinct u32[:],// [B_big * 8]
    SortedW: distinct f32[:]   // [B_big * 8]
) {
    gpu_workgroup(256, 1, 1);
    let ts: u32 = gpu_wg_x() * 256 + gpu_lx();
    if ts >= cfg[0] { return; }
    let eid: u32 = Top_ids[ts];
    if eid < 256 {
        let dst: u32 = gpu_atomic_add_u32(ExpCur, eid, 1);
        SortedTok[dst] = ts >> 3;
        SortedW[dst] = Top_w[ts];
    }
}

// =========================================================================
// 9. Native Blackwell OMMA.SF.16864 Grouped FP4 Prefill Gate + Up + Fused SiLU -> Mid_nv!
//    Tile: BM=64 rows (4 M-warps x 16 rows) x BN=128 tokens (2 N-warps x 64 tokens) -> 3.4x LESS weight DRAM!
//    100% coalesced 128-bit UVec4 loads for BOTH sX (18 KB) and sW (9 KB), zero int division,
//    reuses sW for sSc in epilogue (27.5 KB total SMEM), early-skips wn==1 when cnt<=64!
//    Dispatch: (8, n_tiles, 1), wg=(256, 1, 1)
// =========================================================================
// =========================================================================
// 9. Native Blackwell OMMA.SF.16864 Grouped FP4 Prefill Gate+Up + Fused SwiGLU -> NVFP4!
//    Reshaped A=Tokens (128 toks) x B=Weights (64 Gate + 64 Up = 128 rows), K=256 tiles!
//    <=128 regs (2 blocks/SM = 16 warps/SM!), 0 spills, bank-free ldmatrix.x4,
//    branchless scale loads, balanced 256-thread v8 loader, 0-transpose NVFP4 epilogue!
//    Dispatch: (8, n_tiles, 1), wg=(256, 1, 1)
// =========================================================================
fn basalt_cu_pf_moe_fp4_gu(
    Cur_nv: const UVec4[:],    // [B_big * 72] (288 u32 = 72 UVec4)
    SortedTok: const u32[:],   // [B_big * 8]
    TileEid: const u32[:],     // [n_tiles]
    TileOff: const u32[:],     // [n_tiles]
    TileCnt: const u32[:],     // [n_tiles]
    TileMeta: const u32[:],    // [n_tiles_live]
    SlotMap: const u32[:],     // [L * 256] (mode 0) or [256] (mode 1)
    ExpBank: const UVec4[:],   // b_exp0 (mode 0) or b_exp_dma (mode 1)
    cfg: const u32[:],         // [layer_off (l*256 or 0), blob_v4, up_off_v4, tail_off_v4]
    Mid_nv: distinct u32[:]    // [B_big * 8 * 72]
) {
    gpu_workgroup(256, 1, 1);
    let tile_id: u32 = gpu_wg_y();
    if tile_id >= TileMeta[0] { return; }

    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;   // 0..7
    let wm: u32 = wy >> 2;   // 0..1 (2 token-warps x 64 tokens = 128 tokens)
    let wn: u32 = wy & 3;    // 0..3 (4 channel-warps x 16 Gate + 16 Up = 64 ch)
    let lane: u32 = lx & 31;
    let gid: u32 = lane >> 2;
    let tid: u32 = lane & 3;

    let toff: u32 = TileOff[tile_id];
    let cnt: u32 = TileCnt[tile_id];
    let eid: u32 = TileEid[tile_id];
    let lslot: u32 = SlotMap[cfg[0] + eid] & 65535;
    let blob_v4: u32 = cfg[1];
    let up_off_v4: u32 = cfg[2];
    let tail_off_v4: u32 = cfg[3];
    let ebase_v4: u32 = lslot * blob_v4;

    let sb_out: u32 = gpu_wg_x(); // 0..7
    let g_base0: u32 = ebase_v4 + sb_out * 64 * 72;
    let u_base0: u32 = g_base0 + up_off_v4;
    let tail: UVec4 = ExpBank[ebase_v4 + tail_off_v4];
    let sg: f32 = uintBitsToFloat(tail.x);
    let su: f32 = uintBitsToFloat(tail.y);

    var sTok: u32[128] = [0; 128];
    var sX: u32[4608] = [0; 4608]; // [0..4095]: 128 toks x 32 u32 swizzled codes; [4096..4607]: 128 toks x 4 u32 scales
    var sW: u32[4608] = [0; 4608]; // [0..4095]: 64 Gate + 64 Up x 32 u32 swizzled codes; [4096..4607]: 128 rows x 4 u32 scales
    if lx < 128 {
        sTok[lx] = if lx < cnt { SortedTok[toff + lx] } else { SortedTok[toff] };
    }
    gpu_barrier();

    // Branchless coalesced UVec4 -> swizzled-codes + scales unpack indices (32 rows x 8 threads/row)
    let tr: u32 = lx >> 3; // 0..31
    let tc: u32 = lx & 7;  // 0..7
    let rb0: u32 = tr * 32;
    let sw0: u32 = (tr & 7) << 2;
    let sb0: u32 = 4096 + tr * 4;
    let d0: u32 = if tc==0 { sb0 } else if tc==1 { rb0+(3^sw0) } else if tc==2 { rb0+(7^sw0) } else if tc==3 { rb0+(10^sw0) } else if tc==4 { rb0+(14^sw0) } else if tc==5 { rb0+(17^sw0) } else if tc==6 { rb0+(21^sw0) } else { rb0+(24^sw0) };
    let d1: u32 = if tc==0 { rb0+(0^sw0) } else if tc==1 { rb0+(4^sw0) } else if tc==2 { sb0+1 } else if tc==3 { rb0+(11^sw0) } else if tc==4 { rb0+(15^sw0) } else if tc==5 { rb0+(18^sw0) } else if tc==6 { rb0+(22^sw0) } else { rb0+(25^sw0) };
    let d2: u32 = if tc==0 { rb0+(1^sw0) } else if tc==1 { rb0+(5^sw0) } else if tc==2 { rb0+(8^sw0) } else if tc==3 { rb0+(12^sw0) } else if tc==4 { sb0+2 } else if tc==5 { rb0+(19^sw0) } else if tc==6 { rb0+(23^sw0) } else { rb0+(26^sw0) };
    let d3: u32 = if tc==0 { rb0+(2^sw0) } else if tc==1 { rb0+(6^sw0) } else if tc==2 { rb0+(9^sw0) } else if tc==3 { rb0+(13^sw0) } else if tc==4 { rb0+(16^sw0) } else if tc==5 { rb0+(20^sw0) } else if tc==6 { sb0+3 } else { rb0+(27^sw0) };
    let st0: u32 = if tc == 0 { 128 } else { 1024 };
    let st1: u32 = if tc == 2 { 128 } else { 1024 };
    let st2: u32 = if tc == 4 { 128 } else { 1024 };
    let st3: u32 = if tc == 6 { 128 } else { 1024 };

    let xtk0: u32 = sTok[tr] * 72 + tc;
    let xtk1: u32 = sTok[tr + 32] * 72 + tc;
    let xtk2: u32 = sTok[tr + 64] * 72 + tc;
    let xtk3: u32 = sTok[tr + 96] * 72 + tc;
    // Balanced 256-thread v8 loader: lx<128 loads X[lx], lx>=128 loads W[lx-128]!
    let r8: u32 = lx & 127;
    let d8_off: u32 = r8 * 32 + (28 ^ ((r8 & 7) << 2));
    let v8_src: u32 = if lx < 128 {
        sTok[r8] * 72 + 8
    } else if r8 < 64 {
        g_base0 + r8 * 72 + 8
    } else {
        u_base0 + (r8 - 64) * 72 + 8
    };

    // Precomputed ldmatrix.x4 lane indices (0 bank conflicts!)
    let la_row: u32 = lane & 15;
    let la_col: u32 = ((lane >> 4) & 1) << 2;
    let la_sw: u32  = (la_row & 7) << 2;
    let xa_base: u32 = (wm * 64 + la_row) * 32;
    let lb_row: u32 = (lane & 7) + (((lane >> 4) & 1) << 3);
    let lb_col: u32 = ((lane >> 3) & 1) << 2;
    let lb_sw: u32  = (lb_row & 7) << 2;
    let wg_base: u32 = (wn * 16 + lb_row) * 32;
    let wu_base: u32 = (64 + wn * 16 + lb_row) * 32;

    let xs_row0: u32 = 4096 + (wm * 64 + gid) * 4;
    let ws_g0: u32   = 4096 + (wn * 16 + gid) * 4;
    let ws_g1: u32   = ws_g0 + 32;
    let ws_u0: u32   = 4096 + (64 + wn * 16 + gid) * 4;
    let ws_u1: u32   = ws_u0 + 32;
    let wm_act: bool = (wm == 0) || (cnt > 64);

    // 4 M-tiles (64 toks) x 2 N-tiles (16 ch) for Gate (32 regs) + Up (32 regs) = 64 regs!
    var g00_0: f32 = 0.0; var g00_1: f32 = 0.0; var g00_2: f32 = 0.0; var g00_3: f32 = 0.0;
    var g01_0: f32 = 0.0; var g01_1: f32 = 0.0; var g01_2: f32 = 0.0; var g01_3: f32 = 0.0;
    var g10_0: f32 = 0.0; var g10_1: f32 = 0.0; var g10_2: f32 = 0.0; var g10_3: f32 = 0.0;
    var g11_0: f32 = 0.0; var g11_1: f32 = 0.0; var g11_2: f32 = 0.0; var g11_3: f32 = 0.0;
    var g20_0: f32 = 0.0; var g20_1: f32 = 0.0; var g20_2: f32 = 0.0; var g20_3: f32 = 0.0;
    var g21_0: f32 = 0.0; var g21_1: f32 = 0.0; var g21_2: f32 = 0.0; var g21_3: f32 = 0.0;
    var g30_0: f32 = 0.0; var g30_1: f32 = 0.0; var g30_2: f32 = 0.0; var g30_3: f32 = 0.0;
    var g31_0: f32 = 0.0; var g31_1: f32 = 0.0; var g31_2: f32 = 0.0; var g31_3: f32 = 0.0;
    var u00_0: f32 = 0.0; var u00_1: f32 = 0.0; var u00_2: f32 = 0.0; var u00_3: f32 = 0.0;
    var u01_0: f32 = 0.0; var u01_1: f32 = 0.0; var u01_2: f32 = 0.0; var u01_3: f32 = 0.0;
    var u10_0: f32 = 0.0; var u10_1: f32 = 0.0; var u10_2: f32 = 0.0; var u10_3: f32 = 0.0;
    var u11_0: f32 = 0.0; var u11_1: f32 = 0.0; var u11_2: f32 = 0.0; var u11_3: f32 = 0.0;
    var u20_0: f32 = 0.0; var u20_1: f32 = 0.0; var u20_2: f32 = 0.0; var u20_3: f32 = 0.0;
    var u21_0: f32 = 0.0; var u21_1: f32 = 0.0; var u21_2: f32 = 0.0; var u21_3: f32 = 0.0;
    var u30_0: f32 = 0.0; var u30_1: f32 = 0.0; var u30_2: f32 = 0.0; var u30_3: f32 = 0.0;
    var u31_0: f32 = 0.0; var u31_1: f32 = 0.0; var u31_2: f32 = 0.0; var u31_3: f32 = 0.0;

    // 8 iterations of K=256 (4 superblocks/iter) — <=128 regs (2 blocks/SM = 16 warps/SM!)
    var kt: u32 = 0;
    while kt < 8 {
        let kv4: u32 = kt * 9;
        let vx0: UVec4 = Cur_nv[xtk0 + kv4];
        let vx1: UVec4 = Cur_nv[xtk1 + kv4];
        sX[d0] = vx0.x; sX[d1] = vx0.y; sX[d2] = vx0.z; sX[d3] = vx0.w;
        sX[d0 + st0] = vx1.x; sX[d1 + st1] = vx1.y; sX[d2 + st2] = vx1.z; sX[d3 + st3] = vx1.w;
        if cnt > 64 {
            let vx2: UVec4 = Cur_nv[xtk2 + kv4];
            let vx3: UVec4 = Cur_nv[xtk3 + kv4];
            sX[d0 + st0 * 2] = vx2.x; sX[d1 + st1 * 2] = vx2.y; sX[d2 + st2 * 2] = vx2.z; sX[d3 + st3 * 2] = vx2.w;
            sX[d0 + st0 * 3] = vx3.x; sX[d1 + st1 * 3] = vx3.y; sX[d2 + st2 * 3] = vx3.z; sX[d3 + st3 * 3] = vx3.w;
        }
        let vw0: UVec4 = ExpBank[g_base0 + tr * 72 + kv4 + tc];
        let vw1: UVec4 = ExpBank[g_base0 + (tr + 32) * 72 + kv4 + tc];
        let vw2: UVec4 = ExpBank[u_base0 + tr * 72 + kv4 + tc];
        let vw3: UVec4 = ExpBank[u_base0 + (tr + 32) * 72 + kv4 + tc];
        sW[d0] = vw0.x; sW[d1] = vw0.y; sW[d2] = vw0.z; sW[d3] = vw0.w;
        sW[d0 + st0] = vw1.x; sW[d1 + st1] = vw1.y; sW[d2 + st2] = vw1.z; sW[d3 + st3] = vw1.w;
        sW[d0 + st0 * 2] = vw2.x; sW[d1 + st1 * 2] = vw2.y; sW[d2 + st2 * 2] = vw2.z; sW[d3 + st3 * 2] = vw2.w;
        sW[d0 + st0 * 3] = vw3.x; sW[d1 + st1 * 3] = vw3.y; sW[d2 + st2 * 3] = vw3.z; sW[d3 + st3 * 3] = vw3.w;
        if lx < 128 {
            let v8: UVec4 = Cur_nv[v8_src + kv4];
            sX[d8_off] = v8.x; sX[d8_off + 1] = v8.y; sX[d8_off + 2] = v8.z; sX[d8_off + 3] = v8.w;
        } else {
            let v8: UVec4 = ExpBank[v8_src + kv4];
            sW[d8_off] = v8.x; sW[d8_off + 1] = v8.y; sW[d8_off + 2] = v8.z; sW[d8_off + 3] = v8.w;
        }
        gpu_barrier();

        if wm_act {
            for s in 0..4 {
                let su32: u32 = s as u32;
                let sb_col: u32 = su32 * 8;
                let bc: u32 = (sb_col + lb_col) ^ lb_sw;
                var bg0_0: u32 = 0; var bg0_1: u32 = 0; var bg1_0: u32 = 0; var bg1_1: u32 = 0;
                var bu0_0: u32 = 0; var bu0_1: u32 = 0; var bu1_0: u32 = 0; var bu1_1: u32 = 0;
                gpu_ldmatrix_x4(bg0_0, bg0_1, bg1_0, bg1_1, sW, wg_base + bc);
                gpu_ldmatrix_x4(bu0_0, bu0_1, bu1_0, bu1_1, sW, wu_base + bc);
                let sbg0: u32 = if tid == 0 { sW[ws_g0 + su32] } else { 0 };
                let sbg1: u32 = if tid == 0 { sW[ws_g1 + su32] } else { 0 };
                let sbu0: u32 = if tid == 0 { sW[ws_u0 + su32] } else { 0 };
                let sbu1: u32 = if tid == 0 { sW[ws_u1 + su32] } else { 0 };

                let ac: u32 = (sb_col + la_col) ^ la_sw;
                var a0: u32 = 0; var a1: u32 = 0; var a2: u32 = 0; var a3: u32 = 0;

                gpu_ldmatrix_x4(a0, a1, a2, a3, sX, xa_base + ac);
                let sa0: u32 = if tid == 0 { sX[xs_row0 + su32] } else if tid == 1 { sX[xs_row0 + 32 + su32] } else { 0 };
                gpu_mma_nvfp4_16x8x64(g00_0, g00_1, g00_2, g00_3, a0, a1, a2, a3, bg0_0, bg0_1, sa0, sbg0);
                gpu_mma_nvfp4_16x8x64(g01_0, g01_1, g01_2, g01_3, a0, a1, a2, a3, bg1_0, bg1_1, sa0, sbg1);
                gpu_mma_nvfp4_16x8x64(u00_0, u00_1, u00_2, u00_3, a0, a1, a2, a3, bu0_0, bu0_1, sa0, sbu0);
                gpu_mma_nvfp4_16x8x64(u01_0, u01_1, u01_2, u01_3, a0, a1, a2, a3, bu1_0, bu1_1, sa0, sbu1);

                gpu_ldmatrix_x4(a0, a1, a2, a3, sX, xa_base + 512 + ac);
                let sa1: u32 = if tid == 0 { sX[xs_row0 + 64 + su32] } else if tid == 1 { sX[xs_row0 + 96 + su32] } else { 0 };
                gpu_mma_nvfp4_16x8x64(g10_0, g10_1, g10_2, g10_3, a0, a1, a2, a3, bg0_0, bg0_1, sa1, sbg0);
                gpu_mma_nvfp4_16x8x64(g11_0, g11_1, g11_2, g11_3, a0, a1, a2, a3, bg1_0, bg1_1, sa1, sbg1);
                gpu_mma_nvfp4_16x8x64(u10_0, u10_1, u10_2, u10_3, a0, a1, a2, a3, bu0_0, bu0_1, sa1, sbu0);
                gpu_mma_nvfp4_16x8x64(u11_0, u11_1, u11_2, u11_3, a0, a1, a2, a3, bu1_0, bu1_1, sa1, sbu1);

                gpu_ldmatrix_x4(a0, a1, a2, a3, sX, xa_base + 1024 + ac);
                let sa2: u32 = if tid == 0 { sX[xs_row0 + 128 + su32] } else if tid == 1 { sX[xs_row0 + 160 + su32] } else { 0 };
                gpu_mma_nvfp4_16x8x64(g20_0, g20_1, g20_2, g20_3, a0, a1, a2, a3, bg0_0, bg0_1, sa2, sbg0);
                gpu_mma_nvfp4_16x8x64(g21_0, g21_1, g21_2, g21_3, a0, a1, a2, a3, bg1_0, bg1_1, sa2, sbg1);
                gpu_mma_nvfp4_16x8x64(u20_0, u20_1, u20_2, u20_3, a0, a1, a2, a3, bu0_0, bu0_1, sa2, sbu0);
                gpu_mma_nvfp4_16x8x64(u21_0, u21_1, u21_2, u21_3, a0, a1, a2, a3, bu1_0, bu1_1, sa2, sbu1);

                gpu_ldmatrix_x4(a0, a1, a2, a3, sX, xa_base + 1536 + ac);
                let sa3: u32 = if tid == 0 { sX[xs_row0 + 192 + su32] } else if tid == 1 { sX[xs_row0 + 224 + su32] } else { 0 };
                gpu_mma_nvfp4_16x8x64(g30_0, g30_1, g30_2, g30_3, a0, a1, a2, a3, bg0_0, bg0_1, sa3, sbg0);
                gpu_mma_nvfp4_16x8x64(g31_0, g31_1, g31_2, g31_3, a0, a1, a2, a3, bg1_0, bg1_1, sa3, sbg1);
                gpu_mma_nvfp4_16x8x64(u30_0, u30_1, u30_2, u30_3, a0, a1, a2, a3, bu0_0, bu0_1, sa3, sbu0);
                gpu_mma_nvfp4_16x8x64(u31_0, u31_1, u31_2, u31_3, a0, a1, a2, a3, bu1_0, bu1_1, sa3, sbu1);
            }
        }
        gpu_barrier();
        kt = kt + 1;
    }

    // 4. Zero-transpose Fused SwiGLU -> NVFP4 Quant directly into Mid_nv[(toff + tok) * 72 + sb_out * 9]!
    //    Reuses dead sW[0..511] as sSc[128 * 4]!
    let q_slot_off: u32 = sb_out * 9 + 1 + wn * 2 + (tid >> 1);
    let is_qwr: bool = (tid & 1) == 0;
    if wm_act {
        for mb in 0..4 {
            let mbu: u32 = mb as u32;
            let ga0: f32 = if mbu==0 { g00_0 } else if mbu==1 { g10_0 } else if mbu==2 { g20_0 } else { g30_0 };
            let ga1: f32 = if mbu==0 { g00_1 } else if mbu==1 { g10_1 } else if mbu==2 { g20_1 } else { g30_1 };
            let ga2: f32 = if mbu==0 { g00_2 } else if mbu==1 { g10_2 } else if mbu==2 { g20_2 } else { g30_2 };
            let ga3: f32 = if mbu==0 { g00_3 } else if mbu==1 { g10_3 } else if mbu==2 { g20_3 } else { g30_3 };
            let gb0: f32 = if mbu==0 { g01_0 } else if mbu==1 { g11_0 } else if mbu==2 { g21_0 } else { g31_0 };
            let gb1: f32 = if mbu==0 { g01_1 } else if mbu==1 { g11_1 } else if mbu==2 { g21_1 } else { g31_1 };
            let gb2: f32 = if mbu==0 { g01_2 } else if mbu==1 { g11_2 } else if mbu==2 { g21_2 } else { g31_2 };
            let gb3: f32 = if mbu==0 { g01_3 } else if mbu==1 { g11_3 } else if mbu==2 { g21_3 } else { g31_3 };
            let ua0: f32 = if mbu==0 { u00_0 } else if mbu==1 { u10_0 } else if mbu==2 { u20_0 } else { u30_0 };
            let ua1: f32 = if mbu==0 { u00_1 } else if mbu==1 { u10_1 } else if mbu==2 { u20_1 } else { u30_1 };
            let ua2: f32 = if mbu==0 { u00_2 } else if mbu==1 { u10_2 } else if mbu==2 { u20_2 } else { u30_2 };
            let ua3: f32 = if mbu==0 { u00_3 } else if mbu==1 { u10_3 } else if mbu==2 { u20_3 } else { u30_3 };
            let ub0: f32 = if mbu==0 { u01_0 } else if mbu==1 { u11_0 } else if mbu==2 { u21_0 } else { u31_0 };
            let ub1: f32 = if mbu==0 { u01_1 } else if mbu==1 { u11_1 } else if mbu==2 { u21_1 } else { u31_1 };
            let ub2: f32 = if mbu==0 { u01_2 } else if mbu==1 { u11_2 } else if mbu==2 { u21_2 } else { u31_2 };
            let ub3: f32 = if mbu==0 { u01_3 } else if mbu==1 { u11_3 } else if mbu==2 { u21_3 } else { u31_3 };

            let t0: u32 = wm * 64 + mbu * 16 + gid;
            let gg0: f32 = ga0 * sg; let m0: f32 = (gg0 / (1.0 + exp(0.0 - gg0))) * (ua0 * su);
            let gg1: f32 = ga1 * sg; let m1: f32 = (gg1 / (1.0 + exp(0.0 - gg1))) * (ua1 * su);
            let gh0: f32 = gb0 * sg; let h0: f32 = (gh0 / (1.0 + exp(0.0 - gh0))) * (ub0 * su);
            let gh1: f32 = gb1 * sg; let h1: f32 = (gh1 / (1.0 + exp(0.0 - gh1))) * (ub1 * su);
            var am0: f32 = abs(m0);
            let k1: f32 = abs(m1); if k1 > am0 { am0 = k1; }
            let k2: f32 = abs(h0); if k2 > am0 { am0 = k2; }
            let k3: f32 = abs(h1); if k3 > am0 { am0 = k3; }
            let p1a: f32 = gpu_shfl_xor(am0, 1); if p1a > am0 { am0 = p1a; }
            let p2a: f32 = gpu_shfl_xor(am0, 2); if p2a > am0 { am0 = p2a; }
            let su0: u32 = gpu_f32_to_ue4m3(am0 * 0.16666667);
            let sf0: f32 = gpu_ue4m3_to_f32(su0);
            let inv0: f32 = if sf0 > 1.0e-12 { 1.0 / sf0 } else { 0.0 };
            let b00: u32 = gpu_f32x2_to_e2m1x2(h0 * inv0, m0 * inv0);
            let b01: u32 = gpu_f32x2_to_e2m1x2(h1 * inv0, m1 * inv0);
            let lo16_0: u32 = b00 | (b01 << 8);
            let hi16_0: u32 = gpu_shfl_xor(lo16_0, 1);
            let q0_w: u32 = lo16_0 | (hi16_0 << 16);
            if t0 < cnt {
                if tid == 0 { sW[t0 * 4 + wn] = su0; }
                if is_qwr { Mid_nv[(toff + t0) * 72 + q_slot_off] = q0_w; }
            }

            let t1: u32 = t0 + 8;
            let gg2: f32 = ga2 * sg; let m2: f32 = (gg2 / (1.0 + exp(0.0 - gg2))) * (ua2 * su);
            let gg3: f32 = ga3 * sg; let m3: f32 = (gg3 / (1.0 + exp(0.0 - gg3))) * (ua3 * su);
            let gh2: f32 = gb2 * sg; let h2: f32 = (gh2 / (1.0 + exp(0.0 - gh2))) * (ub2 * su);
            let gh3: f32 = gb3 * sg; let h3: f32 = (gh3 / (1.0 + exp(0.0 - gh3))) * (ub3 * su);
            var am1: f32 = abs(m2);
            let j1: f32 = abs(m3); if j1 > am1 { am1 = j1; }
            let j2: f32 = abs(h2); if j2 > am1 { am1 = j2; }
            let j3: f32 = abs(h3); if j3 > am1 { am1 = j3; }
            let p1b: f32 = gpu_shfl_xor(am1, 1); if p1b > am1 { am1 = p1b; }
            let p2b: f32 = gpu_shfl_xor(am1, 2); if p2b > am1 { am1 = p2b; }
            let su1: u32 = gpu_f32_to_ue4m3(am1 * 0.16666667);
            let sf1: f32 = gpu_ue4m3_to_f32(su1);
            let inv1: f32 = if sf1 > 1.0e-12 { 1.0 / sf1 } else { 0.0 };
            let b10: u32 = gpu_f32x2_to_e2m1x2(h2 * inv1, m2 * inv1);
            let b11: u32 = gpu_f32x2_to_e2m1x2(h3 * inv1, m3 * inv1);
            let lo16_1: u32 = b10 | (b11 << 8);
            let hi16_1: u32 = gpu_shfl_xor(lo16_1, 1);
            let q1_w: u32 = lo16_1 | (hi16_1 << 16);
            if t1 < cnt {
                if tid == 0 { sW[t1 * 4 + wn] = su1; }
                if is_qwr { Mid_nv[(toff + t1) * 72 + q_slot_off] = q1_w; }
            }
        }
    }
    gpu_barrier();
    if lx < cnt {
        Mid_nv[(toff + lx) * 72 + sb_out * 9] = sW[lx * 4] | (sW[lx * 4 + 1] << 8) | (sW[lx * 4 + 2] << 16) | (sW[lx * 4 + 3] << 24);
    }
}

// =========================================================================
// 10. Native Blackwell OMMA.SF.16864 Grouped FP4 Prefill Down + Coalesced red.v4.f32!
//     Reshaped A=Tokens (128 toks) x B=Weights (128 output rows!), K=256 (only 2 K-steps!).
//     <=128 regs (2 blocks/SM = 16 warps/SM!), 0 spills, branchless scale loads,
//     100% coalesced 32-lane/token red.v4.f32 epilogue reusing sX+sW!
//     Dispatch: (n_tiles, 16, 1), wg=(256, 1, 1)
// =========================================================================
fn basalt_cu_pf_moe_fp4_dn(
    Mid_nv: const UVec4[:],      // [B_big * 8 * 18] (72 u32 = 18 UVec4)
    SortedTok: const u32[:],     // [B_big * 8]
    SortedW: const f32[:],       // [B_big * 8]
    TileEid: const u32[:],       // [n_tiles]
    TileOff: const u32[:],       // [n_tiles]
    TileCnt: const u32[:],       // [n_tiles]
    TileMeta: const u32[:],      // [n_tiles_live]
    SlotMap: const u32[:],       // [L * 256] (mode 0) or [256] (mode 1)
    ExpBank: const UVec4[:],     // b_exp0 (mode 0) or b_exp_dma (mode 1)
    cfg: const u32[:],           // [layer_off, blob_v4, dn_off_v4, tail_off_v4]
    Blk_out_big: distinct f32[:] // [B_big * 2048]
) {
    gpu_workgroup(256, 1, 1);
    let tile_id: u32 = gpu_wg_x();
    if tile_id >= TileMeta[0] { return; }

    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;   // 0..7
    let wm: u32 = wy >> 2;   // 0..1 (2 token-warps x 64 tokens = 128 tokens)
    let wn: u32 = wy & 3;    // 0..3 (4 row-warps x 32 rows = 128 rows!)
    let lane: u32 = lx & 31;
    let gid: u32 = lane >> 2;
    let tid: u32 = lane & 3;

    let toff: u32 = TileOff[tile_id];
    let cnt: u32 = TileCnt[tile_id];
    let eid: u32 = TileEid[tile_id];
    let lslot: u32 = SlotMap[cfg[0] + eid] & 65535;
    let blob_v4: u32 = cfg[1];
    let dn_off_v4: u32 = cfg[2];
    let tail_off_v4: u32 = cfg[3];
    let ebase_v4: u32 = lslot * blob_v4;

    let rblk: u32 = gpu_wg_y(); // 0..15 (16 x 128 = 2048 rows!)
    let row0_v4: u32 = ebase_v4 + dn_off_v4 + rblk * 128 * 18;
    let sd: f32 = uintBitsToFloat(ExpBank[ebase_v4 + tail_off_v4].z);

    var sTok: u32[128] = [0; 128];
    var sWgt: f32[128] = [0.0; 128];
    var sX: u32[4608] = [0; 4608]; // K=256 codes+scales; reused in epilogue as [32 x 136]
    var sW: u32[4608] = [0; 4608]; // K=256 codes+scales; reused in epilogue as [32 x 136]
    if lx < 128 {
        sTok[lx] = if lx < cnt { SortedTok[toff + lx] } else { SortedTok[toff] };
        sWgt[lx] = if lx < cnt { SortedW[toff + lx] * sd } else { 0.0 };
    }
    gpu_barrier();

    let tr: u32 = lx >> 3; // 0..31
    let tc: u32 = lx & 7;  // 0..7
    let rb0: u32 = tr * 32;
    let sw0: u32 = (tr & 7) << 2;
    let sb0: u32 = 4096 + tr * 4;
    let d0: u32 = if tc==0 { sb0 } else if tc==1 { rb0+(3^sw0) } else if tc==2 { rb0+(7^sw0) } else if tc==3 { rb0+(10^sw0) } else if tc==4 { rb0+(14^sw0) } else if tc==5 { rb0+(17^sw0) } else if tc==6 { rb0+(21^sw0) } else { rb0+(24^sw0) };
    let d1: u32 = if tc==0 { rb0+(0^sw0) } else if tc==1 { rb0+(4^sw0) } else if tc==2 { sb0+1 } else if tc==3 { rb0+(11^sw0) } else if tc==4 { rb0+(15^sw0) } else if tc==5 { rb0+(18^sw0) } else if tc==6 { rb0+(22^sw0) } else { rb0+(25^sw0) };
    let d2: u32 = if tc==0 { rb0+(1^sw0) } else if tc==1 { rb0+(5^sw0) } else if tc==2 { rb0+(8^sw0) } else if tc==3 { rb0+(12^sw0) } else if tc==4 { sb0+2 } else if tc==5 { rb0+(19^sw0) } else if tc==6 { rb0+(23^sw0) } else { rb0+(26^sw0) };
    let d3: u32 = if tc==0 { rb0+(2^sw0) } else if tc==1 { rb0+(6^sw0) } else if tc==2 { rb0+(9^sw0) } else if tc==3 { rb0+(13^sw0) } else if tc==4 { rb0+(16^sw0) } else if tc==5 { rb0+(20^sw0) } else if tc==6 { sb0+3 } else { rb0+(27^sw0) };
    let st0: u32 = if tc == 0 { 128 } else { 1024 };
    let st1: u32 = if tc == 2 { 128 } else { 1024 };
    let st2: u32 = if tc == 4 { 128 } else { 1024 };
    let st3: u32 = if tc == 6 { 128 } else { 1024 };

    let ms0: u32 = (if tr < cnt { toff + tr } else { toff }) * 18 + tc;
    let ms1: u32 = (if tr + 32 < cnt { toff + tr + 32 } else { toff }) * 18 + tc;
    let ms2: u32 = (if tr + 64 < cnt { toff + tr + 64 } else { toff }) * 18 + tc;
    let ms3: u32 = (if tr + 96 < cnt { toff + tr + 96 } else { toff }) * 18 + tc;
    let r8: u32 = lx & 127;
    let d8_off: u32 = r8 * 32 + (28 ^ ((r8 & 7) << 2));
    let v8_src: u32 = if lx < 128 {
        (if r8 < cnt { toff + r8 } else { toff }) * 18 + 8
    } else {
        row0_v4 + r8 * 18 + 8
    };

    let la_row: u32 = lane & 15;
    let la_col: u32 = ((lane >> 4) & 1) << 2;
    let la_sw: u32  = (la_row & 7) << 2;
    let xa_base: u32 = (wm * 64 + la_row) * 32;
    let lb_row: u32 = (lane & 7) + (((lane >> 4) & 1) << 3);
    let lb_col: u32 = ((lane >> 3) & 1) << 2;
    let lb_sw: u32  = (lb_row & 7) << 2;
    let w0_base: u32 = (wn * 32 + lb_row) * 32;
    let w1_base: u32 = (wn * 32 + 16 + lb_row) * 32;

    let xs_row0: u32 = 4096 + (wm * 64 + gid) * 4;
    let ws_r0: u32   = 4096 + (wn * 32 + gid) * 4;
    let ws_r1: u32   = ws_r0 + 32;
    let ws_r2: u32   = ws_r0 + 64;
    let ws_r3: u32   = ws_r0 + 96;
    let wm_act: bool = (wm == 0) || (cnt > 64);

    // 4 M-tiles (64 toks) x 4 N-tiles (32 rows) = 64 accumulators!
    var d00_0: f32 = 0.0; var d00_1: f32 = 0.0; var d00_2: f32 = 0.0; var d00_3: f32 = 0.0;
    var d01_0: f32 = 0.0; var d01_1: f32 = 0.0; var d01_2: f32 = 0.0; var d01_3: f32 = 0.0;
    var d02_0: f32 = 0.0; var d02_1: f32 = 0.0; var d02_2: f32 = 0.0; var d02_3: f32 = 0.0;
    var d03_0: f32 = 0.0; var d03_1: f32 = 0.0; var d03_2: f32 = 0.0; var d03_3: f32 = 0.0;
    var d10_0: f32 = 0.0; var d10_1: f32 = 0.0; var d10_2: f32 = 0.0; var d10_3: f32 = 0.0;
    var d11_0: f32 = 0.0; var d11_1: f32 = 0.0; var d11_2: f32 = 0.0; var d11_3: f32 = 0.0;
    var d12_0: f32 = 0.0; var d12_1: f32 = 0.0; var d12_2: f32 = 0.0; var d12_3: f32 = 0.0;
    var d13_0: f32 = 0.0; var d13_1: f32 = 0.0; var d13_2: f32 = 0.0; var d13_3: f32 = 0.0;
    var d20_0: f32 = 0.0; var d20_1: f32 = 0.0; var d20_2: f32 = 0.0; var d20_3: f32 = 0.0;
    var d21_0: f32 = 0.0; var d21_1: f32 = 0.0; var d21_2: f32 = 0.0; var d21_3: f32 = 0.0;
    var d22_0: f32 = 0.0; var d22_1: f32 = 0.0; var d22_2: f32 = 0.0; var d22_3: f32 = 0.0;
    var d23_0: f32 = 0.0; var d23_1: f32 = 0.0; var d23_2: f32 = 0.0; var d23_3: f32 = 0.0;
    var d30_0: f32 = 0.0; var d30_1: f32 = 0.0; var d30_2: f32 = 0.0; var d30_3: f32 = 0.0;
    var d31_0: f32 = 0.0; var d31_1: f32 = 0.0; var d31_2: f32 = 0.0; var d31_3: f32 = 0.0;
    var d32_0: f32 = 0.0; var d32_1: f32 = 0.0; var d32_2: f32 = 0.0; var d32_3: f32 = 0.0;
    var d33_0: f32 = 0.0; var d33_1: f32 = 0.0; var d33_2: f32 = 0.0; var d33_3: f32 = 0.0;

    // Only 2 iterations of K=256 (K=512 total) — <=128 regs (2 blocks/SM = 16 warps/SM!)
    for kt in 0..2 {
        let kv4: u32 = (kt as u32) * 9;
        let vx0: UVec4 = Mid_nv[ms0 + kv4];
        let vx1: UVec4 = Mid_nv[ms1 + kv4];
        sX[d0] = vx0.x; sX[d1] = vx0.y; sX[d2] = vx0.z; sX[d3] = vx0.w;
        sX[d0 + st0] = vx1.x; sX[d1 + st1] = vx1.y; sX[d2 + st2] = vx1.z; sX[d3 + st3] = vx1.w;
        if cnt > 64 {
            let vx2: UVec4 = Mid_nv[ms2 + kv4];
            let vx3: UVec4 = Mid_nv[ms3 + kv4];
            sX[d0 + st0 * 2] = vx2.x; sX[d1 + st1 * 2] = vx2.y; sX[d2 + st2 * 2] = vx2.z; sX[d3 + st3 * 2] = vx2.w;
            sX[d0 + st0 * 3] = vx3.x; sX[d1 + st1 * 3] = vx3.y; sX[d2 + st2 * 3] = vx3.z; sX[d3 + st3 * 3] = vx3.w;
        }
        let vw0: UVec4 = ExpBank[row0_v4 + tr * 18 + kv4 + tc];
        let vw1: UVec4 = ExpBank[row0_v4 + (tr + 32) * 18 + kv4 + tc];
        let vw2: UVec4 = ExpBank[row0_v4 + (tr + 64) * 18 + kv4 + tc];
        let vw3: UVec4 = ExpBank[row0_v4 + (tr + 96) * 18 + kv4 + tc];
        sW[d0] = vw0.x; sW[d1] = vw0.y; sW[d2] = vw0.z; sW[d3] = vw0.w;
        sW[d0 + st0] = vw1.x; sW[d1 + st1] = vw1.y; sW[d2 + st2] = vw1.z; sW[d3 + st3] = vw1.w;
        sW[d0 + st0 * 2] = vw2.x; sW[d1 + st1 * 2] = vw2.y; sW[d2 + st2 * 2] = vw2.z; sW[d3 + st3 * 2] = vw2.w;
        sW[d0 + st0 * 3] = vw3.x; sW[d1 + st1 * 3] = vw3.y; sW[d2 + st2 * 3] = vw3.z; sW[d3 + st3 * 3] = vw3.w;
        if lx < 128 {
            let v8: UVec4 = Mid_nv[v8_src + kv4];
            sX[d8_off] = v8.x; sX[d8_off + 1] = v8.y; sX[d8_off + 2] = v8.z; sX[d8_off + 3] = v8.w;
        } else {
            let v8: UVec4 = ExpBank[v8_src + kv4];
            sW[d8_off] = v8.x; sW[d8_off + 1] = v8.y; sW[d8_off + 2] = v8.z; sW[d8_off + 3] = v8.w;
        }
        gpu_barrier();

        if wm_act {
            for s in 0..4 {
                let su32: u32 = s as u32;
                let sb_col: u32 = su32 * 8;
                let bc: u32 = (sb_col + lb_col) ^ lb_sw;
                var b0_0: u32 = 0; var b0_1: u32 = 0; var b1_0: u32 = 0; var b1_1: u32 = 0;
                var b2_0: u32 = 0; var b2_1: u32 = 0; var b3_0: u32 = 0; var b3_1: u32 = 0;
                gpu_ldmatrix_x4(b0_0, b0_1, b1_0, b1_1, sW, w0_base + bc);
                gpu_ldmatrix_x4(b2_0, b2_1, b3_0, b3_1, sW, w1_base + bc);
                let sbw0: u32 = if tid == 0 { sW[ws_r0 + su32] } else { 0 };
                let sbw1: u32 = if tid == 0 { sW[ws_r1 + su32] } else { 0 };
                let sbw2: u32 = if tid == 0 { sW[ws_r2 + su32] } else { 0 };
                let sbw3: u32 = if tid == 0 { sW[ws_r3 + su32] } else { 0 };

                let ac: u32 = (sb_col + la_col) ^ la_sw;
                var a0: u32 = 0; var a1: u32 = 0; var a2: u32 = 0; var a3: u32 = 0;

                gpu_ldmatrix_x4(a0, a1, a2, a3, sX, xa_base + ac);
                let sa0: u32 = if tid == 0 { sX[xs_row0 + su32] } else if tid == 1 { sX[xs_row0 + 32 + su32] } else { 0 };
                gpu_mma_nvfp4_16x8x64(d00_0, d00_1, d00_2, d00_3, a0, a1, a2, a3, b0_0, b0_1, sa0, sbw0);
                gpu_mma_nvfp4_16x8x64(d01_0, d01_1, d01_2, d01_3, a0, a1, a2, a3, b1_0, b1_1, sa0, sbw1);
                gpu_mma_nvfp4_16x8x64(d02_0, d02_1, d02_2, d02_3, a0, a1, a2, a3, b2_0, b2_1, sa0, sbw2);
                gpu_mma_nvfp4_16x8x64(d03_0, d03_1, d03_2, d03_3, a0, a1, a2, a3, b3_0, b3_1, sa0, sbw3);

                gpu_ldmatrix_x4(a0, a1, a2, a3, sX, xa_base + 512 + ac);
                let sa1: u32 = if tid == 0 { sX[xs_row0 + 64 + su32] } else if tid == 1 { sX[xs_row0 + 96 + su32] } else { 0 };
                gpu_mma_nvfp4_16x8x64(d10_0, d10_1, d10_2, d10_3, a0, a1, a2, a3, b0_0, b0_1, sa1, sbw0);
                gpu_mma_nvfp4_16x8x64(d11_0, d11_1, d11_2, d11_3, a0, a1, a2, a3, b1_0, b1_1, sa1, sbw1);
                gpu_mma_nvfp4_16x8x64(d12_0, d12_1, d12_2, d12_3, a0, a1, a2, a3, b2_0, b2_1, sa1, sbw2);
                gpu_mma_nvfp4_16x8x64(d13_0, d13_1, d13_2, d13_3, a0, a1, a2, a3, b3_0, b3_1, sa1, sbw3);

                gpu_ldmatrix_x4(a0, a1, a2, a3, sX, xa_base + 1024 + ac);
                let sa2: u32 = if tid == 0 { sX[xs_row0 + 128 + su32] } else if tid == 1 { sX[xs_row0 + 160 + su32] } else { 0 };
                gpu_mma_nvfp4_16x8x64(d20_0, d20_1, d20_2, d20_3, a0, a1, a2, a3, b0_0, b0_1, sa2, sbw0);
                gpu_mma_nvfp4_16x8x64(d21_0, d21_1, d21_2, d21_3, a0, a1, a2, a3, b1_0, b1_1, sa2, sbw1);
                gpu_mma_nvfp4_16x8x64(d22_0, d22_1, d22_2, d22_3, a0, a1, a2, a3, b2_0, b2_1, sa2, sbw2);
                gpu_mma_nvfp4_16x8x64(d23_0, d23_1, d23_2, d23_3, a0, a1, a2, a3, b3_0, b3_1, sa2, sbw3);

                gpu_ldmatrix_x4(a0, a1, a2, a3, sX, xa_base + 1536 + ac);
                let sa3: u32 = if tid == 0 { sX[xs_row0 + 192 + su32] } else if tid == 1 { sX[xs_row0 + 224 + su32] } else { 0 };
                gpu_mma_nvfp4_16x8x64(d30_0, d30_1, d30_2, d30_3, a0, a1, a2, a3, b0_0, b0_1, sa3, sbw0);
                gpu_mma_nvfp4_16x8x64(d31_0, d31_1, d31_2, d31_3, a0, a1, a2, a3, b1_0, b1_1, sa3, sbw1);
                gpu_mma_nvfp4_16x8x64(d32_0, d32_1, d32_2, d32_3, a0, a1, a2, a3, b2_0, b2_1, sa3, sbw2);
                gpu_mma_nvfp4_16x8x64(d33_0, d33_1, d33_2, d33_3, a0, a1, a2, a3, b3_0, b3_1, sa3, sbw3);
            }
        }
        gpu_barrier();
    }

    // 100% Coalesced 32-lane/token red.v4.f32 Epilogue (reuses dead sX+sW as 2 x [32 x 136]!)
    let sc0: u32 = gid * 136 + wn * 32 + tid * 2;
    let sc1: u32 = (gid + 8) * 136 + wn * 32 + tid * 2;
    let sc2: u32 = (gid + 16) * 136 + wn * 32 + tid * 2;
    let sc3: u32 = (gid + 24) * 136 + wn * 32 + tid * 2;
    if wm == 0 {
        sX[sc0]      = gpu_f32_to_u32(d00_0); sX[sc0 + 1]  = gpu_f32_to_u32(d00_1);
        sX[sc0 + 8]  = gpu_f32_to_u32(d01_0); sX[sc0 + 9]  = gpu_f32_to_u32(d01_1);
        sX[sc0 + 16] = gpu_f32_to_u32(d02_0); sX[sc0 + 17] = gpu_f32_to_u32(d02_1);
        sX[sc0 + 24] = gpu_f32_to_u32(d03_0); sX[sc0 + 25] = gpu_f32_to_u32(d03_1);
        sX[sc1]      = gpu_f32_to_u32(d00_2); sX[sc1 + 1]  = gpu_f32_to_u32(d00_3);
        sX[sc1 + 8]  = gpu_f32_to_u32(d01_2); sX[sc1 + 9]  = gpu_f32_to_u32(d01_3);
        sX[sc1 + 16] = gpu_f32_to_u32(d02_2); sX[sc1 + 17] = gpu_f32_to_u32(d02_3);
        sX[sc1 + 24] = gpu_f32_to_u32(d03_2); sX[sc1 + 25] = gpu_f32_to_u32(d03_3);
        sX[sc2]      = gpu_f32_to_u32(d10_0); sX[sc2 + 1]  = gpu_f32_to_u32(d10_1);
        sX[sc2 + 8]  = gpu_f32_to_u32(d11_0); sX[sc2 + 9]  = gpu_f32_to_u32(d11_1);
        sX[sc2 + 16] = gpu_f32_to_u32(d12_0); sX[sc2 + 17] = gpu_f32_to_u32(d12_1);
        sX[sc2 + 24] = gpu_f32_to_u32(d13_0); sX[sc2 + 25] = gpu_f32_to_u32(d13_1);
        sX[sc3]      = gpu_f32_to_u32(d10_2); sX[sc3 + 1]  = gpu_f32_to_u32(d10_3);
        sX[sc3 + 8]  = gpu_f32_to_u32(d11_2); sX[sc3 + 9]  = gpu_f32_to_u32(d11_3);
        sX[sc3 + 16] = gpu_f32_to_u32(d12_2); sX[sc3 + 17] = gpu_f32_to_u32(d12_3);
        sX[sc3 + 24] = gpu_f32_to_u32(d13_2); sX[sc3 + 25] = gpu_f32_to_u32(d13_3);
    } else if cnt > 64 {
        sW[sc0]      = gpu_f32_to_u32(d00_0); sW[sc0 + 1]  = gpu_f32_to_u32(d00_1);
        sW[sc0 + 8]  = gpu_f32_to_u32(d01_0); sW[sc0 + 9]  = gpu_f32_to_u32(d01_1);
        sW[sc0 + 16] = gpu_f32_to_u32(d02_0); sW[sc0 + 17] = gpu_f32_to_u32(d02_1);
        sW[sc0 + 24] = gpu_f32_to_u32(d03_0); sW[sc0 + 25] = gpu_f32_to_u32(d03_1);
        sW[sc1]      = gpu_f32_to_u32(d00_2); sW[sc1 + 1]  = gpu_f32_to_u32(d00_3);
        sW[sc1 + 8]  = gpu_f32_to_u32(d01_2); sW[sc1 + 9]  = gpu_f32_to_u32(d01_3);
        sW[sc1 + 16] = gpu_f32_to_u32(d02_2); sW[sc1 + 17] = gpu_f32_to_u32(d02_3);
        sW[sc1 + 24] = gpu_f32_to_u32(d03_2); sW[sc1 + 25] = gpu_f32_to_u32(d03_3);
        sW[sc2]      = gpu_f32_to_u32(d10_0); sW[sc2 + 1]  = gpu_f32_to_u32(d10_1);
        sW[sc2 + 8]  = gpu_f32_to_u32(d11_0); sW[sc2 + 9]  = gpu_f32_to_u32(d11_1);
        sW[sc2 + 16] = gpu_f32_to_u32(d12_0); sW[sc2 + 17] = gpu_f32_to_u32(d12_1);
        sW[sc2 + 24] = gpu_f32_to_u32(d13_0); sW[sc2 + 25] = gpu_f32_to_u32(d13_1);
        sW[sc3]      = gpu_f32_to_u32(d10_2); sW[sc3 + 1]  = gpu_f32_to_u32(d10_3);
        sW[sc3 + 8]  = gpu_f32_to_u32(d11_2); sW[sc3 + 9]  = gpu_f32_to_u32(d11_3);
        sW[sc3 + 16] = gpu_f32_to_u32(d12_2); sW[sc3 + 17] = gpu_f32_to_u32(d12_3);
        sW[sc3 + 24] = gpu_f32_to_u32(d13_2); sW[sc3 + 25] = gpu_f32_to_u32(d13_3);
    }
    gpu_barrier();

    let c4_col: u32 = rblk * 32 + lane;
    for k in 0..4 {
        let lr: u32 = (k as u32) * 8 + wy;
        let lb: u32 = lr * 136 + lane * 4;
        if lr < cnt {
            let w: f32 = sWgt[lr];
            gpu_red_add_v4_f32(
                Blk_out_big, sTok[lr] * 512 + c4_col,
                gpu_u32_to_f32(sX[lb]) * w, gpu_u32_to_f32(sX[lb + 1]) * w,
                gpu_u32_to_f32(sX[lb + 2]) * w, gpu_u32_to_f32(sX[lb + 3]) * w
            );
        }
        let tw: u32 = 64 + lr;
        if tw < cnt {
            let w: f32 = sWgt[tw];
            gpu_red_add_v4_f32(
                Blk_out_big, sTok[tw] * 512 + c4_col,
                gpu_u32_to_f32(sW[lb]) * w, gpu_u32_to_f32(sW[lb + 1]) * w,
                gpu_u32_to_f32(sW[lb + 2]) * w, gpu_u32_to_f32(sW[lb + 3]) * w
            );
        }
    }

    if cnt > 32 {
        gpu_barrier();
        if wm == 0 {
            sX[sc0]      = gpu_f32_to_u32(d20_0); sX[sc0 + 1]  = gpu_f32_to_u32(d20_1);
            sX[sc0 + 8]  = gpu_f32_to_u32(d21_0); sX[sc0 + 9]  = gpu_f32_to_u32(d21_1);
            sX[sc0 + 16] = gpu_f32_to_u32(d22_0); sX[sc0 + 17] = gpu_f32_to_u32(d22_1);
            sX[sc0 + 24] = gpu_f32_to_u32(d23_0); sX[sc0 + 25] = gpu_f32_to_u32(d23_1);
            sX[sc1]      = gpu_f32_to_u32(d20_2); sX[sc1 + 1]  = gpu_f32_to_u32(d20_3);
            sX[sc1 + 8]  = gpu_f32_to_u32(d21_2); sX[sc1 + 9]  = gpu_f32_to_u32(d21_3);
            sX[sc1 + 16] = gpu_f32_to_u32(d22_2); sX[sc1 + 17] = gpu_f32_to_u32(d22_3);
            sX[sc1 + 24] = gpu_f32_to_u32(d23_2); sX[sc1 + 25] = gpu_f32_to_u32(d23_3);
            sX[sc2]      = gpu_f32_to_u32(d30_0); sX[sc2 + 1]  = gpu_f32_to_u32(d30_1);
            sX[sc2 + 8]  = gpu_f32_to_u32(d31_0); sX[sc2 + 9]  = gpu_f32_to_u32(d31_1);
            sX[sc2 + 16] = gpu_f32_to_u32(d32_0); sX[sc2 + 17] = gpu_f32_to_u32(d32_1);
            sX[sc2 + 24] = gpu_f32_to_u32(d33_0); sX[sc2 + 25] = gpu_f32_to_u32(d33_1);
            sX[sc3]      = gpu_f32_to_u32(d30_2); sX[sc3 + 1]  = gpu_f32_to_u32(d30_3);
            sX[sc3 + 8]  = gpu_f32_to_u32(d31_2); sX[sc3 + 9]  = gpu_f32_to_u32(d31_3);
            sX[sc3 + 16] = gpu_f32_to_u32(d32_2); sX[sc3 + 17] = gpu_f32_to_u32(d32_3);
            sX[sc3 + 24] = gpu_f32_to_u32(d33_2); sX[sc3 + 25] = gpu_f32_to_u32(d33_3);
        } else if cnt > 96 {
            sW[sc0]      = gpu_f32_to_u32(d20_0); sW[sc0 + 1]  = gpu_f32_to_u32(d20_1);
            sW[sc0 + 8]  = gpu_f32_to_u32(d21_0); sW[sc0 + 9]  = gpu_f32_to_u32(d21_1);
            sW[sc0 + 16] = gpu_f32_to_u32(d22_0); sW[sc0 + 17] = gpu_f32_to_u32(d22_1);
            sW[sc0 + 24] = gpu_f32_to_u32(d23_0); sW[sc0 + 25] = gpu_f32_to_u32(d23_1);
            sW[sc1]      = gpu_f32_to_u32(d20_2); sW[sc1 + 1]  = gpu_f32_to_u32(d20_3);
            sW[sc1 + 8]  = gpu_f32_to_u32(d21_2); sW[sc1 + 9]  = gpu_f32_to_u32(d21_3);
            sW[sc1 + 16] = gpu_f32_to_u32(d22_2); sW[sc1 + 17] = gpu_f32_to_u32(d22_3);
            sW[sc1 + 24] = gpu_f32_to_u32(d23_2); sW[sc1 + 25] = gpu_f32_to_u32(d23_3);
            sW[sc2]      = gpu_f32_to_u32(d30_0); sW[sc2 + 1]  = gpu_f32_to_u32(d30_1);
            sW[sc2 + 8]  = gpu_f32_to_u32(d31_0); sW[sc2 + 9]  = gpu_f32_to_u32(d31_1);
            sW[sc2 + 16] = gpu_f32_to_u32(d32_0); sW[sc2 + 17] = gpu_f32_to_u32(d32_1);
            sW[sc2 + 24] = gpu_f32_to_u32(d33_0); sW[sc2 + 25] = gpu_f32_to_u32(d33_1);
            sW[sc3]      = gpu_f32_to_u32(d30_2); sW[sc3 + 1]  = gpu_f32_to_u32(d30_3);
            sW[sc3 + 8]  = gpu_f32_to_u32(d31_2); sW[sc3 + 9]  = gpu_f32_to_u32(d31_3);
            sW[sc3 + 16] = gpu_f32_to_u32(d32_2); sW[sc3 + 17] = gpu_f32_to_u32(d32_3);
            sW[sc3 + 24] = gpu_f32_to_u32(d33_2); sW[sc3 + 25] = gpu_f32_to_u32(d33_3);
        }
        gpu_barrier();

        for k in 0..4 {
            let lr: u32 = (k as u32) * 8 + wy;
            let lb: u32 = lr * 136 + lane * 4;
            let tx: u32 = 32 + lr;
            if tx < cnt {
                let w: f32 = sWgt[tx];
                gpu_red_add_v4_f32(
                    Blk_out_big, sTok[tx] * 512 + c4_col,
                    gpu_u32_to_f32(sX[lb]) * w, gpu_u32_to_f32(sX[lb + 1]) * w,
                    gpu_u32_to_f32(sX[lb + 2]) * w, gpu_u32_to_f32(sX[lb + 3]) * w
                );
            }
            let tw: u32 = 96 + lr;
            if tw < cnt {
                let w: f32 = sWgt[tw];
                gpu_red_add_v4_f32(
                    Blk_out_big, sTok[tw] * 512 + c4_col,
                    gpu_u32_to_f32(sW[lb]) * w, gpu_u32_to_f32(sW[lb + 1]) * w,
                    gpu_u32_to_f32(sW[lb + 2]) * w, gpu_u32_to_f32(sW[lb + 3]) * w
                );
            }
        }
    }
}

// =========================================================================
// 11. Dual Q8_0 KV Cache + Contiguous INT8 Prefill KV Writer (K_i8 + Pre-Permuted V_i8!)
//     Writes exact Q8_0 K_cache/V_cache (for decode) + head-major blocked INT8 K_i8/V_i8
//     (per-token FP32 scale, V pre-permuted {2t,2t+1,8+2t,9+2t} for zero-shuffle u8*s8 PV!)
//     Dispatch: (2, ((q_n + 63) / 64) * 64, 1), wg=(128, 1, 1)
// =========================================================================
fn basalt_cu_pf_kvw(
    K_in: const f32[:],       // [B * 512]
    V_in: const f32[:],       // [B * 512]
    QK_norm: const f32[:],    // [10 * 512]
    CosSin: const f32[:],     // [max_seq * 64]
    PosBuf: const u32[:],     // [pos0, pos0 + n_valid]
    cfg: const u32[:],        // [al, max_seq, nv_f16, n_blk64, V by block]
    K_cache: u32[:],          // [10 * max_seq * 136]
    V_cache: u32[:],          // [10 * max_seq * 136]
    K_i8: distinct u32[:],    // [2 * n_blk64 * 4160]: K_lo[2048], K_hi[2048], K_sc_f32[64]
    V_i8: distinct u32[:]     // [2 * n_blk64 * 4160]: V_lo[2048], V_hi[2048], V_sc_f32[64]
) {
    gpu_workgroup(128, 1, 1);
    let d2: u32 = gpu_lx();
    let kvh: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    let n_valid: u32 = PosBuf[1] - PosBuf[0];
    let al: u32 = cfg[0];
    let max_seq: u32 = cfg[1];
    let n_blk64: u32 = cfg[3];
    let pos: u32 = PosBuf[0] + b;
    let blk64: u32 = pos >> 6;
    let t64: u32 = pos & 63;
    let kv_base: u32 = (kvh * n_blk64 + blk64) * 4160;
    let half: u32 = d2 >> 6;
    let dl: u32 = (d2 & 63) * 2;
    // V word order: tile slots {2t, 2t+1, 8+2t, 9+2t} (dense flash), or 4 adjacent cells per block (cfg[4] = 1, sparse flash)
    let by_blk: bool = cfg[4] != 0;
    let is_v_own: bool = if by_blk { (t64 & 3) == 0 } else { ((t64 & 15) < 8) && ((t64 & 1) == 0) };
    let kw: u32 = ((t64 >> 4) << 2) + ((t64 & 7) >> 1);
    let v_i0: u32 = kv_base + half * 2048 + (if by_blk { (t64 >> 2) * 128 + dl } else { dl * 16 + kw });
    let v_i1: u32 = v_i0 + (if by_blk { 1 } else { 16 });
    let v_o2: u32 = if by_blk { 2 } else { 8 };
    let v_o3: u32 = v_o2 + 1;

    if b >= n_valid {
        if blk64 < n_blk64 {
            if (d2 & 1) == 0 {
                K_i8[kv_base + half * 2048 + t64 * 32 + ((d2 & 63) >> 1)] = 0;
            }
            if d2 == 0 {
                K_i8[kv_base + 4096 + t64] = 0;
                V_i8[kv_base + 4096 + t64] = 0;
            }
            if is_v_own {
                V_i8[v_i0] = 0;
                V_i8[v_i1] = 0;
            }
        }
        return;
    }

    let lane: u32 = d2 & 31;
    let wy: u32 = d2 >> 5;
    let g: u32 = d2 >> 4;
    let l16: u32 = d2 & 15;

    var sK: f32[256] = [0.0; 256];
    var sWarp: f32[4] = [0.0; 4];
    var sTmp: u32[256] = [0; 256];
    var sSc: f32[16] = [0.0; 16];

    let kb: u32 = b * 512 + kvh * 256;
    let k0: f32 = K_in[kb + d2 * 2];
    let k1: f32 = K_in[kb + d2 * 2 + 1];
    let ksq: f32 = gpu_subgroup_add(k0 * k0 + k1 * k1);
    if lane == 0 { sWarp[wy] = ksq; }
    gpu_barrier();
    let ktot: f32 = sWarp[0] + sWarp[1] + sWarp[2] + sWarp[3];
    let kinv: f32 = 1.0 / sqrt(llama_rmsnorm_denom(ktot * 0.00390625, 0.000001));
    sK[d2 * 2]     = k0 * kinv * QK_norm[al * 512 + 256 + d2 * 2];
    sK[d2 * 2 + 1] = k1 * kinv * QK_norm[al * 512 + 256 + d2 * 2 + 1];
    gpu_barrier();

    if d2 < 32 {
        let cs_c: f32 = CosSin[pos * 64 + d2 * 2];
        let cs_s: f32 = CosSin[pos * 64 + d2 * 2 + 1];
        let qa: f32 = sK[d2]; let qb: f32 = sK[d2 + 32];
        sK[d2]      = qa * cs_c - qb * cs_s;
        sK[d2 + 32] = qb * cs_c + qa * cs_s;
    }
    gpu_barrier();

    let kx0: f32 = sK[d2 * 2];
    let kx1: f32 = sK[d2 * 2 + 1];
    let vx0: f32 = V_in[kb + d2 * 2];
    let vx1: f32 = V_in[kb + d2 * 2 + 1];

    if blk64 < n_blk64 {
        // 1. Per-256-dim INT8 K_i8 + V_sc (1 barrier for full-256 max of both K and V!)
        var ka_l: f32 = abs(kx0); let ka_h: f32 = abs(kx1); if ka_h > ka_l { ka_l = ka_h; }
        let kwm: f32 = gpu_subgroup_max(ka_l);
        var va_l: f32 = abs(vx0); let va_h: f32 = abs(vx1); if va_h > va_l { va_l = va_h; }
        let vwm: f32 = gpu_subgroup_max(va_l);
        if lane == 0 { sSc[wy] = kwm; sSc[4 + wy] = vwm; }
        gpu_barrier();
        var kam256: f32 = sSc[0];
        if sSc[1] > kam256 { kam256 = sSc[1]; }
        if sSc[2] > kam256 { kam256 = sSc[2]; }
        if sSc[3] > kam256 { kam256 = sSc[3]; }
        var vam256: f32 = sSc[4];
        if sSc[5] > vam256 { vam256 = sSc[5]; }
        if sSc[6] > vam256 { vam256 = sSc[6]; }
        if sSc[7] > vam256 { vam256 = sSc[7]; }

        let kinv256: f32 = if kam256 > 1.0e-12 { 127.0 / kam256 } else { 0.0 };
        var kq0: i32 = floor(kx0 * kinv256 + 0.5) as i32; if kq0 > 127 { kq0 = 127; } if kq0 < -127 { kq0 = -127; }
        var kq1: i32 = floor(kx1 * kinv256 + 0.5) as i32; if kq1 > 127 { kq1 = 127; } if kq1 < -127 { kq1 = -127; }
        let klo16: u32 = ((kq0 & 255) as u32) | (((kq1 & 255) as u32) << 8);
        let khi16: u32 = gpu_shfl_xor(klo16, 1);
        if (d2 & 1) == 0 {
            K_i8[kv_base + half * 2048 + t64 * 32 + ((d2 & 63) >> 1)] = klo16 | (khi16 << 16);
        }
        if d2 == 0 {
            K_i8[kv_base + 4096 + t64] = gpu_f32_to_u32(kam256 * 0.00787401575);
            V_i8[kv_base + 4096 + t64] = gpu_f32_to_u32(vam256 * 0.00787401575);
        }
        gpu_barrier();

        // 2. Pre-permuted INT8 V_i8: 1 owner WG per 4-token group {t0, t0+1, t0+8, t0+9} (0 races!)
        if is_v_own {
            let vinv0: f32 = if vam256 > 1.0e-12 { 127.0 / vam256 } else { 0.0 };
            let vb1: u32 = (b + 1) * 512 + kvh * 256;
            let vb8: u32 = (b + v_o2) * 512 + kvh * 256;
            let vb9: u32 = (b + v_o3) * 512 + kvh * 256;
            let v1a: f32 = if b + 1 < n_valid { V_in[vb1 + d2 * 2] } else { 0.0 };
            let v1b: f32 = if b + 1 < n_valid { V_in[vb1 + d2 * 2 + 1] } else { 0.0 };
            let v8a: f32 = if b + v_o2 < n_valid { V_in[vb8 + d2 * 2] } else { 0.0 };
            let v8b: f32 = if b + v_o2 < n_valid { V_in[vb8 + d2 * 2 + 1] } else { 0.0 };
            let v9a: f32 = if b + v_o3 < n_valid { V_in[vb9 + d2 * 2] } else { 0.0 };
            let v9b: f32 = if b + v_o3 < n_valid { V_in[vb9 + d2 * 2 + 1] } else { 0.0 };

            var m1: f32 = abs(v1a); let m1b: f32 = abs(v1b); if m1b > m1 { m1 = m1b; }
            var m8: f32 = abs(v8a); let m8b: f32 = abs(v8b); if m8b > m8 { m8 = m8b; }
            var m9: f32 = abs(v9a); let m9b: f32 = abs(v9b); if m9b > m9 { m9 = m9b; }
            let wm1: f32 = gpu_subgroup_max(m1);
            let wm8: f32 = gpu_subgroup_max(m8);
            let wm9: f32 = gpu_subgroup_max(m9);
            if lane == 0 { sSc[wy] = wm1; sSc[4 + wy] = wm8; sSc[8 + wy] = wm9; }
            gpu_barrier();
            var am1: f32 = sSc[0]; if sSc[1] > am1 { am1 = sSc[1]; } if sSc[2] > am1 { am1 = sSc[2]; } if sSc[3] > am1 { am1 = sSc[3]; }
            var am8: f32 = sSc[4]; if sSc[5] > am8 { am8 = sSc[5]; } if sSc[6] > am8 { am8 = sSc[6]; } if sSc[7] > am8 { am8 = sSc[7]; }
            var am9: f32 = sSc[8]; if sSc[9] > am9 { am9 = sSc[9]; } if sSc[10] > am9 { am9 = sSc[10]; } if sSc[11] > am9 { am9 = sSc[11]; }
            let vinv1: f32 = if am1 > 1.0e-12 { 127.0 / am1 } else { 0.0 };
            let vinv8: f32 = if am8 > 1.0e-12 { 127.0 / am8 } else { 0.0 };
            let vinv9: f32 = if am9 > 1.0e-12 { 127.0 / am9 } else { 0.0 };

            var q0a: i32 = floor(vx0 * vinv0 + 0.5) as i32; if q0a > 127 { q0a = 127; } if q0a < -127 { q0a = -127; }
            var q1a: i32 = floor(v1a * vinv1 + 0.5) as i32; if q1a > 127 { q1a = 127; } if q1a < -127 { q1a = -127; }
            var q8a: i32 = floor(v8a * vinv8 + 0.5) as i32; if q8a > 127 { q8a = 127; } if q8a < -127 { q8a = -127; }
            var q9a: i32 = floor(v9a * vinv9 + 0.5) as i32; if q9a > 127 { q9a = 127; } if q9a < -127 { q9a = -127; }
            var q0b: i32 = floor(vx1 * vinv0 + 0.5) as i32; if q0b > 127 { q0b = 127; } if q0b < -127 { q0b = -127; }
            var q1b: i32 = floor(v1b * vinv1 + 0.5) as i32; if q1b > 127 { q1b = 127; } if q1b < -127 { q1b = -127; }
            var q8b: i32 = floor(v8b * vinv8 + 0.5) as i32; if q8b > 127 { q8b = 127; } if q8b < -127 { q8b = -127; }
            var q9b: i32 = floor(v9b * vinv9 + 0.5) as i32; if q9b > 127 { q9b = 127; } if q9b < -127 { q9b = -127; }

            let pev: u32 = ((q0a & 255) as u32) | (((q1a & 255) as u32) << 8) | (((q8a & 255) as u32) << 16) | (((q9a & 255) as u32) << 24);
            let pod: u32 = ((q0b & 255) as u32) | (((q1b & 255) as u32) << 8) | (((q8b & 255) as u32) << 16) | (((q9b & 255) as u32) << 24);
            V_i8[v_i0] = pev;
            V_i8[v_i1] = pod;
        }
        gpu_barrier();
    }

    let head_base: u32 = (al * max_seq + pos) * 136 + kvh * 68;
    // Q8_0 K write (warp-shuffle max over 16 threads = 32 elems!)
    var kam: f32 = abs(kx0); let ka1: f32 = abs(kx1); if ka1 > kam { kam = ka1; }
    let km8: f32 = gpu_shfl_xor(kam, 8); if km8 > kam { kam = km8; }
    let km4: f32 = gpu_shfl_xor(kam, 4); if km4 > kam { kam = km4; }
    let km2: f32 = gpu_shfl_xor(kam, 2); if km2 > kam { kam = km2; }
    let km1: f32 = gpu_shfl_xor(kam, 1); if km1 > kam { kam = km1; }
    let kinv_d: f32 = if kam > 1.0e-12 { 127.0 / kam } else { 0.0 };
    var kq0: i32 = floor(kx0 * kinv_d + 0.5) as i32; if kq0 > 127 { kq0 = 127; } if kq0 < -127 { kq0 = -127; }
    var kq1: i32 = floor(kx1 * kinv_d + 0.5) as i32; if kq1 > 127 { kq1 = 127; } if kq1 < -127 { kq1 = -127; }
    sTmp[d2 * 2] = (kq0 & 255) as u32; sTmp[d2 * 2 + 1] = (kq1 & 255) as u32;
    if l16 == 0 { sSc[g] = kam * 0.00787401575; }
    gpu_barrier();
    if (d2 & 1) == 0 {
        let tb: u32 = d2 * 2;
        K_cache[head_base + (d2 >> 1)] = sTmp[tb] | (sTmp[tb + 1] << 8) | (sTmp[tb + 2] << 16) | (sTmp[tb + 3] << 24);
    }
    if d2 < 4 { K_cache[head_base + 64 + d2] = gpu_pack_f16(sSc[d2 * 2], sSc[d2 * 2 + 1]); }
    gpu_barrier();

    // Q8_0 V write
    var vam: f32 = abs(vx0); let va1: f32 = abs(vx1); if va1 > vam { vam = va1; }
    let vm8: f32 = gpu_shfl_xor(vam, 8); if vm8 > vam { vam = vm8; }
    let vm4: f32 = gpu_shfl_xor(vam, 4); if vm4 > vam { vam = vm4; }
    let vm2: f32 = gpu_shfl_xor(vam, 2); if vm2 > vam { vam = vm2; }
    let vm1: f32 = gpu_shfl_xor(vam, 1); if vm1 > vam { vam = vm1; }
    let vinv_d: f32 = if vam > 1.0e-12 { 127.0 / vam } else { 0.0 };
    var vq0: i32 = floor(vx0 * vinv_d + 0.5) as i32; if vq0 > 127 { vq0 = 127; } if vq0 < -127 { vq0 = -127; }
    var vq1: i32 = floor(vx1 * vinv_d + 0.5) as i32; if vq1 > 127 { vq1 = 127; } if vq1 < -127 { vq1 = -127; }
    sTmp[d2 * 2] = (vq0 & 255) as u32; sTmp[d2 * 2 + 1] = (vq1 & 255) as u32;
    if l16 == 0 { sSc[g] = vam * 0.00787401575; }
    gpu_barrier();
    if (d2 & 1) == 0 {
        let tb: u32 = d2 * 2;
        V_cache[head_base + (d2 >> 1)] = sTmp[tb] | (sTmp[tb + 1] << 8) | (sTmp[tb + 2] << 16) | (sTmp[tb + 3] << 24);
    }
    if d2 < 4 { V_cache[head_base + 64 + d2] = gpu_pack_f16(sSc[d2 * 2], sSc[d2 * 2 + 1]); }
}

// =========================================================================
// 12. Native Blackwell 488-TOP/s INT8 FlashAttention-2 v2 (ZERO I2FP / ZERO F2I!)
//     BM_Q=128 (16 toks x 8 GQA heads, 256 threads = 8 warps), BN_KV=64, 48 KB exact SMEM!
//     cp.async16 2x8KB double-buffered K/V, pre-permuted V (0 trans / 0 byte_perm),
//     per-token FP32 scale, 0x4B400000 bias (0 I2FP!), single-pass gpu_pack_u8x4_f32 (0 F2I!),
//     skip O*=al when al>=0.9999, packed BF16 Q input, FP32 output accumulator!
//     Dispatch: (2, (n_valid + 15) / 16, 1), wg=(256, 1, 1)
// =========================================================================
fn basalt_cu_pf_qsa_flash(
    Q_full: const u32[:],     // [B * 4096] packed BF16x2 (flags=2 from att_q!)
    Q_norm: const f32[:],     // [10 * 512]
    CosSin: const f32[:],     // [max_seq * 64]
    K_i8: const UVec4[:],     // [2 * n_blk64 * 1040]
    V_i8: const UVec4[:],     // [2 * n_blk64 * 1040]
    PosBuf: const u32[:],     // [pos0, pos0 + n_valid]
    cfg: const u32[:],        // [al, nv_f16, n_blk64]
    Out_f32: distinct f32[:]  // [B * 4096]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let kvh: u32 = gpu_wg_x(); // 0..1
    let n_valid: u32 = PosBuf[1] - PosBuf[0];
    let n_qb: u32 = (n_valid + 15) >> 4;
    if gpu_wg_y() >= n_qb { return; }
    let qb: u32 = n_qb - 1 - gpu_wg_y(); // longest causal blocks first!
    let b0: u32 = qb * 16;
    if b0 >= n_valid { return; }

    let al: u32 = cfg[0];
    let n_blk64: u32 = cfg[2];
    let pos0: u32 = PosBuf[0] + b0;
    let n_tok_wg: u32 = if n_valid - b0 > 16 { 16 } else { n_valid - b0 };
    let total_kv: u32 = pos0 + n_tok_wg;
    let n_kb: u32 = (total_kv + 63) >> 6;

    let wy: u32 = lx >> 5;   // 0..7 (2 tokens x 8 GQA heads = 16 Q rows/warp)
    let lane: u32 = lx & 31;
    let gid: u32 = lane >> 2;
    let tid: u32 = lane & 3;

    var sQ: u32[8192] = [0; 8192];  // 128 Q rows x 64 u32 = 32 KB (XOR-swizzled!)
    var sKV: u32[4096] = [0; 4096]; // 2 x 8 KB double-buffered K/V stages = 16 KB! (Total 48 KB exact!)

    // 1. Warp-per-row BF16 Q load + RMSNorm + partial-RoPE + per-row INT8 quant -> sQ!
    let qnb: u32 = al * 512;
    let qn0: f32 = Q_norm[qnb + lane * 2];           let qn1: f32 = Q_norm[qnb + lane * 2 + 1];
    let qn2: f32 = Q_norm[qnb + 64 + lane * 2];      let qn3: f32 = Q_norm[qnb + 64 + lane * 2 + 1];
    let qn4: f32 = Q_norm[qnb + 128 + lane * 2];     let qn5: f32 = Q_norm[qnb + 128 + lane * 2 + 1];
    let qn6: f32 = Q_norm[qnb + 192 + lane * 2];     let qn7: f32 = Q_norm[qnb + 192 + lane * 2 + 1];
    let i16: u32 = lane & 15;
    let is_lo16: bool = lane < 16;
    let is_ev_l: bool = (lane & 1) == 0;
    let qch_sub: u32 = lane >> 3;
    let qw_sub: u32 = (lane >> 1) & 3;

    var qsr0: f32 = 0.0;
    var qsr1: f32 = 0.0;

    for ri in 0..16 {
        let riu: u32 = ri as u32;
        let ru: u32 = wy * 16 + riu;
        let tb: u32 = ru >> 3;
        let r7: u32 = ru & 7;
        if tb < n_tok_wg {
            let qh: u32 = kvh * 8 + r7;
            let qbo: u32 = ((b0 + tb) * 16 + qh) * 256;
            let u0: u32 = Q_full[qbo + lane];
            let u1: u32 = Q_full[qbo + 32 + lane];
            let u2: u32 = Q_full[qbo + 64 + lane];
            let u3: u32 = Q_full[qbo + 96 + lane];
            let x0: f32 = gpu_unpack_bf16_lo(u0); let x1: f32 = gpu_unpack_bf16_hi(u0);
            let x2: f32 = gpu_unpack_bf16_lo(u1); let x3: f32 = gpu_unpack_bf16_hi(u1);
            let x4: f32 = gpu_unpack_bf16_lo(u2); let x5: f32 = gpu_unpack_bf16_hi(u2);
            let x6: f32 = gpu_unpack_bf16_lo(u3); let x7: f32 = gpu_unpack_bf16_hi(u3);
            let sq: f32 = gpu_subgroup_add(x0*x0 + x1*x1 + x2*x2 + x3*x3 + x4*x4 + x5*x5 + x6*x6 + x7*x7);
            let inv: f32 = 1.0 / sqrt(llama_rmsnorm_denom(sq * 0.00390625, 0.000001));
            let s0: f32 = x0 * inv * qn0; let s1: f32 = x1 * inv * qn1;
            let s2: f32 = x2 * inv * qn2; let s3: f32 = x3 * inv * qn3;
            let s4: f32 = x4 * inv * qn4; let s5: f32 = x5 * inv * qn5;
            let s6: f32 = x6 * inv * qn6; let s7: f32 = x7 * inv * qn7;
            // Partial RoPE on dims 0..63 via shfl_xor(..., 16)
            let pr: u32 = pos0 + tb;
            let rp0: f32 = gpu_shfl_xor(s0, 16);
            let rp1: f32 = gpu_shfl_xor(s1, 16);
            let cs_b: u32 = pr * 64 + i16 * 4;
            let c0: f32 = CosSin[cs_b];     let sn0: f32 = CosSin[cs_b + 1];
            let c1: f32 = CosSin[cs_b + 2]; let sn1: f32 = CosSin[cs_b + 3];
            let rq0: f32 = if is_lo16 { s0 * c0 - rp0 * sn0 } else { s0 * c0 + rp0 * sn0 };
            let rq1: f32 = if is_lo16 { s1 * c1 - rp1 * sn1 } else { s1 * c1 + rp1 * sn1 };

            var am_l: f32 = abs(rq0);
            let m_1: f32 = abs(rq1); if m_1 > am_l { am_l = m_1; }
            let m_2: f32 = abs(s2);  if m_2 > am_l { am_l = m_2; }
            let m_3: f32 = abs(s3);  if m_3 > am_l { am_l = m_3; }
            let m_4: f32 = abs(s4);  if m_4 > am_l { am_l = m_4; }
            let m_5: f32 = abs(s5);  if m_5 > am_l { am_l = m_5; }
            let m_6: f32 = abs(s6);  if m_6 > am_l { am_l = m_6; }
            let m_7: f32 = abs(s7);  if m_7 > am_l { am_l = m_7; }
            let am: f32 = gpu_subgroup_max(am_l);
            let qi: f32 = if am > 1.0e-12 { 127.0 / am } else { 0.0 };

            let qdst: u32 = ru * 64;
            var qq0a: i32 = floor(rq0 * qi + 0.5) as i32; if qq0a > 127 { qq0a = 127; } if qq0a < -127 { qq0a = -127; }
            var qq0b: i32 = floor(rq1 * qi + 0.5) as i32; if qq0b > 127 { qq0b = 127; } if qq0b < -127 { qq0b = -127; }
            let q0lo: u32 = ((qq0a & 255) as u32) | (((qq0b & 255) as u32) << 8);
            let q0hi: u32 = gpu_shfl_xor(q0lo, 1);
            if is_ev_l { sQ[qdst + (((0 + qch_sub) ^ r7) << 2) + qw_sub] = q0lo | (q0hi << 16); }

            var qq1a: i32 = floor(s2 * qi + 0.5) as i32; if qq1a > 127 { qq1a = 127; } if qq1a < -127 { qq1a = -127; }
            var qq1b: i32 = floor(s3 * qi + 0.5) as i32; if qq1b > 127 { qq1b = 127; } if qq1b < -127 { qq1b = -127; }
            let q1lo: u32 = ((qq1a & 255) as u32) | (((qq1b & 255) as u32) << 8);
            let q1hi: u32 = gpu_shfl_xor(q1lo, 1);
            if is_ev_l { sQ[qdst + (((4 + qch_sub) ^ r7) << 2) + qw_sub] = q1lo | (q1hi << 16); }

            var qq2a: i32 = floor(s4 * qi + 0.5) as i32; if qq2a > 127 { qq2a = 127; } if qq2a < -127 { qq2a = -127; }
            var qq2b: i32 = floor(s5 * qi + 0.5) as i32; if qq2b > 127 { qq2b = 127; } if qq2b < -127 { qq2b = -127; }
            let q2lo: u32 = ((qq2a & 255) as u32) | (((qq2b & 255) as u32) << 8);
            let q2hi: u32 = gpu_shfl_xor(q2lo, 1);
            if is_ev_l { sQ[qdst + (((8 + qch_sub) ^ r7) << 2) + qw_sub] = q2lo | (q2hi << 16); }

            var qq3a: i32 = floor(s6 * qi + 0.5) as i32; if qq3a > 127 { qq3a = 127; } if qq3a < -127 { qq3a = -127; }
            var qq3b: i32 = floor(s7 * qi + 0.5) as i32; if qq3b > 127 { qq3b = 127; } if qq3b < -127 { qq3b = -127; }
            let q3lo: u32 = ((qq3a & 255) as u32) | (((qq3b & 255) as u32) << 8);
            let q3hi: u32 = gpu_shfl_xor(q3lo, 1);
            if is_ev_l { sQ[qdst + (((12 + qch_sub) ^ r7) << 2) + qw_sub] = q3lo | (q3hi << 16); }

            // Fold (0.0625 * log2(e) / 127.0) = 0.000709987717 into qsr!
            let sc: f32 = am * 0.000709987717;
            if riu == gid { qsr0 = sc; }
            if riu == gid + 8 { qsr1 = sc; }
        } else {
            let qdst: u32 = ru * 64;
            sQ[qdst + lane] = 0; sQ[qdst + 32 + lane] = 0;
        }
    }

    var o00_0: f32 = 0.0; var o00_1: f32 = 0.0; var o00_2: f32 = 0.0; var o00_3: f32 = 0.0;
    var o01_0: f32 = 0.0; var o01_1: f32 = 0.0; var o01_2: f32 = 0.0; var o01_3: f32 = 0.0;
    var o02_0: f32 = 0.0; var o02_1: f32 = 0.0; var o02_2: f32 = 0.0; var o02_3: f32 = 0.0;
    var o03_0: f32 = 0.0; var o03_1: f32 = 0.0; var o03_2: f32 = 0.0; var o03_3: f32 = 0.0;
    var o04_0: f32 = 0.0; var o04_1: f32 = 0.0; var o04_2: f32 = 0.0; var o04_3: f32 = 0.0;
    var o05_0: f32 = 0.0; var o05_1: f32 = 0.0; var o05_2: f32 = 0.0; var o05_3: f32 = 0.0;
    var o06_0: f32 = 0.0; var o06_1: f32 = 0.0; var o06_2: f32 = 0.0; var o06_3: f32 = 0.0;
    var o07_0: f32 = 0.0; var o07_1: f32 = 0.0; var o07_2: f32 = 0.0; var o07_3: f32 = 0.0;
    var o08_0: f32 = 0.0; var o08_1: f32 = 0.0; var o08_2: f32 = 0.0; var o08_3: f32 = 0.0;
    var o09_0: f32 = 0.0; var o09_1: f32 = 0.0; var o09_2: f32 = 0.0; var o09_3: f32 = 0.0;
    var o10_0: f32 = 0.0; var o10_1: f32 = 0.0; var o10_2: f32 = 0.0; var o10_3: f32 = 0.0;
    var o11_0: f32 = 0.0; var o11_1: f32 = 0.0; var o11_2: f32 = 0.0; var o11_3: f32 = 0.0;
    var o12_0: f32 = 0.0; var o12_1: f32 = 0.0; var o12_2: f32 = 0.0; var o12_3: f32 = 0.0;
    var o13_0: f32 = 0.0; var o13_1: f32 = 0.0; var o13_2: f32 = 0.0; var o13_3: f32 = 0.0;
    var o14_0: f32 = 0.0; var o14_1: f32 = 0.0; var o14_2: f32 = 0.0; var o14_3: f32 = 0.0;
    var o15_0: f32 = 0.0; var o15_1: f32 = 0.0; var o15_2: f32 = 0.0; var o15_3: f32 = 0.0;
    var o16_0: f32 = 0.0; var o16_1: f32 = 0.0; var o16_2: f32 = 0.0; var o16_3: f32 = 0.0;
    var o17_0: f32 = 0.0; var o17_1: f32 = 0.0; var o17_2: f32 = 0.0; var o17_3: f32 = 0.0;
    var o18_0: f32 = 0.0; var o18_1: f32 = 0.0; var o18_2: f32 = 0.0; var o18_3: f32 = 0.0;
    var o19_0: f32 = 0.0; var o19_1: f32 = 0.0; var o19_2: f32 = 0.0; var o19_3: f32 = 0.0;
    var o20_0: f32 = 0.0; var o20_1: f32 = 0.0; var o20_2: f32 = 0.0; var o20_3: f32 = 0.0;
    var o21_0: f32 = 0.0; var o21_1: f32 = 0.0; var o21_2: f32 = 0.0; var o21_3: f32 = 0.0;
    var o22_0: f32 = 0.0; var o22_1: f32 = 0.0; var o22_2: f32 = 0.0; var o22_3: f32 = 0.0;
    var o23_0: f32 = 0.0; var o23_1: f32 = 0.0; var o23_2: f32 = 0.0; var o23_3: f32 = 0.0;
    var o24_0: f32 = 0.0; var o24_1: f32 = 0.0; var o24_2: f32 = 0.0; var o24_3: f32 = 0.0;
    var o25_0: f32 = 0.0; var o25_1: f32 = 0.0; var o25_2: f32 = 0.0; var o25_3: f32 = 0.0;
    var o26_0: f32 = 0.0; var o26_1: f32 = 0.0; var o26_2: f32 = 0.0; var o26_3: f32 = 0.0;
    var o27_0: f32 = 0.0; var o27_1: f32 = 0.0; var o27_2: f32 = 0.0; var o27_3: f32 = 0.0;
    var o28_0: f32 = 0.0; var o28_1: f32 = 0.0; var o28_2: f32 = 0.0; var o28_3: f32 = 0.0;
    var o29_0: f32 = 0.0; var o29_1: f32 = 0.0; var o29_2: f32 = 0.0; var o29_3: f32 = 0.0;
    var o30_0: f32 = 0.0; var o30_1: f32 = 0.0; var o30_2: f32 = 0.0; var o30_3: f32 = 0.0;
    var o31_0: f32 = 0.0; var o31_1: f32 = 0.0; var o31_2: f32 = 0.0; var o31_3: f32 = 0.0;
    var m0: f32 = -1.0e30; var l0: f32 = 0.0;
    var m1: f32 = -1.0e30; var l1: f32 = 0.0;

    let r0: u32 = wy * 16 + gid;
    let r1: u32 = r0 + 8;
    let pr0: u32 = pos0 + (r0 >> 3);
    let pr1: u32 = pos0 + (r1 >> 3);
    let kv_head_v4: u32 = kvh * n_blk64 * 1040;

    // Precomputed cp.async16 offsets for K (64x32 u32) and V (128x16 u32)
    let kr0: u32 = lx >> 3; let kc: u32 = lx & 7;
    let ksw: u32 = (kc ^ (kr0 & 7)) << 2;
    let kd0: u32 = kr0 * 32 + ksw;
    let kd1: u32 = (kr0 + 32) * 32 + ksw;
    let ks0: u32 = kr0 * 8 + kc;
    let ks1: u32 = (kr0 + 32) * 8 + kc;

    let vr0: u32 = lx >> 2; let vc: u32 = lx & 3;
    let vsw: u32 = (vc ^ ((vr0 >> 1) & 3)) << 2;
    let vd0: u32 = vr0 * 16 + vsw;
    let vd1: u32 = (vr0 + 64) * 16 + vsw;
    let vs0: u32 = vr0 * 4 + vc;
    let vs1: u32 = (vr0 + 64) * 4 + vc;

    // Precomputed ldmatrix.x4 indices for Q, K, V (0 bank conflicts!)
    let qa_row: u32 = wy * 16 + (lane & 15);
    let qa_r7: u32 = qa_row & 7;
    let qa_ch: u32 = (lane >> 4) & 1;
    let qa_base: u32 = qa_row * 64;

    let kb_row: u32 = (lane & 7) + (((lane >> 4) & 1) << 3);
    let kb_r7: u32 = kb_row & 7;
    let kb_ch: u32 = (lane >> 3) & 1;

    let vb_row: u32 = kb_row;
    let vb_sw: u32 = ((vb_row >> 1) & 3) << 2;
    let vb_ch: u32 = kb_ch;
    let tid_h: u32 = tid >> 1;
    let tid_ev: bool = (tid & 1) == 0;

    // Prologue: issue K_lo(0) into Stage 0!
    gpu_cp_async16(sKV, 0 + kd0, K_i8, kv_head_v4 + ks0);
    gpu_cp_async16(sKV, 0 + kd1, K_i8, kv_head_v4 + ks1);
    gpu_cp_async_commit();

    var kb: u32 = 0;
    while kb < n_kb {
        let k0: u32 = kb * 64;
        let blk_v4: u32 = kv_head_v4 + kb * 1040;
        let warp_act: bool = k0 <= pr1;
        let warp_full: bool = (k0 + 63) <= pr0;

        // Wait K_lo(kb) in Stage 0, immediately issue K_hi(kb) into Stage 1!
        gpu_cp_async_wait0();
        gpu_barrier();
        gpu_cp_async16(sKV, 2048 + kd0, K_i8, blk_v4 + 512 + ks0);
        gpu_cp_async16(sKV, 2048 + kd1, K_i8, blk_v4 + 512 + ks1);
        gpu_cp_async_commit();

        // 0x4B400000 = 1262485504 -> exact biased FP32 12582912.0 + s32 with ZERO I2FP!
        var s0_0: i32 = 1262485504; var s0_1: i32 = 1262485504; var s0_2: i32 = 1262485504; var s0_3: i32 = 1262485504;
        var s1_0: i32 = 1262485504; var s1_1: i32 = 1262485504; var s1_2: i32 = 1262485504; var s1_3: i32 = 1262485504;
        var s2_0: i32 = 1262485504; var s2_1: i32 = 1262485504; var s2_2: i32 = 1262485504; var s2_3: i32 = 1262485504;
        var s3_0: i32 = 1262485504; var s3_1: i32 = 1262485504; var s3_2: i32 = 1262485504; var s3_3: i32 = 1262485504;
        var s4_0: i32 = 1262485504; var s4_1: i32 = 1262485504; var s4_2: i32 = 1262485504; var s4_3: i32 = 1262485504;
        var s5_0: i32 = 1262485504; var s5_1: i32 = 1262485504; var s5_2: i32 = 1262485504; var s5_3: i32 = 1262485504;
        var s6_0: i32 = 1262485504; var s6_1: i32 = 1262485504; var s6_2: i32 = 1262485504; var s6_3: i32 = 1262485504;
        var s7_0: i32 = 1262485504; var s7_1: i32 = 1262485504; var s7_2: i32 = 1262485504; var s7_3: i32 = 1262485504;

        if warp_act {
            var a0: u32 = 0; var a1: u32 = 0; var a2: u32 = 0; var a3: u32 = 0;
            var b0: u32 = 0; var b1: u32 = 0; var b2: u32 = 0; var b3: u32 = 0;
            gpu_ldmatrix_x4(a0, a1, a2, a3, sQ, qa_base + (((0 + qa_ch) ^ qa_r7) << 2));
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 0 + (0 + kb_row) * 32 + (((0 + kb_ch) ^ kb_r7) << 2));
            gpu_mma_i8_16x8x32(s0_0, s0_1, s0_2, s0_3, a0, a1, a2, a3, b0, b1);
            gpu_mma_i8_16x8x32(s1_0, s1_1, s1_2, s1_3, a0, a1, a2, a3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 0 + (16 + kb_row) * 32 + (((0 + kb_ch) ^ kb_r7) << 2));
            gpu_mma_i8_16x8x32(s2_0, s2_1, s2_2, s2_3, a0, a1, a2, a3, b0, b1);
            gpu_mma_i8_16x8x32(s3_0, s3_1, s3_2, s3_3, a0, a1, a2, a3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 0 + (32 + kb_row) * 32 + (((0 + kb_ch) ^ kb_r7) << 2));
            gpu_mma_i8_16x8x32(s4_0, s4_1, s4_2, s4_3, a0, a1, a2, a3, b0, b1);
            gpu_mma_i8_16x8x32(s5_0, s5_1, s5_2, s5_3, a0, a1, a2, a3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 0 + (48 + kb_row) * 32 + (((0 + kb_ch) ^ kb_r7) << 2));
            gpu_mma_i8_16x8x32(s6_0, s6_1, s6_2, s6_3, a0, a1, a2, a3, b0, b1);
            gpu_mma_i8_16x8x32(s7_0, s7_1, s7_2, s7_3, a0, a1, a2, a3, b2, b3);
            gpu_ldmatrix_x4(a0, a1, a2, a3, sQ, qa_base + (((2 + qa_ch) ^ qa_r7) << 2));
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 0 + (0 + kb_row) * 32 + (((2 + kb_ch) ^ kb_r7) << 2));
            gpu_mma_i8_16x8x32(s0_0, s0_1, s0_2, s0_3, a0, a1, a2, a3, b0, b1);
            gpu_mma_i8_16x8x32(s1_0, s1_1, s1_2, s1_3, a0, a1, a2, a3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 0 + (16 + kb_row) * 32 + (((2 + kb_ch) ^ kb_r7) << 2));
            gpu_mma_i8_16x8x32(s2_0, s2_1, s2_2, s2_3, a0, a1, a2, a3, b0, b1);
            gpu_mma_i8_16x8x32(s3_0, s3_1, s3_2, s3_3, a0, a1, a2, a3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 0 + (32 + kb_row) * 32 + (((2 + kb_ch) ^ kb_r7) << 2));
            gpu_mma_i8_16x8x32(s4_0, s4_1, s4_2, s4_3, a0, a1, a2, a3, b0, b1);
            gpu_mma_i8_16x8x32(s5_0, s5_1, s5_2, s5_3, a0, a1, a2, a3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 0 + (48 + kb_row) * 32 + (((2 + kb_ch) ^ kb_r7) << 2));
            gpu_mma_i8_16x8x32(s6_0, s6_1, s6_2, s6_3, a0, a1, a2, a3, b0, b1);
            gpu_mma_i8_16x8x32(s7_0, s7_1, s7_2, s7_3, a0, a1, a2, a3, b2, b3);
            gpu_ldmatrix_x4(a0, a1, a2, a3, sQ, qa_base + (((4 + qa_ch) ^ qa_r7) << 2));
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 0 + (0 + kb_row) * 32 + (((4 + kb_ch) ^ kb_r7) << 2));
            gpu_mma_i8_16x8x32(s0_0, s0_1, s0_2, s0_3, a0, a1, a2, a3, b0, b1);
            gpu_mma_i8_16x8x32(s1_0, s1_1, s1_2, s1_3, a0, a1, a2, a3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 0 + (16 + kb_row) * 32 + (((4 + kb_ch) ^ kb_r7) << 2));
            gpu_mma_i8_16x8x32(s2_0, s2_1, s2_2, s2_3, a0, a1, a2, a3, b0, b1);
            gpu_mma_i8_16x8x32(s3_0, s3_1, s3_2, s3_3, a0, a1, a2, a3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 0 + (32 + kb_row) * 32 + (((4 + kb_ch) ^ kb_r7) << 2));
            gpu_mma_i8_16x8x32(s4_0, s4_1, s4_2, s4_3, a0, a1, a2, a3, b0, b1);
            gpu_mma_i8_16x8x32(s5_0, s5_1, s5_2, s5_3, a0, a1, a2, a3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 0 + (48 + kb_row) * 32 + (((4 + kb_ch) ^ kb_r7) << 2));
            gpu_mma_i8_16x8x32(s6_0, s6_1, s6_2, s6_3, a0, a1, a2, a3, b0, b1);
            gpu_mma_i8_16x8x32(s7_0, s7_1, s7_2, s7_3, a0, a1, a2, a3, b2, b3);
            gpu_ldmatrix_x4(a0, a1, a2, a3, sQ, qa_base + (((6 + qa_ch) ^ qa_r7) << 2));
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 0 + (0 + kb_row) * 32 + (((6 + kb_ch) ^ kb_r7) << 2));
            gpu_mma_i8_16x8x32(s0_0, s0_1, s0_2, s0_3, a0, a1, a2, a3, b0, b1);
            gpu_mma_i8_16x8x32(s1_0, s1_1, s1_2, s1_3, a0, a1, a2, a3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 0 + (16 + kb_row) * 32 + (((6 + kb_ch) ^ kb_r7) << 2));
            gpu_mma_i8_16x8x32(s2_0, s2_1, s2_2, s2_3, a0, a1, a2, a3, b0, b1);
            gpu_mma_i8_16x8x32(s3_0, s3_1, s3_2, s3_3, a0, a1, a2, a3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 0 + (32 + kb_row) * 32 + (((6 + kb_ch) ^ kb_r7) << 2));
            gpu_mma_i8_16x8x32(s4_0, s4_1, s4_2, s4_3, a0, a1, a2, a3, b0, b1);
            gpu_mma_i8_16x8x32(s5_0, s5_1, s5_2, s5_3, a0, a1, a2, a3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 0 + (48 + kb_row) * 32 + (((6 + kb_ch) ^ kb_r7) << 2));
            gpu_mma_i8_16x8x32(s6_0, s6_1, s6_2, s6_3, a0, a1, a2, a3, b0, b1);
            gpu_mma_i8_16x8x32(s7_0, s7_1, s7_2, s7_3, a0, a1, a2, a3, b2, b3);
        }
        // Wait K_hi(kb) in Stage 1, immediately issue V_lo(kb) into Stage 0!
        gpu_cp_async_wait0();
        gpu_barrier();
        gpu_cp_async16(sKV, 0 + vd0, V_i8, blk_v4 + vs0);
        gpu_cp_async16(sKV, 0 + vd1, V_i8, blk_v4 + vs1);
        gpu_cp_async_commit();

        if warp_act {
            var a0: u32 = 0; var a1: u32 = 0; var a2: u32 = 0; var a3: u32 = 0;
            var b0: u32 = 0; var b1: u32 = 0; var b2: u32 = 0; var b3: u32 = 0;
            gpu_ldmatrix_x4(a0, a1, a2, a3, sQ, qa_base + (((8 + qa_ch) ^ qa_r7) << 2));
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 2048 + (0 + kb_row) * 32 + (((0 + kb_ch) ^ kb_r7) << 2));
            gpu_mma_i8_16x8x32(s0_0, s0_1, s0_2, s0_3, a0, a1, a2, a3, b0, b1);
            gpu_mma_i8_16x8x32(s1_0, s1_1, s1_2, s1_3, a0, a1, a2, a3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 2048 + (16 + kb_row) * 32 + (((0 + kb_ch) ^ kb_r7) << 2));
            gpu_mma_i8_16x8x32(s2_0, s2_1, s2_2, s2_3, a0, a1, a2, a3, b0, b1);
            gpu_mma_i8_16x8x32(s3_0, s3_1, s3_2, s3_3, a0, a1, a2, a3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 2048 + (32 + kb_row) * 32 + (((0 + kb_ch) ^ kb_r7) << 2));
            gpu_mma_i8_16x8x32(s4_0, s4_1, s4_2, s4_3, a0, a1, a2, a3, b0, b1);
            gpu_mma_i8_16x8x32(s5_0, s5_1, s5_2, s5_3, a0, a1, a2, a3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 2048 + (48 + kb_row) * 32 + (((0 + kb_ch) ^ kb_r7) << 2));
            gpu_mma_i8_16x8x32(s6_0, s6_1, s6_2, s6_3, a0, a1, a2, a3, b0, b1);
            gpu_mma_i8_16x8x32(s7_0, s7_1, s7_2, s7_3, a0, a1, a2, a3, b2, b3);
            gpu_ldmatrix_x4(a0, a1, a2, a3, sQ, qa_base + (((10 + qa_ch) ^ qa_r7) << 2));
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 2048 + (0 + kb_row) * 32 + (((2 + kb_ch) ^ kb_r7) << 2));
            gpu_mma_i8_16x8x32(s0_0, s0_1, s0_2, s0_3, a0, a1, a2, a3, b0, b1);
            gpu_mma_i8_16x8x32(s1_0, s1_1, s1_2, s1_3, a0, a1, a2, a3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 2048 + (16 + kb_row) * 32 + (((2 + kb_ch) ^ kb_r7) << 2));
            gpu_mma_i8_16x8x32(s2_0, s2_1, s2_2, s2_3, a0, a1, a2, a3, b0, b1);
            gpu_mma_i8_16x8x32(s3_0, s3_1, s3_2, s3_3, a0, a1, a2, a3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 2048 + (32 + kb_row) * 32 + (((2 + kb_ch) ^ kb_r7) << 2));
            gpu_mma_i8_16x8x32(s4_0, s4_1, s4_2, s4_3, a0, a1, a2, a3, b0, b1);
            gpu_mma_i8_16x8x32(s5_0, s5_1, s5_2, s5_3, a0, a1, a2, a3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 2048 + (48 + kb_row) * 32 + (((2 + kb_ch) ^ kb_r7) << 2));
            gpu_mma_i8_16x8x32(s6_0, s6_1, s6_2, s6_3, a0, a1, a2, a3, b0, b1);
            gpu_mma_i8_16x8x32(s7_0, s7_1, s7_2, s7_3, a0, a1, a2, a3, b2, b3);
            gpu_ldmatrix_x4(a0, a1, a2, a3, sQ, qa_base + (((12 + qa_ch) ^ qa_r7) << 2));
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 2048 + (0 + kb_row) * 32 + (((4 + kb_ch) ^ kb_r7) << 2));
            gpu_mma_i8_16x8x32(s0_0, s0_1, s0_2, s0_3, a0, a1, a2, a3, b0, b1);
            gpu_mma_i8_16x8x32(s1_0, s1_1, s1_2, s1_3, a0, a1, a2, a3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 2048 + (16 + kb_row) * 32 + (((4 + kb_ch) ^ kb_r7) << 2));
            gpu_mma_i8_16x8x32(s2_0, s2_1, s2_2, s2_3, a0, a1, a2, a3, b0, b1);
            gpu_mma_i8_16x8x32(s3_0, s3_1, s3_2, s3_3, a0, a1, a2, a3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 2048 + (32 + kb_row) * 32 + (((4 + kb_ch) ^ kb_r7) << 2));
            gpu_mma_i8_16x8x32(s4_0, s4_1, s4_2, s4_3, a0, a1, a2, a3, b0, b1);
            gpu_mma_i8_16x8x32(s5_0, s5_1, s5_2, s5_3, a0, a1, a2, a3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 2048 + (48 + kb_row) * 32 + (((4 + kb_ch) ^ kb_r7) << 2));
            gpu_mma_i8_16x8x32(s6_0, s6_1, s6_2, s6_3, a0, a1, a2, a3, b0, b1);
            gpu_mma_i8_16x8x32(s7_0, s7_1, s7_2, s7_3, a0, a1, a2, a3, b2, b3);
            gpu_ldmatrix_x4(a0, a1, a2, a3, sQ, qa_base + (((14 + qa_ch) ^ qa_r7) << 2));
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 2048 + (0 + kb_row) * 32 + (((6 + kb_ch) ^ kb_r7) << 2));
            gpu_mma_i8_16x8x32(s0_0, s0_1, s0_2, s0_3, a0, a1, a2, a3, b0, b1);
            gpu_mma_i8_16x8x32(s1_0, s1_1, s1_2, s1_3, a0, a1, a2, a3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 2048 + (16 + kb_row) * 32 + (((6 + kb_ch) ^ kb_r7) << 2));
            gpu_mma_i8_16x8x32(s2_0, s2_1, s2_2, s2_3, a0, a1, a2, a3, b0, b1);
            gpu_mma_i8_16x8x32(s3_0, s3_1, s3_2, s3_3, a0, a1, a2, a3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 2048 + (32 + kb_row) * 32 + (((6 + kb_ch) ^ kb_r7) << 2));
            gpu_mma_i8_16x8x32(s4_0, s4_1, s4_2, s4_3, a0, a1, a2, a3, b0, b1);
            gpu_mma_i8_16x8x32(s5_0, s5_1, s5_2, s5_3, a0, a1, a2, a3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 2048 + (48 + kb_row) * 32 + (((6 + kb_ch) ^ kb_r7) << 2));
            gpu_mma_i8_16x8x32(s6_0, s6_1, s6_2, s6_3, a0, a1, a2, a3, b0, b1);
            gpu_mma_i8_16x8x32(s7_0, s7_1, s7_2, s7_3, a0, a1, a2, a3, b2, b3);
        }
        var al0: f32 = 1.0; var al1: f32 = 1.0;
        var st0: f32 = 0.0; var st1: f32 = 0.0;
        var pa0_0: u32 = 0; var pa0_1: u32 = 0; var pa0_2: u32 = 0; var pa0_3: u32 = 0;
        var pa1_0: u32 = 0; var pa1_1: u32 = 0; var pa1_2: u32 = 0; var pa1_3: u32 = 0;
        if warp_act {
            let ksc_b: u32 = blk_v4 + 1024;
            let kv0: UVec4 = K_i8[ksc_b + 0 + tid_h];
            let ks0a: f32 = gpu_u32_to_f32(if tid_ev { kv0.x } else { kv0.z });
            let ks0b: f32 = gpu_u32_to_f32(if tid_ev { kv0.y } else { kv0.w });
            var f0_0: f32 = (gpu_u32_to_f32(s0_0 as u32) - 12582912.0) * (qsr0 * ks0a);
            var f0_1: f32 = (gpu_u32_to_f32(s0_1 as u32) - 12582912.0) * (qsr0 * ks0b);
            var f0_2: f32 = (gpu_u32_to_f32(s0_2 as u32) - 12582912.0) * (qsr1 * ks0a);
            var f0_3: f32 = (gpu_u32_to_f32(s0_3 as u32) - 12582912.0) * (qsr1 * ks0b);
            let kv1: UVec4 = K_i8[ksc_b + 2 + tid_h];
            let ks1a: f32 = gpu_u32_to_f32(if tid_ev { kv1.x } else { kv1.z });
            let ks1b: f32 = gpu_u32_to_f32(if tid_ev { kv1.y } else { kv1.w });
            var f1_0: f32 = (gpu_u32_to_f32(s1_0 as u32) - 12582912.0) * (qsr0 * ks1a);
            var f1_1: f32 = (gpu_u32_to_f32(s1_1 as u32) - 12582912.0) * (qsr0 * ks1b);
            var f1_2: f32 = (gpu_u32_to_f32(s1_2 as u32) - 12582912.0) * (qsr1 * ks1a);
            var f1_3: f32 = (gpu_u32_to_f32(s1_3 as u32) - 12582912.0) * (qsr1 * ks1b);
            let kv2: UVec4 = K_i8[ksc_b + 4 + tid_h];
            let ks2a: f32 = gpu_u32_to_f32(if tid_ev { kv2.x } else { kv2.z });
            let ks2b: f32 = gpu_u32_to_f32(if tid_ev { kv2.y } else { kv2.w });
            var f2_0: f32 = (gpu_u32_to_f32(s2_0 as u32) - 12582912.0) * (qsr0 * ks2a);
            var f2_1: f32 = (gpu_u32_to_f32(s2_1 as u32) - 12582912.0) * (qsr0 * ks2b);
            var f2_2: f32 = (gpu_u32_to_f32(s2_2 as u32) - 12582912.0) * (qsr1 * ks2a);
            var f2_3: f32 = (gpu_u32_to_f32(s2_3 as u32) - 12582912.0) * (qsr1 * ks2b);
            let kv3: UVec4 = K_i8[ksc_b + 6 + tid_h];
            let ks3a: f32 = gpu_u32_to_f32(if tid_ev { kv3.x } else { kv3.z });
            let ks3b: f32 = gpu_u32_to_f32(if tid_ev { kv3.y } else { kv3.w });
            var f3_0: f32 = (gpu_u32_to_f32(s3_0 as u32) - 12582912.0) * (qsr0 * ks3a);
            var f3_1: f32 = (gpu_u32_to_f32(s3_1 as u32) - 12582912.0) * (qsr0 * ks3b);
            var f3_2: f32 = (gpu_u32_to_f32(s3_2 as u32) - 12582912.0) * (qsr1 * ks3a);
            var f3_3: f32 = (gpu_u32_to_f32(s3_3 as u32) - 12582912.0) * (qsr1 * ks3b);
            let kv4: UVec4 = K_i8[ksc_b + 8 + tid_h];
            let ks4a: f32 = gpu_u32_to_f32(if tid_ev { kv4.x } else { kv4.z });
            let ks4b: f32 = gpu_u32_to_f32(if tid_ev { kv4.y } else { kv4.w });
            var f4_0: f32 = (gpu_u32_to_f32(s4_0 as u32) - 12582912.0) * (qsr0 * ks4a);
            var f4_1: f32 = (gpu_u32_to_f32(s4_1 as u32) - 12582912.0) * (qsr0 * ks4b);
            var f4_2: f32 = (gpu_u32_to_f32(s4_2 as u32) - 12582912.0) * (qsr1 * ks4a);
            var f4_3: f32 = (gpu_u32_to_f32(s4_3 as u32) - 12582912.0) * (qsr1 * ks4b);
            let kv5: UVec4 = K_i8[ksc_b + 10 + tid_h];
            let ks5a: f32 = gpu_u32_to_f32(if tid_ev { kv5.x } else { kv5.z });
            let ks5b: f32 = gpu_u32_to_f32(if tid_ev { kv5.y } else { kv5.w });
            var f5_0: f32 = (gpu_u32_to_f32(s5_0 as u32) - 12582912.0) * (qsr0 * ks5a);
            var f5_1: f32 = (gpu_u32_to_f32(s5_1 as u32) - 12582912.0) * (qsr0 * ks5b);
            var f5_2: f32 = (gpu_u32_to_f32(s5_2 as u32) - 12582912.0) * (qsr1 * ks5a);
            var f5_3: f32 = (gpu_u32_to_f32(s5_3 as u32) - 12582912.0) * (qsr1 * ks5b);
            let kv6: UVec4 = K_i8[ksc_b + 12 + tid_h];
            let ks6a: f32 = gpu_u32_to_f32(if tid_ev { kv6.x } else { kv6.z });
            let ks6b: f32 = gpu_u32_to_f32(if tid_ev { kv6.y } else { kv6.w });
            var f6_0: f32 = (gpu_u32_to_f32(s6_0 as u32) - 12582912.0) * (qsr0 * ks6a);
            var f6_1: f32 = (gpu_u32_to_f32(s6_1 as u32) - 12582912.0) * (qsr0 * ks6b);
            var f6_2: f32 = (gpu_u32_to_f32(s6_2 as u32) - 12582912.0) * (qsr1 * ks6a);
            var f6_3: f32 = (gpu_u32_to_f32(s6_3 as u32) - 12582912.0) * (qsr1 * ks6b);
            let kv7: UVec4 = K_i8[ksc_b + 14 + tid_h];
            let ks7a: f32 = gpu_u32_to_f32(if tid_ev { kv7.x } else { kv7.z });
            let ks7b: f32 = gpu_u32_to_f32(if tid_ev { kv7.y } else { kv7.w });
            var f7_0: f32 = (gpu_u32_to_f32(s7_0 as u32) - 12582912.0) * (qsr0 * ks7a);
            var f7_1: f32 = (gpu_u32_to_f32(s7_1 as u32) - 12582912.0) * (qsr0 * ks7b);
            var f7_2: f32 = (gpu_u32_to_f32(s7_2 as u32) - 12582912.0) * (qsr1 * ks7a);
            var f7_3: f32 = (gpu_u32_to_f32(s7_3 as u32) - 12582912.0) * (qsr1 * ks7b);
            if !warp_full {
                let c0_t: u32 = k0 + tid * 2;
                if c0_t + 0 > pr0 { f0_0 = -1.0e30; } if c0_t + 1 > pr0 { f0_1 = -1.0e30; }
                if c0_t + 0 > pr1 { f0_2 = -1.0e30; } if c0_t + 1 > pr1 { f0_3 = -1.0e30; }
                if c0_t + 8 > pr0 { f1_0 = -1.0e30; } if c0_t + 9 > pr0 { f1_1 = -1.0e30; }
                if c0_t + 8 > pr1 { f1_2 = -1.0e30; } if c0_t + 9 > pr1 { f1_3 = -1.0e30; }
                if c0_t + 16 > pr0 { f2_0 = -1.0e30; } if c0_t + 17 > pr0 { f2_1 = -1.0e30; }
                if c0_t + 16 > pr1 { f2_2 = -1.0e30; } if c0_t + 17 > pr1 { f2_3 = -1.0e30; }
                if c0_t + 24 > pr0 { f3_0 = -1.0e30; } if c0_t + 25 > pr0 { f3_1 = -1.0e30; }
                if c0_t + 24 > pr1 { f3_2 = -1.0e30; } if c0_t + 25 > pr1 { f3_3 = -1.0e30; }
                if c0_t + 32 > pr0 { f4_0 = -1.0e30; } if c0_t + 33 > pr0 { f4_1 = -1.0e30; }
                if c0_t + 32 > pr1 { f4_2 = -1.0e30; } if c0_t + 33 > pr1 { f4_3 = -1.0e30; }
                if c0_t + 40 > pr0 { f5_0 = -1.0e30; } if c0_t + 41 > pr0 { f5_1 = -1.0e30; }
                if c0_t + 40 > pr1 { f5_2 = -1.0e30; } if c0_t + 41 > pr1 { f5_3 = -1.0e30; }
                if c0_t + 48 > pr0 { f6_0 = -1.0e30; } if c0_t + 49 > pr0 { f6_1 = -1.0e30; }
                if c0_t + 48 > pr1 { f6_2 = -1.0e30; } if c0_t + 49 > pr1 { f6_3 = -1.0e30; }
                if c0_t + 56 > pr0 { f7_0 = -1.0e30; } if c0_t + 57 > pr0 { f7_1 = -1.0e30; }
                if c0_t + 56 > pr1 { f7_2 = -1.0e30; } if c0_t + 57 > pr1 { f7_3 = -1.0e30; }
            }
            var bm0: f32 = f0_0; if f0_1 > bm0 { bm0 = f0_1; }
            var bm1: f32 = f0_2; if f0_3 > bm1 { bm1 = f0_3; }
            if f1_0 > bm0 { bm0 = f1_0; } if f1_1 > bm0 { bm0 = f1_1; }
            if f1_2 > bm1 { bm1 = f1_2; } if f1_3 > bm1 { bm1 = f1_3; }
            if f2_0 > bm0 { bm0 = f2_0; } if f2_1 > bm0 { bm0 = f2_1; }
            if f2_2 > bm1 { bm1 = f2_2; } if f2_3 > bm1 { bm1 = f2_3; }
            if f3_0 > bm0 { bm0 = f3_0; } if f3_1 > bm0 { bm0 = f3_1; }
            if f3_2 > bm1 { bm1 = f3_2; } if f3_3 > bm1 { bm1 = f3_3; }
            if f4_0 > bm0 { bm0 = f4_0; } if f4_1 > bm0 { bm0 = f4_1; }
            if f4_2 > bm1 { bm1 = f4_2; } if f4_3 > bm1 { bm1 = f4_3; }
            if f5_0 > bm0 { bm0 = f5_0; } if f5_1 > bm0 { bm0 = f5_1; }
            if f5_2 > bm1 { bm1 = f5_2; } if f5_3 > bm1 { bm1 = f5_3; }
            if f6_0 > bm0 { bm0 = f6_0; } if f6_1 > bm0 { bm0 = f6_1; }
            if f6_2 > bm1 { bm1 = f6_2; } if f6_3 > bm1 { bm1 = f6_3; }
            if f7_0 > bm0 { bm0 = f7_0; } if f7_1 > bm0 { bm0 = f7_1; }
            if f7_2 > bm1 { bm1 = f7_2; } if f7_3 > bm1 { bm1 = f7_3; }
            let t1_0: f32 = gpu_shfl_xor(bm0, 1); if t1_0 > bm0 { bm0 = t1_0; }
            let t2_0: f32 = gpu_shfl_xor(bm0, 2); if t2_0 > bm0 { bm0 = t2_0; }
            let t1_1: f32 = gpu_shfl_xor(bm1, 1); if t1_1 > bm1 { bm1 = t1_1; }
            let t2_1: f32 = gpu_shfl_xor(bm1, 2); if t2_1 > bm1 { bm1 = t2_1; }
            let mn0: f32 = if bm0 > m0 { bm0 } else { m0 };
            let mn1: f32 = if bm1 > m1 { bm1 } else { m1 };
            al0 = if m0 > -1.0e20 { gpu_exp2(m0 - mn0) } else { 0.0 };
            al1 = if m1 > -1.0e20 { gpu_exp2(m1 - mn1) } else { 0.0 };
            m0 = mn0; m1 = mn1;
            var ls0: f32 = 0.0; var ls1: f32 = 0.0;
            if !warp_full {
                f0_0 = if f0_0 > -1.0e20 { gpu_exp2(f0_0 - mn0) } else { 0.0 }; ls0 = ls0 + f0_0;
                f0_1 = if f0_1 > -1.0e20 { gpu_exp2(f0_1 - mn0) } else { 0.0 }; ls0 = ls0 + f0_1;
                f0_2 = if f0_2 > -1.0e20 { gpu_exp2(f0_2 - mn1) } else { 0.0 }; ls1 = ls1 + f0_2;
                f0_3 = if f0_3 > -1.0e20 { gpu_exp2(f0_3 - mn1) } else { 0.0 }; ls1 = ls1 + f0_3;
                f1_0 = if f1_0 > -1.0e20 { gpu_exp2(f1_0 - mn0) } else { 0.0 }; ls0 = ls0 + f1_0;
                f1_1 = if f1_1 > -1.0e20 { gpu_exp2(f1_1 - mn0) } else { 0.0 }; ls0 = ls0 + f1_1;
                f1_2 = if f1_2 > -1.0e20 { gpu_exp2(f1_2 - mn1) } else { 0.0 }; ls1 = ls1 + f1_2;
                f1_3 = if f1_3 > -1.0e20 { gpu_exp2(f1_3 - mn1) } else { 0.0 }; ls1 = ls1 + f1_3;
                f2_0 = if f2_0 > -1.0e20 { gpu_exp2(f2_0 - mn0) } else { 0.0 }; ls0 = ls0 + f2_0;
                f2_1 = if f2_1 > -1.0e20 { gpu_exp2(f2_1 - mn0) } else { 0.0 }; ls0 = ls0 + f2_1;
                f2_2 = if f2_2 > -1.0e20 { gpu_exp2(f2_2 - mn1) } else { 0.0 }; ls1 = ls1 + f2_2;
                f2_3 = if f2_3 > -1.0e20 { gpu_exp2(f2_3 - mn1) } else { 0.0 }; ls1 = ls1 + f2_3;
                f3_0 = if f3_0 > -1.0e20 { gpu_exp2(f3_0 - mn0) } else { 0.0 }; ls0 = ls0 + f3_0;
                f3_1 = if f3_1 > -1.0e20 { gpu_exp2(f3_1 - mn0) } else { 0.0 }; ls0 = ls0 + f3_1;
                f3_2 = if f3_2 > -1.0e20 { gpu_exp2(f3_2 - mn1) } else { 0.0 }; ls1 = ls1 + f3_2;
                f3_3 = if f3_3 > -1.0e20 { gpu_exp2(f3_3 - mn1) } else { 0.0 }; ls1 = ls1 + f3_3;
                f4_0 = if f4_0 > -1.0e20 { gpu_exp2(f4_0 - mn0) } else { 0.0 }; ls0 = ls0 + f4_0;
                f4_1 = if f4_1 > -1.0e20 { gpu_exp2(f4_1 - mn0) } else { 0.0 }; ls0 = ls0 + f4_1;
                f4_2 = if f4_2 > -1.0e20 { gpu_exp2(f4_2 - mn1) } else { 0.0 }; ls1 = ls1 + f4_2;
                f4_3 = if f4_3 > -1.0e20 { gpu_exp2(f4_3 - mn1) } else { 0.0 }; ls1 = ls1 + f4_3;
                f5_0 = if f5_0 > -1.0e20 { gpu_exp2(f5_0 - mn0) } else { 0.0 }; ls0 = ls0 + f5_0;
                f5_1 = if f5_1 > -1.0e20 { gpu_exp2(f5_1 - mn0) } else { 0.0 }; ls0 = ls0 + f5_1;
                f5_2 = if f5_2 > -1.0e20 { gpu_exp2(f5_2 - mn1) } else { 0.0 }; ls1 = ls1 + f5_2;
                f5_3 = if f5_3 > -1.0e20 { gpu_exp2(f5_3 - mn1) } else { 0.0 }; ls1 = ls1 + f5_3;
                f6_0 = if f6_0 > -1.0e20 { gpu_exp2(f6_0 - mn0) } else { 0.0 }; ls0 = ls0 + f6_0;
                f6_1 = if f6_1 > -1.0e20 { gpu_exp2(f6_1 - mn0) } else { 0.0 }; ls0 = ls0 + f6_1;
                f6_2 = if f6_2 > -1.0e20 { gpu_exp2(f6_2 - mn1) } else { 0.0 }; ls1 = ls1 + f6_2;
                f6_3 = if f6_3 > -1.0e20 { gpu_exp2(f6_3 - mn1) } else { 0.0 }; ls1 = ls1 + f6_3;
                f7_0 = if f7_0 > -1.0e20 { gpu_exp2(f7_0 - mn0) } else { 0.0 }; ls0 = ls0 + f7_0;
                f7_1 = if f7_1 > -1.0e20 { gpu_exp2(f7_1 - mn0) } else { 0.0 }; ls0 = ls0 + f7_1;
                f7_2 = if f7_2 > -1.0e20 { gpu_exp2(f7_2 - mn1) } else { 0.0 }; ls1 = ls1 + f7_2;
                f7_3 = if f7_3 > -1.0e20 { gpu_exp2(f7_3 - mn1) } else { 0.0 }; ls1 = ls1 + f7_3;
            } else {
                f0_0 = gpu_exp2(f0_0 - mn0); ls0 = ls0 + f0_0;
                f0_1 = gpu_exp2(f0_1 - mn0); ls0 = ls0 + f0_1;
                f0_2 = gpu_exp2(f0_2 - mn1); ls1 = ls1 + f0_2;
                f0_3 = gpu_exp2(f0_3 - mn1); ls1 = ls1 + f0_3;
                f1_0 = gpu_exp2(f1_0 - mn0); ls0 = ls0 + f1_0;
                f1_1 = gpu_exp2(f1_1 - mn0); ls0 = ls0 + f1_1;
                f1_2 = gpu_exp2(f1_2 - mn1); ls1 = ls1 + f1_2;
                f1_3 = gpu_exp2(f1_3 - mn1); ls1 = ls1 + f1_3;
                f2_0 = gpu_exp2(f2_0 - mn0); ls0 = ls0 + f2_0;
                f2_1 = gpu_exp2(f2_1 - mn0); ls0 = ls0 + f2_1;
                f2_2 = gpu_exp2(f2_2 - mn1); ls1 = ls1 + f2_2;
                f2_3 = gpu_exp2(f2_3 - mn1); ls1 = ls1 + f2_3;
                f3_0 = gpu_exp2(f3_0 - mn0); ls0 = ls0 + f3_0;
                f3_1 = gpu_exp2(f3_1 - mn0); ls0 = ls0 + f3_1;
                f3_2 = gpu_exp2(f3_2 - mn1); ls1 = ls1 + f3_2;
                f3_3 = gpu_exp2(f3_3 - mn1); ls1 = ls1 + f3_3;
                f4_0 = gpu_exp2(f4_0 - mn0); ls0 = ls0 + f4_0;
                f4_1 = gpu_exp2(f4_1 - mn0); ls0 = ls0 + f4_1;
                f4_2 = gpu_exp2(f4_2 - mn1); ls1 = ls1 + f4_2;
                f4_3 = gpu_exp2(f4_3 - mn1); ls1 = ls1 + f4_3;
                f5_0 = gpu_exp2(f5_0 - mn0); ls0 = ls0 + f5_0;
                f5_1 = gpu_exp2(f5_1 - mn0); ls0 = ls0 + f5_1;
                f5_2 = gpu_exp2(f5_2 - mn1); ls1 = ls1 + f5_2;
                f5_3 = gpu_exp2(f5_3 - mn1); ls1 = ls1 + f5_3;
                f6_0 = gpu_exp2(f6_0 - mn0); ls0 = ls0 + f6_0;
                f6_1 = gpu_exp2(f6_1 - mn0); ls0 = ls0 + f6_1;
                f6_2 = gpu_exp2(f6_2 - mn1); ls1 = ls1 + f6_2;
                f6_3 = gpu_exp2(f6_3 - mn1); ls1 = ls1 + f6_3;
                f7_0 = gpu_exp2(f7_0 - mn0); ls0 = ls0 + f7_0;
                f7_1 = gpu_exp2(f7_1 - mn0); ls0 = ls0 + f7_1;
                f7_2 = gpu_exp2(f7_2 - mn1); ls1 = ls1 + f7_2;
                f7_3 = gpu_exp2(f7_3 - mn1); ls1 = ls1 + f7_3;
            }
            l0 = l0 * al0 + ls0;
            l1 = l1 * al1 + ls1;

            // Single-pass P * V_sc -> u8x4 via gpu_pack_u8x4_f32 (0 F2I! 8 u32 reused across all 256 dims!)
            let vsc_b: u32 = blk_v4 + 1024;
            let vv0: UVec4 = V_i8[vsc_b + 0 + tid_h];
            let vs0a: f32 = gpu_u32_to_f32(if tid_ev { vv0.x } else { vv0.z });
            let vs0b: f32 = gpu_u32_to_f32(if tid_ev { vv0.y } else { vv0.w });
            f0_0 = f0_0 * vs0a; f0_1 = f0_1 * vs0b; f0_2 = f0_2 * vs0a; f0_3 = f0_3 * vs0b;
            let vv1: UVec4 = V_i8[vsc_b + 2 + tid_h];
            let vs1a: f32 = gpu_u32_to_f32(if tid_ev { vv1.x } else { vv1.z });
            let vs1b: f32 = gpu_u32_to_f32(if tid_ev { vv1.y } else { vv1.w });
            f1_0 = f1_0 * vs1a; f1_1 = f1_1 * vs1b; f1_2 = f1_2 * vs1a; f1_3 = f1_3 * vs1b;
            let vv2: UVec4 = V_i8[vsc_b + 4 + tid_h];
            let vs2a: f32 = gpu_u32_to_f32(if tid_ev { vv2.x } else { vv2.z });
            let vs2b: f32 = gpu_u32_to_f32(if tid_ev { vv2.y } else { vv2.w });
            f2_0 = f2_0 * vs2a; f2_1 = f2_1 * vs2b; f2_2 = f2_2 * vs2a; f2_3 = f2_3 * vs2b;
            let vv3: UVec4 = V_i8[vsc_b + 6 + tid_h];
            let vs3a: f32 = gpu_u32_to_f32(if tid_ev { vv3.x } else { vv3.z });
            let vs3b: f32 = gpu_u32_to_f32(if tid_ev { vv3.y } else { vv3.w });
            f3_0 = f3_0 * vs3a; f3_1 = f3_1 * vs3b; f3_2 = f3_2 * vs3a; f3_3 = f3_3 * vs3b;
            let vv4: UVec4 = V_i8[vsc_b + 8 + tid_h];
            let vs4a: f32 = gpu_u32_to_f32(if tid_ev { vv4.x } else { vv4.z });
            let vs4b: f32 = gpu_u32_to_f32(if tid_ev { vv4.y } else { vv4.w });
            f4_0 = f4_0 * vs4a; f4_1 = f4_1 * vs4b; f4_2 = f4_2 * vs4a; f4_3 = f4_3 * vs4b;
            let vv5: UVec4 = V_i8[vsc_b + 10 + tid_h];
            let vs5a: f32 = gpu_u32_to_f32(if tid_ev { vv5.x } else { vv5.z });
            let vs5b: f32 = gpu_u32_to_f32(if tid_ev { vv5.y } else { vv5.w });
            f5_0 = f5_0 * vs5a; f5_1 = f5_1 * vs5b; f5_2 = f5_2 * vs5a; f5_3 = f5_3 * vs5b;
            let vv6: UVec4 = V_i8[vsc_b + 12 + tid_h];
            let vs6a: f32 = gpu_u32_to_f32(if tid_ev { vv6.x } else { vv6.z });
            let vs6b: f32 = gpu_u32_to_f32(if tid_ev { vv6.y } else { vv6.w });
            f6_0 = f6_0 * vs6a; f6_1 = f6_1 * vs6b; f6_2 = f6_2 * vs6a; f6_3 = f6_3 * vs6b;
            let vv7: UVec4 = V_i8[vsc_b + 14 + tid_h];
            let vs7a: f32 = gpu_u32_to_f32(if tid_ev { vv7.x } else { vv7.z });
            let vs7b: f32 = gpu_u32_to_f32(if tid_ev { vv7.y } else { vv7.w });
            f7_0 = f7_0 * vs7a; f7_1 = f7_1 * vs7b; f7_2 = f7_2 * vs7a; f7_3 = f7_3 * vs7b;
            var rm0: f32 = f0_0; if f0_1 > rm0 { rm0 = f0_1; }
            var rm1: f32 = f0_2; if f0_3 > rm1 { rm1 = f0_3; }
            if f1_0 > rm0 { rm0 = f1_0; } if f1_1 > rm0 { rm0 = f1_1; }
            if f1_2 > rm1 { rm1 = f1_2; } if f1_3 > rm1 { rm1 = f1_3; }
            if f2_0 > rm0 { rm0 = f2_0; } if f2_1 > rm0 { rm0 = f2_1; }
            if f2_2 > rm1 { rm1 = f2_2; } if f2_3 > rm1 { rm1 = f2_3; }
            if f3_0 > rm0 { rm0 = f3_0; } if f3_1 > rm0 { rm0 = f3_1; }
            if f3_2 > rm1 { rm1 = f3_2; } if f3_3 > rm1 { rm1 = f3_3; }
            if f4_0 > rm0 { rm0 = f4_0; } if f4_1 > rm0 { rm0 = f4_1; }
            if f4_2 > rm1 { rm1 = f4_2; } if f4_3 > rm1 { rm1 = f4_3; }
            if f5_0 > rm0 { rm0 = f5_0; } if f5_1 > rm0 { rm0 = f5_1; }
            if f5_2 > rm1 { rm1 = f5_2; } if f5_3 > rm1 { rm1 = f5_3; }
            if f6_0 > rm0 { rm0 = f6_0; } if f6_1 > rm0 { rm0 = f6_1; }
            if f6_2 > rm1 { rm1 = f6_2; } if f6_3 > rm1 { rm1 = f6_3; }
            if f7_0 > rm0 { rm0 = f7_0; } if f7_1 > rm0 { rm0 = f7_1; }
            if f7_2 > rm1 { rm1 = f7_2; } if f7_3 > rm1 { rm1 = f7_3; }
            let r1a: f32 = gpu_shfl_xor(rm0, 1); if r1a > rm0 { rm0 = r1a; }
            let r2a: f32 = gpu_shfl_xor(rm0, 2); if r2a > rm0 { rm0 = r2a; }
            let r1b: f32 = gpu_shfl_xor(rm1, 1); if r1b > rm1 { rm1 = r1b; }
            let r2b: f32 = gpu_shfl_xor(rm1, 2); if r2b > rm1 { rm1 = r2b; }
            // Use 254.95 so fmaf(p, iv, 12582912.0) NEVER exceeds 255 (0 clamp needed!)
            let iv0: f32 = if rm0 > 1.0e-30 { 254.95 / rm0 } else { 0.0 };
            let iv1: f32 = if rm1 > 1.0e-30 { 254.95 / rm1 } else { 0.0 };
            st0 = rm0 * 0.003922337713;
            st1 = rm1 * 0.003922337713;
            pa0_0 = gpu_pack_u8x4_f32(f0_0, f0_1, f1_0, f1_1, iv0);
            pa0_1 = gpu_pack_u8x4_f32(f0_2, f0_3, f1_2, f1_3, iv1);
            pa0_2 = gpu_pack_u8x4_f32(f2_0, f2_1, f3_0, f3_1, iv0);
            pa0_3 = gpu_pack_u8x4_f32(f2_2, f2_3, f3_2, f3_3, iv1);
            pa1_0 = gpu_pack_u8x4_f32(f4_0, f4_1, f5_0, f5_1, iv0);
            pa1_1 = gpu_pack_u8x4_f32(f4_2, f4_3, f5_2, f5_3, iv1);
            pa1_2 = gpu_pack_u8x4_f32(f6_0, f6_1, f7_0, f7_1, iv0);
            pa1_3 = gpu_pack_u8x4_f32(f6_2, f6_3, f7_2, f7_3, iv1);
        }

        // Rescale O ONLY when al < 0.9999 (skipped on ~90% of KV tiles at long context!)
        if warp_act && kb > 0 {
            if al0 < 0.9999 {
                o00_0 = o00_0 * al0; o00_1 = o00_1 * al0;
                o01_0 = o01_0 * al0; o01_1 = o01_1 * al0;
                o02_0 = o02_0 * al0; o02_1 = o02_1 * al0;
                o03_0 = o03_0 * al0; o03_1 = o03_1 * al0;
                o04_0 = o04_0 * al0; o04_1 = o04_1 * al0;
                o05_0 = o05_0 * al0; o05_1 = o05_1 * al0;
                o06_0 = o06_0 * al0; o06_1 = o06_1 * al0;
                o07_0 = o07_0 * al0; o07_1 = o07_1 * al0;
                o08_0 = o08_0 * al0; o08_1 = o08_1 * al0;
                o09_0 = o09_0 * al0; o09_1 = o09_1 * al0;
                o10_0 = o10_0 * al0; o10_1 = o10_1 * al0;
                o11_0 = o11_0 * al0; o11_1 = o11_1 * al0;
                o12_0 = o12_0 * al0; o12_1 = o12_1 * al0;
                o13_0 = o13_0 * al0; o13_1 = o13_1 * al0;
                o14_0 = o14_0 * al0; o14_1 = o14_1 * al0;
                o15_0 = o15_0 * al0; o15_1 = o15_1 * al0;
                o16_0 = o16_0 * al0; o16_1 = o16_1 * al0;
                o17_0 = o17_0 * al0; o17_1 = o17_1 * al0;
                o18_0 = o18_0 * al0; o18_1 = o18_1 * al0;
                o19_0 = o19_0 * al0; o19_1 = o19_1 * al0;
                o20_0 = o20_0 * al0; o20_1 = o20_1 * al0;
                o21_0 = o21_0 * al0; o21_1 = o21_1 * al0;
                o22_0 = o22_0 * al0; o22_1 = o22_1 * al0;
                o23_0 = o23_0 * al0; o23_1 = o23_1 * al0;
                o24_0 = o24_0 * al0; o24_1 = o24_1 * al0;
                o25_0 = o25_0 * al0; o25_1 = o25_1 * al0;
                o26_0 = o26_0 * al0; o26_1 = o26_1 * al0;
                o27_0 = o27_0 * al0; o27_1 = o27_1 * al0;
                o28_0 = o28_0 * al0; o28_1 = o28_1 * al0;
                o29_0 = o29_0 * al0; o29_1 = o29_1 * al0;
                o30_0 = o30_0 * al0; o30_1 = o30_1 * al0;
                o31_0 = o31_0 * al0; o31_1 = o31_1 * al0;
            }
            if al1 < 0.9999 {
                o00_2 = o00_2 * al1; o00_3 = o00_3 * al1;
                o01_2 = o01_2 * al1; o01_3 = o01_3 * al1;
                o02_2 = o02_2 * al1; o02_3 = o02_3 * al1;
                o03_2 = o03_2 * al1; o03_3 = o03_3 * al1;
                o04_2 = o04_2 * al1; o04_3 = o04_3 * al1;
                o05_2 = o05_2 * al1; o05_3 = o05_3 * al1;
                o06_2 = o06_2 * al1; o06_3 = o06_3 * al1;
                o07_2 = o07_2 * al1; o07_3 = o07_3 * al1;
                o08_2 = o08_2 * al1; o08_3 = o08_3 * al1;
                o09_2 = o09_2 * al1; o09_3 = o09_3 * al1;
                o10_2 = o10_2 * al1; o10_3 = o10_3 * al1;
                o11_2 = o11_2 * al1; o11_3 = o11_3 * al1;
                o12_2 = o12_2 * al1; o12_3 = o12_3 * al1;
                o13_2 = o13_2 * al1; o13_3 = o13_3 * al1;
                o14_2 = o14_2 * al1; o14_3 = o14_3 * al1;
                o15_2 = o15_2 * al1; o15_3 = o15_3 * al1;
                o16_2 = o16_2 * al1; o16_3 = o16_3 * al1;
                o17_2 = o17_2 * al1; o17_3 = o17_3 * al1;
                o18_2 = o18_2 * al1; o18_3 = o18_3 * al1;
                o19_2 = o19_2 * al1; o19_3 = o19_3 * al1;
                o20_2 = o20_2 * al1; o20_3 = o20_3 * al1;
                o21_2 = o21_2 * al1; o21_3 = o21_3 * al1;
                o22_2 = o22_2 * al1; o22_3 = o22_3 * al1;
                o23_2 = o23_2 * al1; o23_3 = o23_3 * al1;
                o24_2 = o24_2 * al1; o24_3 = o24_3 * al1;
                o25_2 = o25_2 * al1; o25_3 = o25_3 * al1;
                o26_2 = o26_2 * al1; o26_3 = o26_3 * al1;
                o27_2 = o27_2 * al1; o27_3 = o27_3 * al1;
                o28_2 = o28_2 * al1; o28_3 = o28_3 * al1;
                o29_2 = o29_2 * al1; o29_3 = o29_3 * al1;
                o30_2 = o30_2 * al1; o30_3 = o30_3 * al1;
                o31_2 = o31_2 * al1; o31_3 = o31_3 * al1;
            }
        }

        // Wait V_lo(kb) in Stage 0, immediately issue V_hi(kb) into Stage 1!
        gpu_cp_async_wait0();
        gpu_barrier();
        gpu_cp_async16(sKV, 2048 + vd0, V_i8, blk_v4 + 512 + vs0);
        gpu_cp_async16(sKV, 2048 + vd1, V_i8, blk_v4 + 512 + vs1);
        gpu_cp_async_commit();

        if warp_act {
            var b0: u32 = 0; var b1: u32 = 0; var b2: u32 = 0; var b3: u32 = 0;
            var c0_0: i32 = 0; var c0_1: i32 = 0; var c0_2: i32 = 0; var c0_3: i32 = 0;
            var c1_0: i32 = 0; var c1_1: i32 = 0; var c1_2: i32 = 0; var c1_3: i32 = 0;
            c0_0 = 1262485504; c0_1 = 1262485504; c0_2 = 1262485504; c0_3 = 1262485504;
            c1_0 = 1262485504; c1_1 = 1262485504; c1_2 = 1262485504; c1_3 = 1262485504;
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 0 + (0 + vb_row) * 16 + ((vb_ch << 2) ^ vb_sw));
            gpu_mma_u8s8_16x8x32(c0_0, c0_1, c0_2, c0_3, pa0_0, pa0_1, pa0_2, pa0_3, b0, b1);
            gpu_mma_u8s8_16x8x32(c1_0, c1_1, c1_2, c1_3, pa0_0, pa0_1, pa0_2, pa0_3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 0 + (0 + vb_row) * 16 + (((2 + vb_ch) << 2) ^ vb_sw));
            gpu_mma_u8s8_16x8x32(c0_0, c0_1, c0_2, c0_3, pa1_0, pa1_1, pa1_2, pa1_3, b0, b1);
            gpu_mma_u8s8_16x8x32(c1_0, c1_1, c1_2, c1_3, pa1_0, pa1_1, pa1_2, pa1_3, b2, b3);
            o00_0 = o00_0 + (gpu_u32_to_f32(c0_0 as u32) - 12582912.0) * st0;
            o00_1 = o00_1 + (gpu_u32_to_f32(c0_1 as u32) - 12582912.0) * st0;
            o00_2 = o00_2 + (gpu_u32_to_f32(c0_2 as u32) - 12582912.0) * st1;
            o00_3 = o00_3 + (gpu_u32_to_f32(c0_3 as u32) - 12582912.0) * st1;
            o01_0 = o01_0 + (gpu_u32_to_f32(c1_0 as u32) - 12582912.0) * st0;
            o01_1 = o01_1 + (gpu_u32_to_f32(c1_1 as u32) - 12582912.0) * st0;
            o01_2 = o01_2 + (gpu_u32_to_f32(c1_2 as u32) - 12582912.0) * st1;
            o01_3 = o01_3 + (gpu_u32_to_f32(c1_3 as u32) - 12582912.0) * st1;
            c0_0 = 1262485504; c0_1 = 1262485504; c0_2 = 1262485504; c0_3 = 1262485504;
            c1_0 = 1262485504; c1_1 = 1262485504; c1_2 = 1262485504; c1_3 = 1262485504;
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 0 + (16 + vb_row) * 16 + ((vb_ch << 2) ^ vb_sw));
            gpu_mma_u8s8_16x8x32(c0_0, c0_1, c0_2, c0_3, pa0_0, pa0_1, pa0_2, pa0_3, b0, b1);
            gpu_mma_u8s8_16x8x32(c1_0, c1_1, c1_2, c1_3, pa0_0, pa0_1, pa0_2, pa0_3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 0 + (16 + vb_row) * 16 + (((2 + vb_ch) << 2) ^ vb_sw));
            gpu_mma_u8s8_16x8x32(c0_0, c0_1, c0_2, c0_3, pa1_0, pa1_1, pa1_2, pa1_3, b0, b1);
            gpu_mma_u8s8_16x8x32(c1_0, c1_1, c1_2, c1_3, pa1_0, pa1_1, pa1_2, pa1_3, b2, b3);
            o02_0 = o02_0 + (gpu_u32_to_f32(c0_0 as u32) - 12582912.0) * st0;
            o02_1 = o02_1 + (gpu_u32_to_f32(c0_1 as u32) - 12582912.0) * st0;
            o02_2 = o02_2 + (gpu_u32_to_f32(c0_2 as u32) - 12582912.0) * st1;
            o02_3 = o02_3 + (gpu_u32_to_f32(c0_3 as u32) - 12582912.0) * st1;
            o03_0 = o03_0 + (gpu_u32_to_f32(c1_0 as u32) - 12582912.0) * st0;
            o03_1 = o03_1 + (gpu_u32_to_f32(c1_1 as u32) - 12582912.0) * st0;
            o03_2 = o03_2 + (gpu_u32_to_f32(c1_2 as u32) - 12582912.0) * st1;
            o03_3 = o03_3 + (gpu_u32_to_f32(c1_3 as u32) - 12582912.0) * st1;
            c0_0 = 1262485504; c0_1 = 1262485504; c0_2 = 1262485504; c0_3 = 1262485504;
            c1_0 = 1262485504; c1_1 = 1262485504; c1_2 = 1262485504; c1_3 = 1262485504;
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 0 + (32 + vb_row) * 16 + ((vb_ch << 2) ^ vb_sw));
            gpu_mma_u8s8_16x8x32(c0_0, c0_1, c0_2, c0_3, pa0_0, pa0_1, pa0_2, pa0_3, b0, b1);
            gpu_mma_u8s8_16x8x32(c1_0, c1_1, c1_2, c1_3, pa0_0, pa0_1, pa0_2, pa0_3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 0 + (32 + vb_row) * 16 + (((2 + vb_ch) << 2) ^ vb_sw));
            gpu_mma_u8s8_16x8x32(c0_0, c0_1, c0_2, c0_3, pa1_0, pa1_1, pa1_2, pa1_3, b0, b1);
            gpu_mma_u8s8_16x8x32(c1_0, c1_1, c1_2, c1_3, pa1_0, pa1_1, pa1_2, pa1_3, b2, b3);
            o04_0 = o04_0 + (gpu_u32_to_f32(c0_0 as u32) - 12582912.0) * st0;
            o04_1 = o04_1 + (gpu_u32_to_f32(c0_1 as u32) - 12582912.0) * st0;
            o04_2 = o04_2 + (gpu_u32_to_f32(c0_2 as u32) - 12582912.0) * st1;
            o04_3 = o04_3 + (gpu_u32_to_f32(c0_3 as u32) - 12582912.0) * st1;
            o05_0 = o05_0 + (gpu_u32_to_f32(c1_0 as u32) - 12582912.0) * st0;
            o05_1 = o05_1 + (gpu_u32_to_f32(c1_1 as u32) - 12582912.0) * st0;
            o05_2 = o05_2 + (gpu_u32_to_f32(c1_2 as u32) - 12582912.0) * st1;
            o05_3 = o05_3 + (gpu_u32_to_f32(c1_3 as u32) - 12582912.0) * st1;
            c0_0 = 1262485504; c0_1 = 1262485504; c0_2 = 1262485504; c0_3 = 1262485504;
            c1_0 = 1262485504; c1_1 = 1262485504; c1_2 = 1262485504; c1_3 = 1262485504;
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 0 + (48 + vb_row) * 16 + ((vb_ch << 2) ^ vb_sw));
            gpu_mma_u8s8_16x8x32(c0_0, c0_1, c0_2, c0_3, pa0_0, pa0_1, pa0_2, pa0_3, b0, b1);
            gpu_mma_u8s8_16x8x32(c1_0, c1_1, c1_2, c1_3, pa0_0, pa0_1, pa0_2, pa0_3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 0 + (48 + vb_row) * 16 + (((2 + vb_ch) << 2) ^ vb_sw));
            gpu_mma_u8s8_16x8x32(c0_0, c0_1, c0_2, c0_3, pa1_0, pa1_1, pa1_2, pa1_3, b0, b1);
            gpu_mma_u8s8_16x8x32(c1_0, c1_1, c1_2, c1_3, pa1_0, pa1_1, pa1_2, pa1_3, b2, b3);
            o06_0 = o06_0 + (gpu_u32_to_f32(c0_0 as u32) - 12582912.0) * st0;
            o06_1 = o06_1 + (gpu_u32_to_f32(c0_1 as u32) - 12582912.0) * st0;
            o06_2 = o06_2 + (gpu_u32_to_f32(c0_2 as u32) - 12582912.0) * st1;
            o06_3 = o06_3 + (gpu_u32_to_f32(c0_3 as u32) - 12582912.0) * st1;
            o07_0 = o07_0 + (gpu_u32_to_f32(c1_0 as u32) - 12582912.0) * st0;
            o07_1 = o07_1 + (gpu_u32_to_f32(c1_1 as u32) - 12582912.0) * st0;
            o07_2 = o07_2 + (gpu_u32_to_f32(c1_2 as u32) - 12582912.0) * st1;
            o07_3 = o07_3 + (gpu_u32_to_f32(c1_3 as u32) - 12582912.0) * st1;
            c0_0 = 1262485504; c0_1 = 1262485504; c0_2 = 1262485504; c0_3 = 1262485504;
            c1_0 = 1262485504; c1_1 = 1262485504; c1_2 = 1262485504; c1_3 = 1262485504;
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 0 + (64 + vb_row) * 16 + ((vb_ch << 2) ^ vb_sw));
            gpu_mma_u8s8_16x8x32(c0_0, c0_1, c0_2, c0_3, pa0_0, pa0_1, pa0_2, pa0_3, b0, b1);
            gpu_mma_u8s8_16x8x32(c1_0, c1_1, c1_2, c1_3, pa0_0, pa0_1, pa0_2, pa0_3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 0 + (64 + vb_row) * 16 + (((2 + vb_ch) << 2) ^ vb_sw));
            gpu_mma_u8s8_16x8x32(c0_0, c0_1, c0_2, c0_3, pa1_0, pa1_1, pa1_2, pa1_3, b0, b1);
            gpu_mma_u8s8_16x8x32(c1_0, c1_1, c1_2, c1_3, pa1_0, pa1_1, pa1_2, pa1_3, b2, b3);
            o08_0 = o08_0 + (gpu_u32_to_f32(c0_0 as u32) - 12582912.0) * st0;
            o08_1 = o08_1 + (gpu_u32_to_f32(c0_1 as u32) - 12582912.0) * st0;
            o08_2 = o08_2 + (gpu_u32_to_f32(c0_2 as u32) - 12582912.0) * st1;
            o08_3 = o08_3 + (gpu_u32_to_f32(c0_3 as u32) - 12582912.0) * st1;
            o09_0 = o09_0 + (gpu_u32_to_f32(c1_0 as u32) - 12582912.0) * st0;
            o09_1 = o09_1 + (gpu_u32_to_f32(c1_1 as u32) - 12582912.0) * st0;
            o09_2 = o09_2 + (gpu_u32_to_f32(c1_2 as u32) - 12582912.0) * st1;
            o09_3 = o09_3 + (gpu_u32_to_f32(c1_3 as u32) - 12582912.0) * st1;
            c0_0 = 1262485504; c0_1 = 1262485504; c0_2 = 1262485504; c0_3 = 1262485504;
            c1_0 = 1262485504; c1_1 = 1262485504; c1_2 = 1262485504; c1_3 = 1262485504;
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 0 + (80 + vb_row) * 16 + ((vb_ch << 2) ^ vb_sw));
            gpu_mma_u8s8_16x8x32(c0_0, c0_1, c0_2, c0_3, pa0_0, pa0_1, pa0_2, pa0_3, b0, b1);
            gpu_mma_u8s8_16x8x32(c1_0, c1_1, c1_2, c1_3, pa0_0, pa0_1, pa0_2, pa0_3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 0 + (80 + vb_row) * 16 + (((2 + vb_ch) << 2) ^ vb_sw));
            gpu_mma_u8s8_16x8x32(c0_0, c0_1, c0_2, c0_3, pa1_0, pa1_1, pa1_2, pa1_3, b0, b1);
            gpu_mma_u8s8_16x8x32(c1_0, c1_1, c1_2, c1_3, pa1_0, pa1_1, pa1_2, pa1_3, b2, b3);
            o10_0 = o10_0 + (gpu_u32_to_f32(c0_0 as u32) - 12582912.0) * st0;
            o10_1 = o10_1 + (gpu_u32_to_f32(c0_1 as u32) - 12582912.0) * st0;
            o10_2 = o10_2 + (gpu_u32_to_f32(c0_2 as u32) - 12582912.0) * st1;
            o10_3 = o10_3 + (gpu_u32_to_f32(c0_3 as u32) - 12582912.0) * st1;
            o11_0 = o11_0 + (gpu_u32_to_f32(c1_0 as u32) - 12582912.0) * st0;
            o11_1 = o11_1 + (gpu_u32_to_f32(c1_1 as u32) - 12582912.0) * st0;
            o11_2 = o11_2 + (gpu_u32_to_f32(c1_2 as u32) - 12582912.0) * st1;
            o11_3 = o11_3 + (gpu_u32_to_f32(c1_3 as u32) - 12582912.0) * st1;
            c0_0 = 1262485504; c0_1 = 1262485504; c0_2 = 1262485504; c0_3 = 1262485504;
            c1_0 = 1262485504; c1_1 = 1262485504; c1_2 = 1262485504; c1_3 = 1262485504;
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 0 + (96 + vb_row) * 16 + ((vb_ch << 2) ^ vb_sw));
            gpu_mma_u8s8_16x8x32(c0_0, c0_1, c0_2, c0_3, pa0_0, pa0_1, pa0_2, pa0_3, b0, b1);
            gpu_mma_u8s8_16x8x32(c1_0, c1_1, c1_2, c1_3, pa0_0, pa0_1, pa0_2, pa0_3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 0 + (96 + vb_row) * 16 + (((2 + vb_ch) << 2) ^ vb_sw));
            gpu_mma_u8s8_16x8x32(c0_0, c0_1, c0_2, c0_3, pa1_0, pa1_1, pa1_2, pa1_3, b0, b1);
            gpu_mma_u8s8_16x8x32(c1_0, c1_1, c1_2, c1_3, pa1_0, pa1_1, pa1_2, pa1_3, b2, b3);
            o12_0 = o12_0 + (gpu_u32_to_f32(c0_0 as u32) - 12582912.0) * st0;
            o12_1 = o12_1 + (gpu_u32_to_f32(c0_1 as u32) - 12582912.0) * st0;
            o12_2 = o12_2 + (gpu_u32_to_f32(c0_2 as u32) - 12582912.0) * st1;
            o12_3 = o12_3 + (gpu_u32_to_f32(c0_3 as u32) - 12582912.0) * st1;
            o13_0 = o13_0 + (gpu_u32_to_f32(c1_0 as u32) - 12582912.0) * st0;
            o13_1 = o13_1 + (gpu_u32_to_f32(c1_1 as u32) - 12582912.0) * st0;
            o13_2 = o13_2 + (gpu_u32_to_f32(c1_2 as u32) - 12582912.0) * st1;
            o13_3 = o13_3 + (gpu_u32_to_f32(c1_3 as u32) - 12582912.0) * st1;
            c0_0 = 1262485504; c0_1 = 1262485504; c0_2 = 1262485504; c0_3 = 1262485504;
            c1_0 = 1262485504; c1_1 = 1262485504; c1_2 = 1262485504; c1_3 = 1262485504;
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 0 + (112 + vb_row) * 16 + ((vb_ch << 2) ^ vb_sw));
            gpu_mma_u8s8_16x8x32(c0_0, c0_1, c0_2, c0_3, pa0_0, pa0_1, pa0_2, pa0_3, b0, b1);
            gpu_mma_u8s8_16x8x32(c1_0, c1_1, c1_2, c1_3, pa0_0, pa0_1, pa0_2, pa0_3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 0 + (112 + vb_row) * 16 + (((2 + vb_ch) << 2) ^ vb_sw));
            gpu_mma_u8s8_16x8x32(c0_0, c0_1, c0_2, c0_3, pa1_0, pa1_1, pa1_2, pa1_3, b0, b1);
            gpu_mma_u8s8_16x8x32(c1_0, c1_1, c1_2, c1_3, pa1_0, pa1_1, pa1_2, pa1_3, b2, b3);
            o14_0 = o14_0 + (gpu_u32_to_f32(c0_0 as u32) - 12582912.0) * st0;
            o14_1 = o14_1 + (gpu_u32_to_f32(c0_1 as u32) - 12582912.0) * st0;
            o14_2 = o14_2 + (gpu_u32_to_f32(c0_2 as u32) - 12582912.0) * st1;
            o14_3 = o14_3 + (gpu_u32_to_f32(c0_3 as u32) - 12582912.0) * st1;
            o15_0 = o15_0 + (gpu_u32_to_f32(c1_0 as u32) - 12582912.0) * st0;
            o15_1 = o15_1 + (gpu_u32_to_f32(c1_1 as u32) - 12582912.0) * st0;
            o15_2 = o15_2 + (gpu_u32_to_f32(c1_2 as u32) - 12582912.0) * st1;
            o15_3 = o15_3 + (gpu_u32_to_f32(c1_3 as u32) - 12582912.0) * st1;
        }
        // Wait V_hi(kb) in Stage 1, immediately issue K_lo(kb+1) into Stage 0!
        gpu_cp_async_wait0();
        gpu_barrier();
        let nkb: u32 = kb + 1;
        if nkb < n_kb {
            let nblk_v4: u32 = kv_head_v4 + nkb * 1040;
            gpu_cp_async16(sKV, 0 + kd0, K_i8, nblk_v4 + ks0);
            gpu_cp_async16(sKV, 0 + kd1, K_i8, nblk_v4 + ks1);
            gpu_cp_async_commit();
        }

        if warp_act {
            var b0: u32 = 0; var b1: u32 = 0; var b2: u32 = 0; var b3: u32 = 0;
            var c0_0: i32 = 0; var c0_1: i32 = 0; var c0_2: i32 = 0; var c0_3: i32 = 0;
            var c1_0: i32 = 0; var c1_1: i32 = 0; var c1_2: i32 = 0; var c1_3: i32 = 0;
            c0_0 = 1262485504; c0_1 = 1262485504; c0_2 = 1262485504; c0_3 = 1262485504;
            c1_0 = 1262485504; c1_1 = 1262485504; c1_2 = 1262485504; c1_3 = 1262485504;
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 2048 + (0 + vb_row) * 16 + ((vb_ch << 2) ^ vb_sw));
            gpu_mma_u8s8_16x8x32(c0_0, c0_1, c0_2, c0_3, pa0_0, pa0_1, pa0_2, pa0_3, b0, b1);
            gpu_mma_u8s8_16x8x32(c1_0, c1_1, c1_2, c1_3, pa0_0, pa0_1, pa0_2, pa0_3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 2048 + (0 + vb_row) * 16 + (((2 + vb_ch) << 2) ^ vb_sw));
            gpu_mma_u8s8_16x8x32(c0_0, c0_1, c0_2, c0_3, pa1_0, pa1_1, pa1_2, pa1_3, b0, b1);
            gpu_mma_u8s8_16x8x32(c1_0, c1_1, c1_2, c1_3, pa1_0, pa1_1, pa1_2, pa1_3, b2, b3);
            o16_0 = o16_0 + (gpu_u32_to_f32(c0_0 as u32) - 12582912.0) * st0;
            o16_1 = o16_1 + (gpu_u32_to_f32(c0_1 as u32) - 12582912.0) * st0;
            o16_2 = o16_2 + (gpu_u32_to_f32(c0_2 as u32) - 12582912.0) * st1;
            o16_3 = o16_3 + (gpu_u32_to_f32(c0_3 as u32) - 12582912.0) * st1;
            o17_0 = o17_0 + (gpu_u32_to_f32(c1_0 as u32) - 12582912.0) * st0;
            o17_1 = o17_1 + (gpu_u32_to_f32(c1_1 as u32) - 12582912.0) * st0;
            o17_2 = o17_2 + (gpu_u32_to_f32(c1_2 as u32) - 12582912.0) * st1;
            o17_3 = o17_3 + (gpu_u32_to_f32(c1_3 as u32) - 12582912.0) * st1;
            c0_0 = 1262485504; c0_1 = 1262485504; c0_2 = 1262485504; c0_3 = 1262485504;
            c1_0 = 1262485504; c1_1 = 1262485504; c1_2 = 1262485504; c1_3 = 1262485504;
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 2048 + (16 + vb_row) * 16 + ((vb_ch << 2) ^ vb_sw));
            gpu_mma_u8s8_16x8x32(c0_0, c0_1, c0_2, c0_3, pa0_0, pa0_1, pa0_2, pa0_3, b0, b1);
            gpu_mma_u8s8_16x8x32(c1_0, c1_1, c1_2, c1_3, pa0_0, pa0_1, pa0_2, pa0_3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 2048 + (16 + vb_row) * 16 + (((2 + vb_ch) << 2) ^ vb_sw));
            gpu_mma_u8s8_16x8x32(c0_0, c0_1, c0_2, c0_3, pa1_0, pa1_1, pa1_2, pa1_3, b0, b1);
            gpu_mma_u8s8_16x8x32(c1_0, c1_1, c1_2, c1_3, pa1_0, pa1_1, pa1_2, pa1_3, b2, b3);
            o18_0 = o18_0 + (gpu_u32_to_f32(c0_0 as u32) - 12582912.0) * st0;
            o18_1 = o18_1 + (gpu_u32_to_f32(c0_1 as u32) - 12582912.0) * st0;
            o18_2 = o18_2 + (gpu_u32_to_f32(c0_2 as u32) - 12582912.0) * st1;
            o18_3 = o18_3 + (gpu_u32_to_f32(c0_3 as u32) - 12582912.0) * st1;
            o19_0 = o19_0 + (gpu_u32_to_f32(c1_0 as u32) - 12582912.0) * st0;
            o19_1 = o19_1 + (gpu_u32_to_f32(c1_1 as u32) - 12582912.0) * st0;
            o19_2 = o19_2 + (gpu_u32_to_f32(c1_2 as u32) - 12582912.0) * st1;
            o19_3 = o19_3 + (gpu_u32_to_f32(c1_3 as u32) - 12582912.0) * st1;
            c0_0 = 1262485504; c0_1 = 1262485504; c0_2 = 1262485504; c0_3 = 1262485504;
            c1_0 = 1262485504; c1_1 = 1262485504; c1_2 = 1262485504; c1_3 = 1262485504;
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 2048 + (32 + vb_row) * 16 + ((vb_ch << 2) ^ vb_sw));
            gpu_mma_u8s8_16x8x32(c0_0, c0_1, c0_2, c0_3, pa0_0, pa0_1, pa0_2, pa0_3, b0, b1);
            gpu_mma_u8s8_16x8x32(c1_0, c1_1, c1_2, c1_3, pa0_0, pa0_1, pa0_2, pa0_3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 2048 + (32 + vb_row) * 16 + (((2 + vb_ch) << 2) ^ vb_sw));
            gpu_mma_u8s8_16x8x32(c0_0, c0_1, c0_2, c0_3, pa1_0, pa1_1, pa1_2, pa1_3, b0, b1);
            gpu_mma_u8s8_16x8x32(c1_0, c1_1, c1_2, c1_3, pa1_0, pa1_1, pa1_2, pa1_3, b2, b3);
            o20_0 = o20_0 + (gpu_u32_to_f32(c0_0 as u32) - 12582912.0) * st0;
            o20_1 = o20_1 + (gpu_u32_to_f32(c0_1 as u32) - 12582912.0) * st0;
            o20_2 = o20_2 + (gpu_u32_to_f32(c0_2 as u32) - 12582912.0) * st1;
            o20_3 = o20_3 + (gpu_u32_to_f32(c0_3 as u32) - 12582912.0) * st1;
            o21_0 = o21_0 + (gpu_u32_to_f32(c1_0 as u32) - 12582912.0) * st0;
            o21_1 = o21_1 + (gpu_u32_to_f32(c1_1 as u32) - 12582912.0) * st0;
            o21_2 = o21_2 + (gpu_u32_to_f32(c1_2 as u32) - 12582912.0) * st1;
            o21_3 = o21_3 + (gpu_u32_to_f32(c1_3 as u32) - 12582912.0) * st1;
            c0_0 = 1262485504; c0_1 = 1262485504; c0_2 = 1262485504; c0_3 = 1262485504;
            c1_0 = 1262485504; c1_1 = 1262485504; c1_2 = 1262485504; c1_3 = 1262485504;
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 2048 + (48 + vb_row) * 16 + ((vb_ch << 2) ^ vb_sw));
            gpu_mma_u8s8_16x8x32(c0_0, c0_1, c0_2, c0_3, pa0_0, pa0_1, pa0_2, pa0_3, b0, b1);
            gpu_mma_u8s8_16x8x32(c1_0, c1_1, c1_2, c1_3, pa0_0, pa0_1, pa0_2, pa0_3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 2048 + (48 + vb_row) * 16 + (((2 + vb_ch) << 2) ^ vb_sw));
            gpu_mma_u8s8_16x8x32(c0_0, c0_1, c0_2, c0_3, pa1_0, pa1_1, pa1_2, pa1_3, b0, b1);
            gpu_mma_u8s8_16x8x32(c1_0, c1_1, c1_2, c1_3, pa1_0, pa1_1, pa1_2, pa1_3, b2, b3);
            o22_0 = o22_0 + (gpu_u32_to_f32(c0_0 as u32) - 12582912.0) * st0;
            o22_1 = o22_1 + (gpu_u32_to_f32(c0_1 as u32) - 12582912.0) * st0;
            o22_2 = o22_2 + (gpu_u32_to_f32(c0_2 as u32) - 12582912.0) * st1;
            o22_3 = o22_3 + (gpu_u32_to_f32(c0_3 as u32) - 12582912.0) * st1;
            o23_0 = o23_0 + (gpu_u32_to_f32(c1_0 as u32) - 12582912.0) * st0;
            o23_1 = o23_1 + (gpu_u32_to_f32(c1_1 as u32) - 12582912.0) * st0;
            o23_2 = o23_2 + (gpu_u32_to_f32(c1_2 as u32) - 12582912.0) * st1;
            o23_3 = o23_3 + (gpu_u32_to_f32(c1_3 as u32) - 12582912.0) * st1;
            c0_0 = 1262485504; c0_1 = 1262485504; c0_2 = 1262485504; c0_3 = 1262485504;
            c1_0 = 1262485504; c1_1 = 1262485504; c1_2 = 1262485504; c1_3 = 1262485504;
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 2048 + (64 + vb_row) * 16 + ((vb_ch << 2) ^ vb_sw));
            gpu_mma_u8s8_16x8x32(c0_0, c0_1, c0_2, c0_3, pa0_0, pa0_1, pa0_2, pa0_3, b0, b1);
            gpu_mma_u8s8_16x8x32(c1_0, c1_1, c1_2, c1_3, pa0_0, pa0_1, pa0_2, pa0_3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 2048 + (64 + vb_row) * 16 + (((2 + vb_ch) << 2) ^ vb_sw));
            gpu_mma_u8s8_16x8x32(c0_0, c0_1, c0_2, c0_3, pa1_0, pa1_1, pa1_2, pa1_3, b0, b1);
            gpu_mma_u8s8_16x8x32(c1_0, c1_1, c1_2, c1_3, pa1_0, pa1_1, pa1_2, pa1_3, b2, b3);
            o24_0 = o24_0 + (gpu_u32_to_f32(c0_0 as u32) - 12582912.0) * st0;
            o24_1 = o24_1 + (gpu_u32_to_f32(c0_1 as u32) - 12582912.0) * st0;
            o24_2 = o24_2 + (gpu_u32_to_f32(c0_2 as u32) - 12582912.0) * st1;
            o24_3 = o24_3 + (gpu_u32_to_f32(c0_3 as u32) - 12582912.0) * st1;
            o25_0 = o25_0 + (gpu_u32_to_f32(c1_0 as u32) - 12582912.0) * st0;
            o25_1 = o25_1 + (gpu_u32_to_f32(c1_1 as u32) - 12582912.0) * st0;
            o25_2 = o25_2 + (gpu_u32_to_f32(c1_2 as u32) - 12582912.0) * st1;
            o25_3 = o25_3 + (gpu_u32_to_f32(c1_3 as u32) - 12582912.0) * st1;
            c0_0 = 1262485504; c0_1 = 1262485504; c0_2 = 1262485504; c0_3 = 1262485504;
            c1_0 = 1262485504; c1_1 = 1262485504; c1_2 = 1262485504; c1_3 = 1262485504;
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 2048 + (80 + vb_row) * 16 + ((vb_ch << 2) ^ vb_sw));
            gpu_mma_u8s8_16x8x32(c0_0, c0_1, c0_2, c0_3, pa0_0, pa0_1, pa0_2, pa0_3, b0, b1);
            gpu_mma_u8s8_16x8x32(c1_0, c1_1, c1_2, c1_3, pa0_0, pa0_1, pa0_2, pa0_3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 2048 + (80 + vb_row) * 16 + (((2 + vb_ch) << 2) ^ vb_sw));
            gpu_mma_u8s8_16x8x32(c0_0, c0_1, c0_2, c0_3, pa1_0, pa1_1, pa1_2, pa1_3, b0, b1);
            gpu_mma_u8s8_16x8x32(c1_0, c1_1, c1_2, c1_3, pa1_0, pa1_1, pa1_2, pa1_3, b2, b3);
            o26_0 = o26_0 + (gpu_u32_to_f32(c0_0 as u32) - 12582912.0) * st0;
            o26_1 = o26_1 + (gpu_u32_to_f32(c0_1 as u32) - 12582912.0) * st0;
            o26_2 = o26_2 + (gpu_u32_to_f32(c0_2 as u32) - 12582912.0) * st1;
            o26_3 = o26_3 + (gpu_u32_to_f32(c0_3 as u32) - 12582912.0) * st1;
            o27_0 = o27_0 + (gpu_u32_to_f32(c1_0 as u32) - 12582912.0) * st0;
            o27_1 = o27_1 + (gpu_u32_to_f32(c1_1 as u32) - 12582912.0) * st0;
            o27_2 = o27_2 + (gpu_u32_to_f32(c1_2 as u32) - 12582912.0) * st1;
            o27_3 = o27_3 + (gpu_u32_to_f32(c1_3 as u32) - 12582912.0) * st1;
            c0_0 = 1262485504; c0_1 = 1262485504; c0_2 = 1262485504; c0_3 = 1262485504;
            c1_0 = 1262485504; c1_1 = 1262485504; c1_2 = 1262485504; c1_3 = 1262485504;
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 2048 + (96 + vb_row) * 16 + ((vb_ch << 2) ^ vb_sw));
            gpu_mma_u8s8_16x8x32(c0_0, c0_1, c0_2, c0_3, pa0_0, pa0_1, pa0_2, pa0_3, b0, b1);
            gpu_mma_u8s8_16x8x32(c1_0, c1_1, c1_2, c1_3, pa0_0, pa0_1, pa0_2, pa0_3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 2048 + (96 + vb_row) * 16 + (((2 + vb_ch) << 2) ^ vb_sw));
            gpu_mma_u8s8_16x8x32(c0_0, c0_1, c0_2, c0_3, pa1_0, pa1_1, pa1_2, pa1_3, b0, b1);
            gpu_mma_u8s8_16x8x32(c1_0, c1_1, c1_2, c1_3, pa1_0, pa1_1, pa1_2, pa1_3, b2, b3);
            o28_0 = o28_0 + (gpu_u32_to_f32(c0_0 as u32) - 12582912.0) * st0;
            o28_1 = o28_1 + (gpu_u32_to_f32(c0_1 as u32) - 12582912.0) * st0;
            o28_2 = o28_2 + (gpu_u32_to_f32(c0_2 as u32) - 12582912.0) * st1;
            o28_3 = o28_3 + (gpu_u32_to_f32(c0_3 as u32) - 12582912.0) * st1;
            o29_0 = o29_0 + (gpu_u32_to_f32(c1_0 as u32) - 12582912.0) * st0;
            o29_1 = o29_1 + (gpu_u32_to_f32(c1_1 as u32) - 12582912.0) * st0;
            o29_2 = o29_2 + (gpu_u32_to_f32(c1_2 as u32) - 12582912.0) * st1;
            o29_3 = o29_3 + (gpu_u32_to_f32(c1_3 as u32) - 12582912.0) * st1;
            c0_0 = 1262485504; c0_1 = 1262485504; c0_2 = 1262485504; c0_3 = 1262485504;
            c1_0 = 1262485504; c1_1 = 1262485504; c1_2 = 1262485504; c1_3 = 1262485504;
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 2048 + (112 + vb_row) * 16 + ((vb_ch << 2) ^ vb_sw));
            gpu_mma_u8s8_16x8x32(c0_0, c0_1, c0_2, c0_3, pa0_0, pa0_1, pa0_2, pa0_3, b0, b1);
            gpu_mma_u8s8_16x8x32(c1_0, c1_1, c1_2, c1_3, pa0_0, pa0_1, pa0_2, pa0_3, b2, b3);
            gpu_ldmatrix_x4(b0, b1, b2, b3, sKV, 2048 + (112 + vb_row) * 16 + (((2 + vb_ch) << 2) ^ vb_sw));
            gpu_mma_u8s8_16x8x32(c0_0, c0_1, c0_2, c0_3, pa1_0, pa1_1, pa1_2, pa1_3, b0, b1);
            gpu_mma_u8s8_16x8x32(c1_0, c1_1, c1_2, c1_3, pa1_0, pa1_1, pa1_2, pa1_3, b2, b3);
            o30_0 = o30_0 + (gpu_u32_to_f32(c0_0 as u32) - 12582912.0) * st0;
            o30_1 = o30_1 + (gpu_u32_to_f32(c0_1 as u32) - 12582912.0) * st0;
            o30_2 = o30_2 + (gpu_u32_to_f32(c0_2 as u32) - 12582912.0) * st1;
            o30_3 = o30_3 + (gpu_u32_to_f32(c0_3 as u32) - 12582912.0) * st1;
            o31_0 = o31_0 + (gpu_u32_to_f32(c1_0 as u32) - 12582912.0) * st0;
            o31_1 = o31_1 + (gpu_u32_to_f32(c1_1 as u32) - 12582912.0) * st0;
            o31_2 = o31_2 + (gpu_u32_to_f32(c1_2 as u32) - 12582912.0) * st1;
            o31_3 = o31_3 + (gpu_u32_to_f32(c1_3 as u32) - 12582912.0) * st1;
        }
        kb = nkb;
    }

    // 4. Final quad sum of l0/l1 + write normalized & sigmoid-gated FP32 Out_f32[B * 4096]!
    l0 = l0 + gpu_shfl_xor(l0, 1); l0 = l0 + gpu_shfl_xor(l0, 2);
    l1 = l1 + gpu_shfl_xor(l1, 1); l1 = l1 + gpu_shfl_xor(l1, 2);
    let tb0: u32 = r0 >> 3; let qh0: u32 = kvh * 8 + (r0 & 7);
    let tb1: u32 = r1 >> 3; let qh1: u32 = kvh * 8 + (r1 & 7);
    let c0_base: u32 = tid * 2;
    let c1_base: u32 = c0_base + 1;
    if tb0 < n_tok_wg {
        let il0: f32 = if l0 > 0.0 { 1.0 / l0 } else { 0.0 };
        let ob0: u32 = ((b0 + tb0) * 16 + qh0) * 256;
        let gb0: u32 = ((b0 + tb0) * 16 + qh0) * 256 + 128;
        let g0_00: u32 = Q_full[gb0 + 0 + tid];
        Out_f32[ob0 + 0 + c0_base] = (o00_0 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g0_00)));
        Out_f32[ob0 + 0 + c1_base] = (o00_1 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g0_00)));
        let g0_01: u32 = Q_full[gb0 + 4 + tid];
        Out_f32[ob0 + 8 + c0_base] = (o01_0 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g0_01)));
        Out_f32[ob0 + 8 + c1_base] = (o01_1 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g0_01)));
        let g0_02: u32 = Q_full[gb0 + 8 + tid];
        Out_f32[ob0 + 16 + c0_base] = (o02_0 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g0_02)));
        Out_f32[ob0 + 16 + c1_base] = (o02_1 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g0_02)));
        let g0_03: u32 = Q_full[gb0 + 12 + tid];
        Out_f32[ob0 + 24 + c0_base] = (o03_0 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g0_03)));
        Out_f32[ob0 + 24 + c1_base] = (o03_1 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g0_03)));
        let g0_04: u32 = Q_full[gb0 + 16 + tid];
        Out_f32[ob0 + 32 + c0_base] = (o04_0 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g0_04)));
        Out_f32[ob0 + 32 + c1_base] = (o04_1 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g0_04)));
        let g0_05: u32 = Q_full[gb0 + 20 + tid];
        Out_f32[ob0 + 40 + c0_base] = (o05_0 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g0_05)));
        Out_f32[ob0 + 40 + c1_base] = (o05_1 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g0_05)));
        let g0_06: u32 = Q_full[gb0 + 24 + tid];
        Out_f32[ob0 + 48 + c0_base] = (o06_0 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g0_06)));
        Out_f32[ob0 + 48 + c1_base] = (o06_1 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g0_06)));
        let g0_07: u32 = Q_full[gb0 + 28 + tid];
        Out_f32[ob0 + 56 + c0_base] = (o07_0 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g0_07)));
        Out_f32[ob0 + 56 + c1_base] = (o07_1 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g0_07)));
        let g0_08: u32 = Q_full[gb0 + 32 + tid];
        Out_f32[ob0 + 64 + c0_base] = (o08_0 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g0_08)));
        Out_f32[ob0 + 64 + c1_base] = (o08_1 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g0_08)));
        let g0_09: u32 = Q_full[gb0 + 36 + tid];
        Out_f32[ob0 + 72 + c0_base] = (o09_0 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g0_09)));
        Out_f32[ob0 + 72 + c1_base] = (o09_1 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g0_09)));
        let g0_10: u32 = Q_full[gb0 + 40 + tid];
        Out_f32[ob0 + 80 + c0_base] = (o10_0 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g0_10)));
        Out_f32[ob0 + 80 + c1_base] = (o10_1 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g0_10)));
        let g0_11: u32 = Q_full[gb0 + 44 + tid];
        Out_f32[ob0 + 88 + c0_base] = (o11_0 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g0_11)));
        Out_f32[ob0 + 88 + c1_base] = (o11_1 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g0_11)));
        let g0_12: u32 = Q_full[gb0 + 48 + tid];
        Out_f32[ob0 + 96 + c0_base] = (o12_0 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g0_12)));
        Out_f32[ob0 + 96 + c1_base] = (o12_1 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g0_12)));
        let g0_13: u32 = Q_full[gb0 + 52 + tid];
        Out_f32[ob0 + 104 + c0_base] = (o13_0 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g0_13)));
        Out_f32[ob0 + 104 + c1_base] = (o13_1 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g0_13)));
        let g0_14: u32 = Q_full[gb0 + 56 + tid];
        Out_f32[ob0 + 112 + c0_base] = (o14_0 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g0_14)));
        Out_f32[ob0 + 112 + c1_base] = (o14_1 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g0_14)));
        let g0_15: u32 = Q_full[gb0 + 60 + tid];
        Out_f32[ob0 + 120 + c0_base] = (o15_0 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g0_15)));
        Out_f32[ob0 + 120 + c1_base] = (o15_1 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g0_15)));
        let g0_16: u32 = Q_full[gb0 + 64 + tid];
        Out_f32[ob0 + 128 + c0_base] = (o16_0 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g0_16)));
        Out_f32[ob0 + 128 + c1_base] = (o16_1 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g0_16)));
        let g0_17: u32 = Q_full[gb0 + 68 + tid];
        Out_f32[ob0 + 136 + c0_base] = (o17_0 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g0_17)));
        Out_f32[ob0 + 136 + c1_base] = (o17_1 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g0_17)));
        let g0_18: u32 = Q_full[gb0 + 72 + tid];
        Out_f32[ob0 + 144 + c0_base] = (o18_0 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g0_18)));
        Out_f32[ob0 + 144 + c1_base] = (o18_1 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g0_18)));
        let g0_19: u32 = Q_full[gb0 + 76 + tid];
        Out_f32[ob0 + 152 + c0_base] = (o19_0 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g0_19)));
        Out_f32[ob0 + 152 + c1_base] = (o19_1 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g0_19)));
        let g0_20: u32 = Q_full[gb0 + 80 + tid];
        Out_f32[ob0 + 160 + c0_base] = (o20_0 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g0_20)));
        Out_f32[ob0 + 160 + c1_base] = (o20_1 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g0_20)));
        let g0_21: u32 = Q_full[gb0 + 84 + tid];
        Out_f32[ob0 + 168 + c0_base] = (o21_0 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g0_21)));
        Out_f32[ob0 + 168 + c1_base] = (o21_1 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g0_21)));
        let g0_22: u32 = Q_full[gb0 + 88 + tid];
        Out_f32[ob0 + 176 + c0_base] = (o22_0 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g0_22)));
        Out_f32[ob0 + 176 + c1_base] = (o22_1 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g0_22)));
        let g0_23: u32 = Q_full[gb0 + 92 + tid];
        Out_f32[ob0 + 184 + c0_base] = (o23_0 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g0_23)));
        Out_f32[ob0 + 184 + c1_base] = (o23_1 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g0_23)));
        let g0_24: u32 = Q_full[gb0 + 96 + tid];
        Out_f32[ob0 + 192 + c0_base] = (o24_0 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g0_24)));
        Out_f32[ob0 + 192 + c1_base] = (o24_1 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g0_24)));
        let g0_25: u32 = Q_full[gb0 + 100 + tid];
        Out_f32[ob0 + 200 + c0_base] = (o25_0 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g0_25)));
        Out_f32[ob0 + 200 + c1_base] = (o25_1 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g0_25)));
        let g0_26: u32 = Q_full[gb0 + 104 + tid];
        Out_f32[ob0 + 208 + c0_base] = (o26_0 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g0_26)));
        Out_f32[ob0 + 208 + c1_base] = (o26_1 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g0_26)));
        let g0_27: u32 = Q_full[gb0 + 108 + tid];
        Out_f32[ob0 + 216 + c0_base] = (o27_0 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g0_27)));
        Out_f32[ob0 + 216 + c1_base] = (o27_1 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g0_27)));
        let g0_28: u32 = Q_full[gb0 + 112 + tid];
        Out_f32[ob0 + 224 + c0_base] = (o28_0 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g0_28)));
        Out_f32[ob0 + 224 + c1_base] = (o28_1 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g0_28)));
        let g0_29: u32 = Q_full[gb0 + 116 + tid];
        Out_f32[ob0 + 232 + c0_base] = (o29_0 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g0_29)));
        Out_f32[ob0 + 232 + c1_base] = (o29_1 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g0_29)));
        let g0_30: u32 = Q_full[gb0 + 120 + tid];
        Out_f32[ob0 + 240 + c0_base] = (o30_0 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g0_30)));
        Out_f32[ob0 + 240 + c1_base] = (o30_1 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g0_30)));
        let g0_31: u32 = Q_full[gb0 + 124 + tid];
        Out_f32[ob0 + 248 + c0_base] = (o31_0 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g0_31)));
        Out_f32[ob0 + 248 + c1_base] = (o31_1 * il0) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g0_31)));
    }
    if tb1 < n_tok_wg {
        let il1: f32 = if l1 > 0.0 { 1.0 / l1 } else { 0.0 };
        let ob1: u32 = ((b0 + tb1) * 16 + qh1) * 256;
        let gb1: u32 = ((b0 + tb1) * 16 + qh1) * 256 + 128;
        let g1_00: u32 = Q_full[gb1 + 0 + tid];
        Out_f32[ob1 + 0 + c0_base] = (o00_2 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g1_00)));
        Out_f32[ob1 + 0 + c1_base] = (o00_3 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g1_00)));
        let g1_01: u32 = Q_full[gb1 + 4 + tid];
        Out_f32[ob1 + 8 + c0_base] = (o01_2 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g1_01)));
        Out_f32[ob1 + 8 + c1_base] = (o01_3 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g1_01)));
        let g1_02: u32 = Q_full[gb1 + 8 + tid];
        Out_f32[ob1 + 16 + c0_base] = (o02_2 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g1_02)));
        Out_f32[ob1 + 16 + c1_base] = (o02_3 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g1_02)));
        let g1_03: u32 = Q_full[gb1 + 12 + tid];
        Out_f32[ob1 + 24 + c0_base] = (o03_2 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g1_03)));
        Out_f32[ob1 + 24 + c1_base] = (o03_3 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g1_03)));
        let g1_04: u32 = Q_full[gb1 + 16 + tid];
        Out_f32[ob1 + 32 + c0_base] = (o04_2 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g1_04)));
        Out_f32[ob1 + 32 + c1_base] = (o04_3 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g1_04)));
        let g1_05: u32 = Q_full[gb1 + 20 + tid];
        Out_f32[ob1 + 40 + c0_base] = (o05_2 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g1_05)));
        Out_f32[ob1 + 40 + c1_base] = (o05_3 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g1_05)));
        let g1_06: u32 = Q_full[gb1 + 24 + tid];
        Out_f32[ob1 + 48 + c0_base] = (o06_2 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g1_06)));
        Out_f32[ob1 + 48 + c1_base] = (o06_3 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g1_06)));
        let g1_07: u32 = Q_full[gb1 + 28 + tid];
        Out_f32[ob1 + 56 + c0_base] = (o07_2 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g1_07)));
        Out_f32[ob1 + 56 + c1_base] = (o07_3 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g1_07)));
        let g1_08: u32 = Q_full[gb1 + 32 + tid];
        Out_f32[ob1 + 64 + c0_base] = (o08_2 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g1_08)));
        Out_f32[ob1 + 64 + c1_base] = (o08_3 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g1_08)));
        let g1_09: u32 = Q_full[gb1 + 36 + tid];
        Out_f32[ob1 + 72 + c0_base] = (o09_2 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g1_09)));
        Out_f32[ob1 + 72 + c1_base] = (o09_3 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g1_09)));
        let g1_10: u32 = Q_full[gb1 + 40 + tid];
        Out_f32[ob1 + 80 + c0_base] = (o10_2 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g1_10)));
        Out_f32[ob1 + 80 + c1_base] = (o10_3 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g1_10)));
        let g1_11: u32 = Q_full[gb1 + 44 + tid];
        Out_f32[ob1 + 88 + c0_base] = (o11_2 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g1_11)));
        Out_f32[ob1 + 88 + c1_base] = (o11_3 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g1_11)));
        let g1_12: u32 = Q_full[gb1 + 48 + tid];
        Out_f32[ob1 + 96 + c0_base] = (o12_2 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g1_12)));
        Out_f32[ob1 + 96 + c1_base] = (o12_3 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g1_12)));
        let g1_13: u32 = Q_full[gb1 + 52 + tid];
        Out_f32[ob1 + 104 + c0_base] = (o13_2 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g1_13)));
        Out_f32[ob1 + 104 + c1_base] = (o13_3 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g1_13)));
        let g1_14: u32 = Q_full[gb1 + 56 + tid];
        Out_f32[ob1 + 112 + c0_base] = (o14_2 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g1_14)));
        Out_f32[ob1 + 112 + c1_base] = (o14_3 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g1_14)));
        let g1_15: u32 = Q_full[gb1 + 60 + tid];
        Out_f32[ob1 + 120 + c0_base] = (o15_2 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g1_15)));
        Out_f32[ob1 + 120 + c1_base] = (o15_3 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g1_15)));
        let g1_16: u32 = Q_full[gb1 + 64 + tid];
        Out_f32[ob1 + 128 + c0_base] = (o16_2 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g1_16)));
        Out_f32[ob1 + 128 + c1_base] = (o16_3 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g1_16)));
        let g1_17: u32 = Q_full[gb1 + 68 + tid];
        Out_f32[ob1 + 136 + c0_base] = (o17_2 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g1_17)));
        Out_f32[ob1 + 136 + c1_base] = (o17_3 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g1_17)));
        let g1_18: u32 = Q_full[gb1 + 72 + tid];
        Out_f32[ob1 + 144 + c0_base] = (o18_2 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g1_18)));
        Out_f32[ob1 + 144 + c1_base] = (o18_3 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g1_18)));
        let g1_19: u32 = Q_full[gb1 + 76 + tid];
        Out_f32[ob1 + 152 + c0_base] = (o19_2 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g1_19)));
        Out_f32[ob1 + 152 + c1_base] = (o19_3 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g1_19)));
        let g1_20: u32 = Q_full[gb1 + 80 + tid];
        Out_f32[ob1 + 160 + c0_base] = (o20_2 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g1_20)));
        Out_f32[ob1 + 160 + c1_base] = (o20_3 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g1_20)));
        let g1_21: u32 = Q_full[gb1 + 84 + tid];
        Out_f32[ob1 + 168 + c0_base] = (o21_2 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g1_21)));
        Out_f32[ob1 + 168 + c1_base] = (o21_3 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g1_21)));
        let g1_22: u32 = Q_full[gb1 + 88 + tid];
        Out_f32[ob1 + 176 + c0_base] = (o22_2 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g1_22)));
        Out_f32[ob1 + 176 + c1_base] = (o22_3 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g1_22)));
        let g1_23: u32 = Q_full[gb1 + 92 + tid];
        Out_f32[ob1 + 184 + c0_base] = (o23_2 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g1_23)));
        Out_f32[ob1 + 184 + c1_base] = (o23_3 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g1_23)));
        let g1_24: u32 = Q_full[gb1 + 96 + tid];
        Out_f32[ob1 + 192 + c0_base] = (o24_2 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g1_24)));
        Out_f32[ob1 + 192 + c1_base] = (o24_3 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g1_24)));
        let g1_25: u32 = Q_full[gb1 + 100 + tid];
        Out_f32[ob1 + 200 + c0_base] = (o25_2 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g1_25)));
        Out_f32[ob1 + 200 + c1_base] = (o25_3 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g1_25)));
        let g1_26: u32 = Q_full[gb1 + 104 + tid];
        Out_f32[ob1 + 208 + c0_base] = (o26_2 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g1_26)));
        Out_f32[ob1 + 208 + c1_base] = (o26_3 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g1_26)));
        let g1_27: u32 = Q_full[gb1 + 108 + tid];
        Out_f32[ob1 + 216 + c0_base] = (o27_2 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g1_27)));
        Out_f32[ob1 + 216 + c1_base] = (o27_3 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g1_27)));
        let g1_28: u32 = Q_full[gb1 + 112 + tid];
        Out_f32[ob1 + 224 + c0_base] = (o28_2 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g1_28)));
        Out_f32[ob1 + 224 + c1_base] = (o28_3 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g1_28)));
        let g1_29: u32 = Q_full[gb1 + 116 + tid];
        Out_f32[ob1 + 232 + c0_base] = (o29_2 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g1_29)));
        Out_f32[ob1 + 232 + c1_base] = (o29_3 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g1_29)));
        let g1_30: u32 = Q_full[gb1 + 120 + tid];
        Out_f32[ob1 + 240 + c0_base] = (o30_2 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g1_30)));
        Out_f32[ob1 + 240 + c1_base] = (o30_3 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g1_30)));
        let g1_31: u32 = Q_full[gb1 + 124 + tid];
        Out_f32[ob1 + 248 + c0_base] = (o31_2 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(g1_31)));
        Out_f32[ob1 + 248 + c1_base] = (o31_3 * il1) / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(g1_31)));
    }
}

// =========================================================================
// 13. Fast Per-Token FP32 -> INT8 (+ optional NVFP4) Quantizer (1 WG = 1 token!)
//     K in {256, 512, 2048, 4096}; write_nv4==1 also writes Cur_nv_big (K=2048)!
//     Dispatch: (1, n_tok, 1), wg=(256, 1, 1)
// =========================================================================
fn basalt_cu_pf_quant_tok(
    X: const UVec4[:],        // FP32 [n_tok * (K/4)] if cfg[5]==0, or packed F16x2 [n_tok * 256] if cfg[5]!=0!
    Sh_gate_w: const u32[:],  // [L * 1024] packed F16x2 (only read when write_nv4 != 0!)
    cfg: const u32[:],        // [n_tok, K4 (K/4), write_nv4, dst_tok_off, sh_gate_u32_off, is_f16]
    X_q8: distinct u32[:],    // [n_tok * (K/4)]
    X_sc: distinct f32[:],    // [n_tok]
    X_nv: distinct u32[:],    // [B_big * 288] (only written if write_nv4!=0)
    Sh_gt: distinct f32[:]    // [n_tok] (only written if write_nv4!=0)
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let b: u32 = gpu_wg_y();
    if b >= cfg[0] { return; }
    let K4: u32 = cfg[1];
    let write_nv4: u32 = cfg[2];
    let dst_off: u32 = cfg[3];
    let is_f16: u32 = cfg[5];
    let lane: u32 = lx & 31;
    let wy: u32 = lx >> 5;
    let xb: u32 = b * K4;

    var sWarp: f32[8] = [0.0; 8];
    var sDot: f32[8] = [0.0; 8];

    if is_f16 != 0 {
        // Ultra-fast SINGLE-LOAD packed F16x2 K=2048 path (1 UVec4/thread -> X_q8 + X_sc + X_nv + Sh_gt!)
        let u: UVec4 = X[b * 256 + lx];
        let v0: f32 = gpu_unpack_f16_lo(u.x); let v1: f32 = gpu_unpack_f16_hi(u.x);
        let v2: f32 = gpu_unpack_f16_lo(u.y); let v3: f32 = gpu_unpack_f16_hi(u.y);
        let v4: f32 = gpu_unpack_f16_lo(u.z); let v5: f32 = gpu_unpack_f16_hi(u.z);
        let v6: f32 = gpu_unpack_f16_lo(u.w); let v7: f32 = gpu_unpack_f16_hi(u.w);
        var am: f32 = abs(v0);
        let a1: f32 = abs(v1); if a1 > am { am = a1; }
        let a2: f32 = abs(v2); if a2 > am { am = a2; }
        let a3: f32 = abs(v3); if a3 > am { am = a3; }
        let a4: f32 = abs(v4); if a4 > am { am = a4; }
        let a5: f32 = abs(v5); if a5 > am { am = a5; }
        let a6: f32 = abs(v6); if a6 > am { am = a6; }
        let a7: f32 = abs(v7); if a7 > am { am = a7; }
        am = gpu_subgroup_max(am);
        if lane == 0 { sWarp[wy] = am; }
        if write_nv4 != 0 {
            let sgo: u32 = cfg[4];
            let w0: u32 = Sh_gate_w[sgo + lx * 4 + 0];
            let w1: u32 = Sh_gate_w[sgo + lx * 4 + 1];
            let w2: u32 = Sh_gate_w[sgo + lx * 4 + 2];
            let w3: u32 = Sh_gate_w[sgo + lx * 4 + 3];
            let dp: f32 = gpu_subgroup_add(
                v0 * gpu_unpack_f16_lo(w0) + v1 * gpu_unpack_f16_hi(w0) +
                v2 * gpu_unpack_f16_lo(w1) + v3 * gpu_unpack_f16_hi(w1) +
                v4 * gpu_unpack_f16_lo(w2) + v5 * gpu_unpack_f16_hi(w2) +
                v6 * gpu_unpack_f16_lo(w3) + v7 * gpu_unpack_f16_hi(w3)
            );
            if lane == 0 { sDot[wy] = dp; }
        }
        gpu_barrier();
        var gmax: f32 = sWarp[0];
        if sWarp[1] > gmax { gmax = sWarp[1]; }
        if sWarp[2] > gmax { gmax = sWarp[2]; }
        if sWarp[3] > gmax { gmax = sWarp[3]; }
        if sWarp[4] > gmax { gmax = sWarp[4]; }
        if sWarp[5] > gmax { gmax = sWarp[5]; }
        if sWarp[6] > gmax { gmax = sWarp[6]; }
        if sWarp[7] > gmax { gmax = sWarp[7]; }
        if lx == 0 {
            X_sc[b] = gmax * 0.00787401575;
            if write_nv4 != 0 {
                Sh_gt[b] = sDot[0] + sDot[1] + sDot[2] + sDot[3] + sDot[4] + sDot[5] + sDot[6] + sDot[7];
            }
        }
        let inv_d: f32 = if gmax > 1.0e-12 { 127.0 / gmax } else { 0.0 };
        var q0: i32 = floor(v0 * inv_d + 0.5) as i32; if q0 > 127 { q0 = 127; } if q0 < -127 { q0 = -127; }
        var q1: i32 = floor(v1 * inv_d + 0.5) as i32; if q1 > 127 { q1 = 127; } if q1 < -127 { q1 = -127; }
        var q2: i32 = floor(v2 * inv_d + 0.5) as i32; if q2 > 127 { q2 = 127; } if q2 < -127 { q2 = -127; }
        var q3: i32 = floor(v3 * inv_d + 0.5) as i32; if q3 > 127 { q3 = 127; } if q3 < -127 { q3 = -127; }
        X_q8[xb + lx * 2] = ((q0 & 255) as u32) | (((q1 & 255) as u32) << 8) | (((q2 & 255) as u32) << 16) | (((q3 & 255) as u32) << 24);
        var q4: i32 = floor(v4 * inv_d + 0.5) as i32; if q4 > 127 { q4 = 127; } if q4 < -127 { q4 = -127; }
        var q5: i32 = floor(v5 * inv_d + 0.5) as i32; if q5 > 127 { q5 = 127; } if q5 < -127 { q5 = -127; }
        var q6: i32 = floor(v6 * inv_d + 0.5) as i32; if q6 > 127 { q6 = 127; } if q6 < -127 { q6 = -127; }
        var q7: i32 = floor(v7 * inv_d + 0.5) as i32; if q7 > 127 { q7 = 127; } if q7 < -127 { q7 = -127; }
        X_q8[xb + lx * 2 + 1] = ((q4 & 255) as u32) | (((q5 & 255) as u32) << 8) | (((q6 & 255) as u32) << 16) | (((q7 & 255) as u32) << 24);

        if write_nv4 != 0 {
            // Zero-load NVFP4 directly from registers via 4 shfl_xor(..., 1)!
            let sb: u32 = lx >> 3;
            let st: u32 = lx & 7;
            let half: u32 = st & 1;
            let p0: f32 = gpu_shfl_xor(if half == 0 { v4 } else { v0 }, 1);
            let p1: f32 = gpu_shfl_xor(if half == 0 { v5 } else { v1 }, 1);
            let p2: f32 = gpu_shfl_xor(if half == 0 { v6 } else { v2 }, 1);
            let p3: f32 = gpu_shfl_xor(if half == 0 { v7 } else { v3 }, 1);
            let lo0: f32 = if half == 0 { v0 } else { p0 };
            let lo1: f32 = if half == 0 { v1 } else { p1 };
            let lo2: f32 = if half == 0 { v2 } else { p2 };
            let lo3: f32 = if half == 0 { v3 } else { p3 };
            let hi0: f32 = if half == 0 { p0 } else { v4 };
            let hi1: f32 = if half == 0 { p1 } else { v5 };
            let hi2: f32 = if half == 0 { p2 } else { v6 };
            let hi3: f32 = if half == 0 { p3 } else { v7 };
            var sam: f32 = abs(lo0);
            let t1: f32 = abs(lo1); if t1 > sam { sam = t1; }
            let t2: f32 = abs(lo2); if t2 > sam { sam = t2; }
            let t3: f32 = abs(lo3); if t3 > sam { sam = t3; }
            let t4: f32 = abs(hi0); if t4 > sam { sam = t4; }
            let t5: f32 = abs(hi1); if t5 > sam { sam = t5; }
            let t6: f32 = abs(hi2); if t6 > sam { sam = t6; }
            let t7: f32 = abs(hi3); if t7 > sam { sam = t7; }
            let peer: f32 = gpu_shfl_xor(sam, 1); if peer > sam { sam = peer; }
            let su: u32 = gpu_f32_to_ue4m3(sam * 0.16666667);
            let sf: f32 = gpu_ue4m3_to_f32(su);
            let rcp: f32 = if sf > 1.0e-12 { 1.0 / sf } else { 0.0 };
            let b0: u32 = gpu_f32x2_to_e2m1x2(hi0 * rcp, lo0 * rcp);
            let b1: u32 = gpu_f32x2_to_e2m1x2(hi1 * rcp, lo1 * rcp);
            let b2: u32 = gpu_f32x2_to_e2m1x2(hi2 * rcp, lo2 * rcp);
            let b3: u32 = gpu_f32x2_to_e2m1x2(hi3 * rcp, lo3 * rcp);
            let qw: u32 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            let obase: u32 = ((dst_off + b) * 32 + sb) * 9;
            X_nv[obase + 1 + st] = qw;
            let su1: u32 = gpu_shfl_xor(su, 2);
            let su01: u32 = su | (su1 << 8);
            let su23: u32 = gpu_shfl_xor(su01, 4);
            if st == 0 { X_nv[obase] = su01 | (su23 << 16); }
        }
    } else {
        var am: f32 = 0.0;
        var i: u32 = lx;
        while i < K4 {
            let u: UVec4 = X[xb + i];
            let a0: f32 = abs(gpu_u32_to_f32(u.x)); if a0 > am { am = a0; }
            let a1: f32 = abs(gpu_u32_to_f32(u.y)); if a1 > am { am = a1; }
            let a2: f32 = abs(gpu_u32_to_f32(u.z)); if a2 > am { am = a2; }
            let a3: f32 = abs(gpu_u32_to_f32(u.w)); if a3 > am { am = a3; }
            i = i + 256;
        }
        am = gpu_subgroup_max(am);
        if lane == 0 { sWarp[wy] = am; }
        gpu_barrier();
        var gmax: f32 = sWarp[0];
        if sWarp[1] > gmax { gmax = sWarp[1]; }
        if sWarp[2] > gmax { gmax = sWarp[2]; }
        if sWarp[3] > gmax { gmax = sWarp[3]; }
        if sWarp[4] > gmax { gmax = sWarp[4]; }
        if sWarp[5] > gmax { gmax = sWarp[5]; }
        if sWarp[6] > gmax { gmax = sWarp[6]; }
        if sWarp[7] > gmax { gmax = sWarp[7]; }
        if lx == 0 { X_sc[b] = gmax * 0.00787401575; }
        let inv_d: f32 = if gmax > 1.0e-12 { 127.0 / gmax } else { 0.0 };

        i = lx;
        while i < K4 {
            let u: UVec4 = X[xb + i];
            var q0: i32 = floor(gpu_u32_to_f32(u.x) * inv_d + 0.5) as i32; if q0 > 127 { q0 = 127; } if q0 < -127 { q0 = -127; }
            var q1: i32 = floor(gpu_u32_to_f32(u.y) * inv_d + 0.5) as i32; if q1 > 127 { q1 = 127; } if q1 < -127 { q1 = -127; }
            var q2: i32 = floor(gpu_u32_to_f32(u.z) * inv_d + 0.5) as i32; if q2 > 127 { q2 = 127; } if q2 < -127 { q2 = -127; }
            var q3: i32 = floor(gpu_u32_to_f32(u.w) * inv_d + 0.5) as i32; if q3 > 127 { q3 = 127; } if q3 < -127 { q3 = -127; }
            X_q8[xb + i] = ((q0 & 255) as u32) | (((q1 & 255) as u32) << 8) | (((q2 & 255) as u32) << 16) | (((q3 & 255) as u32) << 24);
            i = i + 256;
        }
    }
}

// =========================================================================
// 14. Software-Pipelined Pure-i32 Blackwell INT8 Tensor Core GEMM (BM=128, BN=64, BK=64)
//     Overlaps next BK=64 LDG.E.128 prefetch with 32 IMMA ops! Supports flags==1 SiLU(0.25*x)!
//     Dispatch: (N / 128, (n_tok + 63) / 64, 1), wg=(128, 1, 1)
// =========================================================================
// 14. Native Blackwell INT8 Tensor Core GEMM (mma.sync.m16n8k32.s8 + ldmatrix.x4)
//     Double-buffered 24 KB SMEM (1 barrier/K-step!), 0-conflict XOR swizzle!
//     BM=128 rows x BN=64 tokens, wg=128 (4 warps: 2x2). Dispatch: (N/128, (M+63)/64, 1)
// =========================================================================
fn basalt_cu_pf_gemm_i8_128x64(
    X_q8: const UVec4[:],     // [n_tok * (K/16)]
    X_sc: const f32[:],       // [n_tok]
    W_i8: const UVec4[:],     // [total_rows * (K/16)]
    W_sc: const f32[:],       // [total_rows]
    cfg: const u32[:],        // [n_tok, N, K32, w_off_v4, s_off_f32, flags]
    Y: distinct f32[:]        // [n_tok * N]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let wm: u32 = wy >> 1;
    let wn: u32 = wy & 1;
    let lane: u32 = lx & 31;
    let gid: u32 = lane >> 2;
    let tid: u32 = lane & 3;

    let n_tok: u32 = cfg[0];
    let N: u32 = cfg[1];
    let K32: u32 = cfg[2];
    let w_off_v4: u32 = cfg[3];
    let s_off: u32 = cfg[4];
    let flags: u32 = cfg[5];
    let kv4: u32 = K32 << 1;

    let row0: u32 = gpu_wg_x() * 128;
    let tok0: u32 = gpu_wg_y() * 64;
    if tok0 >= n_tok { return; }

    var sW0: u32[2048] = [0; 2048];
    var sW1: u32[2048] = [0; 2048];
    var sX0: u32[1024] = [0; 1024];
    var sX1: u32[1024] = [0; 1024];
    var c00_0: i32 = 0; var c00_1: i32 = 0; var c00_2: i32 = 0; var c00_3: i32 = 0;
    var c01_0: i32 = 0; var c01_1: i32 = 0; var c01_2: i32 = 0; var c01_3: i32 = 0;
    var c02_0: i32 = 0; var c02_1: i32 = 0; var c02_2: i32 = 0; var c02_3: i32 = 0;
    var c03_0: i32 = 0; var c03_1: i32 = 0; var c03_2: i32 = 0; var c03_3: i32 = 0;
    var c10_0: i32 = 0; var c10_1: i32 = 0; var c10_2: i32 = 0; var c10_3: i32 = 0;
    var c11_0: i32 = 0; var c11_1: i32 = 0; var c11_2: i32 = 0; var c11_3: i32 = 0;
    var c12_0: i32 = 0; var c12_1: i32 = 0; var c12_2: i32 = 0; var c12_3: i32 = 0;
    var c13_0: i32 = 0; var c13_1: i32 = 0; var c13_2: i32 = 0; var c13_3: i32 = 0;
    var c20_0: i32 = 0; var c20_1: i32 = 0; var c20_2: i32 = 0; var c20_3: i32 = 0;
    var c21_0: i32 = 0; var c21_1: i32 = 0; var c21_2: i32 = 0; var c21_3: i32 = 0;
    var c22_0: i32 = 0; var c22_1: i32 = 0; var c22_2: i32 = 0; var c22_3: i32 = 0;
    var c23_0: i32 = 0; var c23_1: i32 = 0; var c23_2: i32 = 0; var c23_3: i32 = 0;
    var c30_0: i32 = 0; var c30_1: i32 = 0; var c30_2: i32 = 0; var c30_3: i32 = 0;
    var c31_0: i32 = 0; var c31_1: i32 = 0; var c31_2: i32 = 0; var c31_3: i32 = 0;
    var c32_0: i32 = 0; var c32_1: i32 = 0; var c32_2: i32 = 0; var c32_3: i32 = 0;
    var c33_0: i32 = 0; var c33_1: i32 = 0; var c33_2: i32 = 0; var c33_3: i32 = 0;

    let lr: u32 = lx >> 2; let lc: u32 = lx & 3;
    let lc_sw: u32 = (lc * 4) ^ (((lr >> 1) & 3) << 2);
    let sw_d0: u32 = lr * 16 + lc_sw;       let sw_d1: u32 = (lr + 32) * 16 + lc_sw;
    let sw_d2: u32 = (lr + 64) * 16 + lc_sw; let sw_d3: u32 = (lr + 96) * 16 + lc_sw;
    let wb0: u32 = w_off_v4 + (row0 + lr) * kv4 + lc;
    let wb1: u32 = w_off_v4 + (row0 + lr + 32) * kv4 + lc;
    let wb2: u32 = w_off_v4 + (row0 + lr + 64) * kv4 + lc;
    let wb3: u32 = w_off_v4 + (row0 + lr + 96) * kv4 + lc;
    let xby0: u32 = if (tok0 + lr) < n_tok { 16 } else { 0 };
    let xby1: u32 = if (tok0 + lr + 32) < n_tok { 16 } else { 0 };
    let xb0: u32 = (tok0 + lr) * kv4 + lc;
    let xb1: u32 = (tok0 + lr + 32) * kv4 + lc;

    let la_r: u32 = lane & 15;
    let la_c: u32 = (lane >> 4) * 4;
    let la_sw: u32 = ((la_r >> 1) & 3) << 2;
    let wa0: u32 = (wm * 64 + 0  + la_r) * 16;
    let wa1: u32 = (wm * 64 + 16 + la_r) * 16;
    let wa2: u32 = (wm * 64 + 32 + la_r) * 16;
    let wa3: u32 = (wm * 64 + 48 + la_r) * 16;

    let bm: u32 = lane >> 3;
    let lb_r: u32 = (bm >> 1) * 8 + (lane & 7);
    let lb_c: u32 = (bm & 1) * 4;
    let lb_sw: u32 = ((lb_r >> 1) & 3) << 2;
    let xb_s0: u32 = (wn * 32 + 0  + lb_r) * 16;
    let xb_s1: u32 = (wn * 32 + 16 + lb_r) * 16;

    let K64: u32 = K32 >> 1;
    gpu_cp_async16(sW0, sw_d0, W_i8, wb0);
    gpu_cp_async16(sW0, sw_d1, W_i8, wb1);
    gpu_cp_async16(sW0, sw_d2, W_i8, wb2);
    gpu_cp_async16(sW0, sw_d3, W_i8, wb3);
    gpu_cp_async16_z(sX0, sw_d0, X_q8, xb0, xby0);
    gpu_cp_async16_z(sX0, sw_d1, X_q8, xb1, xby1);
    gpu_cp_async_commit();
    gpu_cp_async_wait0();
    gpu_barrier();

    var k: u32 = 0;
    while k < K64 {
        if k + 1 < K64 {
            let ko: u32 = (k + 1) * 4;
            gpu_cp_async16(sW1, sw_d0, W_i8, wb0 + ko);
            gpu_cp_async16(sW1, sw_d1, W_i8, wb1 + ko);
            gpu_cp_async16(sW1, sw_d2, W_i8, wb2 + ko);
            gpu_cp_async16(sW1, sw_d3, W_i8, wb3 + ko);
            gpu_cp_async16_z(sX1, sw_d0, X_q8, xb0 + ko, xby0);
            gpu_cp_async16_z(sX1, sw_d1, X_q8, xb1 + ko, xby1);
            gpu_cp_async_commit();
        }
        for ks in 0..2 {
            let ac: u32 = ((ks as u32) * 8 + la_c) ^ la_sw;
            let bc: u32 = ((ks as u32) * 8 + lb_c) ^ lb_sw;
            var b00: u32 = 0; var b01: u32 = 0; var b10: u32 = 0; var b11: u32 = 0;
            var b20: u32 = 0; var b21: u32 = 0; var b30: u32 = 0; var b31: u32 = 0;
            gpu_ldmatrix_x4(b00, b01, b10, b11, sX0, xb_s0 + bc);
            gpu_ldmatrix_x4(b20, b21, b30, b31, sX0, xb_s1 + bc);
            var a0: u32 = 0; var a1: u32 = 0; var a2: u32 = 0; var a3: u32 = 0;
            gpu_ldmatrix_x4(a0, a1, a2, a3, sW0, wa0 + ac);
            gpu_mma_i8_16x8x32(c00_0, c00_1, c00_2, c00_3, a0, a1, a2, a3, b00, b01);
            gpu_mma_i8_16x8x32(c01_0, c01_1, c01_2, c01_3, a0, a1, a2, a3, b10, b11);
            gpu_mma_i8_16x8x32(c02_0, c02_1, c02_2, c02_3, a0, a1, a2, a3, b20, b21);
            gpu_mma_i8_16x8x32(c03_0, c03_1, c03_2, c03_3, a0, a1, a2, a3, b30, b31);
            gpu_ldmatrix_x4(a0, a1, a2, a3, sW0, wa1 + ac);
            gpu_mma_i8_16x8x32(c10_0, c10_1, c10_2, c10_3, a0, a1, a2, a3, b00, b01);
            gpu_mma_i8_16x8x32(c11_0, c11_1, c11_2, c11_3, a0, a1, a2, a3, b10, b11);
            gpu_mma_i8_16x8x32(c12_0, c12_1, c12_2, c12_3, a0, a1, a2, a3, b20, b21);
            gpu_mma_i8_16x8x32(c13_0, c13_1, c13_2, c13_3, a0, a1, a2, a3, b30, b31);
            gpu_ldmatrix_x4(a0, a1, a2, a3, sW0, wa2 + ac);
            gpu_mma_i8_16x8x32(c20_0, c20_1, c20_2, c20_3, a0, a1, a2, a3, b00, b01);
            gpu_mma_i8_16x8x32(c21_0, c21_1, c21_2, c21_3, a0, a1, a2, a3, b10, b11);
            gpu_mma_i8_16x8x32(c22_0, c22_1, c22_2, c22_3, a0, a1, a2, a3, b20, b21);
            gpu_mma_i8_16x8x32(c23_0, c23_1, c23_2, c23_3, a0, a1, a2, a3, b30, b31);
            gpu_ldmatrix_x4(a0, a1, a2, a3, sW0, wa3 + ac);
            gpu_mma_i8_16x8x32(c30_0, c30_1, c30_2, c30_3, a0, a1, a2, a3, b00, b01);
            gpu_mma_i8_16x8x32(c31_0, c31_1, c31_2, c31_3, a0, a1, a2, a3, b10, b11);
            gpu_mma_i8_16x8x32(c32_0, c32_1, c32_2, c32_3, a0, a1, a2, a3, b20, b21);
            gpu_mma_i8_16x8x32(c33_0, c33_1, c33_2, c33_3, a0, a1, a2, a3, b30, b31);
        }
        if k + 1 < K64 {
            gpu_cp_async_wait0();
            gpu_barrier();
            if k + 2 < K64 {
                let ko: u32 = (k + 2) * 4;
                gpu_cp_async16(sW0, sw_d0, W_i8, wb0 + ko);
                gpu_cp_async16(sW0, sw_d1, W_i8, wb1 + ko);
                gpu_cp_async16(sW0, sw_d2, W_i8, wb2 + ko);
                gpu_cp_async16(sW0, sw_d3, W_i8, wb3 + ko);
                gpu_cp_async16_z(sX0, sw_d0, X_q8, xb0 + ko, xby0);
                gpu_cp_async16_z(sX0, sw_d1, X_q8, xb1 + ko, xby1);
                gpu_cp_async_commit();
            }
            for ks in 0..2 {
                let ac: u32 = ((ks as u32) * 8 + la_c) ^ la_sw;
                let bc: u32 = ((ks as u32) * 8 + lb_c) ^ lb_sw;
                var b00: u32 = 0; var b01: u32 = 0; var b10: u32 = 0; var b11: u32 = 0;
                var b20: u32 = 0; var b21: u32 = 0; var b30: u32 = 0; var b31: u32 = 0;
                gpu_ldmatrix_x4(b00, b01, b10, b11, sX1, xb_s0 + bc);
                gpu_ldmatrix_x4(b20, b21, b30, b31, sX1, xb_s1 + bc);
                var a0: u32 = 0; var a1: u32 = 0; var a2: u32 = 0; var a3: u32 = 0;
                gpu_ldmatrix_x4(a0, a1, a2, a3, sW1, wa0 + ac);
                gpu_mma_i8_16x8x32(c00_0, c00_1, c00_2, c00_3, a0, a1, a2, a3, b00, b01);
                gpu_mma_i8_16x8x32(c01_0, c01_1, c01_2, c01_3, a0, a1, a2, a3, b10, b11);
                gpu_mma_i8_16x8x32(c02_0, c02_1, c02_2, c02_3, a0, a1, a2, a3, b20, b21);
                gpu_mma_i8_16x8x32(c03_0, c03_1, c03_2, c03_3, a0, a1, a2, a3, b30, b31);
                gpu_ldmatrix_x4(a0, a1, a2, a3, sW1, wa1 + ac);
                gpu_mma_i8_16x8x32(c10_0, c10_1, c10_2, c10_3, a0, a1, a2, a3, b00, b01);
                gpu_mma_i8_16x8x32(c11_0, c11_1, c11_2, c11_3, a0, a1, a2, a3, b10, b11);
                gpu_mma_i8_16x8x32(c12_0, c12_1, c12_2, c12_3, a0, a1, a2, a3, b20, b21);
                gpu_mma_i8_16x8x32(c13_0, c13_1, c13_2, c13_3, a0, a1, a2, a3, b30, b31);
                gpu_ldmatrix_x4(a0, a1, a2, a3, sW1, wa2 + ac);
                gpu_mma_i8_16x8x32(c20_0, c20_1, c20_2, c20_3, a0, a1, a2, a3, b00, b01);
                gpu_mma_i8_16x8x32(c21_0, c21_1, c21_2, c21_3, a0, a1, a2, a3, b10, b11);
                gpu_mma_i8_16x8x32(c22_0, c22_1, c22_2, c22_3, a0, a1, a2, a3, b20, b21);
                gpu_mma_i8_16x8x32(c23_0, c23_1, c23_2, c23_3, a0, a1, a2, a3, b30, b31);
                gpu_ldmatrix_x4(a0, a1, a2, a3, sW1, wa3 + ac);
                gpu_mma_i8_16x8x32(c30_0, c30_1, c30_2, c30_3, a0, a1, a2, a3, b00, b01);
                gpu_mma_i8_16x8x32(c31_0, c31_1, c31_2, c31_3, a0, a1, a2, a3, b10, b11);
                gpu_mma_i8_16x8x32(c32_0, c32_1, c32_2, c32_3, a0, a1, a2, a3, b20, b21);
                gpu_mma_i8_16x8x32(c33_0, c33_1, c33_2, c33_3, a0, a1, a2, a3, b30, b31);
            }
            if k + 2 < K64 {
                gpu_cp_async_wait0();
                gpu_barrier();
            }
        }
        k = k + 2;
    }

    let mul: f32 = if flags == 1 { 0.25 } else { 1.0 };
    let r0a: u32 = row0 + wm * 64 + 0 + gid; let r0b: u32 = r0a + 8;
    let sw0a: f32 = W_sc[s_off + r0a] * mul; let sw0b: f32 = W_sc[s_off + r0b] * mul;
    let r1a: u32 = row0 + wm * 64 + 16 + gid; let r1b: u32 = r1a + 8;
    let sw1a: f32 = W_sc[s_off + r1a] * mul; let sw1b: f32 = W_sc[s_off + r1b] * mul;
    let r2a: u32 = row0 + wm * 64 + 32 + gid; let r2b: u32 = r2a + 8;
    let sw2a: f32 = W_sc[s_off + r2a] * mul; let sw2b: f32 = W_sc[s_off + r2b] * mul;
    let r3a: u32 = row0 + wm * 64 + 48 + gid; let r3b: u32 = r3a + 8;
    let sw3a: f32 = W_sc[s_off + r3a] * mul; let sw3b: f32 = W_sc[s_off + r3b] * mul;
    let tb0: u32 = tok0 + wn * 32 + tid * 2; let tb1: u32 = tb0 + 1;
    if flags == 1 {
        if tb0 + 0 < n_tok {
            let xs: f32 = X_sc[tb0 + 0]; let yb: u32 = (tb0 + 0) * N;
            let va0: f32 = (c00_0 as f32)*(sw0a*xs); let vb0: f32 = (c00_2 as f32)*(sw0b*xs);
            Y[yb + r0a] = va0/(1.0+exp(0.0-va0)); Y[yb + r0b] = vb0/(1.0+exp(0.0-vb0));
            let va1: f32 = (c10_0 as f32)*(sw1a*xs); let vb1: f32 = (c10_2 as f32)*(sw1b*xs);
            Y[yb + r1a] = va1/(1.0+exp(0.0-va1)); Y[yb + r1b] = vb1/(1.0+exp(0.0-vb1));
            let va2: f32 = (c20_0 as f32)*(sw2a*xs); let vb2: f32 = (c20_2 as f32)*(sw2b*xs);
            Y[yb + r2a] = va2/(1.0+exp(0.0-va2)); Y[yb + r2b] = vb2/(1.0+exp(0.0-vb2));
            let va3: f32 = (c30_0 as f32)*(sw3a*xs); let vb3: f32 = (c30_2 as f32)*(sw3b*xs);
            Y[yb + r3a] = va3/(1.0+exp(0.0-va3)); Y[yb + r3b] = vb3/(1.0+exp(0.0-vb3));
        }
        if tb1 + 0 < n_tok {
            let xs: f32 = X_sc[tb1 + 0]; let yb: u32 = (tb1 + 0) * N;
            let va0: f32 = (c00_1 as f32)*(sw0a*xs); let vb0: f32 = (c00_3 as f32)*(sw0b*xs);
            Y[yb + r0a] = va0/(1.0+exp(0.0-va0)); Y[yb + r0b] = vb0/(1.0+exp(0.0-vb0));
            let va1: f32 = (c10_1 as f32)*(sw1a*xs); let vb1: f32 = (c10_3 as f32)*(sw1b*xs);
            Y[yb + r1a] = va1/(1.0+exp(0.0-va1)); Y[yb + r1b] = vb1/(1.0+exp(0.0-vb1));
            let va2: f32 = (c20_1 as f32)*(sw2a*xs); let vb2: f32 = (c20_3 as f32)*(sw2b*xs);
            Y[yb + r2a] = va2/(1.0+exp(0.0-va2)); Y[yb + r2b] = vb2/(1.0+exp(0.0-vb2));
            let va3: f32 = (c30_1 as f32)*(sw3a*xs); let vb3: f32 = (c30_3 as f32)*(sw3b*xs);
            Y[yb + r3a] = va3/(1.0+exp(0.0-va3)); Y[yb + r3b] = vb3/(1.0+exp(0.0-vb3));
        }
        if tb0 + 8 < n_tok {
            let xs: f32 = X_sc[tb0 + 8]; let yb: u32 = (tb0 + 8) * N;
            let va0: f32 = (c01_0 as f32)*(sw0a*xs); let vb0: f32 = (c01_2 as f32)*(sw0b*xs);
            Y[yb + r0a] = va0/(1.0+exp(0.0-va0)); Y[yb + r0b] = vb0/(1.0+exp(0.0-vb0));
            let va1: f32 = (c11_0 as f32)*(sw1a*xs); let vb1: f32 = (c11_2 as f32)*(sw1b*xs);
            Y[yb + r1a] = va1/(1.0+exp(0.0-va1)); Y[yb + r1b] = vb1/(1.0+exp(0.0-vb1));
            let va2: f32 = (c21_0 as f32)*(sw2a*xs); let vb2: f32 = (c21_2 as f32)*(sw2b*xs);
            Y[yb + r2a] = va2/(1.0+exp(0.0-va2)); Y[yb + r2b] = vb2/(1.0+exp(0.0-vb2));
            let va3: f32 = (c31_0 as f32)*(sw3a*xs); let vb3: f32 = (c31_2 as f32)*(sw3b*xs);
            Y[yb + r3a] = va3/(1.0+exp(0.0-va3)); Y[yb + r3b] = vb3/(1.0+exp(0.0-vb3));
        }
        if tb1 + 8 < n_tok {
            let xs: f32 = X_sc[tb1 + 8]; let yb: u32 = (tb1 + 8) * N;
            let va0: f32 = (c01_1 as f32)*(sw0a*xs); let vb0: f32 = (c01_3 as f32)*(sw0b*xs);
            Y[yb + r0a] = va0/(1.0+exp(0.0-va0)); Y[yb + r0b] = vb0/(1.0+exp(0.0-vb0));
            let va1: f32 = (c11_1 as f32)*(sw1a*xs); let vb1: f32 = (c11_3 as f32)*(sw1b*xs);
            Y[yb + r1a] = va1/(1.0+exp(0.0-va1)); Y[yb + r1b] = vb1/(1.0+exp(0.0-vb1));
            let va2: f32 = (c21_1 as f32)*(sw2a*xs); let vb2: f32 = (c21_3 as f32)*(sw2b*xs);
            Y[yb + r2a] = va2/(1.0+exp(0.0-va2)); Y[yb + r2b] = vb2/(1.0+exp(0.0-vb2));
            let va3: f32 = (c31_1 as f32)*(sw3a*xs); let vb3: f32 = (c31_3 as f32)*(sw3b*xs);
            Y[yb + r3a] = va3/(1.0+exp(0.0-va3)); Y[yb + r3b] = vb3/(1.0+exp(0.0-vb3));
        }
        if tb0 + 16 < n_tok {
            let xs: f32 = X_sc[tb0 + 16]; let yb: u32 = (tb0 + 16) * N;
            let va0: f32 = (c02_0 as f32)*(sw0a*xs); let vb0: f32 = (c02_2 as f32)*(sw0b*xs);
            Y[yb + r0a] = va0/(1.0+exp(0.0-va0)); Y[yb + r0b] = vb0/(1.0+exp(0.0-vb0));
            let va1: f32 = (c12_0 as f32)*(sw1a*xs); let vb1: f32 = (c12_2 as f32)*(sw1b*xs);
            Y[yb + r1a] = va1/(1.0+exp(0.0-va1)); Y[yb + r1b] = vb1/(1.0+exp(0.0-vb1));
            let va2: f32 = (c22_0 as f32)*(sw2a*xs); let vb2: f32 = (c22_2 as f32)*(sw2b*xs);
            Y[yb + r2a] = va2/(1.0+exp(0.0-va2)); Y[yb + r2b] = vb2/(1.0+exp(0.0-vb2));
            let va3: f32 = (c32_0 as f32)*(sw3a*xs); let vb3: f32 = (c32_2 as f32)*(sw3b*xs);
            Y[yb + r3a] = va3/(1.0+exp(0.0-va3)); Y[yb + r3b] = vb3/(1.0+exp(0.0-vb3));
        }
        if tb1 + 16 < n_tok {
            let xs: f32 = X_sc[tb1 + 16]; let yb: u32 = (tb1 + 16) * N;
            let va0: f32 = (c02_1 as f32)*(sw0a*xs); let vb0: f32 = (c02_3 as f32)*(sw0b*xs);
            Y[yb + r0a] = va0/(1.0+exp(0.0-va0)); Y[yb + r0b] = vb0/(1.0+exp(0.0-vb0));
            let va1: f32 = (c12_1 as f32)*(sw1a*xs); let vb1: f32 = (c12_3 as f32)*(sw1b*xs);
            Y[yb + r1a] = va1/(1.0+exp(0.0-va1)); Y[yb + r1b] = vb1/(1.0+exp(0.0-vb1));
            let va2: f32 = (c22_1 as f32)*(sw2a*xs); let vb2: f32 = (c22_3 as f32)*(sw2b*xs);
            Y[yb + r2a] = va2/(1.0+exp(0.0-va2)); Y[yb + r2b] = vb2/(1.0+exp(0.0-vb2));
            let va3: f32 = (c32_1 as f32)*(sw3a*xs); let vb3: f32 = (c32_3 as f32)*(sw3b*xs);
            Y[yb + r3a] = va3/(1.0+exp(0.0-va3)); Y[yb + r3b] = vb3/(1.0+exp(0.0-vb3));
        }
        if tb0 + 24 < n_tok {
            let xs: f32 = X_sc[tb0 + 24]; let yb: u32 = (tb0 + 24) * N;
            let va0: f32 = (c03_0 as f32)*(sw0a*xs); let vb0: f32 = (c03_2 as f32)*(sw0b*xs);
            Y[yb + r0a] = va0/(1.0+exp(0.0-va0)); Y[yb + r0b] = vb0/(1.0+exp(0.0-vb0));
            let va1: f32 = (c13_0 as f32)*(sw1a*xs); let vb1: f32 = (c13_2 as f32)*(sw1b*xs);
            Y[yb + r1a] = va1/(1.0+exp(0.0-va1)); Y[yb + r1b] = vb1/(1.0+exp(0.0-vb1));
            let va2: f32 = (c23_0 as f32)*(sw2a*xs); let vb2: f32 = (c23_2 as f32)*(sw2b*xs);
            Y[yb + r2a] = va2/(1.0+exp(0.0-va2)); Y[yb + r2b] = vb2/(1.0+exp(0.0-vb2));
            let va3: f32 = (c33_0 as f32)*(sw3a*xs); let vb3: f32 = (c33_2 as f32)*(sw3b*xs);
            Y[yb + r3a] = va3/(1.0+exp(0.0-va3)); Y[yb + r3b] = vb3/(1.0+exp(0.0-vb3));
        }
        if tb1 + 24 < n_tok {
            let xs: f32 = X_sc[tb1 + 24]; let yb: u32 = (tb1 + 24) * N;
            let va0: f32 = (c03_1 as f32)*(sw0a*xs); let vb0: f32 = (c03_3 as f32)*(sw0b*xs);
            Y[yb + r0a] = va0/(1.0+exp(0.0-va0)); Y[yb + r0b] = vb0/(1.0+exp(0.0-vb0));
            let va1: f32 = (c13_1 as f32)*(sw1a*xs); let vb1: f32 = (c13_3 as f32)*(sw1b*xs);
            Y[yb + r1a] = va1/(1.0+exp(0.0-va1)); Y[yb + r1b] = vb1/(1.0+exp(0.0-vb1));
            let va2: f32 = (c23_1 as f32)*(sw2a*xs); let vb2: f32 = (c23_3 as f32)*(sw2b*xs);
            Y[yb + r2a] = va2/(1.0+exp(0.0-va2)); Y[yb + r2b] = vb2/(1.0+exp(0.0-vb2));
            let va3: f32 = (c33_1 as f32)*(sw3a*xs); let vb3: f32 = (c33_3 as f32)*(sw3b*xs);
            Y[yb + r3a] = va3/(1.0+exp(0.0-va3)); Y[yb + r3b] = vb3/(1.0+exp(0.0-vb3));
        }
    } else if flags == 2 {
        // Packed BF16x2 output: Y[tok * (N/2) + (col/2)] = u32_to_f32(pack_bf16(col_even, col_odd))
        // Halves QKVZ bandwidth & VRAM footprint so B_sub=2048 fits 100% in 64 MB L2!
        let nh: u32 = N >> 1;
        let is_ev_r: bool = (gid & 1) == 0;
        let r0a_h: u32 = r0a >> 1; let r0b_h: u32 = r0b >> 1;
        let r1a_h: u32 = r1a >> 1; let r1b_h: u32 = r1b >> 1;
        let r2a_h: u32 = r2a >> 1; let r2b_h: u32 = r2b >> 1;
        let r3a_h: u32 = r3a >> 1; let r3b_h: u32 = r3b >> 1;
        var ok: bool = false; var xs: f32 = 0.0; var yb: u32 = 0;
        var a0: f32 = 0.0; var b0: f32 = 0.0; var a1: f32 = 0.0; var b1: f32 = 0.0;
        var a2: f32 = 0.0; var b2: f32 = 0.0; var a3: f32 = 0.0; var b3: f32 = 0.0;
        var pa0: f32 = 0.0; var pb0: f32 = 0.0; var pa1: f32 = 0.0; var pb1: f32 = 0.0;
        var pa2: f32 = 0.0; var pb2: f32 = 0.0; var pa3: f32 = 0.0; var pb3: f32 = 0.0;

        ok = tb0 < n_tok; xs = if ok { X_sc[tb0] } else { 0.0 };
        a0 = (c00_0 as f32)*(sw0a*xs); b0 = (c00_2 as f32)*(sw0b*xs);
        a1 = (c10_0 as f32)*(sw1a*xs); b1 = (c10_2 as f32)*(sw1b*xs);
        a2 = (c20_0 as f32)*(sw2a*xs); b2 = (c20_2 as f32)*(sw2b*xs);
        a3 = (c30_0 as f32)*(sw3a*xs); b3 = (c30_2 as f32)*(sw3b*xs);
        pa0 = gpu_shfl_xor(a0, 4); pb0 = gpu_shfl_xor(b0, 4);
        pa1 = gpu_shfl_xor(a1, 4); pb1 = gpu_shfl_xor(b1, 4);
        pa2 = gpu_shfl_xor(a2, 4); pb2 = gpu_shfl_xor(b2, 4);
        pa3 = gpu_shfl_xor(a3, 4); pb3 = gpu_shfl_xor(b3, 4);
        if ok && is_ev_r {
            yb = tb0 * nh;
            Y[yb + r0a_h] = gpu_u32_to_f32(gpu_pack_bf16(a0, pa0)); Y[yb + r0b_h] = gpu_u32_to_f32(gpu_pack_bf16(b0, pb0));
            Y[yb + r1a_h] = gpu_u32_to_f32(gpu_pack_bf16(a1, pa1)); Y[yb + r1b_h] = gpu_u32_to_f32(gpu_pack_bf16(b1, pb1));
            Y[yb + r2a_h] = gpu_u32_to_f32(gpu_pack_bf16(a2, pa2)); Y[yb + r2b_h] = gpu_u32_to_f32(gpu_pack_bf16(b2, pb2));
            Y[yb + r3a_h] = gpu_u32_to_f32(gpu_pack_bf16(a3, pa3)); Y[yb + r3b_h] = gpu_u32_to_f32(gpu_pack_bf16(b3, pb3));
        }

        ok = tb1 < n_tok; xs = if ok { X_sc[tb1] } else { 0.0 };
        a0 = (c00_1 as f32)*(sw0a*xs); b0 = (c00_3 as f32)*(sw0b*xs);
        a1 = (c10_1 as f32)*(sw1a*xs); b1 = (c10_3 as f32)*(sw1b*xs);
        a2 = (c20_1 as f32)*(sw2a*xs); b2 = (c20_3 as f32)*(sw2b*xs);
        a3 = (c30_1 as f32)*(sw3a*xs); b3 = (c30_3 as f32)*(sw3b*xs);
        pa0 = gpu_shfl_xor(a0, 4); pb0 = gpu_shfl_xor(b0, 4);
        pa1 = gpu_shfl_xor(a1, 4); pb1 = gpu_shfl_xor(b1, 4);
        pa2 = gpu_shfl_xor(a2, 4); pb2 = gpu_shfl_xor(b2, 4);
        pa3 = gpu_shfl_xor(a3, 4); pb3 = gpu_shfl_xor(b3, 4);
        if ok && is_ev_r {
            yb = tb1 * nh;
            Y[yb + r0a_h] = gpu_u32_to_f32(gpu_pack_bf16(a0, pa0)); Y[yb + r0b_h] = gpu_u32_to_f32(gpu_pack_bf16(b0, pb0));
            Y[yb + r1a_h] = gpu_u32_to_f32(gpu_pack_bf16(a1, pa1)); Y[yb + r1b_h] = gpu_u32_to_f32(gpu_pack_bf16(b1, pb1));
            Y[yb + r2a_h] = gpu_u32_to_f32(gpu_pack_bf16(a2, pa2)); Y[yb + r2b_h] = gpu_u32_to_f32(gpu_pack_bf16(b2, pb2));
            Y[yb + r3a_h] = gpu_u32_to_f32(gpu_pack_bf16(a3, pa3)); Y[yb + r3b_h] = gpu_u32_to_f32(gpu_pack_bf16(b3, pb3));
        }

        ok = (tb0 + 8) < n_tok; xs = if ok { X_sc[tb0 + 8] } else { 0.0 };
        a0 = (c01_0 as f32)*(sw0a*xs); b0 = (c01_2 as f32)*(sw0b*xs);
        a1 = (c11_0 as f32)*(sw1a*xs); b1 = (c11_2 as f32)*(sw1b*xs);
        a2 = (c21_0 as f32)*(sw2a*xs); b2 = (c21_2 as f32)*(sw2b*xs);
        a3 = (c31_0 as f32)*(sw3a*xs); b3 = (c31_2 as f32)*(sw3b*xs);
        pa0 = gpu_shfl_xor(a0, 4); pb0 = gpu_shfl_xor(b0, 4);
        pa1 = gpu_shfl_xor(a1, 4); pb1 = gpu_shfl_xor(b1, 4);
        pa2 = gpu_shfl_xor(a2, 4); pb2 = gpu_shfl_xor(b2, 4);
        pa3 = gpu_shfl_xor(a3, 4); pb3 = gpu_shfl_xor(b3, 4);
        if ok && is_ev_r {
            yb = (tb0 + 8) * nh;
            Y[yb + r0a_h] = gpu_u32_to_f32(gpu_pack_bf16(a0, pa0)); Y[yb + r0b_h] = gpu_u32_to_f32(gpu_pack_bf16(b0, pb0));
            Y[yb + r1a_h] = gpu_u32_to_f32(gpu_pack_bf16(a1, pa1)); Y[yb + r1b_h] = gpu_u32_to_f32(gpu_pack_bf16(b1, pb1));
            Y[yb + r2a_h] = gpu_u32_to_f32(gpu_pack_bf16(a2, pa2)); Y[yb + r2b_h] = gpu_u32_to_f32(gpu_pack_bf16(b2, pb2));
            Y[yb + r3a_h] = gpu_u32_to_f32(gpu_pack_bf16(a3, pa3)); Y[yb + r3b_h] = gpu_u32_to_f32(gpu_pack_bf16(b3, pb3));
        }

        ok = (tb1 + 8) < n_tok; xs = if ok { X_sc[tb1 + 8] } else { 0.0 };
        a0 = (c01_1 as f32)*(sw0a*xs); b0 = (c01_3 as f32)*(sw0b*xs);
        a1 = (c11_1 as f32)*(sw1a*xs); b1 = (c11_3 as f32)*(sw1b*xs);
        a2 = (c21_1 as f32)*(sw2a*xs); b2 = (c21_3 as f32)*(sw2b*xs);
        a3 = (c31_1 as f32)*(sw3a*xs); b3 = (c31_3 as f32)*(sw3b*xs);
        pa0 = gpu_shfl_xor(a0, 4); pb0 = gpu_shfl_xor(b0, 4);
        pa1 = gpu_shfl_xor(a1, 4); pb1 = gpu_shfl_xor(b1, 4);
        pa2 = gpu_shfl_xor(a2, 4); pb2 = gpu_shfl_xor(b2, 4);
        pa3 = gpu_shfl_xor(a3, 4); pb3 = gpu_shfl_xor(b3, 4);
        if ok && is_ev_r {
            yb = (tb1 + 8) * nh;
            Y[yb + r0a_h] = gpu_u32_to_f32(gpu_pack_bf16(a0, pa0)); Y[yb + r0b_h] = gpu_u32_to_f32(gpu_pack_bf16(b0, pb0));
            Y[yb + r1a_h] = gpu_u32_to_f32(gpu_pack_bf16(a1, pa1)); Y[yb + r1b_h] = gpu_u32_to_f32(gpu_pack_bf16(b1, pb1));
            Y[yb + r2a_h] = gpu_u32_to_f32(gpu_pack_bf16(a2, pa2)); Y[yb + r2b_h] = gpu_u32_to_f32(gpu_pack_bf16(b2, pb2));
            Y[yb + r3a_h] = gpu_u32_to_f32(gpu_pack_bf16(a3, pa3)); Y[yb + r3b_h] = gpu_u32_to_f32(gpu_pack_bf16(b3, pb3));
        }

        ok = (tb0 + 16) < n_tok; xs = if ok { X_sc[tb0 + 16] } else { 0.0 };
        a0 = (c02_0 as f32)*(sw0a*xs); b0 = (c02_2 as f32)*(sw0b*xs);
        a1 = (c12_0 as f32)*(sw1a*xs); b1 = (c12_2 as f32)*(sw1b*xs);
        a2 = (c22_0 as f32)*(sw2a*xs); b2 = (c22_2 as f32)*(sw2b*xs);
        a3 = (c32_0 as f32)*(sw3a*xs); b3 = (c32_2 as f32)*(sw3b*xs);
        pa0 = gpu_shfl_xor(a0, 4); pb0 = gpu_shfl_xor(b0, 4);
        pa1 = gpu_shfl_xor(a1, 4); pb1 = gpu_shfl_xor(b1, 4);
        pa2 = gpu_shfl_xor(a2, 4); pb2 = gpu_shfl_xor(b2, 4);
        pa3 = gpu_shfl_xor(a3, 4); pb3 = gpu_shfl_xor(b3, 4);
        if ok && is_ev_r {
            yb = (tb0 + 16) * nh;
            Y[yb + r0a_h] = gpu_u32_to_f32(gpu_pack_bf16(a0, pa0)); Y[yb + r0b_h] = gpu_u32_to_f32(gpu_pack_bf16(b0, pb0));
            Y[yb + r1a_h] = gpu_u32_to_f32(gpu_pack_bf16(a1, pa1)); Y[yb + r1b_h] = gpu_u32_to_f32(gpu_pack_bf16(b1, pb1));
            Y[yb + r2a_h] = gpu_u32_to_f32(gpu_pack_bf16(a2, pa2)); Y[yb + r2b_h] = gpu_u32_to_f32(gpu_pack_bf16(b2, pb2));
            Y[yb + r3a_h] = gpu_u32_to_f32(gpu_pack_bf16(a3, pa3)); Y[yb + r3b_h] = gpu_u32_to_f32(gpu_pack_bf16(b3, pb3));
        }

        ok = (tb1 + 16) < n_tok; xs = if ok { X_sc[tb1 + 16] } else { 0.0 };
        a0 = (c02_1 as f32)*(sw0a*xs); b0 = (c02_3 as f32)*(sw0b*xs);
        a1 = (c12_1 as f32)*(sw1a*xs); b1 = (c12_3 as f32)*(sw1b*xs);
        a2 = (c22_1 as f32)*(sw2a*xs); b2 = (c22_3 as f32)*(sw2b*xs);
        a3 = (c32_1 as f32)*(sw3a*xs); b3 = (c32_3 as f32)*(sw3b*xs);
        pa0 = gpu_shfl_xor(a0, 4); pb0 = gpu_shfl_xor(b0, 4);
        pa1 = gpu_shfl_xor(a1, 4); pb1 = gpu_shfl_xor(b1, 4);
        pa2 = gpu_shfl_xor(a2, 4); pb2 = gpu_shfl_xor(b2, 4);
        pa3 = gpu_shfl_xor(a3, 4); pb3 = gpu_shfl_xor(b3, 4);
        if ok && is_ev_r {
            yb = (tb1 + 16) * nh;
            Y[yb + r0a_h] = gpu_u32_to_f32(gpu_pack_bf16(a0, pa0)); Y[yb + r0b_h] = gpu_u32_to_f32(gpu_pack_bf16(b0, pb0));
            Y[yb + r1a_h] = gpu_u32_to_f32(gpu_pack_bf16(a1, pa1)); Y[yb + r1b_h] = gpu_u32_to_f32(gpu_pack_bf16(b1, pb1));
            Y[yb + r2a_h] = gpu_u32_to_f32(gpu_pack_bf16(a2, pa2)); Y[yb + r2b_h] = gpu_u32_to_f32(gpu_pack_bf16(b2, pb2));
            Y[yb + r3a_h] = gpu_u32_to_f32(gpu_pack_bf16(a3, pa3)); Y[yb + r3b_h] = gpu_u32_to_f32(gpu_pack_bf16(b3, pb3));
        }

        ok = (tb0 + 24) < n_tok; xs = if ok { X_sc[tb0 + 24] } else { 0.0 };
        a0 = (c03_0 as f32)*(sw0a*xs); b0 = (c03_2 as f32)*(sw0b*xs);
        a1 = (c13_0 as f32)*(sw1a*xs); b1 = (c13_2 as f32)*(sw1b*xs);
        a2 = (c23_0 as f32)*(sw2a*xs); b2 = (c23_2 as f32)*(sw2b*xs);
        a3 = (c33_0 as f32)*(sw3a*xs); b3 = (c33_2 as f32)*(sw3b*xs);
        pa0 = gpu_shfl_xor(a0, 4); pb0 = gpu_shfl_xor(b0, 4);
        pa1 = gpu_shfl_xor(a1, 4); pb1 = gpu_shfl_xor(b1, 4);
        pa2 = gpu_shfl_xor(a2, 4); pb2 = gpu_shfl_xor(b2, 4);
        pa3 = gpu_shfl_xor(a3, 4); pb3 = gpu_shfl_xor(b3, 4);
        if ok && is_ev_r {
            yb = (tb0 + 24) * nh;
            Y[yb + r0a_h] = gpu_u32_to_f32(gpu_pack_bf16(a0, pa0)); Y[yb + r0b_h] = gpu_u32_to_f32(gpu_pack_bf16(b0, pb0));
            Y[yb + r1a_h] = gpu_u32_to_f32(gpu_pack_bf16(a1, pa1)); Y[yb + r1b_h] = gpu_u32_to_f32(gpu_pack_bf16(b1, pb1));
            Y[yb + r2a_h] = gpu_u32_to_f32(gpu_pack_bf16(a2, pa2)); Y[yb + r2b_h] = gpu_u32_to_f32(gpu_pack_bf16(b2, pb2));
            Y[yb + r3a_h] = gpu_u32_to_f32(gpu_pack_bf16(a3, pa3)); Y[yb + r3b_h] = gpu_u32_to_f32(gpu_pack_bf16(b3, pb3));
        }

        ok = (tb1 + 24) < n_tok; xs = if ok { X_sc[tb1 + 24] } else { 0.0 };
        a0 = (c03_1 as f32)*(sw0a*xs); b0 = (c03_3 as f32)*(sw0b*xs);
        a1 = (c13_1 as f32)*(sw1a*xs); b1 = (c13_3 as f32)*(sw1b*xs);
        a2 = (c23_1 as f32)*(sw2a*xs); b2 = (c23_3 as f32)*(sw2b*xs);
        a3 = (c33_1 as f32)*(sw3a*xs); b3 = (c33_3 as f32)*(sw3b*xs);
        pa0 = gpu_shfl_xor(a0, 4); pb0 = gpu_shfl_xor(b0, 4);
        pa1 = gpu_shfl_xor(a1, 4); pb1 = gpu_shfl_xor(b1, 4);
        pa2 = gpu_shfl_xor(a2, 4); pb2 = gpu_shfl_xor(b2, 4);
        pa3 = gpu_shfl_xor(a3, 4); pb3 = gpu_shfl_xor(b3, 4);
        if ok && is_ev_r {
            yb = (tb1 + 24) * nh;
            Y[yb + r0a_h] = gpu_u32_to_f32(gpu_pack_bf16(a0, pa0)); Y[yb + r0b_h] = gpu_u32_to_f32(gpu_pack_bf16(b0, pb0));
            Y[yb + r1a_h] = gpu_u32_to_f32(gpu_pack_bf16(a1, pa1)); Y[yb + r1b_h] = gpu_u32_to_f32(gpu_pack_bf16(b1, pb1));
            Y[yb + r2a_h] = gpu_u32_to_f32(gpu_pack_bf16(a2, pa2)); Y[yb + r2b_h] = gpu_u32_to_f32(gpu_pack_bf16(b2, pb2));
            Y[yb + r3a_h] = gpu_u32_to_f32(gpu_pack_bf16(a3, pa3)); Y[yb + r3b_h] = gpu_u32_to_f32(gpu_pack_bf16(b3, pb3));
        }
    } else {
        if tb0 + 0 < n_tok {
            let xs: f32 = X_sc[tb0 + 0]; let yb: u32 = (tb0 + 0) * N;
            Y[yb + r0a] = (c00_0 as f32)*(sw0a*xs); Y[yb + r0b] = (c00_2 as f32)*(sw0b*xs);
            Y[yb + r1a] = (c10_0 as f32)*(sw1a*xs); Y[yb + r1b] = (c10_2 as f32)*(sw1b*xs);
            Y[yb + r2a] = (c20_0 as f32)*(sw2a*xs); Y[yb + r2b] = (c20_2 as f32)*(sw2b*xs);
            Y[yb + r3a] = (c30_0 as f32)*(sw3a*xs); Y[yb + r3b] = (c30_2 as f32)*(sw3b*xs);
        }
        if tb1 + 0 < n_tok {
            let xs: f32 = X_sc[tb1 + 0]; let yb: u32 = (tb1 + 0) * N;
            Y[yb + r0a] = (c00_1 as f32)*(sw0a*xs); Y[yb + r0b] = (c00_3 as f32)*(sw0b*xs);
            Y[yb + r1a] = (c10_1 as f32)*(sw1a*xs); Y[yb + r1b] = (c10_3 as f32)*(sw1b*xs);
            Y[yb + r2a] = (c20_1 as f32)*(sw2a*xs); Y[yb + r2b] = (c20_3 as f32)*(sw2b*xs);
            Y[yb + r3a] = (c30_1 as f32)*(sw3a*xs); Y[yb + r3b] = (c30_3 as f32)*(sw3b*xs);
        }
        if tb0 + 8 < n_tok {
            let xs: f32 = X_sc[tb0 + 8]; let yb: u32 = (tb0 + 8) * N;
            Y[yb + r0a] = (c01_0 as f32)*(sw0a*xs); Y[yb + r0b] = (c01_2 as f32)*(sw0b*xs);
            Y[yb + r1a] = (c11_0 as f32)*(sw1a*xs); Y[yb + r1b] = (c11_2 as f32)*(sw1b*xs);
            Y[yb + r2a] = (c21_0 as f32)*(sw2a*xs); Y[yb + r2b] = (c21_2 as f32)*(sw2b*xs);
            Y[yb + r3a] = (c31_0 as f32)*(sw3a*xs); Y[yb + r3b] = (c31_2 as f32)*(sw3b*xs);
        }
        if tb1 + 8 < n_tok {
            let xs: f32 = X_sc[tb1 + 8]; let yb: u32 = (tb1 + 8) * N;
            Y[yb + r0a] = (c01_1 as f32)*(sw0a*xs); Y[yb + r0b] = (c01_3 as f32)*(sw0b*xs);
            Y[yb + r1a] = (c11_1 as f32)*(sw1a*xs); Y[yb + r1b] = (c11_3 as f32)*(sw1b*xs);
            Y[yb + r2a] = (c21_1 as f32)*(sw2a*xs); Y[yb + r2b] = (c21_3 as f32)*(sw2b*xs);
            Y[yb + r3a] = (c31_1 as f32)*(sw3a*xs); Y[yb + r3b] = (c31_3 as f32)*(sw3b*xs);
        }
        if tb0 + 16 < n_tok {
            let xs: f32 = X_sc[tb0 + 16]; let yb: u32 = (tb0 + 16) * N;
            Y[yb + r0a] = (c02_0 as f32)*(sw0a*xs); Y[yb + r0b] = (c02_2 as f32)*(sw0b*xs);
            Y[yb + r1a] = (c12_0 as f32)*(sw1a*xs); Y[yb + r1b] = (c12_2 as f32)*(sw1b*xs);
            Y[yb + r2a] = (c22_0 as f32)*(sw2a*xs); Y[yb + r2b] = (c22_2 as f32)*(sw2b*xs);
            Y[yb + r3a] = (c32_0 as f32)*(sw3a*xs); Y[yb + r3b] = (c32_2 as f32)*(sw3b*xs);
        }
        if tb1 + 16 < n_tok {
            let xs: f32 = X_sc[tb1 + 16]; let yb: u32 = (tb1 + 16) * N;
            Y[yb + r0a] = (c02_1 as f32)*(sw0a*xs); Y[yb + r0b] = (c02_3 as f32)*(sw0b*xs);
            Y[yb + r1a] = (c12_1 as f32)*(sw1a*xs); Y[yb + r1b] = (c12_3 as f32)*(sw1b*xs);
            Y[yb + r2a] = (c22_1 as f32)*(sw2a*xs); Y[yb + r2b] = (c22_3 as f32)*(sw2b*xs);
            Y[yb + r3a] = (c32_1 as f32)*(sw3a*xs); Y[yb + r3b] = (c32_3 as f32)*(sw3b*xs);
        }
        if tb0 + 24 < n_tok {
            let xs: f32 = X_sc[tb0 + 24]; let yb: u32 = (tb0 + 24) * N;
            Y[yb + r0a] = (c03_0 as f32)*(sw0a*xs); Y[yb + r0b] = (c03_2 as f32)*(sw0b*xs);
            Y[yb + r1a] = (c13_0 as f32)*(sw1a*xs); Y[yb + r1b] = (c13_2 as f32)*(sw1b*xs);
            Y[yb + r2a] = (c23_0 as f32)*(sw2a*xs); Y[yb + r2b] = (c23_2 as f32)*(sw2b*xs);
            Y[yb + r3a] = (c33_0 as f32)*(sw3a*xs); Y[yb + r3b] = (c33_2 as f32)*(sw3b*xs);
        }
        if tb1 + 24 < n_tok {
            let xs: f32 = X_sc[tb1 + 24]; let yb: u32 = (tb1 + 24) * N;
            Y[yb + r0a] = (c03_1 as f32)*(sw0a*xs); Y[yb + r0b] = (c03_3 as f32)*(sw0b*xs);
            Y[yb + r1a] = (c13_1 as f32)*(sw1a*xs); Y[yb + r1b] = (c13_3 as f32)*(sw1b*xs);
            Y[yb + r2a] = (c23_1 as f32)*(sw2a*xs); Y[yb + r2b] = (c23_3 as f32)*(sw2b*xs);
            Y[yb + r3a] = (c33_1 as f32)*(sw3a*xs); Y[yb + r3b] = (c33_3 as f32)*(sw3b*xs);
        }
    }
}

// =========================================================================
// 14b. Native Blackwell 128x128 Double-Buffered cp.async16 INT8 Tensor Core GEMM
//      BM=128 rows x BN=128 toks x BK=64, wg=256 (8 warps: 2x4 -> 64x32/warp),
//      32 KB double-buffered SMEM (2 blks/SM = 16 warps/SM!), 1 barrier/K64, -33% L2 traffic!
//      Supports flags==0 (FP32) and flags==2 (packed BF16x2)!
//      Dispatch: (N / 128, (n_tok + 127) / 128, 1), wg=(256, 1, 1)
// =========================================================================
fn basalt_cu_pf_gemm_i8_128x128(
    X_q8: const UVec4[:],     // [n_tok * (K/16)]
    X_sc: const f32[:],       // [n_tok]
    W_i8: const UVec4[:],     // [total_rows * (K/16)]
    W_sc: const f32[:],       // [total_rows]
    cfg: const u32[:],        // [n_tok, N, K32, w_off_v4, s_off_f32, flags]
    Y: distinct f32[:]        // [n_tok * N] (or packed BF16x2 [n_tok * (N/2)] when flags==2)
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let wm: u32 = wy >> 2; // 0..1 (64 rows/warp)
    let wn: u32 = wy & 3;  // 0..3 (32 toks/warp)
    let lane: u32 = lx & 31;
    let gid: u32 = lane >> 2;
    let tid: u32 = lane & 3;

    let n_tok: u32 = cfg[0];
    let N: u32 = cfg[1];
    let K32: u32 = cfg[2];
    let w_off_v4: u32 = cfg[3];
    let s_off: u32 = cfg[4];
    let flags: u32 = cfg[5];
    let kv4: u32 = K32 << 1;
    let K64: u32 = K32 >> 1;

    // L2-swizzled CTA order (8-wide M-groups walk all N-tiles -> keeps W 100% L2-hot even with 50 MB Y!)
    let num_m: u32 = N >> 7;
    let num_n: u32 = (n_tok + 127) >> 7;
    let cid: u32 = gpu_wg_y() * num_m + gpu_wg_x();
    let gw: u32 = if num_m >= 8 { 8 } else { num_m };
    let grp_sz: u32 = gw * num_n;
    let grp_id: u32 = cid / grp_sz;
    let in_grp: u32 = cid - grp_id * grp_sz;
    let rem_m: u32 = num_m - grp_id * gw;
    let cur_w: u32 = if rem_m < gw { rem_m } else { gw };
    let row0: u32 = (grp_id * gw + (in_grp % cur_w)) * 128;
    let tok0: u32 = (in_grp / cur_w) * 128;
    if tok0 >= n_tok { return; }

    var sW0: u32[2048] = [0; 2048]; // 128 rows x 16 u32 = 8 KB (stage 0)
    var sW1: u32[2048] = [0; 2048]; // 128 rows x 16 u32 = 8 KB (stage 1)
    var sX0: u32[2048] = [0; 2048]; // 128 toks x 16 u32 = 8 KB (stage 0)
    var sX1: u32[2048] = [0; 2048]; // 128 toks x 16 u32 = 8 KB (stage 1)

    var c00_0: i32 = 0; var c00_1: i32 = 0; var c00_2: i32 = 0; var c00_3: i32 = 0;
    var c01_0: i32 = 0; var c01_1: i32 = 0; var c01_2: i32 = 0; var c01_3: i32 = 0;
    var c02_0: i32 = 0; var c02_1: i32 = 0; var c02_2: i32 = 0; var c02_3: i32 = 0;
    var c03_0: i32 = 0; var c03_1: i32 = 0; var c03_2: i32 = 0; var c03_3: i32 = 0;
    var c10_0: i32 = 0; var c10_1: i32 = 0; var c10_2: i32 = 0; var c10_3: i32 = 0;
    var c11_0: i32 = 0; var c11_1: i32 = 0; var c11_2: i32 = 0; var c11_3: i32 = 0;
    var c12_0: i32 = 0; var c12_1: i32 = 0; var c12_2: i32 = 0; var c12_3: i32 = 0;
    var c13_0: i32 = 0; var c13_1: i32 = 0; var c13_2: i32 = 0; var c13_3: i32 = 0;
    var c20_0: i32 = 0; var c20_1: i32 = 0; var c20_2: i32 = 0; var c20_3: i32 = 0;
    var c21_0: i32 = 0; var c21_1: i32 = 0; var c21_2: i32 = 0; var c21_3: i32 = 0;
    var c22_0: i32 = 0; var c22_1: i32 = 0; var c22_2: i32 = 0; var c22_3: i32 = 0;
    var c23_0: i32 = 0; var c23_1: i32 = 0; var c23_2: i32 = 0; var c23_3: i32 = 0;
    var c30_0: i32 = 0; var c30_1: i32 = 0; var c30_2: i32 = 0; var c30_3: i32 = 0;
    var c31_0: i32 = 0; var c31_1: i32 = 0; var c31_2: i32 = 0; var c31_3: i32 = 0;
    var c32_0: i32 = 0; var c32_1: i32 = 0; var c32_2: i32 = 0; var c32_3: i32 = 0;
    var c33_0: i32 = 0; var c33_1: i32 = 0; var c33_2: i32 = 0; var c33_3: i32 = 0;

    let lr: u32 = lx >> 2; let lc: u32 = lx & 3;
    let lc_sw: u32 = (lc * 4) ^ (((lr >> 1) & 3) << 2);
    let sd0: u32 = lr * 16 + lc_sw;
    let sd1: u32 = (lr + 64) * 16 + lc_sw;
    let wb0: u32 = w_off_v4 + (row0 + lr) * kv4 + lc;
    let wb1: u32 = w_off_v4 + (row0 + lr + 64) * kv4 + lc;
    let xby0: u32 = if (tok0 + lr) < n_tok { 16 } else { 0 };
    let xby1: u32 = if (tok0 + lr + 64) < n_tok { 16 } else { 0 };
    let xb0: u32 = (tok0 + lr) * kv4 + lc;
    let xb1: u32 = (tok0 + lr + 64) * kv4 + lc;

    let la_r: u32 = lane & 15;
    let la_c: u32 = (lane >> 4) * 4;
    let la_sw: u32 = ((la_r >> 1) & 3) << 2;
    let wa0: u32 = (wm * 64 + 0  + la_r) * 16;
    let wa1: u32 = (wm * 64 + 16 + la_r) * 16;
    let wa2: u32 = (wm * 64 + 32 + la_r) * 16;
    let wa3: u32 = (wm * 64 + 48 + la_r) * 16;

    let bm: u32 = lane >> 3;
    let lb_r: u32 = (bm >> 1) * 8 + (lane & 7);
    let lb_c: u32 = (bm & 1) * 4;
    let lb_sw: u32 = ((lb_r >> 1) & 3) << 2;
    let xb_s0: u32 = (wn * 32 + 0  + lb_r) * 16;
    let xb_s1: u32 = (wn * 32 + 16 + lb_r) * 16;

    // Prologue: load k = 0 into stage 0
    gpu_cp_async16(sW0, sd0, W_i8, wb0);
    gpu_cp_async16(sW0, sd1, W_i8, wb1);
    gpu_cp_async16_z(sX0, sd0, X_q8, xb0, xby0);
    gpu_cp_async16_z(sX0, sd1, X_q8, xb1, xby1);
    gpu_cp_async_commit();
    gpu_cp_async_wait0();
    gpu_barrier();

    var k: u32 = 0;
    while k < K64 {
        if k + 1 < K64 {
            let ko: u32 = (k + 1) * 4;
            gpu_cp_async16(sW1, sd0, W_i8, wb0 + ko);
            gpu_cp_async16(sW1, sd1, W_i8, wb1 + ko);
            gpu_cp_async16_z(sX1, sd0, X_q8, xb0 + ko, xby0);
            gpu_cp_async16_z(sX1, sd1, X_q8, xb1 + ko, xby1);
            gpu_cp_async_commit();
        }
        for ks in 0..2 {
            let ac: u32 = ((ks as u32) * 8 + la_c) ^ la_sw;
            let bc: u32 = ((ks as u32) * 8 + lb_c) ^ lb_sw;
            var b00: u32 = 0; var b01: u32 = 0; var b10: u32 = 0; var b11: u32 = 0;
            var b20: u32 = 0; var b21: u32 = 0; var b30: u32 = 0; var b31: u32 = 0;
            gpu_ldmatrix_x4(b00, b01, b10, b11, sX0, xb_s0 + bc);
            gpu_ldmatrix_x4(b20, b21, b30, b31, sX0, xb_s1 + bc);
            var a0: u32 = 0; var a1: u32 = 0; var a2: u32 = 0; var a3: u32 = 0;
            gpu_ldmatrix_x4(a0, a1, a2, a3, sW0, wa0 + ac);
            gpu_mma_i8_16x8x32(c00_0, c00_1, c00_2, c00_3, a0, a1, a2, a3, b00, b01);
            gpu_mma_i8_16x8x32(c01_0, c01_1, c01_2, c01_3, a0, a1, a2, a3, b10, b11);
            gpu_mma_i8_16x8x32(c02_0, c02_1, c02_2, c02_3, a0, a1, a2, a3, b20, b21);
            gpu_mma_i8_16x8x32(c03_0, c03_1, c03_2, c03_3, a0, a1, a2, a3, b30, b31);
            gpu_ldmatrix_x4(a0, a1, a2, a3, sW0, wa1 + ac);
            gpu_mma_i8_16x8x32(c10_0, c10_1, c10_2, c10_3, a0, a1, a2, a3, b00, b01);
            gpu_mma_i8_16x8x32(c11_0, c11_1, c11_2, c11_3, a0, a1, a2, a3, b10, b11);
            gpu_mma_i8_16x8x32(c12_0, c12_1, c12_2, c12_3, a0, a1, a2, a3, b20, b21);
            gpu_mma_i8_16x8x32(c13_0, c13_1, c13_2, c13_3, a0, a1, a2, a3, b30, b31);
            gpu_ldmatrix_x4(a0, a1, a2, a3, sW0, wa2 + ac);
            gpu_mma_i8_16x8x32(c20_0, c20_1, c20_2, c20_3, a0, a1, a2, a3, b00, b01);
            gpu_mma_i8_16x8x32(c21_0, c21_1, c21_2, c21_3, a0, a1, a2, a3, b10, b11);
            gpu_mma_i8_16x8x32(c22_0, c22_1, c22_2, c22_3, a0, a1, a2, a3, b20, b21);
            gpu_mma_i8_16x8x32(c23_0, c23_1, c23_2, c23_3, a0, a1, a2, a3, b30, b31);
            gpu_ldmatrix_x4(a0, a1, a2, a3, sW0, wa3 + ac);
            gpu_mma_i8_16x8x32(c30_0, c30_1, c30_2, c30_3, a0, a1, a2, a3, b00, b01);
            gpu_mma_i8_16x8x32(c31_0, c31_1, c31_2, c31_3, a0, a1, a2, a3, b10, b11);
            gpu_mma_i8_16x8x32(c32_0, c32_1, c32_2, c32_3, a0, a1, a2, a3, b20, b21);
            gpu_mma_i8_16x8x32(c33_0, c33_1, c33_2, c33_3, a0, a1, a2, a3, b30, b31);
        }
        if k + 1 < K64 {
            gpu_cp_async_wait0();
            gpu_barrier();
            if k + 2 < K64 {
                let ko: u32 = (k + 2) * 4;
                gpu_cp_async16(sW0, sd0, W_i8, wb0 + ko);
                gpu_cp_async16(sW0, sd1, W_i8, wb1 + ko);
                gpu_cp_async16_z(sX0, sd0, X_q8, xb0 + ko, xby0);
                gpu_cp_async16_z(sX0, sd1, X_q8, xb1 + ko, xby1);
                gpu_cp_async_commit();
            }
            for ks in 0..2 {
                let ac: u32 = ((ks as u32) * 8 + la_c) ^ la_sw;
                let bc: u32 = ((ks as u32) * 8 + lb_c) ^ lb_sw;
                var b00: u32 = 0; var b01: u32 = 0; var b10: u32 = 0; var b11: u32 = 0;
                var b20: u32 = 0; var b21: u32 = 0; var b30: u32 = 0; var b31: u32 = 0;
                gpu_ldmatrix_x4(b00, b01, b10, b11, sX1, xb_s0 + bc);
                gpu_ldmatrix_x4(b20, b21, b30, b31, sX1, xb_s1 + bc);
                var a0: u32 = 0; var a1: u32 = 0; var a2: u32 = 0; var a3: u32 = 0;
                gpu_ldmatrix_x4(a0, a1, a2, a3, sW1, wa0 + ac);
                gpu_mma_i8_16x8x32(c00_0, c00_1, c00_2, c00_3, a0, a1, a2, a3, b00, b01);
                gpu_mma_i8_16x8x32(c01_0, c01_1, c01_2, c01_3, a0, a1, a2, a3, b10, b11);
                gpu_mma_i8_16x8x32(c02_0, c02_1, c02_2, c02_3, a0, a1, a2, a3, b20, b21);
                gpu_mma_i8_16x8x32(c03_0, c03_1, c03_2, c03_3, a0, a1, a2, a3, b30, b31);
                gpu_ldmatrix_x4(a0, a1, a2, a3, sW1, wa1 + ac);
                gpu_mma_i8_16x8x32(c10_0, c10_1, c10_2, c10_3, a0, a1, a2, a3, b00, b01);
                gpu_mma_i8_16x8x32(c11_0, c11_1, c11_2, c11_3, a0, a1, a2, a3, b10, b11);
                gpu_mma_i8_16x8x32(c12_0, c12_1, c12_2, c12_3, a0, a1, a2, a3, b20, b21);
                gpu_mma_i8_16x8x32(c13_0, c13_1, c13_2, c13_3, a0, a1, a2, a3, b30, b31);
                gpu_ldmatrix_x4(a0, a1, a2, a3, sW1, wa2 + ac);
                gpu_mma_i8_16x8x32(c20_0, c20_1, c20_2, c20_3, a0, a1, a2, a3, b00, b01);
                gpu_mma_i8_16x8x32(c21_0, c21_1, c21_2, c21_3, a0, a1, a2, a3, b10, b11);
                gpu_mma_i8_16x8x32(c22_0, c22_1, c22_2, c22_3, a0, a1, a2, a3, b20, b21);
                gpu_mma_i8_16x8x32(c23_0, c23_1, c23_2, c23_3, a0, a1, a2, a3, b30, b31);
                gpu_ldmatrix_x4(a0, a1, a2, a3, sW1, wa3 + ac);
                gpu_mma_i8_16x8x32(c30_0, c30_1, c30_2, c30_3, a0, a1, a2, a3, b00, b01);
                gpu_mma_i8_16x8x32(c31_0, c31_1, c31_2, c31_3, a0, a1, a2, a3, b10, b11);
                gpu_mma_i8_16x8x32(c32_0, c32_1, c32_2, c32_3, a0, a1, a2, a3, b20, b21);
                gpu_mma_i8_16x8x32(c33_0, c33_1, c33_2, c33_3, a0, a1, a2, a3, b30, b31);
            }
            if k + 2 < K64 {
                gpu_cp_async_wait0();
                gpu_barrier();
            }
        }
        k = k + 2;
    }

    let r0a: u32 = row0 + wm * 64 + gid;      let r0b: u32 = r0a + 8;
    let sw0a: f32 = W_sc[s_off + r0a];        let sw0b: f32 = W_sc[s_off + r0b];
    let r1a: u32 = row0 + wm * 64 + 16 + gid; let r1b: u32 = r1a + 8;
    let sw1a: f32 = W_sc[s_off + r1a];        let sw1b: f32 = W_sc[s_off + r1b];
    let r2a: u32 = row0 + wm * 64 + 32 + gid; let r2b: u32 = r2a + 8;
    let sw2a: f32 = W_sc[s_off + r2a];        let sw2b: f32 = W_sc[s_off + r2b];
    let r3a: u32 = row0 + wm * 64 + 48 + gid; let r3b: u32 = r3a + 8;
    let sw3a: f32 = W_sc[s_off + r3a];        let sw3b: f32 = W_sc[s_off + r3b];
    let tb0: u32 = tok0 + wn * 32 + tid * 2;  let tb1: u32 = tb0 + 1;
    if flags == 2 {
        let nh: u32 = N >> 1;
        let is_ev_r: bool = (gid & 1) == 0;
        let r0a_h: u32 = r0a >> 1; let r0b_h: u32 = r0b >> 1;
        let r1a_h: u32 = r1a >> 1; let r1b_h: u32 = r1b >> 1;
        let r2a_h: u32 = r2a >> 1; let r2b_h: u32 = r2b >> 1;
        let r3a_h: u32 = r3a >> 1; let r3b_h: u32 = r3b >> 1;
        var ok: bool = false; var xs: f32 = 0.0; var yb: u32 = 0;
        var a0: f32 = 0.0; var b0: f32 = 0.0; var a1: f32 = 0.0; var b1: f32 = 0.0;
        var a2: f32 = 0.0; var b2: f32 = 0.0; var a3: f32 = 0.0; var b3: f32 = 0.0;
        var pa0: f32 = 0.0; var pb0: f32 = 0.0; var pa1: f32 = 0.0; var pb1: f32 = 0.0;
        var pa2: f32 = 0.0; var pb2: f32 = 0.0; var pa3: f32 = 0.0; var pb3: f32 = 0.0;

        ok = tb0 < n_tok; xs = if ok { X_sc[tb0] } else { 0.0 };
        a0 = (c00_0 as f32)*(sw0a*xs); b0 = (c00_2 as f32)*(sw0b*xs);
        a1 = (c10_0 as f32)*(sw1a*xs); b1 = (c10_2 as f32)*(sw1b*xs);
        a2 = (c20_0 as f32)*(sw2a*xs); b2 = (c20_2 as f32)*(sw2b*xs);
        a3 = (c30_0 as f32)*(sw3a*xs); b3 = (c30_2 as f32)*(sw3b*xs);
        pa0 = gpu_shfl_xor(a0, 4); pb0 = gpu_shfl_xor(b0, 4);
        pa1 = gpu_shfl_xor(a1, 4); pb1 = gpu_shfl_xor(b1, 4);
        pa2 = gpu_shfl_xor(a2, 4); pb2 = gpu_shfl_xor(b2, 4);
        pa3 = gpu_shfl_xor(a3, 4); pb3 = gpu_shfl_xor(b3, 4);
        if ok && is_ev_r {
            yb = tb0 * nh;
            Y[yb + r0a_h] = gpu_u32_to_f32(gpu_pack_bf16(a0, pa0)); Y[yb + r0b_h] = gpu_u32_to_f32(gpu_pack_bf16(b0, pb0));
            Y[yb + r1a_h] = gpu_u32_to_f32(gpu_pack_bf16(a1, pa1)); Y[yb + r1b_h] = gpu_u32_to_f32(gpu_pack_bf16(b1, pb1));
            Y[yb + r2a_h] = gpu_u32_to_f32(gpu_pack_bf16(a2, pa2)); Y[yb + r2b_h] = gpu_u32_to_f32(gpu_pack_bf16(b2, pb2));
            Y[yb + r3a_h] = gpu_u32_to_f32(gpu_pack_bf16(a3, pa3)); Y[yb + r3b_h] = gpu_u32_to_f32(gpu_pack_bf16(b3, pb3));
        }
        ok = tb1 < n_tok; xs = if ok { X_sc[tb1] } else { 0.0 };
        a0 = (c00_1 as f32)*(sw0a*xs); b0 = (c00_3 as f32)*(sw0b*xs);
        a1 = (c10_1 as f32)*(sw1a*xs); b1 = (c10_3 as f32)*(sw1b*xs);
        a2 = (c20_1 as f32)*(sw2a*xs); b2 = (c20_3 as f32)*(sw2b*xs);
        a3 = (c30_1 as f32)*(sw3a*xs); b3 = (c30_3 as f32)*(sw3b*xs);
        pa0 = gpu_shfl_xor(a0, 4); pb0 = gpu_shfl_xor(b0, 4);
        pa1 = gpu_shfl_xor(a1, 4); pb1 = gpu_shfl_xor(b1, 4);
        pa2 = gpu_shfl_xor(a2, 4); pb2 = gpu_shfl_xor(b2, 4);
        pa3 = gpu_shfl_xor(a3, 4); pb3 = gpu_shfl_xor(b3, 4);
        if ok && is_ev_r {
            yb = tb1 * nh;
            Y[yb + r0a_h] = gpu_u32_to_f32(gpu_pack_bf16(a0, pa0)); Y[yb + r0b_h] = gpu_u32_to_f32(gpu_pack_bf16(b0, pb0));
            Y[yb + r1a_h] = gpu_u32_to_f32(gpu_pack_bf16(a1, pa1)); Y[yb + r1b_h] = gpu_u32_to_f32(gpu_pack_bf16(b1, pb1));
            Y[yb + r2a_h] = gpu_u32_to_f32(gpu_pack_bf16(a2, pa2)); Y[yb + r2b_h] = gpu_u32_to_f32(gpu_pack_bf16(b2, pb2));
            Y[yb + r3a_h] = gpu_u32_to_f32(gpu_pack_bf16(a3, pa3)); Y[yb + r3b_h] = gpu_u32_to_f32(gpu_pack_bf16(b3, pb3));
        }
        ok = (tb0 + 8) < n_tok; xs = if ok { X_sc[tb0 + 8] } else { 0.0 };
        a0 = (c01_0 as f32)*(sw0a*xs); b0 = (c01_2 as f32)*(sw0b*xs);
        a1 = (c11_0 as f32)*(sw1a*xs); b1 = (c11_2 as f32)*(sw1b*xs);
        a2 = (c21_0 as f32)*(sw2a*xs); b2 = (c21_2 as f32)*(sw2b*xs);
        a3 = (c31_0 as f32)*(sw3a*xs); b3 = (c31_2 as f32)*(sw3b*xs);
        pa0 = gpu_shfl_xor(a0, 4); pb0 = gpu_shfl_xor(b0, 4);
        pa1 = gpu_shfl_xor(a1, 4); pb1 = gpu_shfl_xor(b1, 4);
        pa2 = gpu_shfl_xor(a2, 4); pb2 = gpu_shfl_xor(b2, 4);
        pa3 = gpu_shfl_xor(a3, 4); pb3 = gpu_shfl_xor(b3, 4);
        if ok && is_ev_r {
            yb = (tb0 + 8) * nh;
            Y[yb + r0a_h] = gpu_u32_to_f32(gpu_pack_bf16(a0, pa0)); Y[yb + r0b_h] = gpu_u32_to_f32(gpu_pack_bf16(b0, pb0));
            Y[yb + r1a_h] = gpu_u32_to_f32(gpu_pack_bf16(a1, pa1)); Y[yb + r1b_h] = gpu_u32_to_f32(gpu_pack_bf16(b1, pb1));
            Y[yb + r2a_h] = gpu_u32_to_f32(gpu_pack_bf16(a2, pa2)); Y[yb + r2b_h] = gpu_u32_to_f32(gpu_pack_bf16(b2, pb2));
            Y[yb + r3a_h] = gpu_u32_to_f32(gpu_pack_bf16(a3, pa3)); Y[yb + r3b_h] = gpu_u32_to_f32(gpu_pack_bf16(b3, pb3));
        }
        ok = (tb1 + 8) < n_tok; xs = if ok { X_sc[tb1 + 8] } else { 0.0 };
        a0 = (c01_1 as f32)*(sw0a*xs); b0 = (c01_3 as f32)*(sw0b*xs);
        a1 = (c11_1 as f32)*(sw1a*xs); b1 = (c11_3 as f32)*(sw1b*xs);
        a2 = (c21_1 as f32)*(sw2a*xs); b2 = (c21_3 as f32)*(sw2b*xs);
        a3 = (c31_1 as f32)*(sw3a*xs); b3 = (c31_3 as f32)*(sw3b*xs);
        pa0 = gpu_shfl_xor(a0, 4); pb0 = gpu_shfl_xor(b0, 4);
        pa1 = gpu_shfl_xor(a1, 4); pb1 = gpu_shfl_xor(b1, 4);
        pa2 = gpu_shfl_xor(a2, 4); pb2 = gpu_shfl_xor(b2, 4);
        pa3 = gpu_shfl_xor(a3, 4); pb3 = gpu_shfl_xor(b3, 4);
        if ok && is_ev_r {
            yb = (tb1 + 8) * nh;
            Y[yb + r0a_h] = gpu_u32_to_f32(gpu_pack_bf16(a0, pa0)); Y[yb + r0b_h] = gpu_u32_to_f32(gpu_pack_bf16(b0, pb0));
            Y[yb + r1a_h] = gpu_u32_to_f32(gpu_pack_bf16(a1, pa1)); Y[yb + r1b_h] = gpu_u32_to_f32(gpu_pack_bf16(b1, pb1));
            Y[yb + r2a_h] = gpu_u32_to_f32(gpu_pack_bf16(a2, pa2)); Y[yb + r2b_h] = gpu_u32_to_f32(gpu_pack_bf16(b2, pb2));
            Y[yb + r3a_h] = gpu_u32_to_f32(gpu_pack_bf16(a3, pa3)); Y[yb + r3b_h] = gpu_u32_to_f32(gpu_pack_bf16(b3, pb3));
        }
        ok = (tb0 + 16) < n_tok; xs = if ok { X_sc[tb0 + 16] } else { 0.0 };
        a0 = (c02_0 as f32)*(sw0a*xs); b0 = (c02_2 as f32)*(sw0b*xs);
        a1 = (c12_0 as f32)*(sw1a*xs); b1 = (c12_2 as f32)*(sw1b*xs);
        a2 = (c22_0 as f32)*(sw2a*xs); b2 = (c22_2 as f32)*(sw2b*xs);
        a3 = (c32_0 as f32)*(sw3a*xs); b3 = (c32_2 as f32)*(sw3b*xs);
        pa0 = gpu_shfl_xor(a0, 4); pb0 = gpu_shfl_xor(b0, 4);
        pa1 = gpu_shfl_xor(a1, 4); pb1 = gpu_shfl_xor(b1, 4);
        pa2 = gpu_shfl_xor(a2, 4); pb2 = gpu_shfl_xor(b2, 4);
        pa3 = gpu_shfl_xor(a3, 4); pb3 = gpu_shfl_xor(b3, 4);
        if ok && is_ev_r {
            yb = (tb0 + 16) * nh;
            Y[yb + r0a_h] = gpu_u32_to_f32(gpu_pack_bf16(a0, pa0)); Y[yb + r0b_h] = gpu_u32_to_f32(gpu_pack_bf16(b0, pb0));
            Y[yb + r1a_h] = gpu_u32_to_f32(gpu_pack_bf16(a1, pa1)); Y[yb + r1b_h] = gpu_u32_to_f32(gpu_pack_bf16(b1, pb1));
            Y[yb + r2a_h] = gpu_u32_to_f32(gpu_pack_bf16(a2, pa2)); Y[yb + r2b_h] = gpu_u32_to_f32(gpu_pack_bf16(b2, pb2));
            Y[yb + r3a_h] = gpu_u32_to_f32(gpu_pack_bf16(a3, pa3)); Y[yb + r3b_h] = gpu_u32_to_f32(gpu_pack_bf16(b3, pb3));
        }
        ok = (tb1 + 16) < n_tok; xs = if ok { X_sc[tb1 + 16] } else { 0.0 };
        a0 = (c02_1 as f32)*(sw0a*xs); b0 = (c02_3 as f32)*(sw0b*xs);
        a1 = (c12_1 as f32)*(sw1a*xs); b1 = (c12_3 as f32)*(sw1b*xs);
        a2 = (c22_1 as f32)*(sw2a*xs); b2 = (c22_3 as f32)*(sw2b*xs);
        a3 = (c32_1 as f32)*(sw3a*xs); b3 = (c32_3 as f32)*(sw3b*xs);
        pa0 = gpu_shfl_xor(a0, 4); pb0 = gpu_shfl_xor(b0, 4);
        pa1 = gpu_shfl_xor(a1, 4); pb1 = gpu_shfl_xor(b1, 4);
        pa2 = gpu_shfl_xor(a2, 4); pb2 = gpu_shfl_xor(b2, 4);
        pa3 = gpu_shfl_xor(a3, 4); pb3 = gpu_shfl_xor(b3, 4);
        if ok && is_ev_r {
            yb = (tb1 + 16) * nh;
            Y[yb + r0a_h] = gpu_u32_to_f32(gpu_pack_bf16(a0, pa0)); Y[yb + r0b_h] = gpu_u32_to_f32(gpu_pack_bf16(b0, pb0));
            Y[yb + r1a_h] = gpu_u32_to_f32(gpu_pack_bf16(a1, pa1)); Y[yb + r1b_h] = gpu_u32_to_f32(gpu_pack_bf16(b1, pb1));
            Y[yb + r2a_h] = gpu_u32_to_f32(gpu_pack_bf16(a2, pa2)); Y[yb + r2b_h] = gpu_u32_to_f32(gpu_pack_bf16(b2, pb2));
            Y[yb + r3a_h] = gpu_u32_to_f32(gpu_pack_bf16(a3, pa3)); Y[yb + r3b_h] = gpu_u32_to_f32(gpu_pack_bf16(b3, pb3));
        }
        ok = (tb0 + 24) < n_tok; xs = if ok { X_sc[tb0 + 24] } else { 0.0 };
        a0 = (c03_0 as f32)*(sw0a*xs); b0 = (c03_2 as f32)*(sw0b*xs);
        a1 = (c13_0 as f32)*(sw1a*xs); b1 = (c13_2 as f32)*(sw1b*xs);
        a2 = (c23_0 as f32)*(sw2a*xs); b2 = (c23_2 as f32)*(sw2b*xs);
        a3 = (c33_0 as f32)*(sw3a*xs); b3 = (c33_2 as f32)*(sw3b*xs);
        pa0 = gpu_shfl_xor(a0, 4); pb0 = gpu_shfl_xor(b0, 4);
        pa1 = gpu_shfl_xor(a1, 4); pb1 = gpu_shfl_xor(b1, 4);
        pa2 = gpu_shfl_xor(a2, 4); pb2 = gpu_shfl_xor(b2, 4);
        pa3 = gpu_shfl_xor(a3, 4); pb3 = gpu_shfl_xor(b3, 4);
        if ok && is_ev_r {
            yb = (tb0 + 24) * nh;
            Y[yb + r0a_h] = gpu_u32_to_f32(gpu_pack_bf16(a0, pa0)); Y[yb + r0b_h] = gpu_u32_to_f32(gpu_pack_bf16(b0, pb0));
            Y[yb + r1a_h] = gpu_u32_to_f32(gpu_pack_bf16(a1, pa1)); Y[yb + r1b_h] = gpu_u32_to_f32(gpu_pack_bf16(b1, pb1));
            Y[yb + r2a_h] = gpu_u32_to_f32(gpu_pack_bf16(a2, pa2)); Y[yb + r2b_h] = gpu_u32_to_f32(gpu_pack_bf16(b2, pb2));
            Y[yb + r3a_h] = gpu_u32_to_f32(gpu_pack_bf16(a3, pa3)); Y[yb + r3b_h] = gpu_u32_to_f32(gpu_pack_bf16(b3, pb3));
        }
        ok = (tb1 + 24) < n_tok; xs = if ok { X_sc[tb1 + 24] } else { 0.0 };
        a0 = (c03_1 as f32)*(sw0a*xs); b0 = (c03_3 as f32)*(sw0b*xs);
        a1 = (c13_1 as f32)*(sw1a*xs); b1 = (c13_3 as f32)*(sw1b*xs);
        a2 = (c23_1 as f32)*(sw2a*xs); b2 = (c23_3 as f32)*(sw2b*xs);
        a3 = (c33_1 as f32)*(sw3a*xs); b3 = (c33_3 as f32)*(sw3b*xs);
        pa0 = gpu_shfl_xor(a0, 4); pb0 = gpu_shfl_xor(b0, 4);
        pa1 = gpu_shfl_xor(a1, 4); pb1 = gpu_shfl_xor(b1, 4);
        pa2 = gpu_shfl_xor(a2, 4); pb2 = gpu_shfl_xor(b2, 4);
        pa3 = gpu_shfl_xor(a3, 4); pb3 = gpu_shfl_xor(b3, 4);
        if ok && is_ev_r {
            yb = (tb1 + 24) * nh;
            Y[yb + r0a_h] = gpu_u32_to_f32(gpu_pack_bf16(a0, pa0)); Y[yb + r0b_h] = gpu_u32_to_f32(gpu_pack_bf16(b0, pb0));
            Y[yb + r1a_h] = gpu_u32_to_f32(gpu_pack_bf16(a1, pa1)); Y[yb + r1b_h] = gpu_u32_to_f32(gpu_pack_bf16(b1, pb1));
            Y[yb + r2a_h] = gpu_u32_to_f32(gpu_pack_bf16(a2, pa2)); Y[yb + r2b_h] = gpu_u32_to_f32(gpu_pack_bf16(b2, pb2));
            Y[yb + r3a_h] = gpu_u32_to_f32(gpu_pack_bf16(a3, pa3)); Y[yb + r3b_h] = gpu_u32_to_f32(gpu_pack_bf16(b3, pb3));
        }
    } else {
        if tb0 + 0 < n_tok {
            let xs: f32 = X_sc[tb0 + 0]; let yb: u32 = (tb0 + 0) * N;
            Y[yb + r0a] = (c00_0 as f32)*(sw0a*xs); Y[yb + r0b] = (c00_2 as f32)*(sw0b*xs);
            Y[yb + r1a] = (c10_0 as f32)*(sw1a*xs); Y[yb + r1b] = (c10_2 as f32)*(sw1b*xs);
            Y[yb + r2a] = (c20_0 as f32)*(sw2a*xs); Y[yb + r2b] = (c20_2 as f32)*(sw2b*xs);
            Y[yb + r3a] = (c30_0 as f32)*(sw3a*xs); Y[yb + r3b] = (c30_2 as f32)*(sw3b*xs);
        }
        if tb1 + 0 < n_tok {
            let xs: f32 = X_sc[tb1 + 0]; let yb: u32 = (tb1 + 0) * N;
            Y[yb + r0a] = (c00_1 as f32)*(sw0a*xs); Y[yb + r0b] = (c00_3 as f32)*(sw0b*xs);
            Y[yb + r1a] = (c10_1 as f32)*(sw1a*xs); Y[yb + r1b] = (c10_3 as f32)*(sw1b*xs);
            Y[yb + r2a] = (c20_1 as f32)*(sw2a*xs); Y[yb + r2b] = (c20_3 as f32)*(sw2b*xs);
            Y[yb + r3a] = (c30_1 as f32)*(sw3a*xs); Y[yb + r3b] = (c30_3 as f32)*(sw3b*xs);
        }
        if tb0 + 8 < n_tok {
            let xs: f32 = X_sc[tb0 + 8]; let yb: u32 = (tb0 + 8) * N;
            Y[yb + r0a] = (c01_0 as f32)*(sw0a*xs); Y[yb + r0b] = (c01_2 as f32)*(sw0b*xs);
            Y[yb + r1a] = (c11_0 as f32)*(sw1a*xs); Y[yb + r1b] = (c11_2 as f32)*(sw1b*xs);
            Y[yb + r2a] = (c21_0 as f32)*(sw2a*xs); Y[yb + r2b] = (c21_2 as f32)*(sw2b*xs);
            Y[yb + r3a] = (c31_0 as f32)*(sw3a*xs); Y[yb + r3b] = (c31_2 as f32)*(sw3b*xs);
        }
        if tb1 + 8 < n_tok {
            let xs: f32 = X_sc[tb1 + 8]; let yb: u32 = (tb1 + 8) * N;
            Y[yb + r0a] = (c01_1 as f32)*(sw0a*xs); Y[yb + r0b] = (c01_3 as f32)*(sw0b*xs);
            Y[yb + r1a] = (c11_1 as f32)*(sw1a*xs); Y[yb + r1b] = (c11_3 as f32)*(sw1b*xs);
            Y[yb + r2a] = (c21_1 as f32)*(sw2a*xs); Y[yb + r2b] = (c21_3 as f32)*(sw2b*xs);
            Y[yb + r3a] = (c31_1 as f32)*(sw3a*xs); Y[yb + r3b] = (c31_3 as f32)*(sw3b*xs);
        }
        if tb0 + 16 < n_tok {
            let xs: f32 = X_sc[tb0 + 16]; let yb: u32 = (tb0 + 16) * N;
            Y[yb + r0a] = (c02_0 as f32)*(sw0a*xs); Y[yb + r0b] = (c02_2 as f32)*(sw0b*xs);
            Y[yb + r1a] = (c12_0 as f32)*(sw1a*xs); Y[yb + r1b] = (c12_2 as f32)*(sw1b*xs);
            Y[yb + r2a] = (c22_0 as f32)*(sw2a*xs); Y[yb + r2b] = (c22_2 as f32)*(sw2b*xs);
            Y[yb + r3a] = (c32_0 as f32)*(sw3a*xs); Y[yb + r3b] = (c32_2 as f32)*(sw3b*xs);
        }
        if tb1 + 16 < n_tok {
            let xs: f32 = X_sc[tb1 + 16]; let yb: u32 = (tb1 + 16) * N;
            Y[yb + r0a] = (c02_1 as f32)*(sw0a*xs); Y[yb + r0b] = (c02_3 as f32)*(sw0b*xs);
            Y[yb + r1a] = (c12_1 as f32)*(sw1a*xs); Y[yb + r1b] = (c12_3 as f32)*(sw1b*xs);
            Y[yb + r2a] = (c22_1 as f32)*(sw2a*xs); Y[yb + r2b] = (c22_3 as f32)*(sw2b*xs);
            Y[yb + r3a] = (c32_1 as f32)*(sw3a*xs); Y[yb + r3b] = (c32_3 as f32)*(sw3b*xs);
        }
        if tb0 + 24 < n_tok {
            let xs: f32 = X_sc[tb0 + 24]; let yb: u32 = (tb0 + 24) * N;
            Y[yb + r0a] = (c03_0 as f32)*(sw0a*xs); Y[yb + r0b] = (c03_2 as f32)*(sw0b*xs);
            Y[yb + r1a] = (c13_0 as f32)*(sw1a*xs); Y[yb + r1b] = (c13_2 as f32)*(sw1b*xs);
            Y[yb + r2a] = (c23_0 as f32)*(sw2a*xs); Y[yb + r2b] = (c23_2 as f32)*(sw2b*xs);
            Y[yb + r3a] = (c33_0 as f32)*(sw3a*xs); Y[yb + r3b] = (c33_2 as f32)*(sw3b*xs);
        }
        if tb1 + 24 < n_tok {
            let xs: f32 = X_sc[tb1 + 24]; let yb: u32 = (tb1 + 24) * N;
            Y[yb + r0a] = (c03_1 as f32)*(sw0a*xs); Y[yb + r0b] = (c03_3 as f32)*(sw0b*xs);
            Y[yb + r1a] = (c13_1 as f32)*(sw1a*xs); Y[yb + r1b] = (c13_3 as f32)*(sw1b*xs);
            Y[yb + r2a] = (c23_1 as f32)*(sw2a*xs); Y[yb + r2b] = (c23_3 as f32)*(sw2b*xs);
            Y[yb + r3a] = (c33_1 as f32)*(sw3a*xs); Y[yb + r3b] = (c33_3 as f32)*(sw3b*xs);
        }
    }
}

// =========================================================================
// 15. High-Occupancy Pure-i32 Small-N INT8 GEMM (BM=32, BN=32, BK=64, 4 warps)
//     Built for hc_dn (N=256, K=8192 -> 128 WGs across all 84 SMs, 4 KB SMEM!)
//     flags==1 applies SiLU(val * 0.25) for hc_dn!
//     Dispatch: (N / 32, (n_tok + 31) / 32, 1), wg=(128, 1, 1)
// =========================================================================
fn basalt_cu_pf_gemm_i8_32x32(
    X_q8: const UVec4[:],     // [n_tok * (K/16)]
    X_sc: const f32[:],       // [n_tok]
    W_i8: const UVec4[:],     // [total_rows * (K/16)]
    W_sc: const f32[:],       // [total_rows]
    cfg: const u32[:],        // [n_tok, N, K32, w_off_v4, s_off_f32, flags]
    Y: distinct f32[:]        // [n_tok * N]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;    // 0..3
    let wm: u32 = wy >> 1;    // 0..1 (16 rows/warp)
    let wn: u32 = wy & 1;     // 0..1 (16 toks/warp)
    let lane: u32 = lx & 31;
    let gid: u32 = lane >> 2;
    let tid: u32 = lane & 3;
    let gsw: u32 = (gid & 3) << 2;

    let n_tok: u32 = cfg[0];
    let N: u32 = cfg[1];
    let K32: u32 = cfg[2];
    let w_off_v4: u32 = cfg[3];
    let s_off: u32 = cfg[4];
    let flags: u32 = cfg[5];
    let kv4: u32 = K32 << 1;

    let row0: u32 = gpu_wg_x() * 32;
    let tok0: u32 = gpu_wg_y() * 32;
    if tok0 >= n_tok { return; }

    var sW: u32[512] = [0; 512]; // 32 rows x 16 u32 (2 KB)
    var sX: u32[512] = [0; 512]; // 32 toks x 16 u32 (2 KB)
    var c0_0: i32 = 0; var c0_1: i32 = 0; var c0_2: i32 = 0; var c0_3: i32 = 0;
    var c1_0: i32 = 0; var c1_1: i32 = 0; var c1_2: i32 = 0; var c1_3: i32 = 0;

    let lr: u32 = lx >> 2;  // 0..31
    let lc: u32 = lx & 3;   // 0..3
    let sw_d: u32 = lr * 16 + ((lc * 4) ^ ((lr & 3) << 2));
    let wb: u32 = w_off_v4 + (row0 + lr) * kv4 + lc;
    let xt_ok: bool = (tok0 + lr) < n_tok;
    let xb: u32 = (tok0 + lr) * kv4 + lc;

    let rma: u32 = (wm * 16 + gid) * 16; let rmb: u32 = (wm * 16 + 8 + gid) * 16;
    let xn0: u32 = (wn * 16 + gid) * 16; let xn1: u32 = (wn * 16 + 8 + gid) * 16;

    var k32: u32 = 0;
    while k32 < K32 {
        let k_v4: u32 = k32 * 2;
        let vw: UVec4 = W_i8[wb + k_v4];
        sW[sw_d] = vw.x; sW[sw_d+1] = vw.y; sW[sw_d+2] = vw.z; sW[sw_d+3] = vw.w;
        if xt_ok {
            let vx: UVec4 = X_q8[xb + k_v4];
            sX[sw_d] = vx.x; sX[sw_d+1] = vx.y; sX[sw_d+2] = vx.z; sX[sw_d+3] = vx.w;
        } else { sX[sw_d] = 0; sX[sw_d+1] = 0; sX[sw_d+2] = 0; sX[sw_d+3] = 0; }
        gpu_barrier();
        for ks in 0..2 {
            let so0: u32 = ((ks as u32) * 8) ^ gsw;
            let so1: u32 = ((ks as u32) * 8 + 4) ^ gsw;
            let a0: u32 = sW[rma + so0 + tid]; let a1: u32 = sW[rmb + so0 + tid];
            let a2: u32 = sW[rma + so1 + tid]; let a3: u32 = sW[rmb + so1 + tid];
            gpu_mma_i8_16x8x32(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, sX[xn0 + so0 + tid], sX[xn0 + so1 + tid]);
            gpu_mma_i8_16x8x32(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, sX[xn1 + so0 + tid], sX[xn1 + so1 + tid]);
        }
        gpu_barrier();
        k32 = k32 + 2;
    }

    let r0: u32 = row0 + wm * 16 + gid; let r1: u32 = r0 + 8;
    let mul: f32 = if flags == 1 { 0.25 } else { 1.0 };
    let sw0: f32 = W_sc[s_off + r0] * mul; let sw1: f32 = W_sc[s_off + r1] * mul;
    let tb0: u32 = tok0 + wn * 16 + tid * 2; let tb1: u32 = tb0 + 1;
    if flags == 1 {
        if tb0 < n_tok { let xs: f32 = X_sc[tb0]; let v0: f32 = (c0_0 as f32) * (sw0 * xs); let v1: f32 = (c0_2 as f32) * (sw1 * xs); Y[tb0*N+r0] = v0/(1.0+exp(0.0-v0)); Y[tb0*N+r1] = v1/(1.0+exp(0.0-v1)); }
        if tb1 < n_tok { let xs: f32 = X_sc[tb1]; let v0: f32 = (c0_1 as f32) * (sw0 * xs); let v1: f32 = (c0_3 as f32) * (sw1 * xs); Y[tb1*N+r0] = v0/(1.0+exp(0.0-v0)); Y[tb1*N+r1] = v1/(1.0+exp(0.0-v1)); }
        if tb0 + 8 < n_tok { let xs: f32 = X_sc[tb0+8]; let v0: f32 = (c1_0 as f32) * (sw0 * xs); let v1: f32 = (c1_2 as f32) * (sw1 * xs); Y[(tb0+8)*N+r0] = v0/(1.0+exp(0.0-v0)); Y[(tb0+8)*N+r1] = v1/(1.0+exp(0.0-v1)); }
        if tb1 + 8 < n_tok { let xs: f32 = X_sc[tb1+8]; let v0: f32 = (c1_1 as f32) * (sw0 * xs); let v1: f32 = (c1_3 as f32) * (sw1 * xs); Y[(tb1+8)*N+r0] = v0/(1.0+exp(0.0-v0)); Y[(tb1+8)*N+r1] = v1/(1.0+exp(0.0-v1)); }
    } else {
        if tb0 < n_tok { let xs: f32 = X_sc[tb0]; Y[tb0*N+r0] = (c0_0 as f32)*(sw0*xs); Y[tb0*N+r1] = (c0_2 as f32)*(sw1*xs); }
        if tb1 < n_tok { let xs: f32 = X_sc[tb1]; Y[tb1*N+r0] = (c0_1 as f32)*(sw0*xs); Y[tb1*N+r1] = (c0_3 as f32)*(sw1*xs); }
        if tb0 + 8 < n_tok { let xs: f32 = X_sc[tb0+8]; Y[(tb0+8)*N+r0] = (c1_0 as f32)*(sw0*xs); Y[(tb0+8)*N+r1] = (c1_2 as f32)*(sw1*xs); }
        if tb1 + 8 < n_tok { let xs: f32 = X_sc[tb1+8]; Y[(tb1+8)*N+r0] = (c1_1 as f32)*(sw0*xs); Y[(tb1+8)*N+r1] = (c1_3 as f32)*(sw1*xs); }
    }
}

// =========================================================================
// 16. Fused 4-Stream HC Combine/Init + RMSNorm + Hc_inj (N=4) + FP16 Xn + Per-Token INT8!
//     Eliminates p_hc_inj completely (0 re-read of 16 MB Out_xn!), halves Xn to 8 MB FP16,
//     and cuts Blk_out DRAM reads 4x! 1 WG (256 threads) = 1 token across all 4 streams!
//     mode==0: Emb broadcast; mode==1: post-PLE norm; mode==2: Combine+Norm+Inj; mode==3: Combine ONLY
//     cfg: [n_tok, res_off, blk_off, inj_in_off, norm_off_f32, inj_w_off_v4, mode, inj_out_off]
//     Dispatch: (1, n_tok, 1), wg=(256, 1, 1)
// =========================================================================
fn basalt_cu_pf_hc_cn_inj(
    Blk_or_Emb: const Vec4[:], // Blk_out [B*512] (mode 2/3) or Emb [n_tok*512] (mode 0)
    Inj_in: const f32[:],      // [B_inj * 4] (mode 2/3)
    Norm_w: const Vec4[:],     // [81 * 2048]
    Inj_w: const UVec4[:],     // [80 * 4 * 1024] (FP16 UVec4)
    cfg: const u32[:],         // [n_tok, res_off, blk_off, inj_in_off, norm_off_f32, inj_w_off_v4, mode, inj_out_off]
    Res_hc: distinct UVec4[:], // [B_big * 1024] (BF16x2 packed -> 2x LESS DRAM & 2x LESS VRAM!)
    Out_q8: distinct u32[:],   // [n_tok * 2048] (per-token INT8, 4x i8/u32)
    Out_sc: distinct f32[:],   // [n_tok]
    Inj_out: distinct f32[:]   // [B_out * 4]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let b: u32 = gpu_wg_y();
    if b >= cfg[0] { return; }
    let res_tok: u32 = cfg[1] + b;
    let blk_tok: u32 = cfg[2] + b;
    let iin_tok: u32 = cfg[3] + b;
    let n_off4: u32 = cfg[4] >> 2;
    let iw_off: u32 = cfg[5];
    let mode: u32 = cfg[6];
    let iout_tok: u32 = cfg[7] + b;
    let lane: u32 = lx & 31;
    let wy: u32 = lx >> 5;

    var sW0: f32[8] = [0.0; 8]; var sW1: f32[8] = [0.0; 8];
    var sW2: f32[8] = [0.0; 8]; var sW3: f32[8] = [0.0; 8];
    var sTmp: f32[32] = [0.0; 32];  // 4 inj rows x 8 warps
    var sMax: f32[8] = [0.0; 8];

    var blk0: Vec4 = vec4_splat(0.0); var blk1: Vec4 = vec4_splat(0.0);
    if mode == 0 || mode == 2 || mode == 3 {
        let bb: u32 = (if mode == 0 { b } else { blk_tok }) * 512;
        blk0 = Blk_or_Emb[bb + lx * 2];
        blk1 = Blk_or_Emb[bb + lx * 2 + 1];
    }

    var h00: u32 = 0; var h01: u32 = 0; var h02: u32 = 0; var h03: u32 = 0;
    var h10: u32 = 0; var h11: u32 = 0; var h12: u32 = 0; var h13: u32 = 0;
    var h20: u32 = 0; var h21: u32 = 0; var h22: u32 = 0; var h23: u32 = 0;
    var h30: u32 = 0; var h31: u32 = 0; var h32: u32 = 0; var h33: u32 = 0;
    var ij0: f32 = 0.0; var ij1: f32 = 0.0; var ij2: f32 = 0.0; var ij3: f32 = 0.0;
    var gmax: f32 = 0.0;
    let rtok_b: u32 = res_tok * 1024;

    for s in 0..4 {
        let su: u32 = s as u32;
        let rb: u32 = rtok_b + su * 256 + lx;
        var x0x: f32 = 0.0; var x0y: f32 = 0.0; var x0z: f32 = 0.0; var x0w: f32 = 0.0;
        var x1x: f32 = 0.0; var x1y: f32 = 0.0; var x1z: f32 = 0.0; var x1w: f32 = 0.0;
        if mode == 0 {
            x0x = blk0.x; x0y = blk0.y; x0z = blk0.z; x0w = blk0.w;
            x1x = blk1.x; x1y = blk1.y; x1z = blk1.z; x1w = blk1.w;
            Res_hc[rb] = UVec4(gpu_pack_bf16(x0x, x0y), gpu_pack_bf16(x0z, x0w), gpu_pack_bf16(x1x, x1y), gpu_pack_bf16(x1z, x1w));
        } else if mode == 1 {
            let rv: UVec4 = Res_hc[rb];
            x0x = gpu_unpack_bf16_lo(rv.x); x0y = gpu_unpack_bf16_hi(rv.x);
            x0z = gpu_unpack_bf16_lo(rv.y); x0w = gpu_unpack_bf16_hi(rv.y);
            x1x = gpu_unpack_bf16_lo(rv.z); x1y = gpu_unpack_bf16_hi(rv.z);
            x1z = gpu_unpack_bf16_lo(rv.w); x1w = gpu_unpack_bf16_hi(rv.w);
        } else {
            let inj: f32 = 2.0 / (1.0 + exp(0.0 - Inj_in[iin_tok * 4 + su]));
            let rv: UVec4 = Res_hc[rb];
            x0x = gpu_unpack_bf16_lo(rv.x) + blk0.x * inj; x0y = gpu_unpack_bf16_hi(rv.x) + blk0.y * inj;
            x0z = gpu_unpack_bf16_lo(rv.y) + blk0.z * inj; x0w = gpu_unpack_bf16_hi(rv.y) + blk0.w * inj;
            x1x = gpu_unpack_bf16_lo(rv.z) + blk1.x * inj; x1y = gpu_unpack_bf16_hi(rv.z) + blk1.y * inj;
            x1z = gpu_unpack_bf16_lo(rv.w) + blk1.z * inj; x1w = gpu_unpack_bf16_hi(rv.w) + blk1.w * inj;
            Res_hc[rb] = UVec4(gpu_pack_bf16(x0x, x0y), gpu_pack_bf16(x0z, x0w), gpu_pack_bf16(x1x, x1y), gpu_pack_bf16(x1z, x1w));
        }
        if mode != 3 {
            let sq: f32 = x0x*x0x + x0y*x0y + x0z*x0z + x0w*x0w + x1x*x1x + x1y*x1y + x1z*x1z + x1w*x1w;
            let ws: f32 = gpu_subgroup_add(sq);
            if lane == 0 {
                if s == 0 { sW0[wy] = ws; } else if s == 1 { sW1[wy] = ws; }
                else if s == 2 { sW2[wy] = ws; } else { sW3[wy] = ws; }
            }
            gpu_barrier();
            let tot: f32 = if s == 0 { sW0[0]+sW0[1]+sW0[2]+sW0[3]+sW0[4]+sW0[5]+sW0[6]+sW0[7] }
                else if s == 1 { sW1[0]+sW1[1]+sW1[2]+sW1[3]+sW1[4]+sW1[5]+sW1[6]+sW1[7] }
                else if s == 2 { sW2[0]+sW2[1]+sW2[2]+sW2[3]+sW2[4]+sW2[5]+sW2[6]+sW2[7] }
                else { sW3[0]+sW3[1]+sW3[2]+sW3[3]+sW3[4]+sW3[5]+sW3[6]+sW3[7] };
            let inv: f32 = 1.0 / sqrt(llama_rmsnorm_denom(tot * 0.00048828125, 0.000001));
            let nw0: Vec4 = Norm_w[n_off4 + su * 512 + lx * 2];
            let nw1: Vec4 = Norm_w[n_off4 + su * 512 + lx * 2 + 1];
            let v0x: f32 = x0x * inv * nw0.x; let v0y: f32 = x0y * inv * nw0.y;
            let v0z: f32 = x0z * inv * nw0.z; let v0w: f32 = x0w * inv * nw0.w;
            let v1x: f32 = x1x * inv * nw1.x; let v1y: f32 = x1y * inv * nw1.y;
            let v1z: f32 = x1z * inv * nw1.z; let v1w: f32 = x1w * inv * nw1.w;
            let p0: u32 = gpu_pack_f16(v0x, v0y); let p1: u32 = gpu_pack_f16(v0z, v0w);
            let p2: u32 = gpu_pack_f16(v1x, v1y); let p3: u32 = gpu_pack_f16(v1z, v1w);
            if s == 0 { h00 = p0; h01 = p1; h02 = p2; h03 = p3; }
            else if s == 1 { h10 = p0; h11 = p1; h12 = p2; h13 = p3; }
            else if s == 2 { h20 = p0; h21 = p1; h22 = p2; h23 = p3; }
            else { h30 = p0; h31 = p1; h32 = p2; h33 = p3; }

            var am: f32 = abs(v0x);
            let a0: f32 = abs(v0y); if a0 > am { am = a0; }
            let a1: f32 = abs(v0z); if a1 > am { am = a1; }
            let a2: f32 = abs(v0w); if a2 > am { am = a2; }
            let a3: f32 = abs(v1x); if a3 > am { am = a3; }
            let a4: f32 = abs(v1y); if a4 > am { am = a4; }
            let a5: f32 = abs(v1z); if a5 > am { am = a5; }
            let a6: f32 = abs(v1w); if a6 > am { am = a6; }
            if am > gmax { gmax = am; }

            let iw_c: u32 = su * 256 + lx;
            let w0: UVec4 = Inj_w[iw_off + 0 + iw_c];
            ij0 = ij0 + gpu_unpack_f16_lo(w0.x)*v0x + gpu_unpack_f16_hi(w0.x)*v0y + gpu_unpack_f16_lo(w0.y)*v0z + gpu_unpack_f16_hi(w0.y)*v0w + gpu_unpack_f16_lo(w0.z)*v1x + gpu_unpack_f16_hi(w0.z)*v1y + gpu_unpack_f16_lo(w0.w)*v1z + gpu_unpack_f16_hi(w0.w)*v1w;
            let w1: UVec4 = Inj_w[iw_off + 1024 + iw_c];
            ij1 = ij1 + gpu_unpack_f16_lo(w1.x)*v0x + gpu_unpack_f16_hi(w1.x)*v0y + gpu_unpack_f16_lo(w1.y)*v0z + gpu_unpack_f16_hi(w1.y)*v0w + gpu_unpack_f16_lo(w1.z)*v1x + gpu_unpack_f16_hi(w1.z)*v1y + gpu_unpack_f16_lo(w1.w)*v1z + gpu_unpack_f16_hi(w1.w)*v1w;
            let w2: UVec4 = Inj_w[iw_off + 2048 + iw_c];
            ij2 = ij2 + gpu_unpack_f16_lo(w2.x)*v0x + gpu_unpack_f16_hi(w2.x)*v0y + gpu_unpack_f16_lo(w2.y)*v0z + gpu_unpack_f16_hi(w2.y)*v0w + gpu_unpack_f16_lo(w2.z)*v1x + gpu_unpack_f16_hi(w2.z)*v1y + gpu_unpack_f16_lo(w2.w)*v1z + gpu_unpack_f16_hi(w2.w)*v1w;
            let w3: UVec4 = Inj_w[iw_off + 3072 + iw_c];
            ij3 = ij3 + gpu_unpack_f16_lo(w3.x)*v0x + gpu_unpack_f16_hi(w3.x)*v0y + gpu_unpack_f16_lo(w3.y)*v0z + gpu_unpack_f16_hi(w3.y)*v0w + gpu_unpack_f16_lo(w3.z)*v1x + gpu_unpack_f16_hi(w3.z)*v1y + gpu_unpack_f16_lo(w3.w)*v1z + gpu_unpack_f16_hi(w3.w)*v1w;
        }
    }
    if mode == 3 { return; }

    ij0 = gpu_subgroup_add(ij0); ij1 = gpu_subgroup_add(ij1);
    ij2 = gpu_subgroup_add(ij2); ij3 = gpu_subgroup_add(ij3);
    gmax = gpu_subgroup_max(gmax);
    if lane == 0 {
        sTmp[wy] = ij0; sTmp[8 + wy] = ij1; sTmp[16 + wy] = ij2; sTmp[24 + wy] = ij3;
        sMax[wy] = gmax;
    }
    gpu_barrier();
    if lx < 4 {
        let rb: u32 = lx * 8;
        Inj_out[iout_tok * 4 + lx] = (sTmp[rb]+sTmp[rb+1]+sTmp[rb+2]+sTmp[rb+3]+sTmp[rb+4]+sTmp[rb+5]+sTmp[rb+6]+sTmp[rb+7]) * 0.25;
    }
    var tmax: f32 = sMax[0];
    if sMax[1] > tmax { tmax = sMax[1]; } if sMax[2] > tmax { tmax = sMax[2]; }
    if sMax[3] > tmax { tmax = sMax[3]; } if sMax[4] > tmax { tmax = sMax[4]; }
    if sMax[5] > tmax { tmax = sMax[5]; } if sMax[6] > tmax { tmax = sMax[6]; }
    if sMax[7] > tmax { tmax = sMax[7]; }
    if lx == 0 { Out_sc[b] = tmax * 0.00787401575; }
    let inv_d: f32 = if tmax > 1.0e-12 { 127.0 / tmax } else { 0.0 };

    let qbase: u32 = b * 2048;
    for s in 0..4 {
        let su: u32 = s as u32;
        let pa: u32 = if s == 0 { h00 } else if s == 1 { h10 } else if s == 2 { h20 } else { h30 };
        let pb: u32 = if s == 0 { h01 } else if s == 1 { h11 } else if s == 2 { h21 } else { h31 };
        let pc: u32 = if s == 0 { h02 } else if s == 1 { h12 } else if s == 2 { h22 } else { h32 };
        let pd: u32 = if s == 0 { h03 } else if s == 1 { h13 } else if s == 2 { h23 } else { h33 };
        var q0: i32 = floor(gpu_unpack_f16_lo(pa) * inv_d + 0.5) as i32; if q0 > 127 { q0 = 127; } if q0 < -127 { q0 = -127; }
        var q1: i32 = floor(gpu_unpack_f16_hi(pa) * inv_d + 0.5) as i32; if q1 > 127 { q1 = 127; } if q1 < -127 { q1 = -127; }
        var q2: i32 = floor(gpu_unpack_f16_lo(pb) * inv_d + 0.5) as i32; if q2 > 127 { q2 = 127; } if q2 < -127 { q2 = -127; }
        var q3: i32 = floor(gpu_unpack_f16_hi(pb) * inv_d + 0.5) as i32; if q3 > 127 { q3 = 127; } if q3 < -127 { q3 = -127; }
        Out_q8[qbase + su * 512 + lx * 2] = ((q0 & 255) as u32) | (((q1 & 255) as u32) << 8) | (((q2 & 255) as u32) << 16) | (((q3 & 255) as u32) << 24);
        var r0: i32 = floor(gpu_unpack_f16_lo(pc) * inv_d + 0.5) as i32; if r0 > 127 { r0 = 127; } if r0 < -127 { r0 = -127; }
        var r1: i32 = floor(gpu_unpack_f16_hi(pc) * inv_d + 0.5) as i32; if r1 > 127 { r1 = 127; } if r1 < -127 { r1 = -127; }
        var r2: i32 = floor(gpu_unpack_f16_lo(pd) * inv_d + 0.5) as i32; if r2 > 127 { r2 = 127; } if r2 < -127 { r2 = -127; }
        var r3: i32 = floor(gpu_unpack_f16_hi(pd) * inv_d + 0.5) as i32; if r3 > 127 { r3 = 127; } if r3 < -127 { r3 = -127; }
        Out_q8[qbase + su * 512 + lx * 2 + 1] = ((r0 & 255) as u32) | (((r1 & 255) as u32) << 8) | (((r2 & 255) as u32) << 16) | (((r3 & 255) as u32) << 24);
    }
}

// 16b. Fast BF16 <-> FP32 converter for Layer-1 PLE slice & final token (nv-1) LM head!
//      cfg: [n_tok, bf16_tok_off, dir (0: BF16->FP32, 1: FP32->BF16)]
//      Dispatch: (4, n_tok, 1), wg=(256, 1, 1)
fn basalt_cu_pf_res_bf16_f32(
    cfg: const u32[:],
    Res_bf16: UVec4[:], // [B_big * 1024]
    Res_f32: Vec4[:]    // [B_sub * 2048]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let su: u32 = gpu_wg_x();
    let b: u32 = gpu_wg_y();
    if b >= cfg[0] { return; }
    let bi: u32 = (cfg[1] + b) * 1024 + su * 256 + lx;
    let fi: u32 = b * 2048 + su * 512 + lx * 2;
    if cfg[2] == 0 {
        let rv: UVec4 = Res_bf16[bi];
        Res_f32[fi]     = vec4(gpu_unpack_bf16_lo(rv.x), gpu_unpack_bf16_hi(rv.x), gpu_unpack_bf16_lo(rv.y), gpu_unpack_bf16_hi(rv.y));
        Res_f32[fi + 1] = vec4(gpu_unpack_bf16_lo(rv.z), gpu_unpack_bf16_hi(rv.z), gpu_unpack_bf16_lo(rv.w), gpu_unpack_bf16_hi(rv.w));
    } else {
        let a: Vec4 = Res_f32[fi];
        let c: Vec4 = Res_f32[fi + 1];
        Res_bf16[bi] = UVec4(gpu_pack_bf16(a.x, a.y), gpu_pack_bf16(a.z, a.w), gpu_pack_bf16(c.x, c.y), gpu_pack_bf16(c.z, c.w));
    }
}

// =========================================================================
// 17. Fused 4-Stream HC Up (Pure-i32 MMA + cp.async16 + ldmatrix.x4, K=256) + Sigmoid-Mix -> Packed F16x2 Cur!
//     24 KB SMEM (16 KB sX + 2x4 KB double-buffered sW0/sW1), <=128 regs -> 4 blocks/SM (16 warps/SM)!
//     0x4B400000 + 0x80808080/0x4B000000 bias tricks (ZERO I2F/I2FP!), packed F16x2 Cur output (half BW!)
//     Dispatch: (32, (n_tok + 63) / 64, 1), wg=(128, 1, 1)
// =========================================================================
fn basalt_cu_pf_hc_up_mix(
    X_q8: const UVec4[:],     // [n_tok * 16] (K=256)
    X_sc: const f32[:],       // [n_tok]
    W_i8: const UVec4[:],     // [81 * 8192 * 16]
    W_sc: const f32[:],       // [81 * 8192]
    Xn_q8: const u32[:],      // [n_tok * 2048] (packed 4x i8)
    Xn_sc: const f32[:],      // [n_tok]
    cfg: const u32[:],        // [n_tok, w_off_v4, s_off_f32]
    Cur: distinct u32[:]      // [n_tok * 1024] packed F16x2 (half BW for Cur + quant_tok + router + ba!)
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let wm: u32 = wy >> 1; // 0..1 (32 tokens/warp -> 64 tokens/WG!)
    let wn: u32 = wy & 1;  // 0..1 (32 channels/warp -> 64 channels/WG!)
    let lane: u32 = lx & 31;
    let gid: u32 = lane >> 2;
    let tid: u32 = lane & 3;

    let n_tok: u32 = cfg[0];
    let w_off_v4: u32 = cfg[1];
    let s_off: u32 = cfg[2];
    let ch0: u32 = gpu_wg_x() * 64;
    let tok0: u32 = gpu_wg_y() * 64;
    if tok0 >= n_tok { return; }

    var sX: u32[4096] = [0; 4096];  // [4 bk x 64 toks x 16 u32] = 16 KB (loaded ONCE via cp.async16_z!)
    var sW0: u32[1024] = [0; 1024]; // [64 ch x 16 u32] = 4 KB (double-buffer stage 0)
    var sW1: u32[1024] = [0; 1024]; // [64 ch x 16 u32] = 4 KB (double-buffer stage 1) -> 24 KB total!

    let lr: u32 = lx >> 2; // 0..31
    let lc: u32 = lx & 3;  // 0..3
    let lc_sw: u32 = (lc * 4) ^ (((lr >> 1) & 3) << 2);
    let sw_d0: u32 = lr * 16 + lc_sw;
    let sw_d1: u32 = (lr + 32) * 16 + lc_sw;
    let xb_by0: u32 = if (tok0 + lr) < n_tok { 16 } else { 0 };
    let xb_by1: u32 = if (tok0 + lr + 32) < n_tok { 16 } else { 0 };
    let xb_s0: u32 = (tok0 + lr) * 16 + lc;
    let xb_s1: u32 = (tok0 + lr + 32) * 16 + lc;
    for bk in 0..4 {
        let bku: u32 = bk as u32;
        gpu_cp_async16_z(sX, bku * 1024 + sw_d0, X_q8, xb_s0 + bku * 4, xb_by0);
        gpu_cp_async16_z(sX, bku * 1024 + sw_d1, X_q8, xb_s1 + bku * 4, xb_by1);
    }
    gpu_cp_async_commit();

    var a00_0: f32 = 0.0; var a00_1: f32 = 0.0; var a00_2: f32 = 0.0; var a00_3: f32 = 0.0;
    var a01_0: f32 = 0.0; var a01_1: f32 = 0.0; var a01_2: f32 = 0.0; var a01_3: f32 = 0.0;
    var a02_0: f32 = 0.0; var a02_1: f32 = 0.0; var a02_2: f32 = 0.0; var a02_3: f32 = 0.0;
    var a03_0: f32 = 0.0; var a03_1: f32 = 0.0; var a03_2: f32 = 0.0; var a03_3: f32 = 0.0;
    var a10_0: f32 = 0.0; var a10_1: f32 = 0.0; var a10_2: f32 = 0.0; var a10_3: f32 = 0.0;
    var a11_0: f32 = 0.0; var a11_1: f32 = 0.0; var a11_2: f32 = 0.0; var a11_3: f32 = 0.0;
    var a12_0: f32 = 0.0; var a12_1: f32 = 0.0; var a12_2: f32 = 0.0; var a12_3: f32 = 0.0;
    var a13_0: f32 = 0.0; var a13_1: f32 = 0.0; var a13_2: f32 = 0.0; var a13_3: f32 = 0.0;

    let la_r: u32 = lane & 15;
    let la_c: u32 = (lane >> 4) * 4;
    let la_sw: u32 = ((la_r >> 1) & 3) << 2;
    let xa0: u32 = (wm * 32 + 0  + la_r) * 16;
    let xa1: u32 = (wm * 32 + 16 + la_r) * 16;

    let bm: u32 = lane >> 3;
    let lb_r: u32 = (bm >> 1) * 8 + (lane & 7);
    let lb_c: u32 = (bm & 1) * 4;
    let lb_sw: u32 = ((lb_r >> 1) & 3) << 2;
    let wb_s0: u32 = (wn * 32 + 0  + lb_r) * 16;
    let wb_s1: u32 = (wn * 32 + 16 + lb_r) * 16;

    let m0a: u32 = tok0 + wm * 32 + gid;
    let m0b: u32 = m0a + 8;
    let m1a: u32 = m0a + 16;
    let m1b: u32 = m0a + 24;
    let xs0a: f32 = if m0a < n_tok { X_sc[m0a] * -1.44269504 } else { 0.0 };
    let xs0b: f32 = if m0b < n_tok { X_sc[m0b] * -1.44269504 } else { 0.0 };
    let xs1a: f32 = if m1a < n_tok { X_sc[m1a] * -1.44269504 } else { 0.0 };
    let xs1b: f32 = if m1b < n_tok { X_sc[m1b] * -1.44269504 } else { 0.0 };
    let c0: u32 = ch0 + wn * 32 + tid * 2;
    let sh0: u32 = (c0 & 2) * 8;
    let sh1: u32 = sh0 + 8;
    let q0_off: u32 = c0 >> 2;

    // Wait for sX once before streaming s=0..3
    gpu_cp_async_wait0();
    gpu_barrier();

    for s in 0..4 {
        let su: u32 = s as u32;
        let sr0: u32 = su * 2048 + ch0;
        let wbase0: u32 = w_off_v4 + (sr0 + lr) * 16 + lc;
        let wbase1: u32 = w_off_v4 + (sr0 + lr + 32) * 16 + lc;

        // 0x4B400000 = 1262485504 bias -> exact FP32 conversion via FADD (0 I2F!), max |g| = 256*127^2 < 2^22!
        var g00_0: i32 = 1262485504; var g00_1: i32 = 1262485504; var g00_2: i32 = 1262485504; var g00_3: i32 = 1262485504;
        var g01_0: i32 = 1262485504; var g01_1: i32 = 1262485504; var g01_2: i32 = 1262485504; var g01_3: i32 = 1262485504;
        var g02_0: i32 = 1262485504; var g02_1: i32 = 1262485504; var g02_2: i32 = 1262485504; var g02_3: i32 = 1262485504;
        var g03_0: i32 = 1262485504; var g03_1: i32 = 1262485504; var g03_2: i32 = 1262485504; var g03_3: i32 = 1262485504;
        var g10_0: i32 = 1262485504; var g10_1: i32 = 1262485504; var g10_2: i32 = 1262485504; var g10_3: i32 = 1262485504;
        var g11_0: i32 = 1262485504; var g11_1: i32 = 1262485504; var g11_2: i32 = 1262485504; var g11_3: i32 = 1262485504;
        var g12_0: i32 = 1262485504; var g12_1: i32 = 1262485504; var g12_2: i32 = 1262485504; var g12_3: i32 = 1262485504;
        var g13_0: i32 = 1262485504; var g13_1: i32 = 1262485504; var g13_2: i32 = 1262485504; var g13_3: i32 = 1262485504;

        // bk = 0 load into sW0
        gpu_cp_async16(sW0, sw_d0, W_i8, wbase0 + 0);
        gpu_cp_async16(sW0, sw_d1, W_i8, wbase1 + 0);
        gpu_cp_async_commit();
        gpu_cp_async_wait0();
        gpu_barrier();

        // Ping-pong bk = 0,1,2,3 (2x4 KB sW0/sW1 -> 100% overlapped cp.async16!)
        for bi in 0..2 {
            let b0u: u32 = (bi as u32) * 2;
            let b1u: u32 = b0u + 1;
            // Prefetch b1 into sW1 while computing b0 from sW0
            gpu_cp_async16(sW1, sw_d0, W_i8, wbase0 + b1u * 4);
            gpu_cp_async16(sW1, sw_d1, W_i8, wbase1 + b1u * 4);
            gpu_cp_async_commit();
            let xb0_o: u32 = b0u * 1024;
            for ks in 0..2 {
                let ac: u32 = ((ks as u32) * 8 + la_c) ^ la_sw;
                let bc: u32 = ((ks as u32) * 8 + lb_c) ^ lb_sw;
                var b00: u32 = 0; var b01: u32 = 0; var b10: u32 = 0; var b11: u32 = 0;
                var b20: u32 = 0; var b21: u32 = 0; var b30: u32 = 0; var b31: u32 = 0;
                gpu_ldmatrix_x4(b00, b01, b10, b11, sW0, wb_s0 + bc);
                gpu_ldmatrix_x4(b20, b21, b30, b31, sW0, wb_s1 + bc);
                var ma0: u32 = 0; var ma1: u32 = 0; var ma2: u32 = 0; var ma3: u32 = 0;
                gpu_ldmatrix_x4(ma0, ma1, ma2, ma3, sX, xb0_o + xa0 + ac);
                gpu_mma_i8_16x8x32(g00_0, g00_1, g00_2, g00_3, ma0, ma1, ma2, ma3, b00, b01);
                gpu_mma_i8_16x8x32(g01_0, g01_1, g01_2, g01_3, ma0, ma1, ma2, ma3, b10, b11);
                gpu_mma_i8_16x8x32(g02_0, g02_1, g02_2, g02_3, ma0, ma1, ma2, ma3, b20, b21);
                gpu_mma_i8_16x8x32(g03_0, g03_1, g03_2, g03_3, ma0, ma1, ma2, ma3, b30, b31);
                gpu_ldmatrix_x4(ma0, ma1, ma2, ma3, sX, xb0_o + xa1 + ac);
                gpu_mma_i8_16x8x32(g10_0, g10_1, g10_2, g10_3, ma0, ma1, ma2, ma3, b00, b01);
                gpu_mma_i8_16x8x32(g11_0, g11_1, g11_2, g11_3, ma0, ma1, ma2, ma3, b10, b11);
                gpu_mma_i8_16x8x32(g12_0, g12_1, g12_2, g12_3, ma0, ma1, ma2, ma3, b20, b21);
                gpu_mma_i8_16x8x32(g13_0, g13_1, g13_2, g13_3, ma0, ma1, ma2, ma3, b30, b31);
            }
            gpu_cp_async_wait0();
            gpu_barrier();
            if bi == 0 {
                // Prefetch bk=2 into sW0 while computing bk=1 from sW1
                gpu_cp_async16(sW0, sw_d0, W_i8, wbase0 + 8);
                gpu_cp_async16(sW0, sw_d1, W_i8, wbase1 + 8);
                gpu_cp_async_commit();
            }
            let xb1_o: u32 = b1u * 1024;
            for ks in 0..2 {
                let ac: u32 = ((ks as u32) * 8 + la_c) ^ la_sw;
                let bc: u32 = ((ks as u32) * 8 + lb_c) ^ lb_sw;
                var b00: u32 = 0; var b01: u32 = 0; var b10: u32 = 0; var b11: u32 = 0;
                var b20: u32 = 0; var b21: u32 = 0; var b30: u32 = 0; var b31: u32 = 0;
                gpu_ldmatrix_x4(b00, b01, b10, b11, sW1, wb_s0 + bc);
                gpu_ldmatrix_x4(b20, b21, b30, b31, sW1, wb_s1 + bc);
                var ma0: u32 = 0; var ma1: u32 = 0; var ma2: u32 = 0; var ma3: u32 = 0;
                gpu_ldmatrix_x4(ma0, ma1, ma2, ma3, sX, xb1_o + xa0 + ac);
                gpu_mma_i8_16x8x32(g00_0, g00_1, g00_2, g00_3, ma0, ma1, ma2, ma3, b00, b01);
                gpu_mma_i8_16x8x32(g01_0, g01_1, g01_2, g01_3, ma0, ma1, ma2, ma3, b10, b11);
                gpu_mma_i8_16x8x32(g02_0, g02_1, g02_2, g02_3, ma0, ma1, ma2, ma3, b20, b21);
                gpu_mma_i8_16x8x32(g03_0, g03_1, g03_2, g03_3, ma0, ma1, ma2, ma3, b30, b31);
                gpu_ldmatrix_x4(ma0, ma1, ma2, ma3, sX, xb1_o + xa1 + ac);
                gpu_mma_i8_16x8x32(g10_0, g10_1, g10_2, g10_3, ma0, ma1, ma2, ma3, b00, b01);
                gpu_mma_i8_16x8x32(g11_0, g11_1, g11_2, g11_3, ma0, ma1, ma2, ma3, b10, b11);
                gpu_mma_i8_16x8x32(g12_0, g12_1, g12_2, g12_3, ma0, ma1, ma2, ma3, b20, b21);
                gpu_mma_i8_16x8x32(g13_0, g13_1, g13_2, g13_3, ma0, ma1, ma2, ma3, b30, b31);
            }
            if bi == 0 {
                gpu_cp_async_wait0();
                gpu_barrier();
            }
        }
        let wb_sc: u32 = s_off + su * 2048 + c0;
        let ws0a: f32 = W_sc[wb_sc + 0];  let ws0b: f32 = W_sc[wb_sc + 1];
        let ws1a: f32 = W_sc[wb_sc + 8];  let ws1b: f32 = W_sc[wb_sc + 9];
        let ws2a: f32 = W_sc[wb_sc + 16]; let ws2b: f32 = W_sc[wb_sc + 17];
        let ws3a: f32 = W_sc[wb_sc + 24]; let ws3b: f32 = W_sc[wb_sc + 25];
        let sq_off: u32 = su * 512 + q0_off;
        if m0a < n_tok {
            let xb: u32 = m0a * 2048 + sq_off;
            let u0: u32 = Xn_q8[xb + 0] ^ 2155905152; let u1: u32 = Xn_q8[xb + 2] ^ 2155905152;
            let u2: u32 = Xn_q8[xb + 4] ^ 2155905152; let u3: u32 = Xn_q8[xb + 6] ^ 2155905152;
            a00_0 = a00_0 + (gpu_u32_to_f32(1258291200 | ((u0 >> sh0) & 255)) - 8388736.0) / (1.0 + gpu_exp2((gpu_u32_to_f32(g00_0 as u32) - 12582912.0) * (ws0a * xs0a)));
            a00_1 = a00_1 + (gpu_u32_to_f32(1258291200 | ((u0 >> sh1) & 255)) - 8388736.0) / (1.0 + gpu_exp2((gpu_u32_to_f32(g00_1 as u32) - 12582912.0) * (ws0b * xs0a)));
            a01_0 = a01_0 + (gpu_u32_to_f32(1258291200 | ((u1 >> sh0) & 255)) - 8388736.0) / (1.0 + gpu_exp2((gpu_u32_to_f32(g01_0 as u32) - 12582912.0) * (ws1a * xs0a)));
            a01_1 = a01_1 + (gpu_u32_to_f32(1258291200 | ((u1 >> sh1) & 255)) - 8388736.0) / (1.0 + gpu_exp2((gpu_u32_to_f32(g01_1 as u32) - 12582912.0) * (ws1b * xs0a)));
            a02_0 = a02_0 + (gpu_u32_to_f32(1258291200 | ((u2 >> sh0) & 255)) - 8388736.0) / (1.0 + gpu_exp2((gpu_u32_to_f32(g02_0 as u32) - 12582912.0) * (ws2a * xs0a)));
            a02_1 = a02_1 + (gpu_u32_to_f32(1258291200 | ((u2 >> sh1) & 255)) - 8388736.0) / (1.0 + gpu_exp2((gpu_u32_to_f32(g02_1 as u32) - 12582912.0) * (ws2b * xs0a)));
            a03_0 = a03_0 + (gpu_u32_to_f32(1258291200 | ((u3 >> sh0) & 255)) - 8388736.0) / (1.0 + gpu_exp2((gpu_u32_to_f32(g03_0 as u32) - 12582912.0) * (ws3a * xs0a)));
            a03_1 = a03_1 + (gpu_u32_to_f32(1258291200 | ((u3 >> sh1) & 255)) - 8388736.0) / (1.0 + gpu_exp2((gpu_u32_to_f32(g03_1 as u32) - 12582912.0) * (ws3b * xs0a)));
        }
        if m0b < n_tok {
            let xb: u32 = m0b * 2048 + sq_off;
            let u0: u32 = Xn_q8[xb + 0] ^ 2155905152; let u1: u32 = Xn_q8[xb + 2] ^ 2155905152;
            let u2: u32 = Xn_q8[xb + 4] ^ 2155905152; let u3: u32 = Xn_q8[xb + 6] ^ 2155905152;
            a00_2 = a00_2 + (gpu_u32_to_f32(1258291200 | ((u0 >> sh0) & 255)) - 8388736.0) / (1.0 + gpu_exp2((gpu_u32_to_f32(g00_2 as u32) - 12582912.0) * (ws0a * xs0b)));
            a00_3 = a00_3 + (gpu_u32_to_f32(1258291200 | ((u0 >> sh1) & 255)) - 8388736.0) / (1.0 + gpu_exp2((gpu_u32_to_f32(g00_3 as u32) - 12582912.0) * (ws0b * xs0b)));
            a01_2 = a01_2 + (gpu_u32_to_f32(1258291200 | ((u1 >> sh0) & 255)) - 8388736.0) / (1.0 + gpu_exp2((gpu_u32_to_f32(g01_2 as u32) - 12582912.0) * (ws1a * xs0b)));
            a01_3 = a01_3 + (gpu_u32_to_f32(1258291200 | ((u1 >> sh1) & 255)) - 8388736.0) / (1.0 + gpu_exp2((gpu_u32_to_f32(g01_3 as u32) - 12582912.0) * (ws1b * xs0b)));
            a02_2 = a02_2 + (gpu_u32_to_f32(1258291200 | ((u2 >> sh0) & 255)) - 8388736.0) / (1.0 + gpu_exp2((gpu_u32_to_f32(g02_2 as u32) - 12582912.0) * (ws2a * xs0b)));
            a02_3 = a02_3 + (gpu_u32_to_f32(1258291200 | ((u2 >> sh1) & 255)) - 8388736.0) / (1.0 + gpu_exp2((gpu_u32_to_f32(g02_3 as u32) - 12582912.0) * (ws2b * xs0b)));
            a03_2 = a03_2 + (gpu_u32_to_f32(1258291200 | ((u3 >> sh0) & 255)) - 8388736.0) / (1.0 + gpu_exp2((gpu_u32_to_f32(g03_2 as u32) - 12582912.0) * (ws3a * xs0b)));
            a03_3 = a03_3 + (gpu_u32_to_f32(1258291200 | ((u3 >> sh1) & 255)) - 8388736.0) / (1.0 + gpu_exp2((gpu_u32_to_f32(g03_3 as u32) - 12582912.0) * (ws3b * xs0b)));
        }
        if m1a < n_tok {
            let xb: u32 = m1a * 2048 + sq_off;
            let u0: u32 = Xn_q8[xb + 0] ^ 2155905152; let u1: u32 = Xn_q8[xb + 2] ^ 2155905152;
            let u2: u32 = Xn_q8[xb + 4] ^ 2155905152; let u3: u32 = Xn_q8[xb + 6] ^ 2155905152;
            a10_0 = a10_0 + (gpu_u32_to_f32(1258291200 | ((u0 >> sh0) & 255)) - 8388736.0) / (1.0 + gpu_exp2((gpu_u32_to_f32(g10_0 as u32) - 12582912.0) * (ws0a * xs1a)));
            a10_1 = a10_1 + (gpu_u32_to_f32(1258291200 | ((u0 >> sh1) & 255)) - 8388736.0) / (1.0 + gpu_exp2((gpu_u32_to_f32(g10_1 as u32) - 12582912.0) * (ws0b * xs1a)));
            a11_0 = a11_0 + (gpu_u32_to_f32(1258291200 | ((u1 >> sh0) & 255)) - 8388736.0) / (1.0 + gpu_exp2((gpu_u32_to_f32(g11_0 as u32) - 12582912.0) * (ws1a * xs1a)));
            a11_1 = a11_1 + (gpu_u32_to_f32(1258291200 | ((u1 >> sh1) & 255)) - 8388736.0) / (1.0 + gpu_exp2((gpu_u32_to_f32(g11_1 as u32) - 12582912.0) * (ws1b * xs1a)));
            a12_0 = a12_0 + (gpu_u32_to_f32(1258291200 | ((u2 >> sh0) & 255)) - 8388736.0) / (1.0 + gpu_exp2((gpu_u32_to_f32(g12_0 as u32) - 12582912.0) * (ws2a * xs1a)));
            a12_1 = a12_1 + (gpu_u32_to_f32(1258291200 | ((u2 >> sh1) & 255)) - 8388736.0) / (1.0 + gpu_exp2((gpu_u32_to_f32(g12_1 as u32) - 12582912.0) * (ws2b * xs1a)));
            a13_0 = a13_0 + (gpu_u32_to_f32(1258291200 | ((u3 >> sh0) & 255)) - 8388736.0) / (1.0 + gpu_exp2((gpu_u32_to_f32(g13_0 as u32) - 12582912.0) * (ws3a * xs1a)));
            a13_1 = a13_1 + (gpu_u32_to_f32(1258291200 | ((u3 >> sh1) & 255)) - 8388736.0) / (1.0 + gpu_exp2((gpu_u32_to_f32(g13_1 as u32) - 12582912.0) * (ws3b * xs1a)));
        }
        if m1b < n_tok {
            let xb: u32 = m1b * 2048 + sq_off;
            let u0: u32 = Xn_q8[xb + 0] ^ 2155905152; let u1: u32 = Xn_q8[xb + 2] ^ 2155905152;
            let u2: u32 = Xn_q8[xb + 4] ^ 2155905152; let u3: u32 = Xn_q8[xb + 6] ^ 2155905152;
            a10_2 = a10_2 + (gpu_u32_to_f32(1258291200 | ((u0 >> sh0) & 255)) - 8388736.0) / (1.0 + gpu_exp2((gpu_u32_to_f32(g10_2 as u32) - 12582912.0) * (ws0a * xs1b)));
            a10_3 = a10_3 + (gpu_u32_to_f32(1258291200 | ((u0 >> sh1) & 255)) - 8388736.0) / (1.0 + gpu_exp2((gpu_u32_to_f32(g10_3 as u32) - 12582912.0) * (ws0b * xs1b)));
            a11_2 = a11_2 + (gpu_u32_to_f32(1258291200 | ((u1 >> sh0) & 255)) - 8388736.0) / (1.0 + gpu_exp2((gpu_u32_to_f32(g11_2 as u32) - 12582912.0) * (ws1a * xs1b)));
            a11_3 = a11_3 + (gpu_u32_to_f32(1258291200 | ((u1 >> sh1) & 255)) - 8388736.0) / (1.0 + gpu_exp2((gpu_u32_to_f32(g11_3 as u32) - 12582912.0) * (ws1b * xs1b)));
            a12_2 = a12_2 + (gpu_u32_to_f32(1258291200 | ((u2 >> sh0) & 255)) - 8388736.0) / (1.0 + gpu_exp2((gpu_u32_to_f32(g12_2 as u32) - 12582912.0) * (ws2a * xs1b)));
            a12_3 = a12_3 + (gpu_u32_to_f32(1258291200 | ((u2 >> sh1) & 255)) - 8388736.0) / (1.0 + gpu_exp2((gpu_u32_to_f32(g12_3 as u32) - 12582912.0) * (ws2b * xs1b)));
            a13_2 = a13_2 + (gpu_u32_to_f32(1258291200 | ((u3 >> sh0) & 255)) - 8388736.0) / (1.0 + gpu_exp2((gpu_u32_to_f32(g13_2 as u32) - 12582912.0) * (ws3a * xs1b)));
            a13_3 = a13_3 + (gpu_u32_to_f32(1258291200 | ((u3 >> sh1) & 255)) - 8388736.0) / (1.0 + gpu_exp2((gpu_u32_to_f32(g13_3 as u32) - 12582912.0) * (ws3b * xs1b)));
        }
    }
    let c0_h: u32 = c0 >> 1;
    if m0a < n_tok {
        let s: f32 = Xn_sc[m0a] * 0.25; let yb: u32 = m0a * 1024 + c0_h;
        Cur[yb + 0]  = gpu_pack_f16(a00_0 * s, a00_1 * s);
        Cur[yb + 4]  = gpu_pack_f16(a01_0 * s, a01_1 * s);
        Cur[yb + 8]  = gpu_pack_f16(a02_0 * s, a02_1 * s);
        Cur[yb + 12] = gpu_pack_f16(a03_0 * s, a03_1 * s);
    }
    if m0b < n_tok {
        let s: f32 = Xn_sc[m0b] * 0.25; let yb: u32 = m0b * 1024 + c0_h;
        Cur[yb + 0]  = gpu_pack_f16(a00_2 * s, a00_3 * s);
        Cur[yb + 4]  = gpu_pack_f16(a01_2 * s, a01_3 * s);
        Cur[yb + 8]  = gpu_pack_f16(a02_2 * s, a02_3 * s);
        Cur[yb + 12] = gpu_pack_f16(a03_2 * s, a03_3 * s);
    }
    if m1a < n_tok {
        let s: f32 = Xn_sc[m1a] * 0.25; let yb: u32 = m1a * 1024 + c0_h;
        Cur[yb + 0]  = gpu_pack_f16(a10_0 * s, a10_1 * s);
        Cur[yb + 4]  = gpu_pack_f16(a11_0 * s, a11_1 * s);
        Cur[yb + 8]  = gpu_pack_f16(a12_0 * s, a12_1 * s);
        Cur[yb + 12] = gpu_pack_f16(a13_0 * s, a13_1 * s);
    }
    if m1b < n_tok {
        let s: f32 = Xn_sc[m1b] * 0.25; let yb: u32 = m1b * 1024 + c0_h;
        Cur[yb + 0]  = gpu_pack_f16(a10_2 * s, a10_3 * s);
        Cur[yb + 4]  = gpu_pack_f16(a11_2 * s, a11_3 * s);
        Cur[yb + 8]  = gpu_pack_f16(a12_2 * s, a12_3 * s);
        Cur[yb + 12] = gpu_pack_f16(a13_2 * s, a13_3 * s);
    }
}

// =========================================================================
// 17b. Bit-Exact Integer Split-K=8 HC-Down INT8 GEMM (`N=256, K=8192`)
//      512 CTAs at B=2048 (6.1 full waves!) and 80 CTAs at B=288 tail!
//      Double-buffered 24 KB SMEM via cp.async16 -> 1 barrier/K64, 0 scales/I2F!
//      Writes i32 partials into already-free sc.b_cur_big ([8 * n_tok * 256] = 16.8 MB)!
//      Dispatch: (2, (n_tok + 63) / 64, 8), wg=(128, 1, 1)
// =========================================================================
fn basalt_cu_pf_hc_dn_sk8(
    X_q8: const UVec4[:],      // [n_tok * 512]
    W_i8: const UVec4[:],      // [81 * 256 * 512]
    cfg: const u32[:],         // [n_tok, w_off_v4, 0, 0]
    Part_i32: distinct i32[:]  // [8 * n_tok * 256]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let wm: u32 = wy >> 1;
    let wn: u32 = wy & 1;
    let lane: u32 = lx & 31;
    let gid: u32 = lane >> 2;
    let tid: u32 = lane & 3;

    let n_tok: u32 = cfg[0];
    let w_off_v4: u32 = cfg[1];
    let row0: u32 = gpu_wg_x() * 128;
    let tok0: u32 = gpu_wg_y() * 64;
    let sp: u32 = gpu_wg_z(); // 0..7
    if tok0 >= n_tok { return; }

    var sW0: u32[2048] = [0; 2048];
    var sW1: u32[2048] = [0; 2048];
    var sX0: u32[1024] = [0; 1024];
    var sX1: u32[1024] = [0; 1024];

    var c00_0: i32 = 0; var c00_1: i32 = 0; var c00_2: i32 = 0; var c00_3: i32 = 0;
    var c01_0: i32 = 0; var c01_1: i32 = 0; var c01_2: i32 = 0; var c01_3: i32 = 0;
    var c02_0: i32 = 0; var c02_1: i32 = 0; var c02_2: i32 = 0; var c02_3: i32 = 0;
    var c03_0: i32 = 0; var c03_1: i32 = 0; var c03_2: i32 = 0; var c03_3: i32 = 0;
    var c10_0: i32 = 0; var c10_1: i32 = 0; var c10_2: i32 = 0; var c10_3: i32 = 0;
    var c11_0: i32 = 0; var c11_1: i32 = 0; var c11_2: i32 = 0; var c11_3: i32 = 0;
    var c12_0: i32 = 0; var c12_1: i32 = 0; var c12_2: i32 = 0; var c12_3: i32 = 0;
    var c13_0: i32 = 0; var c13_1: i32 = 0; var c13_2: i32 = 0; var c13_3: i32 = 0;
    var c20_0: i32 = 0; var c20_1: i32 = 0; var c20_2: i32 = 0; var c20_3: i32 = 0;
    var c21_0: i32 = 0; var c21_1: i32 = 0; var c21_2: i32 = 0; var c21_3: i32 = 0;
    var c22_0: i32 = 0; var c22_1: i32 = 0; var c22_2: i32 = 0; var c22_3: i32 = 0;
    var c23_0: i32 = 0; var c23_1: i32 = 0; var c23_2: i32 = 0; var c23_3: i32 = 0;
    var c30_0: i32 = 0; var c30_1: i32 = 0; var c30_2: i32 = 0; var c30_3: i32 = 0;
    var c31_0: i32 = 0; var c31_1: i32 = 0; var c31_2: i32 = 0; var c31_3: i32 = 0;
    var c32_0: i32 = 0; var c32_1: i32 = 0; var c32_2: i32 = 0; var c32_3: i32 = 0;
    var c33_0: i32 = 0; var c33_1: i32 = 0; var c33_2: i32 = 0; var c33_3: i32 = 0;

    let lr: u32 = lx >> 2; let lc: u32 = lx & 3;
    let lc_sw: u32 = (lc * 4) ^ (((lr >> 1) & 3) << 2);
    let sw_d0: u32 = lr * 16 + lc_sw;       let sw_d1: u32 = (lr + 32) * 16 + lc_sw;
    let sw_d2: u32 = (lr + 64) * 16 + lc_sw; let sw_d3: u32 = (lr + 96) * 16 + lc_sw;
    let k0_v4: u32 = sp * 64 + lc;
    let wb0: u32 = w_off_v4 + (row0 + lr) * 512 + k0_v4;
    let wb1: u32 = w_off_v4 + (row0 + lr + 32) * 512 + k0_v4;
    let wb2: u32 = w_off_v4 + (row0 + lr + 64) * 512 + k0_v4;
    let wb3: u32 = w_off_v4 + (row0 + lr + 96) * 512 + k0_v4;
    let xby0: u32 = if (tok0 + lr) < n_tok { 16 } else { 0 };
    let xby1: u32 = if (tok0 + lr + 32) < n_tok { 16 } else { 0 };
    let xb0: u32 = (tok0 + lr) * 512 + k0_v4;
    let xb1: u32 = (tok0 + lr + 32) * 512 + k0_v4;

    let la_r: u32 = lane & 15;
    let la_c: u32 = (lane >> 4) * 4;
    let la_sw: u32 = ((la_r >> 1) & 3) << 2;
    let wa0: u32 = (wm * 64 + 0  + la_r) * 16;
    let wa1: u32 = (wm * 64 + 16 + la_r) * 16;
    let wa2: u32 = (wm * 64 + 32 + la_r) * 16;
    let wa3: u32 = (wm * 64 + 48 + la_r) * 16;

    let bm: u32 = lane >> 3;
    let lb_r: u32 = (bm >> 1) * 8 + (lane & 7);
    let lb_c: u32 = (bm & 1) * 4;
    let lb_sw: u32 = ((lb_r >> 1) & 3) << 2;
    let xb_s0: u32 = (wn * 32 + 0  + lb_r) * 16;
    let xb_s1: u32 = (wn * 32 + 16 + lb_r) * 16;

    // Prologue: load step 0 into stage 0
    gpu_cp_async16(sW0, sw_d0, W_i8, wb0);
    gpu_cp_async16(sW0, sw_d1, W_i8, wb1);
    gpu_cp_async16(sW0, sw_d2, W_i8, wb2);
    gpu_cp_async16(sW0, sw_d3, W_i8, wb3);
    gpu_cp_async16_z(sX0, sw_d0, X_q8, xb0, xby0);
    gpu_cp_async16_z(sX0, sw_d1, X_q8, xb1, xby1);
    gpu_cp_async_commit();
    gpu_cp_async_wait0();
    gpu_barrier();

    // 16 BK=64 steps (unrolled ping-pong 2 at a time = 8 iters!)
    for it in 0..8 {
        let ko1: u32 = ((it as u32) * 2 + 1) * 4;
        gpu_cp_async16(sW1, sw_d0, W_i8, wb0 + ko1);
        gpu_cp_async16(sW1, sw_d1, W_i8, wb1 + ko1);
        gpu_cp_async16(sW1, sw_d2, W_i8, wb2 + ko1);
        gpu_cp_async16(sW1, sw_d3, W_i8, wb3 + ko1);
        gpu_cp_async16_z(sX1, sw_d0, X_q8, xb0 + ko1, xby0);
        gpu_cp_async16_z(sX1, sw_d1, X_q8, xb1 + ko1, xby1);
        gpu_cp_async_commit();
        for ks in 0..2 {
            let ac: u32 = ((ks as u32) * 8 + la_c) ^ la_sw;
            let bc: u32 = ((ks as u32) * 8 + lb_c) ^ lb_sw;
            var b00: u32 = 0; var b01: u32 = 0; var b10: u32 = 0; var b11: u32 = 0;
            var b20: u32 = 0; var b21: u32 = 0; var b30: u32 = 0; var b31: u32 = 0;
            gpu_ldmatrix_x4(b00, b01, b10, b11, sX0, xb_s0 + bc);
            gpu_ldmatrix_x4(b20, b21, b30, b31, sX0, xb_s1 + bc);
            var a0: u32 = 0; var a1: u32 = 0; var a2: u32 = 0; var a3: u32 = 0;
            gpu_ldmatrix_x4(a0, a1, a2, a3, sW0, wa0 + ac);
            gpu_mma_i8_16x8x32(c00_0, c00_1, c00_2, c00_3, a0, a1, a2, a3, b00, b01);
            gpu_mma_i8_16x8x32(c01_0, c01_1, c01_2, c01_3, a0, a1, a2, a3, b10, b11);
            gpu_mma_i8_16x8x32(c02_0, c02_1, c02_2, c02_3, a0, a1, a2, a3, b20, b21);
            gpu_mma_i8_16x8x32(c03_0, c03_1, c03_2, c03_3, a0, a1, a2, a3, b30, b31);
            gpu_ldmatrix_x4(a0, a1, a2, a3, sW0, wa1 + ac);
            gpu_mma_i8_16x8x32(c10_0, c10_1, c10_2, c10_3, a0, a1, a2, a3, b00, b01);
            gpu_mma_i8_16x8x32(c11_0, c11_1, c11_2, c11_3, a0, a1, a2, a3, b10, b11);
            gpu_mma_i8_16x8x32(c12_0, c12_1, c12_2, c12_3, a0, a1, a2, a3, b20, b21);
            gpu_mma_i8_16x8x32(c13_0, c13_1, c13_2, c13_3, a0, a1, a2, a3, b30, b31);
            gpu_ldmatrix_x4(a0, a1, a2, a3, sW0, wa2 + ac);
            gpu_mma_i8_16x8x32(c20_0, c20_1, c20_2, c20_3, a0, a1, a2, a3, b00, b01);
            gpu_mma_i8_16x8x32(c21_0, c21_1, c21_2, c21_3, a0, a1, a2, a3, b10, b11);
            gpu_mma_i8_16x8x32(c22_0, c22_1, c22_2, c22_3, a0, a1, a2, a3, b20, b21);
            gpu_mma_i8_16x8x32(c23_0, c23_1, c23_2, c23_3, a0, a1, a2, a3, b30, b31);
            gpu_ldmatrix_x4(a0, a1, a2, a3, sW0, wa3 + ac);
            gpu_mma_i8_16x8x32(c30_0, c30_1, c30_2, c30_3, a0, a1, a2, a3, b00, b01);
            gpu_mma_i8_16x8x32(c31_0, c31_1, c31_2, c31_3, a0, a1, a2, a3, b10, b11);
            gpu_mma_i8_16x8x32(c32_0, c32_1, c32_2, c32_3, a0, a1, a2, a3, b20, b21);
            gpu_mma_i8_16x8x32(c33_0, c33_1, c33_2, c33_3, a0, a1, a2, a3, b30, b31);
        }
        gpu_cp_async_wait0();
        gpu_barrier();
        if it < 7 {
            let ko2: u32 = ((it as u32) * 2 + 2) * 4;
            gpu_cp_async16(sW0, sw_d0, W_i8, wb0 + ko2);
            gpu_cp_async16(sW0, sw_d1, W_i8, wb1 + ko2);
            gpu_cp_async16(sW0, sw_d2, W_i8, wb2 + ko2);
            gpu_cp_async16(sW0, sw_d3, W_i8, wb3 + ko2);
            gpu_cp_async16_z(sX0, sw_d0, X_q8, xb0 + ko2, xby0);
            gpu_cp_async16_z(sX0, sw_d1, X_q8, xb1 + ko2, xby1);
            gpu_cp_async_commit();
        }
        for ks in 0..2 {
            let ac: u32 = ((ks as u32) * 8 + la_c) ^ la_sw;
            let bc: u32 = ((ks as u32) * 8 + lb_c) ^ lb_sw;
            var b00: u32 = 0; var b01: u32 = 0; var b10: u32 = 0; var b11: u32 = 0;
            var b20: u32 = 0; var b21: u32 = 0; var b30: u32 = 0; var b31: u32 = 0;
            gpu_ldmatrix_x4(b00, b01, b10, b11, sX1, xb_s0 + bc);
            gpu_ldmatrix_x4(b20, b21, b30, b31, sX1, xb_s1 + bc);
            var a0: u32 = 0; var a1: u32 = 0; var a2: u32 = 0; var a3: u32 = 0;
            gpu_ldmatrix_x4(a0, a1, a2, a3, sW1, wa0 + ac);
            gpu_mma_i8_16x8x32(c00_0, c00_1, c00_2, c00_3, a0, a1, a2, a3, b00, b01);
            gpu_mma_i8_16x8x32(c01_0, c01_1, c01_2, c01_3, a0, a1, a2, a3, b10, b11);
            gpu_mma_i8_16x8x32(c02_0, c02_1, c02_2, c02_3, a0, a1, a2, a3, b20, b21);
            gpu_mma_i8_16x8x32(c03_0, c03_1, c03_2, c03_3, a0, a1, a2, a3, b30, b31);
            gpu_ldmatrix_x4(a0, a1, a2, a3, sW1, wa1 + ac);
            gpu_mma_i8_16x8x32(c10_0, c10_1, c10_2, c10_3, a0, a1, a2, a3, b00, b01);
            gpu_mma_i8_16x8x32(c11_0, c11_1, c11_2, c11_3, a0, a1, a2, a3, b10, b11);
            gpu_mma_i8_16x8x32(c12_0, c12_1, c12_2, c12_3, a0, a1, a2, a3, b20, b21);
            gpu_mma_i8_16x8x32(c13_0, c13_1, c13_2, c13_3, a0, a1, a2, a3, b30, b31);
            gpu_ldmatrix_x4(a0, a1, a2, a3, sW1, wa2 + ac);
            gpu_mma_i8_16x8x32(c20_0, c20_1, c20_2, c20_3, a0, a1, a2, a3, b00, b01);
            gpu_mma_i8_16x8x32(c21_0, c21_1, c21_2, c21_3, a0, a1, a2, a3, b10, b11);
            gpu_mma_i8_16x8x32(c22_0, c22_1, c22_2, c22_3, a0, a1, a2, a3, b20, b21);
            gpu_mma_i8_16x8x32(c23_0, c23_1, c23_2, c23_3, a0, a1, a2, a3, b30, b31);
            gpu_ldmatrix_x4(a0, a1, a2, a3, sW1, wa3 + ac);
            gpu_mma_i8_16x8x32(c30_0, c30_1, c30_2, c30_3, a0, a1, a2, a3, b00, b01);
            gpu_mma_i8_16x8x32(c31_0, c31_1, c31_2, c31_3, a0, a1, a2, a3, b10, b11);
            gpu_mma_i8_16x8x32(c32_0, c32_1, c32_2, c32_3, a0, a1, a2, a3, b20, b21);
            gpu_mma_i8_16x8x32(c33_0, c33_1, c33_2, c33_3, a0, a1, a2, a3, b30, b31);
        }
        if it < 7 {
            gpu_cp_async_wait0();
            gpu_barrier();
        }
    }

    let r0a: u32 = row0 + wm * 64 + gid; let r0b: u32 = r0a + 8;
    let r1a: u32 = r0a + 16;             let r1b: u32 = r0a + 24;
    let r2a: u32 = r0a + 32;             let r2b: u32 = r0a + 40;
    let r3a: u32 = r0a + 48;             let r3b: u32 = r0a + 56;
    let tb0: u32 = tok0 + wn * 32 + tid * 2;
    let tb1: u32 = tb0 + 1;
    let pbase: u32 = sp * n_tok * 256;
    if tb0 < n_tok {
        let yb: u32 = pbase + tb0 * 256;
        Part_i32[yb + r0a] = c00_0; Part_i32[yb + r0b] = c00_2;
        Part_i32[yb + r1a] = c10_0; Part_i32[yb + r1b] = c10_2;
        Part_i32[yb + r2a] = c20_0; Part_i32[yb + r2b] = c20_2;
        Part_i32[yb + r3a] = c30_0; Part_i32[yb + r3b] = c30_2;
    }
    if tb1 < n_tok {
        let yb: u32 = pbase + tb1 * 256;
        Part_i32[yb + r0a] = c00_1; Part_i32[yb + r0b] = c00_3;
        Part_i32[yb + r1a] = c10_1; Part_i32[yb + r1b] = c10_3;
        Part_i32[yb + r2a] = c20_1; Part_i32[yb + r2b] = c20_3;
        Part_i32[yb + r3a] = c30_1; Part_i32[yb + r3b] = c30_3;
    }
    if tb0 + 8 < n_tok {
        let yb: u32 = pbase + (tb0 + 8) * 256;
        Part_i32[yb + r0a] = c01_0; Part_i32[yb + r0b] = c01_2;
        Part_i32[yb + r1a] = c11_0; Part_i32[yb + r1b] = c11_2;
        Part_i32[yb + r2a] = c21_0; Part_i32[yb + r2b] = c21_2;
        Part_i32[yb + r3a] = c31_0; Part_i32[yb + r3b] = c31_2;
    }
    if tb1 + 8 < n_tok {
        let yb: u32 = pbase + (tb1 + 8) * 256;
        Part_i32[yb + r0a] = c01_1; Part_i32[yb + r0b] = c01_3;
        Part_i32[yb + r1a] = c11_1; Part_i32[yb + r1b] = c11_3;
        Part_i32[yb + r2a] = c21_1; Part_i32[yb + r2b] = c21_3;
        Part_i32[yb + r3a] = c31_1; Part_i32[yb + r3b] = c31_3;
    }
    if tb0 + 16 < n_tok {
        let yb: u32 = pbase + (tb0 + 16) * 256;
        Part_i32[yb + r0a] = c02_0; Part_i32[yb + r0b] = c02_2;
        Part_i32[yb + r1a] = c12_0; Part_i32[yb + r1b] = c12_2;
        Part_i32[yb + r2a] = c22_0; Part_i32[yb + r2b] = c22_2;
        Part_i32[yb + r3a] = c32_0; Part_i32[yb + r3b] = c32_2;
    }
    if tb1 + 16 < n_tok {
        let yb: u32 = pbase + (tb1 + 16) * 256;
        Part_i32[yb + r0a] = c02_1; Part_i32[yb + r0b] = c02_3;
        Part_i32[yb + r1a] = c12_1; Part_i32[yb + r1b] = c12_3;
        Part_i32[yb + r2a] = c22_1; Part_i32[yb + r2b] = c22_3;
        Part_i32[yb + r3a] = c32_1; Part_i32[yb + r3b] = c32_3;
    }
    if tb0 + 24 < n_tok {
        let yb: u32 = pbase + (tb0 + 24) * 256;
        Part_i32[yb + r0a] = c03_0; Part_i32[yb + r0b] = c03_2;
        Part_i32[yb + r1a] = c13_0; Part_i32[yb + r1b] = c13_2;
        Part_i32[yb + r2a] = c23_0; Part_i32[yb + r2b] = c23_2;
        Part_i32[yb + r3a] = c33_0; Part_i32[yb + r3b] = c33_2;
    }
    if tb1 + 24 < n_tok {
        let yb: u32 = pbase + (tb1 + 24) * 256;
        Part_i32[yb + r0a] = c03_1; Part_i32[yb + r0b] = c03_3;
        Part_i32[yb + r1a] = c13_1; Part_i32[yb + r1b] = c13_3;
        Part_i32[yb + r2a] = c23_1; Part_i32[yb + r2b] = c23_3;
        Part_i32[yb + r3a] = c33_1; Part_i32[yb + r3b] = c33_3;
    }
}

// =========================================================================
// 17c. Fused HC-Down Split-K=8 Reduce + SiLU(0.25*x) + Per-Token INT8 Quant!
//      4 tokens/WG (256 threads = 64 threads/token -> 0 idle threads vs 192 before!)
//      Dispatch: (1, (n_tok + 3) / 4, 1), wg=(256, 1, 1)
// =========================================================================
fn basalt_cu_pf_hc_dn_red_q8(
    Part_i32: const UVec4[:], // [8 * n_tok * 64]
    X_sc: const f32[:],       // [n_tok]
    W_sc: const f32[:],       // [81 * 256]
    cfg: const u32[:],        // [n_tok, s_off_f32]
    Out_q8: distinct u32[:],  // [n_tok * 64]
    Out_sc: distinct f32[:]   // [n_tok]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let n_tok: u32 = cfg[0];
    let s_off: u32 = cfg[1];
    let t_loc: u32 = lx >> 6; // 0..3
    let c4: u32 = lx & 63;    // 0..63 (4 channels/thread = 256 channels!)
    let b: u32 = gpu_wg_y() * 4 + t_loc;
    let ok: bool = b < n_tok;

    var s0: i32 = 0; var s1: i32 = 0; var s2: i32 = 0; var s3: i32 = 0;
    if ok {
        for sp in 0..8 {
            let v: UVec4 = Part_i32[((sp as u32) * n_tok + b) * 64 + c4];
            s0 = s0 + (v.x as i32);
            s1 = s1 + (v.y as i32);
            s2 = s2 + (v.z as i32);
            s3 = s3 + (v.w as i32);
        }
    }
    let xs: f32 = if ok { X_sc[b] * 0.25 } else { 0.0 };
    let wb: u32 = s_off + c4 * 4;
    let x0: f32 = (s0 as f32) * (W_sc[wb + 0] * xs); let y0: f32 = x0 / (1.0 + exp(0.0 - x0));
    let x1: f32 = (s1 as f32) * (W_sc[wb + 1] * xs); let y1: f32 = x1 / (1.0 + exp(0.0 - x1));
    let x2: f32 = (s2 as f32) * (W_sc[wb + 2] * xs); let y2: f32 = x2 / (1.0 + exp(0.0 - x2));
    let x3: f32 = (s3 as f32) * (W_sc[wb + 3] * xs); let y3: f32 = x3 / (1.0 + exp(0.0 - x3));

    var am: f32 = abs(y0);
    let a1: f32 = abs(y1); if a1 > am { am = a1; }
    let a2: f32 = abs(y2); if a2 > am { am = a2; }
    let a3: f32 = abs(y3); if a3 > am { am = a3; }
    am = gpu_subgroup_max(am);
    var sMax: f32[8] = [0.0; 8];
    if (lx & 31) == 0 { sMax[lx >> 5] = am; }
    gpu_barrier();
    var gmax: f32 = sMax[t_loc * 2];
    let g1: f32 = sMax[t_loc * 2 + 1]; if g1 > gmax { gmax = g1; }
    if ok {
        if c4 == 0 { Out_sc[b] = gmax * 0.00787401575; }
        let inv_d: f32 = if gmax > 1.0e-12 { 127.0 / gmax } else { 0.0 };
        var q0: i32 = floor(y0 * inv_d + 0.5) as i32; if q0 > 127 { q0 = 127; } if q0 < -127 { q0 = -127; }
        var q1: i32 = floor(y1 * inv_d + 0.5) as i32; if q1 > 127 { q1 = 127; } if q1 < -127 { q1 = -127; }
        var q2: i32 = floor(y2 * inv_d + 0.5) as i32; if q2 > 127 { q2 = 127; } if q2 < -127 { q2 = -127; }
        var q3: i32 = floor(y3 * inv_d + 0.5) as i32; if q3 > 127 { q3 = 127; } if q3 < -127 { q3 = -127; }
        Out_q8[b * 64 + c4] = ((q0 & 255) as u32) | (((q1 & 255) as u32) << 8) | (((q2 & 255) as u32) << 16) | (((q3 & 255) as u32) << 24);
    }
}

// =========================================================================
// 18. Fused Shared-Expert SiLU(Gate) * Up -> Per-Token INT8 (N=512) + Sigmoid(Sh_gt) folded into Out_sc!
//     Allows sh_d to write directly into Blk_out_big (eliminating p_init_blk_sh completely!).
//     Dispatch: (1, n_tok, 1), wg=(128, 1, 1)
// =========================================================================
fn basalt_cu_pf_sh_swiglu_tok(
    Gate: const Vec4[:],      // [n_tok * 128]
    Up: const Vec4[:],        // [n_tok * 128]
    Sh_gt: const f32[:],      // [n_tok]
    cfg: const u32[:],        // [n_tok]
    Out_q8: distinct u32[:],  // [n_tok * 128]
    Out_sc: distinct f32[:]   // [n_tok]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let b: u32 = gpu_wg_y();
    if b >= cfg[0] { return; }
    let idx: u32 = b * 128 + lx;
    let gv: Vec4 = Gate[idx]; let uv: Vec4 = Up[idx];
    let vx: f32 = (gv.x / (1.0 + exp(0.0 - gv.x))) * uv.x;
    let vy: f32 = (gv.y / (1.0 + exp(0.0 - gv.y))) * uv.y;
    let vz: f32 = (gv.z / (1.0 + exp(0.0 - gv.z))) * uv.z;
    let vw: f32 = (gv.w / (1.0 + exp(0.0 - gv.w))) * uv.w;
    var am: f32 = abs(vx);
    let ay: f32 = abs(vy); if ay > am { am = ay; }
    let az: f32 = abs(vz); if az > am { am = az; }
    let aw: f32 = abs(vw); if aw > am { am = aw; }
    am = gpu_subgroup_max(am);
    var sWarp: f32[4] = [0.0; 4];
    if (lx & 31) == 0 { sWarp[lx >> 5] = am; }
    gpu_barrier();
    var gm: f32 = sWarp[0];
    if sWarp[1] > gm { gm = sWarp[1]; } if sWarp[2] > gm { gm = sWarp[2]; } if sWarp[3] > gm { gm = sWarp[3]; }
    if lx == 0 {
        let sg: f32 = 1.0 / (1.0 + exp(0.0 - Sh_gt[b]));
        Out_sc[b] = gm * 0.00787401575 * sg;
    }
    let inv_d: f32 = if gm > 1.0e-12 { 127.0 / gm } else { 0.0 };
    var q0: i32 = floor(vx * inv_d + 0.5) as i32; if q0 > 127 { q0 = 127; } if q0 < -127 { q0 = -127; }
    var q1: i32 = floor(vy * inv_d + 0.5) as i32; if q1 > 127 { q1 = 127; } if q1 < -127 { q1 = -127; }
    var q2: i32 = floor(vz * inv_d + 0.5) as i32; if q2 > 127 { q2 = 127; } if q2 < -127 { q2 = -127; }
    var q3: i32 = floor(vw * inv_d + 0.5) as i32; if q3 > 127 { q3 = 127; } if q3 < -127 { q3 = -127; }
    Out_q8[idx] = ((q0 & 255) as u32) | (((q1 & 255) as u32) << 8) | (((q2 & 255) as u32) << 16) | (((q3 & 255) as u32) << 24);
}

// =========================================================================
// 19. Native Blackwell mma.sync.m16n8k16 16-Head-Pair GDN WY Stage 1 (`basalt_cu_pf_gdn_wy_prep`)
//     Processes BOTH h0=kh and h1=kh+16 in ONE CTA -> 2x less Q/K DRAM, 2x less Conv4/L2/MMA!
//     ZERO-barrier pipelined Conv4 + BF16 intermediate + warp-parallel L2-norm (2 barriers vs 64!)
//     + simultaneous 2-warp T=(I+A)^{-1} inversion!
//     Dispatch: (16, (n_valid + 31) / 32, 1), wg=(128, 1, 1)
// =========================================================================
fn basalt_cu_pf_gdn_wy_prep(
    QKVZ: const UVec4[:],     // [B * 1536] packed BF16x2 (128-bit coalesced cp.async16!)
    BA: const f32[:],         // [B * 64]
    Conv_w: const f32[:],     // [30 * 4 * 8192]
    Ssm_params: const f32[:], // [30 * 192]
    Conv_st: const f32[:],    // [30 * 3 * 8192] (read-only!)
    PosBuf: const u32[:],     // [pos0, pos0 + n_valid]
    cfg: const u32[:],        // [gdn_l]
    Wy_u32: distinct u32[:],  // [3407872]: W[0..], Q_t[1048576..], K_t^T[2097152..], M[3145728..]
    Wy_f32: distinct f32[:]   // [2097664]: U_f16x2[0..1048576], gam_end[2097152..2097664]
) {
    gpu_workgroup(128, 1, 1);
    let d: u32 = gpu_lx();
    let kh: u32 = gpu_wg_x(); // 0..15 -> handles h0=kh and h1=kh+16!
    let c: u32 = gpu_wg_y();
    let n_valid: u32 = PosBuf[1] - PosBuf[0];
    let t0: u32 = c * 32;
    if t0 >= n_valid { return; }

    let gl: u32 = cfg[0];
    let h0: u32 = kh;
    let h1: u32 = kh + 16;
    let lane: u32 = d & 31;
    let wy: u32 = d >> 5;
    let wm: u32 = wy >> 1;
    let wn: u32 = wy & 1;
    let gid: u32 = lane >> 2;
    let tid: u32 = lane & 3;

    var sQ: u32[2048] = [0; 2048];    // [32 * 64] XOR-swizzled BF16 -> F16 (reused as [128 * 16]!)
    var sK: u32[2048] = [0; 2048];    // [32 * 64] XOR-swizzled BF16 -> F16 (reused for raw V!)
    var sT0: f32[528] = [0.0; 528];   // lower-triangular [32x32] T for h0 -> 2,112 B
    var sT1: f32[528] = [0.0; 528];   // lower-triangular [32x32] T for h1 -> 2,112 B
    var sT_u: u32[576] = [0; 576];    // [32 * 18] packed 2xF16 T
    var sBeta0: f32[32] = [0.0; 32];
    var sG0: f32[32] = [0.0; 32];
    var sBeta1: f32[32] = [0.0; 32];
    var sG1: f32[32] = [0.0; 32];
    var sExpG0: f32[32] = [0.0; 32];
    var sExpG1: f32[32] = [0.0; 32];  // total SMEM 23,680 B <= 25 KB -> 4 BLKS/SM!

    let cw_base: u32 = gl * 32768;
    let cs_base: u32 = gl * 24576;
    let pbase: u32 = gl * 192;

    // 1A-PRE. Burst cp.async16 ALL 32 tokens of raw Q & K into XOR-swizzled sQ / sK (8 async copies/thr!)
    //         Runs in hardware background while computing Beta, G, sExpG, Conv_w, and prior 3 tokens!
    let qk_r0: u32 = d >> 4;  // 0..7
    let qk_c4: u32 = d & 15;  // 0..15 (16 UVec4 = 128 BF16 channels!)
    let q_u4_c: u32 = kh * 16 + qk_c4;
    let k_u4_c: u32 = 256 + kh * 16 + qk_c4;
    for p in 0..4 {
        let rr: u32 = (p as u32) * 8 + qk_r0;
        let bt: u32 = t0 + rr;
        let dst: u32 = rr * 64 + ((qk_c4 ^ (rr & 7)) << 2);
        if bt < n_valid {
            gpu_cp_async16(sQ, dst, QKVZ, bt * 1536 + q_u4_c);
            gpu_cp_async16(sK, dst, QKVZ, bt * 1536 + k_u4_c);
        }
    }
    gpu_cp_async_commit();

    // 1A-0. Parallel Beta & inclusive prefix sum G[0..31]: Warp 0 = h0, Warp 1 = h1!
    if wy < 2 {
        let hh_id: u32 = if wy == 0 { h0 } else { h1 };
        let ssm_a: f32 = Ssm_params[pbase + hh_id];
        let ssm_dt: f32 = Ssm_params[pbase + 32 + hh_id];
        let bt: u32 = t0 + lane;
        var beta: f32 = 0.0;
        var dg: f32 = 0.0;
        if bt < n_valid {
            beta = 1.0 / (1.0 + exp(0.0 - BA[bt * 64 + hh_id]));
            let ab: f32 = BA[bt * 64 + 32 + hh_id] + ssm_dt;
            let sp: f32 = if ab > 20.0 { ab } else { log(1.0 + exp(ab)) };
            dg = sp * ssm_a;
        }
        if wy == 0 { sBeta0[lane] = beta; sG0[lane] = dg; }
        else       { sBeta1[lane] = beta; sG1[lane] = dg; }
    }
    gpu_subgroup_barrier();
    var sc_s: u32 = 1;
    while sc_s < 32 {
        var pv0: f32 = 0.0; var pv1: f32 = 0.0;
        if wy == 0 && lane >= sc_s { pv0 = sG0[lane - sc_s]; }
        if wy == 1 && lane >= sc_s { pv1 = sG1[lane - sc_s]; }
        gpu_subgroup_barrier();
        if wy == 0 && lane >= sc_s { sG0[lane] = sG0[lane] + pv0; }
        if wy == 1 && lane >= sc_s { sG1[lane] = sG1[lane] + pv1; }
        gpu_subgroup_barrier();
        sc_s = sc_s << 1;
    }
    if wy == 0 {
        let eg: f32 = exp(sG0[lane]);
        sExpG0[lane] = eg;
        if lane == 31 { Wy_f32[2097152 + h0 * 16 + c] = eg; }
    } else if wy == 1 {
        let eg: f32 = exp(sG1[lane]);
        sExpG1[lane] = eg;
        if lane == 31 { Wy_f32[2097152 + h1 * 16 + c] = eg; }
    }

    // 1A. Load Conv_w & prior 3 tokens while Q/K cp.async16 finishes!
    let is_k: bool = d >= 64;
    let ch_u: u32 = d & 63;
    let c4_d: u32 = ch_u >> 2;
    let sub_d: u32 = ch_u & 3;
    let ch0: u32 = (if is_k { 2048 } else { 0 }) + kh * 128 + ch_u * 2;
    let ch1: u32 = ch0 + 1;
    var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0;
    var b0: f32 = 0.0; var b1: f32 = 0.0; var b2: f32 = 0.0;
    if c == 0 {
        a0 = Conv_st[cs_base + ch0 * 3 + 0]; a1 = Conv_st[cs_base + ch0 * 3 + 1]; a2 = Conv_st[cs_base + ch0 * 3 + 2];
        b0 = Conv_st[cs_base + ch1 * 3 + 0]; b1 = Conv_st[cs_base + ch1 * 3 + 1]; b2 = Conv_st[cs_base + ch1 * 3 + 2];
    } else {
        let p_u4: u32 = (if is_k { 256 } else { 0 }) + kh * 16 + c4_d;
        let v0: UVec4 = QKVZ[(t0 - 3) * 1536 + p_u4];
        let v1: UVec4 = QKVZ[(t0 - 2) * 1536 + p_u4];
        let v2: UVec4 = QKVZ[(t0 - 1) * 1536 + p_u4];
        let u0: u32 = if sub_d == 0 { v0.x } else if sub_d == 1 { v0.y } else if sub_d == 2 { v0.z } else { v0.w };
        let u1: u32 = if sub_d == 0 { v1.x } else if sub_d == 1 { v1.y } else if sub_d == 2 { v1.z } else { v1.w };
        let u2: u32 = if sub_d == 0 { v2.x } else if sub_d == 1 { v2.y } else if sub_d == 2 { v2.z } else { v2.w };
        a0 = gpu_unpack_bf16_lo(u0); b0 = gpu_unpack_bf16_hi(u0);
        a1 = gpu_unpack_bf16_lo(u1); b1 = gpu_unpack_bf16_hi(u1);
        a2 = gpu_unpack_bf16_lo(u2); b2 = gpu_unpack_bf16_hi(u2);
    }
    let wa0: f32 = Conv_w[cw_base + ch0 * 4 + 0]; let wa1: f32 = Conv_w[cw_base + ch0 * 4 + 1];
    let wa2: f32 = Conv_w[cw_base + ch0 * 4 + 2]; let wa3: f32 = Conv_w[cw_base + ch0 * 4 + 3];
    let wb0: f32 = Conv_w[cw_base + ch1 * 4 + 0]; let wb1: f32 = Conv_w[cw_base + ch1 * 4 + 1];
    let wb2: f32 = Conv_w[cw_base + ch1 * 4 + 2]; let wb3: f32 = Conv_w[cw_base + ch1 * 4 + 3];

    gpu_cp_async_wait0();
    gpu_barrier();

    // 100% SMEM Conv4 + SiLU (ZERO global stalls, ZERO bank conflicts!)
    var i: u32 = 0;
    while i < 32 {
        let bt: u32 = t0 + i;
        let sw_idx: u32 = i * 64 + ((c4_d ^ (i & 7)) << 2) + sub_d;
        var sa: f32 = 0.0; var sb: f32 = 0.0;
        if bt < n_valid {
            let u3: u32 = if is_k { sK[sw_idx] } else { sQ[sw_idx] };
            let a3: f32 = gpu_unpack_bf16_lo(u3);
            let b3: f32 = gpu_unpack_bf16_hi(u3);
            let ra: f32 = a0 * wa0 + a1 * wa1 + a2 * wa2 + a3 * wa3; a0 = a1; a1 = a2; a2 = a3;
            let rb: f32 = b0 * wb0 + b1 * wb1 + b2 * wb2 + b3 * wb3; b0 = b1; b1 = b2; b2 = b3;
            sa = ra / (1.0 + exp(0.0 - ra));
            sb = rb / (1.0 + exp(0.0 - rb));
        }
        let pk: u32 = gpu_pack_bf16(sa, sb);
        if is_k { sK[sw_idx] = pk; } else { sQ[sw_idx] = pk; }
        i = i + 1;
    }
    gpu_barrier();

    // Warp-parallel L2-norm -> XOR-swizzled packed F16 sQ / sK (0-conflict ldmatrix.x4!)
    let ln_c4: u32 = lane >> 1;
    let ln_sub: u32 = (lane & 1) << 1;
    for j in 0..8 {
        let ti: u32 = wy * 8 + (j as u32);
        let row_o: u32 = ti * 64 + ((ln_c4 ^ (ti & 7)) << 2) + ln_sub;
        let qu0: u32 = sQ[row_o]; let qu1: u32 = sQ[row_o + 1];
        let ku0: u32 = sK[row_o]; let ku1: u32 = sK[row_o + 1];
        let qx0: f32 = gpu_unpack_bf16_lo(qu0); let qx1: f32 = gpu_unpack_bf16_hi(qu0);
        let qx2: f32 = gpu_unpack_bf16_lo(qu1); let qx3: f32 = gpu_unpack_bf16_hi(qu1);
        let kx0: f32 = gpu_unpack_bf16_lo(ku0); let kx1: f32 = gpu_unpack_bf16_hi(ku0);
        let kx2: f32 = gpu_unpack_bf16_lo(ku1); let kx3: f32 = gpu_unpack_bf16_hi(ku1);
        let qtot: f32 = gpu_subgroup_add(qx0*qx0 + qx1*qx1 + qx2*qx2 + qx3*qx3);
        let ktot: f32 = gpu_subgroup_add(kx0*kx0 + kx1*kx1 + kx2*kx2 + kx3*kx3);
        let qinv: f32 = if (t0 + ti) < n_valid { 0.0883883476 / sqrt(llama_rmsnorm_denom(qtot, 0.000001)) } else { 0.0 };
        let kinv: f32 = if (t0 + ti) < n_valid { 1.0 / sqrt(llama_rmsnorm_denom(ktot, 0.000001)) } else { 0.0 };
        sQ[row_o]     = gpu_pack_f16(qx0 * qinv, qx1 * qinv);
        sQ[row_o + 1] = gpu_pack_f16(qx2 * qinv, qx3 * qinv);
        sK[row_o]     = gpu_pack_f16(kx0 * kinv, kx1 * kinv);
        sK[row_o + 1] = gpu_pack_f16(kx2 * kinv, kx3 * kinv);
    }
    gpu_barrier();

    // 1B. SHARED K*K^T and Q*K^T via 0-CONFLICT XOR-swizzled ldmatrix.x4 + F16-acc 2x TC!
    let r0: u32 = wm * 16 + gid;
    let r1: u32 = r0 + 8;
    let ca0: u32 = wn * 16 + tid * 2;
    let ca1: u32 = ca0 + 1;
    let cb0: u32 = wn * 16 + 8 + tid * 2;
    let cb1: u32 = cb0 + 1;

    let ma_r: u32 = wm * 16 + (lane & 15);
    let ma_c4: u32 = (lane >> 4) & 1;
    let ma_sw: u32 = ma_r & 7;
    let mb_r: u32 = wn * 16 + (lane & 7) + (((lane >> 4) & 1) << 3);
    let mb_c4: u32 = (lane >> 3) & 1;
    let mb_sw: u32 = mb_r & 7;

    var c0_0h: u32 = 0; var c0_1h: u32 = 0; var c1_0h: u32 = 0; var c1_1h: u32 = 0;
    var q0_0h: u32 = 0; var q0_1h: u32 = 0; var q1_0h: u32 = 0; var q1_1h: u32 = 0;
    for kb in 0..8 {
        let k2: u32 = (kb as u32) * 2;
        var b00: u32 = 0; var b01: u32 = 0; var b10: u32 = 0; var b11: u32 = 0;
        var ka0: u32 = 0; var ka1: u32 = 0; var ka2: u32 = 0; var ka3: u32 = 0;
        var qa0: u32 = 0; var qa1: u32 = 0; var qa2: u32 = 0; var qa3: u32 = 0;
        gpu_ldmatrix_x4(b00, b01, b10, b11, sK, mb_r * 64 + (((k2 + mb_c4) ^ mb_sw) << 2));
        gpu_ldmatrix_x4(ka0, ka1, ka2, ka3, sK, ma_r * 64 + (((k2 + ma_c4) ^ ma_sw) << 2));
        gpu_mma_f16_16x8x16_f16(c0_0h, c0_1h, ka0, ka1, ka2, ka3, b00, b01);
        gpu_mma_f16_16x8x16_f16(c1_0h, c1_1h, ka0, ka1, ka2, ka3, b10, b11);
        gpu_ldmatrix_x4(qa0, qa1, qa2, qa3, sQ, ma_r * 64 + (((k2 + ma_c4) ^ ma_sw) << 2));
        gpu_mma_f16_16x8x16_f16(q0_0h, q0_1h, qa0, qa1, qa2, qa3, b00, b01);
        gpu_mma_f16_16x8x16_f16(q1_0h, q1_1h, qa0, qa1, qa2, qa3, b10, b11);
    }
    let c0_0: f32 = gpu_unpack_f16_lo(c0_0h); let c0_1: f32 = gpu_unpack_f16_hi(c0_0h);
    let c0_2: f32 = gpu_unpack_f16_lo(c0_1h); let c0_3: f32 = gpu_unpack_f16_hi(c0_1h);
    let c1_0: f32 = gpu_unpack_f16_lo(c1_0h); let c1_1: f32 = gpu_unpack_f16_hi(c1_0h);
    let c1_2: f32 = gpu_unpack_f16_lo(c1_1h); let c1_3: f32 = gpu_unpack_f16_hi(c1_1h);
    let q0_0: f32 = gpu_unpack_f16_lo(q0_0h); let q0_1: f32 = gpu_unpack_f16_hi(q0_0h);
    let q0_2: f32 = gpu_unpack_f16_lo(q0_1h); let q0_3: f32 = gpu_unpack_f16_hi(q0_1h);
    let q1_0: f32 = gpu_unpack_f16_lo(q1_0h); let q1_1: f32 = gpu_unpack_f16_hi(q1_0h);
    let q1_2: f32 = gpu_unpack_f16_lo(q1_1h); let q1_3: f32 = gpu_unpack_f16_hi(q1_1h);

    // Populate lower-triangular sT0 & M[h0] AND sT1 & M[h1]
    let tr0: u32 = (r0 * (r0 + 1)) >> 1;
    let tr1: u32 = (r1 * (r1 + 1)) >> 1;
    let gr0_0: f32 = sG0[r0]; let gr1_0: f32 = sG0[r1];
    let br0_0: f32 = sBeta0[r0]; let br1_0: f32 = sBeta0[r1];
    let gca0_0: f32 = sG0[ca0]; let gca1_0: f32 = sG0[ca1];
    let gcb0_0: f32 = sG0[cb0]; let gcb1_0: f32 = sG0[cb1];
    let e00_0: f32 = if ca0 <= r0 { exp(gr0_0 - gca0_0) } else { 0.0 };
    let e01_0: f32 = if ca1 <= r0 { exp(gr0_0 - gca1_0) } else { 0.0 };
    let e02_0: f32 = if ca0 <= r1 { exp(gr1_0 - gca0_0) } else { 0.0 };
    let e03_0: f32 = if ca1 <= r1 { exp(gr1_0 - gca1_0) } else { 0.0 };
    let e10_0: f32 = if cb0 <= r0 { exp(gr0_0 - gcb0_0) } else { 0.0 };
    let e11_0: f32 = if cb1 <= r0 { exp(gr0_0 - gcb1_0) } else { 0.0 };
    let e12_0: f32 = if cb0 <= r1 { exp(gr1_0 - gcb0_0) } else { 0.0 };
    let e13_0: f32 = if cb1 <= r1 { exp(gr1_0 - gcb1_0) } else { 0.0 };
    if ca0 <= r0 { sT0[tr0 + ca0] = if ca0 < r0 { br0_0 * c0_0 * e00_0 } else { 1.0 }; }
    if ca1 <= r0 { sT0[tr0 + ca1] = if ca1 < r0 { br0_0 * c0_1 * e01_0 } else { 1.0 }; }
    if ca0 <= r1 { sT0[tr1 + ca0] = if ca0 < r1 { br1_0 * c0_2 * e02_0 } else { 1.0 }; }
    if ca1 <= r1 { sT0[tr1 + ca1] = if ca1 < r1 { br1_0 * c0_3 * e03_0 } else { 1.0 }; }
    if cb0 <= r0 { sT0[tr0 + cb0] = if cb0 < r0 { br0_0 * c1_0 * e10_0 } else { 1.0 }; }
    if cb1 <= r0 { sT0[tr0 + cb1] = if cb1 < r0 { br0_0 * c1_1 * e11_0 } else { 1.0 }; }
    if cb0 <= r1 { sT0[tr1 + cb0] = if cb0 < r1 { br1_0 * c1_2 * e12_0 } else { 1.0 }; }
    if cb1 <= r1 { sT0[tr1 + cb1] = if cb1 < r1 { br1_0 * c1_3 * e13_0 } else { 1.0 }; }
    let mb0: u32 = 3145728 + (h0 * 16 + c) * 512;
    Wy_u32[mb0 + r0 * 16 + (ca0 >> 1)] = gpu_pack_f16(q0_0 * e00_0, q0_1 * e01_0);
    Wy_u32[mb0 + r1 * 16 + (ca0 >> 1)] = gpu_pack_f16(q0_2 * e02_0, q0_3 * e03_0);
    Wy_u32[mb0 + r0 * 16 + (cb0 >> 1)] = gpu_pack_f16(q1_0 * e10_0, q1_1 * e11_0);
    Wy_u32[mb0 + r1 * 16 + (cb0 >> 1)] = gpu_pack_f16(q1_2 * e12_0, q1_3 * e13_0);

    let gr0_1: f32 = sG1[r0]; let gr1_1: f32 = sG1[r1];
    let br0_1: f32 = sBeta1[r0]; let br1_1: f32 = sBeta1[r1];
    let gca0_1: f32 = sG1[ca0]; let gca1_1: f32 = sG1[ca1];
    let gcb0_1: f32 = sG1[cb0]; let gcb1_1: f32 = sG1[cb1];
    let e00_1: f32 = if ca0 <= r0 { exp(gr0_1 - gca0_1) } else { 0.0 };
    let e01_1: f32 = if ca1 <= r0 { exp(gr0_1 - gca1_1) } else { 0.0 };
    let e02_1: f32 = if ca0 <= r1 { exp(gr1_1 - gca0_1) } else { 0.0 };
    let e03_1: f32 = if ca1 <= r1 { exp(gr1_1 - gca1_1) } else { 0.0 };
    let e10_1: f32 = if cb0 <= r0 { exp(gr0_1 - gcb0_1) } else { 0.0 };
    let e11_1: f32 = if cb1 <= r0 { exp(gr0_1 - gcb1_1) } else { 0.0 };
    let e12_1: f32 = if cb0 <= r1 { exp(gr1_1 - gcb0_1) } else { 0.0 };
    let e13_1: f32 = if cb1 <= r1 { exp(gr1_1 - gcb1_1) } else { 0.0 };
    if ca0 <= r0 { sT1[tr0 + ca0] = if ca0 < r0 { br0_1 * c0_0 * e00_1 } else { 1.0 }; }
    if ca1 <= r0 { sT1[tr0 + ca1] = if ca1 < r0 { br0_1 * c0_1 * e01_1 } else { 1.0 }; }
    if ca0 <= r1 { sT1[tr1 + ca0] = if ca0 < r1 { br1_1 * c0_2 * e02_1 } else { 1.0 }; }
    if ca1 <= r1 { sT1[tr1 + ca1] = if ca1 < r1 { br1_1 * c0_3 * e03_1 } else { 1.0 }; }
    if cb0 <= r0 { sT1[tr0 + cb0] = if cb0 < r0 { br0_1 * c1_0 * e10_1 } else { 1.0 }; }
    if cb1 <= r0 { sT1[tr0 + cb1] = if cb1 < r0 { br0_1 * c1_1 * e11_1 } else { 1.0 }; }
    if cb0 <= r1 { sT1[tr1 + cb0] = if cb0 < r1 { br1_1 * c1_2 * e12_1 } else { 1.0 }; }
    if cb1 <= r1 { sT1[tr1 + cb1] = if cb1 < r1 { br1_1 * c1_3 * e13_1 } else { 1.0 }; }
    let mb1: u32 = 3145728 + (h1 * 16 + c) * 512;
    Wy_u32[mb1 + r0 * 16 + (ca0 >> 1)] = gpu_pack_f16(q0_0 * e00_1, q0_1 * e01_1);
    Wy_u32[mb1 + r1 * 16 + (ca0 >> 1)] = gpu_pack_f16(q0_2 * e02_1, q0_3 * e03_1);
    Wy_u32[mb1 + r0 * 16 + (cb0 >> 1)] = gpu_pack_f16(q1_0 * e10_1, q1_1 * e11_1);
    Wy_u32[mb1 + r1 * 16 + (cb0 >> 1)] = gpu_pack_f16(q1_2 * e12_1, q1_3 * e13_1);
    gpu_barrier();

    // 1C. 4-WARP BLOCK-TRIANGULAR 32x32 INVERSION (100% exact FP32!)
    let blk_off: u32 = (wy & 1) * 16;
    var ri16: u32 = 1;
    while ri16 < 16 {
        let rr: u32 = blk_off + ri16;
        let rb: u32 = (rr * (rr + 1)) >> 1;
        var acc: f32 = 0.0;
        if lane < ri16 {
            let jj: u32 = blk_off + lane;
            var kk: u32 = lane;
            if wy < 2 {
                while kk < ri16 {
                    let kr: u32 = blk_off + kk;
                    acc = acc + sT0[rb + kr] * sT0[((kr * (kr + 1)) >> 1) + jj];
                    kk = kk + 1;
                }
            } else {
                while kk < ri16 {
                    let kr: u32 = blk_off + kk;
                    acc = acc + sT1[rb + kr] * sT1[((kr * (kr + 1)) >> 1) + jj];
                    kk = kk + 1;
                }
            }
        }
        gpu_subgroup_barrier();
        if lane < ri16 {
            let jj: u32 = blk_off + lane;
            if wy < 2 { sT0[rb + jj] = 0.0 - acc; } else { sT1[rb + jj] = 0.0 - acc; }
        }
        gpu_subgroup_barrier();
        ri16 = ri16 + 1;
    }
    gpu_barrier();

    let b_col: u32 = lane & 15;
    let b_r0: u32 = 16 + (wy & 1) * 8 + (lane >> 4) * 4;
    let br_t0: u32 = (b_r0 * (b_r0 + 1)) >> 1;
    let br_t1: u32 = ((b_r0 + 1) * (b_r0 + 2)) >> 1;
    let br_t2: u32 = ((b_r0 + 2) * (b_r0 + 3)) >> 1;
    let br_t3: u32 = ((b_r0 + 3) * (b_r0 + 4)) >> 1;
    var x0: f32 = 0.0; var x1: f32 = 0.0; var x2: f32 = 0.0; var x3: f32 = 0.0;
    var k2: u32 = b_col;
    if wy < 2 {
        while k2 < 16 {
            let lv: f32 = sT0[((k2 * (k2 + 1)) >> 1) + b_col];
            x0 = x0 + sT0[br_t0 + k2] * lv; x1 = x1 + sT0[br_t1 + k2] * lv;
            x2 = x2 + sT0[br_t2 + k2] * lv; x3 = x3 + sT0[br_t3 + k2] * lv;
            k2 = k2 + 1;
        }
    } else {
        while k2 < 16 {
            let lv: f32 = sT1[((k2 * (k2 + 1)) >> 1) + b_col];
            x0 = x0 + sT1[br_t0 + k2] * lv; x1 = x1 + sT1[br_t1 + k2] * lv;
            x2 = x2 + sT1[br_t2 + k2] * lv; x3 = x3 + sT1[br_t3 + k2] * lv;
            k2 = k2 + 1;
        }
    }
    gpu_barrier();
    if wy < 2 {
        sT0[br_t0 + b_col] = x0; sT0[br_t1 + b_col] = x1; sT0[br_t2 + b_col] = x2; sT0[br_t3 + b_col] = x3;
    } else {
        sT1[br_t0 + b_col] = x0; sT1[br_t1 + b_col] = x1; sT1[br_t2 + b_col] = x2; sT1[br_t3 + b_col] = x3;
    }
    gpu_barrier();

    var y0: f32 = 0.0; var y1: f32 = 0.0; var y2: f32 = 0.0; var y3: f32 = 0.0;
    let rr_lim: u32 = b_r0 - 16;
    var k3: u32 = 0;
    if wy < 2 {
        while k3 <= rr_lim + 3 {
            let kr: u32 = 16 + k3;
            let xv: f32 = sT0[((kr * (kr + 1)) >> 1) + b_col];
            if k3 <= rr_lim     { y0 = y0 - sT0[br_t0 + kr] * xv; }
            if k3 <= rr_lim + 1 { y1 = y1 - sT0[br_t1 + kr] * xv; }
            if k3 <= rr_lim + 2 { y2 = y2 - sT0[br_t2 + kr] * xv; }
            y3 = y3 - sT0[br_t3 + kr] * xv;
            k3 = k3 + 1;
        }
    } else {
        while k3 <= rr_lim + 3 {
            let kr: u32 = 16 + k3;
            let xv: f32 = sT1[((kr * (kr + 1)) >> 1) + b_col];
            if k3 <= rr_lim     { y0 = y0 - sT1[br_t0 + kr] * xv; }
            if k3 <= rr_lim + 1 { y1 = y1 - sT1[br_t1 + kr] * xv; }
            if k3 <= rr_lim + 2 { y2 = y2 - sT1[br_t2 + kr] * xv; }
            y3 = y3 - sT1[br_t3 + kr] * xv;
            k3 = k3 + 1;
        }
    }
    gpu_barrier();
    if wy < 2 {
        sT0[br_t0 + b_col] = y0; sT0[br_t1 + b_col] = y1; sT0[br_t2 + b_col] = y2; sT0[br_t3 + b_col] = y3;
    } else {
        sT1[br_t0 + b_col] = y0; sT1[br_t1 + b_col] = y1; sT1[br_t2 + b_col] = y2; sT1[br_t3 + b_col] = y3;
    }

    // 1D-Q. Write Q_t for BOTH h0 and h1 from XOR-swizzled sQ (0 bank conflicts, ZERO exp()!)
    let qt_base0: u32 = 1048576 + (h0 * 512 + t0) * 64;
    let qt_base1: u32 = 1048576 + (h1 * 512 + t0) * 64;
    let r2: u32 = d >> 6;
    let d2: u32 = d & 63;
    let d2_c4: u32 = d2 >> 2;
    let d2_sub: u32 = d2 & 3;
    var ib: u32 = 0;
    while ib < 32 {
        let ri: u32 = ib + r2;
        let qv: u32 = sQ[ri * 64 + ((d2_c4 ^ (ri & 7)) << 2) + d2_sub];
        let gam0: f32 = sExpG0[ri];
        let gam1: f32 = sExpG1[ri];
        Wy_u32[qt_base0 + ri * 64 + d2] = gpu_hmul2(qv, gpu_pack_f16(gam0, gam0));
        Wy_u32[qt_base1 + ri * 64 + d2] = gpu_hmul2(qv, gpu_pack_f16(gam1, gam1));
        ib = ib + 2;
    }
    gpu_barrier();

    let r8: u32 = d >> 4;
    let tp: u32 = d & 15;
    let t_ev: u32 = tp * 2;
    let t_od: u32 = t_ev + 1;
    let tp_c4: u32 = tp >> 2;
    let tp_sub: u32 = tp & 3;

    let qb_r0: u32 = wn * 64 + (lane & 7) + (((lane >> 4) & 1) << 3);
    let qb_c: u32 = (lane >> 3) & 1;

    // 1D-KW + W for BOTH h0 & h1 FIRST -> frees sK for pipelined cp.async16 of V(h0) & V(h1)!
    for hh in 0..2 {
        let h: u32 = if hh == 0 { h0 } else { h1 };
        let g_end: f32 = if hh == 0 { sG0[31] } else { sG1[31] };
        let g_ev: f32 = if hh == 0 { sG0[t_ev] } else { sG1[t_ev] };
        let g_od: f32 = if hh == 0 { sG0[t_od] } else { sG1[t_od] };
        let b_ev: f32 = if hh == 0 { sBeta0[t_ev] } else { sBeta1[t_ev] };
        let b_od: f32 = if hh == 0 { sBeta0[t_od] } else { sBeta1[t_od] };
        let eg_ev: f32 = if hh == 0 { sExpG0[t_ev] } else { sExpG1[t_ev] };
        let eg_od: f32 = if hh == 0 { sExpG0[t_od] } else { sExpG1[t_od] };

        for p in 0..4 {
            let idx: u32 = (p as u32) * 128 + d;
            let ri: u32 = idx >> 4;
            let cj2: u32 = idx & 15;
            let c0: u32 = cj2 * 2;
            let c1: u32 = c0 + 1;
            let tri: u32 = (ri * (ri + 1)) >> 1;
            var v0: f32 = 0.0; var v1: f32 = 0.0;
            if hh == 0 {
                if c0 <= ri { v0 = sT0[tri + c0]; }
                if c1 <= ri { v1 = sT0[tri + c1]; }
            } else {
                if c0 <= ri { v0 = sT1[tri + c0]; }
                if c1 <= ri { v1 = sT1[tri + c1]; }
            }
            sT_u[ri * 18 + cj2] = gpu_pack_f16(v0, v1);
        }
        // 2x-channel K_t^T & sQ pack (8 iters instead of 16, XOR-swizzled sK -> kills 32-way conflict!)
        let kt_base: u32 = 2097152 + (h * 16 + c) * 2048;
        let gk_ev: f32 = exp(g_end - g_ev);
        let gk_od: f32 = exp(g_end - g_od);
        let ks_ev: f32 = b_ev * eg_ev;
        let ks_od: f32 = b_od * eg_od;
        for rb in 0..8 {
            let dd2: u32 = (rb as u32) * 8 + r8;
            let dd0: u32 = dd2 * 2;
            let dd1: u32 = dd0 + 1;
            let d2c: u32 = dd2 >> 2;
            let d2s: u32 = dd2 & 3;
            let u_ev: u32 = sK[t_ev * 64 + ((d2c ^ (t_ev & 7)) << 2) + d2s];
            let u_od: u32 = sK[t_od * 64 + ((d2c ^ (t_od & 7)) << 2) + d2s];
            let ev0: f32 = gpu_unpack_f16_lo(u_ev); let ev1: f32 = gpu_unpack_f16_hi(u_ev);
            let od0: f32 = gpu_unpack_f16_lo(u_od); let od1: f32 = gpu_unpack_f16_hi(u_od);
            Wy_u32[kt_base + dd0 * 16 + tp] = gpu_pack_f16(ev0 * gk_ev, od0 * gk_od);
            Wy_u32[kt_base + dd1 * 16 + tp] = gpu_pack_f16(ev1 * gk_ev, od1 * gk_od);
            let sw_tp: u32 = ((tp_c4 ^ (dd2 & 3)) << 2) + tp_sub;
            sQ[dd0 * 16 + sw_tp] = gpu_pack_f16(ev0 * ks_ev, od0 * ks_od);
            sQ[dd1 * 16 + sw_tp] = gpu_pack_f16(ev1 * ks_ev, od1 * ks_od);
        }
        gpu_barrier();

        // After hh==1 reads sK, sK is 100% DEAD -> async-prefetch V(h0) into sK during W(h1) GEMM!
        if hh == 1 {
            let v0_u4: u32 = 512 + h0 * 16 + qk_c4;
            for p in 0..4 {
                let rr: u32 = (p as u32) * 8 + qk_r0;
                let bt: u32 = t0 + rr;
                if bt < n_valid {
                    gpu_cp_async16(sK, rr * 64 + ((qk_c4 ^ (rr & 7)) << 2), QKVZ, bt * 1536 + v0_u4);
                }
            }
            gpu_cp_async_commit();
        }

        let ta0_0: u32 = sT_u[r0 * 18 + tid];      let ta1_0: u32 = sT_u[r1 * 18 + tid];
        let ta2_0: u32 = sT_u[r0 * 18 + tid + 4];  let ta3_0: u32 = sT_u[r1 * 18 + tid + 4];
        let ta0_1: u32 = sT_u[r0 * 18 + 8 + tid];  let ta1_1: u32 = sT_u[r1 * 18 + 8 + tid];
        let ta2_1: u32 = sT_u[r0 * 18 + 12 + tid]; let ta3_1: u32 = sT_u[r1 * 18 + 12 + tid];

        let w_base: u32 = (h * 512 + t0) * 64;
        for nb in 0..4 {
            let col0: u32 = wn * 64 + (nb as u32) * 16;
            let br: u32 = qb_r0 + (nb as u32) * 16;
            let bsw: u32 = (br >> 1) & 3;
            var w0h: u32 = 0; var w1h: u32 = 0; var w2h: u32 = 0; var w3h: u32 = 0;
            var b00: u32 = 0; var b01: u32 = 0; var b10: u32 = 0; var b11: u32 = 0;
            gpu_ldmatrix_x4(b00, b01, b10, b11, sQ, br * 16 + (((0 + qb_c) ^ bsw) << 2));
            gpu_mma_f16_16x8x16_f16(w0h, w1h, ta0_0, ta1_0, ta2_0, ta3_0, b00, b01);
            gpu_mma_f16_16x8x16_f16(w2h, w3h, ta0_0, ta1_0, ta2_0, ta3_0, b10, b11);
            gpu_ldmatrix_x4(b00, b01, b10, b11, sQ, br * 16 + (((2 + qb_c) ^ bsw) << 2));
            gpu_mma_f16_16x8x16_f16(w0h, w1h, ta0_1, ta1_1, ta2_1, ta3_1, b00, b01);
            gpu_mma_f16_16x8x16_f16(w2h, w3h, ta0_1, ta1_1, ta2_1, ta3_1, b10, b11);
            let cd2: u32 = (col0 + tid * 2) >> 1;
            Wy_u32[w_base + r0 * 64 + cd2]     = w0h;
            Wy_u32[w_base + r1 * 64 + cd2]     = w1h;
            Wy_u32[w_base + r0 * 64 + cd2 + 4] = w2h;
            Wy_u32[w_base + r1 * 64 + cd2 + 4] = w3h;
        }
        if hh == 1 { gpu_cp_async_wait0(); }
        gpu_barrier();
    }

    // 1E-VU for h0 & h1: 100% SMEM V Conv4 (from cp.async16 sK -> sQ) + 2x-rate HMMA.F16 packed F16x2 U!
    let v_ht: u32 = d >> 6; // 0: toks 0..15, 1: toks 16..31
    let v_cu: u32 = d & 63; // 0..63 packed BF16x2 pair within head
    let vc4: u32 = v_cu >> 2;
    let vsub: u32 = v_cu & 3;
    let d_sw: u32 = v_cu & 3;
    for hh in 0..2 {
        let h: u32 = if hh == 0 { h0 } else { h1 };
        let v_c0: u32 = 4096 + h * 128 + v_cu * 2;
        let v_c1: u32 = v_c0 + 1;

        for p in 0..4 {
            let idx: u32 = (p as u32) * 128 + d;
            let ri: u32 = idx >> 4;
            let cj2: u32 = idx & 15;
            let c0: u32 = cj2 * 2;
            let c1: u32 = c0 + 1;
            let tri: u32 = (ri * (ri + 1)) >> 1;
            var v0: f32 = 0.0; var v1: f32 = 0.0;
            if hh == 0 {
                if c0 <= ri { v0 = sT0[tri + c0]; }
                if c1 <= ri { v1 = sT0[tri + c1]; }
            } else {
                if c0 <= ri { v0 = sT1[tri + c0]; }
                if c1 <= ri { v1 = sT1[tri + c1]; }
            }
            sT_u[ri * 18 + cj2] = gpu_pack_f16(v0, v1);
        }

        var va0: f32 = 0.0; var va1: f32 = 0.0; var va2: f32 = 0.0;
        var vb0: f32 = 0.0; var vb1: f32 = 0.0; var vb2: f32 = 0.0;
        if v_ht == 1 {
            // Prior 3 tokens (13, 14, 15) are ALREADY in sK (ZERO global loads!)
            let u0: u32 = sK[13 * 64 + ((vc4 ^ 5) << 2) + vsub];
            let u1: u32 = sK[14 * 64 + ((vc4 ^ 6) << 2) + vsub];
            let u2: u32 = sK[15 * 64 + ((vc4 ^ 7) << 2) + vsub];
            va0 = gpu_unpack_bf16_lo(u0); vb0 = gpu_unpack_bf16_hi(u0);
            va1 = gpu_unpack_bf16_lo(u1); vb1 = gpu_unpack_bf16_hi(u1);
            va2 = gpu_unpack_bf16_lo(u2); vb2 = gpu_unpack_bf16_hi(u2);
        } else if c == 0 {
            va0 = Conv_st[cs_base + v_c0 * 3 + 0]; va1 = Conv_st[cs_base + v_c0 * 3 + 1]; va2 = Conv_st[cs_base + v_c0 * 3 + 2];
            vb0 = Conv_st[cs_base + v_c1 * 3 + 0]; vb1 = Conv_st[cs_base + v_c1 * 3 + 1]; vb2 = Conv_st[cs_base + v_c1 * 3 + 2];
        } else {
            let vp_u4: u32 = 512 + h * 16 + vc4;
            let vv0: UVec4 = QKVZ[(t0 - 3) * 1536 + vp_u4];
            let vv1: UVec4 = QKVZ[(t0 - 2) * 1536 + vp_u4];
            let vv2: UVec4 = QKVZ[(t0 - 1) * 1536 + vp_u4];
            let u0: u32 = if vsub == 0 { vv0.x } else if vsub == 1 { vv0.y } else if vsub == 2 { vv0.z } else { vv0.w };
            let u1: u32 = if vsub == 0 { vv1.x } else if vsub == 1 { vv1.y } else if vsub == 2 { vv1.z } else { vv1.w };
            let u2: u32 = if vsub == 0 { vv2.x } else if vsub == 1 { vv2.y } else if vsub == 2 { vv2.z } else { vv2.w };
            va0 = gpu_unpack_bf16_lo(u0); vb0 = gpu_unpack_bf16_hi(u0);
            va1 = gpu_unpack_bf16_lo(u1); vb1 = gpu_unpack_bf16_hi(u1);
            va2 = gpu_unpack_bf16_lo(u2); vb2 = gpu_unpack_bf16_hi(u2);
        }
        let wva0: f32 = Conv_w[cw_base + v_c0 * 4 + 0]; let wva1: f32 = Conv_w[cw_base + v_c0 * 4 + 1];
        let wva2: f32 = Conv_w[cw_base + v_c0 * 4 + 2]; let wva3: f32 = Conv_w[cw_base + v_c0 * 4 + 3];
        let wvb0: f32 = Conv_w[cw_base + v_c1 * 4 + 0]; let wvb1: f32 = Conv_w[cw_base + v_c1 * 4 + 1];
        let wvb2: f32 = Conv_w[cw_base + v_c1 * 4 + 2]; let wvb3: f32 = Conv_w[cw_base + v_c1 * 4 + 3];

        for p in 0..8 {
            let pu: u32 = v_ht * 8 + (p as u32);
            let r_a: u32 = pu * 2;
            let r_b: u32 = r_a + 1;
            let bt0: u32 = t0 + r_a;
            let bt1: u32 = t0 + r_b;
            var sa0: f32 = 0.0; var sa1: f32 = 0.0;
            var sb0: f32 = 0.0; var sb1: f32 = 0.0;
            let scb0: f32 = if hh == 0 { sBeta0[r_a] } else { sBeta1[r_a] };
            let scb1: f32 = if hh == 0 { sBeta0[r_b] } else { sBeta1[r_b] };
            if bt0 < n_valid {
                let u3a: u32 = sK[r_a * 64 + ((vc4 ^ (r_a & 7)) << 2) + vsub];
                let a3a: f32 = gpu_unpack_bf16_lo(u3a); let b3a: f32 = gpu_unpack_bf16_hi(u3a);
                let ra: f32 = va0 * wva0 + va1 * wva1 + va2 * wva2 + a3a * wva3; va0 = va1; va1 = va2; va2 = a3a;
                let rb: f32 = vb0 * wvb0 + vb1 * wvb1 + vb2 * wvb2 + b3a * wvb3; vb0 = vb1; vb1 = vb2; vb2 = b3a;
                sa0 = (ra / (1.0 + exp(0.0 - ra))) * scb0;
                sb0 = (rb / (1.0 + exp(0.0 - rb))) * scb0;
            }
            if bt1 < n_valid {
                let u3b: u32 = sK[r_b * 64 + ((vc4 ^ (r_b & 7)) << 2) + vsub];
                let a3b: f32 = gpu_unpack_bf16_lo(u3b); let b3b: f32 = gpu_unpack_bf16_hi(u3b);
                let ra: f32 = va0 * wva0 + va1 * wva1 + va2 * wva2 + a3b * wva3; va0 = va1; va1 = va2; va2 = a3b;
                let rb: f32 = vb0 * wvb0 + vb1 * wvb1 + vb2 * wvb2 + b3b * wvb3; vb0 = vb1; vb1 = vb2; vb2 = b3b;
                sa1 = (ra / (1.0 + exp(0.0 - ra))) * scb1;
                sb1 = (rb / (1.0 + exp(0.0 - rb))) * scb1;
            }
            let sw_p: u32 = (((pu >> 2) ^ d_sw) << 2) + (pu & 3);
            sQ[(v_cu * 2) * 16 + sw_p]     = gpu_pack_f16(sa0, sa1);
            sQ[(v_cu * 2 + 1) * 16 + sw_p] = gpu_pack_f16(sb0, sb1);
        }
        gpu_barrier();

        // After hh==0 reads sK, sK is DEAD -> async-prefetch V(h1) into sK during U(h0) GEMM!
        if hh == 0 {
            let v1_u4: u32 = 512 + h1 * 16 + qk_c4;
            for p in 0..4 {
                let rr: u32 = (p as u32) * 8 + qk_r0;
                let bt: u32 = t0 + rr;
                if bt < n_valid {
                    gpu_cp_async16(sK, rr * 64 + ((qk_c4 ^ (rr & 7)) << 2), QKVZ, bt * 1536 + v1_u4);
                }
            }
            gpu_cp_async_commit();
        }

        let ta0_0: u32 = sT_u[r0 * 18 + tid];      let ta1_0: u32 = sT_u[r1 * 18 + tid];
        let ta2_0: u32 = sT_u[r0 * 18 + tid + 4];  let ta3_0: u32 = sT_u[r1 * 18 + tid + 4];
        let ta0_1: u32 = sT_u[r0 * 18 + 8 + tid];  let ta1_1: u32 = sT_u[r1 * 18 + 8 + tid];
        let ta2_1: u32 = sT_u[r0 * 18 + 12 + tid]; let ta3_1: u32 = sT_u[r1 * 18 + 12 + tid];

        // 2x-rate HMMA.F16 U -> packed F16x2 in Wy_f32[0..1048576] (half traffic + half STGs!)
        let u_base_h: u32 = (h * 512 + t0) * 64;
        for nb in 0..4 {
            let col0: u32 = wn * 64 + (nb as u32) * 16;
            let br: u32 = qb_r0 + (nb as u32) * 16;
            let bsw: u32 = (br >> 1) & 3;
            var u0h: u32 = 0; var u1h: u32 = 0; var u2h: u32 = 0; var u3h: u32 = 0;
            var b00: u32 = 0; var b01: u32 = 0; var b10: u32 = 0; var b11: u32 = 0;
            gpu_ldmatrix_x4(b00, b01, b10, b11, sQ, br * 16 + (((0 + qb_c) ^ bsw) << 2));
            gpu_mma_f16_16x8x16_f16(u0h, u1h, ta0_0, ta1_0, ta2_0, ta3_0, b00, b01);
            gpu_mma_f16_16x8x16_f16(u2h, u3h, ta0_0, ta1_0, ta2_0, ta3_0, b10, b11);
            gpu_ldmatrix_x4(b00, b01, b10, b11, sQ, br * 16 + (((2 + qb_c) ^ bsw) << 2));
            gpu_mma_f16_16x8x16_f16(u0h, u1h, ta0_1, ta1_1, ta2_1, ta3_1, b00, b01);
            gpu_mma_f16_16x8x16_f16(u2h, u3h, ta0_1, ta1_1, ta2_1, ta3_1, b10, b11);
            let cd2: u32 = (col0 + tid * 2) >> 1;
            Wy_f32[u_base_h + r0 * 64 + cd2]     = gpu_u32_to_f32(u0h);
            Wy_f32[u_base_h + r1 * 64 + cd2]     = gpu_u32_to_f32(u1h);
            Wy_f32[u_base_h + r0 * 64 + cd2 + 4] = gpu_u32_to_f32(u2h);
            Wy_f32[u_base_h + r1 * 64 + cd2 + 4] = gpu_u32_to_f32(u3h);
        }
        if hh == 0 {
            gpu_cp_async_wait0();
            gpu_barrier();
        }
    }
}

// =========================================================================
// 20. Native Blackwell Pipelined cp.async16 + ldmatrix.x4 + HMMA.F16 GDN WY Stage 2
//     36 KB SMEM (2 blks/SM = 100% occupancy for 128 CTAs!), ONLY 3 barriers/chunk (vs 6!),
//     100% overlapped cp.async16 for W, Q_t, K_t^T, M + 2x-rate HMMA.F16 on WS & O + exact FP32 S!
//     Dispatch: (32, 4, 1), wg=(128, 1, 1)
// =========================================================================
fn basalt_cu_pf_gdn_wy_recur(
    Wy_u32: const UVec4[:],   // [851968]: W, Q_t, K_t^T, M (packed 2xF16)
    Wy_f32: const f32[:],     // [2097664]: U, gam_end
    PosBuf: const u32[:],     // [pos0, pos0 + n_valid]
    cfg: const u32[:],        // [gdn_l]
    Ssm_st: f32[:],           // [30 * 32 * 128 * 128]
    Out_tmp: distinct f32[:]  // [B * 4096]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let h: u32 = gpu_wg_x();
    let doct: u32 = gpu_wg_y(); // 0..3 (32 cols/WG!)
    let gl: u32 = cfg[0];
    let n_valid: u32 = PosBuf[1] - PosBuf[0];
    let n_chunks: u32 = (n_valid + 31) >> 5;
    if n_chunks == 0 { return; }

    let wy: u32 = lx >> 5;
    let wm: u32 = wy >> 1;
    let wn: u32 = wy & 1;
    let lane: u32 = lx & 31;
    let gid: u32 = lane >> 2;
    let tid: u32 = lane & 3;
    let even_g: bool = (gid & 1) == 0;

    var sW: u32[2048] = [0; 2048];     // [32 * 64] XOR-swizzled W (8 KB)
    var sQ: u32[2048] = [0; 2048];     // [32 * 64] XOR-swizzled Q_t (8 KB)
    var sK: u32[2048] = [0; 2048];     // [128 * 16] XOR-swizzled K_t^T (8 KB)
    var sS_col: u32[2048] = [0; 2048]; // [32 cols * 64 row-pairs] XOR-swizzled S (8 KB)
    var sD_col: u32[512] = [0; 512];   // [32 cols * 16 t-pairs] XOR-swizzled Delta (2 KB)
    var sM: u32[512] = [0; 512];       // [32 rows * 16 k-pairs] XOR-swizzled M (2 KB) -> 36 KB exact!

    let s_off: u32 = (gl * 32 + h) * 16384;
    let d_base: u32 = doct * 32;

    // Prologue: launch cp.async16 of W[0], Q_t[0], M[0] BEFORE loading Ssm_st (overlaps with Ssm_st!)
    let wq_c4: u32 = lx & 15;
    let wq_r0: u32 = lx >> 4; // 0..7
    let wq_d0: u32 = (wq_r0 + 0)  * 64 + ((wq_c4 ^ ((wq_r0 + 0)  & 7)) << 2);
    let wq_d1: u32 = (wq_r0 + 8)  * 64 + ((wq_c4 ^ ((wq_r0 + 8)  & 7)) << 2);
    let wq_d2: u32 = (wq_r0 + 16) * 64 + ((wq_c4 ^ ((wq_r0 + 16) & 7)) << 2);
    let wq_d3: u32 = (wq_r0 + 24) * 64 + ((wq_c4 ^ ((wq_r0 + 24) & 7)) << 2);

    let kt_c4: u32 = lx & 3;
    let kt_r0: u32 = lx >> 2; // 0..31
    let kt_d0: u32 = (kt_r0 + 0)  * 16 + ((kt_c4 ^ (((kt_r0 + 0)  >> 1) & 3)) << 2);
    let kt_d1: u32 = (kt_r0 + 32) * 16 + ((kt_c4 ^ (((kt_r0 + 32) >> 1) & 3)) << 2);
    let kt_d2: u32 = (kt_r0 + 64) * 16 + ((kt_c4 ^ (((kt_r0 + 64) >> 1) & 3)) << 2);
    let kt_d3: u32 = (kt_r0 + 96) * 16 + ((kt_c4 ^ (((kt_r0 + 96) >> 1) & 3)) << 2);

    let w0_v4: u32  = h * 512 * 16;
    let q0_v4: u32  = 262144 + w0_v4;
    let m0_v4: u32  = 786432 + h * 16 * 128;
    gpu_cp_async16(sW, wq_d0, Wy_u32, w0_v4 + lx);
    gpu_cp_async16(sW, wq_d1, Wy_u32, w0_v4 + 128 + lx);
    gpu_cp_async16(sW, wq_d2, Wy_u32, w0_v4 + 256 + lx);
    gpu_cp_async16(sW, wq_d3, Wy_u32, w0_v4 + 384 + lx);
    gpu_cp_async16(sQ, wq_d0, Wy_u32, q0_v4 + lx);
    gpu_cp_async16(sQ, wq_d1, Wy_u32, q0_v4 + 128 + lx);
    gpu_cp_async16(sQ, wq_d2, Wy_u32, q0_v4 + 256 + lx);
    gpu_cp_async16(sQ, wq_d3, Wy_u32, q0_v4 + 384 + lx);
    gpu_cp_async16(sM, kt_d0, Wy_u32, m0_v4 + lx);
    gpu_cp_async_commit();

    // Load S_tile[128 x 32] into 32 exact FP32 accumulator regs per thread (wy owns 32 rows!)
    let sr_base: u32 = wy * 32;
    let sr0a: u32 = sr_base + gid;      let sr0b: u32 = sr0a + 8;
    let sr1a: u32 = sr_base + 16 + gid; let sr1b: u32 = sr1a + 8;
    let sc0: u32 = tid * 2;       let sc1: u32 = sc0 + 8;
    let sc2: u32 = sc0 + 16;      let sc3: u32 = sc0 + 24;

    var s00_0: f32 = Ssm_st[s_off + sr0a * 128 + d_base + sc0];
    var s00_1: f32 = Ssm_st[s_off + sr0a * 128 + d_base + sc0 + 1];
    var s00_2: f32 = Ssm_st[s_off + sr0b * 128 + d_base + sc0];
    var s00_3: f32 = Ssm_st[s_off + sr0b * 128 + d_base + sc0 + 1];
    var s01_0: f32 = Ssm_st[s_off + sr0a * 128 + d_base + sc1];
    var s01_1: f32 = Ssm_st[s_off + sr0a * 128 + d_base + sc1 + 1];
    var s01_2: f32 = Ssm_st[s_off + sr0b * 128 + d_base + sc1];
    var s01_3: f32 = Ssm_st[s_off + sr0b * 128 + d_base + sc1 + 1];
    var s02_0: f32 = Ssm_st[s_off + sr0a * 128 + d_base + sc2];
    var s02_1: f32 = Ssm_st[s_off + sr0a * 128 + d_base + sc2 + 1];
    var s02_2: f32 = Ssm_st[s_off + sr0b * 128 + d_base + sc2];
    var s02_3: f32 = Ssm_st[s_off + sr0b * 128 + d_base + sc2 + 1];
    var s03_0: f32 = Ssm_st[s_off + sr0a * 128 + d_base + sc3];
    var s03_1: f32 = Ssm_st[s_off + sr0a * 128 + d_base + sc3 + 1];
    var s03_2: f32 = Ssm_st[s_off + sr0b * 128 + d_base + sc3];
    var s03_3: f32 = Ssm_st[s_off + sr0b * 128 + d_base + sc3 + 1];

    var s10_0: f32 = Ssm_st[s_off + sr1a * 128 + d_base + sc0];
    var s10_1: f32 = Ssm_st[s_off + sr1a * 128 + d_base + sc0 + 1];
    var s10_2: f32 = Ssm_st[s_off + sr1b * 128 + d_base + sc0];
    var s10_3: f32 = Ssm_st[s_off + sr1b * 128 + d_base + sc0 + 1];
    var s11_0: f32 = Ssm_st[s_off + sr1a * 128 + d_base + sc1];
    var s11_1: f32 = Ssm_st[s_off + sr1a * 128 + d_base + sc1 + 1];
    var s11_2: f32 = Ssm_st[s_off + sr1b * 128 + d_base + sc1];
    var s11_3: f32 = Ssm_st[s_off + sr1b * 128 + d_base + sc1 + 1];
    var s12_0: f32 = Ssm_st[s_off + sr1a * 128 + d_base + sc2];
    var s12_1: f32 = Ssm_st[s_off + sr1a * 128 + d_base + sc2 + 1];
    var s12_2: f32 = Ssm_st[s_off + sr1b * 128 + d_base + sc2];
    var s12_3: f32 = Ssm_st[s_off + sr1b * 128 + d_base + sc2 + 1];
    var s13_0: f32 = Ssm_st[s_off + sr1a * 128 + d_base + sc3];
    var s13_1: f32 = Ssm_st[s_off + sr1a * 128 + d_base + sc3 + 1];
    var s13_2: f32 = Ssm_st[s_off + sr1b * 128 + d_base + sc3];
    var s13_3: f32 = Ssm_st[s_off + sr1b * 128 + d_base + sc3 + 1];

    let rp0a: u32 = sr0a >> 1; let rp0b: u32 = rp0a + 4;
    let rp1a: u32 = sr1a >> 1; let rp1b: u32 = rp1a + 4;

    // Pack initial S -> XOR-swizzled sS_col[32 cols x 64 row-pairs]
    for blk in 0..8 {
        let bu: u32 = blk as u32;
        let v0: f32 = if bu==0 { s00_0 } else if bu==1 { s01_0 } else if bu==2 { s02_0 } else if bu==3 { s03_0 } else if bu==4 { s10_0 } else if bu==5 { s11_0 } else if bu==6 { s12_0 } else { s13_0 };
        let v1: f32 = if bu==0 { s00_1 } else if bu==1 { s01_1 } else if bu==2 { s02_1 } else if bu==3 { s03_1 } else if bu==4 { s10_1 } else if bu==5 { s11_1 } else if bu==6 { s12_1 } else { s13_1 };
        let v2: f32 = if bu==0 { s00_2 } else if bu==1 { s01_2 } else if bu==2 { s02_2 } else if bu==3 { s03_2 } else if bu==4 { s10_2 } else if bu==5 { s11_2 } else if bu==6 { s12_2 } else { s13_2 };
        let v3: f32 = if bu==0 { s00_3 } else if bu==1 { s01_3 } else if bu==2 { s02_3 } else if bu==3 { s03_3 } else if bu==4 { s10_3 } else if bu==5 { s11_3 } else if bu==6 { s12_3 } else { s13_3 };
        let p0: f32 = gpu_shfl_xor(v0, 4); let p1: f32 = gpu_shfl_xor(v1, 4);
        let p2: f32 = gpu_shfl_xor(v2, 4); let p3: f32 = gpu_shfl_xor(v3, 4);
        if even_g {
            let nb: u32 = bu & 3;
            let lc0: u32 = nb * 8 + sc0;
            let lc1: u32 = lc0 + 1;
            let rpa: u32 = if bu < 4 { rp0a } else { rp1a };
            let rpb: u32 = if bu < 4 { rp0b } else { rp1b };
            let ca: u32 = rpa >> 2; let sa: u32 = rpa & 3;
            let cb: u32 = rpb >> 2; let sb: u32 = rpb & 3;
            sS_col[lc0 * 64 + ((ca ^ (lc0 & 7)) << 2) + sa] = gpu_pack_f16(v0, p0);
            sS_col[lc1 * 64 + ((ca ^ (lc1 & 7)) << 2) + sa] = gpu_pack_f16(v1, p1);
            sS_col[lc0 * 64 + ((cb ^ (lc0 & 7)) << 2) + sb] = gpu_pack_f16(v2, p2);
            sS_col[lc1 * 64 + ((cb ^ (lc1 & 7)) << 2) + sb] = gpu_pack_f16(v3, p3);
        }
    }
    gpu_cp_async_wait0();
    gpu_barrier();

    let mr0: u32 = wm * 16 + gid;
    let mr1: u32 = mr0 + 8;
    let dp0: u32 = mr0 >> 1; let dp1: u32 = dp0 + 4;
    let oc0: u32 = wn * 16 + sc0;
    let oc1: u32 = oc0 + 8;
    let d_c0: u32 = dp0 >> 2; let d_s0: u32 = dp0 & 3;
    let d_c1: u32 = dp1 >> 2; let d_s1: u32 = dp1 & 3;
    let ds_oc0a: u32 = oc0 * 16 + ((d_c0 ^ ((oc0 >> 1) & 3)) << 2) + d_s0;
    let ds_oc0b: u32 = (oc0 + 1) * 16 + ((d_c0 ^ (((oc0 + 1) >> 1) & 3)) << 2) + d_s0;
    let ds_oc0c: u32 = oc0 * 16 + ((d_c1 ^ ((oc0 >> 1) & 3)) << 2) + d_s1;
    let ds_oc0d: u32 = (oc0 + 1) * 16 + ((d_c1 ^ (((oc0 + 1) >> 1) & 3)) << 2) + d_s1;
    let ds_oc1a: u32 = oc1 * 16 + ((d_c0 ^ ((oc1 >> 1) & 3)) << 2) + d_s0;
    let ds_oc1b: u32 = (oc1 + 1) * 16 + ((d_c0 ^ (((oc1 + 1) >> 1) & 3)) << 2) + d_s0;
    let ds_oc1c: u32 = oc1 * 16 + ((d_c1 ^ ((oc1 >> 1) & 3)) << 2) + d_s1;
    let ds_oc1d: u32 = (oc1 + 1) * 16 + ((d_c1 ^ (((oc1 + 1) >> 1) & 3)) << 2) + d_s1;

    // Precomputed ldmatrix.x4 indices (0 bank conflicts!)
    let wqa_r: u32 = wm * 16 + (lane & 15);
    let wqa_c: u32 = (lane >> 4) & 1;
    let wqa_sw: u32 = wqa_r & 7;
    let wqa_sw2: u32 = (wqa_r >> 1) & 3;
    let sb_r: u32 = wn * 16 + (lane & 7) + (((lane >> 4) & 1) << 3);
    let sb_c: u32 = (lane >> 3) & 1;
    let sb_sw: u32 = sb_r & 7;
    let sb_sw2: u32 = (sb_r >> 1) & 3;

    let ka_r0: u32 = wy * 32 + (lane & 15);
    let ka_r1: u32 = ka_r0 + 16;
    let ka_c: u32 = (lane >> 4) & 1;
    let ka_sw0: u32 = (ka_r0 >> 1) & 3;
    let ka_sw1: u32 = (ka_r1 >> 1) & 3;
    let db0_r: u32 = (lane & 7) + (((lane >> 4) & 1) << 3);
    let db1_r: u32 = db0_r + 16;
    let db_c: u32 = (lane >> 3) & 1;
    let db0_sw: u32 = (db0_r >> 1) & 3;
    let db1_sw: u32 = (db1_r >> 1) & 3;

    let oc0_h: u32 = oc0 >> 1;
    let oc1_h: u32 = oc1 >> 1;
    var c: u32 = 0;
    while c < n_chunks {
        let t0: u32 = c * 32;
        let kt_v4: u32 = 524288 + (h * 16 + c) * 512;
        let u_base_h: u32 = (h * 512 + t0) * 64 + (d_base >> 1);
        let has_next: bool = (c + 1) < n_chunks;

        // 1. Async prefetch K_t^T[c] -> sK AND hoist packed-F16 U[c] & gam_e loads BEFORE WS MMA!
        gpu_cp_async16(sK, kt_d0, Wy_u32, kt_v4 + lx);
        gpu_cp_async16(sK, kt_d1, Wy_u32, kt_v4 + 128 + lx);
        gpu_cp_async16(sK, kt_d2, Wy_u32, kt_v4 + 256 + lx);
        gpu_cp_async16(sK, kt_d3, Wy_u32, kt_v4 + 384 + lx);
        gpu_cp_async_commit();

        let u00: u32 = gpu_f32_to_u32(Wy_f32[u_base_h + mr0 * 64 + oc0_h]);
        let u01: u32 = gpu_f32_to_u32(Wy_f32[u_base_h + mr1 * 64 + oc0_h]);
        let u10: u32 = gpu_f32_to_u32(Wy_f32[u_base_h + mr0 * 64 + oc1_h]);
        let u11: u32 = gpu_f32_to_u32(Wy_f32[u_base_h + mr1 * 64 + oc1_h]);
        let gam_e: f32 = Wy_f32[2097152 + h * 16 + c];

        // 2. WS = sW @ sS_col (2x-rate HMMA.F16 + ldmatrix.x4!) -> Delta = U - WS -> sD_col
        var w0_0h: u32 = 0; var w0_1h: u32 = 0; var w1_0h: u32 = 0; var w1_1h: u32 = 0;
        for kb in 0..8 {
            let k2: u32 = (kb as u32) * 2;
            var a0: u32 = 0; var a1: u32 = 0; var a2: u32 = 0; var a3: u32 = 0;
            var b0: u32 = 0; var b1: u32 = 0; var b2: u32 = 0; var b3: u32 = 0;
            gpu_ldmatrix_x4(a0, a1, a2, a3, sW, wqa_r * 64 + (((k2 + wqa_c) ^ wqa_sw) << 2));
            gpu_ldmatrix_x4(b0, b1, b2, b3, sS_col, sb_r * 64 + (((k2 + sb_c) ^ sb_sw) << 2));
            gpu_mma_f16_16x8x16_f16(w0_0h, w0_1h, a0, a1, a2, a3, b0, b1);
            gpu_mma_f16_16x8x16_f16(w1_0h, w1_1h, a0, a1, a2, a3, b2, b3);
        }
        let d0_0: f32 = gpu_unpack_f16_lo(u00) - gpu_unpack_f16_lo(w0_0h);
        let d0_1: f32 = gpu_unpack_f16_hi(u00) - gpu_unpack_f16_hi(w0_0h);
        let d0_2: f32 = gpu_unpack_f16_lo(u01) - gpu_unpack_f16_lo(w0_1h);
        let d0_3: f32 = gpu_unpack_f16_hi(u01) - gpu_unpack_f16_hi(w0_1h);
        let d1_0: f32 = gpu_unpack_f16_lo(u10) - gpu_unpack_f16_lo(w1_0h);
        let d1_1: f32 = gpu_unpack_f16_hi(u10) - gpu_unpack_f16_hi(w1_0h);
        let d1_2: f32 = gpu_unpack_f16_lo(u11) - gpu_unpack_f16_lo(w1_1h);
        let d1_3: f32 = gpu_unpack_f16_hi(u11) - gpu_unpack_f16_hi(w1_1h);

        let q0_0: f32 = gpu_shfl_xor(d0_0, 4); let q0_1: f32 = gpu_shfl_xor(d0_1, 4);
        let q0_2: f32 = gpu_shfl_xor(d0_2, 4); let q0_3: f32 = gpu_shfl_xor(d0_3, 4);
        let q1_0: f32 = gpu_shfl_xor(d1_0, 4); let q1_1: f32 = gpu_shfl_xor(d1_1, 4);
        let q1_2: f32 = gpu_shfl_xor(d1_2, 4); let q1_3: f32 = gpu_shfl_xor(d1_3, 4);
        if even_g {
            sD_col[ds_oc0a] = gpu_pack_f16(d0_0, q0_0);
            sD_col[ds_oc0b] = gpu_pack_f16(d0_1, q0_1);
            sD_col[ds_oc0c] = gpu_pack_f16(d0_2, q0_2);
            sD_col[ds_oc0d] = gpu_pack_f16(d0_3, q0_3);
            sD_col[ds_oc1a] = gpu_pack_f16(d1_0, q1_0);
            sD_col[ds_oc1b] = gpu_pack_f16(d1_1, q1_1);
            sD_col[ds_oc1c] = gpu_pack_f16(d1_2, q1_2);
            sD_col[ds_oc1d] = gpu_pack_f16(d1_3, q1_3);
        }
        gpu_barrier(); // Barrier 1: sD_col ready; sW dead!

        // 3. Async prefetch W[c+1] -> sW (overlaps with O!)
        if has_next {
            let wn_v4: u32 = (h * 512 + t0 + 32) * 16;
            gpu_cp_async16(sW, wq_d0, Wy_u32, wn_v4 + lx);
            gpu_cp_async16(sW, wq_d1, Wy_u32, wn_v4 + 128 + lx);
            gpu_cp_async16(sW, wq_d2, Wy_u32, wn_v4 + 256 + lx);
            gpu_cp_async16(sW, wq_d3, Wy_u32, wn_v4 + 384 + lx);
            gpu_cp_async_commit();
        }

        // 4. O = sQ @ sS_col + sM @ sD_col (2x-rate HMMA.F16 + ldmatrix.x4!) -> Out_tmp
        var o0_0h: u32 = 0; var o0_1h: u32 = 0; var o1_0h: u32 = 0; var o1_1h: u32 = 0;
        for kb in 0..8 {
            let k2: u32 = (kb as u32) * 2;
            var a0: u32 = 0; var a1: u32 = 0; var a2: u32 = 0; var a3: u32 = 0;
            var b0: u32 = 0; var b1: u32 = 0; var b2: u32 = 0; var b3: u32 = 0;
            gpu_ldmatrix_x4(a0, a1, a2, a3, sQ, wqa_r * 64 + (((k2 + wqa_c) ^ wqa_sw) << 2));
            gpu_ldmatrix_x4(b0, b1, b2, b3, sS_col, sb_r * 64 + (((k2 + sb_c) ^ sb_sw) << 2));
            gpu_mma_f16_16x8x16_f16(o0_0h, o0_1h, a0, a1, a2, a3, b0, b1);
            gpu_mma_f16_16x8x16_f16(o1_0h, o1_1h, a0, a1, a2, a3, b2, b3);
        }
        for kb in 0..2 {
            let k2: u32 = (kb as u32) * 2;
            var a0: u32 = 0; var a1: u32 = 0; var a2: u32 = 0; var a3: u32 = 0;
            var b0: u32 = 0; var b1: u32 = 0; var b2: u32 = 0; var b3: u32 = 0;
            gpu_ldmatrix_x4(a0, a1, a2, a3, sM, wqa_r * 16 + (((k2 + wqa_c) ^ wqa_sw2) << 2));
            gpu_ldmatrix_x4(b0, b1, b2, b3, sD_col, sb_r * 16 + (((k2 + sb_c) ^ sb_sw2) << 2));
            gpu_mma_f16_16x8x16_f16(o0_0h, o0_1h, a0, a1, a2, a3, b0, b1);
            gpu_mma_f16_16x8x16_f16(o1_0h, o1_1h, a0, a1, a2, a3, b2, b3);
        }
        let bt0: u32 = t0 + mr0;
        let bt1: u32 = t0 + mr1;
        if bt0 < n_valid {
            let ob: u32 = (bt0 * 32 + h) * 128 + d_base;
            Out_tmp[ob + oc0] = gpu_unpack_f16_lo(o0_0h); Out_tmp[ob + oc0 + 1] = gpu_unpack_f16_hi(o0_0h);
            Out_tmp[ob + oc1] = gpu_unpack_f16_lo(o1_0h); Out_tmp[ob + oc1 + 1] = gpu_unpack_f16_hi(o1_0h);
        }
        if bt1 < n_valid {
            let ob: u32 = (bt1 * 32 + h) * 128 + d_base;
            Out_tmp[ob + oc0] = gpu_unpack_f16_lo(o0_1h); Out_tmp[ob + oc0 + 1] = gpu_unpack_f16_hi(o0_1h);
            Out_tmp[ob + oc1] = gpu_unpack_f16_lo(o1_1h); Out_tmp[ob + oc1 + 1] = gpu_unpack_f16_hi(o1_1h);
        }
        if has_next { gpu_cp_async_wait1(); } else { gpu_cp_async_wait0(); }
        gpu_barrier(); // Barrier 2: sK[c] ready; sQ, sM, sS_col dead!

        // 5. Async prefetch Q_t[c+1] -> sQ and M[c+1] -> sM (overlaps with S update!)
        if has_next {
            let qn_v4: u32 = 262144 + (h * 512 + t0 + 32) * 16;
            let mn_v4: u32 = 786432 + (h * 16 + c + 1) * 128;
            gpu_cp_async16(sQ, wq_d0, Wy_u32, qn_v4 + lx);
            gpu_cp_async16(sQ, wq_d1, Wy_u32, qn_v4 + 128 + lx);
            gpu_cp_async16(sQ, wq_d2, Wy_u32, qn_v4 + 256 + lx);
            gpu_cp_async16(sQ, wq_d3, Wy_u32, qn_v4 + 384 + lx);
            gpu_cp_async16(sM, kt_d0, Wy_u32, mn_v4 + lx);
            gpu_cp_async_commit();
        }

        // 6. Exact FP32 S = gam_e * S + sK @ sD_col (ldmatrix.x4!, gam_e already hoisted!)
        s00_0 = s00_0 * gam_e; s00_1 = s00_1 * gam_e; s00_2 = s00_2 * gam_e; s00_3 = s00_3 * gam_e;
        s01_0 = s01_0 * gam_e; s01_1 = s01_1 * gam_e; s01_2 = s01_2 * gam_e; s01_3 = s01_3 * gam_e;
        s02_0 = s02_0 * gam_e; s02_1 = s02_1 * gam_e; s02_2 = s02_2 * gam_e; s02_3 = s02_3 * gam_e;
        s03_0 = s03_0 * gam_e; s03_1 = s03_1 * gam_e; s03_2 = s03_2 * gam_e; s03_3 = s03_3 * gam_e;
        s10_0 = s10_0 * gam_e; s10_1 = s10_1 * gam_e; s10_2 = s10_2 * gam_e; s10_3 = s10_3 * gam_e;
        s11_0 = s11_0 * gam_e; s11_1 = s11_1 * gam_e; s11_2 = s11_2 * gam_e; s11_3 = s11_3 * gam_e;
        s12_0 = s12_0 * gam_e; s12_1 = s12_1 * gam_e; s12_2 = s12_2 * gam_e; s12_3 = s12_3 * gam_e;
        s13_0 = s13_0 * gam_e; s13_1 = s13_1 * gam_e; s13_2 = s13_2 * gam_e; s13_3 = s13_3 * gam_e;

        for kb in 0..2 {
            let k2: u32 = (kb as u32) * 2;
            var b0a: u32 = 0; var b0b: u32 = 0; var b1a: u32 = 0; var b1b: u32 = 0;
            var b2a: u32 = 0; var b2b: u32 = 0; var b3a: u32 = 0; var b3b: u32 = 0;
            gpu_ldmatrix_x4(b0a, b0b, b1a, b1b, sD_col, db0_r * 16 + (((k2 + db_c) ^ db0_sw) << 2));
            gpu_ldmatrix_x4(b2a, b2b, b3a, b3b, sD_col, db1_r * 16 + (((k2 + db_c) ^ db1_sw) << 2));
            var k0: u32 = 0; var k1: u32 = 0; var k2r: u32 = 0; var k3r: u32 = 0;
            gpu_ldmatrix_x4(k0, k1, k2r, k3r, sK, ka_r0 * 16 + (((k2 + ka_c) ^ ka_sw0) << 2));
            gpu_mma_f16_16x8x16(s00_0, s00_1, s00_2, s00_3, k0, k1, k2r, k3r, b0a, b0b);
            gpu_mma_f16_16x8x16(s01_0, s01_1, s01_2, s01_3, k0, k1, k2r, k3r, b1a, b1b);
            gpu_mma_f16_16x8x16(s02_0, s02_1, s02_2, s02_3, k0, k1, k2r, k3r, b2a, b2b);
            gpu_mma_f16_16x8x16(s03_0, s03_1, s03_2, s03_3, k0, k1, k2r, k3r, b3a, b3b);
            gpu_ldmatrix_x4(k0, k1, k2r, k3r, sK, ka_r1 * 16 + (((k2 + ka_c) ^ ka_sw1) << 2));
            gpu_mma_f16_16x8x16(s10_0, s10_1, s10_2, s10_3, k0, k1, k2r, k3r, b0a, b0b);
            gpu_mma_f16_16x8x16(s11_0, s11_1, s11_2, s11_3, k0, k1, k2r, k3r, b1a, b1b);
            gpu_mma_f16_16x8x16(s12_0, s12_1, s12_2, s12_3, k0, k1, k2r, k3r, b2a, b2b);
            gpu_mma_f16_16x8x16(s13_0, s13_1, s13_2, s13_3, k0, k1, k2r, k3r, b3a, b3b);
        }

        // Repack updated S -> XOR-swizzled sS_col + wait for W[c+1], Q_t[c+1], M[c+1] (1 barrier!)
        if has_next {
            for blk in 0..8 {
                let bu: u32 = blk as u32;
                let v0: f32 = if bu==0 { s00_0 } else if bu==1 { s01_0 } else if bu==2 { s02_0 } else if bu==3 { s03_0 } else if bu==4 { s10_0 } else if bu==5 { s11_0 } else if bu==6 { s12_0 } else { s13_0 };
                let v1: f32 = if bu==0 { s00_1 } else if bu==1 { s01_1 } else if bu==2 { s02_1 } else if bu==3 { s03_1 } else if bu==4 { s10_1 } else if bu==5 { s11_1 } else if bu==6 { s12_1 } else { s13_1 };
                let v2: f32 = if bu==0 { s00_2 } else if bu==1 { s01_2 } else if bu==2 { s02_2 } else if bu==3 { s03_2 } else if bu==4 { s10_2 } else if bu==5 { s11_2 } else if bu==6 { s12_2 } else { s13_2 };
                let v3: f32 = if bu==0 { s00_3 } else if bu==1 { s01_3 } else if bu==2 { s02_3 } else if bu==3 { s03_3 } else if bu==4 { s10_3 } else if bu==5 { s11_3 } else if bu==6 { s12_3 } else { s13_3 };
                let p0: f32 = gpu_shfl_xor(v0, 4); let p1: f32 = gpu_shfl_xor(v1, 4);
                let p2: f32 = gpu_shfl_xor(v2, 4); let p3: f32 = gpu_shfl_xor(v3, 4);
                if even_g {
                    let nb: u32 = bu & 3;
                    let lc0: u32 = nb * 8 + sc0;
                    let lc1: u32 = lc0 + 1;
                    let rpa: u32 = if bu < 4 { rp0a } else { rp1a };
                    let rpb: u32 = if bu < 4 { rp0b } else { rp1b };
                    let ca: u32 = rpa >> 2; let sa: u32 = rpa & 3;
                    let cb: u32 = rpb >> 2; let sb: u32 = rpb & 3;
                    sS_col[lc0 * 64 + ((ca ^ (lc0 & 7)) << 2) + sa] = gpu_pack_f16(v0, p0);
                    sS_col[lc1 * 64 + ((ca ^ (lc1 & 7)) << 2) + sa] = gpu_pack_f16(v1, p1);
                    sS_col[lc0 * 64 + ((cb ^ (lc0 & 7)) << 2) + sb] = gpu_pack_f16(v2, p2);
                    sS_col[lc1 * 64 + ((cb ^ (lc1 & 7)) << 2) + sb] = gpu_pack_f16(v3, p3);
                }
            }
            gpu_cp_async_wait0();
            gpu_barrier(); // Barrier 3: sS_col, sW[c+1], sQ[c+1], sM[c+1] ALL ready; sK & sD_col dead!
        }
        c = c + 1;
    }

    // Store final FP32 S_tile back to global Ssm_st ONCE!
    Ssm_st[s_off + sr0a * 128 + d_base + sc0]     = s00_0; Ssm_st[s_off + sr0a * 128 + d_base + sc0 + 1] = s00_1;
    Ssm_st[s_off + sr0b * 128 + d_base + sc0]     = s00_2; Ssm_st[s_off + sr0b * 128 + d_base + sc0 + 1] = s00_3;
    Ssm_st[s_off + sr0a * 128 + d_base + sc1]     = s01_0; Ssm_st[s_off + sr0a * 128 + d_base + sc1 + 1] = s01_1;
    Ssm_st[s_off + sr0b * 128 + d_base + sc1]     = s01_2; Ssm_st[s_off + sr0b * 128 + d_base + sc1 + 1] = s01_3;
    Ssm_st[s_off + sr0a * 128 + d_base + sc2]     = s02_0; Ssm_st[s_off + sr0a * 128 + d_base + sc2 + 1] = s02_1;
    Ssm_st[s_off + sr0b * 128 + d_base + sc2]     = s02_2; Ssm_st[s_off + sr0b * 128 + d_base + sc2 + 1] = s02_3;
    Ssm_st[s_off + sr0a * 128 + d_base + sc3]     = s03_0; Ssm_st[s_off + sr0a * 128 + d_base + sc3 + 1] = s03_1;
    Ssm_st[s_off + sr0b * 128 + d_base + sc3]     = s03_2; Ssm_st[s_off + sr0b * 128 + d_base + sc3 + 1] = s03_3;
    Ssm_st[s_off + sr1a * 128 + d_base + sc0]     = s10_0; Ssm_st[s_off + sr1a * 128 + d_base + sc0 + 1] = s10_1;
    Ssm_st[s_off + sr1b * 128 + d_base + sc0]     = s10_2; Ssm_st[s_off + sr1b * 128 + d_base + sc0 + 1] = s10_3;
    Ssm_st[s_off + sr1a * 128 + d_base + sc1]     = s11_0; Ssm_st[s_off + sr1a * 128 + d_base + sc1 + 1] = s11_1;
    Ssm_st[s_off + sr1b * 128 + d_base + sc1]     = s11_2; Ssm_st[s_off + sr1b * 128 + d_base + sc1 + 1] = s11_3;
    Ssm_st[s_off + sr1a * 128 + d_base + sc2]     = s12_0; Ssm_st[s_off + sr1a * 128 + d_base + sc2 + 1] = s12_1;
    Ssm_st[s_off + sr1b * 128 + d_base + sc2]     = s12_2; Ssm_st[s_off + sr1b * 128 + d_base + sc2 + 1] = s12_3;
    Ssm_st[s_off + sr1a * 128 + d_base + sc3]     = s13_0; Ssm_st[s_off + sr1a * 128 + d_base + sc3 + 1] = s13_1;
    Ssm_st[s_off + sr1b * 128 + d_base + sc3]     = s13_2; Ssm_st[s_off + sr1b * 128 + d_base + sc3 + 1] = s13_3;
}

// =========================================================================
// 21. Native Blackwell mma.sync.m16n8k32.s8 Q8_0 GEMM (with optional accumulate!)
//     Used for zero-bounce DFlash-2 prefill fc (5 taps x 2048->2048) & 5L k/v (2048->256)!
//     BM=64, BN=64, BK=32 (1 Q8_0 block/step), wg=128 (4 warps, 4.25 KB SMEM, 0 spills!)
//     Dispatch: (N / 64, (M + 63) / 64, 1)
// =========================================================================
fn basalt_cu_pf_gemm_q8_0(
    X_q8: const UVec4[:],    // [M * 128] (K=2048 -> 64 Q8_0 blocks x 2 UVec4)
    X_sc: const f32[:],      // [M]
    W_q8: const UVec4[:],    // [N * row_kblk_stride * 2]
    W_sc: const u32[:],      // [N * (row_kblk_stride / 2)] packed 2xF16 scales
    cfg: const u32[:],       // [M, N, row_kblk_stride, kblk_off, w_v4_base, s_u32_base, acc_mode, 0]
    Y: distinct f32[:]       // [M * N]
) {
    gpu_workgroup(128, 1, 1);
    let lx: u32 = gpu_lx();
    let M: u32 = cfg[0];
    let N: u32 = cfg[1];
    let rk_str: u32 = cfg[2];
    let kb_off: u32 = cfg[3];
    let w_v4_base: u32 = cfg[4];
    let s_u32_base: u32 = cfg[5];
    let acc_mode: u32 = cfg[6];

    let n0: u32 = gpu_wg_x() * 64;
    let m0: u32 = gpu_wg_y() * 64;
    if m0 >= M || n0 >= N { return; }

    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;
    let gid: u32 = lane >> 2;
    let tid: u32 = lane & 3;

    var sX: u32[512] = [0; 512];  // 64 x 8 u32
    var sW: u32[512] = [0; 512];  // 64 x 8 u32
    var sWs: f32[64] = [0.0; 64]; // 64 N-scales for current Q8_0 block

    var c0_0: f32 = 0.0; var c0_1: f32 = 0.0; var c0_2: f32 = 0.0; var c0_3: f32 = 0.0;
    var c1_0: f32 = 0.0; var c1_1: f32 = 0.0; var c1_2: f32 = 0.0; var c1_3: f32 = 0.0;
    var c2_0: f32 = 0.0; var c2_1: f32 = 0.0; var c2_2: f32 = 0.0; var c2_3: f32 = 0.0;
    var c3_0: f32 = 0.0; var c3_1: f32 = 0.0; var c3_2: f32 = 0.0; var c3_3: f32 = 0.0;
    var c4_0: f32 = 0.0; var c4_1: f32 = 0.0; var c4_2: f32 = 0.0; var c4_3: f32 = 0.0;
    var c5_0: f32 = 0.0; var c5_1: f32 = 0.0; var c5_2: f32 = 0.0; var c5_3: f32 = 0.0;
    var c6_0: f32 = 0.0; var c6_1: f32 = 0.0; var c6_2: f32 = 0.0; var c6_3: f32 = 0.0;
    var c7_0: f32 = 0.0; var c7_1: f32 = 0.0; var c7_2: f32 = 0.0; var c7_3: f32 = 0.0;

    let lr: u32 = lx >> 1; // 0..63
    let lc: u32 = lx & 1;  // 0..1 (2 UVec4 = 8 u32 = 32 i8 per Q8_0 block!)
    let xm_ok: bool = (m0 + lr) < M;
    let x_row_v4: u32 = (m0 + lr) * 128;
    let w_row_v4: u32 = w_v4_base + (n0 + lr) * (rk_str * 2) + kb_off * 2;
    let s_row_u32: u32 = s_u32_base + (n0 + lx) * (rk_str >> 1);
    let sd_off: u32 = lr * 8 + lc * 4;
    let ar0: u32 = (wy * 16 + gid) * 8;
    let ar1: u32 = ar0 + 64;

    for kb in 0..64 {
        let kbu: u32 = kb as u32;
        if xm_ok {
            let vx: UVec4 = X_q8[x_row_v4 + kbu * 2 + lc];
            sX[sd_off] = vx.x; sX[sd_off + 1] = vx.y; sX[sd_off + 2] = vx.z; sX[sd_off + 3] = vx.w;
        } else {
            sX[sd_off] = 0; sX[sd_off + 1] = 0; sX[sd_off + 2] = 0; sX[sd_off + 3] = 0;
        }
        let vw: UVec4 = W_q8[w_row_v4 + kbu * 2 + lc];
        sW[sd_off] = vw.x; sW[sd_off + 1] = vw.y; sW[sd_off + 2] = vw.z; sW[sd_off + 3] = vw.w;
        if lx < 64 {
            let gk: u32 = kb_off + kbu;
            let sp: u32 = W_sc[s_row_u32 + (gk >> 1)];
            sWs[lx] = if (gk & 1) == 0 { gpu_unpack_f16_lo(sp) } else { gpu_unpack_f16_hi(sp) };
        }
        gpu_barrier();

        let a0: u32 = sX[ar0 + tid];     let a1: u32 = sX[ar1 + tid];
        let a2: u32 = sX[ar0 + 4 + tid]; let a3: u32 = sX[ar1 + 4 + tid];
        var d0: i32 = 0; var d1: i32 = 0; var d2: i32 = 0; var d3: i32 = 0;
        var ws0: f32 = 0.0; var ws1: f32 = 0.0;

        d0 = 0; d1 = 0; d2 = 0; d3 = 0;
        gpu_mma_i8_16x8x32(d0, d1, d2, d3, a0, a1, a2, a3, sW[(0 + gid)*8 + tid], sW[(0 + gid)*8 + 4 + tid]);
        ws0 = sWs[0 + tid * 2]; ws1 = sWs[1 + tid * 2];
        c0_0 = c0_0 + (d0 as f32) * ws0; c0_1 = c0_1 + (d1 as f32) * ws1; c0_2 = c0_2 + (d2 as f32) * ws0; c0_3 = c0_3 + (d3 as f32) * ws1;

        d0 = 0; d1 = 0; d2 = 0; d3 = 0;
        gpu_mma_i8_16x8x32(d0, d1, d2, d3, a0, a1, a2, a3, sW[(8 + gid)*8 + tid], sW[(8 + gid)*8 + 4 + tid]);
        ws0 = sWs[8 + tid * 2]; ws1 = sWs[9 + tid * 2];
        c1_0 = c1_0 + (d0 as f32) * ws0; c1_1 = c1_1 + (d1 as f32) * ws1; c1_2 = c1_2 + (d2 as f32) * ws0; c1_3 = c1_3 + (d3 as f32) * ws1;

        d0 = 0; d1 = 0; d2 = 0; d3 = 0;
        gpu_mma_i8_16x8x32(d0, d1, d2, d3, a0, a1, a2, a3, sW[(16 + gid)*8 + tid], sW[(16 + gid)*8 + 4 + tid]);
        ws0 = sWs[16 + tid * 2]; ws1 = sWs[17 + tid * 2];
        c2_0 = c2_0 + (d0 as f32) * ws0; c2_1 = c2_1 + (d1 as f32) * ws1; c2_2 = c2_2 + (d2 as f32) * ws0; c2_3 = c2_3 + (d3 as f32) * ws1;

        d0 = 0; d1 = 0; d2 = 0; d3 = 0;
        gpu_mma_i8_16x8x32(d0, d1, d2, d3, a0, a1, a2, a3, sW[(24 + gid)*8 + tid], sW[(24 + gid)*8 + 4 + tid]);
        ws0 = sWs[24 + tid * 2]; ws1 = sWs[25 + tid * 2];
        c3_0 = c3_0 + (d0 as f32) * ws0; c3_1 = c3_1 + (d1 as f32) * ws1; c3_2 = c3_2 + (d2 as f32) * ws0; c3_3 = c3_3 + (d3 as f32) * ws1;

        d0 = 0; d1 = 0; d2 = 0; d3 = 0;
        gpu_mma_i8_16x8x32(d0, d1, d2, d3, a0, a1, a2, a3, sW[(32 + gid)*8 + tid], sW[(32 + gid)*8 + 4 + tid]);
        ws0 = sWs[32 + tid * 2]; ws1 = sWs[33 + tid * 2];
        c4_0 = c4_0 + (d0 as f32) * ws0; c4_1 = c4_1 + (d1 as f32) * ws1; c4_2 = c4_2 + (d2 as f32) * ws0; c4_3 = c4_3 + (d3 as f32) * ws1;

        d0 = 0; d1 = 0; d2 = 0; d3 = 0;
        gpu_mma_i8_16x8x32(d0, d1, d2, d3, a0, a1, a2, a3, sW[(40 + gid)*8 + tid], sW[(40 + gid)*8 + 4 + tid]);
        ws0 = sWs[40 + tid * 2]; ws1 = sWs[41 + tid * 2];
        c5_0 = c5_0 + (d0 as f32) * ws0; c5_1 = c5_1 + (d1 as f32) * ws1; c5_2 = c5_2 + (d2 as f32) * ws0; c5_3 = c5_3 + (d3 as f32) * ws1;

        d0 = 0; d1 = 0; d2 = 0; d3 = 0;
        gpu_mma_i8_16x8x32(d0, d1, d2, d3, a0, a1, a2, a3, sW[(48 + gid)*8 + tid], sW[(48 + gid)*8 + 4 + tid]);
        ws0 = sWs[48 + tid * 2]; ws1 = sWs[49 + tid * 2];
        c6_0 = c6_0 + (d0 as f32) * ws0; c6_1 = c6_1 + (d1 as f32) * ws1; c6_2 = c6_2 + (d2 as f32) * ws0; c6_3 = c6_3 + (d3 as f32) * ws1;

        d0 = 0; d1 = 0; d2 = 0; d3 = 0;
        gpu_mma_i8_16x8x32(d0, d1, d2, d3, a0, a1, a2, a3, sW[(56 + gid)*8 + tid], sW[(56 + gid)*8 + 4 + tid]);
        ws0 = sWs[56 + tid * 2]; ws1 = sWs[57 + tid * 2];
        c7_0 = c7_0 + (d0 as f32) * ws0; c7_1 = c7_1 + (d1 as f32) * ws1; c7_2 = c7_2 + (d2 as f32) * ws0; c7_3 = c7_3 + (d3 as f32) * ws1;

        gpu_barrier();
    }

    let r0: u32 = m0 + wy * 16 + gid;
    let r1: u32 = r0 + 8;
    let cb: u32 = n0 + tid * 2;
    if r0 < M {
        let xs: f32 = X_sc[r0];
        let yb: u32 = r0 * N + cb;
        if acc_mode != 0 {
            Y[yb + 0]  = Y[yb + 0]  + c0_0 * xs; Y[yb + 1]  = Y[yb + 1]  + c0_1 * xs;
            Y[yb + 8]  = Y[yb + 8]  + c1_0 * xs; Y[yb + 9]  = Y[yb + 9]  + c1_1 * xs;
            Y[yb + 16] = Y[yb + 16] + c2_0 * xs; Y[yb + 17] = Y[yb + 17] + c2_1 * xs;
            Y[yb + 24] = Y[yb + 24] + c3_0 * xs; Y[yb + 25] = Y[yb + 25] + c3_1 * xs;
            Y[yb + 32] = Y[yb + 32] + c4_0 * xs; Y[yb + 33] = Y[yb + 33] + c4_1 * xs;
            Y[yb + 40] = Y[yb + 40] + c5_0 * xs; Y[yb + 41] = Y[yb + 41] + c5_1 * xs;
            Y[yb + 48] = Y[yb + 48] + c6_0 * xs; Y[yb + 49] = Y[yb + 49] + c6_1 * xs;
            Y[yb + 56] = Y[yb + 56] + c7_0 * xs; Y[yb + 57] = Y[yb + 57] + c7_1 * xs;
        } else {
            Y[yb + 0]  = c0_0 * xs; Y[yb + 1]  = c0_1 * xs;
            Y[yb + 8]  = c1_0 * xs; Y[yb + 9]  = c1_1 * xs;
            Y[yb + 16] = c2_0 * xs; Y[yb + 17] = c2_1 * xs;
            Y[yb + 24] = c3_0 * xs; Y[yb + 25] = c3_1 * xs;
            Y[yb + 32] = c4_0 * xs; Y[yb + 33] = c4_1 * xs;
            Y[yb + 40] = c5_0 * xs; Y[yb + 41] = c5_1 * xs;
            Y[yb + 48] = c6_0 * xs; Y[yb + 49] = c6_1 * xs;
            Y[yb + 56] = c7_0 * xs; Y[yb + 57] = c7_1 * xs;
        }
    }
    if r1 < M {
        let xs: f32 = X_sc[r1];
        let yb: u32 = r1 * N + cb;
        if acc_mode != 0 {
            Y[yb + 0]  = Y[yb + 0]  + c0_2 * xs; Y[yb + 1]  = Y[yb + 1]  + c0_3 * xs;
            Y[yb + 8]  = Y[yb + 8]  + c1_2 * xs; Y[yb + 9]  = Y[yb + 9]  + c1_3 * xs;
            Y[yb + 16] = Y[yb + 16] + c2_2 * xs; Y[yb + 17] = Y[yb + 17] + c2_3 * xs;
            Y[yb + 24] = Y[yb + 24] + c3_2 * xs; Y[yb + 25] = Y[yb + 25] + c3_3 * xs;
            Y[yb + 32] = Y[yb + 32] + c4_2 * xs; Y[yb + 33] = Y[yb + 33] + c4_3 * xs;
            Y[yb + 40] = Y[yb + 40] + c5_2 * xs; Y[yb + 41] = Y[yb + 41] + c5_3 * xs;
            Y[yb + 48] = Y[yb + 48] + c6_2 * xs; Y[yb + 49] = Y[yb + 49] + c6_3 * xs;
            Y[yb + 56] = Y[yb + 56] + c7_2 * xs; Y[yb + 57] = Y[yb + 57] + c7_3 * xs;
        } else {
            Y[yb + 0]  = c0_2 * xs; Y[yb + 1]  = c0_3 * xs;
            Y[yb + 8]  = c1_2 * xs; Y[yb + 9]  = c1_3 * xs;
            Y[yb + 16] = c2_2 * xs; Y[yb + 17] = c2_3 * xs;
            Y[yb + 24] = c3_2 * xs; Y[yb + 25] = c3_3 * xs;
            Y[yb + 32] = c4_2 * xs; Y[yb + 33] = c4_3 * xs;
            Y[yb + 40] = c5_2 * xs; Y[yb + 41] = c5_3 * xs;
            Y[yb + 48] = c6_2 * xs; Y[yb + 49] = c6_3 * xs;
            Y[yb + 56] = c7_2 * xs; Y[yb + 57] = c7_3 * xs;
        }
    }
}

// =========================================================================
// 22. Fused GDN Per-Head RMSNorm x SiLU(BF16 Z) + Per-Token INT8 Quant + Conv4 Tail Commit!
//     Replaces BOTH `basalt_gdn_norm_f32_b64` AND `basalt_cu_pf_quant_tok(K=4096)`!
//     Eliminates 100% of b_mid_f32_4k (67 MB/chunk -> 16.4 GB DRAM!) & reads BF16 Z from L2!
//     1 WG (256 threads = 8 warps) = 1 token (4 heads/warp, 0 barriers for RMSNorm, 1 barrier for max!)
//     Dispatch: (1, n_valid, 1), wg=(256, 1, 1)
// =========================================================================
fn basalt_cu_pf_gdn_norm_bf16_q8(
    Out_tmp: const Vec4[:],    // [B * 1024] (32 heads x 128 f32)
    QKVZ: const u32[:],        // [B * 6144] packed BF16x2
    Ssm_params: const Vec4[:], // [30 * 48] (192 f32 -> norm_w at +16..+47)
    PosBuf: const u32[:],      // [pos0, pos0 + n_valid]
    cfg: const u32[:],         // [gdn_l]
    Out_q8: distinct u32[:],   // [B * 1024] packed 4x i8
    Out_sc: distinct f32[:],   // [B]
    Conv_st: f32[:]            // [30 * 3 * 8192]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let b: u32 = gpu_wg_y();
    let n_valid: u32 = PosBuf[1] - PosBuf[0];
    if b >= n_valid { return; }
    let gl: u32 = cfg[0];
    let wy: u32 = lx >> 5;   // 0..7 -> 4 heads per warp!
    let lane: u32 = lx & 31; // 0..31 -> 4 floats/lane = 128 dims/head!

    var sMax: f32[8] = [0.0; 8];
    let nw: Vec4 = Ssm_params[gl * 48 + 16 + lane];

    var v00: f32 = 0.0; var v01: f32 = 0.0; var v02: f32 = 0.0; var v03: f32 = 0.0;
    var v10: f32 = 0.0; var v11: f32 = 0.0; var v12: f32 = 0.0; var v13: f32 = 0.0;
    var v20: f32 = 0.0; var v21: f32 = 0.0; var v22: f32 = 0.0; var v23: f32 = 0.0;
    var v30: f32 = 0.0; var v31: f32 = 0.0; var v32: f32 = 0.0; var v33: f32 = 0.0;
    var am: f32 = 0.0;
    let zb: u32 = b * 6144 + 4096;
    let ob: u32 = b * 1024;

    for hh in 0..4 {
        let h: u32 = wy * 4 + (hh as u32);
        let x: Vec4 = Out_tmp[ob + h * 32 + lane];
        let sq: f32 = gpu_subgroup_add(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w);
        let inv: f32 = 1.0 / sqrt(llama_rmsnorm_denom(sq * 0.0078125, 0.000001));
        let zu0: u32 = QKVZ[zb + h * 64 + lane * 2];
        let zu1: u32 = QKVZ[zb + h * 64 + lane * 2 + 1];
        let r0: f32 = x.x * inv * nw.x / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(zu0)));
        let r1: f32 = x.y * inv * nw.y / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(zu0)));
        let r2: f32 = x.z * inv * nw.z / (1.0 + exp(0.0 - gpu_unpack_bf16_lo(zu1)));
        let r3: f32 = x.w * inv * nw.w / (1.0 + exp(0.0 - gpu_unpack_bf16_hi(zu1)));
        let a0: f32 = abs(r0); if a0 > am { am = a0; }
        let a1: f32 = abs(r1); if a1 > am { am = a1; }
        let a2: f32 = abs(r2); if a2 > am { am = a2; }
        let a3: f32 = abs(r3); if a3 > am { am = a3; }
        if hh == 0 { v00 = r0; v01 = r1; v02 = r2; v03 = r3; }
        else if hh == 1 { v10 = r0; v11 = r1; v12 = r2; v13 = r3; }
        else if hh == 2 { v20 = r0; v21 = r1; v22 = r2; v23 = r3; }
        else { v30 = r0; v31 = r1; v32 = r2; v33 = r3; }
    }

    am = gpu_subgroup_max(am);
    if lane == 0 { sMax[wy] = am; }
    gpu_barrier();
    var gmax: f32 = sMax[0];
    if sMax[1] > gmax { gmax = sMax[1]; }
    if sMax[2] > gmax { gmax = sMax[2]; }
    if sMax[3] > gmax { gmax = sMax[3]; }
    if sMax[4] > gmax { gmax = sMax[4]; }
    if sMax[5] > gmax { gmax = sMax[5]; }
    if sMax[6] > gmax { gmax = sMax[6]; }
    if sMax[7] > gmax { gmax = sMax[7]; }
    if lx == 0 { Out_sc[b] = gmax * 0.00787401575; }
    let inv_d: f32 = if gmax > 1.0e-12 { 127.0 / gmax } else { 0.0 };

    for hh in 0..4 {
        let h: u32 = wy * 4 + (hh as u32);
        let r0: f32 = if hh == 0 { v00 } else if hh == 1 { v10 } else if hh == 2 { v20 } else { v30 };
        let r1: f32 = if hh == 0 { v01 } else if hh == 1 { v11 } else if hh == 2 { v21 } else { v31 };
        let r2: f32 = if hh == 0 { v02 } else if hh == 1 { v12 } else if hh == 2 { v22 } else { v32 };
        let r3: f32 = if hh == 0 { v03 } else if hh == 1 { v13 } else if hh == 2 { v23 } else { v33 };
        var q0: i32 = floor(r0 * inv_d + 0.5) as i32; if q0 > 127 { q0 = 127; } if q0 < -127 { q0 = -127; }
        var q1: i32 = floor(r1 * inv_d + 0.5) as i32; if q1 > 127 { q1 = 127; } if q1 < -127 { q1 = -127; }
        var q2: i32 = floor(r2 * inv_d + 0.5) as i32; if q2 > 127 { q2 = 127; } if q2 < -127 { q2 = -127; }
        var q3: i32 = floor(r3 * inv_d + 0.5) as i32; if q3 > 127 { q3 = 127; } if q3 < -127 { q3 = -127; }
        Out_q8[ob + h * 32 + lane] = ((q0 & 255) as u32) | (((q1 & 255) as u32) << 8) | (((q2 & 255) as u32) << 16) | (((q3 & 255) as u32) << 24);
    }

    if b == n_valid - 1 {
        let cs_base: u32 = gl * 24576;
        for k in 0..16 {
            let cu: u32 = (k as u32) * 256 + lx; // 0..4095 -> channels cu*2 and cu*2+1!
            let c0: u32 = cu * 2;
            let c1: u32 = c0 + 1;
            if n_valid >= 3 {
                let u0: u32 = QKVZ[(n_valid - 3) * 6144 + cu];
                let u1: u32 = QKVZ[(n_valid - 2) * 6144 + cu];
                let u2: u32 = QKVZ[(n_valid - 1) * 6144 + cu];
                Conv_st[cs_base + c0 * 3 + 0] = gpu_unpack_bf16_lo(u0);
                Conv_st[cs_base + c0 * 3 + 1] = gpu_unpack_bf16_lo(u1);
                Conv_st[cs_base + c0 * 3 + 2] = gpu_unpack_bf16_lo(u2);
                Conv_st[cs_base + c1 * 3 + 0] = gpu_unpack_bf16_hi(u0);
                Conv_st[cs_base + c1 * 3 + 1] = gpu_unpack_bf16_hi(u1);
                Conv_st[cs_base + c1 * 3 + 2] = gpu_unpack_bf16_hi(u2);
            } else if n_valid == 2 {
                let u0: u32 = QKVZ[0 * 6144 + cu];
                let u1: u32 = QKVZ[1 * 6144 + cu];
                Conv_st[cs_base + c0 * 3 + 0] = Conv_st[cs_base + c0 * 3 + 2];
                Conv_st[cs_base + c0 * 3 + 1] = gpu_unpack_bf16_lo(u0);
                Conv_st[cs_base + c0 * 3 + 2] = gpu_unpack_bf16_lo(u1);
                Conv_st[cs_base + c1 * 3 + 0] = Conv_st[cs_base + c1 * 3 + 2];
                Conv_st[cs_base + c1 * 3 + 1] = gpu_unpack_bf16_hi(u0);
                Conv_st[cs_base + c1 * 3 + 2] = gpu_unpack_bf16_hi(u1);
            } else {
                let u0: u32 = QKVZ[0 * 6144 + cu];
                Conv_st[cs_base + c0 * 3 + 0] = Conv_st[cs_base + c0 * 3 + 1];
                Conv_st[cs_base + c0 * 3 + 1] = Conv_st[cs_base + c0 * 3 + 2];
                Conv_st[cs_base + c0 * 3 + 2] = gpu_unpack_bf16_lo(u0);
                Conv_st[cs_base + c1 * 3 + 0] = Conv_st[cs_base + c1 * 3 + 1];
                Conv_st[cs_base + c1 * 3 + 1] = Conv_st[cs_base + c1 * 3 + 2];
                Conv_st[cs_base + c1 * 3 + 2] = gpu_unpack_bf16_hi(u0);
            }
        }
    }
}

// =========================================================================
// 23. 4-Stream Parallel 2-Barrier HC Combine + RMSNorm + INT8 Quant (`basalt_cu_pf_hc_cn_only`)
//     Decoupled from 64 KB Inj_w (cuts 85.3 GB L2 traffic -> runs at 830 GB/s GDDR7 floor!).
//     256 threads = 4 streams x 64 threads/stream (2 warps/stream), ONLY 2 barriers total!
//     Dispatch: (1, n_tok, 1), wg=(256, 1, 1)
// =========================================================================
fn basalt_cu_pf_hc_cn_only(
    Blk_or_Emb: const Vec4[:], // [B_blk * 512]
    Inj_in: const f32[:],      // [B_inj * 4]
    Norm_w: const Vec4[:],     // [81 * 2048]
    cfg: const u32[:],         // [n_tok, res_off, blk_off, inj_in_off, norm_off_f32, mode, 0, 0]
    Res_hc: distinct UVec4[:], // [B_big * 1024] (BF16x2 packed)
    Out_q8: distinct u32[:],   // [B_sub * 2048] (packed 4x i8)
    Out_sc: distinct f32[:]    // [B_sub]
) {
    gpu_workgroup(256, 1, 1);
    let lx: u32 = gpu_lx();
    let b: u32 = gpu_wg_y();
    if b >= cfg[0] { return; }
    let res_tok: u32 = cfg[1] + b;
    let blk_tok: u32 = cfg[2] + b;
    let iin_tok: u32 = cfg[3] + b;
    let n_off4: u32 = cfg[4] >> 2;
    let mode: u32 = cfg[5];

    let s: u32 = lx >> 6;        // 0..3 stream
    let sl: u32 = lx & 63;       // 0..63 within stream (4 UVec4 = 32 floats/thread)
    let sw: u32 = (lx >> 5) & 1; // 0..1 warp within stream
    let lane: u32 = lx & 31;
    let wy: u32 = lx >> 5;

    var sSq: f32[8] = [0.0; 8];
    var sMax: f32[8] = [0.0; 8];

    let rbase: u32 = res_tok * 1024 + s * 256;
    let bbase: u32 = (if mode == 0 { b } else { blk_tok }) * 512;
    let inj: f32 = if mode == 2 || mode == 3 { 2.0 / (1.0 + exp(0.0 - Inj_in[iin_tok * 4 + s])) } else { 0.0 };

    var rv0: UVec4 = UVec4(0,0,0,0); var rv1: UVec4 = UVec4(0,0,0,0);
    var rv2: UVec4 = UVec4(0,0,0,0); var rv3: UVec4 = UVec4(0,0,0,0);
    var sq: f32 = 0.0;

    for k in 0..4 {
        let idx: u32 = (k as u32) * 64 + sl;
        var x0: f32 = 0.0; var x1: f32 = 0.0; var x2: f32 = 0.0; var x3: f32 = 0.0;
        var x4: f32 = 0.0; var x5: f32 = 0.0; var x6: f32 = 0.0; var x7: f32 = 0.0;
        var nr: UVec4 = UVec4(0,0,0,0);
        if mode == 0 {
            let b0: Vec4 = gpu_ldcs_vec4(Blk_or_Emb, bbase + idx * 2);
            let b1: Vec4 = gpu_ldcs_vec4(Blk_or_Emb, bbase + idx * 2 + 1);
            x0 = b0.x; x1 = b0.y; x2 = b0.z; x3 = b0.w;
            x4 = b1.x; x5 = b1.y; x6 = b1.z; x7 = b1.w;
            nr = UVec4(gpu_pack_bf16(x0, x1), gpu_pack_bf16(x2, x3), gpu_pack_bf16(x4, x5), gpu_pack_bf16(x6, x7));
            gpu_stcs_uvec4(Res_hc, rbase + idx, nr);
        } else if mode == 1 {
            nr = gpu_ldcs_uvec4(Res_hc, rbase + idx);
            x0 = gpu_unpack_bf16_lo(nr.x); x1 = gpu_unpack_bf16_hi(nr.x);
            x2 = gpu_unpack_bf16_lo(nr.y); x3 = gpu_unpack_bf16_hi(nr.y);
            x4 = gpu_unpack_bf16_lo(nr.z); x5 = gpu_unpack_bf16_hi(nr.z);
            x6 = gpu_unpack_bf16_lo(nr.w); x7 = gpu_unpack_bf16_hi(nr.w);
        } else {
            let b0: Vec4 = gpu_ldcs_vec4(Blk_or_Emb, bbase + idx * 2);
            let b1: Vec4 = gpu_ldcs_vec4(Blk_or_Emb, bbase + idx * 2 + 1);
            let r: UVec4 = gpu_ldcs_uvec4(Res_hc, rbase + idx);
            x0 = gpu_unpack_bf16_lo(r.x) + b0.x * inj; x1 = gpu_unpack_bf16_hi(r.x) + b0.y * inj;
            x2 = gpu_unpack_bf16_lo(r.y) + b0.z * inj; x3 = gpu_unpack_bf16_hi(r.y) + b0.w * inj;
            x4 = gpu_unpack_bf16_lo(r.z) + b1.x * inj; x5 = gpu_unpack_bf16_hi(r.z) + b1.y * inj;
            x6 = gpu_unpack_bf16_lo(r.w) + b1.z * inj; x7 = gpu_unpack_bf16_hi(r.w) + b1.w * inj;
            nr = UVec4(gpu_pack_bf16(x0, x1), gpu_pack_bf16(x2, x3), gpu_pack_bf16(x4, x5), gpu_pack_bf16(x6, x7));
            gpu_stcs_uvec4(Res_hc, rbase + idx, nr);
        }
        if mode != 3 {
            sq = sq + x0*x0 + x1*x1 + x2*x2 + x3*x3 + x4*x4 + x5*x5 + x6*x6 + x7*x7;
            if k == 0 { rv0 = nr; } else if k == 1 { rv1 = nr; } else if k == 2 { rv2 = nr; } else { rv3 = nr; }
        }
    }
    if mode == 3 { return; }

    sq = gpu_subgroup_add(sq);
    if lane == 0 { sSq[s * 2 + sw] = sq; }
    gpu_barrier();
    let inv: f32 = 1.0 / sqrt(llama_rmsnorm_denom((sSq[s * 2] + sSq[s * 2 + 1]) * 0.00048828125, 0.000001));

    var am: f32 = 0.0;
    for k in 0..4 {
        let idx: u32 = (k as u32) * 64 + sl;
        let nr: UVec4 = if k == 0 { rv0 } else if k == 1 { rv1 } else if k == 2 { rv2 } else { rv3 };
        let nw0: Vec4 = Norm_w[n_off4 + s * 512 + idx * 2];
        let nw1: Vec4 = Norm_w[n_off4 + s * 512 + idx * 2 + 1];
        let v0: f32 = gpu_unpack_bf16_lo(nr.x) * inv * nw0.x; let v1: f32 = gpu_unpack_bf16_hi(nr.x) * inv * nw0.y;
        let v2: f32 = gpu_unpack_bf16_lo(nr.y) * inv * nw0.z; let v3: f32 = gpu_unpack_bf16_hi(nr.y) * inv * nw0.w;
        let v4: f32 = gpu_unpack_bf16_lo(nr.z) * inv * nw1.x; let v5: f32 = gpu_unpack_bf16_hi(nr.z) * inv * nw1.y;
        let v6: f32 = gpu_unpack_bf16_lo(nr.w) * inv * nw1.z; let v7: f32 = gpu_unpack_bf16_hi(nr.w) * inv * nw1.w;
        let a0: f32 = abs(v0); if a0 > am { am = a0; } let a1: f32 = abs(v1); if a1 > am { am = a1; }
        let a2: f32 = abs(v2); if a2 > am { am = a2; } let a3: f32 = abs(v3); if a3 > am { am = a3; }
        let a4: f32 = abs(v4); if a4 > am { am = a4; } let a5: f32 = abs(v5); if a5 > am { am = a5; }
        let a6: f32 = abs(v6); if a6 > am { am = a6; } let a7: f32 = abs(v7); if a7 > am { am = a7; }
        let hp: UVec4 = UVec4(gpu_pack_bf16(v0, v1), gpu_pack_bf16(v2, v3), gpu_pack_bf16(v4, v5), gpu_pack_bf16(v6, v7));
        if k == 0 { rv0 = hp; } else if k == 1 { rv1 = hp; } else if k == 2 { rv2 = hp; } else { rv3 = hp; }
    }

    am = gpu_subgroup_max(am);
    if lane == 0 { sMax[wy] = am; }
    gpu_barrier();
    var gmax: f32 = sMax[0];
    if sMax[1] > gmax { gmax = sMax[1]; } if sMax[2] > gmax { gmax = sMax[2]; }
    if sMax[3] > gmax { gmax = sMax[3]; } if sMax[4] > gmax { gmax = sMax[4]; }
    if sMax[5] > gmax { gmax = sMax[5]; } if sMax[6] > gmax { gmax = sMax[6]; }
    if sMax[7] > gmax { gmax = sMax[7]; }
    if lx == 0 { Out_sc[b] = gmax * 0.00787401575; }
    let inv_d: f32 = if gmax > 1.0e-12 { 127.0 / gmax } else { 0.0 };

    let qbase: u32 = b * 2048 + s * 512;
    for k in 0..4 {
        let idx: u32 = (k as u32) * 64 + sl;
        let hp: UVec4 = if k == 0 { rv0 } else if k == 1 { rv1 } else if k == 2 { rv2 } else { rv3 };
        var q0: i32 = floor(gpu_unpack_bf16_lo(hp.x) * inv_d + 0.5) as i32; if q0 > 127 { q0 = 127; } if q0 < -127 { q0 = -127; }
        var q1: i32 = floor(gpu_unpack_bf16_hi(hp.x) * inv_d + 0.5) as i32; if q1 > 127 { q1 = 127; } if q1 < -127 { q1 = -127; }
        var q2: i32 = floor(gpu_unpack_bf16_lo(hp.y) * inv_d + 0.5) as i32; if q2 > 127 { q2 = 127; } if q2 < -127 { q2 = -127; }
        var q3: i32 = floor(gpu_unpack_bf16_hi(hp.y) * inv_d + 0.5) as i32; if q3 > 127 { q3 = 127; } if q3 < -127 { q3 = -127; }
        var q4: i32 = floor(gpu_unpack_bf16_lo(hp.z) * inv_d + 0.5) as i32; if q4 > 127 { q4 = 127; } if q4 < -127 { q4 = -127; }
        var q5: i32 = floor(gpu_unpack_bf16_hi(hp.z) * inv_d + 0.5) as i32; if q5 > 127 { q5 = 127; } if q5 < -127 { q5 = -127; }
        var q6: i32 = floor(gpu_unpack_bf16_lo(hp.w) * inv_d + 0.5) as i32; if q6 > 127 { q6 = 127; } if q6 < -127 { q6 = -127; }
        var q7: i32 = floor(gpu_unpack_bf16_hi(hp.w) * inv_d + 0.5) as i32; if q7 > 127 { q7 = 127; } if q7 < -127 { q7 = -127; }
        Out_q8[qbase + idx * 2]     = ((q0 & 255) as u32) | (((q1 & 255) as u32) << 8) | (((q2 & 255) as u32) << 16) | (((q3 & 255) as u32) << 24);
        Out_q8[qbase + idx * 2 + 1] = ((q4 & 255) as u32) | (((q5 & 255) as u32) << 8) | (((q6 & 255) as u32) << 16) | (((q7 & 255) as u32) << 24);
    }
}

fn pf_dot4_i8_f16(q: u32, w0: u32, w1: u32) -> f32 {
    let b0: f32 = ((((q & 255) as i32) << 24) >> 24) as f32;
    let b1: f32 = (((((q >> 8) & 255) as i32) << 24) >> 24) as f32;
    let b2: f32 = (((((q >> 16) & 255) as i32) << 24) >> 24) as f32;
    let b3: f32 = (((((q >> 24) & 255) as i32) << 24) >> 24) as f32;
    return b0 * gpu_unpack_f16_lo(w0) + b1 * gpu_unpack_f16_hi(w0) + b2 * gpu_unpack_f16_lo(w1) + b3 * gpu_unpack_f16_hi(w1);
}

fn pf_dot16_i8_f16(q: UVec4, wa: UVec4, wb: UVec4) -> f32 {
    return pf_dot4_i8_f16(q.x, wa.x, wa.y) + pf_dot4_i8_f16(q.y, wa.z, wa.w) + pf_dot4_i8_f16(q.z, wb.x, wb.y) + pf_dot4_i8_f16(q.w, wb.z, wb.w);
}

// =========================================================================
// 24. Decoupled L2-Hot HC Injection GEMV (`basalt_cu_pf_hc_inj_only`)
//     8 tokens/WG x 256 threads: loads 64 KB Inj_w ONCE per 8 tokens (8x less L2!)
//     and reads Out_q8 ONCE from L2 for all 4 rows (~3 ms total across all 80 calls!).
//     Dispatch: (1, (n_tok + 7) / 8, 1), wg=(256, 1, 1)
// =========================================================================
fn basalt_cu_pf_hc_inj_only(
    Out_q8: const UVec4[:],    // [B_sub * 512] (each UVec4 = 16 i8)
    Out_sc: const f32[:],      // [B_sub]
    Inj_w: const UVec4[:],     // [80 * 4 * 1024] (each UVec4 = 8 f16)
    cfg: const u32[:],         // [n_tok, iw_off_v4, inj_out_off, 0]
    Inj_out: distinct f32[:]   // [B_out * 4]
) {
    gpu_workgroup(256, 1, 1);
    let t0: u32 = gpu_wg_y() * 8;
    let n_tok: u32 = cfg[0];
    if t0 >= n_tok { return; }
    let iw_off: u32 = cfg[1];
    let io_off: u32 = cfg[2];
    let lx: u32 = gpu_lx();
    let wy: u32 = lx >> 5;
    let lane: u32 = lx & 31;

    var a00: f32 = 0.0; var a01: f32 = 0.0; var a02: f32 = 0.0; var a03: f32 = 0.0;
    var a10: f32 = 0.0; var a11: f32 = 0.0; var a12: f32 = 0.0; var a13: f32 = 0.0;
    var a20: f32 = 0.0; var a21: f32 = 0.0; var a22: f32 = 0.0; var a23: f32 = 0.0;
    var a30: f32 = 0.0; var a31: f32 = 0.0; var a32: f32 = 0.0; var a33: f32 = 0.0;
    var a40: f32 = 0.0; var a41: f32 = 0.0; var a42: f32 = 0.0; var a43: f32 = 0.0;
    var a50: f32 = 0.0; var a51: f32 = 0.0; var a52: f32 = 0.0; var a53: f32 = 0.0;
    var a60: f32 = 0.0; var a61: f32 = 0.0; var a62: f32 = 0.0; var a63: f32 = 0.0;
    var a70: f32 = 0.0; var a71: f32 = 0.0; var a72: f32 = 0.0; var a73: f32 = 0.0;

    for k in 0..2 {
        let ci: u32 = (k as u32) * 256 + lx;
        let w0a: UVec4 = Inj_w[iw_off + 0    + ci * 2]; let w0b: UVec4 = Inj_w[iw_off + 0    + ci * 2 + 1];
        let w1a: UVec4 = Inj_w[iw_off + 1024 + ci * 2]; let w1b: UVec4 = Inj_w[iw_off + 1024 + ci * 2 + 1];
        let w2a: UVec4 = Inj_w[iw_off + 2048 + ci * 2]; let w2b: UVec4 = Inj_w[iw_off + 2048 + ci * 2 + 1];
        let w3a: UVec4 = Inj_w[iw_off + 3072 + ci * 2]; let w3b: UVec4 = Inj_w[iw_off + 3072 + ci * 2 + 1];
        if t0 + 0 < n_tok {
            let q: UVec4 = Out_q8[(t0 + 0) * 512 + ci];
            a00 = a00 + pf_dot16_i8_f16(q, w0a, w0b); a01 = a01 + pf_dot16_i8_f16(q, w1a, w1b);
            a02 = a02 + pf_dot16_i8_f16(q, w2a, w2b); a03 = a03 + pf_dot16_i8_f16(q, w3a, w3b);
        }
        if t0 + 1 < n_tok {
            let q: UVec4 = Out_q8[(t0 + 1) * 512 + ci];
            a10 = a10 + pf_dot16_i8_f16(q, w0a, w0b); a11 = a11 + pf_dot16_i8_f16(q, w1a, w1b);
            a12 = a12 + pf_dot16_i8_f16(q, w2a, w2b); a13 = a13 + pf_dot16_i8_f16(q, w3a, w3b);
        }
        if t0 + 2 < n_tok {
            let q: UVec4 = Out_q8[(t0 + 2) * 512 + ci];
            a20 = a20 + pf_dot16_i8_f16(q, w0a, w0b); a21 = a21 + pf_dot16_i8_f16(q, w1a, w1b);
            a22 = a22 + pf_dot16_i8_f16(q, w2a, w2b); a23 = a23 + pf_dot16_i8_f16(q, w3a, w3b);
        }
        if t0 + 3 < n_tok {
            let q: UVec4 = Out_q8[(t0 + 3) * 512 + ci];
            a30 = a30 + pf_dot16_i8_f16(q, w0a, w0b); a31 = a31 + pf_dot16_i8_f16(q, w1a, w1b);
            a32 = a32 + pf_dot16_i8_f16(q, w2a, w2b); a33 = a33 + pf_dot16_i8_f16(q, w3a, w3b);
        }
        if t0 + 4 < n_tok {
            let q: UVec4 = Out_q8[(t0 + 4) * 512 + ci];
            a40 = a40 + pf_dot16_i8_f16(q, w0a, w0b); a41 = a41 + pf_dot16_i8_f16(q, w1a, w1b);
            a42 = a42 + pf_dot16_i8_f16(q, w2a, w2b); a43 = a43 + pf_dot16_i8_f16(q, w3a, w3b);
        }
        if t0 + 5 < n_tok {
            let q: UVec4 = Out_q8[(t0 + 5) * 512 + ci];
            a50 = a50 + pf_dot16_i8_f16(q, w0a, w0b); a51 = a51 + pf_dot16_i8_f16(q, w1a, w1b);
            a52 = a52 + pf_dot16_i8_f16(q, w2a, w2b); a53 = a53 + pf_dot16_i8_f16(q, w3a, w3b);
        }
        if t0 + 6 < n_tok {
            let q: UVec4 = Out_q8[(t0 + 6) * 512 + ci];
            a60 = a60 + pf_dot16_i8_f16(q, w0a, w0b); a61 = a61 + pf_dot16_i8_f16(q, w1a, w1b);
            a62 = a62 + pf_dot16_i8_f16(q, w2a, w2b); a63 = a63 + pf_dot16_i8_f16(q, w3a, w3b);
        }
        if t0 + 7 < n_tok {
            let q: UVec4 = Out_q8[(t0 + 7) * 512 + ci];
            a70 = a70 + pf_dot16_i8_f16(q, w0a, w0b); a71 = a71 + pf_dot16_i8_f16(q, w1a, w1b);
            a72 = a72 + pf_dot16_i8_f16(q, w2a, w2b); a73 = a73 + pf_dot16_i8_f16(q, w3a, w3b);
        }
    }

    var sS: f32[256] = [0.0; 256]; // [8 tok x 4 row x 8 warp]
    a00 = gpu_subgroup_add(a00); a01 = gpu_subgroup_add(a01); a02 = gpu_subgroup_add(a02); a03 = gpu_subgroup_add(a03);
    a10 = gpu_subgroup_add(a10); a11 = gpu_subgroup_add(a11); a12 = gpu_subgroup_add(a12); a13 = gpu_subgroup_add(a13);
    a20 = gpu_subgroup_add(a20); a21 = gpu_subgroup_add(a21); a22 = gpu_subgroup_add(a22); a23 = gpu_subgroup_add(a23);
    a30 = gpu_subgroup_add(a30); a31 = gpu_subgroup_add(a31); a32 = gpu_subgroup_add(a32); a33 = gpu_subgroup_add(a33);
    a40 = gpu_subgroup_add(a40); a41 = gpu_subgroup_add(a41); a42 = gpu_subgroup_add(a42); a43 = gpu_subgroup_add(a43);
    a50 = gpu_subgroup_add(a50); a51 = gpu_subgroup_add(a51); a52 = gpu_subgroup_add(a52); a53 = gpu_subgroup_add(a53);
    a60 = gpu_subgroup_add(a60); a61 = gpu_subgroup_add(a61); a62 = gpu_subgroup_add(a62); a63 = gpu_subgroup_add(a63);
    a70 = gpu_subgroup_add(a70); a71 = gpu_subgroup_add(a71); a72 = gpu_subgroup_add(a72); a73 = gpu_subgroup_add(a73);
    if lane == 0 {
        sS[0*32 + 0*8 + wy] = a00; sS[0*32 + 1*8 + wy] = a01; sS[0*32 + 2*8 + wy] = a02; sS[0*32 + 3*8 + wy] = a03;
        sS[1*32 + 0*8 + wy] = a10; sS[1*32 + 1*8 + wy] = a11; sS[1*32 + 2*8 + wy] = a12; sS[1*32 + 3*8 + wy] = a13;
        sS[2*32 + 0*8 + wy] = a20; sS[2*32 + 1*8 + wy] = a21; sS[2*32 + 2*8 + wy] = a22; sS[2*32 + 3*8 + wy] = a23;
        sS[3*32 + 0*8 + wy] = a30; sS[3*32 + 1*8 + wy] = a31; sS[3*32 + 2*8 + wy] = a32; sS[3*32 + 3*8 + wy] = a33;
        sS[4*32 + 0*8 + wy] = a40; sS[4*32 + 1*8 + wy] = a41; sS[4*32 + 2*8 + wy] = a42; sS[4*32 + 3*8 + wy] = a43;
        sS[5*32 + 0*8 + wy] = a50; sS[5*32 + 1*8 + wy] = a51; sS[5*32 + 2*8 + wy] = a52; sS[5*32 + 3*8 + wy] = a53;
        sS[6*32 + 0*8 + wy] = a60; sS[6*32 + 1*8 + wy] = a61; sS[6*32 + 2*8 + wy] = a62; sS[6*32 + 3*8 + wy] = a63;
        sS[7*32 + 0*8 + wy] = a70; sS[7*32 + 1*8 + wy] = a71; sS[7*32 + 2*8 + wy] = a72; sS[7*32 + 3*8 + wy] = a73;
    }
    gpu_barrier();
    if lx < 32 {
        let tt: u32 = lx >> 2;
        let rr: u32 = lx & 3;
        if t0 + tt < n_tok {
            let rb: u32 = tt * 32 + rr * 8;
            let sum: f32 = sS[rb]+sS[rb+1]+sS[rb+2]+sS[rb+3]+sS[rb+4]+sS[rb+5]+sS[rb+6]+sS[rb+7];
            Inj_out[(io_off + t0 + tt) * 4 + rr] = sum * Out_sc[t0 + tt] * 0.25;
        }
    }
}

// =========================================================================
// 25. Fast Q8_0 KV Cache -> Head-Major INT8 K_i8/V_i8 Converter (`basalt_cu_pf_q8_to_kvi8`)
//     Unlocks 488-TOP/s INT8 FlashAttention-2 for multi-chunk 32K+ prefill (pos0 > 0)!
//     Converts [0..n_pos) (64-aligned) from K_cache/V_cache in ~0.04 ms/QSA layer!
//     Dispatch: (2, n_pos, 1), wg=(128, 1, 1)
// =========================================================================
fn basalt_cu_pf_q8_to_kvi8(
    K_cache: const u32[:],    // [10 * max_seq * 136]
    V_cache: const u32[:],    // [10 * max_seq * 136]
    cfg: const u32[:],        // [al, max_seq, n_pos, n_blk64, V by block]
    K_i8: distinct u32[:],    // [2 * n_blk64 * 4160]
    V_i8: distinct u32[:]     // [2 * n_blk64 * 4160]
) {
    gpu_workgroup(128, 1, 1);
    let d2: u32 = gpu_lx();
    let kvh: u32 = gpu_wg_x();
    let pos: u32 = gpu_wg_y();
    let al: u32 = cfg[0];
    let max_seq: u32 = cfg[1];
    let n_pos: u32 = cfg[2];
    let n_blk64: u32 = cfg[3];
    if pos >= n_pos { return; }

    let blk64: u32 = pos >> 6;
    if blk64 >= n_blk64 { return; }
    let t64: u32 = pos & 63;
    let kv_base: u32 = (kvh * n_blk64 + blk64) * 4160;
    let half: u32 = d2 >> 6;
    let dl: u32 = (d2 & 63) * 2;
    // V word order: tile slots {2t, 2t+1, 8+2t, 9+2t} (dense flash), or 4 adjacent cells per block (cfg[4] = 1, sparse flash)
    let by_blk: bool = cfg[4] != 0;
    let is_v_own: bool = if by_blk { (t64 & 3) == 0 } else { ((t64 & 15) < 8) && ((t64 & 1) == 0) };
    let kw: u32 = ((t64 >> 4) << 2) + ((t64 & 7) >> 1);
    let v_i0: u32 = kv_base + half * 2048 + (if by_blk { (t64 >> 2) * 128 + dl } else { dl * 16 + kw });
    let v_i1: u32 = v_i0 + (if by_blk { 1 } else { 16 });
    let v_o2: u32 = if by_blk { 2 } else { 8 };
    let v_o3: u32 = v_o2 + 1;

    let lane: u32 = d2 & 31;
    let wy: u32 = d2 >> 5;
    let g: u32 = d2 >> 4;
    let g_odd: bool = (g & 1) != 0;
    let w_off: u32 = d2 >> 1;
    let sh: u32 = (d2 & 1) * 16;

    var sSc: f32[16] = [0.0; 16];

    let hb: u32 = (al * max_seq + pos) * 136 + kvh * 68;
    let ksw: u32 = K_cache[hb + 64 + (g >> 1)];
    let ks_g: f32 = if g_odd { gpu_unpack_f16_hi(ksw) } else { gpu_unpack_f16_lo(ksw) };
    let ku: u32 = K_cache[hb + w_off];
    let kb0: u32 = (ku >> sh) & 255;
    let kb1: u32 = (ku >> (sh + 8)) & 255;
    let kx0: f32 = ((if kb0 >= 128 { (kb0 as i32) - 256 } else { kb0 as i32 }) as f32) * ks_g;
    let kx1: f32 = ((if kb1 >= 128 { (kb1 as i32) - 256 } else { kb1 as i32 }) as f32) * ks_g;

    let vsw0: u32 = V_cache[hb + 64 + (g >> 1)];
    let vs0_g: f32 = if g_odd { gpu_unpack_f16_hi(vsw0) } else { gpu_unpack_f16_lo(vsw0) };
    let vu0: u32 = V_cache[hb + w_off];
    let vb0a: u32 = (vu0 >> sh) & 255;
    let vb0b: u32 = (vu0 >> (sh + 8)) & 255;
    let vx0: f32 = ((if vb0a >= 128 { (vb0a as i32) - 256 } else { vb0a as i32 }) as f32) * vs0_g;
    let vx1: f32 = ((if vb0b >= 128 { (vb0b as i32) - 256 } else { vb0b as i32 }) as f32) * vs0_g;

    var ka_l: f32 = abs(kx0); let ka_h: f32 = abs(kx1); if ka_h > ka_l { ka_l = ka_h; }
    let kwm: f32 = gpu_subgroup_max(ka_l);
    var va_l: f32 = abs(vx0); let va_h: f32 = abs(vx1); if va_h > va_l { va_l = va_h; }
    let vwm: f32 = gpu_subgroup_max(va_l);
    if lane == 0 { sSc[wy] = kwm; sSc[4 + wy] = vwm; }
    gpu_barrier();
    var kam256: f32 = sSc[0];
    if sSc[1] > kam256 { kam256 = sSc[1]; }
    if sSc[2] > kam256 { kam256 = sSc[2]; }
    if sSc[3] > kam256 { kam256 = sSc[3]; }
    var vam256: f32 = sSc[4];
    if sSc[5] > vam256 { vam256 = sSc[5]; }
    if sSc[6] > vam256 { vam256 = sSc[6]; }
    if sSc[7] > vam256 { vam256 = sSc[7]; }

    let kinv256: f32 = if kam256 > 1.0e-12 { 127.0 / kam256 } else { 0.0 };
    var kq0: i32 = floor(kx0 * kinv256 + 0.5) as i32; if kq0 > 127 { kq0 = 127; } if kq0 < -127 { kq0 = -127; }
    var kq1: i32 = floor(kx1 * kinv256 + 0.5) as i32; if kq1 > 127 { kq1 = 127; } if kq1 < -127 { kq1 = -127; }
    let klo16: u32 = ((kq0 & 255) as u32) | (((kq1 & 255) as u32) << 8);
    let khi16: u32 = gpu_shfl_xor(klo16, 1);
    if (d2 & 1) == 0 {
        K_i8[kv_base + half * 2048 + t64 * 32 + ((d2 & 63) >> 1)] = klo16 | (khi16 << 16);
    }
    if d2 == 0 {
        K_i8[kv_base + 4096 + t64] = gpu_f32_to_u32(kam256 * 0.00787401575);
        V_i8[kv_base + 4096 + t64] = gpu_f32_to_u32(vam256 * 0.00787401575);
    }
    gpu_barrier();

    if is_v_own {
        let vinv0: f32 = if vam256 > 1.0e-12 { 127.0 / vam256 } else { 0.0 };
        let hb1: u32 = hb + 136;
        let hb8: u32 = hb + v_o2 * 136;
        let hb9: u32 = hb + v_o3 * 136;
        let vsw1: u32 = V_cache[hb1 + 64 + (g >> 1)];
        let vs1_g: f32 = if g_odd { gpu_unpack_f16_hi(vsw1) } else { gpu_unpack_f16_lo(vsw1) };
        let vu1: u32 = V_cache[hb1 + w_off];
        let b1a: u32 = (vu1 >> sh) & 255; let b1b: u32 = (vu1 >> (sh + 8)) & 255;
        let v1a: f32 = ((if b1a >= 128 { (b1a as i32) - 256 } else { b1a as i32 }) as f32) * vs1_g;
        let v1b: f32 = ((if b1b >= 128 { (b1b as i32) - 256 } else { b1b as i32 }) as f32) * vs1_g;

        let vsw8: u32 = V_cache[hb8 + 64 + (g >> 1)];
        let vs8_g: f32 = if g_odd { gpu_unpack_f16_hi(vsw8) } else { gpu_unpack_f16_lo(vsw8) };
        let vu8: u32 = V_cache[hb8 + w_off];
        let b8a: u32 = (vu8 >> sh) & 255; let b8b: u32 = (vu8 >> (sh + 8)) & 255;
        let v8a: f32 = ((if b8a >= 128 { (b8a as i32) - 256 } else { b8a as i32 }) as f32) * vs8_g;
        let v8b: f32 = ((if b8b >= 128 { (b8b as i32) - 256 } else { b8b as i32 }) as f32) * vs8_g;

        let vsw9: u32 = V_cache[hb9 + 64 + (g >> 1)];
        let vs9_g: f32 = if g_odd { gpu_unpack_f16_hi(vsw9) } else { gpu_unpack_f16_lo(vsw9) };
        let vu9: u32 = V_cache[hb9 + w_off];
        let b9a: u32 = (vu9 >> sh) & 255; let b9b: u32 = (vu9 >> (sh + 8)) & 255;
        let v9a: f32 = ((if b9a >= 128 { (b9a as i32) - 256 } else { b9a as i32 }) as f32) * vs9_g;
        let v9b: f32 = ((if b9b >= 128 { (b9b as i32) - 256 } else { b9b as i32 }) as f32) * vs9_g;

        var m1: f32 = abs(v1a); let m1b: f32 = abs(v1b); if m1b > m1 { m1 = m1b; }
        var m8: f32 = abs(v8a); let m8b: f32 = abs(v8b); if m8b > m8 { m8 = m8b; }
        var m9: f32 = abs(v9a); let m9b: f32 = abs(v9b); if m9b > m9 { m9 = m9b; }
        let wm1: f32 = gpu_subgroup_max(m1);
        let wm8: f32 = gpu_subgroup_max(m8);
        let wm9: f32 = gpu_subgroup_max(m9);
        if lane == 0 { sSc[wy] = wm1; sSc[4 + wy] = wm8; sSc[8 + wy] = wm9; }
        gpu_barrier();
        var am1: f32 = sSc[0]; if sSc[1] > am1 { am1 = sSc[1]; } if sSc[2] > am1 { am1 = sSc[2]; } if sSc[3] > am1 { am1 = sSc[3]; }
        var am8: f32 = sSc[4]; if sSc[5] > am8 { am8 = sSc[5]; } if sSc[6] > am8 { am8 = sSc[6]; } if sSc[7] > am8 { am8 = sSc[7]; }
        var am9: f32 = sSc[8]; if sSc[9] > am9 { am9 = sSc[9]; } if sSc[10] > am9 { am9 = sSc[10]; } if sSc[11] > am9 { am9 = sSc[11]; }
        let vinv1: f32 = if am1 > 1.0e-12 { 127.0 / am1 } else { 0.0 };
        let vinv8: f32 = if am8 > 1.0e-12 { 127.0 / am8 } else { 0.0 };
        let vinv9: f32 = if am9 > 1.0e-12 { 127.0 / am9 } else { 0.0 };

        var q0a: i32 = floor(vx0 * vinv0 + 0.5) as i32; if q0a > 127 { q0a = 127; } if q0a < -127 { q0a = -127; }
        var q1a: i32 = floor(v1a * vinv1 + 0.5) as i32; if q1a > 127 { q1a = 127; } if q1a < -127 { q1a = -127; }
        var q8a: i32 = floor(v8a * vinv8 + 0.5) as i32; if q8a > 127 { q8a = 127; } if q8a < -127 { q8a = -127; }
        var q9a: i32 = floor(v9a * vinv9 + 0.5) as i32; if q9a > 127 { q9a = 127; } if q9a < -127 { q9a = -127; }
        var q0b: i32 = floor(vx1 * vinv0 + 0.5) as i32; if q0b > 127 { q0b = 127; } if q0b < -127 { q0b = -127; }
        var q1b: i32 = floor(v1b * vinv1 + 0.5) as i32; if q1b > 127 { q1b = 127; } if q1b < -127 { q1b = -127; }
        var q8b: i32 = floor(v8b * vinv8 + 0.5) as i32; if q8b > 127 { q8b = 127; } if q8b < -127 { q8b = -127; }
        var q9b: i32 = floor(v9b * vinv9 + 0.5) as i32; if q9b > 127 { q9b = 127; } if q9b < -127 { q9b = -127; }

        let pev: u32 = ((q0a & 255) as u32) | (((q1a & 255) as u32) << 8) | (((q8a & 255) as u32) << 16) | (((q9a & 255) as u32) << 24);
        let pod: u32 = ((q0b & 255) as u32) | (((q1b & 255) as u32) << 8) | (((q8b & 255) as u32) << 16) | (((q9b & 255) as u32) << 24);
        V_i8[v_i0] = pev;
        V_i8[v_i1] = pod;
    }
}
