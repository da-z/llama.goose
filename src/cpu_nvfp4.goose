// llama.goose: Pure-Goose Multi-Core AVX-512 / NEON NVFP4 MoE CPU Engine!
//
// Zero extern C/C++ intrinsics, zero CUDA, zero gathers, zero inner-loop bounds checks.
// Decodes `.basalt` NVFP4 super-blocks (9 u32s = 1x UE4M3 scale word + 8x E2M1 nibble words
// = 64 weights) directly in 512-bit AVX-512 / 128-bit NEON vector registers using a
// 32-bit packed magnitude table `0xC8643210` (2x E2M1 magnitudes: 0,1,2,3,4,6,8,12) +
// branchless sign-mask, folding the 0.5 factor into `ue4m3_half_lut[256]`.
//
// Matmul kernels are leaf functions (no `exp()` calls inside dot-product loops) so
// Clang keeps all ZMM accumulators in registers with zero spills and zero `vzeroupper`.

import std;
import math;

fn cpu_build_ue4m3_half_lut(lut: f32[256]&) {
    for b in 0..256 {
        let v = b & 127;
        if v == 127 {
            lut[b] = 0.0;
        } else {
            let e = v >> 3;
            let m = v & 7;
            if e == 0 {
                lut[b] = (m * 0.001953125) * 0.5;
            } else {
                lut[b] = (1.0 + m * 0.125) * (pow(2.0, (e - 7) as f64) as f32) * 0.5;
            }
        }
    }
}

fn cpu_u32_to_f32(u: u32) -> f32 {
    let sign: f64 = if (u >> 31) != 0 { -1.0 } else { 1.0 };
    let exp = ((u >> 23) & 255) as i64;
    let mant = (u & 8388607) as i64;
    if exp == 0 {
        if mant == 0 { return 0.0; }
        return (sign * (mant / 8388608.0) * pow(2.0, -126.0)) as f32;
    }
    if exp == 255 { return 0.0; }
    return (sign * (1.0 + mant / 8388608.0) * pow(2.0, (exp - 127) as f64)) as f32;
}

// Power-of-2 tree reduction -> 6 AVX-512 instructions instead of 45 scalar shuffles!
inline fn hsum16(a: f32[16]) -> f32 {
    let b0 = a[0] + a[8];  let b1 = a[1] + a[9];  let b2 = a[2] + a[10]; let b3 = a[3] + a[11];
    let b4 = a[4] + a[12]; let b5 = a[5] + a[13]; let b6 = a[6] + a[14]; let b7 = a[7] + a[15];
    let c0 = b0 + b4; let c1 = b1 + b5; let c2 = b2 + b6; let c3 = b3 + b7;
    return (c0 + c2) + (c1 + c3);
}

inline fn load_f32x16(buf: const f32[:], off: i64) -> f32[16] {
    return [
        buf[off +  0], buf[off +  1], buf[off +  2], buf[off +  3],
        buf[off +  4], buf[off +  5], buf[off +  6], buf[off +  7],
        buf[off +  8], buf[off +  9], buf[off + 10], buf[off + 11],
        buf[off + 12], buf[off + 13], buf[off + 14], buf[off + 15]
    ];
}

// Branchless, gather-free NVFP4 x16 decoder using 32-bit packed table `0xC8643210`
// (2x E2M1 magnitudes: 0, 1, 2, 3, 4, 6, 8, 12). Caller passes `sc_half = ue4m3 * 0.5`.
inline fn decode_nvfp4x16_reg(q0: u32, q1: u32, sc_half: f32) -> f32[16] {
    let nib: u32[16] = [
        q0 & 15,         (q0 >> 8) & 15,  (q0 >> 16) & 15, (q0 >> 24) & 15,
        q1 & 15,         (q1 >> 8) & 15,  (q1 >> 16) & 15, (q1 >> 24) & 15,
        (q0 >> 4) & 15,  (q0 >> 12) & 15, (q0 >> 20) & 15, (q0 >> 28) & 15,
        (q1 >> 4) & 15,  (q1 >> 12) & 15, (q1 >> 20) & 15, (q1 >> 28) & 15
    ];
    var w: f32[16] = [0.0; 16];
    simd for i in 0..16 {
        let nb: u32 = nib[i];
        let sh: u32 = (nb & 7) << 2;
        let mag: i32 = (((0xC8643210 as u32) >> sh) & 15) as i32;
        let sm: i32 = -((nb >> 3) as i32);
        let sv: i32 = (mag ^ sm) - sm;
        w[i] = sv * sc_half;
    }
    return w;
}

// Leaf GEMV (T=1, 4 rows unrolled): Y[r] = dot(W[r], X) * scale
//   n_rows must be a multiple of 4; n_sb = K / 64; row_u32 = n_sb * 9
inline fn cpu_nvfp4_mat_t1(
    exp_u32: const u32[:], wbase: i64, n_rows: i64, n_sb: i64,
    x: const f32[:], scale: f32,
    lut: const f32[256],
    y: distinct f32[:]
) {
    let row_u32 = n_sb * 9;
    let K = n_sb * 64;
    assert(n_rows >= 0 && (n_rows & 3) == 0 && n_sb >= 0);
    assert(wbase >= 0 && wbase + n_rows * row_u32 <= exp_u32.len);
    assert(K <= x.len && n_rows <= y.len);
    let x0 = x[0 .. K];
    let n_g = n_rows >> 2;
    for rg in 0..n_g {
        let r = rg * 4;
        let b0 = wbase + r * row_u32;
        let w0_r = exp_u32[b0 .. b0 + row_u32];
        let w1_r = exp_u32[b0 + row_u32 .. b0 + 2 * row_u32];
        let w2_r = exp_u32[b0 + 2 * row_u32 .. b0 + 3 * row_u32];
        let w3_r = exp_u32[b0 + 3 * row_u32 .. b0 + 4 * row_u32];
        var a0: f32[16] = [0.0; 16];
        var a1: f32[16] = [0.0; 16];
        var a2: f32[16] = [0.0; 16];
        var a3: f32[16] = [0.0; 16];
        for sb in 0..n_sb {
            let off = sb * 9;
            let d0 = w0_r[off];
            let d1 = w1_r[off];
            let d2 = w2_r[off];
            let d3 = w3_r[off];
            let ksb = sb * 64;
            for sub in 0..4 {
                let sh = (sub * 8) as u32;
                let so = off + 1 + sub * 2;
                let xv = load_f32x16(x0, ksb + sub * 16);
                a0 = a0 + decode_nvfp4x16_reg(w0_r[so], w0_r[so + 1], lut[(d0 >> sh) & 255]) * xv;
                a1 = a1 + decode_nvfp4x16_reg(w1_r[so], w1_r[so + 1], lut[(d1 >> sh) & 255]) * xv;
                a2 = a2 + decode_nvfp4x16_reg(w2_r[so], w2_r[so + 1], lut[(d2 >> sh) & 255]) * xv;
                a3 = a3 + decode_nvfp4x16_reg(w3_r[so], w3_r[so + 1], lut[(d3 >> sh) & 255]) * xv;
            }
        }
        y[r]     = hsum16(a0) * scale;
        y[r + 1] = hsum16(a1) * scale;
        y[r + 2] = hsum16(a2) * scale;
        y[r + 3] = hsum16(a3) * scale;
    }
}

// Leaf GEMM (T=2, 4 rows unrolled -> 8 ZMM accumulators, ZERO spills!):
inline fn cpu_nvfp4_mat_t2(
    exp_u32: const u32[:], wbase: i64, n_rows: i64, n_sb: i64,
    x: const f32[:], sc0: f32, sc1: f32,
    lut: const f32[256],
    y: distinct f32[:]
) {
    let row_u32 = n_sb * 9;
    let K = n_sb * 64;
    assert(n_rows >= 0 && (n_rows & 3) == 0 && n_sb >= 0);
    assert(wbase >= 0 && wbase + n_rows * row_u32 <= exp_u32.len);
    assert(2 * K <= x.len && 2 * n_rows <= y.len);
    let x0 = x[0 .. K];
    let x1 = x[K .. 2 * K];
    let n_g = n_rows >> 2;
    for rg in 0..n_g {
        let r = rg * 4;
        let b0 = wbase + r * row_u32;
        let w0_r = exp_u32[b0 .. b0 + row_u32];
        let w1_r = exp_u32[b0 + row_u32 .. b0 + 2 * row_u32];
        let w2_r = exp_u32[b0 + 2 * row_u32 .. b0 + 3 * row_u32];
        let w3_r = exp_u32[b0 + 3 * row_u32 .. b0 + 4 * row_u32];
        var a00: f32[16] = [0.0; 16]; var a01: f32[16] = [0.0; 16];
        var a10: f32[16] = [0.0; 16]; var a11: f32[16] = [0.0; 16];
        var a20: f32[16] = [0.0; 16]; var a21: f32[16] = [0.0; 16];
        var a30: f32[16] = [0.0; 16]; var a31: f32[16] = [0.0; 16];
        for sb in 0..n_sb {
            let off = sb * 9;
            let d0 = w0_r[off];
            let d1 = w1_r[off];
            let d2 = w2_r[off];
            let d3 = w3_r[off];
            let ksb = sb * 64;
            for sub in 0..4 {
                let sh = (sub * 8) as u32;
                let so = off + 1 + sub * 2;
                let k = ksb + sub * 16;
                let xv0 = load_f32x16(x0, k);
                let xv1 = load_f32x16(x1, k);
                let w0 = decode_nvfp4x16_reg(w0_r[so], w0_r[so + 1], lut[(d0 >> sh) & 255]);
                let w1 = decode_nvfp4x16_reg(w1_r[so], w1_r[so + 1], lut[(d1 >> sh) & 255]);
                let w2 = decode_nvfp4x16_reg(w2_r[so], w2_r[so + 1], lut[(d2 >> sh) & 255]);
                let w3 = decode_nvfp4x16_reg(w3_r[so], w3_r[so + 1], lut[(d3 >> sh) & 255]);
                a00 = a00 + w0 * xv0; a01 = a01 + w0 * xv1;
                a10 = a10 + w1 * xv0; a11 = a11 + w1 * xv1;
                a20 = a20 + w2 * xv0; a21 = a21 + w2 * xv1;
                a30 = a30 + w3 * xv0; a31 = a31 + w3 * xv1;
            }
        }
        y[r]     = hsum16(a00) * sc0; y[n_rows + r]     = hsum16(a01) * sc1;
        y[r + 1] = hsum16(a10) * sc0; y[n_rows + r + 1] = hsum16(a11) * sc1;
        y[r + 2] = hsum16(a20) * sc0; y[n_rows + r + 2] = hsum16(a21) * sc1;
        y[r + 3] = hsum16(a30) * sc0; y[n_rows + r + 3] = hsum16(a31) * sc1;
    }
}

// Leaf GEMM (T=4, 2 rows unrolled -> 8 ZMM accumulators, ZERO spills!):
//   Y[t * n_rows + r] = dot(W[r], X[t * K..]) * sc[t]
inline fn cpu_nvfp4_mat_t4(
    exp_u32: const u32[:], wbase: i64, n_rows: i64, n_sb: i64,
    x: const f32[:], sc0: f32, sc1: f32, sc2: f32, sc3: f32,
    lut: const f32[256],
    y: distinct f32[:]
) {
    let row_u32 = n_sb * 9;
    let K = n_sb * 64;
    assert(n_rows >= 0 && (n_rows & 1) == 0 && n_sb >= 0);
    assert(wbase >= 0 && wbase + n_rows * row_u32 <= exp_u32.len);
    assert(4 * K <= x.len && 4 * n_rows <= y.len);
    let x0 = x[0 .. K];
    let x1 = x[K .. 2 * K];
    let x2 = x[2 * K .. 3 * K];
    let x3 = x[3 * K .. 4 * K];
    let n_g = n_rows >> 1;
    for rg in 0..n_g {
        let r = rg * 2;
        let b0 = wbase + r * row_u32;
        let w0_r = exp_u32[b0 .. b0 + row_u32];
        let w1_r = exp_u32[b0 + row_u32 .. b0 + 2 * row_u32];
        var a00: f32[16] = [0.0; 16]; var a01: f32[16] = [0.0; 16];
        var a02: f32[16] = [0.0; 16]; var a03: f32[16] = [0.0; 16];
        var a10: f32[16] = [0.0; 16]; var a11: f32[16] = [0.0; 16];
        var a12: f32[16] = [0.0; 16]; var a13: f32[16] = [0.0; 16];
        for sb in 0..n_sb {
            let off = sb * 9;
            let d0 = w0_r[off];
            let d1 = w1_r[off];
            let ksb = sb * 64;
            for sub in 0..4 {
                let sh = (sub * 8) as u32;
                let so = off + 1 + sub * 2;
                let w0 = decode_nvfp4x16_reg(w0_r[so], w0_r[so + 1], lut[(d0 >> sh) & 255]);
                let w1 = decode_nvfp4x16_reg(w1_r[so], w1_r[so + 1], lut[(d1 >> sh) & 255]);
                let k = ksb + sub * 16;
                let xv0 = load_f32x16(x0, k); a00 = a00 + w0 * xv0; a10 = a10 + w1 * xv0;
                let xv1 = load_f32x16(x1, k); a01 = a01 + w0 * xv1; a11 = a11 + w1 * xv1;
                let xv2 = load_f32x16(x2, k); a02 = a02 + w0 * xv2; a12 = a12 + w1 * xv2;
                let xv3 = load_f32x16(x3, k); a03 = a03 + w0 * xv3; a13 = a13 + w1 * xv3;
            }
        }
        y[0 * n_rows + r]     = hsum16(a00) * sc0; y[0 * n_rows + r + 1] = hsum16(a10) * sc0;
        y[1 * n_rows + r]     = hsum16(a01) * sc1; y[1 * n_rows + r + 1] = hsum16(a11) * sc1;
        y[2 * n_rows + r]     = hsum16(a02) * sc2; y[2 * n_rows + r + 1] = hsum16(a12) * sc2;
        y[3 * n_rows + r]     = hsum16(a03) * sc3; y[3 * n_rows + r + 1] = hsum16(a13) * sc3;
    }
}

// Leaf GEMM (T=8, 2 rows unrolled -> 16 ZMM accumulators, ZERO calls, ZERO spills!):
//   Y[t * n_rows + r] = dot(W[r], X[t * K..]) * sc[t]
inline fn cpu_nvfp4_mat_t8(
    exp_u32: const u32[:], wbase: i64, n_rows: i64, n_sb: i64,
    x: const f32[:],
    sc0: f32, sc1: f32, sc2: f32, sc3: f32, sc4: f32, sc5: f32, sc6: f32, sc7: f32,
    lut: const f32[256],
    y: distinct f32[:]
) {
    let row_u32 = n_sb * 9;
    let K = n_sb * 64;
    assert(n_rows >= 0 && (n_rows & 1) == 0 && n_sb >= 0);
    assert(wbase >= 0 && wbase + n_rows * row_u32 <= exp_u32.len);
    assert(8 * K <= x.len && 8 * n_rows <= y.len);
    let x0 = x[0 .. K];         let x1 = x[K .. 2 * K];     let x2 = x[2 * K .. 3 * K]; let x3 = x[3 * K .. 4 * K];
    let x4 = x[4 * K .. 5 * K]; let x5 = x[5 * K .. 6 * K]; let x6 = x[6 * K .. 7 * K]; let x7 = x[7 * K .. 8 * K];
    let n_g = n_rows >> 1;
    for rg in 0..n_g {
        let r = rg * 2;
        let b0 = wbase + r * row_u32;
        let w0_r = exp_u32[b0 .. b0 + row_u32];
        let w1_r = exp_u32[b0 + row_u32 .. b0 + 2 * row_u32];
        var a00: f32[16] = [0.0; 16]; var a01: f32[16] = [0.0; 16];
        var a02: f32[16] = [0.0; 16]; var a03: f32[16] = [0.0; 16];
        var a04: f32[16] = [0.0; 16]; var a05: f32[16] = [0.0; 16];
        var a06: f32[16] = [0.0; 16]; var a07: f32[16] = [0.0; 16];
        var a10: f32[16] = [0.0; 16]; var a11: f32[16] = [0.0; 16];
        var a12: f32[16] = [0.0; 16]; var a13: f32[16] = [0.0; 16];
        var a14: f32[16] = [0.0; 16]; var a15: f32[16] = [0.0; 16];
        var a16: f32[16] = [0.0; 16]; var a17: f32[16] = [0.0; 16];
        for sb in 0..n_sb {
            let off = sb * 9;
            let d0 = w0_r[off];
            let d1 = w1_r[off];
            let ksb = sb * 64;
            for sub in 0..4 {
                let sh = (sub * 8) as u32;
                let so = off + 1 + sub * 2;
                let w0 = decode_nvfp4x16_reg(w0_r[so], w0_r[so + 1], lut[(d0 >> sh) & 255]);
                let w1 = decode_nvfp4x16_reg(w1_r[so], w1_r[so + 1], lut[(d1 >> sh) & 255]);
                let k = ksb + sub * 16;
                let xv0 = load_f32x16(x0, k); a00 = a00 + w0 * xv0; a10 = a10 + w1 * xv0;
                let xv1 = load_f32x16(x1, k); a01 = a01 + w0 * xv1; a11 = a11 + w1 * xv1;
                let xv2 = load_f32x16(x2, k); a02 = a02 + w0 * xv2; a12 = a12 + w1 * xv2;
                let xv3 = load_f32x16(x3, k); a03 = a03 + w0 * xv3; a13 = a13 + w1 * xv3;
                let xv4 = load_f32x16(x4, k); a04 = a04 + w0 * xv4; a14 = a14 + w1 * xv4;
                let xv5 = load_f32x16(x5, k); a05 = a05 + w0 * xv5; a15 = a15 + w1 * xv5;
                let xv6 = load_f32x16(x6, k); a06 = a06 + w0 * xv6; a16 = a16 + w1 * xv6;
                let xv7 = load_f32x16(x7, k); a07 = a07 + w0 * xv7; a17 = a17 + w1 * xv7;
            }
        }
        y[0 * n_rows + r] = hsum16(a00) * sc0; y[0 * n_rows + r + 1] = hsum16(a10) * sc0;
        y[1 * n_rows + r] = hsum16(a01) * sc1; y[1 * n_rows + r + 1] = hsum16(a11) * sc1;
        y[2 * n_rows + r] = hsum16(a02) * sc2; y[2 * n_rows + r + 1] = hsum16(a12) * sc2;
        y[3 * n_rows + r] = hsum16(a03) * sc3; y[3 * n_rows + r + 1] = hsum16(a13) * sc3;
        y[4 * n_rows + r] = hsum16(a04) * sc4; y[4 * n_rows + r + 1] = hsum16(a14) * sc4;
        y[5 * n_rows + r] = hsum16(a05) * sc5; y[5 * n_rows + r + 1] = hsum16(a15) * sc5;
        y[6 * n_rows + r] = hsum16(a06) * sc6; y[6 * n_rows + r + 1] = hsum16(a16) * sc6;
        y[7 * n_rows + r] = hsum16(a07) * sc7; y[7 * n_rows + r + 1] = hsum16(a17) * sc7;
    }
}

// Leaf GEMM (generic T in 1..8):
fn cpu_nvfp4_mat_tn(
    exp_u32: const u32[:], wbase: i64, n_rows: i64, n_sb: i64,
    x: const f32[:], sc: const f32[:], T: i64,
    lut: const f32[256],
    y: distinct f32[:]
) {
    let row_u32 = n_sb * 9;
    let K = n_sb * 64;
    assert(T >= 1 && T <= 8 && n_rows >= 0 && n_sb >= 0);
    assert(wbase >= 0 && wbase + n_rows * row_u32 <= exp_u32.len);
    assert(T * K <= x.len && T <= sc.len && T * n_rows <= y.len);
    for r in 0..n_rows {
        let b0 = wbase + r * row_u32;
        var acc: f32[16][8] = [[0.0; 16]; 8];
        for sb in 0..n_sb {
            let off = sb * 9;
            let d0 = exp_u32[b0 + off];
            let ksb = sb * 64;
            for sub in 0..4 {
                let sh = (sub * 8) as u32;
                let so = off + 1 + sub * 2;
                let w = decode_nvfp4x16_reg(exp_u32[b0 + so], exp_u32[b0 + so + 1], lut[(d0 >> sh) & 255]);
                let k = ksb + sub * 16;
                for t in 0..T {
                    acc[t] = acc[t] + w * load_f32x16(x, t * K + k);
                }
            }
        }
        for t in 0..T {
            y[t * n_rows + r] = hsum16(acc[t]) * sc[t];
        }
    }
}

// Compute one NVFP4 expert (Gate+Up+SwiGLU + Down) for T tokens (1 <= T <= 8) on a single CPU thread!
//   exp_u32[ebase .. ebase + 442372]: full NVFP4 expert blob (Gate[0..147456], Up[147456..294912], Down[294912..442368], tail[442368..442372])
//   x_toks[T * 2048]: packed input activations for the T tokens routed to this expert
//   tw[T]: router weights for the T tokens
//   ue4m3_half_lut[256]: precomputed UE4M3 * 0.5 table
//   y_mid[T * 1024]: caller's disjoint scratch slice (g_mid[0..T*512], u_mid[T*512..T*1024], <= 32 KB -> L1!)
//   y_out[T * 2048]: weighted expert output (Down * tw[t]) written into caller's disjoint output slice!
fn cpu_nvfp4_expert_multi(
    exp_u32: const u32[:], ebase: i64,
    x_toks: const f32[:], tw: const f32[:], T: i64,
    ue4m3_half_lut: const f32[256],
    y_mid: distinct f32[:],
    y_out: distinct f32[:]
) {
    assert(T >= 1 && T <= 8 && T <= tw.len);
    assert(ebase >= 0 && ebase + 442372 <= exp_u32.len);
    assert(T * 1024 <= y_mid.len);

    let sg = cpu_u32_to_f32(exp_u32[ebase + 442368]);
    let su = cpu_u32_to_f32(exp_u32[ebase + 442369]);
    let sd = cpu_u32_to_f32(exp_u32[ebase + 442370]);

    let g_mid = y_mid.chunk(0, 2);
    let u_mid = y_mid.chunk(1, 2);

    if T == 1 {
        cpu_nvfp4_mat_t1(exp_u32, ebase,          512, 32, x_toks, sg, ue4m3_half_lut, g_mid);
        cpu_nvfp4_mat_t1(exp_u32, ebase + 147456, 512, 32, x_toks, su, ue4m3_half_lut, u_mid);
        for i in 0..512 {
            let g = g_mid[i];
            g_mid[i] = (g / (1.0 + (exp(-(g as f64)) as f32))) * u_mid[i];
        }
        cpu_nvfp4_mat_t1(exp_u32, ebase + 294912, 2048, 8, g_mid, sd * tw[0], ue4m3_half_lut, y_out);
    } else if T == 2 {
        cpu_nvfp4_mat_t2(exp_u32, ebase,          512, 32, x_toks, sg, sg, ue4m3_half_lut, g_mid);
        cpu_nvfp4_mat_t2(exp_u32, ebase + 147456, 512, 32, x_toks, su, su, ue4m3_half_lut, u_mid);
        for i in 0..1024 {
            let g = g_mid[i];
            g_mid[i] = (g / (1.0 + (exp(-(g as f64)) as f32))) * u_mid[i];
        }
        cpu_nvfp4_mat_t2(exp_u32, ebase + 294912, 2048, 8, g_mid, sd * tw[0], sd * tw[1], ue4m3_half_lut, y_out);
    } else if T == 4 {
        cpu_nvfp4_mat_t4(exp_u32, ebase,          512, 32, x_toks, sg, sg, sg, sg, ue4m3_half_lut, g_mid);
        cpu_nvfp4_mat_t4(exp_u32, ebase + 147456, 512, 32, x_toks, su, su, su, su, ue4m3_half_lut, u_mid);
        for i in 0..2048 {
            let g = g_mid[i];
            g_mid[i] = (g / (1.0 + (exp(-(g as f64)) as f32))) * u_mid[i];
        }
        cpu_nvfp4_mat_t4(exp_u32, ebase + 294912, 2048, 8, g_mid, sd * tw[0], sd * tw[1], sd * tw[2], sd * tw[3], ue4m3_half_lut, y_out);
    } else if T == 8 {
        cpu_nvfp4_mat_t8(exp_u32, ebase,          512, 32, x_toks, sg, sg, sg, sg, sg, sg, sg, sg, ue4m3_half_lut, g_mid);
        cpu_nvfp4_mat_t8(exp_u32, ebase + 147456, 512, 32, x_toks, su, su, su, su, su, su, su, su, ue4m3_half_lut, u_mid);
        for i in 0..4096 {
            let g = g_mid[i];
            g_mid[i] = (g / (1.0 + (exp(-(g as f64)) as f32))) * u_mid[i];
        }
        cpu_nvfp4_mat_t8(exp_u32, ebase + 294912, 2048, 8, g_mid,
            sd * tw[0], sd * tw[1], sd * tw[2], sd * tw[3],
            sd * tw[4], sd * tw[5], sd * tw[6], sd * tw[7],
            ue4m3_half_lut, y_out);
    } else {
        var sg_arr: f32[8] = [sg; 8];
        var su_arr: f32[8] = [su; 8];
        var sd_arr: f32[8] = [0.0; 8];
        for t in 0..T { sd_arr[t] = sd * tw[t]; }
        cpu_nvfp4_mat_tn(exp_u32, ebase,          512, 32, x_toks, sg_arr, T, ue4m3_half_lut, g_mid);
        cpu_nvfp4_mat_tn(exp_u32, ebase + 147456, 512, 32, x_toks, su_arr, T, ue4m3_half_lut, u_mid);
        let n_mid = T * 512;
        for i in 0..n_mid {
            let g = g_mid[i];
            g_mid[i] = (g / (1.0 + (exp(-(g as f64)) as f32))) * u_mid[i];
        }
        cpu_nvfp4_mat_tn(exp_u32, ebase + 294912, 2048, 8, g_mid, sd_arr, T, ue4m3_half_lut, y_out);
    }
}

// Arbitrary-T expert evaluator for hybrid prefill (`T >= 1`, chunked into batches of <= 8):
//   Gathers activations directly from `x_all[(cold_ts[ts0 + i] >> 3) * 2048 ..]` using
//   caller's disjoint per-expert scratch `x_scr[8 * 2048]` and `y_mid[8 * 1024]`,
//   and writes `T * 2048` weighted outputs into `y_dst[0 .. T * 2048]`.
fn cpu_nvfp4_expert_gather(
    exp_u32: const u32[:], ebase: i64,
    x_all: const f32[:],
    cold_ts: const u32[:], cold_tw: const f32[:], ts0: i64, T: i64,
    ue4m3_half_lut: const f32[256],
    x_scr: distinct f32[:],
    y_mid: distinct f32[:],
    y_dst: distinct f32[:]
) {
    assert(T >= 0 && ts0 >= 0 && ts0 + T <= cold_ts.len && ts0 + T <= cold_tw.len);
    assert(8 * 2048 <= x_scr.len && 8 * 1024 <= y_mid.len && T * 2048 <= y_dst.len);
    var off: i64 = 0;
    while off < T {
        let rem = T - off;
        let bt: i64 = if rem >= 8 { 8 } else if rem >= 4 { 4 } else if rem >= 2 { 2 } else { 1 };
        var tw_b: f32[8] = [0.0; 8];
        for t in 0..bt {
            let slot_idx = ts0 + off + t;
            let tok = (cold_ts[slot_idx] >> 3) as i64;
            tw_b[t] = cold_tw[slot_idx];
            let src_b = tok * 2048;
            let dst_b = t * 2048;
            assert(src_b >= 0 && src_b + 2048 <= x_all.len);
            let src_row = x_all[src_b .. src_b + 2048];
            let dst_row = x_scr[dst_b .. dst_b + 2048];
            simd for d in 0..2048 {
                dst_row[d] = src_row[d];
            }
        }
        let y_slice = y_dst[off * 2048 .. (off + bt) * 2048];
        cpu_nvfp4_expert_multi(exp_u32, ebase, x_scr, tw_b, bt, ue4m3_half_lut, y_mid, y_slice);
        off = off + bt;
    }
}

// Fast SIMD accumulation of `cold_ts_n` expert outputs into `cold_out[n_valid * 2048]`.
fn cpu_nvfp4_scatter_add(
    y_cold_ts: const f32[:],
    cold_ts: const u32[:], cold_ts_n: i64,
    cold_out: distinct f32[:], n_valid: i64
) {
    let tot = n_valid * 2048;
    assert(n_valid >= 0 && cold_ts_n >= 0);
    assert(tot <= cold_out.len && cold_ts_n * 2048 <= y_cold_ts.len && cold_ts_n <= cold_ts.len);
    simd for i in 0..tot {
        cold_out[i] = 0.0;
    }
    for k in 0..cold_ts_n {
        let tok = (cold_ts[k] >> 3) as i64;
        if tok < n_valid {
            let dst_b = tok * 2048;
            let src_b = k * 2048;
            let dst_row = cold_out[dst_b .. dst_b + 2048];
            simd for d in 0..2048 {
                dst_row[d] = dst_row[d] + y_cold_ts[src_b + d];
            }
        }
    }
}
