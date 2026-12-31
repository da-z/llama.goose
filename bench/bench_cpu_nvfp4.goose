// Verification & Bandwidth Benchmark for pure-Goose AVX-512/NEON NVFP4 MoE CPU engine.

import std;
import os;
import math;
import cpu_nvfp4 from "../src";

fn scalar_ref_expert(
    exp_u32: const u32[:], ebase: i64,
    x_toks: const f32[:], tw: const f32[:], T: i64,
    ue4m3_lut: const f32[:],
    y_out: f32[:]
) {
    let vals: f32[16] = [
         0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
    ];
    let sg = cpu_u32_to_f32(exp_u32[ebase + 442368]);
    let su = cpu_u32_to_f32(exp_u32[ebase + 442369]);
    let sd = cpu_u32_to_f32(exp_u32[ebase + 442370]);
    var y_mid: f32[4096] = [0.0; 4096];
    for t in 0..T {
        for r in 0..512 {
            var ag: f32 = 0.0;
            var au: f32 = 0.0;
            for sb in 0..32 {
                let gsb = ebase + r * 288 + sb * 9;
                let usb = ebase + 147456 + r * 288 + sb * 9;
                let gdu = exp_u32[gsb];
                let udu = exp_u32[usb];
                for sub in 0..4 {
                    let sh = (sub * 8) as u32;
                    let gsc = ue4m3_lut[(gdu >> sh) & 255];
                    let usc = ue4m3_lut[(udu >> sh) & 255];
                    let gq0 = exp_u32[gsb + 1 + sub * 2];
                    let gq1 = exp_u32[gsb + 2 + sub * 2];
                    let uq0 = exp_u32[usb + 1 + sub * 2];
                    let uq1 = exp_u32[usb + 2 + sub * 2];
                    let k = t * 2048 + sb * 64 + sub * 16;
                    for j in 0..4 {
                        let s = (j * 8) as u32;
                        ag = ag + vals[(gq0 >> s) & 15] * gsc * x_toks[k + j];
                        ag = ag + vals[(gq1 >> s) & 15] * gsc * x_toks[k + 4 + j];
                        ag = ag + vals[(gq0 >> (s + 4)) & 15] * gsc * x_toks[k + 8 + j];
                        ag = ag + vals[(gq1 >> (s + 4)) & 15] * gsc * x_toks[k + 12 + j];
                        au = au + vals[(uq0 >> s) & 15] * usc * x_toks[k + j];
                        au = au + vals[(uq1 >> s) & 15] * usc * x_toks[k + 4 + j];
                        au = au + vals[(uq0 >> (s + 4)) & 15] * usc * x_toks[k + 8 + j];
                        au = au + vals[(uq1 >> (s + 4)) & 15] * usc * x_toks[k + 12 + j];
                    }
                }
            }
            let gv = ag * sg;
            let uv = au * su;
            y_mid[t * 512 + r] = (gv / (1.0 + (exp(-(gv as f64)) as f32))) * uv;
        }
        let sc = sd * tw[t];
        for r in 0..2048 {
            var ad: f32 = 0.0;
            for sb in 0..8 {
                let dsb = ebase + 294912 + r * 72 + sb * 9;
                let ddu = exp_u32[dsb];
                for sub in 0..4 {
                    let sh = (sub * 8) as u32;
                    let dsc = ue4m3_lut[(ddu >> sh) & 255];
                    let dq0 = exp_u32[dsb + 1 + sub * 2];
                    let dq1 = exp_u32[dsb + 2 + sub * 2];
                    let k = t * 512 + sb * 64 + sub * 16;
                    for j in 0..4 {
                        let s = (j * 8) as u32;
                        ad = ad + vals[(dq0 >> s) & 15] * dsc * y_mid[k + j];
                        ad = ad + vals[(dq1 >> s) & 15] * dsc * y_mid[k + 4 + j];
                        ad = ad + vals[(dq0 >> (s + 4)) & 15] * dsc * y_mid[k + 8 + j];
                        ad = ad + vals[(dq1 >> (s + 4)) & 15] * dsc * y_mid[k + 12 + j];
                    }
                }
            }
            y_out[t * 2048 + r] = ad * sc;
        }
    }
}

fn main() {
    var lut_half: f32[256] = [0.0; 256];
    cpu_build_ue4m3_half_lut(lut_half);
    var lut: f32[>..] = [];
    lut.resize(256, 0.0);
    for i in 0..256 { lut[i] = lut_half[i] * 2.0; }

    // Allocate 64 distinct experts (~113.2 MB -> exceeds 96 MB L3 cache!)
    let n_exp: i64 = 64;
    let blob_u32: i64 = 442372;
    var exps: u32[>..] = [];
    exps.resize(n_exp * blob_u32, 0);
    var seed: u32 = 0x12345678;
    for e in 0..n_exp {
        let base = e * blob_u32;
        for i in 0..442368 {
            seed = seed * 1664525 + 1013904223;
            exps[base + i] = seed;
        }
        // tail scales: ~0.005 in FP32 (0x3ba3d70a)
        exps[base + 442368] = 0x3ba3d70a;
        exps[base + 442369] = 0x3ba3d70a;
        exps[base + 442370] = 0x3ba3d70a;
        exps[base + 442371] = 0;
    }

    var x_toks: f32[>..] = [];
    x_toks.resize(8 * 2048, 0.0);
    for i in 0..(8 * 2048) {
        x_toks[i] = (((i * 19 + 7) % 31) - 15) * 0.02;
    }
    var tw: f32[>..] = [0.25, 0.18, 0.14, 0.12, 0.10, 0.09, 0.07, 0.05];

    // 1. Verify exactness for T=1, T=2, T=3, T=4, T=5, T=8
    let ts_v: i64[6] = [1, 2, 3, 4, 5, 8];
    for ti in 0..6 {
        let T = ts_v[ti];
        var y_mid_v: f32[>..] = [];
        var y_simd: f32[>..] = [];
        var y_ref: f32[>..] = [];
        y_mid_v.resize(T * 1024, 0.0);
        y_simd.resize(T * 2048, 0.0);
        y_ref.resize(T * 2048, 0.0);
        cpu_nvfp4_expert_multi(exps, 0, x_toks, tw, T, lut_half, y_mid_v, y_simd);
        scalar_ref_expert(exps, 0, x_toks, tw, T, lut, y_ref);
        var max_err: f32 = 0.0;
        for i in 0..(T * 2048) {
            let d = abs(y_simd[i] - y_ref[i]);
            if d > max_err { max_err = d; }
        }
        print("verify T=", T, " max_abs_err=", max_err);
    }

    // 1b. Verify cpu_nvfp4_expert_gather + cpu_nvfp4_scatter_add (T=5 gathered across tokens)
    {
        var cts: u32[5] = [0 << 3, 2 << 3, 4 << 3, 6 << 3, 2 << 3];
        var ctw: f32[5] = [0.25, 0.18, 0.14, 0.12, 0.10];
        var x_scr: f32[>..] = []; x_scr.resize(8 * 2048, 0.0);
        var y_mid_g: f32[>..] = []; y_mid_g.resize(8 * 1024, 0.0);
        var y_dst: f32[>..] = []; y_dst.resize(5 * 2048, 0.0);
        var c_out: f32[>..] = []; c_out.resize(8 * 2048, 0.0);
        cpu_nvfp4_expert_gather(exps, 0, x_toks, cts, ctw, 0, 5, lut_half, x_scr, y_mid_g, y_dst);
        cpu_nvfp4_scatter_add(y_dst, cts, 5, c_out, 8);
        var x_gref: f32[>..] = []; x_gref.resize(5 * 2048, 0.0);
        for t in 0..5 {
            let tok = (cts[t] >> 3) as i64;
            for d in 0..2048 { x_gref[t * 2048 + d] = x_toks[tok * 2048 + d]; }
        }
        var y_gref: f32[>..] = []; y_gref.resize(5 * 2048, 0.0);
        scalar_ref_expert(exps, 0, x_gref, ctw, 5, lut, y_gref);
        var c_ref: f32[>..] = []; c_ref.resize(8 * 2048, 0.0);
        for t in 0..5 {
            let tok = (cts[t] >> 3) as i64;
            for d in 0..2048 { c_ref[tok * 2048 + d] = c_ref[tok * 2048 + d] + y_gref[t * 2048 + d]; }
        }
        var g_err: f32 = 0.0;
        for i in 0..(8 * 2048) {
            let d = abs(c_out[i] - c_ref[i]);
            if d > g_err { g_err = d; }
        }
        print("verify gather+scatter T=5 max_abs_err=", g_err);
    }

    let ts: i64[4] = [1, 2, 4, 8];

    // 2. Multi-core par for bandwidth benchmark across 64 distinct experts (113.25 MB)
    for ti in 0..4 {
        let T = ts[ti];
        var y_mid_all: f32[>..] = [];
        var y_all: f32[>..] = [];
        y_mid_all.resize(n_exp * T * 1024, 0.0);
        y_all.resize(n_exp * T * 2048, 0.0);
        // Warmup
        par for e in 0..n_exp {
            let mid = y_mid_all.chunk(e, n_exp);
            let dst = y_all.chunk(e, n_exp);
            cpu_nvfp4_expert_multi(exps, e * blob_u32, x_toks, tw, T, lut_half, mid, dst);
        }
        let iters: i64 = 10;
        let t0 = clock_ns();
        for _ in 0..iters {
            par for e in 0..n_exp {
                let mid = y_mid_all.chunk(e, n_exp);
                let dst = y_all.chunk(e, n_exp);
                cpu_nvfp4_expert_multi(exps, e * blob_u32, x_toks, tw, T, lut_half, mid, dst);
            }
        }
        let dt_ms = ((clock_ns() - t0) as f64) / 1.0e6 / iters;
        let bytes = (n_exp as f64) * 442372.0 * 4.0;
        let gbps = bytes / (dt_ms * 1.0e6);
        let us_per_exp = (dt_ms * 1000.0) / n_exp;
        print("bench 64 experts (113.2 MB) T=", T, ": ", dt_ms, " ms (", gbps, " GB/s, ", us_per_exp, " us/exp)");
    }
}
