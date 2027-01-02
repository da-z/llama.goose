// Tests for the sparse-attention indexer kernels against a scalar f64 reference. Needs an NVIDIA GPU.
// Covers pooled keys with rejected drafts, query scores, exact top-512 selection with ties, and unions.

import std;
import math;
import vk_compute from "da-z/goose-gpu@v0.3.0";
import basalt_cu_ix_ptx from "../gpu/basalt_cu_ix_ptx";

const MAX_BLK: i64 = 1024;
const N_CELL: i64 = 3391;
const AL: i64 = 1; // layer slot under test, to catch wrong layer offsets

fn rnd(s: u32&) -> u32 {
    s = s * 1664525 + 1013904223;
    return s >> 8;
}

fn cfg(v: const u32[:]) -> i64 {
    let b = vk_buf_create(v.len * 4);
    vk_upload_u32(b, v);
    return b;
}

fn f16_to_f64(u: u32) -> f64 {
    let e = ((u >> 10) & 31) as i64;
    let m = (u & 1023) as f64;
    let v = if e == 0 { m / 1024.0 * 6.103515625e-5 } else { (1.0 + m / 1024.0) * pow(2.0, (e - 15) as f64) };
    return if (u & 0x8000) != 0 { -v } else { v };
}

fn run(p: i64, x: i64, y: i64) {
    let _ = vk_cmd_select(120);
    let _ = vk_cmd_begin();
    let _ = vk_cmd_dispatch(p, x as u32, y as u32, 1);
    let _ = vk_cmd_wait();
}

// rms_norm(v) * gamma with RoPE on the first 64 dims
fn norm_rope(v: f64[:], gamma: const f32[:], pos: i64) {
    var sq: f64 = 0.0;
    for d in 0..128 { sq = sq + v[d] * v[d]; }
    let inv = 1.0 / sqrt(sq / 128.0 + 1.0e-6);
    for d in 0..128 { v[d] = v[d] * inv * (gamma[d] as f64); }
    for j in 0..32 {
        let ang = (pos as f64) / pow(10000000.0, ((j * 2) as f64) / 64.0);
        let a = v[j]; let b = v[j + 32];
        v[j] = a * cos(ang) - b * sin(ang);
        v[j + 32] = b * cos(ang) + a * sin(ang);
    }
}

// Reference selection: top 512 of row[0..n] by (score, lower id)
fn ref_select(row: const f32[:], n: i64, sel: u8[:]) {
    for i in 0..n {
        var rank: i64 = 0;
        for j in 0..n { if row[j] > row[i] || (row[j] == row[i] && j < i) { rank = rank + 1; } }
        sel[i] = if rank < 512 { 1 } else { 0 };
    }
}

fn main() {
    if vk_init_cuda() != 0 || vk_is_cuda() == 0 || vk_cuda_cc() < 120 {
        print("test_qsa_indexer: skipped (needs an sm_120 GPU)");
        return;
    }
    var fails: i64 = 0;
    var seed: u32 = 7;
    let max_seq = MAX_BLK * 4;

    // Inputs: raw keys on a 1/32 grid (exact in f16), gammas near 1
    var raw: f32[>..] = []; raw.resize(N_CELL * 128, 0.0);
    for i in 0..raw.len { raw[i] = (((rnd(seed) & 255) as i64) - 128) as f32 / 32.0; }
    var gam: f32[>..] = []; gam.resize(10 * 256, 0.0);
    for i in 0..gam.len { gam[i] = 0.5 + ((rnd(seed) & 1023) as f32) / 1024.0; }
    var cs: f32[>..] = []; cs.resize(max_seq * 64, 0.0);
    for p in 0..max_seq {
        for j in 0..32 {
            let ang = (p as f64) / pow(10000000.0, ((j * 2) as f64) / 64.0);
            cs[p * 64 + j * 2] = cos(ang) as f32;
            cs[p * 64 + j * 2 + 1] = sin(ang) as f32;
        }
    }
    let b_gam = vk_buf_create(gam.len * 4); vk_upload_f32(b_gam, gam);
    let b_cs = vk_buf_create(cs.len * 4); vk_upload_f32(b_cs, cs);
    let b_pos = vk_buf_create(8);
    let b_raw = vk_buf_create(2048 * 128 * 4);
    let b_ring = vk_buf_create(10 * 16 * 64 * 4);
    let b_pool = vk_buf_create(10 * MAX_BLK * 64 * 4);

    // 1. Pooled keys: one long batch ending off a block boundary, then small batches with rejected tails
    let p_app1 = vk_pipe_create(SHADER_BASALT_CU_IX_APPEND_PTX, 5, 2);
    let p_app2 = vk_pipe_create(SHADER_BASALT_CU_IX_APPEND_PTX, 5, 2);
    let p_app3 = vk_pipe_create(SHADER_BASALT_CU_IX_APPEND_PTX, 5, 2);
    vk_pipe_bind(p_app1, [b_raw, b_gam, b_cs, b_pos, cfg([AL as u32, MAX_BLK as u32, 1])], [b_ring, b_pool]);
    vk_pipe_bind(p_app2, [b_raw, b_gam, b_cs, b_pos, cfg([AL as u32, MAX_BLK as u32, 2])], [b_ring, b_pool]);
    vk_pipe_bind(p_app3, [b_raw, b_gam, b_cs, b_pos, cfg([AL as u32, MAX_BLK as u32, 3])], [b_ring, b_pool]);
    var pos: i64 = 0;
    var junk: f32[>..] = [];
    while pos < N_CELL {
        let big = pos == 0 || (pos > 2000 && pos < 2100);
        var n: i64 = if big { 1501 } else { 1 + (rnd(seed) & 7) as i64 };
        if pos + n > N_CELL { n = N_CELL - pos; }
        let acc: i64 = if big { n } else { 1 + (rnd(seed) as i64) % n };
        junk.resize(n * 128, 0.0);
        for i in 0..junk.len { junk[i] = if i < acc * 128 { raw[pos * 128 + i] } else { 3.5 }; }
        vk_upload_f32(b_raw, junk);
        vk_upload_u32(b_pos, [pos as u32, (pos + n) as u32]);
        if n > 8 { run(p_app1, 1, n); run(p_app2, 1, n); } else { run(p_app3, 1, n); }
        pos = pos + acc;
    }
    var pool_g: u32[>..] = []; pool_g.resize(10 * MAX_BLK * 64, 0);
    let _ = vk_download_u32(b_pool, pool_g);
    let n_blk = N_CELL / 4;
    var pool_r: f64[>..] = []; pool_r.resize(MAX_BLK * 128, 0.0);
    var e_pool: f64 = 0.0;
    for bk in 0..n_blk {
        let v = pool_r[bk * 128 .. bk * 128 + 128];
        for d in 0..128 {
            v[d] = 0.0;
            for c in 0..4 { v[d] = v[d] + (raw[(bk * 4 + c) * 128 + d] as f64) * 0.25; }
        }
        norm_rope(v, gam[AL * 256 + 128 .. AL * 256 + 256], bk * 4);
        for d in 0..128 {
            let w = pool_g[(AL * MAX_BLK + bk) * 64 + d / 2];
            let g = f16_to_f64(if (d & 1) == 0 { w & 65535 } else { w >> 16 });
            let e = abs(g - v[d]);
            if e > e_pool { e_pool = e; }
        }
    }
    if e_pool > 0.002 { fails = fails + 1; }

    // 2. Scores of 75 queries at the end of the sequence, prompt and decode kernels
    let NQ: i64 = 75;
    let q0 = N_CELL - NQ;
    var qraw: f32[>..] = []; qraw.resize(NQ * 512, 0.0);
    for i in 0..qraw.len { qraw[i] = (((rnd(seed) & 255) as i64) - 128) as f32 / 16.0; }
    let b_qraw = vk_buf_create(NQ * 512 * 4); vk_upload_f32(b_qraw, qraw);
    let b_qn = vk_buf_create(NQ * 256 * 4);
    let b_s = vk_buf_create(NQ * MAX_BLK * 4);
    let p_qn = vk_pipe_create(SHADER_BASALT_CU_IX_QNORM_PTX, 5, 1);
    vk_pipe_bind(p_qn, [b_qraw, b_gam, b_cs, b_pos, cfg([AL as u32])], [b_qn]);
    let p_sc = vk_pipe_create(SHADER_BASALT_CU_IX_SCORE_PTX, 4, 1);
    vk_pipe_bind(p_sc, [b_qn, b_pool, b_pos, cfg([AL as u32, MAX_BLK as u32, 0, NQ as u32, MAX_BLK as u32, 256])], [b_s]);
    vk_upload_u32(b_pos, [q0 as u32, N_CELL as u32]);
    run(p_qn, 1, NQ);
    run(p_sc, MAX_BLK / 256, (NQ + 63) / 64);
    var s_g: f32[>..] = []; s_g.resize(NQ * MAX_BLK, 0.0);
    let _ = vk_download_f32(b_s, s_g);
    var e_sc: f64 = 0.0;
    var s_r: f32[>..] = []; s_r.resize(NQ * MAX_BLK, 0.0);
    var qv: f64[>..] = []; qv.resize(512, 0.0);
    for r in 0..NQ {
        for d in 0..512 { qv[d] = qraw[r * 512 + d] as f64; }
        for h in 0..4 { norm_rope(qv[h * 128 .. h * 128 + 128], gam[AL * 256 .. AL * 256 + 128], q0 + r); }
        for bk in 0..((q0 + r + 1) / 4) {
            var s: f64 = 0.0;
            for h in 0..4 {
                var dt: f64 = 0.0;
                for d in 0..128 { dt = dt + qv[h * 128 + d] * pool_r[bk * 128 + d]; }
                if dt > 0.0 { s = s + dt; }
            }
            s_r[r * MAX_BLK + bk] = s as f32;
            let e = abs(s - (s_g[r * MAX_BLK + bk] as f64));
            if e > e_sc { e_sc = e; }
        }
    }
    if e_sc > 0.05 { fails = fails + 1; }

    let p_s8 = vk_pipe_create(SHADER_BASALT_CU_IX_SCORE_B8_PTX, 4, 1);
    let b_s8 = vk_buf_create(8 * MAX_BLK * 4);
    vk_pipe_bind(p_s8, [b_qn, b_pool, b_pos, cfg([AL as u32, MAX_BLK as u32])], [b_s8]);
    vk_upload_u32(b_pos, [q0 as u32, (q0 + 7) as u32]);
    run(p_s8, MAX_BLK / 128, 1);
    var s8: f32[>..] = []; s8.resize(8 * MAX_BLK, 0.0);
    let _ = vk_download_f32(b_s8, s8);
    for r in 0..7 {
        for bk in 0..((q0 + r + 1) / 4) {
            let e = abs(s8[r * MAX_BLK + bk] - s_g[r * MAX_BLK + bk]);
            if e > 0.001 { fails = fails + 1; }
        }
    }

    // 3. Selection: exact against a rank count, on real scores and on rows full of ties and zeros
    let words = MAX_BLK / 32;
    let b_bits = vk_buf_create(NQ * words * 4);
    let p_sel = vk_pipe_create(SHADER_BASALT_CU_IX_SELECT_PTX, 3, 1);
    vk_pipe_bind(p_sel, [b_s, b_pos, cfg([0 as u32, NQ as u32, MAX_BLK as u32, words as u32])], [b_bits]);
    var bits: u32[>..] = []; bits.resize(NQ * words, 0);
    var sel: u8[>..] = []; sel.resize(MAX_BLK, 0);
    var agree: i64 = 0;
    for rep in 0..2 {
        if rep == 1 {
            for r in 0..NQ {
                let kinds: i64 = 1 + r * 2;
                for bk in 0..MAX_BLK { s_g[r * MAX_BLK + bk] = (((rnd(seed) as i64) % kinds) as f32) * 0.37; }
            }
            vk_upload_f32(b_s, s_g);
        }
        vk_upload_u32(b_pos, [q0 as u32, N_CELL as u32]);
        run(p_sel, 1, NQ);
        let _ = vk_download_u32(b_bits, bits);
        for r in 0..NQ {
            let n = (q0 + r + 1) / 4;
            ref_select(s_g[r * MAX_BLK .. r * MAX_BLK + n], n, sel);
            var bad: i64 = 0;
            for bk in 0..n { if ((bits[r * words + bk / 32] >> ((bk & 31) as u32)) & 1) != (sel[bk] as u32) { bad = bad + 1; } }
            if bad > 0 { fails = fails + 1; print("FAIL select rep/row/bad"); print(rep); print(r); print(bad); }
            if rep == 0 {
                ref_select(s_r[r * MAX_BLK .. r * MAX_BLK + n], n, sel);
                for bk in 0..n { if sel[bk] != 0 && ((bits[r * words + bk / 32] >> ((bk & 31) as u32)) & 1) != 0 { agree = agree + 1; } }
            }
        }
    }
    let agree_pct = (agree as f64) * 100.0 / ((NQ * 512) as f64);
    if agree_pct < 99.5 { fails = fails + 1; }

    // 4. Union lists of 1 and 16 queries against the bitmasks
    for gi in 0..2 {
        let g: i64 = if gi == 0 { 1 } else { 16 };
        let ng = (NQ + g - 1) / g;
        let b_ent = vk_buf_create(ng * MAX_BLK * 4);
        let b_cnt = vk_buf_create(ng * 4);
        let p_un = vk_pipe_create(SHADER_BASALT_CU_IX_UNION_PTX, 3, 2);
        vk_pipe_bind(p_un, [b_bits, b_pos, cfg([g as u32, words as u32, MAX_BLK as u32])], [b_ent, b_cnt]);
        run(p_un, 1, ng);
        var ent: u32[>..] = []; ent.resize(ng * MAX_BLK, 0);
        var cnt: u32[>..] = []; cnt.resize(ng, 0);
        let _ = vk_download_u32(b_ent, ent);
        let _ = vk_download_u32(b_cnt, cnt);
        for gr in 0..ng {
            var o: i64 = 0;
            var bad: i64 = 0;
            for bk in 0..MAX_BLK {
                var m: u32 = 0;
                for q in 0..g {
                    let r = gr * g + q;
                    if r >= NQ { break; }
                    let kv = q0 + r + 1;
                    let nb = kv / 4;
                    let hit = (bk < nb && ((bits[r * words + bk / 32] >> ((bk & 31) as u32)) & 1) != 0) || (bk == nb && (kv & 3) != 0);
                    if hit { m = m | (1 << (q as u32)); }
                }
                if m != 0 {
                    if ent[gr * MAX_BLK + o] != ((bk as u32) | (m << 16)) { bad = bad + 1; }
                    o = o + 1;
                }
            }
            if (cnt[gr] as i64) != o { bad = bad + 1; }
            while (o & 15) != 0 { if ent[gr * MAX_BLK + o] != 0 { bad = bad + 1; } o = o + 1; }
            if bad > 0 { fails = fails + 1; print("FAIL union group/bad"); print(g); print(gr); print(bad); }
        }
    }

    // 5. Rows on both sides of 512 blocks, scored from row 7 of a batch shorter than the cfg says
    let P5: i64 = 2040; let N5: i64 = 20; let R5: i64 = 7;
    vk_upload_u32(b_pos, [P5 as u32, (P5 + N5) as u32]);
    for i in 0..s_g.len { s_g[i] = -7.0; }
    vk_upload_f32(b_s, s_g);
    run(p_qn, 1, N5);
    let p_sc5 = vk_pipe_create(SHADER_BASALT_CU_IX_SCORE_PTX, 4, 1);
    vk_pipe_bind(p_sc5, [b_qn, b_pool, b_pos, cfg([AL as u32, MAX_BLK as u32, R5 as u32, 64, MAX_BLK as u32, 256])], [b_s]);
    run(p_sc5, MAX_BLK / 256, 1);
    let p_sel5 = vk_pipe_create(SHADER_BASALT_CU_IX_SELECT_PTX, 3, 1);
    vk_pipe_bind(p_sel5, [b_s, b_pos, cfg([R5 as u32, 64, MAX_BLK as u32, words as u32])], [b_bits]);
    run(p_sel5, 1, 64);
    let _ = vk_download_f32(b_s, s_g);
    let _ = vk_download_u32(b_bits, bits);
    for r in 0..64 {
        let row = R5 + r;
        let n = if row < N5 { (P5 + row + 1) / 4 } else { 0 };
        var bad: i64 = 0;
        for bk in n..MAX_BLK { if s_g[r * MAX_BLK + bk] != -7.0 { bad = bad + 1; } }
        if n > 0 {
            ref_select(s_g[r * MAX_BLK .. r * MAX_BLK + n], n, sel);
            for bk in 0..n {
                if s_g[r * MAX_BLK + bk] < 0.0 { bad = bad + 1; }
                if ((bits[row * words + bk / 32] >> ((bk & 31) as u32)) & 1) != (sel[bk] as u32) { bad = bad + 1; }
            }
        }
        if bad > 0 { fails = fails + 1; print("FAIL short batch row/bad"); print(row); print(bad); }
    }

    var msg: u8[>..] = [];
    format(msg, "test_qsa_indexer: pooled key max error ", e_pool, ", score max error ", e_sc,
           ", top-512 agreement with f64 reference ", agree_pct, "%, failures ", fails);
    print(msg);
    vk_shutdown();
    assert(fails == 0);
}
