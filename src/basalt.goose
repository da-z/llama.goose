// llama.goose: Native `.basalt` Format Vulkan 1.4 Engine (Qwen4-35B-A3B NVFP4 + Built-in DFlash-2)!
//
// Runs `.basalt` v2/v3 model packs natively on Vulkan 1.4 with ZERO Python and ZERO CUDA:
//   - Per-row INT8 (`dense_i8` 1.42 GB + `head_i8` 509 MB) via hardware DP4A (`basalt_gemm_i8_b1/b8`)
//   - Per-row FP8 E4M3FN (`hc_fp8` 354 MB) via coalesced UVec4 + SMEM LUT (`basalt_gemv_fp8_b1/b8`)
//   - 5-Bank Tiered NVFP4 MoE (5,800 hot experts in 9.8 GB VRAM + 4,440 cold experts in 7.5 GB host-mapped RAM)
//     -> 100% of all 10,240 experts reachable in ONE Vulkan command buffer with ZERO per-layer CPU syncs!
//   - Built-in 5-layer Q8_0 DFlash-2 block drafter (`dflash2` section) + B=8 batched verify + exact GDN/PLE commit!

import std;
import os;
import math;
import gguf;
import file_io;
import gpu_check;
import basalt_fmt;
import bpe_tok;
import cpu_nvfp4;
import cpu_doorbell;
import qwen_df2;
import qwen_mtp;
import basalt_pf_cu;
import server;
import honk from "da-z/honk@v0.4.1";
import vk_compute from "da-z/goose-gpu@v0.3.0";
import pups_shaders from "../gpu/pups";
import pups_b8_shaders from "../gpu/pups_b8";
import basalt_shaders from "../gpu/basalt";
import qwen_df2_shaders from "../gpu/qwen_df2";
import pups_ptx from "../gpu/pups_ptx";
import pups_b8_ptx from "../gpu/pups_b8_ptx";
import basalt_ptx from "../gpu/basalt_ptx";
import basalt_fp4_ptx from "../gpu/basalt_fp4_ptx";
import basalt_cu_b8_ptx from "../gpu/basalt_cu_b8_ptx";
import basalt_cu_ix_ptx from "../gpu/basalt_cu_ix_ptx";
import qwen_df2_ptx from "../gpu/qwen_df2_ptx";
import tensor from "da-z/goose-tensor@v0.3.0";

struct DenseIdxEntry {
    name_off: i64,
    name_len: i64,
    fmt: i64,
    off: i64,
    bytes: i64,
}

// A recorded pass kept as data, so one description yields a dense and a sparse command slot
struct BslOp {
    pipe: i64, // -1 = barrier
    x: u32, y: u32, z: u32,
    only: i64, // 0 = both slots, 1 = dense slot, 2 = sparse slot
}

fn bsl_op(ops: BslOp[>..]&, pipe: i64, x: u32, y: u32, z: u32) { ops.push(BslOp { pipe: pipe, x: x, y: y, z: z, only: 0 }); }
fn bsl_op_if(ops: BslOp[>..]&, only: i64, pipe: i64, x: u32, y: u32, z: u32) { ops.push(BslOp { pipe: pipe, x: x, y: y, z: z, only: only }); }
fn bsl_op_bar(ops: BslOp[>..]&) { ops.push(BslOp { pipe: -1, x: 0, y: 0, z: 0, only: 0 }); }
fn bsl_op_bar_if(ops: BslOp[>..]&, only: i64) { ops.push(BslOp { pipe: -1, x: 0, y: 0, z: 0, only: only }); }

// Command slot of a pass over `rows` tokens (8, 4, 2 or 1) at `pos`: 3, 8, 9, 10 dense; 11-14 sparse
fn bsl_verify_slot(rows: i64, pos: u32, use_ix: bool) -> i64 {
    let w: i64 = if rows == 8 { 0 } else if rows == 4 { 1 } else if rows == 2 { 2 } else { 3 };
    if use_ix && (pos as i64) + rows > IX_DENSE_MAX { return 11 + w; }
    return if w == 0 { 3 } else { 7 + w };
}

// Command slot of the plain B=1 pass: 0 dense, 15 sparse
fn bsl_b1_slot(pos: u32, use_ix: bool) -> i64 {
    return if use_ix && (pos as i64) + 1 > IX_DENSE_MAX { 15 } else { 0 };
}

fn bsl_ops_record(ops: const BslOp[:], slot: i64, kind: i64) {
    vk_cmd_select(slot);
    vk_cmd_begin_reusable();
    for o in ops {
        if o.only != 0 && o.only != kind { continue; }
        if o.pipe < 0 { vk_cmd_barrier(); } else { vk_cmd_dispatch(o.pipe, o.x, o.y, o.z); }
    }
    vk_cmd_end();
}

// Sparse attention weights, state and decode scratch (pool = -1: dense only)
struct BslIx {
    q_w: i64, q_s: i64, k_w: i64, k_s: i64, nrm: i64,
    pool: i64, ring: i64, max_blk: i64,
    kr: i64, qr: i64, qn: i64, sc: i64, bits: i64, ent: i64, cnt: i64, po: i64, pml: i64,
}

// Pipelines of one layer for up to 8 rows
struct BslIxPipes { k: i64, app: i64, q: i64, qn: i64, sc: i64, sel: i64, un: i64 }

fn bsl_ix_pipes(ix: const BslIx&, al: u32, b1: bool, b_q8: i64, b_db: i64, b_cossin: i64, b_pos: i64) -> BslIxPipes {
    let n_in: u32 = if b1 { 128 } else { 64 };
    let p_k = if b1 { tensor_pipe_gemm_i8_dp4a_b1() } else { vk_pipe_create(SHADER_BASALT_CU_GEMM_I8_MMA_SK4_B8_PTX, 5, 1) };
    vk_pipe_bind(p_k, [b_q8, b_db, ix.k_w, ix.k_s, bsl_u32_4(128, n_in, al * 128 * 128, al * 128)], [ix.kr]);
    let p_q = if b1 { tensor_pipe_gemm_i8_dp4a_b1() } else { vk_pipe_create(SHADER_BASALT_CU_GEMM_I8_MMA_SK4_B8_PTX, 5, 1) };
    vk_pipe_bind(p_q, [b_q8, b_db, ix.q_w, ix.q_s, bsl_u32_4(512, n_in, al * 512 * 128, al * 512)], [ix.qr]);
    let mb = ix.max_blk as u32;
    let p_app = vk_pipe_create(SHADER_BASALT_CU_IX_APPEND_PTX, 5, 2);
    vk_pipe_bind(p_app, [ix.kr, ix.nrm, b_cossin, b_pos, bsl_u32_3(al, mb, 3)], [ix.ring, ix.pool]);
    let p_qn = vk_pipe_create(SHADER_BASALT_CU_IX_QNORM_PTX, 5, 1);
    vk_pipe_bind(p_qn, [ix.qr, ix.nrm, b_cossin, b_pos, bsl_u32_1(al)], [ix.qn]);
    let p_sc = vk_pipe_create(SHADER_BASALT_CU_IX_SCORE_B8_PTX, 4, 1);
    vk_pipe_bind(p_sc, [ix.qn, ix.pool, b_pos, bsl_u32_2(al, mb)], [ix.sc]);
    let p_sel = vk_pipe_create(SHADER_BASALT_CU_IX_SELECT_PTX, 3, 1);
    vk_pipe_bind(p_sel, [ix.sc, b_pos, bsl_u32_4(0, 8, mb, mb / 32)], [ix.bits]);
    let p_un = vk_pipe_create(SHADER_BASALT_CU_IX_UNION_PTX, 3, 2);
    vk_pipe_bind(p_un, [ix.bits, b_pos, bsl_u32_3(1, mb / 32, IX_LIST1 as u32)], [ix.ent, ix.cnt]);
    return BslIxPipes { k: p_k, app: p_app, q: p_q, qn: p_qn, sc: p_sc, sel: p_sel, un: p_un };
}

// Projection wave: the pooled key is always kept current, the query only matters to the sparse slot
fn bsl_ix_ops_proj(ops: BslOp[>..]&, p: const BslIxPipes&, b1: bool) {
    bsl_op(ops, p.k, if b1 { 32 } else { 16 }, 1, 1);
    bsl_op_if(ops, 2, p.q, if b1 { 128 } else { 64 }, 1, 1);
}

// KV-write wave
fn bsl_ix_ops_append(ops: BslOp[>..]&, p: const BslIxPipes&, rows: u32) {
    bsl_op(ops, p.app, 1, rows, 1);
    bsl_op_if(ops, 2, p.qn, 1, rows, 1);
}

// Score, select and list the blocks of each row
fn bsl_ix_ops_select(ops: BslOp[>..]&, p: const BslIxPipes&, max_blk: i64, rows: u32) {
    bsl_op_if(ops, 2, p.sc, ((max_blk + 127) / 128) as u32, 1, 1); bsl_op_bar_if(ops, 2);
    bsl_op_if(ops, 2, p.sel, 1, rows, 1); bsl_op_bar_if(ops, 2);
    bsl_op_if(ops, 2, p.un, 1, rows, 1); bsl_op_bar_if(ops, 2);
}

// Sparse attention of a B<=512 prefill layer. b_pos covers all tokens, b_pos_sp is empty unless the
// chunk is sparse. Scratch: b_mid (8 MB) holds projections and bitmasks, b_sc (16 MB) scores,
// b_list (4 MB) the block lists; all three are idle during attention.
fn bsl_ix_record_b512(
    ix: const BslIx&, al: u32, max_seq: i64, b_cur: i64, b_att_q: i64, b_att_qkn: i64, b_cossin: i64,
    b_k_cache: i64, b_v_cache: i64, b_pos: i64, b_pos_sp: i64, b_mid: i64, b_sc: i64, b_list: i64, b_out: i64
) {
    let mb = ix.max_blk as u32;
    let b_qr   = vk_buf_alias(b_mid, 0, 512 * 2048);
    let b_qn   = vk_buf_alias(b_mid, 512 * 2048, 512 * 1024);
    let b_kr   = vk_buf_alias(b_mid, 512 * 3072, 512 * 512);
    let b_bits = vk_buf_alias(b_mid, 512 * 4096, 512 * ix.max_blk / 8);
    let b_ent  = vk_buf_alias(b_list, 0, 512 * IX_LIST1 * 4);
    let b_cnt  = vk_buf_alias(b_list, 512 * IX_LIST1 * 4, 512 * 4);
    let p_k = tensor_pipe_gemm_i8_coop_dyn();
    vk_pipe_bind(p_k, [b_cur, ix.k_w, ix.k_s, b_pos, bsl_u32_5(512, 128, 2048, al * 128 * 128, al * 128)], [b_kr]);
    let p_q = tensor_pipe_gemm_i8_coop_dyn();
    vk_pipe_bind(p_q, [b_cur, ix.q_w, ix.q_s, b_pos_sp, bsl_u32_5(512, 512, 2048, al * 512 * 128, al * 512)], [b_qr]);
    vk_cmd_dispatch(p_k, 2, 8, 1);
    vk_cmd_dispatch(p_q, 8, 8, 1); vk_cmd_barrier();
    for mode in 1..3 {
        let p_app = vk_pipe_create(SHADER_BASALT_CU_IX_APPEND_PTX, 5, 2);
        vk_pipe_bind(p_app, [b_kr, ix.nrm, b_cossin, b_pos, bsl_u32_3(al, mb, mode as u32)], [ix.ring, ix.pool]);
        vk_cmd_dispatch(p_app, 1, 512, 1); vk_cmd_barrier();
    }
    let p_qn = vk_pipe_create(SHADER_BASALT_CU_IX_QNORM_PTX, 5, 1);
    vk_pipe_bind(p_qn, [b_qr, ix.nrm, b_cossin, b_pos_sp, bsl_u32_1(al)], [b_qn]);
    vk_cmd_dispatch(p_qn, 1, 512, 1); vk_cmd_barrier();
    var rows = 512 * 8192 / ix.max_blk; // scores that fit b_sc
    rows = if rows >= 512 { 512 } else { rows / 64 * 64 };
    var t: i64 = 0;
    while t < 512 {
        let n = if 512 - t < rows { 512 - t } else { rows };
        let c_sc = vk_buf_create(24);
        vk_upload_u32(c_sc, [al, mb, t as u32, n as u32, mb, IX_SPLIT as u32]);
        let p_sc = vk_pipe_create(SHADER_BASALT_CU_IX_SCORE_PTX, 4, 1);
        vk_pipe_bind(p_sc, [b_qn, ix.pool, b_pos_sp, c_sc], [b_sc]);
        vk_cmd_dispatch(p_sc, ((ix.max_blk + IX_SPLIT - 1) / IX_SPLIT) as u32, ((n + 63) / 64) as u32, 1); vk_cmd_barrier();
        let p_sel = vk_pipe_create(SHADER_BASALT_CU_IX_SELECT_PTX, 3, 1);
        vk_pipe_bind(p_sel, [b_sc, b_pos_sp, bsl_u32_4(t as u32, n as u32, mb, mb / 32)], [b_bits]);
        vk_cmd_dispatch(p_sel, 1, n as u32, 1); vk_cmd_barrier();
        t = t + n;
    }
    let p_un = vk_pipe_create(SHADER_BASALT_CU_IX_UNION_PTX, 3, 2);
    vk_pipe_bind(p_un, [b_bits, b_pos_sp, bsl_u32_3(1, mb / 32, IX_LIST1 as u32)], [b_ent, b_cnt]);
    vk_cmd_dispatch(p_un, 1, 512, 1); vk_cmd_barrier();
    let p_at = vk_pipe_create(SHADER_BASALT_CU_IX_ATTN_LIST_PTX, 9, 2);
    vk_pipe_bind(p_at, [b_att_q, b_att_qkn, b_cossin, b_k_cache, b_v_cache, b_ent, b_cnt, b_pos_sp, bsl_u32_4(al, max_seq as u32, IX_LIST1 as u32, 1)], [b_out, ix.pml]);
    vk_cmd_dispatch(p_at, 2, 512, 1);
}

// Token range of a B<=512 chunk, routed to the dense or the sparse attention kernels
fn bsl_upload_pos_b512(b_pos: i64, b_pos_dn: i64, b_pos_sp: i64, p0: u32, p1: u32) {
    vk_upload_u32(b_pos, [p0, p1]);
    if b_pos_sp < 0 { return; }
    let sparse = (p1 as i64) > IX_DENSE_MAX;
    vk_upload_u32(b_pos_dn, [p0, if sparse { p0 } else { p1 }]);
    vk_upload_u32(b_pos_sp, [p0, if sparse { p1 } else { p0 }]);
}

fn bsl_bench_pipe(pipe: i64, gx: u32, gy: u32, gz: u32, reps: i64) -> f64 {
    vk_cmd_begin_reusable();
    for _ in 0..reps {
        vk_cmd_dispatch(pipe, gx, gy, gz);
        vk_cmd_barrier();
    }
    vk_cmd_end();
    let _ = vk_cmd_resubmit_timed();
    let ns = vk_cmd_resubmit_timed();
    return (ns as f64) / 1.0e6 / (reps as f64);
}

fn bsl_pipe(vk_s: const u8[:], cu_s: const u8[:], n_ro: i64, n_rw: i64) -> i64 {
    return vk_pipe_create(if vk_is_cuda() != 0 { cu_s } else { vk_s }, n_ro, n_rw);
}

fn bsl_u32_1(a: u32) -> i64 { let b = vk_buf_create(4); vk_upload_u32(b, [a]); return b; }
fn bsl_u32_2(a: u32, b0: u32) -> i64 { let b = vk_buf_create(8); vk_upload_u32(b, [a, b0]); return b; }
fn bsl_u32_3(a: u32, b0: u32, c: u32) -> i64 { let b = vk_buf_create(12); vk_upload_u32(b, [a, b0, c]); return b; }
fn bsl_u32_4(a: u32, b0: u32, c: u32, d: u32) -> i64 { let b = vk_buf_create(16); vk_upload_u32(b, [a, b0, c, d]); return b; }
fn bsl_u32_5(a: u32, b0: u32, c: u32, d: u32, e: u32) -> i64 { let b = vk_buf_create(20); vk_upload_u32(b, [a, b0, c, d, e]); return b; }

fn bsl_pick_win_n(df_probs: const f32[:]) -> i64 {
    let cal: f32 = 0.85;
    var prod: f32 = 1.0;
    var e2: f32 = 1.0;
    var e4: f32 = 1.0;
    var e8: f32 = 1.0;
    for k in 1..8 {
        prod = prod * (df_probs[k] * cal);
        if k < 2 { e2 = e2 + prod; }
        if k < 4 { e4 = e4 + prod; }
        e8 = e8 + prod;
    }
    let s1: f32 = 1.0 / 4.5;
    let s2: f32 = e2 / 5.2;
    let s4: f32 = e4 / 6.5;
    let s8: f32 = e8 / 8.5;
    var best_w: i64 = 8;
    var best_s: f32 = s8;
    if s4 > best_s { best_s = s4; best_w = 4; }
    if s2 > best_s { best_s = s2; best_w = 2; }
    if s1 > best_s { best_w = 1; }
    return best_w;
}

fn bsl_sort_desc_by_hits(ids: i64[:], hits: const f32[:], n: i64) {
    var gap: i64 = n / 2;
    while gap > 0 {
        for i in gap..n {
            let tmp = ids[i];
            let th = hits[tmp];
            var j = i;
            while j >= gap && hits[ids[j - gap]] < th {
                ids[j] = ids[j - gap];
                j = j - gap;
            }
            ids[j] = tmp;
        }
        gap = gap / 2;
    }
}

fn bsl_sort_asc_by_vram_hits(vidx: i64[:], owner: const i64[:], hits: const f32[:], n: i64) {
    var gap: i64 = n / 2;
    while gap > 0 {
        for i in gap..n {
            let tmp = vidx[i];
            let th = hits[owner[tmp]];
            var j = i;
            while j >= gap && hits[owner[vidx[j - gap]]] > th {
                vidx[j] = vidx[j - gap];
                j = j - gap;
            }
            vidx[j] = tmp;
        }
        gap = gap / 2;
    }
}

fn bsl_tname(out: u8[>..]&, layer: i64, suffix: const u8[:]) {
    out.resize(0, 0);
    format(out, "blk.", layer, ".", suffix);
}

fn bsl_f32_to_f16(x: f32) -> u32 {
    if !(x == x) { return 0; }
    var sign: u32 = 0;
    var ax = x;
    if ax < 0.0 { sign = 0x8000; ax = -ax; }
    if ax >= 65504.0 { return sign | 0x7BFF; }
    if ax < 5.9604644775e-8 { return sign; }
    if ax < 6.103515625e-5 {
        let m = floor(ax * 16777216.0 + 0.5) as u32;
        return sign | (m & 1023);
    }
    var e: i64 = 15;
    var v = ax;
    while v >= 2.0 && e < 30 { v = v * 0.5; e = e + 1; }
    while v < 1.0 && e > 1 { v = v * 2.0; e = e - 1; }
    var m = floor((v - 1.0) * 1024.0 + 0.5) as i64;
    if m >= 1024 { m = 0; e = e + 1; }
    if e >= 31 { return sign | 0x7BFF; }
    return sign | ((e as u32) << 10) | ((m & 1023) as u32);
}

fn bsl_parse_dense_index(txt: const u8[:], entries: DenseIdxEntry[>..]&) {
    entries.resize(0, DenseIdxEntry { name_off: 0, name_len: 0, fmt: 0, off: 0, bytes: 0 });
    var p: i64 = 0;
    while p < txt.len {
        var le = p;
        while le < txt.len && txt[le] != 10 { le = le + 1; }
        if le > p && txt[p] != 35 {
            var sp = p;
            while sp < le && txt[sp] != 32 { sp = sp + 1; }
            let nlen = sp - p;
            var nx = sp;
            let _c1   = basalt_parse_i64_span(txt, nx, le, nx);
            let fmt   = basalt_parse_i64_span(txt, nx, le, nx);
            let off   = basalt_parse_i64_span(txt, nx, le, nx);
            let bytes = basalt_parse_i64_span(txt, nx, le, nx);
            if fmt != 0 && bytes > 0 {
                entries.push(DenseIdxEntry { name_off: p, name_len: nlen, fmt: fmt, off: off, bytes: bytes });
            }
        }
        p = le + 1;
    }
}

fn bsl_find_dense(txt: const u8[:], entries: const DenseIdxEntry[:], name: const u8[:]) -> i64 {
    for i in 0..entries.len {
        let e = entries[i];
        if e.name_len == name.len {
            var ok = true;
            for j in 0..name.len {
                if txt[e.name_off + j] != name[j] { ok = false; break; }
            }
            if ok { return i; }
        }
    }
    return -1;
}

// Stream F32/BF16/F16 tensor from `dense` section into F32 GPU buffer at `elem_off`.
fn bsl_upload_dense_f32(
    fd: i64, dense_sec_off: i64, idx_txt: const u8[:], entries: const DenseIdxEntry[:],
    name: const u8[:], buf: i64, elem_off: i64,
    raw_tmp: u8[>..]&, f_tmp: f32[>..]&, f16_lut: const f32[:]
) -> bool {
    let ei = bsl_find_dense(idx_txt, entries, name);
    if ei < 0 { return false; }
    let e = entries[ei];
    raw_tmp.resize(e.bytes, 0);
    let _ = goose_file_pread(fd, dense_sec_off + e.off, raw_tmp);
    if e.fmt == 2 {
        let n = e.bytes / 4;
        f_tmp.resize(n, 0.0);
        for i in 0..n { f_tmp[i] = rd_f32(raw_tmp, i * 4); }
        vk_upload_f32_at(buf, elem_off * 4, f_tmp);
    } else if e.fmt == 4 {
        let n = e.bytes / 2;
        f_tmp.resize(n, 0.0);
        for i in 0..n {
            let u = (raw_tmp[i * 2] as u32) | ((raw_tmp[i * 2 + 1] as u32) << 8);
            f_tmp[i] = qdf2_bf16_to_f32(u);
        }
        vk_upload_f32_at(buf, elem_off * 4, f_tmp);
    } else if e.fmt == 5 {
        let n = e.bytes / 2;
        f_tmp.resize(n, 0.0);
        for i in 0..n {
            let u = (raw_tmp[i * 2] as i64) | ((raw_tmp[i * 2 + 1] as i64) << 8);
            f_tmp[i] = f16_lut[u];
        }
        vk_upload_f32_at(buf, elem_off * 4, f_tmp);
    }
    return true;
}

// Stream BF16/F32 tensor from `dense` section, pack to FP16 u32s, upload at `u32_off`.
fn bsl_upload_dense_f16(
    fd: i64, dense_sec_off: i64, idx_txt: const u8[:], entries: const DenseIdxEntry[:],
    name: const u8[:], buf: i64, u32_off: i64,
    raw_tmp: u8[>..]&, u_tmp: u32[>..]&
) -> bool {
    let ei = bsl_find_dense(idx_txt, entries, name);
    if ei < 0 { return false; }
    let e = entries[ei];
    raw_tmp.resize(e.bytes, 0);
    let _ = goose_file_pread(fd, dense_sec_off + e.off, raw_tmp);
    if e.fmt == 4 {
        let nh = e.bytes / 4;
        u_tmp.resize(nh, 0);
        for i in 0..nh {
            let b0 = (raw_tmp[i * 4] as u32) | ((raw_tmp[i * 4 + 1] as u32) << 8);
            let b1 = (raw_tmp[i * 4 + 2] as u32) | ((raw_tmp[i * 4 + 3] as u32) << 8);
            u_tmp[i] = bsl_f32_to_f16(qdf2_bf16_to_f32(b0)) | (bsl_f32_to_f16(qdf2_bf16_to_f32(b1)) << 16);
        }
        vk_upload_u32_at(buf, u32_off * 4, u_tmp);
    } else if e.fmt == 2 {
        let nh = e.bytes / 8;
        u_tmp.resize(nh, 0);
        for i in 0..nh {
            u_tmp[i] = bsl_f32_to_f16(rd_f32(raw_tmp, i * 8)) | (bsl_f32_to_f16(rd_f32(raw_tmp, i * 8 + 4)) << 16);
        }
        vk_upload_u32_at(buf, u32_off * 4, u_tmp);
    }
    return true;
}

// Stream per-row INT8 tensor from `dense_i8` section directly into (b_w, b_sc)!
fn bsl_upload_i8(
    fd: i64, sec_off: i64, meta: const u8[:], sec_pos: i64, name: const u8[:],
    N: i64, K: i64, b_w: i64, w_u32_off: i64, b_sc: i64, s_f32_off: i64,
    raw_tmp: u8[>..]&, u_tmp: u32[>..]&, f_tmp: f32[>..]&
) -> bool {
    var qname: u8[>..] = [];
    format(qname, "\"", name, "\"");
    let p = qdf2_find_substr(meta, sec_pos, qname);
    if p < 0 { return false; }
    let w_off = qdf2_parse_i64_after(meta, p, "\"offset\"");
    let s_off = qdf2_parse_i64_after(meta, p, "\"scales_offset\"");
    if w_off < 0 || s_off < 0 { return false; }

    let n_bytes = N * K;
    raw_tmp.resize(n_bytes, 0);
    let _ = goose_file_pread(fd, sec_off + w_off, raw_tmp);
    let n_u32 = n_bytes / 4;
    u_tmp.resize(n_u32, 0);
    for i in 0..n_u32 { u_tmp[i] = rd_u32(raw_tmp, i * 4) as u32; }
    vk_upload_u32_at(b_w, w_u32_off * 4, u_tmp);

    raw_tmp.resize(N * 4, 0);
    let _ = goose_file_pread(fd, sec_off + s_off, raw_tmp);
    f_tmp.resize(N, 0.0);
    for i in 0..N { f_tmp[i] = rd_f32(raw_tmp, i * 4); }
    vk_upload_f32_at(b_sc, s_f32_off * 4, f_tmp);
    return true;
}

// Stream per-row FP8 E4M3FN tensor from `hc_fp8` section -> per-row INT8 DP4A (b_w, b_sc)!
fn bsl_upload_fp8(
    fd: i64, sec_off: i64, meta: const u8[:], sec_pos: i64, name: const u8[:],
    N: i64, K: i64, b_w: i64, w_u32_off: i64, b_sc: i64, s_f32_off: i64,
    e4m3_lut: const f32[:],
    raw_tmp: u8[>..]&, u_tmp: u32[>..]&, f_tmp: f32[>..]&
) -> bool {
    var qname: u8[>..] = [];
    format(qname, "\"", name, "\"");
    let p = qdf2_find_substr(meta, sec_pos, qname);
    if p < 0 { return false; }
    let w_off = qdf2_parse_i64_after(meta, p, "\"codes\"");
    let s_off = qdf2_parse_i64_after(meta, p, "\"scales\"");
    if w_off < 0 || s_off < 0 { return false; }

    let n_bytes = N * K;
    raw_tmp.resize(n_bytes, 0);
    let _ = goose_file_pread(fd, sec_off + w_off, raw_tmp);
    let n_u32 = n_bytes / 4;
    u_tmp.resize(n_u32, 0);
    f_tmp.resize(N, 0.0);

    var s_raw: u8[>..] = []; s_raw.resize(N * 2, 0);
    let _ = goose_file_pread(fd, sec_off + s_off, s_raw);

    let k4 = K / 4;
    for r in 0..N {
        let rb = r * K;
        var amax: f32 = 0.0;
        for k in 0..K {
            let v = e4m3_lut[raw_tmp[rb + k] as i64];
            let av = if v < 0.0 { -v } else { v };
            if av > amax { amax = av; }
        }
        let inv = if amax > 1.0e-12 { 127.0 / amax } else { 0.0 };
        let ub = r * k4;
        for j in 0..k4 {
            let k = rb + j * 4;
            var q0 = floor(e4m3_lut[raw_tmp[k]     as i64] * inv + 0.5) as i32;
            var q1 = floor(e4m3_lut[raw_tmp[k + 1] as i64] * inv + 0.5) as i32;
            var q2 = floor(e4m3_lut[raw_tmp[k + 2] as i64] * inv + 0.5) as i32;
            var q3 = floor(e4m3_lut[raw_tmp[k + 3] as i64] * inv + 0.5) as i32;
            if q0 > 127 { q0 = 127; } if q0 < -127 { q0 = -127; }
            if q1 > 127 { q1 = 127; } if q1 < -127 { q1 = -127; }
            if q2 > 127 { q2 = 127; } if q2 < -127 { q2 = -127; }
            if q3 > 127 { q3 = 127; } if q3 < -127 { q3 = -127; }
            u_tmp[ub + j] = ((q0 & 255) as u32) | (((q1 & 255) as u32) << 8)
                          | (((q2 & 255) as u32) << 16) | (((q3 & 255) as u32) << 24);
        }
        let su = (s_raw[r * 2] as u32) | ((s_raw[r * 2 + 1] as u32) << 8);
        f_tmp[r] = qdf2_bf16_to_f32(su) * (amax / 127.0);
    }
    vk_upload_u32_at(b_w, w_u32_off * 4, u_tmp);
    vk_upload_f32_at(b_sc, s_f32_off * 4, f_tmp);
    return true;
}

// Host-side Q8_0 token_embd lookup -> single [2048] slice at `off` (in-RAM `emb_tbl` -> zero pread!)
fn bsl_embed_lookup_single(
    emb_tbl: const u8[:], tok: u32,
    out: f32[>..]&, off: i64, f16_lut: const f32[:]
) {
    let rbase = (tok as i64) * 2176;
    for g in 0..64 {
        let boff = rbase + g * 34;
        let d16 = (emb_tbl[boff] as i64) | ((emb_tbl[boff + 1] as i64) << 8);
        let d = f16_lut[d16];
        for j in 0..32 {
            var q = emb_tbl[boff + 2 + j] as i32;
            if q >= 128 { q = q - 256; }
            out[off + g * 32 + j] = (q as f32) * d;
        }
    }
}

// Host-side Q8_0 token_embd lookup -> 4-stream HC [8192] (in-RAM `emb_tbl` -> zero pread!)
fn bsl_embed_lookup(
    emb_tbl: const u8[:], tok: u32,
    hc_out: f32[>..]&, f16_lut: const f32[:]
) {
    let rbase = (tok as i64) * 2176;
    for g in 0..64 {
        let boff = rbase + g * 34;
        let d16 = (emb_tbl[boff] as i64) | ((emb_tbl[boff + 1] as i64) << 8);
        let d = f16_lut[d16];
        for j in 0..32 {
            var q = emb_tbl[boff + 2 + j] as i32;
            if q >= 128 { q = q - 256; }
            let v = (q as f32) * d;
            let idx = g * 32 + j;
            hc_out[idx]        = v;
            hc_out[2048 + idx] = v;
            hc_out[4096 + idx] = v;
            hc_out[6144 + idx] = v;
        }
    }
}

// Host-side IQ4_NL PLE/Engram n-gram hash + 16-row lookup (72 B/row) with 65,536-slot RAM cache -> F32 [2048]
fn bsl_ple_lookup_f32(
    fd: i64, ple_file_off: i64, ple_mmap: i64,
    hist: const u32[:], n_hist: i64, cur_tok: u32,
    row_raw: u8[>..]&, out_f32: f32[>..]&, f16_lut: const f32[:],
    ple_ckey: i64[>..]&, ple_cval: u8[>..]&
) {
    let eos: u64 = 248044;
    let c0: u64 = cur_tok as u64;
    var c1: u64 = eos;
    var c2: u64 = eos;
    if n_hist >= 1 {
        let t1 = hist[n_hist - 1] as u64;
        if t1 != eos {
            c1 = t1;
            if n_hist >= 2 {
                let t2 = hist[n_hist - 2] as u64;
                if t2 != eos { c2 = t2; }
            }
        }
    }
    let m0: u64 = 23703573157769;
    let m1: u64 = 20109073645365;
    let m2: u64 = 8052911324071;
    let mix2 = (c0 * m0) ^ (c1 * m1);
    let mix3 = mix2 ^ (c2 * m2);

    let offsets: i64[16] = [
        0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
        80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747
    ];
    let vocabs: u64[16] = [
        10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
        10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339
    ];
    let iq4: f32[16] = [
        -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0,
           1.0,   13.0,  25.0,  38.0,  53.0,  69.0,  89.0, 113.0
    ];

    for h in 0..16 {
        let mix = if h < 8 { mix2 } else { mix3 };
        let row_id = ((mix % vocabs[h]) as i64) + offsets[h];
        let cslot = ((row_id * 2654435761) >> 16) & 65535;
        let cbase = cslot * 72;
        if ple_ckey[cslot] == row_id {
            for k in 0..72 { row_raw[k] = ple_cval[cbase + k]; }
        } else {
            if ple_mmap != 0 {
                let _ = goose_mmap_read(ple_mmap, row_id * 72, row_raw);
            } else {
                let _ = goose_file_pread(fd, ple_file_off + row_id * 72, row_raw);
            }
            ple_ckey[cslot] = row_id;
            for k in 0..72 { ple_cval[cbase + k] = row_raw[k]; }
        }
        let base_o = h * 128;
        for blk in 0..4 {
            let bo = blk * 18;
            let d16 = (row_raw[bo] as i64) | ((row_raw[bo + 1] as i64) << 8);
            let d = f16_lut[d16];
            let o0 = base_o + blk * 32;
            for j in 0..16 {
                let b = row_raw[bo + 2 + j] as i64;
                out_f32[o0 + j]      = iq4[b & 15] * d;
                out_f32[o0 + 16 + j] = iq4[(b >> 4) & 15] * d;
            }
        }
    }
}

// Parallel B=8 IQ4_NL PLE/Engram lookup: zero-syscall mmap when mapped, else parallel NVMe pread!
fn bsl_ple_lookup_b8(
    fd: i64, ple_file_off: i64, ple_mmap: i64,
    hist: const u32[:], cand: const u32[:],
    out_b8: f32[>..]&, f16_lut: const f32[:],
    ple_ckey: i64[>..]&, ple_cval: u8[>..]&
) {
    let eos: u64 = 248044;
    let m0: u64 = 23703573157769;
    let m1: u64 = 20109073645365;
    let m2: u64 = 8052911324071;
    let offsets: i64[16] = [
        0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
        80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747
    ];
    let vocabs: u64[16] = [
        10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
        10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339
    ];
    let iq4: f32[16] = [
        -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0,
           1.0,   13.0,  25.0,  38.0,  53.0,  69.0,  89.0, 113.0
    ];

    var row_ids: i64[128] = [0; 128];
    var is_miss: u8[128] = [0; 128];
    var raw_rows: u8[72][128] = [[0; 72]; 128]; // 128 x 72 bytes (disjoint per-row for par for!)
    let nh = hist.len;
    for b in 0..8 {
        let c0: u64 = cand[b] as u64;
        var c1: u64 = eos;
        var c2: u64 = eos;
        if b == 0 {
            if nh >= 1 {
                let t1 = hist[nh - 1] as u64;
                if t1 != eos {
                    c1 = t1;
                    if nh >= 2 { let t2 = hist[nh - 2] as u64; if t2 != eos { c2 = t2; } }
                }
            }
        } else if b == 1 {
            let t1 = cand[0] as u64;
            if t1 != eos {
                c1 = t1;
                if nh >= 1 { let t2 = hist[nh - 1] as u64; if t2 != eos { c2 = t2; } }
            }
        } else {
            let t1 = cand[b - 1] as u64;
            if t1 != eos {
                c1 = t1;
                let t2 = cand[b - 2] as u64;
                if t2 != eos { c2 = t2; }
            }
        }
        let mix2 = (c0 * m0) ^ (c1 * m1);
        let mix3 = mix2 ^ (c2 * m2);
        for h in 0..16 {
            let idx = b * 16 + h;
            let mix = if h < 8 { mix2 } else { mix3 };
            let rid = ((mix % vocabs[h]) as i64) + offsets[h];
            row_ids[idx] = rid;
            let cslot = ((rid * 2654435761) >> 16) & 65535;
            if ple_ckey[cslot] == rid {
                let cbase = cslot * 72;
                for k in 0..72 { raw_rows[idx][k] = ple_cval[cbase + k]; }
            } else {
                is_miss[idx] = 1;
            }
        }
    }

    // Read misses: direct memcpy when prefaulted in RAM (~5 us, zero thread wakeup!), parallel otherwise
    if ple_mmap != 0 && goose_mmap_is_warm() != 0 {
        for idx in 0..128 {
            if is_miss[idx] != 0 {
                let _ = goose_mmap_read(ple_mmap, row_ids[idx] * 72, raw_rows[idx]);
            }
        }
    } else {
        par for &row, idx in raw_rows {
            if is_miss[idx] != 0 {
                let rid = row_ids[idx];
                if ple_mmap != 0 {
                    let _ = goose_mmap_read(ple_mmap, rid * 72, row);
                } else {
                    let _ = goose_file_pread(fd, ple_file_off + rid * 72, row);
                }
            }
        }
    }

    // Update cache & dequantize IQ4_NL -> out_b8[8 * 2048]
    for idx in 0..128 {
        if is_miss[idx] != 0 {
            let rid = row_ids[idx];
            let cslot = ((rid * 2654435761) >> 16) & 65535;
            ple_ckey[cslot] = rid;
            let cbase = cslot * 72;
            for k in 0..72 { ple_cval[cbase + k] = raw_rows[idx][k]; }
        }
        let b = idx >> 4;
        let h = idx & 15;
        let base_o = b * 2048 + h * 128;
        for blk in 0..4 {
            let bo = blk * 18;
            let d16 = (raw_rows[idx][bo] as i64) | ((raw_rows[idx][bo + 1] as i64) << 8);
            let d = f16_lut[d16];
            let o0 = base_o + blk * 32;
            for j in 0..16 {
                let byte_v = raw_rows[idx][bo + 2 + j] as i64;
                out_b8[o0 + j]      = iq4[byte_v & 15] * d;
                out_b8[o0 + 16 + j] = iq4[(byte_v >> 4) & 15] * d;
            }
        }
    }
}

// Single-row Q8_0 token_embd lookup into a disjoint 2048-float slice (for parallel batch prefill!)
fn bsl_embed_lookup_row(
    emb_tbl: const u8[:], tok: u32,
    out_row: f32[:], f16_lut: const f32[:]
) {
    let rbase = (tok as i64) * 2176;
    for g in 0..64 {
        let boff = rbase + g * 34;
        let d16 = (emb_tbl[boff] as i64) | ((emb_tbl[boff + 1] as i64) << 8);
        let d = f16_lut[d16];
        for j in 0..32 {
            var q = emb_tbl[boff + 2 + j] as i32;
            if q >= 128 { q = q - 256; }
            out_row[g * 32 + j] = (q as f32) * d;
        }
    }
}

fn bsl_embed_lookup_batch(
    emb_tbl: const u8[:], toks: const u32[:], nv: i64,
    out_emb: f32[>..]&, f16_lut: distinct const f32[:]
) {
    if nv <= 0 { return; }
    let dst = out_emb[0 .. nv * 2048];
    par for b in 0..nv {
        bsl_embed_lookup_row(emb_tbl, toks[b], dst.chunk(b, nv), f16_lut);
    }
}

fn bsl_ple_dequant_tok(
    raw_all: const u8[:], b: i64, out_row: f32[:], f16_lut: const f32[:]
) {
    let iq4: f32[16] = [
        -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0,
           1.0,   13.0,  25.0,  38.0,  53.0,  69.0,  89.0, 113.0
    ];
    for h in 0..16 {
        let rbase = (b * 16 + h) * 72;
        let base_o = h * 128;
        for blk in 0..4 {
            let bo = rbase + blk * 18;
            let d16 = (raw_all[bo] as i64) | ((raw_all[bo + 1] as i64) << 8);
            let d = f16_lut[d16];
            let o0 = base_o + blk * 32;
            for j in 0..16 {
                let bv = raw_all[bo + 2 + j] as i64;
                out_row[o0 + j]      = iq4[bv & 15] * d;
                out_row[o0 + 16 + j] = iq4[(bv >> 4) & 15] * d;
            }
        }
    }
}

// Batched B<=512 IQ4_NL PLE/Engram lookup: ONE parallel pread + ONE parallel dequant across all nv tokens!
fn bsl_ple_lookup_batch(
    fd: i64, ple_file_off: i64, ple_mmap: i64,
    hist: const u32[:], toks: const u32[:], nv: i64,
    out_ple: f32[>..]&, f16_lut: distinct const f32[:],
    ple_ckey: i64[>..]&, ple_cval: u8[>..]&
) {
    if nv <= 0 { return; }
    let eos: u64 = 248044;
    let m0: u64 = 23703573157769;
    let m1: u64 = 20109073645365;
    let m2: u64 = 8052911324071;
    let offsets: i64[16] = [
        0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
        80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747
    ];
    let vocabs: u64[16] = [
        10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
        10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339
    ];
    let n_rows = nv * 16;
    var row_ids: i64[>..] = []; row_ids.resize(n_rows, 0);
    var is_miss: u8[>..] = []; is_miss.resize(n_rows, 0);
    var raw_all: u8[>..] = []; raw_all.resize(n_rows * 72, 0);
    let nh = hist.len;
    var n_miss: i64 = 0;

    for b in 0..nv {
        let c0: u64 = toks[b] as u64;
        var c1: u64 = eos;
        var c2: u64 = eos;
        if b == 0 {
            if nh >= 1 {
                let t1 = hist[nh - 1] as u64;
                if t1 != eos {
                    c1 = t1;
                    if nh >= 2 { let t2 = hist[nh - 2] as u64; if t2 != eos { c2 = t2; } }
                }
            }
        } else if b == 1 {
            let t1 = toks[0] as u64;
            if t1 != eos {
                c1 = t1;
                if nh >= 1 { let t2 = hist[nh - 1] as u64; if t2 != eos { c2 = t2; } }
            }
        } else {
            let t1 = toks[b - 1] as u64;
            if t1 != eos {
                c1 = t1;
                let t2 = toks[b - 2] as u64;
                if t2 != eos { c2 = t2; }
            }
        }
        let mix2 = (c0 * m0) ^ (c1 * m1);
        let mix3 = mix2 ^ (c2 * m2);
        for h in 0..16 {
            let idx = b * 16 + h;
            let mix = if h < 8 { mix2 } else { mix3 };
            let rid = ((mix % vocabs[h]) as i64) + offsets[h];
            row_ids[idx] = rid;
            let cslot = ((rid * 2654435761) >> 16) & 65535;
            if ple_ckey[cslot] == rid {
                let cbase = cslot * 72;
                let rbase = idx * 72;
                for k in 0..72 { raw_all[rbase + k] = ple_cval[cbase + k]; }
            } else {
                is_miss[idx] = 1;
                n_miss = n_miss + 1;
            }
        }
    }

    if n_miss > 0 {
        let raw_sl = raw_all[0 .. n_rows * 72];
        par for idx in 0..n_rows {
            if is_miss[idx] != 0 {
                if ple_mmap != 0 {
                    let _ = goose_mmap_read(ple_mmap, row_ids[idx] * 72, raw_sl.chunk(idx, n_rows));
                } else {
                    let _ = goose_file_pread(fd, ple_file_off + row_ids[idx] * 72, raw_sl.chunk(idx, n_rows));
                }
            }
        }
        for idx in 0..n_rows {
            if is_miss[idx] != 0 {
                let rid = row_ids[idx];
                let cslot = ((rid * 2654435761) >> 16) & 65535;
                ple_ckey[cslot] = rid;
                let cbase = cslot * 72;
                let rbase = idx * 72;
                for k in 0..72 { ple_cval[cbase + k] = raw_all[rbase + k]; }
            }
        }
    }

    let out_sl = out_ple[0 .. nv * 2048];
    par for b in 0..nv {
        bsl_ple_dequant_tok(raw_all, b, out_sl.chunk(b, nv), f16_lut);
    }
}

// Basalt-style SuffixDrafter: find longest recent suffix match (>= 3 tokens) ending at `anchor`!
fn bsl_suffix_draft(hist: const u32[:], anchor: u32, out_cand: u32[:]) -> bool {
    let n = hist.len;
    if n < 4 { return false; }
    let t1 = hist[n - 1];
    let t2 = hist[n - 2];
    var best_pos: i64 = -1;
    var best_len: i64 = 0;
    var i = n - 2;
    while i >= 2 {
        if hist[i] == anchor && hist[i - 1] == t1 && hist[i - 2] == t2 {
            var mlen: i64 = 3;
            while i - mlen >= 0 && n - mlen >= 0 && mlen < 16 && hist[i - mlen] == hist[n - mlen] {
                mlen = mlen + 1;
            }
            if mlen > best_len && i + 1 < n {
                best_len = mlen;
                best_pos = i;
                if best_len >= 8 { break; }
            }
        }
        i = i - 1;
    }
    if best_pos < 0 { return false; }
    out_cand[0] = anchor;
    for k in 1..8 {
        if best_pos + k < n { out_cand[k] = hist[best_pos + k]; }
        else { out_cand[k] = 248077; }
    }
    return true;
}

// Parse `tokenizer/vocab.json` into id -> token byte spans for fast UTF-8 decoding!
fn bsl_parse_vocab_json(
    raw: const u8[:], V: i64,
    tok_off: i64[>..]&, tok_len: i64[>..]&
) {
    tok_off.resize(V, 0);
    tok_len.resize(V, 0);
    var i: i64 = 0;
    while i < raw.len {
        if raw[i] == 34 {
            let s0 = i + 1;
            var j = s0;
            while j < raw.len {
                if raw[j] == 92 { j = j + 2; }
                else if raw[j] == 34 { break; }
                else { j = j + 1; }
            }
            let slen = j - s0;
            var k = j + 1;
            while k < raw.len && (raw[k] == 32 || raw[k] == 58 || raw[k] == 9) { k = k + 1; }
            var id: i64 = 0;
            var has_d = false;
            while k < raw.len && raw[k] >= 48 && raw[k] <= 57 {
                id = id * 10 + ((raw[k] - 48) as i64);
                has_d = true;
                k = k + 1;
            }
            if has_d && id >= 0 && id < V {
                tok_off[id] = s0;
                tok_len[id] = slen;
            }
            i = k;
        } else {
            i = i + 1;
        }
    }
}

// Decode a single token from `vocab.json` (JSON-unescape + GPT-2 byte-level UTF-8 decode).
fn bsl_append_token(vocab_raw: const u8[:], tok_off: const i64[:], tok_len: const i64[:], tid: u32, out: u8[>..]&) {
    let id = tid as i64;
    if id < 0 || id >= tok_off.len { return; }
    let s0 = tok_off[id];
    let sl = tok_len[id];
    if sl <= 0 { return; }
    // First JSON-unescape into tmp
    var tmp: u8[>..] = [];
    var i: i64 = 0;
    while i < sl {
        let c = vocab_raw[s0 + i];
        if c == 92 && i + 1 < sl {
            let nx = vocab_raw[s0 + i + 1];
            if nx == 110 { tmp.push(10); i = i + 2; }
            else if nx == 114 { tmp.push(13); i = i + 2; }
            else if nx == 116 { tmp.push(9); i = i + 2; }
            else if nx == 34 || nx == 92 || nx == 47 { tmp.push(nx); i = i + 2; }
            else if nx == 117 && i + 5 < sl {
                // \uXXXX -> UTF-8
                var cp: u32 = 0;
                for h in 0..4 {
                    let hc = vocab_raw[s0 + i + 2 + h];
                    var hv: u32 = 0;
                    if hc >= 48 && hc <= 57 { hv = (hc - 48) as u32; }
                    else if hc >= 65 && hc <= 70 { hv = (hc - 55) as u32; }
                    else if hc >= 97 && hc <= 102 { hv = (hc - 87) as u32; }
                    cp = (cp << 4) | hv;
                }
                if cp < 128 { tmp.push(cp as u8); }
                else if cp < 2048 {
                    tmp.push((0xC0 | (cp >> 6)) as u8);
                    tmp.push((0x80 | (cp & 63)) as u8);
                } else {
                    tmp.push((0xE0 | (cp >> 12)) as u8);
                    tmp.push((0x80 | ((cp >> 6) & 63)) as u8);
                    tmp.push((0x80 | (cp & 63)) as u8);
                }
                i = i + 6;
            } else { tmp.push(nx); i = i + 2; }
        } else {
            tmp.push(c);
            i = i + 1;
        }
    }
    // Exact inverse of GPT-2/HF bytes_to_unicode():
    //   U+0021..U+007E, U+00A1..U+00AC, U+00AE..U+00FF (0xC2/0xC3) -> raw byte == cp
    //   U+0100..U+0120 (256..288) -> cp - 256 (0..32: control chars, tab, newline, space)
    //   U+0121..U+0142 (289..322) -> cp - 162 (127..160: DEL + C1 bytes used in multi-byte UTF-8)
    //   U+0143         (323)      -> 173      (soft hyphen)
    var k: i64 = 0;
    while k < tmp.len {
        let b0 = tmp[k];
        if (b0 & 0xE0) == 0xC0 && k + 1 < tmp.len {
            let b1 = tmp[k + 1];
            let cp = (((b0 & 0x1F) as i64) << 6) | ((b1 & 0x3F) as i64);
            if cp >= 256 && cp <= 288 {
                out.push((cp - 256) as u8);
                k = k + 2;
                continue;
            } else if cp >= 289 && cp <= 322 {
                out.push((cp - 162) as u8);
                k = k + 2;
                continue;
            } else if cp == 323 {
                out.push(173);
                k = k + 2;
                continue;
            } else if cp >= 161 && cp <= 255 {
                out.push(cp as u8);
                k = k + 2;
                continue;
            }
        }
        out.push(b0);
        k = k + 1;
    }
}

// Loads the BPE tokenizer from the `.basalt` tokenizer sections. Returns false when one is missing.
fn bsl_load_tokenizer(
    fd: i64, bf: const BasaltFile&,
    vocab_raw: const u8[:], tok_off: const i64[:], tok_len: const i64[:],
    tok: BpeTok&
) -> bool {
    let si_mrg = basalt_find_section(bf, "tokenizer/merges.txt");
    let si_typ = basalt_find_section(bf, "tokenizer/token_type.json");
    if si_mrg < 0 || si_typ < 0 { return false; }
    var buf: u8[>..] = [];
    for id in 0..tok_off.len {
        buf.resize(0, 0);
        bsl_append_token(vocab_raw, tok_off, tok_len, id as u32, buf);
        bpe_add_token(tok, buf);
    }
    bpe_index_tokens(tok);
    buf.resize(bf.sections[si_typ].bytes, 0);
    if goose_file_pread(fd, bf.sections[si_typ].offset, buf) != buf.len { return false; }
    bpe_mark_specials(tok, buf);
    buf.resize(bf.sections[si_mrg].bytes, 0);
    if goose_file_pread(fd, bf.sections[si_mrg].offset, buf) != buf.len { return false; }
    bpe_load_merges(tok, buf);
    return true;
}

// Vendor-agnostic discrete-GPU clock & PCIe wake-up (Slot 100).
// Skipped when `!has_wake` (Apple Silicon unified memory). Exits once clocks stabilize
// after >= 45 ms or total wall time hits 80 ms so slower GPUs never stall startup.
fn bsl_wake_gpu_p0(has_wake: bool) {
    if !has_wake { return; }
    vk_cmd_select(100);
    let t0 = clock_ns();
    var best = vk_cmd_resubmit_timed() / 1.0e6;
    var prev = best;
    var stable: i64 = 0;
    var tries: i64 = 0;
    while tries < 64 {
        let elapsed_ms = ((clock_ns() - t0) as f64) / 1.0e6;
        if elapsed_ms >= 120.0 { break; }
        let cur = vk_cmd_resubmit_timed() / 1.0e6;
        if cur < best { best = cur; }
        if elapsed_ms >= 70.0 && cur >= prev * 0.97 && cur <= best * 1.04 {
            stable = stable + 1;
            if stable >= 2 { break; }
        } else {
            stable = 0;
        }
        prev = cur;
        tries = tries + 1;
    }
}

struct B8LayerPipes {
    is_gdn: bool,
    gl_id: u32,
    hn1: i64, ad: i64, ai: i64, au: i64, cap: i64,
    p0: i64, p1: i64, p2: i64, p3: i64, p4: i64, p5: i64, qr: i64,
    cnf: i64, fd: i64, fi: i64, fu: i64,
    rt: i64, sg: i64, shgu: i64, rt_plan: i64,
    shd: i64, mgu: i64, mdn: i64, dbw: i64, cnn: i64,
    ix: BslIxPipes, ix_at: i64,
}

fn bsl_run_b8_hybrid_40l(
    L: i64, V: i64, host_bank_cap: i64, blob_u32: i64, cpu_max_t: i64,
    p8_hn0: i64, p8_q_hcn: i64, p8_ple_k: i64, p8_ple_v: i64, p8_ple_st: i64,
    p8_od: i64, p8_ou: i64, p8_lm: i64, p8_a1: i64, p8_a2: i64,
    lp: const B8LayerPipes[:],
    slot_map: const u32[:], host_exp: const u32[:], ue4m3_half_lut: const f32[256],
    b8_cur: i64, b8_top_ids: i64, b8_top_w: i64, b8_dn_tmp: i64,
    top_ids_h: u32[:], top_w_h: f32[:], cur_h: f32[:],
    x_pack: f32[:], tw_pack: f32[:], y_mid: distinct f32[:], y_out: distinct f32[:],
    c_hidx: i64[:], c_cnt: i64[:], c_ts: i64[:]
) -> f64 {
    let t0 = clock_ns();
    var emap: i64[256] = [-1; 256];
    var g_eid: i64[64] = [0; 64];
    var g_cnt: i64[64] = [0; 64];
    var g_ts: i64[512] = [0; 512];

    for l in 0..L {
        let p = lp[l];
        vk_cmd_select(106);
        vk_cmd_begin();
        if l == 0 {
            vk_cmd_dispatch(p8_hn0, 4, 8, 1); vk_cmd_barrier();
        } else {
            vk_cmd_dispatch(lp[l - 1].cnn, 4, 8, 1); vk_cmd_barrier();
        }
        if l == 1 {
            vk_cmd_dispatch(p8_ple_k, 2048, 1, 1);
            vk_cmd_dispatch(p8_ple_v, 512, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p8_ple_st, 4, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p.hn1, 4, 8, 1); vk_cmd_barrier();
        }
        if l == 0 || l == 1 {
            vk_cmd_dispatch(p8_q_hcn, 32, 8, 1); vk_cmd_barrier();
        }
        vk_cmd_dispatch(p.ad, 256, 1, 1);
        vk_cmd_dispatch(p.ai, 4, 8, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p.au, 128, 1, 1); vk_cmd_barrier();
        if p.cap >= 0 {
            vk_cmd_dispatch(p.cap, 8, 8, 1);
        }
        if p.is_gdn {
            vk_cmd_dispatch(p.p0, 192, 1, 1);
            vk_cmd_dispatch(p.p1, 16, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p.p2, 32, 8, 1);
            vk_cmd_dispatch(p.p3, 32, 4, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p.p4, 32, 8, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p.p5, 512, 1, 1); vk_cmd_barrier();
        } else {
            vk_cmd_dispatch(p.p0, 128, 1, 1);
            vk_cmd_dispatch(p.p1, 128, 1, 1);
            vk_cmd_dispatch(p.p2, 128, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p.p3, 2, 8, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p.p4, 16, 8, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p.p5, 512, 1, 1); vk_cmd_barrier();
        }
        vk_cmd_dispatch(p.cnf, 4, 8, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p.fd, 256, 1, 1);
        vk_cmd_dispatch(p.fi, 4, 8, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p.fu, 128, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p.rt, 256, 1, 1);
        vk_cmd_dispatch(p.sg, 1, 8, 1);
        vk_cmd_dispatch(p.shgu, 32, 1, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p.rt_plan, 1, 1, 1);
        vk_cmd_end();
        let _ = vk_cmd_resubmit_timed();

        vk_cmd_select(107);
        vk_cmd_begin();
        vk_cmd_dispatch(p.shd, 512, 1, 1);
        vk_cmd_dispatch(p.mgu, 64, 64, 1); vk_cmd_barrier();
        vk_cmd_dispatch(p.mdn, 64, 64, 1);
        vk_cmd_end();
        let _ = vk_cmd_submit_async();

        vk_download_u32(b8_top_ids, top_ids_h);
        vk_download_f32(b8_top_w, top_w_h);
        var ng: i64 = 0;
        for i in 0..64 {
            let eid = top_ids_h[i] as i64;
            if eid >= 256 { continue; }
            let f = emap[eid];
            if f < 0 {
                emap[eid] = ng;
                g_eid[ng] = eid;
                g_cnt[ng] = 1;
                g_ts[ng * 8] = i;
                ng = ng + 1;
            } else {
                let c = g_cnt[f];
                if c < 8 { g_ts[f * 8 + c] = i; g_cnt[f] = c + 1; }
            }
        }
        var n_cpu: i64 = 0;
        for g in 0..ng {
            let eid = g_eid[g];
            emap[eid] = -1;
            let c = g_cnt[g];
            let sm = slot_map[l * 256 + eid];
            let bank = (sm >> 16) as i64;
            if bank >= 4 && c <= cpu_max_t {
                let h_idx = (if bank == 4 { 0 } else { host_bank_cap }) + ((sm & 65535) as i64);
                c_hidx[n_cpu] = h_idx;
                c_cnt[n_cpu] = c;
                for j in 0..c { c_ts[n_cpu * 8 + j] = g_ts[g * 8 + j]; }
                n_cpu = n_cpu + 1;
            }
        }
        if n_cpu > 0 {
            vk_download_f32(b8_cur, cur_h);
            for ci in 0..n_cpu {
                let cnt = c_cnt[ci];
                for j in 0..cnt {
                    let ts = c_ts[ci * 8 + j];
                    let tok = ts >> 3;
                    tw_pack[ci * 8 + j] = top_w_h[ts];
                    let src_b = tok * 2048;
                    let dst_b = (ci * 8 + j) * 2048;
                    for d in 0..2048 { x_pack[dst_b + d] = cur_h[src_b + d]; }
                }
            }
            par for ci in 0..n_cpu {
                let h_idx = c_hidx[ci];
                let cnt = c_cnt[ci];
                let xc = x_pack.chunk(ci, 64);
                let tc = tw_pack.chunk(ci, 64);
                let mc = y_mid.chunk(ci, 64);
                let oc = y_out.chunk(ci, 64);
                cpu_nvfp4_expert_multi(host_exp, h_idx * blob_u32, xc, tc, cnt, ue4m3_half_lut, mc, oc);
            }
        }
        let _ = vk_cmd_wait();
        if n_cpu > 0 {
            for ci in 0..n_cpu {
                let cnt = c_cnt[ci];
                for j in 0..cnt {
                    let ts = c_ts[ci * 8 + j];
                    let ob = (ci * 8 + j) * 2048;
                    vk_upload_f32_at(b8_dn_tmp, ts * 2048 * 4, y_out[ob .. ob + 2048]);
                }
            }
        }
    }

    vk_cmd_select(106);
    vk_cmd_begin();
    vk_cmd_dispatch(lp[L - 1].cnn, 4, 8, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p8_od, 256, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p8_ou, 128, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p8_lm, (V / 64) as u32, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p8_a1, 64, 8, 1); vk_cmd_barrier();
    vk_cmd_dispatch(p8_a2, 1, 8, 1);
    vk_cmd_end();
    let _ = vk_cmd_resubmit_timed();
    return ((clock_ns() - t0) as f64) / 1.0e6;
}

// Execute all 40 layers of B<=512 hybrid prefill with ping-pong Hardware Async DMA
// (Slot 16+l Part A, Slot 56+l Part B, Slot 97/98 Cold MoE, Slot 96 Final Combine).
// Returns (cold_exps, cold_toks, ok); checks every DMA/queue submit to avoid fence deadlocks.
fn bsl_run_hybrid_40l(
    L: i64, host_bank_cap: i64, blob_bytes: i64,
    b_exp4: i64, b_exp5: i64, b_exp_dma: i64,
    b64_cold_meta: i64, b64_cold_info: i64, b64_cold_ts: i64,
    b64_dma_smap0: i64, b64_dma_eid0: i64, b64_dma_cnt0: i64, b64_dma_ts0: i64, b64_dma_n0: i64,
    b64_dma_smap1: i64, b64_dma_eid1: i64, b64_dma_cnt1: i64, b64_dma_ts1: i64, b64_dma_n1: i64,
    p64_mgu_dma0: i64, p64_mdn_dma0: i64, p64_mgu_dma1: i64, p64_mdn_dma1: i64,
    cold_meta_h: u32[:], cold_info_h: u32[:], cold_ts_h: u32[:],
    dma_eid_h: u32[:], dma_cnt_h: u32[:], dma_ts_h: u32[:], dma_smap_h: u32[:]
) -> i64, i64, bool {
    var total_exps: i64 = 0;
    var total_toks: i64 = 0;
    for l in 0..L {
        vk_cmd_select(16 + l);
        if vk_cmd_resubmit_timed() < 0.0 {
            print("llama.goose [basalt]: Part A submit failed");
            return total_exps, total_toks, false;
        }
        // Launch Part B (Shared Expert + Hot VRAM MoE) asynchronously while CPU + DMA Engine run in parallel!
        vk_cmd_select(56 + l);
        if vk_cmd_submit_async() != 0 {
            print("llama.goose [basalt]: Part B async submit failed");
            return total_exps, total_toks, false;
        }
        vk_download_u32(b64_cold_meta, cold_meta_h);
        let cold_n = cold_meta_h[0] as i64;
        let cold_ts_n = cold_meta_h[1] as i64;
        if cold_n > 0 && cold_ts_n > 0 {
            total_exps = total_exps + cold_n;
            total_toks = total_toks + cold_ts_n;
            vk_download_u32(b64_cold_info, cold_info_h[0 .. cold_n * 4]);
            vk_download_u32(b64_cold_ts, cold_ts_h[0 .. cold_ts_n]);
            // Double-buffered ping-pong Hardware Async DMA (2 x 32 slots in b_exp_dma):
            // Batch 0 overlaps PCIe DMA with Hot MoE; Batch 1+ overlaps DMA with Batch 0 Cold MoE!
            var ce0: i64 = 0;
            var pp: i64 = 0;
            while ce0 < cold_n {
                var ce1 = ce0 + 32;
                if ce1 > cold_n { ce1 = cold_n; }
                let slot = pp & 1;
                if vk_dma_begin(slot) != 0 {
                    print("llama.goose [basalt]: vk_dma_begin failed");
                    return total_exps, total_toks, false;
                }
                var d_grp: i64 = 0;
                for ce in ce0..ce1 {
                    let eid   = cold_info_h[ce * 4 + 0];
                    let h_idx = cold_info_h[ce * 4 + 1] as i64;
                    let ts0   = cold_info_h[ce * 4 + 2] as i64;
                    let cnt   = cold_info_h[ce * 4 + 3] as i64;
                    let dslot = (slot * 32 + (ce - ce0)) as u32;
                    dma_smap_h[eid] = (4 << 16) | dslot;
                    let src_b = if h_idx < host_bank_cap { b_exp4 } else { b_exp5 };
                    let src_slot = if h_idx < host_bank_cap { h_idx } else { h_idx - host_bank_cap };
                    if vk_dma_copy(slot, src_b, src_slot * blob_bytes, b_exp_dma, (dslot as i64) * blob_bytes, blob_bytes) != 0 {
                        print("llama.goose [basalt]: vk_dma_copy failed");
                        return total_exps, total_toks, false;
                    }
                    var off: i64 = 0;
                    while off < cnt && d_grp < 384 {
                        let take = if cnt - off > 32 { 32 } else { cnt - off };
                        dma_eid_h[d_grp] = eid;
                        dma_cnt_h[d_grp] = take as u32;
                        for j in 0..take { dma_ts_h[d_grp * 32 + j] = cold_ts_h[ts0 + off + j]; }
                        d_grp = d_grp + 1;
                        off = off + take;
                    }
                }
                if d_grp > 0 {
                    if vk_dma_submit_signal(slot) != 0 {
                        print("llama.goose [basalt]: vk_dma_submit_signal failed");
                        return total_exps, total_toks, false;
                    }
                    if slot == 0 {
                        vk_upload_u32(b64_dma_smap0, dma_smap_h);
                        vk_upload_u32(b64_dma_eid0, dma_eid_h[0 .. d_grp]);
                        vk_upload_u32(b64_dma_cnt0, dma_cnt_h[0 .. d_grp]);
                        vk_upload_u32(b64_dma_ts0, dma_ts_h[0 .. d_grp * 32]);
                        vk_upload_u32(b64_dma_n0, [d_grp as u32]);
                    } else {
                        vk_upload_u32(b64_dma_smap1, dma_smap_h);
                        vk_upload_u32(b64_dma_eid1, dma_eid_h[0 .. d_grp]);
                        vk_upload_u32(b64_dma_cnt1, dma_cnt_h[0 .. d_grp]);
                        vk_upload_u32(b64_dma_ts1, dma_ts_h[0 .. d_grp * 32]);
                        vk_upload_u32(b64_dma_n1, [d_grp as u32]);
                    }
                    vk_cmd_select(97 + slot);
                    vk_cmd_begin();
                    vk_cmd_barrier();
                    let pmgu = if slot == 0 { p64_mgu_dma0 } else { p64_mgu_dma1 };
                    let pmdn = if slot == 0 { p64_mdn_dma0 } else { p64_mdn_dma1 };
                    vk_cmd_dispatch(pmgu, 16, d_grp as u32, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(pmdn, 32, d_grp as u32, 1);
                    vk_cmd_end();
                    if vk_cmd_submit_wait_dma(slot) != 0 {
                        print("llama.goose [basalt]: vk_cmd_submit_wait_dma failed");
                        return total_exps, total_toks, false;
                    }
                }
                ce0 = ce1;
                pp = pp + 1;
            }
        }
    }
    vk_cmd_select(96);
    if vk_cmd_resubmit_timed() < 0.0 {
        print("llama.goose [basalt]: Slot 96 final combine failed");
        return total_exps, total_toks, false;
    }
    return total_exps, total_toks, true;
}

fn run_basalt_gpu(
    model_path: const u8[:], user_prompt: const u8[:], has_prompt: bool,
    n_gen_in: i64, max_seq_in: i64, use_dflash: bool, use_mtp: bool, mtp_th: f32, prof_path: const u8[:], has_prof: bool,
    do_profile: bool, serve_port: i64, route_prior: f32, route_tail_skip: f32, cpu_moe_max_t: i64
) -> i64 {
    let fd = goose_file_open(model_path);
    if fd < 0 { print("llama.goose [basalt]: failed to open model file"); return 1; }
    var bf = BasaltFile {
        version: 0, n_sections: 0, file_bytes: 0, part: 0, extra_parts: 0,
        hdr: [], sections: [], exp_layers: [], n_expert: 256, meta_raw: []
    };
    if !basalt_open_parse(fd, bf) {
        print("llama.goose [basalt]: invalid BASALTMF header");
        goose_file_close(fd);
        return 1;
    }

    let si_dense = basalt_find_section(bf, "dense");
    let si_didx  = basalt_find_section(bf, "dense.index");
    let si_di8   = basalt_find_section(bf, "dense_i8");
    let si_hi8   = basalt_find_section(bf, "head_i8");
    let si_hcf8  = basalt_find_section(bf, "hc_fp8");
    let si_exp   = basalt_find_section(bf, "experts");
    let si_gguf  = basalt_find_section(bf, "gguf");
    let si_voc   = basalt_find_section(bf, "tokenizer/vocab.json");
    let si_mmproj = basalt_find_section(bf, "vision/mmproj");
    if si_dense < 0 || si_didx < 0 || si_di8 < 0 || si_hi8 < 0 || si_hcf8 < 0 || si_exp < 0 || si_gguf < 0 {
        basalt_print_summary(bf, model_path);
        if si_mmproj >= 0 {
            var vm: u8[>..] = [];
            format(vm, "  vision/mmproj detected: ", (bf.sections[si_mmproj].bytes / 1048576), " MiB");
            print(vm);
        }
        if si_gguf >= 0 {
            var g_hdr: u8[>..] = [];
            let g_cap = if bf.sections[si_gguf].bytes < 4194304 { bf.sections[si_gguf].bytes } else { 4194304 };
            g_hdr.resize(g_cap, 0);
            let _ = goose_file_pread(fd, bf.sections[si_gguf].offset, g_hdr);
            var egm = GgufModel {
                n_layers: 0, n_embd: 0, n_ff: 0, n_head: 0, n_head_kv: 0,
                vocab_size: 0, head_dim: 0, is_muse_glimmer: false, is_qwen4exp: false,
                bos_id: 1, eos_id: 2, rms_eps: 1.0e-5, rope_theta: 10000.0,
                alignment: 32, data_base: 0, n_tensors: 0,
                tensors: [], tok_off: [], tok_len: [], merge_off: [], merge_len: [],
                hadamard_signs: [],
                ple_mults: [0, 0, 0],
                ple_offsets: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                ple_vocabs: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
            };
            if gguf_parse(g_hdr, egm) {
                var em: u8[>..] = [];
                format(em, "  embedded GGUF: ", egm.n_layers, "L, C=", egm.n_embd, ", H=", egm.n_head, "/", egm.n_head_kv, ", H_ff=", egm.n_ff, ", V=", egm.vocab_size, ", tensors=", egm.n_tensors);
                print(em);
            }
        }
        print("llama.goose [basalt]: model uses an alternate .basalt layout (only Qwen4-35B-A3B NVFP4 execution is active in this build)");
        goose_file_close(fd);
        return 1;
    }

    let L: i64 = 40;
    let V: i64 = 248320;
    let max_seq_lim: i64 = if use_dflash { 81920 } else { 114688 };
    let max_seq_raw: i64 = if max_seq_in >= 512 { max_seq_in } else { 32768 };
    let max_seq: i64 = if max_seq_raw > max_seq_lim { max_seq_lim } else { max_seq_raw };

    if vk_init_cuda_or_vulkan() != 0 { print("llama.goose [basalt]: no usable GPU backend"); goose_file_close(fd); return 1; }
    let t_load0 = clock_ns();

    // Parse dense.index & vocab.json
    var didx_txt: u8[>..] = [];
    didx_txt.resize(bf.sections[si_didx].bytes, 0);
    let _ = goose_file_pread(fd, bf.sections[si_didx].offset, didx_txt);
    var didx: DenseIdxEntry[>..] = [];
    bsl_parse_dense_index(didx_txt, didx);

    var vocab_raw: u8[>..] = [];
    var tok_off: i64[>..] = [];
    var tok_len: i64[>..] = [];
    var bpe = BpeTok {
        split: BPE_SPLIT_QWEN, bytes: [], off: [], len: [], special: [], max_special: 0, id_ht: [],
        mrg_key: [], mrg_rank: [], mrg_id: []
    };
    if si_voc >= 0 {
        vocab_raw.resize(bf.sections[si_voc].bytes, 0);
        let _ = goose_file_pread(fd, bf.sections[si_voc].offset, vocab_raw);
        bsl_parse_vocab_json(vocab_raw, V, tok_off, tok_len);
        if !bsl_load_tokenizer(fd, bf, vocab_raw, tok_off, tok_len, bpe) {
            print("llama.goose [.basalt]: missing or unreadable tokenizer sections (merges.txt, token_type.json)");
            goose_file_close(fd);
            return 1;
        }
    }

    // Build host F16 LUT + GPU FP8/NVFP4 LUTs
    var f16_lut: f32[>..] = []; f16_lut.resize(65536, 0.0);
    for u in 0..65536 {
        let sign: f32 = if (u & 0x8000) != 0 { -1.0 } else { 1.0 };
        let exp_i = (u >> 10) & 31;
        let mant = u & 1023;
        if exp_i == 0 { f16_lut[u] = sign * ((mant as f32) / 1024.0) * 6.103515625e-5; }
        else if exp_i == 31 { f16_lut[u] = 0.0; }
        else { f16_lut[u] = sign * (1.0 + (mant as f32) / 1024.0) * (pow(2.0, (exp_i - 15) as f64) as f32); }
    }
    var e4m3_lut: f32[>..] = []; e4m3_lut.resize(256, 0.0);
    var ue4m3_lut: f32[>..] = []; ue4m3_lut.resize(256, 0.0);
    for b in 0..256 {
        let sign: f32 = if (b & 128) != 0 { -1.0 } else { 1.0 };
        let e = (b >> 3) & 15;
        let m = b & 7;
        var v: f32 = 0.0;
        if e == 15 && m == 7 { v = 0.0; }
        else if e == 0 { v = ((m as f32) / 8.0) * 0.015625; }
        else { v = (1.0 + (m as f32) / 8.0) * (pow(2.0, (e - 7) as f64) as f32); }
        e4m3_lut[b] = sign * v;
    }
    for b in 0..256 {
        let v = b & 127;
        ue4m3_lut[b] = if v == 127 { 0.0 } else { e4m3_lut[v] };
    }
    let i8_lut: u32[16] = [
        0, 1, 2, 3, 4, 6, 8, 12,
        0, 255, 254, 253, 252, 250, 248, 244
    ];
    var pair_lut: u32[>..] = []; pair_lut.resize(256, 0);
    for b in 0..256 {
        pair_lut[b] = i8_lut[b & 15] | (i8_lut[(b >> 4) & 15] << 8);
    }
    let b_e4m3_lut  = vk_buf_create(256 * 4); vk_upload_f32(b_e4m3_lut, e4m3_lut);
    let b_ue4m3_lut = vk_buf_create(256 * 4); vk_upload_f32(b_ue4m3_lut, ue4m3_lut);
    let b_pair_lut  = vk_buf_create(256 * 4); vk_upload_u32(b_pair_lut, pair_lut);

    // 1. Allocate VRAM buffers for fixed weights (~2.55 GB)
    let b_hc_norm = vk_buf_create((L * 2 + 1) * 8192 * 4);
    let b_hc_dn_w = vk_buf_create((L * 2 + 1) * 256 * 8192);
    let b_hc_dn_s = vk_buf_create((L * 2 + 1) * 256 * 4);
    let b_hc_up_w = vk_buf_create((L * 2 + 1) * 8192 * 256);
    let b_hc_up_s = vk_buf_create((L * 2 + 1) * 8192 * 4);
    let b_hc_inj  = vk_buf_create((L * 2) * 4 * 8192 * 2);

    let b_gdn_qkv_w = vk_buf_create(30 * 12288 * 2048);
    let b_gdn_qkv_s = vk_buf_create(30 * 12288 * 4);
    let b_gdn_ba    = vk_buf_create(30 * 64 * 2048 * 2);
    let b_gdn_conv  = vk_buf_create(30 * 4 * 8192 * 4);
    let b_gdn_prm   = vk_buf_create(30 * 192 * 4);
    let b_gdn_out_w = vk_buf_create(30 * 2048 * 4096);
    let b_gdn_out_s = vk_buf_create(30 * 2048 * 4);

    let b_att_q_w   = vk_buf_create(10 * 8192 * 2048);
    let b_att_q_s   = vk_buf_create(10 * 8192 * 4);
    let b_att_k_w   = vk_buf_create(10 * 512 * 2048);
    let b_att_k_s   = vk_buf_create(10 * 512 * 4);
    let b_att_v_w   = vk_buf_create(10 * 512 * 2048);
    let b_att_v_s   = vk_buf_create(10 * 512 * 4);
    let b_att_o_w   = vk_buf_create(10 * 2048 * 4096);
    let b_att_o_s   = vk_buf_create(10 * 2048 * 4);
    let b_att_qkn   = vk_buf_create(10 * 512 * 4);
    // Sparse attention (CUDA sm_120 kernels only; other backends attend to every cell)
    // The FP4 kernels target sm_120a, which loads on compute capability 12.0 only
    let use_ix: bool = vk_is_cuda() != 0 && vk_cuda_cc() == 120;
    let ix_max_blk: i64 = (max_seq + 127) / 128 * 32;
    var ix = BslIx {
        q_w: -1, q_s: -1, k_w: -1, k_s: -1, nrm: -1, pool: -1, ring: -1, max_blk: ix_max_blk,
        kr: -1, qr: -1, qn: -1, sc: -1, bits: -1, ent: -1, cnt: -1, po: -1, pml: -1,
    };
    if use_ix {
        ix.q_w = vk_buf_create(10 * 512 * 2048);
        ix.q_s = vk_buf_create(10 * 512 * 4);
        ix.k_w = vk_buf_create(10 * 128 * 2048);
        ix.k_s = vk_buf_create(10 * 128 * 4);
        ix.nrm = vk_buf_create(10 * 256 * 4);
    }

    let b_router  = vk_buf_create(L * 256 * 2048 * 2);
    let b_sh_gate = vk_buf_create(L * 2048 * 2);
    let b_sh_g_w  = vk_buf_create(L * 512 * 2048);
    let b_sh_g_s  = vk_buf_create(L * 512 * 4);
    let b_sh_u_w  = vk_buf_create(L * 512 * 2048);
    let b_sh_u_s  = vk_buf_create(L * 512 * 4);
    let b_sh_d_w  = vk_buf_create(L * 2048 * 512);
    let b_sh_d_s  = vk_buf_create(L * 2048 * 4);

    // PLE Layer 1 weights (FP16 matrices from `dense` section!)
    let b_ple_k   = vk_buf_create(8192 * 2048 * 2);
    let b_ple_v   = vk_buf_create(2048 * 2048 * 2);
    let b_ple_nq  = vk_buf_create(8192 * 4);
    let b_ple_nk  = vk_buf_create(8192 * 4);
    let b_ple_nc  = vk_buf_create(8192 * 4);
    let b_ple_cw  = vk_buf_create(4 * 8192 * 4);

    // LM Head (`head_i8` 509 MB)
    let b_lm_w    = vk_buf_create(V * 2048);
    let b_lm_s    = vk_buf_create(V * 4);

    // 2. Allocate NVFP4 Expert Tiering (hot VRAM + cold Host-mapped = 10,240 experts!)
    //    On CUDA: query cuMemGetInfo for exact max VRAM slots (~7,050-7,280 on 16 GB!) and place
    //    all VRAM experts in ONE contiguous b_exp0 bank (<=9,600 fits in u32 index -> zero bank branches!).
    let blob_bytes: i64 = 1769488;
    let blob_u32: i64 = blob_bytes / 4; // 442372
    let is_cuda_rt: bool = vk_is_cuda() != 0;
    var vram_cap: i64 = 6900;
    if is_cuda_rt {
        let free_vram = vk_vram_free_bytes();
        let kv_b: i64 = 10 * max_seq * 2 * 68 * 4 * 2 + max_seq * 64 * 4
                         + (if use_ix { 10 * ix_max_blk * 256 + ix_max_blk * 33 + 1048576 } else { 0 });
        let gdn_b: i64 = 30 * 32 * 128 * 128 * 4 + 30 * 3 * 8192 * 4 + 9 * 8192 * 4;
        let df2_b: i64 = if use_dflash && !use_mtp { 315 * 1048576 + 5 * max_seq * 128 * 4 * 2 }
                         else if use_mtp { 160 * 1048576 + max_seq * 2048 } else { 0 };
        let scratch_b: i64 = if vk_cuda_cc() == 120 && !use_mtp { 80 * 1048576 } else { 240 * 1048576 }; // B=1 + B=8 + pf_cu pool (56 MB) + b_exp_dma (113 MB)
        let safety_b: i64 = 400 * 1048576; // leaves about 240 MB free, as the desktop also takes GPU memory while we load
        let avail_b: i64 = free_vram - kv_b - gdn_b - df2_b - scratch_b - safety_b;
        if free_vram > 0 && avail_b > 512 * blob_bytes {
            vram_cap = avail_b / blob_bytes;
            if vram_cap > 9600 { vram_cap = 9600; }
            if vram_cap > L * 256 { vram_cap = L * 256; }
        } else {
            vram_cap = 6400;
        }
    } else {
        let extra_toks: i64 = if max_seq > 2048 { max_seq - 2048 } else { 0 };
        let kv_bpt: i64 = 11136 + (if use_mtp { 2048 } else { 0 }) + (if use_dflash { 5632 } else { 0 });
        let kv_exp_delta: i64 = (extra_toks * kv_bpt + blob_bytes - 1) / blob_bytes + (if extra_toks > 0 { 32 } else { 0 });
        let raw_vram_cap: i64 = 6900 - kv_exp_delta;
        vram_cap = if raw_vram_cap < 6016 { 6016 } else if raw_vram_cap > 6900 { 6900 } else { raw_vram_cap };
    }
    let cu_single_vram: bool = is_cuda_rt && vram_cap <= 9600;
    let host_bank_cap: i64 = (if L * 256 > vram_cap { ((L * 256 - vram_cap) + 1) / 2 } else { 1 }) + (if cu_single_vram { 256 } else { 0 });
    let b_exp0 = vk_buf_create((if cu_single_vram { vram_cap } else { 2000 }) * blob_bytes);
    let b_exp1 = vk_buf_create(if cu_single_vram { 16 } else { 2000 * blob_bytes });
    let b_exp2 = vk_buf_create(if cu_single_vram { 16 } else { 2000 * blob_bytes });
    let b_exp3 = vk_buf_create(if cu_single_vram { 16 } else { (vram_cap - 6000) * blob_bytes });
    let b_exp4 = vk_buf_create_host(host_bank_cap * blob_bytes);  // Host bank 4 (pinned)
    let b_exp5 = vk_buf_create_host(host_bank_cap * blob_bytes);  // Host bank 5 (pinned)
    let b_slot_map = vk_buf_create(L * 256 * 4);
    let use_b8_hybrid: bool = (cpu_moe_max_t > 0) && (goose_is_apple() == 0) && !is_cuda_rt;
    let b8_cpu_max_t: i64 = if cpu_moe_max_t > 0 { cpu_moe_max_t } else { 0 };
    var host_exp: u32[>..] = [];
    if use_b8_hybrid {
        host_exp.resize((L * 256 - vram_cap + 16) * blob_u32, 0);
    }
    var ue4m3_half_lut: f32[256] = [0.0; 256];
    cpu_build_ue4m3_half_lut(ue4m3_half_lut);

    // Hot-expert profile (20B header + 10,240 hottest-first `(eid << 16) | layer` u32s)
    // Auto-discovers qwen4exp-40x256.prof in explicit path, model dir, or ~/.local/share/llama-goose/profiles/
    var is_hot: u8[>..] = []; is_hot.resize(L * 256, 0);
    var prof_rank: i64[>..] = []; prof_rank.resize(L * 256, L * 256);
    var prof_loaded = false;
    let pfd = goose_open_profile(model_path, if has_prof { prof_path } else { "" }, "qwen4exp-40x256.prof");
    if pfd >= 0 {
        var pbuf: u8[>..] = []; pbuf.resize(20 + L * 256 * 4, 0);
        let got = goose_file_pread(pfd, 0, pbuf);
        goose_file_close(pfd);
        if got >= 20 + vram_cap * 4 {
            let n_ent = (got - 20) / 4;
            let n_lim = if n_ent < L * 256 { n_ent } else { L * 256 };
            for rank in 0..n_lim {
                let v = rd_u32(pbuf, 20 + rank * 4);
                let lyr = v & 65535;
                let eid = v >> 16;
                if lyr >= 0 && lyr < L && eid >= 0 && eid < 256 {
                    prof_rank[lyr * 256 + eid] = rank;
                    if rank < vram_cap { is_hot[lyr * 256 + eid] = 1; }
                }
            }
            prof_loaded = true;
        }
    }
    // Ensure exact `vram_cap` (6,900) distinct experts are marked hot so VRAM is full and host banks never overflow.
    var hot_marked: i64 = 0;
    for i in 0..(L * 256) {
        if is_hot[i] != 0 { hot_marked = hot_marked + 1; }
    }
    if hot_marked < vram_cap {
        for eid in 0..256 {
            for l in 0..L {
                if hot_marked >= vram_cap { break; }
                let le = l * 256 + eid;
                if is_hot[le] == 0 {
                    is_hot[le] = 1;
                    hot_marked = hot_marked + 1;
                }
            }
            if hot_marked >= vram_cap { break; }
        }
    }

    let dense_off = bf.sections[si_dense].offset;
    let di8_off   = bf.sections[si_di8].offset;
    let hi8_off   = bf.sections[si_hi8].offset;
    let hcf8_off  = bf.sections[si_hcf8].offset;
    let exp_off   = bf.sections[si_exp].offset;
    let gguf_off  = bf.sections[si_gguf].offset;
    let ple_file_off = gguf_off + 540344320;
    let ple_map_bytes: i64 = 160003584 * 72;
    let ple_mmap: i64 = goose_file_mmap_ro(fd, ple_file_off, ple_map_bytes);
    if ple_mmap != 0 { goose_mmap_prefault_async(ple_mmap, ple_map_bytes); }
    let di8_mpos  = qdf2_find_substr(bf.meta_raw, 0, "\"dense_i8\"");
    let hcf8_mpos = qdf2_find_substr(bf.meta_raw, 0, "\"hc_fp8\"");

    var raw_tmp: u8[>..] = [];
    var f_tmp: f32[>..] = [];
    var u_tmp: u32[>..] = [];
    var tname: u8[>..] = [];

    // Stream Output HC + LM Head (`head_i8`)
    let _ = bsl_upload_dense_f32(fd, dense_off, didx_txt, didx, "output_hc_norm.weight", b_hc_norm, (L * 2) * 8192, raw_tmp, f_tmp, f16_lut);
    let _ = bsl_upload_fp8(fd, hcf8_off, bf.meta_raw, hcf8_mpos, "output_hc_down.weight", 256, 8192, b_hc_dn_w, (L * 2) * 256 * 2048, b_hc_dn_s, (L * 2) * 256, e4m3_lut, raw_tmp, u_tmp, f_tmp);
    let _ = bsl_upload_fp8(fd, hcf8_off, bf.meta_raw, hcf8_mpos, "output_hc_up.weight", 8192, 256, b_hc_up_w, (L * 2) * 8192 * 64, b_hc_up_s, (L * 2) * 8192, e4m3_lut, raw_tmp, u_tmp, f_tmp);

    // Stream `head_i8` in 8192-row chunks
    var hr0: i64 = 0;
    while hr0 < V {
        var nr: i64 = 8192;
        if hr0 + nr > V { nr = V - hr0; }
        raw_tmp.resize(nr * 2048, 0);
        let _ = goose_file_pread(fd, hi8_off + hr0 * 2048, raw_tmp);
        u_tmp.resize(nr * 512, 0);
        for i in 0..(nr * 512) { u_tmp[i] = rd_u32(raw_tmp, i * 4) as u32; }
        vk_upload_u32_at(b_lm_w, hr0 * 2048, u_tmp);
        hr0 = hr0 + nr;
    }
    raw_tmp.resize(V * 4, 0);
    let _ = goose_file_pread(fd, hi8_off + 508559360, raw_tmp);
    f_tmp.resize(V, 0.0);
    for i in 0..V { f_tmp[i] = rd_f32(raw_tmp, i * 4); }
    vk_upload_f32(b_lm_s, f_tmp);

    // Stream PLE Layer 1 weights
    let _ = bsl_upload_dense_f16(fd, dense_off, didx_txt, didx, "blk.1.ple_key.weight", b_ple_k, 0, raw_tmp, u_tmp);
    let _ = bsl_upload_dense_f16(fd, dense_off, didx_txt, didx, "blk.1.ple_value.weight", b_ple_v, 0, raw_tmp, u_tmp);
    let _ = bsl_upload_dense_f32(fd, dense_off, didx_txt, didx, "blk.1.ple_norm_query.weight", b_ple_nq, 0, raw_tmp, f_tmp, f16_lut);
    let _ = bsl_upload_dense_f32(fd, dense_off, didx_txt, didx, "blk.1.ple_norm_key.weight", b_ple_nk, 0, raw_tmp, f_tmp, f16_lut);
    let _ = bsl_upload_dense_f32(fd, dense_off, didx_txt, didx, "blk.1.ple_norm_conv.weight", b_ple_nc, 0, raw_tmp, f_tmp, f16_lut);
    let _ = bsl_upload_dense_f32(fd, dense_off, didx_txt, didx, "blk.1.ple_conv1d.weight", b_ple_cw, 0, raw_tmp, f_tmp, f16_lut);

    // Stream all 40 layers (dense + dense_i8 + hc_fp8 + NVFP4 experts)!
    var slot_map: u32[>..] = []; slot_map.resize(L * 256, 0);
    var vram_owner: i64[>..] = []; vram_owner.resize(vram_cap, -1);
    var exp_hits: f32[>..] = []; exp_hits.resize(L * 256, 0.0);
    let is_apple_gpu: bool = goose_is_apple() != 0;
    var vram_cnt: i64 = 0;
    var host_cnt: i64 = 0;
    var gdn_idx: i64 = 0;
    var att_idx: i64 = 0;
    for l in 0..L {
        let a_hc = l * 2;
        let f_hc = l * 2 + 1;
        bsl_tname(tname, l, "hc_attn_norm.weight");   let _ = bsl_upload_dense_f32(fd, dense_off, didx_txt, didx, tname, b_hc_norm, a_hc * 8192, raw_tmp, f_tmp, f16_lut);
        bsl_tname(tname, l, "hc_ffn_norm.weight");    let _ = bsl_upload_dense_f32(fd, dense_off, didx_txt, didx, tname, b_hc_norm, f_hc * 8192, raw_tmp, f_tmp, f16_lut);
        bsl_tname(tname, l, "hc_attn_inject.weight"); let _ = bsl_upload_dense_f16(fd, dense_off, didx_txt, didx, tname, b_hc_inj, a_hc * 4 * 4096, raw_tmp, u_tmp);
        bsl_tname(tname, l, "hc_ffn_inject.weight");  let _ = bsl_upload_dense_f16(fd, dense_off, didx_txt, didx, tname, b_hc_inj, f_hc * 4 * 4096, raw_tmp, u_tmp);
        bsl_tname(tname, l, "hc_attn_down.weight");   let _ = bsl_upload_fp8(fd, hcf8_off, bf.meta_raw, hcf8_mpos, tname, 256, 8192, b_hc_dn_w, a_hc * 256 * 2048, b_hc_dn_s, a_hc * 256, e4m3_lut, raw_tmp, u_tmp, f_tmp);
        bsl_tname(tname, l, "hc_attn_up.weight");     let _ = bsl_upload_fp8(fd, hcf8_off, bf.meta_raw, hcf8_mpos, tname, 8192, 256, b_hc_up_w, a_hc * 8192 * 64, b_hc_up_s, a_hc * 8192, e4m3_lut, raw_tmp, u_tmp, f_tmp);
        bsl_tname(tname, l, "hc_ffn_down.weight");    let _ = bsl_upload_fp8(fd, hcf8_off, bf.meta_raw, hcf8_mpos, tname, 256, 8192, b_hc_dn_w, f_hc * 256 * 2048, b_hc_dn_s, f_hc * 256, e4m3_lut, raw_tmp, u_tmp, f_tmp);
        bsl_tname(tname, l, "hc_ffn_up.weight");      let _ = bsl_upload_fp8(fd, hcf8_off, bf.meta_raw, hcf8_mpos, tname, 8192, 256, b_hc_up_w, f_hc * 8192 * 64, b_hc_up_s, f_hc * 8192, e4m3_lut, raw_tmp, u_tmp, f_tmp);

        if (l % 4) != 3 {
            let gl = gdn_idx;
            bsl_tname(tname, l, "attn_qkv.weight");  let _ = bsl_upload_i8(fd, di8_off, bf.meta_raw, di8_mpos, tname, 8192, 2048, b_gdn_qkv_w, gl * 12288 * 512, b_gdn_qkv_s, gl * 12288, raw_tmp, u_tmp, f_tmp);
            bsl_tname(tname, l, "attn_gate.weight"); let _ = bsl_upload_i8(fd, di8_off, bf.meta_raw, di8_mpos, tname, 4096, 2048, b_gdn_qkv_w, gl * 12288 * 512 + 8192 * 512, b_gdn_qkv_s, gl * 12288 + 8192, raw_tmp, u_tmp, f_tmp);
            bsl_tname(tname, l, "ssm_beta.weight");  let _ = bsl_upload_dense_f16(fd, dense_off, didx_txt, didx, tname, b_gdn_ba, gl * 64 * 1024, raw_tmp, u_tmp);
            bsl_tname(tname, l, "ssm_alpha.weight"); let _ = bsl_upload_dense_f16(fd, dense_off, didx_txt, didx, tname, b_gdn_ba, gl * 64 * 1024 + 32 * 1024, raw_tmp, u_tmp);
            bsl_tname(tname, l, "ssm_conv1d.weight"); let _ = bsl_upload_dense_f32(fd, dense_off, didx_txt, didx, tname, b_gdn_conv, gl * 4 * 8192, raw_tmp, f_tmp, f16_lut);
            bsl_tname(tname, l, "ssm_a");             let _ = bsl_upload_dense_f32(fd, dense_off, didx_txt, didx, tname, b_gdn_prm, gl * 192, raw_tmp, f_tmp, f16_lut);
            bsl_tname(tname, l, "ssm_dt.bias");       let _ = bsl_upload_dense_f32(fd, dense_off, didx_txt, didx, tname, b_gdn_prm, gl * 192 + 32, raw_tmp, f_tmp, f16_lut);
            bsl_tname(tname, l, "ssm_norm.weight");   let _ = bsl_upload_dense_f32(fd, dense_off, didx_txt, didx, tname, b_gdn_prm, gl * 192 + 64, raw_tmp, f_tmp, f16_lut);
            bsl_tname(tname, l, "ssm_out.weight");    let _ = bsl_upload_i8(fd, di8_off, bf.meta_raw, di8_mpos, tname, 2048, 4096, b_gdn_out_w, gl * 2048 * 1024, b_gdn_out_s, gl * 2048, raw_tmp, u_tmp, f_tmp);
            gdn_idx = gdn_idx + 1;
        } else {
            let al = att_idx;
            bsl_tname(tname, l, "attn_q.weight");      let _ = bsl_upload_i8(fd, di8_off, bf.meta_raw, di8_mpos, tname, 8192, 2048, b_att_q_w, al * 8192 * 512, b_att_q_s, al * 8192, raw_tmp, u_tmp, f_tmp);
            bsl_tname(tname, l, "attn_k.weight");      let _ = bsl_upload_i8(fd, di8_off, bf.meta_raw, di8_mpos, tname, 512, 2048, b_att_k_w, al * 512 * 512, b_att_k_s, al * 512, raw_tmp, u_tmp, f_tmp);
            bsl_tname(tname, l, "attn_v.weight");      let _ = bsl_upload_i8(fd, di8_off, bf.meta_raw, di8_mpos, tname, 512, 2048, b_att_v_w, al * 512 * 512, b_att_v_s, al * 512, raw_tmp, u_tmp, f_tmp);
            bsl_tname(tname, l, "attn_output.weight"); let _ = bsl_upload_i8(fd, di8_off, bf.meta_raw, di8_mpos, tname, 2048, 4096, b_att_o_w, al * 2048 * 1024, b_att_o_s, al * 2048, raw_tmp, u_tmp, f_tmp);
            bsl_tname(tname, l, "attn_q_norm.weight"); let _ = bsl_upload_dense_f32(fd, dense_off, didx_txt, didx, tname, b_att_qkn, al * 512, raw_tmp, f_tmp, f16_lut);
            bsl_tname(tname, l, "attn_k_norm.weight"); let _ = bsl_upload_dense_f32(fd, dense_off, didx_txt, didx, tname, b_att_qkn, al * 512 + 256, raw_tmp, f_tmp, f16_lut);
            if use_ix {
                bsl_tname(tname, l, "indexer.q_proj.weight"); let ok_q = bsl_upload_i8(fd, di8_off, bf.meta_raw, di8_mpos, tname, 512, 2048, ix.q_w, al * 512 * 512, ix.q_s, al * 512, raw_tmp, u_tmp, f_tmp);
                bsl_tname(tname, l, "indexer.k_proj.weight"); let ok_k = bsl_upload_i8(fd, di8_off, bf.meta_raw, di8_mpos, tname, 128, 2048, ix.k_w, al * 128 * 512, ix.k_s, al * 128, raw_tmp, u_tmp, f_tmp);
                bsl_tname(tname, l, "indexer.q_norm.weight"); let ok_qn = bsl_upload_dense_f32(fd, dense_off, didx_txt, didx, tname, ix.nrm, al * 256, raw_tmp, f_tmp, f16_lut);
                bsl_tname(tname, l, "indexer.k_norm.weight"); let ok_kn = bsl_upload_dense_f32(fd, dense_off, didx_txt, didx, tname, ix.nrm, al * 256 + 128, raw_tmp, f_tmp, f16_lut);
                if !ok_q || !ok_k || !ok_qn || !ok_kn {
                    print("llama.goose [basalt]: model file lacks the indexer tensors that sparse attention needs");
                    vk_shutdown(); goose_file_close(fd); return 1;
                }
            }
            att_idx = att_idx + 1;
        }

        bsl_tname(tname, l, "ffn_gate_inp.weight");       let _ = bsl_upload_dense_f16(fd, dense_off, didx_txt, didx, tname, b_router, l * 256 * 1024, raw_tmp, u_tmp);
        bsl_tname(tname, l, "ffn_gate_inp_shexp.weight"); let _ = bsl_upload_dense_f16(fd, dense_off, didx_txt, didx, tname, b_sh_gate, l * 1024, raw_tmp, u_tmp);
        bsl_tname(tname, l, "ffn_gate_shexp.weight");     let _ = bsl_upload_i8(fd, di8_off, bf.meta_raw, di8_mpos, tname, 512, 2048, b_sh_g_w, l * 512 * 512, b_sh_g_s, l * 512, raw_tmp, u_tmp, f_tmp);
        bsl_tname(tname, l, "ffn_up_shexp.weight");       let _ = bsl_upload_i8(fd, di8_off, bf.meta_raw, di8_mpos, tname, 512, 2048, b_sh_u_w, l * 512 * 512, b_sh_u_s, l * 512, raw_tmp, u_tmp, f_tmp);
        bsl_tname(tname, l, "ffn_down_shexp.weight");     let _ = bsl_upload_i8(fd, di8_off, bf.meta_raw, di8_mpos, tname, 2048, 512, b_sh_d_w, l * 2048 * 128, b_sh_d_s, l * 2048, raw_tmp, u_tmp, f_tmp);

        // Stream 256 NVFP4 experts for layer l: hot -> VRAM banks 0..3, cold -> Host banks 4..5
        let l_exp_off = exp_off + bf.exp_layers[l].offset;
        raw_tmp.resize(blob_bytes, 0);
        u_tmp.resize(blob_u32, 0);
        for eid in 0..256 {
            let _ = goose_file_pread(fd, l_exp_off + eid * blob_bytes, raw_tmp);
            for w in 0..blob_u32 { u_tmp[w] = rd_u32(raw_tmp, w * 4) as u32; }
            if is_hot[l * 256 + eid] != 0 && vram_cnt < vram_cap {
                var bank: i64 = 0; var lslot: i64 = vram_cnt;
                if !cu_single_vram {
                    if vram_cnt >= 6000 { bank = 3; lslot = vram_cnt - 6000; }
                    else if vram_cnt >= 4000 { bank = 2; lslot = vram_cnt - 4000; }
                    else if vram_cnt >= 2000 { bank = 1; lslot = vram_cnt - 2000; }
                }
                let b_dst = if bank == 0 { b_exp0 } else if bank == 1 { b_exp1 } else if bank == 2 { b_exp2 } else { b_exp3 };
                vk_upload_u32_at(b_dst, lslot * blob_bytes, u_tmp);
                slot_map[l * 256 + eid] = ((bank as u32) << 16) | (lslot as u32);
                vram_owner[vram_cnt] = l * 256 + eid;
                if prof_loaded {
                    let r = prof_rank[l * 256 + eid];
                    let frac: f32 = 1.0 - ((r as f32) / (vram_cap as f32));
                    exp_hits[l * 256 + eid] = 0.2 + frac * frac * 3.0;
                } else {
                    exp_hits[l * 256 + eid] = 1.0;
                }
                vram_cnt = vram_cnt + 1;
            } else {
                var bank: i64 = 4; var lslot: i64 = host_cnt;
                if host_cnt >= host_bank_cap { bank = 5; lslot = host_cnt - host_bank_cap; }
                let b_dst = if bank == 4 { b_exp4 } else { b_exp5 };
                vk_upload_u32_at(b_dst, lslot * blob_bytes, u_tmp);
                if use_b8_hybrid {
                    let hbase = host_cnt * blob_u32;
                    for w in 0..blob_u32 { host_exp[hbase + w] = u_tmp[w]; }
                }
                slot_map[l * 256 + eid] = ((bank as u32) << 16) | (lslot as u32);
                host_cnt = host_cnt + 1;
            }
        }
    }
    vk_upload_u32(b_slot_map, slot_map);
    // Track spare host slots (256 slots) for zero-D2H one-way H2D + parallel exp_mmap swapping!
    var free_h_bank: u32[512] = [0; 512];
    var free_h_slot: u32[512] = [0; 512];
    var free_h_n: i64 = 0;
    if cu_single_vram {
        var idx = host_cnt;
        let tot_h = host_bank_cap * 2;
        while idx < tot_h && free_h_n < 512 {
            let fb: u32 = if idx < host_bank_cap { 4 } else { 5 };
            let fs: u32 = (if idx < host_bank_cap { idx } else { idx - host_bank_cap }) as u32;
            free_h_bank[free_h_n] = fb;
            free_h_slot[free_h_n] = fs;
            free_h_n = free_h_n + 1;
            idx = idx + 1;
        }
    }
    let load_ms = ((clock_ns() - t_load0) as f64) / 1.0e6;
    var lm_msg: u8[>..] = [];
    format(lm_msg, "llama.goose [Qwen4-35B-A3B NVFP4 .basalt]: loaded 40L (", vram_cnt, " VRAM + ", host_cnt, " host-mapped experts, prof=", (if prof_loaded { 1 } else { 0 }), ") in ", load_ms, " ms");
    print(lm_msg);

    // 3. Allocate state + B=1 & B=8 scratch buffers
    let b_gdn_cst = vk_buf_create(30 * 3 * 8192 * 4);
    let b_gdn_sst = vk_buf_create(30 * 32 * 128 * 128 * 4);
    let b_k_cache = vk_buf_create(10 * max_seq * 2 * 68 * 4);
    let b_v_cache = vk_buf_create(10 * max_seq * 2 * 68 * 4);
    if use_ix {
        ix.pool  = vk_buf_create(10 * ix_max_blk * 256);
        ix.ring  = vk_buf_create(10 * 16 * 256);
        ix.kr    = vk_buf_create(8 * 128 * 4);
        ix.qr    = vk_buf_create(8 * 512 * 4);
        ix.qn    = vk_buf_create(8 * 1024);
        ix.sc    = vk_buf_create(8 * ix_max_blk * 4);
        ix.bits  = vk_buf_create(ix_max_blk); // 8 rows x 1 bit per block
        ix.ent   = vk_buf_create(8 * IX_LIST1 * 4);
        ix.cnt   = vk_buf_create(8 * 4);
        ix.po    = vk_buf_create(16 * 16 * 256 * 4);
        ix.pml   = vk_buf_create(16 * 16 * 2 * 4);
    }
    let b_ple_cst = vk_buf_create(9 * 8192 * 4);
    let b_cossin  = vk_buf_create(max_seq * 64 * 4);
    var cs_h: f32[>..] = []; cs_h.resize(max_seq * 64, 0.0);
    for p in 0..max_seq {
        for j in 0..32 {
            let ang = (p as f64) / pow(10000000.0, ((j * 2) as f64) / 64.0);
            cs_h[p * 64 + j * 2]     = cos(ang) as f32;
            cs_h[p * 64 + j * 2 + 1] = sin(ang) as f32;
        }
    }
    vk_upload_f32(b_cossin, cs_h);

    // Zero initial recurrent states
    var z_buf: f32[>..] = []; z_buf.resize(32 * 128 * 128, 0.0);
    for gl in 0..30 { vk_upload_f32_at(b_gdn_sst, gl * 32 * 128 * 128 * 4, z_buf); }
    z_buf.resize(3 * 8192, 0.0);
    for gl in 0..30 { vk_upload_f32_at(b_gdn_cst, gl * 3 * 8192 * 4, z_buf); }
    z_buf.resize(9 * 8192, 0.0);
    vk_upload_f32(b_ple_cst, z_buf);

    // B=1 scratch
    let b_res_hc   = vk_buf_create(8192 * 4);
    let b_hc_n     = vk_buf_create(8192 * 4);
    let b_hc_nq8   = vk_buf_create(2048 * 4);
    let b_hc_ndb   = vk_buf_create(1024 * 4);
    let b_hc_d     = vk_buf_create(256 * 4);
    let b_hc_dq8   = vk_buf_create(64 * 4);
    let b_hc_ddb   = vk_buf_create(32 * 4);
    let b_hc_u     = vk_buf_create(8192 * 4);
    let b_cur      = vk_buf_create(2048 * 4);
    let b_cur_q8   = vk_buf_create(512 * 4);
    let b_cur_db   = vk_buf_create(256 * 4);
    let b_blk_out  = vk_buf_create(2048 * 4);
    let b_qkvz     = vk_buf_create(12288 * 4);
    let b_ba       = vk_buf_create(64 * 4);
    let b_mid_q8   = vk_buf_create(1024 * 4);
    let b_mid_db   = vk_buf_create(512 * 4);
    let b_att_q    = vk_buf_create(8192 * 4);
    let b_att_k    = vk_buf_create(512 * 4);
    let b_att_v    = vk_buf_create(512 * 4);
    let b_rt_log   = vk_buf_create(256 * 4);
    let b_top_ids  = vk_buf_create(8 * 4);
    let b_top_w    = vk_buf_create(8 * 4);
    let b_moe_mid  = vk_buf_create(8 * 512 * 4);
    let b_moe_mq8  = vk_buf_create(8 * 128 * 4);
    let b_moe_md   = vk_buf_create(8 * 32 * 4);
    let b_sh_g     = vk_buf_create(512 * 4);
    let b_sh_u     = vk_buf_create(512 * 4);
    let b_sh_q8    = vk_buf_create(128 * 4);
    let b_sh_db    = vk_buf_create(64 * 4);
    let b_sh_out   = vk_buf_create(2048 * 4);
    let b_sh_gt    = vk_buf_create(4);
    let b_ple_in   = vk_buf_create(2048 * 4);
    let b_ple_ko   = vk_buf_create(8192 * 4);
    let b_ple_vo   = vk_buf_create(2048 * 4);
    let b_logits   = vk_buf_create(V * 4);
    let b_pval     = vk_buf_create(64 * 4);
    let b_pidx     = vk_buf_create(64 * 4);
    let b_out_tok  = vk_buf_create(4);
    let b_pos_buf  = vk_buf_create(8);
    // B=512 slots hold both attention variants; the unused one gets an empty token range and exits
    let b_pos_dn   = if use_ix { vk_buf_create(8) } else { b_pos_buf };
    let b_pos_sp   = if use_ix { vk_buf_create(8) } else { -1 };

    // Optional built-in 5L DFlash-2 drafter (Slots 1 & 2)
    var df = QwenDf2 {
        ok: false, has_selector: false, use_dvocab: false, sel_fd: -1, vocab_size: 0, pred_cb_off: 0, succ_cb_off: 0,
        n_dv_base: 0, n_dv_cap: 0, n_dv_cur: 0, b_dvocab: -1, b_dv_cfg: -1,
        b_tfeat: -1, b_df_x: -1, b_dyn_inj: -1, b_dyn_drf: -1, b_df_toks: -1,
        b_top16_val: -1, b_top16_idx: -1, b_sel_gate: -1, b_k_cache: -1, b_v_cache: -1,
        b_fc_q: -1, b_fc_s: -1, b_norms: -1, b_kn: -1, b_k_q: -1, b_k_s: -1,
        b_v_q: -1, b_v_s: -1, b_cossin: -1, max_seq: 0,
        bf16_lut: [], pred_cb: [], succ_cb: [],
        dvocab_ids: [], in_dv_base: [], in_dv_cur: [], ctx_toks: []
    };
    if use_dflash && !use_mtp {
        if qdf2_init_from_basalt(model_path, V, max_seq, b_lm_w, b_lm_s, true, df) {
            print("llama.goose [DFlash-2 Qwen4]: loaded built-in 5L Q8_0 drafter (294 MB VRAM, B=8)!");
        }
    }
    var mtp = QwenMtp {
        ok: false, max_seq: 0, n_dv_base: 0, n_dv_cap: 0, n_dv_cur: 0,
        b_r_in: -1, b_emb_in: -1, b_pos: -1, b_copy_row: -1, b_dv_cfg: -1,
        b_dvocab: -1, b_out_tok: -1, b_out_prob: -1,
        has_b8_copy: false, has_b64_copy: false,
        in_dv_base: [], in_dv_cur: [], ctx_toks: []
    };
    let want_mtp: bool = use_mtp && basalt_find_section(bf, "mtp/dense") >= 0;
    let use_spec: bool = df.ok || want_mtp;

    // 4. Record Slot 0: Full 40-layer B=1 forward pass!
    let b_inj4 = vk_buf_create(4 * 4);
    let b_xn_q8_dummy = vk_buf_create(2048 * 4);
    let b_xn_db_dummy = vk_buf_create(1024 * 4);
    let p_rt_top = bsl_pipe(SHADER_BASALT_ROUTER_TOP8, SHADER_BASALT_ROUTER_TOP8_PTX, 1, 2);
    vk_pipe_bind(p_rt_top, [b_rt_log], [b_top_ids, b_top_w]);
    let p_qmid   = bsl_pipe(SHADER_BASALT_QUANT_Q8_MID, SHADER_BASALT_QUANT_Q8_MID_PTX, 1, 2);
    vk_pipe_bind(p_qmid, [b_moe_mid], [b_moe_mq8, b_moe_md]);
    let p_sh_sw  = bsl_pipe(SHADER_PUPS_SILU_Q8, SHADER_PUPS_SILU_Q8_PTX, 3, 2);
    vk_pipe_bind(p_sh_sw, [b_sh_g, b_sh_u, bsl_u32_1(1)], [b_sh_q8, b_sh_db]);
    let p_hc_mix = bsl_pipe(SHADER_PUPS_HC_MIX_Q8, SHADER_PUPS_HC_MIX_Q8_PTX, 2, 3);
    vk_pipe_bind(p_hc_mix, [b_hc_n, b_hc_u], [b_cur, b_cur_q8, b_cur_db]);
    let p_q_hcn  = tensor_pipe_quant_f32_q8();
    vk_pipe_bind(p_q_hcn, [b_hc_n, bsl_u32_2(8192, 0)], [b_hc_nq8, b_hc_ndb]);
    let p_q_hcd  = tensor_pipe_quant_f32_q8();
    vk_pipe_bind(p_q_hcd, [b_hc_d, bsl_u32_2(256, 1)], [b_hc_dq8, b_hc_ddb]);
    let p_ple_k  = bsl_pipe(SHADER_PUPS_GEMV_F16, SHADER_PUPS_GEMV_F16_PTX, 3, 1);
    vk_pipe_bind(p_ple_k, [b_ple_in, b_ple_k, bsl_u32_4(8192, 2048, 0, 0)], [b_ple_ko]);
    let p_ple_v  = bsl_pipe(SHADER_PUPS_GEMV_F16, SHADER_PUPS_GEMV_F16_PTX, 3, 1);
    vk_pipe_bind(p_ple_v, [b_ple_in, b_ple_v, bsl_u32_4(2048, 2048, 0, 0)], [b_ple_vo]);
    let p_ple_st = bsl_pipe(SHADER_PUPS_PLE_STEP, SHADER_PUPS_PLE_STEP_PTX, 6, 2);
    vk_pipe_bind(p_ple_st, [b_ple_ko, b_ple_vo, b_ple_nk, b_ple_nq, b_ple_nc, b_ple_cw], [b_res_hc, b_ple_cst]);

    var s0_ops: BslOp[>..] = [];
    gdn_idx = 0; att_idx = 0;
    var pr_hd: i64 = -1; var pr_hu: i64 = -1;
    var pr_qkv: i64 = -1; var pr_gdn: i64 = -1; var pr_go: i64 = -1;
    var pr_aq: i64 = -1; var pr_qa: i64 = -1; var pr_ao: i64 = -1;
    var pr_rt: i64 = -1; var pr_mgu: i64 = -1; var pr_mdn: i64 = -1; var pr_sd: i64 = -1;
    var pr8_hd: i64 = -1; var pr8_hu: i64 = -1; var pr8_qkv: i64 = -1; var pr8_gdn: i64 = -1;
    var pr8_go: i64 = -1; var pr8_cnf: i64 = -1; var pr8_gnm: i64 = -1;
    var pr8_aq: i64 = -1; var pr8_qa: i64 = -1; var pr8_ao: i64 = -1; var pr8_shg: i64 = -1;
    var pr8_rt: i64 = -1; var pr8_mgu: i64 = -1; var pr8_mdn: i64 = -1; var pr8_sd: i64 = -1;
    var pr8_mred: i64 = -1; var pr8_lm: i64 = -1;

    // Layer 0 initial HC Attn Norm
    let p_hn0 = bsl_pipe(SHADER_PUPS_HC_NORM_Q8, SHADER_PUPS_HC_NORM_Q8_PTX, 3, 3);
    vk_pipe_bind(p_hn0, [b_res_hc, b_hc_norm, bsl_u32_1(0)], [b_hc_n, b_xn_q8_dummy, b_xn_db_dummy]);
    bsl_op(s0_ops, p_hn0, 4, 1, 1); bsl_op_bar(s0_ops);

    for l in 0..L {
        let a_hc = (l * 2) as u32;
        let f_hc = (l * 2 + 1) as u32;
        if l == 1 {
            bsl_op(s0_ops, p_ple_k, 2048, 1, 1);
            bsl_op(s0_ops, p_ple_v, 512, 1, 1); bsl_op_bar(s0_ops);
            bsl_op(s0_ops, p_ple_st, 4, 1, 1); bsl_op_bar(s0_ops);
            let p_hn1 = bsl_pipe(SHADER_PUPS_HC_NORM_Q8, SHADER_PUPS_HC_NORM_Q8_PTX, 3, 3);
            vk_pipe_bind(p_hn1, [b_res_hc, b_hc_norm, bsl_u32_1(a_hc * 8192)], [b_hc_n, b_xn_q8_dummy, b_xn_db_dummy]);
            bsl_op(s0_ops, p_hn1, 4, 1, 1); bsl_op_bar(s0_ops);
        }

        // HC Attn: INT8 DP4A down + f16 inject -> (*0.25 + SiLU + Q8) -> INT8 DP4A up -> hc_mix
        let p_ad = tensor_pipe_gemm_i8_dp4a_b1();
        vk_pipe_bind(p_ad, [b_hc_nq8, b_hc_ndb, b_hc_dn_w, b_hc_dn_s, bsl_u32_4(256, 512, a_hc * 256 * 512, a_hc * 256)], [b_hc_d]);
        let p_ai = bsl_pipe(SHADER_PUPS_GEMV_F16, SHADER_PUPS_GEMV_F16_PTX, 3, 1);
        vk_pipe_bind(p_ai, [b_hc_n, b_hc_inj, bsl_u32_4(4, 8192, a_hc * 4 * 4096, 4)], [b_inj4]);
        let p_au = tensor_pipe_gemm_i8_dp4a_b1();
        vk_pipe_bind(p_au, [b_hc_dq8, b_hc_ddb, b_hc_up_w, b_hc_up_s, bsl_u32_4(8192, 16, a_hc * 8192 * 16, a_hc * 8192)], [b_hc_u]);
        if l == 0 { pr_hd = p_ad; pr_hu = p_au; }
        if l == 0 || l == 1 {
            bsl_op(s0_ops, p_q_hcn, 32, 1, 1); bsl_op_bar(s0_ops);
        }
        bsl_op(s0_ops, p_ad, 64, 1, 1);
        bsl_op(s0_ops, p_ai, 1, 1, 1); bsl_op_bar(s0_ops);
        bsl_op(s0_ops, p_q_hcd, 1, 1, 1); bsl_op_bar(s0_ops);
        bsl_op(s0_ops, p_au, 2048, 1, 1); bsl_op_bar(s0_ops);
        bsl_op(s0_ops, p_hc_mix, 8, 1, 1); bsl_op_bar(s0_ops);
        if df.ok && (l == 20 || l == 24 || l == 28 || l == 32 || l == 36) {
            let tidx = ((l - 20) / 4) as u32;
            let p_cap = bsl_pipe(SHADER_QDF2_COPY_TAP_B8, SHADER_QDF2_COPY_TAP_B8_PTX, 2, 1);
            vk_pipe_bind(p_cap, [b_cur, bsl_u32_1(tidx)], [df.b_tfeat]);
            bsl_op(s0_ops, p_cap, 8, 1, 1); bsl_op_bar(s0_ops);
        }

        if (l % 4) != 3 {
            let gl = gdn_idx as u32;
            let c_gl = bsl_u32_1(gl);
            let p_qkv = tensor_pipe_gemm_i8_dp4a_b1();
            vk_pipe_bind(p_qkv, [b_cur_q8, b_cur_db, b_gdn_qkv_w, b_gdn_qkv_s, bsl_u32_4(12288, 128, gl * 12288 * 128, gl * 12288)], [b_qkvz]);
            let p_ba  = bsl_pipe(SHADER_PUPS_GEMV_F16, SHADER_PUPS_GEMV_F16_PTX, 3, 1);
            vk_pipe_bind(p_ba, [b_cur, b_gdn_ba, bsl_u32_4(64, 2048, gl * 64 * 1024, 0)], [b_ba]);
            let p_gdn = bsl_pipe(SHADER_PUPS_GDN_STEP, SHADER_PUPS_GDN_STEP_PTX, 5, 4);
            vk_pipe_bind(p_gdn, [b_qkvz, b_ba, b_gdn_conv, b_gdn_prm, c_gl], [b_gdn_cst, b_gdn_sst, b_mid_q8, b_mid_db]);
            let p_sh  = bsl_pipe(SHADER_PUPS_GDN_SHIFT_QK, SHADER_PUPS_GDN_SHIFT_QK_PTX, 2, 1);
            vk_pipe_bind(p_sh, [b_qkvz, c_gl], [b_gdn_cst]);
            let p_go  = tensor_pipe_gemm_i8_dp4a_b1();
            vk_pipe_bind(p_go, [b_mid_q8, b_mid_db, b_gdn_out_w, b_gdn_out_s, bsl_u32_4(2048, 256, gl * 2048 * 256, gl * 2048)], [b_blk_out]);
            if l == 0 { pr_qkv = p_qkv; pr_gdn = p_gdn; pr_go = p_go; }
            bsl_op(s0_ops, p_qkv, 3072, 1, 1);
            bsl_op(s0_ops, p_ba, 16, 1, 1); bsl_op_bar(s0_ops);
            bsl_op(s0_ops, p_gdn, 32, 1, 1); bsl_op_bar(s0_ops);
            bsl_op(s0_ops, p_sh, 16, 1, 1);
            bsl_op(s0_ops, p_go, 512, 1, 1); bsl_op_bar(s0_ops);
            gdn_idx = gdn_idx + 1;
        } else {
            let al = att_idx as u32;
            let p_aq = tensor_pipe_gemm_i8_dp4a_b1();
            vk_pipe_bind(p_aq, [b_cur_q8, b_cur_db, b_att_q_w, b_att_q_s, bsl_u32_4(8192, 128, al * 8192 * 128, al * 8192)], [b_att_q]);
            let p_ak = tensor_pipe_gemm_i8_dp4a_b1();
            vk_pipe_bind(p_ak, [b_cur_q8, b_cur_db, b_att_k_w, b_att_k_s, bsl_u32_4(512, 128, al * 512 * 128, al * 512)], [b_att_k]);
            let p_av = tensor_pipe_gemm_i8_dp4a_b1();
            vk_pipe_bind(p_av, [b_cur_q8, b_cur_db, b_att_v_w, b_att_v_s, bsl_u32_4(512, 128, al * 512 * 128, al * 512)], [b_att_v]);
            let c_al = bsl_u32_2(al, max_seq as u32);
            let p_kvw = bsl_pipe(SHADER_BASALT_QSA_KV_WRITE_F16, SHADER_BASALT_QSA_KV_WRITE_F16_PTX, 6, 2);
            vk_pipe_bind(p_kvw, [b_att_k, b_att_v, b_att_qkn, b_cossin, b_pos_buf, c_al], [b_k_cache, b_v_cache]);
            let p_qa = bsl_pipe(SHADER_BASALT_QSA_ATTN_F16_Q8, SHADER_BASALT_QSA_ATTN_F16_Q8_PTX, 7, 2);
            vk_pipe_bind(p_qa, [b_att_q, b_att_qkn, b_cossin, b_k_cache, b_v_cache, b_pos_buf, c_al], [b_mid_q8, b_mid_db]);
            let p_ao = tensor_pipe_gemm_i8_dp4a_b1();
            vk_pipe_bind(p_ao, [b_mid_q8, b_mid_db, b_att_o_w, b_att_o_s, bsl_u32_4(2048, 256, al * 2048 * 256, al * 2048)], [b_blk_out]);
            if l == 3 { pr_aq = p_aq; pr_qa = p_qa; pr_ao = p_ao; }
            bsl_op(s0_ops, p_aq, 2048, 1, 1);
            bsl_op(s0_ops, p_ak, 128, 1, 1);
            bsl_op(s0_ops, p_av, 128, 1, 1);
            if use_ix {
                let p_ix = bsl_ix_pipes(ix, al, true, b_cur_q8, b_cur_db, b_cossin, b_pos_buf);
                let p_at = vk_pipe_create(SHADER_BASALT_CU_IX_ATTN_LIST_PTX, 9, 2);
                vk_pipe_bind(p_at, [b_att_q, b_att_qkn, b_cossin, b_k_cache, b_v_cache, ix.ent, ix.cnt, b_pos_buf, bsl_u32_4(al, max_seq as u32, IX_LIST1 as u32, 16)], [ix.po, ix.pml]);
                let p_rd = vk_pipe_create(SHADER_BASALT_CU_IX_REDUCE_B1_PTX, 3, 2);
                vk_pipe_bind(p_rd, [ix.po, ix.pml, b_att_q], [b_mid_q8, b_mid_db]);
                bsl_ix_ops_proj(s0_ops, p_ix, true); bsl_op_bar(s0_ops);
                bsl_op(s0_ops, p_kvw, 2, 1, 1);
                bsl_ix_ops_append(s0_ops, p_ix, 1); bsl_op_bar(s0_ops);
                bsl_ix_ops_select(s0_ops, p_ix, ix_max_blk, 1);
                bsl_op_if(s0_ops, 2, p_at, 2, 1, 16); bsl_op_bar_if(s0_ops, 2);
                bsl_op_if(s0_ops, 2, p_rd, 16, 1, 1);
            } else {
                bsl_op_bar(s0_ops);
                bsl_op(s0_ops, p_kvw, 2, 1, 1); bsl_op_bar(s0_ops);
            }
            bsl_op_if(s0_ops, 1, p_qa, 16, 1, 1); bsl_op_bar(s0_ops);
            bsl_op(s0_ops, p_ao, 512, 1, 1); bsl_op_bar(s0_ops);
            att_idx = att_idx + 1;
        }

        // Fused Attn HC_COMBINE + FFN HC_NORM + Q8_1 -> FFN HC_DOWN/INJ/UP/MIX (INT8 DP4A!)
        let p_cnf = bsl_pipe(SHADER_BASALT_HC_COMBINE_NORM, SHADER_BASALT_HC_COMBINE_NORM_PTX, 4, 4);
        vk_pipe_bind(p_cnf, [b_blk_out, b_inj4, b_hc_norm, bsl_u32_2(f_hc * 8192, 1)], [b_res_hc, b_hc_n, b_hc_nq8, b_hc_ndb]);
        let p_fd = tensor_pipe_gemm_i8_dp4a_b1();
        vk_pipe_bind(p_fd, [b_hc_nq8, b_hc_ndb, b_hc_dn_w, b_hc_dn_s, bsl_u32_4(256, 512, f_hc * 256 * 512, f_hc * 256)], [b_hc_d]);
        let p_fi = bsl_pipe(SHADER_PUPS_GEMV_F16, SHADER_PUPS_GEMV_F16_PTX, 3, 1);
        vk_pipe_bind(p_fi, [b_hc_n, b_hc_inj, bsl_u32_4(4, 8192, f_hc * 4 * 4096, 4)], [b_inj4]);
        let p_fu = tensor_pipe_gemm_i8_dp4a_b1();
        vk_pipe_bind(p_fu, [b_hc_dq8, b_hc_ddb, b_hc_up_w, b_hc_up_s, bsl_u32_4(8192, 16, f_hc * 8192 * 16, f_hc * 8192)], [b_hc_u]);
        bsl_op(s0_ops, p_cnf, 4, 1, 1); bsl_op_bar(s0_ops);
        bsl_op(s0_ops, p_fd, 64, 1, 1);
        bsl_op(s0_ops, p_fi, 1, 1, 1); bsl_op_bar(s0_ops);
        bsl_op(s0_ops, p_q_hcd, 1, 1, 1); bsl_op_bar(s0_ops);
        bsl_op(s0_ops, p_fu, 2048, 1, 1); bsl_op_bar(s0_ops);
        bsl_op(s0_ops, p_hc_mix, 8, 1, 1); bsl_op_bar(s0_ops);

        // Router + Shared Expert (INT8) + 5-Bank NVFP4 MoE (Gate+Up & Down)!
        let lu = l as u32;
        let p_rt = bsl_pipe(SHADER_PUPS_GEMV_F16, SHADER_PUPS_GEMV_F16_PTX, 3, 1);
        vk_pipe_bind(p_rt, [b_cur, b_router, bsl_u32_4(256, 2048, lu * 256 * 1024, 0)], [b_rt_log]);
        let p_sg = bsl_pipe(SHADER_PUPS_GEMV_F16, SHADER_PUPS_GEMV_F16_PTX, 3, 1);
        vk_pipe_bind(p_sg, [b_cur, b_sh_gate, bsl_u32_4(1, 2048, lu * 1024, 0)], [b_sh_gt]);
        let p_shg = tensor_pipe_gemm_i8_dp4a_b1();
        vk_pipe_bind(p_shg, [b_cur_q8, b_cur_db, b_sh_g_w, b_sh_g_s, bsl_u32_4(512, 128, lu * 512 * 128, lu * 512)], [b_sh_g]);
        let p_shu = tensor_pipe_gemm_i8_dp4a_b1();
        vk_pipe_bind(p_shu, [b_cur_q8, b_cur_db, b_sh_u_w, b_sh_u_s, bsl_u32_4(512, 128, lu * 512 * 128, lu * 512)], [b_sh_u]);
        let p_shd = tensor_pipe_gemm_i8_dp4a_b1();
        vk_pipe_bind(p_shd, [b_sh_q8, b_sh_db, b_sh_d_w, b_sh_d_s, bsl_u32_4(2048, 32, lu * 2048 * 32, lu * 2048)], [b_sh_out]);

        let p_mgu = bsl_pipe(SHADER_BASALT_MOE_NVFP4_GATE_UP, SHADER_BASALT_MOE_NVFP4_GATE_UP_PTX, 13, 1);
        vk_pipe_bind(p_mgu, [b_cur_q8, b_cur_db, b_top_ids, b_slot_map, b_exp0, b_exp1, b_exp2, b_exp3, b_exp4, b_exp5, b_ue4m3_lut, b_pair_lut, bsl_u32_4(lu, 110593, 36864, 110592)], [b_moe_mid]);
        let p_mdn = bsl_pipe(SHADER_BASALT_MOE_NVFP4_DOWN, SHADER_BASALT_MOE_NVFP4_DOWN_PTX, 16, 1);
        vk_pipe_bind(p_mdn, [b_moe_mq8, b_moe_md, b_top_ids, b_top_w, b_sh_out, b_sh_gt, b_slot_map, b_exp0, b_exp1, b_exp2, b_exp3, b_exp4, b_exp5, b_ue4m3_lut, b_pair_lut, bsl_u32_4(lu, 110593, 73728, 110592)], [b_blk_out]);
        if l == 0 { pr_rt = p_rt; pr_mgu = p_mgu; pr_mdn = p_mdn; pr_sd = p_shd; }

        bsl_op(s0_ops, p_rt, 64, 1, 1);
        bsl_op(s0_ops, p_sg, 1, 1, 1);
        bsl_op(s0_ops, p_shg, 128, 1, 1);
        bsl_op(s0_ops, p_shu, 128, 1, 1); bsl_op_bar(s0_ops);
        bsl_op(s0_ops, p_rt_top, 1, 1, 1);
        bsl_op(s0_ops, p_sh_sw, 2, 1, 1); bsl_op_bar(s0_ops);
        bsl_op(s0_ops, p_mgu, 128, 8, 1);
        bsl_op(s0_ops, p_shd, 512, 1, 1); bsl_op_bar(s0_ops);
        bsl_op(s0_ops, p_qmid, 2, 8, 1); bsl_op_bar(s0_ops);
        bsl_op(s0_ops, p_mdn, 512, 1, 1); bsl_op_bar(s0_ops);

        let h_next = ((l + 1) * 2) as u32;
        let do_n: u32 = if l == 0 { 0 } else { 1 };
        let p_cnn = bsl_pipe(SHADER_BASALT_HC_COMBINE_NORM, SHADER_BASALT_HC_COMBINE_NORM_PTX, 4, 4);
        vk_pipe_bind(p_cnn, [b_blk_out, b_inj4, b_hc_norm, bsl_u32_2(h_next * 8192, do_n)], [b_res_hc, b_hc_n, b_hc_nq8, b_hc_ndb]);
        bsl_op(s0_ops, p_cnn, 4, 1, 1); bsl_op_bar(s0_ops);
    }

    // Final Output HC (already normed + Q8_1 by layer 39's fused HC_COMBINE_NORM!) + Head_I8 + Argmax
    let o_hc = (L * 2) as u32;
    let p_od = tensor_pipe_gemm_i8_dp4a_b1();
    vk_pipe_bind(p_od, [b_hc_nq8, b_hc_ndb, b_hc_dn_w, b_hc_dn_s, bsl_u32_4(256, 512, o_hc * 256 * 512, o_hc * 256)], [b_hc_d]);
    let p_ou = tensor_pipe_gemm_i8_dp4a_b1();
    vk_pipe_bind(p_ou, [b_hc_dq8, b_hc_ddb, b_hc_up_w, b_hc_up_s, bsl_u32_4(8192, 16, o_hc * 8192 * 16, o_hc * 8192)], [b_hc_u]);
    let p_lm = tensor_pipe_gemm_i8_dp4a_b1();
    vk_pipe_bind(p_lm, [b_cur_q8, b_cur_db, b_lm_w, b_lm_s, bsl_u32_4(V as u32, 128, 0, 0)], [b_logits]);
    let p_a1 = bsl_pipe(SHADER_PUPS_ARGMAX_P1, SHADER_PUPS_ARGMAX_P1_PTX, 2, 2);
    vk_pipe_bind(p_a1, [b_logits, bsl_u32_1(V as u32)], [b_pval, b_pidx]);
    let p_a2 = bsl_pipe(SHADER_PUPS_ARGMAX_P2, SHADER_PUPS_ARGMAX_P2_PTX, 2, 1);
    vk_pipe_bind(p_a2, [b_pval, b_pidx], [b_out_tok]);

    bsl_op(s0_ops, p_od, 64, 1, 1); bsl_op_bar(s0_ops);
    bsl_op(s0_ops, p_q_hcd, 1, 1, 1); bsl_op_bar(s0_ops);
    bsl_op(s0_ops, p_ou, 2048, 1, 1); bsl_op_bar(s0_ops);
    bsl_op(s0_ops, p_hc_mix, 8, 1, 1); bsl_op_bar(s0_ops);
    bsl_op(s0_ops, p_lm, ((V + 3) / 4) as u32, 1, 1); bsl_op_bar(s0_ops);
    bsl_op(s0_ops, p_a1, 64, 1, 1); bsl_op_bar(s0_ops);
    bsl_op(s0_ops, p_a2, 1, 1, 1);
    bsl_ops_record(s0_ops, 0, 1);
    if use_ix { bsl_ops_record(s0_ops, 15, 2); } // slot 15 = slot 0 with sparse attention

    // 4b. If built-in DFlash-2 is active, allocate B=8 verify scratch + record Slot 3 (Verify) & Slot 4 (Commit)!
    var b8_res_hc: i64 = -1; var b8_ple_in: i64 = -1;
    var b8_ver_toks: i64 = -1; var b8_n_acc: i64 = -1;
    var b8_all_top: i64 = -1;
    var b8_logits_g: i64 = -1;
    var b_swap_list: i64 = -1; var b_swap_n: i64 = -1;
    var b64_res_hc: i64 = -1; var b64_ple_in: i64 = -1;
    var b64_emb_host: i64 = -1; var b64_ple_host: i64 = -1;
    var b64_hit_cnt: i64 = -1; var b64_cp_off: i64 = -1;
    var b64_cold_meta: i64 = -1; var b64_cold_info: i64 = -1;
    var b64_cold_ts: i64 = -1;
    var b64_cur_wake: i64 = -1;
    var b_exp_dma: i64 = -1;
    var b64_dma_eid0: i64 = -1; var b64_dma_cnt0: i64 = -1;
    var b64_dma_ts0: i64 = -1; var b64_dma_n0: i64 = -1; var b64_dma_smap0: i64 = -1;
    var b64_dma_eid1: i64 = -1; var b64_dma_cnt1: i64 = -1;
    var b64_dma_ts1: i64 = -1; var b64_dma_n1: i64 = -1; var b64_dma_smap1: i64 = -1;
    var p64_mgu_dma0: i64 = -1; var p64_mdn_dma0: i64 = -1;
    var p64_mgu_dma1: i64 = -1; var p64_mdn_dma1: i64 = -1;
    var has_b64: bool = false;
    var has_b512_inj: bool = false;
    var pf_cu = BslPfCu {
        ok: false,
        p_quant_tok: -1, p_gemm_i8_big: -1, p_gemm_i8_128: -1, p_gemm_i8_sm: -1, p_gemm_f16: -1, p_gemm_f16_thin: -1,
        p_hc_cn_inj: -1, p_hc_dn_sk8: -1, p_hc_dn_red: -1, p_hc_up_mix: -1, p_sh_swiglu: -1, p_res_bf16: -1,
        p_rt_top8: -1, p_moe_cnt: -1, p_moe_bld: -1, p_moe_sct: -1, p_moe_gu: -1, p_moe_dn: -1,
        p_ple_gn: -1, p_ple_conv: -1, p_ple_cmt: -1, p_hc_inj: -1,
        p_gdn_p: -1, p_gdn_r: -1, p_gdn_n: -1, p_kvw: -1, p_qa: -1, p_kvw_f16: -1, p_qa_f16: -1, p_q8_to_kvi8: -1,
        p_ix_app: -1, p_ix_qn: -1, p_ix_sc: -1, p_ix_sel: -1, p_ix_un: -1, p_ix_fl: -1, p_ix_al: -1, p_sg: -1,
        p_gemm_q8_0: -1, p_df_norm: -1, p_df_kvinj: -1,
        b_cfg_ring: -1, b_cfg_ring_h: -1, cfg_a: [], cfg_base: 0, cfg_cur: 0, cfg_flushed: 0,
        b_hot_meta: -1, b_hot_meta_d: -1, b_cold_info: -1,
        b_dma_meta_h: [-1; 4], b_dma_meta_d: [-1; 4],
        dma_tile_stride: 0, dma_meta_bytes: 0,
        b_dma_smap: [-1; 4], b_dma_n: [-1; 4],
        b_dma_eid: [-1; 4], b_dma_off: [-1; 4], b_dma_cnt: [-1; 4],
        tile_cap: 0, nv_cap: 0, lend_cap: 0,
        b_emb_host: -1, b_ple_host: -1, b_tfeat_host: -1, b_exp_backup: -1,
        cold_info_h: [], dma_smap_h: [], dma_eid_h: [], dma_off_h: [], dma_cnt_h: [],
    };
    var pf_refs = BslPfCuRefs {
        max_seq: 0, host_bank_cap: 0, blob_bytes: 0, has_df: false, df_b_dyn_inj: -1,
        df_b_fc_q: -1, df_b_fc_s: -1, df_b_norms: -1, df_b_kn: -1,
        df_b_k_q: -1, df_b_k_s: -1, df_b_v_q: -1, df_b_v_s: -1,
        df_b_cossin: -1, df_b_k_cache: -1, df_b_v_cache: -1,
        b_hc_norm: -1, b_hc_inj: -1, b_hc_dn_w: -1, b_hc_dn_s: -1, b_hc_up_w: -1, b_hc_up_s: -1,
        b_ple_k: -1, b_ple_v: -1, b_ple_nq: -1, b_ple_nk: -1, b_ple_nc: -1, b_ple_cw: -1, b_ple_cst: -1,
        b_gdn_qkv_w: -1, b_gdn_qkv_s: -1, b_gdn_ba: -1, b_gdn_conv: -1, b_gdn_prm: -1,
        b_gdn_out_w: -1, b_gdn_out_s: -1, b_gdn_cst: -1, b_gdn_sst: -1,
        b_att_q_w: -1, b_att_q_s: -1, b_att_k_w: -1, b_att_k_s: -1, b_att_v_w: -1, b_att_v_s: -1,
        b_att_o_w: -1, b_att_o_s: -1, b_att_qkn: -1, b_cossin: -1, b_k_cache: -1, b_v_cache: -1,
        b_router: -1, b_sh_gate: -1, b_sh_g_w: -1, b_sh_g_s: -1, b_sh_u_w: -1, b_sh_u_s: -1,
        b_sh_d_w: -1, b_sh_d_s: -1, b_slot_map: -1, b_rd_cfg: -1, b_pos_buf: -1,
        b_exp0: -1, b_exp4: -1, b_exp5: -1, b_exp_dma: -1,
        b64_res_hc: -1, b64_ple_in: -1, b64_hc_n: -1, b64_hc_ds: -1, b64_inj4: -1,
        b64_cur: -1, b64_blk_out: -1, b64_qkvz: -1, b64_ba: -1, b64_ssm_w: -1, b64_mid_f32: -1,
        b64_att_q: -1, b64_att_k: -1, b64_att_v: -1, b64_rt_log: -1, b64_moe_mid: -1, b64_dn_tmp: -1,
        b64_sh_out: -1, b64_sh_gt: -1, b64_ple_ko: -1, b64_ple_vo: -1, b64_ple_gn: -1, b64_tfeat: -1,
        b_ix_q_w: -1, b_ix_q_s: -1, b_ix_k_w: -1, b_ix_k_s: -1, b_ix_nrm: -1, b_ix_pool: -1, b_ix_ring: -1, ix_max_blk: 0,
    };
    let use_hybrid_pf: bool = !is_apple_gpu;
    var pr64_ad: i64 = -1; var pr64_ai: i64 = -1; var pr64_au: i64 = -1;
    var pr64_qkv: i64 = -1; var pr64_gdn_p: i64 = -1; var pr64_gdn: i64 = -1; var pr64_gnm: i64 = -1; var pr64_go: i64 = -1;
    var pr64_aq: i64 = -1; var pr64_qa: i64 = -1; var pr64_ao: i64 = -1;
    var pr64_cnf: i64 = -1; var pr64_rt: i64 = -1; var pr64_top: i64 = -1; var pr64_cnt: i64 = -1; var pr64_plan: i64 = -1;
    var pr64_mgu: i64 = -1; var pr64_mdn: i64 = -1; var pr64_cnn: i64 = -1;
    var pr64_shg: i64 = -1; var pr64_shd: i64 = -1;
    var b8_cur: i64 = -1; var b8_top_ids: i64 = -1; var b8_top_w: i64 = -1; var b8_dn_tmp: i64 = -1;
    var b8_db_ctrl: i64 = -1; var b8_db_plan_u32: i64 = -1; var b8_db_plan_w: i64 = -1;
    var b8_cur_host: i64 = -1; var b8_cpu_out: i64 = -1; var b8_step_seq: i64 = -1;
    var use_fp4_db: bool = false;
    var db_step_seq: u32 = 0;
    var p8_hn0_g: i64 = -1; var p8_q_hcn_g: i64 = -1; var p8_ple_k_g: i64 = -1; var p8_ple_v_g: i64 = -1; var p8_ple_st_g: i64 = -1;
    var p8_od_g: i64 = -1; var p8_ou_g: i64 = -1; var p8_lm_g: i64 = -1; var p8_a1_g: i64 = -1; var p8_a2_g: i64 = -1;
    var p8_qx: i64 = -1; var p8_msum: i64 = -1;
    var p8_layers: B8LayerPipes[>..] = [];
    if use_spec {
        b8_res_hc   = vk_buf_create(8 * 8192 * 4);
        b8_ple_in   = vk_buf_create(8 * 2048 * 4);
        b8_ver_toks = vk_buf_create(8 * 4);
        b8_n_acc    = vk_buf_create(4);

        let use_fp4_q4  = vk_cuda_cc() == 120 && cu_single_vram;
        let b8_hc_n     = vk_buf_create(8 * 8192 * 4);
        let b8_hc_nq8   = vk_buf_create(8 * 2048 * 4);
        let b8_hc_ndb   = vk_buf_create(8 * 1024 * 4);
        let b8_hc_ds    = vk_buf_create(if use_fp4_q4 { 4 * 8 * 256 * 4 } else { 8 * 256 * 4 });
        let b8_inj4     = vk_buf_create(8 * 4 * 4);
        b8_cur          = if use_b8_hybrid { vk_buf_create_host(8 * 2048 * 4) } else { vk_buf_create(8 * 2048 * 4) };
        let b8_cur_q8   = vk_buf_create(8 * 512 * 4);
        let b8_cur_db   = vk_buf_create(8 * 256 * 4);
        let b8_blk_out  = vk_buf_create(8 * 2048 * 4);
        let b8_qkvz     = vk_buf_create(8 * 12288 * 4);
        let b8_ba       = vk_buf_create(8 * 64 * 4);
        let b8_mid_q8   = vk_buf_create(8 * 1024 * 4);
        let b8_mid_db   = vk_buf_create(8 * 512 * 4);
        let b8_att_q    = vk_buf_create(8 * 8192 * 4);
        let b8_att_k    = vk_buf_create(8 * 512 * 4);
        let b8_att_v    = vk_buf_create(8 * 512 * 4);
        let b8_rt_log   = vk_buf_create(if use_fp4_q4 { 4 * 8 * 256 * 4 } else { 8 * 256 * 4 });
        b8_top_ids      = if use_b8_hybrid { vk_buf_create_host(8 * 8 * 4) } else { vk_buf_create(8 * 8 * 4) };
        b8_top_w        = if use_b8_hybrid { vk_buf_create_host(8 * 8 * 4) } else { vk_buf_create(8 * 8 * 4) };
        let b8_moe_mid  = vk_buf_create(8 * 8 * 512 * 4);
        let b8_cur_nv   = vk_buf_create(8 * 288 * 4);
        let b8_mid_nv   = vk_buf_create(64 * 72 * 4);
        let b8_top_src  = vk_buf_create(64 * 4);
        use_fp4_db      = use_fp4_q4 && db_is_supported() != 0;
        if use_fp4_q4 {
            if b_exp_dma < 0 { b_exp_dma = vk_buf_create(64 * blob_bytes); }
            b8_db_ctrl     = vk_buf_create_host(L * 32 * 4);
            b8_db_plan_u32 = vk_buf_create_host((64 + 512) * 4);
            b8_db_plan_w   = vk_buf_create_host(512 * 4);
            b8_cur_host    = vk_buf_create_host(8 * 2048 * 4);
            b8_cpu_out     = vk_buf_create_host(64 * 2048 * 4);
            b8_step_seq    = vk_buf_create_host(4);
            var z_ctrl: u32[>..] = []; z_ctrl.resize(L * 32, 0);
            vk_upload_u32(b8_db_ctrl, z_ctrl);
            vk_upload_u32(b8_step_seq, [0 as u32]);
            p8_qx = vk_pipe_create(SHADER_BASALT_QUANT_NVFP4_B8_PTX, 2, 2);
            vk_pipe_bind(p8_qx, [b8_cur, bsl_u32_2(32, if use_fp4_db { 1 } else { 0 })], [b8_cur_nv, b8_cur_host]);
        }
        let b8_plan_eid = vk_buf_create(64 * 4);
        let b8_plan_cnt = vk_buf_create(64 * 4);
        let b8_plan_ts  = vk_buf_create(64 * 8 * 4);
        let b8_plan_n   = vk_buf_create(8);
        b8_all_top      = if is_cuda_rt { vk_buf_create_host(L * 64 * 4) } else { vk_buf_create(L * 64 * 4) };
        b8_dn_tmp       = if use_b8_hybrid { vk_buf_create_host(64 * 2048 * 4) } else { vk_buf_create(64 * 2048 * 4) };
        let b8_sh_q8    = vk_buf_create(8 * 128 * 4);
        let b8_sh_db    = vk_buf_create(8 * 64 * 4);
        let b8_sh_out   = vk_buf_create(8 * 2048 * 4);
        let b8_sh_gt    = vk_buf_create(8 * 4);
        var b8_qsa_po: i64 = -1;
        var b8_qsa_pml: i64 = -1;
        if use_fp4_q4 {
            p8_msum = vk_pipe_create(SHADER_BASALT_CU_MOE_SUM_V4_B8_PTX, 5, 1);
            vk_pipe_bind(p8_msum, [b8_dn_tmp, b8_cpu_out, b8_top_src, b8_sh_out, b8_sh_gt], [b8_blk_out]);
            b8_qsa_po  = vk_buf_create(8 * 16 * 16 * 256 * 4);
            b8_qsa_pml = vk_buf_create(8 * 16 * 16 * 2 * 4);
        }
        let b8_ple_ko   = vk_buf_create(8 * 8192 * 4);
        let b8_ple_vo   = vk_buf_create(8 * 2048 * 4);
        let b8_ple_gn   = vk_buf_create(8 * 8192 * 4);
        let b8_ssm_work = vk_buf_create(8 * 4096 * 4);
        let b8_k_hist   = vk_buf_create(30 * 32 * 8 * 128 * 4);
        let b8_del_hist = vk_buf_create(30 * 32 * 8 * 128 * 4);
        let b8_dec_hist = vk_buf_create(30 * 32 * 8 * 4);
        let b8_qkv_hist = vk_buf_create(30 * 8 * 8192 * 4);
        let b8_logits   = vk_buf_create(8 * V * 4);
        b8_logits_g = b8_logits;
        let b8_pval     = vk_buf_create(8 * 64 * 4);
        let b8_pidx     = vk_buf_create(8 * 64 * 4);

        let b_rd_cfg    = vk_buf_create(8);
        vk_upload_f32(b_rd_cfg, [route_prior, route_tail_skip]);
        let p8_q_hcn  = if use_fp4_q4 { vk_pipe_create(SHADER_BASALT_CU_QUANT_Q32_B8_PTX, 2, 2) } else { tensor_pipe_quant_f32_q8() };
        if use_fp4_q4 {
            vk_pipe_bind(p8_q_hcn, [b8_hc_n, bsl_u32_1(256)], [b8_hc_nq8, b8_hc_ndb]);
        } else {
            vk_pipe_bind(p8_q_hcn, [b8_hc_n, bsl_u32_2(8192, 0)], [b8_hc_nq8, b8_hc_ndb]);
        }
        let p8_ple_k  = if use_fp4_q4 { vk_pipe_create(SHADER_BASALT_CU_GEMM_F16_MMA_B8_PTX, 3, 1) } else { bsl_pipe(SHADER_PUPS_GEMM_F16_B8, SHADER_PUPS_GEMM_F16_B8_PTX, 3, 1) };
        if use_fp4_q4 {
            vk_pipe_bind(p8_ple_k, [b8_ple_in, b_ple_k, bsl_u32_3(8192, 256, 0)], [b8_ple_ko]);
        } else {
            vk_pipe_bind(p8_ple_k, [b8_ple_in, b_ple_k, bsl_u32_5(8192, 2048, 0, 1, 8192)], [b8_ple_ko]);
        }
        let p8_ple_v  = if use_fp4_q4 { vk_pipe_create(SHADER_BASALT_CU_GEMM_F16_MMA_B8_PTX, 3, 1) } else { bsl_pipe(SHADER_PUPS_GEMM_F16_B8, SHADER_PUPS_GEMM_F16_B8_PTX, 3, 1) };
        if use_fp4_q4 {
            vk_pipe_bind(p8_ple_v, [b8_ple_in, b_ple_v, bsl_u32_3(2048, 256, 0)], [b8_ple_vo]);
        } else {
            vk_pipe_bind(p8_ple_v, [b8_ple_in, b_ple_v, bsl_u32_5(2048, 2048, 0, 1, 2048)], [b8_ple_vo]);
        }
        let p8_ple_st = bsl_pipe(SHADER_PUPS_PLE_VERIFY_B8, SHADER_PUPS_PLE_VERIFY_B8_PTX, 7, 2);
        vk_pipe_bind(p8_ple_st, [b8_ple_ko, b8_ple_vo, b_ple_nk, b_ple_nq, b_ple_nc, b_ple_cw, b_ple_cst], [b8_res_hc, b8_ple_gn]);
        let is_apple = goose_is_apple() != 0;
        let p8_lm = if use_fp4_q4 { vk_pipe_create(SHADER_BASALT_CU_GEMM_I8_MMA_W4_B8_PTX, 5, 1) } else { tensor_pipe_gemm_i8_b8_coop() };
        if use_fp4_q4 {
            vk_pipe_bind(p8_lm, [b8_cur_q8, b8_cur_db, b_lm_w, b_lm_s, bsl_u32_4(V as u32, 64, 0, 0)], [b8_logits]);
        } else {
            vk_pipe_bind(p8_lm, [b8_cur, b_lm_w, b_lm_s, bsl_u32_4(V as u32, 2048, 0, 0)], [b8_logits]);
        }
        pr8_lm = p8_lm;
        let p8_a1 = bsl_pipe(SHADER_PUPS_ARGMAX_P1_B8, SHADER_PUPS_ARGMAX_P1_B8_PTX, 2, 2);
        vk_pipe_bind(p8_a1, [b8_logits, bsl_u32_1(V as u32)], [b8_pval, b8_pidx]);
        let p8_a2 = bsl_pipe(SHADER_PUPS_ARGMAX_P2_B8, SHADER_PUPS_ARGMAX_P2_B8_PTX, 2, 1);
        vk_pipe_bind(p8_a2, [b8_pval, b8_pidx], [b8_ver_toks]);

        var s3_ops: BslOp[>..] = [];
        gdn_idx = 0; att_idx = 0;
        let p8_hn0 = bsl_pipe(SHADER_PUPS_HC_NORM_B8, SHADER_PUPS_HC_NORM_B8_PTX, 3, 1);
        vk_pipe_bind(p8_hn0, [b8_res_hc, b_hc_norm, bsl_u32_1(0)], [b8_hc_n]);
        p8_hn0_g = p8_hn0; p8_q_hcn_g = p8_q_hcn; p8_ple_k_g = p8_ple_k; p8_ple_v_g = p8_ple_v; p8_ple_st_g = p8_ple_st;
        p8_lm_g = p8_lm; p8_a1_g = p8_a1; p8_a2_g = p8_a2;
        bsl_op(s3_ops, p8_hn0, 4, 8, 1); bsl_op_bar(s3_ops);

        for l in 0..L {
            let a_hc = (l * 2) as u32;
            let f_hc = (l * 2 + 1) as u32;
            var p8_hn1_l: i64 = -1;
            var p8_cap_l: i64 = -1;
            var p8_p0: i64 = -1; var p8_p1: i64 = -1; var p8_p2: i64 = -1;
            var p8_p3: i64 = -1; var p8_p4: i64 = -1; var p8_p5: i64 = -1;
            var p8_ix = BslIxPipes { k: -1, app: -1, q: -1, qn: -1, sc: -1, sel: -1, un: -1 };
            var p8_ix_at: i64 = -1;
            var p8_qr_l: i64 = -1; var p8_dbw_l: i64 = -1; var p8_gl_l: u32 = 0;
            if l == 1 {
                bsl_op(s3_ops, p8_ple_k, if use_fp4_q4 { 512 } else { 2048 }, 1, 1);
                bsl_op(s3_ops, p8_ple_v, if use_fp4_q4 { 128 } else { 512 }, 1, 1); bsl_op_bar(s3_ops);
                bsl_op(s3_ops, p8_ple_st, 4, 1, 1); bsl_op_bar(s3_ops);
                let p8_hn1 = bsl_pipe(SHADER_PUPS_HC_NORM_B8, SHADER_PUPS_HC_NORM_B8_PTX, 3, 1);
                vk_pipe_bind(p8_hn1, [b8_res_hc, b_hc_norm, bsl_u32_1(a_hc * 8192)], [b8_hc_n]);
                p8_hn1_l = p8_hn1;
                bsl_op(s3_ops, p8_hn1, 4, 8, 1); bsl_op_bar(s3_ops);
            }
            let p8_ad = if use_fp4_q4 { vk_pipe_create(SHADER_BASALT_CU_HC_DN_Q32_B8_PTX, 5, 1) } else { bsl_pipe(SHADER_BASALT_GEMM_I8_B8_SILU25, SHADER_BASALT_GEMM_I8_B8_SILU25_PTX, 5, 1) };
            vk_pipe_bind(p8_ad, [b8_hc_nq8, b8_hc_ndb, b_hc_dn_w, b_hc_dn_s, bsl_u32_4(256, if use_fp4_q4 { 256 } else { 512 }, a_hc * 256 * 512, a_hc * 256)], [b8_hc_ds]);
            let p8_ai = if use_fp4_q4 { vk_pipe_create(SHADER_BASALT_CU_GEMM_F16_WIDE_PDL_B8_PTX, 3, 1) } else { tensor_pipe_gemm_f16_wide() };
            if use_fp4_q4 {
                vk_pipe_bind(p8_ai, [b8_hc_n, b_hc_inj, bsl_u32_4(4, 1024, a_hc * 4 * 1024, 4)], [b8_inj4]);
            } else {
                vk_pipe_bind(p8_ai, [b8_hc_n, b_hc_inj, bsl_u32_4(4, 8192, a_hc * 4 * 1024, 4)], [b8_inj4]);
            }
            let p8_au = if use_fp4_q4 { vk_pipe_create(SHADER_BASALT_CU_HC_UP_MIX_MMA_B8_PTX, 5, 3) } else { bsl_pipe(SHADER_BASALT_HC_UP_MIX_Q8_B8_COOP, SHADER_BASALT_HC_UP_MIX_Q8_B8_COOP_PTX, 5, 3) };
            vk_pipe_bind(p8_au, [b8_hc_ds, b_hc_up_w, b_hc_up_s, b8_hc_n, bsl_u32_2(a_hc * 8192 * 16, a_hc * 8192)], [b8_cur, b8_cur_q8, b8_cur_db]);
            if l == 0 { pr8_hd = p8_ad; pr8_hu = p8_au; }
            if l == 0 || l == 1 {
                bsl_op(s3_ops, p8_q_hcn, if use_fp4_q4 { 256 } else { 32 }, 8, 1); bsl_op_bar(s3_ops);
            }
            bsl_op(s3_ops, p8_ad, if use_fp4_q4 { 16 } else { 256 }, if use_fp4_q4 { 4 } else { 1 }, 1);
            bsl_op(s3_ops, p8_ai, 4, 8, 1); bsl_op_bar(s3_ops);
            bsl_op(s3_ops, p8_au, if use_fp4_q4 { 64 } else { 128 }, 1, 1); bsl_op_bar(s3_ops);
            if df.ok && (l == 20 || l == 24 || l == 28 || l == 32 || l == 36) {
                let tidx = ((l - 20) / 4) as u32;
                let p8_cap = bsl_pipe(SHADER_QDF2_COPY_TAP_B8, SHADER_QDF2_COPY_TAP_B8_PTX, 2, 1);
                vk_pipe_bind(p8_cap, [b8_cur, bsl_u32_1(tidx)], [df.b_tfeat]);
                p8_cap_l = p8_cap;
                bsl_op(s3_ops, p8_cap, 8, 8, 1);
            }

            let is_gdn_l: bool = (l % 4) != 3;
            if is_gdn_l {
                let gl = gdn_idx as u32;
                p8_gl_l = gl;
                let c_gl = bsl_u32_1(gl);
                let p8_qkv = if use_fp4_q4 { vk_pipe_create(SHADER_BASALT_CU_GEMM_I8_MMA_W4_B8_PTX, 5, 1) } else { tensor_pipe_gemm_i8_b8_coop() };
                if use_fp4_q4 {
                    vk_pipe_bind(p8_qkv, [b8_cur_q8, b8_cur_db, b_gdn_qkv_w, b_gdn_qkv_s, bsl_u32_4(12288, 64, gl * 12288 * 128, gl * 12288)], [b8_qkvz]);
                } else {
                    vk_pipe_bind(p8_qkv, [b8_cur, b_gdn_qkv_w, b_gdn_qkv_s, bsl_u32_4(12288, 2048, gl * 12288 * 128, gl * 12288)], [b8_qkvz]);
                }
                let p8_ba  = if use_fp4_q4 { vk_pipe_create(SHADER_BASALT_CU_GEMM_F16_MMA_B8_PTX, 3, 1) } else { bsl_pipe(SHADER_PUPS_GEMM_F16_B8, SHADER_PUPS_GEMM_F16_B8_PTX, 3, 1) };
                if use_fp4_q4 {
                    vk_pipe_bind(p8_ba, [b8_cur, b_gdn_ba, bsl_u32_3(64, 256, gl * 64 * 256)], [b8_ba]);
                } else {
                    vk_pipe_bind(p8_ba, [b8_cur, b_gdn_ba, bsl_u32_5(64, 2048, gl * 64 * 1024, 1, 64)], [b8_ba]);
                }
                let p8_sc  = if use_fp4_q4 { vk_pipe_create(SHADER_BASALT_CU_GDN_SAVE_CONV_B8_PTX, 2, 1) } else { bsl_pipe(SHADER_PUPS_GDN_SAVE_CONV_B8, SHADER_PUPS_GDN_SAVE_CONV_B8_PTX, 2, 1) };
                vk_pipe_bind(p8_sc, [b8_qkvz, c_gl], [b8_qkv_hist]);
                let p8_gdn = if use_fp4_q4 { vk_pipe_create(SHADER_BASALT_CU_GDN_VERIFY_B8_PTX, 7, 4) } else { bsl_pipe(SHADER_PUPS_GDN_VERIFY_B8, SHADER_PUPS_GDN_VERIFY_B8_PTX, 7, 4) };
                vk_pipe_bind(p8_gdn, [b8_qkvz, b8_ba, b_gdn_conv, b_gdn_prm, b_gdn_cst, b_gdn_sst, if use_fp4_q4 { bsl_u32_2(gl, 8) } else { c_gl }], [b8_ssm_work, b8_k_hist, b8_del_hist, b8_dec_hist]);
                let p8_gnm = if use_fp4_q4 { vk_pipe_create(SHADER_BASALT_CU_GDN_NORM_Q32_B8_PTX, 4, 2) } else { bsl_pipe(SHADER_PUPS_GDN_NORM_Q8_B8, SHADER_PUPS_GDN_NORM_Q8_B8_PTX, 4, 2) };
                vk_pipe_bind(p8_gnm, [b8_ssm_work, b8_qkvz, b_gdn_prm, c_gl], [b8_mid_q8, b8_mid_db]);
                let p8_go  = if use_fp4_q4 { vk_pipe_create(SHADER_BASALT_CU_GEMM_I8_MMA_W1_B8_PTX, 5, 1) } else { tensor_pipe_gemm_i8_dp4a_b8() };
                vk_pipe_bind(p8_go, [b8_mid_q8, b8_mid_db, b_gdn_out_w, b_gdn_out_s, bsl_u32_4(2048, if use_fp4_q4 { 128 } else { 256 }, gl * 2048 * 256, gl * 2048)], [b8_blk_out]);
                if gl == 0 { pr8_qkv = p8_qkv; pr8_gdn = p8_gdn; pr8_gnm = p8_gnm; pr8_go = p8_go; }
                p8_p0 = p8_qkv; p8_p1 = p8_ba; p8_p2 = p8_sc; p8_p3 = p8_gdn; p8_p4 = p8_gnm; p8_p5 = p8_go;
                bsl_op(s3_ops, p8_qkv, if use_fp4_q4 { 384 } else { 192 }, 1, 1);
                bsl_op(s3_ops, p8_ba, if use_fp4_q4 { 4 } else { 16 }, 1, 1); bsl_op_bar(s3_ops);
                bsl_op(s3_ops, p8_sc, if use_fp4_q4 { 8 } else { 32 }, 8, 1);
                bsl_op(s3_ops, p8_gdn, 32, if use_fp4_q4 { 8 } else { 4 }, 1); bsl_op_bar(s3_ops);
                bsl_op(s3_ops, p8_gnm, 32, 8, 1); bsl_op_bar(s3_ops);
                bsl_op(s3_ops, p8_go, if use_fp4_q4 { 128 } else { 512 }, 1, 1); bsl_op_bar(s3_ops);
                gdn_idx = gdn_idx + 1;
            } else {
                let al = att_idx as u32;
                let c_al = bsl_u32_2(al, max_seq as u32);
                let p8_aq = if use_fp4_q4 { vk_pipe_create(SHADER_BASALT_CU_GEMM_I8_MMA_W4_B8_PTX, 5, 1) } else { tensor_pipe_gemm_i8_b8_coop() };
                if use_fp4_q4 {
                    vk_pipe_bind(p8_aq, [b8_cur_q8, b8_cur_db, b_att_q_w, b_att_q_s, bsl_u32_4(8192, 64, al * 8192 * 128, al * 8192)], [b8_att_q]);
                } else {
                    vk_pipe_bind(p8_aq, [b8_cur, b_att_q_w, b_att_q_s, bsl_u32_4(8192, 2048, al * 8192 * 128, al * 8192)], [b8_att_q]);
                }
                let p8_ak = if use_fp4_q4 { vk_pipe_create(SHADER_BASALT_CU_GEMM_I8_MMA_SK4_B8_PTX, 5, 1) } else { tensor_pipe_gemm_i8_dp4a_b8() };
                vk_pipe_bind(p8_ak, [b8_cur_q8, b8_cur_db, b_att_k_w, b_att_k_s, bsl_u32_4(512, if use_fp4_q4 { 64 } else { 128 }, al * 512 * 128, al * 512)], [b8_att_k]);
                let p8_av = if use_fp4_q4 { vk_pipe_create(SHADER_BASALT_CU_GEMM_I8_MMA_SK4_B8_PTX, 5, 1) } else { tensor_pipe_gemm_i8_dp4a_b8() };
                vk_pipe_bind(p8_av, [b8_cur_q8, b8_cur_db, b_att_v_w, b_att_v_s, bsl_u32_4(512, if use_fp4_q4 { 64 } else { 128 }, al * 512 * 128, al * 512)], [b8_att_v]);
                let p8_kvw = if use_fp4_q4 { vk_pipe_create(SHADER_BASALT_CU_QSA_KV_WRITE_B8_PTX, 6, 2) } else { bsl_pipe(SHADER_BASALT_QSA_KV_WRITE_F16, SHADER_BASALT_QSA_KV_WRITE_F16_PTX, 6, 2) };
                vk_pipe_bind(p8_kvw, [b8_att_k, b8_att_v, b_att_qkn, b_cossin, b_pos_buf, c_al], [b_k_cache, b_v_cache]);
                let p8_qa  = if use_fp4_q4 { vk_pipe_create(SHADER_BASALT_CU_QSA_SPLIT_B8_PTX, 7, 2) } else { bsl_pipe(SHADER_BASALT_QSA_ATTN_F16_Q8, SHADER_BASALT_QSA_ATTN_F16_Q8_PTX, 7, 2) };
                if use_fp4_q4 {
                    vk_pipe_bind(p8_qa, [b8_att_q, b_att_qkn, b_cossin, b_k_cache, b_v_cache, b_pos_buf, c_al], [b8_qsa_po, b8_qsa_pml]);
                } else {
                    vk_pipe_bind(p8_qa, [b8_att_q, b_att_qkn, b_cossin, b_k_cache, b_v_cache, b_pos_buf, c_al], [b8_mid_q8, b8_mid_db]);
                }
                let p8_ao  = if use_fp4_q4 { vk_pipe_create(SHADER_BASALT_CU_GEMM_I8_MMA_W1_B8_PTX, 5, 1) } else { tensor_pipe_gemm_i8_dp4a_b8() };
                vk_pipe_bind(p8_ao, [b8_mid_q8, b8_mid_db, b_att_o_w, b_att_o_s, bsl_u32_4(2048, if use_fp4_q4 { 128 } else { 256 }, al * 2048 * 256, al * 2048)], [b8_blk_out]);
                if al == 0 { pr8_aq = p8_aq; pr8_qa = p8_qa; pr8_ao = p8_ao; }
                p8_p0 = p8_aq; p8_p1 = p8_ak; p8_p2 = p8_av; p8_p3 = p8_kvw; p8_p4 = p8_qa; p8_p5 = p8_ao;
                bsl_op(s3_ops, p8_aq, if use_fp4_q4 { 256 } else { 128 }, 1, 1);
                bsl_op(s3_ops, p8_ak, if use_fp4_q4 { 64 } else { 128 }, 1, 1);
                bsl_op(s3_ops, p8_av, if use_fp4_q4 { 64 } else { 128 }, 1, 1);
                if use_ix {
                    p8_ix = bsl_ix_pipes(ix, al, false, b8_cur_q8, b8_cur_db, b_cossin, b_pos_buf);
                    p8_ix_at = vk_pipe_create(SHADER_BASALT_CU_IX_ATTN_LIST_PTX, 9, 2);
                    vk_pipe_bind(p8_ix_at, [b8_att_q, b_att_qkn, b_cossin, b_k_cache, b_v_cache, ix.ent, ix.cnt, b_pos_buf, bsl_u32_4(al, max_seq as u32, IX_LIST1 as u32, 16)], [b8_qsa_po, b8_qsa_pml]);
                    bsl_ix_ops_proj(s3_ops, p8_ix, false);
                }
                bsl_op_bar(s3_ops);
                bsl_op(s3_ops, p8_kvw, 2, 8, 1);
                if use_ix { bsl_ix_ops_append(s3_ops, p8_ix, 8); }
                bsl_op_bar(s3_ops);
                if use_fp4_q4 {
                    let p8_qr = vk_pipe_create(SHADER_BASALT_CU_QSA_REDUCE_Q32_B8_PTX, 4, 2);
                    vk_pipe_bind(p8_qr, [b8_qsa_po, b8_qsa_pml, b8_att_q, b_pos_buf], [b8_mid_q8, b8_mid_db]);
                    p8_qr_l = p8_qr;
                    if use_ix {
                        bsl_ix_ops_select(s3_ops, p8_ix, ix_max_blk, 8);
                        bsl_op_if(s3_ops, 2, p8_ix_at, 2, 8, 16);
                    }
                    bsl_op_if(s3_ops, 1, p8_qa, 2, 8, 16); bsl_op_bar(s3_ops);
                    bsl_op(s3_ops, p8_qr, 16, 8, 1); bsl_op_bar(s3_ops);
                } else {
                    bsl_op(s3_ops, p8_qa, 16, 8, 1); bsl_op_bar(s3_ops);
                }
                bsl_op(s3_ops, p8_ao, if use_fp4_q4 { 128 } else { 512 }, 1, 1); bsl_op_bar(s3_ops);
                att_idx = att_idx + 1;
            }

            let p8_cnf = if use_fp4_q4 {
                vk_pipe_create(SHADER_BASALT_CU_HC_COMBINE_NORM_Q32_B8_PTX, 4, 4)
            } else {
                bsl_pipe(SHADER_BASALT_HC_COMBINE_NORM, SHADER_BASALT_HC_COMBINE_NORM_PTX, 4, 4)
            };
            vk_pipe_bind(p8_cnf, [b8_blk_out, b8_inj4, b_hc_norm, bsl_u32_2(f_hc * 8192, 1)], [b8_res_hc, b8_hc_n, b8_hc_nq8, b8_hc_ndb]);
            if l == 0 { pr8_cnf = p8_cnf; }
            let p8_fd = if use_fp4_q4 { vk_pipe_create(SHADER_BASALT_CU_HC_DN_Q32_B8_PTX, 5, 1) } else { bsl_pipe(SHADER_BASALT_GEMM_I8_B8_SILU25, SHADER_BASALT_GEMM_I8_B8_SILU25_PTX, 5, 1) };
            vk_pipe_bind(p8_fd, [b8_hc_nq8, b8_hc_ndb, b_hc_dn_w, b_hc_dn_s, bsl_u32_4(256, if use_fp4_q4 { 256 } else { 512 }, f_hc * 256 * 512, f_hc * 256)], [b8_hc_ds]);
            let p8_fi = if use_fp4_q4 { vk_pipe_create(SHADER_BASALT_CU_GEMM_F16_WIDE_PDL_B8_PTX, 3, 1) } else { tensor_pipe_gemm_f16_wide() };
            if use_fp4_q4 {
                vk_pipe_bind(p8_fi, [b8_hc_n, b_hc_inj, bsl_u32_4(4, 1024, f_hc * 4 * 1024, 4)], [b8_inj4]);
            } else {
                vk_pipe_bind(p8_fi, [b8_hc_n, b_hc_inj, bsl_u32_4(4, 8192, f_hc * 4 * 1024, 4)], [b8_inj4]);
            }
            let p8_fu = if use_fp4_q4 { vk_pipe_create(SHADER_BASALT_CU_HC_UP_MIX_MMA_B8_PTX, 5, 3) } else { bsl_pipe(SHADER_BASALT_HC_UP_MIX_Q8_B8_COOP, SHADER_BASALT_HC_UP_MIX_Q8_B8_COOP_PTX, 5, 3) };
            vk_pipe_bind(p8_fu, [b8_hc_ds, b_hc_up_w, b_hc_up_s, b8_hc_n, bsl_u32_2(f_hc * 8192 * 16, f_hc * 8192)], [b8_cur, b8_cur_q8, b8_cur_db]);
            bsl_op(s3_ops, p8_cnf, 4, 8, 1); bsl_op_bar(s3_ops);
            bsl_op(s3_ops, p8_fd, if use_fp4_q4 { 16 } else { 256 }, if use_fp4_q4 { 4 } else { 1 }, 1);
            bsl_op(s3_ops, p8_fi, 4, 8, 1); bsl_op_bar(s3_ops);
            bsl_op(s3_ops, p8_fu, if use_fp4_q4 { 64 } else { 128 }, 1, 1); bsl_op_bar(s3_ops);

            let lu = l as u32;
            let p8_rt  = if use_fp4_q4 { vk_pipe_create(SHADER_BASALT_CU_GEMM_F16_MMA_SK4_B8_PTX, 3, 1) } else { bsl_pipe(SHADER_BASALT_GEMM_F16_B8_SK4, SHADER_BASALT_GEMM_F16_B8_SK4_PTX, 3, 1) };
            vk_pipe_bind(p8_rt, [b8_cur, b_router, bsl_u32_3(256, if use_fp4_q4 { 256 } else { 2048 }, lu * 256 * 256)], [b8_rt_log]);
            let p8_sg  = if use_fp4_q4 { vk_pipe_create(SHADER_BASALT_CU_GEMM_F16_WIDE_PDL_B8_PTX, 3, 1) } else { tensor_pipe_gemm_f16_wide() };
            if use_fp4_q4 {
                vk_pipe_bind(p8_sg, [b8_cur, b_sh_gate, bsl_u32_4(1, 256, lu * 256, 1)], [b8_sh_gt]);
            } else {
                vk_pipe_bind(p8_sg, [b8_cur, b_sh_gate, bsl_u32_4(1, 2048, lu * 256, 1)], [b8_sh_gt]);
            }
            let p8_shgu = if use_fp4_q4 { vk_pipe_create(SHADER_BASALT_CU_SH_GATE_UP_MMA_B8_PTX, 7, 2) } else { bsl_pipe(SHADER_BASALT_SH_GATE_UP_Q8_B8, SHADER_BASALT_SH_GATE_UP_Q8_B8_PTX, 7, 2) };
            vk_pipe_bind(p8_shgu, [b8_cur_q8, b8_cur_db, b_sh_g_w, b_sh_g_s, b_sh_u_w, b_sh_u_s, bsl_u32_4(512, if use_fp4_q4 { 64 } else { 128 }, lu * 512 * 128, lu * 512)], [b8_sh_q8, b8_sh_db]);
            let p8_shd = if use_fp4_q4 { vk_pipe_create(SHADER_BASALT_CU_GEMM_I8_MMA_SK4_B8_PTX, 5, 1) } else { tensor_pipe_gemm_i8_dp4a_b8() };
            vk_pipe_bind(p8_shd, [b8_sh_q8, b8_sh_db, b_sh_d_w, b_sh_d_s, bsl_u32_4(2048, if use_fp4_q4 { 16 } else { 32 }, lu * 2048 * 32, lu * 2048)], [b8_sh_out]);
            let p8_rt_plan = if use_fp4_q4 {
                vk_pipe_create(SHADER_BASALT_ROUTER_TOP8_DB_B8_PTX, 5, 10)
            } else {
                bsl_pipe(SHADER_BASALT_ROUTER_TOP8_PLAN_B8, SHADER_BASALT_ROUTER_TOP8_PLAN_B8_PTX, 4, 7)
            };
            if use_fp4_q4 {
                vk_pipe_bind(p8_rt_plan, [b8_rt_log, b_slot_map, b_rd_cfg, b8_step_seq, bsl_u32_3(lu, if use_fp4_db { 1 } else { 0 }, 8)], [b8_top_src, b8_top_w, b8_plan_eid, b8_plan_cnt, b8_plan_ts, b8_plan_n, b8_all_top, b8_db_plan_u32, b8_db_plan_w, b8_db_ctrl]);
            } else {
                vk_pipe_bind(p8_rt_plan, [b8_rt_log, b_slot_map, b_rd_cfg, bsl_u32_2(lu, if use_b8_hybrid { b8_cpu_max_t as u32 } else { 0 })], [b8_top_ids, b8_top_w, b8_plan_eid, b8_plan_cnt, b8_plan_ts, b8_plan_n, b8_all_top]);
            }
            let p8_mgu = if use_fp4_q4 { vk_pipe_create(SHADER_BASALT_MOE_FP4_GU_VRAM_B8_PTX, 8, 1) } else { bsl_pipe(SHADER_BASALT_MOE_NVFP4_GATE_UP_F32_B8, SHADER_BASALT_MOE_NVFP4_GATE_UP_F32_B8_PTX, 14, 1) };
            if use_fp4_q4 {
                vk_pipe_bind(p8_mgu, [b8_cur_nv, b8_plan_eid, b8_plan_cnt, b8_plan_ts, b8_plan_n, b_slot_map, b_exp0, bsl_u32_4(lu, 110593, 36864, 110592)], [b8_mid_nv]);
            } else {
                vk_pipe_bind(p8_mgu, [b8_cur, b8_plan_eid, b8_plan_cnt, b8_plan_ts, b8_plan_n, b_slot_map, b_exp0, b_exp1, b_exp2, b_exp3, b_exp4, b_exp5, b_ue4m3_lut, bsl_u32_4(lu, 110593, 36864, 110592)], [b8_moe_mid]);
            }
            let p8_mdn = if use_fp4_q4 { vk_pipe_create(SHADER_BASALT_MOE_FP4_DN_VRAM_B8_PTX, 9, 1) } else { bsl_pipe(SHADER_BASALT_MOE_NVFP4_DOWN_F32_B8, SHADER_BASALT_MOE_NVFP4_DOWN_F32_B8_PTX, 15, 1) };
            if use_fp4_q4 {
                vk_pipe_bind(p8_mdn, [b8_mid_nv, b8_top_w, b8_plan_eid, b8_plan_cnt, b8_plan_ts, b8_plan_n, b_slot_map, b_exp0, bsl_u32_4(lu, 110593, 73728, 110592)], [b8_dn_tmp]);
            } else {
                vk_pipe_bind(p8_mdn, [b8_moe_mid, b8_top_w, b8_plan_eid, b8_plan_cnt, b8_plan_ts, b8_plan_n, b_slot_map, b_exp0, b_exp1, b_exp2, b_exp3, b_exp4, b_exp5, b_ue4m3_lut, bsl_u32_4(lu, 110593, 73728, 110592)], [b8_dn_tmp]);
            }
            if l == 39 { pr8_rt = p8_rt; pr8_shg = p8_shgu; pr8_mgu = p8_mgu; pr8_mdn = p8_mdn; pr8_sd = p8_shd; }

            if use_fp4_q4 {
                bsl_op(s3_ops, p8_rt, 16, 4, 1);
                bsl_op(s3_ops, p8_sg, 1, 8, 1);
                bsl_op(s3_ops, p8_qx, 32, 8, 1);
                bsl_op_bar(s3_ops);
                bsl_op(s3_ops, p8_rt_plan, 1, 1, 1);
                bsl_op_bar(s3_ops);
                bsl_op(s3_ops, p8_mgu, 8, 64, 1);
                bsl_op(s3_ops, p8_shgu, 16, 1, 1);
                bsl_op_bar(s3_ops);
                bsl_op(s3_ops, p8_mdn, 32, 64, 1);
                bsl_op(s3_ops, p8_shd, 256, 1, 1);
                bsl_op_bar(s3_ops);
                if use_fp4_db {
                    let p8_dbw = vk_pipe_create(SHADER_BASALT_DB_WAIT_B8_PTX, 4, 0);
                    vk_pipe_bind(p8_dbw, [b8_db_ctrl, b8_step_seq, b8_plan_n, bsl_u32_1(lu)], []);
                    p8_dbw_l = p8_dbw;
                    bsl_op(s3_ops, p8_dbw, 1, 1, 1); bsl_op_bar(s3_ops);
                }
                bsl_op(s3_ops, p8_msum, 8, 8, 1); bsl_op_bar(s3_ops);
            } else {
                bsl_op(s3_ops, p8_rt, 256, 1, 1);
                bsl_op(s3_ops, p8_sg, 1, 8, 1);
                bsl_op(s3_ops, p8_shgu, 32, 1, 1); bsl_op_bar(s3_ops);
                bsl_op(s3_ops, p8_rt_plan, 1, 1, 1);
                bsl_op(s3_ops, p8_shd, 512, 1, 1); bsl_op_bar(s3_ops);
                bsl_op(s3_ops, p8_mgu, 64, 64, 1); bsl_op_bar(s3_ops);
                bsl_op(s3_ops, p8_mdn, 64, 64, 1); bsl_op_bar(s3_ops);
            }

            let h_next = ((l + 1) * 2) as u32;
            let do_n: u32 = if l == 0 { 0 } else { 1 };
            let p8_cnn = if use_fp4_q4 {
                vk_pipe_create(SHADER_BASALT_CU_HC_COMBINE_NORM_Q32_B8_PTX, 4, 4)
            } else {
                bsl_pipe(SHADER_BASALT_HC_COMBINE_NORM_MOE_B8, SHADER_BASALT_HC_COMBINE_NORM_MOE_B8_PTX, 7, 4)
            };
            if use_fp4_q4 {
                vk_pipe_bind(p8_cnn, [b8_blk_out, b8_inj4, b_hc_norm, bsl_u32_2(h_next * 8192, do_n)], [b8_res_hc, b8_hc_n, b8_hc_nq8, b8_hc_ndb]);
            } else {
                vk_pipe_bind(p8_cnn, [b8_dn_tmp, b8_top_ids, b8_sh_out, b8_sh_gt, b8_inj4, b_hc_norm, bsl_u32_2(h_next * 8192, do_n)], [b8_res_hc, b8_hc_n, b8_hc_nq8, b8_hc_ndb]);
            }
            if l == 39 { pr8_mred = p8_cnn; }
            p8_layers.push(B8LayerPipes {
                is_gdn: is_gdn_l, gl_id: p8_gl_l, hn1: p8_hn1_l, ad: p8_ad, ai: p8_ai, au: p8_au, cap: p8_cap_l,
                p0: p8_p0, p1: p8_p1, p2: p8_p2, p3: p8_p3, p4: p8_p4, p5: p8_p5, qr: p8_qr_l,
                cnf: p8_cnf, fd: p8_fd, fi: p8_fi, fu: p8_fu,
                rt: p8_rt, sg: p8_sg, shgu: p8_shgu, rt_plan: p8_rt_plan,
                shd: p8_shd, mgu: p8_mgu, mdn: p8_mdn, dbw: p8_dbw_l, cnn: p8_cnn,
                ix: p8_ix, ix_at: p8_ix_at,
            });
            bsl_op(s3_ops, p8_cnn, 4, 8, 1); bsl_op_bar(s3_ops);
        }
        let p8_od = if use_fp4_q4 { vk_pipe_create(SHADER_BASALT_CU_HC_DN_Q32_B8_PTX, 5, 1) } else { bsl_pipe(SHADER_BASALT_GEMM_I8_B8_SILU25, SHADER_BASALT_GEMM_I8_B8_SILU25_PTX, 5, 1) };
        vk_pipe_bind(p8_od, [b8_hc_nq8, b8_hc_ndb, b_hc_dn_w, b_hc_dn_s, bsl_u32_4(256, if use_fp4_q4 { 256 } else { 512 }, o_hc * 256 * 512, o_hc * 256)], [b8_hc_ds]);
        let p8_ou = if use_fp4_q4 { vk_pipe_create(SHADER_BASALT_CU_HC_UP_MIX_MMA_B8_PTX, 5, 3) } else { bsl_pipe(SHADER_BASALT_HC_UP_MIX_Q8_B8_COOP, SHADER_BASALT_HC_UP_MIX_Q8_B8_COOP_PTX, 5, 3) };
        vk_pipe_bind(p8_ou, [b8_hc_ds, b_hc_up_w, b_hc_up_s, b8_hc_n, bsl_u32_2(o_hc * 8192 * 16, o_hc * 8192)], [b8_cur, b8_cur_q8, b8_cur_db]);
        p8_od_g = p8_od; p8_ou_g = p8_ou;
        bsl_op(s3_ops, p8_od, if use_fp4_q4 { 16 } else { 256 }, if use_fp4_q4 { 4 } else { 1 }, 1); bsl_op_bar(s3_ops);
        bsl_op(s3_ops, p8_ou, if use_fp4_q4 { 64 } else { 128 }, 1, 1); bsl_op_bar(s3_ops);
        bsl_op(s3_ops, p8_lm, (if use_fp4_q4 { V / 32 } else { V / 64 }) as u32, 1, 1); bsl_op_bar(s3_ops);
        bsl_op(s3_ops, p8_a1, 64, 8, 1); bsl_op_bar(s3_ops);
        bsl_op(s3_ops, p8_a2, 1, 8, 1);
        bsl_ops_record(s3_ops, 3, 1);
        if use_ix { bsl_ops_record(s3_ops, 11, 2); } // slots 11-14 = slots 3, 8, 9, 10 with sparse attention

        // Slots 8, 9, 10: Dynamic Verify Windows (B=4 in Slot 8, B=2 in Slot 9, B=1 in Slot 10)!
        // Reuses all Slot 3 pipelines; only swaps n_tok in GDN verify + router_top8_db + grid_y dispatches.
        if use_fp4_q4 && use_fp4_db {
            for wi in 0..3 {
                let win_u: u32 = if wi == 0 { 4 } else if wi == 1 { 2 } else { 1 };
                var w_ops: BslOp[>..] = [];
                bsl_op(w_ops, p8_hn0, 4, win_u, 1); bsl_op_bar(w_ops);
                for l in 0..L {
                    let lu = l as u32;
                    let lp = p8_layers[l];
                    if l == 1 {
                        bsl_op(w_ops, p8_ple_k, 512, 1, 1);
                        bsl_op(w_ops, p8_ple_v, 128, 1, 1); bsl_op_bar(w_ops);
                        bsl_op(w_ops, p8_ple_st, 4, 1, 1); bsl_op_bar(w_ops);
                        bsl_op(w_ops, lp.hn1, 4, win_u, 1); bsl_op_bar(w_ops);
                    }
                    if l == 0 || l == 1 {
                        bsl_op(w_ops, p8_q_hcn, 256, win_u, 1); bsl_op_bar(w_ops);
                    }
                    bsl_op(w_ops, lp.ad, 16, 4, 1);
                    bsl_op(w_ops, lp.ai, 4, win_u, 1); bsl_op_bar(w_ops);
                    bsl_op(w_ops, lp.au, 64, 1, 1); bsl_op_bar(w_ops);
                    if lp.cap >= 0 { bsl_op(w_ops, lp.cap, 8, win_u, 1); }
                    if lp.is_gdn {
                        let p_gdn_w = vk_pipe_create(SHADER_BASALT_CU_GDN_VERIFY_B8_PTX, 7, 4);
                        vk_pipe_bind(p_gdn_w, [b8_qkvz, b8_ba, b_gdn_conv, b_gdn_prm, b_gdn_cst, b_gdn_sst, bsl_u32_2(lp.gl_id, win_u)], [b8_ssm_work, b8_k_hist, b8_del_hist, b8_dec_hist]);
                        bsl_op(w_ops, lp.p0, 384, 1, 1);
                        bsl_op(w_ops, lp.p1, 4, 1, 1); bsl_op_bar(w_ops);
                        bsl_op(w_ops, lp.p2, 8, win_u, 1);
                        bsl_op(w_ops, p_gdn_w, 32, 8, 1); bsl_op_bar(w_ops);
                        bsl_op(w_ops, lp.p4, 32, win_u, 1); bsl_op_bar(w_ops);
                        bsl_op(w_ops, lp.p5, 128, 1, 1); bsl_op_bar(w_ops);
                    } else {
                        bsl_op(w_ops, lp.p0, 256, 1, 1);
                        bsl_op(w_ops, lp.p1, 64, 1, 1);
                        bsl_op(w_ops, lp.p2, 64, 1, 1);
                        if use_ix { bsl_ix_ops_proj(w_ops, lp.ix, false); }
                        bsl_op_bar(w_ops);
                        bsl_op(w_ops, lp.p3, 2, win_u, 1);
                        if use_ix { bsl_ix_ops_append(w_ops, lp.ix, win_u); }
                        bsl_op_bar(w_ops);
                        if use_ix {
                            bsl_ix_ops_select(w_ops, lp.ix, ix_max_blk, win_u);
                            bsl_op_if(w_ops, 2, lp.ix_at, 2, win_u, 16);
                        }
                        bsl_op_if(w_ops, 1, lp.p4, 2, win_u, 16); bsl_op_bar(w_ops);
                        bsl_op(w_ops, lp.qr, 16, win_u, 1); bsl_op_bar(w_ops);
                        bsl_op(w_ops, lp.p5, 128, 1, 1); bsl_op_bar(w_ops);
                    }
                    bsl_op(w_ops, lp.cnf, 4, win_u, 1); bsl_op_bar(w_ops);
                    bsl_op(w_ops, lp.fd, 16, 4, 1);
                    bsl_op(w_ops, lp.fi, 4, win_u, 1); bsl_op_bar(w_ops);
                    bsl_op(w_ops, lp.fu, 64, 1, 1); bsl_op_bar(w_ops);
                    let p_rtp_w = vk_pipe_create(SHADER_BASALT_ROUTER_TOP8_DB_B8_PTX, 5, 10);
                    vk_pipe_bind(p_rtp_w, [b8_rt_log, b_slot_map, b_rd_cfg, b8_step_seq, bsl_u32_3(lu, 1, win_u)], [b8_top_src, b8_top_w, b8_plan_eid, b8_plan_cnt, b8_plan_ts, b8_plan_n, b8_all_top, b8_db_plan_u32, b8_db_plan_w, b8_db_ctrl]);
                    bsl_op(w_ops, lp.rt, 16, 4, 1);
                    bsl_op(w_ops, lp.sg, 1, win_u, 1);
                    bsl_op(w_ops, p8_qx, 32, win_u, 1); bsl_op_bar(w_ops);
                    bsl_op(w_ops, p_rtp_w, 1, 1, 1); bsl_op_bar(w_ops);
                    bsl_op(w_ops, lp.mgu, 8, win_u * 8, 1);
                    bsl_op(w_ops, lp.shgu, 16, 1, 1); bsl_op_bar(w_ops);
                    bsl_op(w_ops, lp.mdn, 32, win_u * 8, 1);
                    bsl_op(w_ops, lp.shd, 256, 1, 1); bsl_op_bar(w_ops);
                    bsl_op(w_ops, lp.dbw, 1, 1, 1); bsl_op_bar(w_ops);
                    bsl_op(w_ops, p8_msum, 8, win_u, 1); bsl_op_bar(w_ops);
                    bsl_op(w_ops, lp.cnn, 4, win_u, 1); bsl_op_bar(w_ops);
                }
                bsl_op(w_ops, p8_od, 16, 4, 1); bsl_op_bar(w_ops);
                bsl_op(w_ops, p8_ou, 64, 1, 1); bsl_op_bar(w_ops);
                bsl_op(w_ops, p8_lm, (V / 32) as u32, 1, 1); bsl_op_bar(w_ops);
                bsl_op(w_ops, p8_a1, 64, win_u, 1); bsl_op_bar(w_ops);
                bsl_op(w_ops, p8_a2, 1, win_u, 1);
                bsl_ops_record(w_ops, 8 + wi, 1);
                if use_ix { bsl_ops_record(w_ops, 12 + wi, 2); }
            }
        }

        // Slot 4: 1-Pass Exact GDN SSM + Conv + PLE Commit!
        let p_c_ssm = bsl_pipe(SHADER_PUPS_GDN_COMMIT_SSM, SHADER_PUPS_GDN_COMMIT_SSM_PTX, 4, 1);
        vk_pipe_bind(p_c_ssm, [b8_k_hist, b8_del_hist, b8_dec_hist, b8_n_acc], [b_gdn_sst]);
        let p_c_cnv = bsl_pipe(SHADER_PUPS_GDN_COMMIT_CONV, SHADER_PUPS_GDN_COMMIT_CONV_PTX, 2, 1);
        vk_pipe_bind(p_c_cnv, [b8_qkv_hist, b8_n_acc], [b_gdn_cst]);
        let p_c_ple = bsl_pipe(SHADER_PUPS_PLE_COMMIT, SHADER_PUPS_PLE_COMMIT_PTX, 2, 1);
        vk_pipe_bind(p_c_ple, [b8_ple_gn, b8_n_acc], [b_ple_cst]);
        vk_cmd_select(4);
        vk_cmd_begin_reusable();
        vk_cmd_dispatch(p_c_ssm, 32, 30, 1);
        vk_cmd_dispatch(p_c_cnv, 32, 30, 1);
        vk_cmd_dispatch(p_c_ple, 32, 1, 1);
        vk_cmd_end();

        // Slot 6: Zero-Copy GPU Adaptive VRAM <-> Host Expert Swapper!
        b_swap_list = vk_buf_create_host(64 * 4 * 4);
        b_swap_n    = vk_buf_create_host(4);
        let p_swap = bsl_pipe(SHADER_BASALT_SWAP_EXPERTS, SHADER_BASALT_SWAP_EXPERTS_PTX, 2, 6);
        vk_pipe_bind(p_swap, [b_swap_list, b_swap_n], [b_exp0, b_exp1, b_exp2, b_exp3, b_exp4, b_exp5]);
        vk_cmd_select(6);
        vk_cmd_begin_reusable();
        vk_cmd_dispatch(p_swap, 433, 64, 1);
        vk_cmd_end();

        // Native Blackwell sm_120a 1-Chunk Prefill fast-path: skips ~209 MB of legacy Slot 7 b64_* buffers!
        // Allocates only 56 MB (16 MB b64_res_hc + 40 MB aliased PLE/WY pool) -> +118 more VRAM experts!
        let use_fast_pf_cu: bool = use_fp4_db && !want_mtp && vk_cuda_cc() == 120;
        if use_fast_pf_cu {
            has_b64 = true;
            b64_res_hc = vk_buf_create(512 * 8192 * 4);
            let b64_pool = vk_buf_create(40 * 1048576);
            b64_ple_in = vk_buf_alias(b64_pool, 0, 512 * 2048 * 4);
            let b64_ple_ko = vk_buf_alias(b64_pool, 4 * 1048576, 512 * 8192 * 4);
            let b64_ple_vo = vk_buf_alias(b64_pool, 20 * 1048576, 512 * 2048 * 4);
            let b64_ple_gn = vk_buf_alias(b64_pool, 24 * 1048576, 512 * 8192 * 4);
            let b64_dn_tmp  = vk_buf_alias(b64_pool, 0, 14 * 1048576);
            let b64_moe_mid = vk_buf_alias(b64_pool, 14 * 1048576, 10 * 1048576);
            let b64_ssm_w   = vk_buf_alias(b64_pool, 24 * 1048576, 512 * 4096 * 4);
            if b_exp_dma < 0 { b_exp_dma = vk_buf_create(64 * blob_bytes); }
            b64_cur_wake = b64_ple_in;

            // Slot 99: Last-Token Final Output HC Norm + Head_I8 + Argmax (eliminates B=1 tail!)
            let p64_last_hn = bsl_pipe(SHADER_BASALT_LAST_HC_NORM_Q8_B64, SHADER_BASALT_LAST_HC_NORM_Q8_B64_PTX, 4, 3);
            vk_pipe_bind(p64_last_hn, [b64_res_hc, b_hc_norm, b_pos_buf, bsl_u32_1(o_hc * 8192)], [b_hc_n, b_hc_nq8, b_hc_ndb]);
            vk_cmd_select(99);
            vk_cmd_begin_reusable();
            vk_cmd_dispatch(p64_last_hn, 4, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_od, 64, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_q_hcd, 1, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_ou, 2048, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_hc_mix, 8, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_lm, ((V + 3) / 4) as u32, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_a1, 64, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_a2, 1, 1, 1);
            vk_cmd_end();

            pf_refs = BslPfCuRefs {
                max_seq: max_seq, host_bank_cap: host_bank_cap, blob_bytes: blob_bytes,
                has_df: df.ok, df_b_dyn_inj: df.b_dyn_inj,
                df_b_fc_q: df.b_fc_q, df_b_fc_s: df.b_fc_s, df_b_norms: df.b_norms, df_b_kn: df.b_kn,
                df_b_k_q: df.b_k_q, df_b_k_s: df.b_k_s, df_b_v_q: df.b_v_q, df_b_v_s: df.b_v_s,
                df_b_cossin: df.b_cossin, df_b_k_cache: df.b_k_cache, df_b_v_cache: df.b_v_cache,
                b_hc_norm: b_hc_norm, b_hc_inj: b_hc_inj,
                b_hc_dn_w: b_hc_dn_w, b_hc_dn_s: b_hc_dn_s,
                b_hc_up_w: b_hc_up_w, b_hc_up_s: b_hc_up_s,
                b_ple_k: b_ple_k, b_ple_v: b_ple_v, b_ple_nq: b_ple_nq,
                b_ple_nk: b_ple_nk, b_ple_nc: b_ple_nc, b_ple_cw: b_ple_cw, b_ple_cst: b_ple_cst,
                b_gdn_qkv_w: b_gdn_qkv_w, b_gdn_qkv_s: b_gdn_qkv_s, b_gdn_ba: b_gdn_ba,
                b_gdn_conv: b_gdn_conv, b_gdn_prm: b_gdn_prm,
                b_gdn_out_w: b_gdn_out_w, b_gdn_out_s: b_gdn_out_s,
                b_gdn_cst: b_gdn_cst, b_gdn_sst: b_gdn_sst,
                b_att_q_w: b_att_q_w, b_att_q_s: b_att_q_s, b_att_k_w: b_att_k_w, b_att_k_s: b_att_k_s,
                b_att_v_w: b_att_v_w, b_att_v_s: b_att_v_s, b_att_o_w: b_att_o_w, b_att_o_s: b_att_o_s,
                b_att_qkn: b_att_qkn, b_cossin: b_cossin, b_k_cache: b_k_cache, b_v_cache: b_v_cache,
                b_router: b_router, b_sh_gate: b_sh_gate,
                b_sh_g_w: b_sh_g_w, b_sh_g_s: b_sh_g_s, b_sh_u_w: b_sh_u_w, b_sh_u_s: b_sh_u_s,
                b_sh_d_w: b_sh_d_w, b_sh_d_s: b_sh_d_s,
                b_slot_map: b_slot_map, b_rd_cfg: b_rd_cfg, b_pos_buf: b_pos_buf,
                b_exp0: b_exp0, b_exp4: b_exp4, b_exp5: b_exp5, b_exp_dma: b_exp_dma,
                b64_res_hc: b64_res_hc, b64_ple_in: b64_ple_in,
                b64_hc_n: -1, b64_hc_ds: -1, b64_inj4: -1,
                b64_cur: -1, b64_blk_out: -1,
                b64_qkvz: -1, b64_ba: -1, b64_ssm_w: b64_ssm_w, b64_mid_f32: -1,
                b64_att_q: -1, b64_att_k: -1, b64_att_v: -1,
                b64_rt_log: -1, b64_moe_mid: b64_moe_mid, b64_dn_tmp: b64_dn_tmp,
                b64_sh_out: -1, b64_sh_gt: -1,
                b64_ple_ko: b64_ple_ko, b64_ple_vo: b64_ple_vo, b64_ple_gn: b64_ple_gn,
                b64_tfeat: -1,
                b_ix_q_w: ix.q_w, b_ix_q_s: ix.q_s, b_ix_k_w: ix.k_w, b_ix_k_s: ix.k_s, b_ix_nrm: ix.nrm,
                b_ix_pool: ix.pool, b_ix_ring: ix.ring, ix_max_blk: ix_max_blk,
            };
            if bsl_pf_cu_init(pf_cu) {
                let pre_nv = if max_seq > 16896 { 16896 } else { max_seq };
                let pre_pos0 = if max_seq > pre_nv { (max_seq - pre_nv) as u32 } else { 0 };
                let pre_mt = (pre_nv + 3) / 4 + 256;
                let pre_vb = bsl_pf_cu_calc_vram_bytes(pre_pos0, pre_nv, pre_mt, L, df.ok, false);
                let pre_lend = (pre_vb + blob_bytes - 1) / blob_bytes;
                if pre_lend > 0 && pre_lend * 2 <= vram_cnt {
                    let _ = bsl_pf_cu_ensure_host(pf_cu, pre_nv, pre_lend, pre_mt, blob_bytes, df.ok);
                }
            }
        } else {
        // Slot 7: Vendor-Agnostic Dynamic-M B=512 Cooperative-Matrix Prefill (VK_KHR_cooperative_matrix!)
        //   Dense INT8/F16 projections run at ~82 TFLOP/s on hardware matrix cores,
        //   MoE deduplicates up to 4,096 routed pairs across <= 512 tokens in BM=32 CoopMat Tensor-Core groups,
        //   GDN/PLE update state in-place for exact n_valid = PosBuf[1] - PosBuf[0] tokens (zero tail!).
        // Probe CoopMat capability before allocating the ~224 MB Slot 7 buffers!
        let p64_ple_k = tensor_pipe_gemm_f16_coop();
        has_b64 = p64_ple_k >= 0;
        if has_b64 {
            let pfB: i64 = 512;
            let pfBu: u32 = 512;
            let pfM: u32 = 8; // pfB / 64
            b64_res_hc   = vk_buf_create(pfB * 8192 * 4);
            b64_ple_in   = vk_buf_create(pfB * 2048 * 4);
            b64_emb_host = vk_buf_create_host(pfB * 2048 * 4);
            b64_ple_host = vk_buf_create_host(pfB * 2048 * 4);
            b64_hit_cnt  = vk_buf_create_host(L * 256 * 4);
            b64_cp_off   = vk_buf_create_host(4);

            let b64_hc_n    = vk_buf_create(pfB * 8192 * 4);
            let b64_hc_ds   = vk_buf_create(pfB * 256 * 4);
            let b64_inj4    = vk_buf_create(pfB * 4 * 4);
            let b64_cur     = vk_buf_create(pfB * 2048 * 4);
            b64_cur_wake    = b64_cur;
            let b64_blk_out = vk_buf_create(pfB * 2048 * 4);
            let b64_qkvz    = vk_buf_create(pfB * 12288 * 4);
            let b64_ba      = vk_buf_create(pfB * 64 * 4);
            let b64_ssm_w   = vk_buf_create(pfB * 4096 * 4);
            let b64_mid_f32 = vk_buf_create(pfB * 4096 * 4);
            let b64_att_q   = vk_buf_create(pfB * 8192 * 4);
            let b64_att_k   = vk_buf_create(pfB * 512 * 4);
            let b64_att_v   = vk_buf_create(pfB * 512 * 4);
            let b64_rt_log  = vk_buf_create(pfB * 256 * 4);
            let b64_top_ids = vk_buf_create(pfB * 8 * 4);
            let b64_top_w   = vk_buf_create(pfB * 8 * 4);
            let b64_moe_mid = vk_buf_create((pfB * 8 * 512 + 512) * 4); // +512 f32 so Wy_f32 (U + gam_end) aliases cleanly!
            let b64_pl_eid  = vk_buf_create(384 * 4);
            let b64_pl_cnt  = vk_buf_create(384 * 4);
            let b64_pl_ts   = vk_buf_create(384 * 32 * 4);
            let b64_pl_n    = vk_buf_create(4);
            let b64_sub_off = vk_buf_create(256 * 64 * 4);
            b64_cold_meta   = vk_buf_create_host(2 * 4);
            b64_cold_info   = vk_buf_create_host(256 * 4 * 4);
            b64_cold_ts     = vk_buf_create_host(pfB * 8 * 4);
            if use_hybrid_pf {
                // 64-slot (113 MB) GDDR7 VRAM DMA staging bank split into 2 x 32 ping-pong halves
                // for overlapped Hardware Async DMA Transfer Queue + CoopMat Tensor Core execution!
                if b_exp_dma < 0 { b_exp_dma = vk_buf_create(64 * blob_bytes); }
                b64_dma_eid0  = vk_buf_create_host(384 * 4);
                b64_dma_cnt0  = vk_buf_create_host(384 * 4);
                b64_dma_ts0   = vk_buf_create_host(384 * 32 * 4);
                b64_dma_n0    = vk_buf_create_host(4);
                b64_dma_smap0 = vk_buf_create_host(256 * 4);
                b64_dma_eid1  = vk_buf_create_host(384 * 4);
                b64_dma_cnt1  = vk_buf_create_host(384 * 4);
                b64_dma_ts1   = vk_buf_create_host(384 * 32 * 4);
                b64_dma_n1    = vk_buf_create_host(4);
                b64_dma_smap1 = vk_buf_create_host(256 * 4);
            }
            let b64_dn_tmp  = vk_buf_create(pfB * 8 * 2048 * 4);
            let b64_sh_mid  = vk_buf_create(pfB * 512 * 4);
            let b64_sh_out  = vk_buf_create(pfB * 2048 * 4);
            let b64_sh_gt   = vk_buf_create(pfB * 4);
            let b64_ple_ko  = vk_buf_create(pfB * 8192 * 4);
            let b64_ple_vo  = vk_buf_create(pfB * 2048 * 4);
            let b64_ple_gn  = vk_buf_create(pfB * 8192 * 4);
            let b64_tfeat   = vk_buf_create(pfB * 10240 * 4);

            vk_pipe_bind(p64_ple_k, [b64_ple_in, b_ple_k, bsl_u32_4(pfBu, 8192, 2048, 0)], [b64_ple_ko]);
            let p64_ple_v = tensor_pipe_gemm_f16_coop();
            vk_pipe_bind(p64_ple_v, [b64_ple_in, b_ple_v, bsl_u32_4(pfBu, 2048, 2048, 0)], [b64_ple_vo]);
            let p64_ple_gn = bsl_pipe(SHADER_BASALT_PLE_GN_B64, SHADER_BASALT_PLE_GN_B64_PTX, 6, 2);
            vk_pipe_bind(p64_ple_gn, [b64_ple_ko, b64_ple_vo, b_ple_nk, b_ple_nq, b_ple_nc, b_pos_buf], [b64_res_hc, b64_ple_gn]);
            let p64_ple_conv = bsl_pipe(SHADER_BASALT_PLE_CONV_B64, SHADER_BASALT_PLE_CONV_B64_PTX, 4, 1);
            vk_pipe_bind(p64_ple_conv, [b64_ple_gn, b_ple_cst, b_ple_cw, b_pos_buf], [b64_res_hc]);
            let p64_ple_cmt = bsl_pipe(SHADER_BASALT_PLE_COMMIT_B64, SHADER_BASALT_PLE_COMMIT_B64_PTX, 2, 1);
            vk_pipe_bind(p64_ple_cmt, [b64_ple_gn, b_pos_buf], [b_ple_cst]);

            // Slot 5 (during prefill): 1-submit B<=512 CoopMat DFlash-2 KV inject (aliases idle b64_hc_n/att_q/att_k/v!)
            if df.ok {
                has_b512_inj = qdf2_record_prefill_inject_b512(df, b64_tfeat, b64_hc_n, b64_att_q, b64_att_k, b64_att_v, 5);
                if !has_b512_inj {
                    let p64_cp = tensor_pipe_copy_f32();
                    vk_pipe_bind(p64_cp, [b64_tfeat, b64_cp_off], [df.b_tfeat]);
                    vk_cmd_select(5);
                    vk_cmd_begin_reusable();
                    vk_cmd_dispatch(p64_cp, 320, 1, 1);
                    vk_cmd_end();
                }
            }

            gdn_idx = 0; att_idx = 0;
            if use_hybrid_pf {
                // Ping-pong 1-bank DMA CoopMat pipeline pairs (zero bank branches, reads b_exp_dma directly!)
                p64_mgu_dma0 = bsl_pipe(SHADER_BASALT_MOE_NVFP4_GATE_UP_DMA1, SHADER_BASALT_MOE_NVFP4_GATE_UP_DMA1_PTX, 8, 1);
                vk_pipe_bind(p64_mgu_dma0, [b64_cur, b64_dma_eid0, b64_dma_cnt0, b64_dma_ts0, b64_dma_n0, b64_dma_smap0, b_exp_dma, bsl_u32_4(0, 110593, 36864, 110592)], [b64_moe_mid]);
                p64_mdn_dma0 = bsl_pipe(SHADER_BASALT_MOE_NVFP4_DOWN_DMA1, SHADER_BASALT_MOE_NVFP4_DOWN_DMA1_PTX, 9, 1);
                vk_pipe_bind(p64_mdn_dma0, [b64_moe_mid, b64_top_w, b64_dma_eid0, b64_dma_cnt0, b64_dma_ts0, b64_dma_n0, b64_dma_smap0, b_exp_dma, bsl_u32_4(0, 110593, 73728, 110592)], [b64_dn_tmp]);
                p64_mgu_dma1 = bsl_pipe(SHADER_BASALT_MOE_NVFP4_GATE_UP_DMA1, SHADER_BASALT_MOE_NVFP4_GATE_UP_DMA1_PTX, 8, 1);
                vk_pipe_bind(p64_mgu_dma1, [b64_cur, b64_dma_eid1, b64_dma_cnt1, b64_dma_ts1, b64_dma_n1, b64_dma_smap1, b_exp_dma, bsl_u32_4(0, 110593, 36864, 110592)], [b64_moe_mid]);
                p64_mdn_dma1 = bsl_pipe(SHADER_BASALT_MOE_NVFP4_DOWN_DMA1, SHADER_BASALT_MOE_NVFP4_DOWN_DMA1_PTX, 9, 1);
                vk_pipe_bind(p64_mdn_dma1, [b64_moe_mid, b64_top_w, b64_dma_eid1, b64_dma_cnt1, b64_dma_ts1, b64_dma_n1, b64_dma_smap1, b_exp_dma, bsl_u32_4(0, 110593, 73728, 110592)], [b64_dn_tmp]);
            }
            let p64_emb_hn0 = bsl_pipe(SHADER_BASALT_EMB_TO_HC_NORM_B64, SHADER_BASALT_EMB_TO_HC_NORM_B64_PTX, 3, 2);
            vk_pipe_bind(p64_emb_hn0, [b64_cur, b_hc_norm, b_pos_buf], [b64_res_hc, b64_hc_n]);
            if !use_hybrid_pf {
                vk_cmd_select(7);
                vk_cmd_begin_reusable();
                let _ = vk_cmd_copy_buffer_raw(b64_emb_host, 0, b64_cur, 0, pfB * 2048 * 4);
                let _ = vk_cmd_copy_buffer_raw(b64_ple_host, 0, b64_ple_in, 0, pfB * 2048 * 4);
                vk_cmd_transfer_barrier();
                vk_cmd_dispatch(p64_emb_hn0, 1, pfBu, 1); vk_cmd_barrier();
            }
            var prev_cnn: i64 = -1;

            for l in 0..L {
                let a_hc = (l * 2) as u32;
                let f_hc = (l * 2 + 1) as u32;
                if use_hybrid_pf {
                    vk_cmd_select(16 + l);
                    vk_cmd_begin_reusable();
                    if l == 0 {
                        let _ = vk_cmd_copy_buffer_raw(b64_emb_host, 0, b64_cur, 0, pfB * 2048 * 4);
                        let _ = vk_cmd_copy_buffer_raw(b64_ple_host, 0, b64_ple_in, 0, pfB * 2048 * 4);
                        vk_cmd_transfer_barrier();
                        vk_cmd_dispatch(p64_emb_hn0, 1, pfBu, 1); vk_cmd_barrier();
                    } else {
                        vk_cmd_barrier();
                        vk_cmd_dispatch(prev_cnn, 1, pfBu, 1); vk_cmd_barrier();
                    }
                }
                if l == 1 {
                    vk_cmd_dispatch(p64_ple_k, 128, pfM, 1);
                    vk_cmd_dispatch(p64_ple_v, 32, pfM, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p64_ple_gn, 4, pfBu, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p64_ple_conv, 32, pfBu, 1); vk_cmd_barrier();
                    let p64_hn1 = bsl_pipe(SHADER_PUPS_HC_NORM_B8, SHADER_PUPS_HC_NORM_B8_PTX, 3, 1);
                    vk_pipe_bind(p64_hn1, [b64_res_hc, b_hc_norm, bsl_u32_1(a_hc * 8192)], [b64_hc_n]);
                    vk_cmd_dispatch(p64_ple_cmt, 32, 1, 1);
                    vk_cmd_dispatch(p64_hn1, 4, pfBu, 1); vk_cmd_barrier();
                }
                let p64_ad = bsl_pipe(SHADER_BASALT_GEMM_I8_COOP_M32N32_SILU25, SHADER_BASALT_GEMM_I8_COOP_M32N32_SILU25_PTX, 5, 1);
                vk_pipe_bind(p64_ad, [b64_hc_n, b_hc_dn_w, b_hc_dn_s, b_pos_buf, bsl_u32_5(pfBu, 256, 8192, a_hc * 256 * 512, a_hc * 256)], [b64_hc_ds]);
                let p64_ai = bsl_pipe(SHADER_BASALT_GEMM_F16_N4_TOK, SHADER_BASALT_GEMM_F16_N4_TOK_PTX, 4, 1);
                vk_pipe_bind(p64_ai, [b64_hc_n, b_hc_inj, b_pos_buf, bsl_u32_4(4, 8192, a_hc * 4 * 1024, 4)], [b64_inj4]);
                let p64_au = bsl_pipe(SHADER_BASALT_HC_UP_MIX_COOP, SHADER_BASALT_HC_UP_MIX_COOP_PTX, 6, 1);
                vk_pipe_bind(p64_au, [b64_hc_ds, b_hc_up_w, b_hc_up_s, b64_hc_n, b_pos_buf, bsl_u32_2(a_hc * 8192 * 16, a_hc * 8192)], [b64_cur]);
                vk_cmd_dispatch(p64_ai, 1, pfBu, 1);
                vk_cmd_dispatch(p64_ad, 8, pfM * 2, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p64_au, 64, pfM * 2, 1); vk_cmd_barrier();
                if l == 0 { pr64_ad = p64_ad; pr64_ai = p64_ai; pr64_au = p64_au; }

                if df.ok && (l == 20 || l == 24 || l == 28 || l == 32 || l == 36) {
                    let tidx = ((l - 20) / 4) as u32;
                    let p64_cap = bsl_pipe(SHADER_QDF2_COPY_TAP_B8, SHADER_QDF2_COPY_TAP_B8_PTX, 2, 1);
                    vk_pipe_bind(p64_cap, [b64_cur, bsl_u32_1(tidx)], [b64_tfeat]);
                    vk_cmd_dispatch(p64_cap, 8, pfBu, 1);
                }

                if (l % 4) != 3 {
                    let gl = gdn_idx as u32;
                    let c_gl = bsl_u32_1(gl);
                    let p64_qkv = tensor_pipe_gemm_i8_coop_dyn();
                    vk_pipe_bind(p64_qkv, [b64_cur, b_gdn_qkv_w, b_gdn_qkv_s, b_pos_buf, bsl_u32_5(pfBu, 12288, 2048, gl * 12288 * 128, gl * 12288)], [b64_qkvz]);
                    let p64_ba = tensor_pipe_gemm_f16_coop_m32n32_dyn();
                    vk_pipe_bind(p64_ba, [b64_cur, b_gdn_ba, b_pos_buf, bsl_u32_4(pfBu, 64, 2048, gl * 64 * 256)], [b64_ba]);
                    let p64_gdn_p = bsl_pipe(SHADER_BASALT_GDN_WY_PREP, SHADER_BASALT_GDN_WY_PREP_PTX, 7, 2);
                    vk_pipe_bind(p64_gdn_p, [b64_qkvz, b64_ba, b_gdn_conv, b_gdn_prm, b_gdn_cst, b_pos_buf, c_gl], [b64_dn_tmp, b64_moe_mid]);
                    let p64_gdn = bsl_pipe(SHADER_BASALT_GDN_WY_RECUR, SHADER_BASALT_GDN_WY_RECUR_PTX, 4, 2);
                    vk_pipe_bind(p64_gdn, [b64_dn_tmp, b64_moe_mid, b_pos_buf, c_gl], [b_gdn_sst, b64_ssm_w]);
                    let p64_gnm = bsl_pipe(SHADER_BASALT_GDN_NORM_F32_B64, SHADER_BASALT_GDN_NORM_F32_B64_PTX, 5, 2);
                    vk_pipe_bind(p64_gnm, [b64_ssm_w, b64_qkvz, b_gdn_prm, b_pos_buf, c_gl], [b64_mid_f32, b_gdn_cst]);
                    let p64_go = tensor_pipe_gemm_i8_coop_dyn();
                    vk_pipe_bind(p64_go, [b64_mid_f32, b_gdn_out_w, b_gdn_out_s, b_pos_buf, bsl_u32_5(pfBu, 2048, 4096, gl * 2048 * 256, gl * 2048)], [b64_blk_out]);
                    vk_cmd_dispatch(p64_ba, 2, pfM * 2, 1);
                    vk_cmd_dispatch(p64_qkv, 192, pfM, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p64_gdn_p, 32, 16, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p64_gdn, 32, 8, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p64_gnm, 32, pfBu, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p64_go, 32, pfM, 1); vk_cmd_barrier();
                    if l == 0 { pr64_qkv = p64_qkv; pr64_gdn_p = p64_gdn_p; pr64_gdn = p64_gdn; pr64_gnm = p64_gnm; pr64_go = p64_go; }
                    gdn_idx = gdn_idx + 1;
                } else {
                    let al = att_idx as u32;
                    let c_al = bsl_u32_2(al, max_seq as u32);
                    let p64_aq = tensor_pipe_gemm_i8_coop_dyn();
                    vk_pipe_bind(p64_aq, [b64_cur, b_att_q_w, b_att_q_s, b_pos_buf, bsl_u32_5(pfBu, 8192, 2048, al * 8192 * 128, al * 8192)], [b64_att_q]);
                    let p64_ak = tensor_pipe_gemm_i8_coop_dyn();
                    vk_pipe_bind(p64_ak, [b64_cur, b_att_k_w, b_att_k_s, b_pos_buf, bsl_u32_5(pfBu, 512, 2048, al * 512 * 128, al * 512)], [b64_att_k]);
                    let p64_av = tensor_pipe_gemm_i8_coop_dyn();
                    vk_pipe_bind(p64_av, [b64_cur, b_att_v_w, b_att_v_s, b_pos_buf, bsl_u32_5(pfBu, 512, 2048, al * 512 * 128, al * 512)], [b64_att_v]);
                    let p64_kvw = bsl_pipe(SHADER_BASALT_QSA_KV_WRITE_F16, SHADER_BASALT_QSA_KV_WRITE_F16_PTX, 6, 2);
                    vk_pipe_bind(p64_kvw, [b64_att_k, b64_att_v, b_att_qkn, b_cossin, b_pos_buf, c_al], [b_k_cache, b_v_cache]);
                    let p64_qa = bsl_pipe(SHADER_BASALT_QSA_ATTN_F16_FLASH, SHADER_BASALT_QSA_ATTN_F16_FLASH_PTX, 7, 1);
                    vk_pipe_bind(p64_qa, [b64_att_q, b_att_qkn, b_cossin, b_k_cache, b_v_cache, b_pos_dn, c_al], [b64_mid_f32]);
                    let p64_ao = tensor_pipe_gemm_i8_coop_dyn();
                    vk_pipe_bind(p64_ao, [b64_mid_f32, b_att_o_w, b_att_o_s, b_pos_buf, bsl_u32_5(pfBu, 2048, 4096, al * 2048 * 256, al * 2048)], [b64_blk_out]);
                    vk_cmd_dispatch(p64_ak, 8, pfM, 1);
                    vk_cmd_dispatch(p64_av, 8, pfM, 1);
                    vk_cmd_dispatch(p64_aq, 128, pfM, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p64_kvw, 2, pfBu, 1); vk_cmd_barrier();
                    if use_ix { bsl_ix_record_b512(ix, al, max_seq, b64_cur, b64_att_q, b_att_qkn, b_cossin, b_k_cache, b_v_cache, b_pos_buf, b_pos_sp, b64_moe_mid, b64_hc_n, b64_blk_out, b64_mid_f32); }
                    vk_cmd_dispatch(p64_qa, 2, pfBu / 2, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p64_ao, 32, pfM, 1); vk_cmd_barrier();
                    if l == 3 { pr64_aq = p64_aq; pr64_qa = p64_qa; pr64_ao = p64_ao; }
                    att_idx = att_idx + 1;
                }

                let p64_cnf = bsl_pipe(SHADER_BASALT_HC_COMBINE_NORM_F32_B64, SHADER_BASALT_HC_COMBINE_NORM_F32_B64_PTX, 5, 2);
                vk_pipe_bind(p64_cnf, [b64_blk_out, b64_inj4, b_hc_norm, b_pos_buf, bsl_u32_2(f_hc * 8192, 2)], [b64_res_hc, b64_hc_n]);
                let p64_fd = bsl_pipe(SHADER_BASALT_GEMM_I8_COOP_M32N32_SILU25, SHADER_BASALT_GEMM_I8_COOP_M32N32_SILU25_PTX, 5, 1);
                vk_pipe_bind(p64_fd, [b64_hc_n, b_hc_dn_w, b_hc_dn_s, b_pos_buf, bsl_u32_5(pfBu, 256, 8192, f_hc * 256 * 512, f_hc * 256)], [b64_hc_ds]);
                let p64_fi = bsl_pipe(SHADER_BASALT_GEMM_F16_N4_TOK, SHADER_BASALT_GEMM_F16_N4_TOK_PTX, 4, 1);
                vk_pipe_bind(p64_fi, [b64_hc_n, b_hc_inj, b_pos_buf, bsl_u32_4(4, 8192, f_hc * 4 * 1024, 4)], [b64_inj4]);
                let p64_fu = bsl_pipe(SHADER_BASALT_HC_UP_MIX_COOP, SHADER_BASALT_HC_UP_MIX_COOP_PTX, 6, 1);
                vk_pipe_bind(p64_fu, [b64_hc_ds, b_hc_up_w, b_hc_up_s, b64_hc_n, b_pos_buf, bsl_u32_2(f_hc * 8192 * 16, f_hc * 8192)], [b64_cur]);
                vk_cmd_dispatch(p64_cnf, 1, pfBu, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p64_fi, 1, pfBu, 1);
                vk_cmd_dispatch(p64_fd, 8, pfM * 2, 1); vk_cmd_barrier();
                vk_cmd_dispatch(p64_fu, 64, pfM * 2, 1); vk_cmd_barrier();

                let lu = l as u32;
                let p64_rt = tensor_pipe_gemm_f16_coop_m32n32_dyn();
                vk_pipe_bind(p64_rt, [b64_cur, b_router, b_pos_buf, bsl_u32_4(pfBu, 256, 2048, lu * 256 * 256)], [b64_rt_log]);
                let p64_sg = tensor_pipe_gemm_f16_wide();
                vk_pipe_bind(p64_sg, [b64_cur, b_sh_gate, bsl_u32_4(1, 2048, lu * 256, 1)], [b64_sh_gt]);
                let p64_shgu = tensor_pipe_gemm_i8_gate_up_swiglu_coop();
                vk_pipe_bind(p64_shgu, [b64_cur, b_sh_g_w, b_sh_g_s, b_sh_u_w, b_sh_u_s, b_pos_buf, bsl_u32_5(pfBu, 512, 2048, lu * 512 * 128, lu * 512)], [b64_sh_mid]);
                let p64_shd = tensor_pipe_gemm_i8_coop_dyn();
                vk_pipe_bind(p64_shd, [b64_sh_mid, b_sh_d_w, b_sh_d_s, b_pos_buf, bsl_u32_5(pfBu, 2048, 512, lu * 2048 * 32, lu * 2048)], [b64_sh_out]);
                let p64_rt_top = bsl_pipe(SHADER_BASALT_ROUTER_TOP8_RD, SHADER_BASALT_ROUTER_TOP8_RD_PTX, 4, 2);
                vk_pipe_bind(p64_rt_top, [b64_rt_log, b_slot_map, b_rd_cfg, bsl_u32_1(lu)], [b64_top_ids, b64_top_w]);
                let p64_cnt = bsl_pipe(SHADER_BASALT_MOE_COUNT_B64, SHADER_BASALT_MOE_COUNT_B64_PTX, 3, 2);
                vk_pipe_bind(p64_cnt, [b64_top_ids, b_pos_buf, bsl_u32_1(lu)], [b64_hit_cnt, b64_sub_off]);
                let p64_spl = bsl_pipe(SHADER_BASALT_MOE_SPLIT_B64, SHADER_BASALT_MOE_SPLIT_B64_PTX, 6, 7);
                let split_bank_lim: u32 = if use_hybrid_pf { 4 } else { 6 };
                vk_pipe_bind(p64_spl, [b64_top_ids, b64_hit_cnt, b64_sub_off, b_slot_map, b_pos_buf, bsl_u32_3(lu, host_bank_cap as u32, split_bank_lim)],
                    [b64_pl_eid, b64_pl_cnt, b64_pl_ts, b64_pl_n, b64_cold_meta, b64_cold_info, b64_cold_ts]);
                var p64_mgu: i64 = -1;
                var p64_mdn: i64 = -1;
                if use_hybrid_pf {
                    p64_mgu = bsl_pipe(SHADER_BASALT_MOE_NVFP4_GATE_UP_VRAM4, SHADER_BASALT_MOE_NVFP4_GATE_UP_VRAM4_PTX, 11, 1);
                    vk_pipe_bind(p64_mgu, [b64_cur, b64_pl_eid, b64_pl_cnt, b64_pl_ts, b64_pl_n, b_slot_map, b_exp0, b_exp1, b_exp2, b_exp3, bsl_u32_4(lu, 110593, 36864, 110592)], [b64_moe_mid]);
                    p64_mdn = bsl_pipe(SHADER_BASALT_MOE_NVFP4_DOWN_VRAM4, SHADER_BASALT_MOE_NVFP4_DOWN_VRAM4_PTX, 12, 1);
                    vk_pipe_bind(p64_mdn, [b64_moe_mid, b64_top_w, b64_pl_eid, b64_pl_cnt, b64_pl_ts, b64_pl_n, b_slot_map, b_exp0, b_exp1, b_exp2, b_exp3, bsl_u32_4(lu, 110593, 73728, 110592)], [b64_dn_tmp]);
                } else {
                    p64_mgu = bsl_pipe(SHADER_BASALT_MOE_NVFP4_GATE_UP_COOP, SHADER_BASALT_MOE_NVFP4_GATE_UP_COOP_PTX, 13, 1);
                    vk_pipe_bind(p64_mgu, [b64_cur, b64_pl_eid, b64_pl_cnt, b64_pl_ts, b64_pl_n, b_slot_map, b_exp0, b_exp1, b_exp2, b_exp3, b_exp4, b_exp5, bsl_u32_4(lu, 110593, 36864, 110592)], [b64_moe_mid]);
                    p64_mdn = bsl_pipe(SHADER_BASALT_MOE_NVFP4_DOWN_COOP, SHADER_BASALT_MOE_NVFP4_DOWN_COOP_PTX, 14, 1);
                    vk_pipe_bind(p64_mdn, [b64_moe_mid, b64_top_w, b64_pl_eid, b64_pl_cnt, b64_pl_ts, b64_pl_n, b_slot_map, b_exp0, b_exp1, b_exp2, b_exp3, b_exp4, b_exp5, bsl_u32_4(lu, 110593, 73728, 110592)], [b64_dn_tmp]);
                }

                let h_next = ((l + 1) * 2) as u32;
                let do_n64: u32 = if l == 0 || l == (L - 1) { 0 } else { 2 };
                let p64_cnn = bsl_pipe(SHADER_BASALT_HC_COMBINE_NORM_MOE_F32_B64, SHADER_BASALT_HC_COMBINE_NORM_MOE_F32_B64_PTX, 8, 2);
                vk_pipe_bind(p64_cnn, [b64_dn_tmp, b64_top_ids, b64_sh_out, b64_sh_gt, b64_inj4, b_hc_norm, b_pos_buf, bsl_u32_2(h_next * 8192, do_n64)], [b64_res_hc, b64_hc_n]);

                if use_hybrid_pf {
                    // Part A (`Slot 16 + l`): run router + split planner ASAP so Cold PCIe DMA starts 2.5 ms earlier!
                    vk_cmd_dispatch(p64_rt, 8, pfM * 2, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p64_rt_top, pfBu, 1, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p64_cnt, 64, 1, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p64_spl, 64, 1, 1);
                    vk_cmd_end();
                    // Part B (`Slot 56 + l`): Shared Expert Gate+Up/Gate/Down + Hot VRAM MoE overlapped with Cold PCIe DMA!
                    vk_cmd_select(56 + l);
                    vk_cmd_begin_reusable();
                    vk_cmd_barrier();
                    vk_cmd_dispatch(p64_sg, 1, pfBu, 1);
                    vk_cmd_dispatch(p64_shgu, 16, pfM, 1);
                    vk_cmd_dispatch(p64_mgu, 16, 384, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p64_shd, 32, pfM, 1);
                    vk_cmd_dispatch(p64_mdn, 32, 384, 1);
                    vk_cmd_end();
                    prev_cnn = p64_cnn;
                } else {
                    vk_cmd_dispatch(p64_sg, 1, pfBu, 1);
                    vk_cmd_dispatch(p64_rt, 8, pfM * 2, 1);
                    vk_cmd_dispatch(p64_shgu, 16, pfM, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p64_rt_top, pfBu, 1, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p64_cnt, 64, 1, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p64_spl, 64, 1, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p64_shd, 32, pfM, 1);
                    vk_cmd_dispatch(p64_mgu, 16, 384, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p64_mdn, 32, 384, 1); vk_cmd_barrier();
                    vk_cmd_dispatch(p64_cnn, 1, pfBu, 1); vk_cmd_barrier();
                }
                if l == 0 {
                    pr64_cnf = p64_cnf; pr64_rt = p64_rt; pr64_top = p64_rt_top; pr64_cnt = p64_cnt; pr64_plan = p64_spl;
                    pr64_mgu = p64_mgu; pr64_mdn = p64_mdn; pr64_cnn = p64_cnn;
                    pr64_shg = p64_shgu; pr64_shd = p64_shd;
                }
            }
            if use_hybrid_pf {
                vk_cmd_select(96);
                vk_cmd_begin_reusable();
                vk_cmd_barrier();
                vk_cmd_dispatch(prev_cnn, 1, pfBu, 1);
                vk_cmd_end();
            } else {
                vk_cmd_end();
            }

            // Slot 99: B=512 Last-Token Final Output HC Norm + Head_I8 + Argmax (eliminates B=1 tail!)
            let p64_last_hn = bsl_pipe(SHADER_BASALT_LAST_HC_NORM_Q8_B64, SHADER_BASALT_LAST_HC_NORM_Q8_B64_PTX, 4, 3);
            vk_pipe_bind(p64_last_hn, [b64_res_hc, b_hc_norm, b_pos_buf, bsl_u32_1(o_hc * 8192)], [b_hc_n, b_hc_nq8, b_hc_ndb]);
            vk_cmd_select(99);
            vk_cmd_begin_reusable();
            vk_cmd_dispatch(p64_last_hn, 4, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_od, 64, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_q_hcd, 1, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_ou, 2048, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_hc_mix, 8, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_lm, ((V + 3) / 4) as u32, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_a1, 64, 1, 1); vk_cmd_barrier();
            vk_cmd_dispatch(p_a2, 1, 1, 1);
            vk_cmd_end();

            if use_fp4_db && !want_mtp && (!df.ok || has_b512_inj) {
                pf_refs = BslPfCuRefs {
                    max_seq: max_seq, host_bank_cap: host_bank_cap, blob_bytes: blob_bytes,
                    has_df: df.ok, df_b_dyn_inj: df.b_dyn_inj,
                    df_b_fc_q: df.b_fc_q, df_b_fc_s: df.b_fc_s, df_b_norms: df.b_norms, df_b_kn: df.b_kn,
                    df_b_k_q: df.b_k_q, df_b_k_s: df.b_k_s, df_b_v_q: df.b_v_q, df_b_v_s: df.b_v_s,
                    df_b_cossin: df.b_cossin, df_b_k_cache: df.b_k_cache, df_b_v_cache: df.b_v_cache,
                    b_hc_norm: b_hc_norm, b_hc_inj: b_hc_inj,
                    b_hc_dn_w: b_hc_dn_w, b_hc_dn_s: b_hc_dn_s,
                    b_hc_up_w: b_hc_up_w, b_hc_up_s: b_hc_up_s,
                    b_ple_k: b_ple_k, b_ple_v: b_ple_v, b_ple_nq: b_ple_nq,
                    b_ple_nk: b_ple_nk, b_ple_nc: b_ple_nc, b_ple_cw: b_ple_cw, b_ple_cst: b_ple_cst,
                    b_gdn_qkv_w: b_gdn_qkv_w, b_gdn_qkv_s: b_gdn_qkv_s, b_gdn_ba: b_gdn_ba,
                    b_gdn_conv: b_gdn_conv, b_gdn_prm: b_gdn_prm,
                    b_gdn_out_w: b_gdn_out_w, b_gdn_out_s: b_gdn_out_s,
                    b_gdn_cst: b_gdn_cst, b_gdn_sst: b_gdn_sst,
                    b_att_q_w: b_att_q_w, b_att_q_s: b_att_q_s, b_att_k_w: b_att_k_w, b_att_k_s: b_att_k_s,
                    b_att_v_w: b_att_v_w, b_att_v_s: b_att_v_s, b_att_o_w: b_att_o_w, b_att_o_s: b_att_o_s,
                    b_att_qkn: b_att_qkn, b_cossin: b_cossin, b_k_cache: b_k_cache, b_v_cache: b_v_cache,
                    b_router: b_router, b_sh_gate: b_sh_gate,
                    b_sh_g_w: b_sh_g_w, b_sh_g_s: b_sh_g_s, b_sh_u_w: b_sh_u_w, b_sh_u_s: b_sh_u_s,
                    b_sh_d_w: b_sh_d_w, b_sh_d_s: b_sh_d_s,
                    b_slot_map: b_slot_map, b_rd_cfg: b_rd_cfg, b_pos_buf: b_pos_buf,
                    b_exp0: b_exp0, b_exp4: b_exp4, b_exp5: b_exp5, b_exp_dma: b_exp_dma,
                    b64_res_hc: b64_res_hc, b64_ple_in: b64_ple_in,
                    b64_hc_n: b64_hc_n, b64_hc_ds: b64_hc_ds, b64_inj4: b64_inj4,
                    b64_cur: b64_cur, b64_blk_out: b64_blk_out,
                    b64_qkvz: b64_qkvz, b64_ba: b64_ba, b64_ssm_w: b64_ssm_w, b64_mid_f32: b64_mid_f32,
                    b64_att_q: b64_att_q, b64_att_k: b64_att_k, b64_att_v: b64_att_v,
                    b64_rt_log: b64_rt_log, b64_moe_mid: b64_moe_mid, b64_dn_tmp: b64_dn_tmp,
                    b64_sh_out: b64_sh_out, b64_sh_gt: b64_sh_gt,
                    b64_ple_ko: b64_ple_ko, b64_ple_vo: b64_ple_vo, b64_ple_gn: b64_ple_gn,
                    b64_tfeat: b64_tfeat,
                    b_ix_q_w: ix.q_w, b_ix_q_s: ix.q_s, b_ix_k_w: ix.k_w, b_ix_k_s: ix.k_s, b_ix_nrm: ix.nrm,
                    b_ix_pool: ix.pool, b_ix_ring: ix.ring, ix_max_blk: ix_max_blk,
                };
                if bsl_pf_cu_init(pf_cu) {
                    let pre_nv = if max_seq > 16896 { 16896 } else { max_seq };
                    let pre_mt = (pre_nv + 3) / 4 + 256;
                    let pre_pos0 = if max_seq > pre_nv { (max_seq - pre_nv) as u32 } else { 0 };
                    let pre_vb = bsl_pf_cu_calc_vram_bytes(pre_pos0, pre_nv, pre_mt, L, df.ok, false);
                    let pre_lend = (pre_vb + blob_bytes - 1) / blob_bytes;
                    if pre_lend > 0 && pre_lend * 2 <= vram_cnt {
                        let _ = bsl_pf_cu_ensure_host(pf_cu, pre_nv, pre_lend, pre_mt, blob_bytes, df.ok);
                    }
                }
            }
        }
        }
    }

    if want_mtp {
        let _ = qmtp_init_from_basalt(fd, bf, V, max_seq, b_cossin, b_lm_w, b_lm_s, b_res_hc, b8_res_hc, b64_res_hc, e4m3_lut, mtp);
    }

    // 5. Overlap async discrete-GPU P0 clock/PCIe wake-up with 540 MB token_embd RAM preload!
    //    Skipped on Apple Silicon unified memory (`!use_hybrid_pf`), which has no PCIe/GDDR7 sleep ramp.
    var has_wake = false;
    if has_b64 && use_hybrid_pf && (pr64_qkv >= 0 || pf_cu.ok) && b_exp_dma >= 0 && host_bank_cap > 0 {
        vk_upload_u32(b_pos_buf, [0 as u32, 512 as u32]);
        var z_cur: f32[>..] = []; z_cur.resize(512 * 2048, 0.0);
        vk_upload_f32(b64_cur_wake, z_cur);
        let n_wk = if host_bank_cap < 32 { host_bank_cap } else { 32 };
        vk_cmd_select(100);
        vk_cmd_begin_reusable();
        vk_cmd_transfer_barrier();
        // Copy into two disjoint halves of b_exp_dma (avoids Vulkan WAW hazard!).
        let _ = vk_cmd_copy_buffer_raw(b_exp4, 0, b_exp_dma, 0, n_wk * blob_bytes);
        let _ = vk_cmd_copy_buffer_raw(b_exp4, 0, b_exp_dma, 32 * blob_bytes, n_wk * blob_bytes);
        vk_cmd_transfer_barrier();
        if pr64_qkv >= 0 {
            for wi in 0..8 {
                vk_cmd_dispatch(pr64_qkv, 192, 8, 1);
                if wi < 7 { vk_cmd_barrier(); }
            }
        } else {
            let c_wk = bsl_u32_4(512, 8192, 256, 0);
            let _ = vk_pipe_bind(pf_cu.p_gemm_f16, [b64_ple_in, b_ple_k, c_wk], [pf_refs.b64_ple_ko]);
            for wi in 0..48 {
                vk_cmd_dispatch(pf_cu.p_gemm_f16, 128, 8, 1);
                if wi < 47 { vk_cmd_barrier(); }
            }
        }
        vk_cmd_end();
        let _ = vk_cmd_submit_async();
        has_wake = true;
    }
    let emb_file_off = gguf_off;
    let ptr_db_ctrl: i64 = if use_fp4_db { vk_buf_host_ptr(b8_db_ctrl) } else { 0 };
    let ptr_db_plan_u32: i64 = if use_fp4_db { vk_buf_host_ptr(b8_db_plan_u32) } else { 0 };
    let ptr_db_plan_w: i64 = if use_fp4_db { vk_buf_host_ptr(b8_db_plan_w) } else { 0 };
    let ptr_cur_host: i64 = if use_fp4_db { vk_buf_host_ptr(b8_cur_host) } else { 0 };
    let ptr_cpu_out: i64 = if use_fp4_db { vk_buf_host_ptr(b8_cpu_out) } else { 0 };
    let ptr_exp4: i64 = if use_fp4_db { vk_buf_host_ptr(b_exp4) } else { 0 };
    let ptr_exp5: i64 = if use_fp4_db { vk_buf_host_ptr(b_exp5) } else { 0 };
    if do_profile && is_cuda_rt {
        var vm: u8[>..] = [];
        format(vm, "CUDA VRAM free after all allocations: ", (vk_vram_free_bytes() / 1048576), " MiB (vram_cap=", vram_cap, ")");
        print(vm);
    }
    var emb_tbl: u8[>..] = []; emb_tbl.resize(V * 2176, 0);
    let _ = goose_file_pread(fd, emb_file_off, emb_tbl);
    // Exact Qwen4 prompt tokens for "Write a 4-line poem about the ocean." (same as Basalt v0.12.0 benchmark!)
    let def_toks: u32[22] = [
        248045, 846, 198, 7734, 264, 220, 19, 8187, 31708, 883, 279, 17415, 13,
        248046, 198, 248045, 74455, 198, 248068, 198, 248069, 198
    ];
    var prompt: u32[>..] = [];
    var tf_tmp: u32[>..] = []; tf_tmp.resize(max_seq, 0);
    let tf_cnt = goose_load_tokens_file(tf_tmp, V);
    if tf_cnt < 0 { vk_shutdown(); goose_file_close(fd); return 1; }
    if tf_cnt > 0 {
        for i in 0..tf_cnt { prompt.push(tf_tmp[i]); }
    } else if has_prompt && user_prompt.len > 0 && si_voc >= 0 {
        prompt.push(248045); prompt.push(846); prompt.push(198);
        bpe_encode(bpe, user_prompt, prompt);
        prompt.push(248046); prompt.push(198);
        prompt.push(248045); prompt.push(74455); prompt.push(198);
        prompt.push(248068); prompt.push(198); prompt.push(248069); prompt.push(198);
    } else {
        for i in 0..22 { prompt.push(def_toks[i]); }
    }
    if prompt.len >= max_seq - 1 { prompt.resize(max_seq - 2, 0); }
    var n_gen = n_gen_in;
    if n_gen < 1 { n_gen = 64; }
    if prompt.len + n_gen >= max_seq { n_gen = max_seq - prompt.len - 1; }

    var emb_raw: u8[>..] = []; emb_raw.resize(2176, 0);
    var ple_raw: u8[>..] = []; ple_raw.resize(72, 0);
    var ple_ckey: i64[>..] = []; ple_ckey.resize(65536, -1);
    var ple_cval: u8[>..] = []; ple_cval.resize(65536 * 72, 0);
    var hc_init: f32[>..] = []; hc_init.resize(8192, 0.0);
    var ple_f32: f32[>..] = []; ple_f32.resize(2048, 0.0);
    var hc_b8: f32[>..] = []; hc_b8.resize(8 * 8192, 0.0);
    var ple_b8: f32[>..] = []; ple_b8.resize(8 * 2048, 0.0);
    var emb_b64: f32[>..] = []; emb_b64.resize(512 * 2048, 0.0);
    var ple_b64: f32[>..] = []; ple_b64.resize(512 * 2048, 0.0);
    var hit_cnt_h: u32[>..] = []; hit_cnt_h.resize(L * 256, 0);
    var out_tok_box: u32[1] = [0];
    var hist: u32[>..] = [];
    var all_top_h: u32[>..] = []; all_top_h.resize(L * 64, 0);
    var swap_epoch: u32[>..] = []; swap_epoch.resize(L * 256, 0);
    var evict_cur: i64 = 0;

    // DMA-Staged Cold-Expert buffers (allocated once when hybrid DMA prefill is enabled!)
    var cold_meta_h: u32[2] = [0; 2];
    var cold_info_h: u32[>..] = [];
    var cold_ts_h: u32[>..] = [];
    var b8_top_ids_h: u32[64] = [0; 64];
    var b8_top_w_h: f32[64] = [0.0; 64];
    var b8_cur_h: f32[>..] = [];
    var b8_x_pack: f32[>..] = [];
    var b8_tw_pack: f32[>..] = [];
    var b8_y_mid: f32[>..] = [];
    var b8_y_out: f32[>..] = [];
    var b8_c_hidx: i64[64] = [0; 64];
    var b8_c_cnt: i64[64] = [0; 64];
    var b8_c_ts: i64[512] = [0; 512];
    if use_b8_hybrid {
        b8_cur_h.resize(8 * 2048, 0.0);
        b8_x_pack.resize(64 * 8 * 2048, 0.0);
        b8_tw_pack.resize(64 * 8, 0.0);
        b8_y_mid.resize(64 * 8 * 1024, 0.0);
        b8_y_out.resize(64 * 8 * 2048, 0.0);
    }
    var dma_eid_h: u32[>..] = [];
    var dma_cnt_h: u32[>..] = [];
    var dma_ts_h: u32[>..] = [];
    var dma_smap_h: u32[256] = [0; 256];
    if has_b64 && use_hybrid_pf {
        cold_info_h.resize(256 * 4, 0);
        cold_ts_h.resize(512 * 8, 0);
        dma_eid_h.resize(384, 0);
        dma_cnt_h.resize(384, 0);
        dma_ts_h.resize(384 * 32, 0);
    }

    if has_wake {
        // Finish overlapped P0 wake and wait for discrete GPU clocks + PCIe Gen 5 to stabilize.
        let _ = vk_cmd_wait();
        bsl_wake_gpu_p0(has_wake);
    }
    gpu_stop_if_failed(true);

    var eng = HonkEngine { srv_fd: -1, port: 0, tasks: [], active_conns: 0, served: 0, mw_logger: false, mw_sec_headers: false };
    var srv_ctx = HonkContext {
        conn_idx: -1, task_slot: -1, fd: -1,
        method: [], path: [], query: [], body: [],
        params: [HonkParamSpan { key_off: 0, key_len: 0, val_off: 0, val_len: 0 }; 8],
        n_params: 0, handler_id: -1
    };
    var srv = OpenAIServerState { model_id: [], is_stream: false, full_out: [], utf8_buf: [], stream_alive: true, has_tools: false, tc_state: 0, tc_buf: [], tc_count: 0, tc_json: [] };
    var srv_msgs = ChatMessages { roles: [], offs: [], lens: [], text: [] };
    var srv_req_max: i64 = 2048;
    var srv_piece: u8[>..] = [];
    if serve_port > 0 {
        let mid = if mtp.ok { "qwen4-35b-a3b-mtp" } else { "qwen4-35b-a3b" };
        let bnr = if mtp.ok { "Qwen4-35B-A3B NVFP4 + MTP" } else { "Qwen4-35B-A3B NVFP4 + DFlash-2" };
        if !srv_start(eng, srv, serve_port, mid, bnr) {
            vk_shutdown();
            goose_file_close(fd);
            return 1;
        }
    }

    loop {
    if serve_port > 0 {
        if !srv_next_chat(eng, srv_ctx, srv, srv_msgs, srv_req_max) { break; }
        prompt.resize(0, 0);
        if si_voc >= 0 {
            for mi in 0..srv_msgs.roles.len {
                let r = srv_msgs.roles[mi];
                let mo = srv_msgs.offs[mi];
                let ml = srv_msgs.lens[mi];
                prompt.push(248045);
                if r == CHAT_ROLE_SYSTEM {
                    prompt.push(8678); prompt.push(198);
                } else if r == CHAT_ROLE_ASSISTANT {
                    prompt.push(74455); prompt.push(198);
                } else if r == CHAT_ROLE_TOOL {
                    prompt.push(846); prompt.push(198);
                } else {
                    prompt.push(846); prompt.push(198);
                }
                bpe_encode(bpe, srv_msgs.text[mo..(mo + ml)], prompt);
                prompt.push(248046); prompt.push(198);
            }
            prompt.push(248045); prompt.push(74455); prompt.push(198);
            prompt.push(248068); prompt.push(271); prompt.push(248069); prompt.push(271);
        } else {
            for i in 0..22 { prompt.push(def_toks[i]); }
        }
        srv_trim_prompt(prompt, max_seq - 64);
        n_gen = srv_req_max;
        if n_gen < 1 { n_gen = 64; }
        if prompt.len + n_gen + 9 >= max_seq { n_gen = max_seq - prompt.len - 9; }
        if n_gen < 1 { n_gen = 1; }
        // Reset recurrent GDN/PLE GPU states and host history between requests
        z_buf.resize(32 * 128 * 128, 0.0);
        for gl in 0..30 { vk_upload_f32_at(b_gdn_sst, gl * 32 * 128 * 128 * 4, z_buf); }
        z_buf.resize(3 * 8192, 0.0);
        for gl in 0..30 { vk_upload_f32_at(b_gdn_cst, gl * 3 * 8192 * 4, z_buf); }
        z_buf.resize(9 * 8192, 0.0);
        vk_upload_f32(b_ple_cst, z_buf);
        hist.resize(0, 0);
        for i in 0..(L * 256) { swap_epoch[i] = 0; }
    }
    let t_pf0 = clock_ns();
    var mtp_emb: f32[>..] = [];
    if mtp.ok {
        mtp_emb.resize(2048, 0.0);
        qmtp_sync_ctx_vocab(mtp, prompt, true);
        qdf2_sync_ctx_vocab(df, prompt, true);
    }
    var pos: u32 = 0;
    var pf_swaps: i64 = 0;
    var pf_cpu_ms: f64 = 0.0;
    var pf_s7_ms: f64 = 0.0;
    var pf_inj_ms: f64 = 0.0;
    var pf_swp_ms: f64 = 0.0;
    var pf_b1_ms: f64 = 0.0;
    var pf_cold_exps: i64 = 0;
    var pf_cold_toks: i64 = 0;
    var last_b64_nv: i64 = 0;
    // Batched B=512 Cooperative-Matrix Prefill + Async Hardware DMA + Drafter KV Inject!
    if (df.ok || mtp.ok) && prompt.len >= 9 {
        var pi: i64 = 0;
        var pf_cand: u32[8] = [0; 8];
        // --score-from: read the prompt up to there, then score the rest 8 tokens at a time
        // (a last group of fewer than 8 is not scored)
        let score_from = goose_score_from();
        let pf_end = if score_from > 0 && score_from < prompt.len { score_from } else { prompt.len };
        var score_rows: f32[>..] = [];
        if score_from > 0 { score_rows.resize(8 * V, 0.0); }
        while pf_cu.ok && (pf_end - pi) >= 48 && ((pos as i64) + 48) <= max_seq {
            let rem = pf_end - pi;
            let cap_seq = max_seq - (pos as i64);
            var nv = rem;
            if nv > 16896 { nv = 16896; }
            if nv > cap_seq { nv = cap_seq; }
            let n_lend = bsl_pf_cu_prepare_chunk(pf_cu, pf_refs, L, vram_cnt, pos, nv);
            if n_lend <= 0 { break; }
            last_b64_nv = nv;
            let t_c0 = clock_ns();
            let p_emb_h = vk_buf_host_ptr(pf_cu.b_emb_host);
            let p_ple_h = vk_buf_host_ptr(pf_cu.b_ple_host);
            if ple_mmap != 0 && p_emb_h != 0 && p_ple_h != 0 {
                let ctoks: const u32[:] = prompt[pi .. pi + nv];
                let shist: const u32[:] = hist;
                let sembt: const u8[:] = emb_tbl;
                let sf16: const f32[:] = f16_lut;
                let n_workers: i64 = if nv >= 256 { 16 } else { 4 };
                par for w in 0..n_workers {
                    let t0 = (w * nv) / n_workers;
                    let t1 = ((w + 1) * nv) / n_workers;
                    let _ = goose_bsl_emb_ple_range(sembt, ple_mmap, shist, ctoks, t0, t1, p_emb_h, p_ple_h, sf16);
                }
                for b in 0..nv { hist.push(ctoks[b]); }
            } else {
                var sub: i64 = 0;
                while sub < nv {
                    let sn = if nv - sub > 512 { 512 } else { nv - sub };
                    let stoks = prompt[pi + sub .. pi + sub + sn];
                    bsl_embed_lookup_batch(emb_tbl, stoks, sn, emb_b64, f16_lut);
                    bsl_ple_lookup_batch(fd, ple_file_off, ple_mmap, hist, stoks, sn, ple_b64, f16_lut, ple_ckey, ple_cval);
                    for b in 0..sn { hist.push(stoks[b]); }
                    let _ = vk_upload_f32_at(pf_cu.b_emb_host, sub * 2048 * 4, emb_b64[0 .. sn * 2048]);
                    let _ = vk_upload_f32_at(pf_cu.b_ple_host, sub * 2048 * 4, ple_b64[0 .. sn * 2048]);
                    sub = sub + sn;
                }
            }
            pf_cpu_ms = pf_cpu_ms + ((clock_ns() - t_c0) as f64) / 1.0e6;
            let need_last_out: bool = (pi + nv >= prompt.len);
            let do_fold_pw: bool = need_last_out && (goose_is_apple() == 0);
            let c_exps, c_toks, f_swp, l_ms, i_ms, cu_ok = bsl_pf_cu_run_chunk(
                pf_cu, pf_refs, L, vram_cnt, n_lend, pos, nv, do_profile, do_fold_pw, need_last_out,
                slot_map, vram_owner, exp_hits, swap_epoch, free_h_bank, free_h_slot, free_h_n, hit_cnt_h
            );
            if !cu_ok { vk_shutdown(); goose_file_close(fd); return 1; }
            pf_cold_exps = pf_cold_exps + c_exps;
            pf_cold_toks = pf_cold_toks + c_toks;
            pf_swaps = pf_swaps + f_swp;
            pf_s7_ms = pf_s7_ms + l_ms;
            pf_inj_ms = pf_inj_ms + i_ms;
            pos = pos + (nv as u32);
            pi = pi + nv;
        }
        while !pf_cu.ok && has_b64 && (pf_end - pi) >= 48 && ((pos as i64) + (if pf_end - pi > 512 { 512 } else { pf_end - pi })) <= max_seq {
            let t_c0 = clock_ns();
            let rem = pf_end - pi;
            let nv = if rem > 512 { 512 } else { rem };
            last_b64_nv = nv;
            let chunk_toks = prompt[pi .. pi + nv];
            bsl_embed_lookup_batch(emb_tbl, chunk_toks, nv, emb_b64, f16_lut);
            bsl_ple_lookup_batch(fd, ple_file_off, ple_mmap, hist, chunk_toks, nv, ple_b64, f16_lut, ple_ckey, ple_cval);
            for b in 0..nv { hist.push(chunk_toks[b]); }
            vk_upload_f32(b64_emb_host, emb_b64[0 .. nv * 2048]);
            vk_upload_f32(b64_ple_host, ple_b64[0 .. nv * 2048]);
            bsl_upload_pos_b512(b_pos_buf, b_pos_dn, b_pos_sp, pos, pos + (nv as u32));
            pf_cpu_ms = pf_cpu_ms + ((clock_ns() - t_c0) as f64) / 1.0e6;
            if use_hybrid_pf {
                let t_h0 = clock_ns();
                let c_exps, c_toks, hyb_ok = bsl_run_hybrid_40l(
                    L, host_bank_cap, blob_bytes, b_exp4, b_exp5, b_exp_dma,
                    b64_cold_meta, b64_cold_info, b64_cold_ts,
                    b64_dma_smap0, b64_dma_eid0, b64_dma_cnt0, b64_dma_ts0, b64_dma_n0,
                    b64_dma_smap1, b64_dma_eid1, b64_dma_cnt1, b64_dma_ts1, b64_dma_n1,
                    p64_mgu_dma0, p64_mdn_dma0, p64_mgu_dma1, p64_mdn_dma1,
                    cold_meta_h, cold_info_h, cold_ts_h, dma_eid_h, dma_cnt_h, dma_ts_h, dma_smap_h
                );
                if !hyb_ok { vk_shutdown(); goose_file_close(fd); return 1; }
                pf_cold_exps = pf_cold_exps + c_exps;
                pf_cold_toks = pf_cold_toks + c_toks;
                pf_s7_ms = pf_s7_ms + ((clock_ns() - t_h0) as f64) / 1.0e6;
            } else {
                vk_cmd_select(7);
                pf_s7_ms = pf_s7_ms + vk_cmd_resubmit_timed() / 1.0e6;
            }
            // Inject nv tokens of drafter KV cache
            let t_i0 = clock_ns();
            if df.ok {
                if has_b512_inj {
                    vk_upload_u32(df.b_dyn_inj, [pos, nv as u32]);
                    vk_cmd_select(5);
                    let _ = vk_cmd_resubmit_timed();
                } else {
                    var ic: i64 = 0;
                    while ic < nv {
                        let take = if nv - ic >= 8 { 8 } else { nv - ic };
                        vk_upload_u32(b64_cp_off, [(ic * 10240) as u32]);
                        vk_cmd_select(5);
                        let _ = vk_cmd_resubmit_timed();
                        vk_upload_u32(df.b_dyn_inj, [pos + (ic as u32), take as u32]);
                        vk_cmd_select(1);
                        let _ = vk_cmd_resubmit_timed();
                        ic = ic + take;
                    }
                }
            } else if mtp.ok && mtp.has_b64_copy {
                for t in 0..nv {
                    vk_upload_u32(mtp.b_copy_row, [t as u32]);
                    vk_cmd_select(105);
                    let _ = vk_cmd_resubmit_timed();
                    if pi + t + 1 < prompt.len {
                        bsl_embed_lookup_single(emb_tbl, prompt[pi + t + 1], mtp_emb, 0, f16_lut);
                        vk_upload_f32(mtp.b_emb_in, mtp_emb);
                        vk_upload_u32(mtp.b_pos, [pos + (t as u32), pos + (t as u32) + 1]);
                        vk_cmd_select(101);
                        let _ = vk_cmd_resubmit_timed();
                    }
                }
            }
            pf_inj_ms = pf_inj_ms + ((clock_ns() - t_i0) as f64) / 1.0e6;
            if goose_is_apple() == 0 {
                // Accumulate per-expert hit counts for Belady topic-aware VRAM pre-warming!
                vk_download_u32(b64_hit_cnt, hit_cnt_h);
                for le in 0..(L * 256) {
                    exp_hits[le] = exp_hits[le] + (hit_cnt_h[le] as f32);
                }
            }
            pos = pos + (nv as u32);
            pi = pi + nv;
        }
        while pi + 8 < prompt.len {
            for b in 0..8 {
                let tok = prompt[pi + b];
                pf_cand[b] = tok;
                bsl_embed_lookup(emb_tbl, tok, hc_init, f16_lut);
                for j in 0..8192 { hc_b8[b * 8192 + j] = hc_init[j]; }
            }
            bsl_ple_lookup_b8(fd, ple_file_off, ple_mmap, hist, pf_cand, ple_b8, f16_lut, ple_ckey, ple_cval);
            for b in 0..8 { hist.push(pf_cand[b]); }
            vk_upload_f32(b8_res_hc, hc_b8);
            vk_upload_f32(b8_ple_in, ple_b8);
            vk_upload_u32(b_pos_buf, [pos, pos + 8]);
            if use_b8_hybrid {
                let _ = bsl_run_b8_hybrid_40l(
                    L, V, host_bank_cap, blob_u32, b8_cpu_max_t,
                    p8_hn0_g, p8_q_hcn_g, p8_ple_k_g, p8_ple_v_g, p8_ple_st_g,
                    p8_od_g, p8_ou_g, p8_lm_g, p8_a1_g, p8_a2_g,
                    p8_layers, slot_map, host_exp, ue4m3_half_lut,
                    b8_cur, b8_top_ids, b8_top_w, b8_dn_tmp,
                    b8_top_ids_h, b8_top_w_h, b8_cur_h,
                    b8_x_pack, b8_tw_pack, b8_y_mid, b8_y_out,
                    b8_c_hidx, b8_c_cnt, b8_c_ts
                );
            } else if use_fp4_db {
                db_step_seq = db_step_seq + 1;
                vk_upload_u32(b8_step_seq, [db_step_seq]);
                vk_cmd_select(bsl_verify_slot(8, pos, use_ix));
                let _ = vk_cmd_submit_async();
                let ce = db_serve_step(L, db_step_seq as i64, 2048, 512, blob_u32, 147456, 294912, 442368, 0, ptr_db_ctrl, ptr_db_plan_u32, ptr_db_plan_w, ptr_cur_host, ptr_cpu_out, ptr_exp4, ptr_exp5);
                if ce < 0 { goose_exit_failure(); } // the GPU stopped answering, as printed
                let _ = vk_cmd_wait();
            } else {
                vk_cmd_select(bsl_verify_slot(8, pos, use_ix));
                let _ = vk_cmd_resubmit_timed();
            }
            if score_from > 0 && pi + 8 > score_from {
                vk_download_f32(b8_logits_g, score_rows);
                for b in 0..8 {
                    if pi + b < score_from { continue; }
                    if goose_score_write(pi + b, prompt[pi + b + 1], score_rows[b * V .. (b + 1) * V]) == 0 {
                        print("llama.goose: writing --score-out failed");
                        vk_shutdown(); goose_file_close(fd); return 1;
                    }
                }
            }
            vk_upload_u32(b8_n_acc, [8]);
            vk_cmd_select(4);
            let _ = vk_cmd_resubmit_timed();
            if df.ok {
                vk_upload_u32(df.b_dyn_inj, [pos, 8]);
                vk_cmd_select(1);
                let _ = vk_cmd_resubmit_timed();
            } else if mtp.ok && mtp.has_b8_copy {
                for t in 0..8 {
                    vk_upload_u32(mtp.b_copy_row, [t as u32]);
                    vk_cmd_select(104);
                    let _ = vk_cmd_resubmit_timed();
                    bsl_embed_lookup_single(emb_tbl, prompt[pi + t + 1], mtp_emb, 0, f16_lut);
                    vk_upload_f32(mtp.b_emb_in, mtp_emb);
                    vk_upload_u32(mtp.b_pos, [pos + (t as u32), pos + (t as u32) + 1]);
                    vk_cmd_select(101);
                    let _ = vk_cmd_resubmit_timed();
                }
            }
            if goose_is_apple() == 0 {
                // Record prefill routing counts for Belady topic-aware VRAM pre-warming!
                vk_download_u32(b8_all_top, all_top_h);
                for l in 0..L {
                    let lbase = l * 64;
                    for j in 0..64 {
                        let eid = all_top_h[lbase + j] as i64;
                        if eid >= 256 { continue; }
                        let le = l * 256 + eid;
                        exp_hits[le] = exp_hits[le] + 1.0;
                    }
                }
            }
            pos = pos + 8;
            pi = pi + 8;
        }
        // Top-K Belady Prefill Pre-Warming: skipped when pf_cu already folded >=64 swaps into tail-slot H2D restore!
        if goose_is_apple() == 0 && vram_cnt > 0 && !(pf_cu.ok && pf_swaps >= 64) {
        let can_ring_pf: bool = use_fp4_db && free_h_n >= 64;
        let pf_max_sw: i64 = if can_ring_pf { if prompt.len >= 64 { 600 } else { 200 } } else { 64 };
        let pf_l_cap: i64 = if can_ring_pf { 24 } else { 4 };
        let pf_min_h: f32 = if prompt.len >= 64 { 3.0 } else { 2.0 };
        var cand_le: i64[>..] = [];
        for le in 0..(L * 256) {
            if exp_hits[le] >= pf_min_h && ((slot_map[le] >> 16) as i64) >= 4 {
                cand_le.push(le);
            }
        }
        if cand_le.len > 1 { bsl_sort_desc_by_hits(cand_le, exp_hits, cand_le.len); }
        var vic_list: i64[>..] = [];
        for idx in 0..vram_cnt {
            let ole = vram_owner[idx];
            if ole >= 0 && exp_hits[ole] < 1.5 { vic_list.push(idx); }
        }
        if vic_list.len < pf_max_sw {
            vic_list.resize(0, 0);
            for idx in 0..vram_cnt {
                if vram_owner[idx] >= 0 { vic_list.push(idx); }
            }
        }
        if vic_list.len > 1 { bsl_sort_asc_by_vram_hits(vic_list, vram_owner, exp_hits, vic_list.len); }
        var layer_sw: i64[40] = [0; 40];
        var swap_list_h: u32[256] = [0; 256];
        var ring_pairs: u32[1000] = [0; 1000];
        var rec_b: u32[200] = [0; 200];
        var rec_s: u32[200] = [0; 200];
        let pf_ep: u32 = 1000000;
        let t_sw0 = clock_ns();
        let batch_lim: i64 = if can_ring_pf { if free_h_n < 200 { free_h_n } else { 200 } } else { 64 };
        var batch_n: i64 = 0;
        var vi: i64 = 0;
        for ci in 0..cand_le.len {
            if pf_swaps >= pf_max_sw || vi >= vic_list.len { break; }
            let le = cand_le[ci];
            let l = le / 256;
            if layer_sw[l] >= pf_l_cap || swap_epoch[le] == pf_ep { continue; }
            let vic = vic_list[vi];
            let ole = vram_owner[vic];
            if ole < 0 || swap_epoch[ole] == pf_ep { vi = vi + 1; continue; }
            if exp_hits[le] <= exp_hits[ole] + 0.5 { break; }
            let sm = slot_map[le];
            let old_sm = slot_map[ole];
            if can_ring_pf {
                free_h_n = free_h_n - 1;
                let fb: u32 = free_h_bank[free_h_n];
                let fs: u32 = free_h_slot[free_h_n];
                ring_pairs[batch_n * 5 + 0] = old_sm & 65535;
                ring_pairs[batch_n * 5 + 1] = sm >> 16;
                ring_pairs[batch_n * 5 + 2] = sm & 65535;
                ring_pairs[batch_n * 5 + 3] = fb;
                ring_pairs[batch_n * 5 + 4] = fs;
                rec_b[batch_n] = sm >> 16;
                rec_s[batch_n] = sm & 65535;
                slot_map[le] = old_sm;
                slot_map[ole] = (fb << 16) | fs;
            } else {
                swap_list_h[batch_n * 4 + 0] = old_sm >> 16;
                swap_list_h[batch_n * 4 + 1] = old_sm & 65535;
                swap_list_h[batch_n * 4 + 2] = sm >> 16;
                swap_list_h[batch_n * 4 + 3] = sm & 65535;
                slot_map[le] = old_sm;
                slot_map[ole] = sm;
            }
            if use_b8_hybrid {
                let h_bank = (sm >> 16) as i64;
                let h_idx = (if h_bank == 4 { 0 } else { host_bank_cap }) + ((sm & 65535) as i64);
                let ole_off = exp_off + bf.exp_layers[ole / 256].offset + (ole % 256) * blob_bytes;
                let _ = goose_file_pread(fd, ole_off, raw_tmp);
                let hbase = h_idx * blob_u32;
                for w in 0..blob_u32 { host_exp[hbase + w] = rd_u32(raw_tmp, w * 4) as u32; }
            }
            vram_owner[vic] = le;
            swap_epoch[le] = pf_ep;
            swap_epoch[ole] = pf_ep;
            layer_sw[l] = layer_sw[l] + 1;
            pf_swaps = pf_swaps + 1;
            batch_n = batch_n + 1;
            vi = vi + 1;
            if batch_n >= batch_lim {
                if can_ring_pf {
                    let _ = vk_dma_swap_ring(b_exp0, b_exp4, b_exp5, ring_pairs, batch_n, blob_bytes);
                    for s in 0..batch_n {
                        free_h_bank[free_h_n] = rec_b[s];
                        free_h_slot[free_h_n] = rec_s[s];
                        free_h_n = free_h_n + 1;
                    }
                } else {
                    vk_upload_u32(b_swap_list, swap_list_h);
                    vk_upload_u32(b_swap_n, [batch_n as u32]);
                    vk_cmd_select(6);
                    let _ = vk_cmd_resubmit_timed();
                }
                batch_n = 0;
            }
        }
        if batch_n > 0 {
            if can_ring_pf {
                let _ = vk_dma_swap_ring(b_exp0, b_exp4, b_exp5, ring_pairs, batch_n, blob_bytes);
                for s in 0..batch_n {
                    free_h_bank[free_h_n] = rec_b[s];
                    free_h_slot[free_h_n] = rec_s[s];
                    free_h_n = free_h_n + 1;
                }
            } else {
                vk_upload_u32(b_swap_list, swap_list_h);
                vk_upload_u32(b_swap_n, [batch_n as u32]);
                vk_cmd_select(6);
                let _ = vk_cmd_resubmit_timed();
            }
        }
        if pf_swaps > 0 {
            vk_upload_u32(b_slot_map, slot_map);
            pf_swp_ms = ((clock_ns() - t_sw0) as f64) / 1.0e6;
        }
        }
        // Normalize huge prompt hit counts so decode adaptation stays responsive on long prompts.
        if prompt.len >= 64 {
            for le in 0..(L * 256) {
                if exp_hits[le] > 12.0 { exp_hits[le] = 12.0; }
            }
        }
    }
    let t_b10 = clock_ns();
    var pi_rem = pos as i64;
    if has_b64 && pi_rem == prompt.len && last_b64_nv > 0 {
        vk_cmd_select(99);
        let _ = vk_cmd_resubmit_timed();
    } else {
        vk_cmd_select(0);
        while pi_rem < prompt.len {
            let tok = prompt[pi_rem];
            bsl_embed_lookup(emb_tbl, tok, hc_init, f16_lut);
            bsl_ple_lookup_f32(fd, ple_file_off, ple_mmap, hist, hist.len, tok, ple_raw, ple_f32, f16_lut, ple_ckey, ple_cval);
            vk_upload_f32(b_res_hc, hc_init);
            vk_upload_f32(b_ple_in, ple_f32);
            vk_upload_u32(b_pos_buf, [pos, pos + 1]);
            vk_cmd_select(bsl_b1_slot(pos, use_ix));
            let _ = vk_cmd_resubmit_timed();
            if df.ok {
                vk_upload_u32(df.b_dyn_inj, [pos, 1]);
                vk_cmd_select(1);
                let _ = vk_cmd_resubmit_timed();
            } else if mtp.ok {
                vk_cmd_select(103);
                let _ = vk_cmd_resubmit_timed();
                if pi_rem + 1 < prompt.len {
                    bsl_embed_lookup_single(emb_tbl, prompt[pi_rem + 1], mtp_emb, 0, f16_lut);
                    vk_upload_f32(mtp.b_emb_in, mtp_emb);
                    vk_upload_u32(mtp.b_pos, [pos, pos + 1]);
                    vk_cmd_select(101);
                    let _ = vk_cmd_resubmit_timed();
                }
            }
            hist.push(tok);
            pos = pos + 1;
            pi_rem = pi_rem + 1;
        }
    }
    vk_download_u32(b_out_tok, out_tok_box);
    gpu_stop_if_failed(false);
    var next_tok = out_tok_box[0];
    pf_b1_ms = ((clock_ns() - t_b10) as f64) / 1.0e6;
    let pf_ms = ((clock_ns() - t_pf0) as f64) / 1.0e6;
    if serve_port <= 0 {
        var pfmsg: u8[>..] = [];
        format(pfmsg, "GPU Prefill (", prompt.len, " tok, prewarm_swaps=", pf_swaps, "): ", pf_ms, " ms (", ((prompt.len as f64) * 1000.0 / pf_ms), " tok/s) | TTFT=", pf_ms, " ms [cpu=", pf_cpu_ms, " s7=", pf_s7_ms, " (dma_exps=", pf_cold_exps, " dma_toks=", pf_cold_toks, ") inj=", pf_inj_ms, " swp=", pf_swp_ms, " b1=", pf_b1_ms, "]");
        print(pfmsg);
    }

    var gen_toks: u32[>..] = [];
    gen_toks.push(next_tok);
    var srv_hit_eos: bool = next_tok == 248044 || next_tok == 248046;
    if serve_port > 0 && !srv_hit_eos {
        srv_piece.resize(0, 0);
        bsl_append_token(vocab_raw, tok_off, tok_len, next_tok, srv_piece);
        let _ = srv_emit_piece(srv_ctx, srv, "content", srv_piece);
    }
    let t_d0 = clock_ns();
    var gpu_ms: f64 = 0.0;
    var t_s2_ms: f64 = 0.0;
    var t_s3_ms: f64 = 0.0;
    var t_s4_ms: f64 = 0.0;
    var t_s1_ms: f64 = 0.0;
    var t_s6_ms: f64 = 0.0;
    var t_csel_ms: f64 = 0.0;
    var t_cemb_ms: f64 = 0.0;
    var t_cswp_ms: f64 = 0.0;
    var t_dbw_ms: f64 = 0.0;
    var t_dbk_ms: f64 = 0.0;
    var db_exps: i64 = 0;
    var spec_steps: i64 = 0;
    var spec_acc: i64 = 0;
    var suf_hits: i64 = 0;
    var win1_cnt: i64 = 0;
    var win2_cnt: i64 = 0;
    var win4_cnt: i64 = 0;
    var win8_cnt: i64 = 0;
    var total_cold_misses: i64 = 0;
    var total_vram_swaps: i64 = 0;

    if df.ok || mtp.ok {
        var mask_emb: f32[>..] = []; mask_emb.resize(2048, 0.0);
        if df.ok { bsl_embed_lookup_single(emb_tbl, 248077, mask_emb, 0, f16_lut); }
        var df_x: f32[>..] = []; df_x.resize(8 * 2048, 0.0);
        for b in 1..8 {
            for c in 0..2048 { df_x[b * 2048 + c] = mask_emb[c]; }
        }
        var df_toks: u32[8] = [0; 8];
        var ver_toks: u32[8] = [0; 8];
        var cand: u32[8] = [0; 8];
        var df_probs: f32[8] = [1.0; 8];
        var hist_tmp: u32[>..] = [];
        var mtp_tok_box: u32[1] = [0];
        var mtp_prob_box: f32[1] = [0.0];

        var done = srv_hit_eos || (serve_port > 0 && !srv.stream_alive);
        var pending_cmt_async: bool = false;
        var pending_df2_async: bool = false;
        var pending_slot_map_dirty: bool = false;
        while !done && gen_toks.len < n_gen && (pos as i64) + 8 < max_seq {
            var win_n: i64 = 8;
            if pending_df2_async {
                let t_w0 = clock_ns();
                let _ = vk_cmd_wait();
                let dt2 = ((clock_ns() - t_w0) as f64) / 1.0e6;
                pending_df2_async = false;
                gpu_ms = gpu_ms + dt2; t_s2_ms = t_s2_ms + dt2;
                let t_cs0 = clock_ns();
                qdf2_select_path_probs(df, next_tok, cand, df_probs);
                t_csel_ms = t_csel_ms + ((clock_ns() - t_cs0) as f64) / 1.0e6;
                if use_fp4_db { win_n = bsl_pick_win_n(df_probs); }
            } else if !df.ok && bsl_suffix_draft(hist, next_tok, cand) {
                // Only beside MTP: DFlash-2 predicts repeats better than copying earlier text does.
                suf_hits = suf_hits + 1;
                if mtp.ok {
                    bsl_embed_lookup_single(emb_tbl, next_tok, mtp_emb, 0, f16_lut);
                    vk_upload_f32(mtp.b_emb_in, mtp_emb);
                    vk_upload_u32(mtp.b_pos, [pos - 1, pos]);
                    vk_cmd_select(101);
                    let dt1 = (vk_cmd_resubmit_timed() as f64) / 1.0e6;
                    gpu_ms = gpu_ms + dt1; t_s1_ms = t_s1_ms + dt1;
                }
            } else if df.ok {
                bsl_embed_lookup_single(emb_tbl, next_tok, df_x, 0, f16_lut);
                vk_upload_f32(df.b_df_x, df_x);
                vk_upload_u32(df.b_dyn_drf, [pos, 8]);
                vk_cmd_select(2);
                let dt2 = (vk_cmd_resubmit_timed() as f64) / 1.0e6;
                pending_cmt_async = false;
                gpu_ms = gpu_ms + dt2; t_s2_ms = t_s2_ms + dt2;
                let t_cs0 = clock_ns();
                qdf2_select_path_probs(df, next_tok, cand, df_probs);
                t_csel_ms = t_csel_ms + ((clock_ns() - t_cs0) as f64) / 1.0e6;
                if use_fp4_db { win_n = bsl_pick_win_n(df_probs); }
            } else {
                // Autoregressive 1-layer MTP chain (up to 7 drafts with adaptive probability cutoff!)
                cand[0] = next_tok;
                var cur_d: u32 = next_tok;
                var cum_p: f32 = 1.0;
                var drafted: i64 = 0;
                for j in 0..7 {
                    bsl_embed_lookup_single(emb_tbl, cur_d, mtp_emb, 0, f16_lut);
                    vk_upload_f32(mtp.b_emb_in, mtp_emb);
                    let mp: u32 = (pos - 1) + (j as u32);
                    vk_upload_u32(mtp.b_pos, [mp, mp + 1]);
                    vk_cmd_select(102);
                    let dt2 = (vk_cmd_resubmit_timed() as f64) / 1.0e6;
                    gpu_ms = gpu_ms + dt2; t_s2_ms = t_s2_ms + dt2;
                    vk_download_u32(mtp.b_out_tok, mtp_tok_box);
                    vk_download_f32(mtp.b_out_prob, mtp_prob_box);
                    cur_d = mtp_tok_box[0];
                    cand[j + 1] = cur_d;
                    drafted = j + 1;
                    cum_p = cum_p * mtp_prob_box[0];
                    if cur_d == 248044 || cur_d == 248046 { break; }
                    if mtp_th > 0.0 && j >= 0 && cum_p < mtp_th { break; }
                }
                for j in drafted..7 { cand[j + 1] = cur_d; }
            }
            if win_n == 1 { win1_cnt = win1_cnt + 1; }
            else if win_n == 2 { win2_cnt = win2_cnt + 1; }
            else if win_n == 4 { win4_cnt = win4_cnt + 1; }
            else { win8_cnt = win8_cnt + 1; }
            let t_ce0 = clock_ns();
            if pending_slot_map_dirty {
                vk_upload_u32(b_slot_map, slot_map);
                pending_slot_map_dirty = false;
            }
            for b in 0..win_n {
                bsl_embed_lookup(emb_tbl, cand[b], hc_init, f16_lut);
                for j in 0..8192 { hc_b8[b * 8192 + j] = hc_init[j]; }
            }
            bsl_ple_lookup_b8(fd, ple_file_off, ple_mmap, hist, cand, ple_b8, f16_lut, ple_ckey, ple_cval);
            vk_upload_f32(b8_res_hc, hc_b8);
            vk_upload_f32(b8_ple_in, ple_b8);
            vk_upload_u32(b_pos_buf, [pos, pos + (win_n as u32)]);
            t_cemb_ms = t_cemb_ms + ((clock_ns() - t_ce0) as f64) / 1.0e6;

            var dt3: f64 = 0.0;
            if use_b8_hybrid {
                dt3 = bsl_run_b8_hybrid_40l(
                    L, V, host_bank_cap, blob_u32, b8_cpu_max_t,
                    p8_hn0_g, p8_q_hcn_g, p8_ple_k_g, p8_ple_v_g, p8_ple_st_g,
                    p8_od_g, p8_ou_g, p8_lm_g, p8_a1_g, p8_a2_g,
                    p8_layers, slot_map, host_exp, ue4m3_half_lut,
                    b8_cur, b8_top_ids, b8_top_w, b8_dn_tmp,
                    b8_top_ids_h, b8_top_w_h, b8_cur_h,
                    b8_x_pack, b8_tw_pack, b8_y_mid, b8_y_out,
                    b8_c_hidx, b8_c_cnt, b8_c_ts
                );
            } else if use_fp4_db {
                let t_v0 = clock_ns();
                db_step_seq = db_step_seq + 1;
                vk_upload_u32(b8_step_seq, [db_step_seq]);
                vk_cmd_select(bsl_verify_slot(win_n, pos, use_ix));
                let _ = vk_cmd_submit_async();
                let ce = db_serve_step(L, db_step_seq as i64, 2048, 512, blob_u32, 147456, 294912, 442368, 0, ptr_db_ctrl, ptr_db_plan_u32, ptr_db_plan_w, ptr_cur_host, ptr_cpu_out, ptr_exp4, ptr_exp5);
                if ce < 0 { goose_exit_failure(); }
                let _ = vk_cmd_wait();
                dt3 = ((clock_ns() - t_v0) as f64) / 1.0e6;
                db_exps = db_exps + ce;
                t_dbw_ms = t_dbw_ms + db_last_wait_ms();
                t_dbk_ms = t_dbk_ms + db_last_work_ms();
            } else {
                vk_cmd_select(bsl_verify_slot(8, pos, use_ix));
                dt3 = (vk_cmd_resubmit_timed() as f64) / 1.0e6;
            }
            gpu_ms = gpu_ms + dt3; t_s3_ms = t_s3_ms + dt3;
            vk_download_u32(b8_ver_toks, ver_toks);
            gpu_stop_if_failed(false);

            var n_acc: i64 = 1;
            for k in 0..(win_n - 1) {
                if ver_toks[k] == cand[k + 1] { n_acc = n_acc + 1; } else { break; }
            }
            spec_steps = spec_steps + 1;
            spec_acc = spec_acc + n_acc;

            let old_pos: u32 = pos;
            for k in 0..n_acc {
                hist.push(cand[k]);
                let nt = ver_toks[k];
                gen_toks.push(nt);
                next_tok = nt;
                if nt == 248044 || nt == 248046 { srv_hit_eos = true; done = true; break; }
                if serve_port > 0 {
                    srv_piece.resize(0, 0);
                    bsl_append_token(vocab_raw, tok_off, tok_len, nt, srv_piece);
                    if !srv_emit_piece(srv_ctx, srv, "content", srv_piece) { done = true; break; }
                }
                if gen_toks.len >= n_gen { done = true; break; }
            }
            pos = pos + (n_acc as u32);

            if df.ok && is_cuda_rt && use_fp4_db {
                // Upload all small control buffers while g_cu_stream is idle, then async-chain
                // Slot 4 (commit) + Slot 1 (df2_inj) + Slot 2 (next df2_draft) on g_cu_stream
                // so full-duplex DMA swaps on g_cu_dma_stream/g_cu_swap_stream overlap 100% with DFlash-2!
                let t_c0 = clock_ns();
                qdf2_sync_ctx_vocab(df, ver_toks[0..n_acc], false);
                vk_upload_u32(b8_n_acc, [n_acc as u32]);
                vk_upload_u32(df.b_dyn_inj, [old_pos, n_acc as u32]);
                let more_steps = !done && gen_toks.len < n_gen && (pos as i64) + 8 < max_seq;
                if more_steps {
                    bsl_embed_lookup_single(emb_tbl, next_tok, df_x, 0, f16_lut);
                    vk_upload_f32(df.b_df_x, df_x);
                    vk_upload_u32(df.b_dyn_drf, [pos, 8]);
                    vk_cmd_select(4);
                    let _ = vk_cmd_submit_async();
                    vk_cmd_select(1);
                    let _ = vk_cmd_submit_async();
                    vk_cmd_select(2);
                    let _ = vk_cmd_submit_async();
                    pending_df2_async = true;
                    pending_cmt_async = false;
                } else {
                    vk_cmd_select(4);
                    let _ = vk_cmd_submit_async();
                    vk_cmd_select(1);
                    let _ = vk_cmd_submit_async();
                    pending_cmt_async = true;
                    pending_df2_async = false;
                }
                let dt14 = ((clock_ns() - t_c0) as f64) / 1.0e6;
                gpu_ms = gpu_ms + dt14; t_s4_ms = t_s4_ms + dt14;
            } else if df.ok && is_cuda_rt {
                let t_c0 = clock_ns();
                vk_upload_u32(b8_n_acc, [n_acc as u32]);
                vk_upload_u32(df.b_dyn_inj, [old_pos, n_acc as u32]);
                vk_cmd_select(4);
                let _ = vk_cmd_submit_async();
                vk_cmd_select(1);
                let _ = vk_cmd_submit_async();
                pending_cmt_async = true;
                let dt14 = ((clock_ns() - t_c0) as f64) / 1.0e6;
                gpu_ms = gpu_ms + dt14; t_s4_ms = t_s4_ms + dt14;
                qdf2_sync_ctx_vocab(df, ver_toks[0..n_acc], false);
            } else {
                vk_upload_u32(b8_n_acc, [n_acc as u32]);
                vk_cmd_select(4);
                let dt4 = (vk_cmd_resubmit_timed() as f64) / 1.0e6;
                gpu_ms = gpu_ms + dt4; t_s4_ms = t_s4_ms + dt4;
                if df.ok {
                    vk_upload_u32(df.b_dyn_inj, [old_pos, n_acc as u32]);
                    vk_cmd_select(1);
                    let dt1 = (vk_cmd_resubmit_timed() as f64) / 1.0e6;
                    gpu_ms = gpu_ms + dt1; t_s1_ms = t_s1_ms + dt1;
                } else if mtp.ok {
                // Exact KV catch-up on accepted target residuals 0..n_acc-2, then copy target residual n_acc-1 into b_r_in!
                for t in 0..(n_acc - 1) {
                    vk_upload_u32(mtp.b_copy_row, [t as u32]);
                    vk_cmd_select(104);
                    let dtc = (vk_cmd_resubmit_timed() as f64) / 1.0e6;
                    bsl_embed_lookup_single(emb_tbl, ver_toks[t], mtp_emb, 0, f16_lut);
                    vk_upload_f32(mtp.b_emb_in, mtp_emb);
                    vk_upload_u32(mtp.b_pos, [old_pos + (t as u32), old_pos + (t as u32) + 1]);
                    vk_cmd_select(101);
                    let dtk = (vk_cmd_resubmit_timed() as f64) / 1.0e6;
                    gpu_ms = gpu_ms + dtc + dtk; t_s1_ms = t_s1_ms + dtc + dtk;
                }
                vk_upload_u32(mtp.b_copy_row, [(n_acc - 1) as u32]);
                vk_cmd_select(104);
                let dtl = (vk_cmd_resubmit_timed() as f64) / 1.0e6;
                gpu_ms = gpu_ms + dtl; t_s1_ms = t_s1_ms + dtl;
                qmtp_sync_ctx_vocab(mtp, ver_toks[0..n_acc], false);
            }
            }

            // Adaptive VRAM Hot-Expert Swapping (Top-K sorted by exp_hits descending!):
            // On CUDA (use_fp4_db), runs zero-bounce, zero-CPU full-duplex 2-stream DMA ring (~58 us/swap)
            // completely overlapped with Slot 4 (commit) + Slot 1 (df2_inj) + Slot 2 (df2_draft)!
            let t_cw0 = clock_ns();
            if goose_is_apple() == 0 && !done {
            vk_download_u32(b8_all_top, all_top_h);
            let can_ring_sw: bool = use_fp4_db && free_h_n >= 64;
            var swap_list_h: u32[256] = [0; 256];
            var ring_pairs: u32[320] = [0; 320];
            var rec_b: u32[64] = [0; 64];
            var rec_s: u32[64] = [0; 64];
            var step_swaps: i64 = 0;
            let ep = spec_steps as u32;
            let do_swap = can_ring_sw || spec_steps <= 3 || (spec_steps & 1) == 0;
            let swap_cap: i64 = if can_ring_sw { if spec_steps <= 4 { 64 } else { 16 } } else if spec_steps <= 4 { 64 } else { 32 };
            let per_layer_cap: i64 = if spec_steps <= 4 { 8 } else { 3 };
            var cold_cands: i64[>..] = [];
            for l in 0..L {
                let lbase = l * 64;
                for j in 0..64 {
                    let eid = all_top_h[lbase + j] as i64;
                    if eid >= 256 { continue; }
                    let le = l * 256 + eid;
                    exp_hits[le] = exp_hits[le] + 1.0;
                    let bank = ((slot_map[le] >> 16) as i64);
                    if bank >= 4 {
                        total_cold_misses = total_cold_misses + 1;
                        if do_swap && swap_epoch[le] != ep {
                            swap_epoch[le] = ep;
                            if spec_steps <= 3 || exp_hits[le] >= 2.0 {
                                cold_cands.push(le);
                            }
                        }
                    }
                }
            }
            if do_swap && vram_cnt > 0 && cold_cands.len > 0 {
                if cold_cands.len > 1 { bsl_sort_desc_by_hits(cold_cands, exp_hits, cold_cands.len); }
                var layer_sw: i64[40] = [0; 40];
                for ci in 0..cold_cands.len {
                    if step_swaps >= swap_cap { break; }
                    let le = cold_cands[ci];
                    let l = le / 256;
                    if layer_sw[l] >= per_layer_cap { continue; }
                    let sm = slot_map[le];
                    var vic = evict_cur;
                    var best_h: f32 = 1.0e30;
                    for p in 0..256 {
                        let idx = (evict_cur + p) % vram_cnt;
                        let ole = vram_owner[idx];
                        if ole < 0 || swap_epoch[ole] == ep { continue; }
                        let h = exp_hits[ole];
                        if h < best_h { best_h = h; vic = idx; if h < 0.3 { break; } }
                    }
                    evict_cur = (vic + 1) % vram_cnt;
                    let ole = vram_owner[vic];
                    if ole >= 0 && swap_epoch[ole] != ep && exp_hits[le] >= best_h * 1.2 + 0.5 {
                        let old_sm = slot_map[ole];
                        if can_ring_sw {
                            free_h_n = free_h_n - 1;
                            let fb: u32 = free_h_bank[free_h_n];
                            let fs: u32 = free_h_slot[free_h_n];
                            ring_pairs[step_swaps * 5 + 0] = old_sm & 65535;
                            ring_pairs[step_swaps * 5 + 1] = sm >> 16;
                            ring_pairs[step_swaps * 5 + 2] = sm & 65535;
                            ring_pairs[step_swaps * 5 + 3] = fb;
                            ring_pairs[step_swaps * 5 + 4] = fs;
                            rec_b[step_swaps] = sm >> 16;
                            rec_s[step_swaps] = sm & 65535;
                            slot_map[le] = old_sm;
                            slot_map[ole] = (fb << 16) | fs;
                        } else {
                            swap_list_h[step_swaps * 4 + 0] = old_sm >> 16;
                            swap_list_h[step_swaps * 4 + 1] = old_sm & 65535;
                            swap_list_h[step_swaps * 4 + 2] = sm >> 16;
                            swap_list_h[step_swaps * 4 + 3] = sm & 65535;
                            slot_map[le] = old_sm;
                            slot_map[ole] = sm;
                        }
                        if use_b8_hybrid {
                            let h_bank = (sm >> 16) as i64;
                            let h_idx = (if h_bank == 4 { 0 } else { host_bank_cap }) + ((sm & 65535) as i64);
                            let ole_off = exp_off + bf.exp_layers[ole / 256].offset + (ole % 256) * blob_bytes;
                            let _ = goose_file_pread(fd, ole_off, raw_tmp);
                            let hbase = h_idx * blob_u32;
                            for w in 0..blob_u32 { host_exp[hbase + w] = rd_u32(raw_tmp, w * 4) as u32; }
                        }
                        vram_owner[vic] = le;
                        swap_epoch[ole] = ep;
                        layer_sw[l] = layer_sw[l] + 1;
                        step_swaps = step_swaps + 1;
                        total_vram_swaps = total_vram_swaps + 1;
                    }
                }
            }
            if step_swaps > 0 {
                let t_sw0 = clock_ns();
                if can_ring_sw {
                    let _ = vk_dma_swap_ring(b_exp0, b_exp4, b_exp5, ring_pairs, step_swaps, blob_bytes);
                    for s in 0..step_swaps {
                        free_h_bank[free_h_n] = rec_b[s];
                        free_h_slot[free_h_n] = rec_s[s];
                        free_h_n = free_h_n + 1;
                    }
                    let dt6 = ((clock_ns() - t_sw0) as f64) / 1.0e6;
                    gpu_ms = gpu_ms + dt6; t_s6_ms = t_s6_ms + dt6;
                    if pending_df2_async || pending_cmt_async {
                        pending_slot_map_dirty = true;
                    } else {
                        vk_upload_u32(b_slot_map, slot_map);
                    }
                } else {
                    vk_upload_u32(b_swap_list, swap_list_h);
                    vk_upload_u32(b_swap_n, [step_swaps as u32]);
                    vk_cmd_select(6);
                    let dt6 = (vk_cmd_resubmit_timed() as f64) / 1.0e6;
                    pending_cmt_async = false;
                    pending_df2_async = false;
                    gpu_ms = gpu_ms + dt6; t_s6_ms = t_s6_ms + dt6;
                    vk_upload_u32(b_slot_map, slot_map);
                }
            }
            if (spec_steps & 3) == 0 {
                for i in 0..(L * 256) { exp_hits[i] = exp_hits[i] * 0.85; }
            }
            }
            t_cswp_ms = t_cswp_ms + ((clock_ns() - t_cw0) as f64) / 1.0e6;
        }
        if pending_cmt_async || pending_df2_async { let _ = vk_cmd_wait(); }
        gpu_stop_if_failed(false);
    } else {
        for step in 1..n_gen {
            if srv_hit_eos || (serve_port > 0 && !srv.stream_alive) { break; }
            bsl_embed_lookup(emb_tbl, next_tok, hc_init, f16_lut);
            bsl_ple_lookup_f32(fd, ple_file_off, ple_mmap, hist, hist.len, next_tok, ple_raw, ple_f32, f16_lut, ple_ckey, ple_cval);
            vk_upload_f32(b_res_hc, hc_init);
            vk_upload_f32(b_ple_in, ple_f32);
            vk_upload_u32(b_pos_buf, [pos, pos + 1]);
            vk_cmd_select(bsl_b1_slot(pos, use_ix));
            gpu_ms = gpu_ms + ((vk_cmd_resubmit_timed() as f64) / 1.0e6);
            vk_download_u32(b_out_tok, out_tok_box);
            gpu_stop_if_failed(false);
            hist.push(next_tok);
            next_tok = out_tok_box[0];
            gen_toks.push(next_tok);
            if next_tok == 248046 || next_tok == 248044 { srv_hit_eos = true; break; }
            if serve_port > 0 {
                srv_piece.resize(0, 0);
                bsl_append_token(vocab_raw, tok_off, tok_len, next_tok, srv_piece);
                if !srv_emit_piece(srv_ctx, srv, "content", srv_piece) { break; }
            }
            pos = pos + 1;
        }
    }
    let wall_ms = ((clock_ns() - t_d0) as f64) / 1.0e6;
    let n_out = gen_toks.len - 1;

    if serve_port > 0 {
        srv_finish_chat(eng, srv_ctx, srv, srv_hit_eos, prompt.len, gen_toks.len, n_out, pf_ms, wall_ms);
        let d_tps = if wall_ms > 0.001 { (n_out as f64) * 1000.0 / wall_ms } else { 0.0 };
        var log_line: u8[>..] = [];
        format(log_line, "[honk] POST /v1/chat/completions 200 | qwen4-35b-a3b prompt=", prompt.len, " tok (");
        srv_append_f2(log_line, pf_ms);
        format(log_line, " ms) | gen=", gen_toks.len, " tok (");
        srv_append_f2(log_line, wall_ms);
        format(log_line, " ms, ");
        srv_append_f2(log_line, d_tps);
        format(log_line, " tok/s)");
        print(log_line);
        continue;
    }

    print("");
    if df.ok       { print("llama.goose [Qwen4-35B-A3B NVFP4 .basalt + DFlash-2 B=8, Vulkan 1.4]:"); }
    else if mtp.ok { print("llama.goose [Qwen4-35B-A3B NVFP4 .basalt + MTP B=8, Vulkan 1.4]:"); }
    else           { print("llama.goose [Qwen4-35B-A3B NVFP4 .basalt, Vulkan 1.4, B=1]:"); }
    var out_txt: u8[>..] = [];
    for i in 0..gen_toks.len {
        let tk = gen_toks[i];
        if tk == 248046 || tk == 248044 { break; }
        bsl_append_token(vocab_raw, tok_off, tok_len, tk, out_txt);
    }
    print(out_txt);
    print("");
    if n_out > 0 && wall_ms > 0.0 {
        var stat: u8[>..] = [];
        if df.ok || mtp.ok {
            let dtag = if df.ok { "DFlash-2 B=8" } else { "MTP+Suffix B=8" };
            let s2tag = if df.ok { "df2=" } else { "mtp=" };
            format(stat, "GPU Speculative Decode (", n_out, " tok, ", dtag, ", avg_accept=",
                ((spec_acc as f64) / (spec_steps as f64)), ", steps=", spec_steps, ", suf=", suf_hits,
                ", w1=", win1_cnt, "/w2=", win2_cnt, "/w4=", win4_cnt, "/w8=", win8_cnt,
                ", cold_hits=", total_cold_misses, ", swaps=", total_vram_swaps, "): wall=", wall_ms, " ms (",
                (wall_ms / (n_out as f64)), " ms/tok, ", ((n_out as f64) * 1000.0 / wall_ms), " tok/s) | gpu=", gpu_ms,
                " ms [", s2tag, t_s2_ms, " ver=", t_s3_ms, " cmt=", t_s4_ms, " inj=", t_s1_ms, " swp=", t_s6_ms,
                "] cpu=[sel=", t_csel_ms, " emb=", t_cemb_ms, " swp=", t_cswp_ms, " dbw=", t_dbw_ms, " dbk=", t_dbk_ms, " dbe=", db_exps, "]");
        } else {
            format(stat, "GPU Decode (", n_out, " tok, B=1, 40L NVFP4 .basalt): wall=", wall_ms, " ms (",
                (wall_ms / (n_out as f64)), " ms/tok, ", ((n_out as f64) * 1000.0 / wall_ms), " tok/s) | gpu=", gpu_ms, " ms");
        }
        print(stat);
    }

    if do_profile {
        vk_cmd_select(5);
        if df.ok || mtp.ok {
            let is_cu12: bool = vk_cuda_cc() == 120 && cu_single_vram;
            let t_cnf = bsl_bench_pipe(pr8_cnf, 4, 8, 1, 16) * 40.0;
            let t_hd  = bsl_bench_pipe(pr8_hd, if is_cu12 { 16 } else { 256 }, if is_cu12 { 4 } else { 1 }, 1, 16) * 81.0;
            let t_hu  = bsl_bench_pipe(pr8_hu, if is_cu12 { 64 } else { 128 }, 1, 1, 16) * 81.0;
            let t_qkv = bsl_bench_pipe(pr8_qkv, if is_cu12 { 384 } else { 192 }, 1, 1, 16) * 30.0;
            let t_gdn = bsl_bench_pipe(pr8_gdn, 32, if is_cu12 { 8 } else { 4 }, 1, 16) * 30.0;
            let t_gnm = bsl_bench_pipe(pr8_gnm, 32, 8, 1, 16) * 30.0;
            let t_go  = bsl_bench_pipe(pr8_go, if is_cu12 { 128 } else { 512 }, 1, 1, 16) * 30.0;
            let t_aq  = bsl_bench_pipe(pr8_aq, if is_cu12 { 256 } else { 128 }, 1, 1, 16) * 10.0;
            let t_qa  = bsl_bench_pipe(pr8_qa, if is_cu12 { 2 } else { 16 }, 8, if is_cu12 { 16 } else { 1 }, 16) * 10.0;
            let t_ao  = bsl_bench_pipe(pr8_ao, if is_cu12 { 128 } else { 512 }, 1, 1, 16) * 10.0;
            let t_rt  = bsl_bench_pipe(pr8_rt, if is_cu12 { 16 } else { 256 }, if is_cu12 { 4 } else { 1 }, 1, 16) * 40.0;
            let t_shg = bsl_bench_pipe(pr8_shg, if is_cu12 { 16 } else { 32 }, 1, 1, 16) * 40.0;
            let t_mgu = bsl_bench_pipe(pr8_mgu, if is_cu12 { 8 } else { 64 }, 64, 1, 16) * 40.0;
            let t_mdn = bsl_bench_pipe(pr8_mdn, if is_cu12 { 32 } else { 64 }, 64, 1, 16) * 40.0;
            let t_mrd = bsl_bench_pipe(pr8_mred, 4, 8, 1, 16) * 40.0;
            let t_sd  = bsl_bench_pipe(pr8_sd, if is_cu12 { 256 } else { 512 }, 1, 1, 16) * 40.0;
            let t_lm  = bsl_bench_pipe(pr8_lm, (if is_cu12 { V / 32 } else { V / 64 }) as u32, 1, 1, 8);
            let t_ai  = bsl_bench_pipe(p8_layers[0].ai, 4, 8, 1, 16) * 80.0;
            let t_ba  = bsl_bench_pipe(p8_layers[0].p1, if is_cu12 { 4 } else { 16 }, 1, 1, 16) * 30.0;
            let t_sc  = bsl_bench_pipe(p8_layers[0].p2, if is_cu12 { 8 } else { 32 }, 8, 1, 16) * 30.0;
            let t_ak  = bsl_bench_pipe(p8_layers[3].p1, if is_cu12 { 64 } else { 128 }, 1, 1, 16) * 20.0;
            let t_kvw = bsl_bench_pipe(p8_layers[3].p3, 2, 8, 1, 16) * 10.0;
            let t_sg  = bsl_bench_pipe(p8_layers[39].sg, 1, 8, 1, 16) * 40.0;
            let t_rtp = bsl_bench_pipe(p8_layers[39].rt_plan, 1, 1, 1, 16) * 40.0;
            let t_qx  = if p8_qx >= 0 { bsl_bench_pipe(p8_qx, 32, 8, 1, 16) * 40.0 } else { 0.0 };
            let t_msm = if p8_msum >= 0 { bsl_bench_pipe(p8_msum, 8, 8, 1, 16) * 40.0 } else { 0.0 };
            var pmsg: u8[>..] = [];
            format(pmsg, "PROFILE B=8 (ms/step): cnf=", t_cnf, " hc_dn=", t_hd, " hc_up_mix=", t_hu,
                " | gdn_qkv=", t_qkv, " gdn_ver=", t_gdn, " gnm=", t_gnm, " gdn_out=", t_go,
                " | aq=", t_aq, " qa=", t_qa, " ao=", t_ao,
                " | rt=", t_rt, " sh_gu=", t_shg, " moe_gu=", t_mgu, " moe_dn=", t_mdn, " mred=", t_mrd, " sh_dn=", t_sd, " | lm=", t_lm);
            print(pmsg);
            var pmsg2: u8[>..] = [];
            format(pmsg2, "PROFILE B=8 EXTRA (ms/step): ai=", t_ai, " ba=", t_ba, " sc=", t_sc,
                " ak+av=", t_ak, " kvw=", t_kvw, " sg=", t_sg, " rtp=", t_rtp, " qx=", t_qx, " msum=", t_msm);
            print(pmsg2);
            if use_fp4_db {
                bsl_wake_gpu_p0(has_wake);
                let sl_ws: u32[4]  = [1, 2, 4, 8];
                var sl_ms: f64[4]  = [0.0; 4];
                var sl_ce: i64[4]  = [0; 4];
                for si in 0..4 {
                    vk_upload_u32(b_pos_buf, [pos, pos + sl_ws[si]]);
                    for rep in 0..5 {
                        let ts0 = clock_ns();
                        db_step_seq = db_step_seq + 1;
                        vk_upload_u32(b8_step_seq, [db_step_seq]);
                        vk_cmd_select(bsl_verify_slot(sl_ws[si] as i64, pos, use_ix));
                        let _ = vk_cmd_submit_async();
                        let ce = db_serve_step(L, db_step_seq as i64, 2048, 512, blob_u32, 147456, 294912, 442368, 0, ptr_db_ctrl, ptr_db_plan_u32, ptr_db_plan_w, ptr_cur_host, ptr_cpu_out, ptr_exp4, ptr_exp5);
                        let _ = vk_cmd_wait();
                        if rep >= 1 { sl_ms[si] = sl_ms[si] + ((clock_ns() - ts0) as f64) / 1.0e6; sl_ce[si] = ce; }
                    }
                    sl_ms[si] = sl_ms[si] * 0.25;
                }
                var smsg: u8[>..] = [];
                format(smsg, "PROFILE SLOTS P0 (ms): B=1:", sl_ms[0], "(ce=", sl_ce[0], ") B=2:", sl_ms[1], "(ce=", sl_ce[1], ") B=4:", sl_ms[2], "(ce=", sl_ce[2], ") B=8:", sl_ms[3], "(ce=", sl_ce[3], ")");
                print(smsg);
            }
            if has_b64 && pr64_qkv >= 0 {
                bsl_upload_pos_b512(b_pos_buf, b_pos_dn, b_pos_sp, 0, 512);
                bsl_wake_gpu_p0(has_wake);
                vk_cmd_select(97);
                let p_ad  = bsl_bench_pipe(pr64_ad, 8, 16, 1, 8) * 80.0;
                let p_ai  = bsl_bench_pipe(pr64_ai, 1, 512, 1, 8) * 80.0;
                let p_au  = bsl_bench_pipe(pr64_au, 64, 16, 1, 8) * 80.0;
                let p_qkv = bsl_bench_pipe(pr64_qkv, 192, 8, 1, 8) * 30.0;
                let p_gdn_p = bsl_bench_pipe(pr64_gdn_p, 32, 16, 1, 8) * 30.0;
                let p_gdn = bsl_bench_pipe(pr64_gdn, 32, 8, 1, 8) * 30.0;
                let p_gnm = bsl_bench_pipe(pr64_gnm, 32, 512, 1, 8) * 30.0;
                let p_go  = bsl_bench_pipe(pr64_go, 32, 8, 1, 8) * 30.0;
                let p_aq  = bsl_bench_pipe(pr64_aq, 128, 8, 1, 8) * 10.0;
                let p_qa  = bsl_bench_pipe(pr64_qa, 2, 256, 1, 8) * 10.0;
                let p_ao  = bsl_bench_pipe(pr64_ao, 32, 8, 1, 8) * 10.0;
                let p_cnf = bsl_bench_pipe(pr64_cnf, 1, 512, 1, 8) * 40.0;
                let p_cnn = bsl_bench_pipe(pr64_cnn, 1, 512, 1, 8) * 40.0;
                let p_rt  = bsl_bench_pipe(pr64_rt, 8, 16, 1, 8) * 40.0;
                let p_top = bsl_bench_pipe(pr64_top, 512, 1, 1, 8) * 40.0;
                let p_pln = (bsl_bench_pipe(pr64_cnt, 64, 1, 1, 8) + bsl_bench_pipe(pr64_plan, 64, 1, 1, 8)) * 40.0;
                let p_shg = bsl_bench_pipe(pr64_shg, 16, 8, 1, 8) * 40.0;
                let p_shd = bsl_bench_pipe(pr64_shd, 32, 8, 1, 8) * 40.0;
                let p_mgu = bsl_bench_pipe(pr64_mgu, 16, 384, 1, 8) * 40.0;
                let p_mdn = bsl_bench_pipe(pr64_mdn, 32, 384, 1, 8) * 40.0;
                var pmsg64: u8[>..] = [];
                format(pmsg64, "PROFILE B=512 (ms/chunk): ad=", p_ad, " ai=", p_ai, " au_mix=", p_au,
                    " | qkv=", p_qkv, " wyp=", p_gdn_p, " wyr=", p_gdn, " gnm=", p_gnm, " go=", p_go,
                    " | aq=", p_aq, " qa=", p_qa, " ao=", p_ao,
                    " | cnf=", p_cnf, " cnn=", p_cnn, " rt=", p_rt, " top=", p_top, " plan=", p_pln,
                    " shgu=", p_shg, " shd=", p_shd, " mgu=", p_mgu, " mdn=", p_mdn);
                print(pmsg64);
                if use_hybrid_pf && last_b64_nv >= 48 {
                    bsl_wake_gpu_p0(has_wake);
                    // 1. Measure raw PCIe 5.0 DMA bandwidth (up to 64 experts = 113.2 MB, barrier-free batch!)
                    let n_dma = if host_bank_cap < 64 { host_bank_cap } else { 64 };
                    vk_cmd_select(97);
                    vk_cmd_begin_reusable();
                    vk_cmd_transfer_barrier();
                    for ce in 0..n_dma {
                        let _ = vk_cmd_copy_buffer_raw(b_exp4, ce * blob_bytes, b_exp_dma, ce * blob_bytes, blob_bytes);
                    }
                    vk_cmd_transfer_barrier();
                    vk_cmd_end();
                    let _ = vk_cmd_resubmit_timed();
                    let dma_ms = vk_cmd_resubmit_timed() / 1.0e6;
                    let dma_gbps = ((n_dma as f64) * (blob_bytes as f64)) / (dma_ms * 1.0e6);
                    // 2. Measure warm-clock full 40-layer Async-DMA prefill (same prompt length!)
                    let w_nv = if last_b64_nv > 512 { 512 } else { last_b64_nv };
                    vk_upload_f32(b64_emb_host, emb_b64[0 .. w_nv * 2048]);
                    vk_upload_f32(b64_ple_host, ple_b64[0 .. w_nv * 2048]);
                    bsl_upload_pos_b512(b_pos_buf, b_pos_dn, b_pos_sp, 0, w_nv as u32);
                    let tw0 = clock_ns();
                    let w_ce, _, w_ok = bsl_run_hybrid_40l(
                        L, host_bank_cap, blob_bytes, b_exp4, b_exp5, b_exp_dma,
                        b64_cold_meta, b64_cold_info, b64_cold_ts,
                        b64_dma_smap0, b64_dma_eid0, b64_dma_cnt0, b64_dma_ts0, b64_dma_n0,
                        b64_dma_smap1, b64_dma_eid1, b64_dma_cnt1, b64_dma_ts1, b64_dma_n1,
                        p64_mgu_dma0, p64_mdn_dma0, p64_mgu_dma1, p64_mdn_dma1,
                        cold_meta_h, cold_info_h, cold_ts_h, dma_eid_h, dma_cnt_h, dma_ts_h, dma_smap_h
                    );
                    let warm_ms = ((clock_ns() - tw0) as f64) / 1.0e6;
                    if w_ok {
                        var wmsg: u8[>..] = [];
                        format(wmsg, "WARM BENCH: DMA ", n_dma, "x1.77MB=", dma_ms, " ms (", dma_gbps, " GB/s) | Warm ", w_nv, "-tok Prefill=", warm_ms, " ms (", ((w_nv as f64) * 1000.0 / warm_ms), " tok/s, cexps=", w_ce, ")");
                        print(wmsg);
                    }
                }
            }
        } else {
            let t_hd  = bsl_bench_pipe(pr_hd, 64, 1, 1, 16) * 81.0;
            let t_hu  = bsl_bench_pipe(pr_hu, 2048, 1, 1, 16) * 81.0;
            let t_qkv = bsl_bench_pipe(pr_qkv, 3072, 1, 1, 16) * 30.0;
            let t_gdn = bsl_bench_pipe(pr_gdn, 32, 1, 1, 16) * 30.0;
            let t_go  = bsl_bench_pipe(pr_go, 512, 1, 1, 16) * 30.0;
            let t_aq  = bsl_bench_pipe(pr_aq, 2048, 1, 1, 16) * 10.0;
            let t_qa  = bsl_bench_pipe(pr_qa, 16, 1, 1, 16) * 10.0;
            let t_ao  = bsl_bench_pipe(pr_ao, 512, 1, 1, 16) * 10.0;
            let t_rt  = bsl_bench_pipe(pr_rt, 64, 1, 1, 16) * 40.0;
            let t_mgu = bsl_bench_pipe(pr_mgu, 128, 8, 1, 16) * 40.0;
            let t_mdn = bsl_bench_pipe(pr_mdn, 512, 1, 1, 16) * 40.0;
            let t_sd  = bsl_bench_pipe(pr_sd, 512, 1, 1, 16) * 40.0;
            let t_lm  = bsl_bench_pipe(p_lm, ((V + 3) / 4) as u32, 1, 1, 8);
            var pmsg: u8[>..] = [];
            format(pmsg, "PROFILE (ms/tok): hc_dn=", t_hd, " hc_up=", t_hu,
                " | gdn_qkv=", t_qkv, " gdn_step=", t_gdn, " gdn_out=", t_go,
                " | att_q=", t_aq, " qsa=", t_qa, " att_o=", t_ao,
                " | rt=", t_rt, " moe_gu=", t_mgu, " moe_dn=", t_mdn, " sh_dn=", t_sd, " | lm=", t_lm);
            print(pmsg);
        }
    }
    break;
    }

    if df.sel_fd >= 0 { goose_file_close(df.sel_fd); }
    if ple_mmap != 0 { goose_file_munmap(ple_mmap, ple_map_bytes); }
    goose_file_close(fd);
    vk_shutdown();
    return 0;
}
