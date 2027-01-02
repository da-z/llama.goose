// llama.goose: Pure-Goose Vulkan 1.4 Backend for Inkling 2 Mini (.basalt v2 NVFP4).
//
// Architecture:
//   - 24 physical layers, 48 visits per token (prelude 0..5, 3x looped core 6..17, coda 18..23)
//   - Block AttnRes residual mixing (kMaxMix = 5) + 4 low-rank (r=64) loop controllers per core layer
//   - 20 SWA layers (window 1024) + 4 Full layers (5, 11, 17, 23) with dynamic 4-tap ShortConv
//   - 24 Q heads, 8 KV heads (GQA 3:1), d_h = 128, 16-dim relative bias (extent 1024), virtual sink, output gate
//   - 128 NVFP4 experts/layer, Top-8 sigmoid router with bias + softcapped SwiGLU (gate 4.0, up 25.0)
//   - 6-bank tiered expert pool (4 VRAM + 2 host-mapped) + single pre-recorded Vulkan command buffer (Slot 0)

import std;
import os;
import math;
import file_io;
import gpu_check;
import gguf;
import basalt_fmt;
import bpe_tok;
import basalt;
import server;
import honk from "da-z/honk@v0.4.1";
import vk_compute from "da-z/goose-gpu@v0.3.0";
import inkling2_shaders from "../gpu/inkling2";
import inkling2_ptx from "../gpu/inkling2_ptx";
import inkling2_b8_shaders from "../gpu/inkling2_b8";
import inkling2_b8_ptx from "../gpu/inkling2_b8_ptx";
import inkling2_fp4_ptx from "../gpu/inkling2_fp4_ptx";
import ink2_df2_shaders from "../gpu/ink2_df2";
import ink2_df2_ptx from "../gpu/ink2_df2_ptx";
import dflash2_shaders from "../gpu/dflash2";
import dflash2_ptx from "../gpu/dflash2_ptx";
import inkling2_hip from "../gpu/inkling2_hip";
import inkling2_b8_hip from "../gpu/inkling2_b8_hip";
import ink2_df2_hip from "../gpu/ink2_df2_hip";

fn ink2_pipe(vk_s: const u8[:], cu_s: const u8[:], hip_s: const u8[:], n_ro: i64, n_rw: i64) -> i64 {
    return vk_pipe_create(if vk_is_cuda() != 0 { cu_s } else if vk_is_hip() != 0 { hip_s } else { vk_s }, n_ro, n_rw);
}

fn ink2_u32_6(a: u32, b: u32, c: u32, d: u32, e: u32, f: u32) -> i64 {
    let vals: u32[6] = [a, b, c, d, e, f];
    let id = vk_buf_create(24);
    vk_upload_u32(id, vals);
    return id;
}

fn ink2_u32_7(a: u32, b: u32, c: u32, d: u32, e: u32, f: u32, g: u32) -> i64 {
    let vals: u32[7] = [a, b, c, d, e, f, g];
    let id = vk_buf_create(28);
    vk_upload_u32(id, vals);
    return id;
}

fn ink2_df2_tname(out: u8[>..]&, layer: i64, suffix: const u8[:]) {
    out.resize(0, 0);
    format(out, "dflash2.blk.", layer, ".", suffix);
}

fn ink2_u32_11(
    a0: u32, a1: u32, a2: u32, a3: u32, a4: u32, a5: u32,
    a6: u32, a7: u32, a8: u32, a9: u32, a10: u32
) -> i64 {
    let vals: u32[11] = [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10];
    let id = vk_buf_create(44);
    vk_upload_u32(id, vals);
    return id;
}

fn ink2_bf16_to_f32(b0: u8, b1: u8) -> f32 {
    let bits: u32 = ((b0 as u32) << 16) | ((b1 as u32) << 24);
    return f32_from_u32_bits(bits as i64);
}

fn ink2_match_bytes(hay: const u8[:], pos: i64, pat: const u8[:]) -> bool {
    if pos + pat.len > hay.len { return false; }
    for i in 0..pat.len {
        if hay[pos + i] != pat[i] { return false; }
    }
    return true;
}

fn ink2_find_sub(hay: const u8[:], start: i64, pat: const u8[:]) -> i64 {
    if pat.len <= 0 || start + pat.len > hay.len { return -1; }
    let lim = hay.len - pat.len;
    let first = pat[0];
    var i = start;
    while i <= lim {
        if hay[i] == first && ink2_match_bytes(hay, i, pat) { return i; }
        i = i + 1;
    }
    return -1;
}

fn ink2_parse_i64_after(raw: const u8[:], pos: i64, end_lim: i64, key: const u8[:]) -> i64 {
    var i = pos;
    let lim = if end_lim < raw.len { end_lim } else { raw.len };
    while i + key.len < lim {
        if raw[i] == key[0] && ink2_match_bytes(raw, i, key) {
            var k = i + key.len;
            while k < lim && (raw[k] == 32 || raw[k] == 58 || raw[k] == 9) { k = k + 1; }
            var v: i64 = 0;
            while k < lim && raw[k] >= 48 && raw[k] <= 57 {
                v = v * 10 + ((raw[k] - 48) as i64);
                k = k + 1;
            }
            return v;
        }
        i = i + 1;
    }
    return -1;
}

// Find tensor descriptor in `meta_raw` after `"tensors":`
fn ink2_find_tensor(
    meta_raw: const u8[:], tensors_pos: i64, name: const u8[:],
    out_off: i64&, out_bytes: i64&, out_tid: i64&
) -> bool {
    var pat: u8[>..] = [];
    pat.push(34);
    for i in 0..name.len { pat.push(name[i]); }
    pat.push(34);
    pat.push(58);
    var p = ink2_find_sub(meta_raw, tensors_pos, pat);
    if p < 0 {
        pat.resize(0, 0);
        pat.push(34);
        for i in 0..name.len { pat.push(name[i]); }
        pat.push(34);
        pat.push(32);
        pat.push(58);
        p = ink2_find_sub(meta_raw, tensors_pos, pat);
        if p < 0 { return false; }
    }
    var obj0 = p + pat.len;
    while obj0 < meta_raw.len && meta_raw[obj0] != 123 { obj0 = obj0 + 1; }
    var obj1 = obj0 + 1;
    while obj1 < meta_raw.len && meta_raw[obj1] != 125 { obj1 = obj1 + 1; }
    out_off = ink2_parse_i64_after(meta_raw, obj0, obj1, "\"offset\"");
    out_bytes = ink2_parse_i64_after(meta_raw, obj0, obj1, "\"bytes\"");
    out_tid = ink2_parse_i64_after(meta_raw, obj0, obj1, "\"type_id\"");
    return out_off >= 0 && out_bytes > 0;
}

fn ink2_tname(out: u8[>..]&, layer: i64, suffix: const u8[:]) {
    out.resize(0, 0);
    format(out, "blk.", layer, ".", suffix);
}

fn ink2_read_f32_into(fd: i64, gguf_base: i64, off: i64, dst: f32[:], dst_off: i64, count: i64) {
    var raw: u8[>..] = [];
    raw.resize(count * 4, 0);
    let _ = goose_file_pread(fd, gguf_base + off, raw);
    for i in 0..count {
        let b = i * 4;
        let bits: u32 = (raw[b] as u32) | ((raw[b + 1] as u32) << 8)
                      | ((raw[b + 2] as u32) << 16) | ((raw[b + 3] as u32) << 24);
        dst[dst_off + i] = f32_from_u32_bits(bits as i64);
    }
}

// Append raw GGML Q8_0 matrix [n_rows, K] (34 B per 32 weights) into aligned u32 data + packed 2xF16 scales.
fn ink2_append_q8(
    fd: i64, gguf_base: i64, off: i64, n_rows: i64, K: i64,
    w_q8: u32[>..]&, w_sc: u32[>..]&
) {
    let ng = K / 32;
    let row_bytes = ng * 34;
    let k4 = K / 4;
    let ng2 = ng / 2;
    var raw: u8[>..] = [];
    raw.resize(n_rows * row_bytes, 0);
    let _ = goose_file_pread(fd, gguf_base + off, raw);

    let q_base = w_q8.len;
    let s_base = w_sc.len;
    w_q8.resize(q_base + n_rows * k4, 0);
    w_sc.resize(s_base + n_rows * ng2, 0);

    for r in 0..n_rows {
        let rb = r * row_bytes;
        let qb = q_base + r * k4;
        let sb = s_base + r * ng2;
        for g in 0..ng {
            let gb = rb + g * 34;
            let d16: u32 = (raw[gb] as u32) | ((raw[gb + 1] as u32) << 8);
            if (g & 1) == 0 {
                w_sc[sb + (g >> 1)] = d16;
            } else {
                w_sc[sb + (g >> 1)] = w_sc[sb + (g >> 1)] | (d16 << 16);
            }
            for w in 0..8 {
                let wb = gb + 2 + w * 4;
                let pk: u32 = (raw[wb] as u32) | ((raw[wb + 1] as u32) << 8)
                            | ((raw[wb + 2] as u32) << 16) | ((raw[wb + 3] as u32) << 24);
                w_q8[qb + g * 8 + w] = pk;
            }
        }
    }
}

// Append BF16 matrix [n_elems] packed as 2xF16 u32 into w_f16.
fn ink2_append_bf16_as_f16(
    fd: i64, gguf_base: i64, off: i64, n_elems: i64,
    w_f16: u32[>..]&
) -> u32 {
    let base = w_f16.len as u32;
    let n_u32 = n_elems / 2;
    var raw: u8[>..] = [];
    raw.resize(n_elems * 2, 0);
    let _ = goose_file_pread(fd, gguf_base + off, raw);
    let old_len = w_f16.len;
    w_f16.resize(old_len + n_u32, 0);
    for i in 0..n_u32 {
        let b = i * 4;
        let f0 = ink2_bf16_to_f32(raw[b], raw[b + 1]);
        let f1 = ink2_bf16_to_f32(raw[b + 2], raw[b + 3]);
        w_f16[old_len + i] = bsl_f32_to_f16(f0) | (bsl_f32_to_f16(f1) << 16);
    }
    return base;
}

// Stream BF16 LM head [V, C] from file and quantize on-the-fly into Q8_0 (group-32 int8x4 + 2xF16 scales).
fn ink2_upload_lm_head_q8(fd: i64, gguf_base: i64, off: i64, V: i64, C: i64, out_b_q8: i64&, out_b_sc: i64&) {
    let ng = C / 32;
    let ng2 = ng / 2;
    let k4 = C / 4;
    let q_total = V * k4;
    let s_total = V * ng2;
    let b_q8 = vk_buf_create(q_total * 4);
    let b_sc = vk_buf_create(s_total * 4);

    let chunk_rows: i64 = 4096;
    var raw: u8[>..] = [];
    raw.resize(chunk_rows * C * 2, 0);
    var q_buf: u32[>..] = [];
    q_buf.resize(chunk_rows * k4, 0);
    var s_buf: u32[>..] = [];
    s_buf.resize(chunk_rows * ng2, 0);

    var r0: i64 = 0;
    while r0 < V {
        let nr = if r0 + chunk_rows <= V { chunk_rows } else { V - r0 };
        let rbytes = nr * C * 2;
        if raw.len != rbytes { raw.resize(rbytes, 0); }
        let _ = goose_file_pread(fd, gguf_base + off + r0 * C * 2, raw);
        let qn = nr * k4;
        let sn = nr * ng2;
        if q_buf.len != qn { q_buf.resize(qn, 0); }
        if s_buf.len != sn { s_buf.resize(sn, 0); }

        for r in 0..nr {
            let rb = r * C * 2;
            let qb = r * k4;
            let sb = r * ng2;
            for g in 0..ng {
                let gb = rb + g * 64;
                var vals: f32[32] = [0.0; 32];
                var amax: f32 = 0.0;
                for j in 0..32 {
                    let v = ink2_bf16_to_f32(raw[gb + j * 2], raw[gb + j * 2 + 1]);
                    vals[j] = v;
                    let av = if v < 0.0 { -v } else { v };
                    if av > amax { amax = av; }
                }
                let sc: f32 = amax / 127.0;
                let inv: f32 = if sc > 0.0 { 1.0 / sc } else { 0.0 };
                let s16 = bsl_f32_to_f16(sc);
                if (g & 1) == 0 {
                    s_buf[sb + (g >> 1)] = s16;
                } else {
                    s_buf[sb + (g >> 1)] = s_buf[sb + (g >> 1)] | (s16 << 16);
                }
                for w in 0..8 {
                    var pk: u32 = 0;
                    for lane in 0..4 {
                        let x = vals[w * 4 + lane] * inv;
                        var qi: i32 = if x >= 0.0 { (x + 0.5) as i32 } else { (x - 0.5) as i32 };
                        if qi > 127 { qi = 127; }
                        if qi < -127 { qi = -127; }
                        pk = pk | (((qi as u32) & 255) << ((lane as u32) * 8));
                    }
                    q_buf[qb + g * 8 + w] = pk;
                }
            }
        }
        vk_upload_u32_at(b_q8, r0 * k4 * 4, q_buf);
        vk_upload_u32_at(b_sc, r0 * ng2 * 4, s_buf);
        r0 = r0 + nr;
    }
    out_b_q8 = b_q8;
    out_b_sc = b_sc;
}

fn ink2_is_full_layer(l: i64) -> bool {
    return l == 5 || l == 11 || l == 17 || l == 23;
}

fn ink2_build_ue4m3_lut(out: f32[>..]&) {
    out.resize(256, 0.0);
    for b in 0..256 {
        let sgn: f32 = if (b & 128) != 0 { -1.0 } else { 1.0 };
        let exp: i64 = (b >> 3) & 15;
        let man: i64 = b & 7;
        var v: f32 = 0.0;
        if exp == 0 {
            v = ((man as f32) / 8.0) * 0.015625;
        } else if exp == 15 && man == 7 {
            v = 0.0;
        } else {
            var p2: f32 = 1.0;
            let e = exp - 7;
            if e >= 0 {
                for _ in 0..e { p2 = p2 * 2.0; }
            } else {
                for _ in 0..(-e) { p2 = p2 * 0.5; }
            }
            v = (1.0 + (man as f32) / 8.0) * p2;
        }
        out[b] = sgn * v;
    }
}

fn ink2_build_pair_lut(out: u32[>..]&) {
    let e2m1_x2: i32[16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
    out.resize(256, 0);
    for b in 0..256 {
        let lo = (e2m1_x2[b & 15] as u32) & 255;
        let hi = (e2m1_x2[(b >> 4) & 15] as u32) & 255;
        out[b] = lo | (hi << 8);
    }
}

fn ink2_embed_lookup_bf16(emb_bf16: const u8[:], tok: u32, C: i64, out: f32[:]) {
    let base = (tok as i64) * C * 2;
    if base < 0 || base + C * 2 > emb_bf16.len {
        for i in 0..C { out[i] = 0.0; }
        return;
    }
    for i in 0..C {
        out[i] = ink2_bf16_to_f32(emb_bf16[base + i * 2], emb_bf16[base + i * 2 + 1]);
    }
}

// A failed GPU step leaves the caches and expert slots unknown, so stop; a router then reports the worker's exit.
fn ink2_gpu_lost() -> i64 {
    print("llama.goose [inkling2]: a GPU step failed; stopping");
    vk_shutdown();
    return 1;
}

// Moves often used experts from RAM to VRAM between rounds. `heat` is a decayed count of visits that needed an expert.
root struct Ink2Placer {
    heat: f32[>..],
    seen: u32[>..],        // use counts at the last look
    free_bank: u32[>..],   // empty host slots
    free_slot: u32[>..],
    swaps: i64,
    ram_reads: i64,        // visits that read an expert over PCIe
    pending: bool          // copies are still running
}

// Starts up to `max_n` swaps and updates `slot_map`. The caller uploads the map and waits for the copies before the next
// verify. A swap costs about one PCIe read of an expert, so it must promise to save more than one.
fn ink2_place_experts(
    pl: Ink2Placer&, uses: const u32[:], slot_map: u32[:], bufs: const i64[:], blob_bytes: i64, max_n: i64
) -> bool {
    let n = uses.len;
    for i in 0..n {
        if (slot_map[i] >> 16) >= 4 { pl.ram_reads = pl.ram_reads + ((uses[i] - pl.seen[i]) as i64); }
        pl.heat[i] = pl.heat[i] * 0.98 + ((uses[i] - pl.seen[i]) as f32);
        pl.seen[i] = uses[i];
    }
    var pairs: u32[96] = [0; 96];
    var k: i64 = 0;
    while k < max_n && k < 16 && k < pl.free_bank.len {
        var hot: i64 = -1;
        var cool: i64 = -1;
        for i in 0..n {
            if (slot_map[i] >> 16) >= 4 {
                if hot < 0 || pl.heat[i] > pl.heat[hot] { hot = i; }
            } else if cool < 0 || pl.heat[i] < pl.heat[cool] { cool = i; }
        }
        if hot < 0 || cool < 0 || pl.heat[hot] < pl.heat[cool] + 1.5 { break; }
        let v = slot_map[cool];
        let h = slot_map[hot];
        let p = k * 6;
        pairs[p] = bufs[v >> 16] as u32; pairs[p + 1] = v & 65535;
        pairs[p + 2] = bufs[h >> 16] as u32; pairs[p + 3] = h & 65535;
        pairs[p + 4] = bufs[pl.free_bank[k]] as u32; pairs[p + 5] = pl.free_slot[k];
        slot_map[hot] = v;
        slot_map[cool] = (pl.free_bank[k] << 16) | pl.free_slot[k];
        pl.free_bank[k] = h >> 16;
        pl.free_slot[k] = h & 65535;
        k = k + 1;
    }
    if k == 0 { return true; }
    pl.swaps = pl.swaps + k;
    pl.pending = true;
    return vk_dma_swap_start(pairs, k, blob_bytes) == 0;
}

root struct Ink2Selector {
    ok: bool,
    V: i64,
    pred: u8[>..],   // BF16 [V, 256]
    succ: u8[>..],   // BF16 [V, 256]
    lut: f32[>..]    // BF16 bits -> f32
}

// Walks the block greedily: score = drafter logit + sum_r pred[prev][r] * gate[r] * succ[cand][r].
// `prob` is the chosen token's share among its position's 16 candidates, after the model's soft cap of 30.
fn ink2_select_path(
    sel: const Ink2Selector&, anchor: u32, top_val: const f32[:], top_idx: const u32[:], gate: const f32[:],
    cand: u32[:], prob: f32[:]
) {
    cand[0] = anchor;
    prob[0] = 1.0;
    var cond: f32[256] = [0.0; 256];
    var sc: f32[16] = [0.0; 16];
    var prev: i64 = anchor as i64;
    for p in 1..8 {
        for r in 0..256 {
            let q = (prev * 256 + r) * 2;
            cond[r] = if prev < sel.V { sel.lut[(sel.pred[q] as i64) | ((sel.pred[q + 1] as i64) << 8)] * gate[p * 256 + r] } else { 0.0 };
        }
        var best: i64 = 0;
        for k in 0..16 {
            let id = top_idx[p * 16 + k] as i64;
            var dot: f32 = 0.0;
            if id < sel.V {
                for r in 0..256 {
                    let q = (id * 256 + r) * 2;
                    dot = dot + cond[r] * sel.lut[(sel.succ[q] as i64) | ((sel.succ[q + 1] as i64) << 8)];
                }
            }
            sc[k] = top_val[p * 16 + k] + dot;
            if sc[k] > sc[best] { best = k; }
        }
        let top = tanh((sc[best] / 30.0) as f64) * 30.0;
        var sum: f64 = 0.0;
        for k in 0..16 { sum = sum + exp(tanh((sc[k] / 30.0) as f64) * 30.0 - top); }
        cand[p] = top_idx[p * 16 + best];
        prob[p] = (1.0 / sum) as f32;
        prev = cand[p] as i64;
    }
}

// Window width with the most expected tokens per unit of time.
fn ink2_pick_rows(prob: const f32[:], draft_ns: f64, ver_ns: const f64[:]) -> i64 {
    var best: i64 = 1;
    var keep: f64 = 1.0;
    var want: f64 = 1.0;
    var best_rate: f64 = 1.0 / (draft_ns + ver_ns[1]);
    for n in 2..9 {
        keep = keep * (prob[n - 1] as f64);
        want = want + keep;
        let rate = want / (draft_ns + ver_ns[n]);
        if rate > best_rate { best_rate = rate; best = n; }
    }
    return best;
}

fn run_inkling2_gpu(
    model_path: const u8[:], user_prompt: const u8[:], has_prompt: bool,
    n_gen_in: i64, max_seq_in: i64, use_dflash_req: bool, do_profile: bool, serve_port: i64, route_prior: f32,
    prof_path: const u8[:], has_prof: bool
) -> i64 {
    let t_start = clock_ns();
    let fd = goose_file_open(model_path);
    if fd < 0 { print("llama.goose [inkling2]: failed to open model file"); return 1; }
    var bf = BasaltFile {
        version: 0, n_sections: 0, file_bytes: 0, part: 0, extra_parts: 0,
        hdr: [], sections: [], exp_layers: [], n_expert: 128, meta_raw: []
    };
    if !basalt_open_parse(fd, bf) {
        print("llama.goose [inkling2]: invalid BASALTMF header");
        goose_file_close(fd);
        return 1;
    }

    let si_gguf = basalt_find_section(bf, "gguf");
    let si_exp  = basalt_find_section(bf, "experts");
    let si_voc  = basalt_find_section(bf, "tokenizer/vocab.json");
    if si_gguf < 0 || si_exp < 0 || si_voc < 0 {
        print("llama.goose [inkling2]: missing required sections (gguf, experts, tokenizer/vocab.json)");
        goose_file_close(fd);
        return 1;
    }
    let gguf_base = bf.sections[si_gguf].offset;
    let exp_base  = bf.sections[si_exp].offset;

    let tensors_pos = ink2_find_sub(bf.meta_raw, 0, "\"tensors\"");
    if tensors_pos < 0 {
        print("llama.goose [inkling2]: missing tensors table in meta");
        goose_file_close(fd);
        return 1;
    }

    let L: i64 = 24;
    let C: i64 = 2304;
    let V: i64 = 200058;
    let max_seq: i64 = if max_seq_in > 0 { max_seq_in } else { 8192 };

    // Verify all 24 expert layers are NVFP4 (type 40)
    if bf.exp_layers.len < L {
        print("llama.goose [inkling2]: incomplete experts.layout");
        goose_file_close(fd);
        return 1;
    }
    for l in 0..L {
        if bf.exp_layers[l].gu_type != 40 || bf.exp_layers[l].d_type != 40 {
            var em: u8[>..] = [];
            format(em, "llama.goose [inkling2]: layer ", l, " uses gu_type=", bf.exp_layers[l].gu_type, " (only NVFP4 type 40 is currently supported)");
            print(em);
            goose_file_close(fd);
            return 1;
        }
    }

    // Load tokenizer
    var vocab_raw: u8[>..] = [];
    vocab_raw.resize(bf.sections[si_voc].bytes, 0);
    let _ = goose_file_pread(fd, bf.sections[si_voc].offset, vocab_raw);
    var tok_off: i64[>..] = [];
    var tok_len: i64[>..] = [];
    bsl_parse_vocab_json(vocab_raw, V, tok_off, tok_len);
    var bpe = BpeTok {
        split: BPE_SPLIT_O200K, bytes: [], off: [], len: [], special: [], max_special: 0, id_ht: [],
        mrg_key: [], mrg_rank: [], mrg_id: []
    };
    if !bsl_load_tokenizer(fd, bf, vocab_raw, tok_off, tok_len, bpe) {
        print("llama.goose [inkling2]: missing or unreadable tokenizer sections (merges.txt, token_type.json)");
        goose_file_close(fd);
        return 1;
    }

    if vk_init_cuda() != 0 {
        print("llama.goose [inkling2]: no usable GPU backend");
        goose_file_close(fd);
        return 1;
    }
    vk_print_device();

    // 1. Load BF16 token_embd.weight into host RAM (921 MB)
    var t_off: i64 = 0; var t_bytes: i64 = 0; var t_tid: i64 = 0;
    if !ink2_find_tensor(bf.meta_raw, tensors_pos, "token_embd.weight", t_off, t_bytes, t_tid) {
        print("llama.goose [inkling2]: missing token_embd.weight");
        goose_file_close(fd);
        return 1;
    }
    var emb_bf16: u8[>..] = [];
    emb_bf16.resize(V * C * 2, 0);
    let _ = goose_file_pread(fd, gguf_base + t_off, emb_bf16);

    // 2. Pack Norms, Queries, Convs, Clips, Rel_tbl, Router, Bias into compact F32 GPU buffers
    //    Norms layout (slot index * 2304):
    //      0: token_embd_norm
    //      1: output_norm
    //      2 + l*4 + 0: attn_norm (SWA) or attn_q_inp_norm (Full)
    //      2 + l*4 + 1: attn_k_inp_norm (Full) or copy of attn_norm
    //      2 + l*4 + 2: attn_v_inp_norm (Full) or copy of attn_norm
    //      2 + l*4 + 3: ffn_norm
    let n_norm_slots: i64 = 2 + L * 4;
    var norms_cpu: f32[>..] = [];
    norms_cpu.resize(n_norm_slots * C, 0.0);
    let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, "token_embd_norm.weight", t_off, t_bytes, t_tid);
    ink2_read_f32_into(fd, gguf_base, t_off, norms_cpu, 0, C);
    let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, "output_norm.weight", t_off, t_bytes, t_tid);
    ink2_read_f32_into(fd, gguf_base, t_off, norms_cpu, C, C);

    //    Queries layout (slot index * 2304):
    //      0: output_res_query
    //      1 + l*3 + 0..2: attn_res_query (1 vec for SWA, 3 vecs for Full; slot 0 unused on blk.0)
    //      1 + 72 + l: ffn_res_query
    //      1 + 96 + (l-6)*4 + 0..3: loop_msg_query (for l in 6..17)
    let q_ffn_base: i64 = 1 + L * 3;
    let q_loop_base: i64 = q_ffn_base + L;
    let n_query_slots: i64 = q_loop_base + 12 * 4;
    var queries_cpu: f32[>..] = [];
    queries_cpu.resize(n_query_slots * C, 0.0);
    let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, "output_res_query.weight", t_off, t_bytes, t_tid);
    ink2_read_f32_into(fd, gguf_base, t_off, queries_cpu, 0, C);

    var k_conv_cpu: f32[>..] = []; k_conv_cpu.resize(L * 1024 * 4, 0.0);
    var v_conv_cpu: f32[>..] = []; v_conv_cpu.resize(L * 1024 * 4, 0.0);
    var q_clip_cpu: f32[>..] = []; q_clip_cpu.resize(L * 24 * 128, 0.0);
    var r_clip_cpu: f32[>..] = []; r_clip_cpu.resize(L * 24 * 16, 0.0);
    var rel_tbl_cpu: f32[>..] = []; rel_tbl_cpu.resize(L * 16 * 1024, 0.0);
    var att_pc_cpu: f32[>..] = []; att_pc_cpu.resize(L * C * 4, 0.0);
    var ffn_pc_cpu: f32[>..] = []; ffn_pc_cpu.resize(L * C * 4, 0.0);
    var router_cpu: f32[>..] = []; router_cpu.resize(L * 128 * C, 0.0);
    var bias_cpu: f32[>..] = []; bias_cpu.resize(L * 128, 0.0);

    // Packed Q8_0 attention projections + Packed F16 loop controllers
    var att_q8: u32[>..] = [];
    var att_sc: u32[>..] = [];
    var ctrl_f16: u32[>..] = [];

    // Per-layer offsets into att_q8/att_sc: [q_w, q_s, k_w, k_s, v_w, v_s, o_w, o_s]
    var l_qw: u32[24] = [0; 24]; var l_qs: u32[24] = [0; 24];
    var l_kw: u32[24] = [0; 24]; var l_ks: u32[24] = [0; 24];
    var l_vw: u32[24] = [0; 24]; var l_vs: u32[24] = [0; 24];
    var l_ow: u32[24] = [0; 24]; var l_os: u32[24] = [0; 24];
    // Per-core-layer (12) x 4 controllers (q, k, v, ffn) x 3 mats (down, gain, forget)
    var c_down: u32[48] = [0; 48];
    var c_gain: u32[48] = [0; 48];
    var c_fget: u32[48] = [0; 48];

    var tnm: u8[>..] = [];
    for l in 0..L {
        let full = ink2_is_full_layer(l);
        // Norms
        let nb = 2 + l * 4;
        if full {
            ink2_tname(tnm, l, "attn_q_inp_norm.weight");
            let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
            ink2_read_f32_into(fd, gguf_base, t_off, norms_cpu, (nb + 0) * C, C);
            ink2_tname(tnm, l, "attn_k_inp_norm.weight");
            let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
            ink2_read_f32_into(fd, gguf_base, t_off, norms_cpu, (nb + 1) * C, C);
            ink2_tname(tnm, l, "attn_v_inp_norm.weight");
            let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
            ink2_read_f32_into(fd, gguf_base, t_off, norms_cpu, (nb + 2) * C, C);
        } else {
            ink2_tname(tnm, l, "attn_norm.weight");
            let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
            ink2_read_f32_into(fd, gguf_base, t_off, norms_cpu, (nb + 0) * C, C);
            for i in 0..C {
                norms_cpu[(nb + 1) * C + i] = norms_cpu[(nb + 0) * C + i];
                norms_cpu[(nb + 2) * C + i] = norms_cpu[(nb + 0) * C + i];
            }
        }
        ink2_tname(tnm, l, "ffn_norm.weight");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_read_f32_into(fd, gguf_base, t_off, norms_cpu, (nb + 3) * C, C);

        // Queries
        if l > 0 {
            ink2_tname(tnm, l, "attn_res_query.weight");
            let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
            ink2_read_f32_into(fd, gguf_base, t_off, queries_cpu, (1 + l * 3) * C, if full { 3 * C } else { C });
        }
        ink2_tname(tnm, l, "ffn_res_query.weight");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_read_f32_into(fd, gguf_base, t_off, queries_cpu, (q_ffn_base + l) * C, C);

        // Convs, Clips, Rel_tbl, Post_convs, Router, Bias
        ink2_tname(tnm, l, "attn_k_conv.weight");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_read_f32_into(fd, gguf_base, t_off, k_conv_cpu, l * 1024 * 4, 1024 * 4);
        ink2_tname(tnm, l, "attn_v_conv.weight");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_read_f32_into(fd, gguf_base, t_off, v_conv_cpu, l * 1024 * 4, 1024 * 4);
        ink2_tname(tnm, l, "attn_q_clip.weight");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_read_f32_into(fd, gguf_base, t_off, q_clip_cpu, l * 3072, 3072);
        ink2_tname(tnm, l, "attn_rel_clip.weight");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_read_f32_into(fd, gguf_base, t_off, r_clip_cpu, l * 384, 384);
        ink2_tname(tnm, l, "attn_rel_bias.weight");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_read_f32_into(fd, gguf_base, t_off, rel_tbl_cpu, l * 16384, 16384);
        ink2_tname(tnm, l, "attn_post_conv.weight");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_read_f32_into(fd, gguf_base, t_off, att_pc_cpu, l * C * 4, C * 4);
        ink2_tname(tnm, l, "ffn_post_conv.weight");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_read_f32_into(fd, gguf_base, t_off, ffn_pc_cpu, l * C * 4, C * 4);
        ink2_tname(tnm, l, "ffn_gate_inp.weight");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_read_f32_into(fd, gguf_base, t_off, router_cpu, l * 128 * C, 128 * C);
        ink2_tname(tnm, l, "exp_probs_b.bias");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_read_f32_into(fd, gguf_base, t_off, bias_cpu, l * 128, 128);

        // Q8_0 projections: Q(3072) + Gate(3072) + Rel(384) + Sink(24) = 6552 rows contiguous!
        l_qw[l] = att_q8.len as u32; l_qs[l] = att_sc.len as u32;
        ink2_tname(tnm, l, "attn_q.weight");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_append_q8(fd, gguf_base, t_off, 3072, C, att_q8, att_sc);
        ink2_tname(tnm, l, "attn_gate.weight");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_append_q8(fd, gguf_base, t_off, 3072, C, att_q8, att_sc);
        ink2_tname(tnm, l, "attn_rel.weight");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_append_q8(fd, gguf_base, t_off, 384, C, att_q8, att_sc);
        ink2_tname(tnm, l, "attn_sink.weight");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_append_q8(fd, gguf_base, t_off, 24, C, att_q8, att_sc);

        // K(1024) [+ Ktaps(32) if full]
        l_kw[l] = att_q8.len as u32; l_ks[l] = att_sc.len as u32;
        ink2_tname(tnm, l, "attn_k.weight");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_append_q8(fd, gguf_base, t_off, 1024, C, att_q8, att_sc);
        if full {
            ink2_tname(tnm, l, "attn_k_conv_proj.weight");
            let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
            ink2_append_q8(fd, gguf_base, t_off, 32, C, att_q8, att_sc);
        }

        // V(1024) [+ Vtaps(32) if full]
        l_vw[l] = att_q8.len as u32; l_vs[l] = att_sc.len as u32;
        ink2_tname(tnm, l, "attn_v.weight");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_append_q8(fd, gguf_base, t_off, 1024, C, att_q8, att_sc);
        if full {
            ink2_tname(tnm, l, "attn_v_conv_proj.weight");
            let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
            ink2_append_q8(fd, gguf_base, t_off, 32, C, att_q8, att_sc);
        }

        // Output projection O(2304 x 3072)
        l_ow[l] = att_q8.len as u32; l_os[l] = att_sc.len as u32;
        ink2_tname(tnm, l, "attn_output.weight");
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
        ink2_append_q8(fd, gguf_base, t_off, C, 3072, att_q8, att_sc);

        // Core layers 6..17: loop_msg_query + 4 loop controllers
        if l >= 6 && l < 18 {
            let cl = l - 6;
            ink2_tname(tnm, l, "loop_msg_query.weight");
            let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
            ink2_read_f32_into(fd, gguf_base, t_off, queries_cpu, (q_loop_base + cl * 4) * C, 4 * C);

            for s in 0..4 {
                let ci = cl * 4 + s;
                if s == 0 {
                    ink2_tname(tnm, l, "loop_q_ctrl_down.weight");
                    let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
                    c_down[ci] = ink2_append_bf16_as_f16(fd, gguf_base, t_off, 64 * 4608, ctrl_f16);
                    ink2_tname(tnm, l, "loop_q_ctrl_gain.weight");
                    let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
                    c_gain[ci] = ink2_append_bf16_as_f16(fd, gguf_base, t_off, C * 64, ctrl_f16);
                    ink2_tname(tnm, l, "loop_q_ctrl_forget.weight");
                    let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
                    c_fget[ci] = ink2_append_bf16_as_f16(fd, gguf_base, t_off, C * 64, ctrl_f16);
                } else if s == 1 {
                    ink2_tname(tnm, l, "loop_k_ctrl_down.weight");
                    let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
                    c_down[ci] = ink2_append_bf16_as_f16(fd, gguf_base, t_off, 64 * 4608, ctrl_f16);
                    ink2_tname(tnm, l, "loop_k_ctrl_gain.weight");
                    let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
                    c_gain[ci] = ink2_append_bf16_as_f16(fd, gguf_base, t_off, C * 64, ctrl_f16);
                    ink2_tname(tnm, l, "loop_k_ctrl_forget.weight");
                    let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
                    c_fget[ci] = ink2_append_bf16_as_f16(fd, gguf_base, t_off, C * 64, ctrl_f16);
                } else if s == 2 {
                    ink2_tname(tnm, l, "loop_v_ctrl_down.weight");
                    let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
                    c_down[ci] = ink2_append_bf16_as_f16(fd, gguf_base, t_off, 64 * 4608, ctrl_f16);
                    ink2_tname(tnm, l, "loop_v_ctrl_gain.weight");
                    let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
                    c_gain[ci] = ink2_append_bf16_as_f16(fd, gguf_base, t_off, C * 64, ctrl_f16);
                    ink2_tname(tnm, l, "loop_v_ctrl_forget.weight");
                    let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
                    c_fget[ci] = ink2_append_bf16_as_f16(fd, gguf_base, t_off, C * 64, ctrl_f16);
                } else {
                    ink2_tname(tnm, l, "loop_ffn_ctrl_down.weight");
                    let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
                    c_down[ci] = ink2_append_bf16_as_f16(fd, gguf_base, t_off, 64 * 4608, ctrl_f16);
                    ink2_tname(tnm, l, "loop_ffn_ctrl_gain.weight");
                    let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
                    c_gain[ci] = ink2_append_bf16_as_f16(fd, gguf_base, t_off, C * 64, ctrl_f16);
                    ink2_tname(tnm, l, "loop_ffn_ctrl_forget.weight");
                    let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
                    c_fget[ci] = ink2_append_bf16_as_f16(fd, gguf_base, t_off, C * 64, ctrl_f16);
                }
            }
        }
    }

    // Upload dense GPU buffers
    let b_norms   = vk_buf_create(norms_cpu.len * 4);   vk_upload_f32(b_norms, norms_cpu);
    let b_queries = vk_buf_create(queries_cpu.len * 4); vk_upload_f32(b_queries, queries_cpu);
    let b_k_conv  = vk_buf_create(k_conv_cpu.len * 4);  vk_upload_f32(b_k_conv, k_conv_cpu);
    let b_v_conv  = vk_buf_create(v_conv_cpu.len * 4);  vk_upload_f32(b_v_conv, v_conv_cpu);
    let b_q_clip  = vk_buf_create(q_clip_cpu.len * 4);  vk_upload_f32(b_q_clip, q_clip_cpu);
    let b_r_clip  = vk_buf_create(r_clip_cpu.len * 4);  vk_upload_f32(b_r_clip, r_clip_cpu);
    let b_rel_tbl = vk_buf_create(rel_tbl_cpu.len * 4); vk_upload_f32(b_rel_tbl, rel_tbl_cpu);
    let b_att_pc  = vk_buf_create(att_pc_cpu.len * 4);  vk_upload_f32(b_att_pc, att_pc_cpu);
    let b_ffn_pc  = vk_buf_create(ffn_pc_cpu.len * 4);  vk_upload_f32(b_ffn_pc, ffn_pc_cpu);
    let b_router  = vk_buf_create(router_cpu.len * 4);  vk_upload_f32(b_router, router_cpu);
    let b_bias    = vk_buf_create(bias_cpu.len * 4);    vk_upload_f32(b_bias, bias_cpu);
    let b_att_q8  = vk_buf_create(att_q8.len * 4);      vk_upload_u32(b_att_q8, att_q8);
    let b_att_sc  = vk_buf_create(att_sc.len * 4);      vk_upload_u32(b_att_sc, att_sc);
    let b_ctrl_f16 = vk_buf_create(ctrl_f16.len * 4);   vk_upload_u32(b_ctrl_f16, ctrl_f16);

    // 3. Stream BF16 LM head -> Q8_0 (489 MB VRAM)
    var b_lm_q8: i64 = -1;
    var b_lm_sc: i64 = -1;
    let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, "output.weight", t_off, t_bytes, t_tid);
    ink2_upload_lm_head_q8(fd, gguf_base, t_off, V, C, b_lm_q8, b_lm_sc);

    // 4. Allocate KV-cache (packed 2xF16: 40 SWA visits * 1032 + 8 Full visits * max_seq) & 16-slot Conv rings
    var visit_layer: i64[48] = [0; 48];
    var visit_pass: i64[48] = [0; 48];
    var vi: i64 = 0;
    for l in 0..6 { visit_layer[vi] = l; visit_pass[vi] = 0; vi = vi + 1; }
    for p in 0..3 {
        for l in 6..18 { visit_layer[vi] = l; visit_pass[vi] = p; vi = vi + 1; }
    }
    for l in 18..24 { visit_layer[vi] = l; visit_pass[vi] = 0; vi = vi + 1; }

    var visit_kv_base: u32[48] = [0; 48];
    var visit_kv_cap: u32[48] = [0; 48];
    var kv_u32_cursor: i64 = 0;
    for v in 0..48 {
        // A window writes 8 rows before any of them attends, so the 1,024-cell sliding ring needs 7 spare cells.
        let cap = if ink2_is_full_layer(visit_layer[v]) { max_seq } else { 1032 };
        visit_kv_base[v] = kv_u32_cursor as u32;
        visit_kv_cap[v] = cap as u32;
        kv_u32_cursor = kv_u32_cursor + cap * 8 * 64;
    }
    let b_k_cache = vk_buf_create(kv_u32_cursor * 4);
    let b_v_cache = vk_buf_create(kv_u32_cursor * 4);
    let b_k_ring  = vk_buf_create(48 * 16 * 1024 * 4);
    let b_v_ring  = vk_buf_create(48 * 16 * 1024 * 4);
    let b_a_ring  = vk_buf_create(48 * 16 * C * 4);
    let b_f_ring  = vk_buf_create(48 * 16 * C * 4);

    // Check for embedded 5-layer DFlash-2 drafter
    let has_df2 = ink2_find_tensor(bf.meta_raw, tensors_pos, "dflash2.fc.weight", t_off, t_bytes, t_tid);
    let use_df2 = has_df2;
    let _ = use_dflash_req;

    // 4b. Load embedded DFlash-2 weights if present (~462 MB VRAM total)
    var b_df2_q8: i64 = -1; var b_df2_sc: i64 = -1;
    var b_df2_norms: i64 = -1; var b_df2_base: i64 = -1;
    var b_df2_qnorm: i64 = -1; var b_df2_knorm: i64 = -1;
    var b_df2_mask: i64 = -1;
    var b_df2_k_cache: i64 = -1; var b_df2_v_cache: i64 = -1;
    var df2_fc_w: u32 = 0; var df2_fc_s: u32 = 0;
    var df2_ca_w: u32[5] = [0; 5]; var df2_ca_s: u32[5] = [0; 5];
    var df2_cf_w: u32[5] = [0; 5]; var df2_cf_s: u32[5] = [0; 5];
    var df2_q_w:  u32[5] = [0; 5]; var df2_q_s:  u32[5] = [0; 5];
    var df2_k_w:  u32[5] = [0; 5]; var df2_k_s:  u32[5] = [0; 5];
    var df2_v_w:  u32[5] = [0; 5]; var df2_v_s:  u32[5] = [0; 5];
    var df2_o_w:  u32[5] = [0; 5]; var df2_o_s:  u32[5] = [0; 5];
    var df2_g_w:  u32[5] = [0; 5]; var df2_g_s:  u32[5] = [0; 5];
    var df2_u_w:  u32[5] = [0; 5]; var df2_u_s:  u32[5] = [0; 5];
    var df2_d_w:  u32[5] = [0; 5]; var df2_d_s:  u32[5] = [0; 5];

    if use_df2 {
        var df_q8: u32[>..] = [];
        var df_sc: u32[>..] = [];
        // Norms layout (12 * 2304): 0=hidden_norm, 1=final_norm, 2+l*2+0=attn_norm, 2+l*2+1=post_attention_norm
        var df_norms: f32[>..] = []; df_norms.resize(12 * C, 0.0);
        var df_base: f32[>..] = [];  df_base.resize(10 * 4 * C, 0.0);
        var df_qn: f32[>..] = [];    df_qn.resize(5 * 128, 0.0);
        var df_kn: f32[>..] = [];    df_kn.resize(5 * 128, 0.0);

        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, "dflash2.fc.weight", t_off, t_bytes, t_tid);
        df2_fc_w = df_q8.len as u32; df2_fc_s = df_sc.len as u32;
        ink2_append_q8(fd, gguf_base, t_off, C, 9216, df_q8, df_sc);

        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, "dflash2.hidden_norm.weight", t_off, t_bytes, t_tid);
        ink2_read_f32_into(fd, gguf_base, t_off, df_norms, 0, C);
        let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, "dflash2.norm.weight", t_off, t_bytes, t_tid);
        ink2_read_f32_into(fd, gguf_base, t_off, df_norms, C, C);

        for dl in 0..5 {
            ink2_df2_tname(tnm, dl, "attn_norm.weight");
            let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
            ink2_read_f32_into(fd, gguf_base, t_off, df_norms, (2 + dl * 2 + 0) * C, C);
            ink2_df2_tname(tnm, dl, "post_attention_norm.weight");
            let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
            ink2_read_f32_into(fd, gguf_base, t_off, df_norms, (2 + dl * 2 + 1) * C, C);
            ink2_df2_tname(tnm, dl, "attn_q_norm.weight");
            let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
            ink2_read_f32_into(fd, gguf_base, t_off, df_qn, dl * 128, 128);
            ink2_df2_tname(tnm, dl, "attn_k_norm.weight");
            let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
            ink2_read_f32_into(fd, gguf_base, t_off, df_kn, dl * 128, 128);
            ink2_df2_tname(tnm, dl, "attn_conv.base");
            let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
            ink2_read_f32_into(fd, gguf_base, t_off, df_base, (dl * 2 + 0) * 4 * C, 4 * C);
            ink2_df2_tname(tnm, dl, "ffn_conv.base");
            let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
            ink2_read_f32_into(fd, gguf_base, t_off, df_base, (dl * 2 + 1) * 4 * C, 4 * C);

            ink2_df2_tname(tnm, dl, "attn_conv.weight");
            let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
            df2_ca_w[dl] = df_q8.len as u32; df2_ca_s[dl] = df_sc.len as u32;
            ink2_append_q8(fd, gguf_base, t_off, 576, C, df_q8, df_sc);

            ink2_df2_tname(tnm, dl, "ffn_conv.weight");
            let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
            df2_cf_w[dl] = df_q8.len as u32; df2_cf_s[dl] = df_sc.len as u32;
            ink2_append_q8(fd, gguf_base, t_off, 576, C, df_q8, df_sc);

            ink2_df2_tname(tnm, dl, "attn_q.weight");
            let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
            df2_q_w[dl] = df_q8.len as u32; df2_q_s[dl] = df_sc.len as u32;
            ink2_append_q8(fd, gguf_base, t_off, 4096, C, df_q8, df_sc);

            ink2_df2_tname(tnm, dl, "attn_k.weight");
            let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
            df2_k_w[dl] = df_q8.len as u32; df2_k_s[dl] = df_sc.len as u32;
            ink2_append_q8(fd, gguf_base, t_off, 1024, C, df_q8, df_sc);

            ink2_df2_tname(tnm, dl, "attn_v.weight");
            let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
            df2_v_w[dl] = df_q8.len as u32; df2_v_s[dl] = df_sc.len as u32;
            ink2_append_q8(fd, gguf_base, t_off, 1024, C, df_q8, df_sc);

            ink2_df2_tname(tnm, dl, "attn_output.weight");
            let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
            df2_o_w[dl] = df_q8.len as u32; df2_o_s[dl] = df_sc.len as u32;
            ink2_append_q8(fd, gguf_base, t_off, C, 4096, df_q8, df_sc);

            ink2_df2_tname(tnm, dl, "ffn_gate.weight");
            let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
            df2_g_w[dl] = df_q8.len as u32; df2_g_s[dl] = df_sc.len as u32;
            ink2_append_q8(fd, gguf_base, t_off, 6912, C, df_q8, df_sc);

            ink2_df2_tname(tnm, dl, "ffn_up.weight");
            let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
            df2_u_w[dl] = df_q8.len as u32; df2_u_s[dl] = df_sc.len as u32;
            ink2_append_q8(fd, gguf_base, t_off, 6912, C, df_q8, df_sc);

            ink2_df2_tname(tnm, dl, "ffn_down.weight");
            let _ = ink2_find_tensor(bf.meta_raw, tensors_pos, tnm, t_off, t_bytes, t_tid);
            df2_d_w[dl] = df_q8.len as u32; df2_d_s[dl] = df_sc.len as u32;
            ink2_append_q8(fd, gguf_base, t_off, C, 6912, df_q8, df_sc);
        }

        b_df2_q8    = vk_buf_create(df_q8.len * 4);    vk_upload_u32(b_df2_q8, df_q8);
        b_df2_sc    = vk_buf_create(df_sc.len * 4);    vk_upload_u32(b_df2_sc, df_sc);
        b_df2_norms = vk_buf_create(df_norms.len * 4); vk_upload_f32(b_df2_norms, df_norms);
        b_df2_base  = vk_buf_create(df_base.len * 4);  vk_upload_f32(b_df2_base, df_base);
        b_df2_qnorm = vk_buf_create(df_qn.len * 4);    vk_upload_f32(b_df2_qnorm, df_qn);
        b_df2_knorm = vk_buf_create(df_kn.len * 4);    vk_upload_f32(b_df2_knorm, df_kn);
        b_df2_k_cache = vk_buf_create(5 * 2048 * 8 * 64 * 4);
        b_df2_v_cache = vk_buf_create(5 * 2048 * 8 * 64 * 4);

        // Precompute rmsnorm(embed(200056), token_embd_norm, 1e-6) on CPU for mask token
        var mask_v: f32[>..] = []; mask_v.resize(C, 0.0);
        ink2_embed_lookup_bf16(emb_bf16, 200056, C, mask_v);
        var mss: f64 = 0.0;
        for i in 0..C { mss = mss + (mask_v[i] as f64) * (mask_v[i] as f64); }
        let minv: f32 = (1.0 / sqrt(mss / (C as f64) + 1.0e-6)) as f32;
        for i in 0..C { mask_v[i] = mask_v[i] * minv * norms_cpu[i]; }
        b_df2_mask = vk_buf_create(C * 4);
        vk_upload_f32(b_df2_mask, mask_v);
    }

    // 5. 6-Bank Tiered NVFP4 Expert Pool (3,072 experts * 4,478,992 B = 13.76 GB)
    //    VRAM holds the most used experts according to the usage profile. Without a profile, core layers 6..17
    //    (visited 3x per token) go first and the remaining slots are spread evenly over the other layers.
    let blob_bytes: i64 = 4478992;
    let total_exp: i64 = L * 128; // 3072
    let pc_base: i64 = if max_seq <= 8192 { 120 } else if max_seq <= 16384 { 108 } else if max_seq <= 32768 { 96 } else { 48 };
    let pc_hot_per_layer: i64 = if use_df2 { pc_base - 8 } else { pc_base }; // exact per-layer count -> n_hot divisible by 12 & 4 (zero bank overflow!)
    let n_hot: i64 = 12 * 128 + 12 * pc_hot_per_layer; // e.g. 2592 VRAM experts (11.1 GiB) + 2.3 GiB dense/KV/DF2 = 13.4 GiB (zero spill on 16 GB!)
    let vram_per_bank: i64 = n_hot / 4;
    let cold_total: i64 = total_exp - n_hot;
    // CUDA keeps 8 empty host slots per host bank, so experts can trade places between RAM and VRAM while the GPU works.
    let can_swap = use_df2 && vk_is_cuda() != 0 && cold_total > 0;
    let n_spare: i64 = if can_swap { 8 } else { 0 };
    let host_b4: i64 = (cold_total + 1) / 2;
    let host_b5: i64 = cold_total - host_b4;

    var bank_bufs: i64[6] = [-1; 6];
    for b in 0..4 { bank_bufs[b] = vk_buf_create(vram_per_bank * blob_bytes); }
    bank_bufs[4] = vk_buf_create_host(if host_b4 > 0 { (host_b4 + n_spare) * blob_bytes } else { 4096 });
    bank_bufs[5] = vk_buf_create_host(if host_b5 > 0 { (host_b5 + n_spare) * blob_bytes } else { 4096 });

    if vk_failed() != 0 {
        var em: u8[>..] = [];
        format(em, "llama.goose [inkling2]: not enough free GPU memory or RAM (", (n_hot * blob_bytes) / 1048576, " MiB of GPU memory for experts alone). Close other GPU programs or lower --max-seq.");
        print(em);
        goose_file_close(fd); vk_shutdown(); return 1;
    }

    var slot_map: u32[>..] = [];
    slot_map.resize(total_exp, 0);
    let blob_u32: i64 = blob_bytes / 4;
    var exp_tmp: u8[>..] = [];
    exp_tmp.resize(blob_bytes, 0);
    var exp_u32: u32[>..] = [];
    exp_u32.resize(blob_u32, 0);
    var bank_cur: i64[6] = [0; 6];
    var hot_assigned: i64 = 0;
    var cold_assigned: i64 = 0;

    // Profile: 20-byte header, then `(eid << 16) | layer` u32s, most used first.
    var prof_hot: u8[>..] = []; prof_hot.resize(total_exp, 0);
    var prof_ok = false;
    let pfd = goose_open_profile(model_path, if has_prof { prof_path } else { "" }, "inkling2-24x128.prof");
    if pfd >= 0 {
        var pbuf: u8[>..] = []; pbuf.resize(20 + total_exp * 4, 0);
        let got = goose_file_pread(pfd, 0, pbuf);
        goose_file_close(pfd);
        var marked: i64 = 0;
        if got == pbuf.len && rd_u32(pbuf, 4) == L && rd_u32(pbuf, 8) == 128 {
            for rank in 0..total_exp {
                let pv = rd_u32(pbuf, 20 + rank * 4);
                let lyr = pv & 65535;
                let eid = pv >> 16;
                if marked < n_hot && lyr < L && eid < 128 && prof_hot[lyr * 128 + eid] == 0 {
                    prof_hot[lyr * 128 + eid] = 1;
                    marked = marked + 1;
                }
            }
        }
        prof_ok = marked == n_hot;
        if !prof_ok { print("llama.goose [inkling2]: ignoring an expert profile that does not match this model"); }
    }

    for l in 0..L {
        let loff = exp_base + bf.exp_layers[l].offset;
        let is_core = (l >= 6 && l < 18);
        for e in 0..128 {
            let gid = l * 128 + e;
            let go_vram = if prof_ok { prof_hot[gid] != 0 } else { (is_core || e < pc_hot_per_layer) && hot_assigned < n_hot };
            var bk: i64 = 0;
            if go_vram {
                bk = hot_assigned / vram_per_bank;
                if bk > 3 { bk = 3; }
                hot_assigned = hot_assigned + 1;
            } else {
                bk = if cold_assigned < host_b4 { 4 } else { 5 };
                cold_assigned = cold_assigned + 1;
            }
            let lslot = bank_cur[bk];
            bank_cur[bk] = lslot + 1;
            slot_map[gid] = ((bk as u32) << 16) | (lslot as u32);
            let _ = goose_file_pread(fd, loff + e * blob_bytes, exp_tmp);
            for w in 0..blob_u32 { exp_u32[w] = rd_u32(exp_tmp, w * 4) as u32; }
            vk_upload_u32_at(bank_bufs[bk], lslot * blob_bytes, exp_u32);
        }
    }
    goose_file_close(fd);

    let b_slot_map = vk_buf_create(total_exp * 4);
    vk_upload_u32(b_slot_map, slot_map);
    var ue4m3_cpu: f32[>..] = [];
    ink2_build_ue4m3_lut(ue4m3_cpu);
    let b_ue4m3 = vk_buf_create(256 * 4);
    vk_upload_f32(b_ue4m3, ue4m3_cpu);
    var pair_cpu: u32[>..] = [];
    ink2_build_pair_lut(pair_cpu);
    let b_pair_lut = vk_buf_create(256 * 4);
    vk_upload_u32(b_pair_lut, pair_cpu);

    if use_df2 {
        // Candidate selector: re-ranks each position's 16 best tokens given the token drafted before it.
        // The top-16 kernels have no HIP build, so HIP keeps the plain argmax drafts.
        var sel = Ink2Selector { ok: false, V: V, pred: [], succ: [], lut: [] };
        var sel_w: u32[>..] = [];
        if vk_is_hip() == 0 && ink2_find_tensor(bf.meta_raw, tensors_pos, "dflash2.selector.hidden.weight", t_off, t_bytes, t_tid) && t_bytes == 256 * C * 2 {
            let sfd = goose_file_open(model_path);
            let _ = ink2_append_bf16_as_f16(sfd, gguf_base, t_off, 256 * C, sel_w);
            sel.pred.resize(V * 512, 0);
            sel.succ.resize(V * 512, 0);
            sel.ok = ink2_find_tensor(bf.meta_raw, tensors_pos, "dflash2.selector.pred", t_off, t_bytes, t_tid) && t_bytes == V * 512
                && goose_file_pread(sfd, gguf_base + t_off, sel.pred) == V * 512
                && ink2_find_tensor(bf.meta_raw, tensors_pos, "dflash2.selector.succ", t_off, t_bytes, t_tid) && t_bytes == V * 512
                && goose_file_pread(sfd, gguf_base + t_off, sel.succ) == V * 512;
            goose_file_close(sfd);
            sel.lut.resize(65536, 0.0);
            for u in 0..65536 { sel.lut[u] = ink2_bf16_to_f32((u & 255) as u8, (u >> 8) as u8); }
        }

        // ====================================================================
        // Batched B=8 Target Verify (Slot 1) + Embedded 5-Layer DFlash-2 (Slots 2 & 3)
        // ====================================================================
        let b8_emb_in     = vk_buf_create(8 * C * 4);
        let b8_pos        = vk_buf_create(8); // [pos0, rows]
        let b8_full_chunks: i64 = if max_seq > 33 * 128 { (max_seq + 127) / 128 } else { 33 };
        let b8_att_part   = vk_buf_create(8 * 24 * b8_full_chunks * 132 * 4);
        // Relative bias by distance, so one distance is one 64-byte read
        var rel_by_dist: f32[>..] = []; rel_by_dist.resize(L * 1024 * 16, 0.0);
        for l in 0..L { for r in 0..16 { for d in 0..1024 {
            rel_by_dist[(l * 1024 + d) * 16 + r] = rel_tbl_cpu[(l * 16 + r) * 1024 + d];
        } } }
        let b_rel_by_dist = vk_buf_create(rel_by_dist.len * 4);
        vk_upload_f32(b_rel_by_dist, rel_by_dist);
        let b8_states     = vk_buf_create(9 * 8 * C * 4);
        let b8_loop_msgs  = vk_buf_create(48 * 8 * C * 4);
        let b8_mix        = vk_buf_create(3 * 8 * C * 4);
        let b8_xq         = vk_buf_create(3 * 8 * C * 4);
        let b8_xq_q8      = vk_buf_create(3 * 8 * (C / 4) * 4);
        let b8_xq_d       = vk_buf_create(3 * 8 * (C / 16) * 4);
        var b8_ctrl_pair: i64[3] = [-1; 3];
        var b8_ctrl_z:    i64[3] = [-1; 3];
        var b8_ctrl_gain: i64[3] = [-1; 3];
        var b8_ctrl_fget: i64[3] = [-1; 3];
        for cs in 0..3 {
            b8_ctrl_pair[cs] = vk_buf_create(8 * 4608 * 4);
            b8_ctrl_z[cs]    = vk_buf_create(8 * 64 * 4);
            b8_ctrl_gain[cs] = vk_buf_create(8 * C * 4);
            b8_ctrl_fget[cs] = vk_buf_create(8 * C * 4);
        }
        let b8_y_proj     = vk_buf_create(8 * 8664 * 4);
        let b8_q_out      = vk_buf_create(8 * 3072 * 4);
        let b8_r_out      = vk_buf_create(8 * 384 * 4);
        let b8_sink_out   = vk_buf_create(8 * 24 * 4);
        let b8_att_q8     = vk_buf_create(8 * (3072 / 4) * 4);
        let b8_att_d      = vk_buf_create(8 * (3072 / 16) * 4);
        let b8_o_out      = vk_buf_create(8 * C * 4);
        let b8_ffn_in     = vk_buf_create(8 * C * 4);
        let b8_ffn_q8     = vk_buf_create(8 * (C / 4) * 4);
        let b8_ffn_d      = vk_buf_create(8 * (C / 16) * 4);
        let b8_rt_sc      = vk_buf_create(8 * 128 * 4);
        let b8_rt_bs      = vk_buf_create(8 * 128 * 4);
        let b8_top_ids    = vk_buf_create(8 * 8 * 4);
        let b8_top_w      = vk_buf_create(8 * 8 * 4);
        let b8_uniq_n     = vk_buf_create(4);
        let b8_uniq_eid   = vk_buf_create(64 * 4);
        let b8_uniq_cnt   = vk_buf_create(64 * 4);
        let b8_uniq_bk    = vk_buf_create(64 * 8 * 4);
        let b8_moe_mid    = vk_buf_create(8 * 8 * 1152 * 4);
        let b8_moe_gu_out = vk_buf_create(2 * 64 * 1152 * 4);
        let b8_mid_q8     = vk_buf_create(8 * 8 * (1152 / 4) * 4);
        let b8_mid_d      = vk_buf_create(8 * 8 * (1152 / 16) * 4);
        let b8_ffn_f16    = vk_buf_create(8 * 288 * 16);
        let b8_mid_f16    = vk_buf_create(64 * 144 * 16);
        let b8_dn_part    = vk_buf_create(64 * C * 4);
        let b8_taps       = vk_buf_create(8 * 9216 * 4);
        let b8_taps_q8    = vk_buf_create(8 * (9216 / 4) * 4);
        let b8_taps_d     = vk_buf_create(8 * (9216 / 16) * 4);
        let b8_logits     = vk_buf_create(8 * V * 4);
        let b8_pval       = vk_buf_create(8 * 64 * 4);
        let b8_pidx       = vk_buf_create(8 * 64 * 4);
        let b8_out_tok    = vk_buf_create(8 * 4);

        // DFlash-2 runtime scratch buffers
        let df_pos        = vk_buf_create(8); // [pos0, n_acc]
        let df_anchor_emb = vk_buf_create(C * 4);
        let df_ctx_raw    = vk_buf_create(8 * C * 4);
        let df_x          = vk_buf_create(8 * C * 4);
        let df_xn         = vk_buf_create(8 * C * 4);
        let df_z          = vk_buf_create(8 * C * 4);
        let df_dyn        = vk_buf_create(8 * 576 * 4);
        let df_x_q8       = vk_buf_create(8 * (C / 4) * 4);
        let df_x_d        = vk_buf_create(8 * (C / 16) * 4);
        let df_q          = vk_buf_create(8 * 4096 * 4);
        let df_qr         = vk_buf_create(8 * 4096 * 4);
        let df_k          = vk_buf_create(8 * 1024 * 4);
        let df_att_part   = vk_buf_create(8 * 32 * 32 * 132 * 4);
        let df_v          = vk_buf_create(8 * 1024 * 4);
        let df_att        = vk_buf_create(8 * 4096 * 4);
        let df_att_q8     = vk_buf_create(8 * (4096 / 4) * 4);
        let df_att_d      = vk_buf_create(8 * (4096 / 16) * 4);
        let df_o          = vk_buf_create(8 * C * 4);
        let df_gate       = vk_buf_create(8 * 6912 * 4);
        let df_up         = vk_buf_create(8 * 6912 * 4);
        let df_mid        = vk_buf_create(8 * 6912 * 4);
        let df_mid_q8     = vk_buf_create(8 * (6912 / 4) * 4);
        let df_mid_d      = vk_buf_create(8 * (6912 / 16) * 4);

        // Reusable B=8 Q8_1 quantizer pipelines (ink2_quant_q8_16 handles arbitrary flat K!)
        let c8_qx1 = bsl_u32_4(8 * 2304, 0, 0, 0);
        let p8_qx1 = ink2_pipe(SHADER_INK2_QUANT_Q8_16, SHADER_INK2_QUANT_Q8_16_PTX, SHADER_INK2_QUANT_Q8_16_HIP, 2, 2);
        vk_pipe_bind(p8_qx1, [b8_xq, c8_qx1], [b8_xq_q8, b8_xq_d]);

        let c8_qx3 = bsl_u32_4(24 * 2304, 0, 0, 0);
        let p8_qx3 = ink2_pipe(SHADER_INK2_QUANT_Q8_16, SHADER_INK2_QUANT_Q8_16_PTX, SHADER_INK2_QUANT_Q8_16_HIP, 2, 2);
        vk_pipe_bind(p8_qx3, [b8_xq, c8_qx3], [b8_xq_q8, b8_xq_d]);


        let c8_qfn = bsl_u32_4(8 * 2304, 0, 0, 0);
        let p8_qfn = ink2_pipe(SHADER_INK2_QUANT_Q8_16, SHADER_INK2_QUANT_Q8_16_PTX, SHADER_INK2_QUANT_Q8_16_HIP, 2, 2);
        vk_pipe_bind(p8_qfn, [b8_ffn_in, c8_qfn], [b8_ffn_q8, b8_ffn_d]);

        let c8_qmd = bsl_u32_4(64 * 1152, 0, 0, 0);
        let p8_qmd = ink2_pipe(SHADER_INK2_QUANT_Q8_16, SHADER_INK2_QUANT_Q8_16_PTX, SHADER_INK2_QUANT_Q8_16_HIP, 2, 2);
        vk_pipe_bind(p8_qmd, [b8_moe_mid, c8_qmd], [b8_mid_q8, b8_mid_d]);

        let use_fp4_cu = vk_cuda_cc() == 120; // the PTX target sm_120a loads on no other version
        var p8_pf16: i64 = -1;
        var p8_pmf16: i64 = -1;
        if use_fp4_cu {
            p8_pf16 = vk_pipe_create(SHADER_INK2_PACK_F16_B8_PTX, 1, 1);
            vk_pipe_bind(p8_pf16, [b8_ffn_in], [b8_ffn_f16]);
            p8_pmf16 = vk_pipe_create(SHADER_INK2_PACK_MID_F16_B8_PTX, 1, 1);
            vk_pipe_bind(p8_pmf16, [b8_moe_gu_out], [b8_mid_f16]);
        }

        // Pre-create per-layer B=8 MoE & Q8 projection pipelines (reused across loop passes!)
        var p8_router: i64[24] = [-1; 24];
        var p8_moe_gu: i64[24] = [-1; 24];
        var p8_moe_dn: i64[24] = [-1; 24];
        var p8_pq_l:   i64[24] = [-1; 24];
        var p8_po_l:   i64[24] = [-1; 24];
        var p8_pk_p0:  i64[24] = [-1; 24];
        var p8_pv_p0:  i64[24] = [-1; 24];
        var p8_pk_pm:  i64[12] = [-1; 12];
        var p8_pv_pm:  i64[12] = [-1; 12];

        let p8_rt_sel = ink2_pipe(SHADER_INK2_ROUTER_SELECT_B8, SHADER_INK2_ROUTER_SELECT_B8_PTX, SHADER_INK2_ROUTER_SELECT_B8_HIP, 2, 2);
        vk_pipe_bind(p8_rt_sel, [b8_rt_sc, b8_rt_bs], [b8_top_ids, b8_top_w]);

        let b8_uses = vk_buf_create(total_exp * 4);
        var uses_now: u32[>..] = []; uses_now.resize(total_exp, 0);
        vk_upload_u32(b8_uses, uses_now);
        var p8_moe_plan: i64[24] = [-1; 24];
        for l in 0..L {
            p8_moe_plan[l] = ink2_pipe(SHADER_INK2_MOE_PLAN_B8, SHADER_INK2_MOE_PLAN_B8_PTX, SHADER_INK2_MOE_PLAN_B8_HIP, 3, 5);
            vk_pipe_bind(p8_moe_plan[l], [b8_top_ids, b8_pos, bsl_u32_1(l as u32)], [b8_uniq_n, b8_uniq_eid, b8_uniq_cnt, b8_uniq_bk, b8_uses]);
        }


        for l in 0..L {
            let full = ink2_is_full_layer(l);
            let kv_rows: u32 = if full { 1056 } else { 1024 };
            let rt_cfg = vk_buf_create(8);
            vk_upload_u32_at(rt_cfg, 0, [l as u32]);
            vk_upload_f32_at(rt_cfg, 4, [route_prior]);
            p8_router[l] = ink2_pipe(SHADER_INK2_ROUTER_SCORES_B8, SHADER_INK2_ROUTER_SCORES_B8_PTX, SHADER_INK2_ROUTER_SCORES_B8_HIP, 5, 2);
            vk_pipe_bind(p8_router[l], [b8_ffn_in, b_router, b_bias, b_slot_map, rt_cfg], [b8_rt_sc, b8_rt_bs]);
            if use_fp4_cu {
                p8_moe_gu[l] = vk_pipe_create(SHADER_INK2_MOE_FP4_GU_B8_PTX, 13, 1);
                vk_pipe_bind(p8_moe_gu[l], [b8_ffn_f16, b8_uniq_n, b8_uniq_eid, b8_uniq_cnt, b8_uniq_bk, b_slot_map, bank_bufs[0], bank_bufs[1], bank_bufs[2], bank_bufs[3], bank_bufs[4], bank_bufs[5], rt_cfg], [b8_moe_gu_out]);
                p8_moe_dn[l] = vk_pipe_create(SHADER_INK2_MOE_FP4_DN_B8_PTX, 14, 1);
                vk_pipe_bind(p8_moe_dn[l], [b8_mid_f16, b8_top_w, b8_uniq_n, b8_uniq_eid, b8_uniq_cnt, b8_uniq_bk, b_slot_map, bank_bufs[0], bank_bufs[1], bank_bufs[2], bank_bufs[3], bank_bufs[4], bank_bufs[5], rt_cfg], [b8_dn_part]);
            } else {
                p8_moe_gu[l] = ink2_pipe(SHADER_INK2_MOE_NVFP4_GU_B8, SHADER_INK2_MOE_NVFP4_GU_B8_PTX, SHADER_INK2_MOE_NVFP4_GU_B8_HIP, 16, 1);
                vk_pipe_bind(p8_moe_gu[l], [b8_ffn_q8, b8_ffn_d, b8_uniq_n, b8_uniq_eid, b8_uniq_cnt, b8_uniq_bk, b_slot_map, bank_bufs[0], bank_bufs[1], bank_bufs[2], bank_bufs[3], bank_bufs[4], bank_bufs[5], b_ue4m3, b_pair_lut, rt_cfg], [b8_moe_mid]);
                p8_moe_dn[l] = ink2_pipe(SHADER_INK2_MOE_NVFP4_DN_B8, SHADER_INK2_MOE_NVFP4_DN_B8_PTX, SHADER_INK2_MOE_NVFP4_DN_B8_HIP, 17, 1);
                vk_pipe_bind(p8_moe_dn[l], [b8_mid_q8, b8_mid_d, b8_top_w, b8_uniq_n, b8_uniq_eid, b8_uniq_cnt, b8_uniq_bk, b_slot_map, bank_bufs[0], bank_bufs[1], bank_bufs[2], bank_bufs[3], bank_bufs[4], bank_bufs[5], b_ue4m3, b_pair_lut, rt_cfg], [b8_dn_part]);
            }

            let c_pq = ink2_u32_7(6552, 2304, l_qw[l], l_qs[l], 0, 0, 8664);
            p8_pq_l[l] = ink2_pipe(SHADER_INK2_GEMM_Q8_B8, SHADER_INK2_GEMM_Q8_B8_PTX, SHADER_INK2_GEMM_Q8_B8_HIP, 5, 1);
            vk_pipe_bind(p8_pq_l[l], [b8_xq_q8, b8_xq_d, b_att_q8, b_att_sc, c_pq], [b8_y_proj]);

            let c_po = ink2_u32_7(2304, 3072, l_ow[l], l_os[l], 0, 0, 2304);
            p8_po_l[l] = ink2_pipe(SHADER_INK2_GEMM_Q8_B8, SHADER_INK2_GEMM_Q8_B8_PTX, SHADER_INK2_GEMM_Q8_B8_HIP, 5, 1);
            vk_pipe_bind(p8_po_l[l], [b8_att_q8, b8_att_d, b_att_q8, b_att_sc, c_po], [b8_o_out]);

            // xq_base_v4: each slot s has 8 * (2304 / 16) = 1152 UVec4!
            let xk0: u32 = if full { 1152 } else { 0 };
            let xv0: u32 = if full { 2304 } else { 0 };
            let c_pk0 = ink2_u32_7(kv_rows, 2304, l_kw[l], l_ks[l], xk0, 6552, 8664);
            p8_pk_p0[l] = ink2_pipe(SHADER_INK2_GEMM_Q8_B8, SHADER_INK2_GEMM_Q8_B8_PTX, SHADER_INK2_GEMM_Q8_B8_HIP, 5, 1);
            vk_pipe_bind(p8_pk_p0[l], [b8_xq_q8, b8_xq_d, b_att_q8, b_att_sc, c_pk0], [b8_y_proj]);

            let c_pv0 = ink2_u32_7(kv_rows, 2304, l_vw[l], l_vs[l], xv0, 7608, 8664);
            p8_pv_p0[l] = ink2_pipe(SHADER_INK2_GEMM_Q8_B8, SHADER_INK2_GEMM_Q8_B8_PTX, SHADER_INK2_GEMM_Q8_B8_HIP, 5, 1);
            vk_pipe_bind(p8_pv_p0[l], [b8_xq_q8, b8_xq_d, b_att_q8, b_att_sc, c_pv0], [b8_y_proj]);

            if l >= 6 && l < 18 {
                let cl = l - 6;
                if full {
                    p8_pk_pm[cl] = p8_pk_p0[l];
                    p8_pv_pm[cl] = p8_pv_p0[l];
                } else {
                    let c_pkm = ink2_u32_7(kv_rows, 2304, l_kw[l], l_ks[l], 1152, 6552, 8664);
                    p8_pk_pm[cl] = ink2_pipe(SHADER_INK2_GEMM_Q8_B8, SHADER_INK2_GEMM_Q8_B8_PTX, SHADER_INK2_GEMM_Q8_B8_HIP, 5, 1);
                    vk_pipe_bind(p8_pk_pm[cl], [b8_xq_q8, b8_xq_d, b_att_q8, b_att_sc, c_pkm], [b8_y_proj]);
                    let c_pvm = ink2_u32_7(kv_rows, 2304, l_vw[l], l_vs[l], 2304, 7608, 8664);
                    p8_pv_pm[cl] = ink2_pipe(SHADER_INK2_GEMM_Q8_B8, SHADER_INK2_GEMM_Q8_B8_PTX, SHADER_INK2_GEMM_Q8_B8_HIP, 5, 1);
                    vk_pipe_bind(p8_pv_pm[cl], [b8_xq_q8, b8_xq_d, b_att_q8, b_att_sc, c_pvm], [b8_y_proj]);
                }
            }
        }

        // Pre-create per-core-layer B=8 controller pipelines (reused across pass 1 and pass 2)
        var p8_cp_c: i64[48] = [-1; 48];
        var p8_dn_c: i64[48] = [-1; 48];
        var p8_gn_c: i64[48] = [-1; 48];
        var p8_fg_c: i64[48] = [-1; 48];
        var p8_cb_c: i64[48] = [-1; 48];
        for cl in 0..12 {
            let l = 6 + cl;
            let full = ink2_is_full_layer(l);
            let n_att_idx: u32 = (2 + l * 4) as u32;
            for s in 0..4 {
                let ci = cl * 4 + s;
                let cs = if s < 3 { s } else { 0 };
                let dslot: u32 = if s < 3 && full { s as u32 } else { 0 };
                let mslot: u32 = ci as u32;
                let c_cp = bsl_u32_2(dslot, mslot);
                p8_cp_c[ci] = ink2_pipe(SHADER_INK2_CTRL_PAIR_B8, SHADER_INK2_CTRL_PAIR_B8_PTX, SHADER_INK2_CTRL_PAIR_B8_HIP, 3, 1);
                vk_pipe_bind(p8_cp_c[ci], [b8_mix, b8_loop_msgs, c_cp], [b8_ctrl_pair[cs]]);

                let c_dn = bsl_u32_1(c_down[ci] / 4);
                p8_dn_c[ci] = ink2_pipe(SHADER_INK2_CTRL_DOWN_B8, SHADER_INK2_CTRL_DOWN_B8_PTX, SHADER_INK2_CTRL_DOWN_B8_HIP, 3, 1);
                vk_pipe_bind(p8_dn_c[ci], [b8_ctrl_pair[cs], b_ctrl_f16, c_dn], [b8_ctrl_z[cs]]);

                let c_gn = bsl_u32_5(2304, 64, c_gain[ci], 64, 2304);
                p8_gn_c[ci] = ink2_pipe(SHADER_INK2_GEMM_F16_B8, SHADER_INK2_GEMM_F16_B8_PTX, SHADER_INK2_GEMM_F16_B8_HIP, 3, 1);
                vk_pipe_bind(p8_gn_c[ci], [b8_ctrl_z[cs], b_ctrl_f16, c_gn], [b8_ctrl_gain[cs]]);

                let c_fg = bsl_u32_5(2304, 64, c_fget[ci], 64, 2304);
                p8_fg_c[ci] = ink2_pipe(SHADER_INK2_GEMM_F16_B8, SHADER_INK2_GEMM_F16_B8_PTX, SHADER_INK2_GEMM_F16_B8_HIP, 3, 1);
                vk_pipe_bind(p8_fg_c[ci], [b8_ctrl_z[cs], b_ctrl_f16, c_fg], [b8_ctrl_fget[cs]]);

                let out_s: u32 = if s < 3 { s as u32 } else { 0 };
                let out_buf: i64 = if s < 3 { b8_xq } else { b8_ffn_in };
                let c_cb = bsl_u32_4(dslot, mslot, n_att_idx + (s as u32), out_s);
                p8_cb_c[ci] = ink2_pipe(SHADER_INK2_CTRL_BLEND_B8, SHADER_INK2_CTRL_BLEND_B8_PTX, SHADER_INK2_CTRL_BLEND_B8_HIP, 6, 1);
                vk_pipe_bind(p8_cb_c[ci], [b8_mix, b8_loop_msgs, b8_ctrl_gain[cs], b8_ctrl_fget[cs], b_norms, c_cb], [out_buf]);
            }
        }

        // ---- Record Slot 1: B=8 Inkling 2 Target Forward + Taps [5, 23, 41, 48] + LM Head + Argmax ----
        vk_cmd_select(1);
        vk_cmd_begin_reusable();

        let c8_en = bsl_u32_2(0, 0);
        let p8_en = ink2_pipe(SHADER_INK2_RMSNORM_B8, SHADER_INK2_RMSNORM_B8_PTX, SHADER_INK2_RMSNORM_B8_HIP, 3, 1);
        vk_pipe_bind(p8_en, [b8_emb_in, b_norms, c8_en], [b8_states]);
        vk_cmd_dispatch(p8_en, 8, 1, 1);
        vk_cmd_barrier();

        var b_blocks: u32[5] = [0; 5];
        var b_n_blocks: i64 = 0;
        var b_pre_blocks: u32[5] = [0; 5];
        var b_pre_n_blocks: i64 = 0;
        var b_hid: u32 = 0;

        var prof_ap: i64 = -1;
        var prof_ad: i64 = -1;
        var prof_at: i64 = -1;
        var prof_pc: i64 = -1;
        for v in 0..48 {
            if v == 24 {
                vk_cmd_end();
                vk_cmd_select(4);
                vk_cmd_begin_reusable();
            }
            let l = visit_layer[v];
            let pass = visit_pass[v];
            let full = ink2_is_full_layer(l);
            let boundary = (l % 6) == 0;
            let has_msgs = pass > 0;

            // Capture DFlash-2 target taps at visits 5, 23, 41 (input hid entering visit v!)
            if v == 5 || v == 23 || v == 41 {
                let tslot: u32 = if v == 5 { 0 } else if v == 23 { 1 } else { 2 };
                let c_tp = bsl_u32_2(b_hid, tslot);
                let p_tp = ink2_pipe(SHADER_INK2_SAVE_TAP_B8, SHADER_INK2_SAVE_TAP_B8_PTX, SHADER_INK2_SAVE_TAP_B8_HIP, 2, 1);
                vk_pipe_bind(p_tp, [b8_states, c_tp], [b8_taps]);
                vk_cmd_dispatch(p_tp, 9, 8, 1);
            }

            if l == 6 {
                if pass == 0 {
                    b_pre_n_blocks = b_n_blocks;
                    for i in 0..b_n_blocks { b_pre_blocks[i] = b_blocks[i]; }
                } else {
                    b_n_blocks = b_pre_n_blocks;
                    for i in 0..b_n_blocks { b_blocks[i] = b_pre_blocks[i]; }
                    let mid_prev: u32 = if ((pass - 1) % 2) != 0 { 3 } else { 2 };
                    let c_lm = ink2_u32_11(2, 48, mid_prev, 4, 0, 0, 0, q_loop_base as u32, 0, 0, 0);
                    let p_lm = ink2_pipe(SHADER_INK2_MIX_NORM_B8, SHADER_INK2_MIX_NORM_B8_PTX, SHADER_INK2_MIX_NORM_B8_HIP, 4, 1);
                    vk_pipe_bind(p_lm, [b8_states, b_queries, b_norms, c_lm], [b8_loop_msgs]);
                    vk_cmd_dispatch(p_lm, 48, 8, 1);
                    vk_cmd_barrier();
                }
            }

            var out_slot: u32 = 0;
            if v + 1 < 48 {
                let nl = visit_layer[v + 1];
                let np = visit_pass[v + 1];
                if nl == 6 { out_slot = if np == 0 { 1 } else { 4 }; }
                else if nl == 12 { out_slot = if (np % 2) != 0 { 3 } else { 2 }; }
                else if nl == 18 { out_slot = 5; }
                else { out_slot = if b_hid == 6 { 7 } else { 6 }; }
            } else {
                out_slot = if b_hid == 6 { 7 } else { 6 };
            }

            var aslots: u32[5] = [0; 5];
            for i in 0..b_n_blocks { aslots[i] = b_blocks[i]; }
            aslots[b_n_blocks] = b_hid;
            let an: u32 = (b_n_blocks + 1) as u32;
            let nq: u32 = if full { 3 } else { 1 };
            let q_att_idx: u32 = (1 + l * 3) as u32;
            let n_att_idx: u32 = (2 + l * 4) as u32;

            if !has_msgs {
                let c_am = ink2_u32_11(an, nq, aslots[0], aslots[1], aslots[2], aslots[3], aslots[4], q_att_idx, n_att_idx, 1, 0);
                let p_am = ink2_pipe(SHADER_INK2_MIX_NORM_B8, SHADER_INK2_MIX_NORM_B8_PTX, SHADER_INK2_MIX_NORM_B8_HIP, 4, 1);
                vk_pipe_bind(p_am, [b8_states, b_queries, b_norms, c_am], [b8_xq]);
                vk_cmd_dispatch(p_am, nq, 8, 1);
                vk_cmd_barrier();
            } else {
                let c_am = ink2_u32_11(an, nq, aslots[0], aslots[1], aslots[2], aslots[3], aslots[4], q_att_idx, n_att_idx, 0, 0);
                let p_am = ink2_pipe(SHADER_INK2_MIX_NORM_B8, SHADER_INK2_MIX_NORM_B8_PTX, SHADER_INK2_MIX_NORM_B8_HIP, 4, 1);
                vk_pipe_bind(p_am, [b8_states, b_queries, b_norms, c_am], [b8_mix]);
                vk_cmd_dispatch(p_am, nq, 8, 1);
                vk_cmd_barrier();
                let cl = l - 6;
                for s in 0..3 { vk_cmd_dispatch(p8_cp_c[cl * 4 + s], 8, 1, 1); }
                vk_cmd_barrier();
                for s in 0..3 { vk_cmd_dispatch(p8_dn_c[cl * 4 + s], 64, 1, 1); }
                vk_cmd_barrier();
                for s in 0..3 {
                    vk_cmd_dispatch(p8_gn_c[cl * 4 + s], 576, 1, 1);
                    vk_cmd_dispatch(p8_fg_c[cl * 4 + s], 576, 1, 1);
                }
                vk_cmd_barrier();
                for s in 0..3 { vk_cmd_dispatch(p8_cb_c[cl * 4 + s], 8, 1, 1); }
                vk_cmd_barrier();
            }

            if full || has_msgs { vk_cmd_dispatch(p8_qx3, 1728, 1, 1); }
            else { vk_cmd_dispatch(p8_qx1, 576, 1, 1); }
            vk_cmd_barrier();
            let kv_rows: u32 = if full { 1056 } else { 1024 };
            vk_cmd_dispatch(p8_pq_l[l], 1638, 1, 1);
            if has_msgs {
                vk_cmd_dispatch(p8_pk_pm[l - 6], kv_rows / 4, 1, 1);
                vk_cmd_dispatch(p8_pv_pm[l - 6], kv_rows / 4, 1, 1);
            } else {
                vk_cmd_dispatch(p8_pk_p0[l], kv_rows / 4, 1, 1);
                vk_cmd_dispatch(p8_pv_p0[l], kv_rows / 4, 1, 1);
            }
            vk_cmd_barrier();

            let is_full_u: u32 = if full { 1 } else { 0 };
            let c_ap = bsl_u32_5(l as u32, v as u32, is_full_u, visit_kv_cap[v], visit_kv_base[v]);
            let p_ap = ink2_pipe(SHADER_INK2_ATTN_PREP_B8, SHADER_INK2_ATTN_PREP_B8_PTX, SHADER_INK2_ATTN_PREP_B8_HIP, 7, 7);
            vk_pipe_bind(p_ap, [b8_y_proj, b_k_conv, b_v_conv, b_q_clip, b_r_clip, b8_pos, c_ap],
                               [b_k_ring, b_v_ring, b_k_cache, b_v_cache, b8_q_out, b8_r_out, b8_sink_out]);
            vk_cmd_dispatch(p_ap, 8, 8, 1);
            vk_cmd_barrier();

            let nc_cap: u32 = if full { b8_full_chunks as u32 } else { 33 };
            let c_ad = bsl_u32_5(l as u32, is_full_u, visit_kv_cap[v], visit_kv_base[v] / 4, nc_cap);
            let p_at = ink2_pipe(SHADER_INK2_ATTN_PART_B8, SHADER_INK2_ATTN_PART_B8_PTX, SHADER_INK2_ATTN_PART_B8_HIP, 7, 1);
            vk_pipe_bind(p_at, [b8_q_out, b8_r_out, b_rel_by_dist, b_k_cache, b_v_cache, b8_pos, c_ad], [b8_att_part]);
            vk_cmd_dispatch(p_at, 8, nc_cap, 1);
            vk_cmd_barrier();
            let p_ad = ink2_pipe(SHADER_INK2_ATTN_MERGE_B8, SHADER_INK2_ATTN_MERGE_B8_PTX, SHADER_INK2_ATTN_MERGE_B8_HIP, 5, 2);
            vk_pipe_bind(p_ad, [b8_att_part, b8_sink_out, b8_y_proj, b8_pos, c_ad], [b8_att_q8, b8_att_d]);
            vk_cmd_dispatch(p_ad, 24, 8, 1);
            vk_cmd_barrier();

            vk_cmd_dispatch(p8_po_l[l], 576, 1, 1);
            vk_cmd_barrier();

            let add_m: u32 = if boundary { 0 } else { 1 };
            let c_pc1 = bsl_u32_5(l as u32, v as u32, add_m, b_hid, 8);
            let p_pc1 = ink2_pipe(SHADER_INK2_POST_CONV_B8, SHADER_INK2_POST_CONV_B8_PTX, SHADER_INK2_POST_CONV_B8_HIP, 4, 2);
            vk_pipe_bind(p_pc1, [b8_o_out, b_att_pc, b8_pos, c_pc1], [b_a_ring, b8_states]);
            vk_cmd_dispatch(p_pc1, 9, 8, 1);
            vk_cmd_barrier();
            if v == 47 { prof_ap = p_ap; prof_at = p_at; prof_ad = p_ad; prof_pc = p_pc1; }

            var fslots: u32[5] = [0; 5];
            var fn_cnt: i64 = 0;
            for i in 0..b_n_blocks { fslots[fn_cnt] = b_blocks[i]; fn_cnt = fn_cnt + 1; }
            if boundary { fslots[fn_cnt] = b_hid; fn_cnt = fn_cnt + 1; }
            fslots[fn_cnt] = 8; fn_cnt = fn_cnt + 1;
            let q_ffn_idx: u32 = (q_ffn_base + l) as u32;
            let n_ffn_idx: u32 = (2 + l * 4 + 3) as u32;

            if !has_msgs {
                let c_fm = ink2_u32_11(fn_cnt as u32, 1, fslots[0], fslots[1], fslots[2], fslots[3], fslots[4], q_ffn_idx, n_ffn_idx, 1, 0);
                let p_fm = ink2_pipe(SHADER_INK2_MIX_NORM_B8, SHADER_INK2_MIX_NORM_B8_PTX, SHADER_INK2_MIX_NORM_B8_HIP, 4, 1);
                vk_pipe_bind(p_fm, [b8_states, b_queries, b_norms, c_fm], [b8_ffn_in]);
                vk_cmd_dispatch(p_fm, 1, 8, 1);
                vk_cmd_barrier();
            } else {
                let c_fm = ink2_u32_11(fn_cnt as u32, 1, fslots[0], fslots[1], fslots[2], fslots[3], fslots[4], q_ffn_idx, n_ffn_idx, 0, 0);
                let p_fm = ink2_pipe(SHADER_INK2_MIX_NORM_B8, SHADER_INK2_MIX_NORM_B8_PTX, SHADER_INK2_MIX_NORM_B8_HIP, 4, 1);
                vk_pipe_bind(p_fm, [b8_states, b_queries, b_norms, c_fm], [b8_mix]);
                vk_cmd_dispatch(p_fm, 1, 8, 1);
                vk_cmd_barrier();
                let ci = (l - 6) * 4 + 3;
                vk_cmd_dispatch(p8_cp_c[ci], 8, 1, 1);
                vk_cmd_barrier();
                vk_cmd_dispatch(p8_dn_c[ci], 64, 1, 1);
                vk_cmd_barrier();
                vk_cmd_dispatch(p8_gn_c[ci], 576, 1, 1);
                vk_cmd_dispatch(p8_fg_c[ci], 576, 1, 1);
                vk_cmd_barrier();
                vk_cmd_dispatch(p8_cb_c[ci], 8, 1, 1);
                vk_cmd_barrier();
            }

            vk_cmd_dispatch(p8_router[l], 128, 1, 1);
            if use_fp4_cu { vk_cmd_dispatch(p8_pf16, 1, 8, 1); }
            else { vk_cmd_dispatch(p8_qfn, 576, 1, 1); }
            vk_cmd_barrier();
            vk_cmd_dispatch(p8_rt_sel, 8, 1, 1);
            vk_cmd_barrier();
            vk_cmd_dispatch(p8_moe_plan[l], 1, 1, 1);
            vk_cmd_barrier();
            if use_fp4_cu { vk_cmd_dispatch(p8_moe_gu[l], 36, 64, 2); } else { vk_cmd_dispatch(p8_moe_gu[l], 288, 64, 1); }
            vk_cmd_barrier();
            if use_fp4_cu { vk_cmd_dispatch(p8_pmf16, 1, 64, 1); }
            else { vk_cmd_dispatch(p8_qmd, 2304, 1, 1); }
            vk_cmd_barrier();
            vk_cmd_dispatch(p8_moe_dn[l], if use_fp4_cu { 72 } else { 576 }, 64, 1);
            vk_cmd_barrier();
            let c_pc2 = bsl_u32_5(l as u32, v as u32, 1, 8, out_slot);
            let p_pc2 = ink2_pipe(SHADER_INK2_MOE_POST_B8, SHADER_INK2_MOE_POST_B8_PTX, SHADER_INK2_MOE_POST_B8_HIP, 4, 2);
            vk_pipe_bind(p_pc2, [b8_dn_part, b_ffn_pc, b8_pos, c_pc2], [b_f_ring, b8_states]);
            vk_cmd_dispatch(p_pc2, 9, 8, 1);
            vk_cmd_barrier();

            if boundary {
                b_blocks[b_n_blocks] = b_hid;
                b_n_blocks = b_n_blocks + 1;
            }
            if v + 1 < 48 && visit_layer[v + 1] == 6 { b_hid = 1; }
            else { b_hid = out_slot; }
        }

        // Final Head Mix + Tap 3 (visit 48: final normed state!)
        var hslots: u32[5] = [0; 5];
        for i in 0..b_n_blocks { hslots[i] = b_blocks[i]; }
        hslots[b_n_blocks] = b_hid;
        let c8_hm = ink2_u32_11((b_n_blocks + 1) as u32, 1, hslots[0], hslots[1], hslots[2], hslots[3], hslots[4], 0, 1, 1, 0);
        let p8_hm = ink2_pipe(SHADER_INK2_MIX_NORM_B8, SHADER_INK2_MIX_NORM_B8_PTX, SHADER_INK2_MIX_NORM_B8_HIP, 4, 1);
        vk_pipe_bind(p8_hm, [b8_states, b_queries, b_norms, c8_hm], [b8_ffn_in]);
        vk_cmd_dispatch(p8_hm, 1, 8, 1);
        vk_cmd_barrier();

        let c_tp3 = bsl_u32_2(0, 3);
        let p_tp3 = ink2_pipe(SHADER_INK2_SAVE_TAP_B8, SHADER_INK2_SAVE_TAP_B8_PTX, SHADER_INK2_SAVE_TAP_B8_HIP, 2, 1);
        vk_pipe_bind(p_tp3, [b8_ffn_in, c_tp3], [b8_taps]);
        vk_cmd_dispatch(p_tp3, 9, 8, 1);

        vk_cmd_dispatch(p8_qfn, 576, 1, 1);
        vk_cmd_barrier();

        let c8_lmh = ink2_u32_7(V as u32, 2304, 0, 0, 0, 0, V as u32);
        let p8_lmh = ink2_pipe(SHADER_INK2_GEMM_Q8_B8, SHADER_INK2_GEMM_Q8_B8_PTX, SHADER_INK2_GEMM_Q8_B8_HIP, 5, 1);
        vk_pipe_bind(p8_lmh, [b8_ffn_q8, b8_ffn_d, b_lm_q8, b_lm_sc, c8_lmh], [b8_logits]);
        vk_cmd_dispatch(p8_lmh, ((V + 3) / 4) as u32, 1, 1);
        vk_cmd_barrier();

        let c8_am1 = bsl_u32_1(V as u32);
        let p8_am1 = ink2_pipe(SHADER_INK2_ARGMAX_P1_B8, SHADER_INK2_ARGMAX_P1_B8_PTX, SHADER_INK2_ARGMAX_P1_B8_HIP, 2, 2);
        vk_pipe_bind(p8_am1, [b8_logits, c8_am1], [b8_pval, b8_pidx]);
        vk_cmd_dispatch(p8_am1, 64, 8, 1);
        vk_cmd_barrier();

        let p8_am2 = ink2_pipe(SHADER_INK2_ARGMAX_P2_B8, SHADER_INK2_ARGMAX_P2_B8_PTX, SHADER_INK2_ARGMAX_P2_B8_HIP, 2, 1);
        vk_pipe_bind(p8_am2, [b8_pval, b8_pidx], [b8_out_tok]);
        vk_cmd_dispatch(p8_am2, 8, 1, 1);
        vk_cmd_end();

        // ---- Record Slot 2: DFlash-2 Context Commit (Taps_b8[0..n_acc-1] -> df2_K/V_cache) ----
        let c_df_qtap = bsl_u32_4(8 * 9216, 0, 0, 0);
        let p_df_qtap = ink2_pipe(SHADER_INK2_QUANT_Q8_16, SHADER_INK2_QUANT_Q8_16_PTX, SHADER_INK2_QUANT_Q8_16_HIP, 2, 2);
        vk_pipe_bind(p_df_qtap, [b8_taps, c_df_qtap], [b8_taps_q8, b8_taps_d]);

        let c_df_qxn = bsl_u32_4(8 * 2304, 0, 0, 0);
        let p_df_qxn = ink2_pipe(SHADER_INK2_QUANT_Q8_16, SHADER_INK2_QUANT_Q8_16_PTX, SHADER_INK2_QUANT_Q8_16_HIP, 2, 2);
        vk_pipe_bind(p_df_qxn, [df_xn, c_df_qxn], [df_x_q8, df_x_d]);

        let c_df_qz = bsl_u32_4(8 * 2304, 0, 0, 0);
        let p_df_qz = ink2_pipe(SHADER_INK2_QUANT_Q8_16, SHADER_INK2_QUANT_Q8_16_PTX, SHADER_INK2_QUANT_Q8_16_HIP, 2, 2);
        vk_pipe_bind(p_df_qz, [df_z, c_df_qz], [df_x_q8, df_x_d]);

        let c_df_qat = bsl_u32_4(8 * 4096, 0, 0, 0);
        let p_df_qat = ink2_pipe(SHADER_INK2_QUANT_Q8_16, SHADER_INK2_QUANT_Q8_16_PTX, SHADER_INK2_QUANT_Q8_16_HIP, 2, 2);
        vk_pipe_bind(p_df_qat, [df_att, c_df_qat], [df_att_q8, df_att_d]);

        let c_df_qmd = bsl_u32_4(8 * 6912, 0, 0, 0);
        let p_df_qmd = ink2_pipe(SHADER_INK2_QUANT_Q8_16, SHADER_INK2_QUANT_Q8_16_PTX, SHADER_INK2_QUANT_Q8_16_HIP, 2, 2);
        vk_pipe_bind(p_df_qmd, [df_mid, c_df_qmd], [df_mid_q8, df_mid_d]);

        var p_df_k: i64[5] = [-1; 5];
        var p_df_v: i64[5] = [-1; 5];
        for dl in 0..5 {
            let ck = ink2_u32_7(1024, 2304, df2_k_w[dl], df2_k_s[dl], 0, 0, 1024);
            p_df_k[dl] = ink2_pipe(SHADER_INK2_GEMM_Q8_B8, SHADER_INK2_GEMM_Q8_B8_PTX, SHADER_INK2_GEMM_Q8_B8_HIP, 5, 1);
            vk_pipe_bind(p_df_k[dl], [df_x_q8, df_x_d, b_df2_q8, b_df2_sc, ck], [df_k]);

            let cv = ink2_u32_7(1024, 2304, df2_v_w[dl], df2_v_s[dl], 0, 0, 1024);
            p_df_v[dl] = ink2_pipe(SHADER_INK2_GEMM_Q8_B8, SHADER_INK2_GEMM_Q8_B8_PTX, SHADER_INK2_GEMM_Q8_B8_HIP, 5, 1);
            vk_pipe_bind(p_df_v[dl], [df_x_q8, df_x_d, b_df2_q8, b_df2_sc, cv], [df_v]);
        }

        vk_cmd_select(2);
        vk_cmd_begin_reusable();
        vk_cmd_dispatch(p_df_qtap, 2304, 1, 1);
        vk_cmd_barrier();

        let c_df_fc = ink2_u32_7(2304, 9216, df2_fc_w, df2_fc_s, 0, 0, 2304);
        let p_df_fc = ink2_pipe(SHADER_INK2_GEMM_Q8_B8, SHADER_INK2_GEMM_Q8_B8_PTX, SHADER_INK2_GEMM_Q8_B8_HIP, 5, 1);
        vk_pipe_bind(p_df_fc, [b8_taps_q8, b8_taps_d, b_df2_q8, b_df2_sc, c_df_fc], [df_ctx_raw]);
        vk_cmd_dispatch(p_df_fc, 576, 1, 1);
        vk_cmd_barrier();

        let c_df_hn = bsl_u32_1(0);
        let p_df_hn = ink2_pipe(SHADER_DF2_RMSNORM_B8, SHADER_DF2_RMSNORM_B8_PTX, SHADER_DF2_RMSNORM_B8_HIP, 3, 1);
        vk_pipe_bind(p_df_hn, [df_ctx_raw, b_df2_norms, c_df_hn], [df_xn]);
        vk_cmd_dispatch(p_df_hn, 8, 1, 1);
        vk_cmd_barrier();

        vk_cmd_dispatch(p_df_qxn, 576, 1, 1);
        vk_cmd_barrier();

        for dl in 0..5 {
            vk_cmd_dispatch(p_df_k[dl], 256, 1, 1);
            vk_cmd_dispatch(p_df_v[dl], 256, 1, 1);
            vk_cmd_barrier();
            let c_ckv = bsl_u32_1(dl as u32);
            let p_ckv = ink2_pipe(SHADER_DF2_CTX_KV_PREP, SHADER_DF2_CTX_KV_PREP_PTX, SHADER_DF2_CTX_KV_PREP_HIP, 5, 2);
            vk_pipe_bind(p_ckv, [df_k, df_v, b_df2_knorm, df_pos, c_ckv], [b_df2_k_cache, b_df2_v_cache]);
            vk_cmd_dispatch(p_ckv, 8, 8, 1);
            vk_cmd_barrier();
        }
        vk_cmd_end();

        // ---- Record Slot 3: DFlash-2 5-Layer Block Diffusion Draft (1 anchor + 7 masks -> 7 draft tokens!) ----
        let p_df_swi = ink2_pipe(SHADER_DF2_SWIGLU_B8, SHADER_DF2_SWIGLU_B8_PTX, SHADER_DF2_SWIGLU_B8_HIP, 2, 1);
        vk_pipe_bind(p_df_swi, [df_gate, df_up], [df_mid]);

        vk_cmd_select(3);
        vk_cmd_begin_reusable();

        let p_df_bi = ink2_pipe(SHADER_DF2_BLOCK_INIT, SHADER_DF2_BLOCK_INIT_PTX, SHADER_DF2_BLOCK_INIT_HIP, 3, 1);
        vk_pipe_bind(p_df_bi, [df_anchor_emb, b_norms, b_df2_mask], [df_x]);
        vk_cmd_dispatch(p_df_bi, 8, 1, 1);
        vk_cmd_barrier();

        let c_df_n0 = bsl_u32_1((2 * C) as u32);
        let p_df_n0 = ink2_pipe(SHADER_DF2_RMSNORM_B8, SHADER_DF2_RMSNORM_B8_PTX, SHADER_DF2_RMSNORM_B8_HIP, 3, 1);
        vk_pipe_bind(p_df_n0, [df_x, b_df2_norms, c_df_n0], [df_xn]);
        vk_cmd_dispatch(p_df_n0, 8, 1, 1);
        vk_cmd_barrier();

        for dl in 0..5 {
            vk_cmd_dispatch(p_df_qxn, 576, 1, 1);
            vk_cmd_barrier();

            let c_ca = ink2_u32_7(576, 2304, df2_ca_w[dl], df2_ca_s[dl], 0, 0, 576);
            let p_ca = ink2_pipe(SHADER_INK2_GEMM_Q8_B8, SHADER_INK2_GEMM_Q8_B8_PTX, SHADER_INK2_GEMM_Q8_B8_HIP, 5, 1);
            vk_pipe_bind(p_ca, [df_x_q8, df_x_d, b_df2_q8, b_df2_sc, c_ca], [df_dyn]);
            vk_cmd_dispatch(p_ca, 144, 1, 1);
            vk_cmd_barrier();

            let c_pre1 = bsl_u32_1((dl * 2) as u32);
            let p_pre1 = ink2_pipe(SHADER_DF2_CONV2_PRE_B8, SHADER_DF2_CONV2_PRE_B8_PTX, SHADER_DF2_CONV2_PRE_B8_HIP, 4, 1);
            vk_pipe_bind(p_pre1, [df_xn, df_dyn, b_df2_base, c_pre1], [df_z]);
            vk_cmd_dispatch(p_pre1, 8, 1, 1);
            vk_cmd_barrier();

            vk_cmd_dispatch(p_df_qz, 576, 1, 1);
            vk_cmd_barrier();

            let c_dq = ink2_u32_7(4096, 2304, df2_q_w[dl], df2_q_s[dl], 0, 0, 4096);
            let p_dq = ink2_pipe(SHADER_INK2_GEMM_Q8_B8, SHADER_INK2_GEMM_Q8_B8_PTX, SHADER_INK2_GEMM_Q8_B8_HIP, 5, 1);
            vk_pipe_bind(p_dq, [df_x_q8, df_x_d, b_df2_q8, b_df2_sc, c_dq], [df_q]);
            vk_cmd_dispatch(p_dq, 1024, 1, 1);
            vk_cmd_dispatch(p_df_k[dl], 256, 1, 1);
            vk_cmd_dispatch(p_df_v[dl], 256, 1, 1);
            vk_cmd_barrier();

            let c_qkp = bsl_u32_1(dl as u32);
            let p_qkp = ink2_pipe(SHADER_DF2_BLOCK_QK_PREP_B8, SHADER_DF2_BLOCK_QK_PREP_B8_PTX, SHADER_DF2_BLOCK_QK_PREP_B8_HIP, 7, 3);
            vk_pipe_bind(p_qkp, [df_q, df_k, df_v, b_df2_qnorm, b_df2_knorm, df_pos, c_qkp], [df_qr, b_df2_k_cache, b_df2_v_cache]);
            vk_cmd_dispatch(p_qkp, 8, 40, 1);
            vk_cmd_barrier();

            let p_dap = ink2_pipe(SHADER_DF2_ATTN_PART_B8, SHADER_DF2_ATTN_PART_B8_PTX, SHADER_DF2_ATTN_PART_B8_HIP, 5, 1);
            vk_pipe_bind(p_dap, [df_qr, b_df2_k_cache, b_df2_v_cache, df_pos, c_qkp], [df_att_part]);
            vk_cmd_dispatch(p_dap, 8, 32, 1);
            vk_cmd_barrier();
            let p_dat = ink2_pipe(SHADER_DF2_ATTN_MERGE_B8, SHADER_DF2_ATTN_MERGE_B8_PTX, SHADER_DF2_ATTN_MERGE_B8_HIP, 2, 1);
            vk_pipe_bind(p_dat, [df_att_part, df_pos], [df_att]);
            vk_cmd_dispatch(p_dat, 32, 8, 1);
            vk_cmd_barrier();

            vk_cmd_dispatch(p_df_qat, 1024, 1, 1);
            vk_cmd_barrier();
            let c_do = ink2_u32_7(2304, 4096, df2_o_w[dl], df2_o_s[dl], 0, 0, 2304);
            let p_do = ink2_pipe(SHADER_INK2_GEMM_Q8_B8, SHADER_INK2_GEMM_Q8_B8_PTX, SHADER_INK2_GEMM_Q8_B8_HIP, 5, 1);
            vk_pipe_bind(p_do, [df_att_q8, df_att_d, b_df2_q8, b_df2_sc, c_do], [df_o]);
            vk_cmd_dispatch(p_do, 576, 1, 1);
            vk_cmd_barrier();

            let c_post1 = bsl_u32_3((dl * 2) as u32, 1, (2 + dl * 2 + 1) as u32);
            let p_post1 = ink2_pipe(SHADER_DF2_CONV2_POST_B8, SHADER_DF2_CONV2_POST_B8_PTX, SHADER_DF2_CONV2_POST_B8_HIP, 5, 2);
            vk_pipe_bind(p_post1, [df_o, df_dyn, b_df2_base, b_df2_norms, c_post1], [df_x, df_xn]);
            vk_cmd_dispatch(p_post1, 8, 1, 1);
            vk_cmd_barrier();

            vk_cmd_dispatch(p_df_qxn, 576, 1, 1);
            vk_cmd_barrier();
            let c_cf = ink2_u32_7(576, 2304, df2_cf_w[dl], df2_cf_s[dl], 0, 0, 576);
            let p_cf = ink2_pipe(SHADER_INK2_GEMM_Q8_B8, SHADER_INK2_GEMM_Q8_B8_PTX, SHADER_INK2_GEMM_Q8_B8_HIP, 5, 1);
            vk_pipe_bind(p_cf, [df_x_q8, df_x_d, b_df2_q8, b_df2_sc, c_cf], [df_dyn]);
            vk_cmd_dispatch(p_cf, 144, 1, 1);
            vk_cmd_barrier();

            let c_pre2 = bsl_u32_1((dl * 2 + 1) as u32);
            let p_pre2 = ink2_pipe(SHADER_DF2_CONV2_PRE_B8, SHADER_DF2_CONV2_PRE_B8_PTX, SHADER_DF2_CONV2_PRE_B8_HIP, 4, 1);
            vk_pipe_bind(p_pre2, [df_xn, df_dyn, b_df2_base, c_pre2], [df_z]);
            vk_cmd_dispatch(p_pre2, 8, 1, 1);
            vk_cmd_barrier();

            vk_cmd_dispatch(p_df_qz, 576, 1, 1);
            vk_cmd_barrier();
            let c_dg = ink2_u32_7(6912, 2304, df2_g_w[dl], df2_g_s[dl], 0, 0, 6912);
            let p_dg = ink2_pipe(SHADER_INK2_GEMM_Q8_B8, SHADER_INK2_GEMM_Q8_B8_PTX, SHADER_INK2_GEMM_Q8_B8_HIP, 5, 1);
            vk_pipe_bind(p_dg, [df_x_q8, df_x_d, b_df2_q8, b_df2_sc, c_dg], [df_gate]);
            let c_du = ink2_u32_7(6912, 2304, df2_u_w[dl], df2_u_s[dl], 0, 0, 6912);
            let p_du = ink2_pipe(SHADER_INK2_GEMM_Q8_B8, SHADER_INK2_GEMM_Q8_B8_PTX, SHADER_INK2_GEMM_Q8_B8_HIP, 5, 1);
            vk_pipe_bind(p_du, [df_x_q8, df_x_d, b_df2_q8, b_df2_sc, c_du], [df_up]);
            vk_cmd_dispatch(p_dg, 1728, 1, 1);
            vk_cmd_dispatch(p_du, 1728, 1, 1);
            vk_cmd_barrier();

            vk_cmd_dispatch(p_df_swi, 27, 8, 1);
            vk_cmd_barrier();

            vk_cmd_dispatch(p_df_qmd, 1728, 1, 1);
            vk_cmd_barrier();
            let c_dd = ink2_u32_7(2304, 6912, df2_d_w[dl], df2_d_s[dl], 0, 0, 2304);
            let p_dd = ink2_pipe(SHADER_INK2_GEMM_Q8_B8, SHADER_INK2_GEMM_Q8_B8_PTX, SHADER_INK2_GEMM_Q8_B8_HIP, 5, 1);
            vk_pipe_bind(p_dd, [df_mid_q8, df_mid_d, b_df2_q8, b_df2_sc, c_dd], [df_o]);
            vk_cmd_dispatch(p_dd, 576, 1, 1);
            vk_cmd_barrier();

            let next_norm_idx: u32 = if dl < 4 { (2 + (dl + 1) * 2) as u32 } else { 1 }; // 1 = dflash2.norm!
            let c_post2 = bsl_u32_3((dl * 2 + 1) as u32, 1, next_norm_idx);
            let p_post2 = ink2_pipe(SHADER_DF2_CONV2_POST_B8, SHADER_DF2_CONV2_POST_B8_PTX, SHADER_DF2_CONV2_POST_B8_HIP, 5, 2);
            vk_pipe_bind(p_post2, [df_o, df_dyn, b_df2_base, b_df2_norms, c_post2], [df_x, df_xn]);
            vk_cmd_dispatch(p_post2, 8, 1, 1);
            vk_cmd_barrier();
        }

        // Draft LM Head (reuses target Q8_0 LM head + B=8 argmax!)
        vk_cmd_dispatch(p_df_qxn, 576, 1, 1);
        vk_cmd_barrier();
        let p_df_lmh = ink2_pipe(SHADER_INK2_GEMM_Q8_B8, SHADER_INK2_GEMM_Q8_B8_PTX, SHADER_INK2_GEMM_Q8_B8_HIP, 5, 1);
        vk_pipe_bind(p_df_lmh, [df_x_q8, df_x_d, b_lm_q8, b_lm_sc, c8_lmh], [b8_logits]);
        vk_cmd_dispatch(p_df_lmh, ((V + 3) / 4) as u32, 1, 1);
        let b_sel_gate = vk_buf_create(8 * 256 * 4);
        let b_top_val  = vk_buf_create(8 * 16 * 4);
        let b_top_idx  = vk_buf_create(8 * 16 * 4);
        if sel.ok {
            let b_sel_w = vk_buf_create(sel_w.len * 4);
            vk_upload_u32(b_sel_w, sel_w);
            let p_sg = ink2_pipe(SHADER_INK2_GEMM_F16_B8, SHADER_INK2_GEMM_F16_B8_PTX, SHADER_INK2_GEMM_F16_B8_HIP, 3, 1);
            vk_pipe_bind(p_sg, [df_xn, b_sel_w, bsl_u32_5(256, C as u32, 0, C as u32, 256)], [b_sel_gate]);
            vk_cmd_dispatch(p_sg, 64, 1, 1);
            vk_cmd_barrier();
            let b_part_val = vk_buf_create(8 * 256 * 4);
            let b_part_idx = vk_buf_create(8 * 256 * 4);
            let p_t1 = ink2_pipe(SHADER_DF2_TOPK16_P1, SHADER_DF2_TOPK16_P1_PTX, "", 2, 2);
            vk_pipe_bind(p_t1, [b8_logits, bsl_u32_1(V as u32)], [b_part_val, b_part_idx]);
            let p_t2 = ink2_pipe(SHADER_DF2_TOPK16_P2, SHADER_DF2_TOPK16_P2_PTX, "", 2, 2);
            vk_pipe_bind(p_t2, [b_part_val, b_part_idx], [b_top_val, b_top_idx]);
            vk_cmd_dispatch(p_t1, 64, 8, 1);
            vk_cmd_barrier();
            vk_cmd_dispatch(p_t2, 1, 8, 1);
        } else {
            vk_cmd_barrier();
            vk_cmd_dispatch(p8_am1, 64, 8, 1);
            vk_cmd_barrier();
            vk_cmd_dispatch(p8_am2, 8, 1, 1);
        }
        vk_cmd_end();

        let load_ms = (clock_ns() - t_start) / 1000000;
        var lm_msg: u8[>..] = [];
    if vk_failed() != 0 {
        print("llama.goose [inkling2]: GPU setup failed, most likely for lack of GPU memory. Close other GPU programs or lower --max-seq.");
        vk_shutdown(); return 1;
    }
        format(lm_msg, "llama.goose [inkling2]: loaded in ", load_ms, " ms (24L/48V + DFlash-2 5L, NVFP4 ", n_hot, "/", total_exp, " VRAM experts, max_seq=", max_seq, ")");
        print(lm_msg);

        // Server / CLI loop (B=8 Prefill + DFlash-2 Speculative Decode)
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
            if !srv_start(eng, srv, serve_port, "inkling-2-mini", "Inkling-2-Mini NVFP4 + DFlash-2") { return 1; }
        }

        var emb_b8: f32[>..] = []; emb_b8.resize(8 * C, 0.0);
        var emb_one: f32[>..] = []; emb_one.resize(C, 0.0);
        var tok_b8: u32[8] = [0; 8];
        var draft_b8: u32[8] = [0; 8];
        var placer = Ink2Placer { heat: [], seen: [], free_bank: [], free_slot: [], swaps: 0, ram_reads: 0, pending: false };
        placer.heat.resize(total_exp, 0.0);
        placer.seen.resize(total_exp, 0);
        for i in 0..n_spare {
            placer.free_bank.push(4); placer.free_slot.push((host_b4 + i) as u32);
            placer.free_bank.push(5); placer.free_slot.push((host_b5 + i) as u32);
        }
        let swap_max = goose_env_i64("LG_INK_SWAPS", 8);
        var cand_b8: u32[8] = [0; 8];
        var cand_p: f32[8] = [0.8; 8];
        var top_val: f32[128] = [0.0; 128];
        var top_idx: u32[128] = [0; 128];
        var sel_gate: f32[>..] = []; sel_gate.resize(8 * 256, 0.0);
        let rows_env = goose_env_i64("LG_INK_ROWS", 0);
        let force_rows: i64 = if rows_env > 8 { 8 } else { rows_env };
        // Running verify time per window width, seeded with an RTX 5080's ratios and corrected as windows run
        var ver_ns: f64[9] = [0.0; 9];
        for n in 1..9 { ver_ns[n] = 1.0e6 * (12.0 + 2.0 * (n as f64)); }
        var prompt: u32[>..] = [];

        while true {
            prompt.resize(0, 0);
            var n_gen = if n_gen_in > 0 { n_gen_in } else { 128 };

            if serve_port > 0 {
                if !srv_next_chat(eng, srv_ctx, srv, srv_msgs, srv_req_max) { break; }
                let eff_lvl = srv_parse_reasoning_effort(srv_ctx.body);
                let eff_str: const u8[:] = if eff_lvl == 0 { "Thinking effort level: 0" }
                                           else if eff_lvl == 1 { "Thinking effort level: 0.2" }
                                           else if eff_lvl == 3 { "Thinking effort level: 0.9" }
                                           else { "Thinking effort level: 0.7" };
                var effort_emitted = false;
                for mi in 0..srv_msgs.roles.len {
                    let r = srv_msgs.roles[mi];
                    let mo = srv_msgs.offs[mi];
                    let ml = srv_msgs.lens[mi];
                    if !effort_emitted && r != 0 {
                        prompt.push(200002); prompt.push(200004);
                        bpe_encode(bpe, eff_str, prompt);
                        prompt.push(200010);
                        effort_emitted = true;
                    }
                    if r == 0 { prompt.push(200002); }
                    else if r == 1 { prompt.push(200000); }
                    else if r == 2 { prompt.push(200001); }
                    else { prompt.push(200003); }
                    prompt.push(200004);
                    bpe_encode(bpe, srv_msgs.text[mo..(mo + ml)], prompt);
                    prompt.push(200010);
                    if r == 2 { prompt.push(200006); }
                }
                if !effort_emitted {
                    prompt.push(200002); prompt.push(200004);
                    bpe_encode(bpe, eff_str, prompt);
                    prompt.push(200010);
                }
                prompt.push(200001);
                if eff_lvl == 0 { prompt.push(200004); }
                srv_trim_prompt(prompt, max_seq - 64);
                n_gen = srv_req_max;
            } else {
                var tf_tmp: u32[>..] = []; tf_tmp.resize(max_seq, 0);
                let tf_cnt = goose_load_tokens_file(tf_tmp, V);
                if tf_cnt < 0 { vk_shutdown(); return 1; }
                if tf_cnt > 0 {
                    for i in 0..tf_cnt { prompt.push(tf_tmp[i]); }
                } else {
                    prompt.push(200002); prompt.push(200004);
                    bpe_encode(bpe, "Thinking effort level: 0", prompt);
                    prompt.push(200010);
                    prompt.push(200000); prompt.push(200004);
                    if has_prompt { bpe_encode(bpe, user_prompt, prompt); }
                    else { bpe_encode(bpe, "Explain how gravity works in two sentences.", prompt); }
                    prompt.push(200010);
                    prompt.push(200001); prompt.push(200004);
                }
            }

            // 1. Batched B=8 Prompt Prefill + DFlash-2 Context Commit
            let t_pf0 = clock_ns();
            var pos: i64 = 0;
            var anchor: u32 = 0;
            let score_from = goose_score_from();
            var score_rows: f32[>..] = [];
            if score_from > 0 { score_rows.resize(8 * V, 0.0); }
            while pos < prompt.len {
                let cnt = if pos + 8 <= prompt.len { 8 } else { prompt.len - pos };
                for b in 0..8 {
                    let tid = if b < cnt { prompt[pos + b] } else { prompt[prompt.len - 1] };
                    ink2_embed_lookup_bf16(emb_bf16, tid, C, emb_one);
                    for i in 0..C { emb_b8[b * C + i] = emb_one[i]; }
                }
                vk_upload_f32(b8_emb_in, emb_b8);
                vk_upload_u32(b8_pos, [pos as u32, cnt as u32]);
                if placer.pending { placer.pending = false; if vk_dma_swap_wait() != 0 { return ink2_gpu_lost(); } }
                vk_cmd_select(1); let pf_v1 = vk_cmd_resubmit_timed();
                vk_cmd_select(4); let pf_v2 = vk_cmd_resubmit_timed();
                vk_upload_u32(df_pos, [pos as u32, cnt as u32]);
                vk_cmd_select(2);
                let pf_c = vk_cmd_resubmit_timed();
                if pf_v1 < 0.0 || pf_v2 < 0.0 || pf_c < 0.0 { return ink2_gpu_lost(); }
                if can_swap {
                    vk_download_u32(b8_uses, uses_now);
                    if !ink2_place_experts(placer, uses_now, slot_map, bank_bufs, blob_bytes, swap_max) { return ink2_gpu_lost(); }
                    if placer.pending { vk_upload_u32(b_slot_map, slot_map); }
                }
                if score_from > 0 && pos + cnt > score_from {
                    vk_download_f32(b8_logits, score_rows);
                    for b in 0..cnt {
                        if pos + b < score_from || pos + b + 1 >= prompt.len { continue; }
                        if goose_score_write(pos + b, prompt[pos + b + 1], score_rows[b * V .. (b + 1) * V]) == 0 {
                            print("llama.goose: writing --score-out failed");
                            vk_shutdown(); return 1;
                        }
                    }
                }
                if pos + cnt == prompt.len {
                    vk_download_u32(b8_out_tok, tok_b8);
                    gpu_stop_if_failed(false);
                    anchor = tok_b8[cnt - 1];
                }
                pos = pos + cnt;
            }
            let pf_ms = (clock_ns() - t_pf0) / 1000000;
            placer.ram_reads = 0;   // report the answer's numbers only
            placer.swaps = 0;

            // 2. DFlash-2 Speculative Decode Loop (draft 7 -> verify 8 -> accept 1..8 -> commit taps)
            let t_dec0 = clock_ns();
            var gen_toks: u32[>..] = [];
            var in_think = false;
            var hit_eos = (anchor == 200006 || anchor == 199999);
            if !hit_eos {
                gen_toks.push(anchor);
                if serve_port > 0 {
                    if anchor == 200008 {
                        in_think = true;
                        let _ = srv_emit_piece(srv_ctx, srv, "content", "<think>\n");
                    } else if anchor < 200000 {
                        srv_piece.resize(0, 0);
                        bsl_append_token(vocab_raw, tok_off, tok_len, anchor, srv_piece);
                        let _ = srv_emit_piece(srv_ctx, srv, "content", srv_piece);
                    }
                }
            }

            var rounds: i64 = 0;
            var total_acc: i64 = 0;
            var sum_draft_ns: f64 = 0.0;
            var sum_ver_ns: f64 = 0.0;
            var sum_cmt_ns: f64 = 0.0;
            var sum_rows: i64 = 0;
            while gen_toks.len < n_gen && !hit_eos && pos + 8 < max_seq {
                if serve_port > 0 && !srv.stream_alive { break; }
                // Draft 7 tokens from anchor at `pos`
                ink2_embed_lookup_bf16(emb_bf16, anchor, C, emb_one);
                vk_upload_f32(df_anchor_emb, emb_one);
                vk_upload_u32(df_pos, [pos as u32, 8]);
                vk_cmd_select(3);
                let dt_d = vk_cmd_resubmit_timed();
                sum_draft_ns = sum_draft_ns + dt_d;
                if sel.ok {
                    vk_download_f32(b_top_val, top_val);
                    vk_download_u32(b_top_idx, top_idx);
                    vk_download_f32(b_sel_gate, sel_gate);
                    ink2_select_path(sel, anchor, top_val, top_idx, sel_gate, cand_b8, cand_p);
                } else {
                    vk_download_u32(b8_out_tok, draft_b8);
                    gpu_stop_if_failed(false);
                    cand_b8[0] = anchor;
                    for b in 1..8 { cand_b8[b] = draft_b8[b]; }
                }
                let rows = if force_rows > 0 { force_rows } else { ink2_pick_rows(cand_p, dt_d, ver_ns) };

                // Verify [anchor, draft[1..rows-1]] in Slots 1 and 4
                for b in 0..8 {
                    ink2_embed_lookup_bf16(emb_bf16, cand_b8[b], C, emb_one);
                    for i in 0..C { emb_b8[b * C + i] = emb_one[i]; }
                }
                vk_upload_f32(b8_emb_in, emb_b8);
                vk_upload_u32(b8_pos, [pos as u32, rows as u32]);
                if placer.pending { placer.pending = false; if vk_dma_swap_wait() != 0 { return ink2_gpu_lost(); } }
                vk_cmd_select(1); let dt_v1 = vk_cmd_resubmit_timed();
                vk_cmd_select(4); let dt_v2 = vk_cmd_resubmit_timed();
                let dt_v = dt_v1 + dt_v2;
                sum_ver_ns = sum_ver_ns + dt_v;
                sum_rows = sum_rows + rows;
                ver_ns[rows] = ver_ns[rows] + (dt_v - ver_ns[rows]) * 0.1;
                vk_download_u32(b8_out_tok, tok_b8);
                gpu_stop_if_failed(false);
                if can_swap {
                    vk_download_u32(b8_uses, uses_now);
                    if !ink2_place_experts(placer, uses_now, slot_map, bank_bufs, blob_bytes, swap_max) { return ink2_gpu_lost(); }
                    if placer.pending { vk_upload_u32(b_slot_map, slot_map); }
                }
                if dt_d < 0.0 || dt_v1 < 0.0 || dt_v2 < 0.0 { return ink2_gpu_lost(); }

                // Greedy verification: compare each row's token against the next draft
                var n_acc: i64 = 1;
                for b in 0..(rows - 1) {
                    if tok_b8[b] == cand_b8[b + 1] {
                        n_acc = n_acc + 1;
                    } else {
                        break;
                    }
                }
                let next_anchor = tok_b8[n_acc - 1];

                // Commit `n_acc` accepted target taps to DFlash-2 KV cache
                vk_upload_u32(df_pos, [pos as u32, n_acc as u32]);
                vk_cmd_select(2);
                let dt_c = vk_cmd_resubmit_timed();
                sum_cmt_ns = sum_cmt_ns + dt_c;
                if dt_c < 0.0 { return ink2_gpu_lost(); }

                pos = pos + n_acc;
                rounds = rounds + 1;
                total_acc = total_acc + n_acc;

                // Emit newly accepted tokens: cand_b8[1..n_acc-1] + next_anchor
                for b in 1..n_acc {
                    let nt = cand_b8[b];
                    if nt == 200006 || nt == 199999 {
                        if serve_port > 0 && in_think {
                            in_think = false;
                            let _ = srv_emit_piece(srv_ctx, srv, "content", "\n</think>\n");
                        }
                        hit_eos = true; break;
                    }
                    if gen_toks.len >= n_gen { break; }
                    gen_toks.push(nt);
                    if serve_port > 0 {
                        if nt == 200008 {
                            in_think = true;
                            if !srv_emit_piece(srv_ctx, srv, "content", "<think>\n") { hit_eos = true; break; }
                        } else if nt == 200010 {
                            if in_think {
                                in_think = false;
                                if !srv_emit_piece(srv_ctx, srv, "content", "\n</think>\n\n") { hit_eos = true; break; }
                            } else {
                                if !srv_emit_piece(srv_ctx, srv, "content", "\n\n") { hit_eos = true; break; }
                            }
                        } else if nt < 200000 {
                            srv_piece.resize(0, 0);
                            bsl_append_token(vocab_raw, tok_off, tok_len, nt, srv_piece);
                            if !srv_emit_piece(srv_ctx, srv, "content", srv_piece) { hit_eos = true; break; }
                        }
                    }
                }
                if !hit_eos && gen_toks.len < n_gen {
                    if next_anchor == 200006 || next_anchor == 199999 {
                        if serve_port > 0 && in_think {
                            in_think = false;
                            let _ = srv_emit_piece(srv_ctx, srv, "content", "\n</think>\n");
                        }
                        hit_eos = true;
                    } else {
                        gen_toks.push(next_anchor);
                        if serve_port > 0 {
                            if next_anchor == 200008 {
                                in_think = true;
                                if !srv_emit_piece(srv_ctx, srv, "content", "<think>\n") { hit_eos = true; }
                            } else if next_anchor == 200010 {
                                if in_think {
                                    in_think = false;
                                    if !srv_emit_piece(srv_ctx, srv, "content", "\n</think>\n\n") { hit_eos = true; }
                                } else {
                                    if !srv_emit_piece(srv_ctx, srv, "content", "\n\n") { hit_eos = true; }
                                }
                            } else if next_anchor < 200000 {
                                srv_piece.resize(0, 0);
                                bsl_append_token(vocab_raw, tok_off, tok_len, next_anchor, srv_piece);
                                if !srv_emit_piece(srv_ctx, srv, "content", srv_piece) { hit_eos = true; }
                            }
                        }
                    }
                }
                anchor = next_anchor;
            }
            let dec_ms = (clock_ns() - t_dec0) / 1000000;
            if placer.pending { placer.pending = false; if vk_dma_swap_wait() != 0 { return ink2_gpu_lost(); } }

            if serve_port > 0 {
                srv_finish_chat(eng, srv_ctx, srv, hit_eos, prompt.len, gen_toks.len, gen_toks.len, pf_ms as f64, dec_ms as f64);
            } else {
                var out_txt: u8[>..] = [];
                for i in 0..gen_toks.len {
                    let gt = gen_toks[i];
                    if gt == 200010 { format(out_txt, "\n\n"); }
                    else if gt < 200000 { bsl_append_token(vocab_raw, tok_off, tok_len, gt, out_txt); }
                }
                print(out_txt);
                let dec_cnt = if gen_toks.len > 1 { gen_toks.len - 1 } else { 1 };
                let tps = if dec_ms > 0 { ((dec_cnt as f64) * 1000.0) / (dec_ms as f64) } else { 0.0 };
                let avg_a = if rounds > 0 { (total_acc as f64) / (rounds as f64) } else { 0.0 };
                let r_f = if rounds > 0 { rounds as f64 } else { 1.0 };
                var sm: u8[>..] = [];
                format(sm, "GPU Inkling-2 + DFlash-2: ", prompt.len, " prompt tok (", pf_ms, " ms), ", gen_toks.len, " gen tok in ", dec_ms, " ms (", tps, " tok/s, avg ", avg_a, " tok/round of ", (sum_rows as f64) / (if rounds > 0 { rounds as f64 } else { 1.0 }), " checked, ", (placer.ram_reads as f64) / (if rounds > 0 { rounds as f64 } else { 1.0 }), " RAM reads, ", placer.swaps, " expert swaps; draft=", (sum_draft_ns / 1.0e6 / r_f), " ms, verify=", (sum_ver_ns / 1.0e6 / r_f), " ms, commit=", (sum_cmt_ns / 1.0e6 / r_f), " ms)");
                print(sm);
                if do_profile {
                    let t_pq = bsl_bench_pipe(p8_pq_l[6], 1638, 1, 1, 5);
                    let t_gu_v = bsl_bench_pipe(p8_moe_gu[6], if use_fp4_cu { 36 } else { 288 }, 64, if use_fp4_cu { 2 } else { 1 }, 5);
                    let t_dn_v = bsl_bench_pipe(p8_moe_dn[6], if use_fp4_cu { 72 } else { 576 }, 64, 1, 5);
                    let t_gu_p = bsl_bench_pipe(p8_moe_gu[0], if use_fp4_cu { 36 } else { 288 }, 64, if use_fp4_cu { 2 } else { 1 }, 5);
                    let t_dn_p = bsl_bench_pipe(p8_moe_dn[0], if use_fp4_cu { 72 } else { 576 }, 64, 1, 5);
                    let t_rt   = bsl_bench_pipe(p8_router[6], 128, 1, 1, 5);
                    let t_ap   = bsl_bench_pipe(prof_ap, 8, 8, 1, 5);
                    let t_ad   = bsl_bench_pipe(prof_at, 8, b8_full_chunks as u32, 1, 5) + bsl_bench_pipe(prof_ad, 24, 8, 1, 5);
                    let t_pc   = bsl_bench_pipe(prof_pc, 9, 8, 1, 5);
                    let t_qmd  = bsl_bench_pipe(p8_qmd, 2304, 1, 1, 5);
                    let t_lmh  = bsl_bench_pipe(p8_lmh, ((V + 3) / 4) as u32, 1, 1, 5);
                    var pm: u8[>..] = [];
                    format(pm, "  B=8 profile (ms/call): Qproj=", t_pq, " GU(core)=", t_gu_v, " DN(core)=", t_dn_v, " GU(pre)=", t_gu_p, " DN(pre)=", t_dn_p, " Router=", t_rt, " Prep=", t_ap, " Attn=", t_ad, " PostConv=", t_pc, " Qmid=", t_qmd, " LMhead=", t_lmh, " (last_pipe=", p_df_lmh, ")");
                    print(pm);
                }
                break;
            }
        }
        return 0;
    }

    // 6. Runtime scratch buffers (B=1 fallback when DFlash-2 is absent)
    let b_emb_in      = vk_buf_create(C * 4);
    let b_pos         = vk_buf_create(4);
    let b_states      = vk_buf_create(9 * C * 4);     // 0:X0, 1:Pre, 2:I12a, 3:I12b, 4:BankOut, 5:I18, 6:H0, 7:H1, 8:Resid
    let b_resid_dummy = vk_buf_create(C * 4);
    let b_loop_msgs   = vk_buf_create(48 * C * 4);
    let b_mix         = vk_buf_create(3 * C * 4);
    let b_xq          = vk_buf_create(3 * C * 4);
    let b_xq_q8       = vk_buf_create(3 * (C / 4) * 4);
    let b_xq_d        = vk_buf_create(3 * (C / 16) * 4);
    let b_ctrl_pair   = vk_buf_create(4608 * 4);
    let b_ctrl_z      = vk_buf_create(64 * 4);
    let b_ctrl_gain   = vk_buf_create(C * 4);
    let b_ctrl_forget = vk_buf_create(C * 4);
    let b_y_proj      = vk_buf_create(8664 * 4);      // Q(3072)+Gate(3072)+Rel(384)+Sink(24)+K(1024)+Ktaps(32)+V(1024)+Vtaps(32)
    let b_q_out       = vk_buf_create(3072 * 4);
    let b_r_out       = vk_buf_create(384 * 4);
    let b_sink_out    = vk_buf_create(24 * 4);
    let b_att_out     = vk_buf_create(3072 * 4);
    let b_att_q8_act  = vk_buf_create((3072 / 4) * 4);
    let b_att_d_act   = vk_buf_create((3072 / 16) * 4);
    let b_o_out       = vk_buf_create(C * 4);
    let b_ffn_in      = vk_buf_create(C * 4);
    let b_ffn_q8      = vk_buf_create((C / 4) * 4);
    let b_ffn_d       = vk_buf_create((C / 16) * 4);
    let b_top_ids     = vk_buf_create(8 * 4);
    let b_top_w       = vk_buf_create(8 * 4);
    let b_moe_mid     = vk_buf_create(8 * 1152 * 4);
    let b_mid_q8      = vk_buf_create(8 * (1152 / 4) * 4);
    let b_mid_d       = vk_buf_create(8 * (1152 / 16) * 4);
    let b_moe_out     = vk_buf_create(C * 4);
    let b_logits      = vk_buf_create(V * 4);
    let b_pval        = vk_buf_create(64 * 4);
    let b_pidx        = vk_buf_create(64 * 4);
    let b_out_tok     = vk_buf_create(4);

    // Reusable Q8_1 group-16 quantizer pipelines
    let c_qx1 = bsl_u32_4(2304, 0, 0, 0);
    let p_q_xq1 = ink2_pipe(SHADER_INK2_QUANT_Q8_16, SHADER_INK2_QUANT_Q8_16_PTX, SHADER_INK2_QUANT_Q8_16_HIP, 2, 2);
    vk_pipe_bind(p_q_xq1, [b_xq, c_qx1], [b_xq_q8, b_xq_d]);

    let c_qx3 = bsl_u32_4(6912, 0, 0, 0);
    let p_q_xq3 = ink2_pipe(SHADER_INK2_QUANT_Q8_16, SHADER_INK2_QUANT_Q8_16_PTX, SHADER_INK2_QUANT_Q8_16_HIP, 2, 2);
    vk_pipe_bind(p_q_xq3, [b_xq, c_qx3], [b_xq_q8, b_xq_d]);

    let c_qat = bsl_u32_4(3072, 0, 0, 0);
    let p_q_att = ink2_pipe(SHADER_INK2_QUANT_Q8_16, SHADER_INK2_QUANT_Q8_16_PTX, SHADER_INK2_QUANT_Q8_16_HIP, 2, 2);
    vk_pipe_bind(p_q_att, [b_att_out, c_qat], [b_att_q8_act, b_att_d_act]);

    let c_qfn = bsl_u32_4(2304, 0, 0, 0);
    let p_q_ffn = ink2_pipe(SHADER_INK2_QUANT_Q8_16, SHADER_INK2_QUANT_Q8_16_PTX, SHADER_INK2_QUANT_Q8_16_HIP, 2, 2);
    vk_pipe_bind(p_q_ffn, [b_ffn_in, c_qfn], [b_ffn_q8, b_ffn_d]);

    let c_qmd = bsl_u32_4(9216, 0, 0, 0);
    let p_q_mid = ink2_pipe(SHADER_INK2_QUANT_Q8_16, SHADER_INK2_QUANT_Q8_16_PTX, SHADER_INK2_QUANT_Q8_16_HIP, 2, 2);
    vk_pipe_bind(p_q_mid, [b_moe_mid, c_qmd], [b_mid_q8, b_mid_d]);

    // 7. Pre-record the full 48-visit forward pass + LM head + argmax into Vulkan Command Buffer Slot 0!
    vk_cmd_select(0);
    vk_cmd_begin_reusable();

    // Embed RMSNorm -> States[0] (X0)
    let c_emb_norm = bsl_u32_2(0, 0);
    let p_emb_norm = ink2_pipe(SHADER_INK2_RMSNORM, SHADER_INK2_RMSNORM_PTX, SHADER_INK2_RMSNORM_HIP, 3, 1);
    vk_pipe_bind(p_emb_norm, [b_emb_in, b_norms, c_emb_norm], [b_states]);
    vk_cmd_dispatch(p_emb_norm, 1, 1, 1);
    vk_cmd_barrier();

    // Exact walk.cpp state-slot schedule
    var blocks: u32[5] = [0; 5];
    var n_blocks: i64 = 0;
    var pre_blocks: u32[5] = [0; 5];
    var pre_n_blocks: i64 = 0;
    var hid: u32 = 0; // X0

    // Per-layer MoE & Q8 projection pipelines (reused across loop passes to stay well under Vulkan pool limits)
    var p_router: i64[24] = [-1; 24];
    var p_moe_gu: i64[24] = [-1; 24];
    var p_moe_dn: i64[24] = [-1; 24];
    var p_pq_l: i64[24] = [-1; 24];
    var p_po_l: i64[24] = [-1; 24];
    var p_pk_p0: i64[24] = [-1; 24];
    var p_pv_p0: i64[24] = [-1; 24];
    var p_pk_pm: i64[12] = [-1; 12];
    var p_pv_pm: i64[12] = [-1; 12];

    for l in 0..L {
        let full = ink2_is_full_layer(l);
        let kv_rows: u32 = if full { 1056 } else { 1024 };
        let cl_cfg = bsl_u32_1(l as u32);
        p_router[l] = ink2_pipe(SHADER_INK2_ROUTER_TOP8, SHADER_INK2_ROUTER_TOP8_PTX, SHADER_INK2_ROUTER_TOP8_HIP, 4, 2);
        vk_pipe_bind(p_router[l], [b_ffn_in, b_router, b_bias, cl_cfg], [b_top_ids, b_top_w]);
        p_moe_gu[l] = ink2_pipe(SHADER_INK2_MOE_NVFP4_GU, SHADER_INK2_MOE_NVFP4_GU_PTX, SHADER_INK2_MOE_NVFP4_GU_HIP, 13, 1);
        vk_pipe_bind(p_moe_gu[l], [b_ffn_q8, b_ffn_d, b_top_ids, b_slot_map, bank_bufs[0], bank_bufs[1], bank_bufs[2], bank_bufs[3], bank_bufs[4], bank_bufs[5], b_ue4m3, b_pair_lut, cl_cfg], [b_moe_mid]);
        p_moe_dn[l] = ink2_pipe(SHADER_INK2_MOE_NVFP4_DN, SHADER_INK2_MOE_NVFP4_DN_PTX, SHADER_INK2_MOE_NVFP4_DN_HIP, 14, 1);
        vk_pipe_bind(p_moe_dn[l], [b_mid_q8, b_mid_d, b_top_ids, b_top_w, b_slot_map, bank_bufs[0], bank_bufs[1], bank_bufs[2], bank_bufs[3], bank_bufs[4], bank_bufs[5], b_ue4m3, b_pair_lut, cl_cfg], [b_moe_out]);

        let c_pq = ink2_u32_6(6552, 2304, l_qw[l], l_qs[l], 0, 0);
        p_pq_l[l] = ink2_pipe(SHADER_INK2_GEMV_Q8, SHADER_INK2_GEMV_Q8_PTX, SHADER_INK2_GEMV_Q8_HIP, 5, 1);
        vk_pipe_bind(p_pq_l[l], [b_xq_q8, b_xq_d, b_att_q8, b_att_sc, c_pq], [b_y_proj]);

        let c_po = ink2_u32_6(2304, 3072, l_ow[l], l_os[l], 0, 0);
        p_po_l[l] = ink2_pipe(SHADER_INK2_GEMV_Q8, SHADER_INK2_GEMV_Q8_PTX, SHADER_INK2_GEMV_Q8_HIP, 5, 1);
        vk_pipe_bind(p_po_l[l], [b_att_q8_act, b_att_d_act, b_att_q8, b_att_sc, c_po], [b_o_out]);

        let xk0: u32 = if full { 576 } else { 0 };
        let xv0: u32 = if full { 1152 } else { 0 };
        let c_pk0 = ink2_u32_6(kv_rows, 2304, l_kw[l], l_ks[l], xk0, 6552);
        p_pk_p0[l] = ink2_pipe(SHADER_INK2_GEMV_Q8, SHADER_INK2_GEMV_Q8_PTX, SHADER_INK2_GEMV_Q8_HIP, 5, 1);
        vk_pipe_bind(p_pk_p0[l], [b_xq_q8, b_xq_d, b_att_q8, b_att_sc, c_pk0], [b_y_proj]);

        let c_pv0 = ink2_u32_6(kv_rows, 2304, l_vw[l], l_vs[l], xv0, 7608);
        p_pv_p0[l] = ink2_pipe(SHADER_INK2_GEMV_Q8, SHADER_INK2_GEMV_Q8_PTX, SHADER_INK2_GEMV_Q8_HIP, 5, 1);
        vk_pipe_bind(p_pv_p0[l], [b_xq_q8, b_xq_d, b_att_q8, b_att_sc, c_pv0], [b_y_proj]);

        if l >= 6 && l < 18 {
            let cl = l - 6;
            if full {
                p_pk_pm[cl] = p_pk_p0[l];
                p_pv_pm[cl] = p_pv_p0[l];
            } else {
                let c_pkm = ink2_u32_6(kv_rows, 2304, l_kw[l], l_ks[l], 576, 6552);
                p_pk_pm[cl] = ink2_pipe(SHADER_INK2_GEMV_Q8, SHADER_INK2_GEMV_Q8_PTX, SHADER_INK2_GEMV_Q8_HIP, 5, 1);
                vk_pipe_bind(p_pk_pm[cl], [b_xq_q8, b_xq_d, b_att_q8, b_att_sc, c_pkm], [b_y_proj]);
                let c_pvm = ink2_u32_6(kv_rows, 2304, l_vw[l], l_vs[l], 1152, 7608);
                p_pv_pm[cl] = ink2_pipe(SHADER_INK2_GEMV_Q8, SHADER_INK2_GEMV_Q8_PTX, SHADER_INK2_GEMV_Q8_HIP, 5, 1);
                vk_pipe_bind(p_pv_pm[cl], [b_xq_q8, b_xq_d, b_att_q8, b_att_sc, c_pvm], [b_y_proj]);
            }
        }
    }

    // Per-core-layer (12) x 4 controller pipelines (reused across pass 1 and pass 2)
    var p_cp_c: i64[48] = [-1; 48];
    var p_dn_c: i64[48] = [-1; 48];
    var p_gn_c: i64[48] = [-1; 48];
    var p_fg_c: i64[48] = [-1; 48];
    var p_cb_c: i64[48] = [-1; 48];
    for cl in 0..12 {
        let l = 6 + cl;
        let full = ink2_is_full_layer(l);
        let n_att_idx: u32 = (2 + l * 4) as u32;
        for s in 0..4 {
            let ci = cl * 4 + s;
            let dslot: u32 = if s < 3 && full { s as u32 } else { 0 };
            let mslot: u32 = ci as u32;
            let c_cp = bsl_u32_2(dslot, mslot);
            p_cp_c[ci] = ink2_pipe(SHADER_INK2_CTRL_PAIR_NORM, SHADER_INK2_CTRL_PAIR_NORM_PTX, SHADER_INK2_CTRL_PAIR_NORM_HIP, 3, 1);
            vk_pipe_bind(p_cp_c[ci], [b_mix, b_loop_msgs, c_cp], [b_ctrl_pair]);

            let c_dn = bsl_u32_5(64, 4608, c_down[ci], 0, 0);
            p_dn_c[ci] = ink2_pipe(SHADER_INK2_GEMV_F16, SHADER_INK2_GEMV_F16_PTX, SHADER_INK2_GEMV_F16_HIP, 3, 1);
            vk_pipe_bind(p_dn_c[ci], [b_ctrl_pair, b_ctrl_f16, c_dn], [b_ctrl_z]);

            let c_gn = bsl_u32_5(2304, 64, c_gain[ci], 0, 0);
            p_gn_c[ci] = ink2_pipe(SHADER_INK2_GEMV_F16, SHADER_INK2_GEMV_F16_PTX, SHADER_INK2_GEMV_F16_HIP, 3, 1);
            vk_pipe_bind(p_gn_c[ci], [b_ctrl_z, b_ctrl_f16, c_gn], [b_ctrl_gain]);

            let c_fg = bsl_u32_5(2304, 64, c_fget[ci], 0, 0);
            p_fg_c[ci] = ink2_pipe(SHADER_INK2_GEMV_F16, SHADER_INK2_GEMV_F16_PTX, SHADER_INK2_GEMV_F16_HIP, 3, 1);
            vk_pipe_bind(p_fg_c[ci], [b_ctrl_z, b_ctrl_f16, c_fg], [b_ctrl_forget]);

            let out_s: u32 = if s < 3 { s as u32 } else { 0 };
            let out_buf: i64 = if s < 3 { b_xq } else { b_ffn_in };
            let c_cb = bsl_u32_4(dslot, mslot, n_att_idx + (s as u32), out_s);
            p_cb_c[ci] = ink2_pipe(SHADER_INK2_CTRL_BLEND_NORM, SHADER_INK2_CTRL_BLEND_NORM_PTX, SHADER_INK2_CTRL_BLEND_NORM_HIP, 6, 1);
            vk_pipe_bind(p_cb_c[ci], [b_mix, b_loop_msgs, b_ctrl_gain, b_ctrl_forget, b_norms, c_cb], [out_buf]);
        }
    }

    for v in 0..48 {
        let l = visit_layer[v];
        let pass = visit_pass[v];
        let full = ink2_is_full_layer(l);
        let boundary = (l % 6) == 0;
        let has_msgs = pass > 0;

        if l == 6 {
            if pass == 0 {
                pre_n_blocks = n_blocks;
                for i in 0..n_blocks { pre_blocks[i] = blocks[i]; }
            } else {
                n_blocks = pre_n_blocks;
                for i in 0..n_blocks { blocks[i] = pre_blocks[i]; }
                // Compute all 48 loop messages once at start of pass > 0!
                let mid_prev: u32 = if ((pass - 1) % 2) != 0 { 3 } else { 2 }; // I12b : I12a
                let bank_out: u32 = 4;
                let c_lm = ink2_u32_11(2, 48, mid_prev, bank_out, 0, 0, 0, q_loop_base as u32, 0, 0, 0);
                let p_lm = ink2_pipe(SHADER_INK2_MIX_NORM, SHADER_INK2_MIX_NORM_PTX, SHADER_INK2_MIX_NORM_HIP, 4, 1);
                vk_pipe_bind(p_lm, [b_states, b_queries, b_norms, c_lm], [b_loop_msgs]);
                vk_cmd_dispatch(p_lm, 48, 1, 1);
                vk_cmd_barrier();
            }
        }

        // Determine output slot (matching walk.cpp lines 36-40)
        var out_slot: u32 = 0;
        if v + 1 < 48 {
            let nl = visit_layer[v + 1];
            let np = visit_pass[v + 1];
            if nl == 6 { out_slot = if np == 0 { 1 } else { 4 }; }            // Pre : BankOut
            else if nl == 12 { out_slot = if (np % 2) != 0 { 3 } else { 2 }; } // I12b : I12a
            else if nl == 18 { out_slot = 5; }                                 // I18
            else { out_slot = if hid == 6 { 7 } else { 6 }; }                  // H1 : H0
        } else {
            out_slot = if hid == 6 { 7 } else { 6 };
        }

        // Attention input mix (and loop controllers if pass > 0)
        var aslots: u32[5] = [0; 5];
        for i in 0..n_blocks { aslots[i] = blocks[i]; }
        aslots[n_blocks] = hid;
        let an: u32 = (n_blocks + 1) as u32;
        let nq: u32 = if full { 3 } else { 1 };
        let q_att_idx: u32 = (1 + l * 3) as u32;
        let n_att_idx: u32 = (2 + l * 4) as u32;

        if !has_msgs {
            let c_am = ink2_u32_11(an, nq, aslots[0], aslots[1], aslots[2], aslots[3], aslots[4], q_att_idx, n_att_idx, 1, 0);
            let p_am = ink2_pipe(SHADER_INK2_MIX_NORM, SHADER_INK2_MIX_NORM_PTX, SHADER_INK2_MIX_NORM_HIP, 4, 1);
            vk_pipe_bind(p_am, [b_states, b_queries, b_norms, c_am], [b_xq]);
            vk_cmd_dispatch(p_am, nq, 1, 1);
            vk_cmd_barrier();
        } else {
            let c_am = ink2_u32_11(an, nq, aslots[0], aslots[1], aslots[2], aslots[3], aslots[4], q_att_idx, n_att_idx, 0, 0);
            let p_am = ink2_pipe(SHADER_INK2_MIX_NORM, SHADER_INK2_MIX_NORM_PTX, SHADER_INK2_MIX_NORM_HIP, 4, 1);
            vk_pipe_bind(p_am, [b_states, b_queries, b_norms, c_am], [b_mix]);
            vk_cmd_dispatch(p_am, nq, 1, 1);
            vk_cmd_barrier();

            let cl = l - 6;
            for s in 0..3 {
                let ci = cl * 4 + s;
                vk_cmd_dispatch(p_cp_c[ci], 1, 1, 1);
                vk_cmd_barrier();
                vk_cmd_dispatch(p_dn_c[ci], 16, 1, 1);
                vk_cmd_barrier();
                vk_cmd_dispatch(p_gn_c[ci], 576, 1, 1);
                vk_cmd_dispatch(p_fg_c[ci], 576, 1, 1);
                vk_cmd_barrier();
                vk_cmd_dispatch(p_cb_c[ci], 1, 1, 1);
                vk_cmd_barrier();
            }
        }

        // Quantize b_xq -> b_xq_q8/b_xq_d, then run Q/Gate/Rel/Sink, K, V DP4A projections
        if full || has_msgs {
            vk_cmd_dispatch(p_q_xq3, 216, 1, 1);
        } else {
            vk_cmd_dispatch(p_q_xq1, 72, 1, 1);
        }
        vk_cmd_barrier();
        let kv_rows: u32 = if full { 1056 } else { 1024 };
        vk_cmd_dispatch(p_pq_l[l], 1638, 1, 1);
        if has_msgs {
            vk_cmd_dispatch(p_pk_pm[l - 6], kv_rows / 4, 1, 1);
            vk_cmd_dispatch(p_pv_pm[l - 6], kv_rows / 4, 1, 1);
        } else {
            vk_cmd_dispatch(p_pk_p0[l], kv_rows / 4, 1, 1);
            vk_cmd_dispatch(p_pv_p0[l], kv_rows / 4, 1, 1);
        }
        vk_cmd_barrier();

        // Attention Prep (ShortConv K/V, clip Q/K/Rel, write KV cache + conv rings)
        let is_full_u: u32 = if full { 1 } else { 0 };
        let c_ap = bsl_u32_5(l as u32, v as u32, is_full_u, visit_kv_cap[v], visit_kv_base[v]);
        let p_ap = ink2_pipe(SHADER_INK2_ATTN_PREP, SHADER_INK2_ATTN_PREP_PTX, SHADER_INK2_ATTN_PREP_HIP, 7, 7);
        vk_pipe_bind(p_ap, [b_y_proj, b_k_conv, b_v_conv, b_q_clip, b_r_clip, b_pos, c_ap],
                           [b_k_ring, b_v_ring, b_k_cache, b_v_cache, b_q_out, b_r_out, b_sink_out]);
        vk_cmd_dispatch(p_ap, 8, 1, 1);
        vk_cmd_barrier();

        // Attention Decode (24 heads, SWA/Full, Rel bias, Sink, Output Gate)
        let c_ad = bsl_u32_4(l as u32, is_full_u, visit_kv_cap[v], visit_kv_base[v]);
        let p_ad = ink2_pipe(SHADER_INK2_ATTN_DECODE, SHADER_INK2_ATTN_DECODE_PTX, SHADER_INK2_ATTN_DECODE_HIP, 9, 1);
        vk_pipe_bind(p_ad, [b_q_out, b_r_out, b_sink_out, b_y_proj, b_rel_tbl, b_k_cache, b_v_cache, b_pos, c_ad], [b_att_out]);
        vk_cmd_dispatch(p_ad, 24, 1, 1);
        vk_cmd_barrier();

        // Output projection (2304 x 3072 DP4A)
        vk_cmd_dispatch(p_q_att, 96, 1, 1);
        vk_cmd_barrier();
        vk_cmd_dispatch(p_po_l[l], 576, 1, 1);
        vk_cmd_barrier();

        // Post-Attention 4-tap ShortConv + Residual -> States[8] (Resid)
        let add_m: u32 = if boundary { 0 } else { 1 };
        let c_pc1 = ink2_u32_6(l as u32, v as u32, add_m, hid, 1, 8);
        let p_pc1 = ink2_pipe(SHADER_INK2_POST_CONV, SHADER_INK2_POST_CONV_PTX, SHADER_INK2_POST_CONV_HIP, 4, 3);
        vk_pipe_bind(p_pc1, [b_o_out, b_att_pc, b_pos, c_pc1], [b_a_ring, b_states, b_resid_dummy]);
        vk_cmd_dispatch(p_pc1, 9, 1, 1);
        vk_cmd_barrier();

        // FFN input mix: if boundary, [blocks..., hid, 8]; else [blocks..., 8]
        var fslots: u32[5] = [0; 5];
        var fn_cnt: i64 = 0;
        for i in 0..n_blocks { fslots[fn_cnt] = blocks[i]; fn_cnt = fn_cnt + 1; }
        if boundary { fslots[fn_cnt] = hid; fn_cnt = fn_cnt + 1; }
        fslots[fn_cnt] = 8; fn_cnt = fn_cnt + 1;

        let q_ffn_idx: u32 = (q_ffn_base + l) as u32;
        let n_ffn_idx: u32 = (2 + l * 4 + 3) as u32;

        if !has_msgs {
            let c_fm = ink2_u32_11(fn_cnt as u32, 1, fslots[0], fslots[1], fslots[2], fslots[3], fslots[4], q_ffn_idx, n_ffn_idx, 1, 0);
            let p_fm = ink2_pipe(SHADER_INK2_MIX_NORM, SHADER_INK2_MIX_NORM_PTX, SHADER_INK2_MIX_NORM_HIP, 4, 1);
            vk_pipe_bind(p_fm, [b_states, b_queries, b_norms, c_fm], [b_ffn_in]);
            vk_cmd_dispatch(p_fm, 1, 1, 1);
            vk_cmd_barrier();
        } else {
            let c_fm = ink2_u32_11(fn_cnt as u32, 1, fslots[0], fslots[1], fslots[2], fslots[3], fslots[4], q_ffn_idx, n_ffn_idx, 0, 0);
            let p_fm = ink2_pipe(SHADER_INK2_MIX_NORM, SHADER_INK2_MIX_NORM_PTX, SHADER_INK2_MIX_NORM_HIP, 4, 1);
            vk_pipe_bind(p_fm, [b_states, b_queries, b_norms, c_fm], [b_mix]);
            vk_cmd_dispatch(p_fm, 1, 1, 1);
            vk_cmd_barrier();

            let cl = l - 6;
            let ci = cl * 4 + 3;
            vk_cmd_dispatch(p_cp_c[ci], 1, 1, 1);
            vk_cmd_barrier();
            vk_cmd_dispatch(p_dn_c[ci], 16, 1, 1);
            vk_cmd_barrier();
            vk_cmd_dispatch(p_gn_c[ci], 576, 1, 1);
            vk_cmd_dispatch(p_fg_c[ci], 576, 1, 1);
            vk_cmd_barrier();
            vk_cmd_dispatch(p_cb_c[ci], 1, 1, 1);
            vk_cmd_barrier();
        }

        // MoE Router + Q8_1 quantize + NVFP4 DP4A Gate/Up/SwiGLU + Q8_1 quantize + Down
        vk_cmd_dispatch(p_router[l], 1, 1, 1);
        vk_cmd_dispatch(p_q_ffn, 72, 1, 1);
        vk_cmd_barrier();
        vk_cmd_dispatch(p_moe_gu[l], 288, 8, 1);
        vk_cmd_barrier();
        vk_cmd_dispatch(p_q_mid, 288, 1, 1);
        vk_cmd_barrier();
        vk_cmd_dispatch(p_moe_dn[l], 576, 1, 1);
        vk_cmd_barrier();

        // Post-FFN 4-tap ShortConv + Resid (States[8]) -> States[out_slot]
        let c_pc2 = ink2_u32_6(l as u32, v as u32, 1, 8, 1, out_slot);
        let p_pc2 = ink2_pipe(SHADER_INK2_POST_CONV, SHADER_INK2_POST_CONV_PTX, SHADER_INK2_POST_CONV_HIP, 4, 3);
        vk_pipe_bind(p_pc2, [b_moe_out, b_ffn_pc, b_pos, c_pc2], [b_f_ring, b_states, b_resid_dummy]);
        vk_cmd_dispatch(p_pc2, 9, 1, 1);
        vk_cmd_barrier();

        // Advance walk state
        if boundary {
            blocks[n_blocks] = hid;
            n_blocks = n_blocks + 1;
        }
        if v + 1 < 48 && visit_layer[v + 1] == 6 {
            hid = 1; // Pre
        } else {
            hid = out_slot;
        }
    }

    // Final Head: mix [blocks..., hid] with output_res_query (0) + output_norm (1) -> b_ffn_in
    var hslots: u32[5] = [0; 5];
    for i in 0..n_blocks { hslots[i] = blocks[i]; }
    hslots[n_blocks] = hid;
    let c_hm = ink2_u32_11((n_blocks + 1) as u32, 1, hslots[0], hslots[1], hslots[2], hslots[3], hslots[4], 0, 1, 1, 0);
    let p_hm = ink2_pipe(SHADER_INK2_MIX_NORM, SHADER_INK2_MIX_NORM_PTX, SHADER_INK2_MIX_NORM_HIP, 4, 1);
    vk_pipe_bind(p_hm, [b_states, b_queries, b_norms, c_hm], [b_ffn_in]);
    vk_cmd_dispatch(p_hm, 1, 1, 1);
    vk_cmd_barrier();

    // LM Head Q8_0 DP4A GEMV (200058 x 2304)
    vk_cmd_dispatch(p_q_ffn, 72, 1, 1);
    vk_cmd_barrier();
    let c_lmh = ink2_u32_6(V as u32, 2304, 0, 0, 0, 0);
    let p_lmh = ink2_pipe(SHADER_INK2_GEMV_Q8, SHADER_INK2_GEMV_Q8_PTX, SHADER_INK2_GEMV_Q8_HIP, 5, 1);
    vk_pipe_bind(p_lmh, [b_ffn_q8, b_ffn_d, b_lm_q8, b_lm_sc, c_lmh], [b_logits]);
    vk_cmd_dispatch(p_lmh, ((V + 3) / 4) as u32, 1, 1);
    vk_cmd_barrier();

    // Argmax P1 + P2
    let c_am1 = bsl_u32_1(V as u32);
    let p_am1 = ink2_pipe(SHADER_INK2_ARGMAX_P1, SHADER_INK2_ARGMAX_P1_PTX, SHADER_INK2_ARGMAX_P1_HIP, 2, 2);
    vk_pipe_bind(p_am1, [b_logits, c_am1], [b_pval, b_pidx]);
    vk_cmd_dispatch(p_am1, 64, 1, 1);
    vk_cmd_barrier();

    let p_am2 = ink2_pipe(SHADER_INK2_ARGMAX_P2, SHADER_INK2_ARGMAX_P2_PTX, SHADER_INK2_ARGMAX_P2_HIP, 2, 1);
    vk_pipe_bind(p_am2, [b_pval, b_pidx], [b_out_tok]);
    vk_cmd_dispatch(p_am2, 1, 1, 1);
    vk_cmd_end();

    let load_ms = (clock_ns() - t_start) / 1000000;
    var lm_msg: u8[>..] = [];
    if goose_has_tokens_file() != 0 {
        print("llama.goose [inkling2]: --tokens-file needs --dflash auto");
        vk_shutdown(); return 1;
    }
    if vk_failed() != 0 {
        print("llama.goose [inkling2]: GPU setup failed, most likely for lack of GPU memory. Close other GPU programs or lower --max-seq.");
        vk_shutdown(); return 1;
    }
    format(lm_msg, "llama.goose [inkling2]: loaded in ", load_ms, " ms (24L/48V, NVFP4 ", n_hot, "/", total_exp, " VRAM experts, max_seq=", max_seq, ")");
    print(lm_msg);

    // Server / CLI loop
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
        if !srv_start(eng, srv, serve_port, "inkling-2-mini", "Inkling-2-Mini NVFP4") { return 1; }
    }

    var emb_row: f32[>..] = [];
    emb_row.resize(C, 0.0);
    var tok_out: u32[1] = [0];
    var prompt: u32[>..] = [];

    while true {
        prompt.resize(0, 0);
        var n_gen = if n_gen_in > 0 { n_gen_in } else { 128 };

        if serve_port > 0 {
            if !srv_next_chat(eng, srv_ctx, srv, srv_msgs, srv_req_max) { break; }
            // Inkling 2 chat template: <|message_system|><|content_text|>Thinking effort level: 0<|end_message|>
            prompt.push(200002); prompt.push(200004);
            bpe_encode(bpe, "Thinking effort level: 0", prompt);
            prompt.push(200010);
            for mi in 0..srv_msgs.roles.len {
                let r = srv_msgs.roles[mi];
                let mo = srv_msgs.offs[mi];
                let ml = srv_msgs.lens[mi];
                if r == 0 { prompt.push(200002); }
                else if r == 1 { prompt.push(200000); }
                else if r == 2 { prompt.push(200001); }
                else { prompt.push(200003); }
                prompt.push(200004);
                bpe_encode(bpe, srv_msgs.text[mo..(mo + ml)], prompt);
                prompt.push(200010);
            }
            prompt.push(200001); prompt.push(200004);
            srv_trim_prompt(prompt, max_seq - 64);
            n_gen = srv_req_max;
        } else {
            prompt.push(200002); prompt.push(200004);
            bpe_encode(bpe, "Thinking effort level: 0", prompt);
            prompt.push(200010);
            prompt.push(200000); prompt.push(200004);
            if has_prompt {
                bpe_encode(bpe, user_prompt, prompt);
            } else {
                bpe_encode(bpe, "Explain how gravity works in two sentences.", prompt);
            }
            prompt.push(200010);
            prompt.push(200001); prompt.push(200004);
        }

        // Prefill prompt token-by-token
        let t_pf0 = clock_ns();
        var next_tok: u32 = 0;
        var pos: i64 = 0;
        while pos < prompt.len {
            ink2_embed_lookup_bf16(emb_bf16, prompt[pos], C, emb_row);
            vk_upload_f32(b_emb_in, emb_row);
            vk_upload_u32(b_pos, [pos as u32]);
            vk_cmd_select(0);
            let _ = vk_cmd_resubmit_timed();
            pos = pos + 1;
        }
        vk_download_u32(b_out_tok, tok_out);
        gpu_stop_if_failed(false);
        next_tok = tok_out[0];
        let pf_ms = (clock_ns() - t_pf0) / 1000000;

        // Decode loop
        let t_dec0 = clock_ns();
        var gen_toks: u32[>..] = [];
        var hit_eos = (next_tok == 200006 || next_tok == 200010 || next_tok == 199999);
        if !hit_eos {
            gen_toks.push(next_tok);
            if serve_port > 0 {
                srv_piece.resize(0, 0);
                bsl_append_token(vocab_raw, tok_off, tok_len, next_tok, srv_piece);
                let _ = srv_emit_piece(srv_ctx, srv, "content", srv_piece);
            }
        }

        var step: i64 = 1;
        while step < n_gen && !hit_eos && pos < max_seq - 1 {
            if serve_port > 0 && !srv.stream_alive { break; }
            ink2_embed_lookup_bf16(emb_bf16, next_tok, C, emb_row);
            vk_upload_f32(b_emb_in, emb_row);
            vk_upload_u32(b_pos, [pos as u32]);
            vk_cmd_select(0);
            let _ = vk_cmd_resubmit_timed();
            vk_download_u32(b_out_tok, tok_out);
            gpu_stop_if_failed(false);
            next_tok = tok_out[0];
            pos = pos + 1;
            if next_tok == 200006 || next_tok == 200010 || next_tok == 199999 {
                hit_eos = true;
                break;
            }
            gen_toks.push(next_tok);
            if serve_port > 0 {
                srv_piece.resize(0, 0);
                bsl_append_token(vocab_raw, tok_off, tok_len, next_tok, srv_piece);
                if !srv_emit_piece(srv_ctx, srv, "content", srv_piece) { break; }
            }
            step = step + 1;
        }
        let dec_ms = (clock_ns() - t_dec0) / 1000000;

        if serve_port > 0 {
            srv_finish_chat(eng, srv_ctx, srv, hit_eos, prompt.len, gen_toks.len, gen_toks.len, pf_ms as f64, dec_ms as f64);
        } else {
            var out_txt: u8[>..] = [];
            for i in 0..gen_toks.len {
                bsl_append_token(vocab_raw, tok_off, tok_len, gen_toks[i], out_txt);
            }
            print(out_txt);
            let dec_cnt = if gen_toks.len > 1 { gen_toks.len - 1 } else { 1 };
            let tps = if dec_ms > 0 { ((dec_cnt as f64) * 1000.0) / (dec_ms as f64) } else { 0.0 };
            var sm: u8[>..] = [];
            format(sm, "GPU Inkling-2: ", prompt.len, " prompt tok (", pf_ms, " ms), ", gen_toks.len, " gen tok in ", dec_ms, " ms (", tps, " tok/s)");
            print(sm);
            break;
        }
    }
    return 0;
}
