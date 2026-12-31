// llama.goose: Pure-Goose GGUF v2/v3 Binary Parser, IEEE FP16 LUT, & Tensor Decoders.
//
// Parses any standard `.gguf` file directly in pure Goose (zero C/C++, zero Python):
//   - Extracts Llama/Qwen/Mistral architecture metadata (n_layers, C, H_ff, H, KV_H, V, eps, rope_theta)
//   - Extracts embedded `tokenizer.ggml.tokens` vocabulary (zero external tokenizer.json needed!)
//   - Indexes all tensors with exact 32-byte-aligned data offsets
//   - Decodes GGML_TYPE_F32, F16, Q4_0, Q4_1, Q5_0, Q8_0, Q4_K, Q5_K, and Q6_K

import std;
import math;

struct GgufTensor {
    name_off: i64,
    name_len: i64,
    ndims: i64,
    dim0: i64,
    dim1: i64,
    dim2: i64,
    ggml_type: i64,
    data_off: i64, // relative to data_base
}

root struct GgufModel {
    n_layers: i64,
    n_embd: i64,
    n_ff: i64,
    n_head: i64,
    n_head_kv: i64,
    vocab_size: i64,
    head_dim: i64,
    is_muse_glimmer: bool,
    is_qwen4exp: bool,
    bos_id: i64,
    eos_id: i64,
    rms_eps: f32,
    rope_theta: f32,
    alignment: i64,
    data_base: i64,
    n_tensors: i64,
    tensors: GgufTensor[>..],
    tok_off: i64[>..],
    tok_len: i64[>..],
    merge_off: i64[>..],
    merge_len: i64[>..],
    hadamard_signs: i32[>..],
    ple_mults: u64[3],
    ple_offsets: i64[16],
    ple_vocabs: i64[16],
}

fn rd_u32(raw: const u8[:], p: i64) -> i64 {
    return raw[p]
         | ((raw[p + 1] as i64) << 8)
         | ((raw[p + 2] as i64) << 16)
         | ((raw[p + 3] as i64) << 24);
}

fn rd_u64(raw: const u8[:], p: i64) -> i64 {
    var v: i64 = 0;
    for i in 0..8 {
        v = v | ((raw[p + i] as i64) << (i * 8));
    }
    return v;
}

fn f32_from_u32_bits(bits: i64) -> f32 {
    let sign = (bits >> 31) & 1;
    let exp_u = (bits >> 23) & 255;
    let mant = bits & 0x7FFFFF;
    if exp_u == 0 {
        if mant == 0 { return 0.0; }
        let v = (mant * (1.0 / 8388608.0)) * pow(2.0, -126.0);
        return if sign != 0 { (-v) as f32 } else { v as f32 };
    }
    if exp_u == 255 { return 0.0; }
    let v = (1.0 + mant * (1.0 / 8388608.0)) * pow(2.0, (exp_u - 127) as f64);
    return if sign != 0 { (-v) as f32 } else { v as f32 };
}

fn rd_f32(raw: const u8[:], p: i64) -> f32 {
    return f32_from_u32_bits(rd_u32(raw, p));
}

fn rd_bf16(raw: const u8[:], p: i64) -> f32 {
    let u = (raw[p] as i64) | ((raw[p + 1] as i64) << 8);
    return f32_from_u32_bits(u << 16);
}

// Precompute 65,536-entry IEEE 754 binary16 -> binary32 lookup table (256 KB, < 0.2 ms).
fn build_f16_lut(lut: f32[>..]&) {
    lut.resize(65536, 0.0);
    for u in 0..65536 {
        let sign = (u >> 15) & 1;
        let exp_u = (u >> 10) & 31;
        let mant = u & 1023;
        var v: f64 = 0.0;
        if exp_u == 0 {
            if mant != 0 {
                v = (mant / 1024.0) * pow(2.0, -14.0);
            }
        } else if exp_u < 31 {
            v = (1.0 + mant / 1024.0) * pow(2.0, (exp_u - 15) as f64);
        }
        if sign != 0 { v = -v; }
        lut[u] = v as f32;
    }
}

fn slice_eq(raw: const u8[:], off: i64, len: i64, pat: const u8[:]) -> bool {
    if len != pat.len { return false; }
    for i in 0..len {
        if raw[off + i] != pat[i] { return false; }
    }
    return true;
}

fn slice_ends_with(raw: const u8[:], off: i64, len: i64, suf: const u8[:]) -> bool {
    if len < suf.len { return false; }
    let start = off + len - suf.len;
    for i in 0..suf.len {
        if raw[start + i] != suf[i] { return false; }
    }
    return true;
}

fn gguf_scalar_size(vtype: i64) -> i64 {
    if vtype == 0 || vtype == 1 || vtype == 7 { return 1; }
    if vtype == 2 || vtype == 3 { return 2; }
    if vtype == 4 || vtype == 5 || vtype == 6 { return 4; }
    if vtype == 10 || vtype == 11 || vtype == 12 { return 8; }
    return 0;
}

recursive fn gguf_skip_value(raw: const u8[:], vtype: i64, pos: i64) -> i64 {
    if vtype == 8 {
        let slen = rd_u64(raw, pos);
        return pos + 8 + slen;
    }
    if vtype == 9 {
        let etype = rd_u32(raw, pos);
        let cnt = rd_u64(raw, pos + 4);
        var p = pos + 12;
        if etype == 8 {
            for _ in 0..cnt {
                let slen = rd_u64(raw, p);
                p = p + 8 + slen;
            }
            return p;
        }
        let sz = gguf_scalar_size(etype);
        if sz > 0 { return p + cnt * sz; }
        for _ in 0..cnt {
            p = gguf_skip_value(raw, etype, p);
        }
        return p;
    }
    return pos + gguf_scalar_size(vtype);
}

fn gguf_parse(raw: const u8[:], m: GgufModel&) -> bool {
    if raw.len < 24 { return false; }
    // Magic "GGUF" = 0x46554747
    if raw[0] != 71 || raw[1] != 71 || raw[2] != 85 || raw[3] != 70 { return false; }
    let ver = rd_u32(raw, 4);
    if ver < 2 || ver > 3 { return false; }
    let n_tensors = rd_u64(raw, 8);
    let n_kv = rd_u64(raw, 16);

    m.n_layers = 0;
    m.n_embd = 0;
    m.n_ff = 0;
    m.n_head = 0;
    m.n_head_kv = 0;
    m.vocab_size = 0;
    m.head_dim = 0;
    m.is_muse_glimmer = false;
    m.is_qwen4exp = false;
    m.bos_id = 1;
    m.eos_id = 2;
    m.rms_eps = 1.0e-5;
    m.rope_theta = 10000.0;
    m.alignment = 32;
    m.n_tensors = n_tensors;
    m.tensors.resize(0, GgufTensor { name_off: 0, name_len: 0, ndims: 0, dim0: 0, dim1: 0, dim2: 1, ggml_type: 0, data_off: 0 });
    m.tok_off.resize(0, 0);
    m.tok_len.resize(0, 0);
    m.merge_off.resize(0, 0);
    m.merge_len.resize(0, 0);
    m.hadamard_signs.resize(0, 1);

    var p: i64 = 24;
    for _ in 0..n_kv {
        let klen = rd_u64(raw, p);
        let koff = p + 8;
        p = koff + klen;
        let vtype = rd_u32(raw, p);
        p = p + 4;

        if vtype == 4 || vtype == 5 {
            let iv = rd_u32(raw, p);
            if slice_ends_with(raw, koff, klen, ".block_count") { m.n_layers = iv; }
            else if slice_ends_with(raw, koff, klen, ".embedding_length") { m.n_embd = iv; }
            else if slice_ends_with(raw, koff, klen, ".feed_forward_length") { m.n_ff = iv; }
            else if slice_ends_with(raw, koff, klen, ".attention.head_count") { m.n_head = iv; }
            else if slice_ends_with(raw, koff, klen, ".attention.head_count_kv") { m.n_head_kv = iv; }
            else if slice_ends_with(raw, koff, klen, ".attention.key_length") { m.head_dim = iv; }
            else if slice_ends_with(raw, koff, klen, ".vocab_size") { m.vocab_size = iv; }
            else if slice_eq(raw, koff, klen, "tokenizer.ggml.bos_token_id") { m.bos_id = iv; }
            else if slice_eq(raw, koff, klen, "tokenizer.ggml.eos_token_id") { m.eos_id = iv; }
            else if slice_eq(raw, koff, klen, "general.alignment") { m.alignment = iv; }
        } else if vtype == 8 && slice_eq(raw, koff, klen, "general.architecture") {
            let sl = rd_u64(raw, p);
            if slice_eq(raw, p + 8, sl, "muse-glimmer") { m.is_muse_glimmer = true; }
            else if slice_eq(raw, p + 8, sl, "qwen4exp") { m.is_qwen4exp = true; }
        } else if vtype == 6 {
            let fv = rd_f32(raw, p);
            if slice_ends_with(raw, koff, klen, ".rope.freq_base") { m.rope_theta = fv; }
            else if slice_ends_with(raw, koff, klen, ".attention.layer_norm_rms_epsilon") { m.rms_eps = fv; }
        } else if vtype == 9 && slice_eq(raw, koff, klen, "prism.hadamard.sign_values") {
            let cnt = rd_u64(raw, p + 4);
            m.hadamard_signs.resize(cnt, 1);
            for i in 0..cnt {
                let sv = rd_u32(raw, p + 12 + i * 4) as i32;
                m.hadamard_signs[i] = sv;
            }
        } else if vtype == 9 && slice_eq(raw, koff, klen, "qwen4exp.ple.layer_multipliers") {
            let etype = rd_u32(raw, p);
            let cnt = rd_u64(raw, p + 4);
            let esz: i64 = if etype == 10 || etype == 11 { 8 } else { 4 };
            for i in 0..cnt {
                if i < 3 {
                    m.ple_mults[i] = if esz == 8 { rd_u64(raw, p + 12 + i * 8) as u64 } else { rd_u32(raw, p + 12 + i * 4) as u64 };
                }
            }
        } else if vtype == 9 && slice_eq(raw, koff, klen, "qwen4exp.ple.head_offsets") {
            let etype = rd_u32(raw, p);
            let cnt = rd_u64(raw, p + 4);
            let esz: i64 = if etype == 10 || etype == 11 { 8 } else { 4 };
            for i in 0..cnt {
                if i < 16 {
                    m.ple_offsets[i] = if esz == 8 { rd_u64(raw, p + 12 + i * 8) } else { rd_u32(raw, p + 12 + i * 4) };
                }
            }
        } else if vtype == 9 && slice_eq(raw, koff, klen, "qwen4exp.ple.head_vocab_sizes") {
            let etype = rd_u32(raw, p);
            let cnt = rd_u64(raw, p + 4);
            let esz: i64 = if etype == 10 || etype == 11 { 8 } else { 4 };
            for i in 0..cnt {
                if i < 16 {
                    m.ple_vocabs[i] = if esz == 8 { rd_u64(raw, p + 12 + i * 8) } else { rd_u32(raw, p + 12 + i * 4) };
                }
            }
        } else if vtype == 9 && slice_eq(raw, koff, klen, "tokenizer.ggml.tokens") {
            let etype = rd_u32(raw, p);
            let cnt = rd_u64(raw, p + 4);
            if etype == 8 {
                m.tok_off.resize(cnt, 0);
                m.tok_len.resize(cnt, 0);
                if m.vocab_size == 0 { m.vocab_size = cnt; }
                var tp = p + 12;
                for i in 0..cnt {
                    let sl = rd_u64(raw, tp);
                    m.tok_off[i] = tp + 8;
                    m.tok_len[i] = sl;
                    tp = tp + 8 + sl;
                }
            }
        } else if vtype == 9 && slice_eq(raw, koff, klen, "tokenizer.ggml.merges") {
            let etype = rd_u32(raw, p);
            let cnt = rd_u64(raw, p + 4);
            if etype == 8 {
                m.merge_off.resize(cnt, 0);
                m.merge_len.resize(cnt, 0);
                var tp = p + 12;
                for i in 0..cnt {
                    let sl = rd_u64(raw, tp);
                    m.merge_off[i] = tp + 8;
                    m.merge_len[i] = sl;
                    tp = tp + 8 + sl;
                }
            }
        }
        p = gguf_skip_value(raw, vtype, p);
    }

    if m.n_head_kv == 0 { m.n_head_kv = m.n_head; }

    for _ in 0..n_tensors {
        let nlen = rd_u64(raw, p);
        let noff = p + 8;
        p = noff + nlen;
        let ndims = rd_u32(raw, p);
        p = p + 4;
        var d0: i64 = 1;
        var d1: i64 = 1;
        var d2: i64 = 1;
        for d in 0..ndims {
            let dv = rd_u64(raw, p);
            p = p + 8;
            if d == 0 { d0 = dv; }
            else if d == 1 { d1 = dv; }
            else if d == 2 { d2 = dv; }
        }
        let gtype = rd_u32(raw, p);
        let doff = rd_u64(raw, p + 4);
        p = p + 12;
        m.tensors.push(GgufTensor {
            name_off: noff, name_len: nlen, ndims: ndims,
            dim0: d0, dim1: d1, dim2: d2, ggml_type: gtype, data_off: doff
        });
    }

    let align = if m.alignment > 0 { m.alignment } else { 32 };
    m.data_base = ((p + align - 1) / align) * align;
    return true;
}

fn gguf_find_tensor(raw: const u8[:], m: const GgufModel&, name: const u8[:]) -> i64 {
    for i in 0..m.tensors.len {
        let t = m.tensors[i];
        if slice_eq(raw, t.name_off, t.name_len, name) { return i; }
    }
    return -1;
}

fn make_blk_name(layer: i64, suffix: const u8[:], out: u8[>..]&) {
    out.resize(0, 0);
    let pre = "blk.";
    for i in 0..pre.len { out.push(pre[i]); }
    if layer >= 10 {
        out.push((48 + (layer / 10)) as u8);
        out.push((48 + (layer % 10)) as u8);
    } else {
        out.push((48 + layer) as u8);
    }
    out.push(46); // '.'
    for i in 0..suffix.len { out.push(suffix[i]); }
}

// Decode a 1D F32 or F16 tensor into dst[dst_off .. dst_off + n].
fn gguf_decode_vec(raw: const u8[:], m: const GgufModel&, tidx: i64, lut: const f32[:], dst: f32[:], dst_off: i64) {
    let t = m.tensors[tidx];
    let base = m.data_base + t.data_off;
    let n = t.dim0;
    if t.ggml_type == 0 {
        for i in 0..n {
            dst[dst_off + i] = rd_f32(raw, base + i * 4);
        }
    } else if t.ggml_type == 1 {
        for i in 0..n {
            let u = raw[base + i * 2] | ((raw[base + i * 2 + 1] as i64) << 8);
            dst[dst_off + i] = lut[u];
        }
    } else if t.ggml_type == 30 {
        for i in 0..n {
            dst[dst_off + i] = rd_bf16(raw, base + i * 2);
        }
    }
}

// Repack any GGUF 2D matrix tensor [dim0=K, dim1=N] (Q4_0=2, Q4_1=3, Q5_0=6, Q8_0=8, Q4_K=12, Q5_K=13, Q6_K=14, F16=1, F32=0)
// into uniform Group-32 INT4 GPU/CPU layout:
//   out_q4[q_base + r*(K/8) + g*4 + w] (8 sequential 4-bit nibbles q+8 per u32)
//   out_sc[s_base + r*(K/32) + g]      (FP32 group scale)
// Native Q4_0 tensors are repacked bit-exact (zero re-quantization loss!).
fn gguf_repack_to_q4(
    raw: const u8[:], m: const GgufModel&, tidx: i64, lut: const f32[:],
    out_q4: u32[:], q_base: i64, out_sc: f32[:], s_base: i64
) {
    let t = m.tensors[tidx];
    let K = t.dim0;
    let N = t.dim1;
    let n_grps = K / 32;
    let q_words = K / 8;
    let base = m.data_base + t.data_off;

    if t.ggml_type == 2 {
        // Native GGML Q4_0 (18 B/block: 2B f16 d + 16B qs where low=0..15, high=16..31) — bit-exact!
        for r in 0..N {
            let qr = q_base + r * q_words;
            let sr = s_base + r * n_grps;
            for g in 0..n_grps {
                let boff = base + (r * n_grps + g) * 18;
                let du = raw[boff] | ((raw[boff + 1] as i64) << 8);
                out_sc[sr + g] = lut[du];
                // Elements 0..15 come from low nibbles of qs[0..15] -> words 0 & 1
                var pk0: u32 = 0;
                var pk1: u32 = 0;
                var pk2: u32 = 0;
                var pk3: u32 = 0;
                for j in 0..8 {
                    let b0 = raw[boff + 2 + j] as u32;
                    let b1 = raw[boff + 10 + j] as u32;
                    let sh = (j * 4) as u32;
                    pk0 = pk0 | ((b0 & 15) << sh);
                    pk1 = pk1 | ((b1 & 15) << sh);
                    pk2 = pk2 | (((b0 >> 4) & 15) << sh);
                    pk3 = pk3 | (((b1 >> 4) & 15) << sh);
                }
                out_q4[qr + g * 4 + 0] = pk0;
                out_q4[qr + g * 4 + 1] = pk1;
                out_q4[qr + g * 4 + 2] = pk2;
                out_q4[qr + g * 4 + 3] = pk3;
            }
        }
        return;
    }

    if t.ggml_type == 12 || t.ggml_type == 13 {
        // GGML Q4_K: 144 B per 256-element super-block (f16 d, f16 dmin, scales[12], qs[128])
        // GGML Q5_K: 176 B per 256-element super-block (f16 d, f16 dmin, scales[12], qh[32], qs[128])
        if (K % 256) != 0 { return; }
        let n_sb = K / 256;
        let blk_sz = if t.ggml_type == 12 { 144 } else { 176 };
        var y256: f32[256] = [0.0; 256];
        for r in 0..N {
            let qr = q_base + r * q_words;
            let sr = s_base + r * n_grps;
            for sb in 0..n_sb {
                let boff = base + (r * n_sb + sb) * blk_sz;
                let d = lut[raw[boff] | ((raw[boff + 1] as i64) << 8)];
                let dmin = lut[raw[boff + 2] | ((raw[boff + 3] as i64) << 8)];
                let sc_o = boff + 4;
                for is in 0..8 {
                    // get_scale_min_k4(is, scales): 6-bit scale and min per 32-element sub-block
                    var sc: i64 = 0;
                    var mn: i64 = 0;
                    if is < 4 {
                        sc = (raw[sc_o + is] as i64) & 63;
                        mn = (raw[sc_o + is + 4] as i64) & 63;
                    } else {
                        sc = ((raw[sc_o + is + 4] as i64) & 15) | (((raw[sc_o + is - 4] as i64) >> 6) << 4);
                        mn = ((raw[sc_o + is + 4] as i64) >> 4) | (((raw[sc_o + is] as i64) >> 6) << 4);
                    }
                    let d1 = d * sc;
                    let m1 = dmin * mn;
                    let nib = is % 2;
                    let qs_o = if t.ggml_type == 12 {
                        boff + 16 + (is / 2) * 32
                    } else {
                        boff + 48 + (is / 2) * 32
                    };
                    let qh_o = boff + 16;
                    let y0 = is * 32;
                    for l in 0..32 {
                        var q = ((raw[qs_o + l] as i64) >> (nib * 4)) & 15;
                        if t.ggml_type == 13 {
                            if ((raw[qh_o + l] as i64) & (1 << is)) != 0 { q = q + 16; }
                        }
                        y256[y0 + l] = d1 * q - m1;
                    }
                }
                for g8 in 0..8 {
                    let g = sb * 8 + g8;
                    let y0 = g8 * 32;
                    var amax: f32 = 0.0;
                    for j in 0..32 {
                        let av = if y256[y0 + j] < 0.0 { -y256[y0 + j] } else { y256[y0 + j] };
                        if av > amax { amax = av; }
                    }
                    let sc: f32 = if amax > 1.0e-8 { amax / 7.0 } else { 1.0e-8 };
                    let inv_sc: f32 = 1.0 / sc;
                    out_sc[sr + g] = sc;
                    for w in 0..4 {
                        var pk: u32 = 0;
                        for b in 0..8 {
                            let scaled = y256[y0 + w * 8 + b] * inv_sc;
                            var q: i64 = (if scaled >= 0.0 { scaled + 0.5 } else { scaled - 0.5 }) as i64;
                            if q < -8 { q = -8; }
                            if q > 7 { q = 7; }
                            pk = pk | (((q + 8) as u32) << ((b * 4) as u32));
                        }
                        out_q4[qr + g * 4 + w] = pk;
                    }
                }
            }
        }
        return;
    }

    if t.ggml_type == 14 {
        // GGML Q6_K: 210 B per 256-element super-block (ql[128], qh[64], scales[16] i8, f16 d)
        if (K % 256) != 0 { return; }
        let n_sb = K / 256;
        var y256: f32[256] = [0.0; 256];
        for r in 0..N {
            let qr = q_base + r * q_words;
            let sr = s_base + r * n_grps;
            for sb in 0..n_sb {
                let boff = base + (r * n_sb + sb) * 210;
                let d = lut[raw[boff + 208] | ((raw[boff + 209] as i64) << 8)];
                for half in 0..2 {
                    let ql_o = boff + half * 64;
                    let qh_o = boff + 128 + half * 32;
                    let sc_o = boff + 192 + half * 8;
                    let yo = half * 128;
                    for l in 0..32 {
                        let is = l / 16;
                        let ql0 = raw[ql_o + l] as i64;
                        let ql1 = raw[ql_o + l + 32] as i64;
                        let qh0 = raw[qh_o + l] as i64;
                        let q1 = ((ql0 & 15) | ((qh0 & 3) << 4)) - 32;
                        let q2 = ((ql1 & 15) | (((qh0 >> 2) & 3) << 4)) - 32;
                        let q3 = (((ql0 >> 4) & 15) | (((qh0 >> 4) & 3) << 4)) - 32;
                        let q4 = (((ql1 >> 4) & 15) | (((qh0 >> 6) & 3) << 4)) - 32;
                        let s0u = raw[sc_o + is + 0] as i64; let s0 = if s0u >= 128 { s0u - 256 } else { s0u };
                        let s2u = raw[sc_o + is + 2] as i64; let s2 = if s2u >= 128 { s2u - 256 } else { s2u };
                        let s4u = raw[sc_o + is + 4] as i64; let s4 = if s4u >= 128 { s4u - 256 } else { s4u };
                        let s6u = raw[sc_o + is + 6] as i64; let s6 = if s6u >= 128 { s6u - 256 } else { s6u };
                        y256[yo + l + 0]  = d * s0 * q1;
                        y256[yo + l + 32] = d * s2 * q2;
                        y256[yo + l + 64] = d * s4 * q3;
                        y256[yo + l + 96] = d * s6 * q4;
                    }
                }
                for g8 in 0..8 {
                    let g = sb * 8 + g8;
                    let y0 = g8 * 32;
                    var amax: f32 = 0.0;
                    for j in 0..32 {
                        let av = if y256[y0 + j] < 0.0 { -y256[y0 + j] } else { y256[y0 + j] };
                        if av > amax { amax = av; }
                    }
                    let sc: f32 = if amax > 1.0e-8 { amax / 7.0 } else { 1.0e-8 };
                    let inv_sc: f32 = 1.0 / sc;
                    out_sc[sr + g] = sc;
                    for w in 0..4 {
                        var pk: u32 = 0;
                        for b in 0..8 {
                            let scaled = y256[y0 + w * 8 + b] * inv_sc;
                            var q: i64 = (if scaled >= 0.0 { scaled + 0.5 } else { scaled - 0.5 }) as i64;
                            if q < -8 { q = -8; }
                            if q > 7 { q = 7; }
                            pk = pk | (((q + 8) as u32) << ((b * 4) as u32));
                        }
                        out_q4[qr + g * 4 + w] = pk;
                    }
                }
            }
        }
        return;
    }

    // General path for Q4_1 (3), Q8_0 (8), F16 (1), F32 (0): decode 32-element block -> Group-32 INT4
    var vals: f32[32] = [0.0; 32];
    for r in 0..N {
        let qr = q_base + r * q_words;
        let sr = s_base + r * n_grps;
        for g in 0..n_grps {
            if t.ggml_type == 3 {
                // Q4_1: 20 B/block (f16 d, f16 m, 16B qs)
                let boff = base + (r * n_grps + g) * 20;
                let d = lut[raw[boff] | ((raw[boff + 1] as i64) << 8)];
                let mn = lut[raw[boff + 2] | ((raw[boff + 3] as i64) << 8)];
                for j in 0..16 {
                    let b = raw[boff + 4 + j] as i64;
                    vals[j] = (b & 15) * d + mn;
                    vals[j + 16] = ((b >> 4) & 15) * d + mn;
                }
            } else if t.ggml_type == 6 {
                // Q5_0: 22 B/block (f16 d, u32 qh, 16B qs)
                let boff = base + (r * n_grps + g) * 22;
                let d = lut[raw[boff] | ((raw[boff + 1] as i64) << 8)];
                let qh = rd_u32(raw, boff + 2);
                for j in 0..16 {
                    let qsj = raw[boff + 6 + j] as i64;
                    let lo = (qsj & 15) | (((qh >> j) & 1) << 4);
                    let hi = (qsj >> 4) | (((qh >> (j + 16)) & 1) << 4);
                    vals[j] = (lo - 16) * d;
                    vals[j + 16] = (hi - 16) * d;
                }
            } else if t.ggml_type == 7 {
                // Q5_1: 24 B/block (f16 d, f16 m, u32 qh, 16B qs)
                let boff = base + (r * n_grps + g) * 24;
                let d = lut[raw[boff] | ((raw[boff + 1] as i64) << 8)];
                let m = lut[raw[boff + 2] | ((raw[boff + 3] as i64) << 8)];
                let qh = rd_u32(raw, boff + 4);
                for j in 0..16 {
                    let b = raw[boff + 8 + j] as i64;
                    let lo = (b & 15) | (((qh >> (j as u32)) & 1) << 4);
                    let hi = ((b >> 4) & 15) | (((qh >> ((j + 16) as u32)) & 1) << 4);
                    vals[j] = (lo as f32) * d + m;
                    vals[j + 16] = (hi as f32) * d + m;
                }
            } else if t.ggml_type == 8 {
                // Q8_0: 34 B/block (f16 d, 32 signed i8)
                let boff = base + (r * n_grps + g) * 34;
                let d = lut[raw[boff] | ((raw[boff + 1] as i64) << 8)];
                for j in 0..32 {
                    let ub = raw[boff + 2 + j] as i64;
                    let sb = if ub >= 128 { ub - 256 } else { ub };
                    vals[j] = sb * d;
                }
            } else if t.ggml_type == 1 {
                let boff = base + (r * K + g * 32) * 2;
                for j in 0..32 {
                    vals[j] = lut[raw[boff + j * 2] | ((raw[boff + j * 2 + 1] as i64) << 8)];
                }
            } else if t.ggml_type == 0 {
                let boff = base + (r * K + g * 32) * 4;
                for j in 0..32 {
                    vals[j] = rd_f32(raw, boff + j * 4);
                }
            } else if t.ggml_type == 30 {
                let boff = base + (r * K + g * 32) * 2;
                for j in 0..32 {
                    vals[j] = rd_bf16(raw, boff + j * 2);
                }
            } else {
                // Unsupported GGML tensor type: fail closed with zeros instead of reading garbage
                for j in 0..32 { vals[j] = 0.0; }
            }
            var amax: f32 = 0.0;
            for j in 0..32 {
                let av = if vals[j] < 0.0 { -vals[j] } else { vals[j] };
                if av > amax { amax = av; }
            }
            let sc: f32 = if amax > 1.0e-8 { amax / 7.0 } else { 1.0e-8 };
            let inv_sc: f32 = 1.0 / sc;
            out_sc[sr + g] = sc;
            for w in 0..4 {
                var pk: u32 = 0;
                for b in 0..8 {
                    let scaled = vals[w * 8 + b] * inv_sc;
                    var q: i64 = (if scaled >= 0.0 { scaled + 0.5 } else { scaled - 0.5 }) as i64;
                    if q < -8 { q = -8; }
                    if q > 7 { q = 7; }
                    pk = pk | (((q + 8) as u32) << ((b * 4) as u32));
                }
                out_q4[qr + g * 4 + w] = pk;
            }
        }
    }
}

// Decode GPT-2 byte-level BPE token bytes from GGUF tokenizer.ggml.tokens into exact UTF-8.
// Exact inverse of OpenAI/HF bytes_to_unicode():
//   U+0021..U+007E, U+00A1..U+00AC, U+00AE..U+00FF -> byte == cp
//   U+0100..U+0120 -> cp - 256 (0..32: control chars, tab, newline, space)
//   U+0121..U+0142 -> cp - 162 (127..160: DEL + C1 bytes used in multi-byte UTF-8)
//   U+0143         -> 173      (soft hyphen)
fn gguf_append_token(raw: const u8[:], m: const GgufModel&, tok_id: i64, out: u8[>..]&) {
    if tok_id < 0 || tok_id >= m.tok_off.len { return; }
    let off = m.tok_off[tok_id];
    let len = m.tok_len[tok_id];
    var i: i64 = 0;
    while i < len {
        let b = raw[off + i];
        if (b & 0xE0) == 0xC0 && i + 1 < len {
            let b2 = raw[off + i + 1];
            let cp: i64 = (((b & 0x1F) as i64) << 6) | (b2 & 0x3F);
            if cp >= 256 && cp <= 288 {
                out.push((cp - 256) as u8);
            } else if cp >= 289 && cp <= 322 {
                out.push((cp - 162) as u8);
            } else if cp == 323 {
                out.push(173);
            } else if cp >= 161 && cp <= 255 {
                out.push(cp as u8);
            } else {
                out.push(b);
                out.push(b2);
            }
            i = i + 2;
        } else {
            out.push(b);
            i = i + 1;
        }
    }
}

fn fnv1a_slice(buf: const u8[:], off: i64, len: i64) -> u64 {
    var h: u64 = 14695981039346656037;
    for i in 0..len {
        h = (h ^ buf[off + i]) * 1099511628211;
    }
    return h;
}

fn ht_lookup(
    ht: const i64[:], mask: i64,
    raw: const u8[:], offs: const i64[:], lens: const i64[:],
    key: const u8[:], koff: i64, klen: i64
) -> i64 {
    var slot = (fnv1a_slice(key, koff, klen) as i64) & mask;
    while true {
        let idx = ht[slot];
        if idx < 0 { return -1; }
        if lens[idx] == klen {
            var eq = true;
            let ro = offs[idx];
            for j in 0..klen {
                if raw[ro + j] != key[koff + j] { eq = false; break; }
            }
            if eq { return idx; }
        }
        slot = (slot + 1) & mask;
    }
    return -1;
}

fn bpe_encode_segment(
    raw: const u8[:], m: const GgufModel&,
    tok_ht: const i64[:], tok_mask: i64,
    mrg_ht: const i64[:], mrg_mask: i64,
    seg: const u8[:], s_start: i64, s_end: i64,
    out_toks: u32[>..]&
) {
    if s_start >= s_end { return; }
    // Convert segment bytes into GPT-2 byte-level UTF-8 symbol table
    var sym_buf: u8[>..] = [];
    var sym_off: i64[>..] = [];
    var sym_len: i64[>..] = [];
    for i in s_start..s_end {
        let b = seg[i];
        let o0 = sym_buf.len;
        if b == 32 {
            sym_buf.push(196); sym_buf.push(160); // Ġ
        } else if b == 10 {
            sym_buf.push(196); sym_buf.push(138); // Ċ
        } else if b == 9 {
            sym_buf.push(196); sym_buf.push(137); // ĉ
        } else if b >= 33 && b <= 126 {
            sym_buf.push(b);
        } else {
            // Other bytes: map to GPT-2 byte-level unicode U+0100+n or pass through
            sym_buf.push(b);
        }
        sym_off.push(o0);
        sym_len.push(sym_buf.len - o0);
    }

    // Iteratively apply the lowest-rank BPE merge from `tokenizer.ggml.merges`
    var pair_buf: u8[>..] = [];
    while sym_off.len >= 2 && mrg_mask > 0 {
        var best_rank: i64 = 1000000000;
        var best_pos: i64 = -1;
        for i in 0..(sym_off.len - 1) {
            pair_buf.resize(0, 0);
            let o1 = sym_off[i]; let l1 = sym_len[i];
            for j in 0..l1 { pair_buf.push(sym_buf[o1 + j]); }
            pair_buf.push(32); // space separator in GGUF merges
            let o2 = sym_off[i + 1]; let l2 = sym_len[i + 1];
            for j in 0..l2 { pair_buf.push(sym_buf[o2 + j]); }
            let rk = ht_lookup(mrg_ht, mrg_mask, raw, m.merge_off, m.merge_len, pair_buf, 0, pair_buf.len);
            if rk >= 0 && rk < best_rank {
                best_rank = rk;
                best_pos = i;
            }
        }
        if best_pos < 0 { break; }
        let o1 = sym_off[best_pos]; let l1 = sym_len[best_pos];
        let o2 = sym_off[best_pos + 1]; let l2 = sym_len[best_pos + 1];
        let mo = sym_buf.len;
        for j in 0..l1 { sym_buf.push(sym_buf[o1 + j]); }
        for j in 0..l2 { sym_buf.push(sym_buf[o2 + j]); }
        sym_off[best_pos] = mo;
        sym_len[best_pos] = l1 + l2;
        for k in (best_pos + 1)..(sym_off.len - 1) {
            sym_off[k] = sym_off[k + 1];
            sym_len[k] = sym_len[k + 1];
        }
        sym_off.resize(sym_off.len - 1, 0);
        sym_len.resize(sym_len.len - 1, 0);
    }

    for i in 0..sym_off.len {
        let tid = ht_lookup(tok_ht, tok_mask, raw, m.tok_off, m.tok_len, sym_buf, sym_off[i], sym_len[i]);
        if tid >= 0 {
            out_toks.push(tid as u32);
        }
    }
}

// Pure-Goose BPE merge-table prompt encoder using GGUF `tokenizer.ggml.tokens` & `.merges`.
// Recognizes `<|...|>` special tokens directly (e.g., `<|im_start|>`, `<|begin_of_text|>`).
fn gguf_encode_prompt(raw: const u8[:], m: const GgufModel&, text: const u8[:], out_toks: u32[>..]&) {
    out_toks.resize(0, 0);
    var tsz: i64 = 1024;
    while tsz < m.tok_off.len * 2 { tsz = tsz * 2; }
    let tmask = tsz - 1;
    var tok_ht: i64[>..] = [];
    tok_ht.resize(tsz, -1);
    for i in 0..m.tok_off.len {
        var slot = (fnv1a_slice(raw, m.tok_off[i], m.tok_len[i]) as i64) & tmask;
        while tok_ht[slot] >= 0 { slot = (slot + 1) & tmask; }
        tok_ht[slot] = i;
    }

    var msz: i64 = 1024;
    while msz < m.merge_off.len * 2 { msz = msz * 2; }
    let mmask = if m.merge_off.len > 0 { msz - 1 } else { 0 };
    var mrg_ht: i64[>..] = [];
    if m.merge_off.len > 0 {
        mrg_ht.resize(msz, -1);
        for i in 0..m.merge_off.len {
            var slot = (fnv1a_slice(raw, m.merge_off[i], m.merge_len[i]) as i64) & mmask;
            while mrg_ht[slot] >= 0 { slot = (slot + 1) & mmask; }
            mrg_ht[slot] = i;
        }
    }

    var seg_start: i64 = 0;
    var i: i64 = 0;
    while i < text.len {
        if text[i] == 60 && i + 1 < text.len && text[i + 1] == 124 { // "<|"
            var j = i + 2;
            var found_end: i64 = -1;
            while j + 1 < text.len && j - i < 48 {
                if text[j] == 124 && text[j + 1] == 62 { // "|>"
                    found_end = j + 2;
                    break;
                }
                j = j + 1;
            }
            if found_end > 0 {
                let sp_id = ht_lookup(tok_ht, tmask, raw, m.tok_off, m.tok_len, text, i, found_end - i);
                if sp_id >= 0 {
                    bpe_encode_segment(raw, m, tok_ht, tmask, mrg_ht, mmask, text, seg_start, i, out_toks);
                    out_toks.push(sp_id as u32);
                    i = found_end;
                    seg_start = i;
                    continue;
                }
            }
        }
        i = i + 1;
    }
    bpe_encode_segment(raw, m, tok_ht, tmask, mrg_ht, mmask, text, seg_start, text.len, out_toks);
}
