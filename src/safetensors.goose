// llama.goose: Pure-Goose Safetensors v1 parser + 16T BF16 -> Q4_0 quantizer (for DFlash-2).
//
// Zero extern FFI, zero Python. Parses the little-endian u64 header length + JSON metadata
// and quantizes BF16 weight matrices into Group-32 Q4_0 (16 B nibbles + 2 B FP16 scale).

import std;
import os;
import math;
import gguf;

// Dtype enum values for StTensor.dtype
//   0 = F32, 1 = F16, 2 = BF16, 3 = U32, 4 = I32, 5 = U8, 6 = F8_E4M3
struct StTensor {
    name_off: i64,
    name_len: i64,
    dtype: i64,
    dim0: i64,
    dim1: i64,
    dim2: i64,
    n_dims: i64,
    data_off: i64,
    data_len: i64,
}

root struct StModel {
    data_base: i64,
    tensors: StTensor[>..],
}

fn st_skip_ws(raw: const u8[:], p: i64, end: i64) -> i64 {
    var i = p;
    while i < end {
        let c = raw[i];
        if c == 32 || c == 9 || c == 10 || c == 13 { i = i + 1; } else { break; }
    }
    return i;
}

fn st_parse_str(raw: const u8[:], p: i64, end: i64) -> i64 {
    // p points at opening '"'; returns index after closing '"'
    var i = p + 1;
    while i < end {
        if raw[i] == 92 { i = i + 2; }
        else if raw[i] == 34 { return i + 1; }
        else { i = i + 1; }
    }
    return end;
}

fn st_parse_i64(raw: const u8[:], p: i64, end: i64, out_pos: distinct i64[:]) -> i64 {
    var i = st_skip_ws(raw, p, end);
    var v: i64 = 0;
    var digits: i64 = 0;
    while i < end && raw[i] >= 48 && raw[i] <= 57 {
        if digits < 18 {
            v = v * 10 + (raw[i] - 48);
            digits = digits + 1;
        }
        i = i + 1;
    }
    out_pos[0] = i;
    return v;
}

fn st_skip_val(raw: const u8[:], p: i64, end: i64) -> i64 {
    var i = st_skip_ws(raw, p, end);
    if i >= end { return end; }
    if raw[i] == 34 { return st_parse_str(raw, i, end); }
    if raw[i] == 123 || raw[i] == 91 {
        let open_c = raw[i];
        let close_c: u8 = if open_c == 123 { 125 } else { 93 };
        var depth: i64 = 1;
        i = i + 1;
        while i < end && depth > 0 {
            if raw[i] == 34 { i = st_parse_str(raw, i, end); }
            else {
                if raw[i] == open_c { depth = depth + 1; }
                else if raw[i] == close_c { depth = depth - 1; }
                i = i + 1;
            }
        }
        return i;
    }
    while i < end && raw[i] != 44 && raw[i] != 125 && raw[i] != 93 { i = i + 1; }
    return i;
}

fn st_key_eq(raw: const u8[:], off: i64, len: i64, target: const u8[:]) -> bool {
    if len != target.len { return false; }
    for i in 0..len {
        if raw[off + i] != target[i] { return false; }
    }
    return true;
}

fn st_parse(raw: const u8[:], sm: StModel&) -> bool {
    if raw.len < 16 { return false; }
    let hdr_len = rd_u64(raw, 0);
    if hdr_len <= 2 || hdr_len > raw.len - 8 || hdr_len > 134217728 { return false; }
    sm.data_base = 8 + hdr_len;
    let end = 8 + hdr_len;
    var p = st_skip_ws(raw, 8, end);
    if p >= end || raw[p] != 123 { return false; }
    p = p + 1;
    var pos_box: i64[1] = [0];

    while p < end {
        p = st_skip_ws(raw, p, end);
        if p >= end || raw[p] == 125 { break; }
        if raw[p] == 44 { p = p + 1; continue; }
        if raw[p] != 34 { return false; }
        let name_off = p + 1;
        let name_end = st_parse_str(raw, p, end);
        let name_len = name_end - 1 - name_off;
        p = st_skip_ws(raw, name_end, end);
        if p >= end || raw[p] != 58 { return false; }
        p = st_skip_ws(raw, p + 1, end);

        if st_key_eq(raw, name_off, name_len, "__metadata__") {
            p = st_skip_val(raw, p, end);
            continue;
        }
        if p >= end || raw[p] != 123 { return false; }
        p = p + 1;
        var dtype: i64 = -1;
        var d0: i64 = 1; var d1: i64 = 1; var d2: i64 = 1; var nd: i64 = 0;
        var doff: i64 = 0; var dend: i64 = 0;
        while p < end {
            p = st_skip_ws(raw, p, end);
            if p >= end || raw[p] == 125 { p = p + 1; break; }
            if raw[p] == 44 { p = p + 1; continue; }
            if raw[p] != 34 { return false; }
            let ko = p + 1;
            let ke = st_parse_str(raw, p, end);
            let kl = ke - 1 - ko;
            p = st_skip_ws(raw, ke, end);
            if p < end && raw[p] == 58 { p = st_skip_ws(raw, p + 1, end); }
            if st_key_eq(raw, ko, kl, "dtype") && p < end && raw[p] == 34 {
                let vo = p + 1;
                let ve = st_parse_str(raw, p, end);
                let vl = ve - 1 - vo;
                if st_key_eq(raw, vo, vl, "F32") { dtype = 0; }
                else if st_key_eq(raw, vo, vl, "F16") { dtype = 1; }
                else if st_key_eq(raw, vo, vl, "BF16") { dtype = 2; }
                else if st_key_eq(raw, vo, vl, "U32") { dtype = 3; }
                else if st_key_eq(raw, vo, vl, "I32") { dtype = 4; }
                else if st_key_eq(raw, vo, vl, "U8") { dtype = 5; }
                else if st_key_eq(raw, vo, vl, "F8_E4M3") { dtype = 6; }
                p = ve;
            } else if st_key_eq(raw, ko, kl, "shape") && p < end && raw[p] == 91 {
                p = p + 1;
                nd = 0;
                while p < end {
                    p = st_skip_ws(raw, p, end);
                    if p >= end || raw[p] == 93 { p = p + 1; break; }
                    if raw[p] == 44 { p = p + 1; continue; }
                    let dv = st_parse_i64(raw, p, end, pos_box);
                    p = pos_box[0];
                    if nd == 0 { d0 = dv; } else if nd == 1 { d1 = dv; } else if nd == 2 { d2 = dv; }
                    nd = nd + 1;
                }
            } else if st_key_eq(raw, ko, kl, "data_offsets") && p < end && raw[p] == 91 {
                p = p + 1;
                doff = st_parse_i64(raw, p, end, pos_box);
                p = st_skip_ws(raw, pos_box[0], end);
                if p < end && raw[p] == 44 { p = p + 1; }
                dend = st_parse_i64(raw, p, end, pos_box);
                p = st_skip_ws(raw, pos_box[0], end);
                if p < end && raw[p] == 93 { p = p + 1; }
            } else {
                p = st_skip_val(raw, p, end);
            }
        }
        if doff < 0 || dend < doff || sm.data_base + dend > raw.len { return false; }
        sm.tensors.push(StTensor {
            name_off: name_off, name_len: name_len, dtype: dtype,
            dim0: d0, dim1: d1, dim2: d2, n_dims: nd,
            data_off: doff, data_len: dend - doff,
        });
    }
    return sm.tensors.len > 0;
}

fn st_find_tensor(raw: const u8[:], sm: const StModel&, name: const u8[:]) -> i64 {
    for i in 0..sm.tensors.len {
        let t = sm.tensors[i];
        if st_key_eq(raw, t.name_off, t.name_len, name) { return i; }
    }
    return -1;
}

fn st_bf16_to_f32(raw: const u8[:], off: i64) -> f32 {
    let bits: i64 = ((raw[off] as i64) << 16) | ((raw[off + 1] as i64) << 24);
    return f32_from_u32_bits(bits);
}

fn st_build_bf16_lut(lut: f32[>..]&) {
    lut.resize(65536, 0.0);
    for u in 0..65536 {
        lut[u] = f32_from_u32_bits(u << 16);
    }
}

fn st_f32_to_f16(x: f32) -> u32 {
    if !(x == x) || x == 0.0 { return 0; }
    var sign: u32 = 0;
    var ax: f32 = x;
    if ax < 0.0 { sign = 32768; ax = -ax; }
    if ax >= 65504.0 { return sign | 31743; }
    if ax < 6.103515625e-5 {
        let m = (ax * 16777216.0 + 0.5) as i64;
        if m <= 0 { return sign; }
        if m >= 1024 { return sign | 1024; }
        return sign | (m as u32);
    }
    var e: i64 = 15;
    var v: f32 = ax;
    while v >= 2.0 { v = v * 0.5; e = e + 1; }
    while v < 1.0 { v = v * 2.0; e = e - 1; }
    let m = ((v - 1.0) * 1024.0 + 0.5) as i64;
    if m >= 1024 { e = e + 1; return sign | ((e as u32) << 10); }
    return sign | ((e as u32) << 10) | (m as u32);
}

// Quantize one BF16 row [K] into Group-32 Q4_0 (K/8 u32 nibbles + K/64 packed FP16 scale pairs).
fn st_quant_bf16_row_q4(
    raw: const u8[:], base: i64, r: i64, K: i64, lut: const f32[:],
    row_q4: distinct u32[:], row_sc: distinct u32[:]
) {
    let n_grps = K / 32;
    var vals: f32[32] = [0.0; 32];
    var qs: u32[32] = [0; 32];
    for g in 0..n_grps {
        let goff = base + (r * K + g * 32) * 2;
        var amax: f32 = 0.0;
        for j in 0..32 {
            let u: i64 = raw[goff + j * 2] | ((raw[goff + j * 2 + 1] as i64) << 8);
            let v = lut[u];
            vals[j] = v;
            let av = if v < 0.0 { -v } else { v };
            if av > amax { amax = av; }
        }
        let d: f32 = if amax > 1.0e-8 { amax / 7.0 } else { 0.0 };
        let id: f32 = if amax > 1.0e-8 { 7.0 / amax } else { 0.0 };
        for j in 0..32 {
            let qf = vals[j] * id;
            var qi = (if qf >= 0.0 { qf + 0.5 } else { qf - 0.5 }) as i64;
            if qi < -7 { qi = -7; }
            if qi > 7 { qi = 7; }
            qs[j] = (qi + 8) as u32;
        }
        // Pack low/high nibbles matching llama_gemv_q4_dp4a / Q4_0 layout (lo = 0..15, hi = 16..31)
        let oq = g * 4;
        for w in 0..4 {
            let b0 = qs[w * 4 + 0] | (qs[16 + w * 4 + 0] << 4);
            let b1 = qs[w * 4 + 1] | (qs[16 + w * 4 + 1] << 4);
            let b2 = qs[w * 4 + 2] | (qs[16 + w * 4 + 2] << 4);
            let b3 = qs[w * 4 + 3] | (qs[16 + w * 4 + 3] << 4);
            row_q4[oq + w] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        let f16 = st_f32_to_f16(d);
        if (g & 1) == 0 {
            row_sc[g >> 1] = f16;
        } else {
            row_sc[g >> 1] = row_sc[g >> 1] | (f16 << 16);
        }
    }
}

// =========================================================================
// Full Hugging Face Safetensors (+ config.json + tokenizer.json + MLX 4/8-bit)
// =========================================================================

fn st_is_safetensors(hdr: const u8[:], fsize: i64) -> bool {
    if hdr.len < 16 || fsize < 16 { return false; }
    // Reject GGUF ("GGUF") and Basalt ("BASALTMF") magic
    if hdr[0] == 71 && hdr[1] == 71 && hdr[2] == 85 && hdr[3] == 70 { return false; }
    if hdr[0] == 66 && hdr[1] == 65 && hdr[2] == 83 && hdr[3] == 65 { return false; }
    let hlen = rd_u64(hdr, 0);
    if hlen < 16 || hlen > 134217728 || hlen > fsize - 8 { return false; }
    var lim = if hdr.len < 64 { hdr.len } else { 64 };
    if 8 + hlen < lim { lim = 8 + hlen; }
    let p = st_skip_ws(hdr, 8, lim);
    return p < lim && hdr[p] == 123;
}

fn st_is_num_start(c: u8) -> bool {
    return (c >= 48 && c <= 57) || c == 45;
}

fn st_parse_f64(raw: const u8[:], p: i64, end: i64, out_pos: distinct i64[:]) -> f64 {
    var i = st_skip_ws(raw, p, end);
    var neg = false;
    if i < end && raw[i] == 45 { neg = true; i = i + 1; }
    var val: f64 = 0.0;
    while i < end && raw[i] >= 48 && raw[i] <= 57 {
        val = val * 10.0 + ((raw[i] - 48) as f64);
        i = i + 1;
    }
    if i < end && raw[i] == 46 {
        i = i + 1;
        var frac: f64 = 0.1;
        while i < end && raw[i] >= 48 && raw[i] <= 57 {
            val = val + ((raw[i] - 48) as f64) * frac;
            frac = frac * 0.1;
            i = i + 1;
        }
    }
    if i < end && (raw[i] == 101 || raw[i] == 69) {
        i = i + 1;
        var eneg = false;
        if i < end && raw[i] == 45 { eneg = true; i = i + 1; }
        else if i < end && raw[i] == 43 { i = i + 1; }
        var exp_v: i64 = 0;
        while i < end && raw[i] >= 48 && raw[i] <= 57 {
            if exp_v < 308 {
                exp_v = exp_v * 10 + ((raw[i] - 48) as i64);
                if exp_v > 308 { exp_v = 308; }
            }
            i = i + 1;
        }
        let ex: f64 = if eneg { -(exp_v as f64) } else { exp_v as f64 };
        val = val * pow(10.0, ex);
    }
    out_pos[0] = i;
    return if neg { -val } else { val };
}

fn st_hex_nibble(c: u8) -> i64 {
    if c >= 48 && c <= 57 { return (c - 48) as i64; }
    if c >= 97 && c <= 102 { return (c - 97 + 10) as i64; }
    if c >= 65 && c <= 70 { return (c - 65 + 10) as i64; }
    return 0;
}

fn st_push_utf8(cp: i64, out: u8[>..]&) {
    if cp < 128 {
        out.push(cp as u8);
    } else if cp < 2048 {
        out.push((192 | (cp >> 6)) as u8);
        out.push((128 | (cp & 63)) as u8);
    } else if cp < 65536 {
        out.push((224 | (cp >> 12)) as u8);
        out.push((128 | ((cp >> 6) & 63)) as u8);
        out.push((128 | (cp & 63)) as u8);
    } else {
        out.push((240 | (cp >> 18)) as u8);
        out.push((128 | ((cp >> 12) & 63)) as u8);
        out.push((128 | ((cp >> 6) & 63)) as u8);
        out.push((128 | (cp & 63)) as u8);
    }
}

fn st_unescape_json_str(raw: const u8[:], off: i64, len: i64, out: u8[>..]&) {
    var i: i64 = 0;
    while i < len {
        let c = raw[off + i];
        if c == 92 && i + 1 < len {
            let n = raw[off + i + 1];
            if n == 34 { out.push(34); i = i + 2; }
            else if n == 92 { out.push(92); i = i + 2; }
            else if n == 47 { out.push(47); i = i + 2; }
            else if n == 98 { out.push(8); i = i + 2; }
            else if n == 102 { out.push(12); i = i + 2; }
            else if n == 110 { out.push(10); i = i + 2; }
            else if n == 114 { out.push(13); i = i + 2; }
            else if n == 116 { out.push(9); i = i + 2; }
            else if n == 117 && i + 5 < len {
                let u1 = (st_hex_nibble(raw[off + i + 2]) << 12)
                       | (st_hex_nibble(raw[off + i + 3]) << 8)
                       | (st_hex_nibble(raw[off + i + 4]) << 4)
                       | st_hex_nibble(raw[off + i + 5]);
                i = i + 6;
                if u1 >= 55296 && u1 <= 56319 && i + 5 < len && raw[off + i] == 92 && raw[off + i + 1] == 117 {
                    let u2 = (st_hex_nibble(raw[off + i + 2]) << 12)
                           | (st_hex_nibble(raw[off + i + 3]) << 8)
                           | (st_hex_nibble(raw[off + i + 4]) << 4)
                           | st_hex_nibble(raw[off + i + 5]);
                    if u2 >= 56320 && u2 <= 57343 {
                        let cp = 65536 + ((u1 - 55296) << 10) + (u2 - 56320);
                        st_push_utf8(cp, out);
                        i = i + 6;
                    } else {
                        st_push_utf8(u1, out);
                    }
                } else {
                    st_push_utf8(u1, out);
                }
            } else {
                out.push(n);
                i = i + 2;
            }
        } else {
            out.push(c);
            i = i + 1;
        }
    }
}

// Parse Hugging Face config.json into GgufModel + cfg_out[4] = [q_bits, q_group, tie_emb, rope_interleaved].
fn st_parse_config_json(raw: const u8[:], gm: GgufModel&, cfg_out: distinct i64[:]) -> bool {
    let end = raw.len;
    var p = st_skip_ws(raw, 0, end);
    if p >= end || raw[p] != 123 { return false; }
    p = p + 1;
    cfg_out[0] = 0;  // q_bits (0 = unquantized BF16/F16/F32, 4/8 = MLX)
    cfg_out[1] = 64; // q_group
    cfg_out[2] = 1;  // tie_word_embeddings (default true)
    cfg_out[3] = 0;  // rope_interleaved (default false = HF half-rotated)
    gm.rms_eps = 1.0e-5;
    gm.rope_theta = 10000.0;
    gm.bos_id = 1;
    gm.eos_id = 2;
    var pos_box: i64[1] = [0];

    while p < end {
        p = st_skip_ws(raw, p, end);
        if p >= end || raw[p] == 125 { break; }
        if raw[p] == 44 { p = p + 1; continue; }
        if raw[p] != 34 { break; }
        let ko = p + 1;
        let ke = st_parse_str(raw, p, end);
        let kl = ke - 1 - ko;
        p = st_skip_ws(raw, ke, end);
        if p < end && raw[p] == 58 { p = st_skip_ws(raw, p + 1, end); }

        if st_key_eq(raw, ko, kl, "hidden_size") && p < end && st_is_num_start(raw[p]) {
            gm.n_embd = st_parse_i64(raw, p, end, pos_box); p = pos_box[0];
        } else if st_key_eq(raw, ko, kl, "intermediate_size") && p < end && st_is_num_start(raw[p]) {
            gm.n_ff = st_parse_i64(raw, p, end, pos_box); p = pos_box[0];
        } else if st_key_eq(raw, ko, kl, "num_hidden_layers") && p < end && st_is_num_start(raw[p]) {
            gm.n_layers = st_parse_i64(raw, p, end, pos_box); p = pos_box[0];
        } else if st_key_eq(raw, ko, kl, "num_attention_heads") && p < end && st_is_num_start(raw[p]) {
            gm.n_head = st_parse_i64(raw, p, end, pos_box); p = pos_box[0];
        } else if st_key_eq(raw, ko, kl, "num_key_value_heads") && p < end && st_is_num_start(raw[p]) {
            gm.n_head_kv = st_parse_i64(raw, p, end, pos_box); p = pos_box[0];
        } else if st_key_eq(raw, ko, kl, "vocab_size") && p < end && st_is_num_start(raw[p]) {
            gm.vocab_size = st_parse_i64(raw, p, end, pos_box); p = pos_box[0];
        } else if st_key_eq(raw, ko, kl, "rms_norm_eps") && p < end && st_is_num_start(raw[p]) {
            gm.rms_eps = st_parse_f64(raw, p, end, pos_box) as f32; p = pos_box[0];
        } else if st_key_eq(raw, ko, kl, "rope_theta") && p < end && st_is_num_start(raw[p]) {
            gm.rope_theta = st_parse_f64(raw, p, end, pos_box) as f32; p = pos_box[0];
        } else if st_key_eq(raw, ko, kl, "bos_token_id") {
            if p < end && raw[p] == 91 {
                gm.bos_id = st_parse_i64(raw, p + 1, end, pos_box);
                p = st_skip_val(raw, p, end);
            } else if p < end && raw[p] >= 48 && raw[p] <= 57 {
                gm.bos_id = st_parse_i64(raw, p, end, pos_box); p = pos_box[0];
            } else {
                p = st_skip_val(raw, p, end);
            }
        } else if st_key_eq(raw, ko, kl, "eos_token_id") {
            if p < end && raw[p] == 91 {
                gm.eos_id = st_parse_i64(raw, p + 1, end, pos_box);
                p = st_skip_val(raw, p, end);
            } else if p < end && raw[p] >= 48 && raw[p] <= 57 {
                gm.eos_id = st_parse_i64(raw, p, end, pos_box); p = pos_box[0];
            } else {
                p = st_skip_val(raw, p, end);
            }
        } else if st_key_eq(raw, ko, kl, "tie_word_embeddings") {
            if p < end && raw[p] == 102 { cfg_out[2] = 0; } else if p < end && raw[p] == 116 { cfg_out[2] = 1; }
            p = st_skip_val(raw, p, end);
        } else if st_key_eq(raw, ko, kl, "rope_interleaved") {
            if p < end && raw[p] == 116 { cfg_out[3] = 1; } else { cfg_out[3] = 0; }
            p = st_skip_val(raw, p, end);
        } else if (st_key_eq(raw, ko, kl, "quantization") || st_key_eq(raw, ko, kl, "quantization_config")) && p < end && raw[p] == 123 {
            let qend = st_skip_val(raw, p, end);
            var qp = p + 1;
            while qp < qend {
                qp = st_skip_ws(raw, qp, qend);
                if qp >= qend || raw[qp] == 125 { break; }
                if raw[qp] == 44 { qp = qp + 1; continue; }
                if raw[qp] != 34 { break; }
                let qko = qp + 1;
                let qke = st_parse_str(raw, qp, qend);
                let qkl = qke - 1 - qko;
                qp = st_skip_ws(raw, qke, qend);
                if qp < qend && raw[qp] == 58 { qp = st_skip_ws(raw, qp + 1, qend); }
                if st_key_eq(raw, qko, qkl, "bits") && qp < qend && st_is_num_start(raw[qp]) {
                    cfg_out[0] = st_parse_i64(raw, qp, qend, pos_box); qp = pos_box[0];
                } else if st_key_eq(raw, qko, qkl, "group_size") && qp < qend && st_is_num_start(raw[qp]) {
                    cfg_out[1] = st_parse_i64(raw, qp, qend, pos_box); qp = pos_box[0];
                } else {
                    qp = st_skip_val(raw, qp, qend);
                }
            }
            p = qend;
        } else {
            p = st_skip_val(raw, p, end);
        }
    }
    if gm.n_head_kv <= 0 { gm.n_head_kv = gm.n_head; }
    return gm.n_embd > 0 && gm.n_ff > 0 && gm.n_layers > 0 && gm.n_head > 0 && gm.vocab_size > 0;
}

// Parse Hugging Face tokenizer.json ("model.vocab", "model.merges", "added_tokens") into GgufModel + tok_buf.
fn st_parse_tokenizer_json(raw: const u8[:], gm: GgufModel&, tok_buf: u8[>..]&) -> bool {
    let end = raw.len;
    var p = st_skip_ws(raw, 0, end);
    if p >= end || raw[p] != 123 { return false; }
    p = p + 1;
    let V = gm.vocab_size;
    gm.tok_off.resize(V, 0);
    gm.tok_len.resize(V, 0);
    gm.merge_off.resize(0, 0);
    gm.merge_len.resize(0, 0);
    tok_buf.resize(0, 0);
    var pos_box: i64[1] = [0];
    var got_vocab = false;

    while p < end {
        p = st_skip_ws(raw, p, end);
        if p >= end || raw[p] == 125 { break; }
        if raw[p] == 44 { p = p + 1; continue; }
        if raw[p] != 34 { break; }
        let ko = p + 1;
        let ke = st_parse_str(raw, p, end);
        let kl = ke - 1 - ko;
        p = st_skip_ws(raw, ke, end);
        if p < end && raw[p] == 58 { p = st_skip_ws(raw, p + 1, end); }

        if st_key_eq(raw, ko, kl, "added_tokens") && p < end && raw[p] == 91 {
            let aend = st_skip_val(raw, p, end);
            var ap = p + 1;
            while ap < aend {
                ap = st_skip_ws(raw, ap, aend);
                if ap >= aend || raw[ap] == 93 { break; }
                if raw[ap] == 44 { ap = ap + 1; continue; }
                if raw[ap] != 123 { ap = st_skip_val(raw, ap, aend); continue; }
                let oend = st_skip_val(raw, ap, aend);
                var op = ap + 1;
                var aid: i64 = -1;
                var co: i64 = 0; var cl: i64 = 0;
                while op < oend {
                    op = st_skip_ws(raw, op, oend);
                    if op >= oend || raw[op] == 125 { break; }
                    if raw[op] == 44 { op = op + 1; continue; }
                    if raw[op] != 34 { break; }
                    let oko = op + 1;
                    let oke = st_parse_str(raw, op, oend);
                    let okl = oke - 1 - oko;
                    op = st_skip_ws(raw, oke, oend);
                    if op < oend && raw[op] == 58 { op = st_skip_ws(raw, op + 1, oend); }
                    if st_key_eq(raw, oko, okl, "id") {
                        aid = st_parse_i64(raw, op, oend, pos_box); op = pos_box[0];
                    } else if st_key_eq(raw, oko, okl, "content") && op < oend && raw[op] == 34 {
                        co = op + 1;
                        let ce = st_parse_str(raw, op, oend);
                        cl = ce - 1 - co;
                        op = ce;
                    } else {
                        op = st_skip_val(raw, op, oend);
                    }
                }
                if aid >= 0 && aid < V && cl > 0 {
                    let bo = tok_buf.len;
                    st_unescape_json_str(raw, co, cl, tok_buf);
                    gm.tok_off[aid] = bo;
                    gm.tok_len[aid] = tok_buf.len - bo;
                }
                ap = oend;
            }
            p = aend;
        } else if st_key_eq(raw, ko, kl, "model") && p < end && raw[p] == 123 {
            let mend = st_skip_val(raw, p, end);
            var mp = p + 1;
            while mp < mend {
                mp = st_skip_ws(raw, mp, mend);
                if mp >= mend || raw[mp] == 125 { break; }
                if raw[mp] == 44 { mp = mp + 1; continue; }
                if raw[mp] != 34 { break; }
                let mko = mp + 1;
                let mke = st_parse_str(raw, mp, mend);
                let mkl = mke - 1 - mko;
                mp = st_skip_ws(raw, mke, mend);
                if mp < mend && raw[mp] == 58 { mp = st_skip_ws(raw, mp + 1, mend); }

                if st_key_eq(raw, mko, mkl, "vocab") && mp < mend && raw[mp] == 123 {
                    let vend = st_skip_val(raw, mp, mend);
                    var vp = mp + 1;
                    while vp < vend {
                        vp = st_skip_ws(raw, vp, vend);
                        if vp >= vend || raw[vp] == 125 { break; }
                        if raw[vp] == 44 { vp = vp + 1; continue; }
                        if raw[vp] != 34 { break; }
                        let to = vp + 1;
                        let te = st_parse_str(raw, vp, vend);
                        let tl = te - 1 - to;
                        vp = st_skip_ws(raw, te, vend);
                        if vp < vend && raw[vp] == 58 { vp = st_skip_ws(raw, vp + 1, vend); }
                        let tid = st_parse_i64(raw, vp, vend, pos_box);
                        vp = pos_box[0];
                        if tid >= 0 && tid < V {
                            let bo = tok_buf.len;
                            st_unescape_json_str(raw, to, tl, tok_buf);
                            gm.tok_off[tid] = bo;
                            gm.tok_len[tid] = tok_buf.len - bo;
                        }
                    }
                    got_vocab = true;
                    mp = vend;
                } else if st_key_eq(raw, mko, mkl, "merges") && mp < mend && raw[mp] == 91 {
                    let mgend = st_skip_val(raw, mp, mend);
                    var mgp = mp + 1;
                    while mgp < mgend {
                        mgp = st_skip_ws(raw, mgp, mgend);
                        if mgp >= mgend || raw[mgp] == 93 { break; }
                        if raw[mgp] == 44 { mgp = mgp + 1; continue; }
                        if raw[mgp] == 34 {
                            // String merge: "a b"
                            let mo = mgp + 1;
                            let me = st_parse_str(raw, mgp, mgend);
                            let ml = me - 1 - mo;
                            let bo = tok_buf.len;
                            st_unescape_json_str(raw, mo, ml, tok_buf);
                            gm.merge_off.push(bo);
                            gm.merge_len.push(tok_buf.len - bo);
                            mgp = me;
                        } else if raw[mgp] == 91 {
                            // 2-element array merge: ["a", "b"] (Llama 3 / modern HF tokenizers)
                            let pe = st_skip_val(raw, mgp, mgend);
                            var pp = st_skip_ws(raw, mgp + 1, pe);
                            if pp < pe && raw[pp] == 34 {
                                let a0 = pp + 1;
                                let ae = st_parse_str(raw, pp, pe);
                                let al = ae - 1 - a0;
                                pp = st_skip_ws(raw, ae, pe);
                                if pp < pe && raw[pp] == 44 { pp = st_skip_ws(raw, pp + 1, pe); }
                                if pp < pe && raw[pp] == 34 {
                                    let b0 = pp + 1;
                                    let be = st_parse_str(raw, pp, pe);
                                    let bl = be - 1 - b0;
                                    let bo = tok_buf.len;
                                    st_unescape_json_str(raw, a0, al, tok_buf);
                                    tok_buf.push(32); // space separator matching GGUF merges
                                    st_unescape_json_str(raw, b0, bl, tok_buf);
                                    gm.merge_off.push(bo);
                                    gm.merge_len.push(tok_buf.len - bo);
                                }
                            }
                            mgp = pe;
                        } else {
                            mgp = st_skip_val(raw, mgp, mgend);
                        }
                    }
                    mp = mgend;
                } else {
                    mp = st_skip_val(raw, mp, mend);
                }
            }
            p = mend;
        } else {
            p = st_skip_val(raw, p, end);
        }
    }
    return got_vocab;
}

fn st_read_scalar(raw: const u8[:], base: i64, dtype: i64, idx: i64, bf16_lut: const f32[:], f16_lut: const f32[:]) -> f32 {
    if dtype == 2 {
        let off = base + idx * 2;
        let u: i64 = raw[off] | ((raw[off + 1] as i64) << 8);
        return bf16_lut[u];
    }
    if dtype == 1 {
        let off = base + idx * 2;
        let u: i64 = raw[off] | ((raw[off + 1] as i64) << 8);
        return f16_lut[u];
    }
    return f32_from_u32_bits(rd_u32(raw, base + idx * 4));
}

fn st_dtype_bytes(dtype: i64) -> i64 {
    if dtype == 0 || dtype == 3 || dtype == 4 { return 4; }
    if dtype == 1 || dtype == 2 { return 2; }
    return 0;
}

fn st_is_float_dtype(dtype: i64) -> bool {
    return dtype == 0 || dtype == 1 || dtype == 2;
}

// Load a 1D norm weight tensor (F32 / F16 / BF16) into FP32 slice out[out_off..out_off+n].
fn st_load_f32_1d(
    raw: const u8[:], sm: const StModel&, name: const u8[:],
    out: distinct f32[:], out_off: i64, n: i64,
    bf16_lut: const f32[:], f16_lut: const f32[:]
) -> bool {
    if n <= 0 || out_off < 0 || out_off + n > out.len { return false; }
    let tid = st_find_tensor(raw, sm, name);
    if tid < 0 { return false; }
    let t = sm.tensors[tid];
    if !st_is_float_dtype(t.dtype) { return false; }
    let elem_b = st_dtype_bytes(t.dtype);
    if t.dim0 != n || t.data_len < n * elem_b { return false; }
    let base = sm.data_base + t.data_off;
    for i in 0..n {
        out[out_off + i] = st_read_scalar(raw, base, t.dtype, i, bf16_lut, f16_lut);
    }
    return true;
}

// Pack 32 FP32 values into one Group-32 Q4_0 block (4 u32 nibbles + 1 f32 scale).
fn st_pack_q4_block(vals: const f32[:], out_q4: distinct u32[:], q_off: i64, out_sc: distinct f32[:], sc_off: i64) {
    var amax: f32 = 0.0;
    for j in 0..32 {
        let av = if vals[j] < 0.0 { -vals[j] } else { vals[j] };
        if av > amax { amax = av; }
    }
    let d: f32 = if amax > 1.0e-8 { amax / 7.0 } else { 0.0 };
    let id: f32 = if amax > 1.0e-8 { 7.0 / amax } else { 0.0 };
    var qs: u32[32] = [0; 32];
    for j in 0..32 {
        let qf = vals[j] * id;
        var qi = (if qf >= 0.0 { qf + 0.5 } else { qf - 0.5 }) as i64;
        if qi < -7 { qi = -7; }
        if qi > 7 { qi = 7; }
        qs[j] = (qi + 8) as u32;
    }
    for w in 0..4 {
        var pk: u32 = 0;
        for j in 0..8 {
            pk = pk | (qs[w * 8 + j] << ((j * 4) as u32));
        }
        out_q4[q_off + w] = pk;
    }
    out_sc[sc_off] = d;
}

fn st_quant_row_mlx(
    raw: const u8[:], w_base: i64, s_base: i64, b_base: i64,
    src_r: i64, u32_per_row: i64, n_grps: i64, n_mgrp: i64,
    q_bits: i64, q_group: i64, per_u32: i64, mask: i64, s_dt: i64, b_dt: i64,
    bf16_lut: const f32[:], f16_lut: const f32[:],
    row_q4: distinct u32[:], row_sc: distinct f32[:]
) {
    var vals: f32[32] = [0.0; 32];
    for g in 0..n_grps {
        let k0 = g * 32;
        for j in 0..32 {
            let k = k0 + j;
            let mg = k / q_group;
            let sc = st_read_scalar(raw, s_base, s_dt, src_r * n_mgrp + mg, bf16_lut, f16_lut);
            let bi = st_read_scalar(raw, b_base, b_dt, src_r * n_mgrp + mg, bf16_lut, f16_lut);
            let uw = rd_u32(raw, w_base + (src_r * u32_per_row + (k / per_u32)) * 4);
            let qv = (uw >> ((k % per_u32) * q_bits)) & mask;
            vals[j] = (qv as f32) * sc + bi;
        }
        st_pack_q4_block(vals, row_q4, g * 4, row_sc, g);
    }
}

fn st_quant_row_dense(
    raw: const u8[:], w_base: i64, dt: i64, src_r: i64, cols: i64, n_grps: i64,
    bf16_lut: const f32[:], f16_lut: const f32[:],
    row_q4: distinct u32[:], row_sc: distinct f32[:]
) {
    var vals: f32[32] = [0.0; 32];
    for g in 0..n_grps {
        let k0 = src_r * cols + g * 32;
        for j in 0..32 {
            vals[j] = st_read_scalar(raw, w_base, dt, k0 + j, bf16_lut, f16_lut);
        }
        st_pack_q4_block(vals, row_q4, g * 4, row_sc, g);
    }
}

// Parallel multi-dtype weight matrix loader (BF16 / F16 / F32 AND MLX 4-bit / 8-bit U32+scales+biases) -> Q4_0!
// Validates exact [exp_rows, exp_cols], dtypes, divisors, and buffer bounds before touching memory.
// When perm_rope == true, permutes each head's rows from HF half-rotated (j, j+d_h/2) to GGUF interleaved (2*j, 2*j+1).
fn st_load_mat_to_q4(
    raw: const u8[:], sm: const StModel&, base_name: const u8[:],
    exp_rows: i64, exp_cols: i64,
    q_bits: i64, q_group: i64, perm_rope: bool, d_h: i64,
    bf16_lut: const f32[:], f16_lut: const f32[:],
    out_q4: distinct u32[:], out_q4_off: i64,
    out_sc: distinct f32[:], out_sc_off: i64
) -> bool {
    if exp_rows <= 0 || exp_cols <= 0 || (exp_cols % 32) != 0 { return false; }
    if perm_rope && (d_h <= 0 || (d_h % 2) != 0 || (exp_rows % d_h) != 0) { return false; }
    var wname: u8[>..] = [];
    format(wname, base_name, ".weight");
    let tid = st_find_tensor(raw, sm, wname);
    if tid < 0 { return false; }
    let t = sm.tensors[tid];
    let w_base = sm.data_base + t.data_off;
    let rows = t.dim0;
    if rows != exp_rows { return false; }
    let half_dh = d_h / 2;

    if t.dtype == 3 {
        // Native MLX affine quantized tensor: U32 packed + .scales + .biases
        if q_bits != 4 && q_bits != 8 { return false; }
        if q_group <= 0 || (exp_cols % q_group) != 0 { return false; }
        var sname: u8[>..] = []; format(sname, base_name, ".scales");
        var bname: u8[>..] = []; format(bname, base_name, ".biases");
        let sid = st_find_tensor(raw, sm, sname);
        let bid = st_find_tensor(raw, sm, bname);
        if sid < 0 || bid < 0 { return false; }
        let ts = sm.tensors[sid];
        let tb = sm.tensors[bid];
        if !st_is_float_dtype(ts.dtype) || !st_is_float_dtype(tb.dtype) { return false; }
        let per_u32 = 32 / q_bits;
        let cols = t.dim1 * per_u32;
        if cols != exp_cols { return false; }
        let n_grps = cols / 32;
        let q_words = cols / 8;
        let n_mgrp = cols / q_group;
        if ts.dim0 != rows || ts.dim1 != n_mgrp || tb.dim0 != rows || tb.dim1 != n_mgrp { return false; }
        if t.data_len < rows * t.dim1 * 4 { return false; }
        if ts.data_len < rows * n_mgrp * st_dtype_bytes(ts.dtype) { return false; }
        if tb.data_len < rows * n_mgrp * st_dtype_bytes(tb.dtype) { return false; }
        if out_q4_off < 0 || out_q4_off + rows * q_words > out_q4.len { return false; }
        if out_sc_off < 0 || out_sc_off + rows * n_grps > out_sc.len { return false; }
        let s_base = sm.data_base + ts.data_off;
        let b_base = sm.data_base + tb.data_off;
        let mask: i64 = (1 << q_bits) - 1;
        let u32_per_row = t.dim1;
        let s_dt = ts.dtype;
        let b_dt = tb.dtype;
        let q_dst = out_q4[out_q4_off .. out_q4_off + rows * q_words];
        let s_dst = out_sc[out_sc_off .. out_sc_off + rows * n_grps];

        par for dst_r in 0..rows {
            var src_r = dst_r;
            if perm_rope {
                let h = dst_r / d_h;
                let lr = dst_r - h * d_h;
                src_r = if (lr & 1) == 0 { h * d_h + (lr >> 1) } else { h * d_h + half_dh + (lr >> 1) };
            }
            st_quant_row_mlx(raw, w_base, s_base, b_base, src_r, u32_per_row, n_grps, n_mgrp,
                             q_bits, q_group, per_u32, mask, s_dt, b_dt, bf16_lut, f16_lut,
                             q_dst.chunk(dst_r, rows), s_dst.chunk(dst_r, rows));
        }
        return true;
    }

    // Standard BF16 / F16 / F32 tensor
    if !st_is_float_dtype(t.dtype) { return false; }
    let cols = t.dim1;
    if cols != exp_cols { return false; }
    let elem_b = st_dtype_bytes(t.dtype);
    if t.data_len < rows * cols * elem_b { return false; }
    let n_grps = cols / 32;
    let q_words = cols / 8;
    if out_q4_off < 0 || out_q4_off + rows * q_words > out_q4.len { return false; }
    if out_sc_off < 0 || out_sc_off + rows * n_grps > out_sc.len { return false; }
    let dt = t.dtype;
    let q_dst = out_q4[out_q4_off .. out_q4_off + rows * q_words];
    let s_dst = out_sc[out_sc_off .. out_sc_off + rows * n_grps];
    par for dst_r in 0..rows {
        var src_r = dst_r;
        if perm_rope {
            let h = dst_r / d_h;
            let lr = dst_r - h * d_h;
            src_r = if (lr & 1) == 0 { h * d_h + (lr >> 1) } else { h * d_h + half_dh + (lr >> 1) };
        }
        st_quant_row_dense(raw, w_base, dt, src_r, cols, n_grps, bf16_lut, f16_lut,
                           q_dst.chunk(dst_r, rows), s_dst.chunk(dst_r, rows));
    }
    return true;
}

// Helper: extract parent directory of a file path (including trailing '/'), or "./" if none.
fn st_parent_dir(path: const u8[:], out: u8[>..]&) {
    out.resize(0, 0);
    var last_slash: i64 = -1;
    for i in 0..path.len {
        if path[i] == 47 { last_slash = i; }
    }
    if last_slash >= 0 {
        for i in 0..(last_slash + 1) { out.push(path[i]); }
    } else {
        out.push(46); out.push(47);
    }
}

fn st_layer_name(out: u8[>..]&, l: i64, suffix: const u8[:]) {
    out.resize(0, 0);
    format(out, "model.layers.", l, ".", suffix);
}
