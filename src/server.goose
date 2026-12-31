// llama.goose: Pure-Goose OpenAI-compatible Chat Completions + SSE layer on top of honk.
//
// Keeps the loaded model hot in VRAM and streams tokens directly over TCP via honk's
// AnTT-verified HTTP/1.1 + Radix Trie + stackless coroutine engine (exact OpenAI `usage` + `timings`).

import std;
import file_io;
import honk from "da-z/honk@v0.4.1";
import vk_compute from "da-z/goose-gpu@v0.2.0";

fn srv_buf_eq(a: const u8[:], off: i64, len: i64, pat: const u8[:]) -> bool {
    if len != pat.len || off + len > a.len { return false; }
    for i in 0..len {
        if a[off + i] != pat[i] { return false; }
    }
    return true;
}

fn srv_buf_starts(a: const u8[:], off: i64, end: i64, pat: const u8[:]) -> bool {
    if off + pat.len > end { return false; }
    for i in 0..pat.len {
        if a[off + i] != pat[i] { return false; }
    }
    return true;
}

fn srv_skip_ws(raw: const u8[:], p: i64, end: i64) -> i64 {
    var i = p;
    while i < end {
        let c = raw[i];
        if c == 32 || c == 9 || c == 10 || c == 13 { i = i + 1; } else { break; }
    }
    return i;
}

fn srv_hex_nibble(c: u8) -> i64 {
    if c >= 48 && c <= 57 { return c - 48; }
    if c >= 65 && c <= 70 { return c - 55; }
    if c >= 97 && c <= 102 { return c - 87; }
    return -1;
}

// Decode a JSON string starting at raw[p] == '"' into `out`, returning index after closing '"'.
fn srv_read_json_str(raw: const u8[:], p: i64, end: i64, out: u8[>..]&) -> i64 {
    out.resize(0, 0);
    if p >= end || raw[p] != 34 { return p; }
    var i = p + 1;
    while i < end {
        let c = raw[i];
        if c == 34 { return i + 1; }
        if c == 92 && i + 1 < end {
            let e = raw[i + 1];
            if e == 110 { out.push(10); i = i + 2; }      // \n
            else if e == 114 { out.push(13); i = i + 2; } // \r
            else if e == 116 { out.push(9); i = i + 2; }  // \t
            else if e == 34 || e == 92 || e == 47 { out.push(e); i = i + 2; }
            else if e == 117 && i + 5 < end {
                let h0 = srv_hex_nibble(raw[i + 2]);
                let h1 = srv_hex_nibble(raw[i + 3]);
                let h2 = srv_hex_nibble(raw[i + 4]);
                let h3 = srv_hex_nibble(raw[i + 5]);
                if h0 >= 0 && h1 >= 0 && h2 >= 0 && h3 >= 0 {
                    let cp = (h0 << 12) | (h1 << 8) | (h2 << 4) | h3;
                    if cp < 0x80 {
                        out.push(cp as u8);
                    } else if cp < 0x800 {
                        out.push((0xC0 | (cp >> 6)) as u8);
                        out.push((0x80 | (cp & 0x3F)) as u8);
                    } else {
                        out.push((0xE0 | (cp >> 12)) as u8);
                        out.push((0x80 | ((cp >> 6) & 0x3F)) as u8);
                        out.push((0x80 | (cp & 0x3F)) as u8);
                    }
                }
                i = i + 6;
            }
            else { out.push(e); i = i + 2; }
        } else {
            out.push(c);
            i = i + 1;
        }
    }
    return end;
}

fn srv_skip_json_val(raw: const u8[:], p: i64, end: i64) -> i64 {
    var i = srv_skip_ws(raw, p, end);
    if i >= end { return end; }
    if raw[i] == 34 {
        var dummy: u8[>..] = [];
        return srv_read_json_str(raw, i, end, dummy);
    }
    if raw[i] == 123 || raw[i] == 91 {
        let open_c = raw[i];
        let close_c: u8 = if open_c == 123 { 125 } else { 93 };
        var depth: i64 = 1;
        i = i + 1;
        while i < end && depth > 0 {
            if raw[i] == 34 {
                i = i + 1;
                while i < end {
                    if raw[i] == 92 { i = i + 2; }
                    else if raw[i] == 34 { i = i + 1; break; }
                    else { i = i + 1; }
                }
            } else {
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

// Format a non-negative f64 with 2 decimal places (always valid JSON number, no NaN/Inf/sci).
fn srv_append_f2(out: u8[>..]&, v: f64) {
    var x = v;
    if !(x > 0.0) || x > 1.0e12 { x = 0.0; }
    let scaled = (x * 100.0 + 0.5) as i64;
    let whole = scaled / 100;
    let frac = scaled - whole * 100;
    format(out, whole, ".");
    if frac < 10 { out.push(48); }
    format(out, frac);
}

fn srv_append_timings(
    out: u8[>..]&, prompt_toks: i64, dec_toks: i64,
    prefill_ms: f64, decode_ms: f64
) {
    let p_tps = if prefill_ms > 0.001 { prompt_toks * 1000.0 / prefill_ms } else { 0.0 };
    let d_tps = if decode_ms > 0.001 { dec_toks * 1000.0 / decode_ms } else { 0.0 };
    format(out, "\"timings\":{\"prompt_n\":", prompt_toks, ",\"prompt_ms\":");
    srv_append_f2(out, prefill_ms);
    format(out, ",\"prompt_per_second\":");
    srv_append_f2(out, p_tps);
    format(out, ",\"predicted_n\":", dec_toks, ",\"predicted_ms\":");
    srv_append_f2(out, decode_ms);
    format(out, ",\"predicted_per_second\":");
    srv_append_f2(out, d_tps);
    let bk: const u8[:] = if vk_is_cuda() != 0 { "CUDA" } else if vk_is_hip() != 0 { "ROCm" } else if goose_is_apple() != 0 { "Metal" } else { "Vulkan" };
    format(out, ",\"backend\":\"", bk, "\"}");
}

fn srv_sse_role(ctx: const HonkContext&, model_id: const u8[:]) -> bool {
    var ev: u8[>..] = [];
    format(ev, "{\"id\":\"chatcmpl-goose\",\"object\":\"chat.completion.chunk\",\"created\":1798648000,\"model\":\"", model_id, "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}");
    return honk_sse_data(ctx, ev);
}

fn srv_sse_delta(ctx: const HonkContext&, model_id: const u8[:], field_name: const u8[:], text: const u8[:]) -> bool {
    if text.len == 0 { return true; }
    var ev: u8[>..] = [];
    format(ev, "{\"id\":\"chatcmpl-goose\",\"object\":\"chat.completion.chunk\",\"created\":1798648000,\"model\":\"", model_id, "\",\"choices\":[{\"index\":0,\"delta\":{\"");
    format(ev, field_name, "\":\"");
    honk_json_escape(ev, text);
    format(ev, "\"},\"finish_reason\":null}]}");
    return honk_sse_data(ctx, ev);
}

fn srv_sse_tool_call(
    ctx: const HonkContext&, model_id: const u8[:],
    tc_idx: i64, fn_name: const u8[:], fn_args: const u8[:]
) -> bool {
    var ev: u8[>..] = [];
    format(ev, "{\"id\":\"chatcmpl-goose\",\"object\":\"chat.completion.chunk\",\"created\":1798648000,\"model\":\"", model_id, "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":", tc_idx, ",\"id\":\"call_goose_", tc_idx, "\",\"type\":\"function\",\"function\":{\"name\":\"");
    honk_json_escape(ev, fn_name);
    format(ev, "\",\"arguments\":\"");
    honk_json_escape(ev, fn_args);
    format(ev, "\"}}]},\"finish_reason\":null}]}");
    return honk_sse_data(ctx, ev);
}

fn srv_find_substr(hay: const u8[:], start: i64, pat: const u8[:]) -> i64 {
    if pat.len == 0 || start + pat.len > hay.len { return -1; }
    let lim = hay.len - pat.len;
    var i = start;
    while i <= lim {
        var ok = true;
        for j in 0..pat.len {
            if hay[i + j] != pat[j] { ok = false; break; }
        }
        if ok { return i; }
        i = i + 1;
    }
    return -1;
}

// Length of longest suffix of `buf` that is a strict prefix of `pat` (0 .. pat.len - 1).
fn srv_partial_suffix_len(buf: const u8[:], pat: const u8[:]) -> i64 {
    var max_k = pat.len - 1;
    if buf.len < max_k { max_k = buf.len; }
    var k = max_k;
    while k > 0 {
        let off = buf.len - k;
        var ok = true;
        for j in 0..k {
            if buf[off + j] != pat[j] { ok = false; break; }
        }
        if ok { return k; }
        k = k - 1;
    }
    return 0;
}

fn srv_is_json_scalar_or_container(s: const u8[:], off: i64, len: i64) -> bool {
    if len <= 0 { return false; }
    let c0 = s[off];
    if c0 == 123 && s[off + len - 1] == 125 { return true; } // {...}
    if c0 == 91 && s[off + len - 1] == 93 { return true; }   // [...]
    if srv_buf_eq(s, off, len, "true") || srv_buf_eq(s, off, len, "false") || srv_buf_eq(s, off, len, "null") {
        return true;
    }
    // Check strict JSON number
    var i = off;
    let end = off + len;
    if i < end && s[i] == 45 { i = i + 1; }
    if i >= end || s[i] < 48 || s[i] > 57 { return false; }
    var dots: i64 = 0;
    while i < end {
        let c = s[i];
        if c >= 48 && c <= 57 { i = i + 1; }
        else if c == 46 && dots == 0 { dots = 1; i = i + 1; }
        else { return false; }
    }
    return s[end - 1] != 46;
}

// Parse <tool_call> body in either JSON format `{"name":..., "arguments":...}`
// or Qwen4 XML format `<function=name><parameter=k>v</parameter></function>`.
fn srv_parse_tool_call_body(body: const u8[:], out_name: u8[>..]&, out_args: u8[>..]&) -> bool {
    out_name.resize(0, 0);
    out_args.resize(0, 0);
    let p0 = srv_skip_ws(body, 0, body.len);
    if p0 >= body.len { return false; }

    // Format A: Qwen4 XML `<function=NAME><parameter=KEY>VAL</parameter>...</function>`
    let fn_pos = srv_find_substr(body, p0, "<function=");
    if fn_pos >= 0 {
        let ns = fn_pos + 10;
        var ne = ns;
        while ne < body.len && body[ne] != 62 && body[ne] != 10 && body[ne] != 13 && body[ne] != 32 {
            ne = ne + 1;
        }
        if ne <= ns || ne >= body.len { return false; }
        for i in ns..ne { out_name.push(body[i]); }
        out_args.push(123); // '{'
        var n_params: i64 = 0;
        var cur = ne + 1;
        let fn_end = srv_find_substr(body, cur, "</function>");
        let lim = if fn_end >= 0 { fn_end } else { body.len };
        while cur < lim {
            let pp = srv_find_substr(body, cur, "<parameter=");
            if pp < 0 || pp >= lim { break; }
            let ks = pp + 11;
            var ke = ks;
            while ke < lim && body[ke] != 62 && body[ke] != 10 { ke = ke + 1; }
            if ke <= ks || ke >= lim || body[ke] != 62 { break; }
            let vs0 = ke + 1;
            let ve0 = srv_find_substr(body, vs0, "</parameter>");
            let ve = if ve0 >= 0 && ve0 <= lim { ve0 } else { lim };
            // Trim one leading and one trailing newline around parameter value (Qwen4 XML convention)
            var vs = vs0;
            var ve_t = ve;
            if vs < ve_t && body[vs] == 13 { vs = vs + 1; }
            if vs < ve_t && body[vs] == 10 { vs = vs + 1; }
            if ve_t > vs && body[ve_t - 1] == 10 { ve_t = ve_t - 1; }
            if ve_t > vs && body[ve_t - 1] == 13 { ve_t = ve_t - 1; }

            if n_params > 0 { out_args.push(44); }
            out_args.push(34);
            honk_json_escape(out_args, body[ks..ke]);
            format(out_args, "\":");
            let v_trim_s = srv_skip_ws(body, vs, ve_t);
            var v_trim_e = ve_t;
            while v_trim_e > v_trim_s && (body[v_trim_e - 1] == 32 || body[v_trim_e - 1] == 9 || body[v_trim_e - 1] == 10 || body[v_trim_e - 1] == 13) {
                v_trim_e = v_trim_e - 1;
            }
            if srv_is_json_scalar_or_container(body, v_trim_s, v_trim_e - v_trim_s) {
                for vi in v_trim_s..v_trim_e { out_args.push(body[vi]); }
            } else {
                out_args.push(34);
                honk_json_escape(out_args, body[vs..ve_t]);
                out_args.push(34);
            }
            n_params = n_params + 1;
            cur = if ve0 >= 0 { ve0 + 12 } else { lim };
        }
        out_args.push(125); // '}'
        return out_name.len > 0;
    }

    // Format B: JSON `{"name": "...", "arguments": {...}}`
    let jb = srv_find_substr(body, p0, "{");
    if jb < 0 { return false; }
    var p = jb + 1;
    var kbuf: u8[>..] = [];
    while p < body.len {
        p = srv_skip_ws(body, p, body.len);
        if p >= body.len || body[p] == 125 { break; }
        if body[p] == 44 { p = p + 1; continue; }
        if body[p] != 34 { break; }
        let p_k = p;
        p = srv_read_json_str(body, p, body.len, kbuf);
        p = srv_skip_ws(body, p, body.len);
        if p >= body.len || body[p] != 58 { break; }
        p = srv_skip_ws(body, p + 1, body.len);
        if srv_buf_eq(kbuf, 0, kbuf.len, "name") && p < body.len && body[p] == 34 {
            p = srv_read_json_str(body, p, body.len, out_name);
        } else if srv_buf_eq(kbuf, 0, kbuf.len, "arguments") || srv_buf_eq(kbuf, 0, kbuf.len, "parameters") {
            if p < body.len && body[p] == 34 {
                p = srv_read_json_str(body, p, body.len, out_args);
            } else {
                let vs = p;
                p = srv_skip_json_val(body, p, body.len);
                out_args.resize(0, 0);
                for vi in vs..p { out_args.push(body[vi]); }
            }
        } else {
            p = srv_skip_json_val(body, p, body.len);
        }
        if p <= p_k { break; }
    }
    if out_name.len == 0 { return false; }
    if out_args.len == 0 { format(out_args, "{}"); }
    return true;
}

// Emit final finish_reason chunk + OpenAI usage & llama-server timings chunk + [DONE].
fn srv_sse_done_usage(
    ctx: const HonkContext&, model_id: const u8[:],
    finish_reason: const u8[:],
    prompt_toks: i64, gen_toks: i64, dec_toks: i64,
    prefill_ms: f64, decode_ms: f64
) {
    var ev: u8[>..] = [];
    format(ev, "{\"id\":\"chatcmpl-goose\",\"object\":\"chat.completion.chunk\",\"created\":1798648000,\"model\":\"", model_id, "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"", finish_reason, "\"}]}");
    let _ = honk_sse_data(ctx, ev);

    ev.resize(0, 0);
    format(ev, "{\"id\":\"chatcmpl-goose\",\"object\":\"chat.completion.chunk\",\"created\":1798648000,\"model\":\"", model_id, "\",\"choices\":[],\"usage\":{\"prompt_tokens\":", prompt_toks, ",\"completion_tokens\":", gen_toks, ",\"total_tokens\":", prompt_toks + gen_toks, "},");
    srv_append_timings(ev, prompt_toks, dec_toks, prefill_ms, decode_ms);
    format(ev, "}");
    let _ = honk_sse_data(ctx, ev);

    honk_sse_done(ctx);
}

const CHAT_ROLE_SYSTEM: i64    = 0;
const CHAT_ROLE_USER: i64      = 1;
const CHAT_ROLE_ASSISTANT: i64 = 2;
const CHAT_ROLE_TOOL: i64      = 3;

root struct ChatMessages {
    roles: i64[>..],
    offs: i64[>..],
    lens: i64[>..],
    text: u8[>..],
}

fn srv_trim_prompt(prompt: u32[>..]&, max_prompt: i64) {
    if max_prompt < 16 || prompt.len <= max_prompt { return; }
    let head_keep: i64 = if max_prompt > 1024 { 512 } else { max_prompt / 4 };
    let tail_keep: i64 = max_prompt - head_keep;
    let drop_n: i64 = prompt.len - max_prompt;
    for i in 0..tail_keep {
        prompt[head_keep + i] = prompt[head_keep + drop_n + i];
    }
    prompt.resize(max_prompt, 0);
}

// Parse POST /v1/chat/completions JSON body: extracts all messages (system, user, assistant, tool,
// assistant.tool_calls), OpenAI tools definitions, stream flag, and max_tokens.
// Returns false on malformed JSON; every loop guarantees forward progress.
fn srv_parse_chat_req(
    raw: const u8[:], body_off: i64, end: i64,
    out_msgs: ChatMessages&, out_flags: i64[:]
) -> bool {
    // out_flags[0] = stream (0/1), out_flags[1] = max_tokens, out_flags[2] = has_tools (0/1)
    out_flags[0] = 0;
    out_flags[1] = 2048;
    out_flags[2] = 0;
    out_msgs.roles.resize(0, 0);
    out_msgs.offs.resize(0, 0);
    out_msgs.lens.resize(0, 0);
    out_msgs.text.resize(0, 0);

    var p = srv_skip_ws(raw, body_off, end);
    if p >= end || raw[p] != 123 { return false; }
    p = p + 1;
    var key: u8[>..] = [];
    var role: u8[>..] = [];
    var content: u8[>..] = [];
    var part_k: u8[>..] = [];
    var part_v: u8[>..] = [];
    var tools_raw: u8[>..] = [];

    while p < end {
        p = srv_skip_ws(raw, p, end);
        if p >= end || raw[p] == 125 { break; }
        if raw[p] == 44 { p = p + 1; continue; }
        if raw[p] != 34 { return false; }
        let p_outer = p;
        p = srv_read_json_str(raw, p, end, key);
        p = srv_skip_ws(raw, p, end);
        if p >= end || raw[p] != 58 { return false; }
        p = srv_skip_ws(raw, p + 1, end);

        if srv_buf_eq(key, 0, key.len, "stream") {
            if srv_buf_starts(raw, p, end, "true") { out_flags[0] = 1; }
            p = srv_skip_json_val(raw, p, end);
        } else if srv_buf_eq(key, 0, key.len, "max_tokens") || srv_buf_eq(key, 0, key.len, "max_completion_tokens") {
            if p < end && raw[p] >= 48 && raw[p] <= 57 {
                var v: i64 = 0;
                var digs: i64 = 0;
                while p < end && raw[p] >= 48 && raw[p] <= 57 {
                    if digs < 9 { v = v * 10 + (raw[p] - 48); digs = digs + 1; }
                    p = p + 1;
                }
                if v >= 1 { out_flags[1] = if v <= 16384 { v } else { 16384 }; }
            } else {
                p = srv_skip_json_val(raw, p, end);
            }
        } else if srv_buf_eq(key, 0, key.len, "tools") && p < end && raw[p] == 91 {
            p = p + 1;
            while p < end {
                p = srv_skip_ws(raw, p, end);
                if p >= end || raw[p] == 93 { p = p + 1; break; }
                if raw[p] == 44 { p = p + 1; continue; }
                let t_start = p;
                p = srv_skip_json_val(raw, p, end);
                if p <= t_start { return false; }
                if tools_raw.len + (p - t_start) + 2 <= 49152 {
                    if tools_raw.len > 0 { tools_raw.push(10); }
                    for ti in t_start..p { tools_raw.push(raw[ti]); }
                }
            }
            if tools_raw.len > 0 { out_flags[2] = 1; }
        } else if srv_buf_eq(key, 0, key.len, "messages") && p < end && raw[p] == 91 {
            p = p + 1;
            while p < end {
                p = srv_skip_ws(raw, p, end);
                if p >= end || raw[p] == 93 { p = p + 1; break; }
                if raw[p] == 44 { p = p + 1; continue; }
                let p_msg = p;
                if raw[p] != 123 {
                    p = srv_skip_json_val(raw, p, end);
                    if p <= p_msg { return false; }
                    continue;
                }
                p = p + 1;
                role.resize(0, 0);
                content.resize(0, 0);
                var msg_tcs: u8[>..] = [];
                while p < end {
                    p = srv_skip_ws(raw, p, end);
                    if p >= end || raw[p] == 125 { p = p + 1; break; }
                    if raw[p] == 44 { p = p + 1; continue; }
                    if raw[p] != 34 { return false; }
                    let p_f = p;
                    p = srv_read_json_str(raw, p, end, part_k);
                    p = srv_skip_ws(raw, p, end);
                    if p >= end || raw[p] != 58 { return false; }
                    p = srv_skip_ws(raw, p + 1, end);
                    if srv_buf_eq(part_k, 0, part_k.len, "role") && p < end && raw[p] == 34 {
                        p = srv_read_json_str(raw, p, end, role);
                    } else if srv_buf_eq(part_k, 0, part_k.len, "content") {
                        if p < end && raw[p] == 34 {
                            p = srv_read_json_str(raw, p, end, content);
                        } else if p < end && raw[p] == 91 {
                            p = p + 1;
                            while p < end {
                                p = srv_skip_ws(raw, p, end);
                                if p >= end || raw[p] == 93 { p = p + 1; break; }
                                if raw[p] == 44 { p = p + 1; continue; }
                                let p_c = p;
                                if raw[p] == 123 {
                                    p = p + 1;
                                    while p < end {
                                        p = srv_skip_ws(raw, p, end);
                                        if p >= end || raw[p] == 125 { p = p + 1; break; }
                                        if raw[p] == 44 { p = p + 1; continue; }
                                        if raw[p] != 34 { return false; }
                                        let p_cf = p;
                                        p = srv_read_json_str(raw, p, end, part_v);
                                        p = srv_skip_ws(raw, p, end);
                                        if p >= end || raw[p] != 58 { return false; }
                                        p = srv_skip_ws(raw, p + 1, end);
                                        if srv_buf_eq(part_v, 0, part_v.len, "text") && p < end && raw[p] == 34 {
                                            var seg: u8[>..] = [];
                                            p = srv_read_json_str(raw, p, end, seg);
                                            if content.len > 0 { content.push(10); }
                                            for si in 0..seg.len { content.push(seg[si]); }
                                        } else if srv_buf_eq(part_v, 0, part_v.len, "image_url") {
                                            var img_url: u8[>..] = [];
                                            if p < end && raw[p] == 34 {
                                                p = srv_read_json_str(raw, p, end, img_url);
                                            } else if p < end && raw[p] == 123 {
                                                p = p + 1;
                                                while p < end {
                                                    p = srv_skip_ws(raw, p, end);
                                                    if p >= end || raw[p] == 125 { p = p + 1; break; }
                                                    if raw[p] == 44 { p = p + 1; continue; }
                                                    if raw[p] != 34 { return false; }
                                                    var ik: u8[>..] = [];
                                                    p = srv_read_json_str(raw, p, end, ik);
                                                    p = srv_skip_ws(raw, p, end);
                                                    if p >= end || raw[p] != 58 { return false; }
                                                    p = srv_skip_ws(raw, p + 1, end);
                                                    if srv_buf_eq(ik, 0, ik.len, "url") && p < end && raw[p] == 34 {
                                                        p = srv_read_json_str(raw, p, end, img_url);
                                                    } else {
                                                        p = srv_skip_json_val(raw, p, end);
                                                    }
                                                }
                                            } else {
                                                p = srv_skip_json_val(raw, p, end);
                                            }
                                            if img_url.len > 0 {
                                                if content.len > 0 { content.push(10); }
                                                let kb = (img_url.len * 3) / 4096;
                                                format(content, "[Image attached (~", (if kb > 0 { kb } else { 1 }), " KB)]");
                                            }
                                        } else {
                                            p = srv_skip_json_val(raw, p, end);
                                        }
                                        if p <= p_cf { return false; }
                                    }
                                } else {
                                    p = srv_skip_json_val(raw, p, end);
                                }
                                if p <= p_c { return false; }
                            }
                        } else {
                            p = srv_skip_json_val(raw, p, end);
                        }
                    } else if srv_buf_eq(part_k, 0, part_k.len, "tool_calls") && p < end && raw[p] == 91 {
                        // Preserve assistant tool_calls history as <tool_call>...</tool_call>
                        p = p + 1;
                        while p < end {
                            p = srv_skip_ws(raw, p, end);
                            if p >= end || raw[p] == 93 { p = p + 1; break; }
                            if raw[p] == 44 { p = p + 1; continue; }
                            let p_tc = p;
                            if raw[p] == 123 {
                                p = p + 1;
                                var tc_name: u8[>..] = [];
                                var tc_args: u8[>..] = [];
                                while p < end {
                                    p = srv_skip_ws(raw, p, end);
                                    if p >= end || raw[p] == 125 { p = p + 1; break; }
                                    if raw[p] == 44 { p = p + 1; continue; }
                                    if raw[p] != 34 { return false; }
                                    let p_tk = p;
                                    p = srv_read_json_str(raw, p, end, part_v);
                                    p = srv_skip_ws(raw, p, end);
                                    if p >= end || raw[p] != 58 { return false; }
                                    p = srv_skip_ws(raw, p + 1, end);
                                    if srv_buf_eq(part_v, 0, part_v.len, "function") && p < end && raw[p] == 123 {
                                        p = p + 1;
                                        while p < end {
                                            p = srv_skip_ws(raw, p, end);
                                            if p >= end || raw[p] == 125 { p = p + 1; break; }
                                            if raw[p] == 44 { p = p + 1; continue; }
                                            if raw[p] != 34 { return false; }
                                            let p_fk = p;
                                            var fk: u8[>..] = [];
                                            p = srv_read_json_str(raw, p, end, fk);
                                            p = srv_skip_ws(raw, p, end);
                                            if p >= end || raw[p] != 58 { return false; }
                                            p = srv_skip_ws(raw, p + 1, end);
                                            if srv_buf_eq(fk, 0, fk.len, "name") && p < end && raw[p] == 34 {
                                                p = srv_read_json_str(raw, p, end, tc_name);
                                            } else if srv_buf_eq(fk, 0, fk.len, "arguments") && p < end && raw[p] == 34 {
                                                p = srv_read_json_str(raw, p, end, tc_args);
                                            } else {
                                                p = srv_skip_json_val(raw, p, end);
                                            }
                                            if p <= p_fk { return false; }
                                        }
                                    } else {
                                        p = srv_skip_json_val(raw, p, end);
                                    }
                                    if p <= p_tk { return false; }
                                }
                                if tc_name.len > 0 {
                                    if msg_tcs.len > 0 { msg_tcs.push(10); }
                                    format(msg_tcs, "<tool_call>\n{\"name\":\"");
                                    honk_json_escape(msg_tcs, tc_name);
                                    format(msg_tcs, "\",\"arguments\":");
                                    if tc_args.len > 0 {
                                        for ai in 0..tc_args.len { msg_tcs.push(tc_args[ai]); }
                                    } else {
                                        format(msg_tcs, "{}");
                                    }
                                    format(msg_tcs, "}\n</tool_call>");
                                }
                            } else {
                                p = srv_skip_json_val(raw, p, end);
                            }
                            if p <= p_tc { return false; }
                        }
                    } else {
                        p = srv_skip_json_val(raw, p, end);
                    }
                    if p <= p_f { return false; }
                }
                if msg_tcs.len > 0 {
                    if content.len > 0 { content.push(10); }
                    for ti in 0..msg_tcs.len { content.push(msg_tcs[ti]); }
                }
                if content.len > 0 {
                    var r_id: i64 = CHAT_ROLE_USER;
                    if srv_buf_eq(role, 0, role.len, "system") || srv_buf_eq(role, 0, role.len, "developer") {
                        r_id = CHAT_ROLE_SYSTEM;
                    } else if srv_buf_eq(role, 0, role.len, "assistant") {
                        r_id = CHAT_ROLE_ASSISTANT;
                    } else if srv_buf_eq(role, 0, role.len, "tool") {
                        r_id = CHAT_ROLE_TOOL;
                    }
                    let off = out_msgs.text.len;
                    if r_id == CHAT_ROLE_TOOL {
                        format(out_msgs.text, "<tool_response>\n");
                        for ci in 0..content.len { out_msgs.text.push(content[ci]); }
                        format(out_msgs.text, "\n</tool_response>");
                    } else {
                        for ci in 0..content.len { out_msgs.text.push(content[ci]); }
                    }
                    out_msgs.roles.push(r_id);
                    out_msgs.offs.push(off);
                    out_msgs.lens.push(out_msgs.text.len - off);
                }
                if p <= p_msg { return false; }
            }
        } else {
            p = srv_skip_json_val(raw, p, end);
        }
        if p <= p_outer { return false; }
    }

    // Inject OpenAI tools block into the system message in Qwen/standard <tools> XML format
    if tools_raw.len > 0 && out_msgs.roles.len > 0 {
        var t_hdr: u8[>..] = [];
        format(t_hdr, "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for ti in 0..tools_raw.len { t_hdr.push(tools_raw[ti]); }
        format(t_hdr, "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");

        var sys_idx: i64 = -1;
        for mi in 0..out_msgs.roles.len {
            if out_msgs.roles[mi] == CHAT_ROLE_SYSTEM { sys_idx = mi; break; }
        }
        if sys_idx >= 0 {
            let old_o = out_msgs.offs[sys_idx];
            let old_l = out_msgs.lens[sys_idx];
            let new_o = out_msgs.text.len;
            for ci in 0..old_l { out_msgs.text.push(out_msgs.text[old_o + ci]); }
            for ci in 0..t_hdr.len { out_msgs.text.push(t_hdr[ci]); }
            out_msgs.offs[sys_idx] = new_o;
            out_msgs.lens[sys_idx] = old_l + t_hdr.len;
        } else {
            let new_o = out_msgs.text.len;
            for ci in 2..t_hdr.len { out_msgs.text.push(t_hdr[ci]); }
            var n_roles: i64[>..] = [CHAT_ROLE_SYSTEM];
            var n_offs: i64[>..] = [new_o];
            var n_lens: i64[>..] = [t_hdr.len - 2];
            for mi in 0..out_msgs.roles.len {
                n_roles.push(out_msgs.roles[mi]);
                n_offs.push(out_msgs.offs[mi]);
                n_lens.push(out_msgs.lens[mi]);
            }
            out_msgs.roles.resize(0, 0); for i in 0..n_roles.len { out_msgs.roles.push(n_roles[i]); }
            out_msgs.offs.resize(0, 0);  for i in 0..n_offs.len { out_msgs.offs.push(n_offs[i]); }
            out_msgs.lens.resize(0, 0);  for i in 0..n_lens.len { out_msgs.lens.push(n_lens[i]); }
        }
    }
    // If conversation exceeds 224 KiB, keep system messages + newest turns (never drop latest user message!)
    if out_msgs.text.len > 229376 && out_msgs.roles.len > 1 {
        var keep: u8[>..] = [];
        keep.resize(out_msgs.roles.len, 0);
        var budget: i64 = 229376;
        for mi in 0..out_msgs.roles.len {
            if out_msgs.roles[mi] == CHAT_ROLE_SYSTEM && out_msgs.lens[mi] <= budget {
                keep[mi] = 1;
                budget = budget - out_msgs.lens[mi];
            }
        }
        var ri = out_msgs.roles.len - 1;
        while ri >= 0 {
            if keep[ri] == 0 && out_msgs.lens[ri] <= budget {
                keep[ri] = 1;
                budget = budget - out_msgs.lens[ri];
            }
            ri = ri - 1;
        }
        // Always keep the last message (UTF-8-safe tail slice if single message > 224 KiB)
        let last_i = out_msgs.roles.len - 1;
        keep[last_i] = 1;
        var n_roles: i64[>..] = [];
        var n_offs: i64[>..] = [];
        var n_lens: i64[>..] = [];
        var n_text: u8[>..] = [];
        for mi in 0..out_msgs.roles.len {
            if keep[mi] != 0 {
                let mo = out_msgs.offs[mi];
                var ml = out_msgs.lens[mi];
                var start = mo;
                if ml > 229376 {
                    start = mo + ml - 229376;
                    while start < mo + ml && (out_msgs.text[start] & 0xC0) == 0x80 { start = start + 1; }
                    ml = mo + ml - start;
                }
                let noff = n_text.len;
                for ci in 0..ml { n_text.push(out_msgs.text[start + ci]); }
                n_roles.push(out_msgs.roles[mi]);
                n_offs.push(noff);
                n_lens.push(ml);
            }
        }
        out_msgs.roles.resize(0, 0); for i in 0..n_roles.len { out_msgs.roles.push(n_roles[i]); }
        out_msgs.offs.resize(0, 0);  for i in 0..n_offs.len { out_msgs.offs.push(n_offs[i]); }
        out_msgs.lens.resize(0, 0);  for i in 0..n_lens.len { out_msgs.lens.push(n_lens[i]); }
        out_msgs.text.resize(0, 0);  for i in 0..n_text.len { out_msgs.text.push(n_text[i]); }
    }
    return out_msgs.roles.len > 0;
}

// =========================================================================
// Unified OpenAI-Compatible REST Server (shared across ALL model backends!)
// =========================================================================
const SRV_H_HEALTH: i32 = 1;
const SRV_H_MODELS: i32 = 2;
const SRV_H_CHAT: i32   = 3;

root struct OpenAIServerState {
    model_id: u8[>..],
    is_stream: bool,
    full_out: u8[>..],
    utf8_buf: u8[>..],
    stream_alive: bool,
    has_tools: bool,
    tc_state: i64,
    tc_buf: u8[>..],
    tc_count: i64,
    tc_json: u8[>..],
}

fn srv_start(eng: HonkEngine&, srv: OpenAIServerState&, port: i64, model_id: const u8[:], banner: const u8[:]) -> bool {
    srv.model_id.resize(0, 0);
    for i in 0..model_id.len { srv.model_id.push(model_id[i]); }
    honk_new(eng);
    honk_get(eng, "/health", SRV_H_HEALTH);
    honk_get(eng, "/v1/health", SRV_H_HEALTH);
    honk_get(eng, "/v1/models", SRV_H_MODELS);
    honk_get(eng, "/models", SRV_H_MODELS);
    honk_post(eng, "/v1/chat/completions", SRV_H_CHAT);
    honk_post(eng, "/chat/completions", SRV_H_CHAT);
    if !honk_listen(eng, port) {
        print("llama.goose [honk]: failed to bind TCP port");
        return false;
    }
    var msg: u8[>..] = [];
    format(msg, "llama.goose [", banner, " + honk]: listening on http://127.0.0.1:", port, "/v1 (model=", model_id, ")");
    print(msg);
    return true;
}

// Parse optional `"reasoning_effort": "none"|"off"|"low"|"medium"|"high"` from JSON request body.
// Returns 0=none, 1=low, 2=medium (default), 3=high.
fn srv_parse_reasoning_effort(raw: const u8[:]) -> i64 {
    let key = "\"reasoning_effort\"";
    if raw.len < key.len + 4 { return 2; }
    let lim = raw.len - key.len;
    var i: i64 = 0;
    while i < lim {
        var ok = true;
        for j in 0..key.len {
            if raw[i + j] != key[j] { ok = false; break; }
        }
        if ok {
            var p = srv_skip_ws(raw, i + key.len, raw.len);
            if p < raw.len && raw[p] == 58 {
                p = srv_skip_ws(raw, p + 1, raw.len);
                if p < raw.len && raw[p] == 34 {
                    p = p + 1;
                    if srv_buf_starts(raw, p, raw.len, "none") || srv_buf_starts(raw, p, raw.len, "off") { return 0; }
                    if srv_buf_starts(raw, p, raw.len, "low") || srv_buf_starts(raw, p, raw.len, "minimal") { return 1; }
                    if srv_buf_starts(raw, p, raw.len, "high") || srv_buf_starts(raw, p, raw.len, "xhigh") || srv_buf_starts(raw, p, raw.len, "max") { return 3; }
                    return 2;
                }
            }
        }
        i = i + 1;
    }
    return 2;
}

// Blocks until the next valid POST /v1/chat/completions arrives, automatically serving /health & /v1/models.
fn srv_next_chat(eng: HonkEngine&, ctx: HonkContext&, srv: OpenAIServerState&, msgs: ChatMessages&, max_tokens: i64&) -> bool {
    var req_flags: i64[3] = [0, 2048, 0];
    loop {
        let hid = honk_next(eng, ctx);
        if hid == SRV_H_HEALTH {
            honk_json(ctx, 200, "{\"status\":\"ok\",\"engine\":\"honk\"}");
            honk_done(eng, ctx);
            continue;
        }
        if hid == SRV_H_MODELS {
            var body: u8[>..] = [];
            format(body, "{\"object\":\"list\",\"data\":[{\"id\":\"", srv.model_id, "\",\"object\":\"model\",\"created\":1798648000,\"owned_by\":\"llama.goose\"}]}");
            honk_json(ctx, 200, body);
            honk_done(eng, ctx);
            continue;
        }
        if hid != SRV_H_CHAT {
            honk_done(eng, ctx);
            continue;
        }
        if ctx.body.len == 0 || !srv_parse_chat_req(ctx.body, 0, ctx.body.len, msgs, req_flags) {
            honk_error(ctx, 400, "Malformed chat completion request");
            honk_done(eng, ctx);
            continue;
        }
        srv.is_stream = req_flags[0] != 0;
        max_tokens = req_flags[1];
        srv.has_tools = req_flags[2] != 0;
        srv.tc_state = 0;
        srv.tc_buf.resize(0, 0);
        srv.tc_count = 0;
        srv.tc_json.resize(0, 0);
        srv.full_out.resize(0, 0);
        srv.utf8_buf.resize(0, 0);
        srv.stream_alive = true;
        if srv.is_stream {
            srv.stream_alive = honk_sse_start(ctx) && srv_sse_role(ctx, srv.model_id);
        }
        return true;
    }
}

fn srv_record_tool_call(ctx: const HonkContext&, srv: OpenAIServerState&, fn_name: const u8[:], fn_args: const u8[:]) {
    let idx = srv.tc_count;
    srv.tc_count = idx + 1;
    if srv.is_stream {
        if srv.stream_alive {
            srv.stream_alive = srv_sse_tool_call(ctx, srv.model_id, idx, fn_name, fn_args);
        }
    } else {
        if srv.tc_json.len > 0 { srv.tc_json.push(44); }
        format(srv.tc_json, "{\"id\":\"call_goose_", idx, "\",\"type\":\"function\",\"function\":{\"name\":\"");
        honk_json_escape(srv.tc_json, fn_name);
        format(srv.tc_json, "\",\"arguments\":\"");
        honk_json_escape(srv.tc_json, fn_args);
        format(srv.tc_json, "\"}}");
    }
}

fn srv_emit_raw_text(ctx: const HonkContext&, srv: OpenAIServerState&, field_name: const u8[:], text: const u8[:]) {
    if text.len == 0 { return; }
    if srv.is_stream {
        if srv.stream_alive { srv.stream_alive = srv_sse_delta(ctx, srv.model_id, field_name, text); }
    } else {
        for i in 0..text.len { srv.full_out.push(text[i]); }
    }
}

fn srv_buf_consume(buf: u8[>..]&, n: i64) {
    if n <= 0 { return; }
    if n >= buf.len { buf.resize(0, 0); return; }
    let rem = buf.len - n;
    for i in 0..rem { buf[i] = buf[n + i]; }
    buf.resize(rem, 0);
}

fn srv_scan_tools_text(ctx: const HonkContext&, srv: OpenAIServerState&, field_name: const u8[:], text: const u8[:]) {
    for i in 0..text.len { srv.tc_buf.push(text[i]); }
    var fn_name: u8[>..] = [];
    var fn_args: u8[>..] = [];
    loop {
        if srv.tc_state == 0 {
            let op = srv_find_substr(srv.tc_buf, 0, "<tool_call>");
            if op >= 0 {
                if op > 0 { srv_emit_raw_text(ctx, srv, field_name, srv.tc_buf[0..op]); }
                srv_buf_consume(srv.tc_buf, op + 11);
                srv.tc_state = 1;
                continue;
            }
            let hold = srv_partial_suffix_len(srv.tc_buf, "<tool_call>");
            let emit_n = srv.tc_buf.len - hold;
            if emit_n > 0 {
                srv_emit_raw_text(ctx, srv, field_name, srv.tc_buf[0..emit_n]);
                srv_buf_consume(srv.tc_buf, emit_n);
            }
            break;
        } else {
            let cl = srv_find_substr(srv.tc_buf, 0, "</tool_call>");
            if cl >= 0 {
                if srv_parse_tool_call_body(srv.tc_buf[0..cl], fn_name, fn_args) {
                    srv_record_tool_call(ctx, srv, fn_name, fn_args);
                }
                srv_buf_consume(srv.tc_buf, cl + 12);
                srv.tc_state = 0;
                continue;
            }
            if srv.tc_buf.len > 65536 {
                // Safety cap: flush malformed runaway tool call as text
                srv_emit_raw_text(ctx, srv, field_name, srv.tc_buf);
                srv.tc_buf.resize(0, 0);
                srv.tc_state = 0;
            }
            break;
        }
    }
}

fn srv_emit_piece(ctx: const HonkContext&, srv: OpenAIServerState&, field_name: const u8[:], piece: const u8[:]) -> bool {
    if piece.len == 0 { return srv.stream_alive; }
    if srv.is_stream && !srv.stream_alive { return false; }
    for i in 0..piece.len { srv.utf8_buf.push(piece[i]); }
    let clen = honk_utf8_complete_len(srv.utf8_buf);
    if clen > 0 {
        if srv.has_tools && srv_buf_eq(field_name, 0, field_name.len, "content") {
            srv_scan_tools_text(ctx, srv, field_name, srv.utf8_buf[0..clen]);
        } else {
            srv_emit_raw_text(ctx, srv, field_name, srv.utf8_buf[0..clen]);
        }
        srv_buf_consume(srv.utf8_buf, clen);
    }
    return srv.stream_alive;
}

fn srv_finish_chat(
    eng: HonkEngine&, ctx: HonkContext&, srv: OpenAIServerState&, hit_eos: bool,
    prompt_toks: i64, comp_toks: i64, dec_toks: i64,
    prefill_ms: f64, decode_ms: f64
) {
    if srv.utf8_buf.len > 0 {
        if srv.has_tools {
            srv_scan_tools_text(ctx, srv, "content", srv.utf8_buf);
        } else {
            srv_emit_raw_text(ctx, srv, "content", srv.utf8_buf);
        }
        srv.utf8_buf.resize(0, 0);
    }
    if srv.has_tools && srv.tc_buf.len > 0 {
        if srv.tc_state == 1 {
            var fn_name: u8[>..] = [];
            var fn_args: u8[>..] = [];
            if srv_parse_tool_call_body(srv.tc_buf, fn_name, fn_args) {
                srv_record_tool_call(ctx, srv, fn_name, fn_args);
            } else {
                srv_emit_raw_text(ctx, srv, "content", srv.tc_buf);
            }
        } else {
            srv_emit_raw_text(ctx, srv, "content", srv.tc_buf);
        }
        srv.tc_buf.resize(0, 0);
        srv.tc_state = 0;
    }
    let reason = if srv.tc_count > 0 { "tool_calls" } else if hit_eos { "stop" } else { "length" };
    if srv.is_stream {
        if srv.stream_alive {
            srv_sse_done_usage(ctx, srv.model_id, reason, prompt_toks, comp_toks, dec_toks, prefill_ms, decode_ms);
        }
    } else {
        var jout: u8[>..] = [];
        format(jout, "{\"id\":\"chatcmpl-goose\",\"object\":\"chat.completion\",\"created\":1798648000,\"model\":\"", srv.model_id, "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
        if srv.full_out.len == 0 && srv.tc_count > 0 {
            format(jout, "null");
        } else {
            jout.push(34);
            honk_json_escape(jout, srv.full_out);
            jout.push(34);
        }
        if srv.tc_count > 0 {
            format(jout, ",\"tool_calls\":[", srv.tc_json, "]");
        }
        format(jout, "},\"finish_reason\":\"", reason, "\"}],\"usage\":{\"prompt_tokens\":", prompt_toks, ",\"completion_tokens\":", comp_toks, ",\"total_tokens\":", prompt_toks + comp_toks, "},");
        srv_append_timings(jout, prompt_toks, dec_toks, prefill_ms, decode_ms);
        format(jout, "}");
        honk_json(ctx, 200, jout);
    }
    honk_done(eng, ctx);
}
