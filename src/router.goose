// llama.goose: Pure-Goose Multi-Model OpenAI Router + Bundled Web UI + Same-Origin Proxy.
//
// Single-binary replacement for router.py (zero Python, zero headless Chrome):
//   - Lazy single-model worker supervision (`llama-goose --serve --port <worker_port> ...`)
//   - Concurrent non-blocking SSE pass-through via detached stream thread
//   - Embedded Web UI (`/`, `/chat`, `/console`, `/requests`, `/assets/*`) via Inertia.js v3
//   - Same-origin `/api/proxy?url=...` for the right-sidebar native Browser iframe
//   - Pure-Goose `/api/browse` (`search` via DuckDuckGo Lite, `fetch` plain-text extractor)
//   - Live GPU/VRAM/RAM telemetry, request/log history, and idle VRAM/RAM auto-unload

import std;
import file_io;
import router_sys;
import ui;

struct RtModelSpec {
    id_off: i64, id_len: i64,
    name_off: i64, name_len: i64,
    quant_off: i64, quant_len: i64,
    drafter_off: i64, drafter_len: i64,
    mpath_off: i64, mpath_len: i64,
    args_off: i64, args_len: i64,
    context: i64,
    output: i64,
    size_gb_t: i64,
    vision: bool,
}

struct RtReqRec {
    id: i64,
    ts_off: i64, ts_len: i64,
    model_off: i64, model_len: i64,
    status: i64,
    stream: bool,
    prompt_tokens: i64,
    completion_tokens: i64,
    prompt_ms_t: i64,
    decode_ms_t: i64,
    prefill_tps_t: i64,
    decode_tps_t: i64,
    pprev_off: i64, pprev_len: i64,
    rprev_off: i64, rprev_len: i64,
}

struct RtLogRec {
    ts_off: i64, ts_len: i64,
    src_off: i64, src_len: i64,
    lvl_off: i64, lvl_len: i64,
    msg_off: i64, msg_len: i64,
}

root struct RtState {
    port: i64,
    worker_port: i64,
    idle_unload_sec: i64,
    startup_timeout_sec: i64,
    binary: u8[>..],
    ui_root: u8[>..],
    default_model: u8[>..],
    pool: u8[>..],
    models: RtModelSpec[>..],

    worker_pid: i64,
    loaded_model: u8[>..],
    loading_model: u8[>..],
    started_ms: i64,
    last_used_ms: i64,
    last_poll_ms: i64,

    // GPU & host telemetry
    gpu_name: u8[>..],
    vram_used_mib: i64,
    vram_total_mib: i64,
    gpu_util_pct: i64,
    gpu_temp_c: i64,
    gpu_power_w_t: i64,
    gpu_power_lim_t: i64,
    pcie_gen_cur: i64,
    pcie_gen_max: i64,
    pcie_width_cur: i64,
    pcie_width_max: i64,
    gpu_clk: i64,
    gpu_clk_max: i64,
    mem_clk: i64,
    mem_clk_max: i64,
    ram_used_t: i64,
    ram_total_t: i64,
    cpu_threads: i64,
    cpu_model: u8[>..],
    active_backend: u8[>..],

    // Performance & history
    req_seq: i64,
    decode_tps_t: i64,
    prefill_tps_t: i64,
    last_ttft_t: i64,
    decode_hist_t: i64[>..],
    prefill_hist_t: i64[>..],
    requests: RtReqRec[>..],
    logs: RtLogRec[>..],
}

// ---------- Byte & Pool Helpers ----------

fn rt_pool_add(pool: u8[>..]&, s: const u8[:]) -> i64 {
    let off = pool.len;
    for i in 0..s.len { pool.push(s[i]); }
    return off;
}

fn rt_eq(a: const u8[:], b: const u8[:]) -> bool {
    if a.len != b.len { return false; }
    for i in 0..a.len { if a[i] != b[i] { return false; } }
    return true;
}

fn rt_starts_with(a: const u8[:], pfx: const u8[:]) -> bool {
    if a.len < pfx.len { return false; }
    for i in 0..pfx.len { if a[i] != pfx[i] { return false; } }
    return true;
}

fn rt_copy_str(dst: u8[>..]&, src: const u8[:]) {
    dst.resize(0, 0);
    for i in 0..src.len { dst.push(src[i]); }
}

fn rt_json_esc(out: u8[>..]&, s: const u8[:]) {
    for i in 0..s.len {
        let c = s[i];
        if c == 34 { format(out, "\\\""); }
        else if c == 92 { format(out, "\\\\"); }
        else if c == 10 { format(out, "\\n"); }
        else if c == 13 { format(out, "\\r"); }
        else if c == 9 { format(out, "\\t"); }
        else if c < 32 { out.push(32); }
        else { out.push(c); }
    }
}

fn rt_fmt_tenths(out: u8[>..]&, t: i64) {
    let neg = t < 0;
    let v = if neg { -t } else { t };
    if neg { out.push(45); }
    format(out, v / 10, ".", v % 10);
}

fn rt_skip_ws(raw: const u8[:], p: i64, end: i64) -> i64 {
    var i = p;
    while i < end {
        let c = raw[i];
        if c == 32 || c == 9 || c == 10 || c == 13 { i = i + 1; } else { break; }
    }
    return i;
}

fn rt_read_jstr(raw: const u8[:], p: i64, end: i64, out: u8[>..]&) -> i64 {
    out.resize(0, 0);
    if p >= end || raw[p] != 34 { return p; }
    var i = p + 1;
    while i < end {
        let c = raw[i];
        if c == 34 { return i + 1; }
        if c == 92 && i + 1 < end {
            let nx = raw[i + 1];
            if nx == 110 { out.push(10); }
            else if nx == 114 { out.push(13); }
            else if nx == 116 { out.push(9); }
            else { out.push(nx); }
            i = i + 2;
        } else {
            out.push(c);
            i = i + 1;
        }
    }
    return end;
}

fn rt_skip_jval(raw: const u8[:], p: i64, end: i64) -> i64 {
    var i = rt_skip_ws(raw, p, end);
    if i >= end { return end; }
    let c = raw[i];
    if c == 34 {
        var tmp: u8[>..] = [];
        return rt_read_jstr(raw, i, end, tmp);
    }
    if c == 123 || c == 91 {
        let open_c = c;
        let close_c: u8 = if open_c == 123 { 125 } else { 93 };
        var depth: i64 = 1;
        i = i + 1;
        while i < end && depth > 0 {
            if raw[i] == 34 {
                var tmp: u8[>..] = [];
                i = rt_read_jstr(raw, i, end, tmp);
            } else {
                if raw[i] == open_c { depth = depth + 1; }
                else if raw[i] == close_c { depth = depth - 1; }
                i = i + 1;
            }
        }
        return i;
    }
    while i < end && raw[i] != 44 && raw[i] != 125 && raw[i] != 93 && raw[i] != 32 && raw[i] != 10 && raw[i] != 13 {
        i = i + 1;
    }
    return i;
}

fn rt_parse_i64(raw: const u8[:], p: i64, end: i64) -> i64 {
    var i = rt_skip_ws(raw, p, end);
    var neg = false;
    if i < end && raw[i] == 45 { neg = true; i = i + 1; }
    var v: i64 = 0;
    while i < end && raw[i] >= 48 && raw[i] <= 57 {
        v = v * 10 + ((raw[i] - 48) as i64);
        i = i + 1;
    }
    return if neg { -v } else { v };
}

fn rt_parse_tenths(raw: const u8[:], p: i64, end: i64) -> i64 {
    var i = rt_skip_ws(raw, p, end);
    var neg = false;
    if i < end && raw[i] == 45 { neg = true; i = i + 1; }
    var whole: i64 = 0;
    while i < end && raw[i] >= 48 && raw[i] <= 57 {
        whole = whole * 10 + ((raw[i] - 48) as i64);
        i = i + 1;
    }
    var frac: i64 = 0;
    if i < end && raw[i] == 46 {
        i = i + 1;
        if i < end && raw[i] >= 48 && raw[i] <= 57 {
            frac = (raw[i] - 48) as i64;
        }
    }
    let res = whole * 10 + frac;
    return if neg { -res } else { res };
}

fn rt_json_find_str(raw: const u8[:], key: const u8[:], out: u8[>..]&) -> bool {
    out.resize(0, 0);
    var pat: u8[>..] = [];
    format(pat, "\"", key, "\"");
    let pos = ui_contains_ci(raw, raw.len, pat);
    if pos < 0 { return false; }
    var p = rt_skip_ws(raw, pos + pat.len, raw.len);
    if p >= raw.len || raw[p] != 58 { return false; }
    p = rt_skip_ws(raw, p + 1, raw.len);
    if p >= raw.len || raw[p] != 34 { return false; }
    let _ = rt_read_jstr(raw, p, raw.len, out);
    return true;
}

fn rt_json_find_last_tenths(raw: const u8[:], key: const u8[:]) -> i64 {
    var pat: u8[>..] = [];
    format(pat, "\"", key, "\"");
    if raw.len < pat.len { return 0; }
    var i = raw.len - pat.len;
    while i >= 0 {
        var ok = true;
        for j in 0..pat.len { if raw[i + j] != pat[j] { ok = false; break; } }
        if ok {
            var p = rt_skip_ws(raw, i + pat.len, raw.len);
            if p < raw.len && raw[p] == 58 {
                return rt_parse_tenths(raw, p + 1, raw.len);
            }
        }
        i = i - 1;
    }
    return 0;
}

fn rt_json_find_last_i64(raw: const u8[:], key: const u8[:]) -> i64 {
    var pat: u8[>..] = [];
    format(pat, "\"", key, "\"");
    if raw.len < pat.len { return 0; }
    var i = raw.len - pat.len;
    while i >= 0 {
        var ok = true;
        for j in 0..pat.len { if raw[i + j] != pat[j] { ok = false; break; } }
        if ok {
            var p = rt_skip_ws(raw, i + pat.len, raw.len);
            if p < raw.len && raw[p] == 58 {
                return rt_parse_i64(raw, p + 1, raw.len);
            }
        }
        i = i - 1;
    }
    return 0;
}

// ---------- Logging & Telemetry ----------

fn rt_add_log(st: RtState&, src: const u8[:], level: const u8[:], msg: const u8[:]) {
    var ts_buf: u8[>..] = [];
    ts_buf.resize(16, 0);
    let tlen = rt_now_hms(ts_buf);
    let ts_off = rt_pool_add(st.pool, ts_buf[0..tlen]);
    let src_off = rt_pool_add(st.pool, src);
    let lvl_off = rt_pool_add(st.pool, level);
    let mlim = if msg.len > 240 { 240 } else { msg.len };
    let msg_off = rt_pool_add(st.pool, msg[0..mlim]);
    let rec = RtLogRec {
        ts_off: ts_off, ts_len: tlen,
        src_off: src_off, src_len: src.len,
        lvl_off: lvl_off, lvl_len: level.len,
        msg_off: msg_off, msg_len: mlim
    };
    if st.logs.len >= 100 {
        for i in 1..st.logs.len { st.logs[i - 1] = st.logs[i]; }
        st.logs[st.logs.len - 1] = rec;
    } else {
        st.logs.push(rec);
    }
}

fn rt_poll_telemetry(st: RtState&) {
    var nums: i64[3] = [0, 0, 0];
    var cpu_buf: u8[>..] = [];
    cpu_buf.resize(128, 0);
    let clen = rt_read_host_hw(nums, cpu_buf);
    st.ram_used_t = nums[0];
    st.ram_total_t = nums[1];
    st.cpu_threads = nums[2];
    if st.cpu_model.len == 0 && clen > 0 {
        for i in 0..clen { st.cpu_model.push(cpu_buf[i]); }
    }

    var csv: u8[>..] = [];
    csv.resize(512, 0);
    let n = rt_poll_gpu_csv(csv);
    if n <= 0 { return; }

    var line_end: i64 = 0;
    while line_end < n && csv[line_end] != 10 { line_end = line_end + 1; }
    var col: i64 = 0;
    var p: i64 = 0;
    while p <= line_end && col < 15 {
        var c_end = p;
        while c_end < line_end && csv[c_end] != 44 { c_end = c_end + 1; }
        let s = rt_skip_ws(csv, p, c_end);
        var e = c_end;
        while e > s && (csv[e - 1] == 32 || csv[e - 1] == 9) { e = e - 1; }
        if col == 0 {
            st.gpu_name.resize(0, 0);
            for i in s..e { st.gpu_name.push(csv[i]); }
        } else if col == 1 { st.vram_used_mib = rt_parse_i64(csv, s, e); }
        else if col == 2 { st.vram_total_mib = rt_parse_i64(csv, s, e); }
        else if col == 3 { st.gpu_util_pct = rt_parse_i64(csv, s, e); }
        else if col == 4 { st.gpu_temp_c = rt_parse_i64(csv, s, e); }
        else if col == 5 { st.gpu_power_w_t = rt_parse_tenths(csv, s, e); }
        else if col == 6 { st.gpu_power_lim_t = rt_parse_tenths(csv, s, e); }
        else if col == 7 { st.pcie_gen_cur = rt_parse_i64(csv, s, e); }
        else if col == 8 { st.pcie_gen_max = rt_parse_i64(csv, s, e); }
        else if col == 9 { st.pcie_width_cur = rt_parse_i64(csv, s, e); }
        else if col == 10 { st.pcie_width_max = rt_parse_i64(csv, s, e); }
        else if col == 11 { st.gpu_clk = rt_parse_i64(csv, s, e); }
        else if col == 12 { st.gpu_clk_max = rt_parse_i64(csv, s, e); }
        else if col == 13 { st.mem_clk = rt_parse_i64(csv, s, e); }
        else if col == 14 { st.mem_clk_max = rt_parse_i64(csv, s, e); }
        col = col + 1;
        p = c_end + 1;
    }
}

// ---------- Config Parser ----------

fn rt_load_config(path: const u8[:], st: RtState&) -> bool {
    var raw: u8[>..] = [];
    if !read_file(path, raw) || raw.len == 0 { return false; }

    var p = rt_skip_ws(raw, 0, raw.len);
    if p >= raw.len || raw[p] != 123 { return false; }
    p = p + 1;
    var k: u8[>..] = [];
    var sv: u8[>..] = [];
    while p < raw.len {
        p = rt_skip_ws(raw, p, raw.len);
        if p >= raw.len || raw[p] == 125 { break; }
        if raw[p] == 44 { p = p + 1; continue; }
        if raw[p] != 34 { break; }
        p = rt_read_jstr(raw, p, raw.len, k);
        p = rt_skip_ws(raw, p, raw.len);
        if p >= raw.len || raw[p] != 58 { break; }
        p = rt_skip_ws(raw, p + 1, raw.len);
        let p0 = p;

        if rt_eq(k, "port") { st.port = rt_parse_i64(raw, p, raw.len); p = rt_skip_jval(raw, p, raw.len); }
        else if rt_eq(k, "worker_port") { st.worker_port = rt_parse_i64(raw, p, raw.len); p = rt_skip_jval(raw, p, raw.len); }
        else if rt_eq(k, "idle_unload_sec") { st.idle_unload_sec = rt_parse_i64(raw, p, raw.len); p = rt_skip_jval(raw, p, raw.len); }
        else if rt_eq(k, "startup_timeout_sec") { st.startup_timeout_sec = rt_parse_i64(raw, p, raw.len); p = rt_skip_jval(raw, p, raw.len); }
        else if rt_eq(k, "binary") { p = rt_read_jstr(raw, p, raw.len, st.binary); }
        else if rt_eq(k, "ui_root") { p = rt_read_jstr(raw, p, raw.len, st.ui_root); }
        else if rt_eq(k, "default_model") { p = rt_read_jstr(raw, p, raw.len, st.default_model); }
        else if rt_eq(k, "models") && p < raw.len && raw[p] == 123 {
            p = p + 1;
            var mid: u8[>..] = [];
            var mk: u8[>..] = [];
            var mname: u8[>..] = [];
            var mquant: u8[>..] = [];
            var mdraft: u8[>..] = [];
            var mpath: u8[>..] = [];
            var margs: u8[>..] = [];
            while p < raw.len {
                p = rt_skip_ws(raw, p, raw.len);
                if p >= raw.len || raw[p] == 125 { p = p + 1; break; }
                if raw[p] == 44 { p = p + 1; continue; }
                if raw[p] != 34 { break; }
                p = rt_read_jstr(raw, p, raw.len, mid);
                p = rt_skip_ws(raw, p, raw.len);
                if p >= raw.len || raw[p] != 58 { break; }
                p = rt_skip_ws(raw, p + 1, raw.len);
                if p < raw.len && raw[p] == 123 {
                    rt_copy_str(mname, mid);
                    mquant.resize(0, 0); format(mquant, "GGUF");
                    mdraft.resize(0, 0); format(mdraft, "None");
                    mpath.resize(0, 0);
                    margs.resize(0, 0);
                    var mctx: i64 = 8192;
                    var mout: i64 = 2048;
                    var msz_t: i64 = 0;
                    var mvision: bool = false;
                    p = p + 1;
                    while p < raw.len {
                        p = rt_skip_ws(raw, p, raw.len);
                        if p >= raw.len || raw[p] == 125 { p = p + 1; break; }
                        if raw[p] == 44 { p = p + 1; continue; }
                        if raw[p] != 34 { break; }
                        p = rt_read_jstr(raw, p, raw.len, mk);
                        p = rt_skip_ws(raw, p, raw.len);
                        if p >= raw.len || raw[p] != 58 { break; }
                        p = rt_skip_ws(raw, p + 1, raw.len);
                        if rt_eq(mk, "name") { p = rt_read_jstr(raw, p, raw.len, mname); }
                        else if rt_eq(mk, "quant") { p = rt_read_jstr(raw, p, raw.len, mquant); }
                        else if rt_eq(mk, "drafter") { p = rt_read_jstr(raw, p, raw.len, mdraft); }
                        else if rt_eq(mk, "context") { mctx = rt_parse_i64(raw, p, raw.len); p = rt_skip_jval(raw, p, raw.len); }
                        else if rt_eq(mk, "output") { mout = rt_parse_i64(raw, p, raw.len); p = rt_skip_jval(raw, p, raw.len); }
                        else if rt_eq(mk, "vision") {
                            mvision = (p + 4 <= raw.len && raw[p] == 116 && raw[p + 1] == 114 && raw[p + 2] == 117 && raw[p + 3] == 101);
                            p = rt_skip_jval(raw, p, raw.len);
                        }
                        else if rt_eq(mk, "args") && p < raw.len && raw[p] == 91 {
                            p = p + 1;
                            var prev_was_model = false;
                            while p < raw.len {
                                p = rt_skip_ws(raw, p, raw.len);
                                if p >= raw.len || raw[p] == 93 { p = p + 1; break; }
                                if raw[p] == 44 { p = p + 1; continue; }
                                if raw[p] != 34 { p = rt_skip_jval(raw, p, raw.len); continue; }
                                p = rt_read_jstr(raw, p, raw.len, sv);
                                if prev_was_model {
                                    rt_copy_str(mpath, sv);
                                    let fsz = rt_file_size(sv);
                                    if fsz > 0 { msz_t = (fsz * 10 + 536870912) / 1073741824; }
                                    prev_was_model = false;
                                } else if rt_eq(sv, "--model") {
                                    prev_was_model = true;
                                }
                                for ai in 0..sv.len { margs.push(sv[ai]); }
                                margs.push(0);
                            }
                        } else {
                            p = rt_skip_jval(raw, p, raw.len);
                        }
                    }
                    let id_off = rt_pool_add(st.pool, mid);
                    let name_off = rt_pool_add(st.pool, mname);
                    let quant_off = rt_pool_add(st.pool, mquant);
                    let draft_off = rt_pool_add(st.pool, mdraft);
                    let mpath_off = rt_pool_add(st.pool, mpath);
                    let args_off = rt_pool_add(st.pool, margs);
                    st.models.push(RtModelSpec {
                        id_off: id_off, id_len: mid.len,
                        name_off: name_off, name_len: mname.len,
                        quant_off: quant_off, quant_len: mquant.len,
                        drafter_off: draft_off, drafter_len: mdraft.len,
                        mpath_off: mpath_off, mpath_len: mpath.len,
                        args_off: args_off, args_len: margs.len,
                        context: mctx, output: mout, size_gb_t: msz_t, vision: mvision
                    });
                } else {
                    p = rt_skip_jval(raw, p, raw.len);
                }
            }
        } else {
            p = rt_skip_jval(raw, p, raw.len);
        }
        if p <= p0 { break; }
    }
    return st.models.len > 0;
}

// ---------- Worker Lifecycle ----------

fn rt_find_model(st: const RtState&, mid: const u8[:]) -> i64 {
    for i in 0..st.models.len {
        let m = st.models[i];
        if rt_eq(st.pool[m.id_off..(m.id_off + m.id_len)], mid) { return i; }
    }
    var sl: i64 = -1;
    for i in 0..mid.len { if mid[i] == 47 { sl = i; break; } }
    if sl >= 0 && sl + 1 < mid.len {
        let sub = mid[(sl + 1)..mid.len];
        for i in 0..st.models.len {
            let m = st.models[i];
            if rt_eq(st.pool[m.id_off..(m.id_off + m.id_len)], sub) { return i; }
        }
    }
    return -1;
}

fn rt_stop_worker(st: RtState&, reason: const u8[:]) {
    if st.worker_pid > 0 {
        var msg: u8[>..] = [];
        format(msg, "stopping ", st.loaded_model, " (pid=", st.worker_pid, ", reason=", reason, ")");
        print(msg);
        rt_add_log(st, "router", "info", msg);
        rt_proc_stop(st.worker_pid);
    }
    st.worker_pid = 0;
    st.loaded_model.resize(0, 0);
    st.loading_model.resize(0, 0);
    rt_sleep_ms(150);
    rt_poll_telemetry(st);
}

fn rt_ensure_loaded(st: RtState&, mid: const u8[:]) -> bool {
    let idx = rt_find_model(st, mid);
    if idx < 0 { return false; }
    let m = st.models[idx];
    var real_id: u8[>..] = [];
    rt_copy_str(real_id, st.pool[m.id_off..(m.id_off + m.id_len)]);

    if st.worker_pid > 0 && rt_proc_alive(st.worker_pid) != 0 && rt_eq(st.loaded_model, real_id) {
        st.last_used_ms = rt_now_ms();
        return true;
    }

    if st.worker_pid > 0 {
        rt_stop_worker(st, "switch");
    }

    rt_copy_str(st.loading_model, real_id);
    var lmsg: u8[>..] = [];
    format(lmsg, "starting ", real_id, " on worker port ", st.worker_port);
    print(lmsg);
    rt_add_log(st, "router", "info", lmsg);

    var args: u8[>..] = [];
    format(args, "--serve"); args.push(0);
    format(args, "--port"); args.push(0);
    format(args, st.worker_port); args.push(0);
    for i in 0..m.args_len { args.push(st.pool[m.args_off + i]); }

    let pid = rt_spawn_worker(st.binary, args);
    if pid <= 0 {
        st.loading_model.resize(0, 0);
        rt_add_log(st, "router", "error", "failed to spawn llama-goose worker");
        return false;
    }
    st.worker_pid = pid;

    let deadline = rt_now_ms() + st.startup_timeout_sec * 1000;
    while rt_now_ms() < deadline && rt_should_stop() == 0 {
        if rt_proc_alive(pid) == 0 {
            st.worker_pid = 0;
            st.loading_model.resize(0, 0);
            rt_add_log(st, "router", "error", "worker exited during startup");
            return false;
        }
        if rt_check_worker_health(st.worker_port) != 0 {
            rt_copy_str(st.loaded_model, real_id);
            st.loading_model.resize(0, 0);
            st.last_used_ms = rt_now_ms();
            rt_poll_telemetry(st);
            var rmsg: u8[>..] = [];
            format(rmsg, "ready ", real_id, " (pid=", pid, ")");
            print(rmsg);
            rt_add_log(st, "router", "info", rmsg);
            return true;
        }
        rt_sleep_ms(250);
    }

    rt_stop_worker(st, "startup_timeout");
    return false;
}

// ---------- State JSON Builder ----------

fn rt_append_models_json(st: const RtState&, out: u8[>..]&) {
    out.push(91);
    for i in 0..st.models.len {
        if i > 0 { out.push(44); }
        let m = st.models[i];
        let mid = st.pool[m.id_off..(m.id_off + m.id_len)];
        let mname = st.pool[m.name_off..(m.name_off + m.name_len)];
        let mquant = st.pool[m.quant_off..(m.quant_off + m.quant_len)];
        let mdraft = st.pool[m.drafter_off..(m.drafter_off + m.drafter_len)];
        let mpath = st.pool[m.mpath_off..(m.mpath_off + m.mpath_len)];
        let avail = m.mpath_len > 0 && rt_file_size(mpath) > 0;
        let is_loading = rt_eq(st.loading_model, mid);
        let is_loaded = rt_eq(st.loaded_model, mid) && !is_loading && st.worker_pid > 0;
        format(out, "{\"id\":\""); rt_json_esc(out, mid);
        format(out, "\",\"name\":\""); rt_json_esc(out, mname);
        format(out, "\",\"quant\":\""); rt_json_esc(out, mquant);
        format(out, "\",\"drafter\":\""); rt_json_esc(out, mdraft);
        format(out, "\",\"context\":", m.context, ",\"output\":", m.output);
        format(out, ",\"available\":", if avail { "true" } else { "false" });
        format(out, ",\"size_gb\":"); rt_fmt_tenths(out, m.size_gb_t);
        format(out, ",\"vision\":", (if m.vision { "true" } else { "false" }));
        format(out, ",\"loaded\":", if is_loaded { "true" } else { "false" });
        format(out, ",\"loading\":", if is_loading { "true" } else { "false" }, "}");
    }
    out.push(93);
}

fn rt_append_telemetry_json(st: const RtState&, out: u8[>..]&) {
    let busy = rt_stream_is_busy();
    let has_loaded = st.loaded_model.len > 0 && st.loading_model.len == 0 && st.worker_pid > 0;
    let now_ms = rt_now_ms();
    var idle_rem: i64 = 0;
    if has_loaded && st.idle_unload_sec > 0 {
        if busy != 0 {
            idle_rem = st.idle_unload_sec;
        } else {
            let el = (now_ms - st.last_used_ms) / 1000;
            idle_rem = if el < st.idle_unload_sec { st.idle_unload_sec - el } else { 0 };
        }
    }
    format(out, "{\"loaded_model\":");
    if has_loaded { out.push(34); rt_json_esc(out, st.loaded_model); out.push(34); } else { format(out, "null"); }
    format(out, ",\"loading_model\":");
    if st.loading_model.len > 0 { out.push(34); rt_json_esc(out, st.loading_model); out.push(34); } else { format(out, "null"); }
    format(out, ",\"default_model\":\""); rt_json_esc(out, st.default_model);
    format(out, "\",\"in_flight\":", busy);
    format(out, ",\"idle_unload_sec\":", st.idle_unload_sec);
    format(out, ",\"idle_remaining_sec\":");
    if has_loaded { format(out, idle_rem); } else { format(out, "null"); }
    format(out, ",\"gpu_name\":\""); rt_json_esc(out, st.gpu_name);
    format(out, "\",\"vram_used_mib\":", st.vram_used_mib, ",\"vram_total_mib\":", st.vram_total_mib);
    format(out, ",\"gpu_util_pct\":", st.gpu_util_pct, ",\"gpu_temp_c\":", st.gpu_temp_c);
    format(out, ",\"gpu_power_w\":"); rt_fmt_tenths(out, st.gpu_power_w_t);
    format(out, ",\"gpu_power_limit_w\":"); rt_fmt_tenths(out, st.gpu_power_lim_t);
    format(out, ",\"pcie_gen_cur\":", st.pcie_gen_cur, ",\"pcie_gen_max\":", st.pcie_gen_max);
    format(out, ",\"pcie_width_cur\":", st.pcie_width_cur, ",\"pcie_width_max\":", st.pcie_width_max);
    format(out, ",\"gpu_clock_mhz\":", st.gpu_clk, ",\"gpu_clock_max_mhz\":", st.gpu_clk_max);
    format(out, ",\"gpu_mem_clock_mhz\":", st.mem_clk, ",\"gpu_mem_clock_max_mhz\":", st.mem_clk_max);
    format(out, ",\"ram_used_gb\":"); rt_fmt_tenths(out, st.ram_used_t);
    format(out, ",\"ram_total_gb\":"); rt_fmt_tenths(out, st.ram_total_t);
    format(out, ",\"decode_tps\":"); rt_fmt_tenths(out, st.decode_tps_t);
    format(out, ",\"prefill_tps\":"); rt_fmt_tenths(out, st.prefill_tps_t);
    format(out, ",\"last_ttft_ms\":"); rt_fmt_tenths(out, st.last_ttft_t);
    format(out, ",\"decode_history\":[");
    for i in 0..st.decode_hist_t.len {
        if i > 0 { out.push(44); }
        rt_fmt_tenths(out, st.decode_hist_t[i]);
    }
    format(out, "],\"prefill_history\":[");
    for i in 0..st.prefill_hist_t.len {
        if i > 0 { out.push(44); }
        rt_fmt_tenths(out, st.prefill_hist_t[i]);
    }
    format(out, "],\"total_requests\":", st.req_seq, ",\"uptime_sec\":", (now_ms - st.started_ms) / 1000, "}");
}

fn rt_append_hardware_json(st: const RtState&, out: u8[>..]&) {
    let vram_t = (st.vram_total_mib * 10 + 512) / 1024;
    format(out, "{\"gpu\":\""); rt_json_esc(out, st.gpu_name);
    format(out, "\",\"vram_gb\":"); rt_fmt_tenths(out, vram_t);
    format(out, ",\"cpu\":\""); rt_json_esc(out, st.cpu_model);
    format(out, "\",\"threads\":", st.cpu_threads);
    format(out, ",\"ram_gb\":"); rt_fmt_tenths(out, st.ram_total_t);
    format(out, ",\"engine\":\"llama.goose (");
    if st.active_backend.len > 0 {
        rt_json_esc(out, st.active_backend);
    } else {
        format(out, "CUDA / ROCm / Vulkan 1.4");
    }
    format(out, ")\"}");
}

fn rt_append_requests_json(st: const RtState&, out: u8[>..]&) {
    out.push(91);
    var first = true;
    var i = st.requests.len - 1;
    while i >= 0 {
        if !first { out.push(44); }
        first = false;
        let r = st.requests[i];
        format(out, "{\"id\":", r.id, ",\"ts\":\""); rt_json_esc(out, st.pool[r.ts_off..(r.ts_off + r.ts_len)]);
        format(out, "\",\"model\":\""); rt_json_esc(out, st.pool[r.model_off..(r.model_off + r.model_len)]);
        format(out, "\",\"status\":", r.status, ",\"stream\":", if r.stream { "true" } else { "false" });
        format(out, ",\"prompt_tokens\":", r.prompt_tokens, ",\"completion_tokens\":", r.completion_tokens);
        format(out, ",\"prompt_ms\":"); rt_fmt_tenths(out, r.prompt_ms_t);
        format(out, ",\"decode_ms\":"); rt_fmt_tenths(out, r.decode_ms_t);
        format(out, ",\"prefill_tps\":"); rt_fmt_tenths(out, r.prefill_tps_t);
        format(out, ",\"decode_tps\":"); rt_fmt_tenths(out, r.decode_tps_t);
        format(out, ",\"prompt_preview\":\""); rt_json_esc(out, st.pool[r.pprev_off..(r.pprev_off + r.pprev_len)]);
        format(out, "\",\"response_preview\":\""); rt_json_esc(out, st.pool[r.rprev_off..(r.rprev_off + r.rprev_len)]);
        format(out, "\"}");
        i = i - 1;
    }
    out.push(93);
}

fn rt_append_logs_json(st: const RtState&, out: u8[>..]&) {
    out.push(91);
    var first = true;
    var i = st.logs.len - 1;
    while i >= 0 {
        if !first { out.push(44); }
        first = false;
        let lg = st.logs[i];
        format(out, "{\"ts\":\""); rt_json_esc(out, st.pool[lg.ts_off..(lg.ts_off + lg.ts_len)]);
        format(out, "\",\"src\":\""); rt_json_esc(out, st.pool[lg.src_off..(lg.src_off + lg.src_len)]);
        format(out, "\",\"level\":\""); rt_json_esc(out, st.pool[lg.lvl_off..(lg.lvl_off + lg.lvl_len)]);
        format(out, "\",\"msg\":\""); rt_json_esc(out, st.pool[lg.msg_off..(lg.msg_off + lg.msg_len)]);
        format(out, "\"}");
        i = i - 1;
    }
    out.push(93);
}

fn rt_build_state_json(st: const RtState&, out: u8[>..]&) {
    out.resize(0, 0);
    format(out, "{\"telemetry\":"); rt_append_telemetry_json(st, out);
    format(out, ",\"models\":"); rt_append_models_json(st, out);
    format(out, ",\"hardware\":"); rt_append_hardware_json(st, out);
    format(out, ",\"requests\":"); rt_append_requests_json(st, out);
    format(out, ",\"logs\":"); rt_append_logs_json(st, out);
    format(out, ",\"flash\":{}}");
}

// ---------- HTTP Response Helpers ----------

fn rt_send_resp(fd: i64, code: i64, ctype: const u8[:], extra_hdrs: const u8[:], body: const u8[:]) {
    var hdr: u8[>..] = [];
    let st_txt = if code == 200 { "200 OK" }
                 else if code == 400 { "400 Bad Request" }
                 else if code == 403 { "403 Forbidden" }
                 else if code == 404 { "404 Not Found" }
                 else if code == 409 { "409 Conflict" }
                 else if code == 502 { "502 Bad Gateway" }
                 else { "500 Internal Server Error" };
    format(hdr, "HTTP/1.1 ", st_txt, "\r\nContent-Type: ", ctype, "\r\nContent-Length: ", body.len, "\r\nConnection: close\r\n");
    if extra_hdrs.len > 0 {
        for i in 0..extra_hdrs.len { hdr.push(extra_hdrs[i]); }
    }
    format(hdr, "\r\n");
    let _ = rt_write_all(fd, hdr);
    if body.len > 0 {
        let _ = rt_write_all(fd, body);
    }
}

fn rt_send_inertia_page(fd: i64, st: const RtState&, url_path: const u8[:], component: const u8[:], is_inertia: bool, inc_reqs: bool, inc_logs: bool) {
    var page: u8[>..] = [];
    format(page, "{\"component\":\"", component, "\",\"props\":{\"telemetry\":");
    rt_append_telemetry_json(st, page);
    format(page, ",\"models\":"); rt_append_models_json(st, page);
    format(page, ",\"hardware\":"); rt_append_hardware_json(st, page);
    if inc_reqs { format(page, ",\"requests\":"); rt_append_requests_json(st, page); }
    if inc_logs { format(page, ",\"logs\":"); rt_append_logs_json(st, page); }
    format(page, "},\"url\":\"", url_path, "\",\"version\":\"llama-goose-ui-v2\",\"flash\":{},\"onceProps\":{\"hardware\":{\"prop\":\"hardware\"}}}");

    if is_inertia {
        rt_send_resp(fd, 200, "application/json; charset=utf-8", "X-Inertia: true\r\nVary: X-Inertia\r\nCache-Control: no-store\r\n", page);
        return;
    }

    var tpl: u8[>..] = [];
    var loaded_disk = false;
    if st.ui_root.len > 0 {
        var tp: u8[>..] = [];
        format(tp, st.ui_root, "/templates/app.html");
        if read_file(tp, tpl) && tpl.len > 0 { loaded_disk = true; }
    }
    if !loaded_disk {
        for i in 0..UI_TPL_APP.len { tpl.push(UI_TPL_APP[i]); }
    }

    var marker: u8[>..] = [];
    format(marker, "{{ page_script | safe }}");
    let mpos = ui_contains_ci(tpl, tpl.len, marker);
    var html: u8[>..] = [];
    if mpos >= 0 {
        for i in 0..mpos { html.push(tpl[i]); }
        format(html, "<script data-page=\"app\" type=\"application/json\">");
        for i in 0..page.len { html.push(page[i]); }
        format(html, "</script>");
        for i in (mpos + marker.len)..tpl.len { html.push(tpl[i]); }
    } else {
        for i in 0..tpl.len { html.push(tpl[i]); }
    }
    rt_send_resp(fd, 200, "text/html; charset=utf-8", "X-Content-Type-Options: nosniff\r\nCache-Control: no-cache\r\n", html);
}

fn rt_send_asset(fd: i64, st: const RtState&, rel: const u8[:], mime: const u8[:], cache_hdr: const u8[:], embedded: const u8[:]) {
    var hdrs: u8[>..] = [];
    format(hdrs, "Cache-Control: ", cache_hdr, "\r\nX-Content-Type-Options: nosniff\r\n");
    if st.ui_root.len > 0 {
        var fp: u8[>..] = [];
        format(fp, st.ui_root, "/static/", rel);
        var disk: u8[>..] = [];
        if read_file(fp, disk) && disk.len > 0 {
            rt_send_resp(fd, 200, mime, hdrs, disk);
            return;
        }
    }
    rt_send_resp(fd, 200, mime, hdrs, embedded);
}

// ---------- Same-Origin /api/proxy & /api/browse ----------

fn rt_handle_proxy(fd: i64, query: const u8[:]) {
    var raw_url: u8[>..] = [];
    var i: i64 = 0;
    while i < query.len {
        var amp = i;
        while amp < query.len && query[amp] != 38 { amp = amp + 1; }
        if amp - i >= 4 && query[i] == 117 && query[i + 1] == 114 && query[i + 2] == 108 && query[i + 3] == 61 {
            for j in (i + 4)..amp { raw_url.push(query[j]); }
            break;
        }
        i = amp + 1;
    }
    if raw_url.len == 0 {
        rt_send_resp(fd, 400, "text/plain; charset=utf-8", "X-Frame-Options: SAMEORIGIN\r\n", "Missing url parameter");
        return;
    }
    var url: u8[>..] = [];
    ui_url_decode(raw_url, url);

    var body: u8[>..] = [];
    body.resize(2097152, 0);
    var mime_buf: u8[>..] = [];
    mime_buf.resize(128, 0);
    var furl_buf: u8[>..] = [];
    furl_buf.resize(2048, 0);

    let blen = goose_http_fetch(url, body, mime_buf, furl_buf);
    if blen < 0 {
        if blen == -2 {
            rt_send_resp(fd, 403, "text/html; charset=utf-8", "X-Frame-Options: SAMEORIGIN\r\nCache-Control: no-store\r\n",
                "<!doctype html><meta charset=utf-8><body style=\"font:14px system-ui;background:#111;color:#eee;padding:24px\">Blocked non-public URL.</body>");
        } else {
            rt_send_resp(fd, 502, "text/html; charset=utf-8", "X-Frame-Options: SAMEORIGIN\r\nCache-Control: no-store\r\n",
                "<!doctype html><meta charset=utf-8><body style=\"font:14px system-ui;background:#111;color:#eee;padding:24px\">Could not load page.</body>");
        }
        return;
    }

    var mime_len: i64 = 0;
    while mime_len < mime_buf.len && mime_buf[mime_len] != 0 { mime_len = mime_len + 1; }
    var mime: u8[>..] = [];
    if mime_len > 0 { for k in 0..mime_len { mime.push(mime_buf[k]); } }
    else { format(mime, "text/html; charset=utf-8"); }

    var furl_len: i64 = 0;
    while furl_len < furl_buf.len && furl_buf[furl_len] != 0 { furl_len = furl_len + 1; }
    if furl_len == 0 {
        for k in 0..url.len { if k < furl_buf.len { furl_buf[k] = url[k]; } }
        furl_len = if url.len < furl_buf.len { url.len } else { furl_buf.len };
    }

    let is_html = ui_contains_ci(mime, mime.len, "text/html") >= 0
               || ui_contains_ci(mime, mime.len, "application/xhtml") >= 0;
    if !is_html {
        rt_send_resp(fd, 200, mime, "X-Frame-Options: SAMEORIGIN\r\nCache-Control: no-store\r\n", body[0..blen]);
        return;
    }

    var inject: u8[>..] = [];
    format(inject, "<base href=\"");
    ui_push_html_attr(inject, furl_buf, furl_len);
    format(inject, "\"><script>(function(){var B=\"");
    ui_push_html_attr(inject, furl_buf, furl_len);
    format(inject, "\";function post(o){try{window.parent.postMessage(o,\"*\");}catch(e){}}window.open=function(u){if(u){try{post({type:\"lg-proxy-nav\",url:new URL(u,B).href});}catch(e){}}return null;};document.addEventListener(\"click\",function(e){if(e.defaultPrevented)return;var a=e.target&&e.target.closest?e.target.closest(\"a[href]\"):null;if(!a)return;var h=a.getAttribute(\"href\")||\"\";if(!h||h[0]===\"#\"||/^(javascript|mailto|tel|data):/i.test(h))return;e.preventDefault();try{post({type:\"lg-proxy-nav\",url:new URL(h,B).href});}catch(err){}},true);document.addEventListener(\"submit\",function(e){var f=e.target;if(!f||f.tagName!==\"FORM\")return;var m=(f.getAttribute(\"method\")||\"get\").toLowerCase();if(m!==\"get\")return;e.preventDefault();try{var u=new URL(f.getAttribute(\"action\")||B,B);var fd=new FormData(f);fd.forEach(function(v,k){if(typeof v===\"string\")u.searchParams.set(k,v);});post({type:\"lg-proxy-nav\",url:u.href});}catch(err){}},true);function meta(){post({type:\"lg-proxy-meta\",title:document.title||\"\",url:B});}document.addEventListener(\"DOMContentLoaded\",meta);window.addEventListener(\"load\",meta);})();</script>");

    var ins: i64 = 0;
    let hpos = ui_contains_ci(body, blen, "<head");
    if hpos >= 0 {
        var gt = hpos + 5;
        while gt < blen && body[gt] != 62 { gt = gt + 1; }
        if gt < blen { ins = gt + 1; }
    }

    var out: u8[>..] = [];
    for k in 0..ins { out.push(body[k]); }
    for k in 0..inject.len { out.push(inject[k]); }
    for k in ins..blen { out.push(body[k]); }
    rt_send_resp(fd, 200, mime, "X-Frame-Options: SAMEORIGIN\r\nCache-Control: no-store\r\n", out);
}

fn rt_strip_html_text(html: const u8[:], hlen: i64, max_chars: i64, out_title: u8[>..]&, out_text: u8[>..]&) {
    out_title.resize(0, 0);
    out_text.resize(0, 0);
    let t0 = ui_contains_ci(html, hlen, "<title");
    if t0 >= 0 {
        var gt = t0 + 6;
        while gt < hlen && html[gt] != 62 { gt = gt + 1; }
        if gt < hlen {
            let t1 = ui_contains_ci(html[(gt + 1)..hlen], hlen - gt - 1, "</title>");
            if t1 > 0 {
                let lim = if t1 > 180 { 180 } else { t1 };
                for i in 0..lim {
                    let c = html[gt + 1 + i];
                    if c == 10 || c == 13 || c == 9 { out_title.push(32); } else { out_title.push(c); }
                }
            }
        }
    }

    var i: i64 = 0;
    var in_tag = false;
    var prev_sp = true;
    while i < hlen && out_text.len < max_chars {
        let c = html[i];
        if !in_tag && c == 60 {
            if i + 7 < hlen && ui_contains_ci(html[i..(i + 7)], 7, "<script") == 0 {
                let e = ui_contains_ci(html[(i + 7)..hlen], hlen - i - 7, "</script>");
                if e >= 0 { i = i + 7 + e + 9; continue; }
            }
            if i + 6 < hlen && ui_contains_ci(html[i..(i + 6)], 6, "<style") == 0 {
                let e = ui_contains_ci(html[(i + 6)..hlen], hlen - i - 6, "</style>");
                if e >= 0 { i = i + 6 + e + 8; continue; }
            }
            in_tag = true;
            if !prev_sp { out_text.push(32); prev_sp = true; }
            i = i + 1;
            continue;
        }
        if in_tag {
            if c == 62 { in_tag = false; }
            i = i + 1;
            continue;
        }
        if c == 32 || c == 9 || c == 10 || c == 13 {
            if !prev_sp { out_text.push(if c == 10 { 10 } else { 32 }); prev_sp = true; }
        } else {
            out_text.push(c);
            prev_sp = false;
        }
        i = i + 1;
    }
}

fn rt_url_encode(src: const u8[:], dst: u8[>..]&) {
    let hex: const u8[:] = "0123456789ABCDEF";
    for i in 0..src.len {
        let c = src[i];
        if (c >= 48 && c <= 57) || (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || c == 45 || c == 95 || c == 46 {
            dst.push(c);
        } else if c == 32 {
            dst.push(43);
        } else {
            dst.push(37);
            dst.push(hex[(c >> 4) & 15]);
            dst.push(hex[c & 15]);
        }
    }
}

fn rt_handle_browse(fd: i64, req_body: const u8[:]) {
    var action: u8[>..] = [];
    if !rt_json_find_str(req_body, "action", action) {
        rt_send_resp(fd, 400, "application/json", "", "{\"ok\":false,\"error\":\"Missing action\"}");
        return;
    }

    if rt_eq(action, "fetch") {
        var url: u8[>..] = [];
        if !rt_json_find_str(req_body, "url", url) || url.len == 0 {
            rt_send_resp(fd, 400, "application/json", "", "{\"ok\":false,\"error\":\"Missing URL\"}");
            return;
        }
        var max_c = rt_json_find_last_i64(req_body, "max_chars");
        if max_c <= 0 || max_c > 16000 { max_c = 7000; }

        var body: u8[>..] = [];
        body.resize(1048576, 0);
        var mime: u8[>..] = [];
        mime.resize(128, 0);
        var furl: u8[>..] = [];
        furl.resize(2048, 0);
        let blen = goose_http_fetch(url, body, mime, furl);
        if blen < 0 {
            rt_send_resp(fd, 200, "application/json", "", "{\"ok\":false,\"error\":\"Fetch failed or blocked non-public URL\"}");
            return;
        }
        var title: u8[>..] = [];
        var text: u8[>..] = [];
        rt_strip_html_text(body, blen, max_c, title, text);
        var flen: i64 = 0;
        while flen < furl.len && furl[flen] != 0 { flen = flen + 1; }
        var jout: u8[>..] = [];
        format(jout, "{\"ok\":true,\"status\":200,\"url\":\"");
        rt_json_esc(jout, if flen > 0 { furl[0..flen] } else { url });
        format(jout, "\",\"title\":\""); rt_json_esc(jout, title);
        format(jout, "\",\"text\":\""); rt_json_esc(jout, text);
        format(jout, "\"}");
        rt_send_resp(fd, 200, "application/json", "", jout);
        return;
    }

    if rt_eq(action, "search") {
        var q: u8[>..] = [];
        if !rt_json_find_str(req_body, "query", q) || q.len == 0 {
            rt_send_resp(fd, 400, "application/json", "", "{\"ok\":false,\"error\":\"Missing query\"}");
            return;
        }
        var lim = rt_json_find_last_i64(req_body, "limit");
        if lim <= 0 || lim > 10 { lim = 6; }

        var jout: u8[>..] = [];
        format(jout, "{\"ok\":true,\"query\":\""); rt_json_esc(jout, q);
        format(jout, "\",\"results\":[");
        var count: i64 = 0;

        // 1. Primary: Brave Search HTML (full web results across all domains)
        var burl: u8[>..] = [];
        format(burl, "https://search.brave.com/search?q=");
        rt_url_encode(q, burl);
        var bpage: u8[>..] = []; bpage.resize(524288, 0);
        var bmime: u8[>..] = []; bmime.resize(64, 0);
        var bfurl: u8[>..] = []; bfurl.resize(256, 0);
        let blen = goose_http_fetch(burl, bpage, bmime, bfurl);
        if blen > 0 {
            var pos: i64 = 0;
            var href: u8[>..] = [];
            var title: u8[>..] = [];
            var snip: u8[>..] = [];
            var dummy_t: u8[>..] = [];
            while pos < blen && count < lim {
                let wp = ui_contains_ci(bpage[pos..blen], blen - pos, "data-type=\"web\"");
                if wp < 0 { break; }
                let blk = pos + wp + 15;
                let blk_lim = if blk + 4500 < blen { blk + 4500 } else { blen };

                // Extract href="..."
                href.resize(0, 0);
                let hp = ui_contains_ci(bpage[blk..blk_lim], blk_lim - blk, "href=\"");
                if hp >= 0 {
                    let u0 = blk + hp + 6;
                    var u1 = u0;
                    while u1 < blk_lim && bpage[u1] != 34 { u1 = u1 + 1; }
                    if u1 > u0 {
                        if bpage[u0] == 47 { format(href, "https://search.brave.com"); }
                        for k in u0..u1 { href.push(bpage[k]); }
                    }
                }

                // Extract title from search-snippet-title
                title.resize(0, 0);
                let tp = ui_contains_ci(bpage[blk..blk_lim], blk_lim - blk, "search-snippet-title");
                if tp >= 0 {
                    var t_gt = blk + tp;
                    while t_gt < blk_lim && bpage[t_gt] != 62 { t_gt = t_gt + 1; }
                    let t_end = ui_contains_ci(bpage[t_gt..blk_lim], blk_lim - t_gt, "</div>");
                    if t_end > 1 {
                        rt_strip_html_text(bpage[(t_gt + 1)..(t_gt + t_end)], t_end - 1, 160, dummy_t, title);
                    }
                }

                // Extract snippet from generic-snippet
                snip.resize(0, 0);
                let sp = ui_contains_ci(bpage[blk..blk_lim], blk_lim - blk, "generic-snippet");
                if sp >= 0 {
                    var s_gt = blk + sp;
                    while s_gt < blk_lim && bpage[s_gt] != 62 { s_gt = s_gt + 1; }
                    let s_end = ui_contains_ci(bpage[s_gt..blk_lim], blk_lim - s_gt, "</div>");
                    if s_end > 1 {
                        rt_strip_html_text(bpage[(s_gt + 1)..(s_gt + s_end)], s_end - 1, 300, dummy_t, snip);
                    }
                }

                if title.len > 0 && (rt_starts_with(href, "http://") || rt_starts_with(href, "https://")) {
                    if count > 0 { jout.push(44); }
                    format(jout, "{\"title\":\""); rt_json_esc(jout, title);
                    format(jout, "\",\"url\":\""); rt_json_esc(jout, href);
                    format(jout, "\",\"snippet\":\""); rt_json_esc(jout, snip);
                    format(jout, "\"}");
                    count = count + 1;
                }
                pos = blk + 16;
            }
        }

        // 2. Fallback: DuckDuckGo Lite if Brave returned 0 results
        if count == 0 {
            var form: u8[>..] = [];
            format(form, "q=");
            rt_url_encode(q, form);
            var page: u8[>..] = [];
            page.resize(524288, 0);
            let plen = rt_http_post_form("https://lite.duckduckgo.com/lite/", form, page);
            if plen > 0 {
                var pos: i64 = 0;
                while pos < plen && count < lim {
                    let lp = ui_contains_ci(page[pos..plen], plen - pos, "result-link");
                    if lp < 0 { break; }
                    let abs_lp = pos + lp;
                    var a0 = abs_lp;
                    while a0 > pos && page[a0] != 60 { a0 = a0 - 1; }
                    var a_gt = abs_lp;
                    while a_gt < plen && page[a_gt] != 62 { a_gt = a_gt + 1; }
                    let a_end = ui_contains_ci(page[a_gt..plen], plen - a_gt, "</a>");
                    if a_end < 0 { break; }

                    var href: u8[>..] = [];
                    let hp = ui_contains_ci(page[a0..a_gt], a_gt - a0, "href=");
                    if hp >= 0 && a0 + hp + 6 < a_gt {
                        let qt = page[a0 + hp + 5];
                        var u0 = a0 + hp + 6;
                        var u1 = u0;
                        while u1 < a_gt && page[u1] != qt { u1 = u1 + 1; }
                        let up = ui_contains_ci(page[u0..u1], u1 - u0, "uddg=");
                        if up >= 0 {
                            var e0 = u0 + up + 5;
                            var e1 = e0;
                            while e1 < u1 && page[e1] != 38 { e1 = e1 + 1; }
                            ui_url_decode(page[e0..e1], href);
                        } else {
                            if u1 - u0 > 2 && page[u0] == 47 && page[u0 + 1] == 47 { format(href, "https:"); }
                            for k in u0..u1 { href.push(page[k]); }
                        }
                    }

                    var title: u8[>..] = [];
                    var dummy_t: u8[>..] = [];
                    rt_strip_html_text(page[(a_gt + 1)..(a_gt + a_end)], a_end - 1, 140, dummy_t, title);

                    var snip: u8[>..] = [];
                    let sp = ui_contains_ci(page[(a_gt + a_end)..plen], plen - (a_gt + a_end), "result-snippet");
                    if sp >= 0 && sp < 1200 {
                        var s_gt = a_gt + a_end + sp;
                        while s_gt < plen && page[s_gt] != 62 { s_gt = s_gt + 1; }
                        let s_end = ui_contains_ci(page[s_gt..plen], plen - s_gt, "</td>");
                        if s_end > 1 && s_end < 1200 {
                            rt_strip_html_text(page[(s_gt + 1)..(s_gt + s_end)], s_end - 1, 260, dummy_t, snip);
                        }
                    }

                    if rt_starts_with(href, "http://") || rt_starts_with(href, "https://") {
                        if count > 0 { jout.push(44); }
                        format(jout, "{\"title\":\""); rt_json_esc(jout, title);
                        format(jout, "\",\"url\":\""); rt_json_esc(jout, href);
                        format(jout, "\",\"snippet\":\""); rt_json_esc(jout, snip);
                        format(jout, "\"}");
                        count = count + 1;
                    }
                    pos = a_gt + a_end + 4;
                }
            }
        }
        if count == 0 {
            var wurl: u8[>..] = [];
            format(wurl, "https://en.wikipedia.org/w/api.php?action=query&list=search&format=json&utf8=1&srlimit=", lim, "&srsearch=");
            rt_url_encode(q, wurl);
            var wbody: u8[>..] = []; wbody.resize(131072, 0);
            var wmime: u8[>..] = []; wmime.resize(64, 0);
            var wfurl: u8[>..] = []; wfurl.resize(256, 0);
            let wlen = goose_http_fetch(wurl, wbody, wmime, wfurl);
            if wlen > 0 {
                var wp: i64 = 0;
                var wtitle: u8[>..] = [];
                var wsnip_raw: u8[>..] = [];
                var wsnip: u8[>..] = [];
                var wdum: u8[>..] = [];
                while wp < wlen && count < lim {
                    let tp = ui_contains_ci(wbody[wp..wlen], wlen - wp, "\"title\":\"");
                    if tp < 0 { break; }
                    let t_abs = wp + tp + 8;
                    let t_end = rt_read_jstr(wbody, t_abs, wlen, wtitle);
                    wsnip.resize(0, 0);
                    let sp = ui_contains_ci(wbody[t_end..wlen], wlen - t_end, "\"snippet\":\"");
                    if sp >= 0 && sp < 400 {
                        let _ = rt_read_jstr(wbody, t_end + sp + 10, wlen, wsnip_raw);
                        rt_strip_html_text(wsnip_raw, wsnip_raw.len, 240, wdum, wsnip);
                    }
                    if wtitle.len > 0 {
                        var wiki_u: u8[>..] = [];
                        format(wiki_u, "https://en.wikipedia.org/wiki/");
                        for k in 0..wtitle.len { wiki_u.push(if wtitle[k] == 32 { 95 } else { wtitle[k] }); }
                        if count > 0 { jout.push(44); }
                        format(jout, "{\"title\":\""); rt_json_esc(jout, wtitle);
                        format(jout, "\",\"url\":\""); rt_json_esc(jout, wiki_u);
                        format(jout, "\",\"snippet\":\""); rt_json_esc(jout, wsnip);
                        format(jout, "\"}");
                        count = count + 1;
                    }
                    wp = t_end;
                }
            }
        }
        format(jout, "]}");
        rt_send_resp(fd, 200, "application/json", "", jout);
        return;
    }

    rt_send_resp(fd, 400, "application/json", "", "{\"ok\":false,\"error\":\"action must be search or fetch\"}");
}

// ---------- Drain Completed Stream Job ----------

fn rt_drain_completed_job(st: RtState&) {
    var m_buf: u8[>..] = []; m_buf.resize(128, 0);
    var p_buf: u8[>..] = []; p_buf.resize(256, 0);
    var t_buf: u8[>..] = []; t_buf.resize(4096, 0);
    var r_buf: u8[>..] = []; r_buf.resize(512, 0);
    var flags: i64[3] = [0, 0, 0];

    let status = rt_stream_take_done(m_buf, p_buf, t_buf, r_buf, flags);
    if status <= 0 { return; }

    st.last_used_ms = rt_now_ms();
    st.req_seq = st.req_seq + 1;
    let tlen = flags[1];
    let rlen = flags[2];
    let tail = t_buf[0..tlen];

    let p_tok = rt_json_find_last_i64(tail, "prompt_tokens");
    let c_tok = rt_json_find_last_i64(tail, "completion_tokens");
    let p_ms_t = rt_json_find_last_tenths(tail, "prompt_ms");
    let d_ms_t = rt_json_find_last_tenths(tail, "predicted_ms");
    let p_tps_t = rt_json_find_last_tenths(tail, "prompt_per_second");
    let d_tps_t = rt_json_find_last_tenths(tail, "predicted_per_second");

    if d_tps_t > 0 {
        st.decode_tps_t = d_tps_t;
        if st.decode_hist_t.len >= 32 {
            for i in 1..st.decode_hist_t.len { st.decode_hist_t[i - 1] = st.decode_hist_t[i]; }
            st.decode_hist_t[st.decode_hist_t.len - 1] = d_tps_t;
        } else {
            st.decode_hist_t.push(d_tps_t);
        }
    }
    if p_tps_t > 0 {
        st.prefill_tps_t = p_tps_t;
        if st.prefill_hist_t.len >= 32 {
            for i in 1..st.prefill_hist_t.len { st.prefill_hist_t[i - 1] = st.prefill_hist_t[i]; }
            st.prefill_hist_t[st.prefill_hist_t.len - 1] = p_tps_t;
        } else {
            st.prefill_hist_t.push(p_tps_t);
        }
    }
    if p_ms_t > 0 { st.last_ttft_t = p_ms_t; }
    if find(tail, "\"backend\":\"CUDA\"") >= 0 {
        st.active_backend.resize(0, 0); format(st.active_backend, "CUDA PTX + Graphs");
    } else if find(tail, "\"backend\":\"ROCm\"") >= 0 {
        st.active_backend.resize(0, 0); format(st.active_backend, "ROCm/HIP + Graphs");
    } else if find(tail, "\"backend\":\"Metal\"") >= 0 {
        st.active_backend.resize(0, 0); format(st.active_backend, "Metal");
    } else if find(tail, "\"backend\":\"Vulkan\"") >= 0 {
        st.active_backend.resize(0, 0); format(st.active_backend, "Vulkan 1.4");
    }

    var ts_buf: u8[>..] = []; ts_buf.resize(16, 0);
    let ts_len = rt_now_hms(ts_buf);
    let ts_off = rt_pool_add(st.pool, ts_buf[0..ts_len]);
    var ml: i64 = 0; while ml < m_buf.len && m_buf[ml] != 0 { ml = ml + 1; }
    let m_off = rt_pool_add(st.pool, m_buf[0..ml]);
    var pl: i64 = 0; while pl < p_buf.len && p_buf[pl] != 0 { pl = pl + 1; }
    let p_off = rt_pool_add(st.pool, p_buf[0..pl]);
    let rlim = if rlen > 240 { 240 } else { rlen };
    let r_off = st.pool.len;
    for i in 0..rlim {
        let c = r_buf[i];
        st.pool.push(if c < 32 { 32 } else { c });
    }

    let rec = RtReqRec {
        id: st.req_seq, ts_off: ts_off, ts_len: ts_len,
        model_off: m_off, model_len: ml, status: status, stream: flags[0] != 0,
        prompt_tokens: p_tok, completion_tokens: c_tok,
        prompt_ms_t: p_ms_t, decode_ms_t: d_ms_t, prefill_tps_t: p_tps_t, decode_tps_t: d_tps_t,
        pprev_off: p_off, pprev_len: pl, rprev_off: r_off, rprev_len: rlim
    };
    if st.requests.len >= 50 {
        for i in 1..st.requests.len { st.requests[i - 1] = st.requests[i]; }
        st.requests[st.requests.len - 1] = rec;
    } else {
        st.requests.push(rec);
    }
}

// ---------- Main Router Entrypoint ----------

fn run_router_server(config_path: const u8[:], port_override: i64) {
    rt_install_signals();
    var st = RtState {
        port: 8091, worker_port: 8092, idle_unload_sec: 600, startup_timeout_sec: 120,
        binary: [], ui_root: [], default_model: [], pool: [], models: [],
        worker_pid: 0, loaded_model: [], loading_model: [],
        started_ms: rt_now_ms(), last_used_ms: rt_now_ms(), last_poll_ms: 0,
        gpu_name: [], vram_used_mib: 0, vram_total_mib: 0, gpu_util_pct: 0, gpu_temp_c: 0,
        gpu_power_w_t: 0, gpu_power_lim_t: 0, pcie_gen_cur: 0, pcie_gen_max: 0,
        pcie_width_cur: 0, pcie_width_max: 0, gpu_clk: 0, gpu_clk_max: 0, mem_clk: 0, mem_clk_max: 0,
        ram_used_t: 0, ram_total_t: 0, cpu_threads: 0, cpu_model: [], active_backend: [],
        req_seq: 0, decode_tps_t: 0, prefill_tps_t: 0, last_ttft_t: 0,
        decode_hist_t: [], prefill_hist_t: [], requests: [], logs: []
    };
    format(st.binary, "llama-goose");
    format(st.gpu_name, "GPU");

    if !rt_load_config(config_path, st) {
        print("llama.goose --router: failed to load config.json");
        return;
    }
    if port_override > 0 { st.port = port_override; }
    if st.default_model.len == 0 && st.models.len > 0 {
        let m0 = st.models[0];
        rt_copy_str(st.default_model, st.pool[m0.id_off..(m0.id_off + m0.id_len)]);
    }

    rt_poll_telemetry(st);
    st.last_poll_ms = rt_now_ms();

    let srv_fd = rt_listen(st.port);
    if srv_fd < 0 {
        print("llama.goose --router: failed to bind TCP port");
        return;
    }

    var banner: u8[>..] = [];
    format(banner, "llama.goose --router [", st.models.len, " models]: http://127.0.0.1:", st.port, " (worker :", st.worker_port, ", idle=", st.idle_unload_sec, "s)");
    print(banner);
    rt_add_log(st, "router", "info", banner);

    var req_buf: u8[>..] = [];
    req_buf.resize(8388608, 0);

    while rt_should_stop() == 0 {
        rt_drain_completed_job(st);

        let now_ms = rt_now_ms();
        if now_ms - st.last_poll_ms >= 2000 {
            rt_poll_telemetry(st);
            st.last_poll_ms = now_ms;
            if st.worker_pid > 0 && rt_stream_is_busy() == 0 {
                if rt_proc_alive(st.worker_pid) == 0 {
                    st.worker_pid = 0;
                    st.loaded_model.resize(0, 0);
                    st.loading_model.resize(0, 0);
                } else if st.idle_unload_sec > 0 && (now_ms - st.last_used_ms) >= st.idle_unload_sec * 1000 {
                    rt_stop_worker(st, "idle_timeout");
                }
            }
        }

        let cfd = rt_accept_poll(srv_fd, 50);
        if cfd < 0 { continue; }

        let nread = rt_read_http_req(cfd, req_buf);
        if nread <= 0 { rt_close_fd(cfd); continue; }

        var sp1: i64 = 0;
        while sp1 < nread && req_buf[sp1] != 32 && req_buf[sp1] != 13 { sp1 = sp1 + 1; }
        var sp2 = sp1 + 1;
        while sp2 < nread && req_buf[sp2] != 32 && req_buf[sp2] != 13 { sp2 = sp2 + 1; }
        if sp1 == 0 || sp2 <= sp1 + 1 { rt_close_fd(cfd); continue; }

        let method = req_buf[0..sp1];
        let target = req_buf[(sp1 + 1)..sp2];

        var qpos: i64 = -1;
        for i in 0..target.len { if target[i] == 63 { qpos = i; break; } }
        let path = if qpos >= 0 { target[0..qpos] } else { target };
        let query = if qpos >= 0 && qpos + 1 < target.len { target[(qpos + 1)..target.len] } else { target[0..0] };

        var hdr_end: i64 = nread;
        for i in 0..(nread - 3) {
            if req_buf[i] == 13 && req_buf[i + 1] == 10 && req_buf[i + 2] == 13 && req_buf[i + 3] == 10 {
                hdr_end = i + 4;
                break;
            }
        }
        let body = if hdr_end < nread { req_buf[hdr_end..nread] } else { req_buf[0..0] };
        let is_inertia = ui_contains_ci(req_buf, hdr_end, "x-inertia: true") >= 0;

        if rt_eq(method, "OPTIONS") {
            rt_send_resp(cfd, 200, "text/plain", "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n", "");
            rt_close_fd(cfd);
            continue;
        }

        if rt_eq(method, "GET") {
            if rt_eq(path, "/health") || rt_eq(path, "/v1/health") {
                var h: u8[>..] = [];
                format(h, "{\"status\":\"ok\",\"engine\":\"llama.goose-router\",\"loaded_model\":");
                if st.loaded_model.len > 0 && st.worker_pid > 0 { h.push(34); rt_json_esc(h, st.loaded_model); h.push(34); }
                else { format(h, "null"); }
                format(h, ",\"in_flight\":", rt_stream_is_busy(), "}");
                rt_send_resp(cfd, 200, "application/json", "", h);
            } else if rt_eq(path, "/ui/health") {
                rt_send_resp(cfd, 200, "application/json", "", "{\"status\":\"ok\",\"engine\":\"llama.goose-router\",\"protocol\":\"inertia-v3\",\"bundled\":true}");
            } else if rt_eq(path, "/models") || rt_eq(path, "/v1/models") {
                var m: u8[>..] = [];
                format(m, "{\"object\":\"list\",\"data\":[");
                for i in 0..st.models.len {
                    if i > 0 { m.push(44); }
                    let mi = st.models[i];
                    format(m, "{\"id\":\""); rt_json_esc(m, st.pool[mi.id_off..(mi.id_off + mi.id_len)]);
                    format(m, "\",\"object\":\"model\",\"created\":1798648000,\"owned_by\":\"llama.goose\"}");
                }
                format(m, "]}");
                rt_send_resp(cfd, 200, "application/json", "", m);
            } else if rt_eq(path, "/api/state") {
                rt_drain_completed_job(st);
                var j: u8[>..] = [];
                rt_build_state_json(st, j);
                rt_send_resp(cfd, 200, "application/json", "Cache-Control: no-store\r\n", j);
            } else if rt_eq(path, "/api/requests") {
                rt_drain_completed_job(st);
                var j: u8[>..] = [];
                format(j, "{\"requests\":"); rt_append_requests_json(st, j); format(j, "}");
                rt_send_resp(cfd, 200, "application/json", "Cache-Control: no-store\r\n", j);
            } else if rt_eq(path, "/api/logs") {
                var j: u8[>..] = [];
                format(j, "{\"logs\":"); rt_append_logs_json(st, j); format(j, "}");
                rt_send_resp(cfd, 200, "application/json", "Cache-Control: no-store\r\n", j);
            } else if rt_eq(path, "/api/proxy") {
                rt_handle_proxy(cfd, query);
            } else if rt_eq(path, "/") || rt_eq(path, "/chat") {
                rt_send_inertia_page(cfd, st, path, "Chat", is_inertia, false, false);
            } else if rt_eq(path, "/console") {
                rt_send_inertia_page(cfd, st, path, "Console", is_inertia, true, true);
            } else if rt_eq(path, "/requests") {
                rt_send_inertia_page(cfd, st, path, "Requests", is_inertia, true, false);
            } else if rt_eq(path, "/assets/app.css") {
                rt_send_asset(cfd, st, "app.css", "text/css; charset=utf-8", "no-cache", UI_ASSET_CSS);
            } else if rt_eq(path, "/assets/app.js") {
                rt_send_asset(cfd, st, "app.js", "application/javascript; charset=utf-8", "no-cache", UI_ASSET_JS);
            } else if rt_eq(path, "/assets/logo.png") {
                rt_send_asset(cfd, st, "logo.png", "image/png", "public, max-age=86400", UI_ASSET_LOGO);
            } else if rt_eq(path, "/assets/favicon.png") {
                rt_send_asset(cfd, st, "favicon.png", "image/png", "public, max-age=86400", UI_ASSET_FAV);
            } else if rt_eq(path, "/assets/favicon.svg") {
                rt_send_asset(cfd, st, "favicon.svg", "image/svg+xml", "public, max-age=86400", UI_ASSET_SVG);
            } else if rt_eq(path, "/assets/fonts/geist-latin-wght.woff2") {
                rt_send_asset(cfd, st, "fonts/geist-latin-wght.woff2", "font/woff2", "public, max-age=86400", UI_FONT_SANS);
            } else if rt_eq(path, "/assets/fonts/geist-mono-latin-wght.woff2") {
                rt_send_asset(cfd, st, "fonts/geist-mono-latin-wght.woff2", "font/woff2", "public, max-age=86400", UI_FONT_MONO);
            } else {
                rt_send_resp(cfd, 404, "application/json", "", "{\"error\":{\"message\":\"Not found\"}}");
            }
            rt_close_fd(cfd);
            continue;
        }

        if rt_eq(method, "POST") {
            if rt_eq(path, "/unload") || rt_eq(path, "/v1/unload") || rt_eq(path, "/api/unload") {
                if rt_stream_is_busy() != 0 {
                    rt_send_resp(cfd, 409, "application/json", "", "{\"unloaded\":false}");
                } else {
                    rt_stop_worker(st, "http_unload");
                    rt_send_resp(cfd, 200, "application/json", "", "{\"unloaded\":true}");
                }
                rt_close_fd(cfd);
                continue;
            }
            if rt_eq(path, "/api/load") {
                var mid: u8[>..] = [];
                if !rt_json_find_str(body, "model", mid) || mid.len == 0 {
                    rt_send_resp(cfd, 400, "application/json", "", "{\"error\":\"Missing model\"}");
                } else if rt_stream_is_busy() != 0 {
                    rt_send_resp(cfd, 409, "application/json", "", "{\"error\":\"Request in flight\"}");
                } else if rt_ensure_loaded(st, mid) {
                    var ok: u8[>..] = [];
                    format(ok, "{\"loaded\":\""); rt_json_esc(ok, st.loaded_model); format(ok, "\"}");
                    rt_send_resp(cfd, 200, "application/json", "", ok);
                } else {
                    rt_send_resp(cfd, 500, "application/json", "", "{\"error\":\"Failed to load model\"}");
                }
                rt_close_fd(cfd);
                continue;
            }
            if rt_eq(path, "/api/browse") {
                rt_handle_browse(cfd, body);
                rt_close_fd(cfd);
                continue;
            }
            if rt_eq(path, "/v1/chat/completions") || rt_eq(path, "/chat/completions") {
                if rt_stream_is_busy() != 0 {
                    rt_send_resp(cfd, 409, "application/json", "", "{\"error\":{\"message\":\"Another request is currently in flight\"}}");
                    rt_close_fd(cfd);
                    continue;
                }
                var mid: u8[>..] = [];
                if !rt_json_find_str(body, "model", mid) || mid.len == 0 {
                    rt_copy_str(mid, st.default_model);
                }
                if !rt_ensure_loaded(st, mid) {
                    rt_send_resp(cfd, 502, "application/json", "", "{\"error\":{\"message\":\"Failed to load requested model\"}}");
                    rt_close_fd(cfd);
                    continue;
                }
                var pprev: u8[>..] = [];
                let _ = rt_json_find_str(body, "content", pprev);
                let is_str: i64 = if ui_contains_ci(body, body.len, "\"stream\":true") >= 0
                                  || ui_contains_ci(body, body.len, "\"stream\": true") >= 0 { 1 } else { 0 };
                if rt_stream_start(cfd, st.worker_port, body, st.loaded_model, pprev, is_str) == 0 {
                    rt_send_resp(cfd, 500, "application/json", "", "{\"error\":{\"message\":\"Failed to start stream worker\"}}");
                    rt_close_fd(cfd);
                }
                continue;
            }
        }

        rt_send_resp(cfd, 404, "application/json", "", "{\"error\":{\"message\":\"Not found\"}}");
        rt_close_fd(cfd);
    }

    print("llama.goose --router: shutting down");
    rt_stop_worker(st, "shutdown");
    rt_close_fd(srv_fd);
}
