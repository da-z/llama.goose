// llama.goose Self-Contained Web UI Server (Embedded Assets + honk@v0.4.1 + Inertia.js v3).
//
// All UI templates, CSS, JS, mascot PNGs, and OFL Geist fonts are compiled directly into the
// `llama-goose` binary via `embed_file(...)` so `llama-goose --ui` requires zero external UI files.
// Passing `--root <dir>` optionally overrides embedded assets from disk for frontend development.

import std;
import honk from "da-z/honk@v0.4.1";
import file_io;

const UI_INERTIA_VERSION: u8[:] = "llama-goose-ui-v2";

let UI_TPL_APP    = embed_file("../ui/templates/app.html");
let UI_ASSET_CSS  = embed_file("../ui/static/app.css");
let UI_ASSET_JS   = embed_file("../ui/static/app.js");
let UI_ASSET_LOGO = embed_file("../ui/static/logo.png");
let UI_ASSET_FAV  = embed_file("../ui/static/favicon.png");
let UI_ASSET_SVG  = embed_file("../ui/static/favicon.svg");
let UI_FONT_SANS  = embed_file("../ui/static/fonts/geist-latin-wght.woff2");
let UI_FONT_MONO  = embed_file("../ui/static/fonts/geist-mono-latin-wght.woff2");

fn ui_str_eq(a: const u8[:], b: const u8[:]) -> bool {
    if a.len != b.len { return false; }
    for i in 0..a.len { if a[i] != b[i] { return false; } }
    return true;
}

fn ui_skip_ws(raw: const u8[:], p: i64) -> i64 {
    var i = p;
    while i < raw.len {
        let c = raw[i];
        if c == 32 || c == 9 || c == 10 || c == 13 { i = i + 1; } else { break; }
    }
    return i;
}

fn ui_skip_json_str(raw: const u8[:], p: i64) -> i64 {
    if p >= raw.len || raw[p] != 34 { return -1; }
    var i = p + 1;
    while i < raw.len {
        if raw[i] == 92 { i = i + 2; }
        else if raw[i] == 34 { return i + 1; }
        else { i = i + 1; }
    }
    return -1;
}

fn ui_skip_json_val(raw: const u8[:], p: i64) -> i64 {
    var i = ui_skip_ws(raw, p);
    if i >= raw.len { return -1; }
    if raw[i] == 34 { return ui_skip_json_str(raw, i); }
    if raw[i] == 123 || raw[i] == 91 {
        let open_c = raw[i];
        let close_c: u8 = if open_c == 123 { 125 } else { 93 };
        var depth: i64 = 1;
        i = i + 1;
        while i < raw.len && depth > 0 {
            if raw[i] == 34 {
                i = ui_skip_json_str(raw, i);
                if i < 0 { return -1; }
            } else {
                if raw[i] == open_c { depth = depth + 1; }
                else if raw[i] == close_c { depth = depth - 1; }
                i = i + 1;
            }
        }
        return if depth == 0 { i } else { -1 };
    }
    let s0 = i;
    while i < raw.len && raw[i] != 44 && raw[i] != 125 && raw[i] != 93 && raw[i] != 32 && raw[i] != 10 && raw[i] != 13 {
        i = i + 1;
    }
    return if i > s0 { i } else { -1 };
}

fn ui_json_field(raw: const u8[:], target_key: const u8[:], fallback: const u8[:], out: u8[>..]&) {
    out.resize(0, 0);
    var p = ui_skip_ws(raw, 0);
    if p < raw.len && raw[p] == 123 {
        p = p + 1;
        while p < raw.len {
            p = ui_skip_ws(raw, p);
            if p >= raw.len || raw[p] == 125 { break; }
            if raw[p] == 44 { p = p + 1; continue; }
            if raw[p] != 34 { break; }
            let kstart = p + 1;
            let kend_after = ui_skip_json_str(raw, p);
            if kend_after < 0 { break; }
            let kend = kend_after - 1;
            p = ui_skip_ws(raw, kend_after);
            if p >= raw.len || raw[p] != 58 { break; }
            let vstart = ui_skip_ws(raw, p + 1);
            let vend = ui_skip_json_val(raw, vstart);
            if vend <= vstart { break; }
            if (kend - kstart) == target_key.len {
                var match_k = true;
                for i in 0..target_key.len {
                    if raw[kstart + i] != target_key[i] { match_k = false; break; }
                }
                if match_k {
                    for i in vstart..vend { out.push(raw[i]); }
                    return;
                }
            }
            p = vend;
        }
    }
    for i in 0..fallback.len { out.push(fallback[i]); }
}

fn ui_append_prop(props: u8[>..]&, has_any: bool&, key: const u8[:], val_json: const u8[:]) {
    if has_any { props.push(44); }
    props.push(34);
    for i in 0..key.len { props.push(key[i]); }
    props.push(34);
    props.push(58);
    for i in 0..val_json.len { props.push(val_json[i]); }
    has_any = true;
}

fn ui_send_embedded(cx: Cx&, mime: const u8[:], data: const u8[:], cache_hdr: const u8[:]) {
    cx.set_header("Cache-Control", cache_hdr);
    honk_fast_write_resp(cx.fast_out, 200, mime, data, cx.keep_alive, cx.sec_headers, cx.resp_hdrs);
}

fn ui_render_page(
    cx: Cx&, env: const MjEnv&, state_path: const u8[:],
    component: const u8[:], include_requests: bool, include_logs: bool
) {
    var raw: u8[>..] = [];
    let _ = read_file(state_path, raw);

    var val_tel: u8[>..] = [];
    var val_models: u8[>..] = [];
    var val_hw: u8[>..] = [];
    var val_reqs: u8[>..] = [];
    var val_logs: u8[>..] = [];
    var val_flash: u8[>..] = [];

    var props: u8[>..] = [];
    props.push(123);
    var has_any = false;

    if cx.inertia_wants_prop(component, "telemetry") {
        ui_json_field(raw, "telemetry", "{}", val_tel);
        ui_append_prop(props, has_any, "telemetry", val_tel);
    }
    if cx.inertia_wants_prop(component, "models") {
        ui_json_field(raw, "models", "[]", val_models);
        ui_append_prop(props, has_any, "models", val_models);
    }
    if cx.inertia_wants_prop(component, "hardware") && (!cx.inertia_skip_once_prop("hardware") || cx.inertia_is_partial(component)) {
        ui_json_field(raw, "hardware", "{}", val_hw);
        ui_append_prop(props, has_any, "hardware", val_hw);
    }
    if include_requests && cx.inertia_wants_prop(component, "requests") {
        ui_json_field(raw, "requests", "[]", val_reqs);
        ui_append_prop(props, has_any, "requests", val_reqs);
    }
    if include_logs && cx.inertia_wants_prop(component, "logs") {
        ui_json_field(raw, "logs", "[]", val_logs);
        ui_append_prop(props, has_any, "logs", val_logs);
    }
    props.push(125);

    ui_json_field(raw, "flash", "{}", val_flash);
    var opts = InertiaV3Opts {
        flash_json: [], clear_history: false, encrypt_history: false, preserve_fragment: false,
        deferred_props_json: [], merge_props_json: [], prepend_props_json: [],
        deep_merge_props_json: [], match_props_on_json: [], once_props_json: [], scroll_props_json: []
    };
    for i in 0..val_flash.len { opts.flash_json.push(val_flash[i]); }
    format(opts.once_props_json, "{\"hardware\":{\"prop\":\"hardware\"}}");

    cx.inertia_render_v3(env, "app.html", component, props, opts);
}

fn ui_hex_val(c: u8) -> i64 {
    if c >= 48 && c <= 57 { return (c - 48) as i64; }
    if c >= 65 && c <= 70 { return (c - 55) as i64; }
    if c >= 97 && c <= 102 { return (c - 87) as i64; }
    return -1;
}

fn ui_url_decode(src: const u8[:], dst: u8[>..]&) {
    dst.resize(0, 0);
    var i: i64 = 0;
    while i < src.len {
        let c = src[i];
        if c == 37 && i + 2 < src.len {
            let h1 = ui_hex_val(src[i + 1]);
            let h2 = ui_hex_val(src[i + 2]);
            if h1 >= 0 && h2 >= 0 {
                dst.push(((h1 << 4) | h2) as u8);
                i = i + 3;
                continue;
            }
        } else if c == 43 {
            dst.push(32);
            i = i + 1;
            continue;
        }
        dst.push(c);
        i = i + 1;
    }
}

fn ui_to_lower(c: u8) -> u8 {
    if c >= 65 && c <= 90 { return c + 32; }
    return c;
}

fn ui_contains_ci(hay: const u8[:], hay_len: i64, needle: const u8[:]) -> i64 {
    if needle.len == 0 || hay_len < needle.len { return -1; }
    let lim = hay_len - needle.len;
    var i: i64 = 0;
    while i <= lim {
        var ok = true;
        for j in 0..needle.len {
            if ui_to_lower(hay[i + j]) != ui_to_lower(needle[j]) { ok = false; break; }
        }
        if ok { return i; }
        i = i + 1;
    }
    return -1;
}

fn ui_push_html_attr(out: u8[>..]&, s: const u8[:], slen: i64) {
    for i in 0..slen {
        let c = s[i];
        if c == 34 { format(out, "&quot;"); }
        else if c == 38 { format(out, "&amp;"); }
        else if c == 60 { format(out, "&lt;"); }
        else if c == 62 { format(out, "&gt;"); }
        else { out.push(c); }
    }
}

fn ui_handle_proxy(cx: Cx&) {
    var raw_url: u8[>..] = [];
    if !cx.query("url", raw_url) || raw_url.len == 0 {
        cx.set_header("X-Frame-Options", "SAMEORIGIN");
        honk_fast_write_resp(cx.fast_out, 400, "text/plain; charset=utf-8", "Missing url parameter", cx.keep_alive, false, cx.resp_hdrs);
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
    cx.set_header("X-Frame-Options", "SAMEORIGIN");
    cx.set_header("Cache-Control", "no-store");
    if blen < 0 {
        var emsg: u8[>..] = [];
        if blen == -2 {
            format(emsg, "<!doctype html><meta charset=utf-8><body style=\"font:14px system-ui;background:#111;color:#eee;padding:24px\">Blocked non-public URL.</body>");
            honk_fast_write_resp(cx.fast_out, 403, "text/html; charset=utf-8", emsg, cx.keep_alive, false, cx.resp_hdrs);
        } else {
            format(emsg, "<!doctype html><meta charset=utf-8><body style=\"font:14px system-ui;background:#111;color:#eee;padding:24px\">Could not load page.</body>");
            honk_fast_write_resp(cx.fast_out, 502, "text/html; charset=utf-8", emsg, cx.keep_alive, false, cx.resp_hdrs);
        }
        return;
    }

    var mime_len: i64 = 0;
    while mime_len < mime_buf.len && mime_buf[mime_len] != 0 { mime_len = mime_len + 1; }
    var mime: u8[>..] = [];
    if mime_len > 0 {
        for i in 0..mime_len { mime.push(mime_buf[i]); }
    } else {
        format(mime, "text/html; charset=utf-8");
    }

    var furl_len: i64 = 0;
    while furl_len < furl_buf.len && furl_buf[furl_len] != 0 { furl_len = furl_len + 1; }
    if furl_len == 0 {
        for i in 0..url.len {
            if i < furl_buf.len { furl_buf[i] = url[i]; }
        }
        furl_len = if url.len < furl_buf.len { url.len } else { furl_buf.len };
    }

    let is_html = ui_contains_ci(mime, mime.len, "text/html") >= 0
               || ui_contains_ci(mime, mime.len, "application/xhtml") >= 0;
    if !is_html {
        honk_fast_write_resp(cx.fast_out, 200, mime, body[0..blen], cx.keep_alive, false, cx.resp_hdrs);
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
    out.resize(0, 0);
    for i in 0..ins { out.push(body[i]); }
    for i in 0..inject.len { out.push(inject[i]); }
    for i in ins..blen { out.push(body[i]); }

    honk_fast_write_resp(cx.fast_out, 200, mime, out, cx.keep_alive, false, cx.resp_hdrs);
}

fn ui_handle(cx: Cx&, env: const MjEnv&, state_path: const u8[:], static_dir: const u8[:], bundled: bool) {
    cx.security_headers() { cx =>
        cx.wrap_inertia(UI_INERTIA_VERSION) { cx =>
            cx.routes() { cx =>
                cx.get("/api/proxy") {
                    ui_handle_proxy(cx);
                };
                cx.get("/ui/health") {
                    if bundled {
                        cx.json(200, "{\"status\":\"ok\",\"engine\":\"honk-v0.4.1\",\"protocol\":\"inertia-v3\",\"bundled\":true}");
                    } else {
                        cx.json(200, "{\"status\":\"ok\",\"engine\":\"honk-v0.4.1\",\"protocol\":\"inertia-v3\",\"bundled\":false}");
                    }
                };
                cx.get("/") {
                    ui_render_page(cx, env, state_path, "Chat", false, false);
                };
                cx.get("/chat") {
                    ui_render_page(cx, env, state_path, "Chat", false, false);
                };
                cx.get("/console") {
                    ui_render_page(cx, env, state_path, "Console", true, true);
                };
                cx.get("/requests") {
                    ui_render_page(cx, env, state_path, "Requests", true, false);
                };
                cx.get("/assets/fonts/:file") {
                    var fname: u8[>..] = [];
                    if cx.param("file", fname) {
                        if !bundled && static_dir.len > 0 {
                            var rel: u8[>..] = [];
                            format(rel, "fonts/", fname);
                            cx.set_header("Cache-Control", "public, max-age=86400");
                            cx.send_static(static_dir, rel);
                        } else if ui_str_eq(fname, "geist-latin-wght.woff2") {
                            ui_send_embedded(cx, "font/woff2", UI_FONT_SANS, "public, max-age=86400");
                        } else if ui_str_eq(fname, "geist-mono-latin-wght.woff2") {
                            ui_send_embedded(cx, "font/woff2", UI_FONT_MONO, "public, max-age=86400");
                        } else {
                            cx.fail(404, "Not found");
                        }
                    } else {
                        cx.fail(404, "Not found");
                    }
                };
                cx.get("/assets/:file") {
                    var fname: u8[>..] = [];
                    if cx.param("file", fname) {
                        if !bundled && static_dir.len > 0 {
                            cx.set_header("Cache-Control", "no-cache");
                            cx.send_static(static_dir, fname);
                        } else if ui_str_eq(fname, "app.css") {
                            ui_send_embedded(cx, "text/css; charset=utf-8", UI_ASSET_CSS, "no-cache");
                        } else if ui_str_eq(fname, "app.js") {
                            ui_send_embedded(cx, "application/javascript; charset=utf-8", UI_ASSET_JS, "no-cache");
                        } else if ui_str_eq(fname, "logo.png") {
                            ui_send_embedded(cx, "image/png", UI_ASSET_LOGO, "public, max-age=86400");
                        } else if ui_str_eq(fname, "favicon.png") {
                            ui_send_embedded(cx, "image/png", UI_ASSET_FAV, "public, max-age=86400");
                        } else if ui_str_eq(fname, "favicon.svg") {
                            ui_send_embedded(cx, "image/svg+xml", UI_ASSET_SVG, "public, max-age=86400");
                        } else {
                            cx.fail(404, "Not found");
                        }
                    } else {
                        cx.fail(404, "Not found");
                    }
                };
            };
        };
    };
}

fn run_ui_server(port: i64, state_path: const u8[:], ui_root: const u8[:]) {
    var env = MjEnv { templates: [] };
    var static_dir: u8[>..] = [];
    var bundled = true;

    if ui_root.len > 0 {
        var tpl_path: u8[>..] = [];
        format(tpl_path, ui_root, "/templates/app.html");
        var tpl: u8[>..] = [];
        if read_file(tpl_path, tpl) {
            env.add_template("app.html", tpl);
            format(static_dir, ui_root, "/static");
            bundled = false;
        } else {
            env.add_template("app.html", UI_TPL_APP);
        }
    } else {
        env.add_template("app.html", UI_TPL_APP);
    }

    var banner: u8[>..] = [];
    if bundled {
        format(banner, "llama.goose --ui [bundled, honk@v0.4.1 + Inertia.js v3]: listening on http://127.0.0.1:", port);
    } else {
        format(banner, "llama.goose --ui [disk override, honk@v0.4.1 + Inertia.js v3]: listening on http://127.0.0.1:", port);
    }
    print(banner);

    serve(Config { port: port, security_headers: true, .. }) { cx =>
        ui_handle(cx, env, state_path, static_dir, bundled);
    };
}
