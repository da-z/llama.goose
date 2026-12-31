// llama.goose: Standardized community benchmark runner (`llama-goose bench [--community]`).
// Probes CPU/RAM/GPU hardware, runs deterministic prefill + decode workloads via self-exec,
// and emits a Markdown table + copy-pasteable `COMMUNITY ROW:` JSON for GitHub submissions.

import std;
import router_sys;
import file_io;

fn bc_push_arg(dst: u8[>..]&, s: const u8[:]) {
    for i in 0..s.len { dst.push(s[i]); }
    dst.push(0);
}

fn bc_push_json_esc(dst: u8[>..]&, s: const u8[:]) {
    dst.push(34);
    for i in 0..s.len {
        let c = s[i];
        if c == 34 { dst.push(92); dst.push(34); }
        else if c == 92 { dst.push(92); dst.push(92); }
        else if c == 10 { dst.push(92); dst.push(110); }
        else if c == 13 { dst.push(92); dst.push(114); }
        else if c == 9 { dst.push(92); dst.push(116); }
        else if c >= 32 { dst.push(c); }
    }
    dst.push(34);
}

fn bc_find_substr(hay: const u8[:], start: i64, needle: const u8[:]) -> i64 {
    if needle.len == 0 || start < 0 || start + needle.len > hay.len { return -1; }
    let lim = hay.len - needle.len + 1;
    for i in start..lim {
        var ok = true;
        for j in 0..needle.len {
            if hay[i + j] != needle[j] { ok = false; break; }
        }
        if ok { return i; }
    }
    return -1;
}

fn bc_parse_f64_at(s: const u8[:], pos0: i64) -> f64, i64 {
    var p = pos0;
    while p < s.len && (s[p] == 32 || s[p] == 9) { p = p + 1; }
    var neg = false;
    if p < s.len && s[p] == 45 { neg = true; p = p + 1; }
    var v: f64 = 0.0;
    var has_dig = false;
    while p < s.len && s[p] >= 48 && s[p] <= 57 {
        v = v * 10.0 + ((s[p] - 48) as f64);
        has_dig = true;
        p = p + 1;
    }
    if p < s.len && s[p] == 46 {
        p = p + 1;
        var scale: f64 = 0.1;
        while p < s.len && s[p] >= 48 && s[p] <= 57 {
            v = v + ((s[p] - 48) as f64) * scale;
            scale = scale * 0.1;
            has_dig = true;
            p = p + 1;
        }
    }
    if !has_dig { return 0.0, pos0; }
    return (if neg { -v } else { v }), p;
}

fn bc_parse_toks_before(s: const u8[:], tok_pos: i64) -> f64 {
    if tok_pos <= 0 { return 0.0; }
    var p = tok_pos - 1;
    while p > 0 && s[p] == 32 { p = p - 1; }
    var start = p;
    while start > 0 && ((s[start - 1] >= 48 && s[start - 1] <= 57) || s[start - 1] == 46) {
        start = start - 1;
    }
    let v, _ = bc_parse_f64_at(s, start);
    return v;
}

fn bc_basename(path: const u8[:], out: u8[>..]&) {
    out.resize(0, 0);
    var last_slash: i64 = -1;
    for i in 0..path.len {
        if path[i] == 47 || path[i] == 92 { last_slash = i; }
    }
    for i in (last_slash + 1)..path.len { out.push(path[i]); }
}

fn bc_split_csv_field(csv: const u8[:], field_idx: i64, out: u8[>..]&) {
    out.resize(0, 0);
    var cur: i64 = 0;
    var i: i64 = 0;
    while i < csv.len && cur < field_idx {
        if csv[i] == 44 { cur = cur + 1; }
        i = i + 1;
    }
    while i < csv.len && (csv[i] == 32 || csv[i] == 9) { i = i + 1; }
    while i < csv.len && csv[i] != 44 && csv[i] != 10 && csv[i] != 13 {
        out.push(csv[i]);
        i = i + 1;
    }
    while out.len > 0 && (out[out.len - 1] == 32 || out[out.len - 1] == 9) {
        out.resize(out.len - 1, 0);
    }
}

fn run_bench_cmd(
    model_path: const u8[:], use_cpu: bool, has_dflash: bool, dflash_path: const u8[:],
    use_mtp: bool, route_prior: f32, max_seq_arg: i64, n_gen_in: i64, community: bool
) {
    if model_path.len == 0 {
        print("usage: llama-goose bench [--community] --model <path> [--cpu] [--mtp | --dflash <path>] [--route-prior <f>] [--max-seq <N>] [--n-gen <N>]");
        return;
    }
    let n_gen = if n_gen_in > 0 { n_gen_in } else { 128 };

    // 1. Probe hardware (CPU, RAM, GPU)
    var hw_nums: i64[4] = [0; 4];
    var cpu_buf: u8[256] = [0; 256];
    let cpu_len = rt_read_host_hw(hw_nums, cpu_buf);
    var cpu_name: u8[>..] = [];
    for i in 0..cpu_len { cpu_name.push(cpu_buf[i]); }
    let cpu_threads = if hw_nums[2] > 0 { hw_nums[2] } else { 1 };
    let ram_gib = (hw_nums[1] + 5) / 10;

    var gpu_csv_buf: u8[512] = [0; 512];
    let gpu_csv_len = rt_poll_gpu_csv(gpu_csv_buf);
    var gpu_name: u8[>..] = [];
    var gpu_vram_gib: i64 = 0;
    var gpu_pwr_w: i64 = 0;
    var pcie_gen: i64 = 0;
    var pcie_width: i64 = 0;
    if gpu_csv_len > 0 {
        let csv = gpu_csv_buf[0..gpu_csv_len];
        var f0: u8[>..] = [];
        bc_split_csv_field(csv, 0, f0);
        for i in 0..f0.len { gpu_name.push(f0[i]); }
        var fv: u8[>..] = []; bc_split_csv_field(csv, 2, fv);
        let vmib, _ = bc_parse_f64_at(fv, 0);
        gpu_vram_gib = ((vmib + 512.0) / 1024.0) as i64;
        var fp: u8[>..] = []; bc_split_csv_field(csv, 6, fp);
        let pw, _ = bc_parse_f64_at(fp, 0);
        gpu_pwr_w = (pw + 0.5) as i64;
        var fg: u8[>..] = []; bc_split_csv_field(csv, 8, fg);
        let pg, _ = bc_parse_f64_at(fg, 0);
        pcie_gen = pg as i64;
        var fw: u8[>..] = []; bc_split_csv_field(csv, 10, fw);
        let pwi, _ = bc_parse_f64_at(fw, 0);
        pcie_width = pwi as i64;
    }

    var date_buf: u8[16] = [0; 16];
    let date_len = rt_now_ymd(date_buf);
    var date_str: u8[>..] = [];
    for i in 0..date_len { date_str.push(date_buf[i]); }

    // 2. Build deterministic community prompt (~480 tokens) and invoke self-exec
    var prompt: u8[>..] = [];
    for _ in 0..24 {
        format(prompt, "Modern systems languages combine predictable memory layout, SIMD vectorization, and zero-overhead abstractions for high-throughput numerical computing. ");
    }
    format(prompt, "Write a concise Python implementation of quicksort and explain its average-case time complexity.");

    var args: u8[>..] = [];
    bc_push_arg(args, "--model");
    bc_push_arg(args, model_path);
    if use_cpu { bc_push_arg(args, "--cpu"); }
    if has_dflash {
        bc_push_arg(args, "--dflash");
        bc_push_arg(args, dflash_path);
    }
    if use_mtp { bc_push_arg(args, "--mtp"); }
    if route_prior > 0.0 {
        var rp_s: u8[>..] = [];
        format(rp_s, route_prior);
        bc_push_arg(args, "--route-prior");
        bc_push_arg(args, rp_s);
    }
    if max_seq_arg > 0 {
        var ms_s: u8[>..] = [];
        format(ms_s, max_seq_arg);
        bc_push_arg(args, "--max-seq");
        bc_push_arg(args, ms_s);
    }
    var ng_s: u8[>..] = [];
    format(ng_s, n_gen);
    bc_push_arg(args, "--n-gen");
    bc_push_arg(args, ng_s);
    bc_push_arg(args, "--prompt");
    bc_push_arg(args, prompt);

    var out_buf: u8[>..] = [];
    out_buf.resize(262144, 0);
    let got = rt_run_self_capture(args, out_buf);
    if got <= 0 {
        print("llama-goose bench: benchmark run failed");
        return;
    }
    let out = out_buf[0..got];

    // 3. Parse Prefill (tok/s, TTFT ms) and Decode (tok/s) from engine output
    var prefill_tps: f64 = 0.0;
    var ttft_ms: f64 = 0.0;
    var decode_tps: f64 = 0.0;
    var prompt_toks: i64 = 0;

    let pf_pos = bc_find_substr(out, 0, "Prefill (");
    if pf_pos >= 0 {
        let pt, _ = bc_parse_f64_at(out, pf_pos + 9);
        prompt_toks = pt as i64;
        let ptok_pos = bc_find_substr(out, pf_pos, " tok/s");
        if ptok_pos > pf_pos && ptok_pos < pf_pos + 160 {
            prefill_tps = bc_parse_toks_before(out, ptok_pos);
        }
        let tt_pos = bc_find_substr(out, pf_pos, "TTFT=");
        if tt_pos > pf_pos && tt_pos < pf_pos + 220 {
            let tv, _ = bc_parse_f64_at(out, tt_pos + 5);
            ttft_ms = tv;
        } else {
            let col_pos = bc_find_substr(out, pf_pos, "):");
            if col_pos > pf_pos && col_pos < pf_pos + 80 {
                let tv, _ = bc_parse_f64_at(out, col_pos + 2);
                ttft_ms = tv;
            }
        }
        if ttft_ms <= 0.0 && prefill_tps > 0.0 && prompt_toks > 0 {
            ttft_ms = (prompt_toks as f64) * 1000.0 / prefill_tps;
        }
    }
    // Find the last Decode line ("GPU Speculative Decode", "GPU Decode", "CPU Decode")
    var dec_pos = bc_find_substr(out, 0, "Decode (");
    var next_dec = if dec_pos >= 0 { bc_find_substr(out, dec_pos + 8, "Decode (") } else { -1 };
    while next_dec >= 0 {
        dec_pos = next_dec;
        next_dec = bc_find_substr(out, dec_pos + 8, "Decode (");
    }
    if dec_pos >= 0 {
        let dtok_pos = bc_find_substr(out, dec_pos, " tok/s");
        if dtok_pos > dec_pos && dtok_pos < dec_pos + 260 {
            decode_tps = bc_parse_toks_before(out, dtok_pos);
        }
    }

    var model_name: u8[>..] = [];
    bc_basename(model_path, model_name);
    let backend: const u8[:] = if use_cpu { "CPU" } else if goose_is_apple() != 0 { "Metal" } else { "Vulkan 1.4" };
    let os_name: const u8[:] = if goose_is_apple() != 0 { "macOS" } else { "Linux" };

    // 4. Emit clean Markdown table + hardware + COMMUNITY ROW JSON
    var hdr: u8[>..] = [];
    format(hdr, "llama-goose bench  v0.1.0  model ", model_name, "  backend ", backend);
    print(hdr);
    print("");
    print("| test    |      t/s |   ttft ms |");
    print("| ------- | -------: | --------: |");
    var r1: u8[>..] = [];
    format(r1, "| prefill | "); format_flt(r1, prefill_tps, 1); format(r1, " | "); format_flt(r1, ttft_ms, 1); format(r1, " |");
    print(r1);
    var r2: u8[>..] = [];
    format(r2, "| decode  | "); format_flt(r2, decode_tps, 1); format(r2, " |         - |");
    print(r2);
    print("");
    var hw1: u8[>..] = [];
    format(hw1, "hardware\n  CPU   ", cpu_name, " (", cpu_threads, " threads)\n  RAM   ", ram_gib, " GiB");
    if gpu_name.len > 0 {
        format(hw1, "\n  GPU   ", gpu_name, " (", gpu_vram_gib, " GiB, ", gpu_pwr_w, " W, PCIe ", pcie_gen, ".0 x", pcie_width, ")");
    }
    print(hw1);

    if community {
        print("");
        print("COMMUNITY ROW:");
        var js: u8[>..] = [];
        format(js, "{\n  \"submitter\": \"local\",\n  \"date\": ");
        bc_push_json_esc(js, date_str);
        format(js, ",\n  \"engine\": \"llama.goose\",\n  \"engine_version\": \"0.1.0\",\n  \"preset\": \"community-1\",\n  \"model\": ");
        bc_push_json_esc(js, model_name);
        format(js, ",\n  \"backend\": ");
        bc_push_json_esc(js, backend);
        format(js, ",\n  \"os\": ");
        bc_push_json_esc(js, os_name);
        format(js, ",\n  \"cpu\": ");
        bc_push_json_esc(js, cpu_name);
        format(js, ",\n  \"threads\": ", cpu_threads, ",\n  \"ram_gib\": ", ram_gib);
        if gpu_name.len > 0 {
            format(js, ",\n  \"gpu\": { \"name\": ");
            bc_push_json_esc(js, gpu_name);
            format(js, ", \"vram_gib\": ", gpu_vram_gib, ", \"power_w\": ", gpu_pwr_w, ", \"pcie\": \"", pcie_gen, ".0 x", pcie_width, "\" }");
        }
        format(js, ",\n  \"prompt_tokens\": ", prompt_toks, ",\n  \"gen_tokens\": ", n_gen);
        format(js, ",\n  \"prefill_tps\": "); format_flt(js, prefill_tps, 1);
        format(js, ",\n  \"ttft_ms\": "); format_flt(js, ttft_ms, 1);
        format(js, ",\n  \"decode_tps\": "); format_flt(js, decode_tps, 1);
        format(js, "\n}");
        print(js);
    }
}
