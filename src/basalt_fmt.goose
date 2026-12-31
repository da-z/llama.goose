// llama.goose: Pure-Goose `.basalt` v2/v3 Model Container Parser ("BASALTMF").
//
// Parses Basalt's 64 KiB header, 2 MiB-aligned section table (up to 511 sections),
// `experts.layout` (v6 NVFP4), `dense.index` (v3), and `meta` JSON tensor descriptors
// (`dense_i8`, `head_i8`, `hc_fp8`, `dflash2`, `gguf_kv`) directly via POSIX pread().

import std;
import file_io;
import gguf;

struct BasaltSection {
    name_off: i64, // offset into hdr[64..65536]
    name_len: i64,
    offset: i64,
    bytes: i64,
    part: i64,
}

struct BasaltExpertLayer {
    layer: i64,
    gu_type: i64,
    d_type: i64,
    offset: i64,
    blob_bytes: i64,
}

root struct BasaltFile {
    version: i64,
    n_sections: i64,
    file_bytes: i64,
    part: i64,
    extra_parts: i64,
    hdr: u8[>..],
    sections: BasaltSection[>..],
    exp_layers: BasaltExpertLayer[>..],
    n_expert: i64,
    meta_raw: u8[>..],
}

fn basalt_is_magic(buf: const u8[:]) -> bool {
    if buf.len < 8 { return false; }
    return buf[0] == 66 && buf[1] == 65 && buf[2] == 83 && buf[3] == 65
        && buf[4] == 76 && buf[5] == 84 && buf[6] == 77 && buf[7] == 70; // "BASALTMF"
}

fn basalt_sec_eq(bf: const BasaltFile&, sec_idx: i64, name: const u8[:]) -> bool {
    let s = bf.sections[sec_idx];
    if s.name_len != name.len { return false; }
    for i in 0..name.len {
        if bf.hdr[s.name_off + i] != name[i] { return false; }
    }
    return true;
}

fn basalt_find_section(bf: const BasaltFile&, name: const u8[:]) -> i64 {
    for i in 0..bf.sections.len {
        if basalt_sec_eq(bf, i, name) { return i; }
    }
    return -1;
}

fn basalt_parse_i64_span(buf: const u8[:], p: i64, end: i64, out_next: i64&) -> i64 {
    var i = p;
    while i < end && (buf[i] == 32 || buf[i] == 9) { i = i + 1; }
    var neg = false;
    if i < end && buf[i] == 45 { neg = true; i = i + 1; }
    var v: i64 = 0;
    while i < end && buf[i] >= 48 && buf[i] <= 57 {
        v = v * 10 + ((buf[i] - 48) as i64);
        i = i + 1;
    }
    out_next = i;
    return if neg { -v } else { v };
}

// Parse the 64 KiB `.basalt` header + `experts.layout` + `meta` JSON section via pread().
fn basalt_open_parse(fd: i64, bf: BasaltFile&) -> bool {
    bf.hdr.resize(65536, 0);
    let got = goose_file_pread(fd, 0, bf.hdr);
    if got < 64 || !basalt_is_magic(bf.hdr) { return false; }

    bf.version     = rd_u32(bf.hdr, 8);
    bf.n_sections  = rd_u32(bf.hdr, 12);
    bf.file_bytes  = rd_u64(bf.hdr, 16);
    bf.part        = bf.hdr[24] as i64;
    bf.extra_parts = bf.hdr[25] as i64;
    if (bf.version != 2 && bf.version != 3) || bf.n_sections <= 0 || bf.n_sections > 511 {
        return false;
    }

    bf.sections.resize(0, BasaltSection { name_off: 0, name_len: 0, offset: 0, bytes: 0, part: 0 });
    for i in 0..bf.n_sections {
        let base = 64 + i * 128;
        var nlen: i64 = 0;
        while nlen < 64 && bf.hdr[base + nlen] != 0 { nlen = nlen + 1; }
        let off = rd_u64(bf.hdr, base + 64);
        let sz  = rd_u64(bf.hdr, base + 72);
        let prt = bf.hdr[base + 112] as i64;
        bf.sections.push(BasaltSection {
            name_off: base, name_len: nlen, offset: off, bytes: sz, part: prt
        });
    }

    // Parse experts.layout if present
    bf.exp_layers.resize(0, BasaltExpertLayer { layer: 0, gu_type: 0, d_type: 0, offset: 0, blob_bytes: 0 });
    bf.n_expert = 256;
    let si_exp = basalt_find_section(bf, "experts.layout");
    if si_exp >= 0 {
        let s = bf.sections[si_exp];
        var txt: u8[>..] = [];
        txt.resize(s.bytes, 0);
        let _ = goose_file_pread(fd, s.offset, txt);
        var p: i64 = 0;
        while p < txt.len {
            var le = p;
            while le < txt.len && txt[le] != 10 { le = le + 1; }
            if le > p && txt[p] != 35 {
                var nx: i64 = p;
                let lyr  = basalt_parse_i64_span(txt, nx, le, nx);
                let gut  = basalt_parse_i64_span(txt, nx, le, nx);
                let dt   = basalt_parse_i64_span(txt, nx, le, nx);
                let off  = basalt_parse_i64_span(txt, nx, le, nx);
                let bsz  = basalt_parse_i64_span(txt, nx, le, nx);
                bf.exp_layers.push(BasaltExpertLayer {
                    layer: lyr, gu_type: gut, d_type: dt, offset: off, blob_bytes: bsz
                });
            }
            p = le + 1;
        }
    }

    // Load meta JSON section (usually ~8-12 MB)
    let si_meta = basalt_find_section(bf, "meta");
    if si_meta >= 0 {
        let s = bf.sections[si_meta];
        bf.meta_raw.resize(s.bytes, 0);
        let _ = goose_file_pread(fd, s.offset, bf.meta_raw);
    }
    return true;
}

fn basalt_print_summary(bf: const BasaltFile&, path: const u8[:]) {
    var msg: u8[>..] = [];
    format(msg, "llama.goose [basalt v", bf.version, "]: ", path, " (", bf.n_sections, " sections, ",
        bf.exp_layers.len, " expert layers, ", (bf.file_bytes / (1024 * 1024)), " MiB)");
    print(msg);
    for i in 0..bf.sections.len {
        let s = bf.sections[i];
        var sname: u8[>..] = [];
        for j in 0..s.name_len { sname.push(bf.hdr[s.name_off + j]); }
        var line: u8[>..] = [];
        format(line, "  [", i, "] ", sname, " off=", s.offset, " bytes=", s.bytes);
        print(line);
    }
}

fn basalt_is_inkling2(model_path: const u8[:]) -> bool {
    let fd = goose_file_open(model_path);
    if fd < 0 { return false; }
    var bf = BasaltFile {
        version: 0, n_sections: 0, file_bytes: 0, part: 0, extra_parts: 0,
        hdr: [], sections: [], exp_layers: [], n_expert: 256, meta_raw: []
    };
    let ok = basalt_open_parse(fd, bf);
    goose_file_close(fd);
    if !ok || bf.meta_raw.len < 16 { return false; }
    // Look for "inkling2" within the first 2 KiB of meta JSON
    let lim = if bf.meta_raw.len < 2048 { bf.meta_raw.len } else { 2048 };
    let pat = "inkling2";
    var i: i64 = 0;
    while i + pat.len <= lim {
        if bf.meta_raw[i] == pat[0] {
            var m = true;
            for j in 1..pat.len {
                if bf.meta_raw[i + j] != pat[j] { m = false; break; }
            }
            if m { return true; }
        }
        i = i + 1;
    }
    return false;
}
