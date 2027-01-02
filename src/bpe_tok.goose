// llama.goose: byte-level BPE tokenizer for `.basalt` models.
//
// Text is cut at special tokens, split into words by the model's pre-tokenizer rule, and each word is
// merged pair by pair in the order of `tokenizer/merges.txt`.

import std;
import unicode_class;

// Pre-tokenizer rules (`pre_pattern` in the model's `tokenizer/tokenizer.json`).
const BPE_SPLIT_QWEN: i64  = 0;
const BPE_SPLIT_O200K: i64 = 1;

root struct BpeTok {
    split: i64,
    // Token bytes by id, and a hash table from bytes to id
    bytes: u8[>..],
    off: i64[>..],
    len: i64[>..],
    special: bool[>..],
    max_special: i64,
    id_ht: i32[>..],
    // Merge table: (left id, right id) -> rank and merged id
    mrg_key: u64[>..],
    mrg_rank: i32[>..],
    mrg_id: i32[>..],
}

fn bpe_hash(s: const u8[:]) -> u64 {
    var h: u64 = 14695981039346656037;
    for i in 0..s.len { h = (h ^ s[i]) * 1099511628211; }
    return h;
}

// Token id of a byte string, or -1.
fn bpe_find(t: const BpeTok&, s: const u8[:]) -> i32 {
    let mask = t.id_ht.len - 1;
    var slot = (bpe_hash(s) & (mask as u64)) as i64;
    while t.id_ht[slot] >= 0 {
        let id = t.id_ht[slot] as i64;
        if t.len[id] == s.len {
            let o = t.off[id];
            var eq = true;
            for j in 0..s.len { if t.bytes[o + j] != s[j] { eq = false; break; } }
            if eq { return id as i32; }
        }
        slot = (slot + 1) & mask;
    }
    return -1;
}

// Appends the next token id's bytes. Ids are added in order from 0.
fn bpe_add_token(t: BpeTok&, s: const u8[:]) {
    t.off.push(t.bytes.len);
    t.len.push(s.len);
    t.special.push(false);
    for i in 0..s.len { t.bytes.push(s[i]); }
}

fn bpe_index_tokens(t: BpeTok&) {
    var size: i64 = 1024;
    while size < t.off.len * 2 { size = size * 2; }
    t.id_ht.resize(0, -1); t.id_ht.resize(size, -1);
    for id in 0..t.off.len {
        if t.len[id] == 0 { continue; }
        let o = t.off[id];
        var slot = (bpe_hash(t.bytes[o..(o + t.len[id])]) & ((size - 1) as u64)) as i64;
        while t.id_ht[slot] >= 0 { slot = (slot + 1) & (size - 1); }
        t.id_ht[slot] = id as i32;
    }
}

// Marks special tokens from `tokenizer/token_type.json`, a JSON array of types (1 is a normal token).
fn bpe_mark_specials(t: BpeTok&, types: const u8[:]) {
    var id: i64 = 0;
    for i in 0..types.len {
        if types[i] < 48 || types[i] > 57 { continue; }
        if id < t.special.len && types[i] != 49 {
            t.special[id] = true;
            if t.len[id] > t.max_special { t.max_special = t.len[id]; }
        }
        id = id + 1;
    }
}

fn bpe_pair_slot(t: const BpeTok&, key: u64) -> i64 {
    let mask = t.mrg_key.len - 1;
    var slot = (((key * 11400714819323198485) >> 32) & (mask as u64)) as i64;
    while t.mrg_rank[slot] >= 0 && t.mrg_key[slot] != key { slot = (slot + 1) & mask; }
    return slot;
}

// Parses `tokenizer/merges.txt`: one `left right` pair per line, lowest rank first, in the GPT-2 byte alphabet.
fn bpe_load_merges(t: BpeTok&, raw: const u8[:]) {
    var lines: i64 = 1;
    for i in 0..raw.len { if raw[i] == 10 { lines = lines + 1; } }
    var size: i64 = 1024;
    while size < lines * 2 { size = size * 2; }
    t.mrg_key.resize(size, 0);
    t.mrg_rank.resize(size, -1);
    t.mrg_id.resize(size, -1);

    var pair: u8[>..] = [];
    var left: i64 = 0;
    var rank: i32 = 0;
    var i: i64 = 0;
    while i <= raw.len {
        if i == raw.len || raw[i] == 10 {
            if left > 0 && pair.len > left {
                let a = bpe_find(t, pair[0..left]);
                let b = bpe_find(t, pair[left..pair.len]);
                let m = bpe_find(t, pair[0..pair.len]);
                if a >= 0 && b >= 0 && m >= 0 {
                    let key = ((a as u64) << 32) | (b as u64);
                    let slot = bpe_pair_slot(t, key);
                    if t.mrg_rank[slot] < 0 {
                        t.mrg_key[slot] = key;
                        t.mrg_rank[slot] = rank;
                        t.mrg_id[slot] = m;
                    }
                }
                rank = rank + 1;
            }
            pair.resize(0, 0);
            left = 0;
            i = i + 1;
        } else if raw[i] == 32 {
            left = pair.len;
            i = i + 1;
        } else if (raw[i] & 0xE0) == 0xC0 && i + 1 < raw.len {
            // Inverse of the GPT-2 bytes_to_unicode() map for its two-byte characters
            let cp = (((raw[i] & 0x1F) as i64) << 6) | (raw[i + 1] & 0x3F);
            let b = if cp >= 289 && cp <= 322 { cp - 162 } else if cp == 323 { 173 } else if cp >= 256 { cp - 256 } else { cp };
            pair.push(b as u8);
            i = i + 2;
        } else {
            if raw[i] != 13 { pair.push(raw[i]); }
            i = i + 1;
        }
    }
}

fn bpe_class(cp: u32) -> u8 {
    var lo: i64 = 0;
    var hi = UNICODE_CLASS_RUNS.len;
    while lo < hi {
        let mid = (lo + hi) / 2;
        if (UNICODE_CLASS_RUNS[mid] >> 3) <= cp { lo = mid + 1; } else { hi = mid; }
    }
    return if lo == 0 { 0 } else { (UNICODE_CLASS_RUNS[lo - 1] & 7) as u8 };
}

// One text segment as characters: byte position, Unicode class and (for ASCII) the byte itself, else 0.
root struct BpeChars {
    pos: i64[>..],
    cls: u8[>..],
    asc: u8[>..],
}

fn bpe_read_chars(text: const u8[:], start: i64, end: i64, c: BpeChars&) {
    c.pos.resize(0, 0); c.cls.resize(0, 0); c.asc.resize(0, 0);
    var i = start;
    while i < end {
        let b = text[i];
        let n: i64 = if b < 0xC0 { 1 } else if b < 0xE0 { 2 } else if b < 0xF0 { 3 } else { 4 };
        var cp = b as u32;
        var used: i64 = 1;
        if n > 1 {
            cp = b & ((0x7F >> n) as u32);
            while used < n && i + used < end && (text[i + used] & 0xC0) == 0x80 {
                cp = (cp << 6) | (text[i + used] & 0x3F);
                used = used + 1;
            }
        }
        let valid = used == n && (b < 0x80 || b >= 0xC0);
        c.pos.push(i);
        c.cls.push(if valid { bpe_class(cp) } else { 0 });
        c.asc.push(if b < 0x80 { b } else { 0 });
        i = i + used;
    }
    c.pos.push(end);
}

fn bpe_is_letter(k: u8) -> bool { return k >= 1 && k <= 3; }
fn bpe_is_newline(a: u8) -> bool { return a == 10 || a == 13; }

// End of an English contraction ('s 't 're 've 'm 'll 'd, any case) at `i`, or `i` when there is none.
fn bpe_contraction(c: const BpeChars&, i: i64) -> i64 {
    let n = c.cls.len;
    if i + 1 >= n || c.asc[i] != 39 { return i; }
    let a = c.asc[i + 1] | 32;
    if a == 115 || a == 116 || a == 109 || a == 100 { return i + 2; }
    if i + 2 >= n { return i; }
    let b = c.asc[i + 2] | 32;
    if (a == 114 && b == 101) || (a == 118 && b == 101) || (a == 108 && b == 108) { return i + 3; }
    return i;
}

// Whether the character may lead a word: [^\r\n\p{L}\p{N}]
fn bpe_is_lead(c: const BpeChars&, i: i64) -> bool {
    return !bpe_is_newline(c.asc[i]) && !bpe_is_letter(c.cls[i]) && c.cls[i] != 5;
}

// [\p{L}\p{M}]+ from `i`: the end, or `i` when there is no match.
fn bpe_letters_marks(c: const BpeChars&, i: i64) -> i64 {
    var j = i;
    while j < c.cls.len && c.cls[j] >= 1 && c.cls[j] <= 4 { j = j + 1; }
    return j;
}

// Cased word of the o200k rule from `i`, where caseless letters and marks count as both cases:
// upper* lower+, else upper+ lower*. Returns the end, or `i` when there is no match.
fn bpe_cased_word(c: const BpeChars&, i: i64, need_lower: bool) -> i64 {
    let n = c.cls.len;
    var u = i;
    while u < n && c.cls[u] >= 2 && c.cls[u] <= 4 { u = u + 1; }
    var w = u;
    while w < n && (c.cls[w] == 1 || c.cls[w] == 3 || c.cls[w] == 4) { w = w + 1; }
    if !need_lower { return if u > i { w } else { i }; }
    if w > u { return w; }
    // No lowercase follows: back up to the last caseless character, which can serve as lower+
    while u > i && c.cls[u - 1] == 2 { u = u - 1; }
    return u;
}

fn bpe_o200k_word(c: const BpeChars&, i: i64) -> i64 {
    for pass in 0..2 {
        let need_lower = pass == 0;
        if bpe_is_lead(c, i) {
            let e = bpe_cased_word(c, i + 1, need_lower);
            if e > i + 1 { return bpe_contraction(c, e); }
        }
        let e = bpe_cased_word(c, i, need_lower);
        if e > i { return bpe_contraction(c, e); }
    }
    return i;
}

fn bpe_qwen_word(c: const BpeChars&, i: i64) -> i64 {
    let q = bpe_contraction(c, i);
    if q > i { return q; }
    if bpe_is_lead(c, i) {
        let e = bpe_letters_marks(c, i + 1);
        if e > i + 1 { return e; }
    }
    return bpe_letters_marks(c, i);
}

// End of the word that starts at character `i`.
fn bpe_next_word(split: i64, c: const BpeChars&, i: i64) -> i64 {
    let n = c.cls.len;
    let o200k = split == BPE_SPLIT_O200K;
    let e = if o200k { bpe_o200k_word(c, i) } else { bpe_qwen_word(c, i) };
    if e > i { return e; }

    // Numbers: one digit at a time, or up to three
    if c.cls[i] == 5 {
        var j = i + 1;
        while o200k && j < n && j < i + 3 && c.cls[j] == 5 { j = j + 1; }
        return j;
    }

    // Punctuation with an optional leading space, and the newlines (and for o200k slashes) after it
    let p0 = if c.asc[i] == 32 { i + 1 } else { i };
    var p = p0;
    while p < n && (c.cls[p] == 0 || (o200k && c.cls[p] == 4)) { p = p + 1; }
    if p > p0 {
        while p < n && (bpe_is_newline(c.asc[p]) || (o200k && c.asc[p] == 47)) { p = p + 1; }
        return p;
    }

    // Whitespace: through its last newline, else all but the last character when a word follows
    var w = i;
    var after_newline = i;
    while w < n && c.cls[w] == 6 {
        w = w + 1;
        if bpe_is_newline(c.asc[w - 1]) { after_newline = w; }
    }
    if after_newline > i { return after_newline; }
    if w < n && w > i + 1 { return w - 1; }
    return if w > i { w } else { i + 1 };
}

// Word being merged: symbol ids, and for each adjacent pair its merge slot rank and merged id.
root struct BpeWord {
    sym: i32[>..],
    rank: i32[>..],
    merged: i32[>..],
}

fn bpe_rank_pair(t: const BpeTok&, w: BpeWord&, i: i64) {
    w.rank[i] = -1;
    if i + 1 >= w.sym.len { return; }
    let slot = bpe_pair_slot(t, ((w.sym[i] as u64) << 32) | (w.sym[i + 1] as u64));
    w.rank[i] = t.mrg_rank[slot];
    w.merged[i] = t.mrg_id[slot];
}

fn bpe_encode_word(t: const BpeTok&, s: const u8[:], w: BpeWord&, out: u32[>..]&) {
    w.sym.resize(0, 0);
    for i in 0..s.len {
        let id = bpe_find(t, s[i..(i + 1)]);
        if id >= 0 { w.sym.push(id); }
    }
    w.rank.resize(w.sym.len, -1);
    w.merged.resize(w.sym.len, -1);
    for i in 0..w.sym.len { bpe_rank_pair(t, w, i); }

    loop {
        var best: i64 = -1;
        for i in 0..w.sym.len {
            if w.rank[i] >= 0 && (best < 0 || w.rank[i] < w.rank[best]) { best = i; }
        }
        if best < 0 { break; }
        w.sym[best] = w.merged[best];
        for i in (best + 1)..(w.sym.len - 1) {
            w.sym[i] = w.sym[i + 1];
            w.rank[i] = w.rank[i + 1];
            w.merged[i] = w.merged[i + 1];
        }
        let n = w.sym.len - 1;
        w.sym.resize(n, 0); w.rank.resize(n, -1); w.merged.resize(n, -1);
        bpe_rank_pair(t, w, best);
        if best > 0 { bpe_rank_pair(t, w, best - 1); }
    }
    for i in 0..w.sym.len { out.push(w.sym[i] as u32); }
}

// Length of the longest special token at `p`, or 0.
fn bpe_special_at(t: const BpeTok&, text: const u8[:], p: i64) -> i64 {
    if text[p] != 60 { return 0; } // every special token starts with '<'
    var l = if text.len - p < t.max_special { text.len - p } else { t.max_special };
    while l > 0 {
        let id = bpe_find(t, text[p..(p + l)]);
        if id >= 0 && t.special[id as i64] { return l; }
        l = l - 1;
    }
    return 0;
}

// Appends the token ids of `text`. Special tokens written out in the text become their own ids.
fn bpe_encode(t: const BpeTok&, text: const u8[:], out: u32[>..]&) {
    if t.id_ht.len == 0 || t.mrg_key.len == 0 { return; }
    var c = BpeChars { pos: [], cls: [], asc: [] };
    var w = BpeWord { sym: [], rank: [], merged: [] };
    var start: i64 = 0;
    var p: i64 = 0;
    while p <= text.len {
        let sl = if p < text.len { bpe_special_at(t, text, p) } else { 0 };
        if sl == 0 && p < text.len { p = p + 1; continue; }
        bpe_read_chars(text, start, p, c);
        var i: i64 = 0;
        while i < c.cls.len {
            let e = bpe_next_word(t.split, c, i);
            bpe_encode_word(t, text[c.pos[i]..c.pos[e]], w, out);
            i = e;
        }
        if sl > 0 { out.push(bpe_find(t, text[p..(p + sl)]) as u32); }
        p = if sl > 0 { p + sl } else { p + 1 };
        start = p;
    }
}
