// Tests for the byte-level BPE tokenizer: pre-tokenizer rules, merge order and special tokens.
// Expected splits come from running each model's `pre_pattern` with a Unicode regex engine.

import std;
import bpe_tok from "../src";

// Splits `text` into words joined by '|'.
fn split_words(split: i64, text: const u8[:], out: u8[>..]&) {
    out.resize(0, 0);
    var c = BpeChars { pos: [], cls: [], asc: [] };
    bpe_read_chars(text, 0, text.len, c);
    var i: i64 = 0;
    while i < c.cls.len {
        let e = bpe_next_word(split, c, i);
        if i > 0 { out.push(124); }
        for j in c.pos[i]..c.pos[e] { out.push(text[j]); }
        i = e;
    }
}

fn check_split(split: i64, text: const u8[:], want: const u8[:]) -> i64 {
    var got: u8[>..] = [];
    split_words(split, text, got);
    var same = got.len == want.len;
    if same { for i in 0..want.len { if got[i] != want[i] { same = false; break; } } }
    if same { return 0; }
    print("FAIL split");
    print(want);
    print(got);
    return 1;
}

fn check_ids(t: const BpeTok&, text: const u8[:], want: const u32[:]) -> i64 {
    var got: u32[>..] = [];
    bpe_encode(t, text, got);
    var same = got.len == want.len;
    if same { for i in 0..want.len { if got[i] != want[i] { same = false; break; } } }
    if same { return 0; }
    print("FAIL ids");
    print(text);
    return 1;
}

fn main() {
    var fails: i64 = 0;

    let q = BPE_SPLIT_QWEN;
    fails = fails + check_split(q, "", "");
    fails = fails + check_split(q, "a", "a");
    fails = fails + check_split(q, "'copper-lantern-42'", "'copper|-lantern|-|4|2|'");
    fails = fails + check_split(q, "I'll say it's DON'T", "I|'ll| say| it|'s| DON|'T");
    fails = fails + check_split(q, "a  b\n\n  c ", "a| | b|\n\n| | c| ");
    fails = fails + check_split(q, "x = {\n\ty: 1};\r\n", "x| =| {\n|\ty|:| |1|};\r\n");
    fails = fails + check_split(q, "héllo 世界, 12!", "héllo| 世界|,| |1|2|!");

    let o = BPE_SPLIT_O200K;
    fails = fails + check_split(o, "", "");
    fails = fails + check_split(o, "fooBar XMLParser's", "foo|Bar| XMLParser's");
    fails = fails + check_split(o, "ABC 12345 a/b //x", "ABC| |123|45| a|/b| //|x");
    fails = fails + check_split(o, "a  b\n\n  c ", "a| | b|\n\n| | c| ");
    fails = fails + check_split(o, "héllo 世界ABC, ok", "héllo| 世界|ABC|,| ok");

    // "lante" is in the vocabulary, but the merges build "lan" + "tern": longest match would be wrong.
    var t = BpeTok {
        split: BPE_SPLIT_QWEN, bytes: [], off: [], len: [], special: [], max_special: 0, id_ht: [],
        mrg_key: [], mrg_rank: [], mrg_id: []
    };
    bpe_add_token(t, "a"); bpe_add_token(t, "e"); bpe_add_token(t, "l"); bpe_add_token(t, "n");
    bpe_add_token(t, "r"); bpe_add_token(t, "t"); bpe_add_token(t, " ");
    bpe_add_token(t, "an"); bpe_add_token(t, "lan"); bpe_add_token(t, "er"); bpe_add_token(t, "tern");
    bpe_add_token(t, "ern"); bpe_add_token(t, "lante"); bpe_add_token(t, " lan"); bpe_add_token(t, "<|end|>");
    bpe_index_tokens(t);
    bpe_mark_specials(t, "[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3]");
    bpe_load_merges(t, "a n\nl an\ne r\ner n\nt ern\nlan te\nĠ lan\n");
    fails = fails + check_ids(t, "", []);
    fails = fails + check_ids(t, "l", [2]);
    fails = fails + check_ids(t, "lantern", [8, 10]);
    fails = fails + check_ids(t, " lantern<|end|>lan", [13, 10, 14, 8]);
    fails = fails + check_ids(t, "<|en", [1, 3]);

    if fails == 0 { print("test_bpe_tok: all passed"); }
    assert(fails == 0);
}
