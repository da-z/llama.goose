// llama.goose: POSIX pread() and SSRF-checked HTTP fetch extern declarations.

extern fn goose_file_open(path: const u8[:]) -> i64;
extern fn goose_file_size(fd: i64) -> i64;
extern pure fn goose_file_pread(fd: i64, off: i64, out: u8[:]) -> i64;
extern fn goose_file_close(fd: i64);
extern fn goose_file_mmap_ro(fd: i64, off: i64, len: i64) -> i64;
extern fn goose_mmap_prefault_async(base_ptr: i64, len: i64);
extern fn goose_mmap_is_warm() -> i64;
extern fn goose_file_munmap(ptr: i64, len: i64);
extern pure fn goose_mmap_read(base_ptr: i64, off: i64, out: u8[:]) -> i64;
extern fn goose_open_profile(model_path: const u8[:], explicit_path: const u8[:], prof_name: const u8[:]) -> i64;
extern fn goose_set_tokens_file(path: const u8[:]) -> i64;
extern fn goose_has_tokens_file() -> i64;
// Number of ids read, or -1 if one is not below vocab
extern fn goose_load_tokens_file(out: u32[:], vocab: i64) -> i64;
extern fn goose_score_open(path: const u8[:], from: i64) -> i64;
extern fn goose_score_from() -> i64;
extern fn goose_score_write(pos: i64, next: u32, logits: const f32[:]) -> i64;
extern fn goose_is_apple() -> i64;
// Ends the program with exit code 1
extern fn goose_exit_failure();
extern fn goose_env_i64(name: const u8[:], dflt: i64) -> i64;
extern fn goose_http_fetch(url: const u8[:], out_body: u8[:], out_mime: u8[:], out_final_url: u8[:]) -> i64;
extern pure fn goose_memcpy_host_ptr(dst_ptr: i64, dst_off: i64, src_ptr: i64, src_off: i64, bytes: i64) -> i64;
extern pure fn goose_bsl_emb_ple_range(
    emb_tbl: const u8[:], ple_mmap: i64, hist: const u32[:], toks: const u32[:],
    t0: i64, t1: i64, out_emb_ptr: i64, out_ple_ptr: i64, f16_lut: const f32[:]
) -> i64;
