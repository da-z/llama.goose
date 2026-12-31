// llama.goose: POSIX pread() and SSRF-checked HTTP fetch extern declarations.

extern fn goose_file_open(path: const u8[:]) -> i64;
extern fn goose_file_size(fd: i64) -> i64;
extern pure fn goose_file_pread(fd: i64, off: i64, out: u8[:]) -> i64;
extern fn goose_file_close(fd: i64);
extern fn goose_is_apple() -> i64;
extern fn goose_http_fetch(url: const u8[:], out_body: u8[:], out_mime: u8[:], out_final_url: u8[:]) -> i64;
