// llama.goose: Extern declarations for pure-Goose multi-model router POSIX helpers.

extern fn rt_install_signals();
extern fn rt_should_stop() -> i64;
extern fn rt_now_ms() -> i64;
extern fn rt_now_hms(out: u8[:]) -> i64;
extern fn rt_sleep_ms(ms: i64);
extern fn rt_file_size(path: const u8[:]) -> i64;
extern fn rt_listen(port: i64) -> i64;
extern fn rt_accept_poll(srv_fd: i64, timeout_ms: i64) -> i64;
extern fn rt_read_http_req(fd: i64, out_buf: u8[:]) -> i64;
extern fn rt_write_all(fd: i64, data: const u8[:]) -> i64;
extern fn rt_close_fd(fd: i64);
extern fn rt_spawn_worker(bin_path: const u8[:], args_nul: const u8[:]) -> i64;
extern fn rt_proc_alive(pid: i64) -> i64;
extern fn rt_proc_stop(pid: i64);
extern fn rt_check_worker_health(port: i64) -> i64;
extern fn rt_stream_is_busy() -> i64;
extern fn rt_stream_start(client_fd: i64, worker_port: i64, req_body: const u8[:], model_id: const u8[:], prompt_prev: const u8[:], is_stream: i64) -> i64;
extern fn rt_stream_take_done(out_model: u8[:], out_prompt: u8[:], out_tail: u8[:], out_prev: u8[:], out_flags: i64[:]) -> i64;
extern fn rt_poll_gpu_csv(out_csv: u8[:]) -> i64;
extern fn rt_read_host_hw(out_nums: i64[:], out_cpu: u8[:]) -> i64;
extern fn rt_http_post_form(url: const u8[:], form_body: const u8[:], out_body: u8[:]) -> i64;
extern fn rt_now_ymd(out: u8[:]) -> i64;
extern fn rt_run_self_capture(args_nul: const u8[:], out_buf: u8[:]) -> i64;
