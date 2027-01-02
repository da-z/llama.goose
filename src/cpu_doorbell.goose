// llama.goose: FFI bindings for single-graph GPU-to-CPU doorbell + AVX-512 VNNI NVFP4 expert pool.

extern fn db_is_supported() -> i64 = "goose_db_is_supported";
extern fn db_serve_step(
    L: i64, step_seq: i64,
    K: i64, N_gu: i64, blob_u32: i64, up_off: i64, dn_off: i64, tail_off: i64, act_mode: i64,
    ptr_ctrl: i64, ptr_plan_u32: i64, ptr_plan_w: i64,
    ptr_x_host: i64, ptr_cpu_out: i64, ptr_exp4: i64, ptr_exp5: i64
) -> i64 = "goose_db_serve_step";
extern fn db_last_wait_ms() -> f64 = "goose_db_last_wait_ms";
extern fn db_last_work_ms() -> f64 = "goose_db_last_work_ms";
extern fn db_last_cold_toks() -> i64 = "goose_db_last_cold_toks";
extern fn db_copy_evicted(
    ptr_exp_mmap: i64, ptr_exp4: i64, ptr_exp5: i64,
    dst_banks: const u32[:], dst_slots: const u32[:], src_offs: const i64[:],
    n: i64, blob_bytes: i64
) -> i64 = "goose_db_copy_evicted";
