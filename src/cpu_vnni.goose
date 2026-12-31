extern fn cpu_vnni_available_c() -> i64;
extern fn cpu_vnni_gemv_q4_c(
    x: const f32[:], w_q4: const u32[:], w_sc: const f32[:],
    q_off: i64, s_off: i64, K: i64, N: i64,
    add_res: i64, y: f32[:], n_threads: i64
) -> i64;

extern fn cpu_vnni_gqa_attn_c(
    qrot: const f32[:], k_cache: const f32[:], v_cache: const f32[:], att: f32[:],
    H: i64, gqa_ratio: i64, d_h: i64, cur_len: i64,
    kv_dim: i64, kv_layer_base: i64, inv_sqrt_d: f32, n_threads: i64
);
extern fn cpu_vnni_swiglu_c(gu: const f32[:], h_act: f32[:], H_ff: i64, n_threads: i64);

fn cpu_vnni_available() -> bool {
    return cpu_vnni_available_c() != 0;
}

fn cpu_vnni_gemv_q4(
    x: const f32[:], w_q4: const u32[:], w_sc: const f32[:],
    q_off: i64, s_off: i64, K: i64, N: i64,
    add_res: bool, y: f32[:], n_threads: i64
) -> bool {
    return cpu_vnni_gemv_q4_c(x, w_q4, w_sc, q_off, s_off, K, N, (if add_res { 1 } else { 0 }), y, n_threads) == 0;
}
