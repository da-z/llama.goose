// llama.goose: DFlash-2 (Muse-Glimmer-1.5-30B-assistant) Pure-Goose Vulkan 1.4 Speculative Drafter!
//
// Loads DFlash2DraftModel (5 layers, BF16 safetensors), quantizes weights to Group-32 Q4_0 on
// 16 CPU threads (~1.53 GB VRAM), shares Puli 1.5's token_embd + output.weight LM head, and
// runs the 256-rank bilinear candidate_selector path reranker for lossless B=1 speculative decoding.

import std;
import os;
import math;
import gguf;
import safetensors;
import vk_compute from "da-z/goose-gpu@v0.2.0";
import puli_shaders from "../gpu/puli";
import dflash2_shaders from "../gpu/dflash2";

root struct DFlash2State {
    n_layers: i64,
    C: i64,
    H: i64,
    KV_H: i64,
    d_h: i64,
    n_q: i64,
    kv_dim: i64,
    H_ff: i64,
    V: i64,
    B: i64,
    B_tiles: i64,
    max_seq: i64,
    mask_tok: u32,
    has_selector: bool,
    pred_cb_base: i64,
    succ_cb_base: i64,
    bf16_lut: f32[>..],

    // Host-visible dynamic control & result buffers (zero staging overhead!)
    b_tok_cfg: i64,      // [11] u32: [tok0..tok7, C, gstride=1, B]
    b_dyn_inj: i64,      // [2]  u32: [pos_start, n_acc]
    b_dyn_drf: i64,      // [2]  u32: [pos_now, B]
    b_top16_val: i64,    // [B * 16] f32
    b_top16_idx: i64,    // [B * 16] u32
    b_sel_gate: i64,     // [B * 256] f32

    // Shared / scratch buffers
    b_feats: i64,        // [B * 5 * C] f32 (written by Puli target feature capture)

    // Inject pipelines
    p_feat_q8: i64,
    p_fc: i64,
    p_hid_norm: i64,
    p_inj_k: i64[5],
    p_inj_v: i64[5],
    p_inj_kv: i64[5],

    // Draft pipelines
    p_embed: i64,
    p_in_norm: i64[5],
    p_att_cproj: i64[5],
    p_att_cin: i64[5],
    p_q: i64[5],
    p_k: i64[5],
    p_v: i64[5],
    p_kv_prep: i64[5],
    p_attn: i64[5],
    p_att_q8: i64[5],
    p_o: i64[5],
    p_att_cout: i64[5],
    p_post_norm: i64[5],
    p_mlp_cproj: i64[5],
    p_mlp_cin: i64[5],
    p_fg: i64[5],
    p_fu: i64[5],
    p_swi_q8: i64[5],
    p_dn: i64[5],
    p_mlp_cout: i64[5],
    p_final_norm: i64,
    p_sel_gate: i64,
    p_lm_fwht: i64,
    p_lm: i64,
    p_topk1: i64,
    p_topk2: i64,
}

fn df2_u32_1(a: u32) -> i64 { let b = vk_buf_create(4); vk_upload_u32(b, [a]); return b; }
fn df2_u32_2(a: u32, b0: u32) -> i64 { let b = vk_buf_create(8); vk_upload_u32(b, [a, b0]); return b; }
fn df2_u32_3(a: u32, b0: u32, c: u32) -> i64 { let b = vk_buf_create(12); vk_upload_u32(b, [a, b0, c]); return b; }
fn df2_u32_4(a: u32, b0: u32, c: u32, d: u32) -> i64 { let b = vk_buf_create(16); vk_upload_u32(b, [a, b0, c, d]); return b; }

fn df2_tname(out: u8[>..]&, layer: i64, suffix: const u8[:]) {
    out.resize(0, 0);
    format(out, "layers.", layer, ".", suffix);
}

fn df2_upload_bf16_f32_at(
    raw: const u8[:], sm: const StModel&, name: const u8[:],
    buf: i64, elem_off: i64, expected_n: i64, tmp: f32[>..]&
) -> bool {
    let tid = st_find_tensor(raw, sm, name);
    if tid < 0 {
        var emsg: u8[>..] = [];
        format(emsg, "llama.goose [DFlash-2]: missing tensor ", name);
        print(emsg);
        return false;
    }
    let t = sm.tensors[tid];
    let n = t.data_len / 2;
    if n != expected_n {
        var emsg: u8[>..] = [];
        format(emsg, "llama.goose [DFlash-2]: tensor ", name, " size mismatch: got ", n, " expected ", expected_n);
        print(emsg);
        return false;
    }
    tmp.resize(n, 0.0);
    let base = sm.data_base + t.data_off;
    for i in 0..n {
        tmp[i] = st_bf16_to_f32(raw, base + i * 2);
    }
    return vk_upload_f32_at(buf, elem_off * 4, tmp) == 0;
}

fn df2_upload_bf16_q4_at(
    raw: const u8[:], sm: const StModel&, name: const u8[:], lut: const f32[:],
    b_q4: i64, b_sc: i64, layer: i64, exp_N: i64, exp_K: i64,
    s_q4: distinct u32[>..]&, s_sc: distinct u32[>..]&
) -> bool {
    let tid = st_find_tensor(raw, sm, name);
    if tid < 0 {
        var emsg: u8[>..] = [];
        format(emsg, "llama.goose [DFlash-2]: missing tensor ", name);
        print(emsg);
        return false;
    }
    let t = sm.tensors[tid];
    if t.dim0 != exp_N || t.dim1 != exp_K {
        var emsg: u8[>..] = [];
        format(emsg, "llama.goose [DFlash-2]: tensor ", name, " shape mismatch: got [", t.dim0, ",", t.dim1, "] expected [", exp_N, ",", exp_K, "]");
        print(emsg);
        return false;
    }
    let n_grps = exp_K / 32;
    let q_row = n_grps * 4;
    let s_row = n_grps / 2;
    s_q4.resize(exp_N * q_row, 0);
    s_sc.resize(exp_N * s_row, 0);
    let base = sm.data_base + t.data_off;

    par for r in 0..exp_N {
        st_quant_bf16_row_q4(raw, base, r, exp_K, lut, s_q4.chunk(r, exp_N), s_sc.chunk(r, exp_N));
    }
    if vk_upload_u32_at(b_q4, layer * exp_N * q_row * 4, s_q4) != 0 { return false; }
    if vk_upload_u32_at(b_sc, layer * exp_N * s_row * 4, s_sc) != 0 { return false; }
    return true;
}

fn df2_pipe_lm(B: i64) -> i64 {
    if B == 8 { return vk_pipe_create(SHADER_PULI_GEMM_Q4_1_B8, 5, 1); }
    return vk_pipe_create(SHADER_PULI_GEMM_Q4_1_B4, 5, 1);
}

fn df2_init(
    df: DFlash2State&,
    raw: u8[>..]&,
    dflash_path: const u8[:],
    B: i64, C: i64, V: i64, max_seq: i64,
    b_emb_q4: i64, b_emb_dm: i64, b_emb_in: i64,
    b_out_q4: i64, b_out_dm: i64, b_out_in: i64,
    b_cossin: i64, b_logits: i64
) -> bool {
    let t0 = clock_ns();
    if !read_file(dflash_path, raw) {
        print("llama.goose [DFlash-2]: failed to read safetensors file");
        return false;
    }
    var sm = StModel { data_base: 0, tensors: [] };
    if !st_parse(raw, sm) {
        print("llama.goose [DFlash-2]: failed to parse safetensors header");
        return false;
    }

    let L: i64 = 5;
    let H: i64 = 32;
    let KV_H: i64 = 8;
    let d_h: i64 = 128;
    let n_q: i64 = H * d_h;          // 4096
    let kv_dim: i64 = KV_H * d_h;    // 1024
    let H_ff: i64 = 19968;
    let K_fc: i64 = 5 * C;           // 33280
    let N_cproj: i64 = 4 * (C / 16); // 1664
    let sel_rank: i64 = 256;
    let B_tiles = (B + 3) / 4;

    df.n_layers = L; df.C = C; df.H = H; df.KV_H = KV_H; df.d_h = d_h;
    df.n_q = n_q; df.kv_dim = kv_dim; df.H_ff = H_ff; df.V = V;
    df.B = B; df.B_tiles = B_tiles; df.max_seq = max_seq;
    df.mask_tok = 201818;

    st_build_bf16_lut(df.bf16_lut);

    // Check candidate_selector codebooks (kept in host raw buffer, 0 extra RAM/VRAM!)
    let pred_tid = st_find_tensor(raw, sm, "candidate_selector.predecessor_codebook");
    let succ_tid = st_find_tensor(raw, sm, "candidate_selector.successor_codebook");
    let hid_tid = st_find_tensor(raw, sm, "candidate_selector.hidden_projection.weight");
    df.has_selector = false;
    if pred_tid >= 0 && succ_tid >= 0 && hid_tid >= 0 {
        let pt = sm.tensors[pred_tid];
        let st_t = sm.tensors[succ_tid];
        if pt.dim0 == V && pt.dim1 == sel_rank && pt.data_len == V * sel_rank * 2
           && st_t.dim0 == V && st_t.dim1 == sel_rank && st_t.data_len == V * sel_rank * 2 {
            df.has_selector = true;
            df.pred_cb_base = sm.data_base + pt.data_off;
            df.succ_cb_base = sm.data_base + st_t.data_off;
        }
    }

    // 1. Allocate DFlash-2 weight buffers (~1.53 GB VRAM total)
    let grps_fc = K_fc / 32;
    let grps_c = C / 32;
    let grps_q = n_q / 32;
    let grps_ff = H_ff / 32;

    let b_fc_q4 = vk_buf_create(C * grps_fc * 16);
    let b_fc_sc = vk_buf_create(C * (grps_fc / 2) * 4);
    let b_hid_norm = vk_buf_create(C * 4);
    let b_final_norm = vk_buf_create(C * 4);
    let b_sel_q4 = vk_buf_create(sel_rank * grps_c * 16);
    let b_sel_sc = vk_buf_create(sel_rank * (grps_c / 2) * 4);

    let b_in_norm = vk_buf_create(L * C * 4);
    let b_post_norm = vk_buf_create(L * C * 4);
    let b_q_norm = vk_buf_create(L * 128 * 4);
    let b_k_norm = vk_buf_create(L * 128 * 4);
    let b_att_cbase = vk_buf_create(L * 4 * C * 4);
    let b_mlp_cbase = vk_buf_create(L * 4 * C * 4);

    let b_att_cp_q4 = vk_buf_create(L * N_cproj * grps_c * 16);
    let b_att_cp_sc = vk_buf_create(L * N_cproj * (grps_c / 2) * 4);
    let b_mlp_cp_q4 = vk_buf_create(L * N_cproj * grps_c * 16);
    let b_mlp_cp_sc = vk_buf_create(L * N_cproj * (grps_c / 2) * 4);

    let b_wq_q4 = vk_buf_create(L * n_q * grps_c * 16);
    let b_wq_sc = vk_buf_create(L * n_q * (grps_c / 2) * 4);
    let b_wk_q4 = vk_buf_create(L * kv_dim * grps_c * 16);
    let b_wk_sc = vk_buf_create(L * kv_dim * (grps_c / 2) * 4);
    let b_wv_q4 = vk_buf_create(L * kv_dim * grps_c * 16);
    let b_wv_sc = vk_buf_create(L * kv_dim * (grps_c / 2) * 4);
    let b_wo_q4 = vk_buf_create(L * C * grps_q * 16);
    let b_wo_sc = vk_buf_create(L * C * (grps_q / 2) * 4);

    let b_fg_q4 = vk_buf_create(L * H_ff * grps_c * 16);
    let b_fg_sc = vk_buf_create(L * H_ff * (grps_c / 2) * 4);
    let b_fu_q4 = vk_buf_create(L * H_ff * grps_c * 16);
    let b_fu_sc = vk_buf_create(L * H_ff * (grps_c / 2) * 4);
    let b_fd_q4 = vk_buf_create(L * C * grps_ff * 16);
    let b_fd_sc = vk_buf_create(L * C * (grps_ff / 2) * 4);

    if b_fc_q4 < 0 || b_fd_q4 < 0 || b_fd_sc < 0 {
        print("llama.goose [DFlash-2]: VRAM weight allocation failed");
        return false;
    }

    // 2. Quantize BF16 -> Q4_0 on 16 CPU threads and stream to VRAM
    var tmp_f: f32[>..] = [];
    var s_q4: u32[>..] = [];
    var s_sc: u32[>..] = [];
    var tname: u8[>..] = [];
    var ok = true;

    ok = ok && df2_upload_bf16_q4_at(raw, sm, "fc.weight", df.bf16_lut, b_fc_q4, b_fc_sc, 0, C, K_fc, s_q4, s_sc);
    ok = ok && df2_upload_bf16_f32_at(raw, sm, "hidden_norm.weight", b_hid_norm, 0, C, tmp_f);
    ok = ok && df2_upload_bf16_f32_at(raw, sm, "norm.weight", b_final_norm, 0, C, tmp_f);
    if df.has_selector {
        ok = ok && df2_upload_bf16_q4_at(raw, sm, "candidate_selector.hidden_projection.weight", df.bf16_lut, b_sel_q4, b_sel_sc, 0, sel_rank, C, s_q4, s_sc);
    }

    for l in 0..L {
        df2_tname(tname, l, "input_layernorm.weight");
        ok = ok && df2_upload_bf16_f32_at(raw, sm, tname, b_in_norm, l * C, C, tmp_f);
        df2_tname(tname, l, "post_attention_layernorm.weight");
        ok = ok && df2_upload_bf16_f32_at(raw, sm, tname, b_post_norm, l * C, C, tmp_f);
        df2_tname(tname, l, "self_attn.q_norm.weight");
        ok = ok && df2_upload_bf16_f32_at(raw, sm, tname, b_q_norm, l * 128, 128, tmp_f);
        df2_tname(tname, l, "self_attn.k_norm.weight");
        ok = ok && df2_upload_bf16_f32_at(raw, sm, tname, b_k_norm, l * 128, 128, tmp_f);
        df2_tname(tname, l, "attention_conv.base_kernel");
        ok = ok && df2_upload_bf16_f32_at(raw, sm, tname, b_att_cbase, l * 4 * C, 4 * C, tmp_f);
        df2_tname(tname, l, "mlp_conv.base_kernel");
        ok = ok && df2_upload_bf16_f32_at(raw, sm, tname, b_mlp_cbase, l * 4 * C, 4 * C, tmp_f);

        df2_tname(tname, l, "attention_conv.kernel_projection.weight");
        ok = ok && df2_upload_bf16_q4_at(raw, sm, tname, df.bf16_lut, b_att_cp_q4, b_att_cp_sc, l, N_cproj, C, s_q4, s_sc);
        df2_tname(tname, l, "mlp_conv.kernel_projection.weight");
        ok = ok && df2_upload_bf16_q4_at(raw, sm, tname, df.bf16_lut, b_mlp_cp_q4, b_mlp_cp_sc, l, N_cproj, C, s_q4, s_sc);

        df2_tname(tname, l, "self_attn.q_proj.weight");
        ok = ok && df2_upload_bf16_q4_at(raw, sm, tname, df.bf16_lut, b_wq_q4, b_wq_sc, l, n_q, C, s_q4, s_sc);
        df2_tname(tname, l, "self_attn.k_proj.weight");
        ok = ok && df2_upload_bf16_q4_at(raw, sm, tname, df.bf16_lut, b_wk_q4, b_wk_sc, l, kv_dim, C, s_q4, s_sc);
        df2_tname(tname, l, "self_attn.v_proj.weight");
        ok = ok && df2_upload_bf16_q4_at(raw, sm, tname, df.bf16_lut, b_wv_q4, b_wv_sc, l, kv_dim, C, s_q4, s_sc);
        df2_tname(tname, l, "self_attn.o_proj.weight");
        ok = ok && df2_upload_bf16_q4_at(raw, sm, tname, df.bf16_lut, b_wo_q4, b_wo_sc, l, C, n_q, s_q4, s_sc);

        df2_tname(tname, l, "mlp.gate_proj.weight");
        ok = ok && df2_upload_bf16_q4_at(raw, sm, tname, df.bf16_lut, b_fg_q4, b_fg_sc, l, H_ff, C, s_q4, s_sc);
        df2_tname(tname, l, "mlp.up_proj.weight");
        ok = ok && df2_upload_bf16_q4_at(raw, sm, tname, df.bf16_lut, b_fu_q4, b_fu_sc, l, H_ff, C, s_q4, s_sc);
        df2_tname(tname, l, "mlp.down_proj.weight");
        ok = ok && df2_upload_bf16_q4_at(raw, sm, tname, df.bf16_lut, b_fd_q4, b_fd_sc, l, C, H_ff, s_q4, s_sc);
    }
    if !ok { return false; }

    let load_ms = (clock_ns() - t0) / 1000000.0;
    var lmsg: u8[>..] = [];
    format(lmsg, "llama.goose [DFlash-2 Q4_0]: quantized & streamed ", raw.len / 1048576, " MB (5L, C=", C, ", H=", H, "/", KV_H, ", B=", B, ", selector=", if df.has_selector { 1 } else { 0 }, ") to VRAM in ");
    format_flt(lmsg, load_ms, 1);
    format(lmsg, " ms");
    print(lmsg);

    // 3. Allocate DFlash-2 KV cache & activation buffers (B_alloc = B_tiles * 4 >= 4)
    let B_alloc = B_tiles * 4;
    let b_k_cache = vk_buf_create(L * max_seq * (kv_dim / 2) * 4);
    let b_v_cache = vk_buf_create(L * max_seq * (kv_dim / 2) * 4);
    df.b_feats = vk_buf_create(B_alloc * K_fc * 4);
    let b_feat_q8 = vk_buf_create(B_alloc * (K_fc / 4) * 4);
    let b_feat_db = vk_buf_create(B_alloc * (K_fc / 8) * 4);
    let b_inpg_raw = vk_buf_create(B_alloc * C * 4);
    let b_inpg = vk_buf_create(B_alloc * C * 4);
    let b_inpg_q8 = vk_buf_create(B_alloc * (C / 4) * 4);
    let b_inpg_db = vk_buf_create(B_alloc * (C / 8) * 4);

    let b_h = vk_buf_create(B_alloc * C * 4);
    let b_hn = vk_buf_create(B_alloc * C * 4);
    let b_hn_q8 = vk_buf_create(B_alloc * (C / 4) * 4);
    let b_hn_db = vk_buf_create(B_alloc * (C / 8) * 4);
    let b_dyn = vk_buf_create(B_alloc * N_cproj * 4);
    let b_hc_q8 = vk_buf_create(B_alloc * (C / 4) * 4);
    let b_hc_db = vk_buf_create(B_alloc * (C / 8) * 4);
    let b_q = vk_buf_create(B_alloc * n_q * 4);
    let b_k = vk_buf_create(B_alloc * kv_dim * 4);
    let b_k_rot = vk_buf_create(B_alloc * kv_dim * 4);
    let b_v = vk_buf_create(B_alloc * kv_dim * 4);
    let b_att = vk_buf_create(B_alloc * n_q * 4);
    let b_att_q8 = vk_buf_create(B_alloc * (n_q / 4) * 4);
    let b_att_db = vk_buf_create(B_alloc * (n_q / 8) * 4);
    let b_o_out = vk_buf_create(B_alloc * C * 4);
    let b_fg = vk_buf_create(B_alloc * H_ff * 4);
    let b_fu = vk_buf_create(B_alloc * H_ff * 4);
    let b_swi_q8 = vk_buf_create(B_alloc * (H_ff / 4) * 4);
    let b_swi_db = vk_buf_create(B_alloc * (H_ff / 8) * 4);
    let b_part_val = vk_buf_create(B_alloc * 256 * 4);
    let b_part_idx = vk_buf_create(B_alloc * 256 * 4);

    // Host-visible control & result buffers -> direct memcpy, 0 staging submits!
    df.b_tok_cfg = vk_buf_create_host(11 * 4);
    df.b_dyn_inj = vk_buf_create_host(8);
    df.b_dyn_drf = vk_buf_create_host(8);
    df.b_top16_val = vk_buf_create_host(B_alloc * 16 * 4);
    df.b_top16_idx = vk_buf_create_host(B_alloc * 16 * 4);
    df.b_sel_gate = vk_buf_create_host(B_alloc * sel_rank * 4);

    if b_k_cache < 0 || b_v_cache < 0 || df.b_feats < 0 || df.b_top16_val < 0 {
        print("llama.goose [DFlash-2]: VRAM activation/KV allocation failed");
        return false;
    }

    // 4. Build inject pipelines
    let c_kfc = df2_u32_1(K_fc as u32);
    df.p_feat_q8 = vk_pipe_create(SHADER_DF2_Q8_QUANT_B, 2, 2);
    vk_pipe_bind(df.p_feat_q8, [df.b_feats, c_kfc], [b_feat_q8, b_feat_db]);

    let c_fc = df2_u32_4(grps_fc as u32, C as u32, 0, 0);
    df.p_fc = vk_pipe_create(SHADER_DF2_GEMM_Q4_B4, 6, 1);
    vk_pipe_bind(df.p_fc, [b_feat_q8, b_feat_db, b_fc_q4, b_fc_sc, c_fc, df.b_dyn_inj], [b_inpg_raw]);

    let c_hn = df2_u32_2(C as u32, 0);
    df.p_hid_norm = vk_pipe_create(SHADER_DF2_RMSNORM_Q8_B, 3, 3);
    vk_pipe_bind(df.p_hid_norm, [b_inpg_raw, b_hid_norm, c_hn], [b_inpg, b_inpg_q8, b_inpg_db]);

    // 5. Build draft + per-layer inject pipelines
    df.p_embed = vk_pipe_create(SHADER_PULI_EMBED_Q4_1_FWHT, 4, 1);
    vk_pipe_bind(df.p_embed, [b_emb_q4, b_emb_dm, b_emb_in, df.b_tok_cfg], [b_h]);

    let c_nq = df2_u32_1(n_q as u32);
    let c_hff = df2_u32_1(H_ff as u32);

    for l in 0..L {
        let c_kv_gemm = df2_u32_4(grps_c as u32, kv_dim as u32, (l * kv_dim * grps_c) as u32, (l * kv_dim * (grps_c / 2)) as u32);
        df.p_inj_k[l] = vk_pipe_create(SHADER_DF2_GEMM_Q4_B4, 6, 1);
        vk_pipe_bind(df.p_inj_k[l], [b_inpg_q8, b_inpg_db, b_wk_q4, b_wk_sc, c_kv_gemm, df.b_dyn_inj], [b_k]);
        df.p_inj_v[l] = vk_pipe_create(SHADER_DF2_GEMM_Q4_B4, 6, 1);
        vk_pipe_bind(df.p_inj_v[l], [b_inpg_q8, b_inpg_db, b_wv_q4, b_wv_sc, c_kv_gemm, df.b_dyn_inj], [b_v]);
        let c_kv_inj = df2_u32_3(l as u32, KV_H as u32, max_seq as u32);
        df.p_inj_kv[l] = vk_pipe_create(SHADER_DF2_KV_INJECT, 6, 2);
        vk_pipe_bind(df.p_inj_kv[l], [b_k, b_v, b_k_norm, b_cossin, c_kv_inj, df.b_dyn_inj], [b_k_cache, b_v_cache]);

        let c_ln = df2_u32_2(C as u32, (l * C) as u32);
        df.p_in_norm[l] = vk_pipe_create(SHADER_DF2_RMSNORM_Q8_B, 3, 3);
        vk_pipe_bind(df.p_in_norm[l], [b_h, b_in_norm, c_ln], [b_hn, b_hn_q8, b_hn_db]);

        let c_cp = df2_u32_4(grps_c as u32, N_cproj as u32, (l * N_cproj * grps_c) as u32, (l * N_cproj * (grps_c / 2)) as u32);
        df.p_att_cproj[l] = vk_pipe_create(SHADER_DF2_GEMM_Q4_B4, 6, 1);
        vk_pipe_bind(df.p_att_cproj[l], [b_hn_q8, b_hn_db, b_att_cp_q4, b_att_cp_sc, c_cp, df.b_dyn_drf], [b_dyn]);

        let c_cb = df2_u32_2(C as u32, (l * 4 * C) as u32);
        df.p_att_cin[l] = vk_pipe_create(SHADER_DF2_CONV_IN_Q8_B, 4, 2);
        vk_pipe_bind(df.p_att_cin[l], [b_hn, b_dyn, b_att_cbase, c_cb], [b_hc_q8, b_hc_db]);

        let c_q = df2_u32_4(grps_c as u32, n_q as u32, (l * n_q * grps_c) as u32, (l * n_q * (grps_c / 2)) as u32);
        df.p_q[l] = vk_pipe_create(SHADER_DF2_GEMM_Q4_B4, 6, 1);
        vk_pipe_bind(df.p_q[l], [b_hc_q8, b_hc_db, b_wq_q4, b_wq_sc, c_q, df.b_dyn_drf], [b_q]);
        df.p_k[l] = vk_pipe_create(SHADER_DF2_GEMM_Q4_B4, 6, 1);
        vk_pipe_bind(df.p_k[l], [b_hc_q8, b_hc_db, b_wk_q4, b_wk_sc, c_kv_gemm, df.b_dyn_drf], [b_k]);
        df.p_v[l] = vk_pipe_create(SHADER_DF2_GEMM_Q4_B4, 6, 1);
        vk_pipe_bind(df.p_v[l], [b_hc_q8, b_hc_db, b_wv_q4, b_wv_sc, c_kv_gemm, df.b_dyn_drf], [b_v]);

        df.p_kv_prep[l] = vk_pipe_create(SHADER_DF2_KV_BLK_PREP, 5, 1);
        vk_pipe_bind(df.p_kv_prep[l], [b_k, b_k_norm, b_cossin, c_kv_inj, df.b_dyn_drf], [b_k_rot]);

        let c_att = df2_u32_4(l as u32, H as u32, KV_H as u32, max_seq as u32);
        df.p_attn[l] = vk_pipe_create(SHADER_DF2_BIDIR_ATTN_B, 9, 1);
        vk_pipe_bind(df.p_attn[l], [b_q, b_k_rot, b_v, b_q_norm, b_cossin, c_att, df.b_dyn_drf, b_k_cache, b_v_cache], [b_att]);

        df.p_att_q8[l] = vk_pipe_create(SHADER_DF2_Q8_QUANT_B, 2, 2);
        vk_pipe_bind(df.p_att_q8[l], [b_att, c_nq], [b_att_q8, b_att_db]);

        let c_o = df2_u32_4(grps_q as u32, C as u32, (l * C * grps_q) as u32, (l * C * (grps_q / 2)) as u32);
        df.p_o[l] = vk_pipe_create(SHADER_DF2_GEMM_Q4_B4, 6, 1);
        vk_pipe_bind(df.p_o[l], [b_att_q8, b_att_db, b_wo_q4, b_wo_sc, c_o, df.b_dyn_drf], [b_o_out]);

        df.p_att_cout[l] = vk_pipe_create(SHADER_DF2_CONV_OUT_RES_B, 4, 1);
        vk_pipe_bind(df.p_att_cout[l], [b_o_out, b_dyn, b_att_cbase, c_cb], [b_h]);

        df.p_post_norm[l] = vk_pipe_create(SHADER_DF2_RMSNORM_Q8_B, 3, 3);
        vk_pipe_bind(df.p_post_norm[l], [b_h, b_post_norm, c_ln], [b_hn, b_hn_q8, b_hn_db]);

        df.p_mlp_cproj[l] = vk_pipe_create(SHADER_DF2_GEMM_Q4_B4, 6, 1);
        vk_pipe_bind(df.p_mlp_cproj[l], [b_hn_q8, b_hn_db, b_mlp_cp_q4, b_mlp_cp_sc, c_cp, df.b_dyn_drf], [b_dyn]);

        df.p_mlp_cin[l] = vk_pipe_create(SHADER_DF2_CONV_IN_Q8_B, 4, 2);
        vk_pipe_bind(df.p_mlp_cin[l], [b_hn, b_dyn, b_mlp_cbase, c_cb], [b_hc_q8, b_hc_db]);

        let c_ff = df2_u32_4(grps_c as u32, H_ff as u32, (l * H_ff * grps_c) as u32, (l * H_ff * (grps_c / 2)) as u32);
        df.p_fg[l] = vk_pipe_create(SHADER_DF2_GEMM_Q4_B4, 6, 1);
        vk_pipe_bind(df.p_fg[l], [b_hc_q8, b_hc_db, b_fg_q4, b_fg_sc, c_ff, df.b_dyn_drf], [b_fg]);
        df.p_fu[l] = vk_pipe_create(SHADER_DF2_GEMM_Q4_B4, 6, 1);
        vk_pipe_bind(df.p_fu[l], [b_hc_q8, b_hc_db, b_fu_q4, b_fu_sc, c_ff, df.b_dyn_drf], [b_fu]);

        df.p_swi_q8[l] = vk_pipe_create(SHADER_DF2_SWIGLU_Q8_B, 3, 2);
        vk_pipe_bind(df.p_swi_q8[l], [b_fg, b_fu, c_hff], [b_swi_q8, b_swi_db]);

        let c_dn = df2_u32_4(grps_ff as u32, C as u32, (l * C * grps_ff) as u32, (l * C * (grps_ff / 2)) as u32);
        df.p_dn[l] = vk_pipe_create(SHADER_DF2_GEMM_Q4_B4, 6, 1);
        vk_pipe_bind(df.p_dn[l], [b_swi_q8, b_swi_db, b_fd_q4, b_fd_sc, c_dn, df.b_dyn_drf], [b_o_out]);

        df.p_mlp_cout[l] = vk_pipe_create(SHADER_DF2_CONV_OUT_RES_B, 4, 1);
        vk_pipe_bind(df.p_mlp_cout[l], [b_o_out, b_dyn, b_mlp_cbase, c_cb], [b_h]);
    }

    df.p_final_norm = vk_pipe_create(SHADER_DF2_RMSNORM_Q8_B, 3, 3);
    vk_pipe_bind(df.p_final_norm, [b_h, b_final_norm, c_hn], [b_hn, b_hn_q8, b_hn_db]);

    let c_sel = df2_u32_4(grps_c as u32, sel_rank as u32, 0, 0);
    df.p_sel_gate = vk_pipe_create(SHADER_DF2_GEMM_Q4_B4, 6, 1);
    vk_pipe_bind(df.p_sel_gate, [b_hn_q8, b_hn_db, b_sel_q4, b_sel_sc, c_sel, df.b_dyn_drf], [df.b_sel_gate]);

    let c_lm_in = df2_u32_2(0, C as u32);
    df.p_lm_fwht = vk_pipe_create(SHADER_PULI_SCALE_FWHT_Q8, 3, 2);
    vk_pipe_bind(df.p_lm_fwht, [b_hn, b_out_in, c_lm_in], [b_hc_q8, b_hc_db]);

    let c_lm = df2_u32_2(grps_c as u32, V as u32);
    df.p_lm = df2_pipe_lm(B);
    vk_pipe_bind(df.p_lm, [b_hc_q8, b_hc_db, b_out_q4, b_out_dm, c_lm], [b_logits]);

    let c_arg = df2_u32_1(V as u32);
    df.p_topk1 = vk_pipe_create(SHADER_DF2_TOPK16_P1, 2, 2);
    vk_pipe_bind(df.p_topk1, [b_logits, c_arg], [b_part_val, b_part_idx]);
    df.p_topk2 = vk_pipe_create(SHADER_DF2_TOPK16_P2, 2, 2);
    vk_pipe_bind(df.p_topk2, [b_part_val, b_part_idx], [df.b_top16_val, df.b_top16_idx]);

    return true;
}

fn df2_record_inject(df: const DFlash2State&, n_acc: i64) {
    let tiles = (n_acc + 3) / 4;
    let fc_q_wgs = (5 * df.C + 255) / 256;
    vk_cmd_dispatch(df.p_feat_q8, fc_q_wgs, n_acc, 1); vk_cmd_barrier();
    vk_cmd_dispatch(df.p_fc, (df.C + 3) / 4, tiles, 1); vk_cmd_barrier();
    vk_cmd_dispatch(df.p_hid_norm, 1, n_acc, 1); vk_cmd_barrier();
    let kv_wgs = (df.kv_dim + 3) / 4;
    for l in 0..df.n_layers {
        vk_cmd_dispatch(df.p_inj_k[l], kv_wgs, tiles, 1);
        vk_cmd_dispatch(df.p_inj_v[l], kv_wgs, tiles, 1); vk_cmd_barrier();
        vk_cmd_dispatch(df.p_inj_kv[l], df.KV_H, n_acc, 1); vk_cmd_barrier();
    }
}

fn df2_record_draft(df: const DFlash2State&) {
    let B = df.B;
    let tiles = df.B_tiles;
    let c_wgs_512 = df.C / 512;
    let c_wgs_256 = (df.C + 255) / 256;
    let n_cproj = 4 * (df.C / 16);
    let cp_wgs = (n_cproj + 3) / 4;
    let q_wgs = (df.n_q + 3) / 4;
    let kv_wgs = (df.kv_dim + 3) / 4;
    let c_gemm_wgs = (df.C + 3) / 4;
    let ff_gemm_wgs = (df.H_ff + 3) / 4;
    let nq_q8_wgs = (df.n_q + 255) / 256;
    let ff_q8_wgs = (df.H_ff + 255) / 256;
    let lm_wgs = (df.V + 3) / 4;

    vk_cmd_dispatch(df.p_embed, c_wgs_512, B, 1); vk_cmd_barrier();
    for l in 0..df.n_layers {
        vk_cmd_dispatch(df.p_in_norm[l], 1, B, 1); vk_cmd_barrier();
        vk_cmd_dispatch(df.p_att_cproj[l], cp_wgs, tiles, 1); vk_cmd_barrier();
        vk_cmd_dispatch(df.p_att_cin[l], c_wgs_256, B, 1); vk_cmd_barrier();
        vk_cmd_dispatch(df.p_q[l], q_wgs, tiles, 1);
        vk_cmd_dispatch(df.p_k[l], kv_wgs, tiles, 1);
        vk_cmd_dispatch(df.p_v[l], kv_wgs, tiles, 1); vk_cmd_barrier();
        vk_cmd_dispatch(df.p_kv_prep[l], df.KV_H, B, 1); vk_cmd_barrier();
        vk_cmd_dispatch(df.p_attn[l], df.H, B, 1); vk_cmd_barrier();
        vk_cmd_dispatch(df.p_att_q8[l], nq_q8_wgs, B, 1); vk_cmd_barrier();
        vk_cmd_dispatch(df.p_o[l], c_gemm_wgs, tiles, 1); vk_cmd_barrier();
        vk_cmd_dispatch(df.p_att_cout[l], c_wgs_256, B, 1); vk_cmd_barrier();

        vk_cmd_dispatch(df.p_post_norm[l], 1, B, 1); vk_cmd_barrier();
        vk_cmd_dispatch(df.p_mlp_cproj[l], cp_wgs, tiles, 1); vk_cmd_barrier();
        vk_cmd_dispatch(df.p_mlp_cin[l], c_wgs_256, B, 1); vk_cmd_barrier();
        vk_cmd_dispatch(df.p_fg[l], ff_gemm_wgs, tiles, 1);
        vk_cmd_dispatch(df.p_fu[l], ff_gemm_wgs, tiles, 1); vk_cmd_barrier();
        vk_cmd_dispatch(df.p_swi_q8[l], ff_q8_wgs, B, 1); vk_cmd_barrier();
        vk_cmd_dispatch(df.p_dn[l], c_gemm_wgs, tiles, 1); vk_cmd_barrier();
        vk_cmd_dispatch(df.p_mlp_cout[l], c_wgs_256, B, 1); vk_cmd_barrier();
    }
    vk_cmd_dispatch(df.p_final_norm, 1, B, 1); vk_cmd_barrier();
    if df.has_selector {
        vk_cmd_dispatch(df.p_sel_gate, 64, tiles, 1);
    }
    vk_cmd_dispatch(df.p_lm_fwht, c_wgs_512, B, 1); vk_cmd_barrier();
    vk_cmd_dispatch(df.p_lm, lm_wgs, 1, 1); vk_cmd_barrier();
    vk_cmd_dispatch(df.p_topk1, 64, B, 1); vk_cmd_barrier();
    vk_cmd_dispatch(df.p_topk2, 1, B, 1);
}

// 256-rank bilinear candidate_selector path walk on CPU (~2 us per block, exact BF16 codebooks).
fn df2_select_path(
    df: const DFlash2State&,
    raw: const u8[:],
    anchor: u32,
    top_val: const f32[:],
    top_idx: const u32[:],
    gate: const f32[:],
    out_draft: u32[:]
) {
    out_draft[0] = anchor;
    if !df.has_selector {
        for p in 1..df.B { out_draft[p] = top_idx[p * 16]; }
        return;
    }
    var cond: f32[256] = [0.0; 256];
    var pred: i64 = anchor;
    for p in 1..df.B {
        let p_off = df.pred_cb_base + pred * 512;
        let g_off = p * 256;
        for r in 0..256 {
            let u: i64 = raw[p_off + r * 2] | ((raw[p_off + r * 2 + 1] as i64) << 8);
            cond[r] = df.bf16_lut[u] * gate[g_off + r];
        }
        var best_sc: f32 = -1.0e9;
        var best_tok: u32 = top_idx[p * 16];
        for k in 0..16 {
            let cand: i64 = top_idx[p * 16 + k];
            let s_off = df.succ_cb_base + cand * 512;
            var dot: f32 = 0.0;
            for r in 0..256 {
                let u: i64 = raw[s_off + r * 2] | ((raw[s_off + r * 2 + 1] as i64) << 8);
                dot = dot + cond[r] * df.bf16_lut[u];
            }
            let sc = top_val[p * 16 + k] + dot;
            if sc > best_sc {
                best_sc = sc;
                best_tok = cand as u32;
            }
        }
        out_draft[p] = best_tok;
        pred = best_tok;
    }
}
