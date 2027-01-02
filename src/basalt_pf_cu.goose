// llama.goose: Native Blackwell sm_120a 1-Chunk Hybrid Prefill Engine for Qwen4-35B-A3B.
//
// Processes up to 16,896 tokens in ONE single pass per layer:
//   - Dense / GDN / QSA / HC / PLE / Shared run in B_sub<=512 micro-batches via native
//     sm_120a INT8/FP16 Tensor Cores (`mma.sync.m16n8k32.s8` / `mma.sync.m16n8k16.f16`)
//     reusing existing B=512 scratch buffers.
//   - MoE runs ONCE per layer across all B_big tokens via native Blackwell FP4 Tensor Cores
//     (`OMMA.SF.16864`) with ping-pong 2x32 PCIe 5.0 DMA staging, cutting cold-expert traffic
//     by 17x on 16K prefill.
//   - Temporarily borrows ~425 tail slots of `b_exp0` (backed up via 1 async D2H copy
//     overlapped with CPU embed/PLE lookup, restored via 1 async H2D copy overlapped with
//     DFlash-2 KV injection) -> ZERO permanent VRAM cost for decode!

import std;
import vk_compute from "da-z/goose-gpu@v0.3.0";
import basalt_ptx from "../gpu/basalt_ptx";
import basalt_cu_pf_ptx from "../gpu/basalt_cu_pf_ptx";
import basalt_cu_ix_ptx from "../gpu/basalt_cu_ix_ptx";
import qwen_df2_ptx from "../gpu/qwen_df2_ptx";
import tensor from "da-z/goose-tensor@v0.3.0";

// Blocks scored by one workgroup of basalt_cu_ix_score
const IX_SPLIT: i64 = 1024;
// Sparse attention starts above this many cells; up to here the best 512 blocks are all blocks
const IX_DENSE_MAX: i64 = 2051;
// Longest block list of one query: 512 blocks + the unfinished one, rounded up to 16
const IX_LIST1: i64 = 528;
// The same for the union of 16 adjacent queries: 16 * 512 blocks + up to 5 unfinished ones
const IX_LIST16: i64 = 8208;

struct BslPfCuRefs {
    max_seq: i64,
    host_bank_cap: i64,
    blob_bytes: i64,
    has_df: bool,
    df_b_dyn_inj: i64,
    df_b_fc_q: i64, df_b_fc_s: i64, df_b_norms: i64, df_b_kn: i64,
    df_b_k_q: i64, df_b_k_s: i64, df_b_v_q: i64, df_b_v_s: i64,
    df_b_cossin: i64, df_b_k_cache: i64, df_b_v_cache: i64,
    // Model weights & state
    b_hc_norm: i64, b_hc_inj: i64,
    b_hc_dn_w: i64, b_hc_dn_s: i64,
    b_hc_up_w: i64, b_hc_up_s: i64,
    b_ple_k: i64, b_ple_v: i64, b_ple_nq: i64, b_ple_nk: i64, b_ple_nc: i64, b_ple_cw: i64,
    b_ple_cst: i64,
    b_gdn_qkv_w: i64, b_gdn_qkv_s: i64, b_gdn_ba: i64,
    b_gdn_conv: i64, b_gdn_prm: i64, b_gdn_out_w: i64, b_gdn_out_s: i64,
    b_gdn_cst: i64, b_gdn_sst: i64,
    b_att_q_w: i64, b_att_q_s: i64, b_att_k_w: i64, b_att_k_s: i64,
    b_att_v_w: i64, b_att_v_s: i64, b_att_o_w: i64, b_att_o_s: i64,
    b_att_qkn: i64, b_cossin: i64, b_k_cache: i64, b_v_cache: i64,
    b_router: i64, b_sh_gate: i64,
    b_sh_g_w: i64, b_sh_g_s: i64, b_sh_u_w: i64, b_sh_u_s: i64, b_sh_d_w: i64, b_sh_d_s: i64,
    b_slot_map: i64, b_rd_cfg: i64, b_pos_buf: i64,
    b_exp0: i64, b_exp4: i64, b_exp5: i64, b_exp_dma: i64,
    // Existing B=512 scratch buffers reused for B_sub<=512 micro-batches
    b64_res_hc: i64, b64_ple_in: i64,
    b64_hc_n: i64, b64_hc_ds: i64, b64_inj4: i64,
    b64_cur: i64, b64_blk_out: i64,
    b64_qkvz: i64, b64_ba: i64, b64_ssm_w: i64, b64_mid_f32: i64,
    b64_att_q: i64, b64_att_k: i64, b64_att_v: i64,
    b64_rt_log: i64, b64_moe_mid: i64, b64_dn_tmp: i64,
    b64_sh_out: i64, b64_sh_gt: i64,
    b64_ple_ko: i64, b64_ple_vo: i64, b64_ple_gn: i64,
    b64_tfeat: i64,
    // Sparse attention: projections, norms, pooled keys, ring of recent raw keys (b_ix_pool = -1: dense only)
    b_ix_q_w: i64, b_ix_q_s: i64, b_ix_k_w: i64, b_ix_k_s: i64, b_ix_nrm: i64,
    b_ix_pool: i64, b_ix_ring: i64, ix_max_blk: i64,
}

root struct BslPfCu {
    ok: bool,
    // Native Blackwell sm_120a prefill pipelines
    p_quant_tok: i64,
    p_gemm_i8_big: i64,
    p_gemm_i8_128: i64,
    p_gemm_i8_sm: i64,
    p_gemm_f16: i64,
    p_gemm_f16_thin: i64,
    p_hc_cn_inj: i64,
    p_hc_dn_sk8: i64,
    p_hc_dn_red: i64,
    p_hc_up_mix: i64,
    p_sh_swiglu: i64,
    p_res_bf16: i64,
    p_rt_top8: i64,
    p_moe_cnt: i64,
    p_moe_bld: i64,
    p_moe_sct: i64,
    p_moe_gu: i64,
    p_moe_dn: i64,
    // Existing B=512 CUDA PTX pipelines reused per micro-batch
    p_ple_gn: i64,
    p_ple_conv: i64,
    p_ple_cmt: i64,
    p_hc_inj: i64,
    p_gdn_p: i64,
    p_gdn_r: i64,
    p_gdn_n: i64,
    p_kvw: i64,
    p_qa: i64,
    p_kvw_f16: i64,
    p_qa_f16: i64,
    p_q8_to_kvi8: i64,
    p_ix_app: i64,
    p_ix_qn: i64,
    p_ix_sc: i64,
    p_ix_sel: i64,
    p_ix_un: i64,
    p_ix_fl: i64,
    p_ix_al: i64,
    p_sg: i64,
    p_gemm_q8_0: i64,
    p_df_norm: i64,
    p_df_kvinj: i64,
    // Double-buffered VRAM cfg ring (2 x 1024 slots x 64 B, bulk-copied once/layer from pinned host -> zero PCIe stall!)
    b_cfg_ring: i64,
    b_cfg_ring_h: i64,
    cfg_a: i64[>..],
    cfg_base: i64,
    cfg_cur: i64,
    cfg_flushed: i64,
    // MoE metadata & ping-pong cold tile descriptors (VRAM mirrors for L2-cached GPU reads!)
    b_hot_meta: i64,
    b_hot_meta_d: i64,
    b_cold_info: i64,
    b_dma_meta_h: i64[4],
    b_dma_meta_d: i64[4],
    dma_tile_stride: i64, dma_meta_bytes: i64,
    b_dma_smap: i64[4],
    b_dma_n: i64[4],
    b_dma_eid: i64[4],
    b_dma_off: i64[4],
    b_dma_cnt: i64[4],
    tile_cap: i64,
    // Growable pinned host chunk buffers
    nv_cap: i64,
    lend_cap: i64,
    b_emb_host: i64,
    b_ple_host: i64,
    b_tfeat_host: i64,
    b_exp_backup: i64,
    // Scratch CPU arrays for DMA tile building & pre-streaming
    cold_info_h: u32[>..],
    dma_smap_h: u32[>..],
    dma_eid_h: u32[>..],
    dma_off_h: u32[>..],
    dma_cnt_h: u32[>..],
}

fn pf_align256(x: i64) -> i64 {
    return ((x + 255) / 256) * 256;
}

fn bsl_pf_cu_init(pf: BslPfCu&) -> bool {
    if pf.ok { return true; }
    if vk_is_cuda() == 0 || vk_cuda_cc() != 120 { return false; }

    pf.p_quant_tok   = vk_pipe_create(SHADER_BASALT_CU_PF_QUANT_TOK_PTX, 3, 4);
    pf.p_gemm_i8_big = vk_pipe_create(SHADER_BASALT_CU_PF_GEMM_I8_128X64_PTX, 5, 1);
    pf.p_gemm_i8_128 = vk_pipe_create(SHADER_BASALT_CU_PF_GEMM_I8_128X128_PTX, 5, 1);
    pf.p_gemm_i8_sm  = vk_pipe_create(SHADER_BASALT_CU_PF_GEMM_I8_32X32_PTX, 5, 1);
    pf.p_gemm_f16    = vk_pipe_create(SHADER_BASALT_CU_PF_GEMM_F16_MMA_PTX, 3, 1);
    pf.p_gemm_f16_thin = vk_pipe_create(SHADER_BASALT_CU_PF_GEMM_F16_THIN_PTX, 3, 1);
    pf.p_hc_cn_inj   = vk_pipe_create(SHADER_BASALT_CU_PF_HC_CN_ONLY_PTX, 4, 3);
    pf.p_hc_dn_sk8   = vk_pipe_create(SHADER_BASALT_CU_PF_HC_DN_SK8_PTX, 3, 1);
    pf.p_hc_dn_red   = vk_pipe_create(SHADER_BASALT_CU_PF_HC_DN_RED_Q8_PTX, 4, 2);
    pf.p_hc_up_mix   = vk_pipe_create(SHADER_BASALT_CU_PF_HC_UP_MIX_PTX, 7, 1);
    pf.p_sh_swiglu   = vk_pipe_create(SHADER_BASALT_CU_PF_SH_SWIGLU_TOK_PTX, 4, 2);
    pf.p_res_bf16    = vk_pipe_create(SHADER_BASALT_CU_PF_RES_BF16_F32_PTX, 1, 2);
    pf.p_rt_top8     = vk_pipe_create(SHADER_BASALT_CU_PF_ROUTER_TOP8_PTX, 4, 2);
    pf.p_moe_cnt     = vk_pipe_create(SHADER_BASALT_CU_PF_MOE_COUNT_PTX, 2, 2);
    pf.p_moe_bld     = vk_pipe_create(SHADER_BASALT_CU_PF_MOE_BUILD_PTX, 3, 7);
    pf.p_moe_sct     = vk_pipe_create(SHADER_BASALT_CU_PF_MOE_SCATTER_PTX, 3, 3);
    pf.p_moe_gu      = vk_pipe_create(SHADER_BASALT_CU_PF_MOE_FP4_GU_PTX, 9, 1);
    pf.p_moe_dn      = vk_pipe_create(SHADER_BASALT_CU_PF_MOE_FP4_DN_PTX, 10, 1);

    pf.p_ple_gn   = vk_pipe_create(SHADER_BASALT_PLE_GN_B64_PTX, 6, 2);
    pf.p_ple_conv = vk_pipe_create(SHADER_BASALT_PLE_CONV_B64_PTX, 4, 1);
    pf.p_ple_cmt  = vk_pipe_create(SHADER_BASALT_PLE_COMMIT_B64_PTX, 2, 1);
    pf.p_hc_inj   = vk_pipe_create(SHADER_BASALT_CU_PF_HC_INJ_ONLY_PTX, 4, 1);
    pf.p_gdn_p    = vk_pipe_create(SHADER_BASALT_CU_PF_GDN_WY_PREP_PTX, 7, 2);
    pf.p_gdn_r    = vk_pipe_create(SHADER_BASALT_CU_PF_GDN_WY_RECUR_PTX, 4, 2);
    pf.p_gdn_n    = vk_pipe_create(SHADER_BASALT_CU_PF_GDN_NORM_BF16_Q8_PTX, 5, 3);
    pf.p_kvw      = vk_pipe_create(SHADER_BASALT_QSA_KV_WRITE_F16_PTX, 6, 2);
    pf.p_qa       = vk_pipe_create(SHADER_BASALT_QSA_ATTN_F16_FLASH_PTX, 7, 1);
    pf.p_kvw_f16  = vk_pipe_create(SHADER_BASALT_CU_PF_KVW_PTX, 6, 4);
    pf.p_qa_f16   = vk_pipe_create(SHADER_BASALT_CU_PF_QSA_FLASH_PTX, 7, 1);
    pf.p_q8_to_kvi8 = vk_pipe_create(SHADER_BASALT_CU_PF_Q8_TO_KVI8_PTX, 3, 2);
    pf.p_ix_app   = vk_pipe_create(SHADER_BASALT_CU_IX_APPEND_PTX, 5, 2);
    pf.p_ix_qn    = vk_pipe_create(SHADER_BASALT_CU_IX_QNORM_PTX, 5, 1);
    pf.p_ix_sc    = vk_pipe_create(SHADER_BASALT_CU_IX_SCORE_PTX, 4, 1);
    pf.p_ix_sel   = vk_pipe_create(SHADER_BASALT_CU_IX_SELECT_PTX, 3, 1);
    pf.p_ix_un    = vk_pipe_create(SHADER_BASALT_CU_IX_UNION_PTX, 3, 2);
    pf.p_ix_fl    = vk_pipe_create(SHADER_BASALT_CU_IX_FLASH_PTX, 9, 1);
    pf.p_ix_al    = vk_pipe_create(SHADER_BASALT_CU_IX_ATTN_LIST_PTX, 9, 2);
    pf.p_sg       = tensor_pipe_gemm_f16_wide();
    pf.p_gemm_q8_0 = vk_pipe_create(SHADER_BASALT_CU_PF_GEMM_Q8_0_PTX, 5, 1);
    pf.p_df_norm  = vk_pipe_create(SHADER_QDF2_RMSNORM_F32_B512_PTX, 4, 1);
    pf.p_df_kvinj = vk_pipe_create(SHADER_QDF2_KV_INJECT_PTX, 6, 2);

    if pf.p_quant_tok < 0 || pf.p_gemm_i8_big < 0 || pf.p_gemm_i8_128 < 0 || pf.p_gemm_i8_sm < 0 || pf.p_gemm_f16 < 0 || pf.p_gemm_f16_thin < 0 || pf.p_hc_cn_inj < 0 || pf.p_hc_dn_sk8 < 0 || pf.p_hc_dn_red < 0 || pf.p_hc_inj < 0 || pf.p_hc_up_mix < 0 || pf.p_moe_gu < 0 || pf.p_moe_dn < 0 || pf.p_q8_to_kvi8 < 0 || pf.p_ix_app < 0 || pf.p_ix_qn < 0 || pf.p_ix_sc < 0 || pf.p_ix_sel < 0 || pf.p_ix_un < 0 || pf.p_ix_fl < 0 || pf.p_ix_al < 0 || pf.p_sg < 0 || pf.p_gemm_q8_0 < 0 {
        return false;
    }

    pf.b_cfg_ring_h = vk_buf_create_host(2048 * 64);
    pf.b_cfg_ring   = vk_buf_create(2048 * 64);
    if pf.b_cfg_ring_h < 0 || pf.b_cfg_ring < 0 { return false; }
    pf.cfg_a.resize(2048, -1);
    for i in 0..2048 {
        pf.cfg_a[i] = vk_buf_alias(pf.b_cfg_ring, i * 64, 64);
        if pf.cfg_a[i] < 0 { return false; }
    }
    pf.b_hot_meta   = vk_buf_create_host(2 * 4);
    pf.b_hot_meta_d = vk_buf_create(16);
    pf.b_cold_info  = vk_buf_create_host(256 * 4 * 4);
    pf.cold_info_h.resize(256 * 4, 0);
    pf.dma_smap_h.resize(256, 0);
    pf.ok = true;
    return true;
}

fn pf_cfg_reset(pf: BslPfCu&, base: i64) {
    pf.cfg_base = base;
    pf.cfg_cur = 0;
    pf.cfg_flushed = 0;
}

fn pf_cfg_flush(pf: BslPfCu&) {
    if pf.cfg_cur > pf.cfg_flushed {
        let off = (pf.cfg_base + pf.cfg_flushed) * 64;
        let sz  = (pf.cfg_cur - pf.cfg_flushed) * 64;
        let _ = vk_cmd_copy_buffer_raw(pf.b_cfg_ring_h, off, pf.b_cfg_ring, off, sz);
        pf.cfg_flushed = pf.cfg_cur;
    }
}

fn pf_next_cfg_idx(pf: BslPfCu&) -> i64 {
    let idx = pf.cfg_base + pf.cfg_cur;
    pf.cfg_cur = pf.cfg_cur + 1;
    return idx;
}

fn pf_cfg1(pf: BslPfCu&, a: u32) -> i64 {
    let idx = pf_next_cfg_idx(pf);
    let _ = vk_upload_u32_at(pf.b_cfg_ring_h, idx * 64, [a]);
    return pf.cfg_a[idx];
}

fn pf_cfg2(pf: BslPfCu&, a: u32, c: u32) -> i64 {
    let idx = pf_next_cfg_idx(pf);
    let _ = vk_upload_u32_at(pf.b_cfg_ring_h, idx * 64, [a, c]);
    return pf.cfg_a[idx];
}

fn pf_cfg4(pf: BslPfCu&, a: u32, c: u32, d: u32, e: u32) -> i64 {
    let idx = pf_next_cfg_idx(pf);
    let _ = vk_upload_u32_at(pf.b_cfg_ring_h, idx * 64, [a, c, d, e]);
    return pf.cfg_a[idx];
}

fn pf_cfg6(pf: BslPfCu&, a: u32, c: u32, d: u32, e: u32, f: u32, g: u32) -> i64 {
    let idx = pf_next_cfg_idx(pf);
    let _ = vk_upload_u32_at(pf.b_cfg_ring_h, idx * 64, [a, c, d, e, f, g]);
    return pf.cfg_a[idx];
}

fn pf_cfg8(pf: BslPfCu&, a: u32, c: u32, d: u32, e: u32, f: u32, g: u32, h: u32, i: u32) -> i64 {
    let idx = pf_next_cfg_idx(pf);
    let _ = vk_upload_u32_at(pf.b_cfg_ring_h, idx * 64, [a, c, d, e, f, g, h, i]);
    return pf.cfg_a[idx];
}

fn bsl_pf_cu_ensure_host(
    pf: BslPfCu&, nv: i64, n_lend: i64, max_tiles: i64, blob_bytes: i64, need_tfeat: bool
) -> bool {
    // Too little lockable RAM is not fatal here: the caller reads the prompt in smaller steps instead
    if max_tiles > pf.tile_cap {
        pf.tile_cap = 0;
        let ts = pf_align256(max_tiles * 4);
        let mb = 1280 + 3 * ts;
        for s in 0..4 {
            if pf.b_dma_smap[s] >= 0 { let _ = vk_buf_free(pf.b_dma_smap[s]); pf.b_dma_smap[s] = -1; }
            if pf.b_dma_n[s] >= 0    { let _ = vk_buf_free(pf.b_dma_n[s]); pf.b_dma_n[s] = -1; }
            if pf.b_dma_eid[s] >= 0  { let _ = vk_buf_free(pf.b_dma_eid[s]); pf.b_dma_eid[s] = -1; }
            if pf.b_dma_off[s] >= 0  { let _ = vk_buf_free(pf.b_dma_off[s]); pf.b_dma_off[s] = -1; }
            if pf.b_dma_cnt[s] >= 0  { let _ = vk_buf_free(pf.b_dma_cnt[s]); pf.b_dma_cnt[s] = -1; }
            if pf.b_dma_meta_h[s] >= 0 { let _ = vk_buf_free(pf.b_dma_meta_h[s]); pf.b_dma_meta_h[s] = -1; }
            if pf.b_dma_meta_d[s] >= 0 { let _ = vk_buf_free(pf.b_dma_meta_d[s]); pf.b_dma_meta_d[s] = -1; }
            pf.b_dma_meta_h[s] = vk_buf_try_create_host(mb);
            pf.b_dma_meta_d[s] = vk_buf_create(mb);
            if pf.b_dma_meta_h[s] < 0 || pf.b_dma_meta_d[s] < 0 { return false; }
            pf.b_dma_smap[s] = vk_buf_alias(pf.b_dma_meta_d[s], 0, 256 * 4);
            pf.b_dma_n[s]    = vk_buf_alias(pf.b_dma_meta_d[s], 1024, 4);
            pf.b_dma_eid[s]  = vk_buf_alias(pf.b_dma_meta_d[s], 1280, max_tiles * 4);
            pf.b_dma_off[s]  = vk_buf_alias(pf.b_dma_meta_d[s], 1280 + ts, max_tiles * 4);
            pf.b_dma_cnt[s]  = vk_buf_alias(pf.b_dma_meta_d[s], 1280 + 2 * ts, max_tiles * 4);
            if pf.b_dma_cnt[s] < 0 { return false; }
        }
        pf.dma_tile_stride = ts;
        pf.dma_meta_bytes = mb;
        pf.dma_eid_h.resize(max_tiles, 0);
        pf.dma_off_h.resize(max_tiles, 0);
        pf.dma_cnt_h.resize(max_tiles, 0);
        pf.tile_cap = max_tiles;
    }
    if nv > pf.nv_cap {
        pf.nv_cap = 0;
        if pf.b_emb_host >= 0 { let _ = vk_buf_free(pf.b_emb_host); pf.b_emb_host = -1; }
        if pf.b_ple_host >= 0 { let _ = vk_buf_free(pf.b_ple_host); pf.b_ple_host = -1; }
        pf.b_emb_host = vk_buf_try_create_host(nv * 2048 * 4);
        pf.b_ple_host = vk_buf_try_create_host(nv * 2048 * 4);
        if pf.b_emb_host < 0 || pf.b_ple_host < 0 { return false; }
        pf.nv_cap = nv;
    }
    if n_lend > pf.lend_cap {
        pf.lend_cap = 0;
        if pf.b_exp_backup >= 0 { let _ = vk_buf_free(pf.b_exp_backup); pf.b_exp_backup = -1; }
        pf.b_exp_backup = vk_buf_try_create_host(n_lend * blob_bytes);
        if pf.b_exp_backup < 0 { return false; }
        pf.lend_cap = n_lend;
    }
    return true;
}

// Split nv tokens into micro-batches of <=512 tokens with every non-final span a multiple of 16
// and every span >=16 (guaranteeing GDN conv3 >=3 and PLE conv9 >=9 invariants).
fn bsl_pf_cu_build_mbs(nv: i64, mb_off: i64[>..]&, mb_len: i64[>..]&) -> i64 {
    mb_off.resize(0, 0);
    mb_len.resize(0, 0);
    var cur: i64 = 0;
    while cur < nv {
        let rem = nv - cur;
        var take: i64 = 512;
        if rem <= 512 {
            take = rem;
        } else if rem < 528 {
            take = 256;
        }
        mb_off.push(cur);
        mb_len.push(take);
        cur = cur + take;
    }
    return mb_off.len;
}

// Sparse attention shapes for a chunk: blocks per score row, list entries per group, queries per group.
// The INT8 prompt kernel takes 16 queries per list; the unaligned fallback takes one.
fn bsl_pf_cu_ix_dims(total_kv: i64, use_bf16_q: bool) -> i64, i64, i64 {
    let stride = (total_kv + 127) / 128 * 32;
    if !use_bf16_q { return stride, IX_LIST1, 1; }
    return stride, (if stride < IX_LIST16 { stride } else { IX_LIST16 }) + 16, 16;
}

// Block lists live in cur_nv, which is free until the FFN half of the layer
fn bsl_pf_cu_cur_nv_bytes(pos0: u32, nv: i64, use_bf16_q: bool) -> i64 {
    let _, ent, g = bsl_pf_cu_ix_dims((pos0 as i64) + nv, use_bf16_q);
    let b_qsa = if nv > 4032 { 4032 } else { nv };
    let groups = (b_qsa + g - 1) / g;
    let need = pf_align256(groups * ent * 4) + groups * 4;
    return if need > nv * 288 * 4 { need } else { nv * 288 * 4 };
}

fn bsl_pf_cu_work_bytes(nv: i64, use_bf16_q: bool) -> i64 {
    let b_hc  = if nv > 2048 { 2048 } else { nv };
    let b_qsa = if nv > 4032 { 4032 } else { nv };
    let q_row_u32: i64 = if use_bf16_q { 4096 } else { 8192 };
    let w_hc  = pf_align256(b_hc * 2048 * 4) + pf_align256(b_hc * 8192) + pf_align256(b_hc * 2048 * 4);
    let w_gdn = pf_align256(b_hc * 6144 * 4) + pf_align256(b_hc * 4096);
    let w_qsa = pf_align256(b_qsa * q_row_u32 * 4) + pf_align256(b_qsa * 4096 * 4);
    let w_moe = pf_align256(nv * 8 * 72 * 4); // mid_nv aliases work_off during MoE!
    var wm = if w_hc > w_gdn { w_hc } else { w_gdn };
    if w_qsa > wm { wm = w_qsa; }
    if w_moe > wm { wm = w_moe; }
    return wm;
}

fn bsl_pf_cu_calc_vram_bytes(pos0: u32, nv: i64, max_tiles: i64, L: i64, has_df: bool, use_bf16_q: bool) -> i64 {
    let b_hc  = if nv > 2048 { 2048 } else { nv };
    let b_qsa = if nv > 4032 { 4032 } else { nv };
    let total_kv = (pos0 as i64) + nv;
    let kv_i8_bytes = 2 * ((total_kv + 63) / 64) * 4160 * 4;
    var off: i64 = 0;
    off = pf_align256(off + nv * 4096 * 4);          // res_hc_big (BF16x2 packed!)
    off = pf_align256(off + nv * 2048 * 4);          // blk_out_big
    off = pf_align256(off + bsl_pf_cu_work_bytes(nv, use_bf16_q)); // work_sub (aliases mid_nv during MoE!)
    off = pf_align256(off + nv * 512 * 4);           // cur_q8_big (QSA hcA->QSA; GDN uses [0..b_hc] L2-hot!)
    off = pf_align256(off + nv * 4);                 // cur_sc_big
    off = pf_align256(off + b_hc * 4);               // hcn_sc (L2-hot B_hc!)
    off = pf_align256(off + b_hc * 64 * 4);          // mid_q8_hc (L2-hot B_hc!)
    off = pf_align256(off + b_qsa * 4);              // mid_sc (B_qsa >= B_hc!)
    off = pf_align256(off + b_hc * 256 * 4);         // hc_ds (aliases ba & rt_log, L2-hot B_hc!)
    off = pf_align256(off + nv * 4 * 4);             // inj4_a_big
    off = pf_align256(off + nv * 4 * 4);             // inj4_f_big
    off = pf_align256(off + b_hc * 4);               // sh_gt (L2-hot B_hc!)
    off = pf_align256(off + bsl_pf_cu_cur_nv_bytes(pos0, nv, use_bf16_q)); // cur_nv_big (block lists during QSA)
    off = pf_align256(off + nv * 8 * 4);             // top_ids_big
    off = pf_align256(off + nv * 8 * 4);             // top_w_big
    off = pf_align256(off + nv * 8 * 4);             // sorted_tok
    off = pf_align256(off + nv * 8 * 4);             // sorted_w
    off = pf_align256(off + 256 * 4);                // exp_cnt
    off = pf_align256(off + 256 * 4);                // exp_off
    off = pf_align256(off + 256 * 4);                // exp_cur
    off = pf_align256(off + max_tiles * 4);          // hot_eid
    off = pf_align256(off + max_tiles * 4);          // hot_off
    off = pf_align256(off + max_tiles * 4);          // hot_cnt
    off = pf_align256(off + L * 256 * 4);            // hit_cnt_dev
    off = pf_align256(off + kv_i8_bytes);            // k_i8_tmp (head-major blk64 INT8 + FP32 scales)
    off = pf_align256(off + kv_i8_bytes);            // v_i8_tmp (pre-permuted blk64 INT8 + FP32 scales)
    if has_df { off = pf_align256(off + nv * 2048 * 4); }     // df_h_raw (in-VRAM DFlash-2 fc accumulator!)
    return off;
}

struct BslPfCuScratch {
    b_res_hc: i64,
    b_blk_out: i64,
    b_blk_sub: i64,
    b_hcn_q8: i64,
    b_cur_big: i64,
    b_qkvz_4k: i64,
    b_mid_f32_4k: i64,
    b_mid_q8_gdn: i64,
    b_mid_q8_qsa: i64,
    b_att_q_4k: i64,
    b_att_k_4k: i64,
    b_att_v_4k: i64,
    b_sh_g: i64,
    b_sh_u: i64,
    b_mid_q8_sh: i64,
    b_cur_q8: i64,
    b_cur_sc: i64,
    b_hcn_sc: i64,
    b_mid_q8_hc: i64,
    b_mid_sc: i64,
    b_hc_ds: i64,
    b_inj4_a: i64,
    b_inj4_f: i64,
    b_sh_gt: i64,
    b_cur_nv: i64,
    b_top_ids: i64,
    b_top_w: i64,
    b_stok: i64,
    b_swgt: i64,
    b_mid_nv: i64,
    b_exp_cnt: i64,
    b_exp_off: i64,
    b_exp_cur: i64,
    b_hot_eid: i64,
    b_hot_off: i64,
    b_hot_cnt: i64,
    b_hit_cnt: i64,
    b_k_f16: i64,
    b_v_f16: i64,
    b_df_h_raw: i64,
    b_ix_k: i64, b_ix_q: i64, b_ix_qn: i64, b_ix_bits: i64, b_ix_s: i64, b_ix_ent: i64, b_ix_cnt: i64,
    ix_stride: i64, ix_ent: i64, ix_g: i64, ix_rows: i64,
}

// Cfgs of the sparse attention steps of one macro-batch (or of its last token, rows = 1)
struct BslPfIxCfg {
    c_k: i64, c_app1: i64, c_app2: i64,
    c_q: i64, c_al: i64, c_un: i64, c_at: i64,
    sub0: i64, n_sub: i64, // ring index of the first (score, select) cfg pair, number of pairs
}

fn bsl_pf_cu_ix_cfg(
    pf: BslPfCu&, r: const BslPfCuRefs&, sc: const BslPfCuScratch&, al: u32, q_n: i64, rows: i64, total_kv: i64
) -> BslPfIxCfg {
    var c = BslPfIxCfg { c_k: -1, c_app1: -1, c_app2: -1, c_q: -1, c_al: -1, c_un: -1, c_at: -1, sub0: 0, n_sub: 0 };
    let mb = r.ix_max_blk as u32;
    if q_n > 0 {
        c.c_k    = pf_cfg6(pf, q_n as u32, 128, 64, al * 128 * 128, al * 128, 0);
        c.c_app1 = pf_cfg4(pf, al, mb, 1, 0);
        c.c_app2 = pf_cfg4(pf, al, mb, 2, 0);
    }
    if rows <= 0 || total_kv <= IX_DENSE_MAX { return c; }
    let st = sc.ix_stride as u32;
    c.c_q  = pf_cfg6(pf, rows as u32, 512, 64, al * 512 * 128, al * 512, 0);
    c.c_al = pf_cfg1(pf, al);
    c.c_un = pf_cfg4(pf, sc.ix_g as u32, st / 32, sc.ix_ent as u32, 0);
    c.c_at = if sc.ix_g == 16 { pf_cfg4(pf, al, ((total_kv + 63) / 64) as u32, sc.ix_ent as u32, 0) }
             else { pf_cfg4(pf, al, r.max_seq as u32, sc.ix_ent as u32, 1) };
    c.sub0 = pf.cfg_base + pf.cfg_cur;
    var t: i64 = 0;
    while t < rows {
        let n = if rows - t < sc.ix_rows { rows - t } else { sc.ix_rows };
        let _ = pf_cfg6(pf, al, mb, t as u32, n as u32, st, IX_SPLIT as u32);
        let _ = pf_cfg4(pf, t as u32, n as u32, st, st / 32);
        c.n_sub = c.n_sub + 1;
        t = t + n;
    }
    return c;
}

// Keep the pooled keys current for q_n tokens; every path that writes the KV cache must do this
fn bsl_pf_cu_ix_append(
    pf: BslPfCu&, r: const BslPfCuRefs&, sc: const BslPfCuScratch&, c: const BslPfIxCfg&,
    cur_q8: i64, cur_sc: i64, c_pos: i64, q_n: i64
) {
    if q_n <= 128 {
        let _ = vk_pipe_bind(pf.p_gemm_i8_sm, [cur_q8, cur_sc, r.b_ix_k_w, r.b_ix_k_s, c.c_k], [sc.b_ix_k]);
        let _ = vk_cmd_dispatch(pf.p_gemm_i8_sm, 4, (q_n + 31) / 32, 1);
    } else {
        let _ = vk_pipe_bind(pf.p_gemm_i8_big, [cur_q8, cur_sc, r.b_ix_k_w, r.b_ix_k_s, c.c_k], [sc.b_ix_k]);
        let _ = vk_cmd_dispatch(pf.p_gemm_i8_big, 1, (q_n + 63) / 64, 1);
    }
    let _ = vk_pipe_bind(pf.p_ix_app, [sc.b_ix_k, r.b_ix_nrm, r.b_cossin, c_pos, c.c_app1], [r.b_ix_ring, r.b_ix_pool]);
    let _ = vk_cmd_dispatch(pf.p_ix_app, 1, q_n, 1);
    let _ = vk_pipe_bind(pf.p_ix_app, [sc.b_ix_k, r.b_ix_nrm, r.b_cossin, c_pos, c.c_app2], [r.b_ix_ring, r.b_ix_pool]);
    let _ = vk_cmd_dispatch(pf.p_ix_app, 1, q_n, 1);
}

// Score, select and attend for `rows` queries whose attention queries are in b_att_q_4k -> b_mid_f32_4k.
// Overwrites att_k/att_v, so the KV cache must already be written.
fn bsl_pf_cu_ix_attn(
    pf: BslPfCu&, r: const BslPfCuRefs&, sc: const BslPfCuScratch&, c: const BslPfIxCfg&,
    cur_q8: i64, cur_sc: i64, c_pos: i64, rows: i64
) {
    if rows <= 128 {
        let _ = vk_pipe_bind(pf.p_gemm_i8_sm, [cur_q8, cur_sc, r.b_ix_q_w, r.b_ix_q_s, c.c_q], [sc.b_ix_q]);
        let _ = vk_cmd_dispatch(pf.p_gemm_i8_sm, 16, (rows + 31) / 32, 1);
    } else {
        let _ = vk_pipe_bind(pf.p_gemm_i8_big, [cur_q8, cur_sc, r.b_ix_q_w, r.b_ix_q_s, c.c_q], [sc.b_ix_q]);
        let _ = vk_cmd_dispatch(pf.p_gemm_i8_big, 4, (rows + 63) / 64, 1);
    }
    let _ = vk_pipe_bind(pf.p_ix_qn, [sc.b_ix_q, r.b_ix_nrm, r.b_cossin, c_pos, c.c_al], [sc.b_ix_qn]);
    let _ = vk_cmd_dispatch(pf.p_ix_qn, 1, rows, 1);
    var t: i64 = 0;
    for i in 0..c.n_sub {
        let n = if rows - t < sc.ix_rows { rows - t } else { sc.ix_rows };
        let _ = vk_pipe_bind(pf.p_ix_sc, [sc.b_ix_qn, r.b_ix_pool, c_pos, pf.cfg_a[c.sub0 + i * 2]], [sc.b_ix_s]);
        let _ = vk_cmd_dispatch(pf.p_ix_sc, (sc.ix_stride + IX_SPLIT - 1) / IX_SPLIT, (n + 63) / 64, 1);
        let _ = vk_pipe_bind(pf.p_ix_sel, [sc.b_ix_s, c_pos, pf.cfg_a[c.sub0 + i * 2 + 1]], [sc.b_ix_bits]);
        let _ = vk_cmd_dispatch(pf.p_ix_sel, 1, n, 1);
        t = t + n;
    }
    let groups = (rows + sc.ix_g - 1) / sc.ix_g;
    let _ = vk_pipe_bind(pf.p_ix_un, [sc.b_ix_bits, c_pos, c.c_un], [sc.b_ix_ent, sc.b_ix_cnt]);
    let _ = vk_cmd_dispatch(pf.p_ix_un, 1, groups, 1);
    if sc.ix_g == 16 {
        let _ = vk_pipe_bind(pf.p_ix_fl, [sc.b_att_q_4k, r.b_att_qkn, r.b_cossin, sc.b_k_f16, sc.b_v_f16, sc.b_ix_ent, sc.b_ix_cnt, c_pos, c.c_at], [sc.b_mid_f32_4k]);
        let _ = vk_cmd_dispatch(pf.p_ix_fl, 2, groups, 1);
    } else {
        let _ = vk_pipe_bind(pf.p_ix_al, [sc.b_att_q_4k, r.b_att_qkn, r.b_cossin, r.b_k_cache, r.b_v_cache, sc.b_ix_ent, sc.b_ix_cnt, c_pos, c.c_at], [sc.b_mid_f32_4k, sc.b_mid_f32_4k]);
        let _ = vk_cmd_dispatch(pf.p_ix_al, 2, rows, 1);
    }
}

fn bsl_pf_cu_run_layer_mbs(
    pf: BslPfCu&, r: const BslPfCuRefs&, sc: const BslPfCuScratch&,
    l: i64, gdn_idx: i64, att_idx: i64, pos0: u32, nv: i64,
    mb_off: const i64[:], mb_len: const i64[:],
    qkvz_mb: const i64[:], ba_mb: const i64[:], mid_q8_mb: const i64[:], mid_sc_mb: const i64[:],
    n_hc: i64, hc_m0: const i64[:], hc_m1: const i64[:], hc_tok0: const i64[:], hc_len: const i64[:],
    cur_q8_hc: const i64[:], cur_sc_hc: const i64[:], blk_out_hc: const i64[:], df_h_raw_hc: const i64[:],
    n_qsa: i64, qsa_tok0: const i64[:], qsa_len: const i64[:],
    cur_q8_qsa: const i64[:], cur_sc_qsa: const i64[:], blk_out_qsa: const i64[:],
    prof_detail: bool, st_ms: f64[:], moe_cfgs: i64[:]
) -> bool {
    let lu = l as u32;
    let nvu = nv as u32;
    let a_hc = (l * 2) as u32;
    let f_hc = (l * 2 + 1) as u32;
    let is_gdn = (l % 4) != 3;
    let gl = gdn_idx as u32;
    let al = att_idx as u32;
    let is_tap = r.has_df && (l == 20 || l == 24 || l == 28 || l == 32 || l == 36);
    let tidx = ((l - 20) / 4) as u32;
    let use_f16_kv = (pos0 & 63) == 0;
    let total_kv = (pos0 as i64) + nv;
    let nv64 = (total_kv + 63) / 64;

    // Layer-constant cfgs (pre-build ALL layer configs into pinned ring, then 1 bulk async H2D to VRAM!)
    let c_gl  = if is_gdn { pf_cfg1(pf, gl) } else { -1 };
    let use_ix = r.b_ix_pool >= 0;
    let sparse = use_ix && total_kv > IX_DENSE_MAX;
    let v_blk: u32 = if sparse { 1 } else { 0 };
    let c_al  = if !is_gdn { pf_cfg6(pf, al, r.max_seq as u32, total_kv as u32, nv64 as u32, v_blk, 0) } else { -1 };
    let c_qaf = if !is_gdn && use_f16_kv { pf_cfg4(pf, al, total_kv as u32, nv64 as u32, 0) } else { -1 };
    let c_q2kv = if !is_gdn && use_f16_kv && pos0 > 0 { pf_cfg6(pf, al, r.max_seq as u32, pos0, nv64 as u32, v_blk, 0) } else { -1 };

    let n_mb = mb_off.len;
    var c_snu_v: i64[>..]  = []; c_snu_v.resize(n_hc, -1);
    var c_qhcd_v: i64[>..] = []; c_qhcd_v.resize(n_hc, -1);
    var c_qcur_v: i64[>..] = []; c_qcur_v.resize(n_hc, -1);
    var c_ad_v: i64[>..]   = []; c_ad_v.resize(n_hc, -1);
    var c_adsk_v: i64[>..] = []; c_adsk_v.resize(n_hc, -1);
    var c_adrd_v: i64[>..] = []; c_adrd_v.resize(n_hc, -1);
    var c_au_v: i64[>..]   = []; c_au_v.resize(n_hc, -1);
    var c_fd_v: i64[>..]   = []; c_fd_v.resize(n_hc, -1);
    var c_fdsk_v: i64[>..] = []; c_fdsk_v.resize(n_hc, -1);
    var c_fdrd_v: i64[>..] = []; c_fdrd_v.resize(n_hc, -1);
    var c_fu_v: i64[>..]   = []; c_fu_v.resize(n_hc, -1);
    var c_ba_v: i64[>..]   = []; c_ba_v.resize(n_hc, -1);
    var c_qkv_v: i64[>..]  = []; c_qkv_v.resize(n_hc, -1);
    var c_go_v: i64[>..]   = []; c_go_v.resize(n_hc, -1);
    var c_rt_v: i64[>..]   = []; c_rt_v.resize(n_hc, -1);
    var c_shgu_v: i64[>..] = []; c_shgu_v.resize(n_hc, -1);
    var c_shd_v: i64[>..]  = []; c_shd_v.resize(n_hc, -1);
    var c_df_v: i64[>..]   = []; c_df_v.resize(n_hc, -1);
    var c_cn_v: i64[>..]   = []; c_cn_v.resize(n_hc, -1);
    var c_cn1_v: i64[>..]  = []; c_cn1_v.resize(n_hc, -1);
    var c_ina_v: i64[>..]  = []; c_ina_v.resize(n_hc, -1);
    var c_cnf_v: i64[>..]  = []; c_cnf_v.resize(n_hc, -1);
    var c_inf_v: i64[>..]  = []; c_inf_v.resize(n_hc, -1);
    var c_qcnv_v: i64[>..] = []; c_qcnv_v.resize(n_hc, -1);
    var c_rtt_v: i64[>..]  = []; c_rtt_v.resize(n_hc, -1);
    var c_pos_m_v: i64[>..] = [];
    var c_plek_v: i64[>..]  = [];
    var c_plev_v: i64[>..]  = [];
    var c_u16_v: i64[>..]   = [];
    var c_p16_v: i64[>..]   = [];
    var c_qmid_v: i64[>..]  = [];
    var c_aq_v: i64[>..]    = [];
    var c_ak_v: i64[>..]    = [];
    var c_ao_v: i64[>..]    = [];
    var c_pos_q_v: i64[>..] = [];
    var c_ix_v: BslPfIxCfg[>..] = [];

    {
        var csn: i64 = -1;
        var s_snu: i64 = -1; var s_qhcd: i64 = -1; var s_qcur: i64 = -1;
        var s_ad: i64 = -1; var s_adsk: i64 = -1; var s_adrd: i64 = -1; var s_au: i64 = -1;
        var s_fd: i64 = -1; var s_fdsk: i64 = -1; var s_fdrd: i64 = -1; var s_fu: i64 = -1;
        var s_ba: i64 = -1; var s_qkv: i64 = -1; var s_go: i64 = -1;
        var s_rt: i64 = -1; var s_shgu: i64 = -1; var s_shd: i64 = -1; var s_df: i64 = -1;
        for si in 0..n_hc {
            let s_n  = hc_len[si];
            let snu  = s_n as u32;
            let st0u = hc_tok0[si] as u32;
            if s_n != csn {
                csn = s_n;
                s_snu  = pf_cfg1(pf, snu);
                s_qhcd = pf_cfg6(pf, snu, 64, 0, 0, 0, 0);
                s_qcur = pf_cfg6(pf, snu, 512, 0, 0, 0, 1);
                s_ad   = pf_cfg6(pf, snu, 256, 256, a_hc * 256 * 512, a_hc * 256, 1);
                s_adsk = pf_cfg4(pf, snu, a_hc * 256 * 512, 0, 0);
                s_adrd = pf_cfg2(pf, snu, a_hc * 256);
                s_au   = pf_cfg4(pf, snu, a_hc * 8192 * 16, a_hc * 8192, 0);
                s_fd   = pf_cfg6(pf, snu, 256, 256, f_hc * 256 * 512, f_hc * 256, 1);
                s_fdsk = pf_cfg4(pf, snu, f_hc * 256 * 512, 0, 0);
                s_fdrd = pf_cfg2(pf, snu, f_hc * 256);
                s_fu   = pf_cfg4(pf, snu, f_hc * 8192 * 16, f_hc * 8192, 0);
                if is_gdn {
                    s_ba  = pf_cfg4(pf, snu, 64, 256, gl * 64 * 256);
                    s_qkv = pf_cfg6(pf, snu, 12288, 64, gl * 12288 * 128, gl * 12288, 2);
                    s_go  = pf_cfg6(pf, snu, 2048, 128, gl * 2048 * 256, gl * 2048, 0);
                }
                s_rt   = pf_cfg4(pf, snu, 256, 256, lu * 256 * 256);
                s_shgu = pf_cfg6(pf, snu, 512, 64, lu * 512 * 128, lu * 512, 0);
                s_shd  = pf_cfg6(pf, snu, 2048, 16, lu * 2048 * 32, lu * 2048, 0);
                if is_tap { s_df = pf_cfg8(pf, snu, 2048, 320, tidx * 64, 0, 0, if tidx == 0 { 0 } else { 1 }, 0); }
            }
            c_snu_v[si]  = s_snu;  c_qhcd_v[si] = s_qhcd; c_qcur_v[si] = s_qcur;
            c_ad_v[si]   = s_ad;   c_adsk_v[si] = s_adsk; c_adrd_v[si] = s_adrd; c_au_v[si] = s_au;
            c_fd_v[si]   = s_fd;   c_fdsk_v[si] = s_fdsk; c_fdrd_v[si] = s_fdrd; c_fu_v[si] = s_fu;
            c_ba_v[si]   = s_ba;   c_qkv_v[si]  = s_qkv;  c_go_v[si]   = s_go;
            c_rt_v[si]   = s_rt;   c_shgu_v[si] = s_shgu; c_shd_v[si]  = s_shd;  c_df_v[si] = s_df;
            if is_gdn {
                if l == 0 {
                    c_cn_v[si] = pf_cfg8(pf, snu, st0u, 0, 0, 0, 0, 0, 0);
                } else if l == 1 {
                    c_cn_v[si]  = pf_cfg8(pf, snu, st0u, st0u, st0u, a_hc * 8192, 3, 0, 0);
                    c_cn1_v[si] = pf_cfg8(pf, snu, st0u, 0, 0, a_hc * 8192, 1, 0, 0);
                } else {
                    c_cn_v[si] = pf_cfg8(pf, snu, st0u, st0u, st0u, a_hc * 8192, 2, 0, 0);
                }
                c_ina_v[si] = pf_cfg4(pf, snu, a_hc * 4 * 1024, 0, 0);
                c_cnf_v[si] = pf_cfg8(pf, snu, st0u, 0, 0, f_hc * 8192, 2, 0, 0);
            } else {
                c_cn_v[si]  = pf_cfg8(pf, snu, st0u, st0u, st0u, a_hc * 8192, 2, 0, 0);
                c_ina_v[si] = pf_cfg4(pf, snu, a_hc * 4 * 1024, st0u, 0);
                c_cnf_v[si] = pf_cfg8(pf, snu, st0u, st0u, st0u, f_hc * 8192, 2, 0, 0);
            }
            c_inf_v[si]  = pf_cfg4(pf, snu, f_hc * 4 * 1024, st0u, 0);
            c_qcnv_v[si] = pf_cfg6(pf, snu, 512, 1, st0u, lu * 1024, 1);
            c_rtt_v[si]  = pf_cfg4(pf, snu, st0u, lu, 0);
        }
        if is_gdn {
            c_pos_m_v.resize(n_mb, -1);
            if l == 1 {
                c_plek_v.resize(n_mb, -1); c_plev_v.resize(n_mb, -1);
                c_u16_v.resize(n_mb, -1);  c_p16_v.resize(n_mb, -1);
            }
            var cached_pn: i64 = -1; var s_plek: i64 = -1; var s_plev: i64 = -1;
            for mi in 0..n_mb {
                let mt0 = mb_off[mi];
                let mn  = mb_len[mi];
                let mnu = mn as u32;
                c_pos_m_v[mi] = pf_cfg2(pf, pos0 + (mt0 as u32), pos0 + ((mt0 + mn) as u32));
                if l == 1 {
                    if mn != cached_pn {
                        cached_pn = mn;
                        s_plek = pf_cfg4(pf, mnu, 8192, 256, 0);
                        s_plev = pf_cfg4(pf, mnu, 2048, 256, 0);
                    }
                    c_plek_v[mi] = s_plek;
                    c_plev_v[mi] = s_plev;
                    c_u16_v[mi]  = pf_cfg4(pf, mnu, mt0 as u32, 0, 0);
                    c_p16_v[mi]  = pf_cfg4(pf, mnu, mt0 as u32, 1, 0);
                }
            }
        } else {
            c_qmid_v.resize(n_qsa, -1); c_aq_v.resize(n_qsa, -1);
            c_ak_v.resize(n_qsa, -1);   c_ao_v.resize(n_qsa, -1);
            c_pos_q_v.resize(n_qsa, -1);
            var qsn: i64 = -1;
            var s_qmid: i64 = -1; var s_aq: i64 = -1; var s_ak: i64 = -1; var s_ao: i64 = -1;
            for qi in 0..n_qsa {
                let q_t0 = qsa_tok0[qi];
                let q_n  = qsa_len[qi];
                let qnu  = q_n as u32;
                if q_n != qsn {
                    qsn = q_n;
                    s_qmid = pf_cfg6(pf, qnu, 1024, 0, 0, 0, 0);
                    let aq_flags: u32 = if use_f16_kv { 2 } else { 0 };
                    s_aq   = pf_cfg6(pf, qnu, 8192, 64, al * 8192 * 128, al * 8192, aq_flags);
                    s_ak   = pf_cfg6(pf, qnu, 512, 64, al * 512 * 128, al * 512, 0);
                    s_ao   = pf_cfg6(pf, qnu, 2048, 128, al * 2048 * 256, al * 2048, 0);
                }
                c_qmid_v[qi]  = s_qmid; c_aq_v[qi] = s_aq; c_ak_v[qi] = s_ak; c_ao_v[qi] = s_ao;
                c_pos_q_v[qi] = pf_cfg2(pf, pos0 + (q_t0 as u32), pos0 + ((q_t0 + q_n) as u32));
                if use_ix { c_ix_v.push(bsl_pf_cu_ix_cfg(pf, r, sc, al, q_n, q_n, total_kv)); }
            }
        }
        // Also pack ALL 7 MoE configs into the exact same bulk flush BEFORE pre-streaming starts!
        let total_ts = (nv * 8) as u32;
        moe_cfgs[0] = pf_cfg2(pf, total_ts, lu);
        moe_cfgs[1] = pf_cfg2(pf, lu, r.host_bank_cap as u32);
        moe_cfgs[2] = pf_cfg1(pf, total_ts);
        moe_cfgs[3] = pf_cfg4(pf, lu * 256, 110593, 36864, 110592);
        moe_cfgs[4] = pf_cfg4(pf, lu * 256, 110593, 73728, 110592);
        moe_cfgs[5] = pf_cfg4(pf, 0, 110593, 36864, 110592);
        moe_cfgs[6] = pf_cfg4(pf, 0, 110593, 73728, 110592);
        pf_cfg_flush(pf);
    }

    var tp0: i64 = 0;
    if prof_detail { let _ = vk_cmd_wait(); tp0 = clock_ns(); }

    if is_gdn {
        // =====================================================================
        // GDN Layer: Fused L2-Hot `hcA -> GDN -> hcF + shRt` in B_hc<=2048 slices!
        //   Coalesced 57.8 GB/s DMA in MoE already overlaps 100% with Hot MoE -> keep GDN L2 clean!
        // =====================================================================
        for si in 0..n_hc {
            let s_t0 = hc_tok0[si];
            let s_n  = hc_len[si];
            let sm64 = (s_n + 63) / 64;
            let sm32 = (s_n + 31) / 32;
            let sm8  = (s_n + 7) / 8;
            let use_sm = s_n <= 128;

            // --- Stage A: hcA (L2-hot!) ---
            if l == 0 {
                let _ = vk_cmd_copy_buffer_raw(pf.b_emb_host, s_t0 * 2048 * 4, sc.b_cur_big, 0, s_n * 2048 * 4);
                let _ = vk_pipe_bind(pf.p_hc_cn_inj, [sc.b_cur_big, sc.b_inj4_f, r.b_hc_norm, c_cn_v[si]], [sc.b_res_hc, sc.b_hcn_q8, sc.b_hcn_sc]);
                let _ = vk_cmd_dispatch(pf.p_hc_cn_inj, 1, s_n, 1);
            } else if l == 1 {
                let _ = vk_pipe_bind(pf.p_hc_cn_inj, [sc.b_blk_out, sc.b_inj4_f, r.b_hc_norm, c_cn_v[si]], [sc.b_res_hc, sc.b_hcn_q8, sc.b_hcn_sc]);
                let _ = vk_cmd_dispatch(pf.p_hc_cn_inj, 1, s_n, 1);
                for mi in hc_m0[si]..hc_m1[si] {
                    let tok0 = mb_off[mi];
                    let mb_n = mb_len[mi];
                    let m64 = (mb_n + 63) / 64;
                    let _ = vk_pipe_bind(pf.p_res_bf16, [c_u16_v[mi]], [sc.b_res_hc, r.b64_res_hc]);
                    let _ = vk_cmd_dispatch(pf.p_res_bf16, 4, mb_n, 1);
                    let _ = vk_cmd_copy_buffer_raw(pf.b_ple_host, tok0 * 2048 * 4, r.b64_ple_in, 0, mb_n * 2048 * 4);
                    let _ = vk_pipe_bind(pf.p_gemm_f16, [r.b64_ple_in, r.b_ple_k, c_plek_v[mi]], [r.b64_ple_ko]);
                    let _ = vk_cmd_dispatch(pf.p_gemm_f16, 128, m64, 1);
                    let _ = vk_pipe_bind(pf.p_gemm_f16, [r.b64_ple_in, r.b_ple_v, c_plev_v[mi]], [r.b64_ple_vo]);
                    let _ = vk_cmd_dispatch(pf.p_gemm_f16, 32, m64, 1);
                    let _ = vk_pipe_bind(pf.p_ple_gn, [r.b64_ple_ko, r.b64_ple_vo, r.b_ple_nk, r.b_ple_nq, r.b_ple_nc, c_pos_m_v[mi]], [r.b64_res_hc, r.b64_ple_gn]);
                    let _ = vk_cmd_dispatch(pf.p_ple_gn, 4, mb_n, 1);
                    let _ = vk_pipe_bind(pf.p_ple_conv, [r.b64_ple_gn, r.b_ple_cst, r.b_ple_cw, c_pos_m_v[mi]], [r.b64_res_hc]);
                    let _ = vk_cmd_dispatch(pf.p_ple_conv, 32, mb_n, 1);
                    let _ = vk_pipe_bind(pf.p_ple_cmt, [r.b64_ple_gn, c_pos_m_v[mi]], [r.b_ple_cst]);
                    let _ = vk_cmd_dispatch(pf.p_ple_cmt, 32, 1, 1);
                    let _ = vk_pipe_bind(pf.p_res_bf16, [c_p16_v[mi]], [sc.b_res_hc, r.b64_res_hc]);
                    let _ = vk_cmd_dispatch(pf.p_res_bf16, 4, mb_n, 1);
                }
                let _ = vk_pipe_bind(pf.p_hc_cn_inj, [sc.b_cur_big, sc.b_inj4_f, r.b_hc_norm, c_cn1_v[si]], [sc.b_res_hc, sc.b_hcn_q8, sc.b_hcn_sc]);
                let _ = vk_cmd_dispatch(pf.p_hc_cn_inj, 1, s_n, 1);
            } else {
                let _ = vk_pipe_bind(pf.p_hc_cn_inj, [sc.b_blk_out, sc.b_inj4_f, r.b_hc_norm, c_cn_v[si]], [sc.b_res_hc, sc.b_hcn_q8, sc.b_hcn_sc]);
                let _ = vk_cmd_dispatch(pf.p_hc_cn_inj, 1, s_n, 1);
            }
            let _ = vk_pipe_bind(pf.p_hc_inj, [sc.b_hcn_q8, sc.b_hcn_sc, r.b_hc_inj, c_ina_v[si]], [sc.b_inj4_a]);
            let _ = vk_cmd_dispatch(pf.p_hc_inj, 1, sm8, 1);

            if use_sm {
                let _ = vk_pipe_bind(pf.p_gemm_i8_sm, [sc.b_hcn_q8, sc.b_hcn_sc, r.b_hc_dn_w, r.b_hc_dn_s, c_ad_v[si]], [sc.b_hc_ds]);
                let _ = vk_cmd_dispatch(pf.p_gemm_i8_sm, 8, sm32, 1);
                let _ = vk_pipe_bind(pf.p_quant_tok, [sc.b_hc_ds, r.b_sh_gate, c_qhcd_v[si]], [sc.b_mid_q8_hc, sc.b_mid_sc, sc.b_cur_nv, sc.b_sh_gt]);
                let _ = vk_cmd_dispatch(pf.p_quant_tok, 1, s_n, 1);
            } else {
                let _ = vk_pipe_bind(pf.p_hc_dn_sk8, [sc.b_hcn_q8, r.b_hc_dn_w, c_adsk_v[si]], [sc.b_cur_big]);
                let _ = vk_cmd_dispatch(pf.p_hc_dn_sk8, 2, sm64, 8);
                let _ = vk_pipe_bind(pf.p_hc_dn_red, [sc.b_cur_big, sc.b_hcn_sc, r.b_hc_dn_s, c_adrd_v[si]], [sc.b_mid_q8_hc, sc.b_mid_sc]);
                let _ = vk_cmd_dispatch(pf.p_hc_dn_red, 1, (s_n + 3) / 4, 1);
            }
            let _ = vk_pipe_bind(pf.p_hc_up_mix, [sc.b_mid_q8_hc, sc.b_mid_sc, r.b_hc_up_w, r.b_hc_up_s, sc.b_hcn_q8, sc.b_hcn_sc, c_au_v[si]], [sc.b_cur_big]);
            let _ = vk_cmd_dispatch(pf.p_hc_up_mix, 32, sm64, 1);
            let _ = vk_pipe_bind(pf.p_quant_tok, [sc.b_cur_big, r.b_sh_gate, c_qcur_v[si]], [sc.b_cur_q8, sc.b_cur_sc, sc.b_cur_nv, sc.b_sh_gt]);
            let _ = vk_cmd_dispatch(pf.p_quant_tok, 1, s_n, 1);
            if is_tap {
                let _ = vk_pipe_bind(pf.p_gemm_q8_0, [sc.b_cur_q8, sc.b_cur_sc, r.df_b_fc_q, r.df_b_fc_s, c_df_v[si]], [df_h_raw_hc[si]]);
                let _ = vk_cmd_dispatch(pf.p_gemm_q8_0, 32, sm64, 1);
            }
            let _ = vk_pipe_bind(pf.p_gemm_f16_thin, [sc.b_cur_big, r.b_gdn_ba, c_ba_v[si]], [sc.b_hc_ds]);
            let _ = vk_cmd_dispatch(pf.p_gemm_f16_thin, 1, sm32, 1);
            if prof_detail { let _ = vk_cmd_wait(); let t1 = clock_ns(); st_ms[0] = st_ms[0] + ((t1 - tp0) as f64) / 1.0e6; tp0 = t1; }

            // --- Stage C: GDN (BF16 QKVZ -> WY -> Fused Norm+Q8 -> gdn_out into L2-hot b_blk_sub!) ---
            let sm128 = (s_n + 127) / 128;
            if s_n >= 256 {
                let _ = vk_pipe_bind(pf.p_gemm_i8_128, [sc.b_cur_q8, sc.b_cur_sc, r.b_gdn_qkv_w, r.b_gdn_qkv_s, c_qkv_v[si]], [sc.b_qkvz_4k]);
                let _ = vk_cmd_dispatch(pf.p_gemm_i8_128, 96, sm128, 1);
            } else {
                let _ = vk_pipe_bind(pf.p_gemm_i8_big, [sc.b_cur_q8, sc.b_cur_sc, r.b_gdn_qkv_w, r.b_gdn_qkv_s, c_qkv_v[si]], [sc.b_qkvz_4k]);
                let _ = vk_cmd_dispatch(pf.p_gemm_i8_big, 96, sm64, 1);
            }
            if prof_detail { let _ = vk_cmd_wait(); let t1 = clock_ns(); st_ms[1] = st_ms[1] + ((t1 - tp0) as f64) / 1.0e6; tp0 = t1; }

            for mi in hc_m0[si]..hc_m1[si] {
                let mn  = mb_len[mi];
                let m32 = (mn + 31) / 32;
                let _ = vk_pipe_bind(pf.p_gdn_p, [qkvz_mb[mi], ba_mb[mi], r.b_gdn_conv, r.b_gdn_prm, r.b_gdn_cst, c_pos_m_v[mi], c_gl], [r.b64_dn_tmp, r.b64_moe_mid]);
                let _ = vk_cmd_dispatch(pf.p_gdn_p, 16, m32, 1);
                let _ = vk_pipe_bind(pf.p_gdn_r, [r.b64_dn_tmp, r.b64_moe_mid, c_pos_m_v[mi], c_gl], [r.b_gdn_sst, r.b64_ssm_w]);
                let _ = vk_cmd_dispatch(pf.p_gdn_r, 32, 4, 1);
                let _ = vk_pipe_bind(pf.p_gdn_n, [r.b64_ssm_w, qkvz_mb[mi], r.b_gdn_prm, c_pos_m_v[mi], c_gl], [mid_q8_mb[mi], mid_sc_mb[mi], r.b_gdn_cst]);
                let _ = vk_cmd_dispatch(pf.p_gdn_n, 1, mn, 1);
            }
            if prof_detail { let _ = vk_cmd_wait(); let t1 = clock_ns(); st_ms[2] = st_ms[2] + ((t1 - tp0) as f64) / 1.0e6; tp0 = t1; }

            if s_n >= 256 {
                let _ = vk_pipe_bind(pf.p_gemm_i8_128, [sc.b_mid_q8_gdn, sc.b_mid_sc, r.b_gdn_out_w, r.b_gdn_out_s, c_go_v[si]], [sc.b_blk_sub]);
                let _ = vk_cmd_dispatch(pf.p_gemm_i8_128, 16, sm128, 1);
            } else {
                let _ = vk_pipe_bind(pf.p_gemm_i8_big, [sc.b_mid_q8_gdn, sc.b_mid_sc, r.b_gdn_out_w, r.b_gdn_out_s, c_go_v[si]], [sc.b_blk_sub]);
                let _ = vk_cmd_dispatch(pf.p_gemm_i8_big, 16, sm64, 1);
            }
            if prof_detail { let _ = vk_cmd_wait(); let t1 = clock_ns(); st_ms[1] = st_ms[1] + ((t1 - tp0) as f64) / 1.0e6; tp0 = t1; }

            // --- Stage D + E: FFN HC (consumes L2-hot b_blk_sub!) + Router + Shared -> blk_out_hc[si]! ---
            let _ = vk_pipe_bind(pf.p_hc_cn_inj, [sc.b_blk_sub, sc.b_inj4_a, r.b_hc_norm, c_cnf_v[si]], [sc.b_res_hc, sc.b_hcn_q8, sc.b_hcn_sc]);
            let _ = vk_cmd_dispatch(pf.p_hc_cn_inj, 1, s_n, 1);
            let _ = vk_pipe_bind(pf.p_hc_inj, [sc.b_hcn_q8, sc.b_hcn_sc, r.b_hc_inj, c_inf_v[si]], [sc.b_inj4_f]);
            let _ = vk_cmd_dispatch(pf.p_hc_inj, 1, sm8, 1);
            if use_sm {
                let _ = vk_pipe_bind(pf.p_gemm_i8_sm, [sc.b_hcn_q8, sc.b_hcn_sc, r.b_hc_dn_w, r.b_hc_dn_s, c_fd_v[si]], [sc.b_hc_ds]);
                let _ = vk_cmd_dispatch(pf.p_gemm_i8_sm, 8, sm32, 1);
                let _ = vk_pipe_bind(pf.p_quant_tok, [sc.b_hc_ds, r.b_sh_gate, c_qhcd_v[si]], [sc.b_mid_q8_hc, sc.b_mid_sc, sc.b_cur_nv, sc.b_sh_gt]);
                let _ = vk_cmd_dispatch(pf.p_quant_tok, 1, s_n, 1);
            } else {
                let _ = vk_pipe_bind(pf.p_hc_dn_sk8, [sc.b_hcn_q8, r.b_hc_dn_w, c_fdsk_v[si]], [sc.b_cur_big]);
                let _ = vk_cmd_dispatch(pf.p_hc_dn_sk8, 2, sm64, 8);
                let _ = vk_pipe_bind(pf.p_hc_dn_red, [sc.b_cur_big, sc.b_hcn_sc, r.b_hc_dn_s, c_fdrd_v[si]], [sc.b_mid_q8_hc, sc.b_mid_sc]);
                let _ = vk_cmd_dispatch(pf.p_hc_dn_red, 1, (s_n + 3) / 4, 1);
            }
            let _ = vk_pipe_bind(pf.p_hc_up_mix, [sc.b_mid_q8_hc, sc.b_mid_sc, r.b_hc_up_w, r.b_hc_up_s, sc.b_hcn_q8, sc.b_hcn_sc, c_fu_v[si]], [sc.b_cur_big]);
            let _ = vk_cmd_dispatch(pf.p_hc_up_mix, 32, sm64, 1);
            let _ = vk_pipe_bind(pf.p_quant_tok, [sc.b_cur_big, r.b_sh_gate, c_qcnv_v[si]], [sc.b_cur_q8, sc.b_cur_sc, sc.b_cur_nv, sc.b_sh_gt]);
            let _ = vk_cmd_dispatch(pf.p_quant_tok, 1, s_n, 1);
            if prof_detail { let _ = vk_cmd_wait(); let t1 = clock_ns(); st_ms[5] = st_ms[5] + ((t1 - tp0) as f64) / 1.0e6; tp0 = t1; }

            let _ = vk_pipe_bind(pf.p_gemm_f16_thin, [sc.b_cur_big, r.b_router, c_rt_v[si]], [sc.b_hc_ds]);
            let _ = vk_cmd_dispatch(pf.p_gemm_f16_thin, 4, sm32, 1);
            let _ = vk_pipe_bind(pf.p_rt_top8, [sc.b_hc_ds, r.b_slot_map, r.b_rd_cfg, c_rtt_v[si]], [sc.b_top_ids, sc.b_top_w]);
            let _ = vk_cmd_dispatch(pf.p_rt_top8, (s_n + 3) / 4, 1, 1);
            if use_sm {
                let _ = vk_pipe_bind(pf.p_gemm_i8_sm, [sc.b_cur_q8, sc.b_cur_sc, r.b_sh_g_w, r.b_sh_g_s, c_shgu_v[si]], [sc.b_sh_g]);
                let _ = vk_cmd_dispatch(pf.p_gemm_i8_sm, 16, sm32, 1);
                let _ = vk_pipe_bind(pf.p_gemm_i8_sm, [sc.b_cur_q8, sc.b_cur_sc, r.b_sh_u_w, r.b_sh_u_s, c_shgu_v[si]], [sc.b_sh_u]);
                let _ = vk_cmd_dispatch(pf.p_gemm_i8_sm, 16, sm32, 1);
            } else if s_n >= 256 {
                let sm128_s = (s_n + 127) / 128;
                let _ = vk_pipe_bind(pf.p_gemm_i8_128, [sc.b_cur_q8, sc.b_cur_sc, r.b_sh_g_w, r.b_sh_g_s, c_shgu_v[si]], [sc.b_sh_g]);
                let _ = vk_cmd_dispatch(pf.p_gemm_i8_128, 4, sm128_s, 1);
                let _ = vk_pipe_bind(pf.p_gemm_i8_128, [sc.b_cur_q8, sc.b_cur_sc, r.b_sh_u_w, r.b_sh_u_s, c_shgu_v[si]], [sc.b_sh_u]);
                let _ = vk_cmd_dispatch(pf.p_gemm_i8_128, 4, sm128_s, 1);
            } else {
                let _ = vk_pipe_bind(pf.p_gemm_i8_big, [sc.b_cur_q8, sc.b_cur_sc, r.b_sh_g_w, r.b_sh_g_s, c_shgu_v[si]], [sc.b_sh_g]);
                let _ = vk_cmd_dispatch(pf.p_gemm_i8_big, 4, sm64, 1);
                let _ = vk_pipe_bind(pf.p_gemm_i8_big, [sc.b_cur_q8, sc.b_cur_sc, r.b_sh_u_w, r.b_sh_u_s, c_shgu_v[si]], [sc.b_sh_u]);
                let _ = vk_cmd_dispatch(pf.p_gemm_i8_big, 4, sm64, 1);
            }
            let _ = vk_pipe_bind(pf.p_sh_swiglu, [sc.b_sh_g, sc.b_sh_u, sc.b_sh_gt, c_snu_v[si]], [sc.b_mid_q8_sh, sc.b_mid_sc]);
            let _ = vk_cmd_dispatch(pf.p_sh_swiglu, 1, s_n, 1);
            let _ = vk_pipe_bind(pf.p_gemm_i8_big, [sc.b_mid_q8_sh, sc.b_mid_sc, r.b_sh_d_w, r.b_sh_d_s, c_shd_v[si]], [blk_out_hc[si]]);
            let _ = vk_cmd_dispatch(pf.p_gemm_i8_big, 16, sm64, 1);
            if prof_detail { let _ = vk_cmd_wait(); let t1 = clock_ns(); st_ms[6] = st_ms[6] + ((t1 - tp0) as f64) / 1.0e6; tp0 = t1; }
        }
    } else {
        // =====================================================================
        // QSA Layer: L2-Hot hcA (B_hc<=2048) -> Wave-Aligned QSA (B_qsa<=4032 = 6x168!) -> L2-Hot hcF+shRt!
        // =====================================================================
        for si in 0..n_hc {
            let s_n  = hc_len[si];
            let sm64 = (s_n + 63) / 64;
            let sm32 = (s_n + 31) / 32;
            let sm8  = (s_n + 7) / 8;
            let use_sm = s_n <= 128;

            let _ = vk_pipe_bind(pf.p_hc_cn_inj, [sc.b_blk_out, sc.b_inj4_f, r.b_hc_norm, c_cn_v[si]], [sc.b_res_hc, sc.b_hcn_q8, sc.b_hcn_sc]);
            let _ = vk_cmd_dispatch(pf.p_hc_cn_inj, 1, s_n, 1);
            let _ = vk_pipe_bind(pf.p_hc_inj, [sc.b_hcn_q8, sc.b_hcn_sc, r.b_hc_inj, c_ina_v[si]], [sc.b_inj4_a]);
            let _ = vk_cmd_dispatch(pf.p_hc_inj, 1, sm8, 1);
            if use_sm {
                let _ = vk_pipe_bind(pf.p_gemm_i8_sm, [sc.b_hcn_q8, sc.b_hcn_sc, r.b_hc_dn_w, r.b_hc_dn_s, c_ad_v[si]], [sc.b_hc_ds]);
                let _ = vk_cmd_dispatch(pf.p_gemm_i8_sm, 8, sm32, 1);
                let _ = vk_pipe_bind(pf.p_quant_tok, [sc.b_hc_ds, r.b_sh_gate, c_qhcd_v[si]], [sc.b_mid_q8_hc, sc.b_mid_sc, sc.b_cur_nv, sc.b_sh_gt]);
                let _ = vk_cmd_dispatch(pf.p_quant_tok, 1, s_n, 1);
            } else {
                let _ = vk_pipe_bind(pf.p_hc_dn_sk8, [sc.b_hcn_q8, r.b_hc_dn_w, c_adsk_v[si]], [sc.b_cur_big]);
                let _ = vk_cmd_dispatch(pf.p_hc_dn_sk8, 2, sm64, 8);
                let _ = vk_pipe_bind(pf.p_hc_dn_red, [sc.b_cur_big, sc.b_hcn_sc, r.b_hc_dn_s, c_adrd_v[si]], [sc.b_mid_q8_hc, sc.b_mid_sc]);
                let _ = vk_cmd_dispatch(pf.p_hc_dn_red, 1, (s_n + 3) / 4, 1);
            }
            let _ = vk_pipe_bind(pf.p_hc_up_mix, [sc.b_mid_q8_hc, sc.b_mid_sc, r.b_hc_up_w, r.b_hc_up_s, sc.b_hcn_q8, sc.b_hcn_sc, c_au_v[si]], [sc.b_cur_big]);
            let _ = vk_cmd_dispatch(pf.p_hc_up_mix, 32, sm64, 1);
            let _ = vk_pipe_bind(pf.p_quant_tok, [sc.b_cur_big, r.b_sh_gate, c_qcur_v[si]], [cur_q8_hc[si], cur_sc_hc[si], sc.b_cur_nv, sc.b_sh_gt]);
            let _ = vk_cmd_dispatch(pf.p_quant_tok, 1, s_n, 1);
        }
        if prof_detail { let _ = vk_cmd_wait(); let t1 = clock_ns(); st_ms[0] = st_ms[0] + ((t1 - tp0) as f64) / 1.0e6; tp0 = t1; }

        // Multi-chunk 32K+ fast path: unpack existing Q8_0 KV cache [0..pos0) into K_i8/V_i8 (~0.04 ms!)
        if use_f16_kv && pos0 > 0 {
            let _ = vk_pipe_bind(pf.p_q8_to_kvi8, [r.b_k_cache, r.b_v_cache, c_q2kv], [sc.b_k_f16, sc.b_v_f16]);
            let _ = vk_cmd_dispatch(pf.p_q8_to_kvi8, 2, pos0 as i64, 1);
        }

        // Stage C: QSA in B_qsa<=4032 (6x168 exact wave-aligned!) macro-batches
        for qi in 0..n_qsa {
            let q_n  = qsa_len[qi];
            let qm64 = (q_n + 63) / 64;
            let qm32 = (q_n + 31) / 32;
            let use_sm_q = q_n <= 128;
            if use_sm_q {
                let _ = vk_pipe_bind(pf.p_gemm_i8_sm, [cur_q8_qsa[qi], cur_sc_qsa[qi], r.b_att_k_w, r.b_att_k_s, c_ak_v[qi]], [sc.b_att_k_4k]);
                let _ = vk_cmd_dispatch(pf.p_gemm_i8_sm, 16, qm32, 1);
                let _ = vk_pipe_bind(pf.p_gemm_i8_sm, [cur_q8_qsa[qi], cur_sc_qsa[qi], r.b_att_v_w, r.b_att_v_s, c_ak_v[qi]], [sc.b_att_v_4k]);
                let _ = vk_cmd_dispatch(pf.p_gemm_i8_sm, 16, qm32, 1);
            } else {
                let _ = vk_pipe_bind(pf.p_gemm_i8_big, [cur_q8_qsa[qi], cur_sc_qsa[qi], r.b_att_k_w, r.b_att_k_s, c_ak_v[qi]], [sc.b_att_k_4k]);
                let _ = vk_cmd_dispatch(pf.p_gemm_i8_big, 4, qm64, 1);
                let _ = vk_pipe_bind(pf.p_gemm_i8_big, [cur_q8_qsa[qi], cur_sc_qsa[qi], r.b_att_v_w, r.b_att_v_s, c_ak_v[qi]], [sc.b_att_v_4k]);
                let _ = vk_cmd_dispatch(pf.p_gemm_i8_big, 4, qm64, 1);
            }
            if q_n >= 256 {
                let _ = vk_pipe_bind(pf.p_gemm_i8_128, [cur_q8_qsa[qi], cur_sc_qsa[qi], r.b_att_q_w, r.b_att_q_s, c_aq_v[qi]], [sc.b_att_q_4k]);
                let _ = vk_cmd_dispatch(pf.p_gemm_i8_128, 64, (q_n + 127) / 128, 1);
            } else {
                let _ = vk_pipe_bind(pf.p_gemm_i8_big, [cur_q8_qsa[qi], cur_sc_qsa[qi], r.b_att_q_w, r.b_att_q_s, c_aq_v[qi]], [sc.b_att_q_4k]);
                let _ = vk_cmd_dispatch(pf.p_gemm_i8_big, 64, qm64, 1);
            }
            if prof_detail { let _ = vk_cmd_wait(); let t1 = clock_ns(); st_ms[3] = st_ms[3] + ((t1 - tp0) as f64) / 1.0e6; tp0 = t1; }

            if use_f16_kv {
                let _ = vk_pipe_bind(pf.p_kvw_f16, [sc.b_att_k_4k, sc.b_att_v_4k, r.b_att_qkn, r.b_cossin, c_pos_q_v[qi], c_al], [r.b_k_cache, r.b_v_cache, sc.b_k_f16, sc.b_v_f16]);
                let _ = vk_cmd_dispatch(pf.p_kvw_f16, 2, ((q_n + 63) / 64) * 64, 1);
            } else {
                let _ = vk_pipe_bind(pf.p_kvw, [sc.b_att_k_4k, sc.b_att_v_4k, r.b_att_qkn, r.b_cossin, c_pos_q_v[qi], c_al], [r.b_k_cache, r.b_v_cache]);
                let _ = vk_cmd_dispatch(pf.p_kvw, 2, q_n, 1);
            }
            if use_ix { bsl_pf_cu_ix_append(pf, r, sc, c_ix_v[qi], cur_q8_qsa[qi], cur_sc_qsa[qi], c_pos_q_v[qi], q_n); }
            if sparse {
                bsl_pf_cu_ix_attn(pf, r, sc, c_ix_v[qi], cur_q8_qsa[qi], cur_sc_qsa[qi], c_pos_q_v[qi], q_n);
            } else if use_f16_kv {
                let _ = vk_pipe_bind(pf.p_qa_f16, [sc.b_att_q_4k, r.b_att_qkn, r.b_cossin, sc.b_k_f16, sc.b_v_f16, c_pos_q_v[qi], c_qaf], [sc.b_mid_f32_4k]);
                let _ = vk_cmd_dispatch(pf.p_qa_f16, 2, (q_n + 15) / 16, 1);
            } else {
                let _ = vk_pipe_bind(pf.p_qa, [sc.b_att_q_4k, r.b_att_qkn, r.b_cossin, r.b_k_cache, r.b_v_cache, c_pos_q_v[qi], c_al], [sc.b_mid_f32_4k]);
                let _ = vk_cmd_dispatch(pf.p_qa, 2, (q_n + 1) / 2, 1);
            }
            if prof_detail { let _ = vk_cmd_wait(); let t1 = clock_ns(); st_ms[4] = st_ms[4] + ((t1 - tp0) as f64) / 1.0e6; tp0 = t1; }

            let _ = vk_pipe_bind(pf.p_quant_tok, [sc.b_mid_f32_4k, r.b_sh_gate, c_qmid_v[qi]], [sc.b_mid_q8_qsa, sc.b_mid_sc, sc.b_cur_nv, sc.b_sh_gt]);
            let _ = vk_cmd_dispatch(pf.p_quant_tok, 1, q_n, 1);
            let _ = vk_pipe_bind(pf.p_gemm_i8_big, [sc.b_mid_q8_qsa, sc.b_mid_sc, r.b_att_o_w, r.b_att_o_s, c_ao_v[qi]], [blk_out_qsa[qi]]);
            let _ = vk_cmd_dispatch(pf.p_gemm_i8_big, 16, qm64, 1);
            if prof_detail { let _ = vk_cmd_wait(); let t1 = clock_ns(); st_ms[3] = st_ms[3] + ((t1 - tp0) as f64) / 1.0e6; tp0 = t1; }
        }

        // Stage D + E: L2-Hot FFN HC + Router + Shared in B_hc<=2048 slices
        for si in 0..n_hc {
            let s_n  = hc_len[si];
            let sm64 = (s_n + 63) / 64;
            let sm32 = (s_n + 31) / 32;
            let sm8  = (s_n + 7) / 8;
            let use_sm = s_n <= 128;

            let _ = vk_pipe_bind(pf.p_hc_cn_inj, [sc.b_blk_out, sc.b_inj4_a, r.b_hc_norm, c_cnf_v[si]], [sc.b_res_hc, sc.b_hcn_q8, sc.b_hcn_sc]);
            let _ = vk_cmd_dispatch(pf.p_hc_cn_inj, 1, s_n, 1);
            let _ = vk_pipe_bind(pf.p_hc_inj, [sc.b_hcn_q8, sc.b_hcn_sc, r.b_hc_inj, c_inf_v[si]], [sc.b_inj4_f]);
            let _ = vk_cmd_dispatch(pf.p_hc_inj, 1, sm8, 1);
            if use_sm {
                let _ = vk_pipe_bind(pf.p_gemm_i8_sm, [sc.b_hcn_q8, sc.b_hcn_sc, r.b_hc_dn_w, r.b_hc_dn_s, c_fd_v[si]], [sc.b_hc_ds]);
                let _ = vk_cmd_dispatch(pf.p_gemm_i8_sm, 8, sm32, 1);
                let _ = vk_pipe_bind(pf.p_quant_tok, [sc.b_hc_ds, r.b_sh_gate, c_qhcd_v[si]], [sc.b_mid_q8_hc, sc.b_mid_sc, sc.b_cur_nv, sc.b_sh_gt]);
                let _ = vk_cmd_dispatch(pf.p_quant_tok, 1, s_n, 1);
            } else {
                let _ = vk_pipe_bind(pf.p_hc_dn_sk8, [sc.b_hcn_q8, r.b_hc_dn_w, c_fdsk_v[si]], [sc.b_cur_big]);
                let _ = vk_cmd_dispatch(pf.p_hc_dn_sk8, 2, sm64, 8);
                let _ = vk_pipe_bind(pf.p_hc_dn_red, [sc.b_cur_big, sc.b_hcn_sc, r.b_hc_dn_s, c_fdrd_v[si]], [sc.b_mid_q8_hc, sc.b_mid_sc]);
                let _ = vk_cmd_dispatch(pf.p_hc_dn_red, 1, (s_n + 3) / 4, 1);
            }
            let _ = vk_pipe_bind(pf.p_hc_up_mix, [sc.b_mid_q8_hc, sc.b_mid_sc, r.b_hc_up_w, r.b_hc_up_s, sc.b_hcn_q8, sc.b_hcn_sc, c_fu_v[si]], [sc.b_cur_big]);
            let _ = vk_cmd_dispatch(pf.p_hc_up_mix, 32, sm64, 1);
            let _ = vk_pipe_bind(pf.p_quant_tok, [sc.b_cur_big, r.b_sh_gate, c_qcnv_v[si]], [sc.b_cur_q8, sc.b_cur_sc, sc.b_cur_nv, sc.b_sh_gt]);
            let _ = vk_cmd_dispatch(pf.p_quant_tok, 1, s_n, 1);
            if prof_detail { let _ = vk_cmd_wait(); let t1 = clock_ns(); st_ms[5] = st_ms[5] + ((t1 - tp0) as f64) / 1.0e6; tp0 = t1; }

            let _ = vk_pipe_bind(pf.p_gemm_f16_thin, [sc.b_cur_big, r.b_router, c_rt_v[si]], [sc.b_hc_ds]);
            let _ = vk_cmd_dispatch(pf.p_gemm_f16_thin, 4, sm32, 1);
            let _ = vk_pipe_bind(pf.p_rt_top8, [sc.b_hc_ds, r.b_slot_map, r.b_rd_cfg, c_rtt_v[si]], [sc.b_top_ids, sc.b_top_w]);
            let _ = vk_cmd_dispatch(pf.p_rt_top8, (s_n + 3) / 4, 1, 1);
            if use_sm {
                let _ = vk_pipe_bind(pf.p_gemm_i8_sm, [sc.b_cur_q8, sc.b_cur_sc, r.b_sh_g_w, r.b_sh_g_s, c_shgu_v[si]], [sc.b_sh_g]);
                let _ = vk_cmd_dispatch(pf.p_gemm_i8_sm, 16, sm32, 1);
                let _ = vk_pipe_bind(pf.p_gemm_i8_sm, [sc.b_cur_q8, sc.b_cur_sc, r.b_sh_u_w, r.b_sh_u_s, c_shgu_v[si]], [sc.b_sh_u]);
                let _ = vk_cmd_dispatch(pf.p_gemm_i8_sm, 16, sm32, 1);
            } else if s_n >= 256 {
                let sm128_s = (s_n + 127) / 128;
                let _ = vk_pipe_bind(pf.p_gemm_i8_128, [sc.b_cur_q8, sc.b_cur_sc, r.b_sh_g_w, r.b_sh_g_s, c_shgu_v[si]], [sc.b_sh_g]);
                let _ = vk_cmd_dispatch(pf.p_gemm_i8_128, 4, sm128_s, 1);
                let _ = vk_pipe_bind(pf.p_gemm_i8_128, [sc.b_cur_q8, sc.b_cur_sc, r.b_sh_u_w, r.b_sh_u_s, c_shgu_v[si]], [sc.b_sh_u]);
                let _ = vk_cmd_dispatch(pf.p_gemm_i8_128, 4, sm128_s, 1);
            } else {
                let _ = vk_pipe_bind(pf.p_gemm_i8_big, [sc.b_cur_q8, sc.b_cur_sc, r.b_sh_g_w, r.b_sh_g_s, c_shgu_v[si]], [sc.b_sh_g]);
                let _ = vk_cmd_dispatch(pf.p_gemm_i8_big, 4, sm64, 1);
                let _ = vk_pipe_bind(pf.p_gemm_i8_big, [sc.b_cur_q8, sc.b_cur_sc, r.b_sh_u_w, r.b_sh_u_s, c_shgu_v[si]], [sc.b_sh_u]);
                let _ = vk_cmd_dispatch(pf.p_gemm_i8_big, 4, sm64, 1);
            }
            let _ = vk_pipe_bind(pf.p_sh_swiglu, [sc.b_sh_g, sc.b_sh_u, sc.b_sh_gt, c_snu_v[si]], [sc.b_mid_q8_sh, sc.b_mid_sc]);
            let _ = vk_cmd_dispatch(pf.p_sh_swiglu, 1, s_n, 1);
            let _ = vk_pipe_bind(pf.p_gemm_i8_big, [sc.b_mid_q8_sh, sc.b_mid_sc, r.b_sh_d_w, r.b_sh_d_s, c_shd_v[si]], [blk_out_hc[si]]);
            let _ = vk_cmd_dispatch(pf.p_gemm_i8_big, 16, sm64, 1);
            if prof_detail { let _ = vk_cmd_wait(); let t1 = clock_ns(); st_ms[6] = st_ms[6] + ((t1 - tp0) as f64) / 1.0e6; tp0 = t1; }
        }
    }
    return true;
}

// Fast path for final QSA layer (l == L - 1): populates FULL KV cache (0..nv-1),
// then (only if need_last_out) computes att_q/qsa_flash/att_o/hcF/shRt on ONLY token nv - 1!
// Returns blk_out_last buffer alias (>=0 when need_last_out) or -1.
fn bsl_pf_cu_run_last_qsa_layer(
    pf: BslPfCu&, r: const BslPfCuRefs&, sc: const BslPfCuScratch&,
    l: i64, att_idx: i64, pos0: u32, nv: i64, need_last_out: bool,
    n_hc: i64, hc_tok0: const i64[:], hc_len: const i64[:],
    cur_q8_hc: const i64[:], cur_sc_hc: const i64[:],
    n_qsa: i64, qsa_tok0: const i64[:], qsa_len: const i64[:],
    cur_q8_qsa: const i64[:], cur_sc_qsa: const i64[:],
    moe_cfgs: i64[:]
) -> i64 {
    let lu = l as u32;
    let nvu = nv as u32;
    let last_u = (nv - 1) as u32;
    let a_hc = (l * 2) as u32;
    let f_hc = (l * 2 + 1) as u32;
    let al = att_idx as u32;
    let use_f16_kv = (pos0 & 63) == 0;
    let total_kv = (pos0 as i64) + nv;
    let nv64 = (total_kv + 63) / 64;

    let use_ix = r.b_ix_pool >= 0;
    let sparse = use_ix && total_kv > IX_DENSE_MAX;
    let v_blk: u32 = if sparse { 1 } else { 0 };
    let c_al   = pf_cfg6(pf, al, r.max_seq as u32, total_kv as u32, nv64 as u32, v_blk, 0);
    let c_qaf  = if use_f16_kv { pf_cfg4(pf, al, total_kv as u32, nv64 as u32, 0) } else { -1 };
    let c_q2kv = if use_f16_kv && pos0 > 0 { pf_cfg6(pf, al, r.max_seq as u32, pos0, nv64 as u32, v_blk, 0) } else { -1 };

    var c_cn_v: i64[>..]   = []; c_cn_v.resize(n_hc, -1);
    var c_ina_v: i64[>..]  = []; c_ina_v.resize(n_hc, -1);
    var c_ad_v: i64[>..]   = []; c_ad_v.resize(n_hc, -1);
    var c_adsk_v: i64[>..] = []; c_adsk_v.resize(n_hc, -1);
    var c_adrd_v: i64[>..] = []; c_adrd_v.resize(n_hc, -1);
    var c_qhcd_v: i64[>..] = []; c_qhcd_v.resize(n_hc, -1);
    var c_au_v: i64[>..]   = []; c_au_v.resize(n_hc, -1);
    var c_qcur_v: i64[>..] = []; c_qcur_v.resize(n_hc, -1);
    var csn: i64 = -1;
    var s_ad: i64 = -1; var s_adsk: i64 = -1; var s_adrd: i64 = -1;
    var s_qhcd: i64 = -1; var s_au: i64 = -1; var s_qcur: i64 = -1;
    for si in 0..n_hc {
        let s_n  = hc_len[si];
        let snu  = s_n as u32;
        let st0u = hc_tok0[si] as u32;
        if s_n != csn {
            csn    = s_n;
            s_ad   = pf_cfg6(pf, snu, 256, 256, a_hc * 256 * 512, a_hc * 256, 1);
            s_adsk = pf_cfg4(pf, snu, a_hc * 256 * 512, 0, 0);
            s_adrd = pf_cfg2(pf, snu, a_hc * 256);
            s_qhcd = pf_cfg6(pf, snu, 64, 0, 0, 0, 0);
            s_au   = pf_cfg4(pf, snu, a_hc * 8192 * 16, a_hc * 8192, 0);
            s_qcur = pf_cfg6(pf, snu, 512, 0, 0, 0, 1);
        }
        c_ad_v[si]   = s_ad;   c_adsk_v[si] = s_adsk; c_adrd_v[si] = s_adrd;
        c_qhcd_v[si] = s_qhcd; c_au_v[si]   = s_au;   c_qcur_v[si] = s_qcur;
        c_cn_v[si]   = pf_cfg8(pf, snu, st0u, st0u, st0u, a_hc * 8192, 2, 0, 0);
        c_ina_v[si]  = pf_cfg4(pf, snu, a_hc * 4 * 1024, st0u, 0);
    }

    var c_ak_v: i64[>..]    = []; c_ak_v.resize(n_qsa, -1);
    var c_pos_q_v: i64[>..] = []; c_pos_q_v.resize(n_qsa, -1);
    var c_ix_v: BslPfIxCfg[>..] = [];
    var qsn: i64 = -1;
    var s_ak: i64 = -1;
    for qi in 0..n_qsa {
        let q_t0 = qsa_tok0[qi];
        let q_n  = qsa_len[qi];
        let qnu  = q_n as u32;
        if q_n != qsn {
            qsn  = q_n;
            s_ak = pf_cfg6(pf, qnu, 512, 64, al * 512 * 128, al * 512, 0);
        }
        c_ak_v[qi]    = s_ak;
        c_pos_q_v[qi] = pf_cfg2(pf, pos0 + (q_t0 as u32), pos0 + ((q_t0 + q_n) as u32));
        if use_ix { c_ix_v.push(bsl_pf_cu_ix_cfg(pf, r, sc, al, q_n, 0, total_kv)); }
    }
    if sparse && need_last_out { c_ix_v.push(bsl_pf_cu_ix_cfg(pf, r, sc, al, 0, 1, total_kv)); }

    // 1-token configs for final token nv - 1 (only when need_last_out)
    var c_aq_1: i64 = -1;   var c_pos_1: i64 = -1;  var c_qmid_1: i64 = -1; var c_ao_1: i64 = -1;
    var c_cnf_1: i64 = -1;  var c_inf_1: i64 = -1;  var c_fd_1: i64 = -1;   var c_qhcd_1: i64 = -1;
    var c_fu_1: i64 = -1;   var c_qcnv_1: i64 = -1; var c_rt_1: i64 = -1;   var c_rtt_1: i64 = -1;
    var c_shgu_1: i64 = -1; var c_snu_1: i64 = -1;  var c_shd_1: i64 = -1;
    if need_last_out {
        let aq_flags: u32 = if use_f16_kv { 2 } else { 0 };
        c_aq_1   = pf_cfg6(pf, 1, 8192, 64, al * 8192 * 128, al * 8192, aq_flags);
        c_pos_1  = pf_cfg2(pf, pos0 + last_u, pos0 + nvu);
        c_qmid_1 = pf_cfg6(pf, 1, 1024, 0, 0, 0, 0);
        c_ao_1   = pf_cfg6(pf, 1, 2048, 128, al * 2048 * 256, al * 2048, 0);
        c_cnf_1  = pf_cfg8(pf, 1, last_u, last_u, last_u, f_hc * 8192, 2, 0, 0);
        c_inf_1  = pf_cfg4(pf, 1, f_hc * 4 * 1024, last_u, 0);
        c_fd_1   = pf_cfg6(pf, 1, 256, 256, f_hc * 256 * 512, f_hc * 256, 1);
        c_qhcd_1 = pf_cfg6(pf, 1, 64, 0, 0, 0, 0);
        c_fu_1   = pf_cfg4(pf, 1, f_hc * 8192 * 16, f_hc * 8192, 0);
        c_qcnv_1 = pf_cfg6(pf, 1, 512, 1, 0, lu * 1024, 1);
        c_rt_1   = pf_cfg4(pf, 1, 256, 256, lu * 256 * 256);
        c_rtt_1  = pf_cfg4(pf, 1, 0, lu, 0);
        c_shgu_1 = pf_cfg6(pf, 1, 512, 64, lu * 512 * 128, lu * 512, 0);
        c_snu_1  = pf_cfg1(pf, 1);
        c_shd_1  = pf_cfg6(pf, 1, 2048, 16, lu * 2048 * 32, lu * 2048, 0);
        moe_cfgs[0] = pf_cfg2(pf, 8, lu);
        moe_cfgs[1] = pf_cfg2(pf, lu, r.host_bank_cap as u32);
        moe_cfgs[2] = pf_cfg1(pf, 8);
        moe_cfgs[3] = pf_cfg4(pf, lu * 256, 110593, 36864, 110592);
        moe_cfgs[4] = pf_cfg4(pf, lu * 256, 110593, 73728, 110592);
        moe_cfgs[5] = pf_cfg4(pf, 0, 110593, 36864, 110592);
        moe_cfgs[6] = pf_cfg4(pf, 0, 110593, 73728, 110592);
    }
    pf_cfg_flush(pf);

    // 1. hcA for ALL nv tokens (needed for K/V cache across the entire prompt)
    for si in 0..n_hc {
        let s_n  = hc_len[si];
        let sm64 = (s_n + 63) / 64;
        let sm32 = (s_n + 31) / 32;
        let sm8  = (s_n + 7) / 8;
        let use_sm = s_n <= 128;

        let _ = vk_pipe_bind(pf.p_hc_cn_inj, [sc.b_blk_out, sc.b_inj4_f, r.b_hc_norm, c_cn_v[si]], [sc.b_res_hc, sc.b_hcn_q8, sc.b_hcn_sc]);
        let _ = vk_cmd_dispatch(pf.p_hc_cn_inj, 1, s_n, 1);
        let _ = vk_pipe_bind(pf.p_hc_inj, [sc.b_hcn_q8, sc.b_hcn_sc, r.b_hc_inj, c_ina_v[si]], [sc.b_inj4_a]);
        let _ = vk_cmd_dispatch(pf.p_hc_inj, 1, sm8, 1);
        if use_sm {
            let _ = vk_pipe_bind(pf.p_gemm_i8_sm, [sc.b_hcn_q8, sc.b_hcn_sc, r.b_hc_dn_w, r.b_hc_dn_s, c_ad_v[si]], [sc.b_hc_ds]);
            let _ = vk_cmd_dispatch(pf.p_gemm_i8_sm, 8, sm32, 1);
            let _ = vk_pipe_bind(pf.p_quant_tok, [sc.b_hc_ds, r.b_sh_gate, c_qhcd_v[si]], [sc.b_mid_q8_hc, sc.b_mid_sc, sc.b_cur_nv, sc.b_sh_gt]);
            let _ = vk_cmd_dispatch(pf.p_quant_tok, 1, s_n, 1);
        } else {
            let _ = vk_pipe_bind(pf.p_hc_dn_sk8, [sc.b_hcn_q8, r.b_hc_dn_w, c_adsk_v[si]], [sc.b_cur_big]);
            let _ = vk_cmd_dispatch(pf.p_hc_dn_sk8, 2, sm64, 8);
            let _ = vk_pipe_bind(pf.p_hc_dn_red, [sc.b_cur_big, sc.b_hcn_sc, r.b_hc_dn_s, c_adrd_v[si]], [sc.b_mid_q8_hc, sc.b_mid_sc]);
            let _ = vk_cmd_dispatch(pf.p_hc_dn_red, 1, (s_n + 3) / 4, 1);
        }
        let _ = vk_pipe_bind(pf.p_hc_up_mix, [sc.b_mid_q8_hc, sc.b_mid_sc, r.b_hc_up_w, r.b_hc_up_s, sc.b_hcn_q8, sc.b_hcn_sc, c_au_v[si]], [sc.b_cur_big]);
        let _ = vk_cmd_dispatch(pf.p_hc_up_mix, 32, sm64, 1);
        let _ = vk_pipe_bind(pf.p_quant_tok, [sc.b_cur_big, r.b_sh_gate, c_qcur_v[si]], [cur_q8_hc[si], cur_sc_hc[si], sc.b_cur_nv, sc.b_sh_gt]);
        let _ = vk_cmd_dispatch(pf.p_quant_tok, 1, s_n, 1);
    }

    // 2. att_k + att_v + KV cache write for ALL nv tokens (skipping att_q/flash/att_o for 0..nv-2!)
    if use_f16_kv && pos0 > 0 && need_last_out {
        let _ = vk_pipe_bind(pf.p_q8_to_kvi8, [r.b_k_cache, r.b_v_cache, c_q2kv], [sc.b_k_f16, sc.b_v_f16]);
        let _ = vk_cmd_dispatch(pf.p_q8_to_kvi8, 2, pos0 as i64, 1);
    }
    for qi in 0..n_qsa {
        let q_n  = qsa_len[qi];
        let qm64 = (q_n + 63) / 64;
        let qm32 = (q_n + 31) / 32;
        if q_n <= 128 {
            let _ = vk_pipe_bind(pf.p_gemm_i8_sm, [cur_q8_qsa[qi], cur_sc_qsa[qi], r.b_att_k_w, r.b_att_k_s, c_ak_v[qi]], [sc.b_att_k_4k]);
            let _ = vk_cmd_dispatch(pf.p_gemm_i8_sm, 16, qm32, 1);
            let _ = vk_pipe_bind(pf.p_gemm_i8_sm, [cur_q8_qsa[qi], cur_sc_qsa[qi], r.b_att_v_w, r.b_att_v_s, c_ak_v[qi]], [sc.b_att_v_4k]);
            let _ = vk_cmd_dispatch(pf.p_gemm_i8_sm, 16, qm32, 1);
        } else {
            let _ = vk_pipe_bind(pf.p_gemm_i8_big, [cur_q8_qsa[qi], cur_sc_qsa[qi], r.b_att_k_w, r.b_att_k_s, c_ak_v[qi]], [sc.b_att_k_4k]);
            let _ = vk_cmd_dispatch(pf.p_gemm_i8_big, 4, qm64, 1);
            let _ = vk_pipe_bind(pf.p_gemm_i8_big, [cur_q8_qsa[qi], cur_sc_qsa[qi], r.b_att_v_w, r.b_att_v_s, c_ak_v[qi]], [sc.b_att_v_4k]);
            let _ = vk_cmd_dispatch(pf.p_gemm_i8_big, 4, qm64, 1);
        }
        if use_f16_kv {
            let _ = vk_pipe_bind(pf.p_kvw_f16, [sc.b_att_k_4k, sc.b_att_v_4k, r.b_att_qkn, r.b_cossin, c_pos_q_v[qi], c_al], [r.b_k_cache, r.b_v_cache, sc.b_k_f16, sc.b_v_f16]);
            let _ = vk_cmd_dispatch(pf.p_kvw_f16, 2, ((q_n + 63) / 64) * 64, 1);
        } else {
            let _ = vk_pipe_bind(pf.p_kvw, [sc.b_att_k_4k, sc.b_att_v_4k, r.b_att_qkn, r.b_cossin, c_pos_q_v[qi], c_al], [r.b_k_cache, r.b_v_cache]);
            let _ = vk_cmd_dispatch(pf.p_kvw, 2, q_n, 1);
        }
        if use_ix { bsl_pf_cu_ix_append(pf, r, sc, c_ix_v[qi], cur_q8_qsa[qi], cur_sc_qsa[qi], c_pos_q_v[qi], q_n); }
    }

    if !need_last_out { return -1; }

    // 3. ONLY final token (nv - 1) through att_q -> qsa_flash -> att_o -> hcF -> shRt!
    let cur_q8_last  = vk_buf_alias(sc.b_cur_q8, (nv - 1) * 512 * 4, 512 * 4);
    let cur_sc_last  = vk_buf_alias(sc.b_cur_sc, (nv - 1) * 4, 4);
    let blk_out_last = vk_buf_alias(sc.b_blk_out, (nv - 1) * 2048 * 4, 2048 * 4);

    let _ = vk_pipe_bind(pf.p_gemm_i8_big, [cur_q8_last, cur_sc_last, r.b_att_q_w, r.b_att_q_s, c_aq_1], [sc.b_att_q_4k]);
    let _ = vk_cmd_dispatch(pf.p_gemm_i8_big, 64, 1, 1);
    if sparse {
        bsl_pf_cu_ix_attn(pf, r, sc, c_ix_v[n_qsa], cur_q8_last, cur_sc_last, c_pos_1, 1);
    } else if use_f16_kv {
        let _ = vk_pipe_bind(pf.p_qa_f16, [sc.b_att_q_4k, r.b_att_qkn, r.b_cossin, sc.b_k_f16, sc.b_v_f16, c_pos_1, c_qaf], [sc.b_mid_f32_4k]);
        let _ = vk_cmd_dispatch(pf.p_qa_f16, 2, 1, 1);
    } else {
        let _ = vk_pipe_bind(pf.p_qa, [sc.b_att_q_4k, r.b_att_qkn, r.b_cossin, r.b_k_cache, r.b_v_cache, c_pos_1, c_al], [sc.b_mid_f32_4k]);
        let _ = vk_cmd_dispatch(pf.p_qa, 2, 1, 1);
    }
    let _ = vk_pipe_bind(pf.p_quant_tok, [sc.b_mid_f32_4k, r.b_sh_gate, c_qmid_1], [sc.b_mid_q8_qsa, sc.b_mid_sc, sc.b_cur_nv, sc.b_sh_gt]);
    let _ = vk_cmd_dispatch(pf.p_quant_tok, 1, 1, 1);
    let _ = vk_pipe_bind(pf.p_gemm_i8_sm, [sc.b_mid_q8_qsa, sc.b_mid_sc, r.b_att_o_w, r.b_att_o_s, c_ao_1], [blk_out_last]);
    let _ = vk_cmd_dispatch(pf.p_gemm_i8_sm, 64, 1, 1);

    let _ = vk_pipe_bind(pf.p_hc_cn_inj, [sc.b_blk_out, sc.b_inj4_a, r.b_hc_norm, c_cnf_1], [sc.b_res_hc, sc.b_hcn_q8, sc.b_hcn_sc]);
    let _ = vk_cmd_dispatch(pf.p_hc_cn_inj, 1, 1, 1);
    let _ = vk_pipe_bind(pf.p_hc_inj, [sc.b_hcn_q8, sc.b_hcn_sc, r.b_hc_inj, c_inf_1], [sc.b_inj4_f]);
    let _ = vk_cmd_dispatch(pf.p_hc_inj, 1, 1, 1);
    let _ = vk_pipe_bind(pf.p_gemm_i8_sm, [sc.b_hcn_q8, sc.b_hcn_sc, r.b_hc_dn_w, r.b_hc_dn_s, c_fd_1], [sc.b_hc_ds]);
    let _ = vk_cmd_dispatch(pf.p_gemm_i8_sm, 8, 1, 1);
    let _ = vk_pipe_bind(pf.p_quant_tok, [sc.b_hc_ds, r.b_sh_gate, c_qhcd_1], [sc.b_mid_q8_hc, sc.b_mid_sc, sc.b_cur_nv, sc.b_sh_gt]);
    let _ = vk_cmd_dispatch(pf.p_quant_tok, 1, 1, 1);
    let _ = vk_pipe_bind(pf.p_hc_up_mix, [sc.b_mid_q8_hc, sc.b_mid_sc, r.b_hc_up_w, r.b_hc_up_s, sc.b_hcn_q8, sc.b_hcn_sc, c_fu_1], [sc.b_cur_big]);
    let _ = vk_cmd_dispatch(pf.p_hc_up_mix, 32, 1, 1);
    let _ = vk_pipe_bind(pf.p_quant_tok, [sc.b_cur_big, r.b_sh_gate, c_qcnv_1], [sc.b_cur_q8, sc.b_cur_sc, sc.b_cur_nv, sc.b_sh_gt]);
    let _ = vk_cmd_dispatch(pf.p_quant_tok, 1, 1, 1);

    let _ = vk_pipe_bind(pf.p_gemm_f16_thin, [sc.b_cur_big, r.b_router, c_rt_1], [sc.b_hc_ds]);
    let _ = vk_cmd_dispatch(pf.p_gemm_f16_thin, 4, 1, 1);
    let _ = vk_pipe_bind(pf.p_rt_top8, [sc.b_hc_ds, r.b_slot_map, r.b_rd_cfg, c_rtt_1], [sc.b_top_ids, sc.b_top_w]);
    let _ = vk_cmd_dispatch(pf.p_rt_top8, 1, 1, 1);
    let _ = vk_pipe_bind(pf.p_gemm_i8_sm, [sc.b_cur_q8, sc.b_cur_sc, r.b_sh_g_w, r.b_sh_g_s, c_shgu_1], [sc.b_sh_g]);
    let _ = vk_cmd_dispatch(pf.p_gemm_i8_sm, 16, 1, 1);
    let _ = vk_pipe_bind(pf.p_gemm_i8_sm, [sc.b_cur_q8, sc.b_cur_sc, r.b_sh_u_w, r.b_sh_u_s, c_shgu_1], [sc.b_sh_u]);
    let _ = vk_cmd_dispatch(pf.p_gemm_i8_sm, 16, 1, 1);
    let _ = vk_pipe_bind(pf.p_sh_swiglu, [sc.b_sh_g, sc.b_sh_u, sc.b_sh_gt, c_snu_1], [sc.b_mid_q8_sh, sc.b_mid_sc]);
    let _ = vk_cmd_dispatch(pf.p_sh_swiglu, 1, 1, 1);
    let _ = vk_pipe_bind(pf.p_gemm_i8_sm, [sc.b_mid_q8_sh, sc.b_mid_sc, r.b_sh_d_w, r.b_sh_d_s, c_shd_1], [blk_out_last]);
    let _ = vk_cmd_dispatch(pf.p_gemm_i8_sm, 64, 1, 1);

    let _ = vk_buf_free(cur_q8_last);
    let _ = vk_buf_free(cur_sc_last);
    return blk_out_last;
}

fn bsl_pf_cu_dispatch_cold_batch(
    pf: BslPfCu&, r: const BslPfCuRefs&, sc: const BslPfCuScratch&,
    dma_slot: i64, mslot: i64, d_grp: i64, c_gu_d: i64, c_dn_d: i64
) -> bool {
    if vk_cmd_wait_dma(dma_slot) != 0 { return false; }
    let _ = vk_pipe_bind(
        pf.p_moe_gu,
        [sc.b_cur_nv, sc.b_stok, pf.b_dma_eid[mslot], pf.b_dma_off[mslot], pf.b_dma_cnt[mslot], pf.b_dma_n[mslot], pf.b_dma_smap[mslot], r.b_exp_dma, c_gu_d],
        [sc.b_mid_nv]
    );
    let _ = vk_cmd_dispatch(pf.p_moe_gu, 8, d_grp, 1);
    let _ = vk_pipe_bind(
        pf.p_moe_dn,
        [sc.b_mid_nv, sc.b_stok, sc.b_swgt, pf.b_dma_eid[mslot], pf.b_dma_off[mslot], pf.b_dma_cnt[mslot], pf.b_dma_n[mslot], pf.b_dma_smap[mslot], r.b_exp_dma, c_dn_d],
        [sc.b_blk_out]
    );
    let _ = vk_cmd_dispatch(pf.p_moe_dn, d_grp, 16, 1);
    if vk_cmd_submit_wait_dma(dma_slot) != 0 { return false; }
    return true;
}

fn bsl_pf_cu_stage_cold_list(
    pf: BslPfCu&, r: const BslPfCuRefs&,
    dma_slot: i64, mslot: i64, use_gpu_wait: bool, rem_ce: const i64[:], i0: i64, i1: i64
) -> i64, i64, bool {
    if use_gpu_wait {
        if vk_dma_wait_comp(dma_slot) != 0 { return 0, 0, false; }
    } else {
        if vk_dma_begin(dma_slot) != 0 { return 0, 0, false; }
    }
    let n = i1 - i0;
    var srcb: i64[32] = [0; 32];
    var srcs: i64[32] = [0; 32];
    var d_grp: i64 = 0;
    var c_toks: i64 = 0;
    for k in 0..n {
        let ce    = rem_ce[i0 + k];
        let eid   = pf.cold_info_h[ce * 4 + 0];
        let h_idx = pf.cold_info_h[ce * 4 + 1];
        let off   = pf.cold_info_h[ce * 4 + 2] as i64;
        let cnt   = pf.cold_info_h[ce * 4 + 3] as i64;
        c_toks = c_toks + cnt;
        let dslot = (dma_slot * 32 + k) as u32;
        pf.dma_smap_h[eid as i64] = dslot;
        var src_b: i64 = r.b_exp4;
        var src_slot: i64 = h_idx as i64;
        if (h_idx >> 16) == 6 {
            src_b = pf.b_exp_backup;
            src_slot = (h_idx & 65535) as i64;
        } else if (h_idx as i64) >= r.host_bank_cap {
            src_b = r.b_exp5;
            src_slot = (h_idx as i64) - r.host_bank_cap;
        }
        srcb[k] = src_b;
        srcs[k] = src_slot;
        var sub: i64 = 0;
        while sub < cnt {
            let take = if cnt - sub > 128 { 128 } else { cnt - sub };
            pf.dma_eid_h[d_grp] = eid;
            pf.dma_off_h[d_grp] = (off + sub) as u32;
            pf.dma_cnt_h[d_grp] = take as u32;
            d_grp = d_grp + 1;
            sub = sub + take;
        }
    }
    // Coalesce contiguous (src_b, src_slot) runs -> 57.8 GB/s vs 41.3 GB/s per-expert copies!
    var k: i64 = 0;
    while k < n {
        var j = k + 1;
        while j < n && srcb[j] == srcb[k] && srcs[j] == srcs[j - 1] + 1 { j = j + 1; }
        let run = j - k;
        let dslot0 = dma_slot * 32 + k;
        if vk_dma_copy(dma_slot, srcb[k], srcs[k] * r.blob_bytes, r.b_exp_dma, dslot0 * r.blob_bytes, run * r.blob_bytes) != 0 {
            return 0, c_toks, false;
        }
        k = j;
    }
    if d_grp > 0 {
        let b_mh = pf.b_dma_meta_h[mslot];
        let b_md = pf.b_dma_meta_d[mslot];
        let ts = pf.dma_tile_stride;
        let _ = vk_upload_u32_at(b_mh, 0, pf.dma_smap_h);
        let _ = vk_upload_u32_at(b_mh, 1024, [d_grp as u32]);
        let _ = vk_upload_u32_at(b_mh, 1280, pf.dma_eid_h[0 .. d_grp]);
        let _ = vk_upload_u32_at(b_mh, 1280 + ts, pf.dma_off_h[0 .. d_grp]);
        let _ = vk_upload_u32_at(b_mh, 1280 + 2 * ts, pf.dma_cnt_h[0 .. d_grp]);
        if vk_dma_copy(dma_slot, b_mh, 0, b_md, 0, pf.dma_meta_bytes) != 0 {
            return 0, c_toks, false;
        }
    }
    if vk_dma_record(dma_slot) != 0 { return 0, c_toks, false; }
    return d_grp, c_toks, true;
}

fn bsl_pf_cu_sort_cold_by_src(pf: const BslPfCu&, r: const BslPfCuRefs&, ce_arr: i64[:], n: i64) {
    var keys: i64[256] = [0; 256];
    for i in 0..n {
        let h_idx = pf.cold_info_h[ce_arr[i] * 4 + 1];
        var bnk: i64 = 4;
        var sl: i64 = h_idx as i64;
        if (h_idx >> 16) == 6 {
            bnk = 6;
            sl = (h_idx & 65535) as i64;
        } else if (h_idx as i64) >= r.host_bank_cap {
            bnk = 5;
            sl = (h_idx as i64) - r.host_bank_cap;
        }
        keys[i] = (bnk << 20) | sl;
    }
    for i in 1..n {
        let kc = ce_arr[i]; let kk = keys[i];
        var j = i - 1;
        while j >= 0 && keys[j] > kk {
            ce_arr[j + 1] = ce_arr[j];
            keys[j + 1] = keys[j];
            j = j - 1;
        }
        ce_arr[j + 1] = kc;
        keys[j + 1] = kk;
    }
}

fn bsl_pf_cu_run_layer_moe(
    pf: BslPfCu&, r: const BslPfCuRefs&, sc: const BslPfCuScratch&,
    l: i64, nv: i64, do_profile: bool, st_ms: f64[:], moe_cfgs: const i64[:]
) -> i64, i64, bool {
    var tm0: i64 = 0;
    if do_profile { let _ = vk_cmd_wait(); tm0 = clock_ns(); }
    let ts_wg = ((nv * 8) + 255) / 256;

    // All 7 MoE configs were already bulk-flushed at top of layer!
    let c_cnt  = moe_cfgs[0];
    let c_bld  = moe_cfgs[1];
    let c_sct  = moe_cfgs[2];
    let c_gu_h = moe_cfgs[3];
    let c_dn_h = moe_cfgs[4];
    let c_gu_d = moe_cfgs[5];
    let c_dn_d = moe_cfgs[6];

    let _ = vk_cmd_zero_buf(sc.b_exp_cnt, 0, 256 * 4);
    let _ = vk_pipe_bind(pf.p_moe_cnt, [sc.b_top_ids, c_cnt], [sc.b_exp_cnt, sc.b_hit_cnt]);
    let _ = vk_cmd_dispatch(pf.p_moe_cnt, ts_wg, 1, 1);

    let _ = vk_pipe_bind(
        pf.p_moe_bld, [sc.b_exp_cnt, r.b_slot_map, c_bld],
        [sc.b_exp_off, sc.b_exp_cur, sc.b_hot_eid, sc.b_hot_off, sc.b_hot_cnt, pf.b_hot_meta, pf.b_cold_info]
    );
    let _ = vk_cmd_dispatch(pf.p_moe_bld, 1, 1, 1);

    let _ = vk_pipe_bind(pf.p_moe_sct, [sc.b_top_ids, sc.b_top_w, c_sct], [sc.b_exp_cur, sc.b_stok, sc.b_swgt]);
    let _ = vk_cmd_dispatch(pf.p_moe_sct, ts_wg, 1, 1);

    // 1 sync per layer: read HotMeta (8 B) + ColdInfo (<=4 KB) from pinned host memory!
    if vk_cmd_wait() < 0.0 { return 0, 0, false; }
    if do_profile { let t1 = clock_ns(); st_ms[8] = st_ms[8] + ((t1 - tm0) as f64) / 1.0e6; tm0 = t1; }

    var hm: u32[2] = [0; 2];
    let _ = vk_download_u32(pf.b_hot_meta, hm);
    let n_hot_tiles = hm[0] as i64;
    let n_cold_exps = hm[1] as i64;
    var cold_toks: i64 = 0;

    if n_hot_tiles > 0 {
        let _ = vk_cmd_copy_buffer_raw(pf.b_hot_meta, 0, pf.b_hot_meta_d, 0, 8);
    }

    // Coalesced 57.8 GB/s Batch 0 + Batch 1 H2D DMA overlapped 100% with Hot MoE (zero L2 pollution on mbs!)
    var all_ce: i64[256] = [0; 256];
    var g0: i64 = 0; var g1: i64 = 0; var ce_next: i64 = 0;
    if n_cold_exps > 0 {
        let _ = vk_download_u32(pf.b_cold_info, pf.cold_info_h[0 .. n_cold_exps * 4]);
        for i in 0..n_cold_exps { all_ce[i] = i; }
        if n_cold_exps > 1 { bsl_pf_cu_sort_cold_by_src(pf, r, all_ce, n_cold_exps); }
        let b0_end = if n_cold_exps > 32 { 32 } else { n_cold_exps };
        let dg0, ct0, ok0 = bsl_pf_cu_stage_cold_list(pf, r, 0, 0, true, all_ce, 0, b0_end);
        if !ok0 { return n_cold_exps, cold_toks, false; }
        g0 = dg0; cold_toks = cold_toks + ct0; ce_next = b0_end;
        if n_cold_exps > 32 {
            let b1_end = if n_cold_exps > 64 { 64 } else { n_cold_exps };
            let dg1, ct1, ok1 = bsl_pf_cu_stage_cold_list(pf, r, 1, 1, true, all_ce, 32, b1_end);
            if !ok1 { return n_cold_exps, cold_toks, false; }
            g1 = dg1; cold_toks = cold_toks + ct1; ce_next = b1_end;
        }
    }

    // 1. Run ALL Hot VRAM experts on compute stream IN PARALLEL with Batch 0 + Batch 1 DMA!
    if n_hot_tiles > 0 {
        let _ = vk_pipe_bind(
            pf.p_moe_gu,
            [sc.b_cur_nv, sc.b_stok, sc.b_hot_eid, sc.b_hot_off, sc.b_hot_cnt, pf.b_hot_meta_d, r.b_slot_map, r.b_exp0, c_gu_h],
            [sc.b_mid_nv]
        );
        let _ = vk_cmd_dispatch(pf.p_moe_gu, 8, n_hot_tiles, 1);
        if do_profile { let _ = vk_cmd_wait(); let t1 = clock_ns(); st_ms[9] = st_ms[9] + ((t1 - tm0) as f64) / 1.0e6; tm0 = t1; }
        let _ = vk_pipe_bind(
            pf.p_moe_dn,
            [sc.b_mid_nv, sc.b_stok, sc.b_swgt, sc.b_hot_eid, sc.b_hot_off, sc.b_hot_cnt, pf.b_hot_meta_d, r.b_slot_map, r.b_exp0, c_dn_h],
            [sc.b_blk_out]
        );
        let _ = vk_cmd_dispatch(pf.p_moe_dn, n_hot_tiles, 16, 1);
    }
    if do_profile { let _ = vk_cmd_wait(); let t1 = clock_ns(); st_ms[10] = st_ms[10] + ((t1 - tm0) as f64) / 1.0e6; tm0 = t1; }

    // 2. Execute Cold Batch 0 (already in VRAM!), overlap Batch 2 DMA with Cold Batch 1, then Batch 2+!
    if n_cold_exps > 0 {
        if g0 > 0 {
            if !bsl_pf_cu_dispatch_cold_batch(pf, r, sc, 0, 0, g0, c_gu_d, c_dn_d) { return n_cold_exps, cold_toks, false; }
        }
        var g2: i64 = 0;
        if ce_next < n_cold_exps {
            let b2_end = if ce_next + 32 > n_cold_exps { n_cold_exps } else { ce_next + 32 };
            let dg2, ct2, ok2 = bsl_pf_cu_stage_cold_list(pf, r, 0, 2, true, all_ce, ce_next, b2_end);
            if !ok2 { return n_cold_exps, cold_toks, false; }
            g2 = dg2; cold_toks = cold_toks + ct2; ce_next = b2_end;
        }
        if g1 > 0 {
            if !bsl_pf_cu_dispatch_cold_batch(pf, r, sc, 1, 1, g1, c_gu_d, c_dn_d) { return n_cold_exps, cold_toks, false; }
        }
        var g3: i64 = 0;
        if ce_next < n_cold_exps {
            let b3_end = if ce_next + 32 > n_cold_exps { n_cold_exps } else { ce_next + 32 };
            let dg3, ct3, ok3 = bsl_pf_cu_stage_cold_list(pf, r, 1, 3, true, all_ce, ce_next, b3_end);
            if !ok3 { return n_cold_exps, cold_toks, false; }
            g3 = dg3; cold_toks = cold_toks + ct3; ce_next = b3_end;
        }
        if g2 > 0 {
            if !bsl_pf_cu_dispatch_cold_batch(pf, r, sc, 0, 2, g2, c_gu_d, c_dn_d) { return n_cold_exps, cold_toks, false; }
        }
        if g3 > 0 {
            if !bsl_pf_cu_dispatch_cold_batch(pf, r, sc, 1, 3, g3, c_gu_d, c_dn_d) { return n_cold_exps, cold_toks, false; }
        }
        var pp: i64 = 0;
        while ce_next < n_cold_exps {
            let dsl = pp & 1;
            let b_end = if ce_next + 32 > n_cold_exps { n_cold_exps } else { ce_next + 32 };
            let dgr, ctr, okr = bsl_pf_cu_stage_cold_list(pf, r, dsl, dsl, false, all_ce, ce_next, b_end);
            if !okr { return n_cold_exps, cold_toks, false; }
            cold_toks = cold_toks + ctr; ce_next = b_end;
            if dgr > 0 {
                if !bsl_pf_cu_dispatch_cold_batch(pf, r, sc, dsl, dsl, dgr, c_gu_d, c_dn_d) { return n_cold_exps, cold_toks, false; }
            }
            pp = pp + 1;
        }
    }
    if do_profile { let _ = vk_cmd_wait(); let t1 = clock_ns(); st_ms[11] = st_ms[11] + ((t1 - tm0) as f64) / 1.0e6; }
    return n_cold_exps, cold_toks, true;
}

// Prepare host staging buffers and launch async D2H backup of tail b_exp0 slots so it overlaps
// with CPU embedding & PLE lookup. Returns n_lend (>0) on success, or -1 on error.
fn bsl_pf_cu_prepare_chunk(
    pf: BslPfCu&, r: const BslPfCuRefs&,
    L: i64, vram_cnt: i64, pos0: u32, nv: i64
) -> i64 {
    if !pf.ok || nv < 16 { return -1; }
    let max_tiles = (nv + 3) / 4 + 256;
    let total_vram = bsl_pf_cu_calc_vram_bytes(pos0, nv, max_tiles, L, r.has_df, (pos0 & 63) == 0);
    let n_lend = (total_vram + r.blob_bytes - 1) / r.blob_bytes;
    if n_lend <= 0 || n_lend * 2 > vram_cnt {
        print("llama.goose [basalt_pf_cu]: insufficient b_exp0 VRAM for borrow");
        return -1;
    }
    if !bsl_pf_cu_ensure_host(pf, nv, n_lend, max_tiles, r.blob_bytes, r.has_df) {
        print("llama.goose [basalt_pf_cu]: failed to allocate pinned host chunk buffers");
        return -1;
    }
    let lend_base = vram_cnt - n_lend;
    let base_off = lend_base * r.blob_bytes;
    if vk_dma_begin(0) != 0 { return -1; }
    if vk_dma_copy(0, r.b_exp0, base_off, pf.b_exp_backup, 0, n_lend * r.blob_bytes) != 0 {
        return -1;
    }
    if vk_dma_submit_signal(0) != 0 { return -1; }
    return n_lend;
}

// Execute one B_big chunk (16 <= nv <= 16,896) across all 40 layers with 1-pass MoE,
// in-VRAM DFlash-2 KV injection, and zero-overhead Belady prewarm folded into tail-slot H2D restore!
// Returns (cold_exps, cold_toks, folded_swaps, layers_ms, inj_ms, ok).
fn bsl_pf_cu_run_chunk(
    pf: BslPfCu&, r: const BslPfCuRefs&,
    L: i64, vram_cnt: i64, n_lend: i64, pos0: u32, nv: i64, do_profile: bool,
    do_fold_prewarm: bool, need_last_out: bool,
    slot_map: u32[>..]&, vram_owner: i64[>..]&,
    exp_hits: f32[>..]&, swap_epoch: u32[>..]&,
    free_h_bank: u32[:], free_h_slot: u32[:], free_h_n: i64&,
    hit_cnt_out: u32[:]
) -> i64, i64, i64, f64, f64, bool {
    if !pf.ok || nv < 16 || n_lend <= 0 { return 0, 0, 0, 0.0, 0.0, false; }
    let max_tiles = (nv + 3) / 4 + 256;
    let t_start = clock_ns();
    let lend_base = vram_cnt - n_lend;
    let base_off = lend_base * r.blob_bytes;

    // 1. Remap borrowed VRAM experts to bank=6 (backed up in pf.b_exp_backup)
    for k in 0..n_lend {
        let le = vram_owner[lend_base + k];
        if le >= 0 { slot_map[le] = (6 << 16) | (k as u32); }
    }
    let _ = vk_upload_u32(r.b_slot_map, slot_map);

    // 3. Carve zero-alloc VRAM aliases out of the borrowed b_exp0 tail
    let b_hc  = if nv > 2048 { 2048 } else { nv };
    let b_qsa = if nv > 4032 { 4032 } else { nv };
    let use_bf16_q = (pos0 & 63) == 0;
    let q_row_u32: i64 = if use_bf16_q { 4096 } else { 8192 };
    let total_kv = (pos0 as i64) + nv;
    let kv_i8_bytes = 2 * ((total_kv + 63) / 64) * 4160 * 4;
    let work_bytes = bsl_pf_cu_work_bytes(nv, use_bf16_q);
    var off = base_off;
    let b_res_hc    = vk_buf_alias(r.b_exp0, off, nv * 4096 * 4);       off = pf_align256(off + nv * 4096 * 4);
    let b_blk_out   = vk_buf_alias(r.b_exp0, off, nv * 2048 * 4);       off = pf_align256(off + nv * 2048 * 4);
    let work_off    = off;                                              off = pf_align256(off + work_bytes);
    // HC + GDN work layout (all L2-hot B_hc<=2048, zero overlap!)
    let b_blk_sub   = vk_buf_alias(r.b_exp0, work_off, b_hc * 2048 * 4);
    let b_hcn_q8    = vk_buf_alias(r.b_exp0, work_off + pf_align256(b_hc * 2048 * 4), b_hc * 8192);
    let b_cur_big   = vk_buf_alias(r.b_exp0, work_off + pf_align256(b_hc * 2048 * 4) + pf_align256(b_hc * 8192), b_hc * 2048 * 4);
    let b_qkvz_4k   = vk_buf_alias(r.b_exp0, work_off, b_hc * 6144 * 4); // packed BF16x2 (50.3 MB @ 2048 -> L2-hot!)
    let b_mid_q8_gdn = vk_buf_alias(r.b_exp0, work_off + pf_align256(b_hc * 6144 * 4), b_hc * 4096);
    // QSA work layout (wave-aligned B_qsa<=4032 = 6x84=504 WGs at BM=16!)
    let b_att_q_4k  = vk_buf_alias(r.b_exp0, work_off, b_qsa * q_row_u32 * 4);
    let b_att_k_4k  = vk_buf_alias(r.b_exp0, work_off + pf_align256(b_qsa * q_row_u32 * 4), b_qsa * 512 * 4);
    let b_att_v_4k  = vk_buf_alias(r.b_exp0, work_off + pf_align256(b_qsa * q_row_u32 * 4) + pf_align256(b_qsa * 512 * 4), b_qsa * 512 * 4);
    let b_mid_f32_4k = vk_buf_alias(r.b_exp0, work_off + pf_align256(b_qsa * q_row_u32 * 4), b_qsa * 4096 * 4);
    // Sparse attention scratch: ix_k sits past att_k/att_v; the rest reuses att_k/att_v once the KV cache is written
    let ix_stride, ix_ent, ix_g = bsl_pf_cu_ix_dims(total_kv, use_bf16_q);
    let ix_off   = work_off + pf_align256(b_qsa * q_row_u32 * 4);
    let ix_o_qn  = pf_align256(b_qsa * 2048);
    let ix_o_bit = ix_o_qn + pf_align256(b_qsa * 1024);
    let ix_o_s   = ix_o_bit + pf_align256(b_qsa * ix_stride / 8);
    let ix_s_b   = b_qsa * 4096 * 4 - ix_o_s;
    var ix_rows  = ix_s_b / (ix_stride * 4);
    assert(ix_rows > 0); // holds for nv >= 16 up to about 140K cells
    if ix_rows >= 64 { ix_rows = ix_rows / 64 * 64; }
    let b_ix_k    = vk_buf_alias(r.b_exp0, ix_off + pf_align256(b_qsa * 512 * 4) * 2, b_qsa * 512);
    let b_ix_q    = vk_buf_alias(r.b_exp0, ix_off, b_qsa * 2048);
    let b_ix_qn   = vk_buf_alias(r.b_exp0, ix_off + ix_o_qn, b_qsa * 1024);
    let b_ix_bits = vk_buf_alias(r.b_exp0, ix_off + ix_o_bit, b_qsa * ix_stride / 8);
    let b_ix_s    = vk_buf_alias(r.b_exp0, ix_off + ix_o_s, ix_s_b);
    let b_mid_q8_qsa = vk_buf_alias(r.b_exp0, work_off, b_qsa * 4096);
    // Shared FFN work layout (runs after hcF finishes reading b_cur_big -> aliases work_off!)
    let b_sh_g      = vk_buf_alias(r.b_exp0, work_off, b_hc * 512 * 4);
    let b_sh_u      = vk_buf_alias(r.b_exp0, work_off + pf_align256(b_hc * 512 * 4), b_hc * 512 * 4);
    let b_mid_q8_sh = vk_buf_alias(r.b_exp0, work_off + pf_align256(b_hc * 512 * 4) * 2, b_hc * 512);
    let b_cur_q8    = vk_buf_alias(r.b_exp0, off, nv * 512 * 4);        off = pf_align256(off + nv * 512 * 4);
    let b_cur_sc    = vk_buf_alias(r.b_exp0, off, nv * 4);              off = pf_align256(off + nv * 4);
    let b_hcn_sc    = vk_buf_alias(r.b_exp0, off, b_hc * 4);            off = pf_align256(off + b_hc * 4);
    let b_mid_q8_hc = vk_buf_alias(r.b_exp0, off, b_hc * 64 * 4);       off = pf_align256(off + b_hc * 64 * 4);
    let b_mid_sc    = vk_buf_alias(r.b_exp0, off, b_qsa * 4);           off = pf_align256(off + b_qsa * 4);
    let b_hc_ds     = vk_buf_alias(r.b_exp0, off, b_hc * 256 * 4);      off = pf_align256(off + b_hc * 256 * 4);
    let b_inj4_a    = vk_buf_alias(r.b_exp0, off, nv * 4 * 4);          off = pf_align256(off + nv * 4 * 4);
    let b_inj4_f    = vk_buf_alias(r.b_exp0, off, nv * 4 * 4);          off = pf_align256(off + nv * 4 * 4);
    let b_sh_gt     = vk_buf_alias(r.b_exp0, off, b_hc * 4);            off = pf_align256(off + b_hc * 4);
    let nv_bytes    = bsl_pf_cu_cur_nv_bytes(pos0, nv, use_bf16_q);
    let ix_ent_b    = pf_align256((b_qsa + ix_g - 1) / ix_g * ix_ent * 4);
    let b_ix_ent    = vk_buf_alias(r.b_exp0, off, ix_ent_b);
    let b_ix_cnt    = vk_buf_alias(r.b_exp0, off + ix_ent_b, (b_qsa + ix_g - 1) / ix_g * 4);
    let b_cur_nv    = vk_buf_alias(r.b_exp0, off, nv_bytes);            off = pf_align256(off + nv_bytes);
    let b_top_ids   = vk_buf_alias(r.b_exp0, off, nv * 8 * 4);          off = pf_align256(off + nv * 8 * 4);
    let b_top_w     = vk_buf_alias(r.b_exp0, off, nv * 8 * 4);          off = pf_align256(off + nv * 8 * 4);
    let b_stok      = vk_buf_alias(r.b_exp0, off, nv * 8 * 4);          off = pf_align256(off + nv * 8 * 4);
    let b_swgt      = vk_buf_alias(r.b_exp0, off, nv * 8 * 4);          off = pf_align256(off + nv * 8 * 4);
    let b_mid_nv    = vk_buf_alias(r.b_exp0, work_off, nv * 8 * 72 * 4); // aliases work_off during MoE!
    let b_exp_cnt   = vk_buf_alias(r.b_exp0, off, 256 * 4);             off = pf_align256(off + 256 * 4);
    let b_exp_off   = vk_buf_alias(r.b_exp0, off, 256 * 4);             off = pf_align256(off + 256 * 4);
    let b_exp_cur   = vk_buf_alias(r.b_exp0, off, 256 * 4);             off = pf_align256(off + 256 * 4);
    let b_hot_eid   = vk_buf_alias(r.b_exp0, off, max_tiles * 4);       off = pf_align256(off + max_tiles * 4);
    let b_hot_off   = vk_buf_alias(r.b_exp0, off, max_tiles * 4);       off = pf_align256(off + max_tiles * 4);
    let b_hot_cnt   = vk_buf_alias(r.b_exp0, off, max_tiles * 4);       off = pf_align256(off + max_tiles * 4);
    let b_hit_cnt   = vk_buf_alias(r.b_exp0, off, L * 256 * 4);         off = pf_align256(off + L * 256 * 4);
    let b_k_f16     = vk_buf_alias(r.b_exp0, off, kv_i8_bytes);         off = pf_align256(off + kv_i8_bytes);
    let b_v_f16     = vk_buf_alias(r.b_exp0, off, kv_i8_bytes);         off = pf_align256(off + kv_i8_bytes);
    let df_rel_off  = off - base_off;
    let b_df_h_raw  = if r.has_df { vk_buf_alias(r.b_exp0, off, nv * 2048 * 4) } else { -1 };

    let sc = BslPfCuScratch {
        b_res_hc: b_res_hc, b_blk_out: b_blk_out, b_blk_sub: b_blk_sub,
        b_hcn_q8: b_hcn_q8, b_cur_big: b_cur_big,
        b_qkvz_4k: b_qkvz_4k, b_mid_f32_4k: b_mid_f32_4k, b_mid_q8_gdn: b_mid_q8_gdn, b_mid_q8_qsa: b_mid_q8_qsa,
        b_att_q_4k: b_att_q_4k, b_att_k_4k: b_att_k_4k, b_att_v_4k: b_att_v_4k,
        b_sh_g: b_sh_g, b_sh_u: b_sh_u, b_mid_q8_sh: b_mid_q8_sh,
        b_cur_q8: b_cur_q8, b_cur_sc: b_cur_sc, b_hcn_sc: b_hcn_sc,
        b_mid_q8_hc: b_mid_q8_hc, b_mid_sc: b_mid_sc, b_hc_ds: b_hc_ds,
        b_inj4_a: b_inj4_a, b_inj4_f: b_inj4_f, b_sh_gt: b_sh_gt,
        b_cur_nv: b_cur_nv, b_top_ids: b_top_ids, b_top_w: b_top_w,
        b_stok: b_stok, b_swgt: b_swgt, b_mid_nv: b_mid_nv,
        b_exp_cnt: b_exp_cnt, b_exp_off: b_exp_off, b_exp_cur: b_exp_cur,
        b_hot_eid: b_hot_eid, b_hot_off: b_hot_off, b_hot_cnt: b_hot_cnt,
        b_hit_cnt: b_hit_cnt, b_k_f16: b_k_f16, b_v_f16: b_v_f16, b_df_h_raw: b_df_h_raw,
        b_ix_k: b_ix_k, b_ix_q: b_ix_q, b_ix_qn: b_ix_qn, b_ix_bits: b_ix_bits, b_ix_s: b_ix_s,
        b_ix_ent: b_ix_ent, b_ix_cnt: b_ix_cnt,
        ix_stride: ix_stride, ix_ent: ix_ent, ix_g: ix_g, ix_rows: ix_rows,
    };

    var mb_off: i64[>..] = [];
    var mb_len: i64[>..] = [];
    let n_mb = bsl_pf_cu_build_mbs(nv, mb_off, mb_len);

    // 1. Group <=512 micro-batches into L2-hot B_hc<=2048 slices (hc_dn sweet spot + L2-hot HC/GDN!)
    var hc_m0: i64[>..] = [];
    var hc_m1: i64[>..] = [];
    var hc_tok0: i64[>..] = [];
    var hc_len: i64[>..] = [];
    var cur_m: i64 = 0;
    while cur_m < n_mb {
        let rem_m = n_mb - cur_m;
        let take_m: i64 = if rem_m >= 4 { 4 } else { rem_m };
        let m_end = cur_m + take_m;
        let t0 = mb_off[cur_m];
        let t1 = mb_off[m_end - 1] + mb_len[m_end - 1];
        hc_m0.push(cur_m);
        hc_m1.push(m_end);
        hc_tok0.push(t0);
        hc_len.push(t1 - t0);
        cur_m = m_end;
    }
    let n_hc = hc_m0.len;

    // 2. Partition nv into wave-aligned B_qsa<=4032 (6x84=504 WGs at BM=16!) chunks for QSA FlashAttention!
    //    Emit remainder FIRST rounded up to a multiple of 64 (64-aligned PosBuf[0] for kvw + tiny tail at short KV!)
    var qsa_tok0: i64[>..] = [];
    var qsa_len: i64[>..] = [];
    if nv <= 4032 {
        qsa_tok0.push(0);
        qsa_len.push(nv);
    } else {
        let q_rem = nv % 4032;
        var q_cur: i64 = 0;
        if q_rem > 0 {
            let q_first = ((q_rem + 63) / 64) * 64;
            if q_first < nv {
                qsa_tok0.push(0);
                qsa_len.push(q_first);
                q_cur = q_first;
            }
        }
        while q_cur < nv {
            let q_take = if nv - q_cur > 4032 { 4032 } else { nv - q_cur };
            qsa_tok0.push(q_cur);
            qsa_len.push(q_take);
            q_cur = q_cur + q_take;
        }
    }
    let n_qsa = qsa_tok0.len;

    var qkvz_mb: i64[>..]   = []; qkvz_mb.resize(n_mb, -1);
    var ba_mb: i64[>..]     = []; ba_mb.resize(n_mb, -1);
    var mid_q8_mb: i64[>..] = []; mid_q8_mb.resize(n_mb, -1);
    var mid_sc_mb: i64[>..] = []; mid_sc_mb.resize(n_mb, -1);
    var cur_q8_hc: i64[>..]   = []; cur_q8_hc.resize(n_hc, -1);
    var cur_sc_hc: i64[>..]   = []; cur_sc_hc.resize(n_hc, -1);
    var blk_out_hc: i64[>..]  = []; blk_out_hc.resize(n_hc, -1);
    var df_h_raw_hc: i64[>..] = []; df_h_raw_hc.resize(n_hc, -1);
    for si in 0..n_hc {
        let st0 = hc_tok0[si];
        let sln = hc_len[si];
        cur_q8_hc[si]  = vk_buf_alias(b_cur_q8, st0 * 512 * 4, sln * 512 * 4);
        cur_sc_hc[si]  = vk_buf_alias(b_cur_sc, st0 * 4, sln * 4);
        blk_out_hc[si] = vk_buf_alias(b_blk_out, st0 * 2048 * 4, sln * 2048 * 4);
        if b_df_h_raw >= 0 { df_h_raw_hc[si] = vk_buf_alias(b_df_h_raw, st0 * 2048 * 4, sln * 2048 * 4); }
        for mi in hc_m0[si]..hc_m1[si] {
            let t0 = mb_off[mi];
            let ln = mb_len[mi];
            let rel = t0 - st0;
            qkvz_mb[mi]   = vk_buf_alias(b_qkvz_4k, rel * 6144 * 4, ln * 6144 * 4);
            ba_mb[mi]     = vk_buf_alias(b_hc_ds, rel * 64 * 4, ln * 64 * 4);
            mid_q8_mb[mi] = vk_buf_alias(b_mid_q8_gdn, rel * 4096, ln * 4096);
            mid_sc_mb[mi] = vk_buf_alias(b_mid_sc, rel * 4, ln * 4);
        }
    }
    var cur_q8_qsa: i64[>..]  = []; cur_q8_qsa.resize(n_qsa, -1);
    var cur_sc_qsa: i64[>..]  = []; cur_sc_qsa.resize(n_qsa, -1);
    var blk_out_qsa: i64[>..] = []; blk_out_qsa.resize(n_qsa, -1);
    for qi in 0..n_qsa {
        let qt0 = qsa_tok0[qi];
        let qln = qsa_len[qi];
        cur_q8_qsa[qi]  = vk_buf_alias(b_cur_q8, qt0 * 512 * 4, qln * 512 * 4);
        cur_sc_qsa[qi]  = vk_buf_alias(b_cur_sc, qt0 * 4, qln * 4);
        blk_out_qsa[qi] = vk_buf_alias(b_blk_out, qt0 * 2048 * 4, qln * 2048 * 4);
    }

    // Immediate async CUDA stream mode (slot 120, never touches recorded graph slots!)
    let _ = vk_cmd_select(120);
    let _ = vk_cmd_begin();
    let _ = vk_cmd_zero_buf(b_hit_cnt, 0, L * 256 * 4);

    let t_l0 = clock_ns();
    var total_cold_exps: i64 = 0;
    var total_cold_toks: i64 = 0;
    var gdn_idx: i64 = 0;
    var att_idx: i64 = 0;
    var ok = true;

    var st_ms: f64[12] = [0.0; 12]; // [0:hcA, 1:gdnG, 2:gdnWY, 3:qsaG, 4:qsaF, 5:hcF, 6:shRt, 7:unused, 8:moePlan(40L), 9:moeHotGU(40L), 10:moeHotDN(40L), 11:moeCold(40L)]
    var t_mbs_tot: f64 = 0.0;
    var t_moe_tot: f64 = 0.0;
    var moe_cfgs: i64[7] = [-1; 7];
    let df_k0 = if r.has_df { (df_rel_off + r.blob_bytes - 1) / r.blob_bytes } else { n_lend };
    var df_restored = false;
    for l in 0..L {
        pf_cfg_reset(pf, (l & 1) * 1024);
        let pdet = do_profile && (l == 2 || l == 3);
        let tm0 = clock_ns();
        if l == L - 1 && (l % 4) == 3 {
            // b_df_h_raw is dead after layer 36 -> overlap its contiguous tail restore with Layer 39 hcA+kvw!
            if r.has_df && df_k0 < n_lend {
                if vk_dma_wait_comp(0) == 0 && vk_dma_copy(0, pf.b_exp_backup, df_k0 * r.blob_bytes, r.b_exp0, base_off + df_k0 * r.blob_bytes, (n_lend - df_k0) * r.blob_bytes) == 0 && vk_dma_record(0) == 0 {
                    df_restored = true;
                }
            }
            let blk_out_last = bsl_pf_cu_run_last_qsa_layer(
                pf, r, sc, l, att_idx, pos0, nv, need_last_out,
                n_hc, hc_tok0, hc_len, cur_q8_hc, cur_sc_hc,
                n_qsa, qsa_tok0, qsa_len, cur_q8_qsa, cur_sc_qsa, moe_cfgs
            );
            att_idx = att_idx + 1;
            if do_profile { let _ = vk_cmd_wait(); t_mbs_tot = t_mbs_tot + ((clock_ns() - tm0) as f64) / 1.0e6; }
            if need_last_out && blk_out_last >= 0 {
                let sc_last = BslPfCuScratch {
                    b_res_hc: sc.b_res_hc, b_blk_out: blk_out_last, b_blk_sub: sc.b_blk_sub,
                    b_hcn_q8: sc.b_hcn_q8, b_cur_big: sc.b_cur_big,
                    b_qkvz_4k: sc.b_qkvz_4k, b_mid_f32_4k: sc.b_mid_f32_4k, b_mid_q8_gdn: sc.b_mid_q8_gdn, b_mid_q8_qsa: sc.b_mid_q8_qsa,
                    b_att_q_4k: sc.b_att_q_4k, b_att_k_4k: sc.b_att_k_4k, b_att_v_4k: sc.b_att_v_4k,
                    b_sh_g: sc.b_sh_g, b_sh_u: sc.b_sh_u, b_mid_q8_sh: sc.b_mid_q8_sh,
                    b_cur_q8: sc.b_cur_q8, b_cur_sc: sc.b_cur_sc, b_hcn_sc: sc.b_hcn_sc,
                    b_mid_q8_hc: sc.b_mid_q8_hc, b_mid_sc: sc.b_mid_sc, b_hc_ds: sc.b_hc_ds,
                    b_inj4_a: sc.b_inj4_a, b_inj4_f: sc.b_inj4_f, b_sh_gt: sc.b_sh_gt,
                    b_cur_nv: sc.b_cur_nv, b_top_ids: sc.b_top_ids, b_top_w: sc.b_top_w,
                    b_stok: sc.b_stok, b_swgt: sc.b_swgt, b_mid_nv: sc.b_mid_nv,
                    b_exp_cnt: sc.b_exp_cnt, b_exp_off: sc.b_exp_off, b_exp_cur: sc.b_exp_cur,
                    b_hot_eid: sc.b_hot_eid, b_hot_off: sc.b_hot_off, b_hot_cnt: sc.b_hot_cnt,
                    b_hit_cnt: sc.b_hit_cnt, b_k_f16: sc.b_k_f16, b_v_f16: sc.b_v_f16, b_df_h_raw: sc.b_df_h_raw,
                    b_ix_k: b_ix_k, b_ix_q: b_ix_q, b_ix_qn: b_ix_qn, b_ix_bits: b_ix_bits, b_ix_s: b_ix_s,
                    b_ix_ent: b_ix_ent, b_ix_cnt: b_ix_cnt,
                    ix_stride: ix_stride, ix_ent: ix_ent, ix_g: ix_g, ix_rows: ix_rows,
                };
                let tmo0 = clock_ns();
                let ce, ct, mok = bsl_pf_cu_run_layer_moe(pf, r, sc_last, l, 1, do_profile, st_ms, moe_cfgs);
                if do_profile { let _ = vk_cmd_wait(); t_moe_tot = t_moe_tot + ((clock_ns() - tmo0) as f64) / 1.0e6; }
                let _ = vk_buf_free(blk_out_last);
                total_cold_exps = total_cold_exps + ce;
                total_cold_toks = total_cold_toks + ct;
                if !mok { ok = false; break; }
            }
            continue;
        }
        if !bsl_pf_cu_run_layer_mbs(pf, r, sc, l, gdn_idx, att_idx, pos0, nv, mb_off, mb_len, qkvz_mb, ba_mb, mid_q8_mb, mid_sc_mb, n_hc, hc_m0, hc_m1, hc_tok0, hc_len, cur_q8_hc, cur_sc_hc, blk_out_hc, df_h_raw_hc, n_qsa, qsa_tok0, qsa_len, cur_q8_qsa, cur_sc_qsa, blk_out_qsa, pdet, st_ms, moe_cfgs) {
            ok = false;
            break;
        }
        if (l % 4) != 3 { gdn_idx = gdn_idx + 1; } else { att_idx = att_idx + 1; }
        if do_profile { let _ = vk_cmd_wait(); t_mbs_tot = t_mbs_tot + ((clock_ns() - tm0) as f64) / 1.0e6; }
        let tmo0 = clock_ns();
        let ce, ct, mok = bsl_pf_cu_run_layer_moe(pf, r, sc, l, nv, do_profile, st_ms, moe_cfgs);
        if do_profile { let _ = vk_cmd_wait(); t_moe_tot = t_moe_tot + ((clock_ns() - tmo0) as f64) / 1.0e6; }
        total_cold_exps = total_cold_exps + ce;
        total_cold_toks = total_cold_toks + ct;
        if !mok { ok = false; break; }
        // All 5 DFlash-2 tap layers (20,24,28,32,36) have accumulated into sc.b_df_h_raw!
        // Run RMSNorm + Q8 + 5L K/V + KV-inject directly in VRAM in B_hc<=2048 slices (ZERO PCIe traffic!).
        if l == 36 && r.has_df {
            let c_dfn = pf_cfg1(pf, 10 * 2048);
            var c_dki: i64[5] = [-1; 5];
            for dl in 0..5 { c_dki[dl] = pf_cfg2(pf, dl as u32, r.max_seq as u32); }
            var c_dfq_v: i64[>..] = []; c_dfq_v.resize(n_hc, -1);
            var c_dfp_v: i64[>..] = []; c_dfp_v.resize(n_hc, -1);
            var c_dkv_v: i64[>..] = []; c_dkv_v.resize(n_hc * 5, -1);
            var df_csn: i64 = -1;
            var s_dfq: i64 = -1;
            var s_dkv: i64[5] = [-1; 5];
            for si in 0..n_hc {
                let s_t0 = hc_tok0[si];
                let s_n  = hc_len[si];
                let snu  = s_n as u32;
                if s_n != df_csn {
                    df_csn = s_n;
                    s_dfq = pf_cfg6(pf, snu, 512, 0, 0, 0, 0);
                    for dl in 0..5 {
                        let dlu = dl as u32;
                        s_dkv[dl] = pf_cfg8(pf, snu, 256, 64, 0, dlu * 256 * 128, dlu * 256 * 32, 0, 0);
                    }
                }
                c_dfq_v[si] = s_dfq;
                c_dfp_v[si] = pf_cfg2(pf, pos0 + (s_t0 as u32), snu);
                for dl in 0..5 { c_dkv_v[si * 5 + dl] = s_dkv[dl]; }
            }
            pf_cfg_flush(pf);
            for si in 0..n_hc {
                let s_n  = hc_len[si];
                let sm64 = (s_n + 63) / 64;
                let _ = vk_pipe_bind(pf.p_df_norm, [df_h_raw_hc[si], r.df_b_norms, c_dfp_v[si], c_dfn], [sc.b_cur_big]);
                let _ = vk_cmd_dispatch(pf.p_df_norm, 1, s_n, 1);
                let _ = vk_pipe_bind(pf.p_quant_tok, [sc.b_cur_big, r.b_sh_gate, c_dfq_v[si]], [sc.b_cur_q8, sc.b_cur_sc, sc.b_cur_nv, sc.b_sh_gt]);
                let _ = vk_cmd_dispatch(pf.p_quant_tok, 1, s_n, 1);
                for dl in 0..5 {
                    let _ = vk_pipe_bind(pf.p_gemm_q8_0, [sc.b_cur_q8, sc.b_cur_sc, r.df_b_k_q, r.df_b_k_s, c_dkv_v[si * 5 + dl]], [sc.b_sh_g]);
                    let _ = vk_cmd_dispatch(pf.p_gemm_q8_0, 4, sm64, 1);
                    let _ = vk_pipe_bind(pf.p_gemm_q8_0, [sc.b_cur_q8, sc.b_cur_sc, r.df_b_v_q, r.df_b_v_s, c_dkv_v[si * 5 + dl]], [sc.b_sh_u]);
                    let _ = vk_cmd_dispatch(pf.p_gemm_q8_0, 4, sm64, 1);
                    let _ = vk_pipe_bind(pf.p_df_kvinj, [sc.b_sh_g, sc.b_sh_u, r.df_b_kn, r.df_b_cossin, c_dfp_v[si], c_dki[dl]], [r.df_b_k_cache, r.df_b_v_cache]);
                    let _ = vk_cmd_dispatch(pf.p_df_kvinj, 2, s_n, 1);
                }
            }
        }
    }

    if ok {
        // Final FFN combine for last token (nv - 1) -> copy 32 KB into b64_res_hc[0] for Slot 99 LM head
        if need_last_out {
            pf_cfg_reset(pf, (L & 1) * 1024);
            let last_u = (nv - 1) as u32;
            let c_last = pf_cfg8(pf, 1, last_u, last_u, last_u, (L * 2 * 8192) as u32, 3, 0, 0);
            let c_ulast = pf_cfg4(pf, 1, last_u, 0, 0);
            pf_cfg_flush(pf);
            let _ = vk_pipe_bind(pf.p_hc_cn_inj, [b_blk_out, b_inj4_f, r.b_hc_norm, c_last], [b_res_hc, b_hcn_q8, b_hcn_sc]);
            let _ = vk_cmd_dispatch(pf.p_hc_cn_inj, 1, 1, 1);
            let _ = vk_pipe_bind(pf.p_res_bf16, [c_ulast], [b_res_hc, r.b64_res_hc]);
            let _ = vk_cmd_dispatch(pf.p_res_bf16, 4, 1, 1);
        }
        let _ = vk_cmd_wait();
        let _ = vk_download_u32(b_hit_cnt, hit_cnt_out);
        for le in 0..(L * 256) {
            exp_hits[le] = exp_hits[le] + (hit_cnt_out[le] as f32);
        }
    }
    let layers_ms = ((clock_ns() - t_l0) as f64) / 1.0e6;

    // 4. Zero-overhead Belady Prewarm folded directly into b_exp0 tail-slot H2D restore!
    //    Cold tail victims already live in pf.b_exp_backup (RAM), so we DMA prompt-hot cold experts
    //    directly into their freed VRAM slots while CPU threads copy evicted tail blobs into free host slots!
    let t_i0 = clock_ns();
    let restore_end = if df_restored { df_k0 } else { n_lend };
    var folded_swaps: i64 = 0;
    var tail_bank: u32[>..] = []; tail_bank.resize(n_lend, 6);
    var tail_slot: u32[>..] = []; tail_slot.resize(n_lend, 0);
    for k in 0..n_lend { tail_slot[k] = k as u32; }
    var cp_k: i64[>..] = [];
    var cp_fb: u32[>..] = [];
    var cp_fs: u32[>..] = [];
    var rec_b: u32[>..] = [];
    var rec_s: u32[>..] = [];

    if ok && do_fold_prewarm && free_h_n > 0 {
        let pf_min_h: f32 = if nv >= 64 { 3.0 } else { 2.0 };
        let pf_l_cap: i64 = 24;
        let pf_ep: u32 = 1000000;
        var cand_le: i64[>..] = [];
        for le in 0..(L * 256) {
            let bnk = (slot_map[le] >> 16) as i64;
            if (bnk == 4 || bnk == 5) && exp_hits[le] >= pf_min_h {
                cand_le.push(le);
            }
        }
        if cand_le.len > 1 { bsl_sort_desc_by_hits(cand_le, exp_hits, cand_le.len); }
        var tail_vics: i64[>..] = [];
        for k in 0..restore_end {
            let ole = vram_owner[lend_base + k];
            if ole >= 0 { tail_vics.push(lend_base + k); }
        }
        if tail_vics.len > 1 { bsl_sort_asc_by_vram_hits(tail_vics, vram_owner, exp_hits, tail_vics.len); }
        var layer_sw: i64[40] = [0; 40];
        var vi: i64 = 0;
        for ci in 0..cand_le.len {
            if vi >= tail_vics.len || free_h_n <= 0 || folded_swaps >= 120 { break; }
            let le = cand_le[ci];
            let l = le / 256;
            if layer_sw[l] >= pf_l_cap || swap_epoch[le] == pf_ep { continue; }
            let vic = tail_vics[vi];
            let ole = vram_owner[vic];
            if ole < 0 || swap_epoch[ole] == pf_ep { vi = vi + 1; continue; }
            if exp_hits[le] <= exp_hits[ole] + 0.5 { break; }
            let k = vic - lend_base;
            let sm = slot_map[le];
            let le_b: u32 = sm >> 16;
            let le_s: u32 = sm & 65535;
            free_h_n = free_h_n - 1;
            let fb: u32 = free_h_bank[free_h_n];
            let fs: u32 = free_h_slot[free_h_n];
            tail_bank[k] = le_b;
            tail_slot[k] = le_s;
            cp_k.push(k);
            cp_fb.push(fb);
            cp_fs.push(fs);
            rec_b.push(le_b);
            rec_s.push(le_s);
            vram_owner[vic] = le;
            slot_map[le] = vic as u32;
            slot_map[ole] = (fb << 16) | fs;
            swap_epoch[le] = pf_ep;
            swap_epoch[ole] = pf_ep;
            layer_sw[l] = layer_sw[l] + 1;
            folded_swaps = folded_swaps + 1;
            vi = vi + 1;
        }
    }

    // Restore non-swapped tail slots to bank 0 in slot_map
    for k in 0..n_lend {
        if tail_bank[k] == 6 {
            let le = vram_owner[lend_base + k];
            if le >= 0 { slot_map[le] = (lend_base + k) as u32; }
        }
    }

    // Submit async H2D DMA (coalesced contiguous backup runs + direct promoted host->VRAM copies)
    if vk_dma_begin(0) == 0 {
        var k: i64 = 0;
        while k < restore_end {
            if tail_bank[k] == 6 {
                var k_end = k + 1;
                while k_end < restore_end && tail_bank[k_end] == 6 { k_end = k_end + 1; }
                let _ = vk_dma_copy(0, pf.b_exp_backup, k * r.blob_bytes, r.b_exp0, base_off + k * r.blob_bytes, (k_end - k) * r.blob_bytes);
                k = k_end;
            } else {
                let src_buf = if tail_bank[k] == 4 { r.b_exp4 } else { r.b_exp5 };
                let _ = vk_dma_copy(0, src_buf, (tail_slot[k] as i64) * r.blob_bytes, r.b_exp0, base_off + k * r.blob_bytes, r.blob_bytes);
                k = k + 1;
            }
        }
        let _ = vk_dma_submit_signal(0);
    }

    // Overlap CPU DDR5 backup of evicted tail experts (pf.b_exp_backup -> free host slots) with GPU H2D DMA!
    if folded_swaps > 0 {
        let ptr_bk = vk_buf_host_ptr(pf.b_exp_backup);
        let ptr_e4 = vk_buf_host_ptr(r.b_exp4);
        let ptr_e5 = vk_buf_host_ptr(r.b_exp5);
        let s_cp_k: const i64[:] = cp_k;
        let s_cp_fb: const u32[:] = cp_fb;
        let s_cp_fs: const u32[:] = cp_fs;
        let bb = r.blob_bytes;
        par for i in 0..folded_swaps {
            let dst_p = if s_cp_fb[i] == 4 { ptr_e4 } else { ptr_e5 };
            let _ = goose_memcpy_host_ptr(dst_p, (s_cp_fs[i] as i64) * bb, ptr_bk, s_cp_k[i] * bb, bb);
        }
    }

    // Wait for H2D DMA to finish, then safely recycle promoted experts' old host slots back to free_h!
    let _ = vk_cmd_submit_wait_dma(0);
    let _ = vk_cmd_wait();
    for i in 0..folded_swaps {
        free_h_bank[free_h_n] = rec_b[i];
        free_h_slot[free_h_n] = rec_s[i];
        free_h_n = free_h_n + 1;
    }
    let _ = vk_upload_u32(r.b_slot_map, slot_map);
    let _ = vk_upload_u32(r.b_pos_buf, [pos0 + (nv as u32) - 1, pos0 + (nv as u32)]);
    let inj_ms = ((clock_ns() - t_i0) as f64) / 1.0e6;

    // 5. Free every temporary buffer alias created for this chunk
    for mi in 0..n_mb {
        let _ = vk_buf_free(qkvz_mb[mi]);
        let _ = vk_buf_free(ba_mb[mi]);
        let _ = vk_buf_free(mid_q8_mb[mi]);
        let _ = vk_buf_free(mid_sc_mb[mi]);
    }
    for si in 0..n_hc {
        let _ = vk_buf_free(cur_q8_hc[si]);
        let _ = vk_buf_free(cur_sc_hc[si]);
        let _ = vk_buf_free(blk_out_hc[si]);
        if df_h_raw_hc[si] >= 0 { let _ = vk_buf_free(df_h_raw_hc[si]); }
    }
    for qi in 0..n_qsa {
        let _ = vk_buf_free(cur_q8_qsa[qi]);
        let _ = vk_buf_free(cur_sc_qsa[qi]);
        let _ = vk_buf_free(blk_out_qsa[qi]);
    }
    let _ = vk_buf_free(b_res_hc);    let _ = vk_buf_free(b_blk_out);  let _ = vk_buf_free(b_blk_sub);
    let _ = vk_buf_free(b_hcn_q8);    let _ = vk_buf_free(b_cur_big);
    let _ = vk_buf_free(b_qkvz_4k);   let _ = vk_buf_free(b_mid_f32_4k); let _ = vk_buf_free(b_mid_q8_gdn); let _ = vk_buf_free(b_mid_q8_qsa);
    let _ = vk_buf_free(b_att_q_4k);  let _ = vk_buf_free(b_att_k_4k);   let _ = vk_buf_free(b_att_v_4k);
    let _ = vk_buf_free(b_sh_g);      let _ = vk_buf_free(b_sh_u);       let _ = vk_buf_free(b_mid_q8_sh);
    let _ = vk_buf_free(b_cur_q8);    let _ = vk_buf_free(b_cur_sc);     let _ = vk_buf_free(b_hcn_sc);
    let _ = vk_buf_free(b_mid_q8_hc); let _ = vk_buf_free(b_mid_sc);     let _ = vk_buf_free(b_hc_ds);
    let _ = vk_buf_free(b_inj4_a);    let _ = vk_buf_free(b_inj4_f);     let _ = vk_buf_free(b_sh_gt);
    let _ = vk_buf_free(b_cur_nv);    let _ = vk_buf_free(b_top_ids);    let _ = vk_buf_free(b_top_w);
    let _ = vk_buf_free(b_stok);      let _ = vk_buf_free(b_swgt);       let _ = vk_buf_free(b_mid_nv);
    let _ = vk_buf_free(b_exp_cnt);   let _ = vk_buf_free(b_exp_off);    let _ = vk_buf_free(b_exp_cur);
    let _ = vk_buf_free(b_hot_eid);   let _ = vk_buf_free(b_hot_off);    let _ = vk_buf_free(b_hot_cnt);
    let _ = vk_buf_free(b_hit_cnt);   let _ = vk_buf_free(b_k_f16);      let _ = vk_buf_free(b_v_f16);
    if b_df_h_raw >= 0 { let _ = vk_buf_free(b_df_h_raw); }
    for b in [b_ix_k, b_ix_q, b_ix_qn, b_ix_bits, b_ix_s, b_ix_ent, b_ix_cnt] { let _ = vk_buf_free(b); }

    let total_ms = ((clock_ns() - t_start) as f64) / 1.0e6;
    if do_profile {
        var msg: u8[>..] = [];
        format(msg, "PF_CU (nv=", nv, " mbs=", n_mb, " lend=", n_lend, " cold_exps=", total_cold_exps,
               " cold_toks=", total_cold_toks, " fold_swp=", folded_swaps, "): total=", total_ms, " ms [layers=", layers_ms,
               " (mbs=", t_mbs_tot, " moe=", t_moe_tot, ") restore+fold=", inj_ms, "]");
        print(msg);
        var pmsg: u8[>..] = [];
        format(pmsg, "PF_CU STAGES (x40 est ms): hcA=", st_ms[0] * 20.0, " gdnG=", st_ms[1] * 30.0,
               " gdnWY=", st_ms[2] * 30.0, " qsaG=", st_ms[3] * 10.0, " qsaF=", st_ms[4] * 10.0,
               " hcF=", st_ms[5] * 20.0, " shRt=", st_ms[6] * 20.0,
               " | MoE-40L: plan=", st_ms[8], " hotGU=", st_ms[9], " hotDN=", st_ms[10], " cold=", st_ms[11]);
        print(pmsg);
    }
    return total_cold_exps, total_cold_toks, folded_swaps, layers_ms, inj_ms, ok;
}
