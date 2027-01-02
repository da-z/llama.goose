#ifndef LLAMA_GOOSE_CPU_DOORBELL_H
#define LLAMA_GOOSE_CPU_DOORBELL_H

// llama.goose: Single-Graph GPU-to-CPU Doorbell + Persistent Multi-Core AVX-512 VNNI NVFP4 Expert Pool.
//
// Overlaps 100% of CPU cold-expert computation directly with GPU VRAM OMMA.SF.16864 Tensor Cores
// inside ONE single CUDA Graph (zero per-layer cuStreamSynchronize, zero PCIe zero-copy expert reads,
// zero extra RAM copies — reads directly from pinned b_exp4/b_exp5 host pointers!).

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

#if !defined(_WIN32)
#include <pthread.h>
#include <stdatomic.h>
#include <unistd.h>
#include <time.h>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

#define LG_DB_MAX_WORKERS 32
#define LG_DB_MAX_COLD    64
#define LG_DB_MAX_K       2304
#define LG_DB_MAX_N_GU    1152
#define LG_DB_MAX_SB      36

// Pinned doorbell layout per layer l (32 u32s = 128 bytes = 2 cache lines to avoid false sharing):
//   ctrl[l*32 +  0]: req_seq   (written by GPU st.release.sys after plan + x_host ready)
//   ctrl[l*32 +  1]: n_cold    (0..64 distinct cold experts in layer l)
//   ctrl[l*32 + 16]: done_seq  (written by CPU release store after cpu_out ready)
//
// Pinned plan buffer (single buffer, reused layer-by-layer since layer l waits before l+1):
//   plan_u32[0..63]:            (bank << 24) | (lslot << 8) | cnt   (for ci = 0..n_cold-1)
//   plan_u32[64 + ci*8 + j]:    ts (0..63, tok = ts >> 3)
//   plan_w  [ci*8 + j]:         top_w[ts] (f32 routing weight)

typedef struct {
    int32_t  n_cold;
    int32_t  K;          // 2048 (Qwen4) or 2304 (Inkling 2)
    int32_t  N_gu;       // 512  (Qwen4) or 1152 (Inkling 2)
    int32_t  blob_u32;   // 442372 or 1119748
    int32_t  up_off;     // 147456 or 373248
    int32_t  dn_off;     // 294912 or 746496
    int32_t  tail_off;   // 442368 or 1119744
    int32_t  act_mode;   // 0 = SiLU(g)*u, 1 = Inkling 2 softcapped SwiGLU
    int32_t  nw;
    int32_t  phase;      // 0 = Fused Gate+Up+Act+Quant, 1 = Down
    int32_t  total_chunks;
    int32_t  chunk_step;
    const uint32_t *exp4;
    const uint32_t *exp5;
    const float    *x_host;    // [8 * K]
    const uint32_t *plan_u32;  // [64 + 512]
    const float    *plan_w;    // [512]
    float          *cpu_out;   // [64 * K]
    // Per-cold-expert prepared metadata
    const uint32_t *e_ptr[LG_DB_MAX_COLD];
    int32_t         e_cnt[LG_DB_MAX_COLD];
    int32_t         e_ts[LG_DB_MAX_COLD][8];
    int32_t         e_tok[LG_DB_MAX_COLD][8];
    float           e_tw[LG_DB_MAX_COLD][8];
    float           e_sg[LG_DB_MAX_COLD];
    float           e_su[LG_DB_MAX_COLD];
    float           e_sd[LG_DB_MAX_COLD];
    // Pre-quantized X for all 8 tokens (quantized ONCE per layer!)
    int8_t   xq[8][LG_DB_MAX_K]               __attribute__((aligned(64)));
    float    xd16[8][LG_DB_MAX_SB * 16]       __attribute__((aligned(64)));
    int32_t  xbias[8][LG_DB_MAX_SB * 16]      __attribute__((aligned(64)));
    // Intermediate Gate*Up activations [n_cold][8][N_gu] + quantized Q8_0 for Down
    float    mid_f32[LG_DB_MAX_COLD][8][LG_DB_MAX_N_GU] __attribute__((aligned(64)));
    int8_t   mq[LG_DB_MAX_COLD][8][LG_DB_MAX_N_GU]      __attribute__((aligned(64)));
    float    md16[LG_DB_MAX_COLD][8][LG_DB_MAX_SB * 16] __attribute__((aligned(64)));
    int32_t  mbias[LG_DB_MAX_COLD][8][LG_DB_MAX_SB * 16] __attribute__((aligned(64)));
    // Phase 2: parallel DDR5 copy of evicted VRAM blobs from exp_mmap -> pinned host slots
    const uint8_t *cp_mmap;
    uint8_t       *cp_exp4;
    uint8_t       *cp_exp5;
    const uint32_t *cp_dst_b;
    const uint32_t *cp_dst_s;
    const int64_t  *cp_src_off;
    int64_t        cp_blob_bytes;
    int32_t        cp_n;
    int32_t        cp_slices;
} LgDbState;

static float            g_db_ue4m3_half[256] __attribute__((aligned(64)));
#if defined(__x86_64__)
static float            g_db_ue4m3_v4[256][4] __attribute__((aligned(64)));
#endif
static int              g_db_lut_ready = 0;
static int              g_db_has_avx512 = 0;
static int              g_db_n_workers = 0;
static pthread_t        g_db_threads[LG_DB_MAX_WORKERS];
static int              g_db_tids[LG_DB_MAX_WORKERS];
static pthread_mutex_t  g_db_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t   g_db_cv = PTHREAD_COND_INITIALIZER;
static _Atomic uint64_t g_db_gen = 0;
static _Atomic int32_t  g_db_done = 0;
static _Atomic int32_t  g_db_next_chunk = 0;
static _Atomic int32_t  g_db_spinning = 0;
static _Atomic int32_t  g_db_sleepers = 0;
static _Atomic int32_t  g_db_stop = 0;
static LgDbState        g_db_st;

// Perf counters for profiling (reset each step if desired)
static double           g_db_last_wait_ms = 0.0;
static double           g_db_last_work_ms = 0.0;
static int64_t          g_db_last_cold_exps = 0;
static int64_t          g_db_last_cold_toks = 0;

static inline uint64_t lg_db_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline void lg_db_pause(void) {
#if defined(__x86_64__)
    _mm_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
}

static void lg_db_init_lut(void) {
    if (g_db_lut_ready) return;
    for (int b = 0; b < 256; b++) {
        int v = b & 127;
        float val = 0.0f;
        if (v != 127) {
            int e = v >> 3;
            int m = v & 7;
            if (e == 0) val = ((float)m * 0.001953125f) * 0.5f;
            else val = (1.0f + (float)m * 0.125f) * ldexpf(1.0f, e - 7) * 0.5f;
        }
        g_db_ue4m3_half[b] = val;
#if defined(__x86_64__)
        g_db_ue4m3_v4[b][0] = val;
        g_db_ue4m3_v4[b][1] = val;
        g_db_ue4m3_v4[b][2] = val;
        g_db_ue4m3_v4[b][3] = val;
#endif
    }
#if defined(__x86_64__)
    __builtin_cpu_init();
    g_db_has_avx512 = __builtin_cpu_supports("avx512f") &&
                      __builtin_cpu_supports("avx512bw") &&
                      __builtin_cpu_supports("avx512dq") &&
                      __builtin_cpu_supports("avx512vl") &&
                      __builtin_cpu_supports("avx512vnni");
#endif
    g_db_lut_ready = 1;
}

static inline float lg_db_u32_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline float lg_db_act(float g, float u, int act_mode) {
    if (act_mode == 0) {
        return (g / (1.0f + expf(-g))) * u;
    }
    float gc = g * 0.25f;
    if (gc > 10.0f) gc = 10.0f; else if (gc < -10.0f) gc = -10.0f;
    float uc = u * 0.04f;
    if (uc > 10.0f) uc = 10.0f; else if (uc < -10.0f) uc = -10.0f;
    return ((4.0f * tanhf(gc)) / (1.0f + expf(-g))) * (25.0f * tanhf(uc));
}

#if defined(__x86_64__)
// 16-wide AVX-512 fast expf(x) (Cephes degree-5 minimax, max rel error < 2e-7 on [-88, 88])
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")))
static inline __m512 lg_db_exp512_ps(__m512 x) {
    const __m512 lo = _mm512_set1_ps(-88.3762626647949f);
    const __m512 hi = _mm512_set1_ps(88.3762626647949f);
    x = _mm512_min_ps(_mm512_max_ps(x, lo), hi);
    const __m512 log2ef = _mm512_set1_ps(1.44269504088896341f);
    const __m512 c1 = _mm512_set1_ps(0.693359375f);
    const __m512 c2 = _mm512_set1_ps(-2.12194440e-4f);
    __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(x, log2ef), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(fx, c1, x);
    r = _mm512_fnmadd_ps(fx, c2, r);
    __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), r);
    p = _mm512_add_ps(p, _mm512_set1_ps(1.0f));
    __m512i emm = _mm512_add_epi32(_mm512_cvtps_epi32(fx), _mm512_set1_epi32(127));
    __m512 pow2n = _mm512_castsi512_ps(_mm512_slli_epi32(emm, 23));
    return _mm512_mul_ps(p, pow2n);
}

// AVX-512 vectorized Q8_0 (16-elem block) quantizer + VNNI -12*sum4 bias (15x faster than scalar!)
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")))
static inline void lg_db_quant16_avx512(__m512 vx, int8_t *qp, float *dp, int32_t *bp) {
    const __m512 sign_mask = _mm512_set1_ps(-0.0f);
    const __m512i lim_hi = _mm512_set1_epi32(127);
    const __m512i lim_lo = _mm512_set1_epi32(-127);
    const __m128i u12 = _mm_set1_epi8(12);
    float amax = _mm512_reduce_max_ps(_mm512_andnot_ps(sign_mask, vx));
    float d = amax * (1.0f / 127.0f);
    float inv_d = (amax > 1.0e-12f) ? (127.0f / amax) : 0.0f;
    _mm_storeu_ps(dp, _mm_set1_ps(d));
    __m512i qi = _mm512_cvtps_epi32(_mm512_mul_ps(vx, _mm512_set1_ps(inv_d)));
    qi = _mm512_min_epi32(_mm512_max_epi32(qi, lim_lo), lim_hi);
    __m128i q8 = _mm512_cvtepi32_epi8(qi);
    _mm_storeu_si128((__m128i *)qp, q8);
    __m128i sum12 = _mm_dpbusd_epi32(_mm_setzero_si128(), u12, q8);
    _mm_storeu_si128((__m128i *)bp, _mm_sub_epi32(_mm_setzero_si128(), sum12));
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")))
static inline void lg_db_quant_vec_avx512(const float *x, int K, int8_t *xq, float *xd16, int32_t *xbias) {
    int n_sub = K >> 4;
    for (int s = 0; s < n_sub; s++) {
        __m512 vx = _mm512_loadu_ps(x + s * 16);
        lg_db_quant16_avx512(vx, xq + s * 16, xd16 + s * 4, xbias + s * 4);
    }
}

// Unpack 1 superblock (32 bytes of E2M1 nibbles -> 64 uint8 weights biased by +12) in 4 AVX-512 instructions!
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")))
static inline __m512i lg_db_unpack_sb_u8(const uint32_t *sb_ptr, __m256i mask0f, __m512i perm_q, __m512i lut_u8) {
    __m256i raw = _mm256_loadu_si256((const __m256i *)(sb_ptr + 1));
    __m256i lo  = _mm256_and_si256(raw, mask0f);
    __m256i hi  = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f);
    __m512i lh  = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
    __m512i nib = _mm512_permutexvar_epi64(perm_q, lh);
    return _mm512_shuffle_epi8(lut_u8, nib);
}

// 4-op scale broadcast using precomputed 16-byte aligned g_db_ue4m3_v4[256]
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")))
static inline __m512 lg_db_scales_ps(uint32_t sc_word) {
    __m512 s = _mm512_castps128_ps512(_mm_load_ps(g_db_ue4m3_v4[sc_word & 255u]));
    s = _mm512_insertf32x4(s, _mm_load_ps(g_db_ue4m3_v4[(sc_word >> 8) & 255u]), 1);
    s = _mm512_insertf32x4(s, _mm_load_ps(g_db_ue4m3_v4[(sc_word >> 16) & 255u]), 2);
    s = _mm512_insertf32x4(s, _mm_load_ps(g_db_ue4m3_v4[sc_word >> 24]), 3);
    return s;
}

// Fused Gate + Up + Activation + Q8_0 Quantization for one 16-row block [r0 .. r0+16)!
// Reads xq/xb/xd ONCE for both Gate & Up, zero 72 KB stack arrays, 16-wide AVX-512 SiLU + Q8 quant!
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")))
static void lg_db_gate_up_blk16_avx512(
    const uint32_t *wg_base, const uint32_t *wu_base, int n_sb, int r0, int cnt,
    const int8_t * const *xqp, const float * const *xd16p, const int32_t * const *xbp,
    float sg, float su, int act_mode,
    int8_t * const *mqp, float * const *mdp, int32_t * const *mbp
) {
    const int row_u32 = n_sb * 9;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m512i perm_q = _mm512_set_epi64(7, 3, 6, 2, 5, 1, 4, 0);
    const __m128i lut128 = _mm_setr_epi8(12,13,14,15,16,18,20,24, 12,11,10,9,8,6,4,0);
    const __m512i lut_u8 = _mm512_broadcast_i32x4(lut128);

    float tg[8][16] __attribute__((aligned(64)));
    float tu[8][16] __attribute__((aligned(64)));

    if (cnt == 1) {
        const int8_t *xq0 = xqp[0];
        const float *xd0p = xd16p[0];
        const int32_t *xb0 = xbp[0];
        for (int dr = 0; dr < 16; dr += 2) {
            const uint32_t *g0 = wg_base + (r0 + dr + 0) * row_u32;
            const uint32_t *g1 = wg_base + (r0 + dr + 1) * row_u32;
            const uint32_t *u0 = wu_base + (r0 + dr + 0) * row_u32;
            const uint32_t *u1 = wu_base + (r0 + dr + 1) * row_u32;
            __m512 ag0 = _mm512_setzero_ps(), ag1 = _mm512_setzero_ps();
            __m512 au0 = _mm512_setzero_ps(), au1 = _mm512_setzero_ps();
            for (int sb = 0; sb < n_sb; sb++) {
                int off = sb * 9;
                if ((sb & 1) == 0 && dr + 2 < 16) {
                    _mm_prefetch((const char *)(g0 + 2 * row_u32 + off), _MM_HINT_T0);
                    _mm_prefetch((const char *)(g1 + 2 * row_u32 + off), _MM_HINT_T0);
                    _mm_prefetch((const char *)(u0 + 2 * row_u32 + off), _MM_HINT_T0);
                    _mm_prefetch((const char *)(u1 + 2 * row_u32 + off), _MM_HINT_T0);
                }
                __m512i xv = _mm512_load_si512((const __m512i *)(xq0 + sb * 64));
                __m512i bv = _mm512_load_si512((const __m512i *)(xb0 + sb * 16));
                __m512  xd = _mm512_load_ps(xd0p + sb * 16);
                __m512i dg0 = _mm512_dpbusd_epi32(bv, lg_db_unpack_sb_u8(g0 + off, mask0f, perm_q, lut_u8), xv);
                __m512i dg1 = _mm512_dpbusd_epi32(bv, lg_db_unpack_sb_u8(g1 + off, mask0f, perm_q, lut_u8), xv);
                __m512i du0 = _mm512_dpbusd_epi32(bv, lg_db_unpack_sb_u8(u0 + off, mask0f, perm_q, lut_u8), xv);
                __m512i du1 = _mm512_dpbusd_epi32(bv, lg_db_unpack_sb_u8(u1 + off, mask0f, perm_q, lut_u8), xv);
                ag0 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(dg0), xd), lg_db_scales_ps(g0[off]), ag0);
                ag1 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(dg1), xd), lg_db_scales_ps(g1[off]), ag1);
                au0 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(du0), xd), lg_db_scales_ps(u0[off]), au0);
                au1 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(du1), xd), lg_db_scales_ps(u1[off]), au1);
            }
            tg[0][dr + 0] = _mm512_reduce_add_ps(ag0) * sg;
            tg[0][dr + 1] = _mm512_reduce_add_ps(ag1) * sg;
            tu[0][dr + 0] = _mm512_reduce_add_ps(au0) * su;
            tu[0][dr + 1] = _mm512_reduce_add_ps(au1) * su;
        }
    } else if (cnt == 2) {
        const int8_t *xq0 = xqp[0], *xq1 = xqp[1];
        const float *xd0p = xd16p[0], *xd1p = xd16p[1];
        const int32_t *xb0 = xbp[0], *xb1 = xbp[1];
        for (int dr = 0; dr < 16; dr += 2) {
            const uint32_t *g0 = wg_base + (r0 + dr + 0) * row_u32;
            const uint32_t *g1 = wg_base + (r0 + dr + 1) * row_u32;
            const uint32_t *u0 = wu_base + (r0 + dr + 0) * row_u32;
            const uint32_t *u1 = wu_base + (r0 + dr + 1) * row_u32;
            __m512 ag00 = _mm512_setzero_ps(), ag01 = _mm512_setzero_ps();
            __m512 ag10 = _mm512_setzero_ps(), ag11 = _mm512_setzero_ps();
            __m512 au00 = _mm512_setzero_ps(), au01 = _mm512_setzero_ps();
            __m512 au10 = _mm512_setzero_ps(), au11 = _mm512_setzero_ps();
            for (int sb = 0; sb < n_sb; sb++) {
                int off = sb * 9;
                if ((sb & 1) == 0 && dr + 2 < 16) {
                    _mm_prefetch((const char *)(g0 + 2 * row_u32 + off), _MM_HINT_T0);
                    _mm_prefetch((const char *)(g1 + 2 * row_u32 + off), _MM_HINT_T0);
                    _mm_prefetch((const char *)(u0 + 2 * row_u32 + off), _MM_HINT_T0);
                    _mm_prefetch((const char *)(u1 + 2 * row_u32 + off), _MM_HINT_T0);
                }
                __m512i xv0 = _mm512_load_si512((const __m512i *)(xq0 + sb * 64));
                __m512i bv0 = _mm512_load_si512((const __m512i *)(xb0 + sb * 16));
                __m512i xv1 = _mm512_load_si512((const __m512i *)(xq1 + sb * 64));
                __m512i bv1 = _mm512_load_si512((const __m512i *)(xb1 + sb * 16));
                __m512  xd0 = _mm512_load_ps(xd0p + sb * 16);
                __m512  xd1 = _mm512_load_ps(xd1p + sb * 16);

                __m512i wg0 = lg_db_unpack_sb_u8(g0 + off, mask0f, perm_q, lut_u8);
                __m512  sg0 = lg_db_scales_ps(g0[off]);
                ag00 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv0, wg0, xv0)), xd0), sg0, ag00);
                ag01 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv1, wg0, xv1)), xd1), sg0, ag01);

                __m512i wg1 = lg_db_unpack_sb_u8(g1 + off, mask0f, perm_q, lut_u8);
                __m512  sg1 = lg_db_scales_ps(g1[off]);
                ag10 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv0, wg1, xv0)), xd0), sg1, ag10);
                ag11 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv1, wg1, xv1)), xd1), sg1, ag11);

                __m512i wu0 = lg_db_unpack_sb_u8(u0 + off, mask0f, perm_q, lut_u8);
                __m512  su0 = lg_db_scales_ps(u0[off]);
                au00 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv0, wu0, xv0)), xd0), su0, au00);
                au01 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv1, wu0, xv1)), xd1), su0, au01);

                __m512i wu1 = lg_db_unpack_sb_u8(u1 + off, mask0f, perm_q, lut_u8);
                __m512  su1 = lg_db_scales_ps(u1[off]);
                au10 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv0, wu1, xv0)), xd0), su1, au10);
                au11 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv1, wu1, xv1)), xd1), su1, au11);
            }
            tg[0][dr + 0] = _mm512_reduce_add_ps(ag00) * sg; tg[1][dr + 0] = _mm512_reduce_add_ps(ag01) * sg;
            tg[0][dr + 1] = _mm512_reduce_add_ps(ag10) * sg; tg[1][dr + 1] = _mm512_reduce_add_ps(ag11) * sg;
            tu[0][dr + 0] = _mm512_reduce_add_ps(au00) * su; tu[1][dr + 0] = _mm512_reduce_add_ps(au01) * su;
            tu[0][dr + 1] = _mm512_reduce_add_ps(au10) * su; tu[1][dr + 1] = _mm512_reduce_add_ps(au11) * su;
        }
    } else if (cnt <= 4) {
        const int8_t  *xq0 = xqp[0], *xq1 = xqp[1], *xq2 = xqp[2], *xq3 = xqp[cnt > 3 ? 3 : 0];
        const float   *xd0p = xd16p[0], *xd1p = xd16p[1], *xd2p = xd16p[2], *xd3p = xd16p[cnt > 3 ? 3 : 0];
        const int32_t *xb0 = xbp[0], *xb1 = xbp[1], *xb2 = xbp[2], *xb3 = xbp[cnt > 3 ? 3 : 0];
        for (int dr = 0; dr < 16; dr++) {
            const uint32_t *g0 = wg_base + (r0 + dr) * row_u32;
            const uint32_t *u0 = wu_base + (r0 + dr) * row_u32;
            __m512 ag0 = _mm512_setzero_ps(), ag1 = _mm512_setzero_ps(), ag2 = _mm512_setzero_ps(), ag3 = _mm512_setzero_ps();
            __m512 au0 = _mm512_setzero_ps(), au1 = _mm512_setzero_ps(), au2 = _mm512_setzero_ps(), au3 = _mm512_setzero_ps();
            for (int sb = 0; sb < n_sb; sb++) {
                int off = sb * 9;
                if ((sb & 1) == 0 && dr + 1 < 16) {
                    _mm_prefetch((const char *)(g0 + row_u32 + off), _MM_HINT_T0);
                    _mm_prefetch((const char *)(u0 + row_u32 + off), _MM_HINT_T0);
                }
                __m512i wg0 = lg_db_unpack_sb_u8(g0 + off, mask0f, perm_q, lut_u8);
                __m512  sg0 = lg_db_scales_ps(g0[off]);
                __m512i wu0 = lg_db_unpack_sb_u8(u0 + off, mask0f, perm_q, lut_u8);
                __m512  su0 = lg_db_scales_ps(u0[off]);
                int qoff = sb * 64, boff = sb * 16;
                __m512i xv0 = _mm512_load_si512((const __m512i *)(xq0 + qoff)), bv0 = _mm512_load_si512((const __m512i *)(xb0 + boff)); __m512 xd0 = _mm512_load_ps(xd0p + boff);
                ag0 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv0, wg0, xv0)), xd0), sg0, ag0);
                au0 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv0, wu0, xv0)), xd0), su0, au0);
                __m512i xv1 = _mm512_load_si512((const __m512i *)(xq1 + qoff)), bv1 = _mm512_load_si512((const __m512i *)(xb1 + boff)); __m512 xd1 = _mm512_load_ps(xd1p + boff);
                ag1 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv1, wg0, xv1)), xd1), sg0, ag1);
                au1 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv1, wu0, xv1)), xd1), su0, au1);
                __m512i xv2 = _mm512_load_si512((const __m512i *)(xq2 + qoff)), bv2 = _mm512_load_si512((const __m512i *)(xb2 + boff)); __m512 xd2 = _mm512_load_ps(xd2p + boff);
                ag2 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv2, wg0, xv2)), xd2), sg0, ag2);
                au2 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv2, wu0, xv2)), xd2), su0, au2);
                if (cnt == 4) {
                    __m512i xv3 = _mm512_load_si512((const __m512i *)(xq3 + qoff)), bv3 = _mm512_load_si512((const __m512i *)(xb3 + boff)); __m512 xd3 = _mm512_load_ps(xd3p + boff);
                    ag3 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv3, wg0, xv3)), xd3), sg0, ag3);
                    au3 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv3, wu0, xv3)), xd3), su0, au3);
                }
            }
            tg[0][dr] = _mm512_reduce_add_ps(ag0) * sg; tu[0][dr] = _mm512_reduce_add_ps(au0) * su;
            tg[1][dr] = _mm512_reduce_add_ps(ag1) * sg; tu[1][dr] = _mm512_reduce_add_ps(au1) * su;
            tg[2][dr] = _mm512_reduce_add_ps(ag2) * sg; tu[2][dr] = _mm512_reduce_add_ps(au2) * su;
            if (cnt == 4) { tg[3][dr] = _mm512_reduce_add_ps(ag3) * sg; tu[3][dr] = _mm512_reduce_add_ps(au3) * su; }
        }
    } else {
        const int8_t  *xq0 = xqp[0], *xq1 = xqp[1], *xq2 = xqp[2], *xq3 = xqp[3];
        const int8_t  *xq4 = xqp[4], *xq5 = xqp[cnt>5?5:0], *xq6 = xqp[cnt>6?6:0], *xq7 = xqp[cnt>7?7:0];
        const float   *xd0p = xd16p[0], *xd1p = xd16p[1], *xd2p = xd16p[2], *xd3p = xd16p[3];
        const float   *xd4p = xd16p[4], *xd5p = xd16p[cnt>5?5:0], *xd6p = xd16p[cnt>6?6:0], *xd7p = xd16p[cnt>7?7:0];
        const int32_t *xb0 = xbp[0], *xb1 = xbp[1], *xb2 = xbp[2], *xb3 = xbp[3];
        const int32_t *xb4 = xbp[4], *xb5 = xbp[cnt>5?5:0], *xb6 = xbp[cnt>6?6:0], *xb7 = xbp[cnt>7?7:0];
        for (int dr = 0; dr < 16; dr++) {
            const uint32_t *g0 = wg_base + (r0 + dr) * row_u32;
            const uint32_t *u0 = wu_base + (r0 + dr) * row_u32;
            __m512 ag0=_mm512_setzero_ps(), ag1=_mm512_setzero_ps(), ag2=_mm512_setzero_ps(), ag3=_mm512_setzero_ps();
            __m512 ag4=_mm512_setzero_ps(), ag5=_mm512_setzero_ps(), ag6=_mm512_setzero_ps(), ag7=_mm512_setzero_ps();
            __m512 au0=_mm512_setzero_ps(), au1=_mm512_setzero_ps(), au2=_mm512_setzero_ps(), au3=_mm512_setzero_ps();
            __m512 au4=_mm512_setzero_ps(), au5=_mm512_setzero_ps(), au6=_mm512_setzero_ps(), au7=_mm512_setzero_ps();
            for (int sb = 0; sb < n_sb; sb++) {
                int off = sb * 9;
                if ((sb & 1) == 0 && dr + 1 < 16) {
                    _mm_prefetch((const char *)(g0 + row_u32 + off), _MM_HINT_T0);
                    _mm_prefetch((const char *)(u0 + row_u32 + off), _MM_HINT_T0);
                }
                __m512i wg0 = lg_db_unpack_sb_u8(g0 + off, mask0f, perm_q, lut_u8);
                __m512  sg0 = lg_db_scales_ps(g0[off]);
                __m512i wu0 = lg_db_unpack_sb_u8(u0 + off, mask0f, perm_q, lut_u8);
                __m512  su0 = lg_db_scales_ps(u0[off]);
                int qoff = sb * 64, boff = sb * 16;
#define LG_DB_GU_STEP(AG, AU, XQ, XB, XD) do { \
    __m512i xv_ = _mm512_load_si512((const __m512i *)((XQ) + qoff)); \
    __m512i bv_ = _mm512_load_si512((const __m512i *)((XB) + boff)); \
    __m512  xd_ = _mm512_load_ps((XD) + boff); \
    AG = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv_, wg0, xv_)), xd_), sg0, AG); \
    AU = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv_, wu0, xv_)), xd_), su0, AU); \
} while (0)
                LG_DB_GU_STEP(ag0, au0, xq0, xb0, xd0p);
                LG_DB_GU_STEP(ag1, au1, xq1, xb1, xd1p);
                LG_DB_GU_STEP(ag2, au2, xq2, xb2, xd2p);
                LG_DB_GU_STEP(ag3, au3, xq3, xb3, xd3p);
                LG_DB_GU_STEP(ag4, au4, xq4, xb4, xd4p);
                if (cnt > 5) LG_DB_GU_STEP(ag5, au5, xq5, xb5, xd5p);
                if (cnt > 6) LG_DB_GU_STEP(ag6, au6, xq6, xb6, xd6p);
                if (cnt > 7) LG_DB_GU_STEP(ag7, au7, xq7, xb7, xd7p);
#undef LG_DB_GU_STEP
            }
            tg[0][dr] = _mm512_reduce_add_ps(ag0) * sg; tu[0][dr] = _mm512_reduce_add_ps(au0) * su;
            tg[1][dr] = _mm512_reduce_add_ps(ag1) * sg; tu[1][dr] = _mm512_reduce_add_ps(au1) * su;
            tg[2][dr] = _mm512_reduce_add_ps(ag2) * sg; tu[2][dr] = _mm512_reduce_add_ps(au2) * su;
            tg[3][dr] = _mm512_reduce_add_ps(ag3) * sg; tu[3][dr] = _mm512_reduce_add_ps(au3) * su;
            tg[4][dr] = _mm512_reduce_add_ps(ag4) * sg; tu[4][dr] = _mm512_reduce_add_ps(au4) * su;
            if (cnt > 5) { tg[5][dr] = _mm512_reduce_add_ps(ag5) * sg; tu[5][dr] = _mm512_reduce_add_ps(au5) * su; }
            if (cnt > 6) { tg[6][dr] = _mm512_reduce_add_ps(ag6) * sg; tu[6][dr] = _mm512_reduce_add_ps(au6) * su; }
            if (cnt > 7) { tg[7][dr] = _mm512_reduce_add_ps(ag7) * sg; tu[7][dr] = _mm512_reduce_add_ps(au7) * su; }
        }
    }

    // Vectorized 16-wide Activation + immediate Q8_0 quantization right in L1D registers!
    if (act_mode == 0) {
        const __m512 one = _mm512_set1_ps(1.0f);
        const __m512 zero = _mm512_setzero_ps();
        for (int t = 0; t < cnt; t++) {
            __m512 vg = _mm512_load_ps(tg[t]);
            __m512 vu = _mm512_load_ps(tu[t]);
            __m512 emg = lg_db_exp512_ps(_mm512_sub_ps(zero, vg));
            __m512 vy = _mm512_mul_ps(_mm512_div_ps(vg, _mm512_add_ps(one, emg)), vu);
            lg_db_quant16_avx512(vy, mqp[t] + r0, mdp[t] + (r0 >> 2), mbp[t] + (r0 >> 2));
        }
    } else {
        float tmp[16] __attribute__((aligned(64)));
        for (int t = 0; t < cnt; t++) {
            for (int dr = 0; dr < 16; dr++) tmp[dr] = lg_db_act(tg[t][dr], tu[t][dr], act_mode);
            lg_db_quant16_avx512(_mm512_load_ps(tmp), mqp[t] + r0, mdp[t] + (r0 >> 2), mbp[t] + (r0 >> 2));
        }
    }
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")))
static void lg_db_nvfp4_rows_avx512(
    const uint32_t *w_base, int n_sb, int r0, int r1, int cnt,
    const int8_t * const *xqp, const float * const *xd16p, const int32_t * const *xbp,
    const float *t_scales, float * const *yp
) {
    const int row_u32 = n_sb * 9;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m512i perm_q = _mm512_set_epi64(7, 3, 6, 2, 5, 1, 4, 0);
    const __m128i lut128 = _mm_setr_epi8(12,13,14,15,16,18,20,24, 12,11,10,9,8,6,4,0);
    const __m512i lut_u8 = _mm512_broadcast_i32x4(lut128);

    int r = r0;
    if (cnt == 1) {
        const int8_t *xq0 = xqp[0];
        const float *xd0p = xd16p[0];
        const int32_t *xb0 = xbp[0];
        float sc0 = t_scales[0];
        float *y0 = yp[0];
        for (; r + 3 < r1; r += 4) {
            const uint32_t *w0 = w_base + (r + 0) * row_u32;
            const uint32_t *w1 = w_base + (r + 1) * row_u32;
            const uint32_t *w2 = w_base + (r + 2) * row_u32;
            const uint32_t *w3 = w_base + (r + 3) * row_u32;
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            for (int sb = 0; sb < n_sb; sb++) {
                int off = sb * 9;
                if ((sb & 1) == 0 && r + 7 < r1) {
                    _mm_prefetch((const char *)(w0 + 4 * row_u32 + off), _MM_HINT_T0);
                    _mm_prefetch((const char *)(w1 + 4 * row_u32 + off), _MM_HINT_T0);
                    _mm_prefetch((const char *)(w2 + 4 * row_u32 + off), _MM_HINT_T0);
                    _mm_prefetch((const char *)(w3 + 4 * row_u32 + off), _MM_HINT_T0);
                }
                __m512i xv = _mm512_load_si512((const __m512i *)(xq0 + sb * 64));
                __m512i bv = _mm512_load_si512((const __m512i *)(xb0 + sb * 16));
                __m512  xd = _mm512_load_ps(xd0p + sb * 16);
                __m512i d0 = _mm512_dpbusd_epi32(bv, lg_db_unpack_sb_u8(w0 + off, mask0f, perm_q, lut_u8), xv);
                __m512i d1 = _mm512_dpbusd_epi32(bv, lg_db_unpack_sb_u8(w1 + off, mask0f, perm_q, lut_u8), xv);
                __m512i d2 = _mm512_dpbusd_epi32(bv, lg_db_unpack_sb_u8(w2 + off, mask0f, perm_q, lut_u8), xv);
                __m512i d3 = _mm512_dpbusd_epi32(bv, lg_db_unpack_sb_u8(w3 + off, mask0f, perm_q, lut_u8), xv);
                a0 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(d0), xd), lg_db_scales_ps(w0[off]), a0);
                a1 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(d1), xd), lg_db_scales_ps(w1[off]), a1);
                a2 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(d2), xd), lg_db_scales_ps(w2[off]), a2);
                a3 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(d3), xd), lg_db_scales_ps(w3[off]), a3);
            }
            y0[r + 0] = _mm512_reduce_add_ps(a0) * sc0;
            y0[r + 1] = _mm512_reduce_add_ps(a1) * sc0;
            y0[r + 2] = _mm512_reduce_add_ps(a2) * sc0;
            y0[r + 3] = _mm512_reduce_add_ps(a3) * sc0;
        }
    } else if (cnt == 2) {
        const int8_t *xq0 = xqp[0], *xq1 = xqp[1];
        const float *xd0p = xd16p[0], *xd1p = xd16p[1];
        const int32_t *xb0 = xbp[0], *xb1 = xbp[1];
        float sc0 = t_scales[0], sc1 = t_scales[1];
        float *y0 = yp[0], *y1 = yp[1];
        for (; r + 3 < r1; r += 4) {
            const uint32_t *w0 = w_base + (r + 0) * row_u32;
            const uint32_t *w1 = w_base + (r + 1) * row_u32;
            const uint32_t *w2 = w_base + (r + 2) * row_u32;
            const uint32_t *w3 = w_base + (r + 3) * row_u32;
            __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps();
            __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps();
            __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps();
            __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps();
            for (int sb = 0; sb < n_sb; sb++) {
                int off = sb * 9;
                if ((sb & 1) == 0 && r + 7 < r1) {
                    _mm_prefetch((const char *)(w0 + 4 * row_u32 + off), _MM_HINT_T0);
                    _mm_prefetch((const char *)(w1 + 4 * row_u32 + off), _MM_HINT_T0);
                    _mm_prefetch((const char *)(w2 + 4 * row_u32 + off), _MM_HINT_T0);
                    _mm_prefetch((const char *)(w3 + 4 * row_u32 + off), _MM_HINT_T0);
                }
                __m512i xv0 = _mm512_load_si512((const __m512i *)(xq0 + sb * 64));
                __m512i bv0 = _mm512_load_si512((const __m512i *)(xb0 + sb * 16));
                __m512i xv1 = _mm512_load_si512((const __m512i *)(xq1 + sb * 64));
                __m512i bv1 = _mm512_load_si512((const __m512i *)(xb1 + sb * 16));
                __m512  xd0 = _mm512_load_ps(xd0p + sb * 16);
                __m512  xd1 = _mm512_load_ps(xd1p + sb * 16);

                __m512i u0 = lg_db_unpack_sb_u8(w0 + off, mask0f, perm_q, lut_u8);
                __m512  s0 = lg_db_scales_ps(w0[off]);
                a00 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv0, u0, xv0)), xd0), s0, a00);
                a01 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv1, u0, xv1)), xd1), s0, a01);

                __m512i u1 = lg_db_unpack_sb_u8(w1 + off, mask0f, perm_q, lut_u8);
                __m512  s1 = lg_db_scales_ps(w1[off]);
                a10 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv0, u1, xv0)), xd0), s1, a10);
                a11 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv1, u1, xv1)), xd1), s1, a11);

                __m512i u2 = lg_db_unpack_sb_u8(w2 + off, mask0f, perm_q, lut_u8);
                __m512  s2 = lg_db_scales_ps(w2[off]);
                a20 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv0, u2, xv0)), xd0), s2, a20);
                a21 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv1, u2, xv1)), xd1), s2, a21);

                __m512i u3 = lg_db_unpack_sb_u8(w3 + off, mask0f, perm_q, lut_u8);
                __m512  s3 = lg_db_scales_ps(w3[off]);
                a30 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv0, u3, xv0)), xd0), s3, a30);
                a31 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv1, u3, xv1)), xd1), s3, a31);
            }
            y0[r + 0] = _mm512_reduce_add_ps(a00) * sc0; y1[r + 0] = _mm512_reduce_add_ps(a01) * sc1;
            y0[r + 1] = _mm512_reduce_add_ps(a10) * sc0; y1[r + 1] = _mm512_reduce_add_ps(a11) * sc1;
            y0[r + 2] = _mm512_reduce_add_ps(a20) * sc0; y1[r + 2] = _mm512_reduce_add_ps(a21) * sc1;
            y0[r + 3] = _mm512_reduce_add_ps(a30) * sc0; y1[r + 3] = _mm512_reduce_add_ps(a31) * sc1;
        }
    } else if (cnt <= 4) {
        const int8_t  *xq0 = xqp[0], *xq1 = xqp[1], *xq2 = xqp[2], *xq3 = xqp[cnt > 3 ? 3 : 0];
        const float   *xd0p = xd16p[0], *xd1p = xd16p[1], *xd2p = xd16p[2], *xd3p = xd16p[cnt > 3 ? 3 : 0];
        const int32_t *xb0 = xbp[0], *xb1 = xbp[1], *xb2 = xbp[2], *xb3 = xbp[cnt > 3 ? 3 : 0];
        float sc0 = t_scales[0], sc1 = t_scales[1], sc2 = t_scales[2], sc3 = t_scales[cnt > 3 ? 3 : 0];
        float *y0 = yp[0], *y1 = yp[1], *y2 = yp[2], *y3 = yp[cnt > 3 ? 3 : 0];
        for (; r + 1 < r1; r += 2) {
            const uint32_t *w0 = w_base + (r + 0) * row_u32;
            const uint32_t *w1 = w_base + (r + 1) * row_u32;
            __m512 a00=_mm512_setzero_ps(), a01=_mm512_setzero_ps(), a02=_mm512_setzero_ps(), a03=_mm512_setzero_ps();
            __m512 a10=_mm512_setzero_ps(), a11=_mm512_setzero_ps(), a12=_mm512_setzero_ps(), a13=_mm512_setzero_ps();
            for (int sb = 0; sb < n_sb; sb++) {
                int off = sb * 9;
                if ((sb & 1) == 0 && r + 3 < r1) {
                    _mm_prefetch((const char *)(w0 + 2 * row_u32 + off), _MM_HINT_T0);
                    _mm_prefetch((const char *)(w1 + 2 * row_u32 + off), _MM_HINT_T0);
                }
                __m512i u0 = lg_db_unpack_sb_u8(w0 + off, mask0f, perm_q, lut_u8);
                __m512  s0 = lg_db_scales_ps(w0[off]);
                __m512i u1 = lg_db_unpack_sb_u8(w1 + off, mask0f, perm_q, lut_u8);
                __m512  s1 = lg_db_scales_ps(w1[off]);
                int qoff = sb * 64, boff = sb * 16;
                __m512i xv0=_mm512_load_si512((const __m512i *)(xq0+qoff)), bv0=_mm512_load_si512((const __m512i *)(xb0+boff)); __m512 xd0=_mm512_load_ps(xd0p+boff);
                a00 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv0, u0, xv0)), xd0), s0, a00);
                a10 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv0, u1, xv0)), xd0), s1, a10);
                __m512i xv1=_mm512_load_si512((const __m512i *)(xq1+qoff)), bv1=_mm512_load_si512((const __m512i *)(xb1+boff)); __m512 xd1=_mm512_load_ps(xd1p+boff);
                a01 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv1, u0, xv1)), xd1), s0, a01);
                a11 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv1, u1, xv1)), xd1), s1, a11);
                __m512i xv2=_mm512_load_si512((const __m512i *)(xq2+qoff)), bv2=_mm512_load_si512((const __m512i *)(xb2+boff)); __m512 xd2=_mm512_load_ps(xd2p+boff);
                a02 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv2, u0, xv2)), xd2), s0, a02);
                a12 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv2, u1, xv2)), xd2), s1, a12);
                if (cnt == 4) {
                    __m512i xv3=_mm512_load_si512((const __m512i *)(xq3+qoff)), bv3=_mm512_load_si512((const __m512i *)(xb3+boff)); __m512 xd3=_mm512_load_ps(xd3p+boff);
                    a03 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv3, u0, xv3)), xd3), s0, a03);
                    a13 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv3, u1, xv3)), xd3), s1, a13);
                }
            }
            y0[r+0]=_mm512_reduce_add_ps(a00)*sc0; y0[r+1]=_mm512_reduce_add_ps(a10)*sc0;
            y1[r+0]=_mm512_reduce_add_ps(a01)*sc1; y1[r+1]=_mm512_reduce_add_ps(a11)*sc1;
            y2[r+0]=_mm512_reduce_add_ps(a02)*sc2; y2[r+1]=_mm512_reduce_add_ps(a12)*sc2;
            if (cnt == 4) { y3[r+0]=_mm512_reduce_add_ps(a03)*sc3; y3[r+1]=_mm512_reduce_add_ps(a13)*sc3; }
        }
    } else {
        const int8_t  *xq0=xqp[0], *xq1=xqp[1], *xq2=xqp[2], *xq3=xqp[3];
        const int8_t  *xq4=xqp[4], *xq5=xqp[cnt>5?5:0], *xq6=xqp[cnt>6?6:0], *xq7=xqp[cnt>7?7:0];
        const float   *xd0p=xd16p[0], *xd1p=xd16p[1], *xd2p=xd16p[2], *xd3p=xd16p[3];
        const float   *xd4p=xd16p[4], *xd5p=xd16p[cnt>5?5:0], *xd6p=xd16p[cnt>6?6:0], *xd7p=xd16p[cnt>7?7:0];
        const int32_t *xb0=xbp[0], *xb1=xbp[1], *xb2=xbp[2], *xb3=xbp[3];
        const int32_t *xb4=xbp[4], *xb5=xbp[cnt>5?5:0], *xb6=xbp[cnt>6?6:0], *xb7=xbp[cnt>7?7:0];
        for (; r + 1 < r1; r += 2) {
            const uint32_t *w0 = w_base + (r + 0) * row_u32;
            const uint32_t *w1 = w_base + (r + 1) * row_u32;
            __m512 a00=_mm512_setzero_ps(), a01=_mm512_setzero_ps(), a02=_mm512_setzero_ps(), a03=_mm512_setzero_ps();
            __m512 a04=_mm512_setzero_ps(), a05=_mm512_setzero_ps(), a06=_mm512_setzero_ps(), a07=_mm512_setzero_ps();
            __m512 a10=_mm512_setzero_ps(), a11=_mm512_setzero_ps(), a12=_mm512_setzero_ps(), a13=_mm512_setzero_ps();
            __m512 a14=_mm512_setzero_ps(), a15=_mm512_setzero_ps(), a16=_mm512_setzero_ps(), a17=_mm512_setzero_ps();
            for (int sb = 0; sb < n_sb; sb++) {
                int off = sb * 9;
                if ((sb & 1) == 0 && r + 3 < r1) {
                    _mm_prefetch((const char *)(w0 + 2 * row_u32 + off), _MM_HINT_T0);
                    _mm_prefetch((const char *)(w1 + 2 * row_u32 + off), _MM_HINT_T0);
                }
                __m512i u0 = lg_db_unpack_sb_u8(w0 + off, mask0f, perm_q, lut_u8);
                __m512  s0 = lg_db_scales_ps(w0[off]);
                __m512i u1 = lg_db_unpack_sb_u8(w1 + off, mask0f, perm_q, lut_u8);
                __m512  s1 = lg_db_scales_ps(w1[off]);
                int qoff = sb * 64, boff = sb * 16;
#define LG_DB_DN_STEP(A0, A1, XQ, XB, XD) do { \
    __m512i xv_ = _mm512_load_si512((const __m512i *)((XQ) + qoff)); \
    __m512i bv_ = _mm512_load_si512((const __m512i *)((XB) + boff)); \
    __m512  xd_ = _mm512_load_ps((XD) + boff); \
    A0 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv_, u0, xv_)), xd_), s0, A0); \
    A1 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv_, u1, xv_)), xd_), s1, A1); \
} while (0)
                LG_DB_DN_STEP(a00, a10, xq0, xb0, xd0p);
                LG_DB_DN_STEP(a01, a11, xq1, xb1, xd1p);
                LG_DB_DN_STEP(a02, a12, xq2, xb2, xd2p);
                LG_DB_DN_STEP(a03, a13, xq3, xb3, xd3p);
                LG_DB_DN_STEP(a04, a14, xq4, xb4, xd4p);
                if (cnt > 5) LG_DB_DN_STEP(a05, a15, xq5, xb5, xd5p);
                if (cnt > 6) LG_DB_DN_STEP(a06, a16, xq6, xb6, xd6p);
                if (cnt > 7) LG_DB_DN_STEP(a07, a17, xq7, xb7, xd7p);
#undef LG_DB_DN_STEP
            }
            yp[0][r+0]=_mm512_reduce_add_ps(a00)*t_scales[0]; yp[0][r+1]=_mm512_reduce_add_ps(a10)*t_scales[0];
            yp[1][r+0]=_mm512_reduce_add_ps(a01)*t_scales[1]; yp[1][r+1]=_mm512_reduce_add_ps(a11)*t_scales[1];
            yp[2][r+0]=_mm512_reduce_add_ps(a02)*t_scales[2]; yp[2][r+1]=_mm512_reduce_add_ps(a12)*t_scales[2];
            yp[3][r+0]=_mm512_reduce_add_ps(a03)*t_scales[3]; yp[3][r+1]=_mm512_reduce_add_ps(a13)*t_scales[3];
            yp[4][r+0]=_mm512_reduce_add_ps(a04)*t_scales[4]; yp[4][r+1]=_mm512_reduce_add_ps(a14)*t_scales[4];
            if (cnt > 5) { yp[5][r+0]=_mm512_reduce_add_ps(a05)*t_scales[5]; yp[5][r+1]=_mm512_reduce_add_ps(a15)*t_scales[5]; }
            if (cnt > 6) { yp[6][r+0]=_mm512_reduce_add_ps(a06)*t_scales[6]; yp[6][r+1]=_mm512_reduce_add_ps(a16)*t_scales[6]; }
            if (cnt > 7) { yp[7][r+0]=_mm512_reduce_add_ps(a07)*t_scales[7]; yp[7][r+1]=_mm512_reduce_add_ps(a17)*t_scales[7]; }
        }
    }
    for (; r < r1; r++) {
        const uint32_t *w0 = w_base + r * row_u32;
        __m512 a0[8];
        for (int t = 0; t < cnt; t++) a0[t] = _mm512_setzero_ps();
        for (int sb = 0; sb < n_sb; sb++) {
            int off = sb * 9;
            __m512i u0 = lg_db_unpack_sb_u8(w0 + off, mask0f, perm_q, lut_u8);
            __m512  s0 = lg_db_scales_ps(w0[off]);
            for (int t = 0; t < cnt; t++) {
                __m512i xv = _mm512_load_si512((const __m512i *)(xqp[t] + sb * 64));
                __m512i bv = _mm512_load_si512((const __m512i *)(xbp[t] + sb * 16));
                __m512  xd = _mm512_load_ps(xd16p[t] + sb * 16);
                a0[t] = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(bv, u0, xv)), xd), s0, a0[t]);
            }
        }
        for (int t = 0; t < cnt; t++) yp[t][r] = _mm512_reduce_add_ps(a0[t]) * t_scales[t];
    }
}
#endif

// Portable fallback (non-AVX-512 CPUs)
static void lg_db_nvfp4_rows_scalar(
    const uint32_t *w_base, int n_sb, int r0, int r1, int cnt,
    const float * const *xp, const float *t_scales, float * const *yp
) {
    static const int8_t e2m1_2[16] = { 0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12 };
    const int row_u32 = n_sb * 9;
    for (int r = r0; r < r1; r++) {
        const uint32_t *wr = w_base + r * row_u32;
        float acc[8] = {0};
        for (int sb = 0; sb < n_sb; sb++) {
            int off = sb * 9;
            uint32_t dw = wr[off];
            const uint8_t *nb = (const uint8_t *)(wr + off + 1);
            for (int sub = 0; sub < 4; sub++) {
                float sc = g_db_ue4m3_half[(dw >> (sub * 8)) & 255u];
                const uint8_t *b8 = nb + sub * 8;
                int k0 = sb * 64 + sub * 16;
                for (int t = 0; t < cnt; t++) {
                    const float *xt = xp[t] + k0;
                    float s = 0.0f;
                    for (int j = 0; j < 8; j++) {
                        uint8_t bv = b8[j];
                        s += (float)e2m1_2[bv & 15] * xt[j] + (float)e2m1_2[bv >> 4] * xt[j + 8];
                    }
                    acc[t] += s * sc;
                }
            }
        }
        for (int t = 0; t < cnt; t++) yp[t][r] = acc[t] * t_scales[t];
    }
}

static void lg_db_run_slice(int tid, LgDbState *st) {
    int nw = st->nw;
    if (tid >= nw) return;
    const int total_chunks = st->total_chunks;
    const int step = st->chunk_step;

    if (st->phase == 0) {
        // Phase 0: Fused Gate + Up + Activation + Q8_0 quant in 16-row (64B-aligned) dynamic chunks!
        const int N_gu = st->N_gu;
        const int n_sb = st->K >> 6;
        const int blk_per_exp = N_gu >> 4;
        const int act_mode = st->act_mode;
        for (;;) {
            int c0 = atomic_fetch_add_explicit(&g_db_next_chunk, step, memory_order_relaxed);
            if (c0 >= total_chunks) break;
            int c1 = c0 + step;
            if (c1 > total_chunks) c1 = total_chunks;
            for (int c = c0; c < c1; c++) {
                int ci = c / blk_per_exp;
                int r0 = (c - ci * blk_per_exp) << 4;
                int cnt = st->e_cnt[ci];
                const uint32_t *ep = st->e_ptr[ci];
#if defined(__x86_64__)
                if (g_db_has_avx512) {
                    const int8_t *xqp[8]; const float *xdp[8]; const int32_t *xbp[8];
                    int8_t *mqp[8]; float *mdp[8]; int32_t *mbp[8];
                    for (int t = 0; t < cnt; t++) {
                        int tok = st->e_tok[ci][t];
                        xqp[t] = st->xq[tok]; xdp[t] = st->xd16[tok]; xbp[t] = st->xbias[tok];
                        mqp[t] = st->mq[ci][t]; mdp[t] = st->md16[ci][t]; mbp[t] = st->mbias[ci][t];
                    }
                    lg_db_gate_up_blk16_avx512(ep, ep + st->up_off, n_sb, r0, cnt,
                                               xqp, xdp, xbp, st->e_sg[ci], st->e_su[ci], act_mode,
                                               mqp, mdp, mbp);
                } else
#endif
                {
                    float tg[8][16], tu[8][16];
                    float sg_arr[8], su_arr[8];
                    float *yg[8], *yu[8];
                    const float *xp[8];
                    for (int t = 0; t < cnt; t++) {
                        xp[t] = st->x_host + st->e_tok[ci][t] * st->K;
                        sg_arr[t] = st->e_sg[ci]; su_arr[t] = st->e_su[ci];
                        yg[t] = tg[t] - r0; yu[t] = tu[t] - r0;
                    }
                    lg_db_nvfp4_rows_scalar(ep, n_sb, r0, r0 + 16, cnt, xp, sg_arr, yg);
                    lg_db_nvfp4_rows_scalar(ep + st->up_off, n_sb, r0, r0 + 16, cnt, xp, su_arr, yu);
                    for (int t = 0; t < cnt; t++) {
                        float *dst_f = st->mid_f32[ci][t];
                        for (int dr = 0; dr < 16; dr++) dst_f[r0 + dr] = lg_db_act(tg[t][dr], tu[t][dr], act_mode);
                    }
                }
            }
        }
    } else if (st->phase == 1) {
        // Phase 1: Down projection in 16-row (64B cache-line-aligned -> ZERO false sharing!) dynamic chunks!
        const int K = st->K;
        const int n_sb = st->N_gu >> 6;
        const int blk_per_exp = K >> 4;
        for (;;) {
            int c0 = atomic_fetch_add_explicit(&g_db_next_chunk, step, memory_order_relaxed);
            if (c0 >= total_chunks) break;
            int c1 = c0 + step;
            if (c1 > total_chunks) c1 = total_chunks;
            for (int c = c0; c < c1; ) {
                int ci = c / blk_per_exp;
                int b_in = c - ci * blk_per_exp;
                int b_end = blk_per_exp;
                if (ci * blk_per_exp + b_end > c1) b_end = c1 - ci * blk_per_exp;
                int r0 = b_in << 4;
                int r1 = b_end << 4;
                int cnt = st->e_cnt[ci];
                const uint32_t *ep = st->e_ptr[ci] + st->dn_off;
                float sd = st->e_sd[ci];
                float sc_arr[8];
                float *yo[8];
                for (int t = 0; t < cnt; t++) {
                    sc_arr[t] = sd * st->e_tw[ci][t];
                    yo[t] = st->cpu_out + st->e_ts[ci][t] * K;
                }
#if defined(__x86_64__)
                if (g_db_has_avx512) {
                    const int8_t *mqp[8]; const float *mdp[8]; const int32_t *mbp[8];
                    for (int t = 0; t < cnt; t++) {
                        mqp[t] = st->mq[ci][t]; mdp[t] = st->md16[ci][t]; mbp[t] = st->mbias[ci][t];
                    }
                    lg_db_nvfp4_rows_avx512(ep, n_sb, r0, r1, cnt, mqp, mdp, mbp, sc_arr, yo);
                } else
#endif
                {
                    const float *mp[8];
                    for (int t = 0; t < cnt; t++) mp[t] = st->mid_f32[ci][t];
                    lg_db_nvfp4_rows_scalar(ep, n_sb, r0, r1, cnt, mp, sc_arr, yo);
                }
                c = ci * blk_per_exp + b_end;
            }
        }
    } else if (st->phase == 2) {
        // Phase 2: Parallel 8-core DDR5 memcpy of evicted blobs from exp_mmap -> pinned host slots!
        const int slices = st->cp_slices;
        const int64_t bsz = st->cp_blob_bytes;
        const int64_t ssz = (bsz + slices - 1) / slices;
        for (;;) {
            int c0 = atomic_fetch_add_explicit(&g_db_next_chunk, step, memory_order_relaxed);
            if (c0 >= total_chunks) break;
            int c1 = c0 + step;
            if (c1 > total_chunks) c1 = total_chunks;
            for (int c = c0; c < c1; c++) {
                int bi = c / slices;
                int si = c - bi * slices;
                int64_t o0 = (int64_t)si * ssz;
                int64_t len = bsz - o0;
                if (len <= 0) continue;
                if (len > ssz) len = ssz;
                uint8_t *dst_base = (st->cp_dst_b[bi] == 4 ? st->cp_exp4 : st->cp_exp5) + (size_t)st->cp_dst_s[bi] * (size_t)bsz;
                const uint8_t *src_base = st->cp_mmap + st->cp_src_off[bi];
                memcpy(dst_base + o0, src_base + o0, (size_t)len);
            }
        }
    }
}

static void *lg_db_worker_main(void *arg) {
    int tid = *(int *)arg;
    uint64_t seen = 0;
    for (;;) {
        uint64_t cur = atomic_load_explicit(&g_db_gen, memory_order_acquire);
        if (cur == seen) {
            if (atomic_load_explicit(&g_db_spinning, memory_order_relaxed)) {
                lg_db_pause();
                continue;
            }
            pthread_mutex_lock(&g_db_mu);
            atomic_fetch_add_explicit(&g_db_sleepers, 1, memory_order_relaxed);
            while ((cur = atomic_load_explicit(&g_db_gen, memory_order_acquire)) == seen &&
                   !atomic_load_explicit(&g_db_spinning, memory_order_acquire) &&
                   !atomic_load_explicit(&g_db_stop, memory_order_relaxed)) {
                pthread_cond_wait(&g_db_cv, &g_db_mu);
            }
            atomic_fetch_sub_explicit(&g_db_sleepers, 1, memory_order_relaxed);
            pthread_mutex_unlock(&g_db_mu);
            if (atomic_load_explicit(&g_db_stop, memory_order_relaxed)) break;
            if (cur == seen) continue;
        }
        seen = cur;
        if (atomic_load_explicit(&g_db_stop, memory_order_relaxed)) break;
        lg_db_run_slice(tid, &g_db_st);
        atomic_fetch_add_explicit(&g_db_done, 1, memory_order_release);
    }
    return NULL;
}

static void lg_db_pool_init(void) {
    lg_db_init_lut();
    if (g_db_n_workers > 0) return;
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    // Use physical cores minus 1-2 headroom so spinning workers never starve the CUDA driver thread!
    int nw = (ncpu == 16) ? 6 : ((ncpu > 16) ? (int)(ncpu / 2 - 1) : (int)(ncpu > 1 ? ncpu - 1 : 1));
    const char *env = getenv("LG_CPU_THREADS");
    if (env && env[0]) {
        int v = atoi(env);
        if (v >= 1 && v <= LG_DB_MAX_WORKERS) nw = v;
    }
    if (nw > LG_DB_MAX_WORKERS) nw = LG_DB_MAX_WORKERS;
    g_db_n_workers = nw;
    for (int t = 1; t < nw; t++) {
        g_db_tids[t] = t;
        pthread_create(&g_db_threads[t], NULL, lg_db_worker_main, &g_db_tids[t]);
    }
}

static inline void lg_db_dispatch_phase(int phase, int total_chunks, int step) {
    int nw = g_db_st.nw;
    g_db_st.phase = phase;
    g_db_st.total_chunks = total_chunks;
    g_db_st.chunk_step = step;
    atomic_store_explicit(&g_db_next_chunk, 0, memory_order_relaxed);
    if (nw > 1) {
        atomic_store_explicit(&g_db_done, 0, memory_order_relaxed);
        atomic_fetch_add_explicit(&g_db_gen, 1, memory_order_release);
    }
    lg_db_run_slice(0, &g_db_st);
    if (nw > 1) {
        while (atomic_load_explicit(&g_db_done, memory_order_acquire) < nw - 1) {
            lg_db_pause();
        }
    }
}

// Serve all L layers of one B=8 CUDA Graph verify step via the GPU-to-CPU doorbell ring!
// Main thread calls vk_cmd_submit_async() BEFORE calling this, then vk_cmd_wait() AFTER!
static int64_t goose_db_serve_step(
    int64_t L, int64_t step_seq_i,
    int64_t K, int64_t N_gu, int64_t blob_u32, int64_t up_off, int64_t dn_off, int64_t tail_off, int64_t act_mode,
    int64_t ptr_ctrl, int64_t ptr_plan_u32, int64_t ptr_plan_w,
    int64_t ptr_x_host, int64_t ptr_cpu_out, int64_t ptr_exp4, int64_t ptr_exp5
) {
    lg_db_pool_init();
    _Atomic uint32_t *ctrl = (_Atomic uint32_t *)(uintptr_t)ptr_ctrl;
    const uint32_t *plan_u32 = (const uint32_t *)(uintptr_t)ptr_plan_u32;
    const float    *plan_w   = (const float *)(uintptr_t)ptr_plan_w;
    const float    *x_host   = (const float *)(uintptr_t)ptr_x_host;
    float          *cpu_out  = (float *)(uintptr_t)ptr_cpu_out;
    const uint32_t *exp4     = (const uint32_t *)(uintptr_t)ptr_exp4;
    const uint32_t *exp5     = (const uint32_t *)(uintptr_t)ptr_exp5;
    uint32_t seq = (uint32_t)step_seq_i;

    atomic_store_explicit(&g_db_spinning, 1, memory_order_release);
    if (atomic_load_explicit(&g_db_sleepers, memory_order_acquire) > 0) {
        pthread_mutex_lock(&g_db_mu);
        pthread_cond_broadcast(&g_db_cv);
        pthread_mutex_unlock(&g_db_mu);
    }

    g_db_st.K = (int32_t)K;
    g_db_st.N_gu = (int32_t)N_gu;
    g_db_st.blob_u32 = (int32_t)blob_u32;
    g_db_st.up_off = (int32_t)up_off;
    g_db_st.dn_off = (int32_t)dn_off;
    g_db_st.tail_off = (int32_t)tail_off;
    g_db_st.act_mode = (int32_t)act_mode;
    g_db_st.nw = g_db_n_workers;
    g_db_st.exp4 = exp4;
    g_db_st.exp5 = exp5;
    g_db_st.x_host = x_host;
    g_db_st.plan_u32 = plan_u32;
    g_db_st.plan_w = plan_w;
    g_db_st.cpu_out = cpu_out;

    uint64_t wait_ns = 0, work_ns = 0;
    int64_t total_exps = 0, total_toks = 0;
    const uint64_t step_t0 = lg_db_now_ns();

    for (int64_t l = 0; l < L; l++) {
        _Atomic uint32_t *req_p  = ctrl + l * 32 + 0;
        _Atomic uint32_t *nc_p   = ctrl + l * 32 + 1;
        _Atomic uint32_t *done_p = ctrl + l * 32 + 16;

        uint64_t tw0 = lg_db_now_ns();
        uint64_t spins = 0;
        while (atomic_load_explicit(req_p, memory_order_acquire) != seq) {
            lg_db_pause();
            if ((++spins & 0xFFFFFu) == 0) {
                if (lg_db_now_ns() - step_t0 > 10000000000ULL) {
                    atomic_store_explicit(&g_db_spinning, 0, memory_order_release);
                    fprintf(stderr, "llama.goose [doorbell]: timeout waiting for GPU layer %lld seq %u\n", (long long)l, seq);
                    return -1;
                }
            }
        }
        uint64_t tw1 = lg_db_now_ns();
        wait_ns += (tw1 - tw0);

        uint32_t n_cold = atomic_load_explicit(nc_p, memory_order_relaxed);
        if (n_cold > 0) {
            if (n_cold > LG_DB_MAX_COLD) n_cold = LG_DB_MAX_COLD;
            g_db_st.n_cold = (int32_t)n_cold;
            total_exps += (int64_t)n_cold;

            uint32_t tok_mask = 0;
            for (uint32_t ci = 0; ci < n_cold; ci++) {
                uint32_t meta = plan_u32[ci];
                uint32_t bank = meta >> 24;
                uint32_t lslot = (meta >> 8) & 0xFFFFu;
                uint32_t cnt = meta & 0xFFu;
                if (cnt > 8) cnt = 8;
                const uint32_t *ep = ((bank == 4) ? exp4 : exp5) + (size_t)lslot * (size_t)blob_u32;
                g_db_st.e_ptr[ci] = ep;
                g_db_st.e_cnt[ci] = (int32_t)cnt;
                g_db_st.e_sg[ci] = lg_db_u32_f32(ep[tail_off + 0]);
                g_db_st.e_su[ci] = lg_db_u32_f32(ep[tail_off + 1]);
                g_db_st.e_sd[ci] = lg_db_u32_f32(ep[tail_off + 2]);
                total_toks += (int64_t)cnt;
                for (uint32_t j = 0; j < cnt; j++) {
                    uint32_t ts = plan_u32[64 + ci * 8 + j];
                    uint32_t tok = ts >> 3;
                    g_db_st.e_ts[ci][j] = (int32_t)ts;
                    g_db_st.e_tok[ci][j] = (int32_t)tok;
                    g_db_st.e_tw[ci][j] = plan_w[ci * 8 + j];
                    tok_mask |= (1u << tok);
                }
            }
#if defined(__x86_64__)
            if (g_db_has_avx512) {
                for (int tok = 0; tok < 8; tok++) {
                    if (tok_mask & (1u << tok)) {
                        lg_db_quant_vec_avx512(x_host + tok * K, (int)K, g_db_st.xq[tok], g_db_st.xd16[tok], g_db_st.xbias[tok]);
                    }
                }
            }
#endif
            int gu_chunks = (int)n_cold * ((int)N_gu >> 4);
            int gu_step   = (gu_chunks >= g_db_st.nw * 4) ? 2 : 1;
            lg_db_dispatch_phase(0, gu_chunks, gu_step);

            int dn_chunks = (int)n_cold * ((int)K >> 4);
            int dn_step   = (dn_chunks >= g_db_st.nw * 8) ? 4 : 2;
            lg_db_dispatch_phase(1, dn_chunks, dn_step);

            atomic_store_explicit(done_p, seq, memory_order_release);
            work_ns += (lg_db_now_ns() - tw1);
        }
    }

    atomic_store_explicit(&g_db_spinning, 0, memory_order_release);
    g_db_last_wait_ms = (double)wait_ns / 1.0e6;
    g_db_last_work_ms = (double)work_ns / 1.0e6;
    g_db_last_cold_exps = total_exps;
    g_db_last_cold_toks = total_toks;
    return total_exps;
}

static double goose_db_last_wait_ms(void) { return g_db_last_wait_ms; }
static double goose_db_last_work_ms(void) { return g_db_last_work_ms; }
static int64_t goose_db_last_cold_toks(void) { return g_db_last_cold_toks; }

static int64_t goose_db_copy_evicted(
    int64_t ptr_exp_mmap, int64_t ptr_exp4, int64_t ptr_exp5,
    sl_u32 dst_banks, sl_u32 dst_slots, sl_i64 src_offs,
    int64_t n, int64_t blob_bytes
) {
    if (n <= 0 || blob_bytes <= 0 || !ptr_exp_mmap || !ptr_exp4) return -1;
    if (n > dst_banks.len || n > dst_slots.len || n > src_offs.len) return -1;
    lg_db_pool_init();
    atomic_store_explicit(&g_db_spinning, 1, memory_order_release);
    if (atomic_load_explicit(&g_db_sleepers, memory_order_acquire) > 0) {
        pthread_mutex_lock(&g_db_mu);
        pthread_cond_broadcast(&g_db_cv);
        pthread_mutex_unlock(&g_db_mu);
    }
    g_db_st.nw = g_db_n_workers;
    g_db_st.cp_mmap = (const uint8_t *)(uintptr_t)ptr_exp_mmap;
    g_db_st.cp_exp4 = (uint8_t *)(uintptr_t)ptr_exp4;
    g_db_st.cp_exp5 = (uint8_t *)(uintptr_t)ptr_exp5;
    g_db_st.cp_dst_b = (const uint32_t *)dst_banks.data;
    g_db_st.cp_dst_s = (const uint32_t *)dst_slots.data;
    g_db_st.cp_src_off = (const int64_t *)src_offs.data;
    g_db_st.cp_blob_bytes = blob_bytes;
    g_db_st.cp_n = (int32_t)n;
    g_db_st.cp_slices = (n >= 16) ? 4 : 8;
    lg_db_dispatch_phase(2, (int)n * g_db_st.cp_slices, 1);
    atomic_store_explicit(&g_db_spinning, 0, memory_order_release);
    return 0;
}

static int64_t goose_db_is_supported(void) { return 1; }

#else
static int64_t goose_db_copy_evicted(
    int64_t ptr_exp_mmap, int64_t ptr_exp4, int64_t ptr_exp5,
    sl_u32 dst_banks, sl_u32 dst_slots, sl_i64 src_offs,
    int64_t n, int64_t blob_bytes
) {
    (void)ptr_exp_mmap; (void)ptr_exp4; (void)ptr_exp5;
    (void)dst_banks; (void)dst_slots; (void)src_offs; (void)n; (void)blob_bytes;
    return -1;
}
static int64_t goose_db_serve_step(
    int64_t L, int64_t step_seq_i,
    int64_t K, int64_t N_gu, int64_t blob_u32, int64_t up_off, int64_t dn_off, int64_t tail_off, int64_t act_mode,
    int64_t ptr_ctrl, int64_t ptr_plan_u32, int64_t ptr_plan_w,
    int64_t ptr_x_host, int64_t ptr_cpu_out, int64_t ptr_exp4, int64_t ptr_exp5
) {
    (void)L; (void)step_seq_i; (void)K; (void)N_gu; (void)blob_u32; (void)up_off; (void)dn_off; (void)tail_off; (void)act_mode;
    (void)ptr_ctrl; (void)ptr_plan_u32; (void)ptr_plan_w; (void)ptr_x_host; (void)ptr_cpu_out; (void)ptr_exp4; (void)ptr_exp5;
    return -1;
}
static double goose_db_last_wait_ms(void) { return 0.0; }
static double goose_db_last_work_ms(void) { return 0.0; }
static int64_t goose_db_last_cold_toks(void) { return 0; }
static int64_t goose_db_is_supported(void) { return 0; }
#endif

#endif
