#ifndef LLAMA_GOOSE_CPU_VNNI_H
#define LLAMA_GOOSE_CPU_VNNI_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <math.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_WIN32)
#include <immintrin.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sched.h>

#define LG_VNNI_MAX_THREADS 64
#define LG_VNNI_MAX_GROUPS 512

typedef struct {
    int32_t        kind; // 0 = GEMV, 1 = GQA Attn, 2 = SwiGLU
    const int8_t  *xq;
    const float   *xd;
    const int32_t *xsum;
    const uint32_t *w_q4;
    const float   *w_sc;
    float         *y;
    int64_t        q_off;
    int64_t        s_off;
    int64_t        K;
    int64_t        N;
    int32_t        add_res;
    int32_t        nw;
    // GQA Attention fields (kind == 1)
    const float   *qrot;
    const float   *k_cache;
    const float   *v_cache;
    int64_t        H;
    int64_t        gqa_ratio;
    int64_t        d_h;
    int64_t        cur_len;
    int64_t        kv_dim;
    int64_t        kv_layer_base;
    float          inv_sqrt_d;
    // SwiGLU fields (kind == 2)
    const float   *gu;
    int64_t        H_ff;
} LgVnniJob;

static pthread_t        g_vnni_threads[LG_VNNI_MAX_THREADS];
static int              g_vnni_ids[LG_VNNI_MAX_THREADS];
static int              g_vnni_n_workers = 0;
static _Atomic uint64_t g_vnni_gen = 0;
static _Atomic int32_t  g_vnni_done = 0;
static _Atomic int32_t  g_vnni_stop = 0;
static pthread_mutex_t  g_vnni_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t   g_vnni_cv = PTHREAD_COND_INITIALIZER;
static _Atomic int32_t  g_vnni_sleepers = 0;
static LgVnniJob        g_vnni_job;

static int8_t  g_vnni_xq[LG_VNNI_MAX_GROUPS * 32] __attribute__((aligned(64)));
static float   g_vnni_xd[LG_VNNI_MAX_GROUPS]      __attribute__((aligned(64)));
static int32_t g_vnni_xsum[LG_VNNI_MAX_GROUPS]    __attribute__((aligned(64)));

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")))
static inline float lg_hsum16_ps(__m512 v) {
    return _mm512_reduce_add_ps(v);
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")))
static inline __m512 lg_scale_pair_ps(float s0, float s1) {
    __m256 v0 = _mm256_set1_ps(s0);
    __m256 v1 = _mm256_set1_ps(s1);
    return _mm512_insertf32x8(_mm512_castps256_ps512(v0), v1, 1);
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")))
static inline __m512i lg_unpack2g_u8(const uint32_t *wp, __m256i mask0f) {
    __m256i b = _mm256_loadu_si256((const __m256i *)wp);
    __m256i lo = _mm256_and_si256(b, mask0f);
    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(b, 4), mask0f);
    __m256i g0 = _mm256_permute2x128_si256(lo, hi, 0x20); // [lo0, hi0]
    __m256i g1 = _mm256_permute2x128_si256(lo, hi, 0x31); // [lo1, hi1]
    return _mm512_inserti64x4(_mm512_castsi256_si512(g0), g1, 1);
}

__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni")))
static void lg_vnni_run_slice(int tid, const LgVnniJob *job) {
    int64_t nw = job->nw;
    if (tid >= nw) return;
    int64_t N = job->N;
    int64_t r0 = (N * tid) / nw;
    int64_t r1 = (N * (tid + 1)) / nw;
    int64_t n_grps = job->K >> 5;
    int64_t q_words = job->K >> 3;
    const uint32_t *w_base = job->w_q4 + job->q_off;
    const float *s_base = job->w_sc + job->s_off;
    const int8_t *xq = job->xq;
    const float *xd = job->xd;
    const int32_t *xsum = job->xsum;
    float *y = job->y;
    int add_res = job->add_res;

    const __m128i mask0f_128 = _mm_set1_epi8(0x0F);
    const __m256i mask0f_256 = _mm256_set1_epi8(0x0F);
    const __m256i z256 = _mm256_setzero_si256();
    const __m512i z512 = _mm512_setzero_si512();

    int64_t r = r0;
    for (; r + 3 < r1; r += 4) {
        const uint32_t *w0 = w_base + (r + 0) * q_words;
        const uint32_t *w1 = w_base + (r + 1) * q_words;
        const uint32_t *w2 = w_base + (r + 2) * q_words;
        const uint32_t *w3 = w_base + (r + 3) * q_words;
        const float *s0 = s_base + (r + 0) * n_grps;
        const float *s1 = s_base + (r + 1) * n_grps;
        const float *s2 = s_base + (r + 2) * n_grps;
        const float *s3 = s_base + (r + 3) * n_grps;
        __m512 va0 = _mm512_setzero_ps();
        __m512 va1 = _mm512_setzero_ps();
        __m512 va2 = _mm512_setzero_ps();
        __m512 va3 = _mm512_setzero_ps();
        float bacc0 = add_res ? y[r + 0] : 0.0f;
        float bacc1 = add_res ? y[r + 1] : 0.0f;
        float bacc2 = add_res ? y[r + 2] : 0.0f;
        float bacc3 = add_res ? y[r + 3] : 0.0f;

        int64_t g = 0;
        for (; g + 1 < n_grps; g += 2) {
            __m512i xv = _mm512_load_si512((const __m512i *)(xq + g * 32));
            float xd0 = xd[g], xd1 = xd[g + 1];
            float fb0 = (float)xsum[g] * xd0, fb1 = (float)xsum[g + 1] * xd1;

            float sc0a = s0[g] * xd0, sc0b = s0[g + 1] * xd1;
            va0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, lg_unpack2g_u8(w0 + g * 4, mask0f_256), xv)), lg_scale_pair_ps(sc0a, sc0b), va0);
            bacc0 += s0[g] * fb0 + s0[g + 1] * fb1;

            float sc1a = s1[g] * xd0, sc1b = s1[g + 1] * xd1;
            va1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, lg_unpack2g_u8(w1 + g * 4, mask0f_256), xv)), lg_scale_pair_ps(sc1a, sc1b), va1);
            bacc1 += s1[g] * fb0 + s1[g + 1] * fb1;

            float sc2a = s2[g] * xd0, sc2b = s2[g + 1] * xd1;
            va2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, lg_unpack2g_u8(w2 + g * 4, mask0f_256), xv)), lg_scale_pair_ps(sc2a, sc2b), va2);
            bacc2 += s2[g] * fb0 + s2[g + 1] * fb1;

            float sc3a = s3[g] * xd0, sc3b = s3[g + 1] * xd1;
            va3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, lg_unpack2g_u8(w3 + g * 4, mask0f_256), xv)), lg_scale_pair_ps(sc3a, sc3b), va3);
            bacc3 += s3[g] * fb0 + s3[g + 1] * fb1;
        }
        float acc0 = bacc0 + lg_hsum16_ps(va0);
        float acc1 = bacc1 + lg_hsum16_ps(va1);
        float acc2 = bacc2 + lg_hsum16_ps(va2);
        float acc3 = bacc3 + lg_hsum16_ps(va3);
        if (g < n_grps) {
            __m256i xv = _mm256_load_si256((const __m256i *)(xq + g * 32));
            float xdg = xd[g];
            int32_t bg = xsum[g];
            __m128i b0 = _mm_loadu_si128((const __m128i *)(w0 + g * 4));
            __m256i u0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(b0, 4), mask0f_128), _mm_and_si128(b0, mask0f_128));
            acc0 += (float)(_mm512_reduce_add_epi32(_mm512_castsi256_si512(_mm256_dpbusd_epi32(z256, u0, xv))) + bg) * (s0[g] * xdg);
            __m128i b1 = _mm_loadu_si128((const __m128i *)(w1 + g * 4));
            __m256i u1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(b1, 4), mask0f_128), _mm_and_si128(b1, mask0f_128));
            acc1 += (float)(_mm512_reduce_add_epi32(_mm512_castsi256_si512(_mm256_dpbusd_epi32(z256, u1, xv))) + bg) * (s1[g] * xdg);
            __m128i b2 = _mm_loadu_si128((const __m128i *)(w2 + g * 4));
            __m256i u2 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(b2, 4), mask0f_128), _mm_and_si128(b2, mask0f_128));
            acc2 += (float)(_mm512_reduce_add_epi32(_mm512_castsi256_si512(_mm256_dpbusd_epi32(z256, u2, xv))) + bg) * (s2[g] * xdg);
            __m128i b3 = _mm_loadu_si128((const __m128i *)(w3 + g * 4));
            __m256i u3 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(b3, 4), mask0f_128), _mm_and_si128(b3, mask0f_128));
            acc3 += (float)(_mm512_reduce_add_epi32(_mm512_castsi256_si512(_mm256_dpbusd_epi32(z256, u3, xv))) + bg) * (s3[g] * xdg);
        }
        y[r + 0] = acc0;
        y[r + 1] = acc1;
        y[r + 2] = acc2;
        y[r + 3] = acc3;
    }
    for (; r < r1; r++) {
        const uint32_t *wr = w_base + r * q_words;
        const float *sr = s_base + r * n_grps;
        __m512 va = _mm512_setzero_ps();
        float bacc = add_res ? y[r] : 0.0f;
        int64_t g = 0;
        for (; g + 1 < n_grps; g += 2) {
            __m512i xv = _mm512_load_si512((const __m512i *)(xq + g * 32));
            float xd0 = xd[g], xd1 = xd[g + 1];
            va = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z512, lg_unpack2g_u8(wr + g * 4, mask0f_256), xv)), lg_scale_pair_ps(sr[g] * xd0, sr[g + 1] * xd1), va);
            bacc += sr[g] * ((float)xsum[g] * xd0) + sr[g + 1] * ((float)xsum[g + 1] * xd1);
        }
        float acc = bacc + lg_hsum16_ps(va);
        if (g < n_grps) {
            __m256i xv = _mm256_load_si256((const __m256i *)(xq + g * 32));
            __m128i bw = _mm_loadu_si128((const __m128i *)(wr + g * 4));
            __m256i uw = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(bw, 4), mask0f_128), _mm_and_si128(bw, mask0f_128));
            __m256i p = _mm256_dpbusd_epi32(z256, uw, xv);
            __m128i s = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
            acc += (float)(_mm_cvtsi128_si32(s) + xsum[g]) * (sr[g] * xd[g]);
        }
        y[r] = acc;
    }
}

static void lg_pool_run_slice(int tid, const LgVnniJob *job) {
    if (job->kind == 0) {
        lg_vnni_run_slice(tid, job);
    } else if (job->kind == 1) {
        int64_t nw = job->nw;
        if (tid >= nw) return;
        int64_t H = job->H;
        int64_t h0 = (H * tid) / nw;
        int64_t h1 = (H * (tid + 1)) / nw;
        int64_t d_h = job->d_h;
        int64_t cur_len = job->cur_len;
        int64_t kv_dim = job->kv_dim;
        int64_t gqa_ratio = job->gqa_ratio;
        float inv_sqrt_d = job->inv_sqrt_d;
        float sc_buf[2048];
        for (int64_t h = h0; h < h1; h++) {
            int64_t kvh = h / gqa_ratio;
            const float *q = job->qrot + h * d_h;
            const float *kb0 = job->k_cache + job->kv_layer_base + kvh * d_h;
            const float *vb0 = job->v_cache + job->kv_layer_base + kvh * d_h;
            float mx = -64.0f;
            for (int64_t t = 0; t < cur_len; t++) {
                const float *kt = kb0 + t * kv_dim;
                float dot = 0.0f;
                for (int64_t d = 0; d < d_h; d++) dot += q[d] * kt[d];
                float sc = dot * inv_sqrt_d;
                if (sc < -64.0f) sc = -64.0f;
                if (sc > 64.0f) sc = 64.0f;
                sc_buf[t] = sc;
                if (sc > mx) mx = sc;
            }
            float sum = 0.0f;
            for (int64_t t = 0; t < cur_len; t++) {
                float e = expf(sc_buf[t] - mx);
                sc_buf[t] = e;
                sum += e;
            }
            float inv_s = 1.0f / sum;
            float *out = job->y + h * d_h;
            for (int64_t d = 0; d < d_h; d++) out[d] = 0.0f;
            for (int64_t t = 0; t < cur_len; t++) {
                float wt = sc_buf[t] * inv_s;
                const float *vt = vb0 + t * kv_dim;
                for (int64_t d = 0; d < d_h; d++) out[d] += wt * vt[d];
            }
        }
    } else if (job->kind == 2) {
        int64_t nw = job->nw;
        if (tid >= nw) return;
        int64_t H_ff = job->H_ff;
        int64_t i0 = (H_ff * tid) / nw;
        int64_t i1 = (H_ff * (tid + 1)) / nw;
        const float *gu = job->gu;
        float *y = job->y;
        for (int64_t i = i0; i < i1; i++) {
            float g = gu[i];
            y[i] = (g / (1.0f + expf(-g))) * gu[H_ff + i];
        }
    }
}

static void lg_vnni_ensure_pool(int nw);

static void lg_pool_dispatch(int nw) {
    lg_vnni_ensure_pool(nw);
    g_vnni_job.nw = nw;
    if (nw > 1) {
        atomic_store_explicit(&g_vnni_done, 0, memory_order_relaxed);
        atomic_fetch_add_explicit(&g_vnni_gen, 1, memory_order_release);
        if (atomic_load_explicit(&g_vnni_sleepers, memory_order_acquire) > 0) {
            pthread_mutex_lock(&g_vnni_mu);
            pthread_cond_broadcast(&g_vnni_cv);
            pthread_mutex_unlock(&g_vnni_mu);
        }
    }
    lg_pool_run_slice(0, &g_vnni_job);
    if (nw > 1) {
        while (atomic_load_explicit(&g_vnni_done, memory_order_acquire) < g_vnni_n_workers) {
            _mm_pause();
        }
    }
}

static void *lg_vnni_worker_main(void *arg) {
    int tid = *(int *)arg;
    uint64_t seen = 0;
    for (;;) {
        uint64_t cur = atomic_load_explicit(&g_vnni_gen, memory_order_acquire);
        if (cur == seen) {
            int spin = 0;
            while (cur == seen && spin < 200000) {
                _mm_pause();
                cur = atomic_load_explicit(&g_vnni_gen, memory_order_acquire);
                spin++;
            }
            if (cur == seen) {
                pthread_mutex_lock(&g_vnni_mu);
                atomic_fetch_add_explicit(&g_vnni_sleepers, 1, memory_order_relaxed);
                while ((cur = atomic_load_explicit(&g_vnni_gen, memory_order_acquire)) == seen &&
                       !atomic_load_explicit(&g_vnni_stop, memory_order_acquire)) {
                    pthread_cond_wait(&g_vnni_cv, &g_vnni_mu);
                }
                atomic_fetch_sub_explicit(&g_vnni_sleepers, 1, memory_order_relaxed);
                pthread_mutex_unlock(&g_vnni_mu);
            }
        }
        if (atomic_load_explicit(&g_vnni_stop, memory_order_acquire)) break;
        seen = cur;
        lg_pool_run_slice(tid, &g_vnni_job);
        atomic_fetch_add_explicit(&g_vnni_done, 1, memory_order_release);
    }
    return NULL;
}

static void lg_vnni_ensure_pool(int nw) {
    if (nw < 1) nw = 1;
    if (nw > LG_VNNI_MAX_THREADS) nw = LG_VNNI_MAX_THREADS;
    int need = nw - 1;
    if (need <= g_vnni_n_workers) return;
    for (int i = g_vnni_n_workers; i < need; i++) {
        g_vnni_ids[i] = i + 1;
        pthread_create(&g_vnni_threads[i], NULL, lg_vnni_worker_main, &g_vnni_ids[i]);
    }
    g_vnni_n_workers = need;
}

static int64_t cpu_vnni_available_c(void) {
    return __builtin_cpu_supports("avx512vnni") ? 1 : 0;
}

static int64_t cpu_vnni_gemv_q4_c(
    sl_f32 x_sl, sl_u32 w_q4_sl, sl_f32 w_sc_sl,
    int64_t q_off, int64_t s_off, int64_t K, int64_t N,
    int64_t add_res, sl_f32 y_sl, int64_t n_threads
) {
    const float *x = x_sl.data;
    const uint32_t *w_q4 = w_q4_sl.data;
    const float *w_sc = w_sc_sl.data;
    float *y = y_sl.data;
    int64_t n_grps = K >> 5;
    if (n_grps <= 0 || n_grps > LG_VNNI_MAX_GROUPS) return -1;
    if (x_sl.len < K || y_sl.len < N) return -1;
    for (int64_t g = 0; g < n_grps; g++) {
        const float *xg = x + g * 32;
        float am = 0.0f;
        for (int i = 0; i < 32; i++) {
            float a = fabsf(xg[i]);
            if (a > am) am = a;
        }
        float d = am * (1.0f / 127.0f);
        float inv_d = (am > 1e-12f) ? (127.0f / am) : 0.0f;
        g_vnni_xd[g] = d;
        int32_t sum = 0;
        int8_t *dst_lo = g_vnni_xq + g * 32;
        int8_t *dst_hi = dst_lo + 16;
        for (int i = 0; i < 16; i++) {
            int q0 = (int)lrintf(xg[2 * i] * inv_d);
            if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
            int q1 = (int)lrintf(xg[2 * i + 1] * inv_d);
            if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
            dst_lo[i] = (int8_t)q0;
            dst_hi[i] = (int8_t)q1;
            sum += q0 + q1;
        }
        g_vnni_xsum[g] = -8 * sum;
    }

    int nw = (int)n_threads;
    if (nw < 1) nw = 1;
    if (nw > LG_VNNI_MAX_THREADS) nw = LG_VNNI_MAX_THREADS;
    if (N < nw * 8) nw = (int)((N + 7) / 8);
    if (nw < 1) nw = 1;

    g_vnni_job.kind = 0;
    g_vnni_job.xq = g_vnni_xq;
    g_vnni_job.xd = g_vnni_xd;
    g_vnni_job.xsum = g_vnni_xsum;
    g_vnni_job.w_q4 = w_q4;
    g_vnni_job.w_sc = w_sc;
    g_vnni_job.y = y;
    g_vnni_job.q_off = q_off;
    g_vnni_job.s_off = s_off;
    g_vnni_job.K = K;
    g_vnni_job.N = N;
    g_vnni_job.add_res = (int32_t)add_res;
    lg_pool_dispatch(nw);
    return 0;
}

static void cpu_vnni_gqa_attn_c(
    sl_f32 qrot, sl_f32 k_cache, sl_f32 v_cache, sl_f32 att,
    int64_t H, int64_t gqa_ratio, int64_t d_h, int64_t cur_len,
    int64_t kv_dim, int64_t kv_layer_base, float inv_sqrt_d, int64_t n_threads
) {
    int nw = (int)n_threads;
    if (nw > (int)H) nw = (int)H;
    if (nw < 1) nw = 1;
    g_vnni_job.kind = 1;
    g_vnni_job.qrot = qrot.data;
    g_vnni_job.k_cache = k_cache.data;
    g_vnni_job.v_cache = v_cache.data;
    g_vnni_job.y = att.data;
    g_vnni_job.H = H;
    g_vnni_job.gqa_ratio = gqa_ratio;
    g_vnni_job.d_h = d_h;
    g_vnni_job.cur_len = cur_len;
    g_vnni_job.kv_dim = kv_dim;
    g_vnni_job.kv_layer_base = kv_layer_base;
    g_vnni_job.inv_sqrt_d = inv_sqrt_d;
    lg_pool_dispatch(nw);
}

static void cpu_vnni_swiglu_c(sl_f32 gu, sl_f32 h_act, int64_t H_ff, int64_t n_threads) {
    int nw = (int)n_threads;
    if (nw < 1) nw = 1;
    g_vnni_job.kind = 2;
    g_vnni_job.gu = gu.data;
    g_vnni_job.y = h_act.data;
    g_vnni_job.H_ff = H_ff;
    lg_pool_dispatch(nw);
}

#else
static int64_t cpu_vnni_available_c(void) { return 0; }
static int64_t cpu_vnni_gemv_q4_c(
    sl_f32 x, sl_u32 w_q4, sl_f32 w_sc,
    int64_t q_off, int64_t s_off, int64_t K, int64_t N,
    int64_t add_res, sl_f32 y, int64_t n_threads
) {
    (void)x; (void)w_q4; (void)w_sc; (void)q_off; (void)s_off;
    (void)K; (void)N; (void)add_res; (void)y; (void)n_threads;
    return -1;
}
static void cpu_vnni_gqa_attn_c(
    sl_f32 qrot, sl_f32 k_cache, sl_f32 v_cache, sl_f32 att,
    int64_t H, int64_t gqa_ratio, int64_t d_h, int64_t cur_len,
    int64_t kv_dim, int64_t kv_layer_base, float inv_sqrt_d, int64_t n_threads
) {
    (void)qrot; (void)k_cache; (void)v_cache; (void)att;
    (void)H; (void)gqa_ratio; (void)d_h; (void)cur_len;
    (void)kv_dim; (void)kv_layer_base; (void)inv_sqrt_d; (void)n_threads;
}
static void cpu_vnni_swiglu_c(sl_f32 gu, sl_f32 h_act, int64_t H_ff, int64_t n_threads) {
    (void)gu; (void)h_act; (void)H_ff; (void)n_threads;
}
#endif

#endif
