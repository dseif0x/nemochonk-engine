// Routed experts on the CPU, computed directly on the MXFP4 blocks (AVX-512).
//
// MXFP4 block (17 bytes, 32 weights): e (E8M0 scale), then 16 bytes of nibbles;
// byte j holds weight j (low nibble) and weight j+16 (high nibble).
// weight = kvalues[nibble] * 2^(e-128), kvalues = doubled E2M1 values.
#include "cpu_expert.hpp"

#include <immintrin.h>
#include <chrono>
#include <cmath>
#include <cstring>

namespace nc {

namespace {

inline float e8m0_half(uint8_t e) {
    uint32_t bits = e < 2 ? (0x00200000u << e) : ((uint32_t) (e - 1) << 23);
    float f; memcpy(&f, &bits, 4); return f;
}

} // namespace

void mxfp4_matvec(const uint8_t * W, int r0, int r1, int nblk, const float * x, float * y) {
    const __m128i lut  = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask = _mm_set1_epi8(0x0f);
    for (int r = r0; r < r1; ++r) {
        const uint8_t * p = W + (size_t) r * nblk * 17;
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        for (int b = 0; b < nblk; ++b, p += 17) {
            const __m128i qs = _mm_loadu_si128((const __m128i *) (p + 1));
            const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(qs, mask));
            const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qs, 4), mask));
            const __m512  d  = _mm512_set1_ps(e8m0_half(p[0]));
            const __m512  wl = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo)), d);
            const __m512  wh = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi)), d);
            acc0 = _mm512_fmadd_ps(wl, _mm512_loadu_ps(x + b * 32), acc0);
            acc1 = _mm512_fmadd_ps(wh, _mm512_loadu_ps(x + b * 32 + 16), acc1);
        }
        y[r] = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    }
}

void mxfp4_transpose(const uint8_t * W, int rows, int cols, uint8_t * dst) {
    const int G = cols / 32, hb = rows / 2;
    uint8_t * exps = dst;
    uint8_t * nibs = dst + (size_t) G * rows;
    memset(nibs, 0, (size_t) cols * hb);
    for (int r = 0; r < rows; ++r) {
        const uint8_t * p = W + (size_t) r * G * 17;
        const int sh = (r & 1) * 4;
        for (int g = 0; g < G; ++g, p += 17) {
            exps[(size_t) g * rows + r] = p[0];
            uint8_t * col = nibs + (size_t) g * 32 * hb + (r >> 1);
            for (int m = 0; m < 16; ++m) {
                col[(size_t) m * hb] |= (uint8_t) ((p[1 + m] & 15) << sh);
                col[(size_t) (m + 16) * hb] |= (uint8_t) ((p[1 + m] >> 4) << sh);
            }
        }
    }
}

void mxfp4_down_sparse(const uint8_t * T, int rows, int cols, const float * h, int j0, int j1, float * out) {
    // Accumulators stay in the order the nibbles decode to: per 128 rows, the 64 even rows and
    // then the 64 odd ones. A group of 32 columns shares its scales, applied once per group.
    enum { MAXR = 2048 };
    if (rows > MAXR || (rows & 127)) return;
    const int G = cols / 32, hb = rows / 2, nq = rows / 128, nv = rows / 16;
    const uint8_t * exps = T;
    const uint8_t * nibs = T + (size_t) G * rows;
    const __m512i lut  = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12));
    const __m512i mask = _mm512_set1_epi8(0x0f);
    alignas(64) float acc[MAXR], tot[MAXR];
    for (int i = 0; i < nv; ++i) _mm512_store_ps(tot + i * 16, _mm512_setzero_ps());
    for (int g = j0 / 32; g < j1 / 32; ++g) {
        const float * hg = h + g * 32;
        const __mmask16 m0 = _mm512_cmp_ps_mask(_mm512_loadu_ps(hg), _mm512_setzero_ps(), _CMP_NEQ_OQ);
        const __mmask16 m1 = _mm512_cmp_ps_mask(_mm512_loadu_ps(hg + 16), _mm512_setzero_ps(), _CMP_NEQ_OQ);
        uint32_t act = (uint32_t) m0 | ((uint32_t) m1 << 16);
        if (!act) continue;
        bool first = true;
        while (act) {
            const int j = g * 32 + __builtin_ctz(act);
            act &= act - 1;
            const __m512 hj = _mm512_set1_ps(h[j]);
            const uint8_t * col = nibs + (size_t) j * hb;
            for (int q = 0; q < nq; ++q) {
                const __m512i v  = _mm512_loadu_si512(col + q * 64);
                const __m512i lo = _mm512_shuffle_epi8(lut, _mm512_and_si512(v, mask));
                const __m512i hi = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(v, 4), mask));
                float * a = acc + q * 128;
                for (int k = 0; k < 4; ++k) {
                    const __m512 wl = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(lo, k)));
                    const __m512 wh = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(hi, k)));
                    if (first) {
                        _mm512_store_ps(a + k * 16, _mm512_mul_ps(wl, hj));
                        _mm512_store_ps(a + 64 + k * 16, _mm512_mul_ps(wh, hj));
                    } else {
                        _mm512_store_ps(a + k * 16, _mm512_fmadd_ps(wl, hj, _mm512_load_ps(a + k * 16)));
                        _mm512_store_ps(a + 64 + k * 16, _mm512_fmadd_ps(wh, hj, _mm512_load_ps(a + 64 + k * 16)));
                    }
                }
            }
            first = false;
        }
        // tot += acc * 2^(e - 128); the scales of rows 128q .. 128q+127: even bytes, then odd bytes
        const uint8_t * eg = exps + (size_t) g * rows;
        for (int q = 0; q < nq; ++q) {
            for (int half = 0; half < 2; ++half) {
                const __m512i e16 = _mm512_loadu_si512(eg + q * 128 + half * 64);       // 64 scales: 32 even, 32 odd rows
                const __m256i ev = _mm512_cvtepi16_epi8(e16);                           // even rows
                const __m256i od = _mm512_cvtepi16_epi8(_mm512_srli_epi16(e16, 8));     // odd rows
                for (int part = 0; part < 2; ++part) {
                    const __m256i src = part ? od : ev;
                    for (int k = 0; k < 2; ++k) {
                        const __m512i e = _mm512_cvtepu8_epi32(_mm256_extracti128_si256(src, k));
                        const __mmask16 small = _mm512_cmplt_epu32_mask(e, _mm512_set1_epi32(2));
                        const __m512i big = _mm512_slli_epi32(_mm512_sub_epi32(e, _mm512_set1_epi32(1)), 23);
                        const __m512i tiny = _mm512_sllv_epi32(_mm512_set1_epi32(0x00200000), e);
                        const __m512 sc = _mm512_castsi512_ps(_mm512_mask_blend_epi32(small, big, tiny));
                        float * a = acc + q * 128 + part * 64 + half * 32 + k * 16;
                        float * t = tot + q * 128 + part * 64 + half * 32 + k * 16;
                        _mm512_store_ps(t, _mm512_fmadd_ps(_mm512_load_ps(a), sc, _mm512_load_ps(t)));
                    }
                }
            }
        }
    }
    for (int q = 0; q < nq; ++q)
        for (int m = 0; m < 64; ++m) {
            out[q * 128 + 2 * m] += tot[q * 128 + m];
            out[q * 128 + 2 * m + 1] += tot[q * 128 + 64 + m];
        }
}

namespace {

template <int T>
void matvec_multi_t(const uint8_t * W, int r0, int r1, int nblk, const float * const * x, float * const * y) {
    const __m128i lut  = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask = _mm_set1_epi8(0x0f);
    for (int r = r0; r < r1; ++r) {
        const uint8_t * p = W + (size_t) r * nblk * 17;
        __m512 acc0[T], acc1[T];
        for (int j = 0; j < T; ++j) { acc0[j] = _mm512_setzero_ps(); acc1[j] = _mm512_setzero_ps(); }
        for (int b = 0; b < nblk; ++b, p += 17) {
            const __m128i qs = _mm_loadu_si128((const __m128i *) (p + 1));
            const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(qs, mask));
            const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(qs, 4), mask));
            const __m512  d  = _mm512_set1_ps(e8m0_half(p[0]));
            const __m512  wl = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo)), d);
            const __m512  wh = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi)), d);
            for (int j = 0; j < T; ++j) {
                acc0[j] = _mm512_fmadd_ps(wl, _mm512_loadu_ps(x[j] + b * 32), acc0[j]);
                acc1[j] = _mm512_fmadd_ps(wh, _mm512_loadu_ps(x[j] + b * 32 + 16), acc1[j]);
            }
        }
        for (int j = 0; j < T; ++j) y[j][r] = _mm512_reduce_add_ps(_mm512_add_ps(acc0[j], acc1[j]));
    }
}

} // namespace

void mxfp4_matvec_multi(const uint8_t * W, int r0, int r1, int nblk, const float * const * x, int n, float * const * y) {
    switch (n) {
        case 1: mxfp4_matvec(W, r0, r1, nblk, x[0], y[0]); break;
        case 2: matvec_multi_t<2>(W, r0, r1, nblk, x, y); break;
        case 3: matvec_multi_t<3>(W, r0, r1, nblk, x, y); break;
        case 4: matvec_multi_t<4>(W, r0, r1, nblk, x, y); break;
        case 5: matvec_multi_t<5>(W, r0, r1, nblk, x, y); break;
        case 6: matvec_multi_t<6>(W, r0, r1, nblk, x, y); break;
        case 7: matvec_multi_t<7>(W, r0, r1, nblk, x, y); break;
        case 8: matvec_multi_t<8>(W, r0, r1, nblk, x, y); break;
        default: break;
    }
}

namespace {

// exp for 16 floats (Cephes expf: about 1 ulp)
inline __m512 exp512(__m512 x) {
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.0f)), _mm512_set1_ps(88.0f));
    const __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x = _mm512_fnmadd_ps(fx, _mm512_set1_ps(0.693359375f), x);
    x = _mm512_fnmadd_ps(fx, _mm512_set1_ps(-2.12194440e-4f), x);
    const __m512 z = _mm512_mul_ps(x, x);
    __m512 y = _mm512_set1_ps(1.9875691500e-4f);
    y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(1.3981999507e-3f));
    y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(8.3334519073e-3f));
    y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(4.1665795894e-2f));
    y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(1.6666665459e-1f));
    y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(5.0000001201e-1f));
    y = _mm512_add_ps(_mm512_fmadd_ps(y, z, x), _mm512_set1_ps(1.0f));
    return _mm512_scalef_ps(y, fx);
}
inline double sum16(__m512 v) {
    return _mm512_reduce_add_pd(_mm512_add_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(v)), _mm512_cvtps_pd(_mm512_extractf32x8_ps(v, 1))));
}
inline __mmask16 tail_mask(int n) { return (__mmask16) ((1u << n) - 1); }

} // namespace

float vec_max(const float * x, int n) {
    __m512 m = _mm512_set1_ps(-INFINITY);
    int i = 0;
    for (; i + 16 <= n; i += 16) m = _mm512_max_ps(m, _mm512_loadu_ps(x + i));
    if (i < n) m = _mm512_mask_max_ps(m, tail_mask(n - i), m, _mm512_maskz_loadu_ps(tail_mask(n - i), x + i));
    return _mm512_reduce_max_ps(m);
}

int vec_argmax(const float * x, int n) {
    const __m512 m = _mm512_set1_ps(vec_max(x, n));
    for (int i = 0; i < n; i += 16) {
        const __mmask16 lm = i + 16 <= n ? (__mmask16) 0xffff : tail_mask(n - i);
        const __mmask16 e = _mm512_mask_cmp_ps_mask(lm, _mm512_maskz_loadu_ps(lm, x + i), m, _CMP_EQ_OQ);
        if (e) return i + __builtin_ctz(e);
    }
    return 0;
}

int vec_select_ge(const float * x, int n, float floor, float * vals, int32_t * ids) {
    const __m512 f = _mm512_set1_ps(floor);
    __m512i idx = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const __m512i step = _mm512_set1_epi32(16);
    int cnt = 0;
    for (int i = 0; i < n; i += 16, idx = _mm512_add_epi32(idx, step)) {
        const __mmask16 lm = i + 16 <= n ? (__mmask16) 0xffff : tail_mask(n - i);
        const __m512 v = _mm512_maskz_loadu_ps(lm, x + i);
        const __mmask16 m = _mm512_mask_cmp_ps_mask(lm, v, f, _CMP_GE_OQ);
        // (compress in the register and store all 16: a compressing store is slow on Zen)
        _mm512_storeu_ps(vals + cnt, _mm512_maskz_compress_ps(m, v));
        _mm512_storeu_si512(ids + cnt, _mm512_maskz_compress_epi32(m, idx));
        cnt += __builtin_popcount(m);
    }
    return cnt;
}

double vec_exp_scaled(float * vals, int n, float mx, float inv_t) {
    const __m512 vm = _mm512_set1_ps(mx), vt = _mm512_set1_ps(inv_t);
    __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
    for (int i = 0; i < n; i += 16) {
        const __mmask16 lm = i + 16 <= n ? (__mmask16) 0xffff : tail_mask(n - i);
        const __m512 e = _mm512_maskz_mov_ps(lm, exp512(_mm512_mul_ps(_mm512_sub_ps(_mm512_maskz_loadu_ps(lm, vals + i), vm), vt)));
        _mm512_mask_storeu_ps(vals + i, lm, e);
        s0 = _mm512_add_pd(s0, _mm512_cvtps_pd(_mm512_castps512_ps256(e)));
        s1 = _mm512_add_pd(s1, _mm512_cvtps_pd(_mm512_extractf32x8_ps(e, 1)));
    }
    return _mm512_reduce_add_pd(_mm512_add_pd(s0, s1));
}

int vec_pick(const float * vals, int n, double r) {
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const double b = sum16(_mm512_loadu_ps(vals + i));
        if (r - b <= 0) break;
        r -= b;
    }
    for (; i < n; ++i) { r -= vals[i]; if (r <= 0) return i; }
    return n - 1;
}

void vec_buckets(const float * vals, int n, int * count, double * sum) {
    for (int b = 0; b < 64; ++b) { count[b] = 0; sum[b] = 0; }
    for (int i = 0; i < n; ++i) { const int b = bucket_of(vals[i]); ++count[b]; sum[b] += vals[i]; }
}

float vec_top_prob(const float * lg, int n, int best, float below) {
    const __m512 vb = _mm512_set1_ps(lg[best]), cut = _mm512_set1_ps(lg[best] - below);
    double sum = 0;
    for (int i = 0; i < n; i += 16) {
        const __mmask16 lm = i + 16 <= n ? (__mmask16) 0xffff : tail_mask(n - i);
        const __m512 v = _mm512_maskz_loadu_ps(lm, lg + i);
        const __mmask16 m = _mm512_mask_cmp_ps_mask(lm, v, cut, _CMP_GT_OQ);
        if (m) sum += sum16(_mm512_maskz_mov_ps(m, exp512(_mm512_sub_ps(v, vb))));
    }
    return (float) (1.0 / sum);
}

void relu_sqr_clamp(float * h, int n, float c) {
    for (int i = 0; i < n; ++i) {
        float v = h[i];
        if (c > 0) v = c * tanhf(v / c);
        v = v > 0 ? v : 0;
        h[i] = v * v;
    }
}

ThreadPool::ThreadPool(int n_workers) {
    for (int i = 0; i < n_workers; ++i) threads_.emplace_back([this] { worker(); });
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_.store(true);
    }
    cv_.notify_all();
    for (auto & t : threads_) t.join();
}

void ThreadPool::drain() {
    for (;;) {
        const int i = next_.fetch_add(1, std::memory_order_relaxed);
        if (i >= n_) break;
        fn_(ctx_, i);
    }
}

void ThreadPool::worker() {
    using clock = std::chrono::steady_clock;
    uint64_t seen = 0;
    for (;;) {
        // spin for a while, then sleep
        const auto t0 = clock::now();
        int spins = 0;
        while (gen_.load(std::memory_order_acquire) == seen && !stop_.load(std::memory_order_relaxed)) {
            _mm_pause();
            if ((++spins & 1023) == 0 && clock::now() - t0 > std::chrono::milliseconds(2)) {
                std::unique_lock<std::mutex> lk(mu_);
                sleepers_.fetch_add(1);
                cv_.wait(lk, [&] { return stop_.load() || gen_.load() != seen; });
                sleepers_.fetch_sub(1);
            }
        }
        if (stop_.load()) return;
        seen = gen_.load(std::memory_order_acquire);
        drain();
        active_.fetch_sub(1, std::memory_order_release);
    }
}

void ThreadPool::run(int n, void (*fn)(void *, int), void * ctx) {
    if (n <= 0) return;
    fn_ = fn; ctx_ = ctx; n_ = n;
    next_.store(0);
    active_.store((int) threads_.size());
    {
        // the lock orders the generation bump against a worker about to sleep
        std::lock_guard<std::mutex> lk(mu_);
        gen_.fetch_add(1, std::memory_order_release);
    }
    if (sleepers_.load() > 0) cv_.notify_all();
    drain();
    while (active_.load(std::memory_order_acquire) != 0) _mm_pause();
}

void nt_copy(uint8_t * dst, const uint8_t * src, size_t n) {
    if (((uintptr_t) dst & 63) || (n & 63)) { memcpy(dst, src, n); return; }
    for (size_t i = 0; i < n; i += 64) {
        _mm_prefetch((const char *) src + i + 1024, _MM_HINT_T0);
        _mm512_stream_si512((__m512i *) (dst + i), _mm512_loadu_si512((const void *) (src + i)));
    }
    _mm_sfence();
}

} // namespace nc
