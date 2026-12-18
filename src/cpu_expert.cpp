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
