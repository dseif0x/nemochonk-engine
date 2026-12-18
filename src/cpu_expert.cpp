// Routed experts on the CPU, computed directly on the MXFP4 blocks (AVX-512).
//
// MXFP4 block (17 bytes, 32 weights): e (E8M0 scale), then 16 bytes of nibbles;
// byte j holds weight j (low nibble) and weight j+16 (high nibble).
// weight = kvalues[nibble] * 2^(e-128), kvalues = doubled E2M1 values.
#include "cpu_expert.hpp"

#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace nc {

namespace {

inline float e8m0_half(uint8_t e) {
    uint32_t bits = e < 2 ? (0x00200000u << e) : ((uint32_t) (e - 1) << 23);
    float f; memcpy(&f, &bits, 4); return f;
}

// y[r] = sum_i W[r][i] * x[i]; W: rows x (nblk*32) MXFP4, row-major.
void mxfp4_matvec(const uint8_t * W, int rows, int nblk, const float * x, float * y) {
    const __m128i lut  = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask = _mm_set1_epi8(0x0f);
    for (int r = 0; r < rows; ++r) {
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

// Verification mode: quantize activations to Q8_0 blocks (32 values, fp16 scale)
// exactly like ggml's CPU backend does before an MXFP4 dot product.
void q8_0_roundtrip(float * x, int n) {
    for (int b = 0; b < n / 32; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, fabsf(x[b * 32 + i]));
        const float d = amax / 127.0f;
        const float id = d ? 1.0f / d : 0.0f;
        const float dh = _cvtsh_ss(_cvtss_sh(d, 0));
        for (int i = 0; i < 32; ++i) x[b * 32 + i] = roundf(x[b * 32 + i] * id) * dh;
    }
}

} // namespace

bool g_ref_q8 = false;

ExpertPool::ExpertPool(int n_threads) {
    for (int i = 0; i < n_threads; ++i) {
        threads_.emplace_back([this] { worker(); });
    }
}

ExpertPool::~ExpertPool() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    for (auto & t : threads_) t.join();
}

void ExpertPool::worker() {
    std::vector<float> h(8192);
    uint64_t seen = 0;
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || gen_ != seen; });
            if (stop_) return;
            seen = gen_;
        }
        run_jobs(h.data());
        if (pending_.fetch_sub(1) == 1) {
            std::lock_guard<std::mutex> lk(mu_);
            done_cv_.notify_all();
        }
    }
}

void ExpertPool::run_jobs(float * h) {
    for (;;) {
        int j = next_.fetch_add(1);
        if (j >= n_jobs_) break;
        const ExpertJob & job = jobs_[j];
        const float * x = job.x;
        float xq[1024];
        if (g_ref_q8) {
            memcpy(xq, job.x, job.n_lat * sizeof(float));
            q8_0_roundtrip(xq, job.n_lat);
            x = xq;
        }
        mxfp4_matvec(job.up, job.n_ff, job.n_lat / 32, x, h);
        // squared ReLU with the tanh clamp: relu(c*tanh(h/c))^2
        const float c = job.clamp;
        for (int i = 0; i < job.n_ff; ++i) {
            float v = h[i];
            if (c > 0) v = c * tanhf(v / c);
            v = v > 0 ? v : 0;
            h[i] = v * v;
        }
        if (g_ref_q8) q8_0_roundtrip(h, job.n_ff);
        mxfp4_matvec(job.down, job.n_lat, job.n_ff / 32, h, job.out);
    }
}

void ExpertPool::run(const ExpertJob * jobs, int n) {
    jobs_ = jobs;
    n_jobs_ = n;
    next_.store(0);
    pending_.store((int) threads_.size());
    {
        std::lock_guard<std::mutex> lk(mu_);
        ++gen_;
    }
    cv_.notify_all();
    std::vector<float> h(8192);
    run_jobs(h.data());
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [&] { return pending_.load() == 0; });
}

} // namespace nc
