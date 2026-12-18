#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace nc {

// y[r] = sum_c W[r][c] * x[c] for rows [r0, r1) of an MXFP4 matrix (row-major,
// nblk blocks of 32 weights per row), computed directly on the 4-bit blocks (AVX-512).
void mxfp4_matvec(const uint8_t * W, int r0, int r1, int nblk, const float * x, float * y);

// The same for n <= 8 input vectors at once: y[j][r] = W[r] . x[j]. The weights are
// read and decoded once (prefill: several tokens routed to one expert).
void mxfp4_matvec_multi(const uint8_t * W, int r0, int r1, int nblk, const float * const * x, int n, float * const * y);

// Squared ReLU with the tanh clamp, in place: relu(c*tanh(h/c))^2
void relu_sqr_clamp(float * h, int n, float clamp);

// Fork-join pool for short tasks. Workers spin briefly between calls so that the
// 28 MoE layers of a token do not each pay a wake-up.
class ThreadPool {
public:
    explicit ThreadPool(int n_workers);
    ~ThreadPool();
    int size() const { return (int) threads_.size() + 1; }

    // Runs fn(ctx, i) for i in [0, n) on the workers and the caller; returns when all are done.
    void run(int n, void (*fn)(void *, int), void * ctx);

    template <typename F> void parallel_for(int n, F && f) {
        run(n, [](void * c, int i) { (*static_cast<F *>(c))(i); }, &f);
    }

private:
    void worker();
    void drain();

    std::vector<std::thread> threads_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> sleepers_{0};
    void (*fn_)(void *, int) = nullptr;
    void * ctx_ = nullptr;
    int n_ = 0;
    std::atomic<int> next_{0};
    std::atomic<int> active_{0};
};

// Copy with streaming stores: the destination is not read into the cache first, which saves
// a third of the memory traffic of a large copy.
void nt_copy(uint8_t * dst, const uint8_t * src, size_t n);

} // namespace nc
