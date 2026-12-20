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

// A down matrix [rows][cols] by columns ("transposed layout", the same number of bytes):
//   exps [cols / 32][rows]      one E8M0 scale per row for each group of 32 columns
//   nibs [cols][rows / 2]       column j: byte m holds row 2m (low nibble) and row 2m + 1
// The input of a down matrix is the output of a squared ReLU, mostly exact zeros: only the
// columns of the other entries have to be read. rows must be a multiple of 128.
void mxfp4_transpose(const uint8_t * W, int rows, int cols, uint8_t * dst);
// out[r] += sum over the columns j in [j0, j1) with h[j] != 0 of W[r][j] * h[j]   (j0, j1 multiples of 32)
void mxfp4_down_sparse(const uint8_t * T, int rows, int cols, const float * h, int j0, int j1, float * out);

// ---- sampling over the vocabulary (the sampler is called for every generated token and every guess)
float vec_max(const float * x, int n);
int vec_argmax(const float * x, int n);          // the first index of the maximum
// The entries >= floor, in order: values to vals, their indices to ids (room for n + 16 each). Returns the count.
int vec_select_ge(const float * x, int n, float floor, float * vals, int32_t * ids);
// vals[i] = exp((vals[i] - mx) * inv_t), in place. Returns their sum.
double vec_exp_scaled(float * vals, int n, float mx, float inv_t);
// The first i whose running sum of vals reaches r, or n - 1.
int vec_pick(const float * vals, int n, double r);
// For values in (0, 1]: bucket b holds those in (2^-(b+1), 2^-b] (b < 64; smaller ones are in the last).
// Counts and sums per bucket; bucket_of() is the same rule for one value.
void vec_buckets(const float * vals, int n, int * count, double * sum);
inline int bucket_of(float v) {
    uint32_t u; __builtin_memcpy(&u, &v, 4);
    const int e = 127 - (int) ((u >> 23) & 255) - ((u & 0x7fffff) == 0);     // v = 2^-k is the top of bucket k
    return e < 0 ? 0 : e > 63 ? 63 : e;
}
// 1 / sum of exp(lg[i] - lg[best]) over the entries above lg[best] - below
float vec_top_prob(const float * lg, int n, int best, float below);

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
