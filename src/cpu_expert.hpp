#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace nc {

// One routed expert applied to one latent vector:
// out = down * act(up * x), all in the expert's MXFP4 blocks.
struct ExpertJob {
    const uint8_t * up;    // [n_ff rows][n_lat]  MXFP4
    const uint8_t * down;  // [n_lat rows][n_ff]  MXFP4
    const float *   x;     // [n_lat]
    float *         out;   // [n_lat]
    int             n_lat;
    int             n_ff;
    float           clamp;
};

extern bool g_ref_q8;   // verification mode: emulate ggml-cpu activation quantization

class ExpertPool {
public:
    explicit ExpertPool(int n_threads);
    ~ExpertPool();
    void run(const ExpertJob * jobs, int n);   // blocks until all jobs are done

private:
    void worker();
    void run_jobs(float * scratch);

    std::vector<std::thread> threads_;
    std::mutex mu_;
    std::condition_variable cv_, done_cv_;
    bool stop_ = false;
    uint64_t gen_ = 0;
    const ExpertJob * jobs_ = nullptr;
    int n_jobs_ = 0;
    std::atomic<int> next_{0};
    std::atomic<int> pending_{0};
};

} // namespace nc
