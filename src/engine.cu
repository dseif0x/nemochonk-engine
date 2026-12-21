// NemoChonk Nano forward pass: dense layers on the GPU, routed experts on the CPU.
#include "engine.hpp"
#include "cpu_expert.hpp"
#include "gguf.hpp"
#include "kernels.cuh"
#include "vision.cuh"

#include <cublas_v2.h>

#include <sys/mman.h>
#include <algorithm>
#include <climits>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <atomic>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <memory>

namespace nc {

namespace {

#define CU(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) \
    throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(e_) + " at " #call); } while (0)

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

struct Mat {            // dense weight on the device, y = W x with W [rows][cols]
    void * p = nullptr;
    uint8_t * ex = nullptr;   // FP8: block exponents
    uint32_t type = 0;
    int rows = 0, cols = 0;
    mutable float gscale = 0.0f;   // power of two that brings the largest weight near 2^7 (fp16 copy for cuBLAS)
};

struct Layer {
    bool recr = false;      // GDP (recurrent) instead of attention
    int  n_ff = 0;          // dense FFN width (0 = none)
    int  n_ff_exp = 0;      // expert width (0 = no MoE)

    float *attn_norm = nullptr, *hc_attn_read = nullptr, *hc_attn_write = nullptr, *hc_attn_mix = nullptr;
    float *ffn_norm = nullptr, *hc_ffn_read = nullptr, *hc_ffn_write = nullptr, *hc_ffn_mix = nullptr;

    // GDP
    Mat wq, wk, wv, wo, wg, alpha, beta;
    Mat w_gdp;                                 // q | k | v | gate | alpha | beta stacked (views above)
    float *conv_w = nullptr, *ssm_a = nullptr, *dt_b = nullptr, *ssm_norm = nullptr;
    float *conv_state = nullptr, *state = nullptr;

    // attention + indexer
    Mat idx_qb, idx_k, idx_proj;
    float *idx_q_norm = nullptr, *idx_q_norm_b = nullptr, *idx_k_norm = nullptr, *idx_k_norm_b = nullptr;
    // KV cache: attention keys, values and indexer keys, fp32 or 8-bit blocks (see struct KV)
    float *cache_k = nullptr, *cache_v = nullptr, *cache_ik = nullptr;
    bool has_kv = false;    // 8-bit KV cache (qk, sk, ...)
    int8_t *qk = nullptr, *qv = nullptr, *qik = nullptr;
    uint16_t *sk = nullptr, *sv = nullptr, *sik = nullptr;

    // dense FFN
    Mat ffn_up, ffn_down;

    // MoE
    float *hc_moe_read = nullptr, *pre_exp_norm = nullptr, *routed_norm = nullptr;
    Mat gate_inp, latent_down, latent_up, up_shexp, down_shexp;
    Mat w_route;                               // gate_inp | latent_down stacked
    const uint8_t *up_exps = nullptr, *down_exps = nullptr;   // host (mmap), MXFP4
    const uint8_t *down_t = nullptr;   // the down matrices by columns (down file, see mxfp4_transpose), or null
    const float * exp_probs_b = nullptr;                      // host

    // state after the first token of a speculative pair (swapped in on reject)
    float *sp_conv = nullptr, *sp_state = nullptr;

    // MTP head (the layer after the trunk): no streams, own norms
    bool mtp = false;
    Mat eh_proj;
    float *enorm = nullptr, *hnorm = nullptr, *shared_head_norm = nullptr;
};

} // namespace

// Everything that belongs to one batch in flight. The engine has one set, or two when
// prefill is pipelined: the halves of a batch alternate between GPU and CPU.
struct Miss { int e, t; float w; };       // (expert or cache slot, token, routing weight)
struct CpuGroup { int first, n; };
struct Scratch {
    // device, [B][dim]
    float *streams, *cur, *routed, *upd, *big, *mixed, *gate, *alpha, *beta, *gout;
    float *aq, *akv, *att_logits, *att_out, *iq, *iqn, *iw, *iscore;
    int *att_idx, *att_m;
    float *moe_logits, *lat_out, *lat_n, *sh_h, *sh_o, *emb_d;
    // (expert, token) pairs of one MoE layer that run on the GPU
    int * h_ctl = nullptr;                     // pinned: slots[P] | xtok[P] | tokpair[P] | gpair[P] | wgt[P] (float)
    int * d_ctl = nullptr;
    float *exp_h, *exp_o, *d_miss;
    // pinned host
    float *h_moe, *h_lat, *h_emb;
    std::vector<float> miss_h, miss_o; std::vector<float> miss_part;
    std::vector<Miss> miss, hits;              // hits: e = cache slot
    std::vector<CpuGroup> cpu_groups;
    std::vector<int> tok_fill;
    std::vector<int> used_keys;
    // the batch
    int nB = 0;                                // tokens
    int set_cap = 0;                           // tokens the buffers hold
    int att_cap = 1;                           // queries per attention chunk
    int pos0 = 0;                              // position of the first token
    std::future<double> cpu_job;               // CPU experts of the current MoE layer
    int cpu_layer = -1;
};

// The state of one conversation ("sequence"): the recurrent layers' memories, its range in the
// attention caches, and where it stands. One sequence is bound at a time: its values then live
// in the engine's own fields (n_pos, hist, the layers' state pointers ...), which is what all
// single-sequence code works on. decode_batch() runs rows of several sequences in one pass.
struct Seq {
    std::vector<float *> conv, state, ck_conv, ck_state;   // per layer (null where the layer is not recurrent)
    float * hb = nullptr;          // [HB_ROWS][E] trunk output states of the last pass (for the MTP head)
    float * ck_h = nullptr;
    int kv_base = 0, kv_cap = 0;   // its positions in the KV pool
    // the rest is only current while the sequence is not bound
    float * hbuf = nullptr;
    int hb_first = -1, n_pos = 0, mtp_pos = 0, ck_pos = -1, spec_B = 0, sp_set = 0;
    int32_t mtp_ahead = -1;
    // positions whose input is not a token's embedding but given vectors (an image)
    struct Emb { int pos, n; std::shared_ptr<const std::vector<float>> rows; };
    std::vector<Emb> emb;
    float draft_p = 0.0f;
    std::vector<int32_t> hist;
};
struct Seg { int seq, r0, n, pos0; bool mid; int sp; };    // rows r0 .. r0+n of a pass belong to `seq`

struct Engine::Impl : Scratch {
    EngineOptions opt;
    Gguf gg;
    ThreadPool pool;

    int E = 0, V = 0, S = 0, n_layer = 0;
    int n_head = 0, head_dim = 0;
    int idx_heads = 0, idx_dim = 0, top_k = 0;
    int gH = 0, gD = 0, gV = 0, gR = 3, gK = 4, gC = 0;
    int n_expert = 0, n_used = 0, n_lat = 0;
    float rms_eps = 1e-5f, ln_eps = 1e-6f, clamp = 16.0f, w_scale = 1.0f;

    std::vector<Layer> layers;
    Mat out_head;
    float *output_norm = nullptr, *hc_head_read = nullptr;
    const uint16_t * tok_embd = nullptr;   // host (mmap), bf16

    int Bmax = 1;                 // tokens per forward call
    int Bcap = 1;                 // tokens the first scratch set holds
    int turbo_min = getenv("NC_TURBO_MIN") ? atoi(getenv("NC_TURBO_MIN")) : 1024;   // 0: off
    int Bset = 1;                 // tokens per scratch set (half of Bmax when prefill is pipelined)
    static constexpr int head_B = 8;
    float * logits_d = nullptr;
    // GPU expert cache (hot experts, native MXFP4)
    uint8_t * xc_pool = nullptr;
    uint8_t * xc_stage = nullptr;              // pinned, one slot
    size_t xc_slot_bytes = 0, xc_down_off = 0;
    int xc_slots = 0, xc_filled = 0, xc_nff = 0;
    std::vector<int32_t> xc_slot_of;           // [layer][expert] -> slot or -1
    std::vector<int32_t> xc_owner;             // slot -> layer*n_expert+expert
    std::vector<float> xc_count;               // decayed use counts, [layer][expert]
    // The cache follows the text: expert use comes in bursts, so the choice goes by a count
    // with a short half-life (xc_fast, in units of xc_inc, which grows instead of the counts
    // shrinking). xc_count is the long memory behind the hot file.
    std::vector<float> xc_fast;
    float xc_inc = 1.0f;
    float xc_half = getenv("NC_XC_HALF") ? (float) atof(getenv("NC_XC_HALF")) : 48.0f;     // tokens
    float xc_thr = getenv("NC_XC_THR") ? (float) atof(getenv("NC_XC_THR")) : 1.25f;        // a newcomer needs thr * victim + add uses
    float xc_add = getenv("NC_XC_ADD") ? (float) atof(getenv("NC_XC_ADD")) : 4.0f;
    int xc_budget = getenv("NC_XC_BUDGET") ? atoi(getenv("NC_XC_BUDGET")) : 24;            // uploads started per forward pass
    std::vector<int> tok_keys;                 // the experts the current pass used
    void fast_age(double tokens) {
        xc_inc *= (float) std::pow(2.0, tokens / xc_half);
        if (xc_inc > 1e18f) { for (float & c : xc_fast) c /= xc_inc; xc_inc = 1.0f; }
    }
    FILE * trace_f = getenv("NC_TRACE") ? fopen(getenv("NC_TRACE"), "wb") : nullptr;   // expert uses, for cache policy studies
    float prompt_fw = 1.0f;                    // the same for the short-lived counts (NC_PROMPT_FAST tokens)
    int prompt_fspan = getenv("NC_PROMPT_FAST") ? atoi(getenv("NC_PROMPT_FAST")) : 256;
    float prompt_w = 1.0f;                     // weight of a prompt token in the use counts
    int prompt_span = getenv("NC_PROMPT_SPAN") ? atoi(getenv("NC_PROMPT_SPAN")) : 2048;
    uint64_t aged_tokens = 0;                  // tokens outside the wide prefill: they age the use counts
    // MTP head / speculative decoding
    bool has_mtp = false;
    float * hbuf = nullptr;                    // trunk output states: row r = position hb_first + r (the sequence's hb or hbuf_big)
    float * hbuf_big = nullptr;                // [Bmax + 2][E], for prompts; shared by the sequences
    static constexpr int HB_ROWS = 8;
    int hb_rows() const { return hbuf == hbuf_big ? Bmax + 2 : HB_ROWS; }
    // sequences
    std::vector<Seq> seqs;
    int bound = 0;                             // the bound one
    int n_sp = 1;                              // sets of mid-pass states: that many sequences of a batch may carry guesses
    int sp_set = 0;                            // the set the bound sequence's last pass used
    std::vector<Seg> segs;                     // the rows of a multi-sequence pass; empty: all rows are the bound sequence's
    int hb_first = -1;
    float * ck_h = nullptr;                    // the row of the checkpoint position - 1
    int mtp_pos = 0;                           // positions the MTP head has consumed
    // A draft only needs a likely token, not the whole vocabulary: the head's rows of the
    // tokens that were probable lately (a running mean of the trunk's own probabilities) are
    // kept as a small matrix, and the draft reads that instead of all 805 MB.
    float draft_p = 0.0f;                      // how sure the last draft was
    int draft_n = 0;                           // tokens on the short list (NC_DRAFT_N, 0: the full head)
    Mat head_s;                                // their rows of the output matrix
    float * h_ema = nullptr;                   // [V] running mean of the probabilities
    int * d_sl = nullptr;
    std::vector<int> sl_ids;                   // row of head_s -> token
    std::vector<float> sl_host;
    bool sl_ready = false;
    int sl_seen = 0, sl_since = 0;             // rows of logits in the mean; since the list was made
    float sl_decay = getenv("NC_DRAFT_DECAY") ? (float) atof(getenv("NC_DRAFT_DECAY")) : 0.99f;
    void sl_add(const float * logits_rows, int n) {
        if (!draft_n) return;
        for (int r = 0; r < n; ++r) k_softmax_ema<<<1, 1024>>>(logits_rows + (size_t) r * V, h_ema, V, sl_decay);
        sl_seen += n; sl_since += n;
    }
    void sl_refresh() {
        sl_host.resize(V); sl_ids.resize(V);
        CU(cudaMemcpy(sl_host.data(), h_ema, (size_t) V * sizeof(float), cudaMemcpyDeviceToHost));
        // the tokens of the recent context are always on it (names, identifiers: typical guesses)
        for (size_t i = hist.size() > 8192 ? hist.size() - 8192 : 0; i < hist.size(); ++i)
            if (hist[i] >= 0 && hist[i] < V) sl_host[hist[i]] = 2.0f + sl_host[hist[i]];
        std::iota(sl_ids.begin(), sl_ids.end(), 0);
        std::nth_element(sl_ids.begin(), sl_ids.begin() + draft_n, sl_ids.end(), [&](int a, int b) { return sl_host[a] > sl_host[b]; });
        sl_ids.resize(draft_n);
        std::sort(sl_ids.begin(), sl_ids.end());
        CU(cudaMemcpy(d_sl, sl_ids.data(), (size_t) draft_n * sizeof(int), cudaMemcpyHostToDevice));
        k_gather_rows<<<draft_n, 256>>>((const uint8_t *) out_head.p, out_head.ex, d_sl, (uint8_t *) head_s.p, head_s.ex, E);
        sl_ready = true; sl_since = 0;
    }
    int32_t mtp_ahead = -1;                    // the token it consumed at n_pos, ahead of the trunk
    bool spec_pipe = getenv("NC_SPEC_PIPE") && atoi(getenv("NC_SPEC_PIPE"));   // experiment: slower, each half reads the dense weights
    bool moe_early = !getenv("NC_MOE_EARLY") || atoi(getenv("NC_MOE_EARLY"));   // CPU experts overlap the layer's mixer
    bool save_mid = false;                     // this forward pass is speculative: one real token and guesses behind it
    static constexpr int SPEC_MAX = 2;         // guesses per pass
    int spec_B = 0;                            // tokens of the last speculative pass
    float spec_min = getenv("NC_SPEC_MIN") ? (float) atof(getenv("NC_SPEC_MIN")) : 0.50f;       // below: no guess goes along (a guess row costs 7.4 ms, a pass 9 ms more: even at 45 %)
    float spec_chain1 = getenv("NC_SPEC_CHAIN1") ? (float) atof(getenv("NC_SPEC_CHAIN1")) : 0.90f;   // from here: a second guess is tried
    float spec_chain2 = getenv("NC_SPEC_CHAIN2") ? (float) atof(getenv("NC_SPEC_CHAIN2")) : 0.70f;   // and goes along if it is this sure
    std::vector<int32_t> hist;                 // tokens by position
    int P = 0;                                 // max GPU pairs per set = Bset * n_used
    Scratch other;                             // the second set (pipelined prefill)
    bool has_other = false;
    int active = 0;                            // which half's set is in the base class
    int pending = -1;                          // half whose CPU experts are running

    int n_pos = 0;
    int ref_round = getenv("NC_REF_ROUND") ? atoi(getenv("NC_REF_ROUND")) : 0;   // emulate ggml-cpu bf16 activation rounding
    bool dump = false;
    std::vector<std::vector<float>> dumps;
    Timings tm;
    size_t dev_bytes = 0;

    // NC_PROFILE=1: synchronize after every stage and attribute the time
    bool profile = getenv("NC_PROFILE") != nullptr;
    double prof_t = 0;
    uint64_t prof_tok0 = 0;
    struct ProfRow { std::string first; double second, bytes; };
    std::vector<ProfRow> prof_acc;
    double prof_bytes = 0;                     // weight bytes read since the last stamp
    bool prof_gen = false;
    // NC_WAIT_STATS=1: per layer, the time a generation pass waits for the CPU experts
    bool wait_stats = getenv("NC_WAIT_STATS") != nullptr;
    double ws_wait[64] = {}, ws_job[64] = {}, ws_miss[64] = {};
    long ws_n = 0; int ws_last_miss = 0;
    double ws_started = 0, ws_lat[64] = {}, ws_gpu[64] = {};
    enum { TL_ROUTE, TL_WINDOW, TL_WAIT, TL_TAIL, TL_OTHER, TL_HEAD, TL_BETWEEN, TL_N };
    double tl_acc[TL_N] = {}, tl_end = 0; long tl_n = 0, tl_tok = 0;
    double tl_draft1 = 0, tl_draft2 = 0, tl_cache = 0, tl_reject = 0, tl_sl = 0, tl_mwait = 0, tl_mhead = 0, tl_mfront = 0; long tl_mtok = 0;
    // NC_SPEC_LOG=file: one line per draft (sequence, position, token, guesses and how sure the head was), for
    // choosing the thresholds; the second guess is then always computed
    FILE * spec_log = getenv("NC_SPEC_LOG") ? fopen(getenv("NC_SPEC_LOG"), "w") : nullptr;
    std::vector<int> spec_log_pos;
    void prof(const char * name) {
        if (!profile) return;
        cudaDeviceSynchronize();
        const double t = now_ms(), by = prof_bytes;
        prof_bytes = 0;
        for (auto & p : prof_acc) if (p.first == name) { p.second += t - prof_t; p.bytes += by; prof_t = t; return; }
        prof_acc.push_back({name, t - prof_t, by}); prof_t = t;
    }
    Impl(const EngineOptions & o) : opt(o), gg(o.model_path), pool(std::max(0, o.n_threads - 1)) {
        load();
        // experts are read straight from the mapping: fault it in up front (no first-touch stalls)
        if (const char * pf = getenv("NC_PREFAULT")) {
            const double t0 = now_ms();
            if (atoi(pf) && madvise((void *) gg.base(), gg.size(), 22 /* MADV_POPULATE_READ */) != 0) perror("madvise");
            fprintf(stderr, "prefault: %.1f s\n", (now_ms() - t0) / 1000);
        }
    }
    ~Impl() {
        if (t_thread.joinable()) {
            { std::lock_guard<std::mutex> lk(t_mu); t_stop = true; }
            t_cv.notify_all();
            t_thread.join(); t_thread2.join();
        }
        if (xu_thread.joinable()) {
            { std::lock_guard<std::mutex> lk(xu_mu); xu_stop = true; }
            xu_cv.notify_all();
            xu_thread.join();
        }
        save_hot_file();
        if (tk_check) fprintf(stderr, "top-k check: %ld selections compared with the one-block kernel, %ld differ\n", tk_checked, tk_bad);
        if (tp_calls) fprintf(stderr, "expert waves: %ld GEMM calls, host time in the calls %.2f s%s\n", tp_calls, tp_gemm_host / 1e3, tprof ? "" : " (NC_TPROF=1 for GPU times)");
        if (tprof) fprintf(stderr, "expert waves: wait+decode %.2f s, GEMM+act %.2f s\n", tp_dec / 1e3, tp_gemm / 1e3);
        if (up_bytes && getenv("NC_PROFILE"))
            fprintf(stderr, "uploader: %.1f GB, RAM copy %.2f s (%.1f GB/s), to GPU %.2f s (%.1f GB/s), waited for the GPU %.2f s; GPU waited for uploads %.2f s\n",
                    up_bytes / 1e9, up_copy / 1e3, up_bytes / 1e6 / up_copy, up_h2d / 1e3, up_bytes / 1e6 / up_h2d, up_wait / 1e3, up_main_wait / 1e3);
        for (auto & p : prof_acc) {          // weights read per stage: 470 GB/s is what this card's memory delivers
            const double n = (double) std::max<uint64_t>(1, tm.tokens - prof_tok0);
            fprintf(stderr, "  %-14s %7.3f ms/token  %7.1f MB of weights", p.first.c_str(), p.second / n, p.bytes / n / 1e6);
            if (p.bytes > 0) fprintf(stderr, "  %4.0f GB/s", p.bytes / 1e6 / p.second);
            fprintf(stderr, "\n");
        }
        if (wait_stats && ws_n) {
            int n_moe = 0; for (int il = 0; il < n_layer; ++il) n_moe += layers[il].n_ff_exp != 0;
            const double passes = (double) ws_n / std::max(1, n_moe);
            double tw = 0, tj = 0, tl = 0, tg = 0;
            fprintf(stderr, "per pass (%.0f passes): layer, CPU expert calls, CPU job ms, wait ms, ms until the job starts, ms the GPU has work\n", passes);
            for (int il = 0; il < n_layer; ++il) if (layers[il].n_ff_exp) {
                fprintf(stderr, "  L%02d %s %5.1f %6.3f %6.3f %6.3f %6.3f\n", il, layers[il].recr ? "gdp " : "attn", ws_miss[il] / passes, ws_job[il] / passes, ws_wait[il] / passes, ws_lat[il] / passes, ws_gpu[il] / passes);
                tw += ws_wait[il]; tj += ws_job[il]; tl += ws_lat[il]; tg += ws_gpu[il];
            }
            static const char * tn[TL_N] = {"MoE layers: reads, router, routing on the host", "MoE layers: mixer, shared and GPU experts", "MoE layers: waiting for CPU experts",
                                            "MoE layers: combine, latent up, write", "layers without experts", "trunk output and head", "between passes (draft, sampling, cache)"};
            double tsum = 0; for (double v : tl_acc) tsum += v;
            fprintf(stderr, "timeline of a pass (%ld passes, %.2f tokens each, %.2f ms):\n", tl_n, (double) tl_tok / tl_n, tsum / tl_n);
            for (int k = 0; k < TL_N; ++k) fprintf(stderr, "  %-48s %6.2f ms  %4.1f %%\n", tn[k], tl_acc[k] / tl_n, 100 * tl_acc[k] / tsum);
            fprintf(stderr, "  of the time between passes: first guess %.2f ms, second guess %.2f ms, cache upkeep %.2f ms, taking guesses back %.2f ms\n", tl_draft1 / tl_n, tl_draft2 / tl_n, tl_cache / tl_n, tl_reject / tl_n);
            fprintf(stderr, "  of the first guess: short list %.2f ms, routing of the draft layer %.2f ms, waiting for its CPU experts %.2f ms, its head %.2f ms; %.2f tokens per draft\n", tl_sl / tl_n, tl_mfront / tl_n, tl_mwait / tl_n, tl_mhead / tl_n, (double) tl_mtok / tl_n);
            fprintf(stderr, "  total: job %.2f ms, wait %.2f ms, start delay %.2f ms, GPU window %.2f ms per pass\n", tj / passes, tw / passes, tl / passes, tg / passes);
        }
        if (!getenv("NC_EXPERT_STATS") || xc_count.empty()) return;
        std::vector<float> u(xc_count);
        std::sort(u.begin(), u.end(), std::greater<float>());
        double total = 0, acc = 0; size_t used = 0;
        for (float c : u) { total += c; used += c != 0; }
        fprintf(stderr, "expert stats: %zu of %zu experts touched\n", used, u.size());
        size_t marks[] = {250, 500, 1000, 1500, 2000, 3000, 4000, 6000, 8000}, mi = 0;
        for (size_t i = 0; i < u.size() && mi < 9; ++i) {
            acc += u[i];
            if (i + 1 == marks[mi]) { fprintf(stderr, "  top %5zu experts cover %5.1f %%\n", marks[mi], 100.0 * acc / total); ++mi; }
        }
    }

    // The buffers of the wide prefill come out of the tail of the expert cache: while no long
    // prompt is being read, that memory holds experts (see lend / unlend).
    uint8_t * arena = nullptr;
    size_t arena_size = 0, arena_used = 0;
    int arena_mode = 0;                        // 0: own allocations, 1: only add up the sizes, 2: from the arena
    template <typename T> T * dalloc(size_t n) {
        if (arena_mode) {
            const size_t b = (n * sizeof(T) + 255) & ~(size_t) 255;
            T * r = arena_mode == 2 ? (T *) (arena + arena_used) : nullptr;
            arena_used += b;
            if (arena_mode == 2 && arena_used > arena_size) throw std::runtime_error("prefill arena too small");
            return r;
        }
        void * p; CU(cudaMalloc(&p, n * sizeof(T)));
        CU(cudaMemset(p, 0, n * sizeof(T)));
        dev_bytes += n * sizeof(T);
        if (getenv("NC_ALLOC") && n * sizeof(T) >= ((size_t) 24 << 20)) fprintf(stderr, "alloc %5zu MB (total %zu MB)\n", n * sizeof(T) >> 20, dev_bytes >> 20);
        return (T *) p;
    }
    template <typename T> T * pinned(size_t n) {
        if (arena_mode == 1) return nullptr;
        void * p; CU(cudaMallocHost(&p, n * sizeof(T))); return (T *) p;
    }

    float * fvec(const std::string & name) {
        const Tensor & t = gg.tensor(name);
        if (t.type != T_F32) throw std::runtime_error("expected F32: " + name);
        float * d = dalloc<float>(t.nelem());
        CU(cudaMemcpy(d, t.data, t.nbytes, cudaMemcpyHostToDevice));
        return d;
    }
    Mat mat(const std::string & name, bool fp8) {
        const Tensor & t = gg.tensor(name);
        if (!fp8 || t.type != T_BF16 || t.ne[0] % 32) return mat(name);
        Mat m;
        m.type = T_FP8; m.cols = (int) t.ne[0]; m.rows = (int) t.ne[1];
        const size_t n = t.nelem();
        void * tmp; CU(cudaMalloc(&tmp, t.nbytes));
        CU(cudaMemcpy(tmp, t.data, t.nbytes, cudaMemcpyHostToDevice));
        m.p = dalloc<uint8_t>(n); m.ex = dalloc<uint8_t>(n / 32);
        k_bf16_to_fp8<<<(unsigned) ((n / 32 + 255) / 256), 256>>>((const uint16_t *) tmp, (uint8_t *) m.p, m.ex, n / 32);
        CU(cudaDeviceSynchronize());
        CU(cudaFree(tmp));
        return m;
    }
    // Several matrices over the same input as one: rows stacked in one buffer, so that a single
    // launch computes all of them (per token a launch costs as much as reading 5 MB of weights).
    // The single matrices become views into it. Empty if the tensors are not FP8 material.
    Mat mat_stack(const std::vector<std::string> & names, const std::vector<Mat *> & views) {
        Mat all;
        if (!opt.fp8) return all;
        size_t rows = 0; int cols = 0;
        for (const auto & nm : names) {
            const Tensor & t = gg.tensor(nm);
            if (t.type != T_BF16 || t.ne[0] % 32 || (cols && cols != (int) t.ne[0])) return all;
            cols = (int) t.ne[0]; rows += t.ne[1];
        }
        all.type = T_FP8; all.cols = cols; all.rows = (int) rows;
        all.p = dalloc<uint8_t>(rows * cols); all.ex = dalloc<uint8_t>(rows * cols / 32);
        size_t r0 = 0;
        for (size_t i = 0; i < names.size(); ++i) {
            const Tensor & t = gg.tensor(names[i]);
            const size_t n = t.nelem();
            void * tmp; CU(cudaMalloc(&tmp, t.nbytes));
            CU(cudaMemcpy(tmp, t.data, t.nbytes, cudaMemcpyHostToDevice));
            Mat & v = *views[i];
            v = Mat();
            v.type = T_FP8; v.cols = cols; v.rows = (int) t.ne[1];
            v.p = (uint8_t *) all.p + r0 * cols; v.ex = all.ex + r0 * cols / 32;
            k_bf16_to_fp8<<<(unsigned) ((n / 32 + 255) / 256), 256>>>((const uint16_t *) tmp, (uint8_t *) v.p, v.ex, n / 32);
            CU(cudaDeviceSynchronize());
            CU(cudaFree(tmp));
            r0 += t.ne[1];
        }
        return all;
    }
    Mat mat(const std::string & name) {
        const Tensor & t = gg.tensor(name);
        if (t.type != T_F32 && t.type != T_BF16) throw std::runtime_error("unsupported dense type: " + name);
        Mat m;
        m.type = t.type; m.cols = (int) t.ne[0]; m.rows = (int) t.ne[1];
        void * p; CU(cudaMalloc(&p, t.nbytes));
        CU(cudaMemcpy(p, t.data, t.nbytes, cudaMemcpyHostToDevice));
        dev_bytes += t.nbytes;
        m.p = p;
        return m;
    }

    void load() {
        if (opt.n_parallel > 1 && !opt.kv_q8) { fprintf(stderr, "several sequences need the 8-bit KV cache: running with one\n"); opt.n_parallel = 1; }
        n_sp = std::clamp(opt.n_parallel, 1, getenv("NC_SPEC_SETS") ? atoi(getenv("NC_SPEC_SETS")) : 2);
        const std::string a = "nemochonk.";
        E = (int) gg.u(a + "embedding_length");
        V = (int) gg.u(a + "vocab_size");
        S = (int) gg.u(a + "hyper_connection.count");
        const int n_all = (int) gg.u(a + "block_count");
        n_layer = n_all - (int) gg.u(a + "nextn_predict_layers");
        n_head = (int) gg.u(a + "attention.head_count");
        head_dim = (int) gg.u(a + "attention.key_length");
        idx_heads = (int) gg.u(a + "attention.indexer.head_count");
        idx_dim = (int) gg.u(a + "attention.indexer.key_length");
        top_k = (int) gg.u(a + "attention.indexer.top_k");
        gH = (int) gg.u(a + "ssm.group_count");
        gD = (int) gg.u(a + "ssm.state_size");
        gV = (int) gg.u(a + "ssm.inner_size") / gH;
        gK = (int) gg.u(a + "ssm.conv_kernel");
        gC = gH * (gD + gR * (gD + gV));
        n_expert = (int) gg.u(a + "expert_count");
        n_used = (int) gg.u(a + "expert_used_count");
        n_lat = (int) gg.u(a + "moe_latent_size");
        rms_eps = (float) gg.f(a + "attention.layer_norm_rms_epsilon");
        ln_eps = (float) gg.f(a + "attention.layer_norm_epsilon");
        w_scale = (float) gg.f(a + "expert_weights_scale");
        if (S != 3 || gD != 128 || gV != 64 || head_dim != ATT_D || n_head != ATT_H || idx_heads != IDX_H || idx_dim != IDX_D)
            throw std::runtime_error("unexpected model configuration");

        const auto kv_heads = gg.arr_i(a + "attention.head_count_kv");
        const auto ff = gg.arr_i(a + "feed_forward_length");
        const auto ffe = gg.arr_i(a + "expert_feed_forward_length");

        const double t0 = now_ms();
        has_mtp = opt.mtp && n_all == n_layer + 1 && kv_heads[n_layer] != 0 && ffe[n_layer] != 0;
        layers.resize(has_mtp ? n_layer + 1 : n_layer);
        for (int il = 0; il < (int) layers.size(); ++il) {
            Layer & l = layers[il];
            const std::string b = "blk." + std::to_string(il) + ".";
            l.mtp = il >= n_layer;
            l.recr = kv_heads[il] == 0;
            l.n_ff = (int) ff[il];
            l.n_ff_exp = (int) ffe[il];
            l.attn_norm = fvec(b + "attn_norm.weight");
            if (l.mtp) {
                l.enorm = fvec(b + "nextn.enorm.weight");
                l.hnorm = fvec(b + "nextn.hnorm.weight");
                l.shared_head_norm = fvec(b + "nextn.shared_head_norm.weight");
                l.eh_proj = mat(b + "nextn.eh_proj.weight", opt.fp8);
            } else {
                l.hc_attn_read = fvec(b + "hc_attn_read.weight");
                l.hc_attn_write = fvec(b + "hc_attn_write.weight");
                l.hc_attn_mix = fvec(b + "hc_attn_mix.weight");
            }
            if (l.recr)
                l.w_gdp = mat_stack({b + "attn_q.weight", b + "attn_k.weight", b + "attn_v.weight", b + "attn_gate.weight",
                                     b + "ssm_alpha.weight", b + "ssm_beta.weight"}, {&l.wq, &l.wk, &l.wv, &l.wg, &l.alpha, &l.beta});
            if (!l.w_gdp.p) {
                l.wq = mat(b + "attn_q.weight", opt.fp8);
                l.wk = mat(b + "attn_k.weight", opt.fp8);
                l.wv = mat(b + "attn_v.weight", opt.fp8);
            }
            l.wo = mat(b + "attn_output.weight", opt.fp8);
            if (l.recr) {
                if (!l.w_gdp.p) {
                    l.wg = mat(b + "attn_gate.weight", opt.fp8);
                    l.alpha = mat(b + "ssm_alpha.weight", opt.fp8);
                    l.beta = mat(b + "ssm_beta.weight", opt.fp8);
                }
                // conv weights are stored [K][C] with K fastest: already [C][K]
                l.conv_w = fvec(b + "ssm_conv1d.weight");
                l.ssm_a = fvec(b + "ssm_a.weight");
                l.dt_b = fvec(b + "ssm_dt.bias");
                l.ssm_norm = fvec(b + "ssm_norm.weight");
                // conv_state / state point at the bound sequence's (seq_alloc)
                if (has_mtp) {
                    l.sp_conv = dalloc<float>((size_t) n_sp * SPEC_MAX * gC * (gK - 1));
                    l.sp_state = dalloc<float>((size_t) n_sp * SPEC_MAX * gH * gV * gD);
                }
            } else {
                l.idx_qb = mat(b + "indexer.attn_q_b.weight", opt.fp8);
                l.idx_k = mat(b + "indexer.attn_k.weight", opt.fp8);
                l.idx_proj = mat(b + "indexer.proj.weight", opt.fp8);
                l.idx_q_norm = fvec(b + "indexer.q_norm.weight");
                l.idx_q_norm_b = fvec(b + "indexer.q_norm.bias");
                l.idx_k_norm = fvec(b + "indexer.k_norm.weight");
                l.idx_k_norm_b = fvec(b + "indexer.k_norm.bias");
                const size_t nc = (size_t) opt.n_ctx;
                if (opt.kv_q8) {
                    l.has_kv = true;               // placed by kv_init (inside the expert cache when it fits)
                } else {
                    l.cache_k = dalloc<float>(nc * head_dim);
                    l.cache_v = dalloc<float>(nc * head_dim);
                    l.cache_ik = dalloc<float>(nc * idx_dim);
                }
            }
            if (l.n_ff || l.n_ff_exp) {
                l.ffn_norm = fvec(b + "ffn_norm.weight");
                if (!l.mtp) {
                    l.hc_ffn_read = fvec(b + "hc_ffn_read.weight");
                    l.hc_ffn_write = fvec(b + "hc_ffn_write.weight");
                    l.hc_ffn_mix = fvec(b + "hc_ffn_mix.weight");
                }
            }
            if (l.n_ff) {
                l.ffn_up = mat(b + "ffn_up.weight", opt.fp8);
                l.ffn_down = mat(b + "ffn_down.weight", opt.fp8);
            }
            if (l.n_ff_exp) {
                if (!l.mtp) l.hc_moe_read = fvec(b + "hc_moe_read.weight");
                l.pre_exp_norm = fvec(b + "ffn_pre_exp_norm.weight");
                l.routed_norm = fvec(b + "ffn_routed_norm.weight");
                l.w_route = mat_stack({b + "ffn_gate_inp.weight", b + "ffn_latent_down.weight"}, {&l.gate_inp, &l.latent_down});
                if (!l.w_route.p) {
                    l.gate_inp = mat(b + "ffn_gate_inp.weight", opt.fp8);
                    l.latent_down = mat(b + "ffn_latent_down.weight", opt.fp8);
                }
                l.latent_up = mat(b + "ffn_latent_up.weight", opt.fp8);
                l.up_shexp = mat(b + "ffn_up_shexp.weight", opt.fp8);
                l.down_shexp = mat(b + "ffn_down_shexp.weight", opt.fp8);
                const Tensor & up = gg.tensor(b + "ffn_up_exps.weight");
                const Tensor & dn = gg.tensor(b + "ffn_down_exps.weight");
                if (up.type != T_MXFP4 || dn.type != T_MXFP4 || (int) up.ne[0] != n_lat ||
                    (int) up.ne[1] != l.n_ff_exp || (int) up.ne[2] != n_expert)
                    throw std::runtime_error("unexpected expert tensors in " + b);
                l.up_exps = up.data;
                l.down_exps = dn.data;
                const Tensor & pb = gg.tensor(b + "exp_probs_b.bias");
                l.exp_probs_b = (const float *) pb.data;
            }
        }
        open_down_file();
        load_ablation();
        if (!opt.mmproj_file.empty()) {
            vis = std::make_unique<Vision>(opt.mmproj_file, E);
            fprintf(stderr, "vision: %d layers, images up to %d px (%d tokens), read layer by layer from %s\n", vis->n_layer, vis->info.longest_edge,
                    (vis->info.longest_edge / (vis->P * vis->info.merge)) * (vis->info.longest_edge / (vis->P * vis->info.merge) + 1), opt.mmproj_file.c_str());
        }
        out_head = mat("output.weight", opt.fp8 && opt.fp8_head);
        output_norm = fvec("output_norm.weight");
        hc_head_read = fvec("hc_head_read.weight");
        const Tensor & te = gg.tensor("token_embd.weight");
        if (te.type != T_BF16) throw std::runtime_error("token_embd must be BF16");
        tok_embd = (const uint16_t *) te.data;

        Bmax = std::max(1, opt.n_batch);
        has_other = Bmax >= 32;
        // Bset: tokens per pipelined half (and per attention chunk). Batches of turbo_min tokens
        // and more go through the first set in one piece (experts on cuBLAS, see moe_turbo).
        Bset = has_other ? std::min((Bmax + 1) / 2, 128) : Bmax;
        if (turbo_min <= 0 || Bmax < turbo_min || gemm_min_b <= 0) turbo_min = 0;
        Bcap = turbo_min ? Bmax : Bset;
        P = Bset * n_used;
        for (const Layer & l : layers) {
            if (!l.n_ff_exp) continue;
            if (xc_nff && xc_nff != l.n_ff_exp) throw std::runtime_error("expert sizes differ between layers");
            xc_nff = l.n_ff_exp;
        }
        alloc_scratch(*this, Bset, Bset);
        if (has_other) alloc_scratch(other, Bset, Bset);
        const size_t wide = std::max(gC + gH * gV + gH + gH * gR, 12288);
        gemm_init(wide * E, (size_t) Bset * wide);
        if (cub) {   // one call now, so that cuBLAS takes its workspace before the expert cache takes the rest
            const float one = 1.0f;
            CU(cudaMemcpy(g_alpha, &one, sizeof(float), cudaMemcpyHostToDevice));
            void * tx, * ty;
            CU(cudaMalloc(&tx, (size_t) Bcap * wide * sizeof(__half))); CU(cudaMalloc(&ty, (size_t) Bcap * wide * sizeof(float)));
            CU(cudaMemset(tx, 0, (size_t) Bcap * wide * sizeof(__half)));
            cublasGemmEx(cub, CUBLAS_OP_T, CUBLAS_OP_N, (int) wide, Bcap, E, g_alpha, g_w, CUDA_R_16F, E, tx, CUDA_R_16F, E,
                         g_zero, ty, CUDA_R_32F, (int) wide, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            cublasGemmEx(cub, CUBLAS_OP_T, CUBLAS_OP_N, E, Bcap, (int) wide, g_alpha, g_w, CUDA_R_16F, (int) wide, tx, CUDA_R_16F, (int) wide,
                         g_zero, ty, CUDA_R_32F, E, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            CU(cudaDeviceSynchronize());
            CU(cudaFree(tx)); CU(cudaFree(ty));
        }
        logits_d = dalloc<float>((size_t) head_B * V);
        if (top_k > 0) {
            tk_nb = opt.n_ctx / TK_CH + 2;
            tk_hist = dalloc<int>((size_t) TK_Q * 4096); tk_sel = dalloc<uint32_t>(2 * TK_Q); tk_cnt = dalloc<int>((size_t) TK_Q * tk_nb * 2);
            CU(cudaMemset(tk_hist, 0, (size_t) TK_Q * 4096 * sizeof(int)));
        }
        draft_n = has_mtp && out_head.type == T_FP8 ? std::clamp(getenv("NC_DRAFT_N") ? atoi(getenv("NC_DRAFT_N")) : 32768, 0, V / 2) : 0;
        if (draft_n) {
            head_s = out_head; head_s.rows = draft_n;
            head_s.p = dalloc<uint8_t>((size_t) draft_n * E); head_s.ex = dalloc<uint8_t>((size_t) draft_n * E / 32);
            h_ema = dalloc<float>(V); d_sl = dalloc<int>(draft_n);
        }
        hbuf_big = dalloc<float>((size_t) (Bmax + 2) * E);
        mtp_h = dalloc<float>(E);
        seq_alloc();
        CU(cudaDeviceSynchronize());
        fprintf(stderr, "nemochonk: %d layers, %.2f GiB on the GPU, loaded in %.1f s\n",
                n_layer, dev_bytes / 1073741824.0, (now_ms() - t0) / 1000.0);
        size_t need = 0;
        if (turbo_min) {                       // how much the wide prefill needs
            arena_mode = 1; arena_used = 0;
            wide_alloc();
            need = arena_used; arena_mode = 0;
        }
        init_expert_cache(need);
        if (turbo_min) {
            arena_mode = 2; arena_used = 0;
            wide_alloc();
            arena_mode = 0;
            turbo_start();
        }
        if (xc_slots > 0 && !opt.hot_file.empty()) load_hot_file();
    }

    void alloc_scratch(Scratch & s, int cap, int moe_cap) {   // moe_cap: tokens of one expert pass
        s.set_cap = cap;
        const size_t B = cap, N = moe_cap;
        // attention runs in chunks of att_cap queries; the indexer scores of a chunk take n_ctx floats per query
        s.att_cap = cap > Bset ? Bset : std::min(Bset, std::max(8, (int) (((size_t) 32 << 20) / ((size_t) 4 * opt.n_ctx))));
        const size_t C = s.att_cap;
        const size_t wide = std::max(gC + gH * gV + gH + gH * gR, 12288);
        s.streams = dalloc<float>(B * E * S);
        s.cur = dalloc<float>(B * E); s.routed = dalloc<float>(B * E); s.upd = dalloc<float>(B * E);
        s.big = dalloc<float>(B * wide);
        s.mixed = dalloc<float>(B * gC);
        s.gate = dalloc<float>(B * gH * gV); s.alpha = dalloc<float>(B * gH); s.beta = dalloc<float>(B * gH * gR);
        s.gout = dalloc<float>(B * gH * gV);
        s.aq = dalloc<float>(B * n_head * head_dim); s.akv = dalloc<float>(B * head_dim);
        s.att_logits = dalloc<float>(C * n_head * std::min(opt.n_ctx, std::max(top_k, 1)));
        s.att_out = dalloc<float>(B * n_head * head_dim);
        s.iq = dalloc<float>(B * idx_heads * idx_dim); s.iqn = dalloc<float>(B * E); s.iw = dalloc<float>(B * idx_heads);
        s.iscore = dalloc<float>(C * opt.n_ctx);
        s.att_idx = dalloc<int>(C * top_k); s.att_m = dalloc<int>(C);
        s.moe_logits = dalloc<float>(N * (n_expert + n_lat));
        s.lat_out = dalloc<float>(N * n_lat); s.lat_n = dalloc<float>(B * n_lat); s.d_miss = dalloc<float>(N * n_lat);
        s.sh_h = dalloc<float>(B * 4096); s.sh_o = dalloc<float>(B * E);
        s.emb_d = dalloc<float>(B * E);
        s.h_moe = pinned<float>(N * (n_expert + n_lat)); s.h_lat = pinned<float>(N * n_lat);
        s.h_emb = pinned<float>(B * E);
        s.h_ctl = pinned<int>(5 * (size_t) P); s.d_ctl = dalloc<int>(5 * (size_t) P);
        s.exp_h = dalloc<float>((size_t) P * xc_nff); s.exp_o = dalloc<float>((size_t) P * n_lat * (td ? xc_nff / 1024 : 1));
    }

    // ---- sequences
    void seq_alloc() {
        const size_t cb = (size_t) gC * (gK - 1), sb = (size_t) gH * gV * gD;
        seqs.resize(std::max(1, opt.n_parallel));
        for (Seq & q : seqs) {
            for (const Layer & l : layers) {
                q.conv.push_back(l.recr ? dalloc<float>(cb) : nullptr); q.state.push_back(l.recr ? dalloc<float>(sb) : nullptr);
                q.ck_conv.push_back(l.recr ? dalloc<float>(cb) : nullptr); q.ck_state.push_back(l.recr ? dalloc<float>(sb) : nullptr);
            }
            q.hb = dalloc<float>((size_t) HB_ROWS * E); q.ck_h = dalloc<float>(E);
            q.hbuf = q.hb;
        }
        bound = 0;
        seq_load(0);
    }
    // the bound sequence's values, from the engine's fields into its Seq (they stay bound)
    void seq_store() {
        Seq & q = seqs[bound];
        q.hbuf = hbuf; q.hb_first = hb_first; q.n_pos = n_pos; q.mtp_pos = mtp_pos; q.ck_pos = ck_pos; q.spec_B = spec_B; q.sp_set = sp_set;
        q.mtp_ahead = mtp_ahead; q.draft_p = draft_p;
    }
    void seq_load(int s) {
        bound = s;
        Seq & q = seqs[s];
        for (size_t i = 0; i < layers.size(); ++i) { layers[i].conv_state = q.conv[i]; layers[i].state = q.state[i]; }
        ck_conv = q.ck_conv; ck_state = q.ck_state; ck_h = q.ck_h;
        hbuf = q.hbuf; hb_first = q.hb_first; n_pos = q.n_pos; mtp_pos = q.mtp_pos; ck_pos = q.ck_pos; spec_B = q.spec_B; sp_set = q.sp_set;
        mtp_ahead = q.mtp_ahead; draft_p = q.draft_p;
        hist.swap(q.hist);
        if (!kv_org.empty()) kv_point(q.kv_base);
    }
    void seq_use(int s) {
        if (s < 0 || s >= (int) seqs.size()) throw std::runtime_error("no such sequence");
        if (s == bound) return;
        if (hbuf == hbuf_big) {                // the prompt's output states are shared: keep the last one
            if (has_mtp && n_pos > 0) {
                mtp_catch_up();
                CU(cudaMemcpy(seqs[bound].hb, hbuf + (size_t) (n_pos - 1 - hb_first) * E, (size_t) E * sizeof(float), cudaMemcpyDeviceToDevice));
                hb_first = n_pos - 1;
            }
            hbuf = seqs[bound].hb;
        }
        seq_store();
        hist.swap(seqs[bound].hist);
        seq_load(s);
    }
    // the bound sequence forgets everything and gives its cache range back
    void seq_release() {
        reset();
        if (kv_unit && seqs[bound].kv_cap > 0 && seqs.size() > 1) { seqs[bound].kv_cap = 0; seqs[bound].kv_base = 0; kv_layout(-1, 0); }
    }

    // ---- GPU expert cache
    int xc_fixed = 0;                          // slots that always hold experts; the rest is the prefill arena
    bool lent = false;                         // the arena is in use by a prefill
    std::vector<int> lent_keys;                // the experts that were in it
    void lend() {
        if (lent || xc_slots == xc_fixed) { lent = true; return; }
        xc_drain(true);
        CU(cudaDeviceSynchronize());
        lent_keys.clear();
        for (int sl = xc_fixed; sl < xc_slots; ++sl) {
            if (xc_owner[sl] < 0) continue;
            lent_keys.push_back(xc_owner[sl]);
            xc_slot_of[xc_owner[sl]] = -1; xc_owner[sl] = -1;
        }
        xc_all = xc_slots; xc_slots = xc_fixed; xc_filled = std::min(xc_filled, xc_slots);
        lent = true;
    }
    int xc_all = 0;
    void unlend() {
        if (!lent) return;
        lent = false;
        if (xc_all == 0) return;
        CU(cudaDeviceSynchronize());
        xc_slots = xc_all; xc_all = 0;
        lent_keys.clear();
        xc_rerank();                           // the free slots fill up in the background, hottest experts first
    }
    void init_expert_cache(size_t arena_need) {
        xc_slot_of.assign(layers.size() * (size_t) n_expert, -1);
        xc_count.assign(layers.size() * (size_t) n_expert, 0.0f);
        xc_fast.assign(xc_count.size(), 0.0f);
        xc_down_off = (size_t) xc_nff * (n_lat / 32) * 17;
        xc_slot_bytes = xc_down_off + (size_t) n_lat * (xc_nff / 32) * 17;
        size_t free_b = 0, total_b = 0;
        CU(cudaMemGetInfo(&free_b, &total_b));
        const size_t reserve = (size_t) (getenv("NC_RESERVE_MB") ? atoi(getenv("NC_RESERVE_MB")) : 128) << 20;
        if (getenv("NC_ALLOC")) fprintf(stderr, "device memory: %zu MB free of %zu MB\n", free_b >> 20, total_b >> 20);
        size_t budget = free_b > reserve ? free_b - reserve : 0;
        if (opt.expert_cache_mb >= 0) budget = std::min(budget, (size_t) opt.expert_cache_mb << 20);
        xc_slots = (int) (budget / xc_slot_bytes);
        const int n_arena = (int) ((arena_need + xc_slot_bytes - 1) / xc_slot_bytes);
        // The KV cache grows with the context inside the cache's memory (see kv_resize) when
        // that leaves experts at the full context; otherwise it gets its own memory up front.
        kv_unit = 0;
        for (auto & l : layers) if (l.has_kv) kv_unit += 2 * (head_dim + head_dim / 16) + idx_dim + idx_dim / 16;
        kv_elastic = kv_unit && !getenv("NC_KV_STATIC") && xc_slots - n_arena - kv_gap_for(kv_round(opt.n_ctx)) >= 64;
        if (kv_unit && !kv_elastic) {
            const size_t nc = (size_t) kv_round(opt.n_ctx);
            for (auto & l : layers) {
                if (!l.has_kv) continue;
                l.qk = dalloc<int8_t>(nc * head_dim); l.sk = dalloc<uint16_t>(nc * head_dim / 32);
                l.qv = dalloc<int8_t>(nc * head_dim); l.sv = dalloc<uint16_t>(nc * head_dim / 32);
                l.qik = dalloc<int8_t>(nc * idx_dim); l.sik = dalloc<uint16_t>(nc * idx_dim / 32);
            }
            kv_cap = (int) nc;
            kv_org.clear();
            for (auto & a : kv_arrays()) kv_org.push_back(*a.p);
            CU(cudaMemGetInfo(&free_b, &total_b));
            budget = free_b > reserve ? free_b - reserve : 0;
            if (opt.expert_cache_mb >= 0) budget = std::min(budget, (size_t) opt.expert_cache_mb << 20);
            xc_slots = (int) (budget / xc_slot_bytes);
        }
        if (arena_need && xc_slots <= n_arena) {            // no room to share: the arena on its own, the cache from the rest
            arena = dalloc<uint8_t>(arena_need); arena_size = arena_need;
            budget = budget > arena_need ? budget - arena_need : 0;
            xc_slots = (int) (budget / xc_slot_bytes);
            xc_fixed = xc_slots;
            if (xc_slots > 0) xc_pool = dalloc<uint8_t>((size_t) xc_slots * xc_slot_bytes);
        } else if (xc_slots > 0) {
            // memory order: experts | KV cache (grows downwards from the arena) | arena
            xc_pool = dalloc<uint8_t>((size_t) xc_slots * xc_slot_bytes);
            arena = xc_pool + (size_t) (xc_slots - n_arena) * xc_slot_bytes; arena_size = (size_t) n_arena * xc_slot_bytes;
            xc_owner.assign(xc_slots, -1);
            if (kv_elastic) {
                kv_cap = kv_round(std::min(opt.n_ctx, KV_STEP));
                xc_gap = kv_gap_for(kv_cap);
                xc_slots -= xc_gap;
                kv_bind(kv_cap);
                kv_clear(0, kv_cap);
            }
            xc_fixed = xc_slots - n_arena;
        }
        xc_pending.assign(std::max<size_t>(xc_owner.size(), (size_t) std::max(xc_slots, 0)), 0);
        if (xc_slots > 0) {
            xc_stage = pinned<uint8_t>(xc_slot_bytes);
            if (xc_owner.empty()) xc_owner.assign(xc_slots, -1);
        }
        fprintf(stderr, "expert cache: %d slots (%.2f GiB) of %zu experts", xc_slots,
                (double) xc_slots * xc_slot_bytes / 1073741824.0, xc_count.size());
        if (xc_slots > xc_fixed) fprintf(stderr, "; %d of them make room while a long prompt is read", xc_slots - xc_fixed);
        if (kv_elastic) fprintf(stderr, "; the context takes up to %d more as it grows", kv_gap_for(kv_round(opt.n_ctx)) - xc_gap);
        fprintf(stderr, "\n");
    }

    // ---- KV cache inside the expert cache. It sits right below the arena and holds kv_cap
    // positions; when the context outgrows it, it grows downwards over expert slots (kv_resize),
    // and a new, shorter conversation gives them back. A short chat with a large --ctx
    // therefore has as many experts in VRAM as with a small one.
    static constexpr int KV_STEP = 16384;
    bool kv_elastic = false;
    int kv_cap = 0;                            // positions the KV cache holds
    int xc_gap = 0;                            // expert slots it covers
    size_t kv_unit = 0;                        // bytes per position, all layers
    static int kv_round(int n) { return (n + 63) & ~63; }
    int kv_gap_for(int cap) const { return (int) (((size_t) cap * kv_unit + xc_slot_bytes - 1) / xc_slot_bytes); }
    int kv_level(int need) const {
        int cap = KV_STEP;
        while (cap < need) cap *= 2;
        return kv_round(std::min(cap, opt.n_ctx));
    }
    // slot number -> place in the pool: the slots behind xc_fixed are the arena's
    int phys(int slot) const { return slot < xc_fixed ? slot : slot + xc_gap; }
    struct KvArr { uint8_t ** p; size_t unit; };
    std::vector<KvArr> kv_arrays() {
        std::vector<KvArr> a;
        for (auto & l : layers) {
            if (!l.has_kv) continue;
            a.push_back({(uint8_t **) &l.qk, (size_t) head_dim}); a.push_back({(uint8_t **) &l.sk, (size_t) head_dim / 16});
            a.push_back({(uint8_t **) &l.qv, (size_t) head_dim}); a.push_back({(uint8_t **) &l.sv, (size_t) head_dim / 16});
            a.push_back({(uint8_t **) &l.qik, (size_t) idx_dim}); a.push_back({(uint8_t **) &l.sik, (size_t) idx_dim / 16});
        }
        return a;
    }
    // the arrays end at the arena: array i of a cache of `cap` positions starts cap * (bytes of i and the arrays behind it) before it
    // The cache is one pool of positions for all sequences; each sequence owns a range of it
    // (Seq::kv_base, kv_cap) and the layers' pointers are those of the bound sequence's range.
    std::vector<uint8_t *> kv_org;             // where each array's position 0 is, in kv_arrays() order
    void kv_point(int base) {
        size_t i = 0;
        for (auto & a : kv_arrays()) *a.p = kv_org[i++] + (size_t) base * a.unit;
    }
    void kv_bind(int cap) {
        size_t rest = kv_unit;
        kv_org.clear();
        for (auto & a : kv_arrays()) { kv_org.push_back(arena - (size_t) cap * rest); rest -= a.unit; }
        kv_point(seqs.empty() ? 0 : seqs[bound].kv_base);
    }
    void kv_clear(int from, int to) {
        if (to <= from) return;
        size_t i = 0;
        for (auto & a : kv_arrays()) { CU(cudaMemset(kv_org[i] + (size_t) from * a.unit, 0, (size_t) (to - from) * a.unit)); ++i; }
    }
    // n positions from `from` to `to` inside the pool (the ranges may overlap)
    static void dev_move(uint8_t * d, const uint8_t * s0, size_t n) {
        if (!n || d == s0) return;         // in pieces no longer than the distance, in the direction that never overwrites unread data
        const size_t dist = d < s0 ? (size_t) (s0 - d) : (size_t) (d - s0);
        const size_t piece = std::min(n, dist);
        if (d < s0) for (size_t o = 0; o < n; o += piece) CU(cudaMemcpy(d + o, s0 + o, std::min(piece, n - o), cudaMemcpyDeviceToDevice));
        else for (size_t o = n; o > 0;) { const size_t c = std::min(piece, o); o -= c; CU(cudaMemcpy(d + o, s0 + o, c, cudaMemcpyDeviceToDevice)); }
    }
    void kv_move(int from, int to, int n) {
        if (from == to || n <= 0) return;
        size_t i = 0;
        for (auto & a : kv_arrays()) { dev_move(kv_org[i] + (size_t) to * a.unit, kv_org[i] + (size_t) from * a.unit, (size_t) n * a.unit); ++i; }
    }
    // the pool's size for `total` positions: doubling while small, then in steps
    int kv_pool_level(int total) const {
        int cap = KV_STEP;
        while (cap < total) cap *= 2;
        if (cap - total > 2 * KV_STEP) cap = (total + 2 * KV_STEP - 1) / (2 * KV_STEP) * (2 * KV_STEP);
        return kv_round(std::min(cap, opt.n_ctx));
    }
    int kv_seq_level(int need) const { return kv_round(std::min((need + KV_STEP - 1) / KV_STEP * KV_STEP, opt.n_ctx)); }
    // The bound sequence gets room for `need` positions (and gives room back when it holds far
    // more): the ranges are laid out again one behind the other, and the pool follows their sum.
    void kv_need(int need, bool may_shrink = false) {
        if (!kv_unit) return;                  // fp32 caches: one sequence, full size
        Seq & q = seqs[bound];
        if (need <= q.kv_cap && !(may_shrink && q.kv_cap >= kv_seq_level(need) + 2 * KV_STEP)) return;
        kv_layout(bound, need);
    }
    void kv_layout(int who, int need) {        // who < 0: only close the gaps
        seq_store();
        CU(cudaDeviceSynchronize());
        const int limit = kv_elastic ? kv_round(opt.n_ctx) : kv_cap;
        std::vector<int> order;
        for (int s = 0; s < (int) seqs.size(); ++s) if (seqs[s].kv_cap > 0 || s == who) order.push_back(s);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return (seqs[a].kv_cap > 0 ? seqs[a].kv_base : INT_MAX) < (seqs[b].kv_cap > 0 ? seqs[b].kv_base : INT_MAX); });
        const auto used = [&](int s) { return seqs[s].kv_cap > 0 ? std::min(seqs[s].kv_cap, std::max(seqs[s].n_pos, seqs[s].mtp_pos) + 1) : 0; };
        std::vector<int> cap(seqs.size(), 0);
        long total = 0;
        if (who >= 0) need = std::max(need, used(who));
        for (int s : order) { cap[s] = s == who ? kv_seq_level(need) : seqs[s].kv_cap; total += cap[s]; }
        if (total > limit) {                   // tight: the others keep only what they use
            total = 0;
            for (int s : order) { if (s != who) cap[s] = std::min(cap[s], kv_round(used(s) + 64)); total += cap[s]; }
            if (total > limit && who >= 0) { total -= cap[who]; cap[who] = kv_round(need); total += cap[who]; }
            if (total > limit) throw std::runtime_error("context full: the conversations together need " + std::to_string(total) + " positions, the context holds " + std::to_string(limit));
        }
        int extent = 0;
        for (int s : order) if (seqs[s].kv_cap > 0) extent = std::max(extent, seqs[s].kv_base + used(s));
        if (kv_elastic && kv_pool_level((int) total) > kv_cap) kv_resize(kv_pool_level((int) total), extent);
        std::vector<int> base(seqs.size(), 0);
        int at = 0;
        for (int s : order) { base[s] = at; at += cap[s]; }
        for (int s : order) if (seqs[s].kv_cap > 0 && base[s] < seqs[s].kv_base) kv_move(seqs[s].kv_base, base[s], used(s));          // down, lowest first
        for (size_t i = order.size(); i-- > 0;) { const int s = order[i]; if (seqs[s].kv_cap > 0 && base[s] > seqs[s].kv_base) kv_move(seqs[s].kv_base, base[s], used(s)); }
        for (int s : order) {
            const int u = used(s);
            const bool fresh = seqs[s].kv_cap == 0 || base[s] != seqs[s].kv_base || cap[s] > seqs[s].kv_cap;
            seqs[s].kv_base = base[s]; seqs[s].kv_cap = cap[s];
            if (fresh) kv_clear(base[s] + u, base[s] + cap[s]);
        }
        if (kv_elastic && kv_pool_level((int) total) < kv_cap) kv_resize(kv_pool_level((int) total), (int) total);
        kv_point(seqs[bound].kv_base);
        CU(cudaDeviceSynchronize());
    }
    // the cache gets room for `cap` positions; the first `keep` positions survive
    void kv_resize(int cap, int keep) {
        if (!kv_elastic || cap == kv_cap) return;
        CU(cudaDeviceSynchronize());
        keep = std::min(kv_round(keep), std::min(cap, kv_cap));
        const auto arrs = kv_arrays();
        const int old = kv_cap;
        const std::vector<uint8_t *> src = kv_org;
        auto move = [&](size_t i) { dev_move(kv_org[i], src[i], (size_t) keep * arrs[i].unit); };
        if (cap > old) {                       // grows: every array moves down, the first one first
            xc_set_gap(kv_gap_for(cap));
            kv_bind(cap);
            for (size_t i = 0; i < arrs.size(); ++i) move(i);
        } else {                               // shrinks: every array moves up, the last one first
            kv_bind(cap);
            for (size_t i = arrs.size(); i-- > 0;) move(i);
            xc_set_gap(kv_gap_for(cap));
        }
        kv_cap = cap;
        kv_clear(keep, cap);
        CU(cudaDeviceSynchronize());
    }
    // the KV cache covers `gap` slots now: the experts in the way leave, or freed slots join the cache
    void xc_set_gap(int gap) {
        const int d = gap - xc_gap;
        if (d) xc_drain(true);
        if (d > 0) {
            if (d > xc_fixed) throw std::runtime_error("no room for the KV cache");
            for (int sl = xc_fixed - d; sl < xc_fixed; ++sl) {
                if (xc_owner[sl] < 0) continue;
                if (lent) lent_keys.push_back(xc_owner[sl]);
                xc_slot_of[xc_owner[sl]] = -1; xc_owner[sl] = -1;
            }
            if (!lent) {                       // the arena's slots keep their place and get the numbers below
                for (int sl = xc_fixed; sl < xc_slots; ++sl) {
                    xc_owner[sl - d] = xc_owner[sl]; xc_owner[sl] = -1;
                    if (xc_owner[sl - d] >= 0) xc_slot_of[xc_owner[sl - d]] = sl - d;
                }
                xc_filled -= std::clamp(xc_filled - (xc_fixed - d), 0, d);
            } else {
                xc_all -= d;
                xc_filled = std::min(xc_filled, xc_slots - d);
            }
            xc_slots -= d; xc_fixed -= d; xc_gap = gap;
        } else if (d < 0) {
            const int e = -d, fixed0 = xc_fixed, filled0 = xc_filled;
            if (!lent) {
                for (int sl = xc_slots; sl-- > fixed0;) {
                    xc_owner[sl + e] = xc_owner[sl]; xc_owner[sl] = -1;
                    if (xc_owner[sl + e] >= 0) xc_slot_of[xc_owner[sl + e]] = sl + e;
                }
            } else xc_all += e;
            xc_slots += e; xc_fixed += e; xc_gap = gap;
            if (!lent && filled0 > fixed0) {   // the new slots are filled from the top, so that the used slots stay one block
                int top = filled0 + e - 1;
                for (int h = fixed0; h < fixed0 + e && top >= fixed0 + e; ++h, --top) {
                    CU(cudaMemcpy(xc_pool + (size_t) phys(h) * xc_slot_bytes, xc_pool + (size_t) phys(top) * xc_slot_bytes,
                                  xc_slot_bytes, cudaMemcpyDeviceToDevice));
                    xc_owner[h] = xc_owner[top]; xc_owner[top] = -1;
                    xc_slot_of[xc_owner[h]] = h;
                }
            }
        }
    }

    // one MXFP4 matrix: [rows][nblk][17 B] -> nibbles [rows][nblk][16 B] + exponents [rows][nblk]
    // ---- the down file: every expert's down matrix stored by columns. The input of a down matrix
    // comes out of a squared ReLU and is mostly exact zeros (86 % measured), so only the columns
    // of the other entries are read: 0.3 MB instead of 1.7 MB per call, on the CPU and the GPU.
    // Once the file is there, the down matrices in the GGUF are not read any more.
    bool td = false;
    const uint8_t * td_map = nullptr; size_t td_size = 0;
    struct DownHdr { char magic[8]; uint64_t model_size; uint32_t n_layers, n_expert, n_lat, nff; uint32_t layer[64]; };
    void open_down_file() {
        if (opt.down_file.empty()) return;
        int nff = 0; std::vector<int> ids;
        for (int il = 0; il < (int) layers.size(); ++il) if (layers[il].n_ff_exp) { ids.push_back(il); nff = layers[il].n_ff_exp; }
        if (ids.empty() || ids.size() > 64 || n_lat % 256 || nff % 1024) { fprintf(stderr, "down file: not for these expert sizes\n"); return; }
        const size_t dn_sz = (size_t) n_lat * (nff / 32) * 17, per_layer = (size_t) n_expert * dn_sz;
        const auto try_map = [&]() -> bool {
            FILE * f = fopen(opt.down_file.c_str(), "rb");
            if (!f) return false;
            DownHdr h;
            bool ok = fread(&h, sizeof h, 1, f) == 1 && !memcmp(h.magic, "NCDOWNT1", 8) && h.model_size == gg.size() &&
                      h.n_expert == (uint32_t) n_expert && h.n_lat == (uint32_t) n_lat && h.nff == (uint32_t) nff && h.n_layers <= 64;
            fseek(f, 0, SEEK_END);
            ok = ok && (size_t) ftell(f) == 4096 + h.n_layers * per_layer;
            std::vector<long> at(layers.size(), -1);
            if (ok) for (uint32_t i = 0; i < h.n_layers; ++i) if (h.layer[i] < layers.size()) at[h.layer[i]] = (long) i;
            if (ok) for (int il : ids) ok = ok && at[il] >= 0;
            if (ok) {
                td_size = 4096 + h.n_layers * per_layer;
                void * m = mmap(nullptr, td_size, PROT_READ, MAP_SHARED, fileno(f), 0);
                ok = m != MAP_FAILED;
                if (ok) { td_map = (const uint8_t *) m; for (int il : ids) layers[il].down_t = td_map + 4096 + (size_t) at[il] * per_layer; }
            }
            fclose(f);
            return ok;
        };
        if (!try_map()) {
            const std::string tmp = opt.down_file + ".tmp";
            FILE * f = fopen(tmp.c_str(), "wb");
            if (!f) { fprintf(stderr, "down file: %s is missing or not for this model, and cannot be written: running without\n", opt.down_file.c_str()); return; }
            fprintf(stderr, "down file: writing %s (%.1f GB, once)\n", opt.down_file.c_str(), (4096 + ids.size() * per_layer) / 1e9);
            const double t0 = now_ms();
            std::vector<uint8_t> hb(4096, 0);
            DownHdr h{};
            memcpy(h.magic, "NCDOWNT1", 8); h.model_size = gg.size(); h.n_layers = (uint32_t) ids.size();
            h.n_expert = (uint32_t) n_expert; h.n_lat = (uint32_t) n_lat; h.nff = (uint32_t) nff;
            for (size_t i = 0; i < ids.size(); ++i) h.layer[i] = (uint32_t) ids[i];
            memcpy(hb.data(), &h, sizeof h);
            bool ok = fwrite(hb.data(), 1, 4096, f) == 4096;
            const int chunk = 64;                                   // experts per write
            std::vector<uint8_t> buf((size_t) chunk * dn_sz);
            for (size_t i = 0; i < ids.size() && ok; ++i) {
                const uint8_t * src = layers[ids[i]].down_exps;
                for (int e0 = 0; e0 < n_expert && ok; e0 += chunk) {
                    const int n = std::min(chunk, n_expert - e0);
                    pool.parallel_for(n, [&](int k) { mxfp4_transpose(src + (size_t) (e0 + k) * dn_sz, n_lat, nff, buf.data() + (size_t) k * dn_sz); });
                    ok = fwrite(buf.data(), dn_sz, n, f) == (size_t) n;
                }
                madvise((void *) src, per_layer, MADV_DONTNEED);    // not needed again: the page cache may let go of it
            }
            ok = fclose(f) == 0 && ok;
            if (!ok || rename(tmp.c_str(), opt.down_file.c_str()) != 0 || !try_map()) {
                fprintf(stderr, "down file: writing failed, running without\n"); remove(tmp.c_str()); return;
            }
            fprintf(stderr, "down file: written in %.0f s\n", (now_ms() - t0) / 1000);
        }
        td = true;
    }
    const uint8_t * down_src(const Layer & l) const { return td ? l.down_t : l.down_exps; }
    // an expert's two matrices in the slot layout
    void stage_expert(const Layer & l, int e, uint8_t * stage) const {
        const size_t dn_sz = xc_slot_bytes - xc_down_off;
        repack(l.up_exps + e * xc_down_off, stage, xc_nff, n_lat / 32);
        if (td) memcpy(stage + xc_down_off, l.down_t + e * dn_sz, dn_sz);
        else repack(l.down_exps + e * dn_sz, stage + xc_down_off, n_lat, xc_nff / 32);
    }

    static void repack(const uint8_t * src, uint8_t * dst, int rows, int nblk) {
        uint8_t * nib = dst;
        uint8_t * ex = dst + (size_t) rows * nblk * 16;
        const size_t n = (size_t) rows * nblk;
        for (size_t b = 0; b < n; ++b, src += 17) {
            ex[b] = src[0];
            memcpy(nib + b * 16, src + 1, 16);
        }
    }

    void upload_expert(int key, int slot) {
        const double t0 = now_ms();
        const Layer & l = layers[key / n_expert];
        const int e = key % n_expert;
        stage_expert(l, e, xc_stage);
        CU(cudaMemcpy(xc_pool + (size_t) phys(slot) * xc_slot_bytes, xc_stage, xc_slot_bytes, cudaMemcpyHostToDevice));
        if (xc_owner[slot] >= 0) xc_slot_of[xc_owner[slot]] = -1;
        xc_owner[slot] = key;
        xc_slot_of[key] = slot;
        ++tm.expert_uploads;
        tm.upload_ms += now_ms() - t0;
    }

    // ---- uploads in the background: a thread copies an expert to its slot while the model
    // keeps running. The slot is not used (xc_slot_of = -2) until the copy is complete, and
    // uploads start only between forward passes, when no kernel reads the slot's old content.
    struct XuJob { int key, slot; uint8_t * dst; };
    std::thread xu_thread;
    std::mutex xu_mu;
    std::condition_variable xu_cv, xu_idle;
    std::deque<XuJob> xu_q;
    std::vector<XuJob> xu_done;
    bool xu_busy = false, xu_stop = false;
    std::vector<char> xc_pending;              // per slot: an upload is on its way
    void xu_loop() {
        cudaStream_t st; uint8_t * stage;
        if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess || cudaMallocHost((void **) &stage, xc_slot_bytes) != cudaSuccess) {
            fprintf(stderr, "expert uploader: no stream\n"); abort();
        }
        for (;;) {
            XuJob j;
            {
                std::unique_lock<std::mutex> lk(xu_mu);
                xu_cv.wait(lk, [&] { return xu_stop || !xu_q.empty(); });
                if (xu_stop) break;
                j = xu_q.front(); xu_q.pop_front(); xu_busy = true;
            }
            const Layer & l = layers[j.key / n_expert];
            const int e = j.key % n_expert;
            stage_expert(l, e, stage);
            if (cudaMemcpyAsync(j.dst, stage, xc_slot_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) {
                fprintf(stderr, "expert uploader: copy failed\n"); abort();
            }
            { std::lock_guard<std::mutex> lk(xu_mu); xu_done.push_back(j); xu_busy = false; }
            xu_idle.notify_all();
        }
        cudaFreeHost(stage); cudaStreamDestroy(st);
    }
    void xc_enqueue(int key, int slot) {
        if (!xu_thread.joinable()) xu_thread = std::thread([this] { xu_loop(); });
        if (xc_owner[slot] >= 0) xc_slot_of[xc_owner[slot]] = -1;
        xc_owner[slot] = key; xc_slot_of[key] = -2; xc_pending[slot] = 1;
        { std::lock_guard<std::mutex> lk(xu_mu); xu_q.push_back({key, slot, xc_pool + (size_t) phys(slot) * xc_slot_bytes}); }
        xu_cv.notify_one();
        ++tm.expert_uploads;
    }
    // finished uploads become usable; wait = true: all of them
    void xc_drain(bool wait) {
        if (!xu_thread.joinable()) return;
        std::vector<XuJob> done;
        {
            std::unique_lock<std::mutex> lk(xu_mu);
            if (wait) xu_idle.wait(lk, [&] { return xu_q.empty() && !xu_busy; });
            done.swap(xu_done);
        }
        for (const XuJob & j : done) {
            xc_pending[j.slot] = 0;
            if (xc_owner[j.slot] == j.key) xc_slot_of[j.key] = j.slot;
        }
    }
    size_t xu_backlog() { std::lock_guard<std::mutex> lk(xu_mu); return xu_q.size(); }

    // after a forward pass: count the uses; the experts that were missing and are now hotter than
    // the coldest cached ones take their slots
    void cache_token(int B) {
        if (xc_slots == 0) { tok_keys.clear(); return; }
        xc_drain(false);
        fast_age(B);
        for (int key : tok_keys) { xc_count[key] += 1.0f; xc_fast[key] += xc_inc; }
        std::sort(tok_keys.begin(), tok_keys.end());
        tok_keys.erase(std::unique(tok_keys.begin(), tok_keys.end()), tok_keys.end());
        static thread_local std::vector<int> cand, vict;
        cand.clear();
        for (int key : tok_keys) if (xc_slot_of[key] == -1) cand.push_back(key);
        tok_keys.clear();
        if (cand.empty() || lent || xu_backlog() > 256) return;
        std::sort(cand.begin(), cand.end(), [&](int a, int b) { return xc_fast[a] > xc_fast[b]; });
        int budget = xc_budget + B / 2;
        bool have_vict = false; size_t vi = 0;
        for (int key : cand) {
            if (budget-- <= 0) break;
            if (xc_filled < xc_slots) { xc_enqueue(key, xc_filled++); continue; }
            if (!have_vict) {                  // the coldest slots, coldest first
                vict.clear();
                for (int sl = 0; sl < xc_slots; ++sl) if (!xc_pending[sl] && xc_owner[sl] >= 0) vict.push_back(sl);
                const size_t n = std::min(vict.size(), (size_t) budget + 1);
                std::partial_sort(vict.begin(), vict.begin() + n, vict.end(), [&](int a, int b) { return xc_fast[xc_owner[a]] < xc_fast[xc_owner[b]]; });
                vict.resize(n); have_vict = true;
            }
            if (vi >= vict.size() || xc_fast[key] <= xc_thr * xc_fast[xc_owner[vict[vi]]] + xc_add * xc_inc) break;
            xc_enqueue(key, vict[vi++]);
        }
    }
    // after a prompt, or when slots became free: the hottest experts that are not cached take the
    // free slots and replace colder cached ones (in the background)
    void xc_rerank() {
        if (xc_slots == 0) return;
        xc_drain(true);
        std::vector<int> in, out;
        for (int k = 0; k < (int) xc_fast.size(); ++k) if (xc_slot_of[k] < 0 && xc_fast[k] > 0.0f) out.push_back(k);
        for (int sl = 0; sl < xc_filled; ++sl) in.push_back(sl);
        std::sort(out.begin(), out.end(), [&](int a, int b) { return xc_fast[a] > xc_fast[b]; });
        std::sort(in.begin(), in.end(), [&](int a, int b) { return xc_fast[xc_owner[a]] < xc_fast[xc_owner[b]]; });
        size_t vi = 0;
        for (int key : out) {
            if (xc_filled < xc_slots) { xc_enqueue(key, xc_filled++); continue; }
            if (vi >= in.size() || xc_fast[key] <= xc_thr * xc_fast[xc_owner[in[vi]]] + xc_add * xc_inc) break;
            xc_enqueue(key, in[vi++]);
        }
    }
    void age_counts(uint64_t n) {
        const uint64_t before = aged_tokens;
        aged_tokens += n;
        for (uint64_t h = (aged_tokens >> 11) - (before >> 11); h > 0; --h) for (float & c : xc_count) c *= 0.5f;
    }
    void load_hot_file() {
        FILE * f = fopen(opt.hot_file.c_str(), "rb");
        if (!f) return;
        const double t0 = now_ms();
        struct Rec { uint32_t key; float count; } r;
        while (fread(&r, sizeof(r), 1, f) == 1) {
            if (r.key >= xc_count.size() || !layers[r.key / n_expert].n_ff_exp) continue;
            xc_count[r.key] = r.count;
            if (xc_filled < xc_slots && xc_slot_of[r.key] < 0) upload_expert((int) r.key, xc_filled++);
        }
        fclose(f);
        // a faint start for the short-lived counts: the list's order, worth at most two uses
        float top = 0.0f;
        for (float c : xc_count) top = std::max(top, c);
        if (top > 0) for (size_t k = 0; k < xc_count.size(); ++k) xc_fast[k] = 2.0f * xc_inc * xc_count[k] / top;
        fprintf(stderr, "expert cache: preloaded %d experts in %.1f s\n", xc_filled, (now_ms() - t0) / 1000);
    }

    void save_hot_file() {
        if (opt.hot_file.empty() || xc_count.empty()) return;
        std::vector<uint32_t> keys;
        for (uint32_t k = 0; k < xc_count.size(); ++k) if (xc_count[k] > 0.25f) keys.push_back(k);
        std::sort(keys.begin(), keys.end(), [&](uint32_t a, uint32_t b) { return xc_count[a] > xc_count[b]; });
        const std::string tmp = opt.hot_file + ".tmp";
        FILE * f = fopen(tmp.c_str(), "wb");
        if (!f) return;
        for (uint32_t k : keys) { struct { uint32_t key; float count; } r = {k, xc_count[k]}; fwrite(&r, sizeof(r), 1, f); }
        fclose(f);
        rename(tmp.c_str(), opt.hot_file.c_str());
    }

    // ---- kernel launch helpers
    bool fake_hits = getenv("NC_FAKE_HITS") != nullptr;   // every expert call counts as cached (GPU-only cost)
    int mm_nr = getenv("NC_MM_NR") ? atoi(getenv("NC_MM_NR")) : 0;   // rows per warp in the FP8 matmul (0: by batch)
    int mm_bd = getenv("NC_MM_BD") ? atoi(getenv("NC_MM_BD")) : 0;   // threads per block there (0: by batch)
    // y[t] = W x[t] for B tokens (rows of x: xs apart, rows of y: ys apart)
    template <int NB> void mm_part(const Mat & m, const float * x, int xs, float * y, int ys, int groups) {
        const dim3 grid((m.rows + 7) / 8, groups);
        if (m.type == T_FP8) {
            // one token: a warp per row and per block reads fastest (the launch winds up and down quicker);
            // several tokens: two rows per warp, so that a loaded activation feeds two products
            const int nr = mm_nr ? mm_nr : NB == 1 ? 1 : 2, bd = mm_bd ? mm_bd : NB == 1 ? 32 : 256;
            const int wpb = bd / 32;
            const dim3 g4((m.rows + wpb * nr - 1) / (wpb * nr), groups);
            const uint8_t * w = (const uint8_t *) m.p;
            switch (nr) {
                case 1:  k_mm_fp8<1, NB><<<g4, bd>>>(w, m.ex, x, xs, y, ys, m.rows, m.cols); break;
                case 2:  k_mm_fp8<2, NB><<<g4, bd>>>(w, m.ex, x, xs, y, ys, m.rows, m.cols); break;
                default: k_mm_fp8<4, NB><<<g4, bd>>>(w, m.ex, x, xs, y, ys, m.rows, m.cols); break;
            }
        } else if (m.type == T_BF16) {
            k_mm_bf16<NB><<<grid, 256>>>((const uint16_t *) m.p, x, xs, y, ys, m.rows, m.cols, ref_round);
        } else {
            k_mm_f32<NB><<<grid, 256>>>((const float *) m.p, x, xs, y, ys, m.rows, m.cols);
        }
    }
    // ---- large batches: cuBLAS on tensor cores. The matrix is expanded to fp16 for the call
    // (50 times the arithmetic rate of the kernels above); the result is accumulated in fp32.
    cublasHandle_t cub = nullptr;
    __half * g_w = nullptr, * g_x = nullptr;
    unsigned * g_amax = nullptr;
    float * g_alpha = nullptr, * g_zero = nullptr;
    size_t g_w_cap = 0, g_x_cap = 0;
    float * g_ihs = nullptr, * g_alpha2 = nullptr;   // indexer: head products, scale
    size_t g_ihs_cap = 0;
    float * g_ihs_w = nullptr; size_t g_ihs_w_cap = 0;
    int gemm_min_b = getenv("NC_GEMM_MIN_B") ? atoi(getenv("NC_GEMM_MIN_B")) : 16;   // 0 turns it off

    void gemm_init(size_t w_cap, size_t x_cap) {
        if (gemm_min_b <= 0) return;
        if (cublasCreate(&cub) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasCreate failed");
        cublasSetPointerMode(cub, CUBLAS_POINTER_MODE_DEVICE);
        g_w_cap = w_cap; g_x_cap = x_cap;
        g_w = dalloc<__half>(w_cap); g_x = dalloc<__half>(x_cap);
        g_amax = dalloc<unsigned>(1); g_alpha = dalloc<float>(1); g_zero = dalloc<float>(1);
        g_alpha2 = dalloc<float>(1);
        // head products of the indexer: a few queries here, a large block for the wide prefill in its arena
        g_ihs_cap = std::max<size_t>((size_t) 4 << 20, (size_t) 8 * idx_heads * opt.n_ctx);
        g_ihs = dalloc<float>(g_ihs_cap);
    }
    static int kind_of(const Mat & m) { return m.type == T_FP8 ? 0 : m.type == T_BF16 ? 1 : 2; }
    bool mm_gemm(const Mat & m, const float * x, int xs, float * y, int ys, int B) {
        const size_t n = (size_t) m.rows * m.cols;
        if (!cub || B < gemm_min_b || n > g_w_cap || (size_t) B * m.cols > g_x_cap) return false;
        const int kind = kind_of(m);
        if (m.gscale == 0.0f) {                       // once per matrix
            CU(cudaMemset(g_amax, 0, sizeof(unsigned)));
            k_w_absmax<<<1024, 256>>>(m.p, m.ex, kind, n, g_amax);
            float mx = 0.0f;
            CU(cudaMemcpy(&mx, g_amax, sizeof(float), cudaMemcpyDeviceToHost));
            m.gscale = mx > 0.0f ? ldexpf(1.0f, 7 - ilogbf(mx)) : 1.0f;
        }
        k_w_to_half<<<nb(n), 256>>>(m.p, m.ex, kind, n, m.gscale, g_w);
        CU(cudaMemsetAsync(g_amax, 0, sizeof(unsigned)));
        k_x_absmax<<<std::min<unsigned>(1024, nb((size_t) B * m.cols)), 256>>>(x, xs, m.cols, B, g_amax);
        k_x_to_half<<<nb((size_t) B * m.cols), 256>>>(x, xs, m.cols, B, g_amax, 1.0f / m.gscale, g_x, g_alpha);
        // y [B][ys] = W x: column-major, the stored matrix is W^T (cols x rows)
        const cublasStatus_t st = cublasGemmEx(cub, CUBLAS_OP_T, CUBLAS_OP_N, m.rows, B, m.cols, g_alpha, g_w, CUDA_R_16F, m.cols,
                                               g_x, CUDA_R_16F, m.cols, g_zero, y, CUDA_R_32F, ys, CUBLAS_COMPUTE_32F,
                                               CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasGemmEx failed: " + std::to_string((int) st));
        return true;
    }

    void mm(const Mat & m, const float * x, int xs, float * y, int ys, int B) {
        if (mm_gemm(m, x, xs, y, ys, B)) return;
        if (profile) prof_bytes += (double) m.rows * m.cols * (m.type == T_FP8 ? 1.03125 : m.type == T_BF16 ? 2 : 4);
        int t = 0;
        if (B == 3) { mm_part<3>(m, x, xs, y, ys, 1); return; }   // one read of the matrix for a pass with two guesses
        if (int g = (B - t) / 8) { mm_part<8>(m, x + (size_t) t * xs, xs, y + (size_t) t * ys, ys, g); t += g * 8; }
        if (int g = (B - t) / 4) { mm_part<4>(m, x + (size_t) t * xs, xs, y + (size_t) t * ys, ys, g); t += g * 4; }
        if (int g = (B - t) / 2) { mm_part<2>(m, x + (size_t) t * xs, xs, y + (size_t) t * ys, ys, g); t += g * 2; }
        if (B - t)               { mm_part<1>(m, x + (size_t) t * xs, xs, y + (size_t) t * ys, ys, 1); }
    }
    static unsigned nb(size_t n) { return (unsigned) ((n + 255) / 256); }
    void read(const float * w, const float * nw, float * out, int B) {
        k_read<<<B, 1024>>>(streams, w, nw, out, E, S, rms_eps);
    }
    void write(const Layer & l, const float * mix, const float * w, const float * u, int B) {
        if (abl_r && abl_on[abl_idx((int) (&l - layers.data()))]) {
            const int split = B <= 16 ? abl_split : 1;     // few tokens: as many blocks as the plain write uses
            k_write_abl<<<B * split, 256>>>(streams, mix, w, u, abl_dir((int) (&l - layers.data())), abl_scale, E, S, split);
        }
        else k_write<<<nb((size_t) B * E), 256>>>(streams, mix, w, u, B * E, S);
    }

    // ---- ablation (--ablate): one direction is taken out of the token embedding and of every
    // layer output before it is written to the streams. A write mixes the streams with the same
    // coefficients for every element, so a direction that is never written is never there:
    // the same as orthogonalizing the embedding and every output projection against it.
    float * abl_r = nullptr;       // [abl_n][E] unit vectors; nullptr: off
    int abl_n = 0;                 // 1: one direction for all layers, n_layer: one per layer
    float abl_scale = 1.0f;
    int abl_split = getenv("NC_ABL_SPLIT") ? atoi(getenv("NC_ABL_SPLIT")) : 12;
    std::vector<char> abl_on;      // per direction: not zero (in a per-layer file a zero vector leaves that layer as it is)
    int abl_idx(int il) const { return abl_n == 1 ? 0 : std::min(il, abl_n - 1); }
    const float * abl_dir(int il) const { return abl_r + (size_t) abl_idx(il) * E; }
    void ablate(float * u, int B, int il) {
        if (abl_r && abl_on[abl_idx(il)]) k_ablate<<<B, 1024>>>(u, abl_dir(il), abl_scale, E);
    }
    void load_ablation() {
        if (opt.ablate_file.empty() || opt.ablate_scale == 0.0f) return;
        FILE * f = fopen(opt.ablate_file.c_str(), "rb");
        if (!f) throw std::runtime_error("ablation: cannot open " + opt.ablate_file);
        uint32_t hd[4] = {0, 0, 0, 0};
        std::vector<float> r;
        bool ok = fread(hd, 4, 4, f) == 4 && hd[0] == 0x4241434eu /* "NCAB" */ && hd[1] == 1;
        if (ok && (int) hd[2] != E) { fclose(f); throw std::runtime_error("ablation: " + opt.ablate_file + " is for n_embd " + std::to_string(hd[2]) + ", the model has " + std::to_string(E)); }
        if (ok && hd[3] != 1 && (int) hd[3] != n_layer) { fclose(f); throw std::runtime_error("ablation: " + opt.ablate_file + " holds " + std::to_string(hd[3]) + " directions; 1 or " + std::to_string(n_layer) + " (one per layer) are possible"); }
        if (ok) {
            r.resize((size_t) hd[3] * E);
            ok = fread(r.data(), sizeof(float), r.size(), f) == r.size() && fgetc(f) == EOF;
        }
        fclose(f);
        if (!ok) throw std::runtime_error("ablation: " + opt.ablate_file + " is not an .abl file (version 1) or is cut off");
        for (uint32_t k = 0; k < hd[3]; ++k) {
            double ss = 0.0;
            for (int i = 0; i < E; ++i) ss += (double) r[(size_t) k * E + i] * r[(size_t) k * E + i];
            if (!std::isfinite(ss)) throw std::runtime_error("ablation: direction " + std::to_string(k) + " in " + opt.ablate_file + " is not finite");
            abl_on.push_back(ss > 1e-20);
            if (!abl_on.back()) continue;
            const double sc = 1.0 / std::sqrt(ss);
            for (int i = 0; i < E; ++i) r[(size_t) k * E + i] = (float) (r[(size_t) k * E + i] * sc);
        }
        const int n_on = (int) std::count(abl_on.begin(), abl_on.end(), (char) 1);
        if (n_on == 0) throw std::runtime_error("ablation: " + opt.ablate_file + " holds only zero vectors");
        abl_n = (int) hd[3];
        abl_scale = opt.ablate_scale;
        abl_r = dalloc<float>(r.size());
        CU(cudaMemcpy(abl_r, r.data(), r.size() * sizeof(float), cudaMemcpyHostToDevice));
        if (abl_n == 1) fprintf(stderr, "ablation: %s, one direction for all layers, scale %g\n", opt.ablate_file.c_str(), abl_scale);
        else fprintf(stderr, "ablation: %s, one direction per layer (%d of %d layers), scale %g\n", opt.ablate_file.c_str(), n_on, abl_n, abl_scale);
    }

    void gdp(Layer & l, int B) {
        // q | k | v into one channel vector, conv + SiLU, then the delta updates
        const bool mid = save_mid && active == 0;       // the state after the first token of a speculative pair
        const int il = (int) (&l - layers.data());
        const size_t cb = (size_t) gC * (gK - 1), sb = (size_t) gH * gV * gD;
        // the state part, once per sequence in the pass: fn(conv state, state, mid conv, mid state, first row, rows)
        const auto each = [&](const auto & fn) {
            if (segs.empty()) { fn(l.conv_state, l.state, mid ? l.sp_conv : nullptr, mid ? l.sp_state : nullptr, 0, B); return; }
            for (const Seg & g : segs)
                fn(seqs[g.seq].conv[il], seqs[g.seq].state[il], g.mid ? l.sp_conv + (size_t) g.sp * SPEC_MAX * cb : nullptr,
                   g.mid ? l.sp_state + (size_t) g.sp * SPEC_MAX * sb : nullptr, g.r0, g.n);
        };
        if (l.w_gdp.p && B < 16) {
            // a few tokens: all six projections in one launch, a row of `big` is q | k | v | gate | alpha | beta
            const int cs = l.w_gdp.rows;
            mm(l.w_gdp, cur, E, big, cs, B);
            prof("gdp proj");
            each([&](float * conv, float * state, float * mc, float * ms, int r0, int n) {
                const float * row = big + (size_t) r0 * cs;
                float * mx = mixed + (size_t) r0 * gC;
                k_gdp_conv<<<nb(gC), 256>>>(conv, l.conv_w, row, mx, gC, gK, n, mc, cs);
                k_gdp_step<<<gH, 1024>>>(state, mx, gC, row + gC + gH * gV, row + gC + gH * gV + gH, l.dt_b, l.ssm_a, row + gC,
                                       l.ssm_norm, gout + (size_t) r0 * gH * gV, gH, gD, gV, gR, rms_eps, n, ms, cs, cs, cs);
            });
            prof("gdp step");
            mm(l.wo, gout, gH * gV, upd, E, B);
            return;
        }
        mm(l.wq, cur, E, big, gC, B);
        mm(l.wk, cur, E, big + l.wq.rows, gC, B);
        mm(l.wv, cur, E, big + l.wq.rows + l.wk.rows, gC, B);
        mm(l.wg, cur, E, gate, gH * gV, B);
        mm(l.alpha, cur, E, alpha, gH, B);
        mm(l.beta, cur, E, beta, gH * gR, B);
        prof("gdp proj");
        if (B >= 16 && !save_mid && segs.empty()) {
            k_gdp_conv<<<nb(gC), 256>>>(l.conv_state, l.conv_w, big, mixed, gC, gK, B, nullptr, gC);
            k_gdp_prep<<<dim3(gH * (gR + 1), B), gD>>>(mixed, gC, alpha, beta, l.dt_b, l.ssm_a, gH, gD, gR);
            k_gdp_chain<<<gH, 1024>>>(l.state, mixed, gC, alpha, beta, gate, gout, gH, gD, gV, gR, B);
            k_gdp_norm<<<dim3(gH, B), gV>>>(gout, l.ssm_norm, gH, gV, rms_eps);
        } else
        each([&](float * conv, float * state, float * mc, float * ms, int r0, int n) {
            float * mx = mixed + (size_t) r0 * gC;
            k_gdp_conv<<<nb(gC), 256>>>(conv, l.conv_w, big + (size_t) r0 * gC, mx, gC, gK, n, mc, gC);
            k_gdp_step<<<gH, 1024>>>(state, mx, gC, alpha + (size_t) r0 * gH, beta + (size_t) r0 * gH * gR, l.dt_b, l.ssm_a,
                                   gate + (size_t) r0 * gH * gV, l.ssm_norm, gout + (size_t) r0 * gH * gV,
                                   gH, gD, gV, gR, rms_eps, n, ms, gH, gH * gR, gH * gV);
        });
        prof("gdp step");
        mm(l.wo, gout, gH * gV, upd, E, B);
    }

    // top-k of the indexer scores for a few queries (see k_topk_hist)
    static constexpr int TK_Q = 16;
    int * tk_hist = nullptr, * tk_cnt = nullptr; uint32_t * tk_sel = nullptr; int tk_nb = 0;
    bool tk_old = getenv("NC_TOPK_OLD") != nullptr, tk_check = getenv("NC_TOPK_CHECK") != nullptr;
    long tk_checked = 0, tk_bad = 0;
    void attention(Layer & l, int B) {
        const int qd = n_head * head_dim;
        mm(l.wq, cur, E, aq, qd, B);
        const bool q8 = l.qk != nullptr;
        if (!q8 && !segs.empty()) throw std::runtime_error("several sequences in a pass need the 8-bit KV cache");
        float * tk = big, * tv = big + (size_t) B * head_dim, * tik = big + (size_t) 2 * B * head_dim;
        mm(l.wk, cur, E, q8 ? tk : l.cache_k + (size_t) pos0 * head_dim, head_dim, B);
        mm(l.wv, cur, E, q8 ? tv : l.cache_v + (size_t) pos0 * head_dim, head_dim, B);
        // indexer key: LayerNorm(W_ik x)
        mm(l.idx_k, cur, E, akv, idx_dim, B);
        k_layer_norm<<<B, 128>>>(akv, l.idx_k_norm, l.idx_k_norm_b, q8 ? tik : l.cache_ik + (size_t) pos0 * idx_dim, idx_dim, ln_eps);
        prof("attn proj");

        // sparse attention (a query keeps its top-k positions by indexer score) once a sequence is longer than top_k
        bool any_sparse = segs.empty() ? pos0 + B > top_k : false;
        for (const Seg & g : segs) any_sparse = any_sparse || g.pos0 + g.n > top_k;
        bool idx_gemm = false;
        if (any_sparse) {
            k_layer_norm<<<B, 1024>>>(cur, l.idx_q_norm, l.idx_q_norm_b, iqn, E, ln_eps);
            mm(l.idx_qb, iqn, E, iq, idx_heads * idx_dim, B);
            mm(l.idx_proj, cur, E, iw, idx_heads, B);
            k_scale<<<nb(B * idx_heads), 256>>>(iw, B * idx_heads, 1.0f / sqrtf((float) (idx_dim * idx_heads)));
            const int n_max = pos0 + B;
            idx_gemm = segs.empty() && cub && B >= gemm_min_b && (size_t) n_max * idx_dim <= g_w_cap && (size_t) B * idx_heads * idx_dim <= g_x_cap;
            if (idx_gemm) {
                if (q8) {
                    k_q8_store<<<B, idx_dim>>>(tik, l.qik, l.sik, pos0, idx_dim);     // the keys of this batch are among those read
                }
                const KVStore cik{l.cache_ik, l.qik, l.sik};
                k_keys_to_half<<<nb((size_t) n_max * idx_dim), 256>>>(cik, idx_dim, n_max, g_w);
                CU(cudaMemsetAsync(g_amax, 0, sizeof(unsigned)));
                const int qc = idx_heads * idx_dim;
                k_x_absmax<<<std::min<unsigned>(1024, nb((size_t) B * qc)), 256>>>(iq, qc, qc, B, g_amax);
                k_x_to_half<<<nb((size_t) B * qc), 256>>>(iq, qc, qc, B, g_amax, 1.0f, g_x, g_alpha2);
            }
            prof("attn proj");
        }
        // the cache part, once per sequence in the pass: rows r0 .. r0+n at positions p00 ..
        const auto part = [&](int r0, int n, int p00) {
        if (q8) {
            k_q8_store<<<n, head_dim>>>(tk + (size_t) r0 * head_dim, l.qk, l.sk, p00, head_dim);
            k_q8_store<<<n, head_dim>>>(tv + (size_t) r0 * head_dim, l.qv, l.sv, p00, head_dim);
            k_q8_store<<<n, idx_dim>>>(tik + (size_t) r0 * idx_dim, l.qik, l.sik, p00, idx_dim);
        }
        const KVStore ck{l.cache_k, l.qk, l.sk}, cv{l.cache_v, l.qv, l.sv}, cik{l.cache_ik, l.qik, l.sik};
        const bool sparse = p00 + n > top_k;
        for (int c0 = 0; c0 < n; c0 += att_cap) {      // the per-query buffers hold att_cap queries
            const int Bc = std::min(att_cap, n - c0), p0 = p00 + c0, rc = r0 + c0;
            const int * idx = nullptr;
            int m_max = p0 + Bc;
            if (sparse) {
                const float * qc = iq + (size_t) rc * idx_heads * idx_dim, * wc = iw + (size_t) rc * idx_heads;
                if (idx_gemm) {
                    // head products as matrix products over all keys, a few queries at a time
                    const int n_keys = p0 + Bc;
                    float * const ihs = lent && g_ihs_w ? g_ihs_w : g_ihs;
                    const size_t ihs_cap = lent && g_ihs_w ? g_ihs_w_cap : g_ihs_cap;
                    const int sub = (int) std::max<size_t>(1, std::min<size_t>(Bc, ihs_cap / ((size_t) idx_heads * n_keys)));
                    for (int s0 = 0; s0 < Bc; s0 += sub) {
                        const int Bs = std::min(sub, Bc - s0), nk = p0 + s0 + Bs;
                        const cublasStatus_t st = cublasGemmEx(cub, CUBLAS_OP_T, CUBLAS_OP_N, nk, Bs * idx_heads, idx_dim, g_alpha2,
                            g_w, CUDA_R_16F, idx_dim, g_x + (size_t) (c0 + s0) * idx_heads * idx_dim, CUDA_R_16F, idx_dim,
                            g_zero, ihs, CUDA_R_32F, nk, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                        if (st != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasGemmEx (indexer) failed: " + std::to_string((int) st));
                        k_indexer_combine<<<dim3((nk + 255) / 256, Bs), 256>>>(ihs, nk, wc + (size_t) s0 * idx_heads,
                            iscore + (size_t) s0 * opt.n_ctx, opt.n_ctx, p0 + s0, idx_heads);
                    }
                } else
                k_indexer_scores<<<dim3((p0 + Bc + IDX_CHUNK - 1) / IDX_CHUNK, Bc), 256>>>(
                    cik, qc, wc, iscore, opt.n_ctx, p0);
                prof("attn indexer");
                if (Bc <= TK_Q && tk_hist && !tk_old) {
                    // a few queries (generation): the selection on the whole card instead of one block per query
                    const int nblk = (p0 + Bc + TK_CH - 1) / TK_CH;
                    for (int pass = 0; pass < 3; ++pass) {
                        k_topk_hist<<<dim3(nblk, Bc), 256>>>(iscore, opt.n_ctx, p0, tk_sel, pass, tk_hist);
                        k_topk_pick<<<Bc, 1024>>>(tk_hist, tk_sel, pass, top_k);
                    }
                    k_topk_count<<<dim3(nblk, Bc), 256>>>(iscore, opt.n_ctx, p0, tk_sel, tk_cnt, tk_nb);
                    k_topk_offsets<<<Bc, 32>>>(tk_cnt, tk_nb, nblk, tk_sel, top_k);
                    k_topk_write<<<dim3(nblk, Bc), 256>>>(iscore, opt.n_ctx, p0, tk_sel, tk_cnt, tk_nb, top_k, att_idx, att_m);
                    if (tk_check) {            // NC_TOPK_CHECK=1: against the one-block kernel
                        std::vector<int> a((size_t) Bc * top_k), b((size_t) Bc * top_k), ma(Bc), mb(Bc);
                        CU(cudaMemcpy(a.data(), att_idx, a.size() * sizeof(int), cudaMemcpyDeviceToHost));
                        CU(cudaMemcpy(ma.data(), att_m, ma.size() * sizeof(int), cudaMemcpyDeviceToHost));
                        k_topk_select<<<Bc, 1024>>>(iscore, opt.n_ctx, p0, top_k, att_idx, att_m);
                        CU(cudaMemcpy(b.data(), att_idx, b.size() * sizeof(int), cudaMemcpyDeviceToHost));
                        CU(cudaMemcpy(mb.data(), att_m, mb.size() * sizeof(int), cudaMemcpyDeviceToHost));
                        ++tk_checked;
                        bool same = ma == mb;
                        for (int t = 0; t < Bc && same; ++t) same = std::equal(a.begin() + (size_t) t * top_k, a.begin() + (size_t) t * top_k + ma[t], b.begin() + (size_t) t * top_k);
                        if (!same) ++tk_bad;
                    }
                } else
                k_topk_select<<<Bc, 1024>>>(iscore, opt.n_ctx, p0, top_k, att_idx, att_m);
                prof("attn top-k");
                idx = att_idx;
                m_max = top_k;
            }
            k_attn_scores<<<dim3((m_max + 255) / 256, Bc), 256>>>(ck, aq + (size_t) rc * qd, idx, att_m, top_k, p0, att_logits, m_max,
                                                                  1.0f / sqrtf((float) head_dim));
            prof("attn scores");
            k_attn_softmax<<<dim3(n_head, Bc), 256>>>(att_m, idx != nullptr, p0, att_logits, m_max, n_head);
            CU(cudaMemsetAsync(att_out + (size_t) rc * qd, 0, (size_t) Bc * qd * sizeof(float)));
            k_attn_out<<<dim3((m_max + ATT_SLICE - 1) / ATT_SLICE, Bc), ATT_D>>>(cv, idx, att_m, top_k, p0, att_logits, m_max,
                                                                              att_out + (size_t) rc * qd);
            prof("attn out");
        }
        };
        if (segs.empty()) part(0, B, pos0);
        else {
            for (const Seg & g : segs) { kv_point(seqs[g.seq].kv_base); part(g.r0, g.n, g.pos0); }
            kv_point(seqs[bound].kv_base);
        }
        mm(l.wo, att_out, qd, upd, E, B);
    }

    void dense_ffn(Layer & l, int B) {
        mm(l.ffn_up, cur, E, big, l.n_ff, B);
        k_relu_sqr<<<nb((size_t) B * l.n_ff), 256>>>(big, B * l.n_ff, clamp);
        mm(l.ffn_down, big, l.n_ff, upd, E, B);
    }

    // A MoE layer in three steps, so that the CPU step of one half of a batch can run
    // while the GPU works on the other half:
    //   moe_front: dense parts, routing, GPU experts launched; returns the CPU job
    //   (the job): experts that are not in VRAM, on the thread pool
    //   moe_back:  combine, norm, latent_up
    // the shared expert: needs `cur`, the layer's input after its mixer
    void moe_shared(Layer & l, int B) {
        const int nff = l.n_ff_exp;
        mm(l.up_shexp, cur, E, sh_h, nff, B);
        k_relu_sqr<<<nb((size_t) B * nff), 256>>>(sh_h, B * nff, clamp);
        mm(l.down_shexp, sh_h, nff, sh_o, E, B);
    }
    std::function<double()> moe_front(Layer & l, int B, bool with_shared = true) {
        const int il = (int) (&l - layers.data());
        const int nff = l.n_ff_exp;
        const int ms = n_expert + n_lat;            // row of moe_logits: router logits | latent
        // GPU: router logits + latent from `routed`; shared expert from `cur`
        if (l.w_route.p) mm(l.w_route, routed, E, moe_logits, ms, B);    // router logits | latent in one launch
        else {
            mm(l.gate_inp, routed, E, moe_logits, ms, B);
            mm(l.latent_down, routed, E, moe_logits + n_expert, ms, B);
        }
        if (with_shared) moe_shared(l, B);
        prof("moe dense");
        CU(cudaMemcpy(h_moe, moe_logits, (size_t) B * ms * sizeof(float), cudaMemcpyDeviceToHost));

        // routing on the host: sigmoid scores, the bias only steers the selection.
        // Hot experts run on the GPU from the cache, the rest on the CPU from the page cache.
        // (members, not thread_local: the pool's workers read them)
        miss.clear(); used_keys.clear();
        int * c_slots = h_ctl, * c_xtok = h_ctl + P, * c_tokpair = h_ctl + 2 * P, * c_gpair = h_ctl + 3 * P;
        float * c_wgt = (float *) (h_ctl + 4 * P);
        hits.clear();
        for (int t = 0; t < B; ++t) {
            const float * lg = h_moe + (size_t) t * ms;
            float prob[512], sel[512];
            int order[512];
            for (int e = 0; e < n_expert; ++e) {
                prob[e] = 1.0f / (1.0f + expf(-lg[e]));
                sel[e] = prob[e] + l.exp_probs_b[e];
                order[e] = e;
            }
            std::partial_sort(order, order + n_used, order + n_expert, [&](int a, int b) { return sel[a] > sel[b]; });
            float wsum = 0.0f;
            for (int i = 0; i < n_used; ++i) wsum += prob[order[i]];
            wsum = std::max(wsum, 6.103515625e-5f);
            for (int i = 0; i < n_used; ++i) {
                const int e = order[i];
                const float w = prob[e] / wsum * w_scale;
                const int key = il * n_expert + e;
                used_keys.push_back(key);
                int slot = xc_slots ? xc_slot_of[key] : -1;
                if (slot < 0 && fake_hits) slot = key % xc_slots;   // benchmark only: wrong weights, right cost
                if (slot >= 0) hits.push_back({phys(slot), t, w});
                else miss.push_back({e, t, w});
            }
        }
        // GPU pairs, grouped by expert: runs of one slot are cut into groups of 8, 4, 2, 1
        const int n_hit = (int) hits.size();
        std::sort(hits.begin(), hits.end(), [](const Miss & a, const Miss & b) { return a.e != b.e ? a.e < b.e : a.t < b.t; });
        std::fill(c_tokpair, c_tokpair + (size_t) B * n_used, -1);
        tok_fill.assign(B, 0);
        for (int i = 0; i < n_hit; ++i) {
            c_slots[i] = hits[i].e; c_xtok[i] = hits[i].t; c_wgt[i] = hits[i].w;
            c_tokpair[hits[i].t * n_used + tok_fill[hits[i].t]++] = i;
        }
        int g_off[4], g_cnt[4] = {0, 0, 0, 0};
        static const int g_size[4] = {8, 4, 2, 1};
        {
            int fill = 0;
            for (int c = 0; c < 4; ++c) {
                g_off[c] = fill;
                const int sz = g_size[c];
                int i = 0;
                while (i < n_hit) {                       // each run of one slot
                    int j = i;
                    while (j < n_hit && hits[j].e == hits[i].e) ++j;
                    // the part of the run this class takes: after the larger classes took theirs
                    int done = 0;
                    for (int cc = 0; cc < c; ++cc) done += ((j - i - done) / g_size[cc]) * g_size[cc];
                    const int take = ((j - i - done) / sz) * sz;
                    for (int k = 0; k < take; ++k) c_gpair[fill++] = i + done + k;
                    g_cnt[c] += take / sz;
                    i = j;
                }
            }
        }
        prof("moe route");
        CU(cudaMemcpy(d_ctl, h_ctl, (size_t) 5 * P * sizeof(int), cudaMemcpyHostToDevice));
        const int * d_slots = d_ctl, * d_xtok = d_ctl + P, * d_gpair = d_ctl + 3 * P;
        const float * d_wgt = (const float *) (d_ctl + 4 * P);
        for (int pass = 0; pass < 2 && n_hit; ++pass) {
            // pass 0: h = act(up x); pass 1: out = w * (down h)
            if (pass && td) {       // by columns, only those with a nonzero h: np sums per pair
                k_mxfp4_down_sparse<<<dim3((n_lat / 256) * (nff / 1024), n_hit), 1024>>>(xc_pool, d_slots, xc_slot_bytes, xc_down_off, exp_h, exp_o, n_lat, nff, d_wgt);
                break;
            }
            const int rows = pass ? n_lat : nff, nblk = pass ? nff / 32 : n_lat / 32;
            const size_t off = pass ? xc_down_off : 0;
            const float * x = pass ? exp_h : moe_logits + n_expert;
            const int * xi = pass ? nullptr : d_xtok;
            const int xs = pass ? nff : ms;
            float * y = pass ? exp_o : exp_h;
            const float cl = pass ? 0.0f : clamp;
            const float * wg = pass ? d_wgt : nullptr;
            // rows per warp: 4 for the small groups, 2 for the large ones (register budget)
            const int w4 = rows / 4 / 8, w2 = rows / 2 / 8;      // blocks per group
            if (g_cnt[0]) k_mxfp4_mm<2, 8><<<g_cnt[0] * w2, 256>>>(xc_pool, d_slots, xc_slot_bytes, off, d_gpair + g_off[0], x, xi, xs, y, rows, nblk, cl, wg);
            if (g_cnt[1]) k_mxfp4_mm<4, 4><<<g_cnt[1] * w4, 256>>>(xc_pool, d_slots, xc_slot_bytes, off, d_gpair + g_off[1], x, xi, xs, y, rows, nblk, cl, wg);
            if (g_cnt[2]) k_mxfp4_mm<4, 2><<<g_cnt[2] * w4, 256>>>(xc_pool, d_slots, xc_slot_bytes, off, d_gpair + g_off[2], x, xi, xs, y, rows, nblk, cl, wg);
            if (g_cnt[3]) k_mxfp4_mm<4, 1><<<g_cnt[3] * w4, 256>>>(xc_pool, d_slots, xc_slot_bytes, off, d_gpair + g_off[3], x, xi, xs, y, rows, nblk, cl, wg);
            if (profile && !pass) prof("moe gpu up");
        }
        if (profile) {                               // each expert of the pass is read once
            int n_exp = 0;
            for (int i = 0; i < n_hit; ++i) n_exp += i == 0 || hits[i].e != hits[i - 1].e;
            prof_bytes += (double) n_exp * xc_slot_bytes;
        }
        prof("moe gpu exp");

        tm.expert_calls += (uint64_t) B * n_used; tm.expert_hits += n_hit;
        // CPU pairs, grouped by expert, up to 8 tokens per group. The job only touches
        // what it captured: the sets are swapped while it runs.
        return cpu_job_for(l, B);
    }

    // The experts in `miss` on the CPU, grouped by expert, up to 8 tokens per group; the
    // weighted sums per token end up in h_lat. The job only touches what it captured.
    std::function<double()> cpu_job_for(Layer & l, int B) {
        const int nff = l.n_ff_exp;
        const int ms = n_expert + n_lat;
        const int n_miss = (int) miss.size();
        ws_last_miss = n_miss;
        std::sort(miss.begin(), miss.end(), [](const Miss & a, const Miss & b) { return a.e != b.e ? a.e < b.e : a.t < b.t; });
        miss_h.resize((size_t) n_miss * nff); miss_o.resize((size_t) n_miss * n_lat);
        cpu_groups.clear();
        for (int i = 0; i < n_miss;) {
            int j = i;
            while (j < n_miss && j - i < 8 && miss[j].e == miss[i].e) ++j;
            cpu_groups.push_back({i, j - i});
            i = j;
        }
        const Miss * mv = miss.data();
        const CpuGroup * gv = cpu_groups.data();
        const int G = (int) cpu_groups.size();
        if (td) miss_part.resize((size_t) n_miss * 8 * n_lat);      // up to 8 partial sums per call
        float * mh = miss_h.data(), * mo = miss_o.data(), * mp = miss_part.data();
        const float * hm = h_moe;
        float * hl = h_lat;
        const uint8_t * up = l.up_exps, * dn = down_src(l);
        const bool sparse = td;
        ThreadPool * tp = &pool;
        const int nl = n_lat, ne = n_expert;
        const float cl = clamp;
        double * started = &ws_started;
        return [=]() -> double {
            const double t0 = now_ms();
            *started = t0;
            memset(hl, 0, (size_t) B * nl * sizeof(float));
            if (n_miss == 0) return 0.0;
            const size_t up_sz = (size_t) nff * (nl / 32) * 17;
            const size_t dn_sz = (size_t) nl * (nff / 32) * 17;
            // rows split over the threads; at least 8 pieces per expert, so that no thread is left with a
            // whole expert while the others have run out of work
            const int C = std::clamp(2 * tp->size() / G, 8, 16);
            tp->parallel_for(G * C, [&](int i) {
                const CpuGroup & g = gv[i / C];
                const int c = i % C;
                const int r0 = (int) ((int64_t) nff * c / C), r1 = (int) ((int64_t) nff * (c + 1) / C);
                const float * xs_[8]; float * ys_[8];
                for (int k = 0; k < g.n; ++k) {
                    xs_[k] = hm + (size_t) mv[g.first + k].t * ms + ne;
                    ys_[k] = mh + (size_t) (g.first + k) * nff;
                }
                mxfp4_matvec_multi(up + mv[g.first].e * up_sz, r0, r1, nl / 32, xs_, g.n, ys_);
                for (int k = 0; k < g.n; ++k) relu_sqr_clamp(ys_[k] + r0, r1 - r0, cl);
            });
            if (sparse) {
                // by columns: the columns are split over the threads, each with its own sums
                const int CS = std::clamp(2 * tp->size() / G, 4, 8);
                const int per = (nff / 32 + CS - 1) / CS * 32;
                tp->parallel_for(G * CS, [&](int i) {
                    const CpuGroup & g = gv[i / CS];
                    const int c = i % CS;
                    const int j0 = std::min(nff, c * per), j1 = std::min(nff, (c + 1) * per);
                    for (int k = 0; k < g.n; ++k) {
                        float * o = mp + ((size_t) (g.first + k) * 8 + c) * nl;
                        memset(o, 0, nl * sizeof(float));
                        if (j0 < j1) mxfp4_down_sparse(dn + mv[g.first].e * dn_sz, nl, nff, mh + (size_t) (g.first + k) * nff, j0, j1, o);
                    }
                });
                for (int j = 0; j < n_miss; ++j) {
                    float * o = mo + (size_t) j * nl;
                    memcpy(o, mp + (size_t) j * 8 * nl, nl * sizeof(float));
                    for (int c = 1; c < CS; ++c) { const float * q = mp + ((size_t) j * 8 + c) * nl; for (int r = 0; r < nl; ++r) o[r] += q[r]; }
                }
            } else
            tp->parallel_for(G * C, [&](int i) {
                const CpuGroup & g = gv[i / C];
                const int c = i % C;
                const int r0 = (int) ((int64_t) nl * c / C), r1 = (int) ((int64_t) nl * (c + 1) / C);
                const float * xs_[8]; float * ys_[8];
                for (int k = 0; k < g.n; ++k) {
                    xs_[k] = mh + (size_t) (g.first + k) * nff;
                    ys_[k] = mo + (size_t) (g.first + k) * nl;
                }
                mxfp4_matvec_multi(dn + mv[g.first].e * dn_sz, r0, r1, nff / 32, xs_, g.n, ys_);
            });
            for (int j = 0; j < n_miss; ++j) {
                const float * o = mo + (size_t) j * nl;
                float * acc = hl + (size_t) mv[j].t * nl;
                const float w = mv[j].w;
                for (int i = 0; i < nl; ++i) acc[i] += w * o[i];
            }
            return now_ms() - t0;
        };
    }

    // ---- MoE for large batches: every expert that has tokens runs on the GPU through cuBLAS.
    // Experts in the VRAM cache are used in place; the others are streamed from the page cache
    // through a staging area, a wave of T_WAVE experts at a time.
    static constexpr int T_WAVE = 16;              // experts per wave
    int t_cpu_max = getenv("NC_TURBO_CPU") ? atoi(getenv("NC_TURBO_CPU")) : 32;   // experts with at most this many tokens run on the CPU
    int t_pairs_cap = 0, t_wave_pairs = 0;
    int * t_hctl = nullptr, * t_dctl = nullptr;    // pinned / device: tok[Pt] | tokpair[Pt] | wgt[Pt] (float)
    __half * t_xh = nullptr, * t_hh = nullptr, * t_w = nullptr;
    float * t_h = nullptr, * t_o = nullptr, * t_xinv = nullptr, * t_alpha = nullptr;
    int * t_src = nullptr, * t_shift = nullptr;
    // staging: a ring of buffers, filled by the uploader thread ahead of the GPU
    static constexpr int T_RING = 4;
    uint8_t * t_stage_h[T_RING] = {}, * t_stage_d[T_RING] = {};
    cudaEvent_t t_used[T_RING] = {};               // the GPU has read the buffer
    cudaStream_t t_stream = nullptr;
    struct UpJob { const uint8_t * up, * dn; int n; int e[T_WAVE]; };
    std::vector<UpJob> t_jobs;                     // the stream waves of the current layer, in order
    std::thread t_thread;
    std::mutex t_mu;
    std::condition_variable t_cv;
    long t_queued = 0, t_done = 0, t_consumed = 0; // job counters (all layers), guarded by t_mu
    long t_base = 0;                               // id of t_jobs[0]
    bool t_stop = false;
    std::unique_ptr<ThreadPool> t_pool;
    size_t t_raw = 0;                              // bytes of one expert (up + down), GGUF layout

    bool tprof = getenv("NC_TPROF") != nullptr;    // synchronous timing of the expert waves
    double tp_dec = 0, tp_gemm = 0, tp_gemm_host = 0; long tp_calls = 0;
    double up_wait = 0, up_copy = 0, up_h2d = 0, up_main_wait = 0; size_t up_bytes = 0;
    long t_copied = 0;
    std::thread t_thread2;
    // stage 1: page cache -> pinned buffer of the ring
    void uploader() {
        for (long id = 0;; ++id) {
            UpJob job;
            {
                std::unique_lock<std::mutex> lk(t_mu);
                // the pinned buffer is free once the job that used it before is on the GPU
                t_cv.wait(lk, [&] { return t_stop || (id < t_queued && t_done >= id - T_RING + 1); });
                if (t_stop) return;
                job = t_jobs[id - t_base];
            }
            const int b = (int) (id % T_RING);
            const double u1 = now_ms();
            const size_t raw = t_raw, raw_up = t_raw / 2;
            uint8_t * st = t_stage_h[b];
            t_pool->parallel_for(job.n * 2, [&](int i) {
                const int k = i / 2, ex = job.e[k];
                if (i & 1) nt_copy(st + k * raw + raw_up, job.dn + (size_t) ex * raw_up, raw_up);
                else nt_copy(st + k * raw, job.up + (size_t) ex * raw_up, raw_up);
            });
            up_copy += now_ms() - u1; up_bytes += job.n * raw;
            { std::lock_guard<std::mutex> lk(t_mu); t_copied = id + 1; t_sizes[b] = job.n * raw; }
            t_cv.notify_all();
        }
    }
    size_t t_sizes[T_RING] = {};
    // stage 2: pinned buffer -> device buffer of the ring
    void uploader2() {
        for (long id = 0;; ++id) {
            const int b = (int) (id % T_RING);
            size_t bytes;
            {
                std::unique_lock<std::mutex> lk(t_mu);
                // the device buffer is free once the GPU has read the job that used it before
                t_cv.wait(lk, [&] { return t_stop || (id < t_copied && t_consumed >= id - T_RING + 1); });
                if (t_stop) return;
                bytes = t_sizes[b];
            }
            const double u0 = now_ms();
            if (id >= T_RING) cudaEventSynchronize(t_used[b]);
            const double u2 = now_ms();
            cudaMemcpyAsync(t_stage_d[b], t_stage_h[b], bytes, cudaMemcpyHostToDevice, t_stream);
            cudaStreamSynchronize(t_stream);
            up_wait += u2 - u0; up_h2d += now_ms() - u2;
            { std::lock_guard<std::mutex> lk(t_mu); t_done = id + 1; }
            t_cv.notify_all();
        }
    }

    std::vector<int> t_re; std::vector<float> t_rw;   // routing of the batch: expert and weight per (token, k)

    // Wide prefill: up to w_cap tokens go through a layer as sub-batches of Bcap tokens with
    // their own residual streams, and share one expert pass (each expert is fetched once).
    int w_cap = 0;                                  // tokens per expert pass
    std::vector<float *> w_streams;                 // residual streams of the sub-batches

    Scratch wide_set;                               // the set of the wide prefill (Bcap tokens per sub-batch)
    __half * g_x_wide = nullptr; size_t g_x_wide_cap = 0;
    void wide_alloc() {                             // device memory only through dalloc: runs twice (sizes, then pointers)
        const int K = std::max(1, std::min(opt.n_wide / Bcap, 16));
        w_cap = K * Bcap;
        alloc_scratch(wide_set, Bcap, w_cap);
        w_streams.assign(K, nullptr);
        w_streams[0] = wide_set.streams;
        for (int k = 1; k < K; ++k) w_streams[k] = dalloc<float>((size_t) Bcap * E * S);
        const size_t wide = std::max(gC + gH * gV + gH + gH * gR, 12288);
        g_x_wide_cap = (size_t) Bcap * wide; g_x_wide = dalloc<__half>(g_x_wide_cap);
        g_ihs_w_cap = std::max<size_t>((size_t) 4 << 20, (size_t) 32 * idx_heads * opt.n_ctx);
        g_ihs_w = dalloc<float>(g_ihs_w_cap);
        const size_t Pt = (size_t) w_cap * n_used;
        t_pairs_cap = (int) Pt;
        t_wave_pairs = (int) std::min<size_t>(Pt, 8192);
        t_raw = (size_t) 2 * xc_nff * (n_lat / 32) * 17;
        t_dctl = dalloc<int>(2 * Pt);
        t_xh = dalloc<__half>((size_t) t_wave_pairs * n_lat); t_o = dalloc<float>((size_t) t_wave_pairs * n_lat);
        t_h = dalloc<float>((size_t) t_wave_pairs * xc_nff); t_hh = dalloc<__half>((size_t) t_wave_pairs * xc_nff);
        t_w = dalloc<__half>((size_t) T_WAVE * 2 * xc_nff * n_lat);
        t_xinv = dalloc<float>(1); t_alpha = dalloc<float>(2 * T_WAVE);
        t_src = dalloc<int>(T_WAVE); t_shift = dalloc<int>(2 * T_WAVE);
        for (int b = 0; b < T_RING; ++b) t_stage_d[b] = dalloc<uint8_t>(T_WAVE * t_raw);
    }
    void turbo_start() {
        const size_t Pt = (size_t) w_cap * n_used;
        t_hctl = pinned<int>(2 * Pt);
        for (int b = 0; b < T_RING; ++b) {
            t_stage_h[b] = pinned<uint8_t>(T_WAVE * t_raw);
            CU(cudaEventCreateWithFlags(&t_used[b], cudaEventDisableTiming));
        }
        CU(cudaStreamCreateWithFlags(&t_stream, cudaStreamNonBlocking));   // the default stream must not wait for the copies
        t_pool = std::make_unique<ThreadPool>(getenv("NC_UP_THREADS") ? atoi(getenv("NC_UP_THREADS")) : 3);
        t_thread = std::thread([this] { uploader(); });
        t_thread2 = std::thread([this] { uploader2(); });
        t_re.resize(Pt); t_rw.resize(Pt);
    }

    // The MoE layer of a wide batch in three steps. Front and tail run per sub-batch, the
    // expert pass once for all N tokens of the batch.
    void moe_wide_front(Layer & l, int off, int B) {         // off: first token of the sub-batch
        const int ms = n_expert + n_lat;
        if (l.w_route.p) mm(l.w_route, routed, E, moe_logits + (size_t) off * ms, ms, B);
        else {
            mm(l.gate_inp, routed, E, moe_logits + (size_t) off * ms, ms, B);
            mm(l.latent_down, routed, E, moe_logits + (size_t) off * ms + n_expert, ms, B);
        }
        prof("moe dense");
    }
    void moe_wide_tail(Layer & l, int off, int B) {
        const int nff = l.n_ff_exp;
        read(l.hc_ffn_read, l.ffn_norm, cur, B);
        mm(l.up_shexp, cur, E, sh_h, nff, B);
        k_relu_sqr<<<nb((size_t) B * nff), 256>>>(sh_h, B * nff, clamp);
        mm(l.down_shexp, sh_h, nff, sh_o, E, B);
        k_rms_norm<<<B, 256>>>(lat_out + (size_t) off * n_lat, l.routed_norm, lat_n, n_lat, rms_eps);
        mm(l.latent_up, lat_n, n_lat, upd, E, B);
        k_add<<<nb((size_t) B * E), 256>>>(upd, sh_o, B * E);
        prof("moe tail");
        write(l, l.hc_ffn_mix, l.hc_ffn_write, upd, B);
    }
    void moe_wide_experts(Layer & l, int B) {                // B: all tokens of the batch
        const int il = (int) (&l - layers.data());
        const int nff = l.n_ff_exp;
        const int ms = n_expert + n_lat;
        CU(cudaMemcpy(h_moe, moe_logits, (size_t) B * ms * sizeof(float), cudaMemcpyDeviceToHost));

        // routing on the host, tokens split over the threads
        const float * hm = h_moe; const float * pb = l.exp_probs_b;
        int * re = t_re.data(); float * rw = t_rw.data();
        const int ne = n_expert, nu = n_used; const float wsc = w_scale;
        pool.parallel_for(B, [&](int t) {
            const float * lg = hm + (size_t) t * ms;
            float prob[512], sel[512];
            int order[512];
            for (int e = 0; e < ne; ++e) { prob[e] = 1.0f / (1.0f + expf(-lg[e])); sel[e] = prob[e] + pb[e]; order[e] = e; }
            std::partial_sort(order, order + nu, order + ne, [&](int a, int b) { return sel[a] > sel[b]; });
            float wsum = 0.0f;
            for (int i = 0; i < nu; ++i) wsum += prob[order[i]];
            wsum = std::max(wsum, 6.103515625e-5f);
            for (int i = 0; i < nu; ++i) { re[t * nu + i] = order[i]; rw[t * nu + i] = prob[order[i]] / wsum * wsc; }
        });
        const int Pn = B * n_used;
        int cnt[512] = {0};
        for (int i = 0; i < Pn; ++i) ++cnt[re[i]];
        // Experts with few tokens that are not in VRAM go to the CPU: a transfer and two tiny
        // matrix products cost more than reading the expert once. Of the rest, those already in
        // VRAM come first: the GPU works on them while the first uploads arrive.
        bool on_cpu[512];
        int ord[512], n_ord = 0, off[512];
        for (int e = 0; e < n_expert; ++e) {
            on_cpu[e] = cnt[e] > 0 && cnt[e] <= t_cpu_max && !(xc_slots && xc_slot_of[il * n_expert + e] >= 0);
            // use counts steer the cache for generation: a prompt counts like at most prompt_span
            // generated tokens, however long it is (decode() ages the counts to match)
            if (cnt[e] && !xc_count.empty()) {
                xc_count[il * n_expert + e] += prompt_w * (float) cnt[e];
                xc_fast[il * n_expert + e] += prompt_fw * (float) cnt[e] * xc_inc;
            }
            if (cnt[e] && trace_f) { const int32_t r[3] = {B, il * n_expert + e, cnt[e]}; fwrite(r, 4, 3, trace_f); }   // record: B, key, tokens
            off[e] = -1;
        }
        for (int pass = 0; pass < 2; ++pass)
            for (int e = 0; e < n_expert; ++e) {
                if (cnt[e] == 0 || on_cpu[e]) continue;
                const bool hit = xc_slots && xc_slot_of[il * n_expert + e] >= 0;
                if (hit == (pass == 0)) ord[n_ord++] = e;
            }
        int Pg = 0;                                           // pairs on the GPU, sorted in that order
        for (int i = 0; i < n_ord; ++i) { off[ord[i]] = Pg; Pg += cnt[ord[i]]; }
        int * h_tok = t_hctl; float * h_w = (float *) (t_hctl + t_pairs_cap);
        miss.clear();
        {
            int fill[512];
            for (int e = 0; e < n_expert; ++e) fill[e] = off[e];
            for (int i = 0; i < Pn; ++i) {
                const int e = re[i];
                if (on_cpu[e]) { miss.push_back({e, i / n_used, rw[i]}); continue; }
                const int p = fill[e]++;
                h_tok[p] = i / n_used; h_w[p] = rw[i];
            }
        }
        std::future<double> cpu_fut = std::async(std::launch::async, cpu_job_for(l, B));
        CU(cudaMemcpy(t_dctl, h_tok, (size_t) Pg * sizeof(int), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(t_dctl + t_pairs_cap, h_w, (size_t) Pg * sizeof(float), cudaMemcpyHostToDevice));
        const int * d_tok = t_dctl; const float * d_w = (const float *) (t_dctl + t_pairs_cap);
        prof("moe route");

        // one scale for the latents of the whole batch
        const float * lat = moe_logits + n_expert;
        CU(cudaMemsetAsync(g_amax, 0, sizeof(unsigned)));
        k_x_absmax<<<std::min<unsigned>(1024, nb((size_t) B * n_lat)), 256>>>(lat, ms, n_lat, B, g_amax);
        CU(cudaMemsetAsync(lat_out, 0, (size_t) B * n_lat * sizeof(float)));

        const int nbm = nff * (n_lat / 32);
        const size_t wsz = (size_t) nff * n_lat;              // halves per matrix
        const size_t raw_up = t_raw / 2;
        // plan the layer's waves: up to T_WAVE experts and t_wave_pairs pairs each, a contiguous
        // range of the sorted pairs
        struct Seg { int n; };
        struct Wave { Seg segs[T_WAVE]; int src[T_WAVE]; int n_seg = 0, pairs = 0, first = 0; long job = -1; };
        std::vector<Wave> waves;
        std::vector<UpJob> jobs;
        uint64_t hits = 0;
        for (int oi = 0, done = 0; oi < n_ord;) {             // done: pairs of the expert already planned
            Wave w; UpJob j{l.up_exps, down_src(l), 0, {}};
            w.first = off[ord[oi]] + done;
            while (oi < n_ord && w.n_seg < T_WAVE && w.pairs < t_wave_pairs) {
                const int e = ord[oi];
                const int take = std::min(cnt[e] - done, t_wave_pairs - w.pairs);
                const int slot = xc_slots ? xc_slot_of[il * n_expert + e] : -1;
                if (slot >= 0) { w.src[w.n_seg] = phys(slot); hits += take; }
                else { w.src[w.n_seg] = -1 - j.n; j.e[j.n++] = e; }
                w.segs[w.n_seg++] = {take};
                w.pairs += take; done += take;
                if (done == cnt[e]) { ++oi; done = 0; }
            }
            if (w.n_seg == 0) break;
            if (j.n) { w.job = (long) jobs.size(); jobs.push_back(j); tm.expert_uploads += j.n; }
            waves.push_back(w);
        }
        long base;
        {
            std::lock_guard<std::mutex> lk(t_mu);
            base = t_base = t_queued;
            t_jobs.swap(jobs);
            t_queued += (long) t_jobs.size();
        }
        t_cv.notify_all();
        for (const Wave & w : waves) {
            // the latents of the wave's pairs as fp16 (also sets the scale the weights are matched to)
            k_gather_half<<<nb((size_t) w.pairs * n_lat), 256>>>(lat, ms, n_lat, d_tok + w.first, w.pairs, g_amax, t_xh, t_xinv);
            const uint8_t * stage = t_stage_d[0];
            int ring = -1;
            if (w.job >= 0) {
                const long id = base + w.job;
                const double w0 = now_ms();
                std::unique_lock<std::mutex> lk(t_mu);
                t_cv.wait(lk, [&] { return t_done > id; });
                up_main_wait += now_ms() - w0;
                ring = (int) (id % T_RING);
                stage = t_stage_d[ring];
            }
            CU(cudaMemcpy(t_src, w.src, w.n_seg * sizeof(int), cudaMemcpyHostToDevice));
            k_exp_scale<<<w.n_seg, 256>>>(xc_pool, xc_slot_bytes, stage, t_raw, raw_up, t_src, nbm, t_xinv, t_shift, t_alpha, td);
            k_exp_to_half<<<dim3(nb(td ? (size_t) nbm + nbm / 8 : 2 * (size_t) nbm), w.n_seg), 256>>>(xc_pool, xc_slot_bytes, stage, t_raw, raw_up, t_src, nbm, t_shift, t_w, td, n_lat, nff);
            if (ring >= 0) {
                CU(cudaEventRecord(t_used[ring], 0));
                { std::lock_guard<std::mutex> lk(t_mu); ++t_consumed; }
                t_cv.notify_all();
            }
            const double g0 = now_ms();
            if (tprof) { cudaDeviceSynchronize(); tp_dec += now_ms() - g0; }
            const double g1 = now_ms();
            int lo = 0;
            for (int i = 0; i < w.n_seg; ++i) {               // h = W_up x
                const int n = w.segs[i].n;
                cublasGemmEx(cub, CUBLAS_OP_T, CUBLAS_OP_N, nff, n, n_lat, t_alpha + 2 * i, t_w + (size_t) 2 * i * wsz, CUDA_R_16F, n_lat,
                             t_xh + (size_t) lo * n_lat, CUDA_R_16F, n_lat, g_zero, t_h + (size_t) lo * nff, CUDA_R_32F, nff,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                lo += n;
            }
            k_act_half<<<nb((size_t) w.pairs * nff), 256>>>(t_h, (size_t) w.pairs * nff, clamp, t_hh);
            lo = 0;
            for (int i = 0; i < w.n_seg; ++i) {               // out = W_down act(h)
                const int n = w.segs[i].n;
                // (by columns: the buffer holds the matrix as cuBLAS wants it, [n_lat x nff] column-major)
                cublasGemmEx(cub, td ? CUBLAS_OP_N : CUBLAS_OP_T, CUBLAS_OP_N, n_lat, n, nff, t_alpha + 2 * i + 1, t_w + ((size_t) 2 * i + 1) * wsz, CUDA_R_16F, td ? n_lat : nff,
                             t_hh + (size_t) lo * nff, CUDA_R_16F, nff, g_zero, t_o + (size_t) lo * n_lat, CUDA_R_32F, n_lat,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                lo += n;
            }
            k_exp_scatter<<<nb((size_t) w.pairs * n_lat), 256>>>(lat_out, t_o, d_tok + w.first, d_w + w.first, w.pairs, n_lat);
            tp_gemm_host += now_ms() - g1; tp_calls += 2 * w.n_seg;
            if (tprof) { cudaDeviceSynchronize(); tp_gemm += now_ms() - g1; }
        }
        tm.expert_calls += (uint64_t) Pn; tm.expert_hits += hits;
        tm.expert_ms += cpu_fut.get();
        CU(cudaMemcpy(d_miss, h_lat, (size_t) B * n_lat * sizeof(float), cudaMemcpyHostToDevice));
        k_add<<<nb((size_t) B * n_lat), 256>>>(lat_out, d_miss, B * n_lat);
        prof("moe gpu exp");
    }

    void moe_back(Layer & l, int B, double cpu_ms) {
        tm.expert_ms += cpu_ms;
        prof("moe cpu exp");
        CU(cudaMemcpy(d_miss, h_lat, (size_t) B * n_lat * sizeof(float), cudaMemcpyHostToDevice));
        k_exp_combine<<<dim3(nb(n_lat), B), 256>>>(lat_out, d_miss, exp_o, d_ctl + 2 * P, n_used, n_lat, nullptr, td ? xc_nff / 1024 : 1);
        if (trace_f) {                         // record: -B, n, keys (one MoE layer of B tokens)
            const int32_t hd[2] = {-B, (int32_t) used_keys.size()};
            fwrite(hd, 4, 2, trace_f); fwrite(used_keys.data(), 4, used_keys.size(), trace_f);
        }
        tok_keys.insert(tok_keys.end(), used_keys.begin(), used_keys.end());

        k_rms_norm<<<B, 256>>>(lat_out, l.routed_norm, lat_n, n_lat, rms_eps);
        mm(l.latent_up, lat_n, n_lat, upd, E, B);
        k_add<<<nb((size_t) B * E), 256>>>(upd, sh_o, B * E);
    }

    // ---- one batch through the layers
    int wide_min = turbo_min;                  // tokens from which a prompt takes the wide path (turbo_min, less with an image)
    int wide_min_img = getenv("NC_WIDE_MIN_IMG") ? atoi(getenv("NC_WIDE_MIN_IMG")) : 256;
    bool emb_off = false;                      // a pass over several sequences: generated tokens only
    // the vectors of the bound sequence's positions pos .. pos + n (everything from pos on is replaced)
    void embd_set(int pos, std::shared_ptr<const std::vector<float>> rows) {
        if (!rows || rows->empty() || rows->size() % E) throw std::runtime_error("embd_set: bad size");
        if (pos < n_pos) throw std::runtime_error("embd_set: position already decoded");
        auto & v = seqs[bound].emb;
        v.erase(std::remove_if(v.begin(), v.end(), [&](const Seq::Emb & r) { return r.pos + r.n > pos; }), v.end());
        v.push_back({pos, (int) (rows->size() / E), std::move(rows)});
    }
    void embd_trim() {
        auto & v = seqs[bound].emb;
        v.erase(std::remove_if(v.begin(), v.end(), [&](const Seq::Emb & r) { return r.pos >= n_pos; }), v.end());
    }
    // ---- vision
    std::unique_ptr<Vision> vis;
    void vision_encode(const float * chw, int w, int h, std::vector<float> & out) {
        if (!vis) throw std::runtime_error("no vision encoder loaded (--mmproj)");
        const size_t need = vis->need(w, h);
        // the encoder works in the prefill arena: its experts make room as for a long prompt
        // (the prompt with the image follows; decode() gives the arena back)
        use(0);
        lend();
        CU(cudaDeviceSynchronize());
        if (arena && arena_size >= need) { vis->encode(cub, arena, arena_size, chw, w, h, out); return; }
        void * p = nullptr;
        if (cudaMalloc(&p, need) != cudaSuccess)
            throw std::runtime_error("image too large for the free GPU memory (" + std::to_string(need >> 20) + " MB needed; the prefill arena has " + std::to_string(arena_size >> 20) + ")");
        try { vis->encode(cub, (uint8_t *) p, need, chw, w, h, out); } catch (...) { cudaFree(p); throw; }
        cudaFree(p);
    }

    void embed(const int32_t * tokens, int B, int position) {
        upload_embd(tokens, B, position);
        k_init_streams<<<nb((size_t) B * E), 256>>>(streams, emb_d, B * E, S);
    }
    void upload_embd(const int32_t * tokens, int B, int position) {
        nB = B; pos0 = position;
        for (int t = 0; t < B; ++t) {
            if (tokens[t] < 0 || tokens[t] >= V) throw std::runtime_error("token out of range");
            const uint16_t * row = tok_embd + (size_t) tokens[t] * E;
            float * o = h_emb + (size_t) t * E;
            for (int i = 0; i < E; ++i) {
                const uint32_t b = (uint32_t) row[i] << 16;
                memcpy(&o[i], &b, 4);
            }
        }
        if (!emb_off)
            for (const Seq::Emb & r : seqs[bound].emb) {
                const int a = std::max(r.pos, position), b = std::min(r.pos + r.n, position + B);
                if (a < b) memcpy(h_emb + (size_t) (a - position) * E, r.rows->data() + (size_t) (a - r.pos) * E, (size_t) (b - a) * E * sizeof(float));
            }
        CU(cudaMemcpy(emb_d, h_emb, (size_t) B * E * sizeof(float), cudaMemcpyHostToDevice));
        ablate(emb_d, B, 0);
    }

    // mixer and, where the layer has one, the read for the FFN
    void layer_mixer(Layer & l) { layer_reads(l); layer_mix(l); }
    void layer_reads(Layer & l) {
        const int B = nB;
        read(l.hc_attn_read, l.attn_norm, cur, B);
        if (l.n_ff_exp) read(l.hc_moe_read, l.pre_exp_norm, routed, B);   // before the mixer writes
        prof("read/write");
    }
    void layer_mix(Layer & l) {
        const int B = nB;
        if (l.recr) gdp(l, B); else attention(l, B);
        prof(l.recr ? "gdp wo" : "attention");
        write(l, l.hc_attn_mix, l.hc_attn_write, upd, B);
        if (l.n_ff || l.n_ff_exp) {
            read(l.hc_ffn_read, l.ffn_norm, cur, B);
            prof("read/write");
        }
    }
    void layer_dense_ffn(Layer & l) {
        dense_ffn(l, nB);
        prof("dense ffn");
        write(l, l.hc_ffn_mix, l.hc_ffn_write, upd, nB);
    }
    void layer_moe_finish(Layer & l, double cpu_ms) {
        moe_back(l, nB, cpu_ms);
        prof("moe tail");
        write(l, l.hc_ffn_mix, l.hc_ffn_write, upd, nB);
    }

    // the two sets of a pipelined batch
    void use(int half) {
        if (active != half) { std::swap(static_cast<Scratch &>(*this), other); active = half; }
    }
    // the CPU experts of `pending` are done: finish its layer
    void finish_pending() {
        if (pending < 0) return;
        const int back = active;
        use(pending);
        const double ms = cpu_job.get();
        layer_moe_finish(layers[cpu_layer], ms);
        pending = -1;
        use(back);
    }

    // the trunk's output state of the active set's tokens: into cur, and kept in hbuf for the MTP head
    void trunk_out(int row0) {
        read(hc_head_read, output_norm, cur, nB);
        prof("read/write");
        if (has_mtp) CU(cudaMemcpy(hbuf + (size_t) row0 * E, cur, (size_t) nB * E * sizeof(float), cudaMemcpyDeviceToDevice));
    }
    // before a forward pass at n_pos: row 0 becomes the state of position n_pos - 1
    // (a pass of a few tokens keeps its states in the sequence's own rows, a prompt in the shared buffer)
    void hb_shift(int B) {
        if (!has_mtp) return;
        float * dst = B + 2 <= HB_ROWS ? seqs[bound].hb : hbuf_big;
        if (n_pos == 0) {
            CU(cudaMemset(dst, 0, (size_t) E * sizeof(float)));
        } else {
            const int r = n_pos - 1 - hb_first;
            if (r < 0 || r >= hb_rows()) throw std::runtime_error("MTP: lost the previous output state");
            if (dst != hbuf || r != 0) CU(cudaMemcpy(dst, hbuf + (size_t) r * E, (size_t) E * sizeof(float), cudaMemcpyDeviceToDevice));
        }
        hbuf = dst;
        hb_first = n_pos - 1;
    }

    // The MTP head over the next n positions it has not seen, pairing each token with the trunk
    // state of the position before it. logits: [V] after the last one, or null.
    void mtp_run(const int32_t * toks, int n, float * logits) {
        Layer & l = layers[n_layer];
        use(0);
        const int cap = logits ? Bset : set_cap;       // a draft is a few tokens; catching up takes what the set holds
        for (int i = 0; i < n;) {
            // the token the guess is made for goes alone: only it needs the experts
            const int B = logits && i < n - 1 ? std::min(cap, n - 1 - i) : std::min(cap, n - i);
            const bool last = logits && i + B == n;
            const int p0 = mtp_pos;
            const int hr = p0 - 1 - hb_first;
            if (hr < 0 || hr + B > hb_rows()) throw std::runtime_error("MTP: output states not available");
            upload_embd(toks + i, B, p0);
            float * x0 = streams, * res = streams + (size_t) B * E;
            k_rms_norm_s<<<B, 1024>>>(emb_d, E, l.enorm, big, 2 * E, E, rms_eps);
            k_rms_norm_s<<<B, 1024>>>(hbuf + (size_t) hr * E, E, l.hnorm, big + E, 2 * E, E, rms_eps);
            mm(l.eh_proj, big, 2 * E, x0, E, B);
            ablate(x0, B, n_layer);                    // the draft layer keeps its own residual: ablated like the trunk's,
                                                       // so that its guesses stay those of the ablated model
            // Catching up only has to bring the layer's attention cache up to date; the experts
            // matter for the logits of the last token alone. They take their input from before the
            // attention, so the CPU's part runs while the GPU does the attention and the shared expert.
            std::future<double> fut;
            if (last) {
                const double tf = now_ms();
                k_rms_norm<<<B, 1024>>>(x0, l.pre_exp_norm, routed, E, rms_eps);
                fut = std::async(std::launch::async, moe_front(l, B, false));
                tl_mfront += now_ms() - tf;
            }
            k_rms_norm<<<B, 1024>>>(x0, l.attn_norm, cur, E, rms_eps);
            attention(l, B);
            k_sum<<<nb((size_t) B * E), 256>>>(res, x0, upd, B * E);
            ablate(res, B, n_layer);
            if (last) {
                k_rms_norm<<<B, 1024>>>(res, l.ffn_norm, cur, E, rms_eps);
                moe_shared(l, B);
                if (wait_stats) { CU(cudaStreamSynchronize(0)); const double tw = now_ms(); fut.wait(); tl_mwait += now_ms() - tw; }
                moe_back(l, B, fut.get());
            }
            mtp_pos += B;
            i += B;
            if (last) {
                k_add<<<nb(E), 256>>>(res + (size_t) (B - 1) * E, upd + (size_t) (B - 1) * E, E);
                ablate(res + (size_t) (B - 1) * E, 1, n_layer);
                k_rms_norm<<<1, 1024>>>(res + (size_t) (B - 1) * E, l.shared_head_norm, cur, E, rms_eps);
                double th = 0;
                if (wait_stats) { CU(cudaStreamSynchronize(0)); th = now_ms(); }
                mm(sl_ready ? head_s : out_head, cur, E, logits_d, V, 1);
                CU(cudaMemcpy(logits, logits_d, (size_t) (sl_ready ? draft_n : V) * sizeof(float), cudaMemcpyDeviceToHost));
                if (wait_stats) tl_mhead += now_ms() - th;
            }
        }
        prof("mtp");
    }
    // bring the MTP head up to the trunk
    void mtp_catch_up() {
        if (!has_mtp) return;
        if (mtp_pos > n_pos) { mtp_pos = n_pos; return; }     // it was ahead and the trunk went elsewhere
        // positions whose trunk state is gone are skipped, as in draft(): tokens that were generated
        // without drafting (several sequences in one pass)
        if (mtp_pos < hb_first + 1) mtp_pos = std::min(hb_first + 1, n_pos);
        if (mtp_pos < n_pos) mtp_run(hist.data() + mtp_pos, n_pos - mtp_pos, nullptr);
    }

    // the probability of the largest of n logits (those more than 20 below it do not count)
    static float top_prob(const float * lg, int n, int best) {
        return vec_top_prob(lg, n, best, 20.0f);
    }
    int32_t draft(int32_t next) {
        if (!has_mtp) throw std::runtime_error("no MTP head");
        if (mtp_pos > n_pos) mtp_pos = n_pos;
        // positions whose trunk state is gone (decoded without drafting) are skipped: the head's
        // attention then has holes there, which costs accuracy but nothing else
        if (mtp_pos < hb_first + 1) mtp_pos = hb_first + 1;
        mtp_toks.assign(hist.begin() + mtp_pos, hist.begin() + n_pos);
        mtp_toks.push_back(next);
        mtp_logits.resize(V);
        if (draft_n && sl_seen >= 16 && (!sl_ready || sl_since >= 32)) { const double ts = now_ms(); sl_refresh(); if (wait_stats) { CU(cudaStreamSynchronize(0)); tl_sl += now_ms() - ts; } }
        tl_mtok += (long) mtp_toks.size();
        mtp_run(mtp_toks.data(), (int) mtp_toks.size(), mtp_logits.data());
        mtp_ahead = next;
        const int nl = sl_ready ? draft_n : V;
        const int best = (int) (std::max_element(mtp_logits.begin(), mtp_logits.begin() + nl) - mtp_logits.begin());
        draft_p = top_prob(mtp_logits.data(), nl, best);
        return sl_ready ? sl_ids[best] : best;
    }
    // A second guess, for the token after `guess`: the head runs once more on its own output
    // state in place of the trunk's (which does not exist yet). Call right after draft().
    // The head's cache entry of that position is written again when the trunk has been there.
    float * mtp_h = nullptr;
    int32_t draft_more(int32_t guess) {
        if (n_pos + 3 > opt.n_ctx || mtp_pos != n_pos + 1) { draft_p = 0.0f; return -1; }
        kv_need(n_pos + 3);
        Layer & l = layers[n_layer];
        use(0);
        CU(cudaMemcpy(mtp_h, cur, (size_t) E * sizeof(float), cudaMemcpyDeviceToDevice));   // the head input of the first guess
        upload_embd(&guess, 1, mtp_pos);
        float * x0 = streams, * res = streams + (size_t) E;
        k_rms_norm_s<<<1, 1024>>>(emb_d, E, l.enorm, big, 2 * E, E, rms_eps);
        k_rms_norm_s<<<1, 1024>>>(mtp_h, E, l.hnorm, big + E, 2 * E, E, rms_eps);
        mm(l.eh_proj, big, 2 * E, x0, E, 1);
        ablate(x0, 1, n_layer);
        k_rms_norm<<<1, 1024>>>(x0, l.pre_exp_norm, routed, E, rms_eps);
        std::future<double> fut = std::async(std::launch::async, moe_front(l, 1, false));   // as in mtp_run
        k_rms_norm<<<1, 1024>>>(x0, l.attn_norm, cur, E, rms_eps);
        attention(l, 1);
        k_sum<<<nb((size_t) E), 256>>>(res, x0, upd, E);
        ablate(res, 1, n_layer);
        k_rms_norm<<<1, 1024>>>(res, l.ffn_norm, cur, E, rms_eps);
        moe_shared(l, 1);
        moe_back(l, 1, fut.get());
        k_add<<<nb(E), 256>>>(res, upd, E);
        ablate(res, 1, n_layer);
        k_rms_norm<<<1, 1024>>>(res, l.shared_head_norm, cur, E, rms_eps);
        mm(sl_ready ? head_s : out_head, cur, E, logits_d, V, 1);
        const int nl = sl_ready ? draft_n : V;
        CU(cudaMemcpy(mtp_logits.data(), logits_d, (size_t) nl * sizeof(float), cudaMemcpyDeviceToHost));
        const int best = (int) (std::max_element(mtp_logits.begin(), mtp_logits.begin() + nl) - mtp_logits.begin());
        draft_p = top_prob(mtp_logits.data(), nl, best);
        prof("mtp");
        return sl_ready ? sl_ids[best] : best;
    }
    // `next` and the guesses behind it in one pass; logits: [n][V], row i after token i
    void decode_spec(const int32_t * toks, int n, float * logits) {
        if (n < 1 || n > 1 + SPEC_MAX) throw std::runtime_error("decode_spec: bad token count");
        save_mid = n > 1;
        try { forward(toks, n, nullptr, logits); } catch (...) { save_mid = false; throw; }
        save_mid = false;
        spec_B = n; sp_set = 0;
    }
    // what goes along with `next`: 0, 1 or 2 guesses, by how sure the head is
    int draft_plan(int32_t next, int32_t * guesses) {
        if (n_pos + 2 > opt.n_ctx) return 0;
        const double t0 = now_ms();
        guesses[0] = draft(next);
        const double t1 = now_ms();
        tl_draft1 += t1 - t0;
        if (spec_log) {
            const float p1 = draft_p;
            const int32_t g2 = SPEC_MAX >= 2 ? draft_more(guesses[0]) : -1;
            const float p2 = draft_p;
            const int ng = p1 < spec_min ? 0 : p1 >= spec_chain1 && g2 >= 0 && p2 >= spec_chain2 ? 2 : 1;
            if (spec_log_pos.size() <= (size_t) bound) spec_log_pos.resize(bound + 1, -1);
            if (spec_log_pos[bound] < 0 || n_pos < spec_log_pos[bound] || n_pos > spec_log_pos[bound] + 1 + SPEC_MAX) {   // a new request: its context
                fprintf(spec_log, "H %d %d", bound, n_pos);
                for (int i = 0; i < n_pos; ++i) fprintf(spec_log, " %d", hist[i]);
                fprintf(spec_log, "\n");
            }
            spec_log_pos[bound] = n_pos;
            fprintf(spec_log, "D %d %d %d %d %.4f %d %.4f %d\n", bound, n_pos, next, guesses[0], p1, g2, p2, ng);
            if (ng == 2) guesses[1] = g2;
            return ng;
        }
        if (draft_p < spec_min) return 0;
        if (draft_p >= spec_chain1 && SPEC_MAX >= 2) {
            const int32_t g2 = draft_more(guesses[0]);
            tl_draft2 += now_ms() - t1;
            if (g2 >= 0 && draft_p >= spec_chain2) { guesses[1] = g2; return 2; }
        }
        return 1;
    }
    // benchmark only: pretend the context already holds `pos` tokens (cache contents undefined)
    void debug_jump(int pos) {
        const int d = pos - n_pos;
        if (d <= 0 || pos + 8 > opt.n_ctx) return;
        n_pos += d; mtp_pos += d; if (hb_first >= 0) hb_first += d;
        hist.resize(n_pos, 0);
        if (getenv("NC_PROF_RESET")) { prof_acc.clear(); prof_tok0 = tm.tokens; }
    }

    // the last n_drop tokens of the speculative pass were wrong guesses: back to the state before them
    void reject(int n_drop) {
        const int keep = spec_B - n_drop;      // tokens of the pass that stay (>= 1)
        if (n_drop <= 0 || keep < 1) return;
        const double t0 = now_ms();
        struct T { double & acc; double t0; ~T() { acc += now_ms() - t0; } } t_{tl_reject, t0};
        const size_t cb = (size_t) gC * (gK - 1), sb = (size_t) gH * gV * gD;
        for (auto & l : layers) {
            if (!l.recr) continue;
            CU(cudaMemcpy(l.conv_state, l.sp_conv + ((size_t) sp_set * SPEC_MAX + keep - 1) * cb, cb * sizeof(float), cudaMemcpyDeviceToDevice));
            CU(cudaMemcpy(l.state, l.sp_state + ((size_t) sp_set * SPEC_MAX + keep - 1) * sb, sb * sizeof(float), cudaMemcpyDeviceToDevice));
        }
        n_pos -= n_drop;
        hist.resize(n_pos);
        spec_B = keep;
    }
    std::vector<int32_t> mtp_toks;
    std::vector<float> mtp_logits;

    void head(int B, float * logits_last, float * logits_all, int all_off) {
        // cur holds the head input of the B tokens (trunk_out)
        if (logits_all) {
            for (int t = 0; t < B; t += head_B) {       // the head a few tokens at a time: [head_B][V] scratch
                const int nb_ = std::min(head_B, B - t);
                mm(out_head, cur + (size_t) t * E, E, logits_d, V, nb_);
                if (B <= 2) sl_add(logits_d, nb_);
                CU(cudaMemcpy(logits_all + (size_t) (all_off + t) * V, logits_d, (size_t) nb_ * V * sizeof(float), cudaMemcpyDeviceToHost));
            }
            if (logits_last) memcpy(logits_last, logits_all + (size_t) (all_off + B - 1) * V, (size_t) V * sizeof(float));
        } else if (logits_last) {
            mm(out_head, cur + (size_t) (B - 1) * E, E, logits_d, V, 1);
            sl_add(logits_d, 1);
            prof("head");
            CU(cudaMemcpy(logits_last, logits_d, (size_t) V * sizeof(float), cudaMemcpyDeviceToHost));
        }
    }

    // One forward pass over B consecutive tokens (B <= Bmax).
    // logits_last: [V] for the last token; logits_all: [B][V]. Either may be null.
    // A large batch: K sub-batches walk the layers one behind the other (so the recurrent state
    // and the attention caches see the tokens in order) and share the expert pass of each layer.
    void forward_wide(const int32_t * tokens, int N, float * logits_last, float * logits_all) {
        if (n_pos + N > opt.n_ctx) throw std::runtime_error("context full");
        if (N > w_cap) throw std::runtime_error("batch too large");
        const double t_start = now_ms();
        const double e0 = tm.expert_ms;
        if (has_mtp && mtp_pos > n_pos && tokens[0] != mtp_ahead) mtp_pos = n_pos;
        use(0);
        lend();
        // the wide set and its fp16 buffer take the place of the first set for this pass
        struct Swap {
            Impl & m;
            void flip() { std::swap(static_cast<Scratch &>(m), m.wide_set); std::swap(m.g_x, m.g_x_wide); std::swap(m.g_x_cap, m.g_x_wide_cap); }
            Swap(Impl & i) : m(i) { flip(); }
            ~Swap() { m.streams = m.w_streams[0]; flip(); }
        } swap_sets(*this);
        const int K = (N + Bcap - 1) / Bcap, per = (N + K - 1) / K, base = n_pos;
        auto sub = [&](int k) {                               // make sub-batch k the active one
            streams = w_streams[k];
            nB = std::min(per, N - k * per); pos0 = base + k * per;
            return k * per;
        };
        for (int k = 0; k < K; ++k) { const int off = sub(k); embed(tokens + off, nB, pos0); }
        if (profile) { cudaDeviceSynchronize(); prof_t = now_ms(); }
        for (int il = 0; il < n_layer; ++il) {
            Layer & l = layers[il];
            for (int k = 0; k < K; ++k) {
                const int off = sub(k);
                layer_mixer(l);
                if (l.n_ff_exp) moe_wide_front(l, off, nB);
                else if (l.n_ff) layer_dense_ffn(l);
            }
            if (l.n_ff_exp) {
                moe_wide_experts(l, N);
                for (int k = 0; k < K; ++k) { const int off = sub(k); moe_wide_tail(l, off, nB); }
            }
        }
        for (int k = 0; k < K; ++k) {                         // outputs, as if the sub-batches had run one by one
            const int off = sub(k);
            const bool last = k == K - 1;
            hb_shift(nB);
            trunk_out(1);
            head(nB, last ? logits_last : nullptr, logits_all, off);
            hist.resize(n_pos);
            hist.insert(hist.end(), tokens + off, tokens + off + nB);
            n_pos += nB;
            mtp_catch_up();                                   // here, while the wide set is active
        }
        if (!logits_last && !logits_all) CU(cudaDeviceSynchronize());
        tm.tokens += N;
        tm.dense_ms += (now_ms() - t_start) - (tm.expert_ms - e0);
    }
    void forward(const int32_t * tokens, int B, float * logits_last, float * logits_all) {
        if (n_pos + B > opt.n_ctx) throw std::runtime_error("context full");
        kv_need(n_pos + B + 1);
        const double t_start = now_ms();
        const double e0 = tm.expert_ms;
        const bool turbo = turbo_min && B >= wide_min && !dump;
        if (turbo) { forward_wide(tokens, B, logits_last, logits_all); return; }
        unlend();
        if (profile && B <= 1 + SPEC_MAX && !prof_gen) {      // the profile covers generation only
            prof_gen = true; cudaDeviceSynchronize(); prof_acc.clear(); prof_tok0 = tm.tokens; prof_t = now_ms();
        }
        // a speculative pair also runs as two halves of one token: the guess's GPU work overlaps
        // the CPU experts of the token before it
        const bool pair = save_mid && B == 2 && spec_pipe && has_other && !dump;
        const bool piped = !turbo && has_other && (pair || B > Bset || (B >= 32 && !dump && !profile));
        // the MTP head ran ahead on a token that is not the one coming now: its position is redone
        if (has_mtp && mtp_pos > n_pos && tokens[0] != mtp_ahead) mtp_pos = n_pos;
        hb_shift(B);
        if (!piped) {
            if (B > Bset) throw std::runtime_error("batch too large for one set");
            use(0);
            embed(tokens, B, n_pos);
            if (dump) dumps.assign(n_layer, {});
            if (profile) { cudaDeviceSynchronize(); prof_t = now_ms(); }
            const bool tl = B <= 1 + SPEC_MAX && !profile && wait_stats;      // timeline of a generation pass
            double tl_t = 0;
            const auto tl_mark = [&](int k) { if (!tl) return; CU(cudaStreamSynchronize(0)); const double t = now_ms(); tl_acc[k] += t - tl_t; tl_t = t; };
            if (tl) { CU(cudaStreamSynchronize(0)); tl_t = now_ms(); if (tl_end > 0) tl_acc[TL_BETWEEN] += tl_t - tl_end; ++tl_n; tl_tok += B; }
            for (int il = 0; il < n_layer; ++il) {
                Layer & l = layers[il];
                if (l.n_ff_exp && moe_early) {
                    // The experts take their input from before the layer's mixer: route first, and the
                    // CPU experts run while the GPU does the mixer and the shared expert.
                    layer_reads(l);
                    auto job_fn = moe_front(l, B, false);
                    const double launched = now_ms();
                    if (tl) { tl_acc[TL_ROUTE] += launched - tl_t; tl_t = launched; }
                    std::future<double> fut = std::async(std::launch::async, std::move(job_fn));
                    layer_mix(l);
                    moe_shared(l, B);
                    if (B <= 1 + SPEC_MAX && !profile && wait_stats) {
                        // how long the pass waits for this layer's CPU experts once the GPU is through with
                        // what it could do meanwhile
                        CU(cudaStreamSynchronize(0));
                        const double w0 = now_ms();
                        const double jm = fut.get();
                        const double wt = now_ms() - w0;
                        ws_wait[il] += wt; ws_job[il] += jm; ws_miss[il] += (double) ws_last_miss; ++ws_n;
                        ws_lat[il] += ws_started - launched; ws_gpu[il] += w0 - launched;
                        tl_acc[TL_WINDOW] += w0 - tl_t; tl_acc[TL_WAIT] += wt; tl_t = w0 + wt;
                        layer_moe_finish(l, jm);
                        tl_mark(TL_TAIL);
                    } else
                    layer_moe_finish(l, fut.get());
                } else if (l.n_ff_exp) {
                    layer_mixer(l);
                    const auto job = moe_front(l, B);
                    layer_moe_finish(l, job());
                } else {
                    layer_mixer(l);
                    if (l.n_ff) layer_dense_ffn(l);
                    tl_mark(TL_OTHER);
                }
                if (dump) {
                    dumps[il].resize((size_t) E * S);
                    CU(cudaMemcpy(dumps[il].data(), streams + (size_t) (B - 1) * E * S, (size_t) E * S * sizeof(float),
                                  cudaMemcpyDeviceToHost));
                }
            }
            trunk_out(1);
            head(B, logits_last, logits_all, 0);
            tl_mark(TL_HEAD);
            if (tl) tl_end = tl_t;
        } else {
            // Two halves, one behind the other: while the CPU computes the experts of one
            // half, the GPU runs the mixer of the other. Per layer the first half goes
            // first, so the recurrent state and the attention caches see the tokens in order.
            const int nA = B / 2;
            use(0); embed(tokens, nA, n_pos);
            use(1); embed(tokens + nA, B - nA, n_pos + nA);
            for (int il = 0; il < n_layer; ++il) {
                Layer & l = layers[il];
                for (int half = 0; half < 2; ++half) {
                    if (pending == half) finish_pending();     // its previous layer must be complete
                    use(half);
                    layer_mixer(l);
                    if (l.n_ff_exp) {
                        auto job = moe_front(l, nB);
                        finish_pending();                      // the pool runs one job at a time
                        cpu_layer = il;
                        cpu_job = std::async(std::launch::async, std::move(job));
                        pending = half;
                    } else if (l.n_ff) {
                        layer_dense_ffn(l);
                    }
                }
            }
            finish_pending();
            use(0); trunk_out(1);
            if (logits_all) head(nA, nullptr, logits_all, 0);
            use(1); trunk_out(1 + nA);
            head(B - nA, logits_last, logits_all, nA);
        }
        if (!logits_last && !logits_all) CU(cudaDeviceSynchronize());
        CU(cudaGetLastError());            // a kernel that could not be launched does not report it on its own
        hist.resize(n_pos);
        hist.insert(hist.end(), tokens, tokens + B);
        n_pos += B;
        tm.tokens += B;
        const double c0 = now_ms();
        age_counts(B);
        cache_token(B);                    // the GPU is idle here: uploads may start
        tl_cache += now_ms() - c0;
        tm.dense_ms += (now_ms() - t_start) - (tm.expert_ms - e0);
    }

    // One pass over tokens of several sequences: item i brings n tokens of its sequence (the next
    // one and guesses for those behind it), all rows go through the layers together. The dense
    // weights are read once for all of them; only the recurrent state and the attention cache are
    // per sequence. logits: [sum of n][V], rows in item order. Afterwards, per sequence that
    // carried guesses: seq_use(), reject().
    std::vector<int32_t> mb_toks;
    void decode_batch(const BatchItem * items, int n_items, float * logits) {
        if (n_items == 1) {
            seq_use(items[0].seq);
            if (items[0].n > 1) decode_spec(items[0].tokens, items[0].n, logits);
            else forward(items[0].tokens, 1, logits, nullptr);
            return;
        }
        const double t_start = now_ms();
        const double e0 = tm.expert_ms;
        int B = 0, n_spec = 0;
        for (int i = 0; i < n_items; ++i) {
            const BatchItem & it = items[i];
            if (it.n < 1 || it.n > 1 + SPEC_MAX) throw std::runtime_error("decode_batch: bad token count");
            for (int k = 0; k < i; ++k) if (items[k].seq == it.seq) throw std::runtime_error("decode_batch: a sequence appears twice");
            B += it.n; n_spec += it.n > 1;
        }
        if (B > std::min(Bset, 15)) throw std::runtime_error("decode_batch: too many tokens for one pass");
        if (n_spec > n_sp || (n_spec && !has_mtp)) throw std::runtime_error("decode_batch: too many sequences with guesses");
        for (int i = 0; i < n_items; ++i) {    // room first: this may move the sequences' cache ranges
            seq_use(items[i].seq);
            if (n_pos + items[i].n > opt.n_ctx) throw std::runtime_error("context full");
            kv_need(n_pos + items[i].n + 1);
        }
        unlend();
        segs.clear(); mb_toks.clear();
        std::vector<Seg> sg;
        int sp = 0;
        for (int i = 0; i < n_items; ++i) {
            const BatchItem & it = items[i];
            seq_use(it.seq);
            if (has_mtp && mtp_pos > n_pos && it.tokens[0] != mtp_ahead) mtp_pos = n_pos;
            hb_shift(it.n);
            sg.push_back({it.seq, (int) mb_toks.size(), it.n, n_pos, it.n > 1, it.n > 1 ? sp : 0});
            if (it.n > 1) ++sp;
            mb_toks.insert(mb_toks.end(), it.tokens, it.tokens + it.n);
        }
        use(0);
        emb_off = true;
        try { embed(mb_toks.data(), B, 0); } catch (...) { emb_off = false; throw; }
        emb_off = false;
        segs = sg;
        try {
            for (int il = 0; il < n_layer; ++il) {
                Layer & l = layers[il];
                if (l.n_ff_exp && moe_early) {
                    layer_reads(l);
                    std::future<double> fut = std::async(std::launch::async, moe_front(l, B, false));
                    layer_mix(l);
                    moe_shared(l, B);
                    layer_moe_finish(l, fut.get());
                } else if (l.n_ff_exp) {
                    layer_mixer(l);
                    const auto job = moe_front(l, B);
                    layer_moe_finish(l, job());
                } else {
                    layer_mixer(l);
                    if (l.n_ff) layer_dense_ffn(l);
                }
            }
        } catch (...) { segs.clear(); throw; }
        segs.clear();
        read(hc_head_read, output_norm, cur, B);
        if (has_mtp) for (const Seg & g : sg)
            CU(cudaMemcpy(seqs[g.seq].hb + E, cur + (size_t) g.r0 * E, (size_t) g.n * E * sizeof(float), cudaMemcpyDeviceToDevice));
        head(B, nullptr, logits, 0);
        CU(cudaGetLastError());
        for (const Seg & g : sg) {
            seq_use(g.seq);
            hist.resize(n_pos);
            hist.insert(hist.end(), mb_toks.begin() + g.r0, mb_toks.begin() + g.r0 + g.n);
            n_pos += g.n;
            spec_B = g.n; sp_set = g.sp;
        }
        tm.tokens += B;
        age_counts(B);
        cache_token(B);
        tm.dense_ms += (now_ms() - t_start) - (tm.expert_ms - e0);
    }

    // logits_last: [V] of the final token; logits_all: [n][V]
    void decode(const int32_t * tokens, int n, float * logits_last, float * logits_all) {
        const int small = has_other ? 2 * Bset : Bset;      // the pipelined batch
        // room for the whole prompt at once; a conversation that is much shorter than the last one gives memory back
        kv_need(n_pos + n + 1, true);
        tl_end = 0;                        // (the timeline's time between passes: of one request)
        prompt_w = n > prompt_span ? (float) prompt_span / (float) n : 1.0f;
        prompt_fw = n > prompt_fspan ? (float) prompt_fspan / (float) n : 1.0f;
        int n_wide_tok = 0;
        // a long prompt is fresh evidence of what the answer will use: older uses fade first
        if (turbo_min && n >= turbo_min) fast_age(std::min(n, prompt_fspan));
        // A prompt with an image takes the wide path from a few hundred tokens on: images make
        // prompts of that size common, and the pipelined path reads them at a fifth of the speed.
        wide_min = turbo_min;
        if (turbo_min) {
            bool img = lent;                   // (the vision encoder just used the arena)
            for (const Seq::Emb & r : seqs[bound].emb) img = img || (r.pos + r.n > n_pos && r.pos < n_pos + n);
            if (img) wide_min = std::min(turbo_min, wide_min_img);
        }
        struct Back { Impl & m; ~Back() { m.wide_min = m.turbo_min; } } back_{*this};
        for (int i = 0, B; i < n; i += B) {
            const int rem = n - i;
            if (turbo_min && rem >= wide_min) {
                B = std::min(w_cap, rem);
                if (rem - B > 0 && rem - B < wide_min) B = rem - wide_min;   // no small rest for the slow path
            } else B = std::min(small, rem);
            const bool last = i + B == n;
            if (turbo_min && B >= wide_min) n_wide_tok += B;
            forward(tokens + i, B, last ? logits_last : nullptr, logits_all ? logits_all + (size_t) i * V : nullptr);
            if (B > 1) mtp_catch_up();     // prefill; single tokens are caught up by the next draft()
        }
        const bool refill = lent && xc_all;
        unlend();                          // the prompt is read: the arena holds experts again
        if (n_wide_tok && !refill) xc_rerank();
        if (n_wide_tok) age_counts((uint64_t) (prompt_w * n_wide_tok));   // the long memory ages as if the prompt had been (at most) prompt_span generated tokens
    }

    // The recurrent state at one position (the attention caches are positional and need no copy).
    std::vector<float *> ck_conv, ck_state;
    int ck_pos = -1;
    void checkpoint() {
        const size_t cb = (size_t) gC * (gK - 1) * sizeof(float), sb = (size_t) gH * gV * gD * sizeof(float);
        for (size_t i = 0; i < layers.size(); ++i) {
            if (!layers[i].recr) continue;
            CU(cudaMemcpy(ck_conv[i], layers[i].conv_state, cb, cudaMemcpyDeviceToDevice));
            CU(cudaMemcpy(ck_state[i], layers[i].state, sb, cudaMemcpyDeviceToDevice));
        }
        ck_pos = n_pos;
        if (has_mtp && n_pos > 0) {
            mtp_catch_up();
            CU(cudaMemcpy(ck_h, hbuf + (size_t) (n_pos - 1 - hb_first) * E, (size_t) E * sizeof(float), cudaMemcpyDeviceToDevice));
        }
    }
    bool rollback() {
        if (ck_pos < 0) return false;
        const size_t cb = (size_t) gC * (gK - 1) * sizeof(float), sb = (size_t) gH * gV * gD * sizeof(float);
        for (size_t i = 0; i < layers.size(); ++i) {
            if (!layers[i].recr) continue;
            CU(cudaMemcpy(layers[i].conv_state, ck_conv[i], cb, cudaMemcpyDeviceToDevice));
            CU(cudaMemcpy(layers[i].state, ck_state[i], sb, cudaMemcpyDeviceToDevice));
        }
        n_pos = ck_pos;
        hist.resize(n_pos);
        embd_trim();
        if (has_mtp && n_pos > 0) {
            hbuf = seqs[bound].hb;
            CU(cudaMemcpy(hbuf, ck_h, (size_t) E * sizeof(float), cudaMemcpyDeviceToDevice));
            hb_first = n_pos - 1;
            mtp_pos = std::min(mtp_pos, n_pos);
        }
        return true;
    }

    void reset() {
        ck_pos = -1;
        hist.clear(); mtp_pos = 0; hb_first = -1; hbuf = seqs[bound].hb; mtp_ahead = -1;
        n_pos = 0;
        seqs[bound].emb.clear();
        for (auto & l : layers) {
            if (l.recr) {
                CU(cudaMemset(l.conv_state, 0, (size_t) gC * (gK - 1) * sizeof(float)));
                CU(cudaMemset(l.state, 0, (size_t) gH * gV * gD * sizeof(float)));
            }
        }
    }
};

Engine::Engine(const EngineOptions & opt) : p_(new Impl(opt)) {}
Engine::~Engine() = default;
int Engine::n_vocab() const { return p_->V; }
int Engine::n_embd() const { return p_->E; }
int Engine::pos() const { return p_->n_pos; }
void Engine::reset() { p_->reset(); }
void Engine::checkpoint() { p_->checkpoint(); }
bool Engine::has_mtp() const { return p_->has_mtp; }
int32_t Engine::draft(int32_t next) { return p_->draft(next); }
float Engine::draft_confidence() const { return p_->draft_p; }
int32_t Engine::draft_more(int32_t guess) { return p_->draft_more(guess); }
void Engine::decode_spec(const int32_t * toks, int n, float * logits) { p_->decode_spec(toks, n, logits); }
int Engine::draft_plan(int32_t next, int32_t * guesses) { return p_->draft_plan(next, guesses); }
void Engine::reject(int n_drop) { p_->reject(n_drop); }
void Engine::debug_jump(int pos) { p_->debug_jump(pos); }
bool Engine::rollback() { return p_->rollback(); }
int Engine::checkpoint_pos() const { return p_->ck_pos; }
int Engine::n_ctx() const { return p_->opt.n_ctx; }
const Gguf & Engine::gguf() const { return p_->gg; }
void Engine::decode(int32_t token, float * logits) { p_->decode(&token, 1, logits, nullptr); }
void Engine::decode(const int32_t * tokens, int n, float * logits_last, float * logits_all) {
    p_->decode(tokens, n, logits_last, logits_all);
}
int Engine::n_seq() const { return (int) p_->seqs.size(); }
int Engine::seq() const { return p_->bound; }
void Engine::seq_use(int s) { p_->seq_use(s); }
void Engine::seq_release() { p_->seq_release(); }
int Engine::spec_sets() const { return p_->has_mtp ? p_->n_sp : 0; }
void Engine::decode_batch(const BatchItem * items, int n_items, float * logits) { p_->decode_batch(items, n_items, logits); }
void Engine::set_dump_layers(bool on) { p_->dump = on; }
const std::vector<std::vector<float>> & Engine::layer_dumps() const { return p_->dumps; }
const Timings & Engine::timings() const { return p_->tm; }
bool Engine::has_vision() const { return (bool) p_->vis; }
VisionInfo Engine::vision_info() const { if (!p_->vis) throw std::runtime_error("no vision encoder loaded"); return p_->vis->info; }
void Engine::encode_image(const float * chw, int w, int h, std::vector<float> & rows) { p_->vision_encode(chw, w, h, rows); }
void Engine::embd_set(int pos, std::shared_ptr<const std::vector<float>> rows) { p_->embd_set(pos, std::move(rows)); }

} // namespace nc
