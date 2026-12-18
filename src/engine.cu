// NemoChonk Nano forward pass: dense layers on the GPU, routed experts on the CPU.
#include "engine.hpp"
#include "cpu_expert.hpp"
#include "gguf.hpp"
#include "kernels.cuh"

#include <sys/mman.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <numeric>
#include <stdexcept>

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
};

struct Layer {
    bool recr = false;      // GDP (recurrent) instead of attention
    int  n_ff = 0;          // dense FFN width (0 = none)
    int  n_ff_exp = 0;      // expert width (0 = no MoE)

    float *attn_norm = nullptr, *hc_attn_read = nullptr, *hc_attn_write = nullptr, *hc_attn_mix = nullptr;
    float *ffn_norm = nullptr, *hc_ffn_read = nullptr, *hc_ffn_write = nullptr, *hc_ffn_mix = nullptr;

    // GDP
    Mat wq, wk, wv, wo, wg, alpha, beta;
    float *conv_w = nullptr, *ssm_a = nullptr, *dt_b = nullptr, *ssm_norm = nullptr;
    float *conv_state = nullptr, *state = nullptr;

    // attention + indexer
    Mat idx_qb, idx_k, idx_proj;
    float *idx_q_norm = nullptr, *idx_q_norm_b = nullptr, *idx_k_norm = nullptr, *idx_k_norm_b = nullptr;
    // KV cache: attention keys, values and indexer keys, fp32 or 8-bit blocks (see struct KV)
    float *cache_k = nullptr, *cache_v = nullptr, *cache_ik = nullptr;
    int8_t *qk = nullptr, *qv = nullptr, *qik = nullptr;
    uint16_t *sk = nullptr, *sv = nullptr, *sik = nullptr;

    // dense FFN
    Mat ffn_up, ffn_down;

    // MoE
    float *hc_moe_read = nullptr, *pre_exp_norm = nullptr, *routed_norm = nullptr;
    Mat gate_inp, latent_down, latent_up, up_shexp, down_shexp;
    const uint8_t *up_exps = nullptr, *down_exps = nullptr;   // host (mmap), MXFP4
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
    std::vector<float> miss_h, miss_o;
    std::vector<Miss> miss, hits;              // hits: e = cache slot
    std::vector<CpuGroup> cpu_groups;
    std::vector<int> tok_fill;
    std::vector<int> used_keys;
    // the batch
    int nB = 0;                                // tokens
    int pos0 = 0;                              // position of the first token
    std::future<double> cpu_job;               // CPU experts of the current MoE layer
    int cpu_layer = -1;
};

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
    int xc_fill_budget = 0, xc_swap_budget = 0;
    // MTP head / speculative decoding
    bool has_mtp = false;
    float * hbuf = nullptr;                    // trunk output states: row r = position hb_first + r
    int hb_first = -1;
    float * ck_h = nullptr;                    // the row of the checkpoint position - 1
    int mtp_pos = 0;                           // positions the MTP head has consumed
    int32_t mtp_ahead = -1;                    // the token it consumed at n_pos, ahead of the trunk
    bool save_mid = false;                     // this forward pass is a speculative pair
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
    std::vector<std::pair<std::string, double>> prof_acc;
    void prof(const char * name) {
        if (!profile) return;
        cudaDeviceSynchronize();
        const double t = now_ms();
        for (auto & p : prof_acc) if (p.first == name) { p.second += t - prof_t; prof_t = t; return; }
        prof_acc.emplace_back(name, t - prof_t); prof_t = t;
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
        save_hot_file();
        for (auto & p : prof_acc) fprintf(stderr, "  %-14s %7.3f ms/token\n", p.first.c_str(), p.second / std::max<uint64_t>(1, tm.tokens));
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

    template <typename T> T * dalloc(size_t n) {
        void * p; CU(cudaMalloc(&p, n * sizeof(T)));
        CU(cudaMemset(p, 0, n * sizeof(T)));
        dev_bytes += n * sizeof(T);
        return (T *) p;
    }
    template <typename T> T * pinned(size_t n) {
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
        if (S != 3 || gD != 128 || gV != 64 || head_dim != 256 || n_head != 16)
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
            l.wq = mat(b + "attn_q.weight", opt.fp8);
            l.wk = mat(b + "attn_k.weight", opt.fp8);
            l.wv = mat(b + "attn_v.weight", opt.fp8);
            l.wo = mat(b + "attn_output.weight", opt.fp8);
            if (l.recr) {
                l.wg = mat(b + "attn_gate.weight", opt.fp8);
                l.alpha = mat(b + "ssm_alpha.weight", opt.fp8);
                l.beta = mat(b + "ssm_beta.weight", opt.fp8);
                // conv weights are stored [K][C] with K fastest: already [C][K]
                l.conv_w = fvec(b + "ssm_conv1d.weight");
                l.ssm_a = fvec(b + "ssm_a.weight");
                l.dt_b = fvec(b + "ssm_dt.bias");
                l.ssm_norm = fvec(b + "ssm_norm.weight");
                l.conv_state = dalloc<float>((size_t) gC * (gK - 1));
                l.state = dalloc<float>((size_t) gH * gV * gD);
                if (has_mtp) {
                    l.sp_conv = dalloc<float>((size_t) gC * (gK - 1));
                    l.sp_state = dalloc<float>((size_t) gH * gV * gD);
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
                    l.qk = dalloc<int8_t>(nc * head_dim); l.sk = dalloc<uint16_t>(nc * head_dim / 32);
                    l.qv = dalloc<int8_t>(nc * head_dim); l.sv = dalloc<uint16_t>(nc * head_dim / 32);
                    l.qik = dalloc<int8_t>(nc * idx_dim); l.sik = dalloc<uint16_t>(nc * idx_dim / 32);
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
                l.gate_inp = mat(b + "ffn_gate_inp.weight", opt.fp8);
                l.latent_down = mat(b + "ffn_latent_down.weight", opt.fp8);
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
        out_head = mat("output.weight", opt.fp8 && opt.fp8_head);
        output_norm = fvec("output_norm.weight");
        hc_head_read = fvec("hc_head_read.weight");
        const Tensor & te = gg.tensor("token_embd.weight");
        if (te.type != T_BF16) throw std::runtime_error("token_embd must be BF16");
        tok_embd = (const uint16_t *) te.data;

        Bmax = std::max(1, opt.n_batch);
        has_other = Bmax >= 32;
        Bset = has_other ? (Bmax + 1) / 2 : Bmax;
        P = Bset * n_used;
        for (const Layer & l : layers) {
            if (!l.n_ff_exp) continue;
            if (xc_nff && xc_nff != l.n_ff_exp) throw std::runtime_error("expert sizes differ between layers");
            xc_nff = l.n_ff_exp;
        }
        alloc_scratch(*this);
        if (has_other) alloc_scratch(other);
        logits_d = dalloc<float>((size_t) head_B * V);
        hbuf = dalloc<float>((size_t) (Bmax + 2) * E);
        ck_h = dalloc<float>(E);
        CU(cudaDeviceSynchronize());
        fprintf(stderr, "nemochonk: %d layers, %.2f GiB on the GPU, loaded in %.1f s\n",
                n_layer, dev_bytes / 1073741824.0, (now_ms() - t0) / 1000.0);
        init_expert_cache();
    }

    void alloc_scratch(Scratch & s) {
        const size_t B = Bset;
        const size_t wide = std::max(gC, 12288);
        s.streams = dalloc<float>(B * E * S);
        s.cur = dalloc<float>(B * E); s.routed = dalloc<float>(B * E); s.upd = dalloc<float>(B * E);
        s.big = dalloc<float>(B * wide);
        s.mixed = dalloc<float>(B * gC);
        s.gate = dalloc<float>(B * gH * gV); s.alpha = dalloc<float>(B * gH); s.beta = dalloc<float>(B * gH * gR);
        s.gout = dalloc<float>(B * gH * gV);
        s.aq = dalloc<float>(B * n_head * head_dim); s.akv = dalloc<float>(B * head_dim);
        s.att_logits = dalloc<float>(B * n_head * std::min(opt.n_ctx, std::max(top_k, 1)));
        s.att_out = dalloc<float>(B * n_head * head_dim);
        s.iq = dalloc<float>(B * idx_heads * idx_dim); s.iqn = dalloc<float>(B * E); s.iw = dalloc<float>(B * idx_heads);
        s.iscore = dalloc<float>(B * opt.n_ctx);
        s.att_idx = dalloc<int>(B * top_k); s.att_m = dalloc<int>(B);
        s.moe_logits = dalloc<float>(B * (n_expert + n_lat));
        s.lat_out = dalloc<float>(B * n_lat); s.lat_n = dalloc<float>(B * n_lat); s.d_miss = dalloc<float>(B * n_lat);
        s.sh_h = dalloc<float>(B * 4096); s.sh_o = dalloc<float>(B * E);
        s.emb_d = dalloc<float>(B * E);
        s.h_moe = pinned<float>(B * (n_expert + n_lat)); s.h_lat = pinned<float>(B * n_lat);
        s.h_emb = pinned<float>(B * E);
        s.h_ctl = pinned<int>(5 * (size_t) P); s.d_ctl = dalloc<int>(5 * (size_t) P);
        s.exp_h = dalloc<float>((size_t) P * xc_nff); s.exp_o = dalloc<float>((size_t) P * n_lat);
    }

    // ---- GPU expert cache
    void init_expert_cache() {
        xc_slot_of.assign(layers.size() * (size_t) n_expert, -1);
        xc_count.assign(layers.size() * (size_t) n_expert, 0.0f);
        xc_down_off = (size_t) xc_nff * (n_lat / 32) * 17;
        xc_slot_bytes = xc_down_off + (size_t) n_lat * (xc_nff / 32) * 17;
        size_t free_b = 0, total_b = 0;
        CU(cudaMemGetInfo(&free_b, &total_b));
        const size_t reserve = (size_t) 256 << 20;
        size_t budget = free_b > reserve ? free_b - reserve : 0;
        if (opt.expert_cache_mb >= 0) budget = std::min(budget, (size_t) opt.expert_cache_mb << 20);
        xc_slots = (int) (budget / xc_slot_bytes);
        if (xc_slots > 0) {
            xc_pool = dalloc<uint8_t>((size_t) xc_slots * xc_slot_bytes);
            xc_stage = pinned<uint8_t>(xc_slot_bytes);
            xc_owner.assign(xc_slots, -1);
        }
        fprintf(stderr, "expert cache: %d slots (%.2f GiB) of %zu experts\n", xc_slots,
                (double) xc_slots * xc_slot_bytes / 1073741824.0, xc_count.size());
        if (xc_slots > 0 && !opt.hot_file.empty()) load_hot_file();
    }

    // one MXFP4 matrix: [rows][nblk][17 B] -> nibbles [rows][nblk][16 B] + exponents [rows][nblk]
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
        const size_t up_sz = xc_down_off, dn_sz = xc_slot_bytes - xc_down_off;
        repack(l.up_exps + e * up_sz, xc_stage, xc_nff, n_lat / 32);
        repack(l.down_exps + e * dn_sz, xc_stage + xc_down_off, n_lat, xc_nff / 32);
        CU(cudaMemcpy(xc_pool + (size_t) slot * xc_slot_bytes, xc_stage, xc_slot_bytes, cudaMemcpyHostToDevice));
        if (xc_owner[slot] >= 0) xc_slot_of[xc_owner[slot]] = -1;
        xc_owner[slot] = key;
        xc_slot_of[key] = slot;
        ++tm.expert_uploads;
        tm.upload_ms += now_ms() - t0;
    }

    // after a MoE layer ran: count the uses, fill free slots, replace cold experts by hotter ones
    void cache_maintain(const std::vector<int> & used_keys) {
        if (xc_slots == 0) return;
        static thread_local std::vector<int> cand;
        cand.clear();
        for (int key : used_keys) {
            xc_count[key] += 1.0f;
            if (xc_slot_of[key] >= 0) continue;
            if (xc_filled < xc_slots) {
                if (xc_fill_budget > 0) { upload_expert(key, xc_filled++); --xc_fill_budget; }
            } else {
                cand.push_back(key);
            }
        }
        if (cand.empty() || xc_swap_budget <= 0) return;
        std::sort(cand.begin(), cand.end(), [&](int a, int b) { return xc_count[a] > xc_count[b]; });
        cand.erase(std::unique(cand.begin(), cand.end()), cand.end());
        for (int key : cand) {
            if (xc_swap_budget <= 0) break;
            int victim = 0;
            for (int sl = 1; sl < xc_slots; ++sl) if (xc_count[xc_owner[sl]] < xc_count[xc_owner[victim]]) victim = sl;
            if (xc_count[key] <= 1.25f * xc_count[xc_owner[victim]] + 1.0f) break;
            upload_expert(key, victim);
            --xc_swap_budget;
        }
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
    int mm_nr = getenv("NC_MM_NR") ? atoi(getenv("NC_MM_NR")) : 4;   // rows per warp in the FP8 matmul
    // y[t] = W x[t] for B tokens (rows of x: xs apart, rows of y: ys apart)
    template <int NB> void mm_part(const Mat & m, const float * x, int xs, float * y, int ys, int groups) {
        const dim3 grid((m.rows + 7) / 8, groups);
        if (m.type == T_FP8) {
            const dim3 g4((m.rows + 8 * mm_nr - 1) / (8 * mm_nr), groups);
            const uint8_t * w = (const uint8_t *) m.p;
            switch (mm_nr) {
                case 1:  k_mm_fp8<1, NB><<<g4, 256>>>(w, m.ex, x, xs, y, ys, m.rows, m.cols); break;
                case 2:  k_mm_fp8<2, NB><<<g4, 256>>>(w, m.ex, x, xs, y, ys, m.rows, m.cols); break;
                default: k_mm_fp8<4, NB><<<g4, 256>>>(w, m.ex, x, xs, y, ys, m.rows, m.cols); break;
            }
        } else if (m.type == T_BF16) {
            k_mm_bf16<NB><<<grid, 256>>>((const uint16_t *) m.p, x, xs, y, ys, m.rows, m.cols, ref_round);
        } else {
            k_mm_f32<NB><<<grid, 256>>>((const float *) m.p, x, xs, y, ys, m.rows, m.cols);
        }
    }
    void mm(const Mat & m, const float * x, int xs, float * y, int ys, int B) {
        int t = 0;
        if (int g = (B - t) / 8) { mm_part<8>(m, x + (size_t) t * xs, xs, y + (size_t) t * ys, ys, g); t += g * 8; }
        if (int g = (B - t) / 4) { mm_part<4>(m, x + (size_t) t * xs, xs, y + (size_t) t * ys, ys, g); t += g * 4; }
        if (int g = (B - t) / 2) { mm_part<2>(m, x + (size_t) t * xs, xs, y + (size_t) t * ys, ys, g); t += g * 2; }
        if (B - t)               { mm_part<1>(m, x + (size_t) t * xs, xs, y + (size_t) t * ys, ys, 1); }
    }
    static unsigned nb(size_t n) { return (unsigned) ((n + 255) / 256); }
    void read(const float * w, const float * nw, float * out, int B) {
        k_read<<<B, 1024>>>(streams, w, nw, out, E, S, rms_eps);
    }
    void write(const float * mix, const float * w, const float * u, int B) {
        k_write<<<nb((size_t) B * E), 256>>>(streams, mix, w, u, B * E, S);
    }

    void gdp(Layer & l, int B) {
        // q | k | v into one channel vector, conv + SiLU, then the delta updates
        mm(l.wq, cur, E, big, gC, B);
        mm(l.wk, cur, E, big + l.wq.rows, gC, B);
        mm(l.wv, cur, E, big + l.wq.rows + l.wk.rows, gC, B);
        mm(l.wg, cur, E, gate, gH * gV, B);
        mm(l.alpha, cur, E, alpha, gH, B);
        mm(l.beta, cur, E, beta, gH * gR, B);
        prof("gdp proj");
        k_gdp_conv<<<nb(gC), 256>>>(l.conv_state, l.conv_w, big, mixed, gC, gK, B, save_mid ? l.sp_conv : nullptr);
        k_gdp_step<<<gH, 1024>>>(l.state, mixed, gC, alpha, beta, l.dt_b, l.ssm_a, gate, l.ssm_norm, gout,
                               gH, gD, gV, gR, rms_eps, B, save_mid ? l.sp_state : nullptr);
        prof("gdp step");
        mm(l.wo, gout, gH * gV, upd, E, B);
    }

    void attention(Layer & l, int B) {
        const int n_max = pos0 + B;
        const int qd = n_head * head_dim;
        mm(l.wq, cur, E, aq, qd, B);
        const bool q8 = l.qk != nullptr;
        float * tk = big, * tv = big + (size_t) B * head_dim, * tik = big + (size_t) 2 * B * head_dim;
        mm(l.wk, cur, E, q8 ? tk : l.cache_k + (size_t) pos0 * head_dim, head_dim, B);
        mm(l.wv, cur, E, q8 ? tv : l.cache_v + (size_t) pos0 * head_dim, head_dim, B);
        // indexer key: LayerNorm(W_ik x)
        mm(l.idx_k, cur, E, akv, idx_dim, B);
        k_layer_norm<<<B, 128>>>(akv, l.idx_k_norm, l.idx_k_norm_b, q8 ? tik : l.cache_ik + (size_t) pos0 * idx_dim, idx_dim, ln_eps);
        if (q8) {
            k_q8_store<<<B, head_dim>>>(tk, l.qk, l.sk, pos0, head_dim);
            k_q8_store<<<B, head_dim>>>(tv, l.qv, l.sv, pos0, head_dim);
            k_q8_store<<<B, idx_dim>>>(tik, l.qik, l.sik, pos0, idx_dim);
        }
        const KVStore ck{l.cache_k, l.qk, l.sk}, cv{l.cache_v, l.qv, l.sv}, cik{l.cache_ik, l.qik, l.sik};

        const int * idx = nullptr;
        int m_max = n_max;
        if (n_max > top_k) {
            // sparse attention: every query keeps its top-k positions by indexer score
            k_layer_norm<<<B, 1024>>>(cur, l.idx_q_norm, l.idx_q_norm_b, iqn, E, ln_eps);
            mm(l.idx_qb, iqn, E, iq, idx_heads * idx_dim, B);
            mm(l.idx_proj, cur, E, iw, idx_heads, B);
            k_scale<<<nb(B * idx_heads), 256>>>(iw, B * idx_heads, 1.0f / sqrtf((float) (idx_dim * idx_heads)));
            k_indexer_scores<<<dim3(nb(n_max), B), 256>>>(cik, iq, iw, iscore, opt.n_ctx, pos0, idx_dim, idx_heads);
            k_topk_select<<<B, 1024>>>(iscore, opt.n_ctx, pos0, top_k, att_idx, att_m);
            idx = att_idx;
            m_max = top_k;
        }
        k_attn_scores<<<dim3(m_max, B), n_head * 32>>>(ck, aq, idx, att_m, top_k, pos0, att_logits, m_max,
                                                       head_dim, n_head, 1.0f / sqrtf((float) head_dim));
        k_attn_out<<<dim3(n_head, B), 256>>>(cv, idx, att_m, top_k, pos0, att_logits, m_max, att_out,
                                             head_dim, n_head);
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
    std::function<double()> moe_front(Layer & l, int B) {
        const int il = (int) (&l - layers.data());
        const int nff = l.n_ff_exp;
        const int ms = n_expert + n_lat;            // row of moe_logits: router logits | latent
        // GPU: router logits + latent from `routed`; shared expert from `cur`
        mm(l.gate_inp, routed, E, moe_logits, ms, B);
        mm(l.latent_down, routed, E, moe_logits + n_expert, ms, B);
        mm(l.up_shexp, cur, E, sh_h, nff, B);
        k_relu_sqr<<<nb((size_t) B * nff), 256>>>(sh_h, B * nff, clamp);
        mm(l.down_shexp, sh_h, nff, sh_o, E, B);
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
                const int slot = xc_slots ? xc_slot_of[key] : -1;
                if (slot >= 0) hits.push_back({slot, t, w});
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
        }
        prof("moe gpu exp");

        tm.expert_calls += (uint64_t) B * n_used; tm.expert_hits += n_hit;
        // CPU pairs, grouped by expert, up to 8 tokens per group. The job only touches
        // what it captured: the sets are swapped while it runs.
        const int n_miss = (int) miss.size();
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
        float * mh = miss_h.data(), * mo = miss_o.data();
        const float * hm = h_moe;
        float * hl = h_lat;
        const uint8_t * up = l.up_exps, * dn = l.down_exps;
        ThreadPool * tp = &pool;
        const int nl = n_lat, ne = n_expert;
        const float cl = clamp;
        return [=]() -> double {
            const double t0 = now_ms();
            memset(hl, 0, (size_t) B * nl * sizeof(float));
            if (n_miss == 0) return 0.0;
            const size_t up_sz = (size_t) nff * (nl / 32) * 17;
            const size_t dn_sz = (size_t) nl * (nff / 32) * 17;
            const int C = std::clamp(2 * tp->size() / G, 1, 16);     // rows split over the threads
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

    void moe_back(Layer & l, int B, double cpu_ms) {
        tm.expert_ms += cpu_ms;
        prof("moe cpu exp");
        CU(cudaMemcpy(d_miss, h_lat, (size_t) B * n_lat * sizeof(float), cudaMemcpyHostToDevice));
        k_exp_combine<<<dim3(nb(n_lat), B), 256>>>(lat_out, d_miss, exp_o, d_ctl + 2 * P, n_used, n_lat);
        cache_maintain(used_keys);

        k_rms_norm<<<B, 256>>>(lat_out, l.routed_norm, lat_n, n_lat, rms_eps);
        mm(l.latent_up, lat_n, n_lat, upd, E, B);
        k_add<<<nb((size_t) B * E), 256>>>(upd, sh_o, B * E);
    }

    // ---- one batch through the layers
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
        CU(cudaMemcpy(emb_d, h_emb, (size_t) B * E * sizeof(float), cudaMemcpyHostToDevice));
    }

    // mixer and, where the layer has one, the read for the FFN
    void layer_mixer(Layer & l) {
        const int B = nB;
        read(l.hc_attn_read, l.attn_norm, cur, B);
        if (l.n_ff_exp) read(l.hc_moe_read, l.pre_exp_norm, routed, B);   // before the mixer writes
        prof("read/write");
        if (l.recr) gdp(l, B); else attention(l, B);
        prof(l.recr ? "gdp wo" : "attention");
        write(l.hc_attn_mix, l.hc_attn_write, upd, B);
        if (l.n_ff || l.n_ff_exp) {
            read(l.hc_ffn_read, l.ffn_norm, cur, B);
            prof("read/write");
        }
    }
    void layer_dense_ffn(Layer & l) {
        dense_ffn(l, nB);
        prof("dense ffn");
        write(l.hc_ffn_mix, l.hc_ffn_write, upd, nB);
    }
    void layer_moe_finish(Layer & l, double cpu_ms) {
        moe_back(l, nB, cpu_ms);
        prof("moe tail");
        write(l.hc_ffn_mix, l.hc_ffn_write, upd, nB);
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
    void hb_shift() {
        if (!has_mtp) return;
        if (n_pos == 0) {
            CU(cudaMemset(hbuf, 0, (size_t) E * sizeof(float)));
        } else {
            const int r = n_pos - 1 - hb_first;
            if (r < 0 || r > Bmax + 1) throw std::runtime_error("MTP: lost the previous output state");
            if (r != 0) CU(cudaMemcpy(hbuf, hbuf + (size_t) r * E, (size_t) E * sizeof(float), cudaMemcpyDeviceToDevice));
        }
        hb_first = n_pos - 1;
    }

    // The MTP head over the next n positions it has not seen, pairing each token with the trunk
    // state of the position before it. logits: [V] after the last one, or null.
    void mtp_run(const int32_t * toks, int n, float * logits) {
        Layer & l = layers[n_layer];
        use(0);
        for (int i = 0; i < n; i += Bset) {
            const int B = std::min(Bset, n - i);
            const int p0 = mtp_pos;
            const int hr = p0 - 1 - hb_first;
            if (hr < 0 || hr + B > Bmax + 2) throw std::runtime_error("MTP: output states not available");
            upload_embd(toks + i, B, p0);
            float * x0 = streams, * res = streams + (size_t) B * E;
            k_rms_norm_s<<<B, 1024>>>(emb_d, E, l.enorm, big, 2 * E, E, rms_eps);
            k_rms_norm_s<<<B, 1024>>>(hbuf + (size_t) hr * E, E, l.hnorm, big + E, 2 * E, E, rms_eps);
            mm(l.eh_proj, big, 2 * E, x0, E, B);
            k_rms_norm<<<B, 1024>>>(x0, l.attn_norm, cur, E, rms_eps);
            attention(l, B);
            k_sum<<<nb((size_t) B * E), 256>>>(res, x0, upd, B * E);
            k_rms_norm<<<B, 1024>>>(res, l.ffn_norm, cur, E, rms_eps);
            k_rms_norm<<<B, 1024>>>(x0, l.pre_exp_norm, routed, E, rms_eps);
            xc_fill_budget = 16 * B; xc_swap_budget = 8 + B / 2;
            const auto job = moe_front(l, B);
            moe_back(l, B, job());
            mtp_pos += B;
            if (logits && i + B == n) {
                k_add<<<nb(E), 256>>>(res + (size_t) (B - 1) * E, upd + (size_t) (B - 1) * E, E);
                k_rms_norm<<<1, 1024>>>(res + (size_t) (B - 1) * E, l.shared_head_norm, cur, E, rms_eps);
                mm(out_head, cur, E, logits_d, V, 1);
                CU(cudaMemcpy(logits, logits_d, (size_t) V * sizeof(float), cudaMemcpyDeviceToHost));
            }
        }
        prof("mtp");
    }
    // bring the MTP head up to the trunk
    void mtp_catch_up() {
        if (!has_mtp) return;
        if (mtp_pos > n_pos) { mtp_pos = n_pos; return; }     // it was ahead and the trunk went elsewhere
        if (mtp_pos < n_pos) mtp_run(hist.data() + mtp_pos, n_pos - mtp_pos, nullptr);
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
        mtp_run(mtp_toks.data(), (int) mtp_toks.size(), mtp_logits.data());
        mtp_ahead = next;
        return (int32_t) (std::max_element(mtp_logits.begin(), mtp_logits.end()) - mtp_logits.begin());
    }
    void decode_spec(int32_t next, int32_t guess, float * l_next, float * l_guess) {
        const int32_t pair[2] = {next, guess};
        spec_logits.resize((size_t) 2 * V);
        save_mid = true;
        try { forward(pair, 2, nullptr, spec_logits.data()); } catch (...) { save_mid = false; throw; }
        save_mid = false;
        memcpy(l_next, spec_logits.data(), (size_t) V * sizeof(float));
        memcpy(l_guess, spec_logits.data() + V, (size_t) V * sizeof(float));
    }
    void reject() {
        for (auto & l : layers) {
            if (!l.recr) continue;
            std::swap(l.conv_state, l.sp_conv);
            std::swap(l.state, l.sp_state);
        }
        n_pos -= 1;
        hist.resize(n_pos);
    }
    std::vector<int32_t> mtp_toks;
    std::vector<float> mtp_logits, spec_logits;

    void head(int B, float * logits_last, float * logits_all, int all_off) {
        // cur holds the head input of the B tokens (trunk_out)
        if (logits_all) {
            for (int t = 0; t < B; t += head_B) {       // the head a few tokens at a time: [head_B][V] scratch
                const int nb_ = std::min(head_B, B - t);
                mm(out_head, cur + (size_t) t * E, E, logits_d, V, nb_);
                CU(cudaMemcpy(logits_all + (size_t) (all_off + t) * V, logits_d, (size_t) nb_ * V * sizeof(float), cudaMemcpyDeviceToHost));
            }
            if (logits_last) memcpy(logits_last, logits_all + (size_t) (all_off + B - 1) * V, (size_t) V * sizeof(float));
        } else if (logits_last) {
            mm(out_head, cur + (size_t) (B - 1) * E, E, logits_d, V, 1);
            prof("head");
            CU(cudaMemcpy(logits_last, logits_d, (size_t) V * sizeof(float), cudaMemcpyDeviceToHost));
        }
    }

    // One forward pass over B consecutive tokens (B <= Bmax).
    // logits_last: [V] for the last token; logits_all: [B][V]. Either may be null.
    void forward(const int32_t * tokens, int B, float * logits_last, float * logits_all) {
        if (n_pos + B > opt.n_ctx) throw std::runtime_error("context full");
        const double t_start = now_ms();
        const double e0 = tm.expert_ms;
        xc_fill_budget = 16 * B; xc_swap_budget = 8 + B / 2;
        const bool piped = has_other && (B > Bset || (B >= 32 && !dump && !profile));
        // the MTP head ran ahead on a token that is not the one coming now: its position is redone
        if (has_mtp && mtp_pos > n_pos && tokens[0] != mtp_ahead) mtp_pos = n_pos;
        hb_shift();
        if (!piped) {
            if (B > Bset) throw std::runtime_error("batch too large for one set");
            use(0);
            embed(tokens, B, n_pos);
            if (dump) dumps.assign(n_layer, {});
            if (profile) { cudaDeviceSynchronize(); prof_t = now_ms(); }
            for (int il = 0; il < n_layer; ++il) {
                Layer & l = layers[il];
                layer_mixer(l);
                if (l.n_ff_exp) {
                    const auto job = moe_front(l, B);
                    layer_moe_finish(l, job());
                } else if (l.n_ff) {
                    layer_dense_ffn(l);
                }
                if (dump) {
                    dumps[il].resize((size_t) E * S);
                    CU(cudaMemcpy(dumps[il].data(), streams + (size_t) (B - 1) * E * S, (size_t) E * S * sizeof(float),
                                  cudaMemcpyDeviceToHost));
                }
            }
            trunk_out(1);
            head(B, logits_last, logits_all, 0);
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
        hist.resize(n_pos);
        hist.insert(hist.end(), tokens, tokens + B);
        n_pos += B;
        const uint64_t before = tm.tokens;
        tm.tokens += B;
        if ((before >> 11) != (tm.tokens >> 11)) for (float & c : xc_count) c *= 0.5f;   // age the use counts
        tm.dense_ms += (now_ms() - t_start) - (tm.expert_ms - e0);
    }

    // logits_last: [V] of the final token; logits_all: [n][V]
    void decode(const int32_t * tokens, int n, float * logits_last, float * logits_all) {
        for (int i = 0; i < n; i += Bmax) {
            const int B = std::min(Bmax, n - i);
            const bool last = i + B == n;
            forward(tokens + i, B, last ? logits_last : nullptr, logits_all ? logits_all + (size_t) i * V : nullptr);
            if (B > 1) mtp_catch_up();     // prefill; single tokens are caught up by the next draft()
        }
    }

    // The recurrent state at one position (the attention caches are positional and need no copy).
    std::vector<float *> ck_conv, ck_state;
    int ck_pos = -1;
    void checkpoint() {
        const size_t cb = (size_t) gC * (gK - 1) * sizeof(float), sb = (size_t) gH * gV * gD * sizeof(float);
        if (ck_conv.empty()) {
            for (auto & l : layers) {
                ck_conv.push_back(l.recr ? dalloc<float>(cb / sizeof(float)) : nullptr);
                ck_state.push_back(l.recr ? dalloc<float>(sb / sizeof(float)) : nullptr);
            }
        }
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
        if (has_mtp && n_pos > 0) {
            CU(cudaMemcpy(hbuf, ck_h, (size_t) E * sizeof(float), cudaMemcpyDeviceToDevice));
            hb_first = n_pos - 1;
            mtp_pos = std::min(mtp_pos, n_pos);
        }
        return true;
    }

    void reset() {
        ck_pos = -1;
        hist.clear(); mtp_pos = 0; hb_first = -1;
        n_pos = 0;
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
void Engine::decode_spec(int32_t next, int32_t guess, float * a, float * b) { p_->decode_spec(next, guess, a, b); }
void Engine::reject() { p_->reject(); }
bool Engine::rollback() { return p_->rollback(); }
int Engine::checkpoint_pos() const { return p_->ck_pos; }
int Engine::n_ctx() const { return p_->opt.n_ctx; }
const Gguf & Engine::gguf() const { return p_->gg; }
void Engine::decode(int32_t token, float * logits) { p_->decode(&token, 1, logits, nullptr); }
void Engine::decode(const int32_t * tokens, int n, float * logits_last, float * logits_all) {
    p_->decode(tokens, n, logits_last, logits_all);
}
void Engine::set_dump_layers(bool on) { p_->dump = on; }
const std::vector<std::vector<float>> & Engine::layer_dumps() const { return p_->dumps; }
const Timings & Engine::timings() const { return p_->tm; }

} // namespace nc
