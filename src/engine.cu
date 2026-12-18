// NemoChonk Nano forward pass: dense layers on the GPU, routed experts on the CPU.
#include "engine.hpp"
#include "cpu_expert.hpp"
#include "gguf.hpp"
#include "kernels.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    float *cache_k = nullptr, *cache_v = nullptr, *cache_ik = nullptr;

    // dense FFN
    Mat ffn_up, ffn_down;

    // MoE
    float *hc_moe_read = nullptr, *pre_exp_norm = nullptr, *routed_norm = nullptr;
    Mat gate_inp, latent_down, latent_up, up_shexp, down_shexp;
    const uint8_t *up_exps = nullptr, *down_exps = nullptr;   // host (mmap), MXFP4
    const float * exp_probs_b = nullptr;                      // host
};

} // namespace

struct Engine::Impl {
    EngineOptions opt;
    Gguf gg;
    ExpertPool pool;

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

    // device scratch
    float *streams, *cur, *routed, *upd, *big, *mixed, *gate, *alpha, *beta, *gout;
    float *aq, *akv, *att_logits, *att_out, *iq, *iqn, *iw, *iscore;
    int * att_idx;
    float *moe_logits, *latent, *lat_out, *lat_n, *sh_h, *sh_o, *logits_d, *emb_d;
    // pinned host
    float *h_moe, *h_lat, *h_emb, *h_score;
    int * h_idx;

    int n_pos = 0;
    int ref_round = getenv("NC_REF_ROUND") ? atoi(getenv("NC_REF_ROUND")) : 0;   // emulate ggml-cpu bf16 activation rounding
    bool dump = false;
    std::vector<std::vector<float>> dumps;
    Timings tm;
    size_t dev_bytes = 0;

    Impl(const EngineOptions & o) : opt(o), gg(o.model_path), pool(std::max(0, o.n_threads - 1)) { g_ref_q8 = ref_round != 0; load(); }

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
        layers.resize(n_layer);
        for (int il = 0; il < n_layer; ++il) {
            Layer & l = layers[il];
            const std::string b = "blk." + std::to_string(il) + ".";
            l.recr = kv_heads[il] == 0;
            l.n_ff = (int) ff[il];
            l.n_ff_exp = (int) ffe[il];
            l.attn_norm = fvec(b + "attn_norm.weight");
            l.hc_attn_read = fvec(b + "hc_attn_read.weight");
            l.hc_attn_write = fvec(b + "hc_attn_write.weight");
            l.hc_attn_mix = fvec(b + "hc_attn_mix.weight");
            l.wq = mat(b + "attn_q.weight");
            l.wk = mat(b + "attn_k.weight");
            l.wv = mat(b + "attn_v.weight");
            l.wo = mat(b + "attn_output.weight");
            if (l.recr) {
                l.wg = mat(b + "attn_gate.weight");
                l.alpha = mat(b + "ssm_alpha.weight");
                l.beta = mat(b + "ssm_beta.weight");
                // conv weights are stored [K][C] with K fastest: already [C][K]
                l.conv_w = fvec(b + "ssm_conv1d.weight");
                l.ssm_a = fvec(b + "ssm_a.weight");
                l.dt_b = fvec(b + "ssm_dt.bias");
                l.ssm_norm = fvec(b + "ssm_norm.weight");
                l.conv_state = dalloc<float>((size_t) gC * (gK - 1));
                l.state = dalloc<float>((size_t) gH * gV * gD);
            } else {
                l.idx_qb = mat(b + "indexer.attn_q_b.weight");
                l.idx_k = mat(b + "indexer.attn_k.weight");
                l.idx_proj = mat(b + "indexer.proj.weight");
                l.idx_q_norm = fvec(b + "indexer.q_norm.weight");
                l.idx_q_norm_b = fvec(b + "indexer.q_norm.bias");
                l.idx_k_norm = fvec(b + "indexer.k_norm.weight");
                l.idx_k_norm_b = fvec(b + "indexer.k_norm.bias");
                l.cache_k = dalloc<float>((size_t) opt.n_ctx * head_dim);
                l.cache_v = dalloc<float>((size_t) opt.n_ctx * head_dim);
                l.cache_ik = dalloc<float>((size_t) opt.n_ctx * idx_dim);
            }
            if (l.n_ff || l.n_ff_exp) {
                l.ffn_norm = fvec(b + "ffn_norm.weight");
                l.hc_ffn_read = fvec(b + "hc_ffn_read.weight");
                l.hc_ffn_write = fvec(b + "hc_ffn_write.weight");
                l.hc_ffn_mix = fvec(b + "hc_ffn_mix.weight");
            }
            if (l.n_ff) {
                l.ffn_up = mat(b + "ffn_up.weight");
                l.ffn_down = mat(b + "ffn_down.weight");
            }
            if (l.n_ff_exp) {
                l.hc_moe_read = fvec(b + "hc_moe_read.weight");
                l.pre_exp_norm = fvec(b + "ffn_pre_exp_norm.weight");
                l.routed_norm = fvec(b + "ffn_routed_norm.weight");
                l.gate_inp = mat(b + "ffn_gate_inp.weight");
                l.latent_down = mat(b + "ffn_latent_down.weight");
                l.latent_up = mat(b + "ffn_latent_up.weight");
                l.up_shexp = mat(b + "ffn_up_shexp.weight");
                l.down_shexp = mat(b + "ffn_down_shexp.weight");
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
        out_head = mat("output.weight");
        output_norm = fvec("output_norm.weight");
        hc_head_read = fvec("hc_head_read.weight");
        const Tensor & te = gg.tensor("token_embd.weight");
        if (te.type != T_BF16) throw std::runtime_error("token_embd must be BF16");
        tok_embd = (const uint16_t *) te.data;

        streams = dalloc<float>((size_t) E * S);
        cur = dalloc<float>(E); routed = dalloc<float>(E); upd = dalloc<float>(E);
        big = dalloc<float>(gC > 12288 ? gC : 12288);
        mixed = dalloc<float>(gC);
        gate = dalloc<float>(gH * gV); alpha = dalloc<float>(gH); beta = dalloc<float>(gH * gR);
        gout = dalloc<float>(gH * gV);
        aq = dalloc<float>(n_head * head_dim); akv = dalloc<float>(head_dim);
        att_logits = dalloc<float>((size_t) n_head * std::min(opt.n_ctx, std::max(top_k, 1)) + n_head);
        att_out = dalloc<float>(n_head * head_dim);
        iq = dalloc<float>(idx_heads * idx_dim); iqn = dalloc<float>(E); iw = dalloc<float>(idx_heads);
        iscore = dalloc<float>(opt.n_ctx);
        att_idx = dalloc<int>(top_k);
        moe_logits = dalloc<float>(n_expert + n_lat); latent = moe_logits + n_expert;
        lat_out = dalloc<float>(n_lat); lat_n = dalloc<float>(n_lat);
        sh_h = dalloc<float>(4096); sh_o = dalloc<float>(E);
        logits_d = dalloc<float>(V); emb_d = dalloc<float>(E);
        h_moe = pinned<float>(n_expert + n_lat); h_lat = pinned<float>(n_lat);
        h_emb = pinned<float>(E); h_score = pinned<float>(opt.n_ctx); h_idx = pinned<int>(top_k);
        CU(cudaDeviceSynchronize());
        fprintf(stderr, "nemochonk: %d layers, %.2f GiB on the GPU, loaded in %.1f s\n",
                n_layer, dev_bytes / 1073741824.0, (now_ms() - t0) / 1000.0);
    }

    // ---- kernel launch helpers
    void mv(const Mat & m, const float * x, float * y) {
        const int rpb = 8;
        if (m.type == T_BF16) {
            k_matvec_bf16<<<(m.rows + rpb - 1) / rpb, rpb * 32>>>((const uint16_t *) m.p, x, y, m.rows, m.cols, ref_round);
        } else {
            k_matvec_f32<<<(m.rows + rpb - 1) / rpb, rpb * 32>>>((const float *) m.p, x, y, m.rows, m.cols);
        }
    }
    void read(const float * w, const float * nw, float * out) {
        k_read<<<1, 1024>>>(streams, w, nw, out, E, S, rms_eps);
    }
    void write(const float * mix, const float * w, const float * u) {
        k_write<<<(E + 255) / 256, 256>>>(streams, mix, w, u, E, S);
    }

    void gdp(Layer & l) {
        // q | k | v into one channel vector, conv + SiLU, then the delta updates
        mv(l.wq, cur, big);
        mv(l.wk, cur, big + l.wq.rows);
        mv(l.wv, cur, big + l.wq.rows + l.wk.rows);
        mv(l.wg, cur, gate);
        mv(l.alpha, cur, alpha);
        mv(l.beta, cur, beta);
        k_gdp_conv<<<(gC + 255) / 256, 256>>>(l.conv_state, l.conv_w, big, mixed, gC, gK);
        k_gdp_step<<<gH, gD>>>(l.state, mixed, alpha, beta, l.dt_b, l.ssm_a, gate, l.ssm_norm, gout,
                               gH, gD, gV, gR, rms_eps);
        mv(l.wo, gout, upd);
    }

    void attention(Layer & l) {
        const int pos = n_pos;
        const int n = pos + 1;
        mv(l.wq, cur, aq);
        mv(l.wk, cur, l.cache_k + (size_t) pos * head_dim);
        mv(l.wv, cur, l.cache_v + (size_t) pos * head_dim);
        // indexer key: LayerNorm(W_ik x)
        mv(l.idx_k, cur, akv);
        k_layer_norm<<<1, 128>>>(akv, l.idx_k_norm, l.idx_k_norm_b, l.cache_ik + (size_t) pos * idx_dim, idx_dim, ln_eps);

        const int * idx = nullptr;
        int m = n;
        if (n > top_k) {
            k_layer_norm<<<1, 1024>>>(cur, l.idx_q_norm, l.idx_q_norm_b, iqn, E, ln_eps);
            mv(l.idx_qb, iqn, iq);
            mv(l.idx_proj, cur, iw);
            k_scale<<<1, 32>>>(iw, idx_heads, 1.0f / sqrtf((float) (idx_dim * idx_heads)));
            k_indexer_scores<<<(n + 255) / 256, 256>>>(l.cache_ik, iq, iw, iscore, n, idx_dim, idx_heads);
            const double t0 = now_ms();
            CU(cudaMemcpy(h_score, iscore, (size_t) n * sizeof(float), cudaMemcpyDeviceToHost));
            std::vector<int> order(n);
            std::iota(order.begin(), order.end(), 0);
            std::nth_element(order.begin(), order.begin() + top_k, order.end(),
                             [&](int a, int b) { return h_score[a] > h_score[b]; });
            std::sort(order.begin(), order.begin() + top_k);
            memcpy(h_idx, order.data(), (size_t) top_k * sizeof(int));
            CU(cudaMemcpy(att_idx, h_idx, (size_t) top_k * sizeof(int), cudaMemcpyHostToDevice));
            tm.sync_ms += now_ms() - t0;
            idx = att_idx;
            m = top_k;
        }
        k_attn_scores<<<m, n_head * 32>>>(l.cache_k, aq, idx, att_logits, m, head_dim, n_head, 1.0f / sqrtf((float) head_dim));
        k_attn_out<<<n_head, 256>>>(l.cache_v, idx, att_logits, att_out, m, head_dim);
        mv(l.wo, att_out, upd);
    }

    void dense_ffn(Layer & l) {
        mv(l.ffn_up, cur, big);
        k_relu_sqr<<<(l.n_ff + 255) / 256, 256>>>(big, l.n_ff, clamp);
        mv(l.ffn_down, big, upd);
    }

    void moe(Layer & l) {
        // GPU: router logits + latent from `routed`; shared expert from `cur`
        mv(l.gate_inp, routed, moe_logits);
        mv(l.latent_down, routed, latent);
        mv(l.up_shexp, cur, sh_h);
        k_relu_sqr<<<(l.n_ff_exp + 255) / 256, 256>>>(sh_h, l.n_ff_exp, clamp);
        mv(l.down_shexp, sh_h, sh_o);

        double t0 = now_ms();
        CU(cudaMemcpy(h_moe, moe_logits, (size_t) (n_expert + n_lat) * sizeof(float), cudaMemcpyDeviceToHost));
        double t1 = now_ms();

        // routing: sigmoid scores, the bias only steers the selection
        float prob[512], sel_score[512];
        int order[512];
        for (int e = 0; e < n_expert; ++e) {
            prob[e] = 1.0f / (1.0f + expf(-h_moe[e]));
            sel_score[e] = prob[e] + l.exp_probs_b[e];
            order[e] = e;
        }
        std::partial_sort(order, order + n_used, order + n_expert,
                          [&](int a, int b) { return sel_score[a] > sel_score[b]; });
        float wsum = 0.0f;
        for (int i = 0; i < n_used; ++i) wsum += prob[order[i]];
        wsum = std::max(wsum, 6.103515625e-5f);

        const size_t up_sz = (size_t) l.n_ff_exp * (n_lat / 32) * 17;
        const size_t dn_sz = (size_t) n_lat * (l.n_ff_exp / 32) * 17;
        ExpertJob jobs[16];
        static thread_local std::vector<float> outs;
        outs.resize((size_t) n_used * n_lat);
        for (int i = 0; i < n_used; ++i) {
            const int e = order[i];
            jobs[i] = {l.up_exps + e * up_sz, l.down_exps + e * dn_sz, h_moe + n_expert,
                       outs.data() + (size_t) i * n_lat, n_lat, l.n_ff_exp, clamp};
        }
        pool.run(jobs, n_used);
        if (const char * df = getenv("NC_MOE_DUMP")) {
            // debugging aid: MoE intermediates of one layer (NC_MOE_LAYER), last call wins
            const char * dl = getenv("NC_MOE_LAYER");
            if (&l - layers.data() == (dl ? atoi(dl) : 4)) {
                FILE * f = fopen(df, "wb");
                float w[16];
                for (int i = 0; i < n_used; ++i) w[i] = prob[order[i]] / wsum * w_scale;
                fwrite(order, sizeof(int), n_used, f);
                fwrite(w, sizeof(float), n_used, f);
                fwrite(h_moe + n_expert, sizeof(float), n_lat, f);
                fwrite(outs.data(), sizeof(float), outs.size(), f);
                fclose(f);
            }
        }
        for (int j = 0; j < n_lat; ++j) h_lat[j] = 0.0f;
        for (int i = 0; i < n_used; ++i) {
            const float w = prob[order[i]] / wsum * w_scale;
            const float * o = outs.data() + (size_t) i * n_lat;
            for (int j = 0; j < n_lat; ++j) h_lat[j] += w * o[j];
        }
        double t2 = now_ms();
        tm.expert_ms += t2 - t1;
        CU(cudaMemcpy(lat_out, h_lat, (size_t) n_lat * sizeof(float), cudaMemcpyHostToDevice));

        k_rms_norm<<<1, 256>>>(lat_out, l.routed_norm, lat_n, n_lat, rms_eps);
        mv(l.latent_up, lat_n, upd);
        k_add<<<(E + 255) / 256, 256>>>(upd, sh_o, E);
    }

    void decode(int32_t token, float * logits) {
        if (token < 0 || token >= V) throw std::runtime_error("token out of range");
        if (n_pos >= opt.n_ctx) throw std::runtime_error("context full");
        const double t_start = now_ms();
        const double e0 = tm.expert_ms, s0 = tm.sync_ms;
        const uint16_t * row = tok_embd + (size_t) token * E;
        for (int i = 0; i < E; ++i) {
            const uint32_t b = (uint32_t) row[i] << 16;
            memcpy(&h_emb[i], &b, 4);
        }
        CU(cudaMemcpy(emb_d, h_emb, (size_t) E * sizeof(float), cudaMemcpyHostToDevice));
        k_init_streams<<<(E + 255) / 256, 256>>>(streams, emb_d, E, S);
        if (dump) dumps.assign(n_layer, {});

        for (int il = 0; il < n_layer; ++il) {
            Layer & l = layers[il];
            read(l.hc_attn_read, l.attn_norm, cur);
            if (l.n_ff_exp) read(l.hc_moe_read, l.pre_exp_norm, routed);   // before the mixer writes
            if (l.recr) gdp(l); else attention(l);
            write(l.hc_attn_mix, l.hc_attn_write, upd);
            if (l.n_ff || l.n_ff_exp) {
                read(l.hc_ffn_read, l.ffn_norm, cur);
                if (l.n_ff_exp) moe(l); else dense_ffn(l);
                write(l.hc_ffn_mix, l.hc_ffn_write, upd);
            }
            if (dump) {
                dumps[il].resize((size_t) E * S);
                CU(cudaMemcpy(dumps[il].data(), streams, (size_t) E * S * sizeof(float), cudaMemcpyDeviceToHost));
            }
        }
        if (logits) {
            read(hc_head_read, output_norm, cur);
            mv(out_head, cur, logits_d);
            CU(cudaMemcpy(logits, logits_d, (size_t) V * sizeof(float), cudaMemcpyDeviceToHost));
        } else {
            CU(cudaDeviceSynchronize());
        }
        ++n_pos;
        ++tm.tokens;
        tm.dense_ms += (now_ms() - t_start) - (tm.expert_ms - e0) - (tm.sync_ms - s0);
    }

    void reset() {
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
void Engine::decode(int32_t token, float * logits) { p_->decode(token, logits); }
void Engine::set_dump_layers(bool on) { p_->dump = on; }
const std::vector<std::vector<float>> & Engine::layer_dumps() const { return p_->dumps; }
const Timings & Engine::timings() const { return p_->tm; }

} // namespace nc
