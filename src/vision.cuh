// The model's vision encoder (Pixtral style: ViT with RMS norms, 2D RoPE and SwiGLU, a 2x2 patch
// merger and a two-layer projector), from the mmproj GGUF that llama.cpp uses. Included by
// engine.cu.
//
// The weights (3.3 GB as F16) stay in the page cache: one image goes through the encoder layer
// by layer, and each layer's matrices are uploaded right before they are used, into scratch
// memory that the caller lends (the prefill arena). So an image costs no VRAM while none is read.
#pragma once
#include "gguf.hpp"
#include "image.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstring>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace nc {
namespace {

#define VCU(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) \
    throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(e_) + " at " #call); } while (0)

// one block per token: out = x / rms(x) * w, as fp32 (of) and/or fp16 (oh); of may be x
__global__ void kv_rms(const float * x, const float * w, float * of, __half * oh, int E, float eps) {
    __shared__ float red[256];
    const size_t o = (size_t) blockIdx.x * E;
    float s = 0.0f;
    for (int i = threadIdx.x; i < E; i += 256) s += x[o + i] * x[o + i];
    red[threadIdx.x] = s;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if ((int) threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st];
        __syncthreads();
    }
    const float inv = rsqrtf(red[0] / E + eps);
    for (int i = threadIdx.x; i < E; i += 256) {
        const float v = x[o + i] * inv * w[i];
        if (of) of[o + i] = v;
        if (oh) oh[o + i] = __float2half(v);
    }
}
// 2D RoPE in place, one block per token: per head the first half of the dims turns with the
// row, the second half with the column. freq: [2][dh / 4]
__global__ void kv_rope(__half * x, const int * ph, const int * pw, const float * freq, int n_head, int dh) {
    const int t = blockIdx.x, q = dh / 4, pairs = n_head * 2 * q;
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        const int h = p / (2 * q), rem = p % (2 * q), s = rem / q, i = rem % q;
        const float th = (float) (s ? pw[t] : ph[t]) * freq[s * q + i];
        float sn, cs;
        sincosf(th, &sn, &cs);
        __half * e = x + (size_t) t * n_head * dh + h * dh + s * (dh / 2) + 2 * i;
        const float a = __half2float(e[0]), b = __half2float(e[1]);
        e[0] = __float2half(a * cs - b * sn);
        e[1] = __float2half(a * sn + b * cs);
    }
}
// one block per column of s [n][cols]: softmax over the column
__global__ void kv_softmax(const float * s, __half * p, int n) {
    __shared__ float red[256];
    const float * c = s + (size_t) blockIdx.x * n;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < n; i += 256) m = fmaxf(m, c[i]);
    red[threadIdx.x] = m;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if ((int) threadIdx.x < st) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + st]);
        __syncthreads();
    }
    m = red[0];
    __syncthreads();
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += 256) sum += expf(c[i] - m);
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if ((int) threadIdx.x < st) red[threadIdx.x] += red[threadIdx.x + st];
        __syncthreads();
    }
    const float inv = 1.0f / red[0];
    __half * o = p + (size_t) blockIdx.x * n;
    for (int i = threadIdx.x; i < n; i += 256) o[i] = __float2half(expf(c[i] - m) * inv);
}
__global__ void kv_add(float * r, const float * d, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) r[i] += d[i];
}
__global__ void kv_f2h(const float * x, __half * o, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = __float2half(x[i]);
}
__global__ void kv_swiglu(const float * g, const float * u, __half * o, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = __float2half(g[i] / (1.0f + expf(-g[i])) * u[i]);
}
__global__ void kv_gelu(const float * x, __half * o, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = __float2half(0.5f * x[i] * (1.0f + erff(x[i] * 0.70710678f)));
}
// 2x2 patches side by side, as torch's unfold: out[m][c * mg * mg + dy * mg + dx]
__global__ void kv_merge(const float * x, __half * o, int gw, int mw, int D, int mg, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int per = D * mg * mg;
    const int m = (int) (i / per), r = (int) (i % per), c = r / (mg * mg), dy = (r / mg) % mg, dx = r % mg;
    const int my = m / mw, mx = m % mw;
    o[i] = __float2half(x[((size_t) (my * mg + dy) * gw + mx * mg + dx) * D + c]);
}

struct Vision {
    Gguf gg;
    VisionInfo info;
    int n_layer = 0, D = 0, F = 0, n_head = 0, dh = 0, E_out = 0, P = 0;
    float eps = 1e-5f, base = 10000.0f;
    struct L { const Tensor * q, * k, * v, * o, * gate, * up, * down, * ln1, * ln2; };
    std::vector<L> layers;
    const Tensor * patch = nullptr, * pre_ln = nullptr, * merger = nullptr, * in_norm = nullptr, * mm1 = nullptr, * mm2 = nullptr, * brk = nullptr;

    const Tensor * mat(const std::string & name, uint64_t in, uint64_t out) {
        const Tensor & t = gg.tensor(name);
        if (t.type != T_F16) throw std::runtime_error("mmproj: " + name + " is not F16 (use the F16 mmproj file)");
        if (t.nelem() != in * out || t.ne[t.n_dims - 1] != out) throw std::runtime_error("mmproj: unexpected shape of " + name);
        return &t;
    }
    const Tensor * vec(const std::string & name, uint64_t n) {
        const Tensor & t = gg.tensor(name);
        if (t.type != T_F32 || t.nelem() != n) throw std::runtime_error("mmproj: unexpected " + name);
        return &t;
    }
    explicit Vision(const std::string & path, int E_text) : gg(path) {
        if (!gg.has("clip.projector_type") || gg.s("clip.projector_type") != "pixtral")
            throw std::runtime_error("mmproj: not a pixtral projector");
        for (const char * no : {"v.patch_embd.bias", "mm.1.bias", "mm.2.bias", "v.post_ln.weight", "v.blk.0.attn_q.bias"})
            if (gg.has_tensor(no)) throw std::runtime_error(std::string("mmproj: unexpected tensor ") + no);
        if (gg.has("clip.use_silu") && !gg.u("clip.use_silu")) throw std::runtime_error("mmproj: expected SiLU");
        P = (int) gg.u("clip.vision.patch_size");
        D = (int) gg.u("clip.vision.embedding_length");
        F = (int) gg.u("clip.vision.feed_forward_length");
        n_layer = (int) gg.u("clip.vision.block_count");
        n_head = (int) gg.u("clip.vision.attention.head_count");
        dh = D / n_head;
        E_out = (int) gg.u("clip.vision.projection_dim");
        if (E_out != E_text) throw std::runtime_error("mmproj: made for another model (projection width)");
        if (dh % 4 || D % 256) throw std::runtime_error("mmproj: unexpected sizes");
        eps = (float) gg.f("clip.vision.attention.layer_norm_epsilon");
        if (gg.has("clip.rope.freq_base")) base = (float) gg.f("clip.rope.freq_base");
        info.patch = P;
        info.merge = (int) gg.u("clip.vision.spatial_merge_size");
        info.longest_edge = (int) gg.u("clip.vision.preproc_image_size");
        if (!gg.has("clip.vision.image_resize_algo") || gg.s("clip.vision.image_resize_algo") != "bicubic_opencv")
            throw std::runtime_error("mmproj: unexpected resize algorithm");
        const std::vector<float> mean = gg.arr_f("clip.vision.image_mean"), sd = gg.arr_f("clip.vision.image_std");
        if (mean.size() != 3 || sd.size() != 3) throw std::runtime_error("mmproj: image mean/std");
        for (int c = 0; c < 3; ++c) { info.mean[c] = mean[c]; info.std[c] = sd[c]; }
        patch = mat("v.patch_embd.weight", (uint64_t) P * P * 3, D);
        pre_ln = vec("v.pre_ln.weight", D);
        layers.resize(n_layer);
        for (int i = 0; i < n_layer; ++i) {
            const std::string p = "v.blk." + std::to_string(i) + ".";
            L & l = layers[i];
            l.q = mat(p + "attn_q.weight", D, D); l.k = mat(p + "attn_k.weight", D, D);
            l.v = mat(p + "attn_v.weight", D, D); l.o = mat(p + "attn_out.weight", D, D);
            l.gate = mat(p + "ffn_gate.weight", D, F); l.up = mat(p + "ffn_up.weight", D, F); l.down = mat(p + "ffn_down.weight", F, D);
            l.ln1 = vec(p + "ln1.weight", D); l.ln2 = vec(p + "ln2.weight", D);
        }
        const uint64_t mg = (uint64_t) info.merge * info.merge;
        merger = mat("mm.patch_merger.weight", (uint64_t) D * mg, D);
        in_norm = vec("mm.input_norm.weight", D);
        mm1 = mat("mm.1.weight", D, E_out);
        mm2 = mat("mm.2.weight", E_out, E_out);
        brk = vec("v.token_embd.img_break", E_out);
    }

    struct Bump {
        uint8_t * p; size_t cap, used = 0;
        template <typename T> T * get(size_t n) {
            T * r = (T *) (p + used);
            used += (n * sizeof(T) + 255) & ~(size_t) 255;
            return r;
        }
    };
    // the buffers of one image of N patches; with p == nullptr only the size is added up
    struct Bufs {
        float * sc, * freq, * norm, * R, * T, * G, * U, * S;
        int * ph, * pw;
        __half * W, * Xn, * Q, * K, * V, * AO, * H, * Pr;
        int CF, CQ;
        size_t w_bytes;
    };
    size_t layout(Bump & b, Bufs & u, int N) const {
        const size_t ND = (size_t) N * D;
        const size_t mg = (size_t) info.merge * info.merge;
        u.w_bytes = std::max<size_t>({((size_t) 4 * D * D + (size_t) 3 * D * F) * 2, (size_t) D * mg * D * 2,
                                      (size_t) P * P * 3 * D * 2, ((size_t) D * E_out + (size_t) E_out * E_out) * 2});
        u.CF = std::min(N, 4096); u.CQ = std::min(N, 1024);
        u.sc = b.get<float>(4); u.freq = b.get<float>(dh / 2); u.norm = b.get<float>((size_t) 2 * D);
        u.ph = b.get<int>(N); u.pw = b.get<int>(N);
        u.W = b.get<__half>(u.w_bytes / 2);
        u.R = b.get<float>(ND); u.T = b.get<float>(ND);
        u.Xn = b.get<__half>(ND); u.Q = b.get<__half>(ND); u.K = b.get<__half>(ND); u.V = b.get<__half>(ND); u.AO = b.get<__half>(ND);
        const size_t ff = std::max<size_t>((size_t) u.CF * F, (size_t) N * P * P * 3);
        u.G = b.get<float>(ff); u.U = b.get<float>(ff); u.H = b.get<__half>(ff);
        u.S = b.get<float>((size_t) u.CQ * N); u.Pr = b.get<__half>((size_t) u.CQ * N);
        return b.used;
    }
    size_t need(int w, int h) const {
        Bump b{nullptr, 0};
        Bufs u;
        return layout(b, u, (w / P) * (h / P));
    }

    static unsigned nb(size_t n) { return (unsigned) ((n + 255) / 256); }

    // chw: [3][h][w] preprocessed pixels. out: [(rows * (cols + 1) - 1)][E_out], the image's
    // tokens row by row with the [IMG_BREAK] vector behind every row but the last.
    void encode(cublasHandle_t cub, uint8_t * scratch, size_t scratch_bytes, const float * chw, int w, int h, std::vector<float> & out) const {
        const int mg = info.merge;
        if (w <= 0 || h <= 0 || w % (P * mg) || h % (P * mg)) throw std::runtime_error("image size is not a multiple of the merged patch");
        const int gw = w / P, gh = h / P, N = gw * gh, mw = gw / mg, mh = gh / mg, M = mw * mh;
        Bump b{scratch, scratch_bytes};
        Bufs u;
        if (layout(b, u, N) > scratch_bytes)
            throw std::runtime_error("image too large for the scratch memory (" + std::to_string(b.used >> 20) + " MB needed)");

        const float sc[4] = {1.0f, 0.0f, 1.0f / sqrtf((float) dh), 0.0f};
        VCU(cudaMemcpy(u.sc, sc, sizeof(sc), cudaMemcpyHostToDevice));
        const float * one = u.sc, * zero = u.sc + 1, * att = u.sc + 2;
        {
            const int q = dh / 4;                       // rotations per half
            std::vector<float> fr((size_t) 2 * q);
            for (int i = 0; i < q; ++i) {
                fr[i] = powf(base, -(float) i / q);
                fr[q + i] = powf(base, -2.0f / dh) * fr[i];
            }
            VCU(cudaMemcpy(u.freq, fr.data(), fr.size() * sizeof(float), cudaMemcpyHostToDevice));
            std::vector<int> ph(N), pw(N);
            for (int i = 0; i < N; ++i) { ph[i] = i / gw; pw[i] = i % gw; }
            VCU(cudaMemcpy(u.ph, ph.data(), (size_t) N * sizeof(int), cudaMemcpyHostToDevice));
            VCU(cudaMemcpy(u.pw, pw.data(), (size_t) N * sizeof(int), cudaMemcpyHostToDevice));
        }
        // c [n][out] = W x for x [n][in]; the stored matrix is W^T (in x out) in column-major terms
        auto gemm = [&](cublasOperation_t ta, int m, int n, int k, const float * alpha, const void * A, int lda,
                        const void * B, int ldb, void * C, cudaDataType ct, int ldc) {
            const cublasStatus_t st = cublasGemmEx(cub, ta, CUBLAS_OP_N, m, n, k, alpha, A, CUDA_R_16F, lda, B, CUDA_R_16F, ldb,
                                                   zero, C, ct, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (st != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasGemmEx (vision) failed: " + std::to_string((int) st));
        };
        auto lin = [&](const __half * W, int in, int outn, const __half * x, int n, void * y, cudaDataType ct) {
            gemm(CUBLAS_OP_T, outn, n, in, one, W, in, x, in, y, ct, outn);
        };
        auto up = [&](const Tensor * t, __half * dst) {
            VCU(cudaMemcpy(dst, t->data, t->nelem() * 2, cudaMemcpyHostToDevice));
            return dst + t->nelem();
        };
        auto upn = [&](const Tensor * t, float * dst) { VCU(cudaMemcpy(dst, t->data, t->nelem() * sizeof(float), cudaMemcpyHostToDevice)); };

        // patches -> embeddings
        {
            const int pp = P * P, in = pp * 3;
            std::vector<float> hp((size_t) N * in);
            for (int py = 0; py < gh; ++py)
                for (int px = 0; px < gw; ++px) {
                    float * o = hp.data() + ((size_t) py * gw + px) * in;
                    for (int c = 0; c < 3; ++c)
                        for (int ky = 0; ky < P; ++ky)
                            memcpy(o + c * pp + ky * P, chw + ((size_t) c * h + py * P + ky) * w + px * P, P * sizeof(float));
                }
            VCU(cudaMemcpy(u.G, hp.data(), hp.size() * sizeof(float), cudaMemcpyHostToDevice));
            kv_f2h<<<nb(hp.size()), 256>>>(u.G, u.H, hp.size());
            up(patch, u.W);
            lin(u.W, in, D, u.H, N, u.R, CUDA_R_32F);
            upn(pre_ln, u.norm);
            kv_rms<<<N, 256>>>(u.R, u.norm, u.R, nullptr, D, eps);
        }
        const size_t ND = (size_t) N * D;
        for (const L & l : layers) {
            __half * wq = u.W, * wk = up(l.q, wq), * wv = up(l.k, wk), * wo = up(l.v, wv), * wg = up(l.o, wo), * wu = up(l.gate, wg), * wd = up(l.up, wu);
            up(l.down, wd);
            upn(l.ln1, u.norm); upn(l.ln2, u.norm + D);
            // attention
            kv_rms<<<N, 256>>>(u.R, u.norm, nullptr, u.Xn, D, eps);
            lin(wq, D, D, u.Xn, N, u.Q, CUDA_R_16F);
            lin(wk, D, D, u.Xn, N, u.K, CUDA_R_16F);
            lin(wv, D, D, u.Xn, N, u.V, CUDA_R_16F);
            kv_rope<<<N, 256>>>(u.Q, u.ph, u.pw, u.freq, n_head, dh);
            kv_rope<<<N, 256>>>(u.K, u.ph, u.pw, u.freq, n_head, dh);
            for (int hd = 0; hd < n_head; ++hd)
                for (int q0 = 0; q0 < N; q0 += u.CQ) {
                    const int c = std::min(u.CQ, N - q0);
                    // scores [N keys][c queries], then the values weighted by them
                    gemm(CUBLAS_OP_T, N, c, dh, att, u.K + hd * dh, D, u.Q + (size_t) q0 * D + hd * dh, D, u.S, CUDA_R_32F, N);
                    kv_softmax<<<c, 256>>>(u.S, u.Pr, N);
                    gemm(CUBLAS_OP_N, dh, c, N, one, u.V + hd * dh, D, u.Pr, N, u.AO + (size_t) q0 * D + hd * dh, CUDA_R_16F, D);
                }
            lin(wo, D, D, u.AO, N, u.T, CUDA_R_32F);
            kv_add<<<nb(ND), 256>>>(u.R, u.T, ND);
            // feed-forward
            kv_rms<<<N, 256>>>(u.R, u.norm + D, nullptr, u.Xn, D, eps);
            for (int t0 = 0; t0 < N; t0 += u.CF) {
                const int c = std::min(u.CF, N - t0);
                lin(wg, D, F, u.Xn + (size_t) t0 * D, c, u.G, CUDA_R_32F);
                lin(wu, D, F, u.Xn + (size_t) t0 * D, c, u.U, CUDA_R_32F);
                kv_swiglu<<<nb((size_t) c * F), 256>>>(u.G, u.U, u.H, (size_t) c * F);
                lin(wd, F, D, u.H, c, u.T + (size_t) t0 * D, CUDA_R_32F);
            }
            kv_add<<<nb(ND), 256>>>(u.R, u.T, ND);
        }
        // patch merger and projector
        upn(in_norm, u.norm);
        kv_rms<<<N, 256>>>(u.R, u.norm, u.R, nullptr, D, eps);
        const int md = D * mg * mg;
        kv_merge<<<nb((size_t) M * md), 256>>>(u.R, u.Q, gw, mw, D, mg, (size_t) M * md);
        up(merger, u.W);
        lin(u.W, md, D, u.Q, M, u.T, CUDA_R_16F);
        __half * w2 = up(mm1, u.W);
        up(mm2, w2);
        lin(u.W, D, E_out, (const __half *) u.T, M, u.G, CUDA_R_32F);
        kv_gelu<<<nb((size_t) M * E_out), 256>>>(u.G, u.H, (size_t) M * E_out);
        lin(w2, E_out, E_out, u.H, M, u.U, CUDA_R_32F);
        std::vector<float> rows((size_t) M * E_out);
        VCU(cudaMemcpy(rows.data(), u.U, rows.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (float v : rows) if (!std::isfinite(v)) throw std::runtime_error("vision encoder: non-finite output");

        out.resize(((size_t) mh * (mw + 1) - 1) * E_out);
        const float * bk = (const float *) brk->data;
        float * o = out.data();
        for (int y = 0; y < mh; ++y) {
            memcpy(o, rows.data() + (size_t) y * mw * E_out, (size_t) mw * E_out * sizeof(float));
            o += (size_t) mw * E_out;
            if (y + 1 < mh) { memcpy(o, bk, (size_t) E_out * sizeof(float)); o += E_out; }
        }
    }
};

} // namespace
} // namespace nc
