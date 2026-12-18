// CUDA kernels. Activations are fp32; dense weights are read in their stored
// type (bf16 or f32) and widened in the kernel.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace nc {

__device__ __forceinline__ float bf16_to_f32(uint16_t v) {
    return __uint_as_float((uint32_t) v << 16);
}

// Round an fp32 value to bf16 precision (nearest even), as ggml's CPU backend does
// to activations before a bf16 dot product. Debug only (verification mode).
__device__ __forceinline__ float round_bf16(float f) {
    uint32_t i = __float_as_uint(f);
    if (!(i & 0x7f800000u)) return __uint_as_float(i & 0x80000000u);
    i = (i + (0x7fffu + ((i >> 16) & 1u))) & 0xffff0000u;
    return __uint_as_float(i);
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Sum over a whole block (blockDim.x a multiple of 32, <= 1024). Result valid in every thread.
__device__ __forceinline__ float block_sum(float v, float * sh) {
    v = warp_sum(v);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    float t = 0;
    const int nw = blockDim.x >> 5;
    for (int i = 0; i < nw; ++i) t += sh[i];
    __syncthreads();
    return t;
}

__device__ __forceinline__ float silu(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float softplusf(float x) { return x > 20.0f ? x : log1pf(__expf(x)); }

// ---------------------------------------------------------------- matvec
// y[r] = sum_c W[r][c] * x[c]. One warp per row, 8 rows per block.
// cols must be a multiple of 128 (bf16) / 32 (f32).
__global__ void k_matvec_bf16(const uint16_t * __restrict__ W, const float * __restrict__ x,
                              float * __restrict__ y, int rows, int cols, int ref_round) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const uint64_t * w = (const uint64_t *) (W + (size_t) r * cols);
    float acc = 0.0f;
    const int n4 = cols >> 2;
    for (int i = lane; i < n4; i += 32) {
        const uint64_t v = w[i];
        float4 xv = *(const float4 *) (x + 4 * i);
        if (ref_round) {
            xv.x = round_bf16(xv.x); xv.y = round_bf16(xv.y); xv.z = round_bf16(xv.z); xv.w = round_bf16(xv.w);
        }
        acc += bf16_to_f32((uint16_t) v) * xv.x;
        acc += bf16_to_f32((uint16_t) (v >> 16)) * xv.y;
        acc += bf16_to_f32((uint16_t) (v >> 32)) * xv.z;
        acc += bf16_to_f32((uint16_t) (v >> 48)) * xv.w;
    }
    acc = warp_sum(acc);
    if (lane == 0) y[r] = acc;
}

__global__ void k_matvec_f32(const float * __restrict__ W, const float * __restrict__ x,
                             float * __restrict__ y, int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const float * w = W + (size_t) r * cols;
    float acc = 0.0f;
    for (int i = lane; i < cols; i += 32) acc += w[i] * x[i];
    acc = warp_sum(acc);
    if (lane == 0) y[r] = acc;
}

// ---------------------------------------------------------------- streams
// streams: [E][S] (stream index fastest). out = rms_norm(sum_j w[j]*streams[.,j]) * nw
__global__ void k_read(const float * __restrict__ streams, const float * __restrict__ w,
                       const float * __restrict__ nw, float * __restrict__ out, int E, int S, float eps) {
    __shared__ float sh[32];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        float v = 0.0f;
        for (int j = 0; j < S; ++j) v += w[j] * streams[i * S + j];
        out[i] = v;
        ss += v * v;
    }
    const float tot = block_sum(ss, sh);
    const float sc = rsqrtf(tot / E + eps);
    for (int i = threadIdx.x; i < E; i += blockDim.x) out[i] = out[i] * sc * nw[i];
}

// streams = mix * streams + w (x) update
__global__ void k_write(float * __restrict__ streams, const float * __restrict__ mix,
                        const float * __restrict__ w, const float * __restrict__ upd, int E, int S) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= E) return;
    float s[4], o[4];
    for (int j = 0; j < S; ++j) s[j] = streams[i * S + j];
    const float u = upd[i];
    for (int j = 0; j < S; ++j) {
        float v = w[j] * u;
        for (int k = 0; k < S; ++k) v += mix[k + S * j] * s[k];
        o[j] = v;
    }
    for (int j = 0; j < S; ++j) streams[i * S + j] = o[j];
}

__global__ void k_init_streams(float * __restrict__ streams, const float * __restrict__ e, int E, int S) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= E) return;
    for (int j = 0; j < S; ++j) streams[i * S + j] = e[i];
}

// y = rms_norm(x) * w   (single block)
__global__ void k_rms_norm(const float * __restrict__ x, const float * __restrict__ w,
                           float * __restrict__ y, int n, float eps) {
    __shared__ float sh[32];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += x[i] * x[i];
    const float sc = rsqrtf(block_sum(ss, sh) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = x[i] * sc * w[i];
}

// y = (x - mean) / sqrt(var + eps) * w + b   (single block)
__global__ void k_layer_norm(const float * __restrict__ x, const float * __restrict__ w,
                             const float * __restrict__ b, float * __restrict__ y, int n, float eps) {
    __shared__ float sh[32];
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += x[i];
    const float mean = block_sum(s, sh) / n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float d = x[i] - mean; ss += d * d; }
    const float sc = rsqrtf(block_sum(ss, sh) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = (x[i] - mean) * sc * w[i] + b[i];
}

// squared ReLU with the tanh clamp: relu(c*tanh(x/c))^2
__global__ void k_relu_sqr(float * __restrict__ x, int n, float clamp) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    if (clamp > 0) v = clamp * tanhf(v / clamp);
    v = fmaxf(v, 0.0f);
    x[i] = v * v;
}

__global__ void k_add(float * __restrict__ y, const float * __restrict__ a, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += a[i];
}

__global__ void k_scale(float * __restrict__ y, int n, float s) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] *= s;
}

// ---------------------------------------------------------------- GDP
// Depthwise causal conv (kernel K) over the concatenated q|k|v channels, then SiLU.
// state: [C][K-1] previous inputs, oldest first. w: [C][K].
__global__ void k_gdp_conv(float * __restrict__ state, const float * __restrict__ w,
                           const float * __restrict__ in, float * __restrict__ out, int C, int K) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float * s = state + (size_t) c * (K - 1);
    const float * wc = w + (size_t) c * K;
    const float x = in[c];
    float acc = x * wc[K - 1];
    for (int k = 0; k < K - 1; ++k) acc += s[k] * wc[k];
    for (int k = 0; k < K - 2; ++k) s[k] = s[k + 1];
    s[K - 2] = x;
    out[c] = silu(acc);
}

// One block per head (blockDim = D = 128 threads). Applies the R delta updates of
// one token to the head's state M [V rows][D] and writes the gated, normalized output.
// mixed: q [H][D] | k [R][H][D] | v [R][H][V]
__global__ void k_gdp_step(float * __restrict__ state, const float * __restrict__ mixed,
                           const float * __restrict__ alpha, const float * __restrict__ beta_raw,
                           const float * __restrict__ dt_b, const float * __restrict__ a,
                           const float * __restrict__ gate, const float * __restrict__ norm_w,
                           float * __restrict__ out, int H, int D, int V, int R, float rms_eps) {
    __shared__ float sh[32];
    __shared__ float kq[128];      // current normalized k (or q)
    const int h = blockIdx.x;
    const int t = threadIdx.x;     // 0..D-1
    float * M = state + (size_t) h * V * D;
    const float * q = mixed + (size_t) h * D;
    const float * k = mixed + (size_t) H * D;
    const float * v = mixed + (size_t) H * D * (1 + R);

    const float decay = __expf(softplusf(alpha[h] + dt_b[h]) * a[h]);

    for (int r = 0; r < R; ++r) {
        const float * kr = k + (size_t) (r * H + h) * D;
        const float kv = kr[t];
        const float kn = rsqrtf(block_sum(kv * kv, sh) + 1e-6f);
        kq[t] = kv * kn;
        __syncthreads();
        const float beta = sigmoidf(beta_raw[r * H + h]);
        if (t < V) {
            float * row = M + (size_t) t * D;
            float sum = 0.0f;
            if (r == 0) {
                for (int i = 0; i < D; ++i) { const float m = row[i] * decay; row[i] = m; sum += m * kq[i]; }
            } else {
                for (int i = 0; i < D; ++i) sum += row[i] * kq[i];
            }
            const float d = (v[(size_t) (r * H + h) * V + t] - sum) * beta;
            for (int i = 0; i < D; ++i) row[i] += d * kq[i];
        }
        __syncthreads();
    }

    const float qv = q[t];
    const float qn = rsqrtf(block_sum(qv * qv, sh) + 1e-6f);
    kq[t] = qv * qn;
    __syncthreads();
    float o = 0.0f;
    if (t < V) {
        const float * row = M + (size_t) t * D;
        float sum = 0.0f;
        for (int i = 0; i < D; ++i) sum += row[i] * kq[i];
        o = sum * rsqrtf((float) D) * silu(gate[h * V + t]);
    }
    const float ss = block_sum(o * o, sh);
    if (t < V) out[h * V + t] = o * rsqrtf(ss / V + rms_eps) * norm_w[h * V + t];
}

// ---------------------------------------------------------------- attention
// Lightning indexer: score[p] = sum_h relu(q_h . k_p) * w_h      (one thread per position)
__global__ void k_indexer_scores(const float * __restrict__ keys, const float * __restrict__ q,
                                 const float * __restrict__ w, float * __restrict__ score,
                                 int n, int dim, int heads) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    const float * kp = keys + (size_t) p * dim;
    float s = 0.0f;
    for (int h = 0; h < heads; ++h) {
        float d = 0.0f;
        for (int i = 0; i < dim; ++i) d += q[h * dim + i] * kp[i];
        s += fmaxf(d, 0.0f) * w[h];
    }
    score[p] = s;
}

// logits[h][j] = q_h . K[idx[j]] * scale   (block per selected position, thread per head-lane)
__global__ void k_attn_scores(const float * __restrict__ K, const float * __restrict__ q,
                              const int * __restrict__ idx, float * __restrict__ logits,
                              int n, int dim, int heads, float scale) {
    const int j = blockIdx.x;
    const int p = idx ? idx[j] : j;
    const float * kp = K + (size_t) p * dim;
    const int lane = threadIdx.x & 31, h = threadIdx.x >> 5;   // one warp per head
    if (h >= heads) return;
    float acc = 0.0f;
    for (int i = lane; i < dim; i += 32) acc += q[h * dim + i] * kp[i];
    acc = warp_sum(acc);
    if (lane == 0) logits[(size_t) h * n + j] = acc * scale;
}

// softmax over n and out[h][d] = sum_j p_j V[idx[j]][d]    (block per head, thread per d)
__global__ void k_attn_out(const float * __restrict__ V, const int * __restrict__ idx,
                           const float * __restrict__ logits, float * __restrict__ out,
                           int n, int dim) {
    __shared__ float sh[32];
    __shared__ float red[2];
    const int h = blockIdx.x;
    const float * l = logits + (size_t) h * n;
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < n; j += blockDim.x) mx = fmaxf(mx, l[j]);
    // block max
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = -INFINITY;
        for (int i = 0; i < (int) (blockDim.x >> 5); ++i) m = fmaxf(m, sh[i]);
        red[0] = m;
    }
    __syncthreads();
    mx = red[0];
    float s = 0.0f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) s += __expf(l[j] - mx);
    const float tot = block_sum(s, sh);
    const int d = threadIdx.x;
    if (d < dim) {
        float acc = 0.0f;
        for (int j = 0; j < n; ++j) {
            const int p = idx ? idx[j] : j;
            acc += __expf(l[j] - mx) * V[(size_t) p * dim + d];
        }
        out[h * dim + d] = acc / tot;
    }
}


// ---------------------------------------------------------------- FP8 dense weights
// The format the model was trained for (QAT): FP8 E4M3 values with one power-of-two
// scale (E8M0) per 32 weights of a row. Stored as bytes [rows][cols] plus exponents
// [rows][cols/32]; weight = e4m3(byte) * 2^(exp-127).
__device__ __forceinline__ float fp8_val(uint32_t b) {
    const uint32_t em = b & 0x7fu;
    uint32_t bits = em < 8u ? __float_as_uint((float) em * (1.0f / 512.0f)) : (em << 20) + (120u << 23);
    return __uint_as_float(bits | ((b & 0x80u) << 24));
}

// Quantize bf16 rows to FP8 blocks. One thread per block of 32 weights.
__global__ void k_bf16_to_fp8(const uint16_t * __restrict__ W, uint8_t * __restrict__ Q, uint8_t * __restrict__ ex,
                              size_t n_blocks) {
    const size_t b = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const uint16_t * w = W + b * 32;
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(bf16_to_f32(w[i])));
    int k = 0;
    if (amax > 0.0f) {
        frexpf(amax / 448.0f, &k);                  // amax/448 = m * 2^k, m in [0.5, 1)
        if (ldexpf(amax, -(k - 1)) <= 448.0f) --k;  // exact powers of two
    }
    k = max(-126, min(127, k));
    ex[b] = (uint8_t) (k + 127);
    for (int i = 0; i < 32; ++i) {
        const float f = bf16_to_f32(w[i]);
        const float v = fminf(ldexpf(fabsf(f), -k), 448.0f);
        uint32_t q;
        if (v < 0.015625f) {                        // below 2^-6: subnormal, steps of 2^-9
            q = (uint32_t) rintf(v * 512.0f);       // 8 becomes the smallest normal
        } else {
            const uint32_t bits = (__float_as_uint(v) + (1u << 19)) >> 20;   // 3 mantissa bits
            q = bits - (120u << 3);
        }
        Q[b * 32 + i] = (uint8_t) (q | (f < 0.0f ? 0x80u : 0u));
    }
}

__global__ void k_matvec_fp8(const uint8_t * __restrict__ W, const uint8_t * __restrict__ ex,
                             const float * __restrict__ x, float * __restrict__ y, int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int nblk = cols >> 5;
    const uint32_t * w = (const uint32_t *) (W + (size_t) r * cols);
    const uint8_t * e = ex + (size_t) r * nblk;
    float acc = 0.0f;
    for (int b = lane; b < nblk; b += 32) {
        float a = 0.0f;
        for (int i = 0; i < 8; ++i) {
            const uint32_t v = w[b * 8 + i];
            const float4 xv = *(const float4 *) (x + b * 32 + i * 4);
            a += fp8_val(v) * xv.x + fp8_val(v >> 8) * xv.y + fp8_val(v >> 16) * xv.z + fp8_val(v >> 24) * xv.w;
        }
        acc += a * __uint_as_float((uint32_t) e[b] << 23);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[r] = acc;
}

// ---------------------------------------------------------------- routed experts, native MXFP4
// The 4-bit weights stay 4-bit in VRAM. A cache slot holds one expert, repacked on upload so
// that the nibbles are word-aligned (same size as in the GGUF):
//   up:   nibbles [n_ff][n_lat/32][16 B], then E8M0 exponents [n_ff][n_lat/32]
//   down: nibbles [n_lat][n_ff/32][16 B], then E8M0 exponents [n_lat][n_ff/32]
// In a block, byte j holds weight j (low nibble) and weight j+16 (high nibble).
__device__ __forceinline__ float mxfp4_val(uint32_t n) {
    const float f = (float) ((uint32_t) (0x0C08060403020100ull >> ((n & 7u) * 8u)) & 0xffu);
    return (n & 8u) ? -f : f;
}

__device__ __forceinline__ float e8m0_scale(uint32_t e) {   // 2^(e-128)
    return __uint_as_float(e < 2u ? (0x00200000u << e) : ((e - 1u) << 23));
}

__device__ __forceinline__ float mxfp4_block_dot(const uint32_t * __restrict__ q, const float * __restrict__ x) {
    float acc = 0.0f;
    for (int w = 0; w < 4; ++w) {
        uint32_t v = q[w];
        const float4 lo = *(const float4 *) (x + 4 * w);
        const float4 hi = *(const float4 *) (x + 4 * w + 16);
        acc += mxfp4_val(v) * lo.x + mxfp4_val(v >> 4) * hi.x;
        acc += mxfp4_val(v >> 8) * lo.y + mxfp4_val(v >> 12) * hi.y;
        acc += mxfp4_val(v >> 16) * lo.z + mxfp4_val(v >> 20) * hi.z;
        acc += mxfp4_val(v >> 24) * lo.w + mxfp4_val(v >> 28) * hi.w;
    }
    return acc;
}

// y[i][r] = f(W_i[r] . x_i) for the experts in slots[0..n), one warp per row.
// x_stride = 0: all experts read the same x. clamp > 0: squared ReLU with the tanh clamp.
// wgt != nullptr: scale the result by wgt[i].
__global__ void k_mxfp4_mv(const uint8_t * __restrict__ pool, const int * __restrict__ slots, size_t slot_bytes,
                           size_t mat_off, const float * __restrict__ x, int x_stride, float * __restrict__ y,
                           int rows, int nblk, float clamp, const float * __restrict__ wgt) {
    const int lane = threadIdx.x & 31;
    const int gr = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int i = gr / rows, r = gr - i * rows;
    const uint8_t * m = pool + (size_t) slots[i] * slot_bytes + mat_off;
    const uint32_t * q = (const uint32_t *) m + (size_t) r * nblk * 4;
    const uint8_t * ex = m + (size_t) rows * nblk * 16 + (size_t) r * nblk;
    const float * xi = x + (size_t) i * x_stride;
    float acc = 0.0f;
    for (int b = lane; b < nblk; b += 32) acc += mxfp4_block_dot(q + b * 4, xi + b * 32) * e8m0_scale(ex[b]);
    acc = warp_sum(acc);
    if (lane == 0) {
        if (clamp > 0.0f) {
            acc = clamp * tanhf(acc / clamp);
            acc = acc > 0.0f ? acc * acc : 0.0f;
        }
        if (wgt) acc *= wgt[i];
        y[(size_t) i * rows + r] = acc;
    }
}

// out[j] = base[j] + sum_i parts[i][j]
__global__ void k_exp_combine(float * __restrict__ out, const float * __restrict__ base,
                              const float * __restrict__ parts, int n_parts, int n) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    float v = base[j];
    for (int i = 0; i < n_parts; ++i) v += parts[(size_t) i * n + j];
    out[j] = v;
}

} // namespace nc
