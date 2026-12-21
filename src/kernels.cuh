#include <cuda_fp16.h>
// CUDA kernels. Activations are fp32 and batched token-major: [B][dim] with an
// explicit stride. Weights are read in their stored type and widened in the kernel.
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

__device__ __forceinline__ int block_sum_i(int v, int * sh) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    int t = 0;
    const int nw = blockDim.x >> 5;
    for (int i = 0; i < nw; ++i) t += sh[i];
    __syncthreads();
    return t;
}

__device__ __forceinline__ float silu(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float softplusf(float x) { return x > 20.0f ? x : log1pf(__expf(x)); }

// ---------------------------------------------------------------- matrix x batch
// y[t][r] = sum_c W[r][c] * x[t][c] for NB tokens at once: one warp per row, 8 rows per
// block, blockIdx.y selects a group of NB tokens. The weights are read once per group.
// cols must be a multiple of 32; x rows must be 16-byte aligned (xs a multiple of 4).
template <int NB>
__global__ void k_mm_bf16(const uint16_t * __restrict__ W, const float * __restrict__ x, int xs,
                          float * __restrict__ y, int ys, int rows, int cols, int ref_round) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int t0 = blockIdx.y * NB;
    const float * xt = x + (size_t) t0 * xs;
    const uint64_t * w = (const uint64_t *) (W + (size_t) r * cols);
    float acc[NB];
    for (int t = 0; t < NB; ++t) acc[t] = 0.0f;
    const int n4 = cols >> 2;
    for (int i = lane; i < n4; i += 32) {
        const uint64_t v = w[i];
        const float w0 = bf16_to_f32((uint16_t) v), w1 = bf16_to_f32((uint16_t) (v >> 16));
        const float w2 = bf16_to_f32((uint16_t) (v >> 32)), w3 = bf16_to_f32((uint16_t) (v >> 48));
        for (int t = 0; t < NB; ++t) {
            float4 xv = *(const float4 *) (xt + (size_t) t * xs + 4 * i);
            if (ref_round) {
                xv.x = round_bf16(xv.x); xv.y = round_bf16(xv.y); xv.z = round_bf16(xv.z); xv.w = round_bf16(xv.w);
            }
            acc[t] += w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w;
        }
    }
    for (int t = 0; t < NB; ++t) {
        const float a = warp_sum(acc[t]);
        if (lane == 0) y[(size_t) (t0 + t) * ys + r] = a;
    }
}

template <int NB>
__global__ void k_mm_f32(const float * __restrict__ W, const float * __restrict__ x, int xs,
                         float * __restrict__ y, int ys, int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int t0 = blockIdx.y * NB;
    const float * xt = x + (size_t) t0 * xs;
    const float * w = W + (size_t) r * cols;
    float acc[NB];
    for (int t = 0; t < NB; ++t) acc[t] = 0.0f;
    for (int i = lane; i < cols; i += 32) {
        const float wv = w[i];
        for (int t = 0; t < NB; ++t) acc[t] += wv * xt[(size_t) t * xs + i];
    }
    for (int t = 0; t < NB; ++t) {
        const float a = warp_sum(acc[t]);
        if (lane == 0) y[(size_t) (t0 + t) * ys + r] = a;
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

// ---- fp16 copies for cuBLAS (tensor cores). Weights and activations are scaled by a power of
// two so that their largest value sits near 2^7: nothing overflows, small values keep 11 bits.
// kind: 0 = FP8 blocks, 1 = bf16, 2 = fp32
__device__ __forceinline__ float w_val(const void * p, const uint8_t * ex, int kind, size_t i) {
    if (kind == 0) return fp8_val(((const uint8_t *) p)[i]) * __uint_as_float((uint32_t) ex[i >> 5] << 23);
    if (kind == 1) return bf16_to_f32(((const uint16_t *) p)[i]);
    return ((const float *) p)[i];
}
__global__ void k_w_absmax(const void * p, const uint8_t * ex, int kind, size_t n, unsigned * out) {
    float m = 0.0f;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        m = fmaxf(m, fabsf(w_val(p, ex, kind, i)));
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) atomicMax(out, __float_as_uint(m));
}
__global__ void k_w_to_half(const void * p, const uint8_t * ex, int kind, size_t n, float scale, __half * out) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(w_val(p, ex, kind, i) * scale);
}
__global__ void k_x_absmax(const float * __restrict__ x, int xs, int cols, int B, unsigned * out) {
    const size_t n = (size_t) B * cols;
    float m = 0.0f;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        m = fmaxf(m, fabsf(x[(i / cols) * xs + i % cols]));
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) atomicMax(out, __float_as_uint(m));
}
// out[B][cols] = half(x * s) with s = 2^(7 - exponent of the largest |x|); alpha = w_inv / s
__global__ void k_x_to_half(const float * __restrict__ x, int xs, int cols, int B, const unsigned * amax,
                            float w_inv, __half * __restrict__ out, float * alpha) {
    const float m = __uint_as_float(*amax);
    const int e = (m > 0.0f && m < 3.0e38f) ? (int) ((__float_as_uint(m) >> 23) & 0xff) - 127 : 7;
    const float s = __uint_as_float((uint32_t) (127 + 7 - e) << 23);
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) *alpha = w_inv * __uint_as_float((uint32_t) (127 - 7 + e) << 23);
    if (i < (size_t) B * cols) out[i] = __float2half(x[(i / cols) * xs + i % cols] * s);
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

// Register-tiled: a warp computes NR rows for NB tokens, so every activation that is
// loaded feeds NR products and every weight NB. 8 warps per block.
template <int NR, int NB>
__global__ void k_mm_fp8(const uint8_t * __restrict__ W, const uint8_t * __restrict__ ex,
                         const float * __restrict__ x, int xs, float * __restrict__ y, int ys, int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * NR;
    if (r0 >= rows) return;
    const int t0 = blockIdx.y * NB;
    const float * xt = x + (size_t) t0 * xs;
    const int nblk = cols >> 5;
    const uint32_t * w[NR];
    const uint8_t * e[NR];
    float acc[NR][NB];
    for (int i = 0; i < NR; ++i) {
        const int r = min(r0 + i, rows - 1);
        w[i] = (const uint32_t *) (W + (size_t) r * cols);
        e[i] = ex + (size_t) r * nblk;
        for (int t = 0; t < NB; ++t) acc[i][t] = 0.0f;
    }
    for (int b = lane; b < nblk; b += 32) {
        float a[NR][NB];
        for (int i = 0; i < NR; ++i) for (int t = 0; t < NB; ++t) a[i][t] = 0.0f;
        for (int q = 0; q < 8; ++q) {
            float wv[NR][4];
            for (int i = 0; i < NR; ++i) {
                const uint32_t v = w[i][b * 8 + q];
                wv[i][0] = fp8_val(v); wv[i][1] = fp8_val(v >> 8); wv[i][2] = fp8_val(v >> 16); wv[i][3] = fp8_val(v >> 24);
            }
            for (int t = 0; t < NB; ++t) {
                const float4 xv = *(const float4 *) (xt + (size_t) t * xs + b * 32 + q * 4);
                for (int i = 0; i < NR; ++i) a[i][t] += wv[i][0] * xv.x + wv[i][1] * xv.y + wv[i][2] * xv.z + wv[i][3] * xv.w;
            }
        }
        for (int i = 0; i < NR; ++i) {
            const float sc = __uint_as_float((uint32_t) e[i][b] << 23);
            for (int t = 0; t < NB; ++t) acc[i][t] += a[i][t] * sc;
        }
    }
    for (int i = 0; i < NR; ++i) {
        for (int t = 0; t < NB; ++t) {
            const float v = warp_sum(acc[i][t]);
            if (lane == 0 && r0 + i < rows) y[(size_t) (t0 + t) * ys + r0 + i] = v;
        }
    }
}

// The probabilities of one row of logits, added to a running mean: ema = decay * ema + softmax.
// One block of 1024 threads.
__global__ void k_softmax_ema(const float * __restrict__ logits, float * __restrict__ ema, int n, float decay) {
    __shared__ float red[1024];
    const int tid = threadIdx.x;
    float m = -3.0e38f;
    for (int i = tid; i < n; i += 1024) m = fmaxf(m, logits[i]);
    red[tid] = m; __syncthreads();
    for (int s = 512; s > 0; s >>= 1) { if (tid < s) red[tid] = fmaxf(red[tid], red[tid + s]); __syncthreads(); }
    m = red[0]; __syncthreads();
    float sum = 0.0f;
    for (int i = tid; i < n; i += 1024) sum += __expf(logits[i] - m);
    red[tid] = sum; __syncthreads();
    for (int s = 512; s > 0; s >>= 1) { if (tid < s) red[tid] += red[tid + s]; __syncthreads(); }
    const float inv = 1.0f / red[0];
    for (int i = tid; i < n; i += 1024) ema[i] = decay * ema[i] + __expf(logits[i] - m) * inv;
}

// Rows idx[0..n) of an FP8 matrix, copied into a smaller one. Grid: n blocks.
__global__ void k_gather_rows(const uint8_t * __restrict__ W, const uint8_t * __restrict__ ex, const int * __restrict__ idx,
                              uint8_t * __restrict__ Wd, uint8_t * __restrict__ exd, int cols) {
    const int row = blockIdx.x, src = idx[row];
    const uint32_t * s = (const uint32_t *) (W + (size_t) src * cols);
    uint32_t * d = (uint32_t *) (Wd + (size_t) row * cols);
    for (int i = threadIdx.x; i < cols / 4; i += blockDim.x) d[i] = s[i];
    const int nblk = cols >> 5;
    for (int i = threadIdx.x; i < nblk; i += blockDim.x) exd[(size_t) row * nblk + i] = ex[(size_t) src * nblk + i];
}

// ---------------------------------------------------------------- streams
// streams: [B][E][S] (stream index fastest). out[t] = rms_norm(sum_j w[j]*streams[t][.][j]) * nw
// One block per token.
__global__ void k_read(const float * __restrict__ streams, const float * __restrict__ w,
                       const float * __restrict__ nw, float * __restrict__ out, int E, int S, float eps) {
    __shared__ float sh[32];
    const float * st = streams + (size_t) blockIdx.x * E * S;
    float * o = out + (size_t) blockIdx.x * E;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        float v = 0.0f;
        for (int j = 0; j < S; ++j) v += w[j] * st[i * S + j];
        o[i] = v;
        ss += v * v;
    }
    const float tot = block_sum(ss, sh);
    const float sc = rsqrtf(tot / E + eps);
    for (int i = threadIdx.x; i < E; i += blockDim.x) o[i] = o[i] * sc * nw[i];
}

// streams = mix * streams + w (x) update      (flat over B*E)
__global__ void k_write(float * __restrict__ streams, const float * __restrict__ mix,
                        const float * __restrict__ w, const float * __restrict__ upd, int n, int S) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s[4], o[4];
    for (int j = 0; j < S; ++j) s[j] = streams[(size_t) i * S + j];
    const float u = upd[i];
    for (int j = 0; j < S; ++j) {
        float v = w[j] * u;
        for (int k = 0; k < S; ++k) v += mix[k + S * j] * s[k];
        o[j] = v;
    }
    for (int j = 0; j < S; ++j) streams[(size_t) i * S + j] = o[j];
}

// Ablation: remove the component along the unit vector r, u -= scale * (u . r) * r.   (one block per token)
__global__ void k_ablate(float * __restrict__ u, const float * __restrict__ r, float scale, int E) {
    __shared__ float sh[32];
    u += (size_t) blockIdx.x * E;
    float d = 0.0f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) d += u[i] * r[i];
    const float c = scale * block_sum(d, sh);
    for (int i = threadIdx.x; i < E; i += blockDim.x) u[i] -= c * r[i];
}

// k_write with the update ablated on the way in (upd itself stays as it is). A token is spread
// over `split` blocks: each computes the dot product itself and writes its share of the elements
// (for one token the launch is then as wide as k_write's; the vectors are 12 KB and in cache).
__global__ void k_write_abl(float * __restrict__ streams, const float * __restrict__ mix,
                            const float * __restrict__ w, const float * __restrict__ upd,
                            const float * __restrict__ r, float scale, int E, int S, int split) {
    __shared__ float sh[32];
    const int tok = blockIdx.x / split, part = blockIdx.x % split;
    streams += (size_t) tok * E * S; upd += (size_t) tok * E;
    float d = 0.0f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) d += upd[i] * r[i];
    d = warp_sum(d);                                   // block_sum without its second barrier: sh is written once
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = d;
    __syncthreads();
    float c = 0.0f;
    for (int i = 0; i < (int) blockDim.x >> 5; ++i) c += sh[i];
    c *= scale;
    const int per = (E + split - 1) / split, end = min(E, (part + 1) * per);
    for (int i = part * per + threadIdx.x; i < end; i += blockDim.x) {
        float s[4], o[4];
        for (int j = 0; j < S; ++j) s[j] = streams[(size_t) i * S + j];
        const float u = upd[i] - c * r[i];
        for (int j = 0; j < S; ++j) {
            float v = w[j] * u;
            for (int k = 0; k < S; ++k) v += mix[k + S * j] * s[k];
            o[j] = v;
        }
        for (int j = 0; j < S; ++j) streams[(size_t) i * S + j] = o[j];
    }
}

__global__ void k_init_streams(float * __restrict__ streams, const float * __restrict__ e, int n, int S) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int j = 0; j < S; ++j) streams[(size_t) i * S + j] = e[i];
}

// y[t] = rms_norm(x[t]) * w   (one block per token, rows of n)
__global__ void k_rms_norm(const float * __restrict__ x, const float * __restrict__ w,
                           float * __restrict__ y, int n, float eps) {
    __shared__ float sh[32];
    x += (size_t) blockIdx.x * n; y += (size_t) blockIdx.x * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += x[i] * x[i];
    const float sc = rsqrtf(block_sum(ss, sh) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = x[i] * sc * w[i];
}

// the same with row strides: y + t*ys = rms_norm(x + t*xs) * w
__global__ void k_rms_norm_s(const float * __restrict__ x, int xs, const float * __restrict__ w,
                             float * __restrict__ y, int ys, int n, float eps) {
    __shared__ float sh[32];
    x += (size_t) blockIdx.x * xs; y += (size_t) blockIdx.x * ys;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += x[i] * x[i];
    const float sc = rsqrtf(block_sum(ss, sh) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = x[i] * sc * w[i];
}

// y = a + b
__global__ void k_sum(float * __restrict__ y, const float * __restrict__ a, const float * __restrict__ b, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i];
}

// y[t] = (x[t] - mean) / sqrt(var + eps) * w + b   (one block per token)
__global__ void k_layer_norm(const float * __restrict__ x, const float * __restrict__ w,
                             const float * __restrict__ b, float * __restrict__ y, int n, float eps) {
    __shared__ float sh[32];
    x += (size_t) blockIdx.x * n; y += (size_t) blockIdx.x * n;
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
// Depthwise causal conv (kernel K <= 4) over the concatenated q|k|v channels, then SiLU,
// for B consecutive tokens. state: [C][K-1] previous inputs, oldest first. w: [C][K].
__global__ void k_gdp_conv(float * __restrict__ state, const float * __restrict__ w,
                           const float * __restrict__ in, float * __restrict__ out, int C, int K, int B,
                           float * __restrict__ mid, int in_stride) {
    // mid != nullptr: also store the state after each token but the last there, [B-1][C][K-1] (speculative decoding)
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float * sp = state + (size_t) c * (K - 1);
    const float * wc = w + (size_t) c * K;
    float s[3];
    for (int k = 0; k < K - 1; ++k) s[k] = sp[k];
    for (int t = 0; t < B; ++t) {
        const float x = in[(size_t) t * in_stride + c];
        float acc = x * wc[K - 1];
        for (int k = 0; k < K - 1; ++k) acc += s[k] * wc[k];
        for (int k = 0; k < K - 2; ++k) s[k] = s[k + 1];
        s[K - 2] = x;
        out[(size_t) t * C + c] = silu(acc);
        if (mid && t < B - 1) for (int k = 0; k < K - 1; ++k) mid[((size_t) t * C + c) * (K - 1) + k] = s[k];
    }
    for (int k = 0; k < K - 1; ++k) sp[k] = s[k];
}

// One block per head: V = 64 state rows x 16 lanes, a thread owns D/16 = 8 columns of its
// row (blockDim = 1024). Applies the R delta updates of each of B consecutive tokens to the
// head's state M [V][D] and writes the gated, normalized outputs.
// mixed[t]: q [H][D] | k [R][H][D] | v [R][H][V]   (C values per token)
__device__ __forceinline__ float half_warp_sum(float v) {   // over 16 aligned lanes
    for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__global__ void k_gdp_step(float * __restrict__ state, const float * __restrict__ mixed, int C,
                           const float * __restrict__ alpha, const float * __restrict__ beta_raw,
                           const float * __restrict__ dt_b, const float * __restrict__ a,
                           const float * __restrict__ gate, const float * __restrict__ norm_w,
                           float * __restrict__ out, int H, int D, int V, int R, float rms_eps, int B,
                           float * __restrict__ mid, int as, int bs, int gs) {
    // as, bs, gs: values per token in alpha, beta_raw and gate (they may be parts of a wider row)
    // mid != nullptr: also store the state after each token but the last there, [B-1][H][V][D] (speculative decoding)
    enum { L = 16, W = 8 };        // lanes per row, columns per lane (D = L * W = 128)
    __shared__ float sh[32];
    __shared__ float kq[128];      // current normalized k (or q)
    __shared__ float ob[64];
    const int h = blockIdx.x;
    const int row = threadIdx.x / L, ln = threadIdx.x % L;
    const int c0 = ln * W;
    float * Mp = state + ((size_t) h * V + row) * D + c0;
    float m[W];
    for (int i = 0; i < W; ++i) m[i] = Mp[i];

    for (int tok = 0; tok < B; ++tok) {
        const float * mx = mixed + (size_t) tok * C;
        const float * q = mx + (size_t) h * D;
        const float * k = mx + (size_t) H * D;
        const float * v = mx + (size_t) H * D * (1 + R);
        const float decay = __expf(softplusf(alpha[(size_t) tok * as + h] + dt_b[h]) * a[h]);
        for (int i = 0; i < W; ++i) m[i] *= decay;

        for (int r = 0; r <= R; ++r) {
            // r < R: delta update with k_r; r == R: read-out with q
            const float * kr = r < R ? k + (size_t) (r * H + h) * D : q;
            float ss = 0.0f;
            if (threadIdx.x < D) { const float kv = kr[threadIdx.x]; ss = kv * kv; }
            const float kn = rsqrtf(block_sum(ss, sh) + 1e-6f);
            if (threadIdx.x < D) kq[threadIdx.x] = kr[threadIdx.x] * kn;
            __syncthreads();
            float kk[W];
            float sum = 0.0f;
            for (int i = 0; i < W; ++i) { kk[i] = kq[c0 + i]; sum += m[i] * kk[i]; }
            sum = half_warp_sum(sum);
            if (r < R) {
                const float beta = sigmoidf(beta_raw[(size_t) tok * bs + r * H + h]);
                const float d = (v[(size_t) (r * H + h) * V + row] - sum) * beta;
                for (int i = 0; i < W; ++i) m[i] += d * kk[i];
            } else {
                const float o = sum * rsqrtf((float) D) * silu(gate[(size_t) tok * gs + h * V + row]);
                if (ln == 0) ob[row] = o;
            }
            __syncthreads();
        }
        float os = 0.0f;
        if (threadIdx.x < V) os = ob[threadIdx.x] * ob[threadIdx.x];
        const float tot = block_sum(os, sh);
        if (threadIdx.x < V)
            out[(size_t) tok * H * V + h * V + threadIdx.x] = ob[threadIdx.x] * rsqrtf(tot / V + rms_eps) * norm_w[h * V + threadIdx.x];
        if (mid && tok < B - 1) {
            float * mp = mid + (((size_t) tok * H + h) * V + row) * D + c0;
            for (int i = 0; i < W; ++i) mp[i] = m[i];
        }
        __syncthreads();
    }
    for (int i = 0; i < W; ++i) Mp[i] = m[i];
}

// The same in three kernels for long batches. Only the state update is sequential, so the
// rest moves out of it: k_gdp_prep normalizes k and q and applies the scalar functions for
// all tokens at once, k_gdp_chain walks the tokens without any barrier (a row of the state
// only needs its own 16 lanes), k_gdp_norm normalizes the outputs.
__global__ void k_gdp_prep(float * __restrict__ mixed, int C, float * __restrict__ alpha, float * __restrict__ beta,
                           const float * __restrict__ dt_b, const float * __restrict__ a, int H, int D, int R) {
    __shared__ float sh[32];
    const int vi = blockIdx.x, tok = blockIdx.y;          // vi < R * H: k vectors, then the q vectors
    const int h = vi % H, r = vi / H;
    float * vec = mixed + (size_t) tok * C + (r < R ? (size_t) H * D + (size_t) vi * D : (size_t) h * D);
    const float kv = vec[threadIdx.x];
    const float kn = rsqrtf(block_sum(kv * kv, sh) + 1e-6f);
    vec[threadIdx.x] = kv * kn;
    if (threadIdx.x == 0) {
        if (r < R) beta[tok * H * R + vi] = sigmoidf(beta[tok * H * R + vi]);
        else alpha[tok * H + h] = __expf(softplusf(alpha[tok * H + h] + dt_b[h]) * a[h]);
    }
}
__global__ void k_gdp_chain(float * __restrict__ state, const float * __restrict__ mixed, int C,
                            const float * __restrict__ decay, const float * __restrict__ beta,
                            const float * __restrict__ gate, float * __restrict__ out,
                            int H, int D, int V, int R, int B) {
    enum { L = 16, W = 8 };
    const int h = blockIdx.x;
    const int row = threadIdx.x / L, ln = threadIdx.x % L;
    const int c0 = ln * W;
    float * Mp = state + ((size_t) h * V + row) * D + c0;
    float m[W];
    for (int i = 0; i < W; ++i) m[i] = Mp[i];
    const float rd = rsqrtf((float) D);
    for (int tok = 0; tok < B; ++tok) {
        const float * mx = mixed + (size_t) tok * C;
        const float * k = mx + (size_t) H * D + (size_t) h * D + c0;
        const float * v = mx + (size_t) H * D * (1 + R) + (size_t) h * V + row;
        const float * bt = beta + (size_t) tok * H * R + h;
        const float dc = decay[tok * H + h];
        for (int i = 0; i < W; ++i) m[i] *= dc;
        for (int r = 0; r < R; ++r) {
            float kk[W];
            float sum = 0.0f;
            for (int i = 0; i < W; ++i) { kk[i] = k[(size_t) r * H * D + i]; sum += m[i] * kk[i]; }
            sum = half_warp_sum(sum);
            const float d = (v[(size_t) r * H * V] - sum) * bt[r * H];
            for (int i = 0; i < W; ++i) m[i] += d * kk[i];
        }
        const float * q = mx + (size_t) h * D + c0;
        float sum = 0.0f;
        for (int i = 0; i < W; ++i) sum += m[i] * q[i];
        sum = half_warp_sum(sum);
        if (ln == 0) out[(size_t) tok * H * V + h * V + row] = sum * rd * silu(gate[(size_t) tok * H * V + h * V + row]);
    }
    for (int i = 0; i < W; ++i) Mp[i] = m[i];
}
__global__ void k_gdp_norm(float * __restrict__ out, const float * __restrict__ norm_w, int H, int V, float rms_eps) {
    __shared__ float sh[32];
    const int h = blockIdx.x, tok = blockIdx.y;
    float * o = out + (size_t) tok * H * V + h * V;
    const float x = o[threadIdx.x];
    const float tot = block_sum(x * x, sh);
    o[threadIdx.x] = x * rsqrtf(tot / V + rms_eps) * norm_w[h * V + threadIdx.x];
}

// ---------------------------------------------------------------- attention
// KVStore cache storage. Either fp32 (f), or 8 bits per value (q) in blocks of 32 with one fp16
// scale per block (s), the layout llama.cpp calls q8_0: value = q * scale.
struct KVStore {
    const float * f;
    const int8_t * q;
    const uint16_t * s;
};

__device__ __forceinline__ float kv_scale(const KVStore & c, size_t p, int dim, int blk) {
    return __half2float(__ushort_as_half(c.s[p * (dim >> 5) + blk]));
}

// Quantize n vectors of `dim` values (a multiple of 32) into the cache at position pos0.
// One block per vector, one warp per block of 32.
__global__ void k_q8_store(const float * __restrict__ src, int8_t * __restrict__ q, uint16_t * __restrict__ sc,
                           int pos0, int dim) {
    const int i = threadIdx.x;
    const size_t p = (size_t) pos0 + blockIdx.x;
    const float v = src[(size_t) blockIdx.x * dim + i];
    float amax = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    // round the scale up to fp16 first, so that the stored scale is the one used to quantize
    __half h = __float2half_ru(amax / 127.0f);
    const float sf = __half2float(h);
    if ((i & 31) == 0) sc[p * (dim >> 5) + (i >> 5)] = __half_as_ushort(h);
    const float r = sf > 0.0f ? rintf(v / sf) : 0.0f;
    q[p * dim + i] = (int8_t) fminf(fmaxf(r, -127.0f), 127.0f);
}

// Query t of the batch sits at position pos0 + t and sees positions 0 .. pos0 + t.
//
// Lightning indexer: score[t][p] = sum_h relu(q[t][h] . k_p) * w[t][h]
// One block per (chunk of IDX_CHUNK positions, query): the query (heads x dim) sits in shared
// memory, every thread walks its positions with the key in registers.
#define IDX_CHUNK 1024
#define IDX_H 4
#define IDX_D 128
__global__ void k_indexer_scores(KVStore keys, const float * __restrict__ q,
                                 const float * __restrict__ w, float * __restrict__ score, int ss, int pos0) {
    __shared__ float sq[IDX_H * IDX_D];
    __shared__ float sw[IDX_H];
    const int t = blockIdx.y;
    const int n = pos0 + t + 1;                           // positions this query sees
    const int base = blockIdx.x * IDX_CHUNK;
    if (base >= n) return;
    for (int i = threadIdx.x; i < IDX_H * IDX_D; i += blockDim.x) sq[i] = q[(size_t) t * IDX_H * IDX_D + i];
    if (threadIdx.x < IDX_H) sw[threadIdx.x] = w[t * IDX_H + threadIdx.x];
    __syncthreads();
    const int end = min(base + IDX_CHUNK, n);
    for (int p = base + threadIdx.x; p < end; p += blockDim.x) {
        float d[IDX_H];
        #pragma unroll
        for (int h = 0; h < IDX_H; ++h) d[h] = 0.0f;
        if (keys.q) {
            const uint32_t * kp = (const uint32_t *) (keys.q + (size_t) p * IDX_D);
            #pragma unroll
            for (int b = 0; b < IDX_D / 32; ++b) {
                float part[IDX_H];
                #pragma unroll
                for (int h = 0; h < IDX_H; ++h) part[h] = 0.0f;
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const uint32_t word = kp[b * 8 + u];
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float kv = (float) (int8_t) (word >> (8 * c));
                        const int i = b * 32 + u * 4 + c;
                        #pragma unroll
                        for (int h = 0; h < IDX_H; ++h) part[h] += sq[h * IDX_D + i] * kv;
                    }
                }
                const float sc = kv_scale(keys, p, IDX_D, b);
                #pragma unroll
                for (int h = 0; h < IDX_H; ++h) d[h] += part[h] * sc;
            }
        } else {
            const float * kp = keys.f + (size_t) p * IDX_D;
            for (int i = 0; i < IDX_D; ++i) {
                const float kv = kp[i];
                #pragma unroll
                for (int h = 0; h < IDX_H; ++h) d[h] += sq[h * IDX_D + i] * kv;
            }
        }
        float s = 0.0f;
        #pragma unroll
        for (int h = 0; h < IDX_H; ++h) s += fmaxf(d[h], 0.0f) * sw[h];
        score[(size_t) t * ss + p] = s;
    }
}

// The same scores through a matrix product: keys as fp16 rows for the product ...
__global__ void k_keys_to_half(KVStore keys, int dim, int n, __half * __restrict__ out) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) n * dim) return;
    if (keys.q) {
        const size_t p = i / dim; const int c = (int) (i % dim);
        out[i] = __float2half((float) keys.q[i] * kv_scale(keys, p, dim, c >> 5));
    } else out[i] = __float2half(keys.f[i]);
}
// ... and the head products hs [queries * heads][ld] folded into score[t][p].
__global__ void k_indexer_combine(const float * __restrict__ hs, int ld, const float * __restrict__ w,
                                  float * __restrict__ score, int ss, int pos0, int heads) {
    const int t = blockIdx.y;
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p > pos0 + t) return;
    float s = 0.0f;
    for (int h = 0; h < heads; ++h) s += fmaxf(hs[(size_t) (t * heads + h) * ld + p], 0.0f) * w[t * heads + h];
    score[(size_t) t * ss + p] = s;
}

__device__ __forceinline__ uint32_t float_key(float f) {   // order-preserving
    const uint32_t b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Top-k positions per query, ascending, by bisection on the score bits. One block of
// 1024 threads per query. Ties at the threshold go to the lowest positions.
// idx: [B][k]; m[t] = number of selected positions (all of them if n <= k).
__global__ void k_topk_select(const float * __restrict__ score, int ss, int pos0, int k,
                              int * __restrict__ idx, int * __restrict__ m) {
    __shared__ int hist[4096];
    __shared__ uint32_t sel[2];   // key prefix so far, rank still wanted within it
    __shared__ int gt_off[1025];
    __shared__ int eq_off[1025];
    const int t = blockIdx.x, tid = threadIdx.x, T = blockDim.x;
    const int n = pos0 + t + 1;
    const float * s = score + (size_t) t * ss;
    int * out = idx + (size_t) t * k;
    const int chunk = (n + T - 1) / T;
    const int lo = min(n, tid * chunk), hi = min(n, lo + chunk);
    if (n <= k) {
        for (int j = lo; j < hi; ++j) out[j] = j;
        if (tid == 0) m[t] = n;
        return;
    }
    if (tid == 0) { sel[0] = 0; sel[1] = k; }
    __syncthreads();
    // thr = the largest key with count(key >= thr) >= k: radix select, 12 + 12 + 8 bits
    uint32_t thr = 0;
    {
        const int shift[3] = {20, 8, 0}, bins[3] = {4096, 4096, 256};
        for (int pass = 0; pass < 3; ++pass) {
            const int sh = shift[pass], nbin = bins[pass];
            for (int i = tid; i < nbin; i += T) hist[i] = 0;
            __syncthreads();
            const uint32_t pre = sel[0], himask = pass == 0 ? 0u : ~((1u << (sh + (pass == 1 ? 12 : 8))) - 1u);
            for (int j = lo; j < hi; ++j) {
                const uint32_t key = float_key(s[j]);
                if ((key & himask) == pre) atomicAdd(&hist[(key >> sh) & (nbin - 1)], 1);
            }
            __syncthreads();
            if (tid == 0) {
                int need = sel[1], b = nbin - 1;
                while (b > 0 && hist[b] < need) { need -= hist[b]; --b; }
                sel[0] = pre | ((uint32_t) b << sh);
                sel[1] = need;
            }
            __syncthreads();
        }
        thr = sel[0];
    }
    int gt = 0, eq = 0;
    for (int j = lo; j < hi; ++j) {
        const uint32_t key = float_key(s[j]);
        gt += key > thr; eq += key == thr;
    }
    gt_off[tid + 1] = gt; eq_off[tid + 1] = eq;
    __syncthreads();
    if (tid == 0) {
        gt_off[0] = 0; eq_off[0] = 0;
        for (int i = 1; i <= T; ++i) { gt_off[i] += gt_off[i - 1]; eq_off[i] += eq_off[i - 1]; }
    }
    __syncthreads();
    const int need = k - gt_off[T];          // ties to take
    int eq_seen = eq_off[tid];
    int pos = gt_off[tid] + min(eq_seen, need);
    for (int j = lo; j < hi; ++j) {
        const uint32_t key = float_key(s[j]);
        if (key > thr) out[pos++] = j;
        else if (key == thr) { if (eq_seen < need) out[pos++] = j; ++eq_seen; }
    }
    if (tid == 0) m[t] = k;
}

// The same selection for a few queries over a long context, spread over the whole card: the
// kernel above walks a query's scores with one block (one of the card's 56 processors) and
// scans its histograms with one thread, 0.2 to 0.4 ms per layer. Here a block takes TK_CH
// scores and one block per query folds the histograms with parallel suffix sums.
// Same threshold, same positions, same order.
//   3 x (k_topk_hist, k_topk_pick), k_topk_count, k_topk_offsets, k_topk_write
// sel: [B][2] key prefix so far | rank still wanted in it; ghist: [B][4096], zero between calls.
#define TK_CH 4096
__global__ void k_topk_hist(const float * __restrict__ score, int ss, int pos0, const uint32_t * __restrict__ sel,
                            int pass, int * __restrict__ ghist) {
    __shared__ int hist[4096];
    const int t = blockIdx.y, n = pos0 + t + 1, base = blockIdx.x * TK_CH;
    if (base >= n) return;
    const int sh = pass == 0 ? 20 : pass == 1 ? 8 : 0, nbin = pass == 2 ? 256 : 4096;
    for (int i = threadIdx.x; i < nbin; i += blockDim.x) hist[i] = 0;
    __syncthreads();
    const uint32_t pre = pass ? sel[2 * t] : 0u, himask = pass == 0 ? 0u : pass == 1 ? 0xfff00000u : 0xffffff00u;
    const float * s = score + (size_t) t * ss;
    const int end = min(base + TK_CH, n);
    for (int j = base + threadIdx.x; j < end; j += blockDim.x) {
        const uint32_t key = float_key(s[j]);
        if ((key & himask) == pre) atomicAdd(&hist[(key >> sh) & (nbin - 1)], 1);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < nbin; i += blockDim.x) if (hist[i]) atomicAdd(&ghist[t * 4096 + i], hist[i]);
}
// One block of 1024 threads per query: the bin in which the wanted rank falls.
__global__ void k_topk_pick(int * __restrict__ ghist, uint32_t * __restrict__ sel, int pass, int k) {
    __shared__ int a[4096], b[4096];
    const int t = blockIdx.x, tid = threadIdx.x;
    const int sh = pass == 0 ? 20 : pass == 1 ? 8 : 0, nbin = pass == 2 ? 256 : 4096;
    const uint32_t pre = pass ? sel[2 * t] : 0u;
    const int need = pass ? (int) sel[2 * t + 1] : k;
    int * g = ghist + t * 4096;
    for (int i = tid; i < 4096; i += 1024) { a[i] = i < nbin ? g[i] : 0; g[i] = 0; }
    __syncthreads();
    int * src = a, * dst = b;                 // suffix sums: src[i] = keys in bins >= i
    for (int d = 1; d < 4096; d <<= 1) {
        for (int i = tid; i < 4096; i += 1024) dst[i] = src[i] + (i + d < 4096 ? src[i + d] : 0);
        __syncthreads();
        int * x = src; src = dst; dst = x;
    }
    for (int i = tid; i < nbin; i += 1024) {
        const int above = i + 1 < 4096 ? src[i + 1] : 0;
        if ((src[i] >= need || i == 0) && above < need) {       // the highest bin that reaches the rank (bin 0 if none does)
            sel[2 * t] = pre | ((uint32_t) i << sh);
            sel[2 * t + 1] = (uint32_t) (need - above);
        }
    }
}
// cnt: [B][nb][2] keys above the threshold | equal to it, per block of TK_CH scores
__global__ void k_topk_count(const float * __restrict__ score, int ss, int pos0, const uint32_t * __restrict__ sel,
                             int * __restrict__ cnt, int nb) {
    __shared__ int c[2];
    const int t = blockIdx.y, n = pos0 + t + 1, base = blockIdx.x * TK_CH;
    if (threadIdx.x < 2) c[threadIdx.x] = 0;
    __syncthreads();
    const uint32_t thr = sel[2 * t];
    const float * s = score + (size_t) t * ss;
    const int end = min(base + TK_CH, n);
    int gt = 0, eq = 0;
    for (int j = base + threadIdx.x; j < end; j += blockDim.x) {
        const uint32_t key = float_key(s[j]);
        gt += key > thr; eq += key == thr;
    }
    if (gt) atomicAdd(&c[0], gt);
    if (eq) atomicAdd(&c[1], eq);
    __syncthreads();
    if (threadIdx.x < 2) cnt[((size_t) t * nb + blockIdx.x) * 2 + threadIdx.x] = c[threadIdx.x];
}
// One small block per query: the counts become the counts before each block; sel[t][1] = ties to take.
__global__ void k_topk_offsets(int * __restrict__ cnt, int nb, int nblk, uint32_t * __restrict__ sel, int k) {
    if (threadIdx.x) return;
    const int t = blockIdx.x;
    int gt = 0, eq = 0;
    for (int b = 0; b < nblk; ++b) {
        int * c = cnt + ((size_t) t * nb + b) * 2;
        const int g = c[0], e = c[1];
        c[0] = gt; c[1] = eq; gt += g; eq += e;
    }
    sel[2 * t + 1] = (uint32_t) (k - gt);
}
__global__ void k_topk_write(const float * __restrict__ score, int ss, int pos0, const uint32_t * __restrict__ sel,
                             const int * __restrict__ cnt, int nb, int k, int * __restrict__ idx, int * __restrict__ m) {
    __shared__ int gt_off[257], eq_off[257];
    const int t = blockIdx.y, tid = threadIdx.x, n = pos0 + t + 1, base = blockIdx.x * TK_CH;
    const int per = TK_CH / 256;
    const int lo = min(n, base + tid * per), hi = min(n, lo + per);
    int * out = idx + (size_t) t * k;
    if (n <= k) {
        for (int j = lo; j < hi; ++j) out[j] = j;
        if (tid == 0 && blockIdx.x == 0) m[t] = n;
        return;
    }
    const uint32_t thr = sel[2 * t];
    const int need = (int) sel[2 * t + 1];
    const float * s = score + (size_t) t * ss;
    int gt = 0, eq = 0;
    for (int j = lo; j < hi; ++j) {
        const uint32_t key = float_key(s[j]);
        gt += key > thr; eq += key == thr;
    }
    gt_off[tid + 1] = gt; eq_off[tid + 1] = eq;
    __syncthreads();
    if (tid == 0) {
        const int * c = cnt + ((size_t) t * nb + blockIdx.x) * 2;
        gt_off[0] = c[0]; eq_off[0] = c[1];
        for (int i = 1; i <= 256; ++i) { gt_off[i] += gt_off[i - 1]; eq_off[i] += eq_off[i - 1]; }
    }
    __syncthreads();
    int eq_seen = eq_off[tid];
    int pos = gt_off[tid] + min(eq_seen, need);
    for (int j = lo; j < hi; ++j) {
        const uint32_t key = float_key(s[j]);
        if (key > thr) out[pos++] = j;
        else if (key == thr) { if (eq_seen < need) out[pos++] = j; ++eq_seen; }
    }
    if (tid == 0 && blockIdx.x == 0) m[t] = k;
}

// logits[t][h][j] = q[t][h] . K[p] * scale with p = idx[t][j] (or j), for j < m[t].
// One block per (256 selected positions, query): the query (heads x dim) sits in shared
// memory, every thread takes one position and keeps all heads in registers. Heads and
// dimension are compile-time constants so that the per-head sums stay in registers.
#define ATT_H 16
#define ATT_D 256
__global__ void k_attn_scores(KVStore K, const float * __restrict__ q,
                              const int * __restrict__ idx, const int * __restrict__ m, int k, int pos0,
                              float * __restrict__ logits, int m_max, float scale) {
    __shared__ float sq[ATT_H * ATT_D];
    const int t = blockIdx.y;
    const int mt = idx ? m[t] : pos0 + t + 1;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if ((int) (blockIdx.x * blockDim.x) >= mt) return;
    for (int i = threadIdx.x; i < ATT_H * ATT_D; i += blockDim.x) sq[i] = q[(size_t) t * ATT_H * ATT_D + i];
    __syncthreads();
    if (j >= mt) return;
    const int p = idx ? idx[(size_t) t * k + j] : j;
    float d[ATT_H];
    #pragma unroll
    for (int h = 0; h < ATT_H; ++h) d[h] = 0.0f;
    if (K.q) {
        const uint32_t * kp = (const uint32_t *) (K.q + (size_t) p * ATT_D);
        for (int b = 0; b < ATT_D / 32; ++b) {
            float part[ATT_H];
            #pragma unroll
            for (int h = 0; h < ATT_H; ++h) part[h] = 0.0f;
            for (int u = 0; u < 8; ++u) {
                const uint32_t word = kp[b * 8 + u];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float kv = (float) (int8_t) (word >> (8 * c));
                    const int i = b * 32 + u * 4 + c;
                    #pragma unroll
                    for (int h = 0; h < ATT_H; ++h) part[h] += sq[h * ATT_D + i] * kv;
                }
            }
            const float sc = kv_scale(K, p, ATT_D, b);
            #pragma unroll
            for (int h = 0; h < ATT_H; ++h) d[h] += part[h] * sc;
        }
    } else {
        const float * kp = K.f + (size_t) p * ATT_D;
        for (int i = 0; i < ATT_D; ++i) {
            const float kv = kp[i];
            #pragma unroll
            for (int h = 0; h < ATT_H; ++h) d[h] += sq[h * ATT_D + i] * kv;
        }
    }
    #pragma unroll
    for (int h = 0; h < ATT_H; ++h) logits[((size_t) t * ATT_H + h) * m_max + j] = d[h] * scale;
}

// Softmax in place over the first m[t] logits of every (query, head). One block each.
__global__ void k_attn_softmax(const int * __restrict__ m, bool sel, int pos0, float * __restrict__ logits,
                               int m_max, int heads) {
    __shared__ float sh[32];
    __shared__ float red[2];
    const int h = blockIdx.x, t = blockIdx.y;
    const int n = sel ? m[t] : pos0 + t + 1;
    float * l = logits + ((size_t) t * heads + h) * m_max;
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < n; j += blockDim.x) mx = fmaxf(mx, l[j]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        float mm = -INFINITY;
        for (int i = 0; i < (int) (blockDim.x >> 5); ++i) mm = fmaxf(mm, sh[i]);
        red[0] = mm;
    }
    __syncthreads();
    mx = red[0];
    float s = 0.0f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) s += __expf(l[j] - mx);
    const float inv = 1.0f / block_sum(s, sh);
    for (int j = threadIdx.x; j < n; j += blockDim.x) l[j] = __expf(l[j] - mx) * inv;
}

// out[t][h] = sum_j prob[t][h][j] * V[p_j]. One block per (query, slice of the positions),
// one thread per value dimension with all heads in registers; the slices add up atomically,
// so `out` must be zero before.
#define ATT_SLICE 128
__global__ void k_attn_out(KVStore V, const int * __restrict__ idx,
                           const int * __restrict__ m, int k, int pos0,
                           const float * __restrict__ prob, int m_max, float * __restrict__ out) {
    const int t = blockIdx.y;
    const int n = idx ? m[t] : pos0 + t + 1;
    const int j0 = blockIdx.x * ATT_SLICE, j1 = min(n, j0 + ATT_SLICE);
    if (j0 >= n) return;
    const int * ix = idx ? idx + (size_t) t * k : nullptr;
    const float * pr = prob + (size_t) t * ATT_H * m_max;
    const int d = threadIdx.x;
    float acc[ATT_H];
    #pragma unroll
    for (int h = 0; h < ATT_H; ++h) acc[h] = 0.0f;
    for (int j = j0; j < j1; ++j) {
        const int p = ix ? ix[j] : j;
        const float v = V.q ? (float) V.q[(size_t) p * ATT_D + d] * kv_scale(V, p, ATT_D, d >> 5) : V.f[(size_t) p * ATT_D + d];
        #pragma unroll
        for (int h = 0; h < ATT_H; ++h) acc[h] += pr[(size_t) h * m_max + j] * v;
    }
    #pragma unroll
    for (int h = 0; h < ATT_H; ++h) atomicAdd(&out[((size_t) t * ATT_H + h) * ATT_D + d], acc[h]);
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

// A pair is (expert slot, input vector). Pairs that share an expert are processed NT at a
// time, so the expert's weights are read and decoded once per group (prefill).
// gpair: [G][NT] pair ids of each group; all pairs of a group have the same slot.
// y[p][r] = f(W[r] . x_p), one warp per (group, row). x_p = x + (xi ? xi[p] : p) * xs.
// clamp > 0: squared ReLU with the tanh clamp. wgt: scale by wgt[p].
template <int NR, int NT>
__global__ void k_mxfp4_mm(const uint8_t * __restrict__ pool, const int * __restrict__ slots, size_t slot_bytes,
                           size_t mat_off, const int * __restrict__ gpair, const float * __restrict__ x,
                           const int * __restrict__ xi, int xs, float * __restrict__ y, int rows, int nblk,
                           float clamp, const float * __restrict__ wgt) {
    __shared__ float lut[16];   // nibble -> value
    if (threadIdx.x < 16) lut[threadIdx.x] = mxfp4_val(threadIdx.x);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int rpg = rows / NR;                                    // warps per group (rows a multiple of NR)
    const int gw = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int g = gw / rpg, r0 = (gw - g * rpg) * NR;
    int p[NT];
    const float * xv[NT];
    float acc[NR][NT];
    for (int j = 0; j < NT; ++j) {
        p[j] = gpair[g * NT + j];
        xv[j] = x + (size_t) (xi ? xi[p[j]] : p[j]) * xs;
        for (int i = 0; i < NR; ++i) acc[i][j] = 0.0f;
    }
    const uint8_t * mt = pool + (size_t) slots[p[0]] * slot_bytes + mat_off;
    const uint32_t * q = (const uint32_t *) mt + (size_t) r0 * nblk * 4;
    const uint8_t * ex = mt + (size_t) rows * nblk * 16 + (size_t) r0 * nblk;
    for (int b = lane; b < nblk; b += 32) {
        float a[NR][NT];
        for (int i = 0; i < NR; ++i) for (int j = 0; j < NT; ++j) a[i][j] = 0.0f;
        for (int w = 0; w < 4; ++w) {
            float lo_w[NR][4], hi_w[NR][4];
            for (int i = 0; i < NR; ++i) {
                const uint32_t v = q[((size_t) i * nblk + b) * 4 + w];
                lo_w[i][0] = lut[v & 15u];         hi_w[i][0] = lut[(v >> 4) & 15u];
                lo_w[i][1] = lut[(v >> 8) & 15u];  hi_w[i][1] = lut[(v >> 12) & 15u];
                lo_w[i][2] = lut[(v >> 16) & 15u]; hi_w[i][2] = lut[(v >> 20) & 15u];
                lo_w[i][3] = lut[(v >> 24) & 15u]; hi_w[i][3] = lut[v >> 28];
            }
            for (int j = 0; j < NT; ++j) {
                const float4 lo = *(const float4 *) (xv[j] + b * 32 + 4 * w);
                const float4 hi = *(const float4 *) (xv[j] + b * 32 + 4 * w + 16);
                for (int i = 0; i < NR; ++i)
                    a[i][j] += lo_w[i][0] * lo.x + hi_w[i][0] * hi.x + lo_w[i][1] * lo.y + hi_w[i][1] * hi.y +
                               lo_w[i][2] * lo.z + hi_w[i][2] * hi.z + lo_w[i][3] * lo.w + hi_w[i][3] * hi.w;
            }
        }
        for (int i = 0; i < NR; ++i) {
            const float sc = e8m0_scale(ex[(size_t) i * nblk + b]);
            for (int j = 0; j < NT; ++j) acc[i][j] += a[i][j] * sc;
        }
    }
    for (int i = 0; i < NR; ++i) {
        for (int j = 0; j < NT; ++j) {
            float v = warp_sum(acc[i][j]);
            if (lane == 0) {
                if (clamp > 0.0f) {
                    v = clamp * tanhf(v / clamp);
                    v = v > 0.0f ? v * v : 0.0f;
                }
                if (wgt) v *= wgt[p[j]];
                y[(size_t) p[j] * rows + r0 + i] = v;
            }
        }
    }
}

// The down matrix of an expert stored by columns (see mxfp4_transpose), times a vector that is
// mostly exact zeros: only the columns of the other entries are read.
// Block (pair p; q, c): rows [256 q, 256 q + 256) and columns [1024 c, 1024 c + 1024). A warp
// takes a group of 32 columns, a lane 8 rows of each column that is in use; the block adds up
// its 32 warps in order. y[p * NC + c][rows]: one partial sum per column quarter (NC = cols / 1024).
__global__ void k_mxfp4_down_sparse(const uint8_t * __restrict__ pool, const int * __restrict__ slots, size_t slot_bytes,
                                    size_t mat_off, const float * __restrict__ h, float * __restrict__ y, int rows, int cols,
                                    const float * __restrict__ wgt) {
    __shared__ float lut[16];
    __shared__ float part[32][256];
    if (threadIdx.x < 16) lut[threadIdx.x] = mxfp4_val(threadIdx.x);
    __syncthreads();
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int p = blockIdx.y, nc = cols >> 10;
    const int q = blockIdx.x / nc, c = blockIdx.x - q * nc;
    const int g = c * 32 + w;
    const uint8_t * mt = pool + (size_t) slots[p] * slot_bytes + mat_off;
    const uint8_t * nibs = mt + (size_t) (cols >> 5) * rows + (size_t) g * 32 * (rows >> 1) + q * 128 + lane * 4;
    const float hv = h[(size_t) p * cols + g * 32 + lane];
    unsigned mask = __ballot_sync(0xffffffffu, hv != 0.0f);
    float acc[8];
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
    if (mask) {
        const uint64_t e8 = *(const uint64_t *) (mt + (size_t) g * rows + q * 256 + lane * 8);
        while (mask) {
            const int j = __ffs(mask) - 1;
            mask &= mask - 1;
            const float hj = __shfl_sync(0xffffffffu, hv, j);
            const uint32_t v = *(const uint32_t *) (nibs + (size_t) j * (rows >> 1));
            for (int i = 0; i < 8; ++i) acc[i] += hj * lut[(v >> (4 * i)) & 15u];
        }
        for (int i = 0; i < 8; ++i) acc[i] *= e8m0_scale((uint32_t) (e8 >> (8 * i)) & 255u);
    }
    for (int i = 0; i < 8; ++i) part[w][lane * 8 + i] = acc[i];
    __syncthreads();
    if (threadIdx.x < 256) {
        float v = 0.0f;
        for (int k = 0; k < 32; ++k) v += part[k][threadIdx.x];
        if (wgt) v *= wgt[p];
        y[((size_t) p * nc + c) * rows + q * 256 + threadIdx.x] = v;
    }
}

// out[t][j] = base[t][j] + sum of parts[p][j] over the token's pairs p = tokpair[t][0..n_used) (-1: none)
// base may be null (zero); wgt: optional weight per pair
__global__ void k_exp_combine(float * __restrict__ out, const float * __restrict__ base,
                              const float * __restrict__ parts, const int * __restrict__ tokpair, int n_used, int n,
                              const float * __restrict__ wgt = nullptr, int np = 1) {
    // np: a pair's result comes as np partial sums, parts[p * np + c]
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= n) return;
    float v = base ? base[(size_t) t * n + j] : 0.0f;
    for (int i = 0; i < n_used; ++i) {
        const int p = tokpair[t * n_used + i];
        if (p < 0) continue;
        float s = parts[(size_t) p * np * n + j];
        for (int c = 1; c < np; ++c) s += parts[((size_t) p * np + c) * n + j];
        v += (wgt ? wgt[p] : 1.0f) * s;
    }
    out[(size_t) t * n + j] = v;
}

// ---------------------------------------------------------------- experts through cuBLAS
// Large batches: an expert's 4-bit weights are expanded to fp16 and its tokens go through two
// matrix products on the tensor cores.

// out[p] = half(x[tok[p]] * s), s as in k_x_to_half; *xinv = 1 / s
// out[tok[q]] += wgt[q] * parts[q] for the pairs of a wave. A token can be in the wave with
// several experts, hence the atomic add.
__global__ void k_exp_scatter(float * __restrict__ out, const float * __restrict__ parts, const int * __restrict__ tok,
                              const float * __restrict__ wgt, int n_pairs, int n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) n_pairs * n) return;
    const int q = (int) (i / n), j = (int) (i % n);
    atomicAdd(&out[(size_t) tok[q] * n + j], wgt[q] * parts[i]);
}
__global__ void k_gather_half(const float * __restrict__ x, int xs, int cols, const int * __restrict__ tok, int n_pairs,
                              const unsigned * amax, __half * __restrict__ out, float * xinv) {
    const float m = __uint_as_float(*amax);
    const int e = (m > 0.0f && m < 3.0e38f) ? (int) ((__float_as_uint(m) >> 23) & 0xff) - 127 : 7;
    const float s = __uint_as_float((uint32_t) (127 + 7 - e) << 23);
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) *xinv = __uint_as_float((uint32_t) (127 - 7 + e) << 23);
    if (i < (size_t) n_pairs * cols) out[i] = __float2half(x[(size_t) tok[i / cols] * xs + i % cols] * s);
}

// Where expert g of a wave lives: src[g] >= 0: cache slot (repacked layout: nibbles, then
// exponents); src[g] < 0: entry -1 - src[g] of the staging area (GGUF layout: 17-byte blocks).
// Both hold the up matrix at 0 and the down matrix at down_off; nbm = blocks per matrix.
__device__ __forceinline__ const uint8_t * exp_base(const uint8_t * pool, size_t slot_bytes, const uint8_t * stage, size_t raw_bytes, int src) {
    return src >= 0 ? pool + (size_t) src * slot_bytes : stage + (size_t) (-1 - src) * raw_bytes;
}

// Per expert and matrix: the power of two that brings the largest weight below 2^8.
// shifts[g][2]; alpha[g][0] = xinv * 2^-shift_up, alpha[g][1] = 2^-shift_down
__global__ void k_exp_scale(const uint8_t * pool, size_t slot_bytes, const uint8_t * stage, size_t raw_bytes, size_t down_off,
                            const int * __restrict__ src, int nbm, const float * xinv, int * shifts, float * alpha,
                            bool td = false) {
    // td: the down matrix is stored by columns, in the slots and in the stage alike (scales first)
    __shared__ unsigned emax[2];
    const int g = blockIdx.x;
    if (threadIdx.x < 2) emax[threadIdx.x] = 0;
    __syncthreads();
    const uint8_t * base = exp_base(pool, slot_bytes, stage, raw_bytes, src[g]);
    const bool raw = src[g] < 0;
    for (int mat = 0; mat < 2; ++mat) {
        const uint8_t * M = base + (mat ? down_off : 0);
        unsigned m = 0;
        for (int b = threadIdx.x; b < nbm; b += blockDim.x)
            m = max(m, (unsigned) (mat && td ? M[b] : raw ? M[(size_t) b * 17] : M[(size_t) nbm * 16 + b]));
        atomicMax(&emax[mat], m);
    }
    __syncthreads();
    if (threadIdx.x < 2) {
        const int sh = 131 - (int) emax[threadIdx.x];          // value < 2^(e - 128 + 4)
        shifts[g * 2 + threadIdx.x] = sh;
        alpha[g * 2 + threadIdx.x] = scalbnf(threadIdx.x ? 1.0f : *xinv, -sh);
    }
}

// out[g][2][rows][cols] as fp16, weights times 2^shift. One thread per block of 32 weights:
// the 16 possible values of the block as fp16 in a table, nibbles read and halves written by words.
__global__ void k_exp_to_half(const uint8_t * pool, size_t slot_bytes, const uint8_t * stage, size_t raw_bytes, size_t down_off,
                              const int * __restrict__ src, int nbm, const int * __restrict__ shifts, __half * __restrict__ out,
                              bool td = false, int rows = 0, int cols = 0) {
    const int g = blockIdx.y;
    const int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= 2 * nbm) return;
    const int mat = bi >= nbm, b = bi - mat * nbm;
    const uint8_t * M = exp_base(pool, slot_bytes, stage, raw_bytes, src[g]) + (mat ? down_off : 0);
    const bool raw = src[g] < 0;
    if (td && bi >= nbm + nbm / 8) return;
    if (mat && td) {
        // A down matrix [rows][cols] by columns: 32 rows of 8 columns per thread (the scales of the
        // rows are shared by a group of 32 columns), written as the column-major matrix cuBLAS reads
        // without a transpose. Each value has its own scale: fp16 bits by hand, the magnitudes
        // 1, 2, 3, 4, 6, 8, 12 are 2^x or 1.5 * 2^x.
        const int rb = rows >> 5, j8 = b / rb, c = b - j8 * rb;
        const uint64_t * ex = (const uint64_t *) (M + (size_t) (j8 >> 2) * rows + c * 32);
        const uint64_t e4[4] = {ex[0], ex[1], ex[2], ex[3]};
        const int sh = shifts[g * 2 + 1] - 128;
        for (int jj = 0; jj < 8; ++jj) {
            const int j = j8 * 8 + jj;
            const uint32_t * nib = (const uint32_t *) (M + (size_t) (cols >> 5) * rows + (size_t) j * (rows >> 1) + c * 16);
            uint16_t * o = (uint16_t *) (out + ((size_t) g * 2 + 1) * nbm * 32 + (size_t) j * rows + c * 32);
            for (int k = 0; k < 4; ++k) {
                const uint32_t v = nib[k];
                const uint64_t e = e4[k];
                uint64_t packed[2] = {0, 0};
                for (int i = 0; i < 8; ++i) {
                    const uint32_t n = (v >> (4 * i)) & 15u, mag = n & 7u;
                    const int be = 15 + (int) ((0x33221100u >> (mag * 4u)) & 3u) + (int) ((e >> (8 * i)) & 255u) + sh;
                    uint16_t hb;
                    if (mag == 0u) hb = 0;
                    else if (be >= 1 && be <= 30) hb = (uint16_t) (((n & 8u) << 12) | ((uint32_t) be << 10) | (((0xA8u >> mag) & 1u) << 9));
                    else hb = __half_as_ushort(__float2half(scalbnf(mxfp4_val(n), (int) ((e >> (8 * i)) & 255u) + sh)));
                    packed[i >> 2] |= (uint64_t) hb << (16 * (i & 3));
                }
                ((uint64_t *) o)[k * 2] = packed[0];
                ((uint64_t *) o)[k * 2 + 1] = packed[1];
            }
        }
        return;
    }
    const unsigned e = raw ? M[(size_t) b * 17] : M[(size_t) nbm * 16 + b];
    const float sc = scalbnf(1.0f, (int) e - 128 + shifts[g * 2 + mat]);
    uint16_t lut[16];
    for (int v = 0; v < 16; ++v) lut[v] = __half_as_ushort(__float2half(mxfp4_val(v) * sc));
    uint32_t w[4];
    if (raw) {
        const uint8_t * nib = M + (size_t) b * 17 + 1;              // unaligned
        for (int k = 0; k < 4; ++k)
            w[k] = (uint32_t) nib[4 * k] | ((uint32_t) nib[4 * k + 1] << 8) | ((uint32_t) nib[4 * k + 2] << 16) | ((uint32_t) nib[4 * k + 3] << 24);
    } else {
        const uint32_t * nib = (const uint32_t *) (M + (size_t) b * 16);
        for (int k = 0; k < 4; ++k) w[k] = nib[k];
    }
    // byte j: weight j (low nibble) and weight j + 16 (high nibble)
    uint64_t * o = (uint64_t *) (out + ((size_t) g * 2 + mat) * nbm * 32 + (size_t) b * 32);
    for (int k = 0; k < 4; ++k) {
        const uint32_t v = w[k];
        o[k] = (uint64_t) lut[v & 15u] | ((uint64_t) lut[(v >> 8) & 15u] << 16) | ((uint64_t) lut[(v >> 16) & 15u] << 32) | ((uint64_t) lut[(v >> 24) & 15u] << 48);
        o[k + 4] = (uint64_t) lut[(v >> 4) & 15u] | ((uint64_t) lut[(v >> 12) & 15u] << 16) | ((uint64_t) lut[(v >> 20) & 15u] << 32) | ((uint64_t) lut[v >> 28] << 48);
    }
}

// the experts' activation, relu(clamp tanh(x / clamp))^2, into fp16 (at most clamp^2 = 256)
__global__ void k_act_half(const float * __restrict__ x, size_t n, float clamp, __half * __restrict__ out) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    if (clamp > 0) v = clamp * tanhf(v / clamp);
    v = fmaxf(v, 0.0f);
    out[i] = __float2half(v * v);
}

} // namespace nc
