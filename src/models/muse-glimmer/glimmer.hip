// Muse Glimmer 1.5 forward pass (glimmer.h). Small ops follow ggml-cuda's formulas (rms_norm rsqrtf(mean + eps), silu
// x / (1 + exp(-x)), rope_norm theta = p * powf(powf(base, -2 / n_dims), i), tanh softcap) so the KLD gate measures the
// kernels, not formula drift. Layer order from llama.cpp src/models/muse-glimmer.cpp (see GlimmerConfig in config.h).
#include "glimmer.h"
#include "gemm.h"
#include "gl_w4.h"
#include "mv.h"
#include "device.h"
#include "glimmer_ts.h"
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>

#define GL_RB(x) do { rocblas_status e_ = (x); if (e_ != rocblas_status_success) { \
    fprintf(stderr, "rocBLAS error %d at %s:%d: %s\n", (int) e_, __FILE__, __LINE__, #x); abort(); } } while (0)

namespace g9 {

bool glimmer_is_mat(const TensorInfo & t) { return t.n_dims >= 2; }

namespace {

struct gl_q8_1 { __half2 ds; int8_t qs[32]; };   // ggml block_q8_1 (36 bytes)
static_assert(sizeof(gl_q8_1) == 36, "q8_1");

constexpr int HD = 128;        // head dim (load_glimmer checks)
constexpr int NBS = 1024;      // fallback norm block size (E > 8192)
constexpr int MBS = 512;       // single-block-per-row norm (up to E = 8192 in registers)
constexpr int MMAXJ = 16;

// q8_1 of v at element i of rows of q8 blocks (i % 32 == lane within 32 consecutive lanes): k_quantize_q8_1's math
__device__ __forceinline__ void gl_q8_store(float v, int64_t i, gl_q8_1 * __restrict__ yq) {
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : (int8_t) roundf(v / d);
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    gl_q8_1 * bq = yq + i / 32;
    bq->qs[i % 32] = q;
    if (i % 32 == 0) bq->ds = make_half2(d, d * sum);
}

template <int BS>
__device__ __forceinline__ float gl_block_sum(float v, float * sh) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
    if (BS > 64) {
        const int w = threadIdx.x / 64, l = threadIdx.x % 64;
        __syncthreads();
        if (l == 0) sh[w] = v;
        __syncthreads();
        v = 0.0f;
        for (int i = 0; i < BS / 64; ++i) v += sh[i];
    }
    return v;
}

// single-block-per-row norm+add+norm (reads xi, t, wp, wn ONCE instead of 7x; optional fp16 t/y and optional q8_1)
template <int MODE, bool T_F16, bool Y_F16, bool WRITE_Q8>
__global__ void __launch_bounds__(MBS) k_gl_mix_row(const float * __restrict__ xi, const void * __restrict__ tv,
        const float * __restrict__ wp, float eps1, float * __restrict__ xo, const float * __restrict__ wn, float eps2,
        void * __restrict__ yv, gl_q8_1 * __restrict__ yq, int n) {
    __shared__ float sh[MBS / 64];
    const int64_t ro = (int64_t) blockIdx.x * n;
    xi += ro; xo += ro;
    if constexpr (WRITE_Q8) yq += ro / 32;
    const float * tf = (!T_F16 && tv) ? (const float *) tv + ro : nullptr;
    const __half * th = (T_F16 && tv) ? (const __half *) tv + ro : nullptr;
    float * yf = Y_F16 ? nullptr : (float *) yv + ro;
    __half * yh = Y_F16 ? (__half *) yv + ro : nullptr;

    float buf[MMAXJ];
    float s = 0.0f;
    int nj = 0;
    for (int i = threadIdx.x; i < n; i += MBS, ++nj) {
        const float a = MODE == 0 ? xi[i] : (T_F16 ? __half2float(th[i]) : tf[i]);
        buf[nj] = a;
        s += a * a;
    }
    s = gl_block_sum<MBS>(s, sh);
    const float r1 = rsqrtf(s / n + eps1);

    float s2 = 0.0f;
    for (int j = 0, i = threadIdx.x; j < nj; ++j, i += MBS) {
        const float v = MODE == 0 ? buf[j] * r1 : xi[i] + (buf[j] * r1) * wp[i];
        buf[j] = v;
        xo[i] = v;
        s2 += v * v;
    }
    s2 = gl_block_sum<MBS>(s2, sh);
    const float r2 = rsqrtf(s2 / n + eps2);

    for (int j = 0, i = threadIdx.x; j < nj; ++j, i += MBS) {
        const float yi = (buf[j] * r2) * wn[i];
        if constexpr (Y_F16) yh[i] = __float2half(yi);
        else yf[i] = yi;
        if constexpr (WRITE_Q8) gl_q8_store(yi, (int64_t) i, yq);
    }
}

// fallback for n > MBS * MMAXJ (8192)
template <int MODE, bool T_F16, bool Y_F16, bool WRITE_Q8>
__global__ void __launch_bounds__(NBS) k_gl_mix(const float * __restrict__ xi, const void * __restrict__ tv,
        const float * __restrict__ wp, float eps1, float * __restrict__ xo, const float * __restrict__ wn, float eps2,
        void * __restrict__ yv, gl_q8_1 * __restrict__ yq, int n) {
    __shared__ float sh[NBS / 64];
    const int64_t ro = (int64_t) blockIdx.y * n;
    xi += ro; xo += ro;
    if constexpr (WRITE_Q8) yq += ro / 32;
    const float * tf = (!T_F16 && tv) ? (const float *) tv + ro : nullptr;
    const __half * th = (T_F16 && tv) ? (const __half *) tv + ro : nullptr;
    float * yf = Y_F16 ? nullptr : (float *) yv + ro;
    __half * yh = Y_F16 ? (__half *) yv + ro : nullptr;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += NBS) {
        const float a = MODE == 0 ? xi[i] : (T_F16 ? __half2float(th[i]) : tf[i]);
        s += a * a;
    }
    s = gl_block_sum<NBS>(s, sh);
    const float r1 = rsqrtf(s / n + eps1);
    float s2 = 0.0f;
    for (int i = threadIdx.x; i < n; i += NBS) {
        const float a = MODE == 0 ? xi[i] : (T_F16 ? __half2float(th[i]) : tf[i]);
        const float v = MODE == 0 ? a * r1 : xi[i] + (a * r1) * wp[i];
        s2 += v * v;
    }
    s2 = gl_block_sum<NBS>(s2, sh);
    const float r2 = rsqrtf(s2 / n + eps2);
    const int i = blockIdx.x * NBS + threadIdx.x;
    if (i >= n) return;
    const float a = MODE == 0 ? xi[i] : (T_F16 ? __half2float(th[i]) : tf[i]);
    const float v = MODE == 0 ? a * r1 : xi[i] + (a * r1) * wp[i];
    xo[i] = v;
    const float yi = (v * r2) * wn[i];
    if constexpr (Y_F16) yh[i] = __float2half(yi);
    else yf[i] = yi;
    if constexpr (WRITE_Q8) gl_q8_store(yi, (int64_t) i, yq);
}

template <int MODE, bool T_F16, bool Y_F16, bool WRITE_Q8>
static void launch_mix(int nt, int E, const float * xi, const void * tv, const float * wp, float eps1,
                       float * xo, const float * wn, float eps2, void * yv, gl_q8_1 * yq, hipStream_t st) {
    if (E <= MBS * MMAXJ)
        k_gl_mix_row<MODE, T_F16, Y_F16, WRITE_Q8><<<nt, MBS, 0, st>>>(xi, tv, wp, eps1, xo, wn, eps2, yv, yq, E);
    else
        k_gl_mix<MODE, T_F16, Y_F16, WRITE_Q8><<<dim3((E + NBS - 1) / NBS, nt), NBS, 0, st>>>(xi, tv, wp, eps1, xo, wn, eps2, yv, yq, E);
}

// the sliding-window layers' KV is a ring of W rows: position k is in row k % W. A pass touches fewer than W consecutive
// positions, so with base = the last multiple of W at or below its last position one compare gives the row (base 0: row = k)
__host__ __device__ __forceinline__ int gl_row(int k, int base, int W) { const int r = k - base; return r < 0 ? r + W : r; }

// forward_multi (one pass for several sequences): a column's position, its sequence's ring wrap and its sequence, and each
// sequence's K and V of a layer. In buffers of the model's own (cols_, kvt_).
struct GlCol { int pos, base, seq, pad; };
struct GlCol16 { GlCol c[16]; };
struct GlKv { __half * k, * v; };
__global__ void k_gl_cols(GlCol * __restrict__ dst, GlCol16 v, int n) { for (int i = 0; i < n; ++i) dst[i] = v.c[i]; }
__global__ void k_gl_kvt(GlKv * __restrict__ dst, __half * k, __half * v) { dst->k = k; dst->v = v; }

// per (head, token): q / k head rms norm * attn_q_norm / attn_k_norm; RoPE NORM (consecutive pairs) on sliding-window
// layers (rope_pattern = is_swa); K and V rows to the f16 cache at row gl_row(p, base, W). Blocks 0 .. Hq - 1 the q heads (in place),
// Hq .. Hq + Hkv - 1 the kv heads. TAB (forward_multi): column tk's position, ring wrap and cache come from cols[tk] / kvt
// (kc, vc, p0, base unused), the same arithmetic.
template <bool TAB>
__global__ void __launch_bounds__(HD) k_gl_qk(float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v,
        const float * __restrict__ qn, const float * __restrict__ kn, __half * __restrict__ kc, __half * __restrict__ vc,
        int Hq, int Hkv, float eps, int p0, int base, int W, int rope, float theta_scale, int64_t kvrow,
        const GlCol * __restrict__ cols, const GlKv * __restrict__ kvt) {
    __shared__ float sh[HD / 64 > 0 ? HD / 64 : 1];
    __shared__ float rr[HD];
    const int h = blockIdx.x, tk = blockIdx.y, d = threadIdx.x;
    const bool isq = h < Hq;
    const int hk = h - Hq;
    const float x = isq ? q[((int64_t) tk * Hq + h) * HD + d] : k[((int64_t) tk * Hkv + hk) * HD + d];
    const float s = gl_block_sum<HD>(x * x, sh);
    const float r = rsqrtf(s / HD + eps);
    float y = (x * r) * (isq ? qn[d] : kn[d]);
    int p = p0 + tk;
    if constexpr (TAB) {
        const GlCol c = cols[tk];
        const GlKv kv = kvt[c.seq];
        p = c.pos; base = rope ? c.base : 0; kc = kv.k; vc = kv.v;
    }
    if (rope) {
        rr[d] = y;
        __syncthreads();
        const int i = d >> 1;
        const float th = (float) p * powf(theta_scale, (float) i);
        float sn, c;
        sincosf(th, &sn, &c);
        const float x0 = rr[2 * i], x1 = rr[2 * i + 1];
        y = (d & 1) ? x0 * sn + x1 * c : x0 * c - x1 * sn;
    }
    if (isq) { q[((int64_t) tk * Hq + h) * HD + d] = y; return; }
    const int64_t o = (int64_t) gl_row(p, base, W) * kvrow + (int64_t) hk * HD + d;
    kc[o] = __float2half(y);
    vc[o] = __float2half(v[((int64_t) tk * Hkv + hk) * HD + d]);
}

// fused prefill fp16 variant: reads concatenated fp16 [q | k | v | gate] (stride ntot), writes pre-scaled fp16 Q
// directly in [Hkv][nt][G][HD] layout for attn_pf_h (eliminating k_gl_q2h), and K / V straight to the f16 KV cache.
__global__ void __launch_bounds__(HD) k_gl_qk_h(const __half * __restrict__ qkvg, int64_t ntot,
        const float * __restrict__ qn, const float * __restrict__ kn, __half * __restrict__ qh_out,
        __half * __restrict__ kc, __half * __restrict__ vc, int nt, int Hq, int Hkv, float eps, int p0, int base, int W,
        int rope, float theta_scale, float attn_scale, int64_t kvrow) {
    __shared__ float sh[HD / 64 > 0 ? HD / 64 : 1];
    __shared__ float rr[HD];
    const int h = blockIdx.x, tk = blockIdx.y, d = threadIdx.x;
    const bool isq = h < Hq;
    const int hk = h - Hq;
    const int64_t row_off = (int64_t) tk * ntot;
    const int64_t nq = (int64_t) Hq * HD, nk = (int64_t) Hkv * HD;
    const float x = isq ? __half2float(qkvg[row_off + (int64_t) h * HD + d])
                        : __half2float(qkvg[row_off + nq + (int64_t) hk * HD + d]);
    const float s = gl_block_sum<HD>(x * x, sh);
    const float r = rsqrtf(s / HD + eps);
    float y = (x * r) * (isq ? qn[d] : kn[d]);
    const int p = p0 + tk;
    if (rope) {
        rr[d] = y;
        __syncthreads();
        const int i = d >> 1;
        const float th = (float) p * powf(theta_scale, (float) i);
        float sn, c;
        sincosf(th, &sn, &c);
        const float x0 = rr[2 * i], x1 = rr[2 * i + 1];
        y = (d & 1) ? x0 * sn + x1 * c : x0 * c - x1 * sn;
    }
    if (isq) {
        const int G = Hq / Hkv, g = h / G, j = h % G;
        qh_out[(((int64_t) g * nt + tk) * G + j) * HD + d] = __float2half(y * attn_scale);
        return;
    }
    const int64_t o = (int64_t) gl_row(p, base, W) * kvrow + (int64_t) hk * HD + d;
    kc[o] = __float2half(y);
    vc[o] = qkvg[row_off + nq + nk + (int64_t) hk * HD + d];
}

// keys a chunk of a token whose key range has R keys: at least 64, at most nchmax chunks (depends on the token's own
// range only, so a forward_n column splits as decode() does: bit-identical)
__host__ __device__ __forceinline__ int gl_ch(int R, int nchmax) {
    int ch = (R + nchmax - 1) / nchmax;
    ch = (ch + 31) & ~31;
    return ch < 64 ? 64 : ch;
}

// split-K attention for decode / forward_n: block (token, chunk, kv head), 256 threads; the G q heads of the kv head
// share every K / V load. F16Q: QK^T in packed fp16 (v_pk_fma_f16) with fp32 reduction & online softmax. V is loaded
// cooperatively into LDS (2 uint4s/thread, zero duplicate loads across head groups).
// TAB (forward_multi): column tk's position, ring wrap and K / V come from cols[tk] / kvt (K, V, p0, base unused).
template <int G, bool F16Q, bool TAB = false>
__global__ void __launch_bounds__(256) k_gl_attn(const float * __restrict__ q, const __half * __restrict__ K, const __half * __restrict__ V,
        float * __restrict__ part, int p0, int base, int W, int swa, int64_t kvrow, int Hq, int nchmax, float scale,
        const GlCol * __restrict__ cols, const GlKv * __restrict__ kvt) {
    static_assert(G % 2 == 0 && G <= 16, "G");
    constexpr int GH = G / 2;
    constexpr bool USE_G4 = (G >= 4);
    constexpr int GQ = USE_G4 ? G / 4 : 1;
    __shared__ float qs[F16Q ? 1 : G][F16Q ? 1 : HD];
    __shared__ __half2 qsh[F16Q ? G : 1][F16Q ? HD / 2 : 1];
    alignas(16) __shared__ __half2 vs[32][HD / 2];
    __shared__ float sc[G][32], cr[G], ml[G][2];
    const int kvh = blockIdx.z, ch = blockIdx.y, nch = gridDim.y, tk = blockIdx.x;
    const int t = threadIdx.x, key = t >> 3, part8 = t & 7;
    int p = p0 + tk;
    if constexpr (TAB) {
        const GlCol c = cols[tk];
        const GlKv kv = kvt[c.seq];
        p = c.pos; base = swa > 0 ? c.base : 0; K = kv.k; V = kv.v;
    }
    const int lo = swa > 0 ? max(0, p - swa + 1) : 0, R = p + 1 - lo;
    const int CH = gl_ch(R, nchmax);
    const int k0 = lo + ch * CH, k1 = min(p + 1, k0 + CH);
    const float * qb = q + ((int64_t) tk * Hq + kvh * G) * HD;
    if constexpr (F16Q) {
        for (int i2 = t; i2 < G * (HD / 2); i2 += 256) {
            const int h = i2 / (HD / 2), d2 = i2 % (HD / 2);
            qsh[h][d2] = __floats2half2_rn(qb[h * HD + 2 * d2] * scale, qb[h * HD + 2 * d2 + 1] * scale);
        }
    } else {
        for (int i = t; i < G * HD; i += 256) qs[i / HD][i % HD] = qb[i];
    }
    if (t < G) { ml[t][0] = -INFINITY; ml[t][1] = 0.0f; }
    const int d = t & (HD - 1), hh = t >> 7;
    const int d2 = t & 63, hh4 = t >> 6;
    float acc1[USE_G4 ? 1 : GH];
    float2 acc2[USE_G4 ? GQ : 1];
    if constexpr (USE_G4) {
#pragma unroll
        for (int j = 0; j < GQ; ++j) acc2[j] = make_float2(0.0f, 0.0f);
    } else {
#pragma unroll
        for (int j = 0; j < GH; ++j) acc1[j] = 0.0f;
    }
    __syncthreads();
    for (int pb = k0; pb < k1; pb += 32) {
        const int pk = pb + key;
        const uint4 * kr = (const uint4 *) (K + (int64_t) gl_row(min(pk, k1 - 1), base, W) * kvrow + (int64_t) kvh * HD);
        uint4 kw[2];
        kw[0] = kr[part8]; kw[1] = kr[part8 + 8];
        if constexpr (F16Q) {
            __half2 s2[G];
#pragma unroll
            for (int h = 0; h < G; ++h) s2[h] = __float2half2_rn(0.0f);
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const __half2 * h2 = (const __half2 *) &kw[u];
#pragma clang loop unroll(disable)
                for (int e = 0; e < 4; ++e) {
                    const int i2 = 4 * (part8 + 8 * u) + e;
                    const __half2 ke = h2[e];
#pragma unroll
                    for (int h = 0; h < G; ++h) s2[h] = __hfma2(qsh[h][i2], ke, s2[h]);
                }
            }
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float2 sf = __half22float2(s2[h]);
                float sh = sf.x + sf.y;
                sh += __shfl_xor(sh, 1, 64); sh += __shfl_xor(sh, 2, 64); sh += __shfl_xor(sh, 4, 64);
                if (part8 == 0) sc[h][key] = pk < k1 ? sh : -INFINITY;
            }
        } else {
            float s[G];
#pragma unroll
            for (int h = 0; h < G; ++h) s[h] = 0.0f;
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const __half2 * h2 = (const __half2 *) &kw[u];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float2 f = __half22float2(h2[e]);
                    const int i = 8 * (part8 + 8 * u) + 2 * e;
#pragma unroll
                    for (int h = 0; h < G; ++h) s[h] += qs[h][i] * f.x + qs[h][i + 1] * f.y;
                }
            }
#pragma unroll
            for (int h = 0; h < G; ++h) {
                s[h] += __shfl_xor(s[h], 1, 64); s[h] += __shfl_xor(s[h], 2, 64); s[h] += __shfl_xor(s[h], 4, 64);
            }
            if (part8 == 0)
#pragma unroll
                for (int h = 0; h < G; ++h) sc[h][key] = pk < k1 ? s[h] * scale : -INFINITY;
        }
        // cooperatively load 32 keys of V (2 uint4s/thread) while waiting for sc sync
        uint4 vq[2];
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int kk = (t >> 4) + 16 * it, c4 = t & 15;
            vq[it] = ((const uint4 *) (V + (int64_t) gl_row(min(pb + kk, k1 - 1), base, W) * kvrow + (int64_t) kvh * HD))[c4];
        }
        __syncthreads();
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int kk = (t >> 4) + 16 * it, c4 = t & 15;
            ((uint4 *) vs[kk])[c4] = vq[it];
        }
        for (int hb = 0; hb < G; hb += 8) {
            const int h = hb + (t >> 5), kk = t & 31;
            if (h < G) {
                const float x = sc[h][kk];
                float mx = x;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 64));
                const float mo = ml[h][0], mn = fmaxf(mo, mx);
                const float e = x == -INFINITY ? 0.0f : expf(x - mn);
                float sum = e;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
                sc[h][kk] = e;
                if (kk == 0) { const float c = mo == -INFINITY ? 0.0f : expf(mo - mn); cr[h] = c; ml[h][0] = mn; ml[h][1] = ml[h][1] * c + sum; }
            }
        }
        __syncthreads();
        if constexpr (USE_G4) {
#pragma unroll
            for (int j = 0; j < GQ; ++j) { const float c = cr[hh4 * GQ + j]; acc2[j].x *= c; acc2[j].y *= c; }
#pragma unroll 4
            for (int kk = 0; kk < 32; ++kk) {
                const float2 vf = __half22float2(vs[kk][d2]);
#pragma unroll
                for (int j = 0; j < GQ; ++j) {
                    const float w = sc[hh4 * GQ + j][kk];
                    acc2[j].x += w * vf.x; acc2[j].y += w * vf.y;
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < GH; ++j) acc1[j] *= cr[hh * GH + j];
            const __half * vsh = (const __half *) vs;
#pragma unroll 4
            for (int kk = 0; kk < 32; ++kk) {
                const float vv = __half2float(vsh[kk * HD + d]);
#pragma unroll
                for (int j = 0; j < GH; ++j) acc1[j] += sc[hh * GH + j][kk] * vv;
            }
        }
        __syncthreads();
    }
    const int64_t row0 = (int64_t) tk * Hq + kvh * G;
    if constexpr (USE_G4) {
#pragma unroll
        for (int j = 0; j < GQ; ++j) ((float2 *) (part + ((row0 + hh4 * GQ + j) * nch + ch) * HD))[d2] = acc2[j];
    } else {
#pragma unroll
        for (int j = 0; j < GH; ++j) part[((row0 + hh * GH + j) * nch + ch) * HD + d] = acc1[j];
    }
    float * pm = part + (int64_t) gridDim.x * Hq * nch * HD;
    if (t < G) { pm[((row0 + t) * nch + ch) * 2] = ml[t][0]; pm[((row0 + t) * nch + ch) * 2 + 1] = ml[t][1]; }
}

// merge the chunks of (q head, token) in chunk order, times sigmoid(gate): ao [token][head][d]; aq (optional): its q8_1
__global__ void __launch_bounds__(HD) k_gl_comb(const float * __restrict__ part, const float * __restrict__ gate, float * __restrict__ ao,
        int nch, int Hq, int nt, gl_q8_1 * __restrict__ aq) {
    const int h = blockIdx.x, tk = blockIdx.y, d = threadIdx.x;
    const int64_t row = (int64_t) tk * Hq + h;
    const float * pm = part + (int64_t) nt * Hq * nch * HD + row * nch * 2;
    float M = -INFINITY;
    for (int c = 0; c < nch; ++c) M = fmaxf(M, pm[2 * c]);
    float L = 0.0f, o = 0.0f;
    for (int c = 0; c < nch; ++c) {
        const float m = pm[2 * c];
        if (m == -INFINITY) continue;   // an empty chunk
        const float w = expf(m - M);
        L += pm[2 * c + 1] * w;
        o += part[(row * nch + c) * HD + d] * w;
    }
    const float g = gate[row * HD + d];
    const float v = (o / L) * (1.0f / (1.0f + expf(-g)));
    ao[row * HD + d] = v;
    if (aq) gl_q8_store(v, row * HD + d, aq);
}

// ---- prefill attention (K-tiled online softmax + rocBLAS fp16/fp32) ----
__global__ void k_gl_q2h_scale(const float * __restrict__ q, __half * __restrict__ qh, int t0, int rows, int G, int g, int Hq, float scale) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= (int64_t) rows * HD) return;
    const int r = (int) (i / HD), d = (int) (i % HD), tk = t0 + r / G, j = r % G;
    qh[i] = __float2half(q[((int64_t) tk * Hq + g * G + j) * HD + d] * scale);
}

__global__ void k_gl_ml_init(float2 * __restrict__ ml, int rows) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < rows) ml[i] = make_float2(-INFINITY, 0.0f);
}

// single-pass register-held online softmax for a key tile [k0, k0 + nk), nk <= 2048 (8 elements/thread).
// F16S: S is fp16 (fp16 rocBLAS compute); SINGLE: only 1 tile covers all keys (no ml / tile_w traffic).
template <bool F16S, bool SINGLE>
__global__ void __launch_bounds__(256) k_gl_softmax_tile(const void * __restrict__ Sv, __half * __restrict__ P,
        float2 * __restrict__ ml, float2 * __restrict__ tile_w, int nk, int k0, int p0, int r_lo, int G, int swa) {
    __shared__ float red[4];
    const int r = blockIdx.x, t = threadIdx.x;
    const int r_abs = r_lo + r, tk = r_abs / G, p = p0 + tk;
    const int lo = swa > 0 ? max(0, p - swa + 1) : 0;
    const int a = max(0, lo - k0), b = min(nk, p - k0 + 1);
    __half * pr = P + (int64_t) r * nk;
    if (a >= b) {
        for (int k = t; k < nk; k += 256) pr[k] = __float2half(0.0f);
        if constexpr (!SINGLE) if (t == 0) tile_w[r] = make_float2(1.0f, 0.0f);
        return;
    }
    const __half * sh = F16S ? (const __half *) Sv + (int64_t) r * nk : nullptr;
    const float * sf = F16S ? nullptr : (const float *) Sv + (int64_t) r * nk;
    float sv[8];
    float mt = -INFINITY;
    int nj = 0;
    for (int k = t; k < nk; k += 256, ++nj) {
        const float x = (k >= a && k < b) ? (F16S ? __half2float(sh[k]) : sf[k]) : -INFINITY;
        sv[nj] = x;
        mt = fmaxf(mt, x);
    }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) mt = fmaxf(mt, __shfl_xor(mt, o, 64));
    if ((t & 63) == 0) red[t >> 6] = mt;
    __syncthreads();
    mt = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    __syncthreads();

    float mo = -INFINITY, lo_v = 0.0f, mn = mt;
    if constexpr (!SINGLE) {
        const float2 prev = ml[r_abs];
        mo = prev.x; lo_v = prev.y;
        mn = fmaxf(mo, mt);
    }
    float ev[8];
    float sum = 0.0f;
    for (int j = 0, k = t; j < nj; ++j, k += 256) {
        const float e = (k >= a && k < b) ? expf(sv[j] - mn) : 0.0f;
        ev[j] = e;
        sum += e;
    }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 64);
    if ((t & 63) == 0) red[t >> 6] = sum;
    __syncthreads();
    const float sum_tile = red[0] + red[1] + red[2] + red[3];
    const float inv = sum_tile > 0.0f ? 1.0f / sum_tile : 0.0f;
    for (int j = 0, k = t; j < nj; ++j, k += 256) pr[k] = __float2half(ev[j] * inv);
    if constexpr (!SINGLE) {
        if (t == 0) {
            const float corr = (mo == -INFINITY) ? 0.0f : expf(mo - mn);
            const float l_old_s = lo_v * corr;
            const float l_new = l_old_s + sum_tile;
            const float alpha = l_new > 0.0f ? l_old_s / l_new : 0.0f;
            const float beta  = l_new > 0.0f ? sum_tile / l_new : 0.0f;
            ml[r_abs] = make_float2(mn, l_new);
            tile_w[r] = make_float2(alpha, beta);
        }
    }
}

template <bool F16O>
__global__ void __launch_bounds__(HD) k_gl_acc_tile(const void * __restrict__ Ov, const float2 * __restrict__ tile_w,
        float * __restrict__ ao_acc, int r_lo) {
    const int r = blockIdx.x, d = threadIdx.x, r_abs = r_lo + r;
    const float2 ab = tile_w[r];
    const float ot = F16O ? __half2float(((const __half *) Ov)[(int64_t) r * HD + d])
                          : ((const float *) Ov)[(int64_t) r * HD + d];
    float * dst = ao_acc + (int64_t) r_abs * HD + d;
    if (ab.x == 0.0f) *dst = ab.y * ot;
    else *dst = (*dst) * ab.x + ab.y * ot;
}

template <bool F16O>
__global__ void k_gl_gate(const void * __restrict__ Ov, const float * __restrict__ gate, float * __restrict__ ao,
        int rows, int G, int g, int Hq) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= (int64_t) rows * HD) return;
    const int r = (int) (i / HD), d = (int) (i % HD), tk = r / G, j = r % G;
    const int64_t o = ((int64_t) tk * Hq + g * G + j) * HD + d;
    const float ov = F16O ? __half2float(((const __half *) Ov)[i]) : ((const float *) Ov)[i];
    ao[o] = ov * (1.0f / (1.0f + expf(-gate[o])));
}

// fused fp16 prefill gate: reads gate from concatenated fp16 qkvg (stride fg_stride, offset gate_off), writes fp16 ao_h
template <bool F16O>
__global__ void k_gl_gate_h(const void * __restrict__ Ov, const __half * __restrict__ fg, int64_t fg_stride, int64_t gate_off,
        __half * __restrict__ ao_h, int rows, int G, int g, int Hq) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= (int64_t) rows * HD) return;
    const int r = (int) (i / HD), d = (int) (i % HD), tk = r / G, j = r % G;
    const int64_t h_off = (int64_t) (g * G + j) * HD + d;
    const float gv = __half2float(fg[(int64_t) tk * fg_stride + gate_off + h_off]);
    const float ov = F16O ? __half2float(((const __half *) Ov)[i]) : ((const float *) Ov)[i];
    ao_h[(int64_t) tk * Hq * HD + h_off] = __float2half(ov * (1.0f / (1.0f + expf(-gv))));
}

// fused prefill fp16 SwiGLU: reads concatenated fp16 [gate | up] ([nt][2 * F]), writes fp16 [nt][F]
__global__ void __launch_bounds__(256) k_gl_silu_mul_h(const __half * __restrict__ gu, __half * __restrict__ y, int F) {
    const int j = blockIdx.x * 256 + threadIdx.x;
    if (j >= F) return;
    const int tk = blockIdx.y;
    const float g = __half2float(gu[(int64_t) tk * 2 * F + j]);
    const float u = __half2float(gu[(int64_t) tk * 2 * F + F + j]);
    y[(int64_t) tk * F + j] = __float2half((g / (1.0f + expf(-g))) * u);
}

__global__ void k_gl_silu_mul(const float * __restrict__ g, const float * __restrict__ u, float * __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = (g[i] / (1.0f + expf(-g[i]))) * u[i];
}
// the fused GLU's epilogue (mv_row.inc GATE: a *= g / (1 + __expf(-g))): forward_n's separate gate / up, when decode fuses them
__global__ void k_gl_silu_mul_glu(const float * __restrict__ g, const float * __restrict__ u, float * __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float a = u[i]; const float gg = g[i]; a *= gg / (1.0f + __expf(-gg)); y[i] = a; }
}

// the two above with the q8_1 of the product as the output instead (n % 32 == 0; blocks of 256: whole 32-groups)
template <bool GLU>
__global__ void k_gl_silu_q8(const float * __restrict__ g, const float * __restrict__ u, gl_q8_1 * __restrict__ yq, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a;
    if (GLU) { a = u[i]; const float gg = g[i]; a *= gg / (1.0f + __expf(-gg)); }
    else a = (g[i] / (1.0f + expf(-g[i]))) * u[i];
    gl_q8_store(a, i, yq);
}

// logits * logit_scale, then cap * tanh(. / cap) (ggml_scale, ggml_scale, ggml_tanh, ggml_scale)
__global__ void k_gl_softcap(float * __restrict__ x, int64_t n, float ls, float cap) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    float v = x[i] * ls;
    if (cap > 0.0f) { v = v * (1.0f / cap); v = tanhf(v); v = v * cap; }
    x[i] = v;
}

// the largest value of each row (lowest id among equal ones)
__global__ void __launch_bounds__(1024) k_gl_argmax(const float * __restrict__ x, int64_t V, int * __restrict__ out) {
    __shared__ float bv[16];
    __shared__ int bi[16];
    const float * r = x + (int64_t) blockIdx.x * V;
    float m = -INFINITY;
    int id = INT_MAX;
    for (int64_t i = threadIdx.x; i < V; i += 1024) { const float v = r[i]; if (v > m) { m = v; id = (int) i; } }
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) {
        const float m2 = __shfl_xor(m, o, 64);
        const int i2 = __shfl_xor(id, o, 64);
        if (m2 > m || (m2 == m && i2 < id)) { m = m2; id = i2; }
    }
    if ((threadIdx.x & 63) == 0) { bv[threadIdx.x / 64] = m; bi[threadIdx.x / 64] = id; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < 16; ++w) if (bv[w] > m || (bv[w] == m && bi[w] < id)) { m = bv[w]; id = bi[w]; }
        out[blockIdx.x] = id;
    }
}

// batched two-pass GPU top-K (K <= 64, ties: lower id, NaN ignored): grid (nb, nrows), 1024 threads x P values
template <int P>
__global__ void __launch_bounds__(1024) k_gl_topk(const float * __restrict__ x, const int * __restrict__ xi,
        int64_t xstride, int n, int K, float * __restrict__ ov, int * __restrict__ oi, int64_t ostride) {
    __shared__ float rv[16]; __shared__ int ri[16]; __shared__ int win;
    const int t = threadIdx.x, row = blockIdx.y, base = blockIdx.x * 1024 * P;
    const float * xr = x + (int64_t) row * xstride;
    const int * xir = xi ? xi + (int64_t) row * xstride : nullptr;
    float * ovr = ov + (int64_t) row * ostride + (int64_t) blockIdx.x * K;
    int * oir = oi + (int64_t) row * ostride + (int64_t) blockIdx.x * K;
    float v[P]; int id[P];
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const int i = base + p * 1024 + t;
        const float xv = i < n ? xr[i] : -INFINITY;
        v[p] = (xv == xv) ? xv : -INFINITY;
        id[p] = i < n ? (xir ? xir[i] : i) : 0x7fffffff;
    }
    for (int k = 0; k < K; ++k) {
        float bv = v[0]; int bi = id[0];
#pragma unroll
        for (int p = 1; p < P; ++p) if (v[p] > bv || (v[p] == bv && id[p] < bi)) { bv = v[p]; bi = id[p]; }
#pragma unroll
        for (int o = 32; o > 0; o >>= 1) {
            const float a = __shfl_xor(bv, o, 64); const int ai = __shfl_xor(bi, o, 64);
            if (a > bv || (a == bv && ai < bi)) { bv = a; bi = ai; }
        }
        if ((t & 63) == 0) { rv[t >> 6] = bv; ri[t >> 6] = bi; }
        __syncthreads();
        if (t < 64) {
            bv = t < 16 ? rv[t] : -INFINITY; bi = t < 16 ? ri[t] : 0x7fffffff;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                const float a = __shfl_xor(bv, o, 64); const int ai = __shfl_xor(bi, o, 64);
                if (a > bv || (a == bv && ai < bi)) { bv = a; bi = ai; }
            }
            if (t == 0) { ovr[k] = bv; oir[k] = bi; win = bi; }
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < P; ++p) if (id[p] == win) v[p] = -INFINITY;
        __syncthreads();
    }
}

// k_gl_w4 (Q4_K matvecs of 1 .. 16 columns, the weights read once) is in gl_w4.{h,hip}, shared with dflash2.hip

int env_int(const char * n, int d) { const char * v = getenv(n); return v && *v ? atoi(v) : d; }

} // namespace

#include "tsplit.inc"
#include "pipeline.inc"

// ------------------------------------------------------------------ construction

Glimmer::Glimmer(const GGUFFile & f, const GlimmerConfig & c, const GlimmerOptions & o) : Glimmer(f, c, o, nullptr) {}

Glimmer::Glimmer(const GGUFFile & f, const GlimmerConfig & c0, const GlimmerOptions & o, const RankArg * peer_of)
    : f_(f), c0_(c0), c_(c0), o_(o) {
    const bool use_v4 = env_int("G9_GL_V4", 1) != 0;
    w4min_ = env_int("G9_GL_W4", use_v4 ? 1 : 2);
    vgemm_ = env_int("G9_GL_VERIFY_GEMM", 0);
    attn_bk_ = std::max(256, std::min(2048, (env_int("G9_GL_ATTN_BK", 1024) + 255) & ~255));
    attn_f16_ = env_int("G9_GL_ATTN_F16", 1) != 0;
    pf_f16_ = env_int("G9_GL_PF_F16", 1) != 0;
    attn_dec_f16_ = env_int("G9_GL_ATTN_F16_DEC", 1) != 0;
    const char * tse = getenv("G9_TSPLIT");
    int b = -1;
    if (peer_of) {
        comm_ = peer_of->comm; rank_ = peer_of->rank; dev_ = peer_of->dev;
        if (peer_of->hi >= 0) { lo_ = peer_of->lo; hi_ = peer_of->hi; part_ly_ = true; }
        G9_CK(hipSetDevice(dev_));
    } else if (tse && *tse) {
        int a = -1, nd = 0;
        G9_CK(hipGetDeviceCount(&nd));
        if (sscanf(tse, "%d,%d", &a, &b) != 2 || a < 0 || b < 0 || a >= nd || b >= nd)
            throw std::runtime_error("G9_TSPLIT=a,b (two visible cards; a,a: both halves on one card, for testing)");
        if (const char * sp = getenv("G9_SPLIT"); sp && *sp) throw std::runtime_error("G9_TSPLIT and G9_SPLIT exclude each other");
        if (const char * rs = getenv("G9_RSPLIT"); rs && *rs) throw std::runtime_error("glimmer: no row split (G9_RSPLIT); use G9_TSPLIT");
        ts_ = std::make_unique<GlTsGroup>(a, b);
        comm_ = &ts_->comm; rank_ = 0; dev_ = a;
        G9_CK(hipSetDevice(a));
        fprintf(stderr, "g9: glimmer tensor split: half of every layer on card %d and half on card %d\n", a, b);
        if (const char * e = getenv("G9_GL_W4"); e || getenv("G9_GL_VERIFY_GEMM"))
            fprintf(stderr, "g9: glimmer: G9_GL_W4=%d G9_GL_VERIFY_GEMM=%d\n", env_int("G9_GL_W4", 2), env_int("G9_GL_VERIFY_GEMM", 0));
    } else
        G9_CK(hipGetDevice(&dev_));
    if (comm_) c_ = glimmer_ts_config(c0);
    const GlimmerConfig & c = c_;
    if (!part_ly_) hi_ = c.n_layer;
    if (o_.n_ctx < 1 || o_.n_ctx > c.n_ctx_train) throw std::runtime_error("glimmer: n_ctx " + std::to_string(o_.n_ctx) + " (1 .. " +
                                                                           std::to_string(c.n_ctx_train) + ")");
    // rank 1's half loads on the worker thread while rank 0 loads here
    if (ts_) {
        ts_->worker = std::make_unique<GlTsWorker>(b);
        GlTsGroup * g = ts_.get();
        const RankArg arg{comm_, 1, b};
        g->worker->post([g, &f, c0, o, arg] { g->peer.reset(new Glimmer(f, c0, o, &arg)); });
    }
    if (peer_of && peer_of->st) { st_ = peer_of->st; own_st_ = false; }
    else G9_CK(hipStreamCreateWithFlags(&st_, hipStreamNonBlocking));
    emb_ = &f.at("token_embd.weight");
    const bool tied = f.find("output.weight") == nullptr;
    const int rk = comm_ ? rank_ : -1;
    std::function<TensorSlice(const TensorInfo &)> cut;
    if (comm_) cut = [&](const TensorInfo & t) { return glimmer_ts_slice(c0, t); };
    std::function<V4Layout(const TensorInfo &)> lfn;
    if (use_v4) {
        // v4 layout for all Q4_K matrices: same VRAM bytes as ROW, 100% coalesced loads in k_gl_w4 and k_dq_q4kv4
        lfn = [](const TensorInfo & t) {
            if (t.type == GGML_TYPE_Q4_K && t.ne[2] * t.ne[3] == 1 && t.ne[0] % 256 == 0)
                return v4_layout(t.type, t.ne[0], t.ne[1], 1);
            return weight_layout(t);
        };
    }
    w_.load(f, glimmer_is_mat, [&](const TensorInfo & t) { return glimmer_skip(t, rk, tied) || pipe_skip(t); }, true, cut, comm_ ? rank_ : 0, {}, lfn);
    const bool has_lm = rank_ == 0 && !part_ly_;   // not a pipeline stage's other half
    if (has_lm) lm_ = &w_.mat(tied ? "token_embd.weight" : "output.weight");

    pm_ = std::max(NMAX + 1, env_int("G9_PCHUNK", o.prefill_chunk));
    pf_min_ = env_int("G9_PF_MIN", NMAX + 1);
    nb_ = std::max(nb_, std::min(BMAX, o.n_batch));
    if (part_ly_) nb_ = NMAX;   // a pipeline stage's other half runs prefill chunks only
    T_ = std::max(pm_, nb_);
    const int E = c.n_embd, F = c.n_ff, Hq = c.n_head, Hkv = c.n_head_kv;
    kvrow_ = (int64_t) Hkv * HD;
    // KV: global layers n_ctx rows; sliding-window layers a ring of window + a pass (never more than n_ctx)
    W_ = std::min(o_.n_ctx, c.n_swa - 1 + T_);
    if (o_.n_slots < 1 || o_.n_slots > 64) throw std::runtime_error("glimmer: n_slots " + std::to_string(o_.n_slots) + " (1 .. 64)");
    seqs_.resize(o_.n_slots);
    alloc_kv(kc_, vc_);
    for (int s = 1; s < o_.n_slots; ++s) alloc_kv(seqs_[s].kc, seqs_[s].vc);
    const size_t T = T_;
    for (auto & x : xres_) x.alloc(T * E * 4);
    xn_.alloc(T * E * 4); t_.alloc(T * E * 4);
    q8_.alloc(T * q8_bytes(std::max({(int64_t) E, (int64_t) F, (int64_t) Hq * HD})));
    q_.alloc(T * Hq * HD * 4); g_.alloc(T * Hq * HD * 4); ao_.alloc(T * Hq * HD * 4);
    k_.alloc(T * Hkv * HD * 4); v_.alloc(T * Hkv * HD * 4);
    fg_.alloc(T * F * 4); fu_.alloc(T * F * 4);
    if (has_lm) logits_.alloc((size_t) nb_ * c.n_vocab * 4);
    nchmax_ = env_int("G9_GL_NCH", comm_ ? 256 : 128);
    part_.alloc((size_t) nb_ * Hq * nchmax_ * (HD + 2) * 4);
    att_budget_ = (size_t) env_int("G9_GL_ATTN_MB", 256) << 20;
    G9_CK(hipHostMalloc((void **) &pin_, T * E * 4, hipHostMallocDefault));
    G9_CK(hipEventCreateWithFlags(&pin_ev_, hipEventDisableTiming));
    G9_CK(hipEventRecord(pin_ev_, st_));
    amax_.alloc(nb_ * 4);
    if (has_lm) {
        lmq8_.alloc((size_t) NMAX * q8_bytes(c0_.n_embd)); lmq8_rows_ = NMAX;   // lm_head_raw (drafter blocks <= 16 rows)
        tk_nb_ = (c0_.n_vocab + 4095) / 4096;
        const size_t tks = (size_t) NMAX * (size_t) (tk_nb_ + 1) * 64 * 4;
        tkv_.alloc(tks); tki_.alloc(tks);
        G9_CK(hipHostMalloc((void **) &tkv_h_, (size_t) NMAX * 64 * 4, hipHostMallocDefault));
        G9_CK(hipHostMalloc((void **) &tki_h_, (size_t) NMAX * 64 * 4, hipHostMallocDefault));
    }
    G9_CK(hipHostMalloc((void **) &amax_h_, nb_ * 4, hipHostMallocDefault));
    {   // forward_multi's tables: the columns' (written by each pass) and every sequence's K / V of every layer (now, for good)
        cols_.alloc(BMAX * sizeof(GlCol));
        kvt_.alloc((size_t) c.n_layer * o_.n_slots * sizeof(GlKv));
        for (int il = 0; il < c.n_layer; ++il)
            for (int sq = 0; sq < o_.n_slots; ++sq) {
                const std::vector<DevBuf> & kq = sq == 0 ? kc_ : seqs_[sq].kc, & vq = sq == 0 ? vc_ : seqs_[sq].vc;
                k_gl_kvt<<<1, 1, 0, st_>>>(kvt_.as<GlKv>() + (size_t) il * o_.n_slots + sq, kq[il].as<__half>(), vq[il].as<__half>());
            }
    }
    {   // k_gl_w4's activation records at the widest K and launch (gl_w4_mv grows them past that; a grow syncs the device)
        const int64_t kmax = std::max({(int64_t) E, (int64_t) F, (int64_t) Hq * HD});
        w4y_.alloc(gl_w4_rec_bytes(kmax, GLW4_NT));
        if (has_lm) lmw4y_.alloc(gl_w4_rec_bytes(c0_.n_embd, GLW4_NT));
    }
    gemm_ = std::make_unique<Gemm>(st_, env_int("G9_GL_GEMM_OWNQ", 1) != 0);   // dequantise on a hardware queue of its own
    rocblas_handle h = nullptr;
    GL_RB(rocblas_create_handle(&h));
    GL_RB(rocblas_set_stream(h, st_));
    GL_RB(rocblas_set_atomics_mode(h, rocblas_atomics_not_allowed));   // the same bits every run (and on both cards)
    blas_ = h;
    tap_of_.assign(c.n_layer, -1);
    all_w4_ = true;
    for (int il = lo_; il < hi_; ++il)
        for (const char * n : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight", "attn_output.weight", "ffn_gate.weight",
                               "ffn_up.weight", "ffn_down.weight"})
            all_w4_ = all_w4_ && gl_w4_ok(M(il, n));
    G9_CK(hipStreamSynchronize(st_));
    if (ts_) {
        std::exception_ptr e = ts_->worker->wait();
        if (e) std::rethrow_exception(e);
        G9_CK(hipSetDevice(dev_));
        pipe_min_ = std::max(0, env_int("G9_GL_PF_PIPE", 0));   // prompts from this many tokens are read as a pipeline (pipeline.inc)
    }
}

Glimmer::~Glimmer() {
    pipe_.reset();   // before the ranks its stages run on
    if (st_) (void) hipStreamSynchronize(st_);
    ts_.reset();   // rank 1 (its worker joined first)
    if (blas_) (void) rocblas_destroy_handle((rocblas_handle) blas_);
    gemm_.reset();
    if (pin_) (void) hipHostFree(pin_);
    if (amax_h_) (void) hipHostFree(amax_h_);
    if (tkv_h_) (void) hipHostFree(tkv_h_);
    if (tki_h_) (void) hipHostFree(tki_h_);
    if (pin_ev_) (void) hipEventDestroy(pin_ev_);
    if (st_ && own_st_) (void) hipStreamDestroy(st_);
}

// ------------------------------------------------------------------ tensor split plumbing

bool Glimmer::ts_fan() const { return ts_ && !ts_->inside; }

template <class F> auto Glimmer::ts_run(F f, int touch) {
    if (pipe_) pipe_gate(touch);
    GlTsGroup & g = *ts_;
    G9_CK(hipSetDevice(dev_));   // the caller may be a new thread
    struct Join {
        GlTsGroup & g;
        int uncaught = std::uncaught_exceptions();
        ~Join() {
            std::exception_ptr e = g.worker->wait();
            g.inside = false;
            if (e && std::uncaught_exceptions() == uncaught) {   // only rank 1 failed: the ranks differ now
                try { std::rethrow_exception(e); } catch (const std::exception & x) { fprintf(stderr, "g9: glimmer tensor split: card 2: %s\n", x.what()); }
                abort();
            }
            g.comm.check();
        }
    } join{g};
    g.inside = true;
    Glimmer * p = g.peer.get();
    g.worker->post([f, p] { f(*p); });
    return f(*this);
}

void Glimmer::ts_sum(float * x, size_t n) {
    if (psum_) { pipe_sum(x, n); return; }
    if (comm_) comm_->sum(rank_, x, n, st_);
}

void Glimmer::ts_sum_h(const void * x_in, float * out, size_t n) {
    if (comm_) comm_->sum_h(rank_, (const __half *) x_in, out, n, st_);
}

hipStream_t Glimmer::peer_stream() const { return ts_ ? ts_->peer->st_ : nullptr; }

// ------------------------------------------------------------------ state

void Glimmer::alloc_kv(std::vector<DevBuf> & kc, std::vector<DevBuf> & vc) {
    kc.resize(c_.n_layer); vc.resize(c_.n_layer);
    for (int il = 0; il < c_.n_layer; ++il) {
        const size_t rows = !has_layer(il) ? 0 : c_.is_swa[il] ? W_ : o_.n_ctx;
        kc[il].alloc(rows * kvrow_ * 2);
        vc[il].alloc(rows * kvrow_ * 2);
    }
}

// The current sequence's KV and counters are the members; the others wait in seqs_. Nothing is copied or synchronised: the
// kernels of the passes already queued hold their buffers' addresses, and those stay valid
void Glimmer::select(int slot) {
    if (slot == sel_) return;   // both ranks hold the same one
    if (slot < 0 || slot >= (int) seqs_.size()) throw std::runtime_error("glimmer: select slot " + std::to_string(slot) + " of " + std::to_string(seqs_.size()));
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.select(slot); }, 0); return; }
    Seq & out = seqs_[sel_], & in = seqs_[slot];
    out.kc.swap(kc_); out.vc.swap(vc_);
    out.n_past = n_past_; out.sbase = sbase_;
    kc_.swap(in.kc); vc_.swap(in.vc);
    n_past_ = in.n_past; sbase_ = in.sbase;
    last_n_ = 0; tap_n_ = 0; ring_ = 0;
    sel_ = slot;
}

void Glimmer::reset() {
    if (ts_fan()) { ts_run([](Glimmer & r) { r.reset(); }); return; }
    n_past_ = 0; last_n_ = 0; sbase_ = 0; ring_ = 0; tap_n_ = 0;
    G9_CK(hipStreamSynchronize(st_));
}

int Glimmer::min_rewind() const { return sbase_ > 0 ? sbase_ + c_.n_swa - 1 : 0; }

void Glimmer::set_n_past(int n) {
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.set_n_past(n); }); return; }
    if (n < 0 || n > o_.n_ctx) throw std::runtime_error("glimmer: set_n_past out of range");
    if (n > 0 && n < min_rewind())
        throw std::runtime_error("glimmer: cannot rewind to " + std::to_string(n) + " tokens: the sliding-window layers hold positions from " +
                                 std::to_string(sbase_) + " only (rewind to >= " + std::to_string(min_rewind()) + ", or reset and read again)");
    if (n == 0) { sbase_ = 0; ring_ = 0; }
    n_past_ = n; last_n_ = 0;
}

// the ring rows a pass of nt tokens at p0 needs and writes: its window is still held, the oldest rows go
void Glimmer::swa_ring(int p0, int nt) {
    if (!c_.n_swa_layers()) return;
    ring_ = swa_ring_of(p0, nt, sbase_);
}

int Glimmer::swa_ring_of(int p0, int nt, int & sbase) const {
    if (!c_.n_swa_layers()) return 0;
    if (p0 > 0 && sbase > 0 && p0 < sbase + c_.n_swa - 1) throw std::runtime_error("glimmer: position below the sliding window's rows");
    if (W_ >= o_.n_ctx) return 0;   // every position has its row
    if (std::min(p0, c_.n_swa - 1) + nt > W_) throw std::runtime_error("glimmer: pass longer than the sliding window's room");
    sbase = std::max(sbase, p0 + nt - W_);
    return (p0 + nt - 1) / W_ * W_;
}

std::vector<StateRegion> Glimmer::state_regions(int rank) const {
    if (pipe_) const_cast<Glimmer *>(this)->pipe_gate(-1);   // the rows a pipeline still owes
    if (rank == 1) {
        if (!ts_) return {};
        auto r = ts_->peer->state_regions(0);
        for (auto & x : r) x.s = ts_->peer->st_;
        return r;
    }
    std::vector<StateRegion> r;
    for (int il = 0; il < c_.n_layer; ++il)
        if (c_.is_swa[il]) { r.push_back({kc_[il].p, kc_[il].n}); r.push_back({vc_[il].p, vc_[il].n}); }
    return r;
}

std::vector<StateRegion> Glimmer::seq_regions(int rank, int n) const {
    if (pipe_) const_cast<Glimmer *>(this)->pipe_gate(-1);
    if (rank == 1) return ts_ ? ts_->peer->seq_regions(0, n) : std::vector<StateRegion>{};
    std::vector<StateRegion> r;
    for (int il = 0; il < c_.n_layer; ++il)
        if (!c_.is_swa[il]) for (const DevBuf * b : {&kc_[il], &vc_[il]}) r.push_back({b->p, (size_t) n * kvrow_ * 2});
    return r;
}

void Glimmer::set_restored(int n) {
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.set_restored(n); }); return; }
    if (n < 0 || n > o_.n_ctx) throw std::runtime_error("glimmer: set_restored out of range");
    sbase_ = W_ >= o_.n_ctx ? 0 : std::max(0, n - (c_.n_swa - 1));
    ring_ = 0;
    n_past_ = n; last_n_ = 0; tap_n_ = 0;
}

// ------------------------------------------------------------------ taps

void Glimmer::set_tap_layers(std::vector<int> layers) {
    if (ts_fan()) { ts_run([layers](Glimmer & r) { r.set_tap_layers(layers); }, 0); return; }
    if ((int) layers.size() > MAX_TAPS) throw std::runtime_error("glimmer: more than 8 tap layers");
    for (int il : layers) if (il < 0 || il >= c_.n_layer) throw std::runtime_error("glimmer: tap layer " + std::to_string(il) + " out of range");
    G9_CK(hipStreamSynchronize(st_));
    taps_ = std::move(layers);
    tap_of_.assign(c_.n_layer, -1);
    for (size_t j = 0; j < taps_.size(); ++j) {
        if (tap_of_[taps_[j]] >= 0) throw std::runtime_error("glimmer: a tap layer twice");
        tap_of_[taps_[j]] = (int) j;
    }
    tap_n_ = 0;
    if (rank_ == 0) tapb_.alloc(taps_.empty() ? 0 : (size_t) T_ * taps_.size() * c_.n_embd * 4);
}

const float * Glimmer::tap_buffer() const { return tapb_.as<float>(); }

void Glimmer::tap(int il, int nt) {
    if (!tap_on_ || rank_ != 0 || tap_of_[il] < 0) return;
    const size_t E = c_.n_embd, nj = taps_.size();
    G9_CK(hipMemcpy2DAsync(tapb_.as<float>() + (size_t) tap_of_[il] * E, nj * E * 4, xres_[cur_].as<float>(), E * 4, E * 4, nt,
                           hipMemcpyDeviceToDevice, st_));
}

// ------------------------------------------------------------------ the pass

const DevMat & Glimmer::M(int il, const char * n) const { return w_.mat("blk." + std::to_string(il) + "." + n); }
const float * Glimmer::V(int il, const char * n) const { return w_.vec("blk." + std::to_string(il) + "." + n); }

void Glimmer::embed_host(const int32_t * toks, int n, float * out) const {
    for (int i = 0; i < n; ++i) embed_row(f_, *emb_, toks[i], out + (size_t) i * c0_.n_embd);
}

void Glimmer::upload_rows(const float * rows, int nt) {
    const size_t bytes = (size_t) nt * c_.n_embd * 4;
    G9_CK(hipEventSynchronize(pin_ev_));   // the last upload from pin_ is done
    if (rows != pin_) memcpy(pin_, rows, bytes);
    G9_CK(hipMemcpyAsync(t_.p, pin_, bytes, hipMemcpyHostToDevice, st_));
    G9_CK(hipEventRecord(pin_ev_, st_));
}

void Glimmer::mv(const DevMat & W, const float * x, const void * xq, float * out, int nt) {
    const int64_t K = W.L.K;
    if (!W.quant()) { mv_f32(W, 0, x ? x : xn_.as<float>(), K, out, W.L.N, nt, st_); return; }
    if (!xq) { quantize_q8_1(x, q8_.p, K, nt, st_); xq = q8_.p; }
    if (use_w4(W, nt)) {
        const DevMat * w1 = &W;
        const int64_t os = W.L.N;
        gl_w4_mv(&w1, 1, xq, &out, &os, nt, st_, w4y_);
        return;
    }
    const int64_t ys = K / QK8;
    if (nt <= CMAX) { mv_q8(W, 0, xq, ys, out, W.L.N, nt, st_); return; }
    // past CMAX: launches of nearly equal width (each column's sums are those of one column)
    const int nl = (nt + CMAX - 1) / CMAX;
    for (int l = 0, r = 0; l < nl; ++l) {
        const int cw = (nt - r) / (nl - l);
        mv_q8(W, 0, (const gl_q8_1 *) xq + (size_t) r * ys, ys, out + (size_t) r * W.L.N, W.L.N, cw, st_);
        r += cw;
    }
}

int Glimmer::dec_nch(int nt, int p0, int swa) const {
    int nch = 1;
    for (int t = 0; t < nt; ++t) {
        const int p = p0 + t, lo = swa ? std::max(0, p - swa + 1) : 0, R = p + 1 - lo;
        nch = std::max(nch, (R + gl_ch(R, nchmax_) - 1) / gl_ch(R, nchmax_));
    }
    return nch;
}

void Glimmer::attn_dec(int il, int nt, int p0) {
    const GlimmerConfig & c = c_;
    const int swa = c.is_swa[il] ? c.n_swa : 0, base = swa ? ring_ : 0, G = c.n_head / c.n_head_kv;
    const int nch = multi_ ? mnch_[swa ? 1 : 0] : dec_nch(nt, p0, swa);
    const GlCol * cols = cols_.as<GlCol>();
    const GlKv * kvt = kvt_.as<GlKv>() + (size_t) il * seqs_.size();
    const dim3 grid(nt, nch, c.n_head_kv);
    const __half * K = kc_[il].as<__half>(), * Vv = vc_[il].as<__half>();
    float * part = part_.as<float>();
    auto launch_dec = [&](auto f16_tag) {
        constexpr bool F16 = decltype(f16_tag)::value;
        if (multi_) {   // the table kernels: position, ring wrap, K and V a column
            switch (G) {
                case 16: k_gl_attn<16, F16, true><<<grid, 256, 0, st_>>>(q_.as<float>(), K, Vv, part, p0, base, W_, swa, kvrow_, c.n_head, nchmax_, c.attn_scale, cols, kvt); break;
                case 8:  k_gl_attn<8,  F16, true><<<grid, 256, 0, st_>>>(q_.as<float>(), K, Vv, part, p0, base, W_, swa, kvrow_, c.n_head, nchmax_, c.attn_scale, cols, kvt); break;
                case 4:  k_gl_attn<4,  F16, true><<<grid, 256, 0, st_>>>(q_.as<float>(), K, Vv, part, p0, base, W_, swa, kvrow_, c.n_head, nchmax_, c.attn_scale, cols, kvt); break;
                case 2:  k_gl_attn<2,  F16, true><<<grid, 256, 0, st_>>>(q_.as<float>(), K, Vv, part, p0, base, W_, swa, kvrow_, c.n_head, nchmax_, c.attn_scale, cols, kvt); break;
                default: throw std::runtime_error("glimmer: " + std::to_string(G) + " q heads a kv head (2, 4, 8 or 16)");
            }
            return;
        }
        switch (G) {
            case 16: k_gl_attn<16, F16><<<grid, 256, 0, st_>>>(q_.as<float>(), K, Vv, part, p0, base, W_, swa, kvrow_, c.n_head, nchmax_, c.attn_scale, cols, kvt); break;
            case 8:  k_gl_attn<8,  F16><<<grid, 256, 0, st_>>>(q_.as<float>(), K, Vv, part, p0, base, W_, swa, kvrow_, c.n_head, nchmax_, c.attn_scale, cols, kvt); break;
            case 4:  k_gl_attn<4,  F16><<<grid, 256, 0, st_>>>(q_.as<float>(), K, Vv, part, p0, base, W_, swa, kvrow_, c.n_head, nchmax_, c.attn_scale, cols, kvt); break;
            case 2:  k_gl_attn<2,  F16><<<grid, 256, 0, st_>>>(q_.as<float>(), K, Vv, part, p0, base, W_, swa, kvrow_, c.n_head, nchmax_, c.attn_scale, cols, kvt); break;
            default: throw std::runtime_error("glimmer: " + std::to_string(G) + " q heads a kv head (2, 4, 8 or 16)");
        }
    };
    if (attn_dec_f16_) launch_dec(std::true_type{});
    else               launch_dec(std::false_type{});
    k_gl_comb<<<dim3(c.n_head, nt), HD, 0, st_>>>(part, g_.as<float>(), ao_.as<float>(), nch, c.n_head, nt, (gl_q8_1 *) q8_.p);
}

static void grow(DevBuf & b, size_t n) { if (b.n < n) b.alloc(n); }

// K-tiled online-softmax prefill attention: reads each K/V row ONCE across all nt query tokens (regardless of context
// length) and runs QK^T and PV in fp16 compute (rocblas_datatype_f16_r) when attn_f16_ is set.
void Glimmer::attn_pf_h(int il, int nt, int p0, const void * q_scaled, const void * fg_gate, int64_t fg_stride,
                        int64_t gate_off, void * ao_h) {
    const GlimmerConfig & c = c_;
    const int swa = c.is_swa[il] ? c.n_swa : 0, base = swa ? ring_ : 0, G = c.n_head / c.n_head_kv;
    const int klo_all = swa ? std::max(0, p0 - swa + 1) : 0, khi_all = p0 + nt;
    const int total_k = khi_all - klo_all;
    const int BK = attn_bk_;
    const bool f16 = attn_f16_;
    const int rows = G * nt;
    const int nk_cap = std::min(BK, total_k);
    grow(as_, (size_t) rows * nk_cap * (f16 ? 2 : 4));
    grow(ap_, (size_t) rows * nk_cap * 2);
    grow(ao2_, (size_t) rows * HD * (f16 ? 2 : 4));
    const int wrap = base > klo_all ? base : khi_all;   // the key whose row is 0 again: the GEMMs read consecutive rows, so no tile crosses it
    const bool single = total_k <= BK && wrap == khi_all;
    if (!single) {
        grow(ml_, (size_t) rows * 8);
        grow(tile_w_, (size_t) rows * 8);
        grow(ao_acc_, (size_t) rows * HD * 4);
    }
    rocblas_handle h = (rocblas_handle) blas_;
    const uint16_t h1 = 0x3C00, h0 = 0x0000;
    const float f1 = 1.0f, f0 = 0.0f;
    const void * pa = f16 ? (const void *) &h1 : &f1, * pb = f16 ? (const void *) &h0 : &f0;
    const rocblas_datatype dt_o = f16 ? rocblas_datatype_f16_r : rocblas_datatype_f32_r;
    const rocblas_datatype dt_c = f16 ? rocblas_datatype_f16_r : rocblas_datatype_f32_r;

    for (int g = 0; g < c.n_head_kv; ++g) {
        const __half * qg = q_scaled ? ((const __half *) q_scaled + (int64_t) g * rows * HD) : aq_.as<__half>();
        if (!q_scaled) {
            grow(aq_, (size_t) rows * HD * 2);
            qg = aq_.as<__half>();
            const int64_t nq = (int64_t) rows * HD;
            k_gl_q2h_scale<<<(unsigned) ((nq + 255) / 256), 256, 0, st_>>>(q_.as<float>(), aq_.as<__half>(), 0, rows, G, g, c.n_head, c.attn_scale);
        }
        if (!single) k_gl_ml_init<<<(rows + 255) / 256, 256, 0, st_>>>(ml_.as<float2>(), rows);
        for (int k0 = klo_all, k1; k0 < khi_all; k0 = k1) {
            k1 = std::min(k0 < wrap ? wrap : khi_all, k0 + BK);
            const int nk = k1 - k0;
            const int tk_lo = std::max(0, k0 - p0);
            const int tk_hi = swa ? std::min(nt, k1 + swa - 1 - p0) : nt;
            if (tk_lo >= tk_hi) continue;
            const int r_lo = G * tk_lo, nrows = G * (tk_hi - tk_lo);
            const __half * kp = kc_[il].as<__half>() + (int64_t) gl_row(k0, base, W_) * kvrow_ + (int64_t) g * HD;
            const __half * vp = vc_[il].as<__half>() + (int64_t) gl_row(k0, base, W_) * kvrow_ + (int64_t) g * HD;
            // S[r][key] = K(key, :) . Q_scaled(r, :)
            GL_RB(rocblas_gemm_ex(h, rocblas_operation_transpose, rocblas_operation_none, nk, nrows, HD, pa,
                kp, rocblas_datatype_f16_r, (rocblas_int) kvrow_, qg + (int64_t) r_lo * HD, rocblas_datatype_f16_r, HD,
                pb, as_.p, dt_o, nk, as_.p, dt_o, nk, dt_c, rocblas_gemm_algo_standard, 0, 0));
            if (single) {
                if (f16) k_gl_softmax_tile<true,  true><<<nrows, 256, 0, st_>>>(as_.p, ap_.as<__half>(), nullptr, nullptr, nk, k0, p0, r_lo, G, swa);
                else     k_gl_softmax_tile<false, true><<<nrows, 256, 0, st_>>>(as_.p, ap_.as<__half>(), nullptr, nullptr, nk, k0, p0, r_lo, G, swa);
            } else {
                if (f16) k_gl_softmax_tile<true,  false><<<nrows, 256, 0, st_>>>(as_.p, ap_.as<__half>(), ml_.as<float2>(), tile_w_.as<float2>(), nk, k0, p0, r_lo, G, swa);
                else     k_gl_softmax_tile<false, false><<<nrows, 256, 0, st_>>>(as_.p, ap_.as<__half>(), ml_.as<float2>(), tile_w_.as<float2>(), nk, k0, p0, r_lo, G, swa);
            }
            // O_tile[r][d] = sum_key V(key, d) P(r, key). On gfx900, rocBLAS PV NN hits a 3.1 TF fallback at nk >= 512;
            // transposing P into dead S buffer (as_) and running PV NT hits ~15 TF (4.7x faster, zero extra VRAM).
            static const bool pv_nt_on = env_int("G9_GEMM_BTRANS", 1) != 0;
            if (f16 && pv_nt_on && nrows >= 256 && nk >= 512) {
                h_trans(ap_.p, as_.p, nrows, nk, st_);
                GL_RB(rocblas_gemm_ex(h, rocblas_operation_none, rocblas_operation_transpose, HD, nrows, nk, pa,
                    vp, rocblas_datatype_f16_r, (rocblas_int) kvrow_, as_.p, rocblas_datatype_f16_r, nrows,
                    pb, ao2_.p, dt_o, HD, ao2_.p, dt_o, HD, dt_c, rocblas_gemm_algo_standard, 0, 0));
            } else {
                GL_RB(rocblas_gemm_ex(h, rocblas_operation_none, rocblas_operation_none, HD, nrows, nk, pa,
                    vp, rocblas_datatype_f16_r, (rocblas_int) kvrow_, ap_.p, rocblas_datatype_f16_r, nk,
                    pb, ao2_.p, dt_o, HD, ao2_.p, dt_o, HD, dt_c, rocblas_gemm_algo_standard, 0, 0));
            }
            if (!single) {
                if (f16) k_gl_acc_tile<true><<<nrows, HD, 0, st_>>>(ao2_.p, tile_w_.as<float2>(), ao_acc_.as<float>(), r_lo);
                else     k_gl_acc_tile<false><<<nrows, HD, 0, st_>>>(ao2_.p, tile_w_.as<float2>(), ao_acc_.as<float>(), r_lo);
            }
        }
        const int64_t nq = (int64_t) rows * HD;
        const void * O_src = single ? ao2_.p : ao_acc_.p;
        const bool o_f16 = single && f16;
        if (ao_h) {
            if (o_f16) k_gl_gate_h<true><<<(unsigned) ((nq + 255) / 256), 256, 0, st_>>>(O_src, (const __half *) fg_gate, fg_stride, gate_off, (__half *) ao_h, rows, G, g, c.n_head);
            else       k_gl_gate_h<false><<<(unsigned) ((nq + 255) / 256), 256, 0, st_>>>(O_src, (const __half *) fg_gate, fg_stride, gate_off, (__half *) ao_h, rows, G, g, c.n_head);
        } else {
            if (o_f16) k_gl_gate<true><<<(unsigned) ((nq + 255) / 256), 256, 0, st_>>>(O_src, g_.as<float>(), ao_.as<float>(), rows, G, g, c.n_head);
            else       k_gl_gate<false><<<(unsigned) ((nq + 255) / 256), 256, 0, st_>>>(O_src, g_.as<float>(), ao_.as<float>(), rows, G, g, c.n_head);
        }
    }
}

void Glimmer::attn_pf(int il, int nt, int p0) {
    attn_pf_h(il, nt, p0, nullptr, nullptr, 0, 0, nullptr);
}

void Glimmer::layer(int il, int nt, int p0, bool gemm, bool pf_f16) {
    const GlimmerConfig & c = c_;
    const int E = c.n_embd, F = c.n_ff, Hq = c.n_head, Hkv = c.n_head_kv;
    const bool swa = c.is_swa[il];
    const float ts = powf(swa ? c.rope_base_swa : c.rope_base, -2.0f / HD);
    const bool last = il + 1 == c.n_layer;
    tap(il, nt);
    const DevMat & Wq = M(il, "attn_q.weight"), & Wk = M(il, "attn_k.weight"), & Wv = M(il, "attn_v.weight"), & Wg = M(il, "attn_gate.weight");
    const DevMat & Wo = M(il, "attn_output.weight");
    const DevMat & Wfg = M(il, "ffn_gate.weight"), & Wfu = M(il, "ffn_up.weight"), & Wfd = M(il, "ffn_down.weight");

    if (pf_f16) {
        // ---- fused fp16 prefill path: zero k_f2h4 / k_h2f4, zero wasted q8_, fp16 P2P all-reduce
        const DevMat * W4[4] = {&Wq, &Wk, &Wv, &Wg};
        gemm_->run_multi_h(W4, 4, xn_.p, fg_.p, nt);
        const int64_t nq = (int64_t) Hq * HD, nk = (int64_t) Hkv * HD, ntot = 2 * nq + 2 * nk;
        k_gl_qk_h<<<dim3(Hq + Hkv, nt), HD, 0, st_>>>(fg_.as<__half>(), ntot, V(il, "attn_q_norm.weight"),
            V(il, "attn_k_norm.weight"), q_.as<__half>(), kc_[il].as<__half>(), vc_[il].as<__half>(),
            nt, Hq, Hkv, c.eps, p0, swa ? ring_ : 0, W_, swa ? 1 : 0, ts, c.attn_scale, kvrow_);
        attn_pf_h(il, nt, p0, q_.p, fg_.p, ntot, nq + 2 * nk, ao_.p);
        gemm_->run_h(Wo, ao_.p, fg_.p, nt);
        if (comm_) {
            ts_sum_h(fg_.p, t_.as<float>(), (size_t) nt * E);
            launch_mix<1, false, true, false>(nt, E, xres_[cur_].as<float>(), t_.p, V(il, "post_attention_norm.weight"), c.post_eps,
                xres_[cur_ ^ 1].as<float>(), V(il, "ffn_norm.weight"), c.eps, xn_.p, nullptr, st_);
        } else {
            launch_mix<1, true, true, false>(nt, E, xres_[cur_].as<float>(), fg_.p, V(il, "post_attention_norm.weight"), c.post_eps,
                xres_[cur_ ^ 1].as<float>(), V(il, "ffn_norm.weight"), c.eps, xn_.p, nullptr, st_);
        }
        cur_ ^= 1;
        // ---- FFN
        const DevMat * W2[2] = {&Wfg, &Wfu};
        gemm_->run_multi_h(W2, 2, xn_.p, fg_.p, nt);
        k_gl_silu_mul_h<<<dim3((F + 255) / 256, nt), 256, 0, st_>>>(fg_.as<__half>(), fu_.as<__half>(), F);
        gemm_->run_h(Wfd, fu_.p, fg_.p, nt);
        const float * wn_next = last ? w_.vec("output_norm.weight") : V(il + 1, "attn_norm.weight");
        if (comm_) {
            ts_sum_h(fg_.p, t_.as<float>(), (size_t) nt * E);
            if (last)
                launch_mix<1, false, false, true>(nt, E, xres_[cur_].as<float>(), t_.p, V(il, "post_ffw_norm.weight"), c.post_eps,
                    xres_[cur_ ^ 1].as<float>(), wn_next, c.eps, xn_.p, (gl_q8_1 *) q8_.p, st_);
            else
                launch_mix<1, false, true, false>(nt, E, xres_[cur_].as<float>(), t_.p, V(il, "post_ffw_norm.weight"), c.post_eps,
                    xres_[cur_ ^ 1].as<float>(), wn_next, c.eps, xn_.p, nullptr, st_);
        } else {
            if (last)
                launch_mix<1, true, false, true>(nt, E, xres_[cur_].as<float>(), fg_.p, V(il, "post_ffw_norm.weight"), c.post_eps,
                    xres_[cur_ ^ 1].as<float>(), wn_next, c.eps, xn_.p, (gl_q8_1 *) q8_.p, st_);
            else
                launch_mix<1, true, true, false>(nt, E, xres_[cur_].as<float>(), fg_.p, V(il, "post_ffw_norm.weight"), c.post_eps,
                    xres_[cur_ ^ 1].as<float>(), wn_next, c.eps, xn_.p, nullptr, st_);
        }
        cur_ ^= 1;
        return;
    }

    // ---- attention on xn_ (= rms(x) * attn_norm, q8_ its q8_1)
    if (gemm) {
        const DevMat * W[4] = {&Wq, &Wk, &Wv, &Wg};
        float * out[4] = {q_.as<float>(), k_.as<float>(), v_.as<float>(), g_.as<float>()};
        gemm_->run_multi(W, 4, xn_.as<float>(), E, out, nt);
    } else if (use_w4(Wq, nt) && gl_w4_ok(Wk) && gl_w4_ok(Wv) && gl_w4_ok(Wg) && Wk.L.K == Wq.L.K && Wv.L.K == Wq.L.K && Wg.L.K == Wq.L.K) {
        const DevMat * W[4] = {&Wq, &Wk, &Wv, &Wg};   // one launch: the four read the same activations
        float * out[4] = {q_.as<float>(), k_.as<float>(), v_.as<float>(), g_.as<float>()};
        const int64_t os[4] = {Wq.L.N, Wk.L.N, Wv.L.N, Wg.L.N};
        gl_w4_mv(W, 4, q8_.p, out, os, nt, st_, w4y_);
    } else {
        // same numbers, one launch (or nothing run); not when mv() would take q / gate to k_gl_w4 (G9_GL_W4=1: decode = verify)
        if (!(nt == 1 && !use_w4(Wq, nt) && !use_w4(Wg, nt) && mv_q8_pair(Wq, q8_.p, q_.as<float>(), Wg, q8_.p, g_.as<float>(), st_))) {
            mv(Wq, nullptr, q8_.p, q_.as<float>(), nt);
            mv(Wg, nullptr, q8_.p, g_.as<float>(), nt);
        }
        mv(Wk, nullptr, q8_.p, k_.as<float>(), nt);
        mv(Wv, nullptr, q8_.p, v_.as<float>(), nt);
    }
    if (multi_)
        k_gl_qk<true><<<dim3(Hq + Hkv, nt), HD, 0, st_>>>(q_.as<float>(), k_.as<float>(), v_.as<float>(), V(il, "attn_q_norm.weight"),
            V(il, "attn_k_norm.weight"), nullptr, nullptr, Hq, Hkv, c.eps, 0, 0, W_, swa ? 1 : 0, ts, kvrow_,
            cols_.as<GlCol>(), kvt_.as<GlKv>() + (size_t) il * seqs_.size());
    else
        k_gl_qk<false><<<dim3(Hq + Hkv, nt), HD, 0, st_>>>(q_.as<float>(), k_.as<float>(), v_.as<float>(), V(il, "attn_q_norm.weight"),
            V(il, "attn_k_norm.weight"), kc_[il].as<__half>(), vc_[il].as<__half>(), Hq, Hkv, c.eps, p0, swa ? ring_ : 0, W_, swa ? 1 : 0, ts, kvrow_,
            nullptr, nullptr);
    const bool pf = gemm && nt > NMAX;
    if (pf) attn_pf(il, nt, p0);
    else attn_dec(il, nt, p0);   // also the q8_1 of ao_ into q8_
    if (gemm) gemm_->run(Wo, ao_.as<float>(), (int64_t) Hq * HD, t_.as<float>(), E, nt);
    else mv(Wo, ao_.as<float>(), Wo.quant() ? q8_.p : nullptr, t_.as<float>(), nt);
    ts_sum(t_.as<float>(), (size_t) nt * E);
    if (gemm)
        launch_mix<1, false, false, false>(nt, E, xres_[cur_].as<float>(), t_.p, V(il, "post_attention_norm.weight"), c.post_eps,
            xres_[cur_ ^ 1].as<float>(), V(il, "ffn_norm.weight"), c.eps, xn_.p, nullptr, st_);
    else
        launch_mix<1, false, false, true>(nt, E, xres_[cur_].as<float>(), t_.p, V(il, "post_attention_norm.weight"), c.post_eps,
            xres_[cur_ ^ 1].as<float>(), V(il, "ffn_norm.weight"), c.eps, xn_.p, (gl_q8_1 *) q8_.p, st_);
    cur_ ^= 1;
    // ---- FFN: down(silu(gate . xn) * (up . xn))
    static const bool glu_on = env_int("G9_NO_GLU", 0) == 0;
    const bool glu = glu_on && mv_q8_glu_ok(Wfu, Wfg);
    const int n = nt * F;
    if (gemm) {
        const DevMat * W[2] = {&Wfg, &Wfu};
        float * out[2] = {fg_.as<float>(), fu_.as<float>()};
        gemm_->run_multi(W, 2, xn_.as<float>(), E, out, nt);
        k_gl_silu_mul<<<(n + 255) / 256, 256, 0, st_>>>(fg_.as<float>(), fu_.as<float>(), fg_.as<float>(), n);
        gemm_->run(Wfd, fg_.as<float>(), F, t_.as<float>(), E, nt);
    } else {
        const bool w4gu = use_w4(Wfg, nt) && gl_w4_ok(Wfu) && Wfu.L.K == Wfg.L.K;
        if (nt == 1 && glu && !w4gu && mv_q8_glu(Wfu, Wfg, q8_.p, fg_.as<float>(), st_)) {   // decode: gate + up + SwiGLU in one kernel
            mv(Wfd, fg_.as<float>(), nullptr, t_.as<float>(), nt);
        } else {
            if (w4gu) {
                const DevMat * W[2] = {&Wfg, &Wfu};
                float * out[2] = {fg_.as<float>(), fu_.as<float>()};
                const int64_t os[2] = {Wfg.L.N, Wfu.L.N};
                gl_w4_mv(W, 2, q8_.p, out, os, nt, st_, w4y_);
            } else {
                mv(Wfg, nullptr, q8_.p, fg_.as<float>(), nt);
                mv(Wfu, nullptr, q8_.p, fu_.as<float>(), nt);
            }
            if (Wfd.quant() && n % 256 == 0) {   // the product straight to q8_1 (k_quantize_q8_1's numbers, one launch less)
                if (glu) k_gl_silu_q8<true><<<n / 256, 256, 0, st_>>>(fg_.as<float>(), fu_.as<float>(), (gl_q8_1 *) q8_.p, n);
                else k_gl_silu_q8<false><<<n / 256, 256, 0, st_>>>(fg_.as<float>(), fu_.as<float>(), (gl_q8_1 *) q8_.p, n);
                mv(Wfd, nullptr, q8_.p, t_.as<float>(), nt);
            } else {
                if (glu) k_gl_silu_mul_glu<<<(n + 255) / 256, 256, 0, st_>>>(fg_.as<float>(), fu_.as<float>(), fg_.as<float>(), n);
                else k_gl_silu_mul<<<(n + 255) / 256, 256, 0, st_>>>(fg_.as<float>(), fu_.as<float>(), fg_.as<float>(), n);
                mv(Wfd, fg_.as<float>(), nullptr, t_.as<float>(), nt);
            }
        }
    }
    ts_sum(t_.as<float>(), (size_t) nt * E);
    if (gemm && !last)
        launch_mix<1, false, false, false>(nt, E, xres_[cur_].as<float>(), t_.p, V(il, "post_ffw_norm.weight"), c.post_eps,
            xres_[cur_ ^ 1].as<float>(), V(il + 1, "attn_norm.weight"), c.eps, xn_.p, nullptr, st_);
    else
        launch_mix<1, false, false, true>(nt, E, xres_[cur_].as<float>(), t_.p, V(il, "post_ffw_norm.weight"), c.post_eps,
            xres_[cur_ ^ 1].as<float>(), last ? w_.vec("output_norm.weight") : V(il + 1, "attn_norm.weight"), c.eps, xn_.p,
            (gl_q8_1 *) q8_.p, st_);
    cur_ ^= 1;
}

// the final norm's output is in xn_ / q8_ (the last layer's mix used output_norm). lm 1: the last row's logits into row 0;
// lm 2: every row's (host: also copied out). Returns the last row's device logits.
const float * Glimmer::pass_head(int nt, int lm, float * host) {
    if (rank_ != 0 || lm == 0) return logits_.as<float>();
    const int64_t V = c_.n_vocab, ys = c_.n_embd / QK8;
    const gl_q8_1 * q8 = (const gl_q8_1 *) q8_.p;
    float * lg = logits_.as<float>();
    if (lm == 1) {
        mv(*lm_, nullptr, q8 + (size_t) (nt - 1) * ys, lg, 1);
        k_gl_softcap<<<(unsigned) ((V + 255) / 256), 256, 0, st_>>>(lg, V, c_.logit_scale, c_.softcap);
        return lg;
    }
    int m = 0;
    for (int r0 = 0; r0 < nt; r0 += NMAX) {
        m = std::min(NMAX, nt - r0);
        if (!host) lg = logits_.as<float>() + (size_t) r0 * V;   // every row stays (forward_multi: up to nb_ rows)
        mv(*lm_, nullptr, q8 + (size_t) r0 * ys, lg, m);
        k_gl_softcap<<<(unsigned) ((m * V + 255) / 256), 256, 0, st_>>>(lg, m * V, c_.logit_scale, c_.softcap);
        if (host) {
            G9_CK(hipMemcpyAsync(host + (size_t) r0 * V, lg, (size_t) m * V * 4, hipMemcpyDeviceToHost, st_));
            G9_CK(hipStreamSynchronize(st_));
        }
    }
    return lg + (size_t) (m - 1) * V;
}

const float * Glimmer::pass(const float * rows, int nt, int lm, float * host, bool mvp) {
    const GlimmerConfig & c = c_;
    if (nt < 1 || nt > T_) throw std::runtime_error("glimmer: pass of " + std::to_string(nt) + " tokens (1 .. " + std::to_string(T_) + ")");
    if (mvp && (nt > nb_ || lm > 1)) throw std::runtime_error("glimmer: matvec pass of " + std::to_string(nt) + " rows (1 .. " + std::to_string(nb_) + ")");
    const int p0 = n_past_;
    if (p0 + nt > o_.n_ctx) throw std::runtime_error("glimmer: context full (" + std::to_string(o_.n_ctx) + " tokens)");
    // prefill chunks; G9_GL_VERIFY_GEMM: verify too (attention stays attn_dec)
    const bool gemm = !mvp && (nt > NMAX || (vgemm_ > 0 && nt >= vgemm_));
    const bool pf_f16 = pf_f16_ && gemm && nt > NMAX && !Gemm::int8_path(M(0, "attn_q.weight")) &&
                        (int64_t) (c.n_head + c.n_head_kv) * HD <= c.n_ff && c.n_embd <= 2 * c.n_ff;
    if (gemm) gemm_->begin();
    swa_ring(p0, nt);
    upload_rows(rows, nt);
    // x = rms(embd) (no weight); xn = rms(x) * attn_norm of layer 0
    if (pf_f16)
        launch_mix<0, false, true, false>(nt, c.n_embd, t_.as<float>(), nullptr, nullptr, c.eps, xres_[cur_].as<float>(),
            V(0, "attn_norm.weight"), c.eps, xn_.p, nullptr, st_);
    else if (gemm)
        launch_mix<0, false, false, false>(nt, c.n_embd, t_.as<float>(), nullptr, nullptr, c.eps, xres_[cur_].as<float>(),
            V(0, "attn_norm.weight"), c.eps, xn_.p, nullptr, st_);
    else
        launch_mix<0, false, false, true>(nt, c.n_embd, t_.as<float>(), nullptr, nullptr, c.eps, xres_[cur_].as<float>(),
            V(0, "attn_norm.weight"), c.eps, xn_.p, (gl_q8_1 *) q8_.p, st_);
    for (int il = 0; il < c.n_layer; ++il) layer(il, nt, p0, gemm, pf_f16);
    if (tap_on_ && !taps_.empty() && rank_ == 0) {
        tap_n_ = nt; tap_p0_ = p0;
        if (on_tap) on_tap(tapb_.as<float>(), nt, p0);
    }
    return pass_head(nt, lm, host);
}

// ------------------------------------------------------------------ public passes

const float * Glimmer::decode(int32_t token) {
    if (ts_fan()) return ts_run([=](Glimmer & r) { return r.decode(token); });
    G9_CK(hipEventSynchronize(pin_ev_));
    embed_host(&token, 1, pin_);
    const float * lg = pass(pin_, 1, 1, nullptr);
    ++n_past_; last_n_ = 0;
    return lg;
}

const float * Glimmer::step_embd(const float * embd) {
    if (ts_fan()) return ts_run([=](Glimmer & r) { return r.step_embd(embd); });
    const float * lg = pass(embd, 1, 1, nullptr);
    ++n_past_; last_n_ = 0;
    return lg;
}

void Glimmer::forward_n(const int32_t * toks, int n) {
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.forward_n(toks, n); }); return; }
    if (n < 1 || n > NMAX) throw std::runtime_error("glimmer: forward_n of 1 .. 24 tokens");
    G9_CK(hipEventSynchronize(pin_ev_));
    embed_host(toks, n, pin_);
    pass(pin_, n, 2, nullptr);
    last_n_ = n;
}

void Glimmer::forward_n_embd(const float * rows, int n) {
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.forward_n_embd(rows, n); }); return; }
    if (n < 1 || n > NMAX) throw std::runtime_error("glimmer: forward_n of 1 .. 24 rows");
    pass(rows, n, 2, nullptr);
    last_n_ = n;
}

void Glimmer::commit(int a) {
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.commit(a); }); return; }
    if (a < 0 || a > last_n_) throw std::runtime_error("glimmer: commit " + std::to_string(a) + " of a forward_n of " + std::to_string(last_n_));
    n_past_ += a; last_n_ = 0;
}

// ---- one pass, several sequences

void Glimmer::forward_multi(const MultiSeg * segs, int nseg, const int32_t * toks) {
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.forward_multi(segs, nseg, toks); }, pipe_in(segs, nseg)); return; }
    int nt = 0;
    uint64_t seen = 0;
    if (nseg < 1) throw std::runtime_error("glimmer: forward_multi without a segment");
    for (int i = 0; i < nseg; ++i) {
        const int sl = segs[i].slot;
        if (sl < 0 || sl >= (int) seqs_.size() || (seen >> sl & 1) || segs[i].n < 1) throw std::runtime_error("glimmer: forward_multi: a bad segment");
        seen |= (uint64_t) 1 << sl;
        if (n_past_of(sl) + segs[i].n > o_.n_ctx) throw std::runtime_error("glimmer: context full (" + std::to_string(o_.n_ctx) + " tokens)");
        nt += segs[i].n;
    }
    if (nt > nb_) throw std::runtime_error("glimmer: forward_multi of " + std::to_string(nt) + " columns (1 .. " + std::to_string(nb_) + ")");
    G9_CK(hipEventSynchronize(pin_ev_));
    embed_host(toks, nt, pin_);
    pass_multi(segs, nseg, nt);
    mseg_.assign(segs, segs + nseg);
    last_n_ = 0;
}

void Glimmer::commit_multi(const int * a) {
    if (ts_fan()) { ts_run([=](Glimmer & r) { r.commit_multi(a); }, pipe_in(mseg_.data(), (int) mseg_.size())); return; }
    for (size_t i = 0; i < mseg_.size(); ++i)
        if (a[i] < 0 || a[i] > mseg_[i].n) throw std::runtime_error("glimmer: commit_multi " + std::to_string(a[i]) + " of " + std::to_string(mseg_[i].n) + " columns");
    for (size_t i = 0; i < mseg_.size(); ++i) (mseg_[i].slot == sel_ ? n_past_ : seqs_[(size_t) mseg_[i].slot].n_past) += a[i];
    mseg_.clear();
}

// as pass() on the matvecs, every row's logits; the columns' positions and caches from the tables
void Glimmer::pass_multi(const MultiSeg * segs, int nseg, int nt) {
    const GlimmerConfig & c = c_;
    GlCol16 cv[BMAX / 16] = {};
    mnch_[0] = mnch_[1] = 1;
    for (int i = 0, k = 0; i < nseg; ++i) {
        const int sl = segs[i].slot, p0 = n_past_of(sl);
        const int ring = swa_ring_of(p0, segs[i].n, sl == sel_ ? sbase_ : seqs_[(size_t) sl].sbase);
        mnch_[0] = std::max(mnch_[0], dec_nch(segs[i].n, p0, 0));
        mnch_[1] = std::max(mnch_[1], dec_nch(segs[i].n, p0, c.n_swa));
        for (int j = 0; j < segs[i].n; ++j, ++k) cv[k / 16].c[k % 16] = GlCol{p0 + j, ring, sl, 0};
    }
    struct Off { bool & m; ~Off() { m = false; } } off{multi_};
    multi_ = true;
    for (int k = 0; k < nt; k += 16) k_gl_cols<<<1, 1, 0, st_>>>(cols_.as<GlCol>() + k, cv[k / 16], std::min(16, nt - k));
    upload_rows(pin_, nt);
    launch_mix<0, false, false, true>(nt, c.n_embd, t_.as<float>(), nullptr, nullptr, c.eps, xres_[cur_].as<float>(),
        V(0, "attn_norm.weight"), c.eps, xn_.p, (gl_q8_1 *) q8_.p, st_);
    for (int il = 0; il < c.n_layer; ++il) layer(il, nt, 0, false, false);
    tap_n_ = (!tap_on_ || taps_.empty() || rank_ != 0) ? 0 : nt;
    tap_p0_ = -1;   // rows of several sequences: the caller knows which
    pass_head(nt, 2, nullptr);
}

const float * Glimmer::logits_n(int i) const { return logits_.as<float>() + (size_t) i * c0_.n_vocab; }

// n rows (host): token ids (toks) or embedding rows (rows), in chunks; committed
const float * Glimmer::prefill_any(const int32_t * toks, const float * rows, int n, float * all_logits) {
    if (n < 1) throw std::runtime_error("glimmer: empty prefill");
    const int E = c_.n_embd;
    const int ch = n < pf_min_ ? NMAX : pm_;
    const float * lg = nullptr;
    std::vector<float> buf;
    for (int j0 = 0; j0 < n; j0 += ch) {
        const int nt = std::min(ch, n - j0);
        const float * r;
        if (toks) {
            G9_CK(hipEventSynchronize(pin_ev_));
            embed_host(toks + j0, nt, pin_);
            r = pin_;
        } else r = rows + (size_t) j0 * E;
        const bool lastc = j0 + nt == n;
        lg = pass(r, nt, all_logits ? 2 : lastc ? 1 : 0, all_logits ? all_logits + (size_t) j0 * c0_.n_vocab : nullptr);
        n_past_ += nt;
    }
    last_n_ = 0;
    return lg;
}

const float * Glimmer::prefill(const int32_t * toks, int n, float * all_logits) {
    if (pipe_min_ > 0 && !all_logits && ts_fan()) {   // all but the last chunk (its logits are the call's) through the pipeline
        const int d = pipe_feed(toks, n, 0, false);
        toks += d; n -= d;
    }
    if (ts_fan()) return ts_run([=](Glimmer & r) { return r.prefill(toks, n, r.rank_ == 0 ? all_logits : nullptr); });
    return prefill_any(toks, nullptr, n, all_logits);
}

const float * Glimmer::prefill_embd(const float * rows, int n, float * all_logits) {
    if (ts_fan()) return ts_run([=](Glimmer & r) { return r.prefill_embd(rows, n, r.rank_ == 0 ? all_logits : nullptr); });
    return prefill_any(nullptr, rows, n, all_logits);
}

// ------------------------------------------------------------------ logits out

void Glimmer::row_to_host(const float * row, float * out) const {
    G9_CK(hipMemcpyAsync(out, row, (size_t) c0_.n_vocab * 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipStreamSynchronize(st_));
}

void Glimmer::argmax_rows(int n, int32_t * ids) {
    if (n < 1 || n > nb_) throw std::runtime_error("glimmer: argmax_rows of 1 .. " + std::to_string(nb_) + " rows");
    k_gl_argmax<<<n, 1024, 0, st_>>>(logits_.as<float>(), c0_.n_vocab, amax_.as<int>());
    G9_CK(hipMemcpyAsync(amax_h_, amax_.p, (size_t) n * 4, hipMemcpyDeviceToHost, st_));
    G9_CK(hipStreamSynchronize(st_));
    for (int i = 0; i < n; ++i) ids[i] = amax_h_[i];
}

void Glimmer::topk_rows(const float * src, int nrows, int K, int32_t * ids, float * vals) {
    const int V = c0_.n_vocab;
    if (K < 1 || K > 64) throw std::runtime_error("glimmer: top-k of 1 .. 64");
    if (nrows < 1) return;
    if (nrows > NMAX) {
        for (int r = 0; r < nrows; r += NMAX) {
            const int m = std::min(NMAX, nrows - r);
            topk_rows(src + (size_t) r * V, m, K, ids + (size_t) r * K, vals + (size_t) r * K);
        }
        return;
    }
    const int nb = tk_nb_, m = nb * K;
    const int64_t p1s = (int64_t) nb * 64;
    float * cv = tkv_.as<float>();
    int * ci = tki_.as<int>();
    float * fv = cv + (size_t) NMAX * p1s;
    int * fi = ci + (size_t) NMAX * p1s;
    k_gl_topk<4><<<dim3((unsigned) nb, (unsigned) nrows), 1024, 0, st_>>>(src, nullptr, V, V, K, cv, ci, p1s);
    if (m <= 4096)
        k_gl_topk<4><<<dim3(1, (unsigned) nrows), 1024, 0, st_>>>(cv, ci, p1s, m, K, fv, fi, K);
    else
        k_gl_topk<16><<<dim3(1, (unsigned) nrows), 1024, 0, st_>>>(cv, ci, p1s, m, K, fv, fi, K);
    const size_t bytes = (size_t) nrows * K * 4;
    G9_CK(hipMemcpyAsync(tkv_h_, fv, bytes, hipMemcpyDeviceToHost, st_));
    G9_CK(hipMemcpyAsync(tki_h_, fi, bytes, hipMemcpyDeviceToHost, st_));
    G9_CK(hipStreamSynchronize(st_));
    memcpy(vals, tkv_h_, bytes);
    memcpy(ids, tki_h_, bytes);
}

void Glimmer::topk_to_host(int K, int32_t * ids, float * vals) { topk_rows(logits_.as<float>(), 1, K, ids, vals); }

void Glimmer::lm_head_raw(const float * d_h, const void * hq8, int n, float * d_out, int64_t ld, hipStream_t st) {
    if (rank_ != 0 || !lm_) throw std::runtime_error("glimmer: lm_head_raw on a rank without the lm head");
    if (n < 1) return;
    if (!st) st = st_;
    const int64_t E = c0_.n_embd, V = c0_.n_vocab;
    if (ld <= 0) ld = V;
    if (!lm_->quant()) { mv_f32(*lm_, 0, d_h, E, d_out, ld, n, st); return; }
    if (!hq8) {
        if (n > lmq8_rows_) { lmq8_.alloc((size_t) n * q8_bytes(E)); lmq8_rows_ = n; }
        quantize_q8_1(d_h, lmq8_.p, E, n, st);
        hq8 = lmq8_.p;
    }
    if (use_w4(*lm_, n)) {   // the head read once for up to 16 rows (mv_q8: 4 ROW columns a pass)
        const DevMat * w1 = lm_;
        gl_w4_mv(&w1, 1, hq8, &d_out, &ld, n, st, lmw4y_);
        return;
    }
    mv_q8(*lm_, 0, hq8, E / QK8, d_out, ld, n, st);
}

} // namespace g9
