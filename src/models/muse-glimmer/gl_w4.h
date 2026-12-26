// k_gl_w4 (gl_w4.hip): Q4_K matvecs of 1 .. 16 columns with the weights read once, shared by Muse Glimmer 1.5's passes
// (glimmer.hip: verify, decode with G9_GL_W4=1, the lm head) and its DFlash-2 drafter (dflash2.hip: every Q4_K product).
//
// Why: gfx900 has no v_dot4, and mv_q8's Q4_K kernels emulate it a column at a time (g9_dot.h: 4 v_mul_i32_i24_sdwa +
// 2 v_add3 for 4 weights, plus the activation byte sums), so a 16-column product costs ~16 decodes of ALU (and the ROW
// kernels take 4 columns a launch: 4 passes over the weights). Here one lane is one row (v4 or ROW layout), a wave takes
// every 8th 256-weight superblock, and the activations come in scalar registers, pre-packed (k_gl_w4y) as int16 pairs:
// a 32-weight sub-block's integer dot product with a column is 16 v_pk_mad_i16 (two products an instruction; nibble x q8
// sums of 16 stay below 2^15: 16 x 15 x 127 = 30480).
//
// gfx906 has v_dot4_i32_i8, so by default (G9_GL_W4_DOT4, 0: the v_pk_mad_i16 kernel above) a sub-block against a column is 8
// of them: the weights' nibbles as bytes, the activations as the q8_1 block's own 8 dwords, in records of 10 dwords instead of
// 20. The integer sums are the same and the float steps are untouched, so every bit of the result is the same.
//
// Arithmetic, a column t and a row (audited against vec_dot_q4_K_q8_1 / dequantize_row_q4_K, test_dflash2 [4]):
//   for each superblock (d, dmin fp16) and sub-block sb (6-bit sc, m from get_scale_min_k4), q8_1 block (d8, q[32]):
//     acc = fmaf(d8 * (d * sc), dot, acc);  acc = fmaf(-(d8 * sum q), dmin * m, acc)
//   dot and sum q are exact integers (sum q from the int8s, not the fp16 ds.y); acc runs over the superblocks
//   wv, wv + 8, .. of each of the 8 waves, then the 8 wave sums are added in wave order. That is ggml's expression
//   d8 (d sc dot - dmin m sum) grouped differently: the result is the exact product to fp32 rounding (~1e-7 of the
//   row's |terms|), not mv_q8's bits. A column's sum depends on nothing but that column: any launch width, any split of
//   the columns into launches, gives the same bits (so decode and verify agree when both run here).
#pragma once
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include "device.h"
#include "mv.h"

#if defined(__HIPCC__) || defined(__HIP__)
#define G9_GLW4_HD __host__ __device__ __forceinline__
#else
#define G9_GLW4_HD inline
#endif

namespace g9 {

constexpr int GLW4_JOBS = 4;    // matrices a launch (one K, the same activations)
constexpr int GLW4_NT = 16;     // columns a launch at most (more: several launches, each reads the weights once)

// Q4_K, one matrix, whole 256-weight superblocks, in ROW (ggml rows) or v4 with one block a superblock (g 1, W 36)
bool gl_w4_ok(const DevMat & W);
// true when k_gl_w4 takes v_dot4_i32_i8 and the 10-dword activation records (G9_GL_W4_DOT4, default 1), read once
bool gl_w4_use_dot4();
// scratch for the packed activations of nt columns at row length K (gl_w4_mv grows a smaller one, which syncs the device)
size_t gl_w4_rec_bytes(int64_t K, int nt);
// out[j][t * os[j] + row] = W[j] row . column t, for nw (1 .. GLW4_JOBS) matrices of one K on the same q8_1 columns xq
// (K / 32 blocks a column, columns contiguous), nt >= 1 columns. yl: this stream's activation scratch.
void gl_w4_mv(const DevMat * const * W, int nw, const void * xq, float * const * out, const int64_t * os, int nt, hipStream_t st, DevBuf & yl);

namespace glw4 {

// a superblock as 36 dwords r[]: r[0] = (d, dmin) fp16, r[1..3] = scales[12], r[4..35] = qs[128] (block_q4_K's bytes)

// get_scale_min_k4(sb, scales): 6-bit scale and min of sub-block sb (0 .. 7)
G9_GLW4_HD void scale_min(const uint32_t * r, int sb, int & sc, int & m) {
    const auto S = [&](int k) { return (int) (r[1 + k / 4] >> (8 * (k % 4)) & 255u); };
    sc = sb < 4 ? S(sb) & 63 : (S(sb + 4) & 0xF) | ((S(sb - 4) >> 6) << 4);
    m = sb < 4 ? S(sb + 4) & 63 : (S(sb + 4) >> 4) | ((S(sb) >> 6) << 4);
}

// sub-block sb's 32 nibbles as 16 int16 pairs: pair 2c = (w[4c], w[4c + 2]), 2c + 1 = (w[4c + 1], w[4c + 3]) (c < 8).
// Sub-blocks 2p / 2p + 1 are the low / high nibbles of qs bytes 32p .. 32p + 31.
G9_GLW4_HD void unpack(const uint32_t * r, int sb, uint32_t (&wq)[16]) {
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const uint32_t v = r[4 + 8 * (sb >> 1) + c] >> (4 * (sb & 1));
        wq[2 * c] = v & 0x000F000Fu;
        wq[2 * c + 1] = (v >> 8) & 0x000F000Fu;
    }
}

// the activation record of one q8_1 block, dword w < 16: (q[4c + o], q[4c + o + 2]) as int16, c = w / 2, o = w % 2 (unpack's order)
G9_GLW4_HD uint32_t rec_word(const int8_t * q, int w) {
    const int c = w >> 1, o = w & 1;
    return (uint32_t) (uint16_t) (int16_t) q[4 * c + o] | (uint32_t) (uint16_t) (int16_t) q[4 * c + o + 2] << 16;
}

// the dot4 kernel's forms of the two above: sub-block sb's 32 nibbles as 8 dwords of 4 bytes (weights 4c .. 4c + 3 in dword c),
// and dword w < 8 of a q8_1 block's record, its int8s 4w .. 4w + 3 as they are
G9_GLW4_HD void unpack_dot4(const uint32_t * r, int sb, uint32_t (&wq)[8]) {
#pragma unroll
    for (int c = 0; c < 8; ++c) wq[c] = (r[4 + 8 * (sb >> 1) + c] >> (4 * (sb & 1))) & 0x0F0F0F0Fu;
}

G9_GLW4_HD uint32_t rec_dot4(const int8_t * q, int w) {
    return (uint32_t) (uint8_t) q[4 * w] | (uint32_t) (uint8_t) q[4 * w + 1] << 8 | (uint32_t) (uint8_t) q[4 * w + 2] << 16 |
           (uint32_t) (uint8_t) q[4 * w + 3] << 24;
}

} // namespace glw4
} // namespace g9
