// DeepSeek-V4.1 loop adapter (R5-A, TF_DS_DEPTH=2; zig/src/families/dsv41/loop_ops.zig): the LoRA deltas, the
// WorkspaceEntry of pass 1 and the shared expert's SwiGLU, as patched/loop_adapter.py computes them.
// Built like torch_ops (-O3 --fmad=false --ftz=false, no fast math); raw device pointers, the caller's stream.
//
// Design rule: every output element is a fixed-order fp32 reduction that depends neither on the launch's row count R
// nor on the row's place in it nor on which other rows share the launch (row-invariant, deterministic). A token's bits
// then do not depend on the MTP window or PARALLEL, and both TP ranks compute bit-identical replicated values. The host
// references in loop_ops.zig replay the same orders (refLoraA's 256-lane partials, xor tree and 8-warp sum).
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define TF_LOOP_FULL 0xffffffffu

__device__ __forceinline__ float tf_loop_ld(const void* x, int kind, long long i) {
    return kind == 0 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(x)[i])
                     : reinterpret_cast<const float*>(x)[i];
}

// v + lane^16, then ^8, ^4, ^2, ^1: every lane ends with the same sum (fp32 adds commute bit for bit).
__device__ __forceinline__ float tf_loop_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = __fadd_rn(v, __shfl_xor_sync(TF_LOOP_FULL, v, off));
    return v;
}

// t[g][r][c] = sum_k f32(x[r, g * x_gstride + k]) * A[g][k][c] for c < C: the LoRA down-projection x @ A (fp32).
// x row r at x + r * ldx (elements, bf16 when x_kind 0, f32 when 1); A [G][K][C] row-major, group g at g * a_gstride
// floats; t [G][R][C] (group g at g * R * C). Grid (ceil(R / 4), G), block 256: thread tid sums k = tid, tid + 256, ...
// for the tile's 4 rows and all C columns (mul then add, in k order), then a xor tree per warp and the 8 warps in
// order. A row's sum never depends on which tile it is in or on R.
template <int C>
__device__ __forceinline__ void tf_loop_lora_a_body(const void* x, long long ldx, int x_kind, const float* A, int K,
                                                    float* t, int R, long long x_gstride, long long a_gstride) {
    __shared__ float red[8][4 * C];
    const int g = blockIdx.y;
    const int r0 = blockIdx.x * 4;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float* a = A + (long long)g * a_gstride;
    float acc[4][C];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int c = 0; c < C; ++c) acc[i][c] = 0.0f;
    for (int k = tid; k < K; k += 256) {
        float xv[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            xv[i] = (r0 + i < R) ? tf_loop_ld(x, x_kind, (long long)(r0 + i) * ldx + (long long)g * x_gstride + k) : 0.0f;
        const float* ar = a + (long long)k * C;
#pragma unroll
        for (int c = 0; c < C; ++c) {
            const float av = ar[c];
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[i][c] = __fadd_rn(acc[i][c], __fmul_rn(xv[i], av));
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int c = 0; c < C; ++c) {
            const float v = tf_loop_warp_sum(acc[i][c]);
            if (lane == 0) red[warp][i * C + c] = v;
        }
    __syncthreads();
    if (tid < 4 * C) {
        const int i = tid / C, c = tid % C;
        if (r0 + i < R) {
            float s = red[0][tid];
#pragma unroll
            for (int w = 1; w < 8; ++w) s = __fadd_rn(s, red[w][tid]);
            t[((long long)g * R + r0 + i) * C + c] = s;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) tf_loop_lora_a(const void* x, long long ldx, int x_kind, const float* A,
                                                                  int K, int C, float* t, int R, int G,
                                                                  long long x_gstride, long long a_gstride) {
    (void)G;
    if (C == 32) tf_loop_lora_a_body<32>(x, ldx, x_kind, A, K, t, R, x_gstride, a_gstride);
    else tf_loop_lora_a_body<16>(x, ldx, x_kind, A, K, t, R, x_gstride, a_gstride);
}

// The LoRA up-projection added to the base output, out[g][r][n] (+)= scale * sum_{i<16} t[g][r][i] * B[g][i][n]:
// z = 0, then z + t_i * B_in in i order; v = z * scale. out_kind 0 (bf16, the oracle's rounding):
// out = bf16(f32(out) + f32(bf16(v))) (torch's bf16 + bf16); out_kind 1 (f32): out = out + v.
// t row r at t + g * t_gstride + r * t_ld (floats: t_ld 32 and t + 16 read the second half of a packed [A1 | A2]
// lora_a); B [G][16][N] row-major, group g at g * b_gstride; out row r at out + g * o_gstride + r * ldo (elements).
// Grid (ceil(N / 256), R, G), block 256.
extern "C" __global__ void __launch_bounds__(256) tf_loop_lora_b(const float* t, int t_ld, const float* B, int N, float scale,
                                                                  void* out, long long ldo, int out_kind, int R, int G,
                                                                  long long t_gstride, long long b_gstride,
                                                                  long long o_gstride) {
    (void)R;
    (void)G;
    const int n = blockIdx.x * 256 + threadIdx.x;
    if (n >= N) return;
    const int r = blockIdx.y, g = blockIdx.z;
    const float* tr = t + (long long)g * t_gstride + (long long)r * t_ld;
    const float* b = B + (long long)g * b_gstride + n;
    float z = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) z = __fadd_rn(z, __fmul_rn(tr[i], b[(long long)i * N]));
    const float v = __fmul_rn(z, scale);
    const long long o = (long long)g * o_gstride + (long long)r * ldo + n;
    if (out_kind == 0) {
        __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(out);
        const float d = __bfloat162float(__float2bfloat16_rn(v));
        ob[o] = __float2bfloat16_rn(__fadd_rn(__bfloat162float(ob[o]), d));
    } else {
        float* of = reinterpret_cast<float*>(out);
        of[o] = __fadd_rn(of[o], v);
    }
}

#define TF_LOOP_MAX_D 5120
#define TF_LOOP_ENTRY_RANK 128

// sum over the block (128 threads, 4 warps) of each thread's v: a xor tree per warp, then the 4 warps in order; every
// thread gets the sum. red: 4 floats of shared memory.
__device__ __forceinline__ float tf_loop_block_sum128(float v, float* red) {
    v = tf_loop_warp_sum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    const float s = __fadd_rn(__fadd_rn(__fadd_rn(red[0], red[1]), red[2]), red[3]);
    __syncthreads();
    return s;
}

// WorkspaceEntry, first half, one block of 128 threads per row-stream (RS = R * hc blocks): anchor, s bf16 [RS, D]
// (a stream's D values contiguous). af, sf as f32; ra = sqrt(sum af^2 / D + 1e-6), rs likewise (thread tid sums
// k = tid, tid + 128, ... in order, then the block tree); ns = sf / rs, na = af / ra; rn = sqrt(sum ns^2 / D + 1e-6);
// q = ra / rn. Thread c: mid[c] = sum_{k < 2D} pair[k] * A[k][c] with pair = (ns, na) (entry_apply's cat), one running
// sum in k order over coalesced 128-float rows of A [2D, 128]. stat [RS, 4] = (ra, rs, rn, q). D <= 5120: af, sf
// 40 KB of static shared memory.
extern "C" __global__ void __launch_bounds__(128) tf_loop_entry_mid(const __nv_bfloat16* anchor, const __nv_bfloat16* s,
                                                                     const float* A, float* mid, float* stat, int RS,
                                                                     int D) {
    __shared__ float af[TF_LOOP_MAX_D];
    __shared__ float sf[TF_LOOP_MAX_D];
    __shared__ float red[4];
    (void)RS;
    const long long row = blockIdx.x;
    const int tid = threadIdx.x;
    const __nv_bfloat16* ar = anchor + row * D;
    const __nv_bfloat16* sr = s + row * D;
    float sa = 0.0f, ss = 0.0f;
    for (int k = tid; k < D; k += 128) {
        const float a = __bfloat162float(ar[k]);
        const float v = __bfloat162float(sr[k]);
        af[k] = a;
        sf[k] = v;
        sa = __fadd_rn(sa, __fmul_rn(a, a));
        ss = __fadd_rn(ss, __fmul_rn(v, v));
    }
    const float fd = (float)D;
    const float ra = __fsqrt_rn(__fadd_rn(__fdiv_rn(tf_loop_block_sum128(sa, red), fd), 1e-6f));
    const float rs = __fsqrt_rn(__fadd_rn(__fdiv_rn(tf_loop_block_sum128(ss, red), fd), 1e-6f));
    float sn = 0.0f;
    for (int k = tid; k < D; k += 128) {
        const float ns = __fdiv_rn(sf[k], rs);
        sf[k] = ns;
        af[k] = __fdiv_rn(af[k], ra);
        sn = __fadd_rn(sn, __fmul_rn(ns, ns));
    }
    const float rn = __fsqrt_rn(__fadd_rn(__fdiv_rn(tf_loop_block_sum128(sn, red), fd), 1e-6f));
    // tf_loop_block_sum128 ends with a barrier: every ns / na is in shared memory
    float acc = 0.0f;
    for (int k = 0; k < D; ++k) acc = __fadd_rn(acc, __fmul_rn(sf[k], A[(long long)k * TF_LOOP_ENTRY_RANK + tid]));
    for (int k = 0; k < D; ++k) acc = __fadd_rn(acc, __fmul_rn(af[k], A[(long long)(D + k) * TF_LOOP_ENTRY_RANK + tid]));
    mid[row * TF_LOOP_ENTRY_RANK + tid] = acc;
    if (tid == 0) {
        float* st = stat + row * 4;
        st[0] = ra;
        st[1] = rs;
        st[2] = rn;
        st[3] = __fdiv_rn(ra, rn);
    }
}

// WorkspaceEntry, second half: out = bf16(af + tanh(gs) * (s_hat - af) + gm * delta), torch's evaluation order:
// delta = sum_{c<128} mid[c] * B[c][n] (c order); ns = sf / rs (the bits tf_loop_entry_mid used); s_hat = ns * q;
// t1 = s_hat - af; t2 = tanhf(gs[j, n]) * t1; t3 = af + t2; t4 = gm[j, n] * delta; out = bf16(t3 + t4), j the stream
// (row-stream % hc). Grid (R * hc, D / 256), block 256. out must not alias anchor or s.
extern "C" __global__ void __launch_bounds__(256) tf_loop_entry_out(const __nv_bfloat16* anchor, const __nv_bfloat16* s,
                                                                     const float* stat, const float* mid, const float* B,
                                                                     const float* gs, const float* gm,
                                                                     __nv_bfloat16* out, int R, int hc, int D) {
    __shared__ float m[TF_LOOP_ENTRY_RANK];
    (void)R;
    const long long row = blockIdx.x;
    const int j = (int)(row % hc);
    const int n = blockIdx.y * 256 + threadIdx.x;
    if (threadIdx.x < TF_LOOP_ENTRY_RANK) m[threadIdx.x] = mid[row * TF_LOOP_ENTRY_RANK + threadIdx.x];
    __syncthreads();
    if (n >= D) return;
    float delta = 0.0f;
    for (int c = 0; c < TF_LOOP_ENTRY_RANK; ++c) delta = __fadd_rn(delta, __fmul_rn(m[c], B[(long long)c * D + n]));
    const float rs = stat[row * 4 + 1];
    const float q = stat[row * 4 + 3];
    const float a = __bfloat162float(anchor[row * D + n]);
    const float ns = __fdiv_rn(__bfloat162float(s[row * D + n]), rs);
    const float s_hat = __fmul_rn(ns, q);
    const float t1 = __fsub_rn(s_hat, a);
    const float t2 = __fmul_rn(tanhf(gs[(long long)j * D + n]), t1);
    const float t3 = __fadd_rn(a, t2);
    const float t4 = __fmul_rn(gm[(long long)j * D + n], delta);
    out[row * D + n] = __float2bfloat16_rn(__fadd_rn(t3, t4));
}

// shared_expert_with_lora's activation: gf = min(f32(g), limit), uf = clamp(f32(u), -limit, limit),
// hh = bf16(silu(gf) * uf) with silu(x) = x / (1 + exp(-x)) (torch clamp, F.silu, mul, .to(bf16)). n elements.
extern "C" __global__ void tf_loop_swiglu(const __nv_bfloat16* g, const __nv_bfloat16* u, __nv_bfloat16* hh,
                                          unsigned long long n, float limit) {
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (unsigned long long)gridDim.x * blockDim.x) {
        const float gf = fminf(__bfloat162float(g[i]), limit);
        const float uf = fminf(fmaxf(__bfloat162float(u[i]), -limit), limit);
        const float sl = __fdiv_rn(gf, __fadd_rn(1.0f, expf(-gf)));
        hh[i] = __float2bfloat16_rn(__fmul_rn(sl, uf));
    }
}
