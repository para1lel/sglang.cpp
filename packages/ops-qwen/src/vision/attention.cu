#include "sglang/vision/device.h"
#include <math_constants.h>
#include <stdexcept>
#include <string>
namespace sglang::vision_detail {
namespace {
constexpr int RW = head_width / 2, WS = 32, OPB = threads / WS, H = hidden, HW = head_width;
void check_launch(const char* name) {
    if (const auto s = cudaGetLastError(); s != cudaSuccess)
        throw std::runtime_error(std::string(name) + ": " + cudaGetErrorString(s));
}
int blocks(int n) {
    return (n + threads - 1) / threads;
}
__device__ int2 coords(Grid g, int idx) {
    const int p = idx % g.frame;
    const int b = p / 4;
    return make_int2((2 * (b / (g.width / 2))) + ((p / 2) % 2),
                     (2 * (b % (g.width / 2))) + (p % 2));
}
__device__ float pos_coord(int idx, int n) {
    constexpr float end = table_side - 1;
    const float step = end / static_cast<float>(n - 1);
    return idx < n / 2 ? step * static_cast<float>(idx)
                       : fmaf(-step, static_cast<float>(n - idx - 1), end);
}
template <bool Max> __device__ double reduce(double v, double* part) {
    for (int d = WS / 2; d != 0; d /= 2) {
        const double p = __shfl_down_sync(0xffffffff, v, d);
        v = Max ? fmax(v, p) : v + p;
    }
    if (threadIdx.x % WS == 0)
        part[threadIdx.x / WS] = v;
    __syncthreads();
    double tot = part[0];
    for (int w = 1; w < OPB; ++w)
        tot = Max ? fmax(tot, part[w]) : tot + part[w];
    __syncthreads();
    return tot;
}
__global__ void position_kernel(const Bf16* tbl, Bf16* out, Grid g) {
    const int idx = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    if (idx >= g.rows * H)
        return;
    const int2 pt = coords(g, idx / H);
    const float sh = pos_coord(pt.x, g.height);
    const float sw = pos_coord(pt.y, g.width);
    const int lh = static_cast<int>(sh);
    const int lw = static_cast<int>(sw);
    const int hh = min(lh + 1, table_side - 1);
    const int hw = min(lw + 1, table_side - 1);
    const int ch = idx % H;
    const float dh = sh - static_cast<float>(lh);
    const float dw = sw - static_cast<float>(lw);
    const float br = dh * dw;
    const float tr = dw - br;
    const int offs[] = {
        (lh * table_side) + lw,
        (lh * table_side) + hw,
        (hh * table_side) + lw,
        (hh * table_side) + hw,
    };
    const float ws[] = {1.0F - dh - tr, tr, dh - br, br};
    float v = 0.0F;
    for (int c = 0; c < 4; ++c)
        v += __bfloat162float(__hmul(tbl[(offs[c] * H) + ch], __float2bfloat16_rn(ws[c])));
    out[idx] = __float2bfloat16_rn(v);
}
__global__ void rotary_kernel(float2* tbl, Grid g) {
    constexpr int nf = RW / 2;
    const int idx = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    if (idx >= g.frame * RW)
        return;
    const int2 pt = coords(g, idx / RW);
    const int f = idx % RW;
    const float frac = static_cast<float>(f % nf) / nf;
    const float ang = static_cast<float>(f < nf ? pt.x : pt.y) * (1.0F / powf(10000.0F, frac));
    sincosf(ang, &tbl[idx].y, &tbl[idx].x);
}
__global__ void rotate_kernel(const Bf16* qkv, const float2* tbl, Bf16* qk, Grid g) {
    const int idx = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    if (idx >= g.rows * 2 * H)
        return;
    const int r = idx / (2 * H);
    const int loc = idx % (2 * H);
    const int ch = loc % HW;
    const int src = (r * 3 * H) + loc;
    const float2 ang = tbl[((r % g.frame) * RW) + (ch % RW)];
    const float p = ch < RW ? -__bfloat162float(qkv[src + RW]) : __bfloat162float(qkv[src - RW]);
    qk[idx] =
        __float2bfloat16_rn(__fmul_rn(__bfloat162float(qkv[src]), ang.x) + __fmul_rn(p, ang.y));
}
__global__ void attention_kernel(const Bf16* qk, const Bf16* qkv, Bf16* ctx, int frame) {
    constexpr double scale = 0.11785113019775792;
    __shared__ double probs[threads], part[OPB];
    const int r = static_cast<int>(blockIdx.x);
    const int hd = static_cast<int>(blockIdx.y * HW);
    const int first = (r / frame) * frame;
    const int lane = static_cast<int>(threadIdx.x);
    const int ch = hd + lane;
    const Bf16* q = &qk[(r * 2 * H) + hd];
    double rmax = -CUDART_INF;
    double den = 0.0;
    double num = 0.0;
    for (int st = 0; st < frame; st += threads) {
        const int cnt = min(threads, frame - st);
        double sc = -CUDART_INF;
        if (lane < cnt) {
            const Bf16* k = &qk[((first + st + lane) * 2 * H) + H + hd];
            double dot = 0.0;
            for (int i = 0; i < HW; ++i)
                dot = __fma_rn(__bfloat162float(q[i]), __bfloat162float(k[i]), dot);
            sc = dot * scale;
        }
        const double nmax = fmax(rmax, reduce<true>(sc, part));
        const double carry = exp(rmax - nmax);
        const double prob = exp(sc - nmax);
        probs[threadIdx.x] = prob;
        den = __fma_rn(den, carry, reduce<false>(prob, part));
        if (lane < HW) {
            double tile = 0.0;
            for (int kr = 0; kr < cnt; ++kr)
                tile = __fma_rn(probs[kr],
                                __bfloat162float(qkv[((first + st + kr) * 3 * H) + (2 * H) + ch]),
                                tile);
            num = __fma_rn(num, carry, tile);
        }
        rmax = nmax;
    }
    if (lane < HW)
        ctx[(r * H) + ch] = __float2bfloat16_rn(static_cast<float>(num / den));
}
__global__ void cast_kernel(const float* in, Bf16* out, int n) {
    if (const int i = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x); i < n)
        out[i] = __float2bfloat16_rn(in[i]);
}
__global__ void linear_kernel(const Bf16* in, Affine w, Bf16* out, LinearWidths ws) {
    const auto [iw, ow] = ws;
    const int r = static_cast<int>(blockIdx.y);
    const int col = static_cast<int>((blockIdx.x * OPB) + (threadIdx.x / WS));
    const int lane = static_cast<int>(threadIdx.x % WS);
    if (col >= ow)
        return;
    double dot = 0.0;
    for (int c = lane; c < iw; c += WS)
        dot = __fma_rn(__bfloat162float(in[(r * iw) + c]),
                       __bfloat162float(w.weight[(col * iw) + c]), dot);
    for (int s = WS / 2; s != 0; s /= 2)
        dot += __shfl_down_sync(0xffffffff, dot, s);
    if (lane == 0)
        out[(r * ow) + col] =
            __float2bfloat16_rn(static_cast<float>(dot + __bfloat162float(w.bias[col])));
}
__global__ void add_kernel(Bf16* dst, const Bf16* v, int n) {
    if (const int i = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x); i < n)
        dst[i] = __hadd(dst[i], v[i]);
}
template <bool Approx> __global__ void gelu_kernel(Bf16* d, int n) {
    const int i = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    if (i >= n)
        return;
    const float v = __bfloat162float(d[i]);
    const float g = Approx ? tanhf(0.7978845608028654F * (v + (0.044715F * v * v * v)))
                           : erff(v * 0.7071067811865475F);
    d[i] = __float2bfloat16_rn(0.5F * v * (1.0F + g));
}
__global__ void norm_kernel(const Bf16* in, Affine w, Bf16* out) {
    __shared__ double part[OPB];
    const int st = static_cast<int>(blockIdx.x * H);
    const int lane = static_cast<int>(threadIdx.x);
    double sum = 0.0;
    double sq = 0.0;
    for (int c = lane; c < H; c += threads)
        sum += __bfloat162float(in[st + c]);
    const double mean = reduce<false>(sum, part) / H;
    for (int c = lane; c < H; c += threads) {
        const double d = __bfloat162float(in[st + c]) - mean;
        sq = __fma_rn(d, d, sq);
    }
    const double inv = rsqrt((reduce<false>(sq, part) / H) + 1.0e-6);
    for (int c = lane; c < H; c += threads) {
        const double v = (__bfloat162float(in[st + c]) - mean) * inv;
        out[st + c] = __float2bfloat16_rn(static_cast<float>(
            __fma_rn(v, __bfloat162float(w.weight[c]), __bfloat162float(w.bias[c]))));
    }
}
}
void positions(const Bf16* tbl, Bf16* out, Grid g, cudaStream_t st) {
    position_kernel<<<blocks(g.rows * H), threads, 0, st>>>(tbl, out, g);
    check_launch("vision positions");
}
void make_rotary(float2* tbl, Grid g, cudaStream_t st) {
    rotary_kernel<<<blocks(g.frame * RW), threads, 0, st>>>(tbl, g);
    check_launch("vision make_rotary");
}
void rotate(const Bf16* qkv, const float2* tbl, Bf16* qk, Grid g, cudaStream_t st) {
    rotate_kernel<<<blocks(g.rows * 2 * H), threads, 0, st>>>(qkv, tbl, qk, g);
    check_launch("vision rotate");
}
void attend(const Bf16* qk, const Bf16* qkv, Bf16* ctx, Grid g, cudaStream_t st) {
    attention_kernel<<<dim3(g.rows, heads), threads, 0, st>>>(qk, qkv, ctx, g.frame);
    check_launch("vision attend");
}
void cast_patches(const float* in, Bf16* out, int n, cudaStream_t st) {
    cast_kernel<<<blocks(n), threads, 0, st>>>(in, out, n);
    check_launch("vision cast_patches");
}
void linear(const Bf16* in, Affine w, Bf16* out, int rows, LinearWidths ws, cudaStream_t st) {
    linear_kernel<<<dim3((ws.output + OPB - 1) / OPB, rows), threads, 0, st>>>(in, w, out, ws);
    check_launch("vision linear");
}
void add(Bf16* dst, const Bf16* v, int n, cudaStream_t st) {
    add_kernel<<<blocks(n), threads, 0, st>>>(dst, v, n);
    check_launch("vision add");
}
void normalize(const Bf16* in, Affine w, Bf16* out, int rows, cudaStream_t st) {
    norm_kernel<<<rows, threads, 0, st>>>(in, w, out);
    check_launch("vision normalize");
}
void gelu(Bf16* d, int n, bool approx, cudaStream_t st) {
    if (approx)
        gelu_kernel<true><<<blocks(n), threads, 0, st>>>(d, n);
    else
        gelu_kernel<false><<<blocks(n), threads, 0, st>>>(d, n);
    check_launch("vision gelu");
}
}
