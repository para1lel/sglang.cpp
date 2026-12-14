#include "sglang/ops_deepseek_v41/detail/internal.h"
#include "sglang/ops_deepseek_v41/detail/ops.h"
#include <cooperative_groups.h>
#include <cuda.h>
#include <cuda/ptx>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <mma.h>
#include <bit>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/util/packed_stride.hpp>
namespace sglang::deepseek_v41 {
namespace {
using bf16 = __nv_bfloat16;
using u8 = uint8_t;
using i32t = int32_t;
using i64t = int64_t;
template <class T, class U> __host__ __device__ constexpr T as(U v) {
    return static_cast<T>(v);
}
__host__ __device__ inline uintptr_t uptr(const void* p) {
    return reinterpret_cast<uintptr_t>(p);
}
constexpr int kTile = 32, kHalf = 16, kCols = 8, kThreads = 128, kVecLanes = 16, kVecMaxW = 5120,
              kWarp = 32, kPCols = 128, kDepth = 128, kSCols = kPCols / kTile, kPreRows = 128,
              kBf16Stages = 8;
template <int Rows> constexpr int kStdStages = Rows == kPreRows ? 3 : 4;
template <int Rows, bool Compact = false> constexpr int kStages = Compact ? 8 : kStdStages<Rows>;
struct Frag {
    unsigned p[4];
};
struct Operands {
    const u8 *values, *scales;
    u8 *output, *output_scales;
    bf16* bf16_out;
};
struct PTile {
    int row, end_row, col, end_col, group, groups;
};
template <int Rows> struct alignas(1024) Stage {
    u8 act[Rows][kDepth], w[kPCols][kDepth];
    unsigned act_sc[kWarp][kSCols], w_sc[kWarp][kSCols];
};
struct Pipeline {
    unsigned long long barrier, ready;
    unsigned tmem;
};
struct TensorMaps {
    CUtensorMap act, w;
};
struct JoinedWeights {
    CUtensorMap w2;
    Bf16Projection first, second;
};
struct PrefillIn {
    const bf16* in;
    u8 *packed, *scales;
};
struct MapSpec {
    const void* data;
    int cols, d1, d2;
};
__device__ float static_scale(u8 e) {
    return e == 255 ? CUDART_NAN_F
                    : __uint_as_float(as<uint32_t>(e) << 23) + (e == 0 ? 0x1p-127F : 0.0F);
}
__device__ unsigned scale_exp(float mx) {
    return ((__float_as_uint(fmaxf(mx, 1.e-4F) * (1.0F / 448.0F)) + 0x007fffffU) & 0x7f800000U) >>
           23;
}
__device__ float inv_scale(unsigned e) {
    return e == 255 ? 0.0F : __uint_as_float((254U - e) << 23);
}
__device__ float quantize_warp(float val) {
    float mx = fabsf(val);
    for (i32t d = 16; d > 0; d /= 2)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, d));
    const float sc = __uint_as_float(scale_exp(mx) << 23);
    return as<float>(__nv_fp8_e4m3(val / sc)) * sc;
}
__device__ float load_weight(Matrix w, i32t r, i32t c) {
    const i64t off = (as<i64t>(r) * w.cols) + c;
    if (w.format == WeightFormat::bf16)
        return __bfloat162float(static_cast<const bf16*>(w.data)[off]);
    __nv_fp8_e4m3 v{};
    v.__x = static_cast<const u8*>(w.data)[off];
    return as<float>(v) *
           static_scale(w.scales[(as<i64t>(r / kTile) * (w.cols / kTile)) + (c / kTile)]);
}
__device__ void store_scalar(void* data, i64t off, Scalar type, float v) {
    if (type == Scalar::fp32)
        static_cast<float*>(data)[off] = v;
    else
        static_cast<bf16*>(data)[off] = __float2bfloat16(v);
}
struct Fp8Pair {
    uint16_t codes;
    unsigned scale_bits;
};
__device__ unsigned dequant_fp8_pair(Fp8Pair p) {
    unsigned res = 0;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(res) : "h"(p.codes));
    asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(res) : "r"(p.scale_bits));
    return res;
}
template <bool Quant> __device__ Frag load_act(const bf16* addr, bool live) {
    Frag r{};
    float mx = 0.0F;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const unsigned b = live ? *reinterpret_cast<const unsigned*>(addr + (as<i64t>(s) * 8)) : 0U;
        r.p[s] = b;
        if constexpr (Quant)
            mx = fmaxf(mx, fmaxf(fabsf(__uint_as_float(b << 16)),
                                 fabsf(__uint_as_float(b & 0xffff0000U))));
    }
    if constexpr (Quant) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, 2, 4)),
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, 1, 4));
        const unsigned exp = scale_exp(mx);
        const unsigned sc = (exp << 7) * 0x10001U;
        const float inv = inv_scale(exp);
#pragma unroll
        for (auto& b : r.p) {
            const float2 s2{__uint_as_float(b << 16) * inv, __uint_as_float(b & 0xffff0000U) * inv};
            b = dequant_fp8_pair({__nv_cvt_float2_to_fp8x2(s2, __NV_SATFINITE, __NV_E4M3), sc});
        }
    }
    return r;
}
template <bool Quant> __device__ Frag load_w(Matrix w, int col, int k) {
    Frag r{};
    const i64t off = (as<i64t>(col) * w.cols) + k;
    if constexpr (Quant) {
        const auto* d = static_cast<const u8*>(w.data) + off;
        const u8 e = w.scales[(as<i64t>(col / kTile) * (w.cols / kTile)) + (k / kTile)];
        unsigned sb = unsigned{e} << 7;
        if (e == 255)
            sb = __float_as_uint(CUDART_NAN_F) >> 16;
        else if (e == 0)
            sb = 0x40U;
#pragma unroll
        for (int s = 0; s < 4; ++s)
            r.p[s] = dequant_fp8_pair(
                {*reinterpret_cast<const uint16_t*>(d + (as<i64t>(s) * 8)), sb * 0x10001U});
    } else {
        const auto* d = static_cast<const bf16*>(w.data) + off;
#pragma unroll
        for (int s = 0; s < 4; ++s)
            r.p[s] = *reinterpret_cast<const unsigned*>(d + (as<i64t>(s) * 8));
    }
    return r;
}
__device__ void mma16816(float (&acc)[4], const Frag& top, const Frag& bot, const Frag& w) {
#pragma unroll
    for (int s = 0; s < 4; s += 2)
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
            : "r"(top.p[s]), "r"(bot.p[s]), "r"(top.p[s + 1]), "r"(bot.p[s + 1]), "r"(w.p[s]),
              "r"(w.p[s + 1]));
}
template <bool Quant> __device__ void store_pair(void* out, i64t idx, const float* acc) {
    if constexpr (Quant)
        reinterpret_cast<__nv_bfloat162*>(static_cast<bf16*>(out) + idx)[0] =
            __floats2bfloat162_rn(acc[0], acc[1]);
    else
        reinterpret_cast<float2*>(static_cast<float*>(out) + idx)[0] = {acc[0], acc[1]};
}
template <bool Quant, int Warps>
__global__ void warp_project(const bf16* input, Matrix w, void* output, int rows) {
    const int lane = as<i32t>(threadIdx.x % 32);
    const int col = ((as<i32t>(blockIdx.x) * Warps) + as<i32t>(threadIdx.x / 32)) * kCols;
    if (col >= w.rows)
        return;
    const int r0 = (as<i32t>(blockIdx.y) * kHalf) + (lane / 4);
    const int r1 = r0 + 8;
    const int ch = (lane % 4) * 2;
    const auto* a0 = input + (as<i64t>(r0 < rows ? r0 : 0) * w.cols) + ch;
    const auto* a1 = input + (as<i64t>(r1 < rows ? r1 : 0) * w.cols) + ch;
    float acc[4]{};
#pragma unroll 4
    for (int k = 0; k < w.cols; k += kTile)
        mma16816(acc, load_act<Quant>(a0 + k, r0 < rows), load_act<Quant>(a1 + k, r1 < rows),
                 load_w<Quant>(w, col + (lane / 4), k + ch));
    if (r0 < rows)
        store_pair<Quant>(output, (as<i64t>(r0) * w.rows) + col + ch, acc);
    if (r1 < rows)
        store_pair<Quant>(output, (as<i64t>(r1) * w.rows) + col + ch, acc + 2);
}
__global__ void prepare_stock_input(const bf16* input, bf16* output) {
    const int lane = as<i32t>(threadIdx.x);
    const int grp = (as<i32t>(blockIdx.x) * (as<i32t>(blockDim.x) / 4)) + (lane / 4);
    const i64t base = as<i64t>(grp) * kTile;
    const auto act = load_act<true>(input + base + (as<i64t>(lane % 4) * 2), true);
    reinterpret_cast<uint4*>(output + base)[lane % 4] =
        make_uint4(act.p[0], act.p[1], act.p[2], act.p[3]);
}
__global__ void project_prepared(const bf16* input, Matrix w, void* output, int rows) {
    const int lane = as<i32t>(threadIdx.x) % 32;
    const int col = ((as<i32t>(blockIdx.x) * 2) + (as<i32t>(threadIdx.x) / 32)) * kCols;
    const int ch = (lane % 4) * 2;
    const int first = (as<i32t>(blockIdx.y) * kTile) + (lane / 4);
    float sums[2][4]{};
    const auto lvec = [&](int r, int k) -> Frag {
        const uint4 v = r < rows ? *reinterpret_cast<const uint4*>(input + (as<i64t>(r) * w.cols) +
                                                                   (as<i64t>(ch) * 4) + k)
                                 : uint4{};
        return {{v.x, v.y, v.z, v.w}};
    };
#pragma unroll 4
    for (int k = 0; k < w.cols; k += kTile) {
        const auto rw = load_w<true>(w, col + (lane / 4), k + ch);
#pragma unroll
        for (int m = 0; m < 2; ++m)
            mma16816(sums[m], lvec(first + (m * kHalf), k), lvec(first + (m * kHalf) + 8, k), rw);
    }
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int r0 = first + (m * kHalf);
        if (r0 < rows)
            store_pair<true>(output, (as<i64t>(r0) * w.rows) + col + ch, sums[m]);
        if (r0 + 8 < rows)
            store_pair<true>(output, (as<i64t>(r0 + 8) * w.rows) + col + ch, sums[m] + 2);
    }
}
__global__ void tensor_linear_kernel(const bf16* input, Matrix w, void* output, i32t rows,
                                     Scalar out_t) {
    using namespace nvcuda;
    alignas(32) __shared__ bf16 a[kTile][kTile];
    alignas(32) __shared__ bf16 b[kTile][kTile];
    alignas(32) __shared__ float c[kTile][kTile];
    const int groups = as<i32t>(gridDim.z);
    const int group = as<i32t>(blockIdx.z);
    const int cols = w.rows / groups;
    const int m = as<i32t>(blockIdx.y) * kTile;
    const int n = as<i32t>(blockIdx.x) * kTile;
    const int wm = (as<i32t>(threadIdx.x / 32) / 2) * kHalf;
    const int wn = (as<i32t>(threadIdx.x / 32) % 2) * kHalf;
    wmma::fragment<wmma::accumulator, kHalf, kHalf, kHalf, float> acc;
    wmma::fill_fragment(acc, 0.0F);
    for (int k = 0; k < w.cols; k += kTile) {
        for (int x = as<i32t>(threadIdx.x); x < kTile * kTile; x += kThreads) {
            const int r = x / kTile;
            const int j = x % kTile;
            const float v =
                m + r < rows && k + j < w.cols
                    ? __bfloat162float(
                          input[(((as<i64t>(m + r) * groups) + group) * w.cols) + k + j])
                    : 0.0F;
            a[r][threadIdx.x % 32] =
                __float2bfloat16(w.format == WeightFormat::mxfp8 ? quantize_warp(v) : v);
            b[r][j] = __float2bfloat16(n + r < cols && k + j < w.cols
                                           ? load_weight(w, (group * cols) + n + r, k + j)
                                           : 0.0F);
        }
        __syncthreads();
        for (int in = 0; in < kTile; in += kHalf) {
            wmma::fragment<wmma::matrix_a, kHalf, kHalf, kHalf, bf16, wmma::row_major> l;
            wmma::fragment<wmma::matrix_b, kHalf, kHalf, kHalf, bf16, wmma::col_major> r;
            wmma::load_matrix_sync(l, &a[wm][in], kTile),
                wmma::load_matrix_sync(r, &b[wn][in], kTile), wmma::mma_sync(acc, l, r, acc);
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(&c[wm][wn], acc, kTile, wmma::mem_row_major), __syncthreads();
    for (int x = as<i32t>(threadIdx.x); x < kTile * kTile; x += kThreads)
        if (m + (x / kTile) < rows && n + (x % kTile) < cols)
            store_scalar(output,
                         (as<i64t>(m + (x / kTile)) * w.rows) + (as<i64t>(group) * cols) + n +
                             (x % kTile),
                         out_t, c[x / kTile][x % kTile]);
}
__global__ void vector_linear_kernel(const bf16* input, Matrix w, void* output, i32t rows,
                                     Scalar out_t, bool quant) {
    const int groups = as<i32t>(gridDim.z);
    const int group = as<i32t>(blockIdx.z);
    const int cols = w.rows / groups;
    const int row = as<i32t>(blockIdx.y);
    const int col = (as<i32t>(blockIdx.x) * (kThreads / 32)) + (as<i32t>(threadIdx.x) / 32);
    if (col >= cols || row >= rows)
        return;
    const int lane = as<i32t>(threadIdx.x % 32);
    const i64t off = ((as<i64t>(row) * groups) + group) * w.cols;
    float sum = 0.0F;
    for (int k = lane; k < w.cols; k += 32) {
        const float v = __bfloat162float(input[off + k]);
        sum = fmaf(quant ? quantize_warp(v) : v, load_weight(w, (group * cols) + col, k), sum);
    }
    for (int d = 16; d > 0; d /= 2)
        sum += __shfl_down_sync(0xffffffffU, sum, d);
    if (lane == 0)
        store_scalar(output, (as<i64t>(row) * w.rows) + (as<i64t>(group) * cols) + col, out_t, sum);
}
__global__ void packed_mxfp8_vector_kernel(const bf16* input, Matrix w, bf16* output, i32t rows) {
    __shared__ float act[kVecMaxW];
    const int groups = as<i32t>(gridDim.z);
    const int group = as<i32t>(blockIdx.z);
    const int cols = w.rows / groups;
    const int row = as<i32t>(blockIdx.y);
    if (row >= rows)
        return;
    const auto* rin = input + (((as<i64t>(row) * groups) + group) * w.cols);
    for (int k = as<i32t>(threadIdx.x); k < w.cols; k += kThreads)
        act[k] = quantize_warp(__bfloat162float(rin[k]));
    __syncthreads();
    const int col =
        (as<i32t>(blockIdx.x) * (kThreads / kVecLanes)) + (as<i32t>(threadIdx.x) / kVecLanes);
    const auto active = __ballot_sync(0xffffffffU, as<int>(col < cols));
    if (col >= cols)
        return;
    const int lane = as<i32t>(threadIdx.x) % kVecLanes;
    const i64t wr = (as<i64t>(group) * cols) + col;
    const auto* pk = static_cast<const uint16_t*>(w.data) + (wr * (w.cols / 2));
    const auto* sc = w.scales + ((wr / kTile) * (w.cols / kTile));
    float2 acc{0.0F, 0.0F};
#pragma unroll 4
    for (int b = 0; b < w.cols / 32; ++b) {
        unsigned pair = 0;
        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(pair) : "h"(pk[(b * kVecLanes) + lane]));
        const float s = static_scale(sc[b]);
        acc.x = fmaf(act[(b * 32) + (lane * 2)], __uint_as_float(pair << 16) * s, acc.x),
        acc.y =
            fmaf(act[(b * 32) + (lane * 2) + 1], __uint_as_float(pair & 0xffff0000U) * s, acc.y);
    }
    for (int d = 8; d > 0; d /= 2)
        acc.x += __shfl_down_sync(active, acc.x, d, kVecLanes),
            acc.y += __shfl_down_sync(active, acc.y, d, kVecLanes);
    if (lane == 0)
        output[(as<i64t>(row) * w.rows) + wr] = __float2bfloat16(acc.x + acc.y);
}
__device__ unsigned sm_addr(const void* p) {
    return as<unsigned>(__cvta_generic_to_shared(p));
}
__device__ uint64_t op_desc(const void* p) {
    return (uint64_t{2} << 61) | (uint64_t{1} << 46) | (uint64_t{8 * kDepth / 16} << 32) |
           (uint64_t{1} << 16) | (sm_addr(p) >> 4);
}
__device__ void copy_scales(unsigned dst, const void* src) {
    const uint64_t d = (uint64_t{1} << 46) | (uint64_t{8} << 32) | (sm_addr(src) >> 4);
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(dst), "l"(d) : "memory");
}
__device__ void wait_stage(unsigned bar, bool phase) {
    asm volatile("{ .reg .pred r;\nW: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 r, "
                 "[%0], %1;\n@!r bra.uni W; }" ::"r"(bar),
                 "r"(as<unsigned>(phase))
                 : "memory");
}
template <int Rows>
__device__ void stage_ops(Stage<Rows>& st, const CUtensorMap* am, const CUtensorMap* wm,
                          unsigned bar, PTile t, int k) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3, %4}], [%5];" ::"r"(sm_addr(st.act)),
                 "l"(am), "r"(k), "r"(t.group), "r"(t.row), "r"(bar)
                 : "memory");
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];" ::"r"(sm_addr(st.w)),
                 "l"(wm), "r"(k), "r"(t.col), "r"(bar)
                 : "memory");
}
template <int Rows, bool Coal>
__device__ void stage_scales(Stage<Rows>& st, Operands op, Matrix w, PTile t, int k) {
    const int lane = as<i32t>(threadIdx.x);
    const int row = Coal ? (lane / kSCols) + ((lane % kSCols) * kWarp) : lane;
    const int wr = t.col + row;
    const int stride = w.cols / kTile;
    const i64t woff = (as<i64t>(wr / kTile) * stride) + (k / kTile);
    st.w_sc[row % kWarp][row / kWarp] =
        wr < t.end_col ? *reinterpret_cast<const unsigned*>(w.scales + woff) : 0x7f7f7f7fU;
    if (row < Rows) {
        const i64t aoff = (((as<i64t>(t.row + row) * t.groups) + t.group) * stride) + (k / kTile);
        st.act_sc[row % kWarp][row / kWarp] =
            t.row + row < t.end_row ? *reinterpret_cast<const unsigned*>(op.scales + aoff)
                                    : 0x7f7f7f7fU;
    }
}
template <int Rows> __device__ void multiply(Stage<Rows>& st, unsigned tmem, int slot, bool acc) {
    constexpr unsigned ins = (kPCols / 16U << 24) | (Rows / 8U << 17) | (1U << 23);
    const unsigned sa = tmem + Rows + (as<unsigned>(slot) * (2 * kSCols));
    const unsigned sb = sa + kSCols;
    copy_scales(sa, st.w_sc), copy_scales(sb, st.act_sc);
#pragma unroll
    for (unsigned c = 0; c < kDepth / kTile; ++c)
        asm volatile("{ .reg .pred p;\nsetp.ne.u32 p, %4, 0;\n"
                     "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale "
                     "[%0], %1, %2, %3, [%5], [%6], p; }" ::"r"(tmem),
                     "l"(op_desc(st.w[0] + (c * kTile))), "l"(op_desc(st.act[0] + (c * kTile))),
                     "r"(ins | (c << 29) | (c << 4)), "r"(as<unsigned>(acc || c != 0)), "r"(sa),
                     "r"(sb)
                     : "memory");
}
template <int Rows, bool Quant>
__device__ void store_proj(Operands op, Matrix w, PTile t, unsigned tmem) {
    const unsigned addr = tmem + ((threadIdx.x / kWarp) << 21);
#pragma unroll
    for (int base = 0; base < Rows; base += 8) {
        unsigned vals[8];
        cuda::ptx::tcgen05_ld_32x32b(vals, addr + base), cuda::ptx::tcgen05_wait_ld();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = t.row + base + i;
            const int c = t.col + as<i32t>(threadIdx.x);
            const i64t off = (as<i64t>(r) * w.rows) + c;
            const bool ok = r < t.end_row && c < t.end_col;
            const auto rnd = __float2bfloat16(__uint_as_float(vals[i]));
            if constexpr (Quant) {
                const float v = __bfloat162float(rnd);
                float mx = fabsf(v);
#pragma unroll
                for (int d = kWarp / 2; d > 0; d /= 2)
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, d));
                if (ok) {
                    const auto e = scale_exp(mx);
                    op.output[off] = __nv_fp8_e4m3(v * inv_scale(e)).__x;
                    if (threadIdx.x % kWarp == 0)
                        op.output_scales[off / kTile] = as<u8>(e);
                }
            } else if (ok) {
                op.bf16_out[off] = rnd;
            }
        }
    }
}
template <int Rows>
__device__ void store_split(unsigned tmem, Operands op, Matrix w, PTile t, int slice) {
    __shared__ float partial[Rows * kPCols];
    const int lane = as<i32t>(threadIdx.x);
    const unsigned addr = tmem + ((threadIdx.x / kWarp) << 21);
#pragma unroll
    for (int base = 0; base < Rows; base += 8) {
        unsigned vals[8];
        cuda::ptx::tcgen05_ld_32x32b(vals, addr + base), cuda::ptx::tcgen05_wait_ld();
#pragma unroll
        for (int i = 0; i < 8; ++i)
            partial[((base + i) * kPCols) + lane] = __uint_as_float(vals[i]);
    }
    using Cl = cooperative_groups::cluster_group;
    Cl::sync();
    if (slice == 0) {
        const float* peer = Cl::map_shared_rank(partial, 1);
        const int c = t.col + lane;
#pragma unroll
        for (int i = 0; i < Rows; ++i)
            if (t.row + i < t.end_row && c < t.end_col)
                op.bf16_out[(as<i64t>(t.row + i) * w.rows) + c] = __float2bfloat16(
                    __fadd_rn(partial[(i * kPCols) + lane], peer[(i * kPCols) + lane]));
    }
    Cl::sync();
}
template <int Rows, bool Quant, bool Compact = false, int Slices = 1,
          int Stages = kStages<Rows, Compact>>
__device__ void project_tile(const CUtensorMap* am, const CUtensorMap* wm, Operands op, Matrix w,
                             PTile t, Stage<Rows> (&buf)[Stages], Pipeline& pl, int slice = 0) {
    constexpr int tcols = as<i32t>(std::bit_ceil(as<unsigned>(Rows + (2 * kSCols * Stages))));
    constexpr bool coal = !Compact && Stages != kStdStages<Rows>;
    const unsigned bar = sm_addr(&pl.barrier);
    const unsigned rdy = sm_addr(&pl.ready);
    if (threadIdx.x == 0)
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"
                     "mbarrier.init.shared::cta.b64 [%1], 1;\n"
                     "fence.proxy.async.shared::cta;" ::"r"(bar),
                     "r"(rdy)
                     : "memory");
    if (threadIdx.x < kWarp)
        cuda::ptx::tcgen05_alloc(cuda::ptx::cta_group_1, &pl.tmem, tcols),
            cuda::ptx::tcgen05_relinquish_alloc_permit(cuda::ptx::cta_group_1);
    __syncthreads();
    bool phase = false;
    const int sw = w.cols / Slices;
    const int beg = slice * sw;
    for (int k = beg; k < beg + sw; k += Stages * kDepth) {
        const int act = Compact ? Stages : min(Stages, (beg + sw - k) / kDepth);
        if (threadIdx.x == 0) {
            asm volatile(
                "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" ::"r"(rdy),
                "r"(as<unsigned>(act * kDepth * (Rows + kPCols)))
                : "memory");
#pragma unroll
            for (int i = 0; i < act; ++i)
                stage_ops(buf[i], am, wm, rdy, t, k + (i * kDepth));
        }
#pragma unroll
        for (int i = 0; i < act; ++i)
            stage_scales<Rows, coal>(buf[i], op, w, t, k + (i * kDepth));
        wait_stage(rdy, phase);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        cuda::ptx::tcgen05_fence_before_thread_sync(), __syncthreads(),
            cuda::ptx::tcgen05_fence_after_thread_sync();
        if (threadIdx.x == 0) {
#pragma unroll
            for (int i = 0; i < act; ++i)
                multiply(buf[i], pl.tmem, i, k != beg || i != 0);
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(bar)
                         : "memory");
        }
        wait_stage(bar, phase), phase = !phase, cuda::ptx::tcgen05_fence_after_thread_sync();
    }
    if constexpr (Slices == 2)
        store_split<Rows>(pl.tmem, op, w, t, slice);
    else
        store_proj<Rows, Quant>(op, w, t, pl.tmem);
    __syncthreads();
    if (threadIdx.x < kWarp)
        cuda::ptx::tcgen05_dealloc(cuda::ptx::cta_group_1, pl.tmem, tcols);
}
template <int Rows, bool Quant, bool Compact = false, int Slices = 1,
          int Stages = kStages<Rows, Compact>>
__global__ __launch_bounds__(kThreads) void project(const __grid_constant__ TensorMaps maps,
                                                    Operands op, Matrix w, int rows) {
    __shared__ Stage<Rows> buf[Stages];
    __shared__ Pipeline pl;
    const int gs = as<i32t>(gridDim.z);
    const int g = as<i32t>(blockIdx.z);
    const int gc = w.rows / gs;
    const int c = (g * gc) + ((as<i32t>(blockIdx.x) / Slices) * kPCols);
    project_tile<Rows, Quant, Compact, Slices>(
        &maps.act, &maps.w, op, w, {as<i32t>(blockIdx.y) * Rows, rows, c, (g + 1) * gc, g, gs}, buf,
        pl, as<i32t>(blockIdx.x) % Slices);
}
template <int Rows, int Slices = 1, int Stages = kStages<Rows>, bool RowTiles = false>
__global__ __launch_bounds__(kThreads) void project_pair(const __grid_constant__ TensorMaps maps,
                                                         const __grid_constant__ JoinedWeights pair,
                                                         Operands op, int rows) {
    __shared__ Stage<Rows> buf[Stages];
    __shared__ Pipeline pl;
    const int c = (as<i32t>(blockIdx.x) / Slices) * kPCols;
    const bool first = c < pair.first.weight.rows;
    const auto p = first ? pair.first : pair.second;
    op.bf16_out = static_cast<bf16*>(p.output);
    const PTile tile{
        RowTiles ? as<i32t>(blockIdx.y) * Rows : 0,
        rows,
        first ? c : c - pair.first.weight.rows,
        p.weight.rows,
        0,
        1,
    };
    project_tile<Rows, false, false, Slices, Stages>(&maps.act, first ? &maps.w : &pair.w2, op,
                                                     p.weight, tile, buf, pl,
                                                     as<i32t>(blockIdx.x) % Slices);
}
__global__ void quantize_prefill(PrefillIn p, i64t groups) {
    const i64t i = (as<i64t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    const i64t g = i / 8;
    if (g >= groups)
        return;
    const uint2 v = reinterpret_cast<const uint2*>(p.in)[i];
    const float a = __uint_as_float(v.x << 16);
    const float b = __uint_as_float(v.x & 0xffff0000U);
    const float c = __uint_as_float(v.y << 16);
    const float d = __uint_as_float(v.y & 0xffff0000U);
    float mx = fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d)));
    const unsigned mask = 0xffU << (threadIdx.x & 24U);
    for (int dlt = 4; dlt > 0; dlt /= 2)
        mx = fmaxf(mx, __shfl_xor_sync(mask, mx, dlt));
    const auto e = scale_exp(mx);
    const float inv = inv_scale(e);
    const unsigned lo = __nv_cvt_float2_to_fp8x2({a * inv, b * inv}, __NV_SATFINITE, __NV_E4M3);
    const unsigned hi = __nv_cvt_float2_to_fp8x2({c * inv, d * inv}, __NV_SATFINITE, __NV_E4M3);
    reinterpret_cast<unsigned*>(p.packed)[i] = lo | (hi << 16);
    if (i % 8 == 0)
        p.scales[g] = as<u8>(e);
}
bool warp_supports(const void* in, Matrix w, const void* out, Scalar out_t) {
    if (w.rows < 128 || w.rows % kCols != 0 || w.cols < 512 || w.cols % kTile != 0 ||
        uptr(in) % 4 != 0)
        return false;
    return w.format == WeightFormat::mxfp8 && out_t == Scalar::bf16
               ? (uptr(w.data) % 2 == 0 && uptr(out) % 4 == 0)
               : (w.format == WeightFormat::bf16 && out_t == Scalar::fp32 &&
                  uptr(w.data) % 4 == 0 && uptr(out) % 8 == 0);
}
template <int Warps>
cudaError_t launch_warp_tiles(const void* in, Matrix w, void* out, int n, cudaStream_t s) {
    const dim3 g(((w.rows - 1) / (Warps * kCols)) + 1, ((n - 1) / kHalf) + 1);
    const auto* a = static_cast<const bf16*>(in);
    w.format == WeightFormat::mxfp8
        ? warp_project<true, Warps><<<g, Warps * 32, 0, s>>>(a, w, out, n)
        : warp_project<false, Warps><<<g, Warps * 32, 0, s>>>(a, w, out, n);
    return cudaGetLastError();
}
__global__ void bf16_skinny_linear_kernel(const bf16* in, Matrix w, void* out, i32t n,
                                          Scalar out_t) {
    const i32t row = as<i32t>(blockIdx.x);
    const i32t col = (as<i32t>(blockIdx.y) * 8) + as<i32t>(threadIdx.x / kWarp);
    if (row >= n || col >= w.rows)
        return;
    const i32t lane = as<i32t>(threadIdx.x % kWarp);
    const i32t k8 = w.cols / 8;
    const auto* x4 = reinterpret_cast<const uint4*>(in + (as<i64t>(row) * w.cols));
    const auto* w4 =
        reinterpret_cast<const uint4*>(static_cast<const bf16*>(w.data) + (as<i64t>(col) * w.cols));
    float acc = 0.0F;
    for (i32t i = lane; i < k8; i += kWarp) {
        const uint4 xv = x4[i];
        const uint4 wv = w4[i];
        const uint32_t xs[4]{xv.x, xv.y, xv.z, xv.w};
        const uint32_t ws[4]{wv.x, wv.y, wv.z, wv.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc = fmaf(__uint_as_float(xs[j] << 16U), __uint_as_float(ws[j] << 16U), acc);
            acc = fmaf(__uint_as_float(xs[j] & 0xffff0000U), __uint_as_float(ws[j] & 0xffff0000U),
                       acc);
        }
    }
    for (int d = 16; d > 0; d /= 2)
        acc += __shfl_xor_sync(0xffffffffU, acc, d);
    if (lane == 0)
        store_scalar(out, (as<i64t>(row) * w.rows) + col, out_t, acc);
}
int sm100_count();
cudaError_t launch_linear(const void* in, Matrix w, void* out, i32t n, Scalar in_t, i32t grps,
                          Scalar out_t, cudaStream_t s) {
    if (n == 0)
        return cudaSuccess;
    const bool q = w.format == WeightFormat::mxfp8;
    if (n < 0 || grps <= 0 || grps > 65535 || in == nullptr || w.data == nullptr ||
        out == nullptr || w.rows <= 0 || w.cols <= 0 || w.rows % grps != 0 ||
        in_t != Scalar::bf16 || (q && (w.scales == nullptr || w.cols % 32 != 0)))
        return cudaErrorInvalidValue;
    const i32t cols = w.rows / grps;
    if (grps == 1 && w.format == WeightFormat::bf16 && w.rows <= 64 && w.cols % 8 == 0 &&
        uptr(in) % 16 == 0 && uptr(w.data) % 16 == 0) {
        if (n >= 128 && w.cols >= 512 && w.cols % 64 == 0 &&
            (out_t == Scalar::bf16 || out_t == Scalar::fp32) && sm100_count() != 0)
            return detail::launch_bf16_skinny_mma(in, w, out, n, out_t, s);
        bf16_skinny_linear_kernel<<<dim3(n, ((w.rows - 1) / 8) + 1), 256, 0, s>>>(
            static_cast<const bf16*>(in), w, out, n, out_t);
        return cudaGetLastError();
    }
    if (grps == 1 && n >= expert_tensor_min_rows && n < 128 && warp_supports(in, w, out, out_t))
        return n < 64 ? launch_warp_tiles<1>(in, w, out, n, s)
                      : launch_warp_tiles<2>(in, w, out, n, s);
    const auto* a = static_cast<const bf16*>(in);
    if (n < expert_tensor_min_rows && cols >= 256 && out_t == Scalar::bf16 && q &&
        w.cols <= kVecMaxW && uptr(w.data) % 2 == 0)
        packed_mxfp8_vector_kernel<<<dim3(((cols - 1) / (kThreads / kVecLanes)) + 1, n, grps),
                                     kThreads, 0, s>>>(a, w, static_cast<bf16*>(out), n);
    else if (n < expert_tensor_min_rows)
        vector_linear_kernel<<<dim3(((cols - 1) / (kThreads / 32)) + 1, n, grps), kThreads, 0, s>>>(
            a, w, out, n, out_t, q);
    else
        tensor_linear_kernel<<<dim3(((cols - 1) / kTile) + 1, ((n - 1) / kTile) + 1, grps),
                               kThreads, 0, s>>>(a, w, out, n, out_t);
    return cudaGetLastError();
}
int sm100_count() {
    CUcontext ctx = nullptr;
    if (cuCtxGetCurrent(&ctx) != CUDA_SUCCESS || ctx == nullptr)
        return 0;
    thread_local CUcontext cached = nullptr;
    thread_local int sms = 0;
    if (ctx != cached) {
        CUdevice dev = 0;
        const auto attr = [&](CUdevice_attribute a) {
            int v = -1;
            return cuDeviceGetAttribute(&v, a, dev) == CUDA_SUCCESS ? v : -1;
        };
        sms = cuCtxGetDevice(&dev) == CUDA_SUCCESS &&
                      attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR) == 10 &&
                      attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR) == 0
                  ? std::max(0, attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT))
                  : 0,
        cached = ctx;
    }
    return sms;
}
struct Bf16GemmKey {
    const void *in, *w, *out;
    int wr, wc, n, sms, dev;
    bool operator==(const Bf16GemmKey&) const = default;
};
struct Bf16GemmHash {
    size_t operator()(const Bf16GemmKey& k) const noexcept {
        size_t h = uptr(k.in) ^ (uptr(k.w) * 0x9e3779b97f4a7c15ULL) ^ (uptr(k.out) >> 3);
        h ^= (static_cast<size_t>(k.wr) << 32) ^ (static_cast<size_t>(k.wc) << 16) ^
             (static_cast<size_t>(k.n) << 4) ^ static_cast<size_t>(k.dev);
        return h;
    }
};
template <typename Out, int Align>
cudaError_t run_bf16_gemm(const void* in, Matrix w, int sms, void* out, i32t n, cudaStream_t s) {
    using namespace cutlass;
    using Bf = bfloat16_t;
    using Col = layout::ColumnMajor;
    using Tile = cute::Shape<cute::_256, cute::_128, cute::_64>;
    using Cl = cute::Shape<cute::_2, cute::_1, cute::_1>;
    using Ep = epilogue::collective::CollectiveBuilder<
        arch::Sm100, arch::OpClassTensorOp, Tile, Cl, epilogue::collective::EpilogueTileAuto, float,
        float, void, Col, Align, Out, Col, Align, epilogue::TmaWarpSpecialized2Sm>::CollectiveOp;
    using Ml = gemm::collective::CollectiveBuilder<
        arch::Sm100, arch::OpClassTensorOp, Bf, layout::RowMajor, 8, Bf, Col, 8, float, Tile, Cl,
        gemm::collective::StageCountAutoCarveout<sizeof(typename Ep::SharedStorage)>,
        gemm::KernelTmaWarpSpecialized2SmSm100>::CollectiveOp;
    using K = gemm::kernel::GemmUniversal<cute::Shape<int, int, int, int>, Ml, Ep,
                                          gemm::PersistentScheduler>;
    using Gemm = gemm::device::GemmUniversalAdapter<K>;
    int dev = 0;
    if (const auto e = cudaGetDevice(&dev); e != cudaSuccess)
        return e;
    static std::mutex mu;
    static std::unordered_map<Bf16GemmKey, std::shared_ptr<Gemm>, Bf16GemmHash> cache;
    const Bf16GemmKey key{in, w.data, out, w.rows, w.cols, n, sms, dev};
    std::shared_ptr<Gemm> gemm;
    {
        const std::scoped_lock lock(mu);
        if (const auto it = cache.find(key); it != cache.end())
            gemm = it->second;
    }
    if (!gemm) {
        typename Gemm::Arguments args{};
        args.mode = gemm::GemmUniversalMode::kGemm,
        args.problem_shape = cute::make_shape(w.rows, n, w.cols, 1),
        args.mainloop.ptr_A = static_cast<const Bf*>(w.data),
        args.mainloop.dA = cute::make_int_tuple_from<typename K::StrideA>(w.cols, 0),
        args.mainloop.ptr_B = static_cast<const Bf*>(in),
        args.mainloop.dB = cute::make_int_tuple_from<typename K::StrideB>(w.cols, 0),
        args.epilogue.ptr_D = static_cast<Out*>(out),
        args.epilogue.dC = cute::make_int_tuple_from<typename K::StrideC>(w.rows, 0),
        args.epilogue.dD = cute::make_int_tuple_from<typename K::StrideD>(w.rows, 0),
        args.epilogue.thread.alpha = 1.0F, args.epilogue.thread.beta = 0.0F,
        args.hw_info.device_id = dev, args.hw_info.sm_count = sms,
        args.scheduler.max_swizzle_size = 1,
        args.hw_info.cluster_shape = args.hw_info.cluster_shape_fallback = dim3(2, 1, 1);
        auto built = std::make_shared<Gemm>();
        if (built->initialize(args, nullptr, nullptr) != Status::kSuccess)
            return cudaErrorLaunchFailure;
        const std::scoped_lock lock(mu);
        if (cache.size() >= 1024)
            cache.clear();
        gemm = cache.emplace(key, std::move(built)).first->second;
    }
    return gemm->run(s) == Status::kSuccess ? cudaSuccess : cudaErrorLaunchFailure;
}
struct TmapKey {
    const void* data;
    int cols, d1, d2, rows;
    bool operator==(const TmapKey&) const = default;
};
struct TmapHash {
    size_t operator()(const TmapKey& k) const noexcept {
        return uptr(k.data) ^ (static_cast<size_t>(k.cols) * 0x9e3779b97f4a7c15ULL) ^
               (static_cast<size_t>(k.d1) << 20) ^ (static_cast<size_t>(k.d2) << 8) ^
               static_cast<size_t>(k.rows);
    }
};
template <int Rows> cudaError_t encode_tmap(CUtensorMap& map, MapSpec m) {
    static std::mutex mu;
    static std::unordered_map<TmapKey, CUtensorMap, TmapHash> cache;
    const TmapKey key{m.data, m.cols, m.d1, m.d2, Rows};
    {
        const std::scoped_lock lock(mu);
        if (const auto it = cache.find(key); it != cache.end()) {
            map = it->second;
            return cudaSuccess;
        }
    }
    const auto w = as<cuuint64_t>(m.cols);
    const bool is3d = m.d2 > 0;
    const cuuint64_t shape[]{w, as<cuuint64_t>(m.d1), as<cuuint64_t>(m.d2)};
    const cuuint64_t stride[]{w, w * as<cuuint64_t>(m.d1)};
    const cuuint32_t tile[]{kDepth, is3d ? 1U : kPCols, as<cuuint32_t>(Rows)};
    const cuuint32_t strides[]{1, 1, 1};
    if (cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, is3d ? 3 : 2,
                               reinterpret_cast<void*>(uptr(m.data)), shape, stride, tile, strides,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                               is3d ? CU_TENSOR_MAP_L2_PROMOTION_NONE
                                    : CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    const std::scoped_lock lock(mu);
    if (cache.size() >= 32768)
        cache.clear();
    cache.emplace(key, map);
    return cudaSuccess;
}
cudaError_t pack_act(PrefillIn p, i64t vals, cudaStream_t s) {
    quantize_prefill<<<((vals - 1) / (256 * 4LL)) + 1, 256, 0, s>>>(p, vals / kTile);
    return cudaGetLastError();
}
template <int Slices, typename Kernel, typename... Args>
cudaError_t dispatch(dim3 grid, cudaStream_t s, Kernel k, Args... args) {
    if constexpr (Slices == 2) {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeClusterDimension, attr.val.clusterDim = {Slices, 1, 1};
        const cudaLaunchConfig_t cfg{grid, dim3(kThreads), 0, s, &attr, 1};
        return cudaLaunchKernelEx(&cfg, k, args...);
    }
    k<<<grid, kThreads, 0, s>>>(args...);
    return cudaGetLastError();
}
template <int Rows, bool Compact = false, int Slices = 1, int Stages = kStages<Rows, Compact>>
cudaError_t launch_tile(Operands op, Matrix w, int n, int grps, cudaStream_t s,
                        PrefillIn pre = PrefillIn{}) {
    TensorMaps maps{};
    auto st = encode_tmap<Rows>(maps.act, {op.values, w.cols, grps, n});
    if (st == cudaSuccess)
        st = encode_tmap<kPCols>(maps.w, {w.data, w.cols, w.rows, 0});
    if (st == cudaSuccess && pre.in != nullptr)
        st = pack_act(pre, as<i64t>(n) * grps * w.cols, s);
    if (st != cudaSuccess)
        return st;
    const dim3 g(((((w.rows / grps) - 1) / kPCols) + 1) * Slices, ((n - 1) / Rows) + 1, grps);
    return op.bf16_out == nullptr
               ? dispatch<1>(g, s, project<Rows, true, Compact>, maps, op, w, n)
               : dispatch<Slices>(g, s, project<Rows, false, Compact, Slices, Stages>, maps, op, w,
                                  n);
}
template <int Rows, int Slices = 1, int Stages = kStages<Rows>, bool RowTiles = false>
cudaError_t launch_pair(PrefillIn src, Bf16Projection f, Bf16Projection g, int n, cudaStream_t s) {
    TensorMaps maps{};
    JoinedWeights pair{{}, f, g};
    auto st = encode_tmap<Rows>(maps.act, {src.packed, f.weight.cols, 1, n});
    if (st == cudaSuccess)
        st = encode_tmap<kPCols>(maps.w, {f.weight.data, f.weight.cols, f.weight.rows, 0});
    if (st == cudaSuccess)
        st = encode_tmap<kPCols>(pair.w2, {g.weight.data, g.weight.cols, g.weight.rows, 0});
    if (st == cudaSuccess)
        st = pack_act(src, as<i64t>(n) * f.weight.cols, s);
    if (st != cudaSuccess)
        return st;
    const dim3 gr(((f.weight.rows / kPCols) + (g.weight.rows / kPCols)) * Slices,
                  RowTiles ? ((n - 1) / Rows) + 1 : 1);
    return dispatch<Slices>(gr, s, project_pair<Rows, Slices, Stages, RowTiles>, maps, pair,
                            Operands{src.packed, src.scales, nullptr, nullptr, nullptr}, n);
}
cudaError_t launch_decode_wo(Operands op, Matrix w, i32t n, cudaStream_t s) {
    if (n == 6)
        return launch_tile<8, false, 2, 8>(op, w, n, 1, s);
    if (n == 12)
        return launch_tile<16, false, 2, 8>(op, w, n, 1, s);
    if (n <= 8)
        return launch_tile<8, false, 2>(op, w, n, 1, s);
    if (n <= 16)
        return launch_tile<16, false, 2>(op, w, n, 1, s);
    return launch_tile<32, false, 2>(op, w, n, 1, s);
}
cudaError_t launch_mxfp8_impl(const u8* in, const u8* in_sc, Matrix w, u8* out, u8* out_sc,
                              void* bf16_out, i32t n, i32t grps, cudaStream_t s) {
    if (n == 0)
        return cudaSuccess;
    if (n < 0 || grps <= 0 || grps > 65535 || in == nullptr || in_sc == nullptr ||
        w.data == nullptr || w.scales == nullptr || w.format != WeightFormat::mxfp8 ||
        w.rows <= 0 || w.cols < 128 || w.cols % 128 != 0 || w.rows % grps != 0 ||
        (bf16_out == nullptr && (out == nullptr || out_sc == nullptr)))
        return cudaErrorInvalidValue;
    const Operands op{in, in_sc, out, out_sc, static_cast<bf16*>(bf16_out)};
    if (n <= 32 && grps == 1 && op.bf16_out != nullptr && w.rows == 5120 &&
        (w.cols == 8192 || w.cols == 4096 || w.cols == 2048))
        return launch_decode_wo(op, w, n, s);
    const int ct = ((w.rows - 1) / kPCols) + 1;
    const int rt = ((n - 1) / 32) + 1;
    if (n > 32 && rt <= 3 && grps == 1 && op.bf16_out != nullptr &&
        w.cols >= 4 * kBf16Stages * kDepth && w.cols % (kBf16Stages * kDepth) == 0 &&
        ct <= 128 / rt)
        return launch_tile<32, false, 1, kBf16Stages>(op, w, n, grps, s);
    if (n >= 512 && n <= 1024)
        return launch_tile<kPreRows>(op, w, n, grps, s);
    if (n <= 16 && (grps == 8 || grps == 4 || grps == 2) && w.rows == grps * 1024 &&
        w.cols == 4096 && op.bf16_out == nullptr)
        return n <= 8 ? launch_tile<8, true>(op, w, n, grps, s)
                      : launch_tile<16, true>(op, w, n, grps, s);
    if (n <= 8)
        return launch_tile<8>(op, w, n, grps, s);
    if (n <= 16)
        return launch_tile<16>(op, w, n, grps, s);
    return launch_tile<32>(op, w, n, grps, s);
}
}
cudaError_t linear(const void* in, Matrix w, void* out, int32_t n, Scalar in_t, Scalar out_t,
                   cudaStream_t s) {
    return launch_linear(in, w, out, n, in_t, 1, out_t, s);
}
cudaError_t dspark_output_mxfp8(const void* in, Matrix w, void* out, int32_t n, void* ws,
                                size_t bytes, cudaStream_t s) {
    if (n < 45 || n > 75 || w.rows != 5120 || w.cols != 8192 || w.format != WeightFormat::mxfp8 ||
        w.data == nullptr || w.scales == nullptr || in == nullptr || out == nullptr ||
        ws == nullptr || uptr(ws) % alignof(uint4) != 0 ||
        !warp_supports(in, w, out, Scalar::bf16) || bytes < as<size_t>(n) * w.cols * sizeof(bf16))
        return cudaErrorInvalidValue;
    auto* st = static_cast<bf16*>(ws);
    prepare_stock_input<<<(n * w.cols) / 32 / 64, 256, 0, s>>>(static_cast<const bf16*>(in), st);
    if (const auto err = cudaGetLastError(); err != cudaSuccess)
        return err;
    project_prepared<<<dim3(w.rows / 16, ((n - 1) / 32) + 1), 64, 0, s>>>(st, w, out, n);
    return cudaGetLastError();
}
cudaError_t linear_bf16(const void* in, Matrix w, void* out, int32_t n, Scalar out_t,
                        cudaStream_t s) {
    if (n == 0)
        return cudaSuccess;
    if (n < 0 || in == nullptr || w.data == nullptr || out == nullptr ||
        w.format != WeightFormat::bf16 || w.rows <= 0 || w.cols <= 0)
        return cudaErrorInvalidValue;
    if (const int sms = w.rows >= 512 ? sm100_count() : 0;
        sms != 0 && w.rows % 8 == 0 && w.cols >= 64 && w.cols % 8 == 0 &&
        ((uptr(in) | uptr(w.data) | uptr(out)) & 15U) == 0)
        return out_t == Scalar::fp32 ? run_bf16_gemm<float, 4>(in, w, sms, out, n, s)
                                     : run_bf16_gemm<cutlass::bfloat16_t, 8>(in, w, sms, out, n, s);
    return linear(in, w, out, n, Scalar::bf16, out_t, s);
}
cudaError_t quantize_prefill_mxfp8(const void* in, uint8_t* pk, uint8_t* sc, int64_t vals,
                                   cudaStream_t s) {
    return vals == 0 ? cudaSuccess : pack_act({static_cast<const bf16*>(in), pk, sc}, vals, s);
}
cudaError_t linear_prefill_mxfp8(const void* in, Matrix w, void* out, int32_t n, uint8_t* pk,
                                 uint8_t* sc, cudaStream_t s, int32_t grps, int32_t max_rows) {
    const bool valid = n > 0 && n <= max_rows && grps > 0 && w.rows > 0 && w.rows % grps == 0 &&
                       w.cols >= 128 && w.cols % 128 == 0 && w.format == WeightFormat::mxfp8 &&
                       in != nullptr && out != nullptr && pk != nullptr && sc != nullptr &&
                       w.data != nullptr && w.scales != nullptr && uptr(in) % sizeof(uint2) == 0 &&
                       uptr(sc) % sizeof(unsigned) == 0 && uptr(w.scales) % sizeof(unsigned) == 0;
    if (!valid)
        return launch_linear(in, w, out, n, Scalar::bf16, grps, Scalar::bf16, s);
    const Operands op{pk, sc, nullptr, nullptr, static_cast<bf16*>(out)};
    const PrefillIn src{static_cast<const bf16*>(in), pk, sc};
    if (grps == 1 && w.rows == 5120 && (w.cols == 8192 || w.cols == 4096 || w.cols == 2048)) {
        if (n <= 8)
            return launch_tile<8, false, 2>(op, w, n, grps, s, src);
        if (n <= 16)
            return launch_tile<16, false, 2>(op, w, n, grps, s, src);
        if (n <= 32)
            return launch_tile<32, false, 2>(op, w, n, grps, s, src);
        if (n <= 96)
            return launch_tile<32, false, 1, kBf16Stages>(op, w, n, grps, s, src);
    }
    if (n <= 8)
        return launch_tile<8>(op, w, n, grps, s, src);
    if (n <= 16)
        return launch_tile<16>(op, w, n, grps, s, src);
    if (grps > 1)
        return launch_tile<32>(op, w, n, grps, s, src);
    if (n > 16 && n <= 128 && w.rows == 5120 && w.cols == 15360)
        return launch_tile<32, false, 2, kBf16Stages>(op, w, n, grps, s, src);
    return launch_tile<kPreRows>(op, w, n, grps, s, src);
}
cudaError_t linear_pair_mxfp8(const void* in, Bf16Projection f, Bf16Projection g, int32_t n,
                              uint8_t* pk, uint8_t* sc, cudaStream_t s) {
    const auto ok = [](Bf16Projection p) {
        const auto& w = p.weight;
        return w.rows > 0 && w.rows % 128 == 0 && w.cols >= 128 && w.cols % 128 == 0 &&
               w.format == WeightFormat::mxfp8 && p.output != nullptr && w.data != nullptr &&
               w.scales != nullptr && uptr(w.scales) % sizeof(unsigned) == 0;
    };
    const bool qkv = f.weight.rows == qkv_projection_query_rank && g.weight.rows == head_width &&
                     f.weight.cols == qkv_projection_input_width &&
                     g.weight.cols == qkv_projection_input_width;
    const bool wide =
        qkv && n >= retained_projection_pair_min_rows && n <= retained_projection_pair_max_rows;
    if (n > 0 && (n <= compact_projection_pair_rows || wide) && f.weight.cols == g.weight.cols &&
        in != nullptr && pk != nullptr && sc != nullptr && uptr(in) % sizeof(uint2) == 0 &&
        uptr(sc) % sizeof(unsigned) == 0 && ok(f) && ok(g)) {
        const PrefillIn src{static_cast<const bf16*>(in), pk, sc};
        if (wide)
            return launch_pair<32, 2, kBf16Stages, true>(src, f, g, n, s);
        if (n <= 8)
            return qkv ? launch_pair<8, 2>(src, f, g, n, s) : launch_pair<8>(src, f, g, n, s);
        if (n <= 16)
            return qkv ? launch_pair<16, 2>(src, f, g, n, s) : launch_pair<16>(src, f, g, n, s);
        if (n <= 32 && qkv)
            return launch_pair<32, 2, kBf16Stages>(src, f, g, n, s);
        return launch_pair<32>(src, f, g, n, s);
    }
    if (const auto st = linear_prefill_mxfp8(in, f.weight, f.output, n, pk, sc, s);
        st != cudaSuccess)
        return st;
    return linear_prefill_mxfp8(in, g.weight, g.output, n, pk, sc, s);
}
cudaError_t grouped_linear_mxfp8(const uint8_t* in, const uint8_t* in_sc, Matrix w, uint8_t* out,
                                 uint8_t* out_sc, int32_t n, int32_t grps, cudaStream_t s) {
    return launch_mxfp8_impl(in, in_sc, w, out, out_sc, nullptr, n, grps, s);
}
cudaError_t linear_mxfp8(const uint8_t* in, const uint8_t* in_sc, Matrix w, void* out, int32_t n,
                         cudaStream_t s) {
    return launch_mxfp8_impl(in, in_sc, w, nullptr, nullptr, out, n, 1, s);
}
}
