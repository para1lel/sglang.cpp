#include "sglang/ops/deepseek_v41.h"
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <mma.h>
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
using i32t = int32_t;
using i64t = int64_t;
template <class T> __host__ __device__ constexpr i32t i32(T v) {
    return static_cast<i32t>(v);
}
template <class T> __host__ __device__ constexpr i64t i64(T v) {
    return static_cast<i64t>(v);
}
__host__ __device__ inline uintptr_t uptr(const void* p) {
    return reinterpret_cast<uintptr_t>(p);
}
constexpr int kTile = 32, kHalf = 16, kCols = 8, kThreads = 128, kVecLanes = 16, kVecMaxW = 5120;
struct Frag {
    unsigned p[4];
};
struct ScaleBits {
    unsigned v;
};
__device__ float static_scale(uint8_t e) {
    return e == 255 ? CUDART_NAN_F
                    : __uint_as_float(static_cast<uint32_t>(e) << 23) + (e == 0 ? 0x1p-127F : 0.0F);
}
__device__ unsigned act_exp(float mx) {
    const auto s = __float_as_uint(fmaxf(mx, 1.e-4F) * (1.0F / 448.0F));
    return ((s + 0x007fffffU) & 0x7f800000U) >> 23;
}
__device__ float quantize_warp(float val) {
    float mx = fabsf(val);
    for (int32_t d = 16; d > 0; d /= 2)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, d));
    const float sc = __uint_as_float(act_exp(mx) << 23);
    return static_cast<float>(__nv_fp8_e4m3(val / sc)) * sc;
}
__device__ float load_weight(Matrix w, int32_t r, int32_t c) {
    const int64_t off = (i64(r) * w.cols) + c;
    if (w.format == WeightFormat::bf16)
        return __bfloat162float(static_cast<const bf16*>(w.data)[off]);
    __nv_fp8_e4m3 v{};
    v.__x = static_cast<const uint8_t*>(w.data)[off];
    return static_cast<float>(v) *
           static_scale(w.scales[(i64(r / kTile) * (w.cols / kTile)) + (c / kTile)]);
}
__device__ void store_scalar(void* data, int64_t off, Scalar type, float v) {
    if (type == Scalar::fp32)
        static_cast<float*>(data)[off] = v;
    else
        static_cast<bf16*>(data)[off] = __float2bfloat16(v);
}
__device__ unsigned dequant_fp8_pair(uint16_t codes, ScaleBits scale_bits) {
    unsigned res = 0;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(res) : "h"(codes));
    asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(res) : "r"(scale_bits.v));
    return res;
}
template <bool Quant> __device__ Frag load_act(const bf16* addr, bool live) {
    Frag r{};
    float mx = 0.0F;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const unsigned b = live ? *reinterpret_cast<const unsigned*>(addr + (i64(s) * 8)) : 0U;
        r.p[s] = b;
        if constexpr (Quant)
            mx = fmaxf(mx, fmaxf(fabsf(__uint_as_float(b << 16)),
                                 fabsf(__uint_as_float(b & 0xffff0000U))));
    }
    if constexpr (Quant) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, 2, 4));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, 1, 4));
        const unsigned exp = act_exp(mx);
        const float inv = exp == 255 ? 0.0F : __uint_as_float((254U - exp) << 23);
        const unsigned sc = (exp << 7) * 0x10001U;
#pragma unroll
        for (auto& b : r.p) {
            const float2 s2{__uint_as_float(b << 16) * inv, __uint_as_float(b & 0xffff0000U) * inv};
            b = dequant_fp8_pair(__nv_cvt_float2_to_fp8x2(s2, __NV_SATFINITE, __NV_E4M3), {sc});
        }
    }
    return r;
}
template <bool Quant> __device__ Frag load_w(Matrix w, int col, int k) {
    Frag r{};
    const int64_t off = (i64(col) * w.cols) + k;
    if constexpr (Quant) {
        const auto* d = static_cast<const uint8_t*>(w.data) + off;
        const uint8_t e = w.scales[(i64(col / kTile) * (w.cols / kTile)) + (k / kTile)];
        unsigned sb = e == 0 ? 0x40U : unsigned{e} << 7;
        if (e == 255)
            sb = __float_as_uint(CUDART_NAN_F) >> 16;
#pragma unroll
        for (int s = 0; s < 4; ++s)
            r.p[s] = dequant_fp8_pair(*reinterpret_cast<const uint16_t*>(d + (i64(s) * 8)),
                                      {sb * 0x10001U});
    } else {
        const auto* d = static_cast<const bf16*>(w.data) + off;
#pragma unroll
        for (int s = 0; s < 4; ++s)
            r.p[s] = *reinterpret_cast<const unsigned*>(d + (i64(s) * 8));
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
template <bool Quant> __device__ void store_pair(void* out, int64_t idx, const float* acc) {
    if constexpr (Quant)
        reinterpret_cast<__nv_bfloat162*>(static_cast<bf16*>(out) + idx)[0] =
            __floats2bfloat162_rn(acc[0], acc[1]);
    else
        reinterpret_cast<float2*>(static_cast<float*>(out) + idx)[0] = {acc[0], acc[1]};
}
template <bool Quant, int Warps>
__global__ void warp_project(const bf16* input, Matrix w, void* output, int rows) {
    const int lane = i32(threadIdx.x % 32);
    const int col = ((i32(blockIdx.x) * Warps) + i32(threadIdx.x / 32)) * kCols;
    if (col >= w.rows)
        return;
    const int r0 = (i32(blockIdx.y) * kHalf) + (lane / 4);
    const int r1 = r0 + 8;
    const int ch = (lane % 4) * 2;
    const auto* a0 = input + (i64(r0 < rows ? r0 : 0) * w.cols) + ch;
    const auto* a1 = input + (i64(r1 < rows ? r1 : 0) * w.cols) + ch;
    float acc[4]{};
#pragma unroll 4
    for (int k = 0; k < w.cols; k += kTile)
        mma16816(acc, load_act<Quant>(a0 + k, r0 < rows), load_act<Quant>(a1 + k, r1 < rows),
                 load_w<Quant>(w, col + (lane / 4), k + ch));
    if (r0 < rows)
        store_pair<Quant>(output, (i64(r0) * w.rows) + col + ch, acc);
    if (r1 < rows)
        store_pair<Quant>(output, (i64(r1) * w.rows) + col + ch, acc + 2);
}
__global__ void prepare_stock_input(const bf16* input, bf16* output) {
    const int lane = i32(threadIdx.x);
    const int grp = (i32(blockIdx.x) * (i32(blockDim.x) / 4)) + (lane / 4);
    const int64_t base = i64(grp) * kTile;
    const auto act = load_act<true>(input + base + (i64(lane % 4) * 2), true);
    reinterpret_cast<uint4*>(output + base)[lane % 4] =
        make_uint4(act.p[0], act.p[1], act.p[2], act.p[3]);
}
__global__ void project_prepared(const bf16* input, Matrix w, void* output, int rows) {
    const int lane = i32(threadIdx.x) % 32;
    const int col = ((i32(blockIdx.x) * 2) + (i32(threadIdx.x) / 32)) * kCols;
    const int ch = (lane % 4) * 2;
    const int first = (i32(blockIdx.y) * kTile) + (lane / 4);
    float sums[2][4]{};
    const auto lvec = [&](int r, int k) -> Frag {
        const uint4 v =
            r < rows
                ? *reinterpret_cast<const uint4*>(input + (i64(r) * w.cols) + (i64(ch) * 4) + k)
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
            store_pair<true>(output, (i64(r0) * w.rows) + col + ch, sums[m]);
        if (r0 + 8 < rows)
            store_pair<true>(output, (i64(r0 + 8) * w.rows) + col + ch, sums[m] + 2);
    }
}
__global__ void tensor_linear_kernel(const bf16* input, Matrix w, void* output, i32t rows,
                                     Scalar out_t) {
    using namespace nvcuda;
    alignas(32) __shared__ bf16 a[kTile][kTile];
    alignas(32) __shared__ bf16 b[kTile][kTile];
    alignas(32) __shared__ float c[kTile][kTile];
    const int groups = i32(gridDim.z);
    const int group = i32(blockIdx.z);
    const int cols = w.rows / groups;
    const int m = i32(blockIdx.y) * kTile;
    const int n = i32(blockIdx.x) * kTile;
    const int wm = (i32(threadIdx.x / 32) / 2) * kHalf;
    const int wn = (i32(threadIdx.x / 32) % 2) * kHalf;
    wmma::fragment<wmma::accumulator, kHalf, kHalf, kHalf, float> acc;
    wmma::fill_fragment(acc, 0.0F);
    for (int k = 0; k < w.cols; k += kTile) {
        for (int x = i32(threadIdx.x); x < kTile * kTile; x += kThreads) {
            const int r = x / kTile;
            const int j = x % kTile;
            const float v =
                m + r < rows && k + j < w.cols
                    ? __bfloat162float(input[(((i64(m + r) * groups) + group) * w.cols) + k + j])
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
            wmma::load_matrix_sync(l, &a[wm][in], kTile);
            wmma::load_matrix_sync(r, &b[wn][in], kTile);
            wmma::mma_sync(acc, l, r, acc);
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(&c[wm][wn], acc, kTile, wmma::mem_row_major);
    __syncthreads();
    for (int x = i32(threadIdx.x); x < kTile * kTile; x += kThreads)
        if (m + (x / kTile) < rows && n + (x % kTile) < cols)
            store_scalar(output,
                         (i64(m + (x / kTile)) * w.rows) + (i64(group) * cols) + n + (x % kTile),
                         out_t, c[x / kTile][x % kTile]);
}
__global__ void vector_linear_kernel(const bf16* input, Matrix w, void* output, i32t rows,
                                     Scalar out_t, bool quant) {
    const int groups = i32(gridDim.z);
    const int group = i32(blockIdx.z);
    const int cols = w.rows / groups;
    const int row = i32(blockIdx.y);
    const int col = (i32(blockIdx.x) * (kThreads / 32)) + (i32(threadIdx.x) / 32);
    if (col >= cols || row >= rows)
        return;
    const int lane = i32(threadIdx.x % 32);
    const i64t off = ((i64(row) * groups) + group) * w.cols;
    float sum = 0.0F;
    for (int k = lane; k < w.cols; k += 32) {
        const float v = __bfloat162float(input[off + k]);
        sum = fmaf(quant ? quantize_warp(v) : v, load_weight(w, (group * cols) + col, k), sum);
    }
    for (int d = 16; d > 0; d /= 2)
        sum += __shfl_down_sync(0xffffffffU, sum, d);
    if (lane == 0)
        store_scalar(output, (i64(row) * w.rows) + (i64(group) * cols) + col, out_t, sum);
}
__global__ void packed_mxfp8_vector_kernel(const bf16* input, Matrix w, bf16* output, i32t rows) {
    __shared__ float act[kVecMaxW];
    const int groups = i32(gridDim.z);
    const int group = i32(blockIdx.z);
    const int cols = w.rows / groups;
    const int row = i32(blockIdx.y);
    if (row >= rows)
        return;
    const auto* rin = input + (((i64(row) * groups) + group) * w.cols);
    for (int k = i32(threadIdx.x); k < w.cols; k += kThreads)
        act[k] = quantize_warp(__bfloat162float(rin[k]));
    __syncthreads();
    const int col = (i32(blockIdx.x) * (kThreads / kVecLanes)) + (i32(threadIdx.x) / kVecLanes);
    const auto active = __ballot_sync(0xffffffffU, static_cast<int>(col < cols));
    if (col >= cols)
        return;
    const int lane = i32(threadIdx.x) % kVecLanes;
    const i64t wr = (i64(group) * cols) + col;
    const auto* pk = static_cast<const uint16_t*>(w.data) + (wr * (w.cols / 2));
    const auto* sc = w.scales + ((wr / kTile) * (w.cols / kTile));
    float2 acc{0.0F, 0.0F};
#pragma unroll 4
    for (int b = 0; b < w.cols / 32; ++b) {
        unsigned pair = 0;
        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(pair) : "h"(pk[(b * kVecLanes) + lane]));
        const float s = static_scale(sc[b]);
        acc.x = fmaf(act[(b * 32) + (lane * 2)], __uint_as_float(pair << 16) * s, acc.x);
        acc.y =
            fmaf(act[(b * 32) + (lane * 2) + 1], __uint_as_float(pair & 0xffff0000U) * s, acc.y);
    }
    for (int d = 8; d > 0; d /= 2)
        acc.x += __shfl_down_sync(active, acc.x, d, kVecLanes),
            acc.y += __shfl_down_sync(active, acc.y, d, kVecLanes);
    if (lane == 0)
        output[(i64(row) * w.rows) + wr] = __float2bfloat16(acc.x + acc.y);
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
cudaError_t launch_warp_tiles(const void* in, Matrix w, void* out, int rows, cudaStream_t s) {
    const dim3 grid(((w.rows - 1) / (Warps * kCols)) + 1, ((rows - 1) / kHalf) + 1);
    const auto* a = static_cast<const bf16*>(in);
    if (w.format == WeightFormat::mxfp8)
        warp_project<true, Warps><<<grid, Warps * 32, 0, s>>>(a, w, out, rows);
    else
        warp_project<false, Warps><<<grid, Warps * 32, 0, s>>>(a, w, out, rows);
    return cudaGetLastError();
}
cudaError_t launch_linear(const void* input, Matrix w, void* output, int32_t rows, Scalar in_t,
                          int32_t groups, Scalar out_t, cudaStream_t stream) {
    if (rows == 0)
        return cudaSuccess;
    const bool quant = w.format == WeightFormat::mxfp8;
    if (rows < 0 || groups <= 0 || groups > 65535 || input == nullptr || w.data == nullptr ||
        output == nullptr || w.rows <= 0 || w.cols <= 0 || w.rows % groups != 0 ||
        in_t != Scalar::bf16 || (quant && (w.scales == nullptr || w.cols % 32 != 0)))
        return cudaErrorInvalidValue;
    const int32_t cols = w.rows / groups;
    if (groups == 1 && rows >= expert_tensor_min_rows && rows < 128 &&
        warp_supports(input, w, output, out_t))
        return rows < 64 ? launch_warp_tiles<1>(input, w, output, rows, stream)
                         : launch_warp_tiles<2>(input, w, output, rows, stream);
    const auto* in = static_cast<const bf16*>(input);
    if (rows < expert_tensor_min_rows && cols >= 256 && out_t == Scalar::bf16 && quant &&
        w.cols <= kVecMaxW && uptr(w.data) % 2 == 0)
        packed_mxfp8_vector_kernel<<<dim3(((cols - 1) / (kThreads / kVecLanes)) + 1, rows, groups),
                                     kThreads, 0, stream>>>(in, w, static_cast<bf16*>(output),
                                                            rows);
    else if (rows < expert_tensor_min_rows)
        vector_linear_kernel<<<dim3(((cols - 1) / (kThreads / 32)) + 1, rows, groups), kThreads, 0,
                               stream>>>(in, w, output, rows, out_t, quant);
    else
        tensor_linear_kernel<<<dim3(((cols - 1) / kTile) + 1, ((rows - 1) / kTile) + 1, groups),
                               kThreads, 0, stream>>>(in, w, output, rows, out_t);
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
                  : 0;
        cached = ctx;
    }
    return sms;
}
template <typename Out, int Align>
cudaError_t run_bf16_gemm(const void* in, Matrix w, int sms, void* out, int32_t rows,
                          cudaStream_t stream) {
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
    typename Gemm::Arguments args{};
    args.mode = gemm::GemmUniversalMode::kGemm,
    args.problem_shape = cute::make_shape(w.rows, rows, w.cols, 1);
    args.mainloop.ptr_A = static_cast<const Bf*>(w.data),
    args.mainloop.dA = cute::make_int_tuple_from<typename K::StrideA>(w.cols, 0);
    args.mainloop.ptr_B = static_cast<const Bf*>(in),
    args.mainloop.dB = cute::make_int_tuple_from<typename K::StrideB>(w.cols, 0);
    args.epilogue.ptr_D = static_cast<Out*>(out);
    args.epilogue.dC = cute::make_int_tuple_from<typename K::StrideC>(w.rows, 0),
    args.epilogue.dD = cute::make_int_tuple_from<typename K::StrideD>(w.rows, 0);
    args.epilogue.thread.alpha = 1.0F, args.epilogue.thread.beta = 0.0F;
    args.hw_info.sm_count = sms, args.scheduler.max_swizzle_size = 1;
    args.hw_info.cluster_shape = args.hw_info.cluster_shape_fallback = dim3(2, 1, 1);
    Gemm gemm;
    return gemm.run(args, nullptr, stream) == Status::kSuccess ? cudaSuccess
                                                               : cudaErrorLaunchFailure;
}
}
cudaError_t linear(const void* input, Matrix weight, void* output, int32_t rows, Scalar input_type,
                   Scalar output_type, cudaStream_t stream) {
    return launch_linear(input, weight, output, rows, input_type, 1, output_type, stream);
}
cudaError_t grouped_linear_compact(const void* input, Matrix weight, void* output, int32_t rows,
                                   int32_t groups, cudaStream_t stream) {
    return launch_linear(input, weight, output, rows, Scalar::bf16, groups, Scalar::bf16, stream);
}
cudaError_t dspark_output_mxfp8(const void* input, Matrix weight, void* output, int32_t rows,
                                void* scratch, size_t scratch_bytes, cudaStream_t stream) {
    if (rows < 45 || rows > 75 || weight.rows != 5120 || weight.cols != 8192 ||
        weight.format != WeightFormat::mxfp8 || weight.data == nullptr ||
        weight.scales == nullptr || input == nullptr || output == nullptr || scratch == nullptr ||
        uptr(scratch) % alignof(uint4) != 0 ||
        !warp_supports(input, weight, output, Scalar::bf16) ||
        scratch_bytes < static_cast<size_t>(rows) * weight.cols * sizeof(bf16))
        return cudaErrorInvalidValue;
    auto* staged = static_cast<bf16*>(scratch);
    prepare_stock_input<<<(rows * weight.cols) / 32 / 64, 256, 0, stream>>>(
        static_cast<const bf16*>(input), staged);
    if (const auto s = cudaGetLastError(); s != cudaSuccess)
        return s;
    project_prepared<<<dim3(weight.rows / 16, ((rows - 1) / 32) + 1), 64, 0, stream>>>(
        staged, weight, output, rows);
    return cudaGetLastError();
}
cudaError_t linear_bf16(const void* input, Matrix weight, void* output, int32_t rows,
                        Scalar output_type, cudaStream_t stream) {
    if (rows == 0)
        return cudaSuccess;
    if (rows < 0 || input == nullptr || weight.data == nullptr || output == nullptr ||
        weight.format != WeightFormat::bf16 || weight.rows <= 0 || weight.cols <= 0)
        return cudaErrorInvalidValue;
    if (const int sms = weight.rows >= 512 ? sm100_count() : 0;
        sms != 0 && weight.rows % 8 == 0 && weight.cols >= 64 && weight.cols % 8 == 0 &&
        ((uptr(input) | uptr(weight.data) | uptr(output)) & 15U) == 0)
        return output_type == Scalar::fp32
                   ? run_bf16_gemm<float, 4>(input, weight, sms, output, rows, stream)
                   : run_bf16_gemm<cutlass::bfloat16_t, 8>(input, weight, sms, output, rows,
                                                           stream);
    return linear(input, weight, output, rows, Scalar::bf16, output_type, stream);
}
}
