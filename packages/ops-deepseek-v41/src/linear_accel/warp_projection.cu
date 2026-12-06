#include "sglang/ops/deepseek_v41.h"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
namespace sglang::deepseek_v41::warp_projection {
namespace {
constexpr int kTile = 32;
constexpr int kRows = 16;
constexpr int kCols = 8;
constexpr int kWarp = 32;
__device__ unsigned act_exp(float mx) {
    const auto scaled = __float_as_uint(fmaxf(mx, 1.e-4F) * (1.0F / 448.0F));
    return ((scaled + 0x007fffffU) & 0x7f800000U) >> 23;
}
__device__ unsigned w_scale_bits(uint8_t exp) {
    if (exp == 255)
        return __float_as_uint(CUDART_NAN_F) >> 16;
    return exp == 0 ? 0x40U : static_cast<unsigned>(exp) << 7;
}
struct ScaledFp8Pair {
    uint16_t codes;
    unsigned scale_bits;
};
__device__ unsigned dequant_fp8_pair(ScaledFp8Pair pair) {
    unsigned result = 0;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(result) : "h"(pair.codes));
    asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(result) : "r"(pair.scale_bits));
    return result;
}
struct Fragments {
    unsigned pair[4];
};
template <bool Quantized>
__device__ Fragments load_act(const __nv_bfloat16* address, bool present) {
    Fragments r{};
    float mx = 0.0F;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const unsigned bits =
            present ? *reinterpret_cast<const unsigned*>(address + (static_cast<int64_t>(s) * 8))
                    : 0U;
        r.pair[s] = bits;
        if constexpr (Quantized)
            mx = fmaxf(mx, fmaxf(fabsf(__uint_as_float(bits << 16)),
                                 fabsf(__uint_as_float(bits & 0xffff0000U))));
    }
    if constexpr (Quantized) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, 2, 4));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, 1, 4));
        const unsigned exp = act_exp(mx);
        const float inv = exp == 255 ? 0.0F : __uint_as_float((254U - exp) << 23);
        const unsigned scale = (exp << 7) * 0x10001U;
#pragma unroll
        for (auto& bits : r.pair) {
            const float2 scaled{
                __uint_as_float(bits << 16) * inv,
                __uint_as_float(bits & 0xffff0000U) * inv,
            };
            bits = dequant_fp8_pair(
                {__nv_cvt_float2_to_fp8x2(scaled, __NV_SATFINITE, __NV_E4M3), scale});
        }
    }
    return r;
}
template <bool Quantized> __device__ Fragments load_w(Matrix weight, int col, int k) {
    Fragments r{};
    const int64_t off = (static_cast<int64_t>(col) * weight.cols) + k;
    if constexpr (Quantized) {
        const auto* data = static_cast<const uint8_t*>(weight.data) + off;
        const unsigned scale =
            w_scale_bits(weight.scales[(static_cast<int64_t>(col / kTile) * (weight.cols / kTile)) +
                                       (k / kTile)]) *
            0x10001U;
#pragma unroll
        for (int s = 0; s < 4; ++s)
            r.pair[s] = dequant_fp8_pair(
                {*reinterpret_cast<const uint16_t*>(data + (static_cast<int64_t>(s) * 8)), scale});
    } else {
        const auto* data = static_cast<const __nv_bfloat16*>(weight.data) + off;
#pragma unroll
        for (int s = 0; s < 4; ++s)
            r.pair[s] = *reinterpret_cast<const unsigned*>(data + (static_cast<int64_t>(s) * 8));
    }
    return r;
}
__device__ void multiply(float (&acc)[4], const Fragments& top, const Fragments& bottom,
                         const Fragments& weight) {
#pragma unroll
    for (int s = 0; s < 4; s += 2)
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
            : "r"(top.pair[s]), "r"(bottom.pair[s]), "r"(top.pair[s + 1]), "r"(bottom.pair[s + 1]),
              "r"(weight.pair[s]), "r"(weight.pair[s + 1]));
}
template <bool Quantized> __device__ void store_pair(void* out, int64_t idx, const float* acc) {
    if constexpr (Quantized)
        reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(out) + idx)[0] =
            __floats2bfloat162_rn(acc[0], acc[1]);
    else
        reinterpret_cast<float2*>(static_cast<float*>(out) + idx)[0] = {acc[0], acc[1]};
}
template <bool Quantized, int Warps>
__global__ void project(const __nv_bfloat16* input, Matrix weight, void* output, int rows) {
    const auto lane = static_cast<int>(threadIdx.x % kWarp);
    const auto warp = static_cast<int>(threadIdx.x / kWarp);
    const int row0 = (static_cast<int>(blockIdx.y) * kRows) + (lane / 4);
    const int row1 = row0 + (kRows / 2);
    const int col = ((static_cast<int>(blockIdx.x) * Warps) + warp) * kCols;
    if (col >= weight.rows)
        return;
    const int ch = (lane % 4) * 2;
    const auto* a0 = input + (static_cast<int64_t>(row0 < rows ? row0 : 0) * weight.cols) + ch;
    const auto* a1 = input + (static_cast<int64_t>(row1 < rows ? row1 : 0) * weight.cols) + ch;
    float acc[4]{};
#pragma unroll 4
    for (int k = 0; k < weight.cols; k += kTile)
        multiply(acc, load_act<Quantized>(a0 + k, row0 < rows),
                 load_act<Quantized>(a1 + k, row1 < rows),
                 load_w<Quantized>(weight, col + (lane / 4), k + ch));
    if (row0 < rows)
        store_pair<Quantized>(output, (static_cast<int64_t>(row0) * weight.rows) + col + ch, acc);
    if (row1 < rows)
        store_pair<Quantized>(output, (static_cast<int64_t>(row1) * weight.rows) + col + ch,
                              acc + 2);
}
__global__ void prepare_stock_input(const __nv_bfloat16* input, __nv_bfloat16* output) {
    const int lane = static_cast<int>(threadIdx.x);
    const int group =
        (static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) / 4)) + (lane / 4);
    const auto base = static_cast<int64_t>(group) * kTile;
    const auto act = load_act<true>(input + base + (static_cast<int64_t>(lane % 4) * 2), true);
    reinterpret_cast<uint4*>(output + base)[lane % 4] =
        make_uint4(act.pair[0], act.pair[1], act.pair[2], act.pair[3]);
}
__global__ void project_prepared(const __nv_bfloat16* input, Matrix weight, void* output,
                                 int rows) {
    const int lane = static_cast<int>(threadIdx.x) % kWarp;
    const int warp = static_cast<int>(threadIdx.x) / kWarp;
    const int col = ((static_cast<int>(blockIdx.x) * 2) + warp) * kCols;
    const int ch = (lane % 4) * 2;
    const int first = (static_cast<int>(blockIdx.y) * 2 * kRows) + (lane / 4);
    float sums[2][4]{};
    const __nv_bfloat16* top[2];
    const __nv_bfloat16* bot[2];
    bool t_live[2];
    bool b_live[2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int r0 = first + (m * kRows);
        const int r1 = r0 + (kRows / 2);
        t_live[m] = r0 < rows;
        b_live[m] = r1 < rows;
        const auto ch_off = static_cast<int64_t>(ch) * 4;
        top[m] = input + (static_cast<int64_t>(t_live[m] ? r0 : 0) * weight.cols) + ch_off;
        bot[m] = input + (static_cast<int64_t>(b_live[m] ? r1 : 0) * weight.cols) + ch_off;
    }
    const auto load_vec = [](const __nv_bfloat16* p, bool live) -> Fragments {
        const uint4 v = live ? *reinterpret_cast<const uint4*>(p) : uint4{};
        return {{v.x, v.y, v.z, v.w}};
    };
#pragma unroll 4
    for (int k = 0; k < weight.cols; k += kTile) {
        const auto right = load_w<true>(weight, col + (lane / 4), k + ch);
#pragma unroll
        for (int m = 0; m < 2; ++m)
            multiply(sums[m], load_vec(top[m] + k, t_live[m]), load_vec(bot[m] + k, b_live[m]),
                     right);
    }
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int r0 = first + (m * kRows);
        const int r1 = r0 + (kRows / 2);
        if (t_live[m])
            store_pair<true>(output, (static_cast<int64_t>(r0) * weight.rows) + col + ch, sums[m]);
        if (b_live[m])
            store_pair<true>(output, (static_cast<int64_t>(r1) * weight.rows) + col + ch,
                             sums[m] + 2);
    }
}
template <int Warps>
cudaError_t launch_tiles(const void* input, Matrix weight, void* output, int rows,
                         cudaStream_t stream) {
    const dim3 grid(((weight.rows - 1) / (Warps * kCols)) + 1, ((rows - 1) / kRows) + 1);
    const auto* act = static_cast<const __nv_bfloat16*>(input);
    if (weight.format == WeightFormat::mxfp8)
        project<true, Warps><<<grid, Warps * kWarp, 0, stream>>>(act, weight, output, rows);
    else
        project<false, Warps><<<grid, Warps * kWarp, 0, stream>>>(act, weight, output, rows);
    return cudaGetLastError();
}
}
extern bool supports(const void* input, Matrix weight, const void* output, Scalar output_type) {
    if (weight.rows < 128 || weight.rows % kCols != 0 || weight.cols < 512 ||
        weight.cols % kTile != 0 || reinterpret_cast<uintptr_t>(input) % 4 != 0)
        return false;
    if (weight.format == WeightFormat::mxfp8 && output_type == Scalar::bf16)
        return reinterpret_cast<uintptr_t>(weight.data) % 2 == 0 &&
               reinterpret_cast<uintptr_t>(output) % 4 == 0;
    return weight.format == WeightFormat::bf16 && output_type == Scalar::fp32 &&
           reinterpret_cast<uintptr_t>(weight.data) % 4 == 0 &&
           reinterpret_cast<uintptr_t>(output) % 8 == 0;
}
extern cudaError_t launch(const void* input, Matrix weight, void* output, int rows,
                          cudaStream_t stream) {
    return rows < 64 ? launch_tiles<1>(input, weight, output, rows, stream)
                     : launch_tiles<2>(input, weight, output, rows, stream);
}
}
namespace sglang::deepseek_v41 {
cudaError_t dspark_output_mxfp8(const void* input, Matrix weight, void* output, int32_t rows,
                                void* scratch, size_t scratch_bytes, cudaStream_t stream) {
    if (rows < 45 || rows > 75 || weight.rows != 5120 || weight.cols != 8192 ||
        weight.format != WeightFormat::mxfp8 || weight.data == nullptr ||
        weight.scales == nullptr || input == nullptr || output == nullptr || scratch == nullptr ||
        reinterpret_cast<uintptr_t>(scratch) % alignof(uint4) != 0 ||
        !warp_projection::supports(input, weight, output, Scalar::bf16) ||
        scratch_bytes < static_cast<size_t>(rows) * weight.cols * sizeof(__nv_bfloat16))
        return cudaErrorInvalidValue;
    auto* staged = static_cast<__nv_bfloat16*>(scratch);
    warp_projection::prepare_stock_input<<<(rows * weight.cols) / 32 / 64, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input), staged);
    if (const auto s = cudaGetLastError(); s != cudaSuccess)
        return s;
    warp_projection::
        project_prepared<<<dim3(weight.rows / 16, ((rows - 1) / 32) + 1), 64, 0, stream>>>(
            staged, weight, output, rows);
    return cudaGetLastError();
}
}
