#include "sglang/ops/deepseek_v41.h"
#include <cooperative_groups.h>
#include <cuda.h>
#include <cuda/ptx>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <bit>
#include <cstdint>
namespace sglang::deepseek_v41::packed_pipeline {
namespace {
constexpr int kWarp = 32;
constexpr int kCols = 128;
constexpr int kDepth = 128;
constexpr int kScaleGroup = 32;
constexpr int kScaleCols = kCols / kScaleGroup;
constexpr int kThreads = 128;
constexpr int kPrefillRows = 128;
constexpr int kBf16Stages = 8;
template <int Rows> constexpr int kStdStages = Rows == kPrefillRows ? 3 : 4;
template <int Rows, bool Compact = false> constexpr int kStages = Compact ? 8 : kStdStages<Rows>;
struct Operands {
    const uint8_t* values;
    const uint8_t* scales;
    uint8_t* output;
    uint8_t* output_scales;
    __nv_bfloat16* bf16;
};
struct Tile {
    int row;
    int end_row;
    int column;
    int end_column;
    int group;
    int groups;
};
template <int Rows> struct alignas(1024) Stage {
    uint8_t activation[Rows][kDepth];
    uint8_t weight[kCols][kDepth];
    unsigned activation_scales[kWarp][kScaleCols];
    unsigned weight_scales[kWarp][kScaleCols];
};
struct Pipeline {
    unsigned long long barrier;
    unsigned long long ready;
    unsigned tmem;
};
struct TensorMaps {
    CUtensorMap activations;
    CUtensorMap weights;
};
struct OperandMaps {
    const CUtensorMap* activations;
    const CUtensorMap* weights;
};
struct JoinedWeights {
    CUtensorMap second_map;
    Bf16Projection first;
    Bf16Projection second;
};
struct PrefillInput {
    const __nv_bfloat16* input;
    uint8_t* packed;
    uint8_t* scales;
};
__device__ uint64_t operand_desc(const void* address) {
    return (uint64_t{2} << 61) | (uint64_t{1} << 46) | (uint64_t{8 * kDepth / 16} << 32) |
           (uint64_t{1} << 16) | (__cvta_generic_to_shared(address) >> 4);
}
__device__ void copy_scales(unsigned destination, const void* source) {
    const uint64_t desc =
        (uint64_t{1} << 46) | (uint64_t{8} << 32) | (__cvta_generic_to_shared(source) >> 4);
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(destination), "l"(desc)
                 : "memory");
}
__device__ void wait_stage(unsigned barrier, bool phase) {
    asm volatile("{ .reg .pred ready;\n"
                 "WAIT: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 ready, [%0], %1;\n"
                 "@!ready bra.uni WAIT; }" ::"r"(barrier),
                 "r"(static_cast<unsigned>(phase))
                 : "memory");
}
template <int Rows>
__device__ void stage_operands(Stage<Rows>& stage, OperandMaps maps, unsigned barrier, Tile tile,
                               int k) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3, %4}], [%5];" ::"r"(
                     static_cast<unsigned>(__cvta_generic_to_shared(stage.activation))),
                 "l"(maps.activations), "r"(k), "r"(tile.group), "r"(tile.row), "r"(barrier)
                 : "memory");
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];" ::"r"(
                     static_cast<unsigned>(__cvta_generic_to_shared(stage.weight))),
                 "l"(maps.weights), "r"(k), "r"(tile.column), "r"(barrier)
                 : "memory");
}
template <int Rows, bool Coalesced>
__device__ void stage_scales(Stage<Rows>& stage, Operands op, Matrix weight, Tile tile, int k) {
    const auto lane = static_cast<int>(threadIdx.x);
    const auto row = Coalesced ? (lane / kScaleCols) + ((lane % kScaleCols) * kWarp) : lane;
    const int weight_row = tile.column + row;
    const auto stride = weight.cols / kScaleGroup;
    const auto w_off =
        (static_cast<int64_t>(weight_row / kScaleGroup) * stride) + (k / kScaleGroup);
    stage.weight_scales[row % kWarp][row / kWarp] =
        weight_row < tile.end_column ? *reinterpret_cast<const unsigned*>(weight.scales + w_off)
                                     : 0x7f7f7f7fU;
    if (row < Rows) {
        const auto a_off =
            (((static_cast<int64_t>(tile.row + row) * tile.groups) + tile.group) * stride) +
            (k / kScaleGroup);
        stage.activation_scales[row % kWarp][row / kWarp] =
            tile.row + row < tile.end_row ? *reinterpret_cast<const unsigned*>(op.scales + a_off)
                                          : 0x7f7f7f7fU;
    }
}
template <int Rows>
__device__ void multiply(Stage<Rows>& stage, unsigned tmem, int slot, bool accumulate) {
    constexpr unsigned instr = (kCols / 16U << 24) | (Rows / 8U << 17) | (1U << 23);
    const auto scale_a = tmem + Rows + (static_cast<unsigned>(slot) * (2 * kScaleCols));
    const auto scale_b = scale_a + kScaleCols;
    copy_scales(scale_a, stage.weight_scales);
    copy_scales(scale_b, stage.activation_scales);
#pragma unroll
    for (unsigned c = 0; c < kDepth / kScaleGroup; ++c) {
        const auto a = operand_desc(stage.weight[0] + (c * kScaleGroup));
        const auto b = operand_desc(stage.activation[0] + (c * kScaleGroup));
        asm volatile("{ .reg .pred acc;\nsetp.ne.u32 acc, %4, 0;\n"
                     "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale "
                     "[%0], %1, %2, %3, [%5], [%6], acc; }" ::"r"(tmem),
                     "l"(a), "l"(b), "r"(instr | (c << 29) | (c << 4)),
                     "r"(static_cast<unsigned>(accumulate || c != 0)), "r"(scale_a), "r"(scale_b)
                     : "memory");
    }
}
__device__ unsigned scale_exp(float maximum) {
    const auto bits = __float_as_uint(fmaxf(maximum, 1.e-4F) * (1.0F / 448.0F));
    return ((bits + 0x007fffffU) & 0x7f800000U) >> 23;
}
__device__ float inv_scale(unsigned exponent) {
    return exponent == 255 ? 0.0F : __uint_as_float((254U - exponent) << 23);
}
template <int Rows, bool Quantize>
__device__ void store(Operands op, Matrix weight, Tile tile, unsigned tmem) {
    const unsigned addr = tmem + ((threadIdx.x / kWarp) << 21);
#pragma unroll
    for (int base = 0; base < Rows; base += 8) {
        unsigned values[8];
        cuda::ptx::tcgen05_ld_32x32b(values, addr + base);
        cuda::ptx::tcgen05_wait_ld();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = tile.row + base + i;
            const int col = tile.column + static_cast<int>(threadIdx.x);
            const auto off = (static_cast<int64_t>(row) * weight.rows) + col;
            const bool present = row < tile.end_row && col < tile.end_column;
            const auto rounded = __float2bfloat16(__uint_as_float(values[i]));
            if constexpr (Quantize) {
                const float val = __bfloat162float(rounded);
                float mx = fabsf(val);
#pragma unroll
                for (int d = kWarp / 2; d > 0; d /= 2)
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, d));
                if (present) {
                    const auto exp = scale_exp(mx);
                    op.output[off] = __nv_fp8_e4m3(val * inv_scale(exp)).__x;
                    if (threadIdx.x % kWarp == 0)
                        op.output_scales[off / kScaleGroup] = static_cast<uint8_t>(exp);
                }
            } else if (present) {
                op.bf16[off] = rounded;
            }
        }
    }
}
template <int Rows>
__device__ void store_split(unsigned tmem, Operands op, Matrix weight, Tile tile, int slice) {
    __shared__ float partial[Rows * kCols];
    const auto lane = static_cast<int>(threadIdx.x);
    const unsigned addr = tmem + ((threadIdx.x / kWarp) << 21);
#pragma unroll
    for (int base = 0; base < Rows; base += 8) {
        unsigned values[8];
        cuda::ptx::tcgen05_ld_32x32b(values, addr + base);
        cuda::ptx::tcgen05_wait_ld();
#pragma unroll
        for (int i = 0; i < 8; ++i)
            partial[((base + i) * kCols) + lane] = __uint_as_float(values[i]);
    }
    using Cluster = cooperative_groups::cluster_group;
    Cluster::sync();
    if (slice == 0) {
        const float* peer = Cluster::map_shared_rank(partial, 1);
        const int col = tile.column + lane;
#pragma unroll
        for (int i = 0; i < Rows; ++i) {
            const int row = tile.row + i;
            if (row < tile.end_row && col < tile.end_column) {
                const int idx = (i * kCols) + lane;
                op.bf16[(static_cast<int64_t>(row) * weight.rows) + col] =
                    __float2bfloat16(__fadd_rn(partial[idx], peer[idx]));
            }
        }
    }
    Cluster::sync();
}
template <int Rows, bool Quantize, bool Compact = false, int Slices = 1,
          int Stages = kStages<Rows, Compact>>
__device__ void project_tile(OperandMaps maps, Operands op, Matrix weight, Tile tile,
                             Stage<Rows> (&buffers)[Stages], Pipeline& pipeline, int slice = 0) {
    constexpr int tmem_cols =
        static_cast<int>(std::bit_ceil(static_cast<unsigned>(Rows + (2 * kScaleCols * Stages))));
    constexpr bool coalesced = !Compact && Stages != kStdStages<Rows>;
    const unsigned barrier = __cvta_generic_to_shared(&pipeline.barrier);
    const unsigned ready = __cvta_generic_to_shared(&pipeline.ready);
    if (threadIdx.x == 0)
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"
                     "mbarrier.init.shared::cta.b64 [%1], 1;\n"
                     "fence.proxy.async.shared::cta;" ::"r"(barrier),
                     "r"(ready)
                     : "memory");
    if (threadIdx.x < kWarp) {
        cuda::ptx::tcgen05_alloc(cuda::ptx::cta_group_1, &pipeline.tmem, tmem_cols);
        cuda::ptx::tcgen05_relinquish_alloc_permit(cuda::ptx::cta_group_1);
    }
    bool phase = false;
    const int slice_w = weight.cols / Slices;
    const int begin = slice * slice_w;
    const int end = begin + slice_w;
    for (int k = begin; k < end; k += Stages * kDepth) {
        const int active = Compact ? Stages : min(Stages, (end - k) / kDepth);
        if (threadIdx.x == 0) {
            asm volatile(
                "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" ::"r"(ready),
                "r"(static_cast<unsigned>(active * kDepth * (Rows + kCols)))
                : "memory");
#pragma unroll
            for (int i = 0; i < active; ++i)
                stage_operands(buffers[i], maps, ready, tile, k + (i * kDepth));
        }
#pragma unroll
        for (int i = 0; i < active; ++i)
            stage_scales<Rows, coalesced>(buffers[i], op, weight, tile, k + (i * kDepth));
        wait_stage(ready, phase);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        cuda::ptx::tcgen05_fence_before_thread_sync();
        __syncthreads();
        cuda::ptx::tcgen05_fence_after_thread_sync();
        if (threadIdx.x == 0) {
#pragma unroll
            for (int i = 0; i < active; ++i)
                multiply(buffers[i], pipeline.tmem, i, k != begin || i != 0);
            asm volatile(
                "tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(barrier)
                : "memory");
        }
        wait_stage(barrier, phase);
        phase = !phase;
        cuda::ptx::tcgen05_fence_after_thread_sync();
    }
    if constexpr (Slices == 2)
        store_split<Rows>(pipeline.tmem, op, weight, tile, slice);
    else
        store<Rows, Quantize>(op, weight, tile, pipeline.tmem);
    __syncthreads();
    if (threadIdx.x < kWarp)
        cuda::ptx::tcgen05_dealloc(cuda::ptx::cta_group_1, pipeline.tmem, tmem_cols);
}
template <int Rows, bool Quantize, bool Compact = false, int Slices = 1,
          int Stages = kStages<Rows, Compact>>
__global__ __launch_bounds__(kThreads) void project(const __grid_constant__ TensorMaps maps,
                                                    Operands op, Matrix weight, int rows) {
    __shared__ Stage<Rows> buffers[Stages];
    __shared__ Pipeline pipeline;
    const auto groups = static_cast<int>(gridDim.z);
    const auto group = static_cast<int>(blockIdx.z);
    const int group_cols = weight.rows / groups;
    const auto slice = static_cast<int>(blockIdx.x) % Slices;
    const int col = (group * group_cols) + ((static_cast<int>(blockIdx.x) / Slices) * kCols);
    const Tile tile{
        static_cast<int>(blockIdx.y) * Rows, rows, col, (group + 1) * group_cols, group, groups,
    };
    project_tile<Rows, Quantize, Compact, Slices>({&maps.activations, &maps.weights}, op, weight,
                                                  tile, buffers, pipeline, slice);
}
template <int Rows, int Slices = 1, int Stages = kStages<Rows>, bool RowTiles = false>
__global__ __launch_bounds__(kThreads) void project_pair(const __grid_constant__ TensorMaps maps,
                                                         const __grid_constant__ JoinedWeights pair,
                                                         Operands op, int rows) {
    __shared__ Stage<Rows> buffers[Stages];
    __shared__ Pipeline pipeline;
    const auto slice = static_cast<int>(blockIdx.x) % Slices;
    const auto col = (static_cast<int>(blockIdx.x) / Slices) * kCols;
    const bool first = col < pair.first.weight.rows;
    const auto proj = first ? pair.first : pair.second;
    const Tile tile{
        RowTiles ? static_cast<int>(blockIdx.y) * Rows : 0,
        rows,
        first ? col : col - pair.first.weight.rows,
        proj.weight.rows,
        0,
        1,
    };
    op.bf16 = static_cast<__nv_bfloat16*>(proj.output);
    project_tile<Rows, false, false, Slices, Stages>(
        {&maps.activations, first ? &maps.weights : &pair.second_map}, op, proj.weight, tile,
        buffers, pipeline, slice);
}
__global__ void quantize_prefill(PrefillInput prefill, int64_t groups) {
    const auto i = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    const auto group = i / 8;
    if (group >= groups)
        return;
    const uint2 v = reinterpret_cast<const uint2*>(prefill.input)[i];
    const float a = __uint_as_float(v.x << 16);
    const float b = __uint_as_float(v.x & 0xffff0000U);
    const float c = __uint_as_float(v.y << 16);
    const float d = __uint_as_float(v.y & 0xffff0000U);
    float mx = fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d)));
    const unsigned mask = 0xffU << (threadIdx.x & 24U);
    for (int delta = 4; delta > 0; delta /= 2)
        mx = fmaxf(mx, __shfl_xor_sync(mask, mx, delta));
    const auto exp = scale_exp(mx);
    const float inv = inv_scale(exp);
    const unsigned lo = __nv_cvt_float2_to_fp8x2({a * inv, b * inv}, __NV_SATFINITE, __NV_E4M3);
    const unsigned hi = __nv_cvt_float2_to_fp8x2({c * inv, d * inv}, __NV_SATFINITE, __NV_E4M3);
    reinterpret_cast<unsigned*>(prefill.packed)[i] = lo | (hi << 16);
    if (i % 8 == 0)
        prefill.scales[group] = static_cast<uint8_t>(exp);
}
struct ActDims {
    int rows;
    int groups;
    int cols;
};
struct MatDims {
    int rows;
    int cols;
};
void* tensor_map_ptr(const void* data) {
    return reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(data));
}
template <int Rows> cudaError_t encode_act(CUtensorMap& map, const uint8_t* values, ActDims dims) {
    const auto w = static_cast<cuuint64_t>(dims.cols);
    const cuuint64_t shape[]{
        w,
        static_cast<cuuint64_t>(dims.groups),
        static_cast<cuuint64_t>(dims.rows),
    };
    const cuuint64_t stride[]{w, w * static_cast<cuuint64_t>(dims.groups)};
    const cuuint32_t tile[]{kDepth, 1, Rows};
    const cuuint32_t strides[]{1, 1, 1};
    return cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, tensor_map_ptr(values),
                                  shape, stride, tile, strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                  CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS
               ? cudaSuccess
               : cudaErrorInvalidValue;
}
cudaError_t encode_mat(CUtensorMap& map, const void* data, MatDims dims) {
    const auto w = static_cast<cuuint64_t>(dims.cols);
    const cuuint64_t shape[]{w, static_cast<cuuint64_t>(dims.rows)};
    const cuuint64_t stride[]{w};
    const cuuint32_t tile[]{kDepth, kCols};
    const cuuint32_t strides[]{1, 1};
    return cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, tensor_map_ptr(data),
                                  shape, stride, tile, strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                  CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS
               ? cudaSuccess
               : cudaErrorInvalidValue;
}
cudaError_t pack_activation(PrefillInput prefill, int64_t values, cudaStream_t stream) {
    quantize_prefill<<<((values - 1) / (256 * 4LL)) + 1, 256, 0, stream>>>(prefill,
                                                                           values / kScaleGroup);
    return cudaGetLastError();
}
template <int Slices, typename Kernel, typename... Args>
cudaError_t dispatch(dim3 grid, cudaStream_t stream, Kernel kernel, Args... args) {
    if constexpr (Slices == 2) {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeClusterDimension;
        attr.val.clusterDim = {Slices, 1, 1};
        const cudaLaunchConfig_t cfg{grid, dim3(kThreads), 0, stream, &attr, 1};
        return cudaLaunchKernelEx(&cfg, kernel, args...);
    }
    kernel<<<grid, kThreads, 0, stream>>>(args...);
    return cudaGetLastError();
}
template <int Rows, bool Compact = false, int Slices = 1, int Stages = kStages<Rows, Compact>>
cudaError_t launch_tile(Operands op, Matrix weight, int rows, int groups, cudaStream_t stream,
                        PrefillInput prefill = PrefillInput{}) {
    TensorMaps maps{};
    cudaError_t s = encode_act<Rows>(maps.activations, op.values, {rows, groups, weight.cols});
    if (s == cudaSuccess)
        s = encode_mat(maps.weights, weight.data, {weight.rows, weight.cols});
    if (s == cudaSuccess && prefill.input != nullptr)
        s = pack_activation(prefill, static_cast<int64_t>(rows) * groups * weight.cols, stream);
    if (s != cudaSuccess)
        return s;
    const dim3 grid(((((weight.rows / groups) - 1) / kCols) + 1) * Slices, ((rows - 1) / Rows) + 1,
                    groups);
    return op.bf16 == nullptr
               ? dispatch<1>(grid, stream, project<Rows, true, Compact>, maps, op, weight, rows)
               : dispatch<Slices>(grid, stream, project<Rows, false, Compact, Slices, Stages>, maps,
                                  op, weight, rows);
}
template <int Rows, int Slices = 1, int Stages = kStages<Rows>, bool RowTiles = false>
cudaError_t launch_pair(PrefillInput source, Bf16Projection first, Bf16Projection second, int rows,
                        cudaStream_t stream) {
    TensorMaps maps{};
    JoinedWeights pair{{}, first, second};
    cudaError_t s = encode_act<Rows>(maps.activations, source.packed, {rows, 1, first.weight.cols});
    if (s == cudaSuccess)
        s = encode_mat(maps.weights, first.weight.data, {first.weight.rows, first.weight.cols});
    if (s == cudaSuccess)
        s = encode_mat(pair.second_map, second.weight.data,
                       {second.weight.rows, second.weight.cols});
    if (s == cudaSuccess)
        s = pack_activation(source, static_cast<int64_t>(rows) * first.weight.cols, stream);
    if (s != cudaSuccess)
        return s;
    const dim3 grid(((first.weight.rows / kCols) + (second.weight.rows / kCols)) * Slices,
                    RowTiles ? ((rows - 1) / Rows) + 1 : 1);
    return dispatch<Slices>(grid, stream, project_pair<Rows, Slices, Stages, RowTiles>, maps, pair,
                            Operands{source.packed, source.scales, nullptr, nullptr, nullptr},
                            rows);
}
cudaError_t prefill_projection(const void* input, Matrix weight, void* output, int32_t rows,
                               int32_t groups, uint8_t* packed, uint8_t* scales,
                               cudaStream_t stream, int32_t max_rows) {
    if (rows > 0 && rows <= max_rows && groups > 0 && weight.rows > 0 &&
        weight.rows % groups == 0 && weight.cols >= 128 && weight.cols % 128 == 0 &&
        weight.format == WeightFormat::mxfp8 && input != nullptr && output != nullptr &&
        packed != nullptr && scales != nullptr && weight.data != nullptr &&
        weight.scales != nullptr && reinterpret_cast<uintptr_t>(input) % sizeof(uint2) == 0 &&
        reinterpret_cast<uintptr_t>(scales) % sizeof(unsigned) == 0 &&
        reinterpret_cast<uintptr_t>(weight.scales) % sizeof(unsigned) == 0) {
        const Operands op{packed, scales, nullptr, nullptr, static_cast<__nv_bfloat16*>(output)};
        const PrefillInput src{static_cast<const __nv_bfloat16*>(input), packed, scales};
        if (rows <= 8)
            return launch_tile<8>(op, weight, rows, groups, stream, src);
        if (rows <= 16)
            return launch_tile<16>(op, weight, rows, groups, stream, src);
        if (groups > 1)
            return launch_tile<32>(op, weight, rows, groups, stream, src);
        return launch_tile<kPrefillRows>(op, weight, rows, groups, stream, src);
    }
    return groups > 1 ? grouped_linear_compact(input, weight, output, rows, groups, stream)
                      : linear(input, weight, output, rows, Scalar::bf16, Scalar::bf16, stream);
}
cudaError_t launch_mxfp8_impl(const uint8_t* input, const uint8_t* input_scales, Matrix weight,
                              uint8_t* output, uint8_t* output_scales, void* bf16, int32_t rows,
                              int32_t groups, cudaStream_t stream) {
    if (rows == 0)
        return cudaSuccess;
    if (rows < 0 || groups <= 0 || groups > 65535 || input == nullptr || input_scales == nullptr ||
        weight.data == nullptr || weight.scales == nullptr ||
        weight.format != WeightFormat::mxfp8 || weight.rows <= 0 || weight.cols < 128 ||
        weight.cols % 128 != 0 || weight.rows % groups != 0 ||
        (bf16 == nullptr && (output == nullptr || output_scales == nullptr)))
        return cudaErrorInvalidValue;
    const Operands op{
        input, input_scales, output, output_scales, static_cast<__nv_bfloat16*>(bf16),
    };
    if (rows <= 32 && groups == 1 && op.bf16 != nullptr && weight.rows == 5120 &&
        weight.cols == 8192) {
        if (rows == 6)
            return launch_tile<8, false, 2, 8>(op, weight, rows, groups, stream);
        if (rows == 12)
            return launch_tile<16, false, 2, 8>(op, weight, rows, groups, stream);
        if (rows <= 8)
            return launch_tile<8, false, 2>(op, weight, rows, groups, stream);
        if (rows <= 16)
            return launch_tile<16, false, 2>(op, weight, rows, groups, stream);
        return launch_tile<32, false, 2>(op, weight, rows, groups, stream);
    }
    const auto col_tiles = ((weight.rows - 1) / kCols) + 1;
    const auto row_tiles = ((rows - 1) / 32) + 1;
    if (rows > 32 && row_tiles <= 3 && groups == 1 && op.bf16 != nullptr &&
        weight.cols >= 4 * kBf16Stages * kDepth && weight.cols % (kBf16Stages * kDepth) == 0 &&
        col_tiles <= 128 / row_tiles)
        return launch_tile<32, false, 1, kBf16Stages>(op, weight, rows, groups, stream);
    if (rows >= 512 && rows <= 1024)
        return launch_tile<kPrefillRows>(op, weight, rows, groups, stream);
    if (rows <= 16 && groups == 8 && weight.rows == 8192 && weight.cols == 4096 &&
        op.bf16 == nullptr)
        return rows <= 8 ? launch_tile<8, true>(op, weight, rows, groups, stream)
                         : launch_tile<16, true>(op, weight, rows, groups, stream);
    if (rows <= 8)
        return launch_tile<8>(op, weight, rows, groups, stream);
    if (rows <= 16)
        return launch_tile<16>(op, weight, rows, groups, stream);
    return launch_tile<32>(op, weight, rows, groups, stream);
}
}
}
namespace sglang::deepseek_v41 {
cudaError_t quantize_prefill_mxfp8(const void* input, uint8_t* packed, uint8_t* scales,
                                   int64_t values, cudaStream_t stream) {
    return values == 0
               ? cudaSuccess
               : packed_pipeline::pack_activation(
                     {static_cast<const __nv_bfloat16*>(input), packed, scales}, values, stream);
}
cudaError_t linear_prefill_mxfp8(const void* input, Matrix weight, void* output, int32_t rows,
                                 uint8_t* packed, uint8_t* scales, cudaStream_t stream) {
    return packed_pipeline::prefill_projection(input, weight, output, rows, 1, packed, scales,
                                               stream, 256);
}
cudaError_t linear_prefill_mxfp8_grouped(const void* input, Matrix weight, void* output,
                                         int32_t rows, int32_t groups, uint8_t* packed,
                                         uint8_t* scales, cudaStream_t stream) {
    return packed_pipeline::prefill_projection(input, weight, output, rows, groups, packed, scales,
                                               stream, 256);
}
cudaError_t linear_prefill_mxfp8_wide(const void* input, Matrix weight, void* output, int32_t rows,
                                      uint8_t* packed, uint8_t* scales, cudaStream_t stream) {
    return packed_pipeline::prefill_projection(input, weight, output, rows, 1, packed, scales,
                                               stream, 1024);
}
cudaError_t linear_pair_mxfp8(const void* input, Bf16Projection first, Bf16Projection second,
                              int32_t rows, uint8_t* packed, uint8_t* scales, cudaStream_t stream) {
    const auto can_join = [](Bf16Projection p) {
        const auto& w = p.weight;
        return w.rows > 0 && w.rows % 128 == 0 && w.cols >= 128 && w.cols % 128 == 0 &&
               w.format == WeightFormat::mxfp8 && p.output != nullptr && w.data != nullptr &&
               w.scales != nullptr && reinterpret_cast<uintptr_t>(w.scales) % sizeof(unsigned) == 0;
    };
    const bool qkv = first.weight.rows == qkv_projection_query_rank &&
                     second.weight.rows == head_width &&
                     first.weight.cols == qkv_projection_input_width &&
                     second.weight.cols == qkv_projection_input_width;
    const bool wide_qkv = qkv && rows >= retained_projection_pair_min_rows &&
                          rows <= retained_projection_pair_max_rows;
    if (rows > 0 && (rows <= compact_projection_pair_rows || wide_qkv) &&
        first.weight.cols == second.weight.cols && input != nullptr && packed != nullptr &&
        scales != nullptr && reinterpret_cast<uintptr_t>(input) % sizeof(uint2) == 0 &&
        reinterpret_cast<uintptr_t>(scales) % sizeof(unsigned) == 0 && can_join(first) &&
        can_join(second)) {
        const packed_pipeline::PrefillInput src{
            static_cast<const __nv_bfloat16*>(input),
            packed,
            scales,
        };
        if (wide_qkv)
            return packed_pipeline::launch_pair<16, 1, packed_pipeline::kBf16Stages, true>(
                src, first, second, rows, stream);
        if (rows <= 8)
            return packed_pipeline::launch_pair<8>(src, first, second, rows, stream);
        if (rows <= 16)
            return packed_pipeline::launch_pair<16>(src, first, second, rows, stream);
        if (rows <= 32 && qkv)
            return packed_pipeline::launch_pair<32, 2>(src, first, second, rows, stream);
        return packed_pipeline::launch_pair<32>(src, first, second, rows, stream);
    }
    if (const auto s =
            linear_prefill_mxfp8(input, first.weight, first.output, rows, packed, scales, stream);
        s != cudaSuccess)
        return s;
    return linear_prefill_mxfp8(input, second.weight, second.output, rows, packed, scales, stream);
}
cudaError_t grouped_linear_mxfp8(const uint8_t* input, const uint8_t* input_scales, Matrix weight,
                                 uint8_t* output, uint8_t* output_scales, int32_t rows,
                                 int32_t groups, cudaStream_t stream) {
    return packed_pipeline::launch_mxfp8_impl(input, input_scales, weight, output, output_scales,
                                              nullptr, rows, groups, stream);
}
cudaError_t linear_mxfp8(const uint8_t* input, const uint8_t* input_scales, Matrix weight,
                         void* output, int32_t rows, cudaStream_t stream) {
    return packed_pipeline::launch_mxfp8_impl(input, input_scales, weight, nullptr, nullptr, output,
                                              rows, 1, stream);
}
}
