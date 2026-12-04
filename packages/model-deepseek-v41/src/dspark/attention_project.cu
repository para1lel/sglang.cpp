#include "sglang/model_deepseek_v41/detail/dspark/attention_project.h"

#include "sglang/model_deepseek_v41/checkpoint.h"
#include "sglang/model_deepseek_v41/detail/operators.h"
#include "sglang/model_deepseek_v41/dspark/verifier.h"

#include <cuda.h>
#include <cuda/ptx>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math_constants.h>

namespace sglang::deepseek_v41 {
namespace {

constexpr int output_columns = 128;
constexpr int input_rows = 32;
constexpr int depth = 32;
constexpr int warp_size = 32;
constexpr int stages = 4;
constexpr int threads = 128;
constexpr int element_threads = 256;
constexpr int query_rank = 1280;
constexpr int query_width = 64 * head_width;
static_assert(hidden_width * sizeof(float) <= query_width * sizeof(__nv_bfloat16));

struct TensorMaps {
    CUtensorMap input;
    CUtensorMap weight;
};

struct Tile {
    int row;
    int column;
    int group;
};

struct StageBarrier {
    unsigned long long loaded;
    unsigned long long consumed;
};

struct alignas(512) Stage {
    __nv_bfloat16 weight[output_columns][depth];
    __nv_bfloat16 input[input_rows][depth];
};

struct Bf16Scale {
    unsigned bits;
};

__device__ unsigned scaled_pair(uint16_t codes, Bf16Scale bf16_scale) {
    unsigned values = 0;
    const unsigned scale = bf16_scale.bits * 0x10001U;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(values) : "h"(codes));
    asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(values) : "r"(scale));
    return values;
}

__global__ void prepare_attention_input(const uint2* input, uint2* output) {
    const unsigned i = (blockIdx.x * blockDim.x) + threadIdx.x;
    const uint2 words = input[i];
    const float a = __uint_as_float(words.x << 16);
    const float b = __uint_as_float(words.x & 0xffff0000U);
    const float c = __uint_as_float(words.y << 16);
    const float d = __uint_as_float(words.y & 0xffff0000U);
    const unsigned mask = 0xffU << ((threadIdx.x % warp_size) & ~7U);
    float maximum = fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d)));
#pragma unroll
    for (int delta = 4; delta > 0; delta /= 2) {
        maximum = fmaxf(maximum, __shfl_xor_sync(mask, maximum, delta));
    }
    const auto scaled = __float_as_uint(fmaxf(maximum, 1.e-4F) * (1.0F / 448.0F));
    const auto exponent = ((scaled + 0x007fffffU) & 0x7f800000U) >> 23;
    const float inverse = exponent == 255 ? 0.0F : __uint_as_float((254U - exponent) << 23);
    const auto lo = __nv_cvt_float2_to_fp8x2({a * inverse, b * inverse}, __NV_SATFINITE, __NV_E4M3);
    const auto hi = __nv_cvt_float2_to_fp8x2({c * inverse, d * inverse}, __NV_SATFINITE, __NV_E4M3);
    const Bf16Scale scale{exponent << 7};
    output[i] = {scaled_pair(lo, scale), scaled_pair(hi, scale)};
}

__global__ void decode_attention_weight(const unsigned* input, const uint8_t* scales,
                                        uint2* output) {
    const unsigned i = (blockIdx.x * blockDim.x) + threadIdx.x;
    const unsigned element = i * 4;
    const unsigned scale_row = element / draft_output_reduction / 32;
    const unsigned scale_column = element % draft_output_reduction / 32;
    const auto exponent = scales[(scale_row * (draft_output_reduction / 32)) + scale_column];
    const float scale = exponent == 255 ? CUDART_NAN_F
                                        : __uint_as_float(static_cast<unsigned>(exponent) << 23) +
                                              (exponent == 0 ? 0x1p-127F : 0.0F);
    const Bf16Scale bits{__float_as_uint(scale) >> 16};
    const auto value = input[i];
    output[i] = {
        scaled_pair(static_cast<uint16_t>(value), bits),
        scaled_pair(static_cast<uint16_t>(value >> 16), bits),
    };
}

__device__ void initialize(StageBarrier& barrier) {
    const auto loaded = static_cast<unsigned>(__cvta_generic_to_shared(&barrier.loaded));
    const auto consumed = static_cast<unsigned>(__cvta_generic_to_shared(&barrier.consumed));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n"
                 "mbarrier.init.shared::cta.b64 [%1], 1;" ::"r"(loaded),
                 "r"(consumed)
                 : "memory");
}

__device__ void wait_for(const unsigned long long* barrier, bool phase) {
    const auto address = static_cast<unsigned>(__cvta_generic_to_shared(barrier));
    asm volatile("{ .reg .pred complete;\n"
                 "WAIT: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 complete, [%0], %1;\n"
                 "@!complete bra.uni WAIT; }" ::"r"(address),
                 "r"(static_cast<unsigned>(phase))
                 : "memory");
}

__device__ void load_stage(Stage& stage, const TensorMaps& maps, Tile origin, int k,
                           StageBarrier& barrier) {
    constexpr unsigned bytes = (output_columns + input_rows) * depth * 2U;
    const auto loaded = static_cast<unsigned>(__cvta_generic_to_shared(&barrier.loaded));
    const auto weight = static_cast<unsigned>(__cvta_generic_to_shared(stage.weight));
    const auto input = static_cast<unsigned>(__cvta_generic_to_shared(stage.input));
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
                 "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%2], [%3, {%4, %5}], [%0];\n"
                 "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes "
                 "[%6], [%7, {%4, %8, %9}], [%0];" ::"r"(loaded),
                 "r"(bytes), "r"(weight), "l"(&maps.weight), "r"(k), "r"(origin.column), "r"(input),
                 "l"(&maps.input), "r"(origin.group), "r"(origin.row)
                 : "memory");
}

__device__ uint64_t operand_descriptor(const void* address) {
    constexpr uint64_t layout = uint64_t{4} << 61;
    constexpr uint64_t version = uint64_t{1} << 46;
    constexpr uint64_t stride = (uint64_t{8} * depth * sizeof(__nv_bfloat16) / 16) << 32;
    constexpr uint64_t leading = uint64_t{1} << 16;
    return layout | version | stride | leading | (__cvta_generic_to_shared(address) >> 4);
}

__device__ void multiply(Stage& stage, unsigned tmem, bool accumulate, StageBarrier& barrier) {
    constexpr unsigned shape = (output_columns / 16U << 24) | (input_rows / 8U << 17);
    constexpr unsigned bf16 = (1U << 4) | (1U << 7) | (1U << 10);
#pragma unroll
    for (int k = 0; k < depth; k += 16) {
        const auto weight = operand_descriptor(stage.weight[0] + k);
        const auto input = operand_descriptor(stage.input[0] + k);
        asm volatile(
            "{ .reg .pred accumulate;\n"
            "setp.ne.u32 accumulate, %4, 0;\n"
            "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, accumulate; }" ::"r"(tmem),
            "l"(weight), "l"(input), "r"(shape | bf16),
            "r"(static_cast<unsigned>(accumulate || k != 0))
            : "memory");
    }
    const auto consumed = static_cast<unsigned>(__cvta_generic_to_shared(&barrier.consumed));
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];" ::"r"(consumed)
                 : "memory");
}

__device__ void run_pipeline(Stage (&buffers)[stages], StageBarrier (&barriers)[stages],
                             const TensorMaps& maps, Tile origin, unsigned tmem) {
    constexpr int tiles = draft_output_reduction / depth;
#pragma unroll
    for (int slot = 0; slot < stages; ++slot) {
        load_stage(buffers[slot], maps, origin, slot * depth, barriers[slot]);
    }
    for (int tile = 0; tile < tiles; ++tile) {
        const int slot = tile % stages;
        const bool phase = (tile / stages) % 2 != 0;
        wait_for(&barriers[slot].loaded, phase);
        multiply(buffers[slot], tmem, tile != 0, barriers[slot]);
        const int following = tile + stages;
        if (following < tiles) {
            wait_for(&barriers[slot].consumed, phase);
            load_stage(buffers[slot], maps, origin, following * depth, barriers[slot]);
        }
    }
    constexpr bool final_phase = ((tiles / stages) - 1) % 2 != 0;
#pragma unroll
    for (const auto& barrier : barriers) {
        wait_for(&barrier.consumed, final_phase);
    }
}

__device__ void store(__nv_bfloat16* output, int rows, Tile origin, unsigned tmem) {
    constexpr int fragment = 8;
    const auto address = tmem + ((threadIdx.x / warp_size) << 21);
    const int column = origin.column + static_cast<int>(threadIdx.x);
#pragma unroll
    for (int base = 0; base < input_rows; base += fragment) {
        unsigned values[fragment];
        cuda::ptx::tcgen05_ld_32x32b(values, address + base);
        cuda::ptx::tcgen05_wait_ld();
#pragma unroll
        for (int i = 0; i < fragment; ++i) {
            const int row = origin.row + base + i;
            if (row < rows) {
                output[(row * draft_output_width) + column] =
                    __float2bfloat16(__uint_as_float(values[i]));
            }
        }
    }
}

__global__ __launch_bounds__(threads) void attention_groups(const __grid_constant__ TensorMaps maps,
                                                            __nv_bfloat16* output, int rows) {
    __shared__ Stage buffers[stages];
    __shared__ StageBarrier barriers[stages];
    __shared__ unsigned tmem;
    const Tile origin{
        static_cast<int>(blockIdx.y) * input_rows,
        (static_cast<int>(blockIdx.z) * (draft_output_width / draft_output_groups)) +
            (static_cast<int>(blockIdx.x) * output_columns),
        static_cast<int>(blockIdx.z),
    };
    if (threadIdx.x == 0) {
#pragma unroll
        for (auto& barrier : barriers) {
            initialize(barrier);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    if (threadIdx.x < warp_size) {
        cuda::ptx::tcgen05_alloc(cuda::ptx::cta_group_1, &tmem, input_rows);
        cuda::ptx::tcgen05_relinquish_alloc_permit(cuda::ptx::cta_group_1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        run_pipeline(buffers, barriers, maps, origin, tmem);
    }
    cuda::ptx::tcgen05_fence_before_thread_sync();
    __syncthreads();
    cuda::ptx::tcgen05_fence_after_thread_sync();
    store(output, rows, origin, tmem);
    __syncthreads();
    if (threadIdx.x < warp_size) {
        cuda::ptx::tcgen05_dealloc(cuda::ptx::cta_group_1, tmem, input_rows);
    }
}

PFN_cuTensorMapEncodeTiled_v12000 get_encoder() {
    void* symbol = nullptr;
    const auto status = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &symbol, 12000,
                                                         cudaEnableDefault, nullptr);
    return status == cudaSuccess ? reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(symbol)
                                 : nullptr;
}

bool encode_maps(TensorMaps& maps, void* input, void* weight, int rows) {
    static const auto encode = get_encoder();
    if (encode == nullptr) {
        return false;
    }
    constexpr cuuint64_t row_stride = draft_output_reduction * sizeof(__nv_bfloat16);
    const cuuint64_t input_shape[]{
        draft_output_reduction,
        draft_output_groups,
        static_cast<cuuint64_t>(rows),
    };
    const cuuint64_t input_strides[]{row_stride, row_stride * draft_output_groups};
    constexpr cuuint32_t input_tile[]{depth, 1, input_rows};
    constexpr cuuint32_t element_strides[]{1, 1, 1};
    constexpr cuuint64_t weight_shape[]{draft_output_reduction, draft_output_width};
    constexpr cuuint32_t weight_tile[]{depth, output_columns};
    return encode(&maps.input, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, input, input_shape,
                  input_strides, input_tile, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
                  CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS &&
           encode(&maps.weight, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, weight, weight_shape,
                  &row_stride, weight_tile, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
                  CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

__global__ void quantize_projection_input(const __nv_bfloat16* input, float* quantized) {
    const unsigned index = (blockIdx.x * blockDim.x) + threadIdx.x;
    const float value = __bfloat162float(input[index]);
    float maximum = fabsf(value);
    for (int delta = warp_size / 2; delta > 0; delta /= 2) {
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffU, maximum, delta));
    }
    const auto scaled = __float_as_uint(fmaxf(maximum, 1.e-4F) * (1.0F / 448.0F));
    const auto scale = __uint_as_float((scaled + 0x007fffffU) & 0x7f800000U);
    quantized[index] = static_cast<float>(__nv_fp8_e4m3(value / scale)) * scale;
}

__global__ void project_attention_output(const float* input, const uint8_t* codes,
                                         __nv_bfloat16* output, const uint8_t* scales) {
    constexpr int scale_columns = draft_output_width / warp_size;
    constexpr int columns_per_block = threads / warp_size;
    const unsigned lane = threadIdx.x % warp_size;
    const unsigned column = (blockIdx.x * columns_per_block) + (threadIdx.x / warp_size);
    const auto* weight_row = codes + static_cast<size_t>(column * draft_output_width);
    const auto* scale_row = scales + static_cast<size_t>((column / warp_size) * scale_columns);
    float sums[draft_block_size]{};
#pragma unroll 4
    for (int block = 0; block < scale_columns; ++block) {
        const unsigned k = (block * warp_size) + lane;
        const unsigned exponent = scale_row[block];
        const float scale =
            exponent == 255 ? CUDART_NAN_F
                            : __uint_as_float(exponent << 23) + (exponent == 0 ? 0x1p-127F : 0.0F);
        __nv_fp8_e4m3 raw{};
        raw.__x = weight_row[k];
        const float weight = static_cast<float>(raw) * scale;
#pragma unroll
        for (int row = 0; row < draft_block_size; ++row) {
            sums[row] = fmaf(input[(row * draft_output_width) + k], weight, sums[row]);
        }
    }
#pragma unroll
    for (int row = 0; row < draft_block_size; ++row) {
        float sum = sums[row];
        for (int delta = warp_size / 2; delta > 0; delta /= 2) {
            sum += __shfl_down_sync(0xffffffffU, sum, delta);
        }
        if (lane == 0) {
            output[(row * hidden_width) + column] = __float2bfloat16(sum);
        }
    }
}

template <int Width, int FirstRows, int SecondRows = 0>
__global__ void project_query_kv(const float* input, Matrix first, __nv_bfloat16* first_output,
                                 Matrix second, __nv_bfloat16* second_output) {
    constexpr int lanes = warp_size / 2;
    constexpr int columns_per_block = 2 * threads / lanes;
    constexpr int scale_columns = Width / warp_size;
    const int projected = static_cast<int>(blockIdx.x * columns_per_block);
    const bool use_second = SecondRows != 0 && projected >= FirstRows;
    const auto weight = use_second ? second : first;
    auto* output = use_second ? second_output : first_output;
    const int output_width = use_second ? SecondRows : FirstRows;
    const int column =
        static_cast<int>(projected - (use_second ? FirstRows : 0) + (2 * (threadIdx.x / lanes)));
    const int lane = static_cast<int>(threadIdx.x % lanes);
    const auto* weight0 =
        static_cast<const uint16_t*>(weight.data) + static_cast<ptrdiff_t>(column * (Width / 2));
    const auto* weight1 = weight0 + (Width / 2);
    const auto* scale_row =
        weight.scales + static_cast<ptrdiff_t>((column / warp_size) * scale_columns);
    float even[2][draft_block_size]{};
    float odd[2][draft_block_size]{};
#pragma unroll 2
    for (int block = 0; block < scale_columns; ++block) {
        const int pair_index = (block * lanes) + lane;
        const unsigned exponent = scale_row[block];
        const float scale =
            exponent == 255 ? CUDART_NAN_F
                            : __uint_as_float(exponent << 23) + (exponent == 0 ? 0x1p-127F : 0.0F);
        const uint16_t codes0 = weight0[pair_index];
        const uint16_t codes1 = weight1[pair_index];
        unsigned unpack0 = 0;
        unsigned unpack1 = 0;
        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(unpack0) : "h"(codes0));
        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(unpack1) : "h"(codes1));
        const float w00 = __uint_as_float(unpack0 << 16) * scale;
        const float w01 = __uint_as_float(unpack0 & 0xffff0000U) * scale;
        const float w10 = __uint_as_float(unpack1 << 16) * scale;
        const float w11 = __uint_as_float(unpack1 & 0xffff0000U) * scale;
#pragma unroll
        for (int row = 0; row < draft_block_size; ++row) {
            const auto a = reinterpret_cast<const float2*>(input)[(row * (Width / 2)) + pair_index];
            even[0][row] = fmaf(a.x, w00, even[0][row]);
            odd[0][row] = fmaf(a.y, w01, odd[0][row]);
            even[1][row] = fmaf(a.x, w10, even[1][row]);
            odd[1][row] = fmaf(a.y, w11, odd[1][row]);
        }
    }
#pragma unroll
    for (int col = 0; col < 2; ++col) {
#pragma unroll
        for (int row = 0; row < draft_block_size; ++row) {
            float even_sum = even[col][row];
            float odd_sum = odd[col][row];
            for (int delta = lanes / 2; delta > 0; delta /= 2) {
                even_sum += __shfl_down_sync(0xffffffffU, even_sum, delta, lanes);
                odd_sum += __shfl_down_sync(0xffffffffU, odd_sum, delta, lanes);
            }
            if (lane == 0) {
                output[(row * output_width) + column + col] = __float2bfloat16(even_sum + odd_sum);
            }
        }
    }
}

template <int Width, int FirstRows, int SecondRows = 0>
cudaError_t project_five(const void* input, Matrix first, void* first_output, void* scratch,
                         cudaStream_t stream, Matrix second = Matrix{},
                         void* second_output = nullptr) {
    constexpr int columns_per_block = 4 * threads / warp_size;
    static_assert(FirstRows % columns_per_block == 0 && SecondRows % columns_per_block == 0);
    static_assert(draft_block_size * Width % element_threads == 0);
    quantize_projection_input<<<draft_block_size * Width / element_threads, element_threads, 0,
                                stream>>>(static_cast<const __nv_bfloat16*>(input),
                                          static_cast<float*>(scratch));
    if (const auto status = cudaGetLastError(); status != cudaSuccess) {
        return status;
    }
    project_query_kv<Width, FirstRows, SecondRows>
        <<<(FirstRows + SecondRows) / columns_per_block, threads, 0, stream>>>(
            static_cast<const float*>(scratch), first, static_cast<__nv_bfloat16*>(first_output),
            second, static_cast<__nv_bfloat16*>(second_output));
    return cudaGetLastError();
}
}

cudaError_t draft_project_attention_groups(const void* input, Matrix weight,
                                           DraftAttentionWorkspace scratch, void* output,
                                           int32_t rows, cudaStream_t stream) {
    TensorMaps maps{};
    if (!encode_maps(maps, scratch.input, scratch.weight, rows)) {
        return cudaErrorInvalidValue;
    }
    constexpr int weight_elements = draft_output_width * draft_output_reduction;
    const int input_elements = rows * draft_output_groups * draft_output_reduction;
    decode_attention_weight<<<weight_elements / 4 / element_threads, element_threads, 0, stream>>>(
        static_cast<const unsigned*>(weight.data), weight.scales,
        static_cast<uint2*>(scratch.weight));
    if (const auto status = cudaGetLastError(); status != cudaSuccess) {
        return status;
    }
    prepare_attention_input<<<input_elements / 4 / element_threads, element_threads, 0, stream>>>(
        static_cast<const uint2*>(input), static_cast<uint2*>(scratch.input));
    if (const auto status = cudaGetLastError(); status != cudaSuccess) {
        return status;
    }
    const dim3 grid(draft_output_width / draft_output_groups / output_columns,
                    (rows + input_rows - 1) / input_rows, draft_output_groups);
    attention_groups<<<grid, threads, 0, stream>>>(maps, static_cast<__nv_bfloat16*>(output), rows);
    return cudaGetLastError();
}

cudaError_t draft_project_attention_output(const void* input, Matrix weight, void* scratch,
                                           void* output, cudaStream_t stream) {
    constexpr int elements = draft_block_size * draft_output_width;
    quantize_projection_input<<<elements / element_threads, element_threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input), static_cast<float*>(scratch));
    if (const auto status = cudaGetLastError(); status != cudaSuccess) {
        return status;
    }
    constexpr int columns_per_block = threads / warp_size;
    project_attention_output<<<hidden_width / columns_per_block, threads, 0, stream>>>(
        static_cast<const float*>(scratch), static_cast<const uint8_t*>(weight.data),
        static_cast<__nv_bfloat16*>(output), weight.scales);
    return cudaGetLastError();
}

cudaError_t draft_project_query_latent_kv(const void* input, Matrix query, Matrix kv, void* latent,
                                          void* keys, void* scratch, cudaStream_t stream) {
    return project_five<hidden_width, query_rank, head_width>(input, query, latent, scratch, stream,
                                                              kv, keys);
}

cudaError_t draft_project_query_heads(const void* latent, Matrix weight, void* query, void* scratch,
                                      cudaStream_t stream) {
    return project_five<query_rank, query_width>(latent, weight, query, scratch, stream);
}

cudaError_t draft_project_qkv(const Operators& operators, const void* input,
                              DraftQkvWeights weights, DraftQkvWorkspace work, int32_t rows,
                              cudaStream_t stream) {
    const auto matches = [](const Matrix& weight, int32_t output_size, int32_t input_size) {
        return weight.format == WeightFormat::mxfp8 && weight.rows == output_size &&
               weight.cols == input_size && reinterpret_cast<uintptr_t>(weight.data) % 2 == 0;
    };
    const bool narrow = rows == draft_block_size &&
                        matches(weights.wq_a, query_rank, hidden_width) &&
                        matches(weights.wkv, head_width, hidden_width) &&
                        matches(weights.wq_b, query_width, query_rank);
    const bool packed = rows > compact_projection_pair_rows && rows < 128 &&
                        work.attended != nullptr &&
                        matches(weights.wq_a, query_rank, hidden_width) &&
                        matches(weights.wkv, head_width, hidden_width) &&
                        matches(weights.wq_b, query_width, query_rank);
    const auto project = [&](const void* source, Matrix weight, void* target) {
        if (packed) {
            auto* values = static_cast<uint8_t*>(work.attended);
            auto* scales = values + (static_cast<std::size_t>(rows) * hidden_width);
            return operators.linear_prefill_mxfp8(source, weight, target, rows, values, scales,
                                                  stream);
        }
        return operators.linear(source, weight, target, rows, Scalar::bf16, Scalar::bf16, stream);
    };
    auto status = narrow
                      ? draft_project_query_latent_kv(input, weights.wq_a, weights.wkv, work.latent,
                                                      work.keys, work.attended, stream)
                      : project(input, weights.wq_a, work.latent);
    if (status != cudaSuccess) {
        return status;
    }
    status = operators.rms_norm(work.latent, weights.q_norm.data, work.latent, rows, query_rank,
                                rms_epsilon, stream);
    if (status != cudaSuccess) {
        return status;
    }
    status = narrow ? draft_project_query_heads(work.latent, weights.wq_b, work.query,
                                                work.attended, stream)
                    : project(work.latent, weights.wq_b, work.query);
    if (status != cudaSuccess) {
        return status;
    }
    if (!narrow) {
        status = project(input, weights.wkv, work.keys);
        if (status != cudaSuccess) {
            return status;
        }
    }
    return operators.rms_norm(work.keys, weights.kv_norm.data, work.keys, rows, head_width,
                              rms_epsilon, stream);
}
}
