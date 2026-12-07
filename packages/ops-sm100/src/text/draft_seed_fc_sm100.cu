#include "sglang/text/decode_proj.h"
#include "sglang/ops/sm100_host.h"
#include "sglang/text/decode_proj_sm100.cuh"
#include "sglang/text/mtp/draft_depth.h"
#include "sglang/ops/cuda_status.h"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cudaTypedefs.h>

#include <cstddef>
#include <cstdint>
#include <optional>

namespace sglang::decoder {

namespace {

constexpr int input_width = 10240;
constexpr int columns = 128;
constexpr int rows = 32;
constexpr int depth_bytes = 128;
constexpr int stages = 5;
constexpr int tile_bytes = (columns + rows) * depth_bytes;
constexpr int groups = input_width * sizeof(__nv_bfloat16) / depth_bytes;
constexpr int threads = 192;

struct Pipeline {
    unsigned tmem;
    unsigned long long ready[stages];
    unsigned long long empty[stages];
    unsigned long long complete;
};

struct SeedTilePosition {
    int column;
    int row;
};

__device__ void stage(Pipeline& pipe, unsigned shared, const CUtensorMap* weight,
                      const CUtensorMap* input, SeedTilePosition tile) {
    for (int group = 0; group < groups; ++group) {
        const int slot = group % stages;
        if (group >= stages) {
            decode_proj::wait_barrier(&pipe.empty[slot], ((group / stages) - 1) % 2);
        }
        auto* barrier = &pipe.ready[slot];
        decode_proj::expect_bytes(barrier, tile_bytes);
        const unsigned start = shared + (slot * tile_bytes);
        decode_proj::copy_tile(weight, start, barrier, {group * depth_bytes, tile.column});
        decode_proj::copy_tile(input, start + (columns * depth_bytes), barrier,
                               {group * depth_bytes, tile.row});
    }
}

__device__ void multiply(Pipeline& pipe, unsigned shared) {
    constexpr unsigned instruction = decode_proj::bf16_instruction<rows>;
    for (int group = 0; group < groups; ++group) {
        const int slot = group % stages;
        decode_proj::wait_barrier(&pipe.ready[slot], (group / stages) % 2);
        decode_proj::fence_after_sync();
        const unsigned start = shared + (slot * tile_bytes);
#pragma unroll
        for (int offset = 0; offset < depth_bytes; offset += 32) {
            const auto left = decode_proj::matrix_desc(start + offset);
            const auto right = decode_proj::matrix_desc(start + (columns * depth_bytes) + offset);
            asm volatile("{ .reg .pred accumulate;\n"
                         "setp.ne.u32 accumulate, %4, 0;\n"
                         "tcgen05.mma.cta_group::1.kind::f16 "
                         "[%0], %1, %2, %3, accumulate; }" ::"r"(pipe.tmem),
                         "l"(left), "l"(right), "r"(instruction),
                         "r"((group * depth_bytes) + offset)
                         : "memory");
        }
        decode_proj::commit_mma(&pipe.empty[slot]);
    }
    decode_proj::commit_mma(&pipe.complete);
}

__device__ void store_tile(unsigned tmem, int warp, int lane,
                           __nv_bfloat16 (&result)[rows][columns + 2]) {
#pragma unroll
    for (int row = 0; row < rows; row += 8) {
        unsigned values[8];
        const unsigned source = tmem + (static_cast<unsigned>(warp * 32) << 16) + row;
        decode_proj::load_tmem8(source, values);
#pragma unroll
        for (int index = 0; index < 8; ++index) {
            result[row + index][(warp * 32) + lane] =
                __float2bfloat16_rn(__uint_as_float(values[index]));
        }
    }
}

struct SeedOutput {
    int height;
    int width;
    __nv_bfloat16* values;
};

__global__ void seed_tc_kernel(const __grid_constant__ CUtensorMap weights,
                               const __grid_constant__ CUtensorMap input, SeedOutput output) {
    alignas(1024) extern __shared__ unsigned char tiles[];
    __shared__ Pipeline pipe;
    alignas(16) __shared__ __nv_bfloat16 result[rows][columns + 2];
    const int block = static_cast<int>(blockIdx.x);
    const int col = (block % (output.width / columns)) * columns;
    const int row = (block / (output.width / columns)) * rows;
    const auto warp = threadIdx.x / 32;
    const auto lane = threadIdx.x % 32;
    if (threadIdx.x == 0) {
        for (int slot = 0; slot < stages; ++slot) {
            decode_proj::init_barrier(&pipe.ready[slot], 1);
            decode_proj::init_barrier(&pipe.empty[slot], 1);
        }
        decode_proj::init_barrier(&pipe.complete, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (warp == 4) {
        decode_proj::allocate_tmem(&pipe.tmem, 32);
    }
    __syncthreads();
    if (warp < 4) {
        decode_proj::wait_barrier(&pipe.complete, 0);
        decode_proj::fence_after_sync();
        store_tile(pipe.tmem, static_cast<int>(warp), static_cast<int>(lane), result);
        decode_proj::fence_before_sync();
    } else if (warp == 4 && lane == 0) {
        multiply(pipe, decode_proj::shared_address(tiles));
    } else if (warp == 5 && lane == 0) {
        stage(pipe, decode_proj::shared_address(tiles), &weights, &input, {col, row});
    }
    __syncthreads();
    if (warp == 4) {
        decode_proj::fence_after_sync();
        decode_proj::free_tmem(&pipe.tmem, 32);
    }
    for (int index = static_cast<int>(threadIdx.x) * 2; index < rows * columns;
         index += threads * 2) {
        const int offset = index / columns;
        const int channel = index % columns;
        if (row + offset < output.height) {
            const auto start = static_cast<std::ptrdiff_t>(row + offset) * output.width;
            auto* destination = output.values + start + col + channel;
            *reinterpret_cast<unsigned*>(destination) =
                *reinterpret_cast<const unsigned*>(&result[offset][channel]);
        }
    }
}

}

static cudaError_t submit_status(cudaError_t status) {
    const auto recorded = cudaGetLastError();
    return status == cudaSuccess ? recorded : status;
}

static std::optional<cudaError_t> try_seed_fc_sm100(const __nv_bfloat16* weight,
                                                    const __nv_bfloat16* input, int height,
                                                    int output_width, __nv_bfloat16* output,
                                                    cudaStream_t stream) {
    if (output_width % columns != 0)
        return std::nullopt;
    const auto pending = cudaGetLastError();
    if (pending != cudaSuccess)
        return pending;
    decode_proj::LaunchTarget target{};
    const auto prepared = decode_proj::prepare_launch(stream, target);
    if (!prepared) {
        const auto recorded = cudaGetLastError();
        if (recorded != cudaSuccess && recorded != cudaErrorNotSupported)
            return recorded;
        return std::nullopt;
    }
    if (*prepared != cudaSuccess)
        return submit_status(*prepared);
    constexpr int shared = stages * tile_bytes;
    sm100_host::DeviceInfo info{};
    if (const auto status = sm100_host::query_device(target.device, info);
        !status || *status != cudaSuccess)
        return status ? submit_status(*status) : status;
    if (const auto status = sm100_host::configure_dynamic_smem(
            reinterpret_cast<const void*>(seed_tc_kernel), shared, info.max_smem_optin);
        !status || *status != cudaSuccess)
        return status ? submit_status(*status) : status;
    CUtensorMap weights{};
    CUtensorMap activation{};
    constexpr int map_width = input_width * sizeof(__nv_bfloat16);
    auto encoded = decode_proj::encode_tiled_map(
        target, weights, weight,
        {CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, output_width, map_width, columns},
        CU_TENSOR_MAP_L2_PROMOTION_NONE);
    if (encoded == CUDA_SUCCESS) {
        encoded = decode_proj::encode_tiled_map(
            target, activation, input, {CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, height, map_width, rows},
            CU_TENSOR_MAP_L2_PROMOTION_NONE);
    }
    if (encoded != CUDA_SUCCESS) {
        return encoded == CUDA_ERROR_NOT_SUPPORTED
                   ? std::nullopt
                   : std::optional<cudaError_t>(ops_sm100::cuda_driver_status(encoded));
    }
    const auto blocks = (output_width / columns) * ((height + rows - 1) / rows);
    seed_tc_kernel<<<blocks, threads, shared, stream>>>(weights, activation,
                                                        SeedOutput{height, output_width, output});
    return submit_status(cudaGetLastError());
}
}

namespace sglang {
cudaError_t text_bf16_seed_fc(const __nv_bfloat16* weight, const __nv_bfloat16* input,
                              int out_width, int in_width, int rows, __nv_bfloat16* output,
                              cudaStream_t stream) {
    if (weight == nullptr || input == nullptr || output == nullptr || out_width <= 0 ||
        out_width % 128 != 0 || in_width != 2 * decoder::sm100_hidden_width || rows < 4 ||
        rows > 512 || reinterpret_cast<std::uintptr_t>(weight) % sizeof(uint4) != 0 ||
        reinterpret_cast<std::uintptr_t>(input) % sizeof(uint4) != 0 ||
        reinterpret_cast<std::uintptr_t>(output) % alignof(unsigned) != 0) {
        return text_bf16_gemv_rows(weight, input, out_width, in_width, rows, output, stream);
    }
    if (const auto status =
            decoder::try_seed_fc_sm100(weight, input, rows, out_width, output, stream)) {
        return *status;
    }
    return text_bf16_gemv_rows(weight, input, out_width, in_width, rows, output, stream);
}
}
