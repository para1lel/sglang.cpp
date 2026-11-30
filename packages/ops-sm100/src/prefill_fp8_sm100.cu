#include "sglang/prefill_fp8.h"
#include "sglang/ops/cuda_status.h"
#include "sglang/text/decode_proj.h"
#include "sglang/text/decode_proj_sm100.cuh"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <limits>
#include <span>

#include <cuda.h>
#include <cuda/ptx>
#include <cuda_runtime.h>
#include <cudaTypedefs.h>

namespace sglang {
namespace {

using decode_proj::allocate_tmem;
using decode_proj::commit_mma;
using decode_proj::copy_tile;
using decode_proj::expect_bytes;
using decode_proj::fence_after_sync;
using decode_proj::free_tmem;
using decode_proj::init_barrier;
using decode_proj::matrix_desc;
using decode_proj::release_slot;
using decode_proj::shared_address;
using decode_proj::wait_barrier;

constexpr int group_size = text_fp8_group_size;
constexpr int warp_size = 32;
constexpr int accum_stages = 2;
constexpr int packed_wide_tile_cols = 256;

template <int Rows, int Cols, int Copies, int Batch, int Resident, int CopyBatch = 1,
          bool Compact = false>
struct Tile {
    static constexpr int rows = Rows;
    static constexpr int cols = Cols;
    static constexpr int copies = Copies;
    static constexpr int batch = Batch;
    static constexpr int resident = Resident;
    static constexpr bool wide = Cols == packed_wide_tile_cols;
    static constexpr int regular_warp_cols = Cols < 64 ? Cols : 64;
    static constexpr int warp_cols = wide || Compact ? group_size : regular_warp_cols;
    static constexpr int partial_cols = wide || Compact ? 16 : warp_cols;
    static constexpr int consumers = Rows * Cols / (warp_size * warp_cols);
    static constexpr int threads = (consumers + 2) * warp_size;
    static constexpr int stage_bytes = (Rows + Cols) * group_size;
    static constexpr int copy_batch = CopyBatch;
    static constexpr int copy_slots = Copies / CopyBatch;
    static constexpr int accum_cols = Rows == 64 ? Cols / 2 : Cols;
    static constexpr int tmem_cols = accum_stages * Batch * accum_cols;
    static constexpr int store_width = 8;

    static_assert(Rows == 128 || (Rows == 64 && Cols == 128));
    static_assert(group_size % 32 == 0 && (group_size % Cols == 0 || wide));
    static_assert(Copies % CopyBatch == 0);
    static_assert(!Compact || (Rows == 128 && Cols == 128));
    static_assert(tmem_cols >= 32 && tmem_cols <= 512 &&
                  std::has_single_bit(static_cast<unsigned>(tmem_cols)));
};

template <class Config> struct Pipeline {
    unsigned long long copy_ready[Config::copy_slots];
    unsigned long long copy_empty[Config::copy_slots];
    unsigned long long accum_ready[accum_stages];
    unsigned long long accum_empty[accum_stages];
    unsigned tmem;
};

struct TileCoordinates {
    int row;
    int column;
};

struct TileMaps {
    const CUtensorMap* activation;
    const CUtensorMap* weight;
};

template <class Config>
__device__ void produce_tiles(Pipeline<Config>& pipe, unsigned shared, TileMaps maps,
                              TileCoordinates tile, int groups) {
    for (int group = 0; group < groups; group += Config::copy_batch) {
        const int slot = (group % Config::copies) / Config::copy_batch;
        if (group >= Config::copies) {
            wait_barrier(&pipe.copy_empty[slot], (group / Config::copies - 1) % 2);
        }
        const int remaining = groups - group;
        const int count = remaining < Config::copy_batch ? remaining : Config::copy_batch;
        auto* barrier = &pipe.copy_ready[slot];
        expect_bytes(barrier, count * Config::stage_bytes);
        for (int offset = 0; offset < count; ++offset) {
            const unsigned start =
                shared + (slot * Config::copy_batch + offset) * Config::stage_bytes;
            const int k = (group + offset) * group_size;
            const auto [input_row, weight_row] = tile;
            copy_tile(maps.activation, start, barrier, {k, input_row});
            copy_tile(maps.weight, start + Config::rows * group_size, barrier, {k, weight_row});
        }
    }
}

template <class Config>
__device__ void multiply_tiles(unsigned shared, Pipeline<Config>& pipe, int groups) {
    constexpr unsigned accumulator_f32 = 1U << 4;
    constexpr unsigned instruction = (static_cast<unsigned>(Config::rows / 16) << 24) |
                                     (static_cast<unsigned>(Config::cols / 8) << 17) |
                                     accumulator_f32;
    for (int group = 0; group < groups; ++group) {
        const int stage = group % Config::copies;
        const int copy_slot = stage / Config::copy_batch;
        const int batch = group / Config::batch;
        const int accum = group % (accum_stages * Config::batch);
        if (batch >= accum_stages && group % Config::batch == 0) {
            wait_barrier(&pipe.accum_empty[batch % accum_stages], ((batch / accum_stages) - 1) % 2);
        }
        if (group % Config::copy_batch == 0) {
            wait_barrier(&pipe.copy_ready[copy_slot], (group / Config::copies) % 2);
            fence_after_sync();
        }
        const unsigned start = shared + stage * Config::stage_bytes;
        const unsigned destination = pipe.tmem + accum * Config::accum_cols;
#pragma unroll
        for (int chunk = 0; chunk < group_size; chunk += 32) {
            const auto input_desc = matrix_desc(start + chunk);
            const auto weight_desc = matrix_desc(start + Config::rows * group_size + chunk);
            if constexpr (Config::rows == 64) {
                asm volatile("{ .reg .pred accumulate;\n"
                             "setp.ne.u32 accumulate, %4, 0;\n"
                             "tcgen05.mma.ws.cta_group::1.kind::f8f6f4 "
                             "[%0], %1, %2, %3, accumulate; }" ::"r"(destination),
                             "l"(input_desc), "l"(weight_desc), "r"(instruction), "r"(chunk)
                             : "memory");
            } else {
                asm volatile(
                    "{ .reg .pred accumulate;\n"
                    "setp.ne.u32 accumulate, %4, 0;\n"
                    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, accumulate; }" ::"r"(
                        destination),
                    "l"(input_desc), "l"(weight_desc), "r"(instruction), "r"(chunk)
                    : "memory");
            }
        }
        if (group % Config::copy_batch == Config::copy_batch - 1 || group == groups - 1) {
            commit_mma(&pipe.copy_empty[copy_slot]);
        }
        if (group % Config::batch == Config::batch - 1 || group == groups - 1) {
            commit_mma(&pipe.accum_ready[batch % accum_stages]);
        }
    }
}

__device__ void scale_pair(float& result0, float& result1, float2 values, float scale) {
    asm("{ .reg .b64 values, scales, sums;\n"
        "mov.b64 values, {%2,%3};\n"
        "mov.b64 scales, {%4,%4};\n"
        "mov.b64 sums, {%0,%1};\n"
        "fma.rn.f32x2 sums, values, scales, sums;\n"
        "mov.b64 {%0,%1}, sums; }"
        : "+f"(result0), "+f"(result1)
        : "f"(values.x), "f"(values.y), "f"(scale));
}

struct ConsumerInput {
    const float* activation;
    const __nv_bfloat16* weight;
    int groups;
    unsigned tmem;
};

template <class Config>
__device__ void accumulate(Pipeline<Config>& pipe, ConsumerInput input,
                           float (&result)[Config::warp_cols]) {
    const auto [activation, weight, groups, tmem] = input;
    for (int group = 0; group < groups; ++group) {
        const int slot = group % (accum_stages * Config::batch);
        const int batch = group / Config::batch;
        const float activation_scale = activation ? activation[group] : 0.0F;
        const float scale = __fmul_rn(activation_scale, __bfloat162float(weight[group]));
        if (group % Config::batch == 0) {
            wait_barrier(&pipe.accum_ready[batch % accum_stages], (batch / accum_stages) % 2);
            fence_after_sync();
        }
#pragma unroll
        for (int base = 0; base < Config::warp_cols; base += Config::partial_cols) {
            unsigned partial[Config::partial_cols];
            cuda::ptx::tcgen05_ld_32x32b(partial, tmem + slot * Config::accum_cols + base);
            cuda::ptx::tcgen05_wait_ld();
#pragma unroll
            for (int col = 0; col < Config::partial_cols; col += 2) {
                const float2 values{
                    __uint_as_float(partial[col]),
                    __uint_as_float(partial[col + 1]),
                };
                scale_pair(result[base + col], result[base + col + 1], values, scale);
            }
        }
        if (group % Config::batch == Config::batch - 1 || group == groups - 1) {
            release_slot(&pipe.accum_empty[batch % accum_stages]);
        }
    }
}

struct OutputSlice {
    __nv_bfloat16* values;
    int width;
};

struct SplitOutput {
    OutputSlice slices[3];
};

bool packed_mlp_slices(const SplitOutput& output, std::size_t count, int width) {
    return count == 2 && output.slices[0].width == width && output.slices[1].width == width;
}

bool packed_tp2_qkv_slices(const SplitOutput& output, std::size_t count) {
    return (count == 2 && output.slices[0].width == 5120 && output.slices[1].width == 3072) ||
           (count == 3 && output.slices[0].width == 6144 && output.slices[1].width == 512 &&
            output.slices[2].width == 512);
}

template <class Output> __device__ OutputSlice locate_output(Output output, int width, int& col) {
    if constexpr (std::is_same_v<Output, SplitOutput>) {
        int index = 0;
        while (index < 2 && col >= output.slices[index].width) {
            col -= output.slices[index++].width;
        }
        return output.slices[index];
    } else {
        return {output, width};
    }
}

struct KernelShape {
    int rows;
    int cols;
    int groups;
    int row_tile_group;
};

template <class Config> using EpilogueRow = __nv_bfloat16[Config::cols + Config::store_width];

template <class Config>
__device__ __forceinline__ void store_tile(const EpilogueRow<Config>* epilogue, OutputSlice output,
                                           TileCoordinates tile, int rows) {
    const auto [row_base, column] = tile;
    const auto [values, width] = output;
    const int thread = static_cast<int>(threadIdx.x);
    if (width % Config::store_width == 0 && reinterpret_cast<std::uintptr_t>(values) % 16 == 0) {
        for (int index = thread * Config::store_width; index < Config::rows * Config::cols;
             index += Config::threads * Config::store_width) {
            const int row = index / Config::cols;
            const int col = index % Config::cols;
            if (row_base + row < rows && column + col < width) {
                auto* destination =
                    values + (static_cast<std::size_t>(row_base + row) * width) + column + col;
                *reinterpret_cast<uint4*>(destination) =
                    *reinterpret_cast<const uint4*>(&epilogue[row][col]);
            }
        }
    } else {
        for (int index = thread; index < Config::rows * Config::cols; index += Config::threads) {
            const int row = index / Config::cols;
            const int col = index % Config::cols;
            if (row_base + row < rows && column + col < width) {
                values[(static_cast<std::size_t>(row_base + row) * width) + column + col] =
                    epilogue[row][col];
            }
        }
    }
}

template <class Config, class Output>
__global__ __launch_bounds__(Config::threads, Config::resident) void fp8_tma(
    const __grid_constant__ CUtensorMap activation_map,
    const __grid_constant__ CUtensorMap weight_map, const float* activation_scales,
    const __nv_bfloat16* weight_scales, KernelShape shape, Output output) {
    alignas(1024) extern __shared__ unsigned char tiles[];
    __shared__ Pipeline<Config> pipe;
    const auto [rows, cols, groups, row_tile_group] = shape;
    auto* epilogue = reinterpret_cast<EpilogueRow<Config>*>(tiles);
    const int thread = static_cast<int>(threadIdx.x);
    const int warp = thread / warp_size;
    const int lane = thread % warp_size;
    const int block_x = static_cast<int>(blockIdx.x);
    const int block_y = static_cast<int>(blockIdx.y);
    const int row_base = ((block_y * row_tile_group) + (block_x % row_tile_group)) * Config::rows;
    const int col_base = (block_x / row_tile_group) * Config::cols;
    if (row_base >= rows) {
        return;
    }
    const unsigned shared = shared_address(tiles);
    if (threadIdx.x == 0) {
        for (int slot = 0; slot < Config::copy_slots; ++slot) {
            init_barrier(&pipe.copy_ready[slot], 1);
            init_barrier(&pipe.copy_empty[slot], 1);
        }
        for (int slot = 0; slot < accum_stages; ++slot) {
            init_barrier(&pipe.accum_ready[slot], 1);
            init_barrier(&pipe.accum_empty[slot], Config::consumers);
        }
        cuda::ptx::fence_mbarrier_init(cuda::ptx::sem_release, cuda::ptx::scope_cluster);
    }
    if (warp == Config::consumers) {
        allocate_tmem(&pipe.tmem, Config::tmem_cols);
    }
    __syncthreads();

    const int row_warps = Config::rows / warp_size;
    const int tmem_row = (warp % row_warps) * warp_size;
    const int local_row = tmem_row + lane;
    const int local_col = (warp / row_warps) * Config::warp_cols;
    const int tmem_col = Config::rows == 64 ? 0 : local_col;
    float result[Config::warp_cols] = {};
    if (warp < Config::consumers) {
        const int row = row_base + local_row;
        const auto* activation =
            row < rows ? activation_scales + (static_cast<std::size_t>(row) * groups) : nullptr;
        const int scale_col = Config::wide ? col_base + local_col : col_base;
        const auto* weight =
            weight_scales + (static_cast<std::size_t>(scale_col / group_size) * groups);
        const unsigned tmem = pipe.tmem + (static_cast<unsigned>(tmem_row) << 16) + tmem_col;
        accumulate(pipe, {activation, weight, groups, tmem}, result);
    } else if (warp == Config::consumers && lane == 0) {
        multiply_tiles(shared, pipe, groups);
    } else if (warp == Config::consumers + 1 && lane == 0) {
        produce_tiles(pipe, shared, {&activation_map, &weight_map}, {row_base, col_base}, groups);
    }
    __syncthreads();

    if (warp < Config::consumers) {
#pragma unroll
        for (int col = 0; col < Config::warp_cols; col += 2) {
            const auto packed = __floats2bfloat162_rn(result[col], result[col + 1]);
            *reinterpret_cast<__nv_bfloat162*>(&epilogue[local_row][local_col + col]) = packed;
        }
    }
    if (warp == Config::consumers) {
        free_tmem(&pipe.tmem, Config::tmem_cols);
    }
    __syncthreads();
    int column = col_base;
    const auto slice = locate_output(output, cols, column);
    store_tile<Config>(epilogue, slice, {row_base, column}, rows);
}

CUresult encode_map(PFN_cuTensorMapEncodeTiled_v12000 encode, CUtensorMap& map,
                    const std::uint8_t* data, int rows, int width, int tile) {
    return decode_proj::encode_tiled_map(encode, map, data,
                                         {CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, rows, width, tile},
                                         CU_TENSOR_MAP_L2_PROMOTION_NONE);
}

struct ByteSpan {
    std::uintptr_t begin;
    std::uintptr_t end;

    bool valid() const {
        return begin != 0 && begin < end;
    }
    bool overlaps(ByteSpan other) const {
        return begin < other.end && other.begin < end;
    }
};

template <typename Element> ByteSpan byte_span(const Element* pointer, std::size_t count) {
    const auto begin = reinterpret_cast<std::uintptr_t>(pointer);
    if (begin % alignof(Element) != 0 ||
        count > (std::numeric_limits<std::uintptr_t>::max() - begin) / sizeof(Element)) {
        return {};
    }
    return {begin, begin + (count * sizeof(Element))};
}

struct GemmShape {
    int rows;
    int out_width;
    int in_width;
};

bool valid_buffers(const std::uint8_t* weight, const __nv_bfloat16* weight_scales,
                   TextFp8ActivationView input, GemmShape shape, OutputSlice output) {
    const auto [rows, out_width, in_width] = shape;
    static_assert(std::numeric_limits<std::size_t>::digits >= 2 * std::numeric_limits<int>::digits);
    const auto activations = static_cast<std::size_t>(rows);
    const auto channels = static_cast<std::size_t>(out_width);
    const auto groups = static_cast<std::size_t>(text_fp8_group_count(in_width));
    const ByteSpan destination = byte_span(output.values, activations * output.width);
    const ByteSpan sources[]{
        byte_span(weight, channels * in_width),
        byte_span(weight_scales, text_fp8_group_count(out_width) * groups),
        byte_span(input.values, activations * in_width),
        byte_span(input.scales, activations * groups),
    };
    return destination.valid() && std::ranges::all_of(sources, [destination](ByteSpan source) {
               return source.valid() && !source.overlaps(destination);
           });
}

cudaError_t current_stream_device(cudaStream_t stream, int& device) {
    auto status = cudaGetDevice(&device);
    if (status != cudaSuccess) {
        return status;
    }
    int stream_device = 0;
    status = cudaStreamGetDevice(stream, &stream_device);
    if (status != cudaSuccess) {
        return status;
    }
    return stream_device == device ? cudaSuccess : cudaErrorInvalidResourceHandle;
}

cudaError_t consume_tma_error(cudaError_t direct) {
    const auto recorded = cudaGetLastError();
    return !ops_sm100::terminal_cuda_error(direct) && ops_sm100::terminal_cuda_error(recorded)
               ? recorded
               : direct;
}

struct TmaLaunch {
    cudaStream_t stream;
    int device;
    int row_tile_group = 1;
};

template <class Config, class Output>
std::optional<cudaError_t>
launch_tma(const std::uint8_t* weight, const __nv_bfloat16* weight_scales,
           TextFp8ActivationView input, GemmShape shape, Output output, TmaLaunch launch) {
    const auto [rows, out_width, in_width] = shape;
    const auto device = launch.device;
    const auto row_tile_group = launch.row_tile_group;
    constexpr int shared_bytes = Config::copies * Config::stage_bytes;
    const auto kernel = fp8_tma<Config, Output>;
    cudaFuncAttributes attributes{};
    auto status = cudaFuncGetAttributes(&attributes, kernel);
    if (status == cudaErrorInvalidDeviceFunction || status == cudaErrorNoKernelImageForDevice) {
        return std::nullopt;
    }
    if (status != cudaSuccess) {
        return status;
    }
    int shared_limit = 0;
    status = cudaDeviceGetAttribute(&shared_limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    if (status != cudaSuccess) {
        return status;
    }
    if (static_cast<std::size_t>(shared_limit) < shared_bytes + attributes.sharedSizeBytes) {
        return std::nullopt;
    }
    void* entry = nullptr;
    status = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &entry, 12000,
                                              cudaEnableDefault, nullptr);
    if (status == cudaErrorNotSupported) {
        const auto recorded = cudaGetLastError();
        if (recorded == cudaSuccess || recorded == status)
            return std::nullopt;
        return recorded;
    }
    if (status == cudaSuccess && !entry) {
        return std::nullopt;
    }
    if (status != cudaSuccess) {
        return status;
    }
    const auto encode = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(entry);
    CUtensorMap activation_map;
    CUtensorMap weight_map;
    auto encoded = encode_map(encode, activation_map, input.values, rows, in_width, Config::rows);
    if (encoded == CUDA_SUCCESS) {
        encoded = encode_map(encode, weight_map, weight, out_width, in_width, Config::cols);
    }
    if (encoded != CUDA_SUCCESS) {
        if (encoded == CUDA_ERROR_NOT_SUPPORTED) {
            return std::nullopt;
        }
        return ops_sm100::cuda_driver_status(encoded);
    }
    status =
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes);
    if (status != cudaSuccess) {
        return consume_tma_error(status);
    }
    KernelShape kernel_shape{rows, out_width, in_width / group_size, row_tile_group};
    void* args[] = {
        &activation_map,
        &weight_map,
        static_cast<void*>(&input.scales),
        static_cast<void*>(&weight_scales),
        &kernel_shape,
        static_cast<void*>(&output),
    };
    const dim3 grid((1 + (out_width - 1) / Config::cols) * row_tile_group,
                    1 + (rows - 1) / (Config::rows * row_tile_group));
    const auto launched =
        cudaLaunchKernel(kernel, grid, Config::threads, args, shared_bytes, launch.stream);
    return launched == cudaSuccess ? launched : consume_tma_error(launched);
}

std::optional<cudaError_t> tma_device(cudaStream_t stream, int& device) {
    auto status = current_stream_device(stream, device);
    if (status != cudaSuccess) {
        return status;
    }
    int major = 0;
    int minor = 0;
    status = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    if (status == cudaSuccess) {
        status = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
    }
    if (status != cudaSuccess) {
        return status;
    }
    if (major != 10 || minor != 0) {
        return std::nullopt;
    }
    return cudaSuccess;
}

std::optional<cudaError_t> launch_single_tma(const std::uint8_t* weight,
                                             const __nv_bfloat16* weight_scales,
                                             TextFp8ActivationView input, GemmShape shape,
                                             __nv_bfloat16* output, TmaLaunch launch,
                                             bool grouped_projection) {
    const auto [rows, out_width, in_width] = shape;
    const auto device = launch.device;
    if (rows == 1024 && out_width == 5120 && in_width == 17408) {
        const auto paired = launch_tma<Tile<128, 128, 6, 2, 1, 2>>(
            weight, weight_scales, input, shape, output, {launch.stream, device, 8});
        if (paired) {
            return paired;
        }
    }
    if (grouped_projection && rows == 4096 && in_width == 3072 && out_width == 5120) {
        const auto wide = launch_tma<Tile<128, packed_wide_tile_cols, 3, 1, 1>>(
            weight, weight_scales, input, shape, output, launch);
        if (wide) {
            return wide;
        }
    }
    if (grouped_projection && rows == 4096 && in_width == 6144 && out_width == 5120) {
        const auto wide = launch_tma<Tile<128, packed_wide_tile_cols, 4, 1, 1>>(
            weight, weight_scales, input, shape, output, {launch.stream, device, rows / 128});
        if (wide) {
            return wide;
        }
    }
    const bool narrow_high_k = in_width >= 8192 && rows < 1024;
    if (rows > 128 && (rows < 1024 || grouped_projection) &&
        (out_width >= 8192 || in_width >= 6144)) {
        const auto paired =
            launch_tma<Tile<128, 128, 6, 2, 1, 2>>(weight, weight_scales, input, shape, output,
                                                   {launch.stream, device, 1 + ((rows - 1) / 128)});
        if (paired) {
            return paired;
        }
    }
    if ((rows <= 64 && out_width >= 4096) || narrow_high_k) {
        return launch_tma<Tile<64, 128, 6, 2, 1>>(weight, weight_scales, input, shape, output,
                                                  launch);
    }
    if (out_width >= 8192 || in_width >= 6144) {
        return launch_tma<Tile<128, 128, 6, 2, 1>>(weight, weight_scales, input, shape, output,
                                                   launch);
    }
    if (out_width < 1024) {
        return launch_tma<Tile<128, 32, 4, 1, 2>>(weight, weight_scales, input, shape, output,
                                                  launch);
    }
    return launch_tma<Tile<128, 64, 4, 1, 2>>(weight, weight_scales, input, shape, output, launch);
}

struct PackedSlices {
    SplitOutput output{};
    std::size_t count{};
    int total_width{};
    bool wide_slices{true};
};

std::optional<cudaError_t> collect_packed_slices(std::span<const PrefillFp8Projection> projections,
                                                 int in_width, PackedSlices& packed) {
    const auto& first = *projections.begin();
    const auto scale_width = static_cast<std::size_t>(in_width / group_size);
    for (const auto& projection : projections) {
        if (projection.width <= 0 ||
            projection.width > std::numeric_limits<int>::max() - packed.total_width) {
            return cudaErrorInvalidValue;
        }
        const auto weights =
            byte_span(first.weight, static_cast<std::size_t>(packed.total_width) * in_width);
        const auto scales = byte_span(
            first.scales, static_cast<std::size_t>(packed.total_width / group_size) * scale_width);
        if (projection.width % group_size != 0 ||
            reinterpret_cast<std::uintptr_t>(projection.weight) != weights.end ||
            reinterpret_cast<std::uintptr_t>(projection.scales) != scales.end) {
            return std::nullopt;
        }
        packed.wide_slices &= projection.width % packed_wide_tile_cols == 0;
        packed.output.slices[packed.count++] = {projection.output, projection.width};
        packed.total_width += projection.width;
    }
    return cudaSuccess;
}

bool valid_packed_slices(const PrefillFp8Projection& first, TextFp8ActivationView input,
                         GemmShape shape, const PackedSlices& packed) {
    for (std::size_t slice = 0; slice < packed.count; ++slice) {
        const auto destination = packed.output.slices[slice];
        if (!valid_buffers(first.weight, first.scales, input, shape, destination)) {
            return false;
        }
        const auto span =
            byte_span(destination.values, static_cast<std::size_t>(shape.rows) * destination.width);
        for (std::size_t previous = 0; previous < slice; ++previous) {
            const auto [other, other_width] = packed.output.slices[previous];
            if (span.overlaps(
                    byte_span(other, static_cast<std::size_t>(shape.rows) * other_width))) {
                return false;
            }
        }
    }
    return true;
}

bool packed_grouped_wide(GemmShape shape, const PackedSlices& packed, bool wide_mlp) {
    if (!packed.wide_slices || shape.in_width != 5120 ||
        (shape.rows != 2048 && shape.rows != 4096)) {
        return false;
    }
    return wide_mlp ||
           (shape.rows == 4096 && (packed_tp2_qkv_slices(packed.output, packed.count) ||
                                   packed_mlp_slices(packed.output, packed.count, 8704)));
}

std::optional<cudaError_t> launch_packed_tma(const PrefillFp8Projection& first,
                                             TextFp8ActivationView input, GemmShape shape,
                                             const PackedSlices& packed, TmaLaunch launch,
                                             bool grouped_projection, int sm_count) {
    const auto [rows, total_width, in_width] = shape;
    const auto& [output, count, packed_width, wide_slices] = packed;
    const auto device = launch.device;
    const bool packed_mlp_chunk = packed_mlp_slices(output, count, 17408);
    const bool packed_wide_mlp = packed_mlp_chunk || total_width == 16384 || total_width == 14336;
    using WideTile = Tile<128, packed_wide_tile_cols, 4, 1, 1>;
    const int row_tiles = rows / WideTile::rows;
    bool prefer_wide = grouped_projection && packed_grouped_wide(shape, packed, packed_wide_mlp);
    if (!prefer_wide && sm_count > 0 && wide_slices && rows % WideTile::rows == 0) {
        const auto blocks = static_cast<std::int64_t>(row_tiles) * (total_width / WideTile::cols);
        prefer_wide = blocks * 2 >= static_cast<std::int64_t>(sm_count) * 3;
    }
    if (prefer_wide) {
        const auto wide = launch_tma<WideTile>(first.weight, first.scales, input, shape, output,
                                               {launch.stream, device, row_tiles});
        if (wide) {
            return wide;
        }
    }
    if ((rows == 768 || grouped_projection) && in_width == 5120 && packed_mlp_chunk) {
        using GateUpTile = Tile<128, 128, 3, 1, 2, 1, true>;
        const auto compact =
            launch_tma<GateUpTile>(first.weight, first.scales, input, shape, output,
                                   {launch.stream, device, rows / GateUpTile::rows});
        if (compact) {
            return compact;
        }
    }
    if (rows == 1024 && in_width == 5120 && wide_slices && packed_wide_mlp) {
        const auto wide = launch_tma<Tile<128, packed_wide_tile_cols, 4, 1, 1>>(
            first.weight, first.scales, input, shape, output,
            {launch.stream, device, packed_mlp_chunk ? 8 : 1});
        if (wide) {
            return wide;
        }
    }
    if (rows < 1024 || grouped_projection) {
        const TmaLaunch paired_launch{launch.stream, device, 1 + ((rows - 1) / 128)};
        const auto paired =
            wide_slices ? launch_tma<Tile<128, packed_wide_tile_cols, 4, 1, 1, 2>>(
                              first.weight, first.scales, input, shape, output, paired_launch)
                        : launch_tma<Tile<128, 128, 6, 2, 1, 2>>(first.weight, first.scales, input,
                                                                 shape, output, paired_launch);
        if (paired) {
            return paired;
        }
    }
    return launch_tma<Tile<128, 128, 6, 2, 1>>(first.weight, first.scales, input, shape, output,
                                               launch);
}
}

std::optional<cudaError_t> try_text_fp8_gemm_sm100(const std::uint8_t* weight,
                                                   const __nv_bfloat16* weight_scales,
                                                   TextFp8ActivationView input, int rows,
                                                   int out_width, int in_width,
                                                   __nv_bfloat16* output, cudaStream_t stream) {
    return try_text_fp8_gemm_sm100(weight, weight_scales, input, rows, out_width, in_width, output,
                                   stream, false);
}

std::optional<cudaError_t> try_text_fp8_gemm_sm100(const std::uint8_t* weight,
                                                   const __nv_bfloat16* weight_scales,
                                                   TextFp8ActivationView input, int rows,
                                                   int out_width, int in_width,
                                                   __nv_bfloat16* output, cudaStream_t stream,
                                                   bool allow_large_rows, bool grouped_projection) {
    const GemmShape shape{rows, out_width, in_width};
    if (rows <= 0 || out_width <= 0 || in_width <= 0 ||
        !valid_buffers(weight, weight_scales, input, shape, {output, out_width})) {
        return cudaErrorInvalidValue;
    }
    const int prefill_max_rows =
        grouped_projection ? grouped_prefill_max_rows : serial_prefill_max_rows;
    const int max_rows = allow_large_rows ? prefill_max_rows : text_embedding_max_rows;
    if (rows < 3 || rows > max_rows || in_width % group_size != 0 ||
        reinterpret_cast<std::uintptr_t>(weight) % 16 != 0 ||
        reinterpret_cast<std::uintptr_t>(input.values) % 16 != 0) {
        return std::nullopt;
    }
    int device = 0;
    const auto status = tma_device(stream, device);
    if (status != cudaSuccess) {
        return status;
    }
    return launch_single_tma(weight, weight_scales, input, shape, output, {stream, device},
                             grouped_projection);
}

std::optional<cudaError_t> try_prefill_fp8_packed_sm100(TextFp8ActivationView input, int rows,
                                                        int in_width,
                                                        const PrefillFp8Projection* projections,
                                                        std::size_t count, cudaStream_t stream,
                                                        bool grouped_projection) {
    if (rows <= 0 || in_width <= 0 || count < 2 || count > 3) {
        return cudaErrorInvalidValue;
    }
    const std::span slices(projections, count);
    const auto& first = slices.front();
    const int max_rows = grouped_projection ? grouped_prefill_max_rows : serial_prefill_max_rows;
    if (rows < 256 || rows > max_rows || in_width % group_size != 0 ||
        reinterpret_cast<std::uintptr_t>(input.values) % 16 != 0 ||
        reinterpret_cast<std::uintptr_t>(first.weight) % 16 != 0) {
        return std::nullopt;
    }
    PackedSlices packed;
    if (const auto status = collect_packed_slices(slices, in_width, packed);
        status != cudaSuccess) {
        return status;
    }
    const GemmShape shape{rows, packed.total_width, in_width};
    if (!valid_packed_slices(first, input, shape, packed)) {
        return cudaErrorInvalidValue;
    }
    decode_proj::LaunchTarget target{};
    const auto prepared = decode_proj::prepare_launch(stream, target);
    if (prepared && *prepared != cudaSuccess) {
        return prepared;
    }
    if (!prepared) {
        if (const auto status = tma_device(stream, target.device); status != cudaSuccess) {
            return status;
        }
        target.sm_count = 0;
    }
    return launch_packed_tma(first, input, shape, packed, {stream, target.device},
                             grouped_projection, target.sm_count);
}

std::optional<cudaError_t>
try_prefill_fp8_packed_sm100(TextFp8ActivationView input, int rows, int in_width,
                             std::initializer_list<PrefillFp8Projection> projections,
                             cudaStream_t stream, bool grouped_projection) {
    return try_prefill_fp8_packed_sm100(input, rows, in_width, projections.begin(),
                                        projections.size(), stream, grouped_projection);
}

}
