#include "sglang/text/gqa/tmem_ops.cuh"
#include "sglang/ops/cuda_status.h"
#include "sglang/text/prefill_attn_sm100.h"
#include "sglang/text_attention.h"
#include <algorithm>
#include <climits>
#include <cudaTypedefs.h>
#include <memory>

namespace sglang {

using namespace gqa_prefill;
using namespace gqa_prefill::tmem;

namespace gqa_prefill::tmem {

cudaError_t consume_prefill_submission(cudaError_t status) {
    const auto recorded = cudaGetLastError();
    if (status == cudaSuccess ||
        (!ops_sm100::terminal_cuda_error(status) && ops_sm100::terminal_cuda_error(recorded))) {
        return recorded;
    }
    return status;
}

namespace {

template <typename Function>
cudaError_t load_driver_entry(const char* name, unsigned version, Function& function,
                              cudaDriverEntryPointQueryResult* query) {
    void* address = nullptr;
    const auto status =
        cudaGetDriverEntryPointByVersion(name, &address, version, cudaEnableDefault, query);
    if (status == cudaSuccess && (query == nullptr || *query == cudaDriverEntryPointSuccess)) {
        function = reinterpret_cast<Function>(address);
    }
    return status;
}

template <std::size_t Rank>
CUresult encode_tile(PFN_cuTensorMapEncodeTiled_v12000 encode, CUtensorMap& map, void* source,
                     CUtensorMapDataType type, const cuuint64_t (&shape)[Rank],
                     const cuuint64_t (&strides)[Rank - 1], const cuuint32_t (&box)[Rank],
                     CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_NONE) {
    constexpr cuuint32_t elements[] = {1, 1, 1};
    return encode(&map, type, static_cast<unsigned>(Rank), source, shape, strides, box, elements,
                  CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

}

std::optional<cudaError_t> encode_pair_maps(Mxfp8KvCache cache, PairMaps& maps) {
    PFN_cuTensorMapEncodeTiled_v12000 encode = nullptr;
    cudaDriverEntryPointQueryResult query{};
    const auto status = load_driver_entry("cuTensorMapEncodeTiled", 12000, encode, &query);
    if (status == cudaErrorNotSupported || status == cudaErrorSymbolNotFound) {
        return std::nullopt;
    }
    if (status != cudaSuccess) {
        return status;
    }
    if (encode == nullptr) {
        return std::nullopt;
    }
    const cuuint64_t width = static_cast<cuuint64_t>(cache.kv_heads) * channels;
    const cuuint64_t strides[] = {width, width * flash_keys};
    const cuuint64_t shape[] = {
        width,
        flash_keys,
        static_cast<cuuint64_t>(cache.page_count) * pair_page_halves,
    };
    constexpr cuuint32_t key_box[] = {channels, pair_key_rows, pair_page_halves};
    constexpr cuuint32_t value_box[] = {pair_value_channels, flash_keys, pair_page_halves};
    constexpr cuuint64_t scale_stride[] = {pair_scale_bytes};
    const cuuint64_t scale_shape[] = {
        pair_scale_bytes / 4,
        static_cast<cuuint64_t>(cache.page_count) * cache.kv_heads,
    };
    constexpr cuuint32_t scale_box[] = {pair_scale_bytes / 4, 1};
    auto result = encode_tile(encode, maps.keys, cache.key_payload, CU_TENSOR_MAP_DATA_TYPE_UINT8,
                              shape, strides, key_box);
    if (result == CUDA_SUCCESS) {
        result =
            encode_tile(encode, maps.values, cache.value_payload, CU_TENSOR_MAP_DATA_TYPE_UINT8,
                        shape, strides, value_box, CU_TENSOR_MAP_SWIZZLE_128B);
    }
    if (result == CUDA_SUCCESS) {
        result = encode_tile(encode, maps.key_scales, cache.key_scales,
                             CU_TENSOR_MAP_DATA_TYPE_UINT32, scale_shape, scale_stride, scale_box);
    }
    if (result == CUDA_SUCCESS) {
        result = encode_tile(encode, maps.value_scales, cache.value_scales,
                             CU_TENSOR_MAP_DATA_TYPE_UINT32, scale_shape, scale_stride, scale_box);
    }
    if (result == CUDA_ERROR_INVALID_VALUE || result == CUDA_ERROR_NOT_SUPPORTED) {
        return std::nullopt;
    }
    return ops_sm100::cuda_driver_status(result);
}

std::optional<cudaError_t> encode_flash_maps(Mxfp8KvCache cache, CUtensorMap& key_map,
                                             CUtensorMap& value_map, bool automatic) {
    PFN_cuTensorMapEncodeTiled_v12000 encode = nullptr;
    const auto status = load_driver_entry("cuTensorMapEncodeTiled", 12000, encode, nullptr);
    if (status != cudaSuccess) {
        return flash_setup_error(status, automatic && status == cudaErrorNotSupported);
    }
    if (encode == nullptr) {
        return std::nullopt;
    }
    constexpr cuuint32_t tile[] = {channels, flash_keys};
    const cuuint64_t stride[] = {static_cast<cuuint64_t>(cache.kv_heads) * channels};
    const cuuint64_t shape[] = {
        stride[0],
        static_cast<cuuint64_t>(cache.page_count) * mxfp8_page_size,
    };
    const auto encode_payload = [&](CUtensorMap& map, std::uint8_t* data) {
        return encode_tile(encode, map, data, CU_TENSOR_MAP_DATA_TYPE_UINT8, shape, stride, tile);
    };
    auto result = encode_payload(key_map, cache.key_payload);
    if (result == CUDA_SUCCESS) {
        result = encode_payload(value_map, cache.value_payload);
    }
    if (!automatic) {
        return result == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue;
    }
    if (result == CUDA_ERROR_INVALID_VALUE || result == CUDA_ERROR_NOT_SUPPORTED) {
        return std::nullopt;
    }
    return ops_sm100::cuda_driver_status(result);
}

}

namespace {

struct StagedExtent {
    std::size_t bytes;
    std::size_t alignment;
};

struct StagedRange {
    std::uintptr_t begin;
    std::size_t bytes;
    std::size_t alignment;

    StagedRange(const void* pointer, StagedExtent extent)
        : begin(reinterpret_cast<std::uintptr_t>(pointer)), bytes(extent.bytes),
          alignment(extent.alignment) {
    }

    bool valid() const {
        return (begin != 0U) && (bytes != 0U) && begin % alignment == 0 &&
               bytes <= UINTPTR_MAX - begin;
    }

    bool overlaps(const StagedRange& other) const {
        return begin < other.begin + other.bytes && other.begin < begin + bytes;
    }
};

template <int Count>
bool valid_staged_ranges(const decoder::PagedPrefillSequence* sequences, StagedRange keys,
                         StagedRange values) {
    constexpr auto head_bytes = channels * sizeof(Bf16);
    const auto row_bytes =
        static_cast<std::size_t>(gqa_query_heads(sequences[0].cache.kv_heads)) * head_bytes;
    static_assert(head_bytes % alignof(uint4) == 0);
    static_assert(mxfp8_payload_bytes_per_page % alignof(uint4) == 0 &&
                  mxfp8_scale_bytes_per_page % alignof(std::uint64_t) == 0);
    static_assert(SIZE_MAX / mxfp8_payload_bytes_per_page >= INT_MAX);
    if (row_bytes == 0) {
        return false;
    }
    if (!keys.valid() || !values.valid() || keys.overlaps(values)) {
        return false;
    }
    for (int lane = 0; lane < Count; ++lane) {
        const auto& sequence = sequences[lane];
        const StagedRange output(sequence.output, {
                                                      sequence.rows * row_bytes,
                                                      Count > 1 ? alignof(uint4) : alignof(Bf16),
                                                  });
        if (!output.valid() || output.overlaps(keys) || output.overlaps(values)) {
            return false;
        }
        for (int peer = 0; peer < Count; ++peer) {
            const auto& other = sequences[peer];
            const auto pages = static_cast<std::size_t>(other.cache.page_count);
            const auto logical_pages =
                (other.position + other.rows + mxfp8_page_size - 1) / mxfp8_page_size;
            const auto page_table_bytes = logical_pages * sizeof(std::int32_t);
            const auto payload_bytes = pages * gqa_payload_bytes_per_page(other.cache.kv_heads);
            const auto scale_bytes = pages * gqa_scale_bytes_per_page(other.cache.kv_heads);
            const StagedRange inputs[] = {
                {other.queries, {other.rows * row_bytes, alignof(Bf16)}},
                {other.pages.device_pages, {page_table_bytes, alignof(std::int32_t)}},
                {other.cache.key_payload, {payload_bytes, alignof(uint4)}},
                {other.cache.value_payload, {payload_bytes, alignof(uint4)}},
                {other.cache.key_scales, {scale_bytes, alignof(std::uint64_t)}},
                {other.cache.value_scales, {scale_bytes, alignof(std::uint64_t)}},
            };
            for (const auto& input : inputs) {
                if (!input.valid() || input.overlaps(output) || input.overlaps(keys) ||
                    input.overlaps(values)) {
                    return false;
                }
            }
            if (peer < lane &&
                output.overlaps({other.output, {other.rows * row_bytes, output.alignment}})) {
                return false;
            }
        }
    }
    return true;
}

template <typename Function>
std::optional<cudaError_t> staged_driver_entry(const char* name, unsigned version,
                                               Function& function) {
    cudaDriverEntryPointQueryResult query{};
    const auto status = load_driver_entry(name, version, function, &query);
    if (status != cudaSuccess) {
        return flash_setup_error(status, status == cudaErrorNotSupported ||
                                             status == cudaErrorSymbolNotFound);
    }
    return function != nullptr ? std::optional{cudaSuccess} : std::nullopt;
}

std::optional<cudaError_t> staged_stream_context(cudaStream_t stream) {
    if ((stream == nullptr) || stream == cudaStreamLegacy || stream == cudaStreamPerThread) {
        return std::nullopt;
    }
    PFN_cuCtxGetCurrent_v4000 get_current = nullptr;
    if (const auto status = staged_driver_entry("cuCtxGetCurrent", 4000, get_current);
        !status || *status != cudaSuccess) {
        return status;
    }
    PFN_cuStreamGetCtx_v9020 get_stream = nullptr;
    if (const auto status = staged_driver_entry("cuStreamGetCtx", 9020, get_stream);
        !status || *status != cudaSuccess) {
        return status;
    }
    CUcontext current = nullptr;
    CUcontext context = nullptr;
    auto status = get_current(&current);
    if (status == CUDA_SUCCESS && (current != nullptr)) {
        status = get_stream(stream, &context);
    }
    if (status == CUDA_SUCCESS) {
        return (current != nullptr) && context == current ? std::optional{cudaSuccess}
                                                          : std::nullopt;
    }
    if (status == CUDA_ERROR_NOT_SUPPORTED) {
        return std::nullopt;
    }
    return ops_sm100::cuda_driver_status(status);
}

std::optional<cudaError_t> staged_submission(cudaError_t status) {
    if (status == cudaSuccess)
        return status;
    const bool unavailable =
        paired_kernel_unavailable(status) || status == cudaErrorInvalidConfiguration ||
        status == cudaErrorInvalidClusterSize || status == cudaErrorLaunchOutOfResources;
    if (unavailable)
        return flash_setup_error(status, true);
    return consume_prefill_submission(status);
}

std::optional<cudaError_t> encode_staged_maps(int full_pages, int kv_heads, std::uint16_t* keys,
                                              std::uint16_t* values, StagedPairMaps& maps,
                                              bool single = false, bool page = false,
                                              bool strict = false) {
    PFN_cuTensorMapEncodeTiled_v12000 encode = nullptr;
    if (const auto status = staged_driver_entry("cuTensorMapEncodeTiled", 12000, encode);
        !status || *status != cudaSuccess) {
        return status;
    }
    constexpr cuuint64_t width_bytes = tmem_swizzle * sizeof(std::uint16_t);
    constexpr cuuint64_t strides[] = {width_bytes, width_bytes * mxfp8_page_size};
    const cuuint64_t shape[] = {
        tmem_swizzle,
        mxfp8_page_size,
        static_cast<cuuint64_t>(full_pages) * kv_heads * staged_planes,
    };
    const cuuint32_t tile_rows = single ? flash_keys : pair_key_rows;
    const cuuint32_t key_rows = page ? mxfp8_page_size : tile_rows;
    const cuuint32_t key_box[] = {tmem_swizzle, key_rows, staged_planes};
    const cuuint32_t value_box[] = {
        tmem_swizzle,
        flash_keys,
        static_cast<cuuint32_t>(single ? staged_planes : staged_planes / 2),
    };
    const auto encode_map = [&](CUtensorMap& map, void* source, const auto& box) {
        return encode_tile(encode, map, source, CU_TENSOR_MAP_DATA_TYPE_UINT16, shape, strides, box,
                           CU_TENSOR_MAP_SWIZZLE_128B);
    };
    auto result = encode_map(maps.keys, keys, key_box);
    if (result == CUDA_SUCCESS) {
        result = encode_map(maps.values, values, value_box);
    }
    if (result == CUDA_ERROR_NOT_SUPPORTED || (result == CUDA_ERROR_INVALID_VALUE && !strict)) {
        return std::nullopt;
    }
    return ops_sm100::cuda_driver_status(result);
}

template <bool Strict = false>
std::optional<cudaError_t> prepare_staged_single_kernel(const void* kernel,
                                                        const cudaLaunchConfig_t& config) {
    int device = 0;
    auto status = cudaGetDevice(&device);
    if (status != cudaSuccess)
        return status;
    cudaDeviceProp properties{};
    status = cudaGetDeviceProperties(&properties, device);
    if (status != cudaSuccess)
        return status;
    if (properties.major != 10 || properties.minor != 0)
        return std::nullopt;
    const auto prepared =
        prepare_flash_kernel(kernel, config.dynamicSmemBytes, properties, !Strict);
    if (!prepared || *prepared != cudaSuccess)
        return prepared;
    int blocks = 0;
    status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks, kernel, static_cast<int>(config.blockDim.x), config.dynamicSmemBytes);
    if (status != cudaSuccess) {
        if constexpr (Strict)
            return status;
        return flash_setup_error(status, paired_kernel_unavailable(status) ||
                                             status == cudaErrorInvalidConfiguration ||
                                             status == cudaErrorInvalidValue);
    }
    return blocks > 0 ? std::optional{cudaSuccess} : std::nullopt;
}

constexpr int staged_causal_group_rows = 4 * flash_chunk;
constexpr int staged_causal_early_context = 32768;
constexpr int staged_rank_page_min_position = 8192 - staged_causal_group_rows;

struct StagedPageCount {
    int full;
    int total;
};

struct StagedLaunch {
    const void* kernel;
    cudaLaunchConfig_t config;
    StagedPairMaps maps;
};

template <int Count, bool CausalGroup, bool Partial>
std::optional<cudaError_t> prepare_long_page(const StagedRequests<Count>& requests,
                                             const StagedPlanes& planes, int total_pages,
                                             StagedLaunch& launch) {
    for (const auto& request : requests.items) {
        if (reinterpret_cast<std::uintptr_t>(request.output) % alignof(uint4) != 0) {
            return std::nullopt;
        }
    }
    const int kv_heads = requests.items[0].cache.kv_heads;
    const auto* kernel = reinterpret_cast<const void*>(tmem_staged_page_attention<Count>);
    if constexpr (CausalGroup || Partial) {
        if (kv_heads == gqa_rank_geometry.kv_heads) {
            kernel = reinterpret_cast<const void*>(tmem_staged_page_attention<Count, true>);
        }
    }
    auto local = launch.config;
    local.blockDim.x = staged_compact_threads;
    local.dynamicSmemBytes = sizeof(StagedPageTile);
    const auto prepared = prepare_staged_single_kernel<true>(kernel, local);
    if (const auto status = consume_prefill_submission(prepared.value_or(cudaSuccess));
        status != cudaSuccess)
        return status;
    if (!prepared)
        return std::nullopt;
    const auto encoded = encode_staged_maps(total_pages, kv_heads, planes.keys, planes.values,
                                            launch.maps, true, true, true);
    if (const auto status = consume_prefill_submission(encoded.value_or(cudaSuccess));
        status != cudaSuccess) {
        const bool early_causal_group =
            CausalGroup &&
            requests.items[0].position <= staged_causal_early_context - staged_causal_group_rows;
        if (early_causal_group && encoded == cudaErrorMemoryAllocation &&
            status == cudaErrorMemoryAllocation)
            return std::nullopt;
        return status;
    }
    if (encoded) {
        launch.kernel = kernel;
        launch.config = local;
    }
    return encoded;
}

template <int Count, bool Partial, bool CausalGroup>
std::optional<cudaError_t> prepare_single_staging(const StagedRequests<Count>& requests,
                                                  const StagedPlanes& planes, int total_pages,
                                                  StagedLaunch& launch) {
    if (!Partial && requests.items[0].position % flash_chunk != 0) {
        return std::nullopt;
    }
    const auto* const kernel =
        Partial ? reinterpret_cast<const void*>(tmem_staged_page_attention<Count>)
                : reinterpret_cast<const void*>(tmem_staged_single_attention<Count>);
    auto config = launch.config;
    config.dynamicSmemBytes = sizeof(StagedSingleTile);
    if constexpr (CausalGroup) {
        config.blockDim.x = staged_compact_threads;
    }
    if constexpr (Partial) {
        int rows = 0;
        for (const int active : requests.rows) {
            rows = std::max(rows, active);
        }
        config.gridDim.x = (rows + flash_rows - 1) / flash_rows;
    }
    const auto prepared = prepare_staged_single_kernel(kernel, config);
    if (!prepared || *prepared != cudaSuccess) {
        return prepared;
    }
    const auto encoded = encode_staged_maps(total_pages, requests.items[0].cache.kv_heads,
                                            planes.keys, planes.values, launch.maps, true, Partial);
    if (!encoded || *encoded == cudaErrorMemoryAllocation) {
        return std::nullopt;
    }
    if (*encoded == cudaSuccess) {
        launch.kernel = kernel;
        launch.config = config;
    }
    return encoded;
}

template <int Count, bool Partial, bool CausalGroup, bool LongPage>
StagedLaunch staged_launch(const StagedRequests<Count>& requests, cudaStream_t stream) {
    auto paired = tmem_staged_pair_attention<false, Count>;
    if constexpr (Count == 1) {
        if (requests.items[0].position % mxfp8_page_size != 0) {
            paired = tmem_staged_pair_attention<true, Count>;
        }
    }
    auto config =
        paired_config(sizeof(StagedPairTile), gqa_head_pairs(requests.items[0].cache), stream);
    if constexpr (Count > 1) {
        config.gridDim.z = Count;
        config.blockDim.x = staged_compact_threads;
    }
    if constexpr (CausalGroup) {
        config.gridDim.x = requests.rows[0] / flash_rows;
    }
    if constexpr (Partial && LongPage) {
        config.gridDim.x = (requests.rows[0] + flash_rows - 1) / flash_rows;
    }
    return {reinterpret_cast<const void*>(paired), config, {}};
}

template <int Count, bool Partial, bool CausalGroup, bool LongPage>
std::optional<cudaError_t> submit_staged_requests(StagedRequests<Count>& requests,
                                                  StagedPlanes planes, StagedPageCount pages,
                                                  cudaStream_t stream) {
    auto launch = staged_launch<Count, Partial, CausalGroup, LongPage>(requests, stream);
    std::optional<cudaError_t> prepared;
    if constexpr (LongPage) {
        prepared =
            prepare_long_page<Count, CausalGroup, Partial>(requests, planes, pages.total, launch);
    } else if constexpr (Count == 4 || CausalGroup) {
        prepared = prepare_single_staging<Count, Partial, CausalGroup>(requests, planes,
                                                                       pages.total, launch);
    }
    if (prepared && *prepared != cudaSuccess) {
        return prepared;
    }
    if (!prepared) {
        if constexpr (Partial || CausalGroup) {
            return std::nullopt;
        }
        if (const auto status = prepare_paired_kernel(launch.kernel, launch.config);
            !status || *status != cudaSuccess) {
            return status;
        }
        const auto encoded =
            encode_staged_maps(pages.full * Count, requests.items[0].cache.kv_heads, planes.keys,
                               planes.values, launch.maps);
        if (!encoded || *encoded == cudaErrorMemoryAllocation) {
            return std::nullopt;
        }
        if (*encoded != cudaSuccess) {
            return encoded;
        }
    }
    void* decode_args[] = {&requests, &planes};
    const auto decoded = cudaLaunchKernel(pair_predecode<Count, Partial>,
                                          dim3(pages.full, requests.items[0].cache.kv_heads, Count),
                                          channels, decode_args, 0, stream);
    const bool strict = LongPage && prepared.has_value();
    const auto decode_status = strict ? consume_prefill_submission(decoded) : decoded;
    if (decode_status != cudaSuccess) {
        return strict ? std::optional{decode_status} : staged_submission(decode_status);
    }
    void* args[] = {&requests, &launch.maps, static_cast<void*>(&planes.invalid)};
    const auto submitted =
        cudaLaunchKernel(launch.kernel, launch.config.gridDim, launch.config.blockDim, args,
                         launch.config.dynamicSmemBytes, stream);
    return strict ? std::optional{consume_prefill_submission(submitted)}
                  : staged_submission(submitted);
}

template <bool Partial, bool CausalGroup, bool LongPage>
bool valid_staged_rows(const decoder::PagedPrefillSequence& sequence, int position) {
    const int rows = sequence.rows;
    if constexpr (Partial) {
        constexpr int max_visible = LongPage ? text_attention_max_tokens : 32768;
        constexpr int max_rows = CausalGroup ? staged_causal_group_rows : flash_chunk;
        if (rows < 1 || rows > max_rows || sequence.position < 0 ||
            sequence.position > max_visible - rows)
            return false;
        if constexpr (LongPage) {
            return rows >= decoder::staged_resident_min_rows ||
                   (sequence.cache.kv_heads == gqa_rank_geometry.kv_heads &&
                    sequence.position + rows > decoder::staged_serial_min_position);
        }
        return rows >= 256;
    }
    if constexpr (CausalGroup) {
        constexpr int context = LongPage
                                    ? decoder::staged_prefill_batch_long_max_position + flash_chunk
                                    : staged_causal_early_context;
        return rows == staged_causal_group_rows && position >= 0 && position <= context - rows &&
               position % flash_chunk == 0;
    }
    return rows == flash_chunk && sequence.position == position;
}

template <int Count, bool Partial, bool CausalGroup, bool LongPage>
std::optional<cudaError_t> assemble_staged_requests(const decoder::PagedPrefillSequence* sequences,
                                                    StagedRequests<Count>& requests,
                                                    StagedPageCount& pages) {
    const int position = sequences[0].position;
    if constexpr (!Partial && !CausalGroup) {
        if (position < flash_chunk || position > (131072 / Count) - flash_chunk) {
            return std::nullopt;
        }
    }
    for (int lane = 0; lane < Count; ++lane) {
        const auto& sequence = sequences[lane];
        if (sequence.cache.kv_heads != sequences[0].cache.kv_heads ||
            !valid_staged_rows<Partial, CausalGroup, LongPage>(sequence, position)) {
            return std::nullopt;
        }
        const int visible = sequence.position + sequence.rows;
        const int count = (visible + (Partial ? mxfp8_page_size - 1 : 0)) / mxfp8_page_size;
        requests.rows[lane] = sequence.rows;
        requests.page_base[lane] = pages.total;
        pages.total += count;
        pages.full = std::max(pages.full, count);
        auto& request = requests.items[lane];
        request = {
            sequence.cache,  sequence.pages.device_pages, sequence.position, sequence.queries,
            sequence.output,
        };
        if (const auto status = validate_paired_request(request, sequence.pages, sequence.rows);
            !status || *status != cudaSuccess) {
            return status;
        }
    }
    return cudaSuccess;
}

template <int Count, bool Partial = false, bool CausalGroup = false, bool LongPage = false>
std::optional<cudaError_t> launch_staged_requests(const decoder::PagedPrefillSequence* sequences,
                                                  cudaStream_t stream,
                                                  decoder::PairedPrefillScratch scratch) {
    if (!StagedRange(scratch.keys, {scratch.key_bytes, 1}).valid() ||
        !StagedRange(scratch.values, {scratch.value_bytes, 1}).valid()) {
        return std::nullopt;
    }
    StagedRequests<Count> requests{};
    StagedPageCount pages{};
    if (const auto status = assemble_staged_requests<Count, Partial, CausalGroup, LongPage>(
            sequences, requests, pages);
        !status || *status != cudaSuccess) {
        return status;
    }
    if (const auto pending = cudaPeekAtLastError(); pending != cudaSuccess) {
        return pending;
    }
    const auto page_heads = static_cast<std::size_t>(pages.total) * sequences[0].cache.kv_heads;
    const auto elements = page_heads * staged_head_elements;
    const auto decoded_bytes = elements * sizeof(std::uint16_t);
    const auto value_bytes = decoded_bytes + (page_heads * sizeof(int));
    static_assert(staged_alignment % alignof(int) == 0);
    void* key_storage = scratch.keys;
    void* value_storage = scratch.values;
    auto* keys = static_cast<std::uint16_t*>(
        std::align(staged_alignment, decoded_bytes, key_storage, scratch.key_bytes));
    auto* values = static_cast<std::uint16_t*>(
        std::align(staged_alignment, value_bytes, value_storage, scratch.value_bytes));
    if (!keys || !values) {
        return std::nullopt;
    }
    cudaStreamCaptureStatus capture{};
    const auto capture_status = cudaStreamIsCapturing(stream, &capture);
    if (capture_status != cudaSuccess) {
        return capture_status;
    }
    if (capture != cudaStreamCaptureStatusNone) {
        return std::nullopt;
    }
    if constexpr (Count > 1) {
        if (const auto status = staged_stream_context(stream); !status || *status != cudaSuccess) {
            return status;
        }
    }
    if (!valid_staged_ranges<Count>(sequences, {keys, {decoded_bytes, staged_alignment}},
                                    {values, {value_bytes, staged_alignment}})) {
        return std::nullopt;
    }
    const StagedPlanes planes{keys, values, reinterpret_cast<int*>(values + elements)};
    return submit_staged_requests<Count, Partial, CausalGroup, LongPage>(requests, planes, pages,
                                                                         stream);
}

}

std::optional<cudaError_t> launch_staged_tmem_prefill(Mxfp8KvCache cache, Mxfp8PageTable pages,
                                                      int position, const Bf16* queries,
                                                      Bf16* output, cudaStream_t stream,
                                                      decoder::PairedPrefillScratch scratch) {
    if (position > 31744) {
        return std::nullopt;
    }
    const decoder::PagedPrefillSequence sequence{
        cache, pages, position, flash_chunk, queries, output,
    };
    return launch_staged_requests<1>(&sequence, stream, scratch);
}

std::optional<cudaError_t>
launch_causal_group_staged_tmem_prefill(const decoder::PagedPrefillSequence& sequence,
                                        cudaStream_t stream,
                                        decoder::PairedPrefillScratch scratch) {
    constexpr int last_single_position = staged_causal_early_context - staged_causal_group_rows;
    if (sequence.position > last_single_position ||
        (sequence.cache.kv_heads == gqa_rank_geometry.kv_heads &&
         sequence.position >= staged_rank_page_min_position)) {
        const auto status =
            launch_staged_requests<1, false, true, true>(&sequence, stream, scratch);
        if (status)
            return consume_prefill_submission(*status);
        if (sequence.position > last_single_position)
            return std::nullopt;
    }
    const auto status = launch_staged_requests<1, false, true>(&sequence, stream, scratch);
    if (status && *status != cudaSuccess)
        return consume_prefill_submission(*status);
    return status;
}

std::optional<cudaError_t>
decoder::try_batched_staged_paged_prefill(const PagedPrefillSequence* sequences, int count,
                                          cudaStream_t stream, PairedPrefillScratch scratch) {
    if ((sequences == nullptr) || count != staged_prefill_batch_size) {
        return std::nullopt;
    }
    const int position = sequences[0].position;
    if (position < staged_prefill_batch_min_position ||
        position > staged_prefill_batch_max_position || position % flash_chunk != 0) {
        return std::nullopt;
    }
    return launch_staged_requests<staged_prefill_batch_size>(sequences, stream, scratch);
}

std::optional<cudaError_t>
decoder::try_long_staged_paged_prefill(const PagedPrefillSequence* sequences, int count,
                                       cudaStream_t stream, PairedPrefillScratch scratch) {
    if ((sequences == nullptr) ||
        (count != 1 && count != 2 && count != staged_prefill_batch_size)) {
        return std::nullopt;
    }
    const int position = sequences[0].position;
    if (position <= staged_prefill_batch_max_position ||
        position > staged_prefill_batch_long_max_position || position % flash_chunk != 0) {
        return std::nullopt;
    }
    if (count == staged_prefill_batch_size) {
        return launch_staged_requests<staged_prefill_batch_size>(sequences, stream, scratch);
    }
    if (count == 2) {
        return launch_staged_requests<2, false, false, true>(sequences, stream, scratch);
    }
    return launch_staged_requests<1, false, false, true>(sequences, stream, scratch);
}

std::optional<cudaError_t>
decoder::try_long_serial_staged_paged_prefill(const PagedPrefillSequence& sequence,
                                              cudaStream_t stream, PairedPrefillScratch scratch) {
    if (sequence.cache.kv_heads != gqa_rank_geometry.kv_heads ||
        !wants_long_serial_staging(sequence.position, sequence.rows))
        return std::nullopt;
    return try_resident_staged_paged_prefill(sequence, stream, scratch);
}

std::optional<cudaError_t>
decoder::try_resident_staged_paged_prefill(const PagedPrefillSequence& sequence,
                                           cudaStream_t stream, PairedPrefillScratch scratch) {
    if (sequence.position < staged_resident_min_position) {
        return std::nullopt;
    }
    return launch_staged_requests<1, true, true, true>(&sequence, stream, scratch);
}

std::optional<cudaError_t>
launch_partial_staged_tmem_prefill(const decoder::PagedPrefillSequence* sequences, int count,
                                   cudaStream_t stream, decoder::PairedPrefillScratch scratch) {
    if ((sequences == nullptr) || count != decoder::staged_prefill_batch_size)
        return std::nullopt;
    return launch_staged_requests<decoder::staged_prefill_batch_size, true>(sequences, stream,
                                                                            scratch);
}

}
