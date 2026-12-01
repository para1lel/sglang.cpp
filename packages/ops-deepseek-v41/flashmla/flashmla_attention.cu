#include "sglang/ops/deepseek_v41_flashmla.h"

#include "cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/kernel.h"
#include <algorithm>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_runtime.h>
#include <limits>
#include <math_constants.h>

namespace sglang::deepseek_v41 {
namespace {

namespace fused = sm100::prefill::fused_norm_rope_attn_rope_cast_fwd::core_attn;
constexpr int heads = 64;
constexpr int window = 128;
constexpr int vendor_tile = 64;
constexpr int threads = 256;
constexpr int segments = swa_row_bytes / sizeof(uint4);

int padded_top(int top) {
    return ((top + vendor_tile - 1) / vendor_tile) * vendor_tile;
}

struct OutputBank {
    uint4* swa_data;
    int32_t* swa_ids;
    int32_t* global_ids;
    int32_t* swa_lengths;
    int32_t* global_lengths;
    float* lse;
};

OutputBank bank_at(void* workspace, int rows, int top) {
    auto* swa_data = static_cast<uint4*>(workspace);
    auto* swa_ids =
        reinterpret_cast<int32_t*>(swa_data + (static_cast<size_t>(rows) * window * segments));
    auto* global_ids = swa_ids + (static_cast<int64_t>(rows) * window);
    auto* swa_lengths = global_ids + (static_cast<int64_t>(rows) * top);
    auto* global_lengths = swa_lengths + rows;
    auto* lse = reinterpret_cast<float*>(global_lengths + rows);
    return {swa_data, swa_ids, global_ids, swa_lengths, global_lengths, lse};
}

__device__ int32_t physical_id(FlashMlaAttention plan, QuerySpan span, int32_t logical) {
    if (logical < 0 || logical >= span.global_visible)
        return -1;
    const auto& cache = plan.cache;
    const int page =
        cache.pages[static_cast<int64_t>(span.page_offset) + (logical / cache.page_rows)];
    return page >= 0 && page < plan.physical_pages
               ? (page * cache.page_rows) + (logical % cache.page_rows)
               : -1;
}

__device__ const uint8_t* swa_record(CacheView cache, QuerySpan span, int32_t position) {
    if (position >= span.swa_chunk_first) {
        const int64_t row = span.swa_chunk_base + position - span.swa_chunk_first;
        return cache.swa_chunk + (row * swa_row_bytes);
    }
    const int64_t row = span.swa_ring_base + (position % span.swa_ring_rows);
    return cache.swa_ring + (row * swa_row_bytes);
}

__global__ void page_stream(FlashMlaAttention plan, const QuerySpan* spans, const int32_t* selected,
                            OutputBank bank, int extra_top) {
    __shared__ int32_t last_live;
    const int row = static_cast<int>(blockIdx.x);
    const int thread = static_cast<int>(threadIdx.x);
    const QuerySpan span = spans[row];
    const int count = span.swa_end - span.swa_first;
    if (thread == 0) {
        bank.swa_lengths[row] = count;
        last_live = 0;
    }
    if (thread < window)
        bank.swa_ids[(row * window) + thread] = thread < count ? (row * window) + thread : -1;
    __syncthreads();
    int live = 0;
    for (int i = thread; i < extra_top; i += threads) {
        const int index =
            i < plan.top_k ? selected[(static_cast<int64_t>(row) * plan.top_k) + i] : -1;
        const int physical = physical_id(plan, span, index);
        bank.global_ids[(static_cast<int64_t>(row) * extra_top) + i] = physical;
        if (physical >= 0)
            live = i + 1;
    }
    for (int delta = 16; delta > 0; delta /= 2)
        live = max(live, __shfl_down_sync(0xffffffffU, live, delta));
    if (thread % 32 == 0 && live > 0)
        atomicMax(&last_live, live);
    for (int i = thread; i < count * segments; i += threads) {
        const int pos = span.swa_first + (i / segments);
        const auto* record = reinterpret_cast<const uint4*>(swa_record(plan.cache, span, pos));
        bank.swa_data[(static_cast<int64_t>(row) * window * segments) + i] = record[i % segments];
    }
    __syncthreads();
    if (thread == 0)
        bank.global_lengths[row] = last_live;
}

template <typename T, typename U> T* vendor_address(const U* input) {
    const auto address = reinterpret_cast<CUdeviceptr>(input);
    return reinterpret_cast<T*>(address);
}

SparseAttnDecodeParams parameterize(uint4* query, const float* sink, FlashMlaAttention plan,
                                    OutputBank bank, int extra_top, cudaStream_t stream) {
    SparseAttnDecodeParams params{};
    params.b = plan.rows;
    params.s_q = 1;
    params.h_q = heads;
    params.h_kv = 1;
    params.d_qk = params.d_v = head_width;
    params.sm_scale = plan.softmax_scale;
    params.sm_scale_div_log2 = plan.softmax_scale * CUDART_L2E_F;
    params.num_blocks = plan.rows;
    params.page_block_size = window;
    params.topk = window;
    params.model_type = ModelType::V41;
    params.extra_model_type = (extra_top != 0) ? ModelType::V41_FP4 : ModelType::V41;
    params.q = reinterpret_cast<bf16*>(query);
    params.kv = reinterpret_cast<bf16*>(bank.swa_data);
    params.indices = bank.swa_ids;
    params.topk_length = bank.swa_lengths;
    params.attn_sink = vendor_address<float>(sink);
    params.lse = bank.lse;
    params.stride_q_b = params.stride_q_s_q = params.stride_o_b = params.stride_o_s_q =
        heads * head_width;
    params.stride_q_h_q = params.stride_o_h_q = head_width;
    params.stride_kv_block = window * swa_row_bytes;
    params.stride_kv_row = swa_row_bytes;
    params.stride_indices_b = params.stride_indices_s_q = window;
    params.stride_lse_b = params.stride_lse_s_q = heads;
    if (extra_top != 0) {
        params.extra_num_blocks = plan.physical_pages;
        params.extra_page_block_size = plan.cache.page_rows;
        params.extra_topk = extra_top;
        params.extra_kv = vendor_address<bf16>(plan.cache.global);
        params.extra_indices = bank.global_ids;
        params.extra_topk_length = bank.global_lengths;
        params.stride_extra_kv_block = plan.cache.page_rows * global_row_bytes;
        params.stride_extra_kv_row = global_row_bytes;
        params.stride_extra_indices_b = params.stride_extra_indices_s_q = extra_top;
    }
    params.stream = stream;
    return params;
}

bool aligned(const void* data) {
    return reinterpret_cast<uintptr_t>(data) % 16 == 0;
}

bool valid_cache(FlashMlaAttention plan) {
    const auto& cache = plan.cache;
    if ((cache.swa_ring == nullptr) && (cache.swa_chunk == nullptr))
        return false;
    if (!aligned(cache.swa_ring) || !aligned(cache.swa_chunk))
        return false;
    return plan.top_k == 0 ||
           ((cache.global != nullptr) && aligned(cache.global) && (cache.pages != nullptr) &&
            plan.physical_pages > 0 && cache.page_rows > 0 &&
            cache.page_rows <= std::numeric_limits<int32_t>::max() / global_row_bytes &&
            static_cast<int64_t>(plan.physical_pages) * cache.page_rows <=
                std::numeric_limits<int32_t>::max());
}

constexpr int group_heads = 8;
constexpr int rope_width = 64;
constexpr int quant_group = 32;
constexpr int q_chunk = 16;
constexpr int head_elements = heads * head_width;
constexpr int head_scales = head_elements / quant_group;
constexpr size_t scale_words_per_row = head_scales / sizeof(uint32_t);

struct PrefillBank {
    bf16* kv;
    int32_t* indices;
    int32_t* lengths;
    float* lse;
    float* max_logits;
    int32_t width;
};

struct FusedBank {
    uint4* query;
    int64_t* positions;
    uint8_t* values;
    uint32_t* scales;
    void* cache;
    int32_t scale_stride;
};

int32_t prefill_width(int32_t top_k) {
    return ((window + top_k + window - 1) / window) * window;
}

size_t prefill_workspace(int32_t rows, int32_t width) {
    return static_cast<size_t>(rows) *
           ((static_cast<size_t>(width) * ((head_width * sizeof(bf16)) + sizeof(int32_t))) +
            sizeof(int32_t) + (2ULL * heads * sizeof(float)));
}

PrefillBank prefill_at(void* scratch, int32_t rows, int32_t width, bf16* gathered = nullptr) {
    auto* kv = gathered == nullptr ? static_cast<bf16*>(scratch) : gathered;
    auto* indices = static_cast<int32_t*>(scratch);
    if (gathered == nullptr)
        indices = reinterpret_cast<int32_t*>(kv + (static_cast<size_t>(rows) * width * head_width));
    auto* lengths = indices + (static_cast<int64_t>(rows) * width);
    auto* lse = reinterpret_cast<float*>(lengths + rows);
    return {kv, indices, lengths, lse, lse + (static_cast<int64_t>(rows) * heads), width};
}

size_t aligned_bytes(size_t bytes) {
    return (bytes + 255) & ~size_t{255};
}

int32_t scale_rows(int32_t rows) {
    return ((rows + 3) / 4) * 4;
}

__global__ void rotary_rows(const int32_t* positions, const float* inv_freq, float* cos_sin,
                            int32_t rows) {
    constexpr int32_t pairs = rope_width / 2;
    const int64_t position = (static_cast<int64_t>(blockIdx.x) * threads) + threadIdx.x;
    const int64_t row = position / pairs;
    if (row >= rows)
        return;
    const auto pair = static_cast<int32_t>(position % pairs);
    const float angle = static_cast<float>(positions[row]) * inv_freq[pair];
    sincosf(angle, cos_sin + (row * rope_width) + pairs + pair,
            cos_sin + (row * rope_width) + pair);
}

FusedBank fused_at(void* scratch, int32_t rows) {
    auto* query = static_cast<uint4*>(scratch);
    auto* positions =
        reinterpret_cast<int64_t*>(query + (static_cast<size_t>(rows) * head_elements / 8));
    auto* values = reinterpret_cast<uint8_t*>(positions) +
                   aligned_bytes(static_cast<size_t>(rows) * sizeof(int64_t));
    auto* scales =
        reinterpret_cast<uint32_t*>(values + (static_cast<size_t>(rows) * head_elements));
    return {
        query,
        positions,
        values,
        scales,
        scales + (static_cast<size_t>(scale_rows(rows)) * scale_words_per_row),
        scale_rows(rows),
    };
}

__global__ void permute_query(const uint4* query, const int32_t* positions, FusedBank bank) {
    constexpr int chunks_per_head = head_width / q_chunk;
    constexpr int vectors_per_chunk = q_chunk * sizeof(bf16) / sizeof(uint4);
    const auto row = static_cast<int32_t>(blockIdx.x);
    const auto thread = static_cast<int32_t>(threadIdx.x);
    constexpr int vectors_per_row = head_elements * sizeof(bf16) / sizeof(uint4);
    const auto* source = query + (static_cast<int64_t>(row) * vectors_per_row);
    auto* destination = bank.query + (static_cast<int64_t>(row) * vectors_per_row);
    if (thread == 0)
        bank.positions[row] = (positions != nullptr) ? positions[row] : row;
    for (int32_t v = thread; v < vectors_per_row; v += threads) {
        const int32_t h = v / (chunks_per_head * vectors_per_chunk);
        const int32_t chunk = (v / vectors_per_chunk) % chunks_per_head;
        const int32_t basis = ((chunk * heads) + h) * vectors_per_chunk;
        destination[basis + (v % vectors_per_chunk)] = source[v];
    }
}

__global__ void restore_projection_layout(FusedBank bank, FlashMlaPackedActivation output) {
    const auto row = static_cast<int32_t>(blockIdx.x);
    const auto thread = static_cast<int32_t>(threadIdx.x);
    const auto* source = reinterpret_cast<const uint4*>(bank.values) +
                         (static_cast<int64_t>(row) * head_elements / 16);
    auto* destination =
        reinterpret_cast<uint4*>(output.values) + (static_cast<int64_t>(row) * head_elements / 16);
    auto* scales = output.scales + (static_cast<int64_t>(row) * head_scales);
    constexpr int32_t group_chunks = group_heads * head_width / quant_group;
    for (int32_t block = thread; block < head_scales; block += threads) {
        const int32_t group = block / group_chunks;
        const int32_t h = (block / (head_width / quant_group)) % group_heads;
        const int32_t d = block % (head_width / quant_group);
        const int32_t permuted = (group * group_chunks) + (d * group_heads) + h;
        const auto source_pair = static_cast<int64_t>(permuted) * 2;
        const auto destination_pair = static_cast<int64_t>(block) * 2;
        destination[destination_pair] = source[source_pair];
        destination[destination_pair + 1] = source[source_pair + 1];
        const int64_t index = (static_cast<int64_t>(permuted / 4) * bank.scale_stride) + row;
        scales[block] = reinterpret_cast<const uint8_t*>(bank.scales + index)[permuted % 4];
    }
}

__global__ void transpose_fused_scales(FusedBank bank, uint8_t* scales) {
    const auto row = static_cast<int32_t>(blockIdx.x);
    const auto word = static_cast<int32_t>(threadIdx.x);
    const auto* source = bank.scales + row;
    auto* destination = scales + (static_cast<int64_t>(row) * head_scales);
    const auto index = static_cast<int64_t>(word) * bank.scale_stride;
    const uint32_t packed = source[index];
    for (uint32_t byte = 0; byte < sizeof(packed); ++byte) {
        destination[(word * sizeof(packed)) + byte] = static_cast<uint8_t>(packed >> (8U * byte));
    }
}

__device__ float fp8(uint8_t data) {
    const __half value = __nv_cvt_fp8_to_halfraw(data, __NV_E4M3);
    return __half2float(value);
}

__device__ uint32_t prefill_pair(const __half2& values, float scale) {
    const auto f = __half22float2(values);
    const auto bits =
        static_cast<__nv_bfloat162_raw>(__floats2bfloat162_rn(f.x * scale, f.y * scale));
    return static_cast<uint32_t>(bits.x) | (static_cast<uint32_t>(bits.y) << 16U);
}

__device__ uint4 prefill_nvfp4(const uint8_t* record, int32_t group) {
    const auto packed = reinterpret_cast<const uint32_t*>(record)[group];
    const auto scale = fp8(record[(head_width / 2) + (group / 2)]);
    return {
        prefill_pair(__nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(packed), __NV_E2M1), scale),
        prefill_pair(__nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(packed >> 8U), __NV_E2M1),
                     scale),
        prefill_pair(__nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(packed >> 16U), __NV_E2M1),
                     scale),
        prefill_pair(__nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(packed >> 24U), __NV_E2M1),
                     scale),
    };
}

__device__ uint4 prefill_mxfp8(const uint8_t* record, int32_t group) {
    const auto packed = reinterpret_cast<const uint2*>(record)[group];
    const auto exponent = static_cast<uint32_t>(record[head_width + (group / 4)]);
    const auto scale = __uint_as_float(exponent << 23U);
    return {
        prefill_pair(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(packed.x), __NV_E4M3), scale),
        prefill_pair(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(packed.x >> 16U), __NV_E4M3),
                     scale),
        prefill_pair(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(packed.y), __NV_E4M3), scale),
        prefill_pair(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(packed.y >> 16U), __NV_E4M3),
                     scale),
    };
}

constexpr int32_t warp_threads = 32;
constexpr int32_t gather_warps = 4;
constexpr int32_t vectors_per_record = head_width * sizeof(bf16) / sizeof(uint4);
constexpr int32_t gather_rows_per_grid = 65535;

__device__ int32_t swa_prefill_slot(FlashMlaAttention plan, int32_t width, const QuerySpan* spans,
                                    int32_t row, const uint8_t* record, int32_t position) {
    constexpr int32_t sharing_rows = 16;
    const int32_t group_first = (row / sharing_rows) * sharing_rows;
    if (group_first == row)
        return -1;
    const auto first = spans[group_first];
    if (position < first.swa_first || position >= first.swa_end ||
        swa_record(plan.cache, first, position) != record)
        return -1;
    const auto top = min(first.global_visible, plan.top_k);
    return (group_first * width) + top + position - first.swa_first;
}

__global__ void gather_prefill(FlashMlaAttention plan, const QuerySpan* spans,
                               const int32_t* selected, PrefillBank bank) {
    const auto row = static_cast<int32_t>(blockIdx.y + (blockIdx.z * gather_rows_per_grid));
    if (row >= plan.rows)
        return;
    const auto thread = static_cast<int32_t>(threadIdx.x);
    const auto column = (static_cast<int32_t>(blockIdx.x) * gather_warps) + (thread / warp_threads);
    const auto lane = thread % warp_threads;
    const auto slot = (row * bank.width) + column;
    uintptr_t address = 0;
    bool global = false;
    if (lane == 0) {
        const auto span = spans[row];
        const auto top = min(span.global_visible, plan.top_k);
        const auto length = top + span.swa_end - span.swa_first;
        if (column == 0)
            bank.lengths[row] = length;
        int32_t reference = slot;
        global = column < top;
        if (global) {
            const auto logical = selected[(static_cast<int64_t>(row) * plan.top_k) + column];
            const auto physical = physical_id(plan, span, logical);
            if (physical >= 0)
                address = reinterpret_cast<uintptr_t>(plan.cache.global) +
                          (static_cast<int64_t>(physical) * global_row_bytes);
        } else if (column < length) {
            const auto position = span.swa_first + column - top;
            const auto* record = swa_record(plan.cache, span, position);
            const auto first = swa_prefill_slot(plan, bank.width, spans, row, record, position);
            reference = first >= 0 ? first : slot;
            address = first >= 0 ? 0 : reinterpret_cast<uintptr_t>(record);
        }
        bank.indices[slot] = address != 0 || reference != slot ? reference : -1;
    }
    address = __shfl_sync(0xffffffffU, address, 0);
    global = __shfl_sync(0xffffffffU, static_cast<int32_t>(global), 0) != 0;
    if (address != 0) {
        const auto* record = reinterpret_cast<const uint8_t*>(address);
        auto* output =
            reinterpret_cast<uint4*>(bank.kv) + (static_cast<int64_t>(slot) * vectors_per_record);
        for (int32_t i = lane; i < vectors_per_record; i += warp_threads) {
            output[i] = global ? prefill_nvfp4(record, i) : prefill_mxfp8(record, i);
        }
    }
}

using DecodeParams = fused::ParamT<SparseAttnFwdMode::Decode>;
using PrefillParams = fused::ParamT<SparseAttnFwdMode::Prefill>;

template <typename Params>
void setup_fused(Params& params, FusedBank bank, const float* cos_sin, int32_t num_sm) {
    params.q = reinterpret_cast<bf16*>(bank.query);
    params.num_sm = num_sm;
    params.token_positions = bank.positions;
    params.rope_dim = rope_width;
    params.cos_sin_cache = vendor_address<float>(cos_sin);
    params.n_wv_group = heads / group_heads;
    params.wv_group_size = group_heads;
    params.num_per_channels = quant_group;
    params.use_tma_aligned_col_major_sf = true;
    params.round_sf = true;
    params.use_packed_ue8m0 = true;
    params.out_fp8 = reinterpret_cast<fp8_e4m3*>(bank.values);
    params.out_sf = bank.scales;
    params.stride_out_sf_wv_group =
        (group_heads * head_width / quant_group / 4) * bank.scale_stride;
    params.stride_out_sf_head_dim = bank.scale_stride;
}

void fused_decode(const float* sink, FlashMlaAttention plan, FusedBank bank, OutputBank kv,
                  const float* cos_sin, int32_t num_sm, cudaStream_t stream) {
    const int32_t extra = padded_top(plan.top_k);
    DecodeParams params{};
    static_cast<SparseAttnDecodeParams&>(params) =
        parameterize(bank.query, sink, plan, kv, extra, stream);
    params.b = 1;
    params.s_q = plan.rows;
    params.stride_indices_b = params.stride_extra_indices_b = 0;
    params.stride_q_b = params.stride_o_b = params.stride_lse_b = 0;
    setup_fused(params, bank, cos_sin, num_sm);
    if (extra != 0) {
        fused::run_fused_norm_rope_attn_rope_cast_fwd_kernel<fused::Config{
            SparseAttnFwdMode::Decode,
            ModelType::V41,
            ModelType::V41_FP4,
            heads,
            false,
        }>(params);
    } else {
        fused::run_fused_norm_rope_attn_rope_cast_fwd_kernel<fused::Config{
            SparseAttnFwdMode::Decode,
            ModelType::V41,
            ModelType::V41,
            heads,
            false,
        }>(params);
    }
}

void fused_prefill(const float* sink, FlashMlaAttention plan, FusedBank bank, PrefillBank kv,
                   const float* cos_sin, int32_t num_sm, cudaStream_t stream, int32_t kv_rows) {
    PrefillParams params{};
    params.s_q = plan.rows;
    params.s_kv = kv_rows;
    params.h_q = heads;
    params.h_kv = 1;
    params.d_qk = params.d_v = head_width;
    params.topk = kv.width;
    params.sm_scale = plan.softmax_scale;
    params.sm_scale_div_log2 = plan.softmax_scale * CUDART_L2E_F;
    params.kv = kv.kv;
    params.indices = kv.indices;
    params.attn_sink = vendor_address<float>(sink);
    params.topk_length = kv.lengths;
    params.stride_q_s_q = head_elements;
    params.stride_q_h_q = head_width;
    params.stride_kv_s_kv = params.stride_kv_h_kv = head_width;
    params.stride_indices_s_q = params.stride_indices_h_kv = kv.width;
    params.lse = kv.lse;
    params.max_logits = kv.max_logits;
    params.mode = SparseAttnFwdMode::Prefill;
    params.stream = stream;
    setup_fused(params, bank, cos_sin, num_sm);
    fused::run_fused_norm_rope_attn_rope_cast_fwd_kernel<fused::Config{
        SparseAttnFwdMode::Prefill,
        ModelType::V41,
        ModelType::V41,
        heads,
        false,
    }>(params);
}

constexpr int32_t unpack_warps = 8;

__device__ void unpack_record(const uint8_t* source, uint4* destination, bool global) {
    const auto lane = static_cast<int32_t>(threadIdx.x % warp_threads);
    for (int32_t i = lane; i < vectors_per_record; i += warp_threads)
        destination[i] = global ? prefill_nvfp4(source, i) : prefill_mxfp8(source, i);
}

__global__ void unpack_owner_pages(CacheView cache, const FlashMlaGatherPage* pages, int32_t ratio,
                                   uint4* bank) {
    const auto row =
        static_cast<int32_t>((blockIdx.x * unpack_warps) + (threadIdx.x / warp_threads));
    const FlashMlaGatherPage page = pages[blockIdx.y];
    if (row < page.tokens / ratio) {
        const auto physical = (static_cast<int64_t>(page.physical) * cache.page_rows) + row;
        const auto slot = (static_cast<int64_t>(blockIdx.y) * cache.page_rows) + row;
        unpack_record(cache.global + (physical * global_row_bytes),
                      bank + (slot * vectors_per_record), true);
    }
}

__global__ void unpack_swa_rows(CacheView cache, const int32_t* ring,
                                FlashMlaGatheredCache gathered) {
    const auto row =
        static_cast<int32_t>((blockIdx.x * unpack_warps) + (threadIdx.x / warp_threads));
    const auto ring_count = gathered.ring_rows;
    if (row >= ring_count + gathered.chunk_rows)
        return;
    const int32_t physical = row < ring_count ? ring[row] : row - ring_count;
    if (physical < 0)
        return;
    const auto* records = row < ring_count ? cache.swa_ring : cache.swa_chunk;
    auto* bank = static_cast<uint4*>(gathered.bank);
    const auto slot = static_cast<int64_t>(gathered.global_rows) + row;
    unpack_record(records + (static_cast<int64_t>(physical) * swa_row_bytes),
                  bank + (slot * vectors_per_record), false);
}

__device__ int32_t remap_swa(QuerySpan span, FlashMlaGatheredCache gathered, int32_t position) {
    if (position < span.swa_chunk_first)
        return static_cast<int32_t>(gathered.global_rows + span.swa_ring_base +
                                    (position % span.swa_ring_rows));
    return static_cast<int32_t>(gathered.global_rows + gathered.ring_rows + span.swa_chunk_base +
                                position - span.swa_chunk_first);
}

__global__ void remap_prefill_rows(FlashMlaAttention plan, const QuerySpan* spans,
                                   const int32_t* selected, PrefillBank kv,
                                   FlashMlaGatheredCache gathered) {
    const auto row = static_cast<int32_t>(blockIdx.x);
    const auto span = spans[row];
    const auto top = min(span.global_visible, plan.top_k);
    const auto length = top + span.swa_end - span.swa_first;
    if (threadIdx.x == 0)
        kv.lengths[row] = length;
    for (auto column = static_cast<int32_t>(threadIdx.x); column < kv.width;
         column += static_cast<int32_t>(blockDim.x)) {
        int32_t id = -1;
        if (column < top) {
            const auto logical = selected[(static_cast<int64_t>(row) * plan.top_k) + column];
            if (logical >= 0 && logical < span.global_visible) {
                const auto page =
                    gathered.page_slots[span.page_offset + (logical / plan.cache.page_rows)];
                id = (page * plan.cache.page_rows) + (logical % plan.cache.page_rows);
            }
        } else if (column < length) {
            id = remap_swa(span, gathered, span.swa_first + column - top);
        }
        kv.indices[(static_cast<int64_t>(row) * kv.width) + column] = id;
    }
}

cudaError_t multiprocessors(int32_t* count) {
    int device = -1;
    if (auto status = cudaGetDevice(&device); status != cudaSuccess)
        return status;
    return cudaDeviceGetAttribute(count, cudaDevAttrMultiProcessorCount, device);
}

size_t decode_workspace(int32_t rows, int32_t top_k) {
    if (rows <= 0 || rows > std::numeric_limits<int32_t>::max() / window || top_k < 0 ||
        top_k > max_index_topk)
        return 0;
    const auto indices = static_cast<size_t>(window + padded_top(top_k) + 2) * sizeof(int32_t);
    return static_cast<size_t>(rows) *
           ((static_cast<size_t>(window) * swa_row_bytes) + indices + (heads * sizeof(float)));
}

}

size_t flashmla_fused_workspace(int32_t rows, int32_t top_k, FlashMlaMode mode) {
    if (mode != FlashMlaMode::decode && mode != FlashMlaMode::prefill)
        return 0;
    const size_t decode = decode_workspace(rows, top_k);
    if (decode == 0)
        return 0;
    const int32_t width = prefill_width(top_k);
    if (rows > std::numeric_limits<int32_t>::max() / width)
        return 0;
    const size_t cache = mode == FlashMlaMode::decode ? decode : prefill_workspace(rows, width);
    const size_t tensors =
        (static_cast<size_t>(rows) * head_elements * (sizeof(bf16) + sizeof(uint8_t))) +
        aligned_bytes(static_cast<size_t>(rows) * sizeof(int64_t)) +
        (static_cast<size_t>(scale_rows(rows)) * head_scales);
    return tensors + cache;
}

cudaError_t flashmla_rotary_rows(const int32_t* absolute_positions, const float* inv_freq,
                                 float* cos_sin, int32_t rows, cudaStream_t stream) {
    if (rows == 0)
        return cudaSuccess;
    if (rows < 0 || (absolute_positions == nullptr) || (inv_freq == nullptr) ||
        (cos_sin == nullptr))
        return cudaErrorInvalidValue;
    constexpr int32_t rows_per_block = threads / (rope_width / 2);
    rotary_rows<<<((rows - 1) / rows_per_block) + 1, threads, 0, stream>>>(absolute_positions,
                                                                           inv_freq, cos_sin, rows);
    return cudaPeekAtLastError();
}

cudaError_t flashmla_fused(const void* unrotated_query, const float* sink, const QuerySpan* spans,
                           FlashMlaIndices indices, const float* cos_sin,
                           FlashMlaPackedActivation output, FlashMlaAttention plan,
                           FlashMlaMode mode, void* workspace, cudaStream_t stream) {
    return flashmla_fused(unrotated_query, sink, spans, indices, cos_sin, output, plan, mode,
                          workspace, stream, FlashMlaOutputOrder::head_major);
}

cudaError_t flashmla_fused(const void* unrotated_query, const float* sink, const QuerySpan* spans,
                           FlashMlaIndices indices, const float* cos_sin,
                           FlashMlaPackedActivation output, FlashMlaAttention plan,
                           FlashMlaMode mode, void* workspace, cudaStream_t stream,
                           FlashMlaOutputOrder order) {
    if (plan.rows == 0)
        return cudaSuccess;
    const bool fused = order == FlashMlaOutputOrder::fused;
    constexpr uintptr_t vendor_store_alignment = 32;
    if (flashmla_fused_workspace(plan.rows, plan.top_k, mode) == 0 || !(plan.softmax_scale > 0) ||
        (unrotated_query == nullptr) || (sink == nullptr) || (spans == nullptr) ||
        (cos_sin == nullptr) || (output.values == nullptr) || (output.scales == nullptr) ||
        (workspace == nullptr) || !valid_cache(plan) || !aligned(unrotated_query) ||
        !aligned(output.values) || !aligned(workspace) ||
        (fused && (reinterpret_cast<uintptr_t>(output.values) % vendor_store_alignment != 0)) ||
        (!fused && order != FlashMlaOutputOrder::head_major) ||
        ((plan.top_k != 0) && (indices.selected == nullptr))) {
        return cudaErrorInvalidValue;
    }
    int32_t num_sm = 0;
    if (auto status = multiprocessors(&num_sm); status != cudaSuccess)
        return status;
    auto bank = fused_at(workspace, plan.rows);
    if (fused)
        bank.values = output.values;
    permute_query<<<plan.rows, threads, 0, stream>>>(static_cast<const uint4*>(unrotated_query),
                                                     indices.positions, bank);
    if (auto status = cudaPeekAtLastError(); status != cudaSuccess)
        return status;
    if (mode == FlashMlaMode::decode) {
        const int32_t extra = padded_top(plan.top_k);
        const auto kv = bank_at(bank.cache, plan.rows, extra);
        page_stream<<<plan.rows, threads, 0, stream>>>(plan, spans, indices.selected, kv, extra);
        if (auto status = cudaPeekAtLastError(); status != cudaSuccess)
            return status;
        fused_decode(sink, plan, bank, kv, cos_sin, num_sm, stream);
    } else {
        const auto kv = prefill_at(bank.cache, plan.rows, prefill_width(plan.top_k));
        const dim3 grid(kv.width / gather_warps, std::min(plan.rows, gather_rows_per_grid),
                        ((plan.rows - 1) / gather_rows_per_grid) + 1);
        gather_prefill<<<grid, gather_warps * warp_threads, 0, stream>>>(plan, spans,
                                                                         indices.selected, kv);
        if (auto status = cudaPeekAtLastError(); status != cudaSuccess)
            return status;
        fused_prefill(sink, plan, bank, kv, cos_sin, num_sm, stream, plan.rows * kv.width);
    }
    if (auto status = cudaPeekAtLastError(); status != cudaSuccess)
        return status;
    if (fused) {
        transpose_fused_scales<<<plan.rows, scale_words_per_row, 0, stream>>>(bank, output.scales);
    } else {
        restore_projection_layout<<<plan.rows, threads, 0, stream>>>(bank, output);
    }
    return cudaPeekAtLastError();
}

size_t flashmla_gathered_workspace(int32_t rows, int32_t top_k) {
    const auto bytes = flashmla_fused_workspace(rows, top_k, FlashMlaMode::prefill);
    const auto bank_bytes =
        static_cast<size_t>(rows) * prefill_width(top_k) * head_width * sizeof(bf16);
    return bytes == 0 ? 0 : bytes - bank_bytes;
}

cudaError_t flashmla_gather_owner_pages(CacheView cache, const FlashMlaGatherPage* pages,
                                        int32_t count, int32_t ratio, void* bank,
                                        cudaStream_t stream) {
    if (count == 0)
        return cudaSuccess;
    if (count < 0 || count > 65535 || ratio <= 0 || cache.page_rows <= 0 || pages == nullptr ||
        cache.global == nullptr || bank == nullptr)
        return cudaErrorInvalidValue;
    const dim3 grid((cache.page_rows + unpack_warps - 1) / unpack_warps, count);
    unpack_owner_pages<<<grid, unpack_warps * warp_threads, 0, stream>>>(cache, pages, ratio,
                                                                         static_cast<uint4*>(bank));
    return cudaPeekAtLastError();
}

cudaError_t flashmla_gather_swa_rows(CacheView cache, const int32_t* ring_rows,
                                     FlashMlaGatheredCache gathered, cudaStream_t stream) {
    const int32_t count = gathered.ring_rows + gathered.chunk_rows;
    if (count <= 0 || (gathered.ring_rows != 0 && ring_rows == nullptr))
        return cudaErrorInvalidValue;
    unpack_swa_rows<<<(count + unpack_warps - 1) / unpack_warps, unpack_warps * warp_threads, 0,
                      stream>>>(cache, ring_rows, gathered);
    return cudaPeekAtLastError();
}

cudaError_t flashmla_gathered(const void* query, const float* sink, const QuerySpan* spans,
                              FlashMlaIndices indices, const float* rotary,
                              FlashMlaPackedActivation output, FlashMlaAttention plan,
                              FlashMlaGatheredCache gathered, void* workspace,
                              cudaStream_t stream) {
    if (plan.rows == 0)
        return cudaSuccess;
    if (flashmla_gathered_workspace(plan.rows, plan.top_k) == 0 ||
        plan.rows > gather_rows_per_grid || gathered.bank == nullptr || spans == nullptr ||
        workspace == nullptr)
        return cudaErrorInvalidValue;
    int32_t num_sm = 0;
    if (auto status = multiprocessors(&num_sm); status != cudaSuccess)
        return status;
    auto bank = fused_at(workspace, plan.rows);
    bank.values = output.values;
    const int32_t width = prefill_width(plan.top_k);
    const auto kv = prefill_at(bank.cache, plan.rows, width, static_cast<bf16*>(gathered.bank));
    permute_query<<<plan.rows, threads, 0, stream>>>(static_cast<const uint4*>(query),
                                                     indices.positions, bank);
    const int32_t kv_rows = gathered.global_rows + gathered.ring_rows + gathered.chunk_rows;
    remap_prefill_rows<<<plan.rows, threads, 0, stream>>>(plan, spans, indices.selected, kv,
                                                          gathered);
    if (auto status = cudaPeekAtLastError(); status != cudaSuccess)
        return status;
    fused_prefill(sink, plan, bank, kv, rotary, num_sm, stream, kv_rows);
    if (auto status = cudaPeekAtLastError(); status != cudaSuccess)
        return status;
    transpose_fused_scales<<<plan.rows, scale_words_per_row, 0, stream>>>(bank, output.scales);
    return cudaPeekAtLastError();
}
}
