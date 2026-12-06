#include "sglang/ops/deepseek_v41.h"
#include "sglang/ops/detail/index_paged_score.h"
#include "sglang/ops/detail/index_restricted.h"

#include <algorithm>
#include <iostream>
#include <cstdlib>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <mma.h>
#include <syncstream>

namespace sglang::deepseek_v41 {

namespace {

constexpr int32_t threads = 256;
constexpr int32_t score_tile = 32;
constexpr int32_t mma_tile = 16;
constexpr int32_t score_threads = 128;
constexpr int32_t selection_tile = 4096;
constexpr int32_t max_index_visible = 1048576;
constexpr int32_t score_budget = 16 * max_index_visible;
constexpr int32_t restricted_width = max_candidate_blocks * candidate_block_width;

struct IndexScratch {
    int32_t rows;
    int32_t stride;
};

IndexScratch index_scratch(const IndexPlan& plan) {
    const int32_t stride = plan.candidates == nullptr ? plan.max_visible : restricted_width;
    auto batch = std::min(plan.rows, score_budget / stride);
    if (batch < plan.rows && batch >= 4) {
        batch = (batch / 4) * 4;
    }
    return {batch, stride};
}

struct RadixState {
    uint32_t threshold;
    int32_t ties;
};

struct SegmentPrefix {
    int32_t chosen;
    int32_t ties;
};

struct ParallelSelection {
    RadixState* state;
    int32_t* histograms;
    int32_t segments;
};

struct IndexKey {
    const uint8_t* values;
    const uint8_t* scales;
};

__device__ float decode_mxfp4(IndexKey record, int32_t column) {
    constexpr float levels[] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
    const auto code = static_cast<uint32_t>(record.values[column / 2]) >> (4U * (column % 2U));
    const uint32_t scale = record.scales[column / 32];
    const float value = levels[code & 7U] * __uint_as_float(scale << 23);
    return (code & 8U) == 0 ? value : -value;
}

__device__ int32_t index_for(IndexPlan plan, int32_t row, int32_t offset) {
    if (plan.candidates == nullptr) {
        return offset;
    }
    const int32_t block = plan.candidates[(static_cast<int64_t>(row) * plan.candidate_count) +
                                          (offset / candidate_block_width)];
    return block < 0 ? -1 : (block * candidate_block_width) + (offset % candidate_block_width);
}

__device__ IndexKey key_at(IndexPlan plan, QuerySpan span, int32_t index) {
    if (index < 0 || index >= span.global_visible) {
        return {};
    }
    constexpr int32_t value_bytes = index_width / 2;
    constexpr int32_t scale_bytes = index_row_bytes - value_bytes;
    const auto page_offset = static_cast<int64_t>(span.page_offset) + (index / plan.page_rows);
    const int32_t page = plan.pages[page_offset];
    if (page < 0 || (plan.physical_page_count > 0 && page >= plan.physical_page_count)) {
        return {};
    }
    const int64_t slot = (static_cast<int64_t>(page) * plan.page_rows) + (index % plan.page_rows);
    if (plan.paged64_keys == 0) {
        const auto* record = plan.keys + (slot * index_row_bytes);
        return {record, record + value_bytes};
    }
    const auto block_offset = (slot / index_subpage_rows) * index_subpage_rows * index_row_bytes;
    const auto* block = plan.keys + block_offset;
    const auto local = slot % index_subpage_rows;
    constexpr int64_t subpage_values_bytes = index_subpage_rows * int64_t{value_bytes};
    return {
        block + (local * value_bytes),
        block + subpage_values_bytes + (local * scale_bytes),
    };
}

__device__ void stage_fallback_queries(__nv_bfloat16 (&q)[score_tile][index_width],
                                       const uint8_t* records, int32_t heads) {
    for (auto i = static_cast<int32_t>(threadIdx.x); i < score_tile * index_width;
         i += score_threads) {
        const int32_t h = i / index_width;
        const int32_t column = i % index_width;
        const auto* record = records + (static_cast<int64_t>(h) * index_row_bytes);
        const IndexKey packed{record, record + (index_width / 2)};
        q[h][column] = __float2bfloat16(h < heads ? decode_mxfp4(packed, column) : 0.0F);
    }
}

__global__ void score_kernel(const uint8_t* queries, const __nv_bfloat16* weights, IndexPlan plan,
                             float weight_scale) {
    using namespace nvcuda;
    alignas(32) __shared__ __nv_bfloat16 keys[score_tile][index_width];
    alignas(32) __shared__ __nv_bfloat16 q[score_tile][index_width];
    alignas(32) __shared__ float partials[score_tile][score_tile];
    __shared__ IndexKey records[score_tile];
    const auto row = static_cast<int32_t>(blockIdx.y);
    const QuerySpan span = plan.spans[row];
    const auto t = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = t / 32;
    const int32_t first = static_cast<int32_t>(blockIdx.x) * score_tile;
    const int32_t width = span.global_visible <= 0 || plan.candidates == nullptr
                              ? min(span.global_visible, plan.score_stride)
                              : plan.candidate_count * candidate_block_width;
    if (first >= width) {
        return;
    }
    if (t < score_tile) {
        records[t] =
            first + t < width ? key_at(plan, span, index_for(plan, row, first + t)) : IndexKey{};
    }
    __syncthreads();
    for (int32_t i = t; i < score_tile * index_width; i += score_threads) {
        const int32_t key = i / index_width;
        const int32_t column = i % index_width;
        const auto record = records[key];
        keys[key][column] =
            __float2bfloat16(record.values != nullptr ? decode_mxfp4(record, column) : 0.0F);
    }
    const auto* row_queries = queries + (static_cast<int64_t>(row) * plan.heads * index_row_bytes);
    const auto* row_weights = weights + (static_cast<int64_t>(row) * plan.heads);
    const int32_t warp_head = warp / 2 * mma_tile;
    const int32_t warp_key = warp % 2 * mma_tile;
    float score = 0.0F;
    for (int32_t head = 0; head < plan.heads; head += score_tile) {
        const int32_t heads = min(score_tile, plan.heads - head);
        stage_fallback_queries(q, row_queries + (static_cast<int64_t>(head) * index_row_bytes),
                               heads);
        __syncthreads();
        wmma::fragment<wmma::accumulator, mma_tile, mma_tile, mma_tile, float> dots;
        wmma::fill_fragment(dots, 0.0F);
        for (int32_t column = 0; column < index_width; column += mma_tile) {
            wmma::fragment<wmma::matrix_a, mma_tile, mma_tile, mma_tile, __nv_bfloat16,
                           wmma::row_major>
                lhs;
            wmma::fragment<wmma::matrix_b, mma_tile, mma_tile, mma_tile, __nv_bfloat16,
                           wmma::col_major>
                rhs;
            wmma::load_matrix_sync(lhs, &q[warp_head][column], index_width);
            wmma::load_matrix_sync(rhs, &keys[warp_key][column], index_width);
            wmma::mma_sync(dots, lhs, rhs, dots);
        }
        wmma::store_matrix_sync(&partials[warp_head][warp_key], dots, score_tile,
                                wmma::mem_row_major);
        __syncthreads();
        if (t < score_tile && records[t].values != nullptr) {
            for (int32_t h = 0; h < heads; ++h) {
                score = fmaf(fmaxf(partials[h][t], 0.0F), __bfloat162float(row_weights[head + h]),
                             score);
            }
        }
        __syncthreads();
    }
    if (t < score_tile && first + t < width) {
        plan.scores[(static_cast<int64_t>(row) * plan.score_stride) + first + t] =
            records[t].values != nullptr ? score * weight_scale : -CUDART_INF_F;
    }
}

__device__ uint32_t ordered_key(float score) {
    const uint32_t bits = __float_as_uint(score == 0.0F ? 0.0F : score);
    return bits ^ ((bits >> 31) != 0 ? 0xffffffffU : 0x80000000U);
}

struct SelectionScores {
    const float* data;
    int32_t width;
    bool select_blocks;
};

__device__ float selection_score(SelectionScores scores, int32_t i) {
    if (!scores.select_blocks) {
        return scores.data[i];
    }
    const int32_t first = i * candidate_block_width;
    const int32_t end = min(first + candidate_block_width, scores.width);
    float maximum = scores.data[first];
    for (int32_t j = first + 1; j < end; ++j) {
        maximum = fmaxf(maximum, scores.data[j]);
    }
    return end == scores.width && maximum > -CUDART_INF_F ? CUDART_INF_F : maximum;
}

__device__ RadixState find_threshold(SelectionScores scores, int32_t keep, int32_t* bins) {
    const int32_t count = scores.select_blocks
                              ? (scores.width + candidate_block_width - 1) / candidate_block_width
                              : scores.width;
    const auto t = static_cast<int32_t>(threadIdx.x);
    __shared__ uint32_t prefix;
    __shared__ int32_t rank;
    if (t == 0) {
        prefix = 0;
        rank = min(count, keep);
    }
    __syncthreads();
    uint32_t mask = 0;
    for (int32_t shift = 24; shift >= 0; shift -= 8) {
        const auto digit_shift = static_cast<uint32_t>(shift);
        bins[t] = 0;
        __syncthreads();
        for (int32_t i = t; i < count; i += threads) {
            const uint32_t key = ordered_key(selection_score(scores, i));
            if ((key & mask) == prefix) {
                atomicAdd(&bins[(key >> digit_shift) & 255U], 1);
            }
        }
        __syncthreads();
        if (t == 0) {
            int32_t digit = 255;
            while (digit > 0 && rank > bins[digit]) {
                rank -= bins[digit--];
            }
            prefix |= static_cast<uint32_t>(digit) << digit_shift;
        }
        mask |= 255U << digit_shift;
        __syncthreads();
    }
    return {prefix, rank};
}

__device__ void sort_positions(int32_t* positions, int32_t keep, int32_t* output) {
    for (uint32_t length = 2; length <= max_index_topk; length *= 2) {
        for (uint32_t step = length / 2; step > 0; step /= 2) {
            for (uint32_t i = threadIdx.x; i < max_index_topk; i += threads) {
                const uint32_t j = i ^ step;
                if (i < j) {
                    const int32_t left = positions[i];
                    const int32_t right = positions[j];
                    const bool ascending = (i & length) == 0;
                    positions[i] = ascending ? min(left, right) : max(left, right);
                    positions[j] = ascending ? max(left, right) : min(left, right);
                }
            }
            __syncthreads();
        }
    }
    for (auto i = static_cast<int32_t>(threadIdx.x); i < keep; i += threads) {
        output[i] = positions[i] == INT32_MAX ? -1 : positions[i];
    }
}

__device__ int32_t selection_width(IndexPlan plan, int32_t row) {
    const int32_t visible = plan.spans[row].global_visible;
    return visible <= 0 || plan.candidates == nullptr
               ? min(visible, plan.score_stride)
               : plan.candidate_count * candidate_block_width;
}

__global__ void select_kernel(IndexPlan plan, bool select_blocks) {
    using Scan = cub::BlockScan<int32_t, threads>;
    __shared__ Scan::TempStorage scan;
    __shared__ int32_t bins[threads];
    __shared__ int32_t positions[max_index_topk];
    const auto row = static_cast<int32_t>(blockIdx.x);
    const auto t = static_cast<int32_t>(threadIdx.x);
    const int32_t width = selection_width(plan, row);
    const int32_t count =
        select_blocks ? (width + candidate_block_width - 1) / candidate_block_width : width;
    const int32_t keep = select_blocks ? plan.candidate_count : plan.top_k;
    const SelectionScores scores{
        .data = plan.scores + (static_cast<int64_t>(row) * plan.score_stride),
        .width = width,
        .select_blocks = select_blocks,
    };
    auto* output = (select_blocks ? plan.candidate_output : plan.selected) +
                   (static_cast<int64_t>(row) * keep);
    const bool sort = count != 0 && !select_blocks && plan.candidates != nullptr;
    auto* positions_or_output = sort ? positions : output;
    const int32_t initial_count = sort ? max_index_topk : keep;
    const int32_t initial_value = sort ? INT32_MAX : -1;
    for (int32_t i = t; i < initial_count; i += threads) {
        positions_or_output[i] = initial_value;
    }
    __syncthreads();
    const RadixState threshold = count > keep ? find_threshold(scores, keep, bins)
                                              : RadixState{ordered_key(-CUDART_INF_F), 0};
    int32_t written = 0;
    int32_t seen_ties = 0;
    for (int32_t base = 0; base < count && written < keep; base += threads) {
        const int32_t i = base + t;
        const float score = i < count ? selection_score(scores, i) : -CUDART_INF_F;
        const bool valid = score > -CUDART_INF_F;
        const uint32_t key = ordered_key(score);
        const bool equal = valid && key == threshold.threshold;
        int32_t prefix = 0;
        int32_t batch = 0;
        Scan(scan).ExclusiveSum(static_cast<int32_t>(equal), prefix, batch);
        __syncthreads();
        const bool chosen =
            valid && (key > threshold.threshold || (equal && seen_ties + prefix < threshold.ties));
        seen_ties += batch;
        Scan(scan).ExclusiveSum(static_cast<int32_t>(chosen), prefix, batch);
        __syncthreads();
        if (chosen) {
            positions_or_output[written + prefix] = sort ? index_for(plan, row, i) : i;
        }
        written += batch;
    }
    if (sort) {
        __syncthreads();
        sort_positions(positions, keep, output);
    }
}

__host__ __device__ int32_t selection_count(int32_t width, bool blocks) {
    return blocks ? (width + candidate_block_width - 1) / candidate_block_width : width;
}

__device__ int32_t* segment_histogram(ParallelSelection work, int32_t row, int32_t segment) {
    return work.histograms + (((static_cast<int64_t>(row) * work.segments) + segment) * threads);
}

__global__ void radix_histogram(IndexPlan plan, ParallelSelection work, bool blocks,
                                uint32_t shift) {
    __shared__ int32_t bins[threads];
    const auto row = static_cast<int32_t>(blockIdx.y);
    const auto segment = static_cast<int32_t>(blockIdx.x);
    const uint32_t lane = threadIdx.x % 32;
    const int32_t width = selection_width(plan, row);
    const int32_t count = selection_count(width, blocks);
    const int32_t begin = segment * selection_tile;
    const int32_t end = min(count, begin + selection_tile);
    const int32_t keep = blocks ? plan.candidate_count : plan.top_k;
    if (begin >= end || count <= keep) {
        return;
    }
    const uint32_t mask = shift == 24 ? 0 : 0xffffffffU << (shift + 8);
    const uint32_t threshold = shift == 24 ? 0 : work.state[row].threshold;
    const auto* scores = plan.scores + (static_cast<int64_t>(row) * plan.score_stride);
    bins[threadIdx.x] = 0;
    __syncthreads();
    if (count > keep) {
        for (int32_t base = begin; base < end; base += threads) {
            const int32_t i = base + static_cast<int32_t>(threadIdx.x);
            const uint32_t key =
                i < end ? ordered_key(selection_score({scores, width, blocks}, i)) : 0;
            const unsigned active =
                __ballot_sync(0xffffffffU, static_cast<int>(i < end && (key & mask) == threshold));
            if ((active & (1U << lane)) != 0) {
                const unsigned digit = (key >> shift) & 255U;
                const unsigned group = __match_any_sync(active, digit);
                if (lane == static_cast<uint32_t>(__ffs(static_cast<int32_t>(group)) - 1)) {
                    atomicAdd(&bins[digit], __popc(group));
                }
            }
        }
    }
    __syncthreads();
    segment_histogram(work, row, segment)[threadIdx.x] = bins[threadIdx.x];
}

__global__ void radix_threshold(IndexPlan plan, ParallelSelection work, bool blocks,
                                uint32_t shift) {
    __shared__ int32_t bins[threads];
    const auto row = static_cast<int32_t>(blockIdx.x);
    const int32_t keep = blocks ? plan.candidate_count : plan.top_k;
    const int32_t count = selection_count(selection_width(plan, row), blocks);
    if (count <= keep) {
        if (threadIdx.x == 0) {
            work.state[row] = {ordered_key(-CUDART_INF_F), 0};
        }
        return;
    }
    int32_t total = 0;
    const int32_t segments = (count + selection_tile - 1) / selection_tile;
    for (int32_t i = 0; i < segments; ++i) {
        total += segment_histogram(work, row, i)[threadIdx.x];
    }
    bins[threadIdx.x] = total;
    __syncthreads();
    if (threadIdx.x == 0) {
        RadixState state = shift == 24 ? RadixState{0, keep} : work.state[row];
        int32_t digit = 255;
        while (digit > 0 && state.ties > bins[digit]) {
            state.ties -= bins[digit--];
        }
        state.threshold |= static_cast<uint32_t>(digit) << shift;
        work.state[row] = state;
    }
}

__global__ void count_selection(IndexPlan plan, ParallelSelection work, bool blocks) {
    using Reduce = cub::BlockReduce<int32_t, threads>;
    __shared__ Reduce::TempStorage storage;
    const auto row = static_cast<int32_t>(blockIdx.y);
    const auto segment = static_cast<int32_t>(blockIdx.x);
    const int32_t width = selection_width(plan, row);
    const int32_t count = selection_count(width, blocks);
    const int32_t begin = segment * selection_tile;
    const int32_t end = min(count, begin + selection_tile);
    if (begin >= end) {
        return;
    }
    const auto* scores = plan.scores + (static_cast<int64_t>(row) * plan.score_stride);
    const auto threshold = work.state[row].threshold;
    int32_t chosen = 0;
    int32_t ties = 0;
    for (int32_t i = begin + static_cast<int32_t>(threadIdx.x); i < end; i += threads) {
        const float score = selection_score({scores, width, blocks}, i);
        const uint32_t key = ordered_key(score);
        const bool valid = score > -CUDART_INF_F;
        chosen += static_cast<int>(valid && key > threshold);
        ties += static_cast<int>(valid && key == threshold);
    }
    chosen = Reduce(storage).Sum(chosen);
    __syncthreads();
    ties = Reduce(storage).Sum(ties);
    if (threadIdx.x == 0) {
        auto* histogram = segment_histogram(work, row, segment);
        histogram[0] = chosen;
        histogram[1] = ties;
    }
}

__global__ void prefix_selection(IndexPlan plan, ParallelSelection work, bool blocks) {
    using Scan = cub::BlockScan<int32_t, threads>;
    __shared__ Scan::TempStorage storage;
    const auto row = static_cast<int32_t>(blockIdx.x);
    const auto segment = static_cast<int32_t>(threadIdx.x);
    const int32_t keep = blocks ? plan.candidate_count : plan.top_k;
    auto* output =
        (blocks ? plan.candidate_output : plan.selected) + (static_cast<int64_t>(row) * keep);
    for (int32_t i = segment; i < keep; i += threads) {
        output[i] = -1;
    }
    const int32_t count = selection_count(selection_width(plan, row), blocks);
    const int32_t active_segments = (count + selection_tile - 1) / selection_tile;
    auto* histogram = segment < active_segments ? segment_histogram(work, row, segment) : nullptr;
    const int32_t chosen = histogram == nullptr ? 0 : histogram[0];
    const int32_t ties = histogram == nullptr ? 0 : histogram[1];
    SegmentPrefix prefix{};
    Scan(storage).ExclusiveSum(chosen, prefix.chosen);
    __syncthreads();
    Scan(storage).ExclusiveSum(ties, prefix.ties);
    if (histogram != nullptr) {
        histogram[0] = prefix.chosen;
        histogram[1] = prefix.ties;
    }
}

__global__ void emit_selection(IndexPlan plan, ParallelSelection work, bool blocks) {
    using Scan = cub::BlockScan<int32_t, threads>;
    __shared__ Scan::TempStorage storage;
    const auto row = static_cast<int32_t>(blockIdx.y);
    const auto segment = static_cast<int32_t>(blockIdx.x);
    const int32_t width = selection_width(plan, row);
    const int32_t begin = segment * selection_tile;
    const int32_t end = min(selection_count(width, blocks), begin + selection_tile);
    if (begin >= end) {
        return;
    }
    const auto* histogram = segment_histogram(work, row, segment);
    const int32_t keep = blocks ? plan.candidate_count : plan.top_k;
    const RadixState state = work.state[row];
    const auto* scores = plan.scores + (static_cast<int64_t>(row) * plan.score_stride);
    auto* output =
        (blocks ? plan.candidate_output : plan.selected) + (static_cast<int64_t>(row) * keep);
    int32_t seen_ties = histogram[1];
    int32_t written = histogram[0] + min(seen_ties, state.ties);
    for (int32_t base = begin; base < end && written < keep; base += threads) {
        const int32_t i = base + static_cast<int32_t>(threadIdx.x);
        const float score = i < end ? selection_score({scores, width, blocks}, i) : -CUDART_INF_F;
        const uint32_t key = ordered_key(score);
        const bool valid = score > -CUDART_INF_F;
        const bool equal = valid && key == state.threshold;
        int32_t prefix = 0;
        int32_t batch = 0;
        Scan(storage).ExclusiveSum(static_cast<int32_t>(equal), prefix, batch);
        __syncthreads();
        const bool chosen =
            valid && (key > state.threshold || (equal && seen_ties + prefix < state.ties));
        seen_ties += batch;
        Scan(storage).ExclusiveSum(static_cast<int32_t>(chosen), prefix, batch);
        __syncthreads();
        if (chosen) {
            output[written + prefix] = blocks ? i : index_for(plan, row, i);
        }
        written += batch;
    }
}

__global__ void order_candidate_positions(IndexPlan plan) {
    __shared__ int32_t positions[max_index_topk];
    auto* output = plan.selected + (static_cast<int64_t>(blockIdx.x) * plan.top_k);
    if (plan.spans[blockIdx.x].global_visible <= 0) {
        return;
    }
    for (auto i = static_cast<int32_t>(threadIdx.x); i < max_index_topk; i += threads) {
        const int32_t id = i < plan.top_k ? output[i] : -1;
        positions[i] = id < 0 ? INT32_MAX : id;
    }
    __syncthreads();
    sort_positions(positions, plan.top_k, output);
}

void launch_parallel_selection(IndexPlan plan, bool blocks, cudaStream_t stream) {
    const int32_t width = selection_count(plan.score_stride, blocks);
    const int32_t segments = (width + selection_tile - 1) / selection_tile;
    auto* state = static_cast<RadixState*>(plan.selection_scratch);
    const ParallelSelection work{state, reinterpret_cast<int32_t*>(state + plan.rows), segments};
    const dim3 grid(segments, plan.rows);
    for (int32_t shift = 24; shift >= 0; shift -= 8) {
        radix_histogram<<<grid, threads, 0, stream>>>(plan, work, blocks,
                                                      static_cast<uint32_t>(shift));
        radix_threshold<<<plan.rows, threads, 0, stream>>>(plan, work, blocks, shift);
    }
    count_selection<<<grid, threads, 0, stream>>>(plan, work, blocks);
    prefix_selection<<<plan.rows, threads, 0, stream>>>(plan, work, blocks);
    emit_selection<<<grid, threads, 0, stream>>>(plan, work, blocks);
    if (plan.candidates != nullptr) {
        order_candidate_positions<<<plan.rows, threads, 0, stream>>>(plan);
    }
}

void launch_selection(IndexPlan plan, bool blocks, cudaStream_t stream) {
    if (plan.selection_scratch != nullptr && plan.score_stride >= 2 * selection_tile) {
        launch_parallel_selection(plan, blocks, stream);
    } else {
        select_kernel<<<plan.rows, threads, 0, stream>>>(plan, blocks);
    }
}

}

size_t index_selection_scratch_bytes(int32_t max_rows, int32_t max_score_elements) {
    const auto segments =
        (static_cast<size_t>(max_score_elements) / selection_tile) + static_cast<size_t>(max_rows);
    return (static_cast<size_t>(max_rows) * sizeof(RadixState)) +
           (segments * threads * sizeof(int32_t));
}

namespace {

struct IndexSelectionOptions {
    float weight_scale;
    size_t scratch_bytes;
};

cudaError_t select_index(const uint8_t* queries, const void* weights, IndexPlan plan,
                         IndexSelectionOptions options, cudaStream_t stream) {
    const auto [weight_scale, scratch_bytes] = options;
    if (plan.rows == 0) {
        return cudaSuccess;
    }
    if (plan.rows < 0 || plan.rows > 65535 || plan.heads <= 0 || plan.heads > 128 ||
        plan.top_k <= 0 || plan.top_k > max_index_topk || plan.candidate_count < 0 ||
        plan.candidate_count > max_candidate_blocks || plan.page_rows <= 0 ||
        plan.score_stride <= 0 || plan.score_stride > max_index_visible || !(weight_scale > 0.0F) ||
        queries == nullptr || weights == nullptr || plan.spans == nullptr || plan.keys == nullptr ||
        plan.pages == nullptr || plan.scores == nullptr || plan.selected == nullptr ||
        (plan.candidate_output != nullptr &&
         (plan.candidates != nullptr || plan.candidate_count == 0)) ||
        (plan.candidates != nullptr &&
         (plan.candidate_count == 0 ||
          plan.score_stride < plan.candidate_count * candidate_block_width))) {
        return cudaErrorInvalidValue;
    }
    const size_t score_bytes = static_cast<size_t>(plan.rows) * plan.score_stride * sizeof(float);
    const bool restricted =
        scratch_bytes != 0 && plan.candidates != nullptr && plan.paged64_keys != 0 &&
        plan.physical_page_count > 0 && (plan.page_rows == 128 || plan.page_rows == 256) &&
        plan.heads == 32 && plan.top_k == 512 && plan.candidate_count == max_candidate_blocks &&
        plan.score_stride == restricted_width && plan.rows >= 24 && plan.rows <= 144 &&
        weight_scale == 1.0F / 64.0F &&
        detail::restricted_index_workspace(plan.rows) <= score_bytes + scratch_bytes &&
        detail::restricted_index_supported();
    if (restricted) {
        static const bool trace = std::getenv("SGLANG_DSV41_INDEX_RESTRICTED_TRACE") != nullptr;
        if (trace) {
            std::osyncstream(std::clog) << "dsv41 index restricted rows=" << plan.rows
                                        << " page_rows=" << plan.page_rows << '\n';
        }
        return detail::launch_restricted_index(queries, weights, plan, stream);
    }

    const bool paged =
        scratch_bytes != 0 && plan.physical_map_offset >= 0 && plan.paged64_keys != 0 &&
        plan.physical_page_count > 0 && (plan.page_rows == 128 || plan.page_rows == 256) &&
        plan.heads == 32 && plan.top_k == 512 && plan.rows >= 32 && plan.rows <= 256 &&
        plan.score_stride >= 16384 && plan.candidates == nullptr &&
        plan.candidate_output == nullptr &&
        detail::paged_index_score_scratch_bytes(plan.rows, plan.score_stride) <= scratch_bytes &&
        detail::paged_index_score_supported();
    if (paged) {
        const auto status =
            detail::launch_paged_index_score(queries, weights, plan, weight_scale, stream);
        if (status != cudaSuccess) {
            return status;
        }
        static const bool trace = std::getenv("SGLANG_DSV41_INDEX_PAGED_TRACE") != nullptr;
        if (trace) {
            std::osyncstream(std::clog)
                << "dsv41 index paged rows=" << plan.rows << " width=" << plan.score_stride
                << " page_rows=" << plan.page_rows << " scratch="
                << detail::paged_index_score_scratch_bytes(plan.rows, plan.score_stride) << '\n';
        }
    } else if (plan.heads == 32) {
        detail::launch_index_mxfp4(queries, weights, plan, weight_scale, stream);
    } else {
        const dim3 grid(((plan.score_stride - 1) / score_tile) + 1, plan.rows);
        score_kernel<<<grid, score_threads, 0, stream>>>(
            queries, static_cast<const __nv_bfloat16*>(weights), plan, weight_scale);
    }
    auto status = cudaGetLastError();
    if (status != cudaSuccess) {
        return status;
    }
    launch_selection(plan, false, stream);
    status = cudaGetLastError();
    if (status == cudaSuccess && plan.candidate_output != nullptr) {
        launch_selection(plan, true, stream);
        status = cudaGetLastError();
    }
    return status;
}

}

cudaError_t index_select(const uint8_t* queries, const void* weights, IndexPlan plan,
                         float weight_scale, cudaStream_t stream) {
    return select_index(queries, weights, plan, {weight_scale, 0}, stream);
}

size_t index_workspace(int32_t rows, int32_t max_visible, bool restricted) {
    if (rows <= 0 || rows > 65535 || max_visible <= 0 || max_visible > max_index_visible) {
        return 0;
    }
    const auto stride = restricted ? restricted_width : max_visible;
    const auto elements = std::min(static_cast<int64_t>(rows) * stride, int64_t{score_budget});
    return (static_cast<size_t>(elements) * sizeof(float)) +
           index_selection_scratch_bytes(rows, static_cast<int32_t>(elements));
}

}

#if CUDART_VERSION >= 13000
    #include "index_compact_selector.inc"
#endif

namespace sglang::deepseek_v41 {
namespace {

#if CUDART_VERSION >= 13000
    #include "index_compact_graph.inc"
#endif

cudaError_t select_bounded_tile(const uint8_t* queries, const __nv_bfloat16* weights,
                                IndexPlan tile, IndexSelectionOptions launch, cudaStream_t stream,
                                [[maybe_unused]] bool compact_producer) {
#if CUDART_VERSION >= 13000
    if (compact_producer) {
        detail::launch_index_mxfp4(queries, weights, tile, launch.weight_scale, stream);
        launch_cluster_selection(tile, false, stream);
        launch_cluster_selection(tile, true, stream);
        return cudaGetLastError();
    }
#endif
    return select_index(queries, weights, tile, launch, stream);
}

cudaError_t launch_bounded_index(const uint8_t* queries, const void* weights, IndexPlan plan,
                                 float weight_scale, void* workspace, cudaStream_t stream,
                                 [[maybe_unused]] bool compact_producer) {
    const bool restricted = plan.candidates != nullptr;
    const auto scratch = index_scratch(plan);
    plan.score_stride = scratch.stride;
    plan.scores = static_cast<float*>(workspace);
    plan.selection_scratch = plan.scores + (static_cast<int64_t>(scratch.rows) * scratch.stride);
    const auto selection_bytes = index_selection_scratch_bytes(
        plan.rows, static_cast<int32_t>(std::min(static_cast<int64_t>(plan.rows) * scratch.stride,
                                                 int64_t{score_budget})));
    const auto* head_weights = static_cast<const __nv_bfloat16*>(weights);
    for (int32_t first = 0; first < plan.rows; first += scratch.rows) {
        IndexPlan tile = plan;
        tile.rows = std::min(scratch.rows, plan.rows - first);
        tile.spans += first;
        tile.selected += static_cast<int64_t>(first) * plan.top_k;
        const auto candidate_offset = static_cast<int64_t>(first) * plan.candidate_count;
        if (restricted) {
            tile.candidates += candidate_offset;
        } else if (tile.candidate_output != nullptr) {
            tile.candidate_output += candidate_offset;
        }
        const auto head_offset = static_cast<int64_t>(first) * plan.heads;
        const auto status = select_bounded_tile(
            queries + (head_offset * index_row_bytes), head_weights + head_offset, tile,
            {weight_scale, selection_bytes}, stream, compact_producer);
        if (status != cudaSuccess) {
            return status;
        }
    }
    return cudaSuccess;
}

}

cudaError_t index_select_bounded(const uint8_t* queries, const void* weights, IndexPlan plan,
                                 float weight_scale, void* workspace, cudaStream_t stream) {
    if (plan.rows == 0) {
        return cudaSuccess;
    }
    const bool restricted = plan.candidates != nullptr;
    if (index_workspace(plan.rows, plan.max_visible, restricted) == 0 || workspace == nullptr ||
        queries == nullptr || weights == nullptr || plan.spans == nullptr ||
        plan.selected == nullptr) {
        return cudaErrorInvalidValue;
    }
    const auto stock = [&](cudaStream_t on) {
        return launch_bounded_index(queries, weights, plan, weight_scale, workspace, on, false);
    };
#if CUDART_VERSION >= 13000
    if (stream != nullptr && compact_index_plan(plan, weight_scale)) {
        cudaStreamCaptureStatus capture{};
        cudaGraph_t graph{};
        const cudaGraphNode_t* dependencies{};
        const cudaGraphEdgeData* edges{};
        size_t count{};
        const auto inspect = cudaStreamGetCaptureInfo(stream, &capture, nullptr, &graph,
                                                      &dependencies, &edges, &count);
        if (inspect == cudaSuccess && capture == cudaStreamCaptureStatusActive) {
            const bool producer = plan.candidate_output != nullptr;
            auto status = cudaErrorNotSupported;
            if (!producer || configure_compact_producer()) {
                auto short_plan = plan;
                short_plan.max_visible = cluster_capacity;
                const auto compact = [&](cudaStream_t on) {
                    return launch_bounded_index(queries, weights, short_plan, weight_scale,
                                                workspace, on, producer);
                };
                status = capture_index_route(plan, stream, graph, dependencies, edges, count,
                                             compact, stock);
            }
            if (status == cudaSuccess || status == cudaErrorStreamCaptureInvalidated) {
                return status;
            }
            static_cast<void>(cudaGetLastError());
        } else if (inspect != cudaSuccess) {
            static_cast<void>(cudaGetLastError());
        }
    }
#endif
    return stock(stream);
}
}
