#include "sglang/ops/deepseek_v41.h"
#include "sglang/ops/detail/internal.h"
#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
namespace sglang::deepseek_v41 {
namespace {
constexpr int32_t threads = 256;
constexpr int32_t selection_tile = 4096;
constexpr int32_t max_index_visible = 1048576;
constexpr int32_t score_budget = 16 * max_index_visible;
constexpr int32_t restricted_width = max_candidate_blocks * candidate_block_width;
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
struct SelectionScores {
    const float* data;
    int32_t width;
    bool select_blocks;
};
__host__ __device__ int32_t selection_count(int32_t width, bool blocks) {
    return blocks ? (width + candidate_block_width - 1) / candidate_block_width : width;
}
__device__ int32_t selection_width(IndexPlan plan, int32_t row) {
    const int32_t v = plan.spans[row].global_visible;
    return v <= 0 || plan.candidates == nullptr ? min(v, plan.score_stride)
                                                : plan.candidate_count * candidate_block_width;
}
__device__ int32_t index_for(IndexPlan plan, int32_t row, int32_t off) {
    if (plan.candidates == nullptr)
        return off;
    const int32_t b = plan.candidates[(static_cast<int64_t>(row) * plan.candidate_count) +
                                      (off / candidate_block_width)];
    return b < 0 ? -1 : (b * candidate_block_width) + (off % candidate_block_width);
}
__device__ uint32_t ordered_key(float score) {
    const uint32_t bits = __float_as_uint(score == 0.0F ? 0.0F : score);
    return bits ^ ((bits >> 31) != 0 ? 0xffffffffU : 0x80000000U);
}
__device__ float selection_score(SelectionScores s, int32_t i) {
    if (!s.select_blocks)
        return s.data[i];
    const int32_t first = i * candidate_block_width;
    const int32_t end = min(first + candidate_block_width, s.width);
    float m = s.data[first];
    for (int32_t j = first + 1; j < end; ++j)
        m = fmaxf(m, s.data[j]);
    return end == s.width && m > -CUDART_INF_F ? CUDART_INF_F : m;
}
__device__ void sort_positions(int32_t* pos, int32_t keep, int32_t* out) {
    for (uint32_t len = 2; len <= max_index_topk; len *= 2) {
        for (uint32_t step = len / 2; step > 0; step /= 2) {
            for (uint32_t i = threadIdx.x; i < max_index_topk; i += threads) {
                const uint32_t j = i ^ step;
                if (i < j) {
                    const int32_t l = pos[i];
                    const int32_t r = pos[j];
                    const bool asc = (i & len) == 0;
                    pos[i] = asc ? min(l, r) : max(l, r);
                    pos[j] = asc ? max(l, r) : min(l, r);
                }
            }
            __syncthreads();
        }
    }
    for (auto i = static_cast<int32_t>(threadIdx.x); i < keep; i += threads)
        out[i] = pos[i] == INT32_MAX ? -1 : pos[i];
}
struct EmitState {
    int32_t written = 0;
    int32_t seen_ties = 0;
};
__device__ void emit_range(IndexPlan plan, int32_t row, SelectionScores scores, int32_t begin,
                           int32_t end, int32_t keep, RadixState st, EmitState& emit, int32_t* dst,
                           bool map_index) {
    using Scan = cub::BlockScan<int32_t, threads>;
    __shared__ Scan::TempStorage storage;
    for (int32_t base = begin; base < end && emit.written < keep; base += threads) {
        const int32_t i = base + static_cast<int32_t>(threadIdx.x);
        const float sc = i < end ? selection_score(scores, i) : -CUDART_INF_F;
        const bool valid = sc > -CUDART_INF_F;
        const uint32_t key = ordered_key(sc);
        const bool eq = valid && key == st.threshold;
        int32_t pfx = 0;
        int32_t batch = 0;
        Scan(storage).ExclusiveSum(static_cast<int32_t>(eq), pfx, batch);
        __syncthreads();
        const bool chosen = valid && (key > st.threshold || (eq && emit.seen_ties + pfx < st.ties));
        emit.seen_ties += batch;
        Scan(storage).ExclusiveSum(static_cast<int32_t>(chosen), pfx, batch);
        __syncthreads();
        if (chosen)
            dst[emit.written + pfx] = map_index ? index_for(plan, row, i) : i;
        emit.written += batch;
    }
}
__device__ void find_radix_threshold(SelectionScores scores, int32_t count,
                                     int32_t (&bins)[threads], RadixState& st) {
    const auto t = static_cast<int32_t>(threadIdx.x);
    uint32_t mask = 0;
    for (int32_t shift = 24; shift >= 0; shift -= 8) {
        const auto dshift = static_cast<uint32_t>(shift);
        if (t >= 0 && t < threads)
            bins[t] = 0;
        __syncthreads();
        for (int32_t i = t; i < count; i += threads) {
            const uint32_t key = ordered_key(selection_score(scores, i));
            if ((key & mask) == st.threshold)
                atomicAdd(&bins[(key >> dshift) & 255U], 1);
        }
        __syncthreads();
        if (t == 0) {
            int32_t d = 255;
            while (d > 0 && st.ties > bins[d])
                st.ties -= bins[d--];
            st.threshold |= static_cast<uint32_t>(d) << dshift;
        }
        mask |= 255U << dshift;
        __syncthreads();
    }
}
__global__ void select_kernel(IndexPlan plan, bool blocks) {
    __shared__ int32_t bins[threads];
    __shared__ int32_t positions[max_index_topk];
    __shared__ RadixState st;
    const auto row = static_cast<int32_t>(blockIdx.x);
    const auto t = static_cast<int32_t>(threadIdx.x);
    const int32_t width = selection_width(plan, row);
    const int32_t count = selection_count(width, blocks);
    const int32_t keep = blocks ? plan.candidate_count : plan.top_k;
    const SelectionScores scores{
        plan.scores + (static_cast<int64_t>(row) * plan.score_stride),
        width,
        blocks,
    };
    auto* out =
        (blocks ? plan.candidate_output : plan.selected) + (static_cast<int64_t>(row) * keep);
    const bool sort = count != 0 && !blocks && plan.candidates != nullptr;
    auto* dst = sort ? positions : out;
    for (int32_t i = t; i < (sort ? max_index_topk : keep); i += threads)
        dst[i] = sort ? INT32_MAX : -1;
    if (t == 0) {
        st = count > keep ? RadixState{0, min(count, keep)}
                          : RadixState{ordered_key(-CUDART_INF_F), 0};
    }
    __syncthreads();
    if (count > keep)
        find_radix_threshold(scores, count, bins, st);
    EmitState emit{};
    emit_range(plan, row, scores, 0, count, keep, st, emit, dst, sort);
    if (sort) {
        __syncthreads();
        sort_positions(positions, keep, out);
    }
}
__device__ int32_t* seg_hist(ParallelSelection w, int32_t row, int32_t seg) {
    return w.histograms + (((static_cast<int64_t>(row) * w.segments) + seg) * threads);
}
__global__ void radix_histogram(IndexPlan plan, ParallelSelection work, bool blocks,
                                uint32_t shift) {
    __shared__ int32_t bins[threads];
    const auto row = static_cast<int32_t>(blockIdx.y);
    const auto seg = static_cast<int32_t>(blockIdx.x);
    const int32_t width = selection_width(plan, row);
    const int32_t count = selection_count(width, blocks);
    const int32_t begin = seg * selection_tile;
    const int32_t end = min(count, begin + selection_tile);
    if (begin >= end || count <= (blocks ? plan.candidate_count : plan.top_k))
        return;
    const uint32_t lane = threadIdx.x % 32;
    const uint32_t mask = shift == 24 ? 0 : 0xffffffffU << (shift + 8);
    const uint32_t thr = shift == 24 ? 0 : work.state[row].threshold;
    const auto* scores = plan.scores + (static_cast<int64_t>(row) * plan.score_stride);
    bins[threadIdx.x] = 0;
    __syncthreads();
    for (int32_t base = begin; base < end; base += threads) {
        const int32_t i = base + static_cast<int32_t>(threadIdx.x);
        const uint32_t key = i < end ? ordered_key(selection_score({scores, width, blocks}, i)) : 0;
        const unsigned act =
            __ballot_sync(0xffffffffU, static_cast<int>(i < end && (key & mask) == thr));
        if ((act & (1U << lane)) != 0) {
            const unsigned d = (key >> shift) & 255U;
            const unsigned g = __match_any_sync(act, d);
            if (lane == static_cast<uint32_t>(__ffs(static_cast<int32_t>(g)) - 1))
                atomicAdd(&bins[d], __popc(g));
        }
    }
    __syncthreads();
    seg_hist(work, row, seg)[threadIdx.x] = bins[threadIdx.x];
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
    int32_t tot = 0;
    const int32_t segs = (count + selection_tile - 1) / selection_tile;
    for (int32_t i = 0; i < segs; ++i)
        tot += seg_hist(work, row, i)[threadIdx.x];
    bins[threadIdx.x] = tot;
    __syncthreads();
    if (threadIdx.x == 0) {
        RadixState st = shift == 24 ? RadixState{0, keep} : work.state[row];
        int32_t d = 255;
        while (d > 0 && st.ties > bins[d])
            st.ties -= bins[d--];
        st.threshold |= static_cast<uint32_t>(d) << shift;
        work.state[row] = st;
    }
}
__global__ void count_selection(IndexPlan plan, ParallelSelection work, bool blocks) {
    using Reduce = cub::BlockReduce<int32_t, threads>;
    __shared__ Reduce::TempStorage storage;
    const auto row = static_cast<int32_t>(blockIdx.y);
    const auto seg = static_cast<int32_t>(blockIdx.x);
    const int32_t width = selection_width(plan, row);
    const int32_t begin = seg * selection_tile;
    const int32_t end = min(selection_count(width, blocks), begin + selection_tile);
    if (begin >= end)
        return;
    const auto* scores = plan.scores + (static_cast<int64_t>(row) * plan.score_stride);
    const auto thr = work.state[row].threshold;
    int32_t chosen = 0;
    int32_t ties = 0;
    for (int32_t i = begin + static_cast<int32_t>(threadIdx.x); i < end; i += threads) {
        const float sc = selection_score({scores, width, blocks}, i);
        const uint32_t key = ordered_key(sc);
        const bool ok = sc > -CUDART_INF_F;
        chosen += static_cast<int>(ok && key > thr);
        ties += static_cast<int>(ok && key == thr);
    }
    chosen = Reduce(storage).Sum(chosen);
    __syncthreads();
    ties = Reduce(storage).Sum(ties);
    if (threadIdx.x == 0) {
        auto* h = seg_hist(work, row, seg);
        h[0] = chosen;
        h[1] = ties;
    }
}
__global__ void prefix_selection(IndexPlan plan, ParallelSelection work, bool blocks) {
    using Scan = cub::BlockScan<int32_t, threads>;
    __shared__ Scan::TempStorage storage;
    const auto row = static_cast<int32_t>(blockIdx.x);
    const auto seg = static_cast<int32_t>(threadIdx.x);
    const int32_t keep = blocks ? plan.candidate_count : plan.top_k;
    auto* out =
        (blocks ? plan.candidate_output : plan.selected) + (static_cast<int64_t>(row) * keep);
    for (int32_t i = seg; i < keep; i += threads)
        out[i] = -1;
    const int32_t active =
        (selection_count(selection_width(plan, row), blocks) + selection_tile - 1) / selection_tile;
    auto* h = seg < active ? seg_hist(work, row, seg) : nullptr;
    SegmentPrefix pfx{};
    Scan(storage).ExclusiveSum(h == nullptr ? 0 : h[0], pfx.chosen);
    __syncthreads();
    Scan(storage).ExclusiveSum(h == nullptr ? 0 : h[1], pfx.ties);
    if (h != nullptr) {
        h[0] = pfx.chosen;
        h[1] = pfx.ties;
    }
}
__global__ void emit_selection(IndexPlan plan, ParallelSelection work, bool blocks) {
    const auto row = static_cast<int32_t>(blockIdx.y);
    const auto seg = static_cast<int32_t>(blockIdx.x);
    const int32_t width = selection_width(plan, row);
    const int32_t begin = seg * selection_tile;
    const int32_t end = min(selection_count(width, blocks), begin + selection_tile);
    if (begin >= end)
        return;
    const auto* h = seg_hist(work, row, seg);
    const int32_t keep = blocks ? plan.candidate_count : plan.top_k;
    const RadixState st = work.state[row];
    const SelectionScores scores{
        plan.scores + (static_cast<int64_t>(row) * plan.score_stride),
        width,
        blocks,
    };
    auto* out =
        (blocks ? plan.candidate_output : plan.selected) + (static_cast<int64_t>(row) * keep);
    EmitState emit{h[0] + min(h[1], st.ties), h[1]};
    emit_range(plan, row, scores, begin, end, keep, st, emit, out, !blocks);
}
__global__ void order_candidate_positions(IndexPlan plan) {
    __shared__ int32_t pos[max_index_topk];
    auto* out = plan.selected + (static_cast<int64_t>(blockIdx.x) * plan.top_k);
    if (plan.spans[blockIdx.x].global_visible <= 0)
        return;
    for (auto i = static_cast<int32_t>(threadIdx.x); i < max_index_topk; i += threads) {
        const int32_t id = i < plan.top_k ? out[i] : -1;
        pos[i] = id < 0 ? INT32_MAX : id;
    }
    __syncthreads();
    sort_positions(pos, plan.top_k, out);
}
void launch_selection(IndexPlan plan, bool blocks, cudaStream_t stream) {
    if (plan.selection_scratch == nullptr || plan.score_stride < 2 * selection_tile) {
        select_kernel<<<plan.rows, threads, 0, stream>>>(plan, blocks);
        return;
    }
    const int32_t segs =
        (selection_count(plan.score_stride, blocks) + selection_tile - 1) / selection_tile;
    auto* state = static_cast<RadixState*>(plan.selection_scratch);
    const ParallelSelection work{state, reinterpret_cast<int32_t*>(state + plan.rows), segs};
    const dim3 grid(segs, plan.rows);
    for (int32_t shift = 24; shift >= 0; shift -= 8) {
        radix_histogram<<<grid, threads, 0, stream>>>(plan, work, blocks,
                                                      static_cast<uint32_t>(shift));
        radix_threshold<<<plan.rows, threads, 0, stream>>>(plan, work, blocks, shift);
    }
    count_selection<<<grid, threads, 0, stream>>>(plan, work, blocks);
    prefix_selection<<<plan.rows, threads, 0, stream>>>(plan, work, blocks);
    emit_selection<<<grid, threads, 0, stream>>>(plan, work, blocks);
    if (plan.candidates != nullptr)
        order_candidate_positions<<<plan.rows, threads, 0, stream>>>(plan);
}
size_t index_selection_scratch_bytes(int32_t max_rows, int32_t max_elems) {
    const auto segs = (static_cast<size_t>(max_elems) / selection_tile) + max_rows;
    return (static_cast<size_t>(max_rows) * sizeof(RadixState)) +
           (segs * threads * sizeof(int32_t));
}
cudaError_t select_index(const uint8_t* queries, const void* weights, IndexPlan plan,
                         float weight_scale, size_t scratch_bytes, cudaStream_t stream) {
    if (plan.rows == 0)
        return cudaSuccess;
    if (plan.rows < 0 || plan.rows > 65535 || plan.heads != 32 || plan.top_k <= 0 ||
        plan.top_k > max_index_topk || plan.candidate_count < 0 ||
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
    if (scratch_bytes != 0 && plan.candidates != nullptr && plan.paged64_keys != 0 &&
        plan.physical_page_count > 0 && (plan.page_rows == 128 || plan.page_rows == 256) &&
        plan.top_k == 512 && plan.candidate_count == max_candidate_blocks &&
        plan.score_stride == restricted_width && plan.rows >= 24 && plan.rows <= 144 &&
        weight_scale == 1.0F / 64.0F &&
        detail::restricted_index_workspace(plan.rows) <= score_bytes + scratch_bytes &&
        detail::restricted_index_supported()) {
        return detail::launch_restricted_index(queries, weights, plan, stream);
    }
    if (scratch_bytes != 0 && plan.physical_map_offset >= 0 && plan.paged64_keys != 0 &&
        plan.physical_page_count > 0 && (plan.page_rows == 128 || plan.page_rows == 256) &&
        plan.top_k == 512 && plan.rows >= 32 && plan.rows <= 256 && plan.score_stride >= 16384 &&
        plan.candidates == nullptr && plan.candidate_output == nullptr &&
        detail::paged_index_score_scratch_bytes(plan.rows, plan.score_stride) <= scratch_bytes &&
        detail::paged_index_score_supported()) {
        if (const auto st =
                detail::launch_paged_index_score(queries, weights, plan, weight_scale, stream);
            st != cudaSuccess) {
            return st;
        }
    } else {
        detail::launch_index_mxfp4(queries, weights, plan, weight_scale, stream);
    }
    if (const auto st = cudaGetLastError(); st != cudaSuccess)
        return st;
    launch_selection(plan, false, stream);
    if (const auto st = cudaGetLastError(); st != cudaSuccess)
        return st;
    if (plan.candidate_output != nullptr)
        launch_selection(plan, true, stream);
    return cudaGetLastError();
}
}
size_t index_workspace(int32_t rows, int32_t max_visible, bool restricted) {
    if (rows <= 0 || rows > 65535 || max_visible <= 0 || max_visible > max_index_visible)
        return 0;
    const auto stride = restricted ? restricted_width : max_visible;
    const auto elems = std::min(static_cast<int64_t>(rows) * stride, int64_t{score_budget});
    return (static_cast<size_t>(elems) * sizeof(float)) +
           index_selection_scratch_bytes(rows, static_cast<int32_t>(elems));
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
cudaError_t launch_bounded_index(const uint8_t* queries, const void* weights, IndexPlan plan,
                                 float weight_scale, void* workspace, cudaStream_t stream,
                                 [[maybe_unused]] bool compact_producer) {
    const bool restricted = plan.candidates != nullptr;
    const int32_t stride = restricted ? restricted_width : plan.max_visible;
    auto batch = std::min(plan.rows, score_budget / stride);
    if (batch < plan.rows && batch >= 4)
        batch = (batch / 4) * 4;
    plan.score_stride = stride;
    plan.scores = static_cast<float*>(workspace);
    plan.selection_scratch = plan.scores + (static_cast<int64_t>(batch) * stride);
    const auto sel_bytes = index_selection_scratch_bytes(
        plan.rows, static_cast<int32_t>(
                       std::min(static_cast<int64_t>(plan.rows) * stride, int64_t{score_budget})));
    const auto* hw = static_cast<const __nv_bfloat16*>(weights);
    for (int32_t first = 0; first < plan.rows; first += batch) {
        IndexPlan tile = plan;
        tile.rows = std::min(batch, plan.rows - first);
        tile.spans += first;
        tile.selected += static_cast<int64_t>(first) * plan.top_k;
        const auto coff = static_cast<int64_t>(first) * plan.candidate_count;
        if (restricted) {
            tile.candidates += coff;
        } else if (tile.candidate_output != nullptr) {
            tile.candidate_output += coff;
        }
        const auto hoff = static_cast<int64_t>(first) * plan.heads;
        cudaError_t st = cudaSuccess;
        bool ran = false;
#if CUDART_VERSION >= 13000
        if (compact_producer) {
            detail::launch_index_mxfp4(queries + (hoff * index_row_bytes), hw + hoff, tile,
                                       weight_scale, stream);
            launch_cluster_selection(tile, false, stream);
            launch_cluster_selection(tile, true, stream);
            st = cudaGetLastError();
            ran = true;
        }
#endif
        if (!ran)
            st = select_index(queries + (hoff * index_row_bytes), hw + hoff, tile, weight_scale,
                              sel_bytes, stream);
        if (st != cudaSuccess)
            return st;
    }
    return cudaSuccess;
}
}
cudaError_t index_select_bounded(const uint8_t* queries, const void* weights, IndexPlan plan,
                                 float weight_scale, void* workspace, cudaStream_t stream) {
    if (plan.rows == 0)
        return cudaSuccess;
    if (index_workspace(plan.rows, plan.max_visible, plan.candidates != nullptr) == 0 ||
        workspace == nullptr || queries == nullptr || weights == nullptr || plan.spans == nullptr ||
        plan.selected == nullptr) {
        return cudaErrorInvalidValue;
    }
    const auto stock = [&](cudaStream_t on) {
        return launch_bounded_index(queries, weights, plan, weight_scale, workspace, on, false);
    };
#if CUDART_VERSION >= 13000
    if (stream != nullptr && compact_index_plan(plan, weight_scale)) {
        cudaStreamCaptureStatus cap{};
        cudaGraph_t graph{};
        const cudaGraphNode_t* deps{};
        const cudaGraphEdgeData* edges{};
        size_t count{};
        const auto insp =
            cudaStreamGetCaptureInfo(stream, &cap, nullptr, &graph, &deps, &edges, &count);
        if (insp == cudaSuccess && cap == cudaStreamCaptureStatusActive) {
            const bool prod = plan.candidate_output != nullptr;
            auto st = cudaErrorNotSupported;
            if (!prod || configure_compact_producer()) {
                auto short_plan = plan;
                short_plan.max_visible = cluster_capacity;
                const auto compact = [&](cudaStream_t on) {
                    return launch_bounded_index(queries, weights, short_plan, weight_scale,
                                                workspace, on, prod);
                };
                st = capture_index_route(plan, stream, graph, deps, edges, count, compact, stock);
            }
            if (st == cudaSuccess || st == cudaErrorStreamCaptureInvalidated)
                return st;
            static_cast<void>(cudaGetLastError());
        } else if (insp != cudaSuccess) {
            static_cast<void>(cudaGetLastError());
        }
    }
#endif
    return stock(stream);
}
}
