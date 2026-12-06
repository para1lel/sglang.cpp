#include "sglang/ops/deepseek_v41.h"
#include "sglang/ops/detail/internal.h"
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <bit>
namespace sglang::deepseek_v41 {
namespace {
constexpr int channels = 512;
constexpr int threads = 128;
constexpr int32_t prefill_window = 128;
constexpr int32_t prefill_top_k = max_index_topk + prefill_window;
constexpr float fast_prefill_scale = 0.04419417382415922F;
using Word = uint32_t;
__device__ uintptr_t resolve_swa(CacheView cache, QuerySpan span, int offset) {
    const int pos = span.swa_first + offset;
    if (pos >= span.swa_end)
        return 0;
    const bool chunk = pos >= span.swa_chunk_first;
    if (!chunk && span.swa_ring_rows <= 0)
        return 0;
    const int64_t phys = chunk ? span.swa_chunk_base + pos - span.swa_chunk_first
                               : span.swa_ring_base + (pos % span.swa_ring_rows);
    const auto* src = chunk ? cache.swa_chunk : cache.swa_ring;
    return phys >= 0 && src != nullptr ? reinterpret_cast<uintptr_t>(src + (phys * swa_row_bytes))
                                       : 0;
}
__device__ uintptr_t resolve_global(CacheView cache, int pages, QuerySpan span, int logical) {
    if (logical < 0 || logical >= span.global_visible)
        return 0;
    const int page = cache.pages[span.page_offset + (logical / cache.page_rows)];
    if (page < 0 || page >= pages)
        return 0;
    const int64_t phys =
        (static_cast<int64_t>(page) * cache.page_rows) + (logical % cache.page_rows);
    return reinterpret_cast<uintptr_t>(cache.global + (phys * global_row_bytes)) | uintptr_t{1};
}
struct ScaledFp4 {
    unsigned char data;
    Word scale;
};
struct ScaledFp8 {
    uint16_t data;
    uint16_t scale;
};
struct EncodedRecord {
    uintptr_t bits;
};
__device__ Word unpack_fp4(ScaledFp4 item) {
    const auto bits = __nv_cvt_fp4x2_to_bf162raw(item.data, __NV_E2M1);
    Word out{};
    asm("mul.rn.bf16x2 %0, %1, %2;"
        : "=r"(out)
        : "r"(static_cast<Word>(bits.x) | (static_cast<Word>(bits.y) << 16)), "r"(item.scale));
    return out;
}
__device__ Word unpack_fp8(ScaledFp8 item) {
    Word out{};
    asm("cvt.rn.scaled::n2::ue8m0.bf16x2.e4m3x2 %0, %1, %2;"
        : "=r"(out)
        : "h"(item.data), "h"(item.scale));
    return out;
}
__device__ uint4 load_record(EncodedRecord encoded, int group) {
    const auto* rec = reinterpret_cast<const uint8_t*>(encoded.bits & ~uintptr_t{1});
    if (rec == nullptr) {
        return {};
    }
    if ((encoded.bits & 1) != 0) {
        const auto bits = reinterpret_cast<const uint32_t*>(rec)[group];
        const uint16_t sp = static_cast<uint16_t>(rec[(channels / 2) + (group / 2)]) * 257;
        Word scale{};
        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(scale) : "h"(sp));
        return {
            unpack_fp4({static_cast<uint8_t>(bits), scale}),
            unpack_fp4({static_cast<uint8_t>(bits >> 8), scale}),
            unpack_fp4({static_cast<uint8_t>(bits >> 16), scale}),
            unpack_fp4({static_cast<uint8_t>(bits >> 24), scale}),
        };
    }
    const auto bits = reinterpret_cast<const uint2*>(rec)[group];
    const auto scale = static_cast<uint16_t>(rec[channels + (group / 4)] * 257U);
    return {
        unpack_fp8({static_cast<uint16_t>(bits.x), scale}),
        unpack_fp8({static_cast<uint16_t>(bits.x >> 16), scale}),
        unpack_fp8({static_cast<uint16_t>(bits.y), scale}),
        unpack_fp8({static_cast<uint16_t>(bits.y >> 16), scale}),
    };
}
struct FastPrefillScratch {
    int32_t* indices;
    int32_t* lengths;
};
size_t padded_rows(int32_t rows) noexcept {
    return ((static_cast<size_t>(rows) + 3) / 4) * 4;
}
FastPrefillScratch scratch_at(void* ws, int32_t rows) noexcept {
    auto* indices = static_cast<int32_t*>(ws);
    return {indices, indices + (padded_rows(rows) * prefill_top_k)};
}
__global__ void prepare_prefill(SglangDeepSeekV41PrefillBatchV1 batch, FastPrefillScratch scratch) {
    const auto row = static_cast<int32_t>(blockIdx.x);
    const auto span = batch.spans[row];
    const auto window = span.swa_end - span.swa_first;
    const bool valid = span.global_visible >= 0 && span.global_visible <= batch.global_rows &&
                       span.swa_first >= batch.window_first && window >= 0 &&
                       window <= prefill_window &&
                       span.swa_end - batch.window_first <= batch.kv_rows - batch.global_rows;
    const auto top = valid ? min(batch.top_k, span.global_visible) : 0;
    const auto count = valid ? top + window : 0;
    auto* indices = scratch.indices + (static_cast<size_t>(row) * prefill_top_k);
    const auto* selected = batch.selected + (static_cast<size_t>(row) * batch.top_k);
    const auto thread = static_cast<int32_t>(threadIdx.x);
    for (int32_t i = thread; i < top; i += threads) {
        const auto key = selected[i];
        indices[i] = resolve_global(batch.source, batch.physical_pages, span, key) != 0 ? key : -1;
    }
    for (int32_t i = thread; i < count - top; i += threads) {
        const auto logical = batch.global_rows + (span.swa_first - batch.window_first) + i;
        indices[top + i] = resolve_swa(batch.source, span, i) != 0 ? logical : -1;
    }
    if (thread == 0)
        scratch.lengths[row] = count;
}
__device__ int32_t compact_index(uintptr_t record, unsigned long long* addresses, unsigned mask) {
    if (record == 0)
        return -1;
    const auto key = static_cast<unsigned long long>(record);
    auto hash = static_cast<unsigned>((record >> 4) ^ (record >> 32) ^ (record & 1U));
    hash ^= hash >> 16;
    hash *= 0x7feb352dU;
    hash ^= hash >> 15;
    for (unsigned slot = hash & mask;; slot = (slot + 1) & mask) {
        const auto prev = atomicCAS(addresses + slot, 0ULL, key);
        if (prev == 0 || prev == key)
            return static_cast<int32_t>(slot);
    }
}
__global__ void prepare_compact_prefill(SglangDeepSeekV41PrefillBatchV1 batch,
                                        SglangDeepSeekV41PrefillCacheV1 cache,
                                        FastPrefillScratch scratch, unsigned long long* addresses,
                                        unsigned mask) {
    const auto row = static_cast<int32_t>(blockIdx.x);
    const auto thread = static_cast<int32_t>(threadIdx.x);
    const auto span = batch.spans[row];
    const auto top = min(batch.top_k, max(0, span.global_visible));
    const auto window =
        span.swa_first >= 0 && span.swa_chunk_first >= 0 && span.swa_end >= span.swa_first
            ? min(span.swa_end - span.swa_first, prefill_window)
            : 0;
    const auto count = top + window;
    auto* indices = scratch.indices + (static_cast<size_t>(row) * prefill_top_k);
    const auto* selected = batch.selected + (static_cast<size_t>(row) * batch.top_k);
    for (auto i = thread; i < prefill_top_k; i += threads) {
        uintptr_t rec = 0;
        if (i < top) {
            const int32_t k = selected[i];
            if (k >= 0 && k < span.global_visible && span.page_offset >= 0 &&
                span.page_offset < cache.page_table_rows &&
                k / cache.source.page_rows < cache.page_table_rows - span.page_offset) {
                rec = resolve_global(cache.source, cache.physical_pages, span, k);
            }
        } else if (i < count) {
            const int32_t off = i - top;
            const int32_t pos = span.swa_first + off;
            const bool ok = pos >= span.swa_chunk_first
                                ? (span.swa_chunk_base >= 0 &&
                                   span.swa_chunk_base < static_cast<int64_t>(cache.chunk_rows) -
                                                             (pos - span.swa_chunk_first))
                                : (span.swa_ring_rows > 0 && span.swa_ring_base >= 0 &&
                                   span.swa_ring_base <=
                                       static_cast<int64_t>(cache.ring_rows) - span.swa_ring_rows);
            rec = ok ? resolve_swa(cache.source, span, off) : 0;
        }
        indices[i] = compact_index(rec, addresses, mask);
    }
    if (thread == 0)
        scratch.lengths[row] = count;
}
__global__ void gather_compact_prefill(const unsigned long long* addresses, uint4* kv, int slots) {
    constexpr int groups = channels / 8;
    constexpr int rpb = threads / groups;
    const auto t = static_cast<int>(threadIdx.x);
    const auto g = t % groups;
    const auto stride = static_cast<int>(gridDim.x) * rpb;
    for (auto row = (static_cast<int>(blockIdx.x) * rpb) + (t / groups); row < slots;
         row += stride) {
        if (const auto rec = static_cast<uintptr_t>(addresses[row]); rec != 0)
            kv[(row * groups) + g] = load_record({rec}, g);
    }
}
__global__ void gather_prefill(SglangDeepSeekV41PrefillCacheV1 cache, uint4* output, int32_t rows) {
    constexpr int groups = channels / 8;
    constexpr int rpb = threads / groups;
    const auto t = static_cast<int>(threadIdx.x);
    const int row = (static_cast<int>(blockIdx.x) * rpb) + (t / groups);
    if (row >= rows)
        return;
    auto win = cache.first;
    win.swa_end = cache.window_end;
    const auto rec = row < cache.global_rows
                         ? resolve_global(cache.source, cache.physical_pages, win, row)
                         : resolve_swa(cache.source, win, row - cache.global_rows);
    output[(row * groups) + (t % groups)] = load_record({rec}, t % groups);
}
int32_t compact_slots(int32_t rows, int32_t top_k) noexcept {
    return static_cast<int32_t>(
        std::bit_ceil(static_cast<unsigned>(((rows * (top_k + prefill_window) * 5) + 3) / 4)));
}
cudaError_t launch_fast(SglangDeepSeekV41PrefillBatchV1 b, FastPrefillScratch s,
                        cudaStream_t stream) {
    return launch_mega_prefill({
        b.query,
        b.kv,
        s.indices,
        s.lengths,
        b.sink,
        b.rotary,
        b.output.values,
        reinterpret_cast<uint32_t*>(b.output.scales),
        b.rows,
        b.kv_rows,
        prefill_top_k,
        stream,
    });
}
}
int32_t fused_sparse_prefill_shared_kv_limit() {
    return 1048576;
}
cudaError_t gather_sparse_prefill(SglangDeepSeekV41PrefillCacheV1 cache, void* kv,
                                  cudaStream_t stream) {
    const auto& f = cache.first;
    const int win_rows = cache.window_end - f.swa_first;
    const int rows = cache.global_rows + win_rows;
    if (kv == nullptr || f.swa_first < 0 || cache.window_end < f.swa_first ||
        f.swa_chunk_first < 0 || cache.global_rows < 0 || rows <= 0 ||
        rows > fused_sparse_prefill_shared_kv_limit()) {
        return cudaErrorInvalidValue;
    }
    cache.first.global_visible = cache.global_rows;
    constexpr int rpb = threads / (channels / 8);
    gather_prefill<<<(rows + rpb - 1) / rpb, threads, 0, stream>>>(cache, static_cast<uint4*>(kv),
                                                                   rows);
    return cudaGetLastError();
}
size_t fast_sparse_prefill_workspace(int32_t rows) {
    return rows > 0 && rows <= 1024 ? padded_rows(rows) * (prefill_top_k + 1) * sizeof(int32_t) : 0;
}
cudaError_t fast_sparse_prefill(SglangDeepSeekV41PrefillBatchV1 batch, void* workspace,
                                cudaStream_t stream) {
    if (fast_sparse_prefill_workspace(batch.rows) == 0 || batch.scale != fast_prefill_scale ||
        batch.kv_rows <= 0 || batch.top_k <= 0 || batch.top_k > max_index_topk ||
        batch.query == nullptr || workspace == nullptr) {
        return cudaErrorInvalidValue;
    }
    const auto s = scratch_at(workspace, batch.rows);
    prepare_prefill<<<batch.rows, threads, 0, stream>>>(batch, s);
    if (const auto st = cudaGetLastError(); st != cudaSuccess)
        return st;
    return launch_fast(batch, s, stream);
}
size_t compact_sparse_prefill_workspace(int32_t rows) {
    return rows > 0 && rows <= compact_sparse_prefill_tile_limit
               ? fast_sparse_prefill_workspace(rows) +
                     (static_cast<size_t>(compact_slots(rows, max_index_topk)) *
                      sizeof(unsigned long long))
               : 0;
}
cudaError_t compact_sparse_prefill(SglangDeepSeekV41PrefillBatchV1 batch,
                                   SglangDeepSeekV41PrefillCacheV1 cache, void* workspace,
                                   cudaStream_t stream) {
    if (compact_sparse_prefill_workspace(batch.rows) == 0 || batch.scale != fast_prefill_scale ||
        batch.top_k <= 0 || batch.top_k > max_index_topk || batch.query == nullptr ||
        workspace == nullptr || cache.physical_pages <= 0 || cache.source.page_rows <= 0) {
        return cudaErrorInvalidValue;
    }
    const auto s = scratch_at(workspace, batch.rows);
    const auto slots = compact_slots(batch.rows, batch.top_k);
    auto* addrs = reinterpret_cast<unsigned long long*>(static_cast<uint8_t*>(workspace) +
                                                        fast_sparse_prefill_workspace(batch.rows));
    if (const auto st = cudaMemsetAsync(addrs, 0, slots * sizeof(*addrs), stream);
        st != cudaSuccess) {
        return st;
    }
    prepare_compact_prefill<<<batch.rows, threads, 0, stream>>>(batch, cache, s, addrs,
                                                                static_cast<unsigned>(slots - 1));
    if (const auto st = cudaGetLastError(); st != cudaSuccess)
        return st;
    gather_compact_prefill<<<std::max(1, slots / 128), threads, 0, stream>>>(
        addrs, static_cast<uint4*>(batch.kv), slots);
    if (const auto st = cudaGetLastError(); st != cudaSuccess)
        return st;
    batch.kv_rows = slots;
    return launch_fast(batch, s, stream);
}
}
