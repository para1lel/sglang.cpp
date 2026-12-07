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
constexpr int kCh = 512, kT = 128, kGroups = kCh / 8, kRpb = kT / kGroups;
constexpr int32_t kWin = 128, kTop = max_index_topk + kWin, kLaneRows = 6, kLaneRecs = 136;
constexpr int32_t kWinTile = 4, kWinBlks = kLaneRecs / kWinTile;
constexpr float kFastScale = 0.04419417382415922F;
using u8 = uint8_t;
using Word = uint32_t;
using ull = unsigned long long;
using i32t = int32_t;
using i64t = int64_t;
using PBatch = SglangDeepSeekV41PrefillBatchV1;
using PCache = SglangDeepSeekV41PrefillCacheV1;
using RBatch = SglangDeepSeekV41RetainedBatchV1;
template <class T> __host__ __device__ constexpr i32t i32(T v) {
    return static_cast<i32t>(v);
}
template <class T> __host__ __device__ constexpr i64t i64(T v) {
    return static_cast<i64t>(v);
}
template <class T> __host__ __device__ constexpr size_t sz(T v) {
    return static_cast<size_t>(v);
}
struct FastScratch {
    i32t *indices, *lengths;
};
struct RetScratch {
    u8* win_rec;
    i32t *win_ids, *glob_ids;
};
__device__ uintptr_t resolve_swa(CacheView c, QuerySpan s, int off) {
    const int pos = s.swa_first + off;
    const bool chunk = pos >= s.swa_chunk_first;
    if (pos >= s.swa_end || (!chunk && s.swa_ring_rows <= 0))
        return 0;
    const i64t phys = chunk ? s.swa_chunk_base + pos - s.swa_chunk_first
                            : s.swa_ring_base + (pos % s.swa_ring_rows);
    const auto* src = chunk ? c.swa_chunk : c.swa_ring;
    return phys >= 0 && src != nullptr ? reinterpret_cast<uintptr_t>(src + (phys * swa_row_bytes))
                                       : 0;
}
__device__ uintptr_t resolve_global(CacheView c, int pages, QuerySpan s, int idx) {
    if (idx < 0 || idx >= s.global_visible)
        return 0;
    const int p = c.pages[s.page_offset + (idx / c.page_rows)];
    if (p < 0 || p >= pages)
        return 0;
    const i64t phys = (i64(p) * c.page_rows) + (idx % c.page_rows);
    return reinterpret_cast<uintptr_t>(c.global + (phys * global_row_bytes)) | uintptr_t{1};
}
__device__ uint4 load_record(const u8* rec, bool global, int g) {
    if (rec == nullptr)
        return {};
    if (global) {
        const auto bits = reinterpret_cast<const Word*>(rec)[g];
        Word sc{};
        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;"
            : "=r"(sc)
            : "h"(static_cast<uint16_t>(rec[(kCh / 2) + (g / 2)] * 257U)));
        const auto u4 = [sc](Word d) {
            const auto b = __nv_cvt_fp4x2_to_bf162raw(static_cast<u8>(d), __NV_E2M1);
            Word o{};
            asm("mul.rn.bf16x2 %0, %1, %2;"
                : "=r"(o)
                : "r"(Word{b.x} | (Word{b.y} << 16)), "r"(sc));
            return o;
        };
        return {u4(bits), u4(bits >> 8U), u4(bits >> 16U), u4(bits >> 24U)};
    }
    const auto bits = reinterpret_cast<const uint64_t*>(rec)[g];
    const auto sc = static_cast<uint16_t>(rec[kCh + (g / 4)] * 257U);
    const auto u8x = [sc](uint64_t d) {
        Word o{};
        asm("cvt.rn.scaled::n2::ue8m0.bf16x2.e4m3x2 %0, %1, %2;"
            : "=r"(o)
            : "h"(static_cast<uint16_t>(d)), "h"(sc));
        return o;
    };
    return {u8x(bits), u8x(bits >> 16U), u8x(bits >> 32U), u8x(bits >> 48U)};
}
size_t padded_rows(i32t rows) noexcept {
    return ((sz(rows) + 3) / 4) * 4;
}
FastScratch scratch_at(void* ws, i32t rows) noexcept {
    auto* idx = static_cast<i32t*>(ws);
    return {idx, idx + (padded_rows(rows) * kTop)};
}
__global__ void prepare_prefill(PBatch b, FastScratch s) {
    const auto row = i32(blockIdx.x);
    const auto sp = b.spans[row];
    const auto win = sp.swa_end - sp.swa_first;
    const bool ok = sp.global_visible >= 0 && sp.global_visible <= b.global_rows &&
                    sp.swa_first >= b.window_first && win >= 0 && win <= kWin &&
                    sp.swa_end - b.window_first <= b.kv_rows - b.global_rows;
    const auto top = ok ? min(b.top_k, sp.global_visible) : 0;
    const auto cnt = ok ? top + win : 0;
    auto* idx = s.indices + (sz(row) * kTop);
    const auto* sel = b.selected + (sz(row) * b.top_k);
    const auto t = i32(threadIdx.x);
    for (i32t i = t; i < top; i += kT)
        idx[i] = resolve_global(b.source, b.physical_pages, sp, sel[i]) != 0 ? sel[i] : -1;
    for (i32t i = t; i < cnt - top; i += kT)
        idx[top + i] = resolve_swa(b.source, sp, i) != 0
                           ? b.global_rows + (sp.swa_first - b.window_first) + i
                           : -1;
    if (t == 0)
        s.lengths[row] = cnt;
}
__device__ i32t compact_index(uintptr_t rec, ull* addrs, unsigned mask) {
    if (rec == 0)
        return -1;
    const auto key = static_cast<ull>(rec);
    auto h = static_cast<unsigned>((rec >> 4) ^ (rec >> 32) ^ (rec & 1U));
    h = (h ^ (h >> 16)) * 0x7feb352dU, h ^= h >> 15;
    for (unsigned slot = h & mask;; slot = (slot + 1) & mask) {
        const auto prev = atomicCAS(addrs + slot, 0ULL, key);
        if (prev == 0 || prev == key)
            return i32(slot);
    }
}
__global__ void prepare_compact_prefill(PBatch b, PCache c, FastScratch s, ull* addrs,
                                        unsigned mask) {
    const auto row = i32(blockIdx.x);
    const auto t = i32(threadIdx.x);
    const auto sp = b.spans[row];
    const auto top = min(b.top_k, max(0, sp.global_visible));
    const auto win = sp.swa_first >= 0 && sp.swa_chunk_first >= 0 && sp.swa_end >= sp.swa_first
                         ? min(sp.swa_end - sp.swa_first, kWin)
                         : 0;
    const auto cnt = top + win;
    auto* idx = s.indices + (sz(row) * kTop);
    const auto* sel = b.selected + (sz(row) * b.top_k);
    for (auto i = t; i < kTop; i += kT) {
        uintptr_t rec = 0;
        if (i < top) {
            const i32t k = sel[i];
            if (k >= 0 && k < sp.global_visible && sp.page_offset >= 0 &&
                sp.page_offset < c.page_table_rows &&
                k / c.source.page_rows < c.page_table_rows - sp.page_offset)
                rec = resolve_global(c.source, c.physical_pages, sp, k);
        } else if (i < cnt) {
            const i32t off = i - top;
            const i32t pos = sp.swa_first + off;
            const bool ok =
                pos >= sp.swa_chunk_first
                    ? (sp.swa_chunk_base >= 0 &&
                       sp.swa_chunk_base < i64(c.chunk_rows) - (pos - sp.swa_chunk_first))
                    : (sp.swa_ring_rows > 0 && sp.swa_ring_base >= 0 &&
                       sp.swa_ring_base <= i64(c.ring_rows) - sp.swa_ring_rows);
            rec = ok ? resolve_swa(c.source, sp, off) : 0;
        }
        idx[i] = compact_index(rec, addrs, mask);
    }
    if (t == 0)
        s.lengths[row] = cnt;
}
__global__ void gather_compact_prefill(const ull* addrs, uint4* kv, int slots) {
    const auto t = i32(threadIdx.x);
    const auto g = t % kGroups;
    for (auto row = (i32(blockIdx.x) * kRpb) + (t / kGroups); row < slots;
         row += i32(gridDim.x) * kRpb)
        if (const auto r = static_cast<uintptr_t>(addrs[row]); r != 0)
            kv[(row * kGroups) + g] =
                load_record(reinterpret_cast<const u8*>(r & ~uintptr_t{1}), (r & 1) != 0, g);
}
__global__ void gather_prefill(PCache c, uint4* out, i32t rows) {
    const auto t = i32(threadIdx.x);
    const int row = (i32(blockIdx.x) * kRpb) + (t / kGroups);
    if (row >= rows)
        return;
    auto win = c.first;
    win.swa_end = c.window_end;
    const auto r = row < c.global_rows ? resolve_global(c.source, c.physical_pages, win, row)
                                       : resolve_swa(c.source, win, row - c.global_rows);
    out[(row * kGroups) + (t % kGroups)] =
        load_record(reinterpret_cast<const u8*>(r & ~uintptr_t{1}), (r & 1) != 0, t % kGroups);
}
i32t compact_slots(i32t rows, i32t top_k) noexcept {
    return i32(std::bit_ceil(static_cast<unsigned>(((rows * (top_k + kWin) * 5) + 3) / 4)));
}
bool retained_ok(i32t r) noexcept {
    return r == 6 || r == 12 || r == 48 || r == 64 || r == 72 || r == 96;
}
RetScratch ret_scratch(void* ws, i32t rows) noexcept {
    auto* base = static_cast<u8*>(ws);
    auto* wids = reinterpret_cast<i32t*>(
        base + (sz((rows + kLaneRows - 1) / kLaneRows) * kLaneRecs * swa_row_bytes));
    return {base, wids, wids + (sz(rows) * kWin)};
}
__device__ i32t res_ret_global(const RBatch& b, QuerySpan sp, i64t id) {
    const i32t idx = b.selected[id];
    const auto& c = b.plan.cache;
    if (idx < 0 || idx >= sp.global_visible)
        return -1;
    const i32t p = c.pages[sp.page_offset + (idx / c.page_rows)];
    return p >= 0 && p < b.physical_pages ? (p * c.page_rows) + (idx % c.page_rows) : -1;
}
__device__ void prep_ret_row(const RBatch& b, RetScratch s, i32t blk) {
    const auto t = i32(threadIdx.x);
    const auto sp = b.spans[blk];
    const bool act = sp.attention_phase == SGLANG_DEEPSEEK_V41_ATTENTION_DECODE;
    for (i32t k = t; k < max_index_topk; k += 256) {
        const auto id = (i64(blk) * max_index_topk) + k;
        s.glob_ids[id] = act ? res_ret_global(b, sp, id) : -1;
    }
    if (t >= kWin)
        return;
    i32t w = -1;
    if (act) {
        const i32t lane = blk / kLaneRows;
        const i32t pos = sp.swa_first + t;
        const i32t slot = pos - b.spans[i64(lane) * kLaneRows].swa_first;
        if (pos < sp.swa_end && slot >= 0 && slot < kLaneRecs)
            w = (lane * kLaneRecs) + slot;
    }
    s.win_ids[(i64(blk) * kWin) + t] = w;
}
__global__ void prepare_retained(RBatch b, RetScratch s) {
    const auto blk = i32(blockIdx.x);
    const auto t = i32(threadIdx.x);
    const auto rows = b.plan.rows;
    if (blk < rows) {
        prep_ret_row(b, s, blk);
        return;
    }
    const i32t wb = blk - rows;
    const i32t lane = wb / kWinBlks;
    const i32t first_row = lane * kLaneRows;
    const auto first = b.spans[first_row];
    constexpr i32t vpr = swa_row_bytes / sizeof(uint4);
    if (first.attention_phase != SGLANG_DEEPSEEK_V41_ATTENTION_DECODE || t >= vpr * kWinTile)
        return;
    const i32t slot = ((wb % kWinBlks) * kWinTile) + (t / vpr);
    const i32t pos = first.swa_first + slot;
    if (pos >= b.spans[min(first_row + kLaneRows, rows) - 1].swa_end)
        return;
    const bool ring = pos < first.swa_chunk_first;
    const u8* src = ring ? b.plan.cache.swa_ring : b.plan.cache.swa_chunk;
    const i64t rec = ring ? first.swa_ring_base + (pos % first.swa_ring_rows)
                          : first.swa_chunk_base + pos - first.swa_chunk_first;
    const i64t dst = (i64(lane) * kLaneRecs) + slot;
    reinterpret_cast<uint4*>(s.win_rec)[(dst * vpr) + (t % vpr)] =
        reinterpret_cast<const uint4*>(src)[(rec * vpr) + (t % vpr)];
}
}
int32_t fused_sparse_prefill_shared_kv_limit() {
    return 1048576;
}
cudaError_t gather_sparse_prefill(SglangDeepSeekV41PrefillCacheV1 cache, void* kv,
                                  cudaStream_t stream) {
    const auto& f = cache.first;
    const int rows = cache.global_rows + (cache.window_end - f.swa_first);
    if (kv == nullptr || f.swa_first < 0 || cache.window_end < f.swa_first ||
        f.swa_chunk_first < 0 || cache.global_rows < 0 || rows <= 0 ||
        rows > fused_sparse_prefill_shared_kv_limit())
        return cudaErrorInvalidValue;
    cache.first.global_visible = cache.global_rows;
    gather_prefill<<<(rows + kRpb - 1) / kRpb, kT, 0, stream>>>(cache, static_cast<uint4*>(kv),
                                                                rows);
    return cudaGetLastError();
}
size_t fast_sparse_prefill_workspace(int32_t rows) {
    return rows > 0 && rows <= 1024 ? padded_rows(rows) * (kTop + 1) * sizeof(int32_t) : 0;
}
cudaError_t fast_sparse_prefill(SglangDeepSeekV41PrefillBatchV1 batch, void* workspace,
                                cudaStream_t stream) {
    if (fast_sparse_prefill_workspace(batch.rows) == 0 || batch.scale != kFastScale ||
        batch.kv_rows <= 0 || batch.top_k <= 0 || batch.top_k > max_index_topk ||
        batch.query == nullptr || workspace == nullptr)
        return cudaErrorInvalidValue;
    const auto s = scratch_at(workspace, batch.rows);
    prepare_prefill<<<batch.rows, kT, 0, stream>>>(batch, s);
    const auto st = cudaGetLastError();
    return st != cudaSuccess ? st
                             : launch_mega_prefill({batch, s.indices, s.lengths, kTop, stream});
}
size_t compact_sparse_prefill_workspace(int32_t rows) {
    return rows > 0 && rows <= compact_sparse_prefill_tile_limit
               ? fast_sparse_prefill_workspace(rows) +
                     (sz(compact_slots(rows, max_index_topk)) * sizeof(unsigned long long))
               : 0;
}
cudaError_t compact_sparse_prefill(SglangDeepSeekV41PrefillBatchV1 batch,
                                   SglangDeepSeekV41PrefillCacheV1 cache, void* workspace,
                                   cudaStream_t stream) {
    if (compact_sparse_prefill_workspace(batch.rows) == 0 || batch.scale != kFastScale ||
        batch.top_k <= 0 || batch.top_k > max_index_topk || batch.query == nullptr ||
        workspace == nullptr || cache.physical_pages <= 0 || cache.source.page_rows <= 0)
        return cudaErrorInvalidValue;
    const auto s = scratch_at(workspace, batch.rows);
    const auto slots = compact_slots(batch.rows, batch.top_k);
    auto* addrs = reinterpret_cast<ull*>(static_cast<u8*>(workspace) +
                                         fast_sparse_prefill_workspace(batch.rows));
    auto st = cudaMemsetAsync(addrs, 0, slots * sizeof(*addrs), stream);
    if (st == cudaSuccess)
        prepare_compact_prefill<<<batch.rows, kT, 0, stream>>>(batch, cache, s, addrs,
                                                               static_cast<unsigned>(slots - 1)),
            st = cudaGetLastError();
    if (st == cudaSuccess)
        gather_compact_prefill<<<std::max(1, slots / 128), kT, 0, stream>>>(
            addrs, static_cast<uint4*>(batch.kv), slots),
            st = cudaGetLastError();
    if (st != cudaSuccess)
        return st;
    batch.kv_rows = slots;
    return launch_mega_prefill({batch, s.indices, s.lengths, kTop, stream});
}
uint64_t retained_sparse_workspace(int32_t rows) {
    return retained_ok(rows)
               ? (sz((rows + kLaneRows - 1) / kLaneRows) * kLaneRecs * swa_row_bytes) +
                     (sz(rows) * (kWin + max_index_topk) * 4)
               : 0;
}
cudaError_t retained_sparse_attention(SglangDeepSeekV41RetainedBatchV1 batch, cudaStream_t stream) {
    const auto rows = batch.plan.rows;
    const auto& c = batch.plan.cache;
    if (batch.plan.top_k != max_index_topk || !retained_ok(rows) || batch.physical_pages <= 0 ||
        (c.page_rows != 128 && c.page_rows != 256) ||
        batch.physical_pages > INT32_MAX / c.page_rows)
        return cudaErrorInvalidValue;
    const auto s = ret_scratch(batch.workspace, rows);
    const i32t lanes = (rows + kLaneRows - 1) / kLaneRows;
    prepare_retained<<<rows + (lanes * kWinBlks), 256, 0, stream>>>(batch, s);
    const auto st = cudaPeekAtLastError();
    if (st != cudaSuccess)
        return st;
    const RetainedMla arg{batch, s.win_rec, s.win_ids, s.glob_ids, lanes, kLaneRecs, stream};
    return launch_retained_mla(arg);
}
}
