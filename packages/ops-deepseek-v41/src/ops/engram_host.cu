#include "sglang/ops_deepseek_v41/detail/kernels.h"
#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <limits>
namespace sglang::ops_deepseek_v41 {
namespace {
using EngramHashLayout = SglangOpsDeepSeekEngramHashLayoutV1;
using PackedRow = SglangOpsDeepSeekEngramPackedRowV1;
using EngramOffsets = SglangOpsDeepSeekEngramOffsetsV1;
using EngramRoutes = SglangOpsDeepSeekEngramRoutesV1;
using EngramPeerTables = SglangOpsDeepSeekEngramPeerTablesV1;
using AbiMatrix = SglangOpsDeepSeekMatrixV1;
constexpr unsigned kWarp = 32, kWarps = 8, kThr = kWarps * kWarp, kFull = 0xffffffffU, kHeads = 8;
constexpr unsigned kColumns = SGLANG_OPS_DEEPSEEK_ENGRAM_COLUMNS;
constexpr unsigned kLookbacks = SGLANG_OPS_DEEPSEEK_ENGRAM_LOOKBACKS;
constexpr uint32_t kLocBit = 1U << 31;
static_assert(kLookbacks == 4 && kColumns == 3 * kHeads);
static_assert(kWarp == SGLANG_OPS_DEEPSEEK_ENGRAM_ROW_U64);
static_assert(sizeof(PackedRow) == 264 && alignof(PackedRow) == 8);
struct Fp8LaneData {
    uint64_t vals;
    unsigned long long scales;
};
__device__ uint4 unpack_fp8_scales(Fp8LaneData data, unsigned lane) {
    const unsigned long long scales = __shfl_sync(kFull, data.scales, 0);
    const unsigned b = static_cast<unsigned>(scales >> ((lane / 4) * 8)) & 255U;
    unsigned sbits = b << 23;
    if (b == 0)
        sbits = 0x00400000U;
    else if (b == 255)
        sbits = 0x7fc00000U;
    const float sc = __uint_as_float(sbits);
    unsigned conv[4]{};
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const auto p = __half22float2(__nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(data.vals >> (16U * i)), __NV_E4M3));
        const auto bf = __float22bfloat162_rn({p.x * sc, p.y * sc});
        conv[i] = static_cast<unsigned>(__bfloat16_as_ushort(__low2bfloat16(bf))) |
                  (static_cast<unsigned>(__bfloat16_as_ushort(__high2bfloat16(bf))) << 16);
    }
    return make_uint4(conv[0], conv[1], conv[2], conv[3]);
}
__device__ uint4 unpack_values(const PackedRow& row, unsigned lane) {
    return unpack_fp8_scales({row.values[lane], lane == 0 ? row.scales : 0ULL}, lane);
}
__device__ int shard_owner(uint32_t id, const EngramHashLayout& lay) {
    int owner = 0;
    for (int s = 0; s + 1 < lay.num_shards; ++s)
        owner += static_cast<int>(id >= lay.shard_end[s]);
    return owner;
}
__global__ void pack_requests(const int32_t* hist, const uint32_t* tmap, unsigned rows,
                              __grid_constant__ const EngramHashLayout lay, int rank,
                              EngramRoutes routes) {
    const unsigned row = (blockIdx.x * kWarps) + (threadIdx.x / kWarp);
    const unsigned lane = threadIdx.x % kWarp;
    if (row >= rows)
        return;
    const unsigned long long prod =
        lane < kLookbacks ? tmap[hist[(row * kLookbacks) + lane]] * lay.multipliers[lane] : 0;
    const auto h2 = __shfl_sync(kFull, prod, 0) ^ __shfl_sync(kFull, prod, 1);
    const auto h3 = h2 ^ __shfl_sync(kFull, prod, 2);
    const auto h4 = h3 ^ __shfl_sync(kFull, prod, 3);
    int owner = rank;
    uint32_t lrow = 0;
    if (lane < kColumns) {
        uint64_t hash = h4;
        if (lane < kHeads)
            hash = h2;
        else if (lane < 2 * kHeads)
            hash = h3;
        const auto col = lay.columns[lane];
        const uint64_t rem = hash - (__umul64hi(hash, col.reciprocal) * col.prime);
        const auto id =
            static_cast<uint32_t>(rem >= col.prime ? rem - col.prime : rem) + col.offset;
        owner = shard_owner(id, lay);
        lrow = id - (owner == 0 ? 0 : lay.shard_end[owner - 1]);
    }
    const unsigned remote = __ballot_sync(kFull, static_cast<int>(owner != rank));
    if (lane >= kColumns)
        return;
    const unsigned out = (row * kColumns) + lane;
    if (owner == rank) {
        routes.rows[out] = kLocBit | lrow;
        return;
    }
    const unsigned same = __match_any_sync(remote, owner);
    const int ldr = __ffs(static_cast<int>(same)) - 1;
    unsigned first =
        static_cast<unsigned>(ldr) == lane ? atomicAdd(&routes.counts[owner], __popc(same)) : 0;
    first = __shfl_sync(same, first, ldr);
    const auto route = (static_cast<unsigned>(owner) * rows * kColumns) + first +
                       static_cast<unsigned>(__popc(same & ((1U << lane) - 1U)));
    routes.requests[route] = lrow, routes.rows[out] = route;
}
__global__ void pack_responses(const uint32_t* reqs, AbiMatrix shard, PackedRow* res,
                               unsigned cnt) {
    const unsigned idx = (blockIdx.x * kWarps) + (threadIdx.x / kWarp);
    const unsigned lane = threadIdx.x % kWarp;
    if (idx >= cnt)
        return;
    const auto row = reqs[idx];
    res[idx].values[lane] =
        static_cast<const uint64_t*>(shard.data)[(static_cast<size_t>(row) * kWarp) + lane];
    if (lane == 0)
        res[idx].scales = reinterpret_cast<const uint64_t*>(shard.scales)[row];
}
__global__ void unpack_p2p(const uint32_t* routes, unsigned stride, EngramOffsets offs,
                           AbiMatrix shard, const PackedRow* res, uint4* out, unsigned cnt) {
    const unsigned idx = (blockIdx.x * kWarps) + (threadIdx.x / kWarp);
    const unsigned lane = threadIdx.x % kWarp;
    if (idx >= cnt)
        return;
    const auto route = routes[idx];
    unsigned long long scales = 0;
    uint64_t vals = 0;
    if ((route & kLocBit) != 0) {
        const auto row = route & ~kLocBit;
        vals = static_cast<const uint64_t*>(shard.data)[(static_cast<size_t>(row) * kWarp) + lane];
        if (lane == 0)
            scales = reinterpret_cast<const uint64_t*>(shard.scales)[row];
    } else {
        const unsigned own = route / stride;
        const auto& r = res[offs.start[own] + route - (own * stride)];
        vals = r.values[lane];
        if (lane == 0)
            scales = r.scales;
    }
    out[(idx * kWarp) + lane] = unpack_fp8_scales({vals, scales}, lane);
}
__global__ void gather_p2p(const int32_t* hist, const uint32_t* tmap, unsigned rows,
                           __grid_constant__ const EngramHashLayout lay, EngramPeerTables peers,
                           uint4* out) {
    const unsigned idx = (blockIdx.x * kWarps) + (threadIdx.x / kWarp);
    const unsigned lane = threadIdx.x % kWarp;
    if (idx >= rows * kColumns)
        return;
    const unsigned row = idx / kColumns;
    const unsigned col_i = idx % kColumns;
    const unsigned long long prod =
        lane < kLookbacks ? tmap[hist[(row * kLookbacks) + lane]] * lay.multipliers[lane] : 0;
    const auto h2 = __shfl_sync(kFull, prod, 0) ^ __shfl_sync(kFull, prod, 1);
    const auto h3 = h2 ^ __shfl_sync(kFull, prod, 2);
    const auto h4 = h3 ^ __shfl_sync(kFull, prod, 3);
    uint64_t hash = h4;
    if (col_i < kHeads)
        hash = h2;
    else if (col_i < 2 * kHeads)
        hash = h3;
    const auto col = lay.columns[col_i];
    const uint64_t rem = hash - (__umul64hi(hash, col.reciprocal) * col.prime);
    const auto id = static_cast<uint32_t>(rem >= col.prime ? rem - col.prime : rem) + col.offset;
    const int owner = shard_owner(id, lay);
    const uint32_t lrow = id - (owner == 0 ? 0 : lay.shard_end[owner - 1]);
    const uint64_t vals = peers.values[owner][(static_cast<size_t>(lrow) * kWarp) + lane];
    const unsigned long long scales = lane == 0 ? peers.scales[owner][lrow] : 0ULL;
    out[(idx * kWarp) + lane] = unpack_fp8_scales({vals, scales}, lane);
}
__global__ void gather_host(const int32_t* hist, const uint32_t* tmap, uint64_t count,
                            __grid_constant__ const EngramHashLayout lay, const PackedRow* table,
                            uint4* out) {
    const unsigned lane = threadIdx.x % kWarp;
    const auto start = (static_cast<uint64_t>(blockIdx.x) * kWarps) + (threadIdx.x / kWarp);
    const auto stride = static_cast<uint64_t>(gridDim.x) * kWarps;
    for (uint64_t idx = start; idx < count; idx += stride) {
        const auto row = idx / kColumns;
        const auto col_i = static_cast<unsigned>(idx % kColumns);
        const unsigned long long prod =
            lane < kLookbacks ? tmap[hist[(row * kLookbacks) + lane]] * lay.multipliers[lane] : 0;
        const auto h2 = __shfl_sync(kFull, prod, 0) ^ __shfl_sync(kFull, prod, 1);
        const auto h3 = h2 ^ __shfl_sync(kFull, prod, 2);
        const auto h4 = h3 ^ __shfl_sync(kFull, prod, 3);
        uint64_t hash = h4;
        if (col_i < kHeads)
            hash = h2;
        else if (col_i < 2 * kHeads)
            hash = h3;
        const auto col = lay.columns[col_i];
        const uint64_t rem = hash - (__umul64hi(hash, col.reciprocal) * col.prime);
        const uint64_t id = (rem >= col.prime ? rem - col.prime : rem) + col.offset;
        out[(idx * kWarp) + lane] = unpack_values(table[id], lane);
    }
}
bool aligned(const void* p, size_t alignment) {
    return p != nullptr && reinterpret_cast<uintptr_t>(p) % alignment == 0;
}
}
cudaError_t engram_gather_host(const int32_t* h, const uint32_t* tm, EngramHashLayout l,
                               SglangOpsDeepSeekEngramHostTableV1 table, void* out, int32_t rows,
                               int32_t max_ctas, cudaStream_t s) {
    if (rows == 0)
        return cudaSuccess;
    if (rows < 0 || max_ctas <= 0 || !aligned(h, alignof(int32_t)) ||
        !aligned(tm, alignof(uint32_t)) || !aligned(out, alignof(uint4)) ||
        !aligned(table.packed_rows, alignof(PackedRow)) ||
        table.row_stride_bytes != sizeof(PackedRow))
        return cudaErrorInvalidValue;
    for (const auto& col : l.columns)
        if (col.prime == 0 || static_cast<uint64_t>(col.offset) + col.prime > table.total_rows ||
            col.reciprocal != std::numeric_limits<uint64_t>::max() / col.prime)
            return cudaErrorInvalidValue;
    const auto count = static_cast<uint64_t>(rows) * kColumns;
    const auto grid = std::min((count + kWarps - 1) / kWarps, static_cast<uint64_t>(max_ctas));
    gather_host<<<static_cast<unsigned>(grid), kWarps * kWarp, 0, s>>>(
        h, tm, count, l, static_cast<const PackedRow*>(table.packed_rows),
        static_cast<uint4*>(out));
    return cudaGetLastError();
}
cudaError_t engram_pack_requests(const int32_t* h, const uint32_t* tm, EngramHashLayout l,
                                 int32_t n, int32_t rank, EngramRoutes r, cudaStream_t s) {
    if (n == 0)
        return cudaSuccess;
    if (n < 0 || l.num_shards <= 0 || l.num_shards > SGLANG_OPS_DEEPSEEK_DEP_RANKS || rank < 0 ||
        rank >= l.num_shards)
        return cudaErrorInvalidValue;
    pack_requests<<<(static_cast<unsigned>(n) + kWarps - 1) / kWarps, kThr, 0, s>>>(
        h, tm, static_cast<unsigned>(n), l, rank, r);
    return cudaGetLastError();
}
cudaError_t engram_pack_responses(const uint32_t* req, AbiMatrix sh, PackedRow* res, int32_t n,
                                  cudaStream_t s) {
    if (n == 0)
        return cudaSuccess;
    if (n < 0)
        return cudaErrorInvalidValue;
    pack_responses<<<(static_cast<unsigned>(n) + kWarps - 1) / kWarps, kThr, 0, s>>>(
        req, sh, res, static_cast<unsigned>(n));
    return cudaGetLastError();
}
cudaError_t engram_unpack(const uint32_t* r, int32_t stride, EngramOffsets offs, AbiMatrix sh,
                          const PackedRow* res, void* out, int32_t rows, cudaStream_t s) {
    if (rows == 0)
        return cudaSuccess;
    if (rows < 0 || stride <= 0)
        return cudaErrorInvalidValue;
    const unsigned n = static_cast<unsigned>(rows) * kColumns;
    unpack_p2p<<<(n + kWarps - 1) / kWarps, kThr, 0, s>>>(r, static_cast<unsigned>(stride), offs,
                                                          sh, res, static_cast<uint4*>(out), n);
    return cudaGetLastError();
}
cudaError_t engram_gather_p2p(const int32_t* h, const uint32_t* tm, EngramHashLayout l,
                              EngramPeerTables peers, void* out, int32_t rows, cudaStream_t s) {
    if (rows == 0)
        return cudaSuccess;
    if (rows < 0 || l.num_shards <= 0 || l.num_shards > SGLANG_OPS_DEEPSEEK_DEP_RANKS)
        return cudaErrorInvalidValue;
    for (int32_t i = 0; i < l.num_shards; ++i)
        if (peers.values[i] == nullptr || peers.scales[i] == nullptr)
            return cudaErrorInvalidValue;
    const unsigned n = static_cast<unsigned>(rows) * kColumns;
    gather_p2p<<<(n + kWarps - 1) / kWarps, kThr, 0, s>>>(h, tm, static_cast<unsigned>(rows), l,
                                                          peers, static_cast<uint4*>(out));
    return cudaGetLastError();
}
}
