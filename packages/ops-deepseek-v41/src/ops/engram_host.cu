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
constexpr unsigned kWarp = 32, kWarps = 8, kFull = 0xffffffffU, kHeads = 8;
constexpr unsigned kColumns = SGLANG_OPS_DEEPSEEK_ENGRAM_COLUMNS;
constexpr unsigned kLookbacks = SGLANG_OPS_DEEPSEEK_ENGRAM_LOOKBACKS;
static_assert(kLookbacks == 4 && kColumns == 3 * kHeads);
static_assert(kWarp == SGLANG_OPS_DEEPSEEK_ENGRAM_ROW_U64);
static_assert(sizeof(PackedRow) == 264 && alignof(PackedRow) == 8);
__device__ uint4 unpack_values(const PackedRow& row, unsigned lane) {
    const uint64_t vals = row.values[lane];
    unsigned long long scales = lane == 0 ? row.scales : 0;
    scales = __shfl_sync(kFull, scales, 0);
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
            static_cast<__nv_fp8x2_storage_t>(vals >> (16U * i)), __NV_E4M3));
        const auto bf = __float22bfloat162_rn({p.x * sc, p.y * sc});
        conv[i] = static_cast<unsigned>(__bfloat16_as_ushort(__low2bfloat16(bf))) |
                  (static_cast<unsigned>(__bfloat16_as_ushort(__high2bfloat16(bf))) << 16);
    }
    return make_uint4(conv[0], conv[1], conv[2], conv[3]);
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
}
