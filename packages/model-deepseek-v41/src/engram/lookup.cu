#include "sglang/model_deepseek_v41/engram/kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace sglang::deepseek_v41 {
namespace {

constexpr int warp_size = 32;
constexpr int block_threads = 256;
constexpr int warps_per_block = block_threads / warp_size;
constexpr unsigned full_warp = 0xffffffff;
constexpr uint32_t local_row_bit = 1U << 31;
static_assert(sizeof(EngramPackedRow) == engram_row_width + engram_scale_width);

__device__ uint32_t bucket(uint64_t hash, EngramHashColumn column) {
    const uint64_t quotient = __umul64hi(hash, column.reciprocal);
    const uint64_t remainder = hash - (quotient * column.prime);
    const uint64_t reduced = remainder >= column.prime ? remainder - column.prime : remainder;
    return static_cast<uint32_t>(reduced) + column.offset;
}

__global__ void pack_requests(const int32_t* history, const uint32_t* token_map, unsigned rows,
                              __grid_constant__ const EngramHashLayout layout, int rank,
                              EngramRoutes routes) {
    const unsigned row = (blockIdx.x * warps_per_block) + (threadIdx.x / warp_size);
    const unsigned lane = threadIdx.x % warp_size;
    if (row >= rows) {
        return;
    }
    unsigned long long product = 0;
    if (lane < engram_lookbacks) {
        product = token_map[history[(row * engram_lookbacks) + lane]] * layout.multipliers[lane];
    }
    const auto hash2 = __shfl_sync(full_warp, product, 0) ^ __shfl_sync(full_warp, product, 1);
    const auto hash3 = hash2 ^ __shfl_sync(full_warp, product, 2);
    const auto hash4 = hash3 ^ __shfl_sync(full_warp, product, 3);
    int owner = rank;
    uint32_t local_row = 0;
    if (lane < engram_columns) {
        auto hash = lane < engram_heads ? hash2 : hash3;
        if (lane >= 2 * engram_heads) {
            hash = hash4;
        }
        const auto id = bucket(hash, layout.columns[lane]);
        owner = static_cast<int>(id >= layout.shard_end[0]) +
                static_cast<int>(id >= layout.shard_end[1]) +
                static_cast<int>(id >= layout.shard_end[2]);
        local_row = id - (owner == 0 ? 0 : layout.shard_end[owner - 1]);
    }
    const unsigned remote = __ballot_sync(full_warp, static_cast<int>(owner != rank));
    if (lane >= engram_columns) {
        return;
    }
    const unsigned output = (row * engram_columns) + lane;
    if (owner == rank) {
        routes.rows[output] = local_row_bit | local_row;
        return;
    }
    const unsigned same_owner = __match_any_sync(remote, owner);
    const int leader = __ffs(static_cast<int>(same_owner)) - 1;
    unsigned first = 0;
    if (static_cast<unsigned>(leader) == lane) {
        first = atomicAdd(&routes.counts[owner], __popc(same_owner));
    }
    first = __shfl_sync(same_owner, first, leader);
    const auto offset = static_cast<unsigned>(__popc(same_owner & ((1U << lane) - 1U)));
    const auto peer_start = static_cast<unsigned>(owner) * rows * engram_columns;
    const auto route = peer_start + first + offset;
    routes.requests[route] = local_row;
    routes.rows[output] = route;
}

__global__ void pack_responses(const uint32_t* requests, Matrix shard, EngramPackedRow* results,
                               unsigned count) {
    const unsigned index = (blockIdx.x * warps_per_block) + (threadIdx.x / warp_size);
    const unsigned lane = threadIdx.x % warp_size;
    if (index >= count) {
        return;
    }
    const auto row = requests[index];
    const auto* data = static_cast<const uint64_t*>(shard.data);
    results[index].values[lane] = data[(static_cast<size_t>(row) * warp_size) + lane];
    if (lane == 0) {
        results[index].scales = reinterpret_cast<const uint64_t*>(shard.scales)[row];
    }
}

__device__ float decode_scale(unsigned byte) {
    if (byte == 0) {
        return __uint_as_float(0x00400000U);
    }
    return __uint_as_float(byte == 255 ? 0x7fc00000U : byte << 23);
}

__global__ void unpack(const uint32_t* routes, unsigned stride, EngramOffsets offsets, Matrix shard,
                       const EngramPackedRow* result, uint4* output, unsigned count) {
    const unsigned index = (blockIdx.x * warps_per_block) + (threadIdx.x / warp_size);
    const unsigned lane = threadIdx.x % warp_size;
    if (index >= count) {
        return;
    }
    const auto route = routes[index];
    unsigned long long scales = 0;
    uint64_t values = 0;
    if ((route & local_row_bit) != 0) {
        const auto row = route & ~local_row_bit;
        const auto* data = static_cast<const uint64_t*>(shard.data);
        values = data[(static_cast<size_t>(row) * warp_size) + lane];
        if (lane == 0) {
            scales = reinterpret_cast<const uint64_t*>(shard.scales)[row];
        }
    } else {
        const unsigned owner = route / stride;
        const auto peer_row = route - (owner * stride);
        const auto& row = result[offsets.start[owner] + peer_row];
        values = row.values[lane];
        if (lane == 0) {
            scales = row.scales;
        }
    }
    scales = __shfl_sync(full_warp, scales, 0);
    const float scale = decode_scale(static_cast<unsigned>(scales >> ((lane / 4) * 8)) & 255U);
    unsigned converted[4];
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const auto bytes = static_cast<__nv_fp8x2_storage_t>(values >> (16U * i));
        const __half2 decoded = __nv_cvt_fp8x2_to_halfraw2(bytes, __NV_E4M3);
        auto pair = __half22float2(decoded);
        pair.x *= scale;
        pair.y *= scale;
        const auto bf16 = __float22bfloat162_rn(pair);
        converted[i] = static_cast<unsigned>(__bfloat16_as_ushort(__low2bfloat16(bf16))) |
                       (static_cast<unsigned>(__bfloat16_as_ushort(__high2bfloat16(bf16))) << 16);
    }
    output[(index * warp_size) + lane] =
        make_uint4(converted[0], converted[1], converted[2], converted[3]);
}

}

cudaError_t engram_pack_requests(const int32_t* history, const uint32_t* token_map,
                                 EngramHashLayout layout, int rows, int rank, EngramRoutes routes,
                                 cudaStream_t stream) {
    pack_requests<<<(rows + warps_per_block - 1) / warps_per_block, block_threads, 0, stream>>>(
        history, token_map, static_cast<unsigned>(rows), layout, rank, routes);
    return cudaGetLastError();
}

cudaError_t engram_pack_responses(const uint32_t* requests, Matrix shard, EngramPackedRow* results,
                                  int count, cudaStream_t stream) {
    pack_responses<<<(count + warps_per_block - 1) / warps_per_block, block_threads, 0, stream>>>(
        requests, shard, results, static_cast<unsigned>(count));
    return cudaGetLastError();
}

cudaError_t engram_unpack(const uint32_t* routes, int stride, EngramOffsets offsets, Matrix shard,
                          const EngramPackedRow* result, void* output, int rows,
                          cudaStream_t stream) {
    const int count = rows * engram_columns;
    unpack<<<(count + warps_per_block - 1) / warps_per_block, block_threads, 0, stream>>>(
        routes, static_cast<unsigned>(stride), offsets, shard, result, static_cast<uint4*>(output),
        static_cast<unsigned>(count));
    return cudaGetLastError();
}

}
