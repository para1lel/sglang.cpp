#pragma once

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cutlass/arch/barrier.h>

namespace ku {

using nvbf16x2 = __nv_bfloat162;
using nve4m3x2 = __nv_fp8x2_e4m3;
using transac_bar_t = cutlass::arch::ClusterTransactionBarrier;

struct alignas(16) CLCResponseObj {
    char opaque[16];
};

struct CLCResult {
    int is_valid;
    int x;
    int y;
    int z;
};

struct alignas(32) Words256 {
    uint64_t words[4];
};

__device__ void tma_gather4(const void* descriptor, transac_bar_t& barrier, void* destination,
                            int column, int4 rows, int64_t cache_hint);
__device__ void issue_clc_query_multicast_cluster_all(transac_bar_t& barrier,
                                                      CLCResponseObj& response);
__device__ CLCResult get_clc_query_response(CLCResponseObj& response);
__device__ void barrier_cluster_arrive_relaxed();
__device__ void barrier_cluster_wait_acquire();
__device__ void umma_arrive_noelect(transac_bar_t& barrier);
__device__ void tcgen05_before_thread_sync();
__device__ void tcgen05_after_thread_sync();

__device__ float2 float2_add(const float2& lhs, const float2& rhs);
__device__ float2 float2_mul(const float2& lhs, const float2& rhs);
__device__ float2 float2_fma(const float2& operand_a, const float2& operand_b,
                             const float2& operand_c);
__device__ Words256 ld_global_256(const void* address);
__device__ void st_global_256(void* address, const Words256& value);
__device__ __int128_t ld_shared(const void* address);
__device__ void st_shared(void* address, __int128_t value);
__device__ void st_shared(void* address, float4 value);
__device__ void tmem_ld_32dp32b32x(uint32_t address, void* destination);
__device__ void tmem_st_32dp32b32x(uint32_t address, const void* source);
__device__ void tmem_st_32dp32b64x(uint32_t address, const void* source);

}
