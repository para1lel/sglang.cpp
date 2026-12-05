#include "sglang/ops/detail/mega_prefill_intrinsics.cuh"

#include <cuda/std/bit>
#include <cute/atom/copy_traits_sm100.hpp>

namespace ku {

__device__ __inline_hint__ void tma_gather4(const void* descriptor, transac_bar_t& barrier,
                                            void* destination, int column, int4 rows,
                                            int64_t cache_hint) {
    const auto shared = cute::cast_smem_ptr_to_uint(destination);
    const auto barrier_address = cute::cast_smem_ptr_to_uint(&barrier);
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::"
                 "complete_tx::bytes.cta_group::1.L2::cache_hint "
                 "[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;"
                 :
                 : "r"(shared), "l"(descriptor), "r"(column), "r"(rows.x), "r"(rows.y), "r"(rows.z),
                   "r"(rows.w), "r"(barrier_address), "l"(cache_hint)
                 : "memory");
}

__device__ __inline_hint__ void issue_clc_query_multicast_cluster_all(transac_bar_t& barrier,
                                                                      CLCResponseObj& response) {
    const auto response_address = cute::cast_smem_ptr_to_uint(response.opaque);
    const auto barrier_address = cute::cast_smem_ptr_to_uint(&barrier);
    asm volatile("clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::"
                 "bytes.multicast::cluster::all.b128 [%0], [%1];"
                 :
                 : "r"(response_address), "r"(barrier_address));
}

__device__ __inline_hint__ CLCResult get_clc_query_response(CLCResponseObj& response) {
    const auto address = cute::cast_smem_ptr_to_uint(&response);
    CLCResult result{};
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        ".reg .b128 clc_result;\n\t"
        "ld.acquire.cta.shared.b128 clc_result, [%4];\n\t"
        "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p, clc_result;\n\t"
        "selp.u32 %3, 1, 0, p;\n\t"
        "@p clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %0, clc_result;\n\t"
        "@p clusterlaunchcontrol.query_cancel.get_first_ctaid::y.b32.b128 %1, clc_result;\n\t"
        "@p clusterlaunchcontrol.query_cancel.get_first_ctaid::z.b32.b128 %2, clc_result;\n\t"
        "}"
        : "=r"(result.x), "=r"(result.y), "=r"(result.z), "=r"(result.is_valid)
        : "r"(address)
        : "memory");
    return result;
}

__device__ __inline_hint__ void barrier_cluster_arrive_relaxed() {
    asm volatile("barrier.cluster.arrive.relaxed;");
}

__device__ __inline_hint__ void barrier_cluster_wait_acquire() {
    asm volatile("barrier.cluster.wait.acquire;" ::: "memory");
}

__device__ __inline_hint__ void umma_arrive_noelect(transac_bar_t& barrier) {
    const auto address = cute::cast_smem_ptr_to_uint(&barrier);
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                 :
                 : "r"(address));
}

__device__ __inline_hint__ void tcgen05_before_thread_sync() {
    asm volatile("tcgen05.fence::before_thread_sync;");
}

__device__ __inline_hint__ void tcgen05_after_thread_sync() {
    asm volatile("tcgen05.fence::after_thread_sync;");
}

__device__ __inline_hint__ float2 float2_add(const float2& lhs, const float2& rhs) {
    const auto lhs_bits = cuda::std::bit_cast<uint64_t>(lhs);
    const auto rhs_bits = cuda::std::bit_cast<uint64_t>(rhs);
    uint64_t bits = 0;
    asm volatile("add.f32x2 %0, %1, %2;" : "=l"(bits) : "l"(lhs_bits), "l"(rhs_bits));
    return cuda::std::bit_cast<float2>(bits);
}

__device__ __inline_hint__ float2 float2_mul(const float2& lhs, const float2& rhs) {
    const auto lhs_bits = cuda::std::bit_cast<uint64_t>(lhs);
    const auto rhs_bits = cuda::std::bit_cast<uint64_t>(rhs);
    uint64_t bits = 0;
    asm volatile("mul.f32x2 %0, %1, %2;" : "=l"(bits) : "l"(lhs_bits), "l"(rhs_bits));
    return cuda::std::bit_cast<float2>(bits);
}

__device__ __inline_hint__ float2 float2_fma(const float2& operand_a, const float2& operand_b,
                                             const float2& operand_c) {
    const auto a_bits = cuda::std::bit_cast<uint64_t>(operand_a);
    const auto b_bits = cuda::std::bit_cast<uint64_t>(operand_b);
    const auto c_bits = cuda::std::bit_cast<uint64_t>(operand_c);
    uint64_t bits = 0;
    asm volatile("fma.rn.f32x2 %0, %1, %2, %3;"
                 : "=l"(bits)
                 : "l"(a_bits), "l"(b_bits), "l"(c_bits));
    return cuda::std::bit_cast<float2>(bits);
}

__device__ __inline_hint__ Words256 ld_global_256(const void* address) {
    Words256 value{};
    asm volatile("ld.global.nc.L1::no_allocate.L2::evict_first.L2::256B.v4.u64 "
                 "{%0, %1, %2, %3}, [%4];"
                 : "=l"(value.words[0]), "=l"(value.words[1]), "=l"(value.words[2]),
                   "=l"(value.words[3])
                 : "l"(address));
    return value;
}

__device__ __inline_hint__ void st_global_256(void* address, const Words256& value) {
    asm volatile("st.global.L1::no_allocate.L2::evict_first.v4.u64 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(address), "l"(value.words[0]), "l"(value.words[1]), "l"(value.words[2]),
                   "l"(value.words[3]));
}

__device__ __inline_hint__ __int128_t ld_shared(const void* address) {
    __int128_t value = 0;
    asm volatile("ld.shared.b128 %0, [%1];"
                 : "=q"(value)
                 : "r"(cute::cast_smem_ptr_to_uint(address)));
    return value;
}

__device__ __inline_hint__ void st_shared(void* address, __int128_t value) {
    asm volatile("st.shared.b128 [%0], %1;"
                 :
                 : "r"(cute::cast_smem_ptr_to_uint(address)), "q"(value));
}

__device__ __inline_hint__ void st_shared(void* address, float4 value) {
    st_shared(address, __builtin_bit_cast(__int128_t, value));
}

__device__ __inline_hint__ void tmem_ld_32dp32b32x(uint32_t address, void* destination) {
    auto* words = static_cast<uint32_t*>(destination);
    [&]<size_t... Index>(cute::index_sequence<Index...>) {
        cute::SM100_TMEM_LOAD_32dp32b32x::copy(address, words[Index]...);
    }(cute::make_index_sequence<32>{});
}

__device__ __inline_hint__ void tmem_st_32dp32b32x(uint32_t address, const void* source) {
    const auto* words = static_cast<const uint32_t*>(source);
    [&]<size_t... Index>(cute::index_sequence<Index...>) {
        cute::SM100_TMEM_STORE_32dp32b32x::copy(words[Index]..., address);
    }(cute::make_index_sequence<32>{});
}

__device__ __inline_hint__ void tmem_st_32dp32b64x(uint32_t address, const void* source) {
    const auto* words = static_cast<const uint32_t*>(source);
    [&]<size_t... Index>(cute::index_sequence<Index...>) {
        cute::SM100_TMEM_STORE_32dp32b64x::copy(words[Index]..., address);
    }(cute::make_index_sequence<64>{});
}

}
