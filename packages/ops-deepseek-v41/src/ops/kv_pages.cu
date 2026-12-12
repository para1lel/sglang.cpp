#include "sglang/ops_deepseek_v41/detail/kernels.h"
#include <cuda_runtime.h>
#include <cstdint>
namespace sglang::ops_deepseek_v41 {
namespace {
namespace ds = sglang::deepseek_v41;
constexpr uint32_t kBlockThreads = 256U;
constexpr uint32_t kTargetCtas = 592U;
constexpr uint32_t kRatio2Rows = 128U;
constexpr uint32_t kRatio1Rows = 256U;
constexpr uint32_t kGlobal2Bytes = kRatio2Rows * static_cast<uint32_t>(ds::global_row_bytes);
constexpr uint32_t kKeys2Bytes = kRatio2Rows * static_cast<uint32_t>(ds::index_row_bytes);
constexpr uint32_t kGlobal1Bytes = kRatio1Rows * static_cast<uint32_t>(ds::global_row_bytes);
constexpr uint32_t kKeys1Bytes = kRatio1Rows * static_cast<uint32_t>(ds::index_row_bytes);
constexpr uint32_t kGlobal2U4 = kGlobal2Bytes / 16U;
constexpr uint32_t kKeys2U4 = kKeys2Bytes / 16U;
constexpr uint32_t kGlobal1U4 = kGlobal1Bytes / 16U;
constexpr uint32_t kKeys1U4 = kKeys1Bytes / 16U;
constexpr uint32_t kOff0 = kGlobal2U4;
constexpr uint32_t kOff1 = kOff0 + kKeys2U4;
constexpr uint32_t kOff2 = kOff1 + kGlobal2U4;
constexpr uint32_t kOff3 = kOff2 + kKeys2U4;
constexpr uint32_t kOff4 = kOff3 + kGlobal2U4;
constexpr uint32_t kOff5 = kOff4 + kKeys2U4;
constexpr uint32_t kOff6 = kOff5 + kGlobal1U4;
constexpr uint32_t kPageU4 = kOff6 + kKeys1U4;
constexpr uint32_t kMaxCtasPerPage = (kPageU4 + kBlockThreads - 1U) / kBlockThreads;
constexpr uint32_t kMaxGridPages = 2147483647U;
static_assert(kGlobal2Bytes == 36864U && kKeys2Bytes == 8704U);
static_assert(kGlobal1Bytes == 73728U && kKeys1Bytes == 17408U);
static_assert(kOff0 * 16U == 36864U && kOff1 * 16U == 45568U);
static_assert(kOff2 * 16U == 82432U && kOff3 * 16U == 91136U);
static_assert(kOff4 * 16U == 128000U && kOff5 * 16U == 136704U);
static_assert(kOff6 * 16U == 210432U && kPageU4 * 16U == SGLANG_OPS_DEEPSEEK_KV_PAGE_BYTES);
static_assert(kPageU4 == 14240U);
struct KvGatherPtrs {
    const uint4* s0;
    const uint4* s1;
    const uint4* s2;
    const uint4* s3;
    const uint4* s4;
    const uint4* s5;
    const uint4* s6;
    const uint4* s7;
};
struct KvScatterPtrs {
    uint4* s0;
    uint4* s1;
    uint4* s2;
    uint4* s3;
    uint4* s4;
    uint4* s5;
    uint4* s6;
    uint4* s7;
};
struct KvSliceIndex {
    uint32_t idx;
    uint64_t pg;
};
template <class Ptrs> __device__ auto locate_kv_ptr(const Ptrs& ptrs, KvSliceIndex pos) {
    if (pos.idx < kOff3) {
        if (pos.idx < kOff1) {
            if (pos.idx < kOff0)
                return ptrs.s0 + (pos.pg * kGlobal2U4) + pos.idx;
            return ptrs.s1 + (pos.pg * kKeys2U4) + (pos.idx - kOff0);
        }
        if (pos.idx < kOff2)
            return ptrs.s2 + (pos.pg * kGlobal2U4) + (pos.idx - kOff1);
        return ptrs.s3 + (pos.pg * kKeys2U4) + (pos.idx - kOff2);
    }
    if (pos.idx < kOff5) {
        if (pos.idx < kOff4)
            return ptrs.s4 + (pos.pg * kGlobal2U4) + (pos.idx - kOff3);
        return ptrs.s5 + (pos.pg * kKeys2U4) + (pos.idx - kOff4);
    }
    if (pos.idx < kOff6)
        return ptrs.s6 + (pos.pg * kGlobal1U4) + (pos.idx - kOff5);
    return ptrs.s7 + (pos.pg * kKeys1U4) + (pos.idx - kOff6);
}
__global__ void gather_kv_pages_256_k(KvGatherPtrs src, const uint32_t* __restrict__ d_page_ids,
                                      uint32_t page_capacity, uint4* __restrict__ flat_buf) {
    const uint32_t page_slot = blockIdx.x;
    const uint32_t pg = d_page_ids[page_slot];
    if (pg >= page_capacity)
        return;
    const auto pg64 = static_cast<uint64_t>(pg);
    uint4* __restrict__ dst = flat_buf + (static_cast<uint64_t>(page_slot) * kPageU4);
    const uint32_t start = (blockIdx.y * kBlockThreads) + threadIdx.x;
    const uint32_t stride = gridDim.y * kBlockThreads;
#pragma unroll 4
    for (uint32_t idx = start; idx < kPageU4; idx += stride)
        dst[idx] = *locate_kv_ptr(src, {idx, pg64});
}
__global__ void scatter_kv_pages_256_k(KvScatterPtrs dst, const uint32_t* __restrict__ d_page_ids,
                                       uint32_t page_capacity, const uint4* __restrict__ flat_buf) {
    const uint32_t page_slot = blockIdx.x;
    const uint32_t pg = d_page_ids[page_slot];
    if (pg >= page_capacity)
        return;
    const auto pg64 = static_cast<uint64_t>(pg);
    const uint4* __restrict__ src = flat_buf + (static_cast<uint64_t>(page_slot) * kPageU4);
    const uint32_t start = (blockIdx.y * kBlockThreads) + threadIdx.x;
    const uint32_t stride = gridDim.y * kBlockThreads;
#pragma unroll 4
    for (uint32_t idx = start; idx < kPageU4; idx += stride)
        *locate_kv_ptr(dst, {idx, pg64}) = src[idx];
}
bool aligned_16(const void* p) noexcept {
    return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 15U) == 0U;
}
bool aligned_4(const void* p) noexcept {
    return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 3U) == 0U;
}
uint32_t ctas_per_page(uint32_t num_pages) noexcept {
    if (num_pages >= kTargetCtas)
        return 1U;
    const uint32_t want = (kTargetCtas + num_pages - 1U) / num_pages;
    return want > kMaxCtasPerPage ? kMaxCtasPerPage : want;
}
}
cudaError_t gather_kv_pages_256(const SglangOpsDeepSeekKvGatherV1* req, cudaStream_t s) {
    if (req == nullptr)
        return cudaErrorInvalidValue;
    if (req->num_pages == 0U)
        return cudaSuccess;
    if (req->page_capacity == 0U || req->num_pages > kMaxGridPages || !aligned_4(req->d_page_ids) ||
        !aligned_16(req->flat_buf))
        return cudaErrorInvalidValue;
    for (int i = 0; i < SGLANG_OPS_DEEPSEEK_KV_OWNERS; ++i)
        if (!aligned_16(req->global_ptrs[i]) || !aligned_16(req->key_ptrs[i]))
            return cudaErrorInvalidValue;
    const KvGatherPtrs ptrs{
        static_cast<const uint4*>(req->global_ptrs[0]), static_cast<const uint4*>(req->key_ptrs[0]),
        static_cast<const uint4*>(req->global_ptrs[1]), static_cast<const uint4*>(req->key_ptrs[1]),
        static_cast<const uint4*>(req->global_ptrs[2]), static_cast<const uint4*>(req->key_ptrs[2]),
        static_cast<const uint4*>(req->global_ptrs[3]), static_cast<const uint4*>(req->key_ptrs[3]),
    };
    const dim3 grid(req->num_pages, ctas_per_page(req->num_pages));
    gather_kv_pages_256_k<<<grid, kBlockThreads, 0, s>>>(ptrs, req->d_page_ids, req->page_capacity,
                                                         static_cast<uint4*>(req->flat_buf));
    return cudaGetLastError();
}
cudaError_t scatter_kv_pages_256(const SglangOpsDeepSeekKvScatterV1* req, cudaStream_t s) {
    if (req == nullptr)
        return cudaErrorInvalidValue;
    if (req->num_pages == 0U)
        return cudaSuccess;
    if (req->page_capacity == 0U || req->num_pages > kMaxGridPages || !aligned_4(req->d_page_ids) ||
        !aligned_16(req->flat_buf))
        return cudaErrorInvalidValue;
    for (int i = 0; i < SGLANG_OPS_DEEPSEEK_KV_OWNERS; ++i)
        if (!aligned_16(req->global_ptrs[i]) || !aligned_16(req->key_ptrs[i]))
            return cudaErrorInvalidValue;
    const KvScatterPtrs ptrs{
        static_cast<uint4*>(req->global_ptrs[0]), static_cast<uint4*>(req->key_ptrs[0]),
        static_cast<uint4*>(req->global_ptrs[1]), static_cast<uint4*>(req->key_ptrs[1]),
        static_cast<uint4*>(req->global_ptrs[2]), static_cast<uint4*>(req->key_ptrs[2]),
        static_cast<uint4*>(req->global_ptrs[3]), static_cast<uint4*>(req->key_ptrs[3]),
    };
    const dim3 grid(req->num_pages, ctas_per_page(req->num_pages));
    scatter_kv_pages_256_k<<<grid, kBlockThreads, 0, s>>>(ptrs, req->d_page_ids, req->page_capacity,
                                                          static_cast<const uint4*>(req->flat_buf));
    return cudaGetLastError();
}
}
