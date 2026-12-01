#include "sglang/ops/deepseek_v41_paged_index.h"
#include "sglang/ops/detail/paged_index_launch.h"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <deep_gemm/impls/sm100_mqa_logits.cuh>
#include <deep_gemm/impls/sm100_sparse_mqa_logits.cuh>
#include <deep_gemm/scheduler/sm100_paged_mqa_logits.cuh>
#include <deep_gemm/scheduler/sm100_sparse_mqa_logits_metadata.cuh>

namespace dg = deep_gemm;
namespace sl = dg::layout::sparse_mqa_logits;
namespace ss = dg::sched::sparse_mqa_logits;

namespace {
constexpr int sms = 148;
constexpr int page_rows = 64;
constexpr int page_bytes = page_rows * 68;
constexpr int dense_shared =
    sizeof(dg::layout::MQALogitsSharedStorage<32, 128, 4, 384, 128, 2, 8, 3, cutlass::float_e2m1_t,
                                              float>);
constexpr int sparse_shared = sizeof(sl::SharedStorage<2, 8, 640, 2, 5, 5, cutlass::float_e2m1_t>);
constexpr int metadata_shared = (sizeof(ss::SharedStorage<2, 2048, 80, 8, 256>) + 127) / 128 * 128;
static_assert(dense_shared == 227840 && sparse_shared == 230912 && metadata_shared == 33408);

struct Address {
    CUdeviceptr data{};
    uint64_t x{};
    uint64_t y{};
    uint32_t bx{};
    uint32_t by{};
    uint64_t stride{};
    CUtensorMapDataType type{};
    CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_NONE;
};

bool encode(CUtensorMap& map, Address a) {
    const cuuint64_t size[] = {a.x, a.y};
    const cuuint32_t box[] = {a.bx, a.by};
    const cuuint64_t stride[] = {a.stride};
    const cuuint32_t step[] = {1, 1};
    return cuTensorMapEncodeTiled(&map, a.type, 2, reinterpret_cast<void*>(a.data), size, stride,
                                  box, step, CU_TENSOR_MAP_INTERLEAVE_NONE, a.swizzle,
                                  CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

struct Maps {
    CUtensorMap q{}, sq{}, k{}, sk{}, w{};
};

bool encode_paged(Maps& out, const uint8_t* q, const uint32_t* sq, const uint8_t* cache,
                  const void* weights, sglang::deepseek_v41::detail::PagedLaunchShape shape,
                  bool sparse) {
    constexpr auto fp4 = CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B;
    constexpr auto i32 = CU_TENSOR_MAP_DATA_TYPE_INT32;
    constexpr auto swizzle = CU_TENSOR_MAP_SWIZZLE_64B;
    const unsigned m = sparse ? 2 : 4;
    const auto weight_type =
        sparse ? CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 : CU_TENSOR_MAP_DATA_TYPE_FLOAT32;
    const auto rows = shape.rows;
    if (!encode(out.q,
                {
                    reinterpret_cast<CUdeviceptr>(q),
                    128,
                    32ULL * rows,
                    128,
                    32 * m,
                    64,
                    fp4,
                    swizzle,
                }) ||
        !encode(out.sq, {reinterpret_cast<CUdeviceptr>(sq), 32, rows, 32, m, 128, i32}) ||
        !encode(out.w, {
                           reinterpret_cast<CUdeviceptr>(weights),
                           32,
                           rows,
                           32,
                           m,
                           sparse ? 64U : 128U,
                           weight_type,
                       }))
        return false;
    if (sparse)
        return true;
    const cuuint64_t extent[] = {128, page_rows, shape.pages};
    const cuuint64_t strides[] = {64, page_bytes};
    const cuuint32_t box[] = {128, page_rows, 1};
    const cuuint32_t step[] = {1, 1, 1};
    const auto base = reinterpret_cast<CUdeviceptr>(cache);
    return cuTensorMapEncodeTiled(&out.k, fp4, 3, reinterpret_cast<void*>(base), extent, strides,
                                  box, step, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
                                  CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS &&
           encode(out.sk, {
                              base + (64ULL * page_rows),
                              page_rows,
                              shape.pages,
                              page_rows,
                              1,
                              page_bytes,
                              i32,
                          });
}

constexpr auto paged = dg::sm100_paged_mqa_logits<32, 128, page_rows, 4, 128, 2, 8, 3, 384, 8, 128,
                                                  384, cutlass::float_e2m1_t, float, float>;
constexpr auto paged_metadata = dg::sched::sm100_paged_mqa_logits_metadata<384, sms, 4, 256>;
constexpr auto sparse_paged =
    dg::sm100_paged_sparse_mqa_logits<32, page_rows, 8, 2, 5, 5, 5, sms, 2, true>;
constexpr auto sparse_paged_metadata =
    ss::sm100_sparse_mqa_logits_metadata<true, false, 2, 640, 8, 2048, page_rows, 8, sms, 256,
                                         true>;
}

cudaError_t sglang::deepseek_v41::paged_index_initialize() {
    const auto status =
        cudaFuncSetAttribute(paged, cudaFuncAttributeMaxDynamicSharedMemorySize, dense_shared);
    return status == cudaSuccess
               ? cudaFuncSetAttribute(sparse_paged, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      sparse_shared)
               : status;
}

namespace sglang::deepseek_v41::detail {

size_t aot_sparse_metadata_bytes(unsigned rows) {
    const auto splits = ((rows + 1) / 2) * (((2 * 2048) + 79) / 80);
    const auto entries = ((splits + sms - 1) / sms) * sms;
    return sizeof(sl::MetadataHeader) + (splits * sizeof(sl::KVSplit<80>)) +
           (entries * sizeof(sl::ScheduleEntry));
}

size_t aot_sparse_work_bytes(unsigned rows) {
    return sizeof(ss::WorkspaceState) + (rows * sizeof(ss::QBlockInfo));
}

size_t aot_paged_schedule_bytes() {
    return (size_t{sms} + 1) * 2 * sizeof(uint32_t);
}

cudaError_t aot_paged(const uint8_t* q, const uint32_t* sq, const uint8_t* k, const float* weights,
                      const uint32_t* end, const uint32_t* pages, const uint32_t* lanes,
                      uint32_t* schedule, float* logits, PagedLaunchShape shape,
                      cudaStream_t stream) {
    Maps t;
    if (!encode_paged(t, q, sq, k, weights, shape, false))
        return cudaErrorInvalidValue;
    const auto rows = shape.rows;
    paged_metadata<<<1, 256, ((2 * rows) + 9) * sizeof(uint32_t), stream>>>(rows, end, lanes,
                                                                            schedule);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess)
        return error;
    paged<<<sms, 512, dense_shared, stream>>>(rows, shape.score_stride, 0, end, logits, pages,
                                              lanes, schedule, t.q, t.sq, t.k, t.sk, t.w);
    return cudaGetLastError();
}

cudaError_t aot_sparse_paged(const uint8_t* q, const uint32_t* sq, const uint8_t* k,
                             const __nv_bfloat16* weights, const uint32_t* end,
                             const uint32_t* pages, const uint32_t* lanes, const uint32_t* blocks,
                             __nv_bfloat16* logits, uint8_t* metadata, uint8_t* workspace,
                             PagedLaunchShape shape, cudaStream_t stream) {
    Maps t;
    if (!encode_paged(t, q, sq, k, weights, shape, true))
        return cudaErrorInvalidValue;
    auto error = cudaMemsetAsync(workspace, 0, sizeof(ss::WorkspaceState), stream);
    if (error != cudaSuccess)
        return error;
    sparse_paged_metadata<<<shape.rows, 256, metadata_shared, stream>>>(
        shape.rows, 0, nullptr, nullptr, end, pages, shape.pages, lanes, blocks, metadata,
        workspace);
    error = cudaGetLastError();
    if (error != cudaSuccess)
        return error;
    sparse_paged<<<sms, sl::get_num_threads(5), sparse_shared, stream>>>(
        shape.score_stride, page_bytes, logits, k, metadata, t.q, t.sq, t.w);
    return cudaGetLastError();
}

}
