#include "sglang/ops_sm100_attention/detail/api/tables.h"

#include "sglang/text/prefill_attn_sm100.h"

namespace sglang::decoder {
namespace {

int32_t submit_try_pair_raw_paged_prefill([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                          const SglangOpsSm100PagedPrefillSequenceV1* sequences,
                                          void* stream) {
    const auto result = try_pair_raw_paged_prefill(sequences, static_cast<cudaStream_t>(stream));
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

int32_t submit_try_batched_paged_prefill([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                         const SglangOpsSm100PagedPrefillSequenceV1* sequences,
                                         int32_t count, void* stream) {
    const auto result =
        try_batched_paged_prefill(sequences, count, static_cast<cudaStream_t>(stream));
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

int32_t
submit_try_batched_partial_paged_prefill([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                         const SglangOpsSm100PagedPrefillSequenceV1* sequences,
                                         int32_t count, void* stream) {
    const auto result =
        try_batched_partial_paged_prefill(sequences, count, static_cast<cudaStream_t>(stream));
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

int32_t submit_wants_long_serial_staging([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                         int32_t position, int32_t rows) {
    return static_cast<int32_t>(wants_long_serial_staging(position, rows));
}

int32_t
submit_try_long_serial_staged_paged_prefill([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                            const SglangOpsSm100PagedPrefillSequenceV1* sequence,
                                            void* stream,
                                            const SglangOpsSm100PairedPrefillScratchV1* scratch) {
    const auto result = try_long_serial_staged_paged_prefill(
        *sequence, static_cast<cudaStream_t>(stream), *scratch);
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

int32_t
submit_try_resident_staged_paged_prefill([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                         const SglangOpsSm100PagedPrefillSequenceV1* sequence,
                                         void* stream,
                                         const SglangOpsSm100PairedPrefillScratchV1* scratch) {
    const auto result =
        try_resident_staged_paged_prefill(*sequence, static_cast<cudaStream_t>(stream), *scratch);
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

int32_t
submit_try_batched_staged_paged_prefill([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                        const SglangOpsSm100PagedPrefillSequenceV1* sequences,
                                        int32_t count, void* stream,
                                        const SglangOpsSm100PairedPrefillScratchV1* scratch) {
    const auto result = try_batched_staged_paged_prefill(
        sequences, count, static_cast<cudaStream_t>(stream), *scratch);
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

int32_t
submit_try_long_staged_paged_prefill([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                     const SglangOpsSm100PagedPrefillSequenceV1* sequences,
                                     int32_t count, void* stream,
                                     const SglangOpsSm100PairedPrefillScratchV1* scratch) {
    const auto result = try_long_staged_paged_prefill(sequences, count,
                                                      static_cast<cudaStream_t>(stream), *scratch);
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

int32_t submit_tensor_core_multirow_prefill_gqa(
    [[maybe_unused]] const SglangOpsSm100ContextV1* context,
    const SglangOpsSm100Mxfp8KvCacheV1* cache, const SglangOpsSm100Mxfp8PageTableV1* pages,
    int32_t position, int32_t rows, const __nv_bfloat16* queries, __nv_bfloat16* output,
    void* stream, const SglangOpsSm100PairedPrefillScratchV1* scratch) {
    return tensor_core_multirow_prefill_gqa(*cache, *pages, position, rows, queries, output,
                                            static_cast<cudaStream_t>(stream), *scratch);
}

}
}

namespace sglang::ops_sm100_attention {

namespace {

int32_t
submit_launch_partial_staged_tmem_prefill([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                          const SglangOpsSm100PagedPrefillSequenceV1* sequences,
                                          int32_t count, void* stream,
                                          const SglangOpsSm100PairedPrefillScratchV1* scratch) {
    const auto status = launch_partial_staged_tmem_prefill(
        sequences, count, static_cast<cudaStream_t>(stream), *scratch);
    return status ? static_cast<int32_t>(*status) : SGLANG_OPS_SM100_UNSUPPORTED;
}

int32_t submit_launch_causal_group_staged_tmem_prefill(
    [[maybe_unused]] const SglangOpsSm100ContextV1* context,
    const SglangOpsSm100PagedPrefillSequenceV1* sequence, void* stream,
    const SglangOpsSm100PairedPrefillScratchV1* scratch) {
    const auto status = launch_causal_group_staged_tmem_prefill(
        *sequence, static_cast<cudaStream_t>(stream), *scratch);
    return status ? static_cast<int32_t>(*status) : SGLANG_OPS_SM100_UNSUPPORTED;
}

}

constinit const SglangOpsSm100PrefillV1 prefill_table{
    .struct_size = sizeof(SglangOpsSm100PrefillV1),
    .try_pair_raw_paged_prefill = sglang::decoder::submit_try_pair_raw_paged_prefill,
    .try_batched_paged_prefill = sglang::decoder::submit_try_batched_paged_prefill,
    .try_batched_partial_paged_prefill = sglang::decoder::submit_try_batched_partial_paged_prefill,
    .wants_long_serial_staging = sglang::decoder::submit_wants_long_serial_staging,
    .try_long_serial_staged_paged_prefill =
        sglang::decoder::submit_try_long_serial_staged_paged_prefill,
    .try_resident_staged_paged_prefill = sglang::decoder::submit_try_resident_staged_paged_prefill,
    .try_batched_staged_paged_prefill = sglang::decoder::submit_try_batched_staged_paged_prefill,
    .try_long_staged_paged_prefill = sglang::decoder::submit_try_long_staged_paged_prefill,
    .tensor_core_multirow_prefill_gqa = sglang::decoder::submit_tensor_core_multirow_prefill_gqa,
    .launch_partial_staged_tmem_prefill = submit_launch_partial_staged_tmem_prefill,
    .launch_causal_group_staged_tmem_prefill = submit_launch_causal_group_staged_tmem_prefill,
};

}
