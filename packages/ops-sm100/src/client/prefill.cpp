#include "sglang/ops_sm100/detail/client/binding.h"

#include "sglang/text/prefill_attn_sm100.h"

#include <exception>

namespace sglang::decoder {

std::optional<cudaError_t> try_pair_raw_paged_prefill(const PagedPrefillSequence* sequences,
                                                      cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status =
        api->prefill->try_pair_raw_paged_prefill(ops_sm100::context(), sequences, stream);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

std::optional<cudaError_t> try_batched_paged_prefill(const PagedPrefillSequence* sequences,
                                                     int count, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status =
        api->prefill->try_batched_paged_prefill(ops_sm100::context(), sequences, count, stream);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

std::optional<cudaError_t> try_batched_partial_paged_prefill(const PagedPrefillSequence* sequences,
                                                             int count, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status = api->prefill->try_batched_partial_paged_prefill(ops_sm100::context(),
                                                                        sequences, count, stream);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

bool wants_long_serial_staging(int position, int rows) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        std::terminate();
    }
    return api->prefill->wants_long_serial_staging(ops_sm100::context(), position, rows) != 0;
}

std::optional<cudaError_t>
try_long_serial_staged_paged_prefill(const PagedPrefillSequence& sequence, cudaStream_t stream,
                                     PairedPrefillScratch scratch) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status = api->prefill->try_long_serial_staged_paged_prefill(
        ops_sm100::context(), &sequence, stream, &scratch);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

std::optional<cudaError_t> try_resident_staged_paged_prefill(const PagedPrefillSequence& sequence,
                                                             cudaStream_t stream,
                                                             PairedPrefillScratch scratch) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status = api->prefill->try_resident_staged_paged_prefill(
        ops_sm100::context(), &sequence, stream, &scratch);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

std::optional<cudaError_t> try_batched_staged_paged_prefill(const PagedPrefillSequence* sequences,
                                                            int count, cudaStream_t stream,
                                                            PairedPrefillScratch scratch) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status = api->prefill->try_batched_staged_paged_prefill(
        ops_sm100::context(), sequences, count, stream, &scratch);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

std::optional<cudaError_t> try_long_staged_paged_prefill(const PagedPrefillSequence* sequences,
                                                         int count, cudaStream_t stream,
                                                         PairedPrefillScratch scratch) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status = api->prefill->try_long_staged_paged_prefill(ops_sm100::context(), sequences,
                                                                    count, stream, &scratch);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

cudaError_t tensor_core_multirow_prefill_gqa(Mxfp8KvCache cache, Mxfp8PageTable pages, int position,
                                             int rows, const __nv_bfloat16* queries,
                                             __nv_bfloat16* output, cudaStream_t stream,
                                             PairedPrefillScratch scratch) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->prefill->tensor_core_multirow_prefill_gqa(
        ops_sm100::context(), &cache, &pages, position, rows, queries, output, stream, &scratch));
}

}

namespace sglang {

std::optional<cudaError_t>
launch_partial_staged_tmem_prefill(const decoder::PagedPrefillSequence* sequences, int count,
                                   cudaStream_t stream, decoder::PairedPrefillScratch scratch) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status = api->prefill->launch_partial_staged_tmem_prefill(
        ops_sm100::context(), sequences, count, stream, &scratch);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

std::optional<cudaError_t>
launch_causal_group_staged_tmem_prefill(const decoder::PagedPrefillSequence& sequence,
                                        cudaStream_t stream,
                                        decoder::PairedPrefillScratch scratch) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status = api->prefill->launch_causal_group_staged_tmem_prefill(
        ops_sm100::context(), &sequence, stream, &scratch);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

}

namespace sglang::ops_sm100 {

bool valid_prefill(const SglangOpsSm100PrefillV1* table) {
    return table != nullptr && table->struct_size >= sizeof(*table) &&
           table->try_pair_raw_paged_prefill != nullptr &&
           table->try_batched_paged_prefill != nullptr &&
           table->try_batched_partial_paged_prefill != nullptr &&
           table->wants_long_serial_staging != nullptr &&
           table->try_long_serial_staged_paged_prefill != nullptr &&
           table->try_resident_staged_paged_prefill != nullptr &&
           table->try_batched_staged_paged_prefill != nullptr &&
           table->try_long_staged_paged_prefill != nullptr &&
           table->tensor_core_multirow_prefill_gqa != nullptr &&
           table->launch_partial_staged_tmem_prefill != nullptr &&
           table->launch_causal_group_staged_tmem_prefill != nullptr;
}

}
