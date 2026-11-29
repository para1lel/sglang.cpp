#pragma once

#include "sglang/ops/sm100/gqa_records.h"

#ifndef __cplusplus
typedef struct SglangOpsSm100PrefillV1 SglangOpsSm100PrefillV1;
typedef struct SglangOpsSm100PairedPrefillScratchV1 SglangOpsSm100PairedPrefillScratchV1;
#endif

struct SglangOpsSm100PairedPrefillScratchV1 {
#ifdef __cplusplus
    void* keys = nullptr;
    uint64_t key_bytes = 0;
    void* values = nullptr;
    uint64_t value_bytes = 0;
#else
    void* keys;
    uint64_t key_bytes;
    void* values;
    uint64_t value_bytes;
#endif
};

struct SglangOpsSm100PrefillV1 {
    uint32_t struct_size;
    int32_t (*try_pair_raw_paged_prefill)(const SglangOpsSm100ContextV1* context,
                                          const SglangOpsSm100PagedPrefillSequenceV1* sequences,
                                          void* stream);
    int32_t (*try_batched_paged_prefill)(const SglangOpsSm100ContextV1* context,
                                         const SglangOpsSm100PagedPrefillSequenceV1* sequences,
                                         int32_t count, void* stream);
    int32_t (*try_batched_partial_paged_prefill)(
        const SglangOpsSm100ContextV1* context,
        const SglangOpsSm100PagedPrefillSequenceV1* sequences, int32_t count, void* stream);
    int32_t (*wants_long_serial_staging)(const SglangOpsSm100ContextV1* context, int32_t position,
                                         int32_t rows);
    int32_t (*try_long_serial_staged_paged_prefill)(
        const SglangOpsSm100ContextV1* context,
        const SglangOpsSm100PagedPrefillSequenceV1* sequence, void* stream,
        const SglangOpsSm100PairedPrefillScratchV1* scratch);
    int32_t (*try_resident_staged_paged_prefill)(
        const SglangOpsSm100ContextV1* context,
        const SglangOpsSm100PagedPrefillSequenceV1* sequence, void* stream,
        const SglangOpsSm100PairedPrefillScratchV1* scratch);
    int32_t (*try_batched_staged_paged_prefill)(
        const SglangOpsSm100ContextV1* context,
        const SglangOpsSm100PagedPrefillSequenceV1* sequences, int32_t count, void* stream,
        const SglangOpsSm100PairedPrefillScratchV1* scratch);
    int32_t (*try_long_staged_paged_prefill)(const SglangOpsSm100ContextV1* context,
                                             const SglangOpsSm100PagedPrefillSequenceV1* sequences,
                                             int32_t count, void* stream,
                                             const SglangOpsSm100PairedPrefillScratchV1* scratch);
    int32_t (*tensor_core_multirow_prefill_gqa)(
        const SglangOpsSm100ContextV1* context, const SglangOpsSm100Mxfp8KvCacheV1* cache,
        const SglangOpsSm100Mxfp8PageTableV1* pages, int32_t position, int32_t rows,
        const SglangOpsSm100Bf16* queries, SglangOpsSm100Bf16* output, void* stream,
        const SglangOpsSm100PairedPrefillScratchV1* scratch);
    int32_t (*launch_partial_staged_tmem_prefill)(
        const SglangOpsSm100ContextV1* context,
        const SglangOpsSm100PagedPrefillSequenceV1* sequences, int32_t count, void* stream,
        const SglangOpsSm100PairedPrefillScratchV1* scratch);
    int32_t (*launch_causal_group_staged_tmem_prefill)(
        const SglangOpsSm100ContextV1* context,
        const SglangOpsSm100PagedPrefillSequenceV1* sequence, void* stream,
        const SglangOpsSm100PairedPrefillScratchV1* scratch);
};
