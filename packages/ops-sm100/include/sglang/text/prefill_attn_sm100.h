#pragma once

#include "sglang/mxfp8_gqa.h"
#include "sglang/ops/sm100/prefill.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <optional>

namespace sglang::decoder {

using PairedPrefillScratch = SglangOpsSm100PairedPrefillScratchV1;

std::optional<cudaError_t> try_pair_raw_paged_prefill(const PagedPrefillSequence* sequences,
                                                      cudaStream_t stream);

std::optional<cudaError_t> try_batched_paged_prefill(const PagedPrefillSequence* sequences,
                                                     int count, cudaStream_t stream);

std::optional<cudaError_t> try_batched_partial_paged_prefill(const PagedPrefillSequence* sequences,
                                                             int count, cudaStream_t stream);

inline constexpr int staged_prefill_batch_size = 4;
inline constexpr int staged_prefill_batch_min_position = 1024;
inline constexpr int staged_prefill_batch_max_position = 7168;
inline constexpr int staged_prefill_batch_long_max_position = 130048;
inline constexpr int staged_serial_min_position = 32768;
inline constexpr int staged_serial_max_tokens = 131072;
inline constexpr int staged_serial_min_rows = 1024 - mxfp8_group_size;
inline constexpr int staged_resident_min_position = 16384;
inline constexpr int staged_resident_min_rows = 128;

bool wants_long_serial_staging(int position, int rows);

std::optional<cudaError_t>
try_long_serial_staged_paged_prefill(const PagedPrefillSequence& sequence, cudaStream_t stream,
                                     PairedPrefillScratch scratch);

std::optional<cudaError_t> try_resident_staged_paged_prefill(const PagedPrefillSequence& sequence,
                                                             cudaStream_t stream,
                                                             PairedPrefillScratch scratch);

std::optional<cudaError_t> try_batched_staged_paged_prefill(const PagedPrefillSequence* sequences,
                                                            int count, cudaStream_t stream,
                                                            PairedPrefillScratch scratch);

std::optional<cudaError_t> try_long_staged_paged_prefill(const PagedPrefillSequence* sequences,
                                                         int count, cudaStream_t stream,
                                                         PairedPrefillScratch scratch);

cudaError_t tensor_core_multirow_prefill_gqa(Mxfp8KvCache cache, Mxfp8PageTable pages, int position,
                                             int rows, const __nv_bfloat16* queries,
                                             __nv_bfloat16* output, cudaStream_t stream,
                                             PairedPrefillScratch scratch);

}

namespace sglang {

std::optional<cudaError_t>
launch_partial_staged_tmem_prefill(const decoder::PagedPrefillSequence* sequences, int count,
                                   cudaStream_t stream, decoder::PairedPrefillScratch scratch);
std::optional<cudaError_t>
launch_causal_group_staged_tmem_prefill(const decoder::PagedPrefillSequence& sequence,
                                        cudaStream_t stream, decoder::PairedPrefillScratch scratch);

}
