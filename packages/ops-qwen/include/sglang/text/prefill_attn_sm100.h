#pragma once
#include "sglang/mxfp8_gqa.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <optional>
namespace sglang::decoder {
struct PairedPrefillScratch {
    void* keys = nullptr;
    uint64_t key_bytes = 0;
    void* values = nullptr;
    uint64_t value_bytes = 0;
};
inline constexpr int staged_prefill_batch_size = 4, staged_prefill_batch_min_position = 1024,
                     staged_prefill_batch_max_position = 7168,
                     staged_prefill_batch_long_max_position = 130048,
                     staged_serial_min_position = 32768, staged_serial_max_tokens = 131072,
                     staged_serial_min_rows = 1024 - mxfp8_group_size,
                     staged_resident_min_position = 16384, staged_resident_min_rows = 128;
bool wants_long_serial_staging(int pos, int rows);
OptErr try_pair_raw_paged_prefill(const PagedPrefillSequence* seqs, CuSt s);
OptErr try_batched_paged_prefill(const PagedPrefillSequence* seqs, int n, CuSt s);
OptErr try_batched_partial_paged_prefill(const PagedPrefillSequence* seqs, int n, CuSt s);
OptErr try_long_serial_staged_paged_prefill(const PagedPrefillSequence& sq, CuSt s,
                                            PairedPrefillScratch sc);
OptErr try_resident_staged_paged_prefill(const PagedPrefillSequence& sq, CuSt s,
                                         PairedPrefillScratch sc);
OptErr try_batched_staged_paged_prefill(const PagedPrefillSequence* seqs, int n, CuSt s,
                                        PairedPrefillScratch sc);
OptErr try_long_staged_paged_prefill(const PagedPrefillSequence* seqs, int n, CuSt s,
                                     PairedPrefillScratch sc);
CuErr tensor_core_multirow_prefill_gqa(Mxfp8KvCache c, Mxfp8PageTable p, int pos, int rows,
                                       const CuBf16* q, CuBf16* o, CuSt s, PairedPrefillScratch sc);
}
namespace sglang {
OptErr launch_partial_staged_tmem_prefill(const decoder::PagedPrefillSequence* seqs, int n, CuSt s,
                                          decoder::PairedPrefillScratch sc);
OptErr launch_causal_group_staged_tmem_prefill(const decoder::PagedPrefillSequence& sq, CuSt s,
                                               decoder::PairedPrefillScratch sc);
}
