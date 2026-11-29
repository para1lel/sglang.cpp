#pragma once

#include "sglang/ops/verify_launch.h"
#include "sglang/decoder_verify.h"
#include "sglang/text/gqa/gqa_decode_long.cuh"

#include <array>
#include <cstdint>

namespace sglang::decoder {

PagedDecodeBuffers paged_gqa_buffers(const Workspace& work);

bool short_split_verify_position(const VerificationRow& row, int split_end);

struct GqaVerifyRowsRange {
    int count;
    int cache_index;
};

bool try_gqa_verify_batch(const GqaLayer& layer, const VerificationRow* rows,
                          GqaVerifyRowsRange range, bool vector_attention, int split_end,
                          cudaStream_t stream, bool short_split = false);

bool try_gqa_verify_short(const GqaLayer& layer, const VerificationRow* rows,
                          GqaVerifyRowsRange range, bool vector_attention, cudaStream_t stream,
                          bool share_kv = false);

using GqaVerifySelection = std::array<bool, max_wide_mtp_rows>;

int plan_gqa_verify_long(const VerificationRow* rows, int count, int cache_index,
                         gqa_decode::LongBatch& read, GqaVerifySelection& selected);

struct GqaVerifyRemainder {
    const void* context;
    void (*attend)(const void*, const GqaVerifySelection&);
};

bool try_gqa_verify_long(const GqaLayer& layer, const VerificationRow* rows, int count,
                         int cache_index, bool vector_attention, int split_end, cudaStream_t stream,
                         GqaVerifyRemainder remainder);

}
