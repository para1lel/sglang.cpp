#pragma once

#include "sglang/model_qwen_decoder/detail/plugin/model_runtime.h"

#include "sglang/decoder_batch.h"
#include "sglang/runtime/backend/cuda_resources.h"
#include "sglang/runtime/cache/sequence_cache_binding.h"

struct SglangModelBatchSessionV1 {
    SglangModelBatchSessionV1(sglang::model_qwen::Runtime& runtime,
                              const SglangModelBatchOptionsV1& options);

    sglang::model_qwen::Runtime& owner;
    sglang::DecoderBatch batch;
    int lanes;
};

namespace sglang::model_qwen {

DecoderOptions request_options(const SglangModelRequestV1& request,
                               const SglangCapabilityV1& cache);
int backend(void* context, SglangModelBackendV1* out, SglangErrorV1* error);
int device(void* context, int32_t rank, SglangModelDeviceV1* out, SglangErrorV1* error);
int cache_identity(void* context, SglangModelByteSinkV1 sink, void* output, SglangErrorV1* error);
int cache_keys(void* context, SglangModelTokensV1 prompt, SglangStringV1 salt,
               const SglangModelMediaV1* media, const void* model_instance, int32_t world,
               int32_t rank, const SglangCacheKeysV1** result, SglangErrorV1* error);
int ar_counters(void* context, SglangModelArSinkV1 sink, void* output, SglangErrorV1* error);
int advance(SglangModelBatchSessionV1* session, uint64_t mask, const int32_t* priority,
            size_t priority_count, SglangModelStepSinkV1 sink, void* output,
            SglangModelStepStatsV1* stats, SglangErrorV1* error);
int prefix_cache_stats(const SglangModelBatchSessionV1* session, SglangModelCacheStatsV1* out,
                       SglangErrorV1* error);

}
