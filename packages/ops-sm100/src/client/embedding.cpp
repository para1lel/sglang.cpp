#include "sglang/ops_sm100/detail/client/binding.h"

#include "sglang/decoder_cuda.cuh"
#include "sglang/text_ops.h"

namespace sglang {

cudaError_t text_embedding(const __nv_bfloat16* weight, int vocabulary, int width, int token_id,
                           __nv_bfloat16* output, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->embedding(ops_sm100::context(), weight, vocabulary, width, token_id, output, stream));
}

cudaError_t text_embedding_rows(const __nv_bfloat16* weight, int vocabulary, int width,
                                const int* tokens, int count, __nv_bfloat16* output,
                                cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->embedding_rows(ops_sm100::context(), weight, vocabulary,
                                                        width, tokens, count, output, stream));
}

}

cudaError_t sglang::decoder::decode_embedding(const __nv_bfloat16* weight, int vocabulary,
                                              int width, const TextLogitCandidate* previous,
                                              __nv_bfloat16* output, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->decode_embedding(ops_sm100::context(), weight, vocabulary,
                                                          width, previous, output, stream));
}
