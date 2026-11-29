#include "sglang/runtime/execution/verification_row_copy.h"
#include "sglang/runtime/backend/cuda_resources.h"
#include "sglang/runtime/model/qwen_text_model.h"

namespace sglang::decoder {
namespace {

constexpr auto row_bytes = qwen_text_model.hidden_size * sizeof(__nv_bfloat16);

const SglangCudaRowsV1& row_api() {
    return *cuda_execution_api(current_cuda_execution()).rows;
}

}

cudaError_t gather_verification_embeddings(const __nv_bfloat16* weight, int vocabulary,
                                           const VerificationEmbeddingTokens& tokens,
                                           const VerificationCopyRows& output, int count,
                                           cudaStream_t stream) {
    return static_cast<cudaError_t>(row_api().gather(weight, vocabulary, tokens.id,
                                                     output.destination, count, row_bytes, stream));
}

cudaError_t gather_verification_embeddings(const __nv_bfloat16* weight, const int* device_tokens,
                                           const VerificationCopyRows& output, int count,
                                           cudaStream_t stream) {
    return static_cast<cudaError_t>(row_api().gather_device(
        weight, device_tokens, output.destination, count, row_bytes, stream));
}

cudaError_t scatter_verification_hidden(const __nv_bfloat16* source,
                                        const VerificationCopyRows& output, int count,
                                        cudaStream_t stream) {
    return static_cast<cudaError_t>(
        row_api().scatter(source, output.destination, count, row_bytes, stream));
}

}
