#pragma once

#include "sglang/decoder.h"
#include "sglang/qwen_sampling_api.h"
#include "sglang/text_ops.h"

#include <cstddef>

namespace sglang::decoder {

std::size_t generated_logprob_workspace_bytes();
std::shared_ptr<const DecoderTokenLogprobs>
collect_generated_logprobs(const GeneratedLogprobReadback& row, int top);
cudaError_t enqueue_generated_logprobs(const __nv_bfloat16* logits, int vocabulary,
                                       const TextLogitCandidate* winner, int top, void* workspace,
                                       GeneratedLogprobReadback* host, cudaStream_t stream,
                                       const float* biased_logits = nullptr);
cudaError_t enqueue_prompt_logprobs(const __nv_bfloat16* logits, int vocabulary, int token, int top,
                                    void* workspace, GeneratedLogprobReadback* host,
                                    cudaStream_t stream);

}
