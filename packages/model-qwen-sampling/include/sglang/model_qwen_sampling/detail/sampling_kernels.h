#pragma once

#include "sglang/qwen_sampling_api.h"
#include "sglang/text_ops.h"

namespace sglang::decoder::sampling_kernels {

inline constexpr int decoder_max_generated_top_logprobs = SGLANG_QWEN_MAX_TOP_LOGPROBS;

size_t sampling_workspace_bytes();
double sampling_uniform(uint64_t seed, int position);
cudaError_t sample_logits(const __nv_bfloat16* scores, int vocabulary, int* token,
                          SamplingParameters parameters, int position, void* workspace,
                          cudaStream_t stream);
cudaError_t sample_logits_rows(const SamplingRow* rows, int count, int vocabulary,
                               void* single_workspace, size_t batch_bytes, void* batch_workspace,
                               cudaStream_t stream);
size_t biased_sampling_workspace_bytes(int vocabulary);
cudaError_t sample_logits(const float* scores, int vocabulary, int* token,
                          SamplingParameters parameters, int position, void* workspace,
                          size_t workspace_bytes, cudaStream_t stream);
cudaError_t adjust_logits(const __nv_bfloat16* source, float* scores, int vocabulary,
                          const DecoderLogitBias* bias, int count, LogitMasks masks,
                          OutputPenalties penalties, int previous_token, cudaStream_t stream);
size_t repetition_workspace_bytes(int vocabulary, bool ranked);
cudaError_t select_repetition_logits(const __nv_bfloat16* source, int vocabulary,
                                     const DecoderLogitBias* bias, int bias_count, LogitMasks masks,
                                     OutputPenalties penalties, int previous_token,
                                     RepetitionSelection selection, void* workspace, size_t bytes,
                                     cudaStream_t stream);
cudaError_t check_allowed_logit(const float* scores, int* token, cudaStream_t stream);
size_t generated_logprob_workspace_bytes();
cudaError_t enqueue_generated_logprobs(const __nv_bfloat16* logits, int vocabulary,
                                       const TextLogitCandidate* winner, int top, void* workspace,
                                       GeneratedLogprobReadback* host, cudaStream_t stream,
                                       const float* biased_logits);
cudaError_t enqueue_prompt_logprobs(const __nv_bfloat16* logits, int vocabulary, int token, int top,
                                    void* workspace, GeneratedLogprobReadback* host,
                                    cudaStream_t stream);
cudaError_t mask_constrained_logits(const __nv_bfloat16* source, const uint32_t* mask,
                                    __nv_bfloat16* logits, int count, cudaStream_t stream);
cudaError_t remap_constrained_token(const __nv_bfloat16* logits, const int* ids, int count,
                                    int* token, cudaStream_t stream);
cudaError_t gather_constrained_logits(const __nv_bfloat16* source, const int* ids,
                                      __nv_bfloat16* logits, int count, cudaStream_t stream);

}
