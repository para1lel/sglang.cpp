#include "sglang/decoder_constraint_cuda.h"
#include "sglang/decoder_sampling.h"
#include "sglang/text/decoder_logprobs.h"

#include <cstdlib>

namespace sglang::decoder {
namespace {

const SglangQwenSamplingV1*& sampling_slot() noexcept {
    static const SglangQwenSamplingV1* bound = nullptr;
    return bound;
}

const SglangQwenSamplingV1& sampling_api() {
    const auto* bound = sampling_slot();
    if (bound == nullptr) {
        std::abort();
    }
    return *bound;
}

}

bool bind_sampling(const SglangCapabilityV1& capability) noexcept {
    const auto* api = static_cast<const SglangQwenSamplingV1*>(capability.api);
    if (api == nullptr || api->struct_size < sizeof(*api)) {
        return false;
    }
    if (api->sampling_workspace_bytes == nullptr || api->sampling_uniform == nullptr ||
        api->sample_bf16 == nullptr || api->sample_logits_rows == nullptr ||
        api->biased_sampling_workspace_bytes == nullptr || api->sample_f32 == nullptr ||
        api->adjust_logits == nullptr || api->repetition_workspace_bytes == nullptr ||
        api->select_repetition_logits == nullptr || api->check_allowed_logit == nullptr ||
        api->generated_logprob_workspace_bytes == nullptr ||
        api->enqueue_generated_logprobs == nullptr || api->enqueue_prompt_logprobs == nullptr ||
        api->mask_constrained_logits == nullptr || api->remap_constrained_token == nullptr ||
        api->gather_constrained_logits == nullptr) {
        return false;
    }
    sampling_slot() = api;
    return true;
}

void unbind_sampling() noexcept {
    sampling_slot() = nullptr;
}

size_t sampling_workspace_bytes() {
    return sampling_api().sampling_workspace_bytes();
}

double sampling_uniform(uint64_t seed, int position) {
    return sampling_api().sampling_uniform(seed, position);
}

cudaError_t sample_logits(const __nv_bfloat16* scores, int vocabulary, int* token,
                          SamplingParameters parameters, int position, void* workspace,
                          cudaStream_t stream) {
    return static_cast<cudaError_t>(sampling_api().sample_bf16(
        scores, vocabulary, token, parameters, position, workspace, stream));
}

cudaError_t sample_logits_rows(const SamplingRow* rows, int count, int vocabulary,
                               void* single_workspace, size_t batch_bytes, void* batch_workspace,
                               cudaStream_t stream) {
    return static_cast<cudaError_t>(sampling_api().sample_logits_rows(
        rows, count, vocabulary, single_workspace, batch_bytes, batch_workspace, stream));
}

size_t biased_sampling_workspace_bytes(int vocabulary) {
    return sampling_api().biased_sampling_workspace_bytes(vocabulary);
}

cudaError_t sample_logits(const float* scores, int vocabulary, int* token,
                          SamplingParameters parameters, int position, void* workspace,
                          size_t workspace_bytes, cudaStream_t stream) {
    return static_cast<cudaError_t>(sampling_api().sample_f32(
        scores, vocabulary, token, parameters, position, workspace, workspace_bytes, stream));
}

cudaError_t adjust_logits(const __nv_bfloat16* source, float* scores, int vocabulary,
                          const DecoderLogitBias* bias, int count, LogitMasks masks,
                          OutputPenalties penalties, int previous_token, cudaStream_t stream) {
    return static_cast<cudaError_t>(sampling_api().adjust_logits(
        source, scores, vocabulary, bias, count, masks, penalties, previous_token, stream));
}

size_t repetition_workspace_bytes(int vocabulary, bool ranked) {
    return sampling_api().repetition_workspace_bytes(vocabulary, ranked);
}

cudaError_t select_repetition_logits(const __nv_bfloat16* source, int vocabulary,
                                     const DecoderLogitBias* bias, int bias_count, LogitMasks masks,
                                     OutputPenalties penalties, int previous_token,
                                     RepetitionSelection selection, void* workspace, size_t bytes,
                                     cudaStream_t stream) {
    return static_cast<cudaError_t>(sampling_api().select_repetition_logits(
        source, vocabulary, bias, bias_count, masks, penalties, previous_token, selection,
        workspace, bytes, stream));
}

cudaError_t check_allowed_logit(const float* scores, int* token, cudaStream_t stream) {
    return static_cast<cudaError_t>(sampling_api().check_allowed_logit(scores, token, stream));
}

size_t generated_logprob_workspace_bytes() {
    return sampling_api().generated_logprob_workspace_bytes();
}

cudaError_t enqueue_generated_logprobs(const __nv_bfloat16* logits, int vocabulary,
                                       const TextLogitCandidate* winner, int top, void* workspace,
                                       GeneratedLogprobReadback* host, cudaStream_t stream,
                                       const float* biased_logits) {
    return static_cast<cudaError_t>(sampling_api().enqueue_generated_logprobs(
        logits, vocabulary, winner, top, workspace, host, stream, biased_logits));
}

cudaError_t enqueue_prompt_logprobs(const __nv_bfloat16* logits, int vocabulary, int token, int top,
                                    void* workspace, GeneratedLogprobReadback* host,
                                    cudaStream_t stream) {
    return static_cast<cudaError_t>(sampling_api().enqueue_prompt_logprobs(
        logits, vocabulary, token, top, workspace, host, stream));
}

cudaError_t mask_constrained_logits(const __nv_bfloat16* source, const uint32_t* mask,
                                    __nv_bfloat16* logits, int count, cudaStream_t stream) {
    return static_cast<cudaError_t>(
        sampling_api().mask_constrained_logits(source, mask, logits, count, stream));
}

cudaError_t remap_constrained_token(const __nv_bfloat16* logits, const int* ids, int count,
                                    int* token, cudaStream_t stream) {
    return static_cast<cudaError_t>(
        sampling_api().remap_constrained_token(logits, ids, count, token, stream));
}

cudaError_t gather_constrained_logits(const __nv_bfloat16* source, const int* ids,
                                      __nv_bfloat16* logits, int count, cudaStream_t stream) {
    return static_cast<cudaError_t>(
        sampling_api().gather_constrained_logits(source, ids, logits, count, stream));
}

}
