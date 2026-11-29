#include "sglang/model_qwen_sampling/detail/sampling_kernels.h"

#include <cstring>
#include <iterator>

namespace sglang::decoder::sampling_kernels {
namespace {

template <typename... Args> using CudaCall = cudaError_t (*)(Args...);

template <typename> struct ResultAdapter;

template <typename... Args> struct ResultAdapter<int (*)(Args...)> {
    template <CudaCall<Args...> Call> static int run(Args... args) {
        return static_cast<int>(Call(args...));
    }
};

const SglangQwenSamplingV1 api{
    sizeof(api),
    sampling_workspace_bytes,
    sampling_uniform,
    ResultAdapter<decltype(SglangQwenSamplingV1::sample_bf16)>::run<sample_logits>,
    ResultAdapter<decltype(SglangQwenSamplingV1::sample_logits_rows)>::run<sample_logits_rows>,
    biased_sampling_workspace_bytes,
    ResultAdapter<decltype(SglangQwenSamplingV1::sample_f32)>::run<sample_logits>,
    ResultAdapter<decltype(SglangQwenSamplingV1::adjust_logits)>::run<adjust_logits>,
    repetition_workspace_bytes,
    ResultAdapter<decltype(SglangQwenSamplingV1::select_repetition_logits)>::run<
        select_repetition_logits>,
    ResultAdapter<decltype(SglangQwenSamplingV1::check_allowed_logit)>::run<check_allowed_logit>,
    generated_logprob_workspace_bytes,
    ResultAdapter<decltype(SglangQwenSamplingV1::enqueue_generated_logprobs)>::run<
        enqueue_generated_logprobs>,
    ResultAdapter<decltype(SglangQwenSamplingV1::enqueue_prompt_logprobs)>::run<
        enqueue_prompt_logprobs>,
    ResultAdapter<decltype(SglangQwenSamplingV1::mask_constrained_logits)>::run<
        mask_constrained_logits>,
    ResultAdapter<decltype(SglangQwenSamplingV1::remap_constrained_token)>::run<
        remap_constrained_token>,
    ResultAdapter<decltype(SglangQwenSamplingV1::gather_constrained_logits)>::run<
        gather_constrained_logits>,
};

constexpr auto start = [](const SglangHostV1*, const SglangPluginArgsV1*, void** instance,
                          SglangErrorV1*) {
    *instance = nullptr;
    return 0;
};

constexpr auto stop = [](void*, SglangErrorV1*) { return 0; };

constexpr auto capability = [](void*, const char* name, SglangCapabilityV1* result,
                               SglangErrorV1*) {
    if (std::strcmp(name, SGLANG_QWEN_SAMPLING_CAPABILITY) != 0) {
        return -1;
    }
    *result = {&api, nullptr};
    return 0;
};

constexpr SglangCapabilitySpecV1 capabilities[]{
    {SGLANG_QWEN_SAMPLING_CAPABILITY, SGLANG_QWEN_SAMPLING_VERSION},
};

const SglangPluginV1 plugin{
    SGLANG_PLUGIN_ABI_V1,
    sizeof(SglangPluginV1),
    "model-qwen-sampling",
    "1.0.0",
    capabilities,
    std::size(capabilities),
    nullptr,
    0,
    start,
    stop,
    capability,
    nullptr,
    nullptr,
};

}
}

extern "C" [[gnu::visibility("default")]] const SglangPluginV1* sglang_plugin_v1() {
    return &sglang::decoder::sampling_kernels::plugin;
}
