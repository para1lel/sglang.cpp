#include "sglang/server/vision_completion.h"

namespace sglang::server {
namespace {

DecoderResult cancelled_result() {
    DecoderResult result;
    result.finish_reason = DecoderFinishReason::cancelled;
    return result;
}

struct Cancellation {
    const std::function<bool()>* callback;
};

int cancelled_callback(void* context) noexcept {
    try {
        const auto* callback = static_cast<Cancellation*>(context)->callback;
        return *callback && (*callback)() ? 1 : 0;
    } catch (...) {
        return 1;
    }
}

}

VisionCompletion::VisionCompletion(const Tokenizer& model) : model_(&model) {
}

ModelMedia VisionCompletion::encode(const MediaPrompt& prompt, const DecoderCallbacks& callbacks) {
    const MediaViews views(prompt.parts);
    const auto& parts = views.parts();
    SglangModelMediaV1* media = nullptr;
    SglangErrorV1 error{};
    Cancellation cancellation{&callbacks.is_cancelled};
    const int status =
        model_->api().encode_media(model_->context(), parts.data(), parts.size(),
                                   cancelled_callback, &cancellation, &media, &error);
    ModelMedia result =
        media == nullptr ? ModelMedia{} : ModelMedia(media, model_->api().media_release);
    if (status == SGLANG_MODEL_CANCELLED) {
        return {};
    }
    model_status(status, error);
    if (!result) {
        throw std::runtime_error("Model returned no encoded media receipt");
    }
    return result;
}

DecoderResult
VisionCompletion::generate(const BatchService& service, int slot, const MediaPrompt& prompt,
                           const std::vector<int>& expanded_ids, const DecoderOptions& options,
                           const DecoderCallbacks& callbacks, const ModelConstraint& constraint,
                           int data_parallel_rank) {
    if (options.max_new_tokens == 0) {
        return callbacks.is_cancelled && callbacks.is_cancelled() ? cancelled_result()
                                                                  : DecoderResult{};
    }
    const auto media = encode(prompt, callbacks);
    const auto& ids = view(model_->profile().tool_call_parser) == "deepseek_v41"
                          ? expanded_ids
                          : prompt.template_ids;
    return media ? service.generate(slot, ids, options, callbacks, media, prompt.expanded_tokens,
                                    nullptr, constraint, {}, data_parallel_rank)
                 : cancelled_result();
}
}
