#include "model_runtime.h"

#include "model_media.h"
#include "sglang/checkpoint.h"
#include "sglang/decoder_media.h"
#include "sglang/runtime/backend/cuda_resources.h"
#include "sglang/tokenizer/digest.h"

#include <span>

namespace sglang::model_qwen {
namespace {

SglangModelMediaInfoV1 describe(const DecoderMedia& media,
                                std::vector<SglangModelTokensV1>& timestamps) {
    const auto& layout = media.layout;
    timestamps.reserve(layout.video_timestamp_tokens.size());
    for (const auto& time : layout.video_timestamp_tokens) {
        timestamps.push_back({time.data(), time.size()});
    }
    return {
        static_cast<int>(layout.kind),
        layout.temporal_pairs,
        layout.patch_height,
        layout.patch_width,
        timestamps.data(),
        timestamps.size(),
        bytes(media.cache_identity->patches_digest()),
    };
}

}

DecoderMedia
VisionRuntime::encode_part(const SglangModelMediaPartV1& part, int device,
                           const std::shared_ptr<decoder::Allocations>& storage) const {
    auto layout = media_layout(part);
    const VisionGrid grid{layout.temporal_pairs, layout.patch_height, layout.patch_width};
    static_assert(vision_feature_width == decoder_media_feature_width);
    const auto elements = vision_feature_rows(grid) * vision_feature_width;
    auto* features = storage->allocate<__nv_bfloat16>(elements);
    decoder::Allocations work(device);
    work.open_stream(storage);
    auto* pixels = work.allocate<float>(part.patch_count);
    const auto byte_count = part.patch_count * sizeof(float);
    decoder::copy_cuda_async(pixels, part.patches, byte_count, cudaMemcpyHostToDevice,
                             work.stream(), "Upload visual patches");
    encoder_->encode(grid, pixels, part.patch_count, features, elements, work.stream());
    DecoderMedia media{std::move(layout), {storage, features}, elements, {}};
    const std::string_view patch_bytes(reinterpret_cast<const char*>(part.patches), byte_count);
    media.cache_identity.reset(
        new DecoderMediaCacheIdentity(media, tokenizer::sha256(patch_bytes)));
    work.close_stream();
    return media;
}

std::unique_ptr<SglangModelMediaV1> VisionRuntime::encode(const std::filesystem::path& checkpoint,
                                                          int device,
                                                          const SglangModelMediaPartV1* parts,
                                                          size_t count, int (*cancelled)(void*),
                                                          void* cancellation) {
    if ((cancelled != nullptr) && (cancelled(cancellation) != 0)) {
        return {};
    }
    const decoder::DeviceScope selected(device);
    std::call_once(loaded_,
                   [&] { encoder_ = std::make_unique<VisionEncoder>(Checkpoint(checkpoint)); });
    const auto storage = std::make_shared<decoder::Allocations>(device);
    auto media = std::make_shared<std::vector<DecoderMedia>>();
    auto result = std::make_unique<SglangModelMediaV1>();
    media->reserve(count);
    result->info.reserve(count);
    result->timestamps.resize(count);
    for (const auto& part : std::span(parts, count)) {
        if ((cancelled != nullptr) && (cancelled(cancellation) != 0)) {
            return {};
        }
        media->push_back(encode_part(part, device, storage));
        result->info.push_back(describe(media->back(), result->timestamps[result->info.size()]));
    }
    result->items = std::move(media);
    return result;
}

int encode_media(void* context, const SglangModelMediaPartV1* parts, size_t count,
                 int (*cancelled)(void*), void* cancellation, SglangModelMediaV1** out,
                 SglangErrorV1* error) {
    try {
        auto& model = *static_cast<Runtime*>(context);
        const decoder::CudaExecutionScope execution(model.providers.execution);
        *out = model.vision
                   .encode(model.config.serving.checkpoint, model.config.device, parts, count,
                           cancelled, cancellation)
                   .release();
        return ((*out) != nullptr) ? SGLANG_MODEL_OK : SGLANG_MODEL_CANCELLED;
    } catch (...) {
        return runtime_exception(error);
    }
}

}
