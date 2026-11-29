#include "sglang/model_qwen_decoder/detail/plugin/model_runtime.h"

#include "sglang/model_qwen_decoder/detail/plugin/decoded_media.h"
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

size_t count(const SglangModelMediaV1* media) {
    return reinterpret_cast<const DecodedMedia*>(media)->metadata.size();
}

const SglangModelMediaInfoV1* info(const SglangModelMediaV1* media, size_t index) {
    const auto& entries = reinterpret_cast<const DecodedMedia*>(media)->metadata;
    return index < entries.size() ? &entries[index] : nullptr;
}

void release(SglangModelMediaV1* media) {
    const std::unique_ptr<DecodedMedia> owner(reinterpret_cast<DecodedMedia*>(media));
}

void check_vision(int result, const SglangErrorV1& error) {
    if (result == SGLANG_MODEL_LENGTH) {
        throw std::length_error(error.message);
    }
    if (result == SGLANG_MODEL_INVALID) {
        throw std::invalid_argument(error.message);
    }
    if (result != SGLANG_MODEL_OK) {
        throw std::runtime_error(error.message);
    }
}

}

DecodedMedia::DecodedMedia() : handle{count, info, release} {
}

VisionRuntime::VisionRuntime(const SglangCapabilityV1& capability)
    : api_(*static_cast<const SglangQwenVisionV1*>(capability.api)), context_(capability.context) {
}

int VisionRuntime::close(SglangErrorV1* error) {
    if (encoder_ == nullptr) {
        return SGLANG_MODEL_OK;
    }
    const int result = api_.destroy(encoder_, error);
    if (result == SGLANG_MODEL_OK) {
        encoder_ = nullptr;
    }
    return result;
}

DecoderMedia
VisionRuntime::encode_part(const SglangModelMediaPartV1& part, int device,
                           const std::shared_ptr<decoder::Allocations>& storage) const {
    auto layout = media_layout(part);
    const SglangQwenVisionGridV1 grid{
        layout.temporal_pairs,
        layout.patch_height,
        layout.patch_width,
    };
    static_assert(SGLANG_QWEN_VISION_FEATURE_WIDTH == decoder_media_feature_width);
    size_t rows = 0;
    SglangErrorV1 error{};
    check_vision(api_.feature_rows(grid, &rows, &error), error);
    const auto elements = rows * decoder_media_feature_width;
    auto* features = storage->allocate<__nv_bfloat16>(elements);
    decoder::Allocations work(device);
    work.open_stream(storage);
    auto* pixels = work.allocate<float>(part.patch_count);
    const auto byte_count = part.patch_count * sizeof(float);
    decoder::copy_cuda_async(pixels, part.patches, byte_count, cudaMemcpyHostToDevice,
                             work.stream(), "Upload visual patches");
    check_vision(api_.encode(encoder_, grid, pixels, part.patch_count, features, elements,
                             work.stream(), &error),
                 error);
    DecoderMedia media{std::move(layout), {storage, features}, elements, {}};
    const std::string_view patch_bytes(reinterpret_cast<const char*>(part.patches), byte_count);
    media.cache_identity.reset(
        new DecoderMediaCacheIdentity(media, tokenizer::sha256(patch_bytes)));
    work.close_stream();
    return media;
}

SglangModelMediaV1* VisionRuntime::encode(const std::filesystem::path& checkpoint, int device,
                                          const SglangModelMediaPartV1* parts, size_t count,
                                          int (*cancelled)(void*), void* cancellation) {
    if ((cancelled != nullptr) && (cancelled(cancellation) != 0)) {
        return nullptr;
    }
    const decoder::DeviceScope selected(device);
    std::call_once(loaded_, [&] {
        SglangErrorV1 error{};
        check_vision(api_.create(context_, device, bytes(checkpoint.native()), &encoder_, &error),
                     error);
    });
    const auto storage = std::make_shared<decoder::Allocations>(device);
    auto result = std::make_unique<DecodedMedia>();
    result->items.reserve(count);
    result->metadata.reserve(count);
    result->timestamps.resize(count);
    for (const auto& part : std::span(parts, count)) {
        if ((cancelled != nullptr) && (cancelled(cancellation) != 0)) {
            return nullptr;
        }
        result->items.push_back(encode_part(part, device, storage));
        result->metadata.push_back(
            describe(result->items.back(), result->timestamps[result->metadata.size()]));
    }
    return &result.release()->handle;
}

int encode_media(void* context, const SglangModelMediaPartV1* parts, size_t count,
                 int (*cancelled)(void*), void* cancellation, SglangModelMediaV1** out,
                 SglangErrorV1* error) {
    try {
        auto& model = *static_cast<Runtime*>(context);
        const decoder::CudaExecutionScope execution(model.providers.execution);
        *out = model.vision.encode(model.config.checkpoint, model.config.device, parts, count,
                                   cancelled, cancellation);
        return *out != nullptr ? SGLANG_MODEL_OK : SGLANG_MODEL_CANCELLED;
    } catch (...) {
        return runtime_exception(error);
    }
}

}
