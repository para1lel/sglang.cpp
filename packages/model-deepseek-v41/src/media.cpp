#include "sglang/model_deepseek_v41/detail/media.h"

#include "sglang/api_protocols/detail/deepseek_v41_media.h"
#include "sglang/model_deepseek_v41/detail/runtime.h"
#include "sglang/qwen_model_handles.h"
#include "sglang/tokenizer/digest.h"

#include <openssl/evp.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace sglang::deepseek_v41 {
namespace {

constexpr int32_t image_temporal_pairs = 1;

struct NativeMedia {
    SglangModelMediaV1 handle{};
    const Runtime* instance = nullptr;
    std::vector<std::shared_ptr<const ImageInput>> images;
};

static_assert(std::is_standard_layout_v<NativeMedia>);

const NativeMedia& native_media(const SglangModelMediaV1* handle) {
    return *reinterpret_cast<const NativeMedia*>(handle);
}

size_t count_images(const SglangModelMediaV1* handle) {
    return native_media(handle).images.size();
}

const SglangModelMediaInfoV1* image_info(const SglangModelMediaV1* handle, size_t index) {
    const auto& images = native_media(handle).images;
    return index < images.size() ? &images[index]->info : nullptr;
}

void release_media(SglangModelMediaV1* handle) {
    delete reinterpret_cast<NativeMedia*>(handle);
}

const NativeMedia* checked_media(const void* instance, const SglangModelMediaV1* handle) {
    if (handle == nullptr)
        return nullptr;
    if (handle->release != release_media || native_media(handle).instance != instance)
        throw std::invalid_argument("DeepSeek image receipt belongs to another model");
    return &native_media(handle);
}

void hash_image(ImageInput& image) {
    const std::array dimensions{image.grid.height, image.grid.width, image_temporal_pairs};
    const std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> digest(EVP_MD_CTX_new(),
                                                                         &EVP_MD_CTX_free);
    unsigned int length = 0;
    if (!digest || EVP_DigestInit_ex(digest.get(), EVP_sha256(), nullptr) != 1 ||
        EVP_DigestUpdate(digest.get(), dimensions.data(), sizeof(dimensions)) != 1 ||
        EVP_DigestUpdate(digest.get(), image.patches.data(),
                         image.patches.size() * sizeof(float)) != 1 ||
        EVP_DigestFinal_ex(digest.get(), image.digest.data(), &length) != 1 ||
        length != image.digest.size())
        throw std::runtime_error("Cannot compute DeepSeek image digest");
    const auto digest_bits = std::bit_cast<tokenizer::Sha256Digest>(image.digest);
    image.digest_text = tokenizer::format_sha256(digest_bits);
}

std::shared_ptr<const ImageInput> prepare_image(const SglangModelMediaPartV1& part) {
    constexpr int max_extent = image_max_span_tokens * image_downsample_ratio;
    if (part.kind != SGLANG_MODEL_IMAGE || part.temporal_pairs != image_temporal_pairs ||
        part.video_timestamp_count != 0 || part.patch_height <= 0 ||
        part.patch_height > max_extent || part.patch_width <= 0 || part.patch_width > max_extent)
        throw std::invalid_argument("Invalid DeepSeek image part geometry");
    const auto rows = image_span_tokens(part.patch_height, part.patch_width);
    if (rows == 0 || rows > image_max_span_tokens)
        throw std::invalid_argument("Invalid DeepSeek image span length");
    constexpr size_t patch_elements = size_t{3} * image_patch_edge * image_patch_edge;
    const auto patches_per_image = static_cast<size_t>(part.patch_height) * part.patch_width;
    const auto elements = patches_per_image * patch_elements;
    if (part.patches == nullptr || part.patch_count != elements)
        throw std::invalid_argument("Invalid DeepSeek normalized image patch count");
    const std::span patches(part.patches, part.patch_count);
    if (!std::ranges::all_of(patches, [](float value) { return std::isfinite(value); }))
        throw std::invalid_argument("DeepSeek normalized image patches must be finite");
    auto image = std::make_shared<ImageInput>();
    image->grid = {part.patch_height, part.patch_width};
    image->rows = static_cast<int32_t>(rows);
    image->patches.assign(patches.begin(), patches.end());
    hash_image(*image);
    image->info = {
        SGLANG_MODEL_IMAGE,
        image_temporal_pairs,
        part.patch_height,
        part.patch_width,
        nullptr,
        0,
        bytes(image->digest_text),
    };
    return image;
}

template <typename Visit>
int visit_images(const NativeMedia& media, std::span<const int32_t> tokens, Visit visit) {
    if (tokens.size() > max_positions)
        throw std::invalid_argument("DeepSeek image prompt exceeds the model context");
    auto cursor = tokens.begin();
    for (const auto& image : media.images) {
        cursor = std::find(cursor, tokens.end(), image_token_id);
        if (tokens.end() - cursor < image->rows ||
            !std::all_of(
                cursor, cursor + image->rows,
                [](int32_t token) { return token == image_token_id; }))
            throw std::invalid_argument("DeepSeek image receipt does not match expanded prompt");
        const auto offset = static_cast<int32_t>(cursor - tokens.begin());
        if (const int result = visit(image, offset); result != SGLANG_MODEL_OK)
            return result;
        cursor += image->rows;
    }
    if (std::find(cursor, tokens.end(), image_token_id) != tokens.end())
        throw std::invalid_argument("DeepSeek expanded prompt contains an unbound image span");
    return SGLANG_MODEL_OK;
}

}

int encode_media(void* instance, const SglangModelMediaPartV1* parts, size_t count,
                 int (*cancel)(void*), void* context, SglangModelMediaV1** output,
                 SglangErrorV1* error) {
    if (output == nullptr)
        return set_model_error(error, SGLANG_MODEL_INVALID,
                               "Missing DeepSeek image receipt output");
    *output = nullptr;
    if (count == 0)
        return SGLANG_MODEL_OK;
    if (instance == nullptr || parts == nullptr || count > max_positions / 4)
        return set_model_error(error, SGLANG_MODEL_INVALID, "Invalid DeepSeek image parts");
    try {
        auto media = std::make_unique<NativeMedia>();
        media->handle = {count_images, image_info, release_media};
        media->instance = static_cast<Runtime*>(instance);
        media->images.reserve(count);
        size_t rows = 0;
        for (const auto& part : std::span(parts, count)) {
            if (cancel != nullptr && cancel(context) != 0)
                return set_model_error(error, SGLANG_MODEL_CANCELLED,
                                       "DeepSeek image input cancelled");
            auto image = prepare_image(part);
            rows += image->rows;
            if (rows > max_positions)
                throw std::invalid_argument("DeepSeek images exceed the model context");
            media->images.push_back(std::move(image));
        }
        if (cancel != nullptr && cancel(context) != 0)
            return set_model_error(error, SGLANG_MODEL_CANCELLED, "DeepSeek image input cancelled");
        *output = &media.release()->handle;
        return SGLANG_MODEL_OK;
    } catch (...) {
        return exception_status(error);
    }
}

int media_spans(void* instance, const SglangModelMediaV1* handle, SglangModelTokensV1 tokens,
                SglangModelDepMediaSpanSinkV1 sink, void* context, SglangErrorV1* error) {
    try {
        const auto* media = checked_media(static_cast<Runtime*>(instance), handle);
        if (media == nullptr)
            return SGLANG_MODEL_OK;
        if (sink == nullptr || tokens.data == nullptr || tokens.size == 0)
            throw std::invalid_argument("Missing DeepSeek expanded image prompt or span sink");
        const auto emit = [&](const auto& image, int32_t offset) {
            SglangModelDepMediaSpanV1 span{.offset = offset, .length = image->rows, .digest = {}};
            std::ranges::copy(image->digest, span.digest);
            return sink(context, &span);
        };
        return visit_images(*media, {tokens.data, tokens.size}, emit);
    } catch (...) {
        return exception_status(error);
    }
}

std::vector<RequestImage> request_images(const void* instance, const SglangModelMediaV1* handle,
                                         std::span<const int32_t> tokens) {
    std::vector<RequestImage> images;
    if (const auto* media = checked_media(instance, handle)) {
        images.reserve(media->images.size());
        visit_images(*media, tokens, [&](const auto& image, int32_t offset) {
            images.push_back({image, offset, {}});
            return SGLANG_MODEL_OK;
        });
    }
    return images;
}

}
