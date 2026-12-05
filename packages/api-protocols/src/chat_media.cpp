#include "sglang/server/chat_media.h"

#include "sglang/api_protocols/detail/deepseek_v41_media.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>

#include <openssl/evp.h>

namespace sglang::server {
namespace {

using json::get;
using json::OrderedObject;
using json::Value;

constexpr std::string_view rgb_url = "data:application/x-sglang-rgb8;base64,";
[[maybe_unused]] constexpr std::string_view png_url = "data:image/png;base64,";
[[maybe_unused]] constexpr std::string_view jpeg_url = "data:image/jpeg;base64,";
[[maybe_unused]] constexpr std::string_view jpg_url = "data:image/jpg;base64,";
[[maybe_unused]] constexpr std::string_view mp4_url = "data:video/mp4;base64,";
constexpr std::size_t max_decoded_image_bytes = 192 * std::size_t{1024} * 1024;
constexpr std::size_t max_prepared_image_bytes = 192 * std::size_t{1024} * 1024;
constexpr std::size_t max_media = 4;
constexpr int max_source_frames = 1'000'000'000;
constexpr int max_grid_patches = 16384;
constexpr int max_frame_patches = 4096;
constexpr int resize_alignment = 32;

bool deepseek_model(const Tokenizer& tokenizer) {
    return view(tokenizer.profile().tool_call_parser) == "deepseek_v41";
}

ImageDecodeLimits image_limits(bool deepseek) {
    return deepseek ? ImageDecodeLimits{
                          1,
                          deepseek_v41::image_max_source_dimension,
                          deepseek_v41::image_max_source_pixels,
                          true,
                      }
                    : ImageDecodeLimits{};
}
constexpr int patch_edge = 16;

const OrderedObject* object(const OrderedObject& parent, std::string_view key) {
    const auto* value = get(parent, key);
    return (value != nullptr) ? value->ordered_object() : nullptr;
}

const json::Array* array(const OrderedObject& parent, std::string_view key) {
    const auto* value = get(parent, key);
    return (value != nullptr) ? value->array() : nullptr;
}

std::optional<std::string_view> string(const OrderedObject& parent, std::string_view key) {
    const auto* value = get(parent, key);
    return (value != nullptr) ? value->string() : std::nullopt;
}

int integer(const OrderedObject& parent, std::string_view key, int minimum, int maximum) {
    const auto* value = get(parent, key);
    const auto number = (value != nullptr) ? value->unsigned_integer() : std::nullopt;
    if (!number || *number < static_cast<std::uint64_t>(minimum) ||
        *number > static_cast<std::uint64_t>(maximum)) {
        throw std::invalid_argument("Missing or out-of-range decoded media field: " +
                                    std::string(key));
    }
    return static_cast<int>(*number);
}

VideoMetadata parse_video(const OrderedObject& payload) {
    VideoMetadata video;
    video.source_frame_count = integer(payload, "source_frame_count", 2, max_source_frames);
    const auto* fps = get(payload, "source_fps");
    video.source_fps = (fps != nullptr) ? fps->number().value_or(0) : 0;
    if (!std::isfinite(video.source_fps) || video.source_fps < 0.001 ||
        video.source_fps > 1'000'000) {
        throw std::invalid_argument("source_fps must be finite and in [0.001, 1000000]");
    }
    const auto* indices = array(payload, "frame_indices");
    if ((indices == nullptr) || indices->size() < 2 || indices->size() > max_selected_frames) {
        throw std::invalid_argument("Expected 2 to 32 selected video frame indices");
    }
    for (const auto& index : *indices) {
        const auto number = index.unsigned_integer();
        if (!number || *number >= static_cast<std::uint64_t>(video.source_frame_count) ||
            (!video.frame_indices.empty() &&
             *number < static_cast<std::uint64_t>(video.frame_indices.back()))) {
            throw std::invalid_argument("Frame indices must be nondecreasing source ordinals");
        }
        video.frame_indices.push_back(static_cast<int>(*number));
    }
    return video;
}

std::size_t frame_count(const MediaPart& part) {
    return part.kind == SGLANG_MODEL_IMAGE ? 1 : part.video.frame_indices.size();
}

std::size_t rgb_bytes(const MediaPart& part) {
    return frame_count(part) * part.height * part.width * 3;
}

int bound_grid(const MediaPart& part) {
    int height = part.height;
    int width = part.width;
    const auto frames = frame_count(part);
    const bool image = part.kind == SGLANG_MODEL_IMAGE;
    if (!image && std::min(height, width) < resize_alignment) {
        const double scale = static_cast<double>(resize_alignment) / std::min(height, width);
        height = static_cast<int>(height * scale);
        width = static_cast<int>(width * scale);
    }
    const double min_pixels = image ? 65536 : 4096;
    const auto source_pixels = static_cast<double>(frames * height * width);
    const double scale = std::max(1.0, std::sqrt(min_pixels / source_pixels));
    const auto patch_axis = [scale](int extent) {
        return static_cast<int>(std::ceil(extent * scale / resize_alignment)) *
               (resize_alignment / patch_edge);
    };
    const int frame_patches = patch_axis(height) * patch_axis(width);
    if (frame_patches > max_frame_patches) {
        throw std::invalid_argument("Decoded media exceeds the per-frame vision patch budget");
    }
    return frame_patches * static_cast<int>((frames + 1) / 2);
}

constexpr auto base64_digits = [] {
    constexpr std::string_view alphabet =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::array<std::int8_t, 256> digits{};
    digits.fill(-1);
    for (std::size_t index = 0; index < alphabet.size(); ++index) {
        digits[static_cast<unsigned char>(alphabet[index])] = static_cast<std::int8_t>(index);
    }
    return digits;
}();

bool has_base64_alphabet(std::string_view encoded) {
    return std::all_of(encoded.begin(), encoded.end(),
                       [](unsigned char digit) { return base64_digits[digit] >= 0; });
}

void validate_base64(std::string_view encoded, std::size_t bytes) {
    if (encoded.size() != bytes / 3 * 4) {
        throw std::invalid_argument("Decoded RGB8 byte count disagrees with media dimensions");
    }
    if (!has_base64_alphabet(encoded)) {
        throw std::invalid_argument("Expected canonical base64 RGB8");
    }
}

std::vector<std::uint8_t> decode_base64(std::string_view encoded, const char* error) {
    if (encoded.empty()) {
        return {};
    }
    if (encoded.size() > std::numeric_limits<int>::max()) {
        throw std::invalid_argument(error);
    }
    std::vector<std::uint8_t> bytes(encoded.size() / 4 * 3);
    const int decoded =
        EVP_DecodeBlock(bytes.data(), reinterpret_cast<const unsigned char*>(encoded.data()),
                        static_cast<int>(encoded.size()));
    if (decoded < 0 || static_cast<std::size_t>(decoded) != bytes.size()) {
        throw std::invalid_argument(error);
    }
    return bytes;
}

std::vector<std::uint8_t> decode_rgb(const MediaPart& part) {
    return decode_base64(part.encoded, "Expected canonical base64 RGB8");
}

#if defined(SGLANG_IMAGE_PNG) || defined(SGLANG_IMAGE_JPEG) || defined(SGLANG_VIDEO_MP4)
std::vector<std::uint8_t> decode_compressed_base64(std::string_view encoded, bool deepseek) {
    const auto limit = (deepseek ? 16 : 2) * std::size_t{1024} * 1024;
    if (encoded.empty() || encoded.size() > limit || encoded.size() % 4 != 0) {
        throw std::invalid_argument("Invalid compressed media base64 length");
    }
    constexpr const char* error = "Expected canonical base64 compressed media";
    const std::size_t padding =
        encoded.back() == '=' ? 1 + static_cast<std::size_t>(encoded[encoded.size() - 2] == '=')
                              : 0;
    const auto payload = encoded.substr(0, encoded.size() - padding);
    const auto tail = static_cast<unsigned char>(payload.back());
    if ((padding != 0 &&
         (static_cast<unsigned>(base64_digits[tail]) & (padding == 2 ? 15U : 3U)) != 0) ||
        !has_base64_alphabet(payload)) {
        throw std::invalid_argument(error);
    }
    auto bytes = decode_base64(encoded, error);
    bytes.resize(bytes.size() - padding);
    return bytes;
}
#endif

#ifdef SGLANG_VIDEO_MP4

int selected_video_frames(const OrderedObject& chat) {
    if (const auto* processor = get(chat, "mm_processor_kwargs")) {
        const auto* fields = processor->ordered_object();
        const auto* sample = (fields != nullptr) ? get(*fields, "do_sample_frames") : nullptr;
        if ((sample == nullptr) || fields->size() != 1 || sample->boolean() != false) {
            throw std::invalid_argument("Inline MP4 supports only do_sample_frames=false");
        }
    }
    if (const auto* io = get(chat, "media_io_kwargs")) {
        const auto* fields = io->ordered_object();
        const auto* video = (fields != nullptr) ? object(*fields, "video") : nullptr;
        if ((video == nullptr) || fields->size() != 1 || video->size() != 3 ||
            string(*video, "video_backend") != "opencv" || string(*video, "backend") != "opencv") {
            throw std::invalid_argument("Unsupported inline MP4 sampling options");
        }
        return integer(*video, "num_frames", 2, max_selected_frames);
    }
    return 4;
}
#endif

std::optional<DecodedMedia> decode_inline([[maybe_unused]] std::string_view url,
                                          [[maybe_unused]] bool image,
                                          [[maybe_unused]] bool deepseek,
                                          [[maybe_unused]] const OrderedObject& chat) {
#ifdef SGLANG_IMAGE_PNG
    if (image && url.starts_with(png_url)) {
        return decode_png(decode_compressed_base64(url.substr(png_url.size()), deepseek),
                          image_limits(deepseek));
    }
#endif
#ifdef SGLANG_IMAGE_JPEG
    if (image && deepseek && (url.starts_with(jpeg_url) || url.starts_with(jpg_url))) {
        const auto prefix = url.starts_with(jpeg_url) ? jpeg_url : jpg_url;
        return decode_jpeg(decode_compressed_base64(url.substr(prefix.size()), true),
                           image_limits(true));
    }
#endif
#ifdef SGLANG_VIDEO_MP4
    if (!image && !deepseek && url.starts_with(mp4_url)) {
        return decode_mp4(decode_compressed_base64(url.substr(mp4_url.size()), false),
                          selected_video_frames(chat));
    }
#endif
    return std::nullopt;
}

MediaPart parse_part(const OrderedObject& part, std::string_view type, const OrderedObject& chat,
                     bool deepseek) {
    const bool image = type == "image_url";
    if (deepseek && !image) {
        throw std::invalid_argument("DeepSeek-V4.1 accepts inline images for visual input");
    }
    const auto kind = image ? SGLANG_MODEL_IMAGE : SGLANG_MODEL_VIDEO;
    const auto* payload = object(part, type);
    if (part.size() != 2 || (payload == nullptr)) {
        throw std::invalid_argument("Expected an image_url or video_url object");
    }
    std::size_t fields = payload->size();
    if (deepseek && image && get(*payload, "detail") != nullptr) {
        const auto detail = string(*payload, "detail");
        if (detail != "auto" && detail != "low" && detail != "high") {
            throw std::invalid_argument("image_url.detail must be auto, low, or high");
        }
        --fields;
    }
    const auto url = string(*payload, "url").value_or("");
    if (fields == 1) {
        if (auto decoded = decode_inline(url, image, deepseek, chat)) {
            return {
                kind,
                {},
                decoded->height,
                decoded->width,
                std::move(decoded->video),
                std::move(decoded->rgb),
            };
        }
    }
    if (!url.starts_with(rgb_url)) {
        throw std::invalid_argument("Expected an enabled inline media data URL with matching MIME");
    }
    if (fields != (image ? 3 : 6)) {
        throw std::invalid_argument("Unexpected fields in decoded RGB8 media object");
    }
    MediaPart result{};
    result.kind = kind;
    result.encoded = url.substr(rgb_url.size());
    const auto limits = image_limits(deepseek);
    const int min_dimension = static_cast<int>(limits.min_dimension);
    const int max_dimension = static_cast<int>(limits.max_dimension);
    result.height = integer(*payload, "height", min_dimension, max_dimension);
    result.width = integer(*payload, "width", min_dimension, max_dimension);
    if (image) {
        validate_image_dimensions(result.height, result.width, limits);
    } else {
        result.video = parse_video(*payload);
    }
    validate_base64(result.encoded, rgb_bytes(result));
    return result;
}

std::optional<std::string_view> media_type(const OrderedObject& part) {
    const auto type = string(part, "type");
    if (type == "image_url" || type == "video_url") {
        const auto* payload = get(part, *type);
        if ((payload != nullptr) && !payload->is_null()) {
            return type;
        }
    }
    return std::nullopt;
}

bool has_media(const Value& value) {
    const auto* turn = value.ordered_object();
    const auto* parts = (turn != nullptr) ? array(*turn, "content") : nullptr;
    return (parts != nullptr) && std::any_of(parts->begin(), parts->end(), [](const Value& value) {
               const auto* part = value.ordered_object();
               return part && media_type(*part).has_value();
           });
}

std::optional<Value> normalize_turn(const OrderedObject& turn, std::vector<MediaPart>& media,
                                    bool enabled, const OrderedObject& chat, bool deepseek,
                                    std::size_t& remaining_image_bytes) {
    const auto* parts = array(turn, "content");
    if (parts == nullptr) {
        return std::nullopt;
    }
    json::Array normalized;
    for (const auto& value : *parts) {
        const auto* part = value.ordered_object();
        const auto type = (part != nullptr) ? media_type(*part) : std::nullopt;
        if (!type) {
            normalized.push_back(value);
            continue;
        }
        if (!enabled) {
            throw std::invalid_argument("Decoded media is unavailable on this chat route");
        }
        if (string(turn, "role") != "user" || (!deepseek && media.size() == max_media)) {
            throw std::invalid_argument(
                deepseek ? "Decoded media requires user content"
                         : "Decoded media requires user content and up to four parts");
        }
        auto input = parse_part(*part, *type, chat, deepseek);
        if (deepseek) {
            const auto bytes = rgb_bytes(input);
            if (bytes > remaining_image_bytes) {
                throw std::invalid_argument("Decoded images exceed the total RGB byte budget");
            }
            remaining_image_bytes -= bytes;
        }
        media.push_back(std::move(input));
        normalized.emplace_back(OrderedObject{{"type", *type == "image_url" ? "image" : "video"}});
    }
    OrderedObject result;
    for (const auto& [key, value] : turn) {
        result.emplace_back(key, key == "content" ? Value(std::exchange(normalized, {})) : value);
    }
    return Value(std::move(result));
}

int collect_prepared(void* context, const SglangModelMediaPartV1* part) noexcept {
    try {
        auto& result = *static_cast<PreparedMedia*>(context);
        result = {
            static_cast<SglangModelMediaKindV1>(part->kind),
            part->temporal_pairs,
            part->patch_height,
            part->patch_width,
            {},
            {},
        };
        if (part->patch_count != 0) {
            result.patches.assign(part->patches, part->patches + part->patch_count);
        }
        for (const auto& tokens : std::span(part->video_timestamps, part->video_timestamp_count)) {
            result.video_timestamps.emplace_back(tokens.data, tokens.data + tokens.size);
        }
        return 0;
    } catch (...) {
        return 1;
    }
}

PreparedMedia prepare(const MediaPart& part, const Tokenizer& tokenizer) {
    const auto decoded = part.rgb.empty() ? decode_rgb(part) : std::vector<std::uint8_t>{};
    const auto& rgb = part.rgb.empty() ? decoded : part.rgb;
    const auto& video = part.video;
    const SglangModelRgbV1 input{
        part.kind,        part.height,
        part.width,       rgb.data(),
        rgb.size(),       video.source_frame_count,
        video.source_fps, {video.frame_indices.data(), video.frame_indices.size()},
    };
    PreparedMedia result{};
    SglangErrorV1 error{};
    model_status(
        tokenizer.api().prepare_rgb(tokenizer.context(), &input, collect_prepared, &result, &error),
        error);
    return result;
}

void check_qwen_patch_budget(const PreparedMedia& result, int& remaining_patches) {
    const auto pairs = result.temporal_pairs;
    const auto height = result.patch_height;
    const auto width = result.patch_width;
    if (pairs < 1 || height < 1 || width < 1 || height > max_frame_patches / width ||
        pairs > remaining_patches / (height * width)) {
        throw std::invalid_argument("Decoded media exceeds the vision patch budget");
    }
    remaining_patches -= pairs * height * width;
}

int collect_media_ids(void* context, SglangModelTokensV1 ids) noexcept {
    try {
        auto& result = *static_cast<std::vector<int>*>(context);
        if (ids.size != 0) {
            result.insert(result.end(), ids.data, ids.data + ids.size);
        }
        return 0;
    } catch (...) {
        return 1;
    }
}

}

MediaViews::MediaViews(const std::vector<PreparedMedia>& source) : timestamps_(source.size()) {
    parts_.reserve(source.size());
    for (std::size_t index = 0; index < source.size(); ++index) {
        const auto& part = source[index];
        auto& times = timestamps_[index];
        times.reserve(part.video_timestamps.size());
        for (const auto& tokens : part.video_timestamps) {
            times.push_back({tokens.data(), tokens.size()});
        }
        parts_.push_back({
            part.kind,
            part.temporal_pairs,
            part.patch_height,
            part.patch_width,
            times.data(),
            times.size(),
            part.patches.data(),
            part.patches.size(),
        });
    }
}

const std::vector<SglangModelMediaPartV1>& MediaViews::parts() const {
    return parts_;
}

std::optional<ChatMedia> parse_chat_media(const OrderedObject& chat, bool enabled,
                                          const Tokenizer& tokenizer) {
    const auto* messages = array(chat, "messages");
    if ((messages == nullptr) || !std::any_of(messages->begin(), messages->end(), has_media)) {
        return std::nullopt;
    }
    ChatMedia result;
    const bool deepseek = deepseek_model(tokenizer);
    std::size_t remaining_image_bytes = max_decoded_image_bytes;
    json::Array normalized;
    for (const auto& value : *messages) {
        const auto* turn = value.ordered_object();
        auto replacement = turn != nullptr ? normalize_turn(*turn, result.parts, enabled, chat,
                                                            deepseek, remaining_image_bytes)
                                           : std::nullopt;
        if (replacement) {
            normalized.push_back(std::move(*replacement));
        } else {
            normalized.push_back(value);
        }
    }
    if (!deepseek) {
        int remaining = max_grid_patches;
        for (const auto& part : result.parts) {
            remaining -= bound_grid(part);
            if (remaining < 0) {
                throw std::invalid_argument("Decoded media exceeds the total vision patch budget");
            }
        }
    }
    const bool inline_video =
        std::any_of(result.parts.begin(), result.parts.end(), [](const MediaPart& part) {
            return part.kind == SGLANG_MODEL_VIDEO && !part.rgb.empty();
        });
    const bool inline_media = std::all_of(result.parts.begin(), result.parts.end(),
                                          [](const MediaPart& part) { return !part.rgb.empty(); });
    for (const auto& [key, value] : chat) {
        if (inline_video && (key == "media_io_kwargs" || key == "mm_processor_kwargs")) {
            continue;
        }
        if (inline_media && key == "model" && value.string() == "benchmark") {
            result.chat.emplace_back(key, std::string(tokenizer.model_name()));
        } else {
            result.chat.emplace_back(key, key == "messages" ? Value(std::exchange(normalized, {}))
                                                            : value);
        }
    }
    return result;
}

std::vector<PreparedMedia> prepare_chat_media(const std::vector<MediaPart>& parts,
                                              const Tokenizer& tokenizer) {
    std::vector<PreparedMedia> prepared;
    prepared.reserve(parts.size());
    const bool deepseek = deepseek_model(tokenizer);
    std::size_t remaining_bytes = max_prepared_image_bytes;
    int remaining_patches = max_grid_patches;
    for (const auto& part : parts) {
        auto result = prepare(part, tokenizer);
        if (deepseek) {
            if (result.patches.size() > remaining_bytes / sizeof(float)) {
                throw std::invalid_argument("Prepared images exceed the total patch byte budget");
            }
            remaining_bytes -= result.patches.size() * sizeof(float);
        } else {
            check_qwen_patch_budget(result, remaining_patches);
        }
        prepared.push_back(std::move(result));
    }
    return prepared;
}

std::vector<int> expand_prepared_chat_media(const std::vector<int>& ids,
                                            const std::vector<PreparedMedia>& parts,
                                            const Tokenizer& tokenizer) {
    const MediaViews views(parts);
    const auto& input = views.parts();
    std::vector<int> expanded;
    SglangErrorV1 error{};
    model_status(tokenizer.api().expand_media(tokenizer.context(), {ids.data(), ids.size()},
                                              input.data(), input.size(), collect_media_ids,
                                              &expanded, &error),
                 error);
    return expanded;
}

std::vector<int> expand_chat_media(MediaPrompt& prompt, const std::vector<MediaPart>& parts,
                                   const Tokenizer& tokenizer) {
    prompt.parts = prepare_chat_media(parts, tokenizer);
    auto ids = expand_prepared_chat_media(prompt.template_ids, prompt.parts, tokenizer);
    prompt.expanded_tokens = ids.size();
    return ids;
}

}
