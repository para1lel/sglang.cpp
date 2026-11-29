#include "sglang/server/chat_media.h"

#include "sglang/runtime/model/qwen_tokenizer.h"
#include "sglang/server/media_codec.h"
#include "sglang/tokenizer/tokenizer.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <limits>
#include <stdexcept>

#include <openssl/evp.h>

namespace sglang::server {
namespace {

using json::get;
using json::OrderedObject;
using json::Value;

using model::image_pad;
using model::video_pad;
using model::vision_end;
using model::vision_start;

constexpr std::string_view rgb_url = "data:application/x-sglang-rgb8;base64,";
constexpr std::size_t max_media = 4;
constexpr int max_source_frames = 1'000'000'000;
constexpr int max_grid_patches = 16384;
constexpr int max_frame_patches = 4096;
constexpr int resize_alignment = 32;
constexpr int patch_edge = 16;

const OrderedObject* object(const OrderedObject& parent, std::string_view key) {
    const auto* value = get(parent, key);
    return value ? value->ordered_object() : nullptr;
}

const json::Array* array(const OrderedObject& parent, std::string_view key) {
    const auto* value = get(parent, key);
    return value ? value->array() : nullptr;
}

std::optional<std::string_view> string(const OrderedObject& parent, std::string_view key) {
    const auto* value = get(parent, key);
    return value ? value->string() : std::nullopt;
}

int integer(const OrderedObject& parent, std::string_view key, int minimum, int maximum) {
    const auto* value = get(parent, key);
    const auto number = value ? value->unsigned_integer() : std::nullopt;
    if (!number || *number < std::uint64_t(minimum) || *number > std::uint64_t(maximum)) {
        throw std::invalid_argument("Missing or out-of-range decoded media field: " +
                                    std::string(key));
    }
    return static_cast<int>(*number);
}

VideoMetadata parse_video(const OrderedObject& payload) {
    VideoMetadata video;
    video.source_frame_count = integer(payload, "source_frame_count", 2, max_source_frames);
    const auto* fps = get(payload, "source_fps");
    video.source_fps = fps ? fps->number().value_or(0) : 0;
    if (!std::isfinite(video.source_fps) || video.source_fps < 0.001 ||
        video.source_fps > 1'000'000) {
        throw std::invalid_argument("source_fps must be finite and in [0.001, 1000000]");
    }
    const auto* indices = array(payload, "frame_indices");
    if (!indices || indices->size() < 2 || indices->size() > max_selected_frames) {
        throw std::invalid_argument("Expected 2 to 32 selected video frame indices");
    }
    for (const auto& index : *indices) {
        const auto number = index.unsigned_integer();
        if (!number || *number >= std::uint64_t(video.source_frame_count) ||
            (!video.frame_indices.empty() &&
             *number < std::uint64_t(video.frame_indices.back()))) {
            throw std::invalid_argument("Frame indices must be nondecreasing source ordinals");
        }
        video.frame_indices.push_back(static_cast<int>(*number));
    }
    return video;
}

std::size_t frame_count(const MediaPart& part) {
    return part.kind == DecoderMediaKind::image ? 1 : part.video.frame_indices.size();
}

std::size_t rgb_bytes(const MediaPart& part) {
    return frame_count(part) * part.height * part.width * 3;
}

int bound_grid(const MediaPart& part) {
    int height = part.height;
    int width = part.width;
    const auto frames = frame_count(part);
    const bool image = part.kind == DecoderMediaKind::image;
    if (!image && std::min(height, width) < resize_alignment) {
        const double scale = double(resize_alignment) / std::min(height, width);
        height = static_cast<int>(height * scale);
        width = static_cast<int>(width * scale);
    }
    const double min_pixels = image ? 65536 : 4096;
    const double scale = std::max(1.0, std::sqrt(min_pixels / (frames * height * width)));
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

#ifdef SGLANG_MEDIA_CODECS
constexpr std::string_view png_url = "data:image/png;base64,";
constexpr std::string_view mp4_url = "data:video/mp4;base64,";
constexpr std::size_t max_base64_bytes = 2 * 1024 * 1024;

std::vector<std::uint8_t> decode_compressed_base64(std::string_view encoded) {
    if (encoded.empty() || encoded.size() > max_base64_bytes || encoded.size() % 4) {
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

int selected_video_frames(const OrderedObject& chat) {
    if (const auto* processor = get(chat, "mm_processor_kwargs")) {
        const auto* fields = processor->ordered_object();
        const auto* sample = fields ? get(*fields, "do_sample_frames") : nullptr;
        if (!sample || fields->size() != 1 || sample->boolean() != false) {
            throw std::invalid_argument("Inline MP4 supports only do_sample_frames=false");
        }
    }
    if (const auto* io = get(chat, "media_io_kwargs")) {
        const auto* fields = io->ordered_object();
        const auto* video = fields ? object(*fields, "video") : nullptr;
        if (!video || fields->size() != 1 || video->size() != 3 ||
            string(*video, "video_backend") != "opencv" || string(*video, "backend") != "opencv") {
            throw std::invalid_argument("Unsupported inline MP4 sampling options");
        }
        return integer(*video, "num_frames", 2, max_selected_frames);
    }
    return 4;
}
#endif

MediaPart parse_part(const OrderedObject& part, std::string_view type,
                     [[maybe_unused]] const OrderedObject& chat) {
    const bool image = type == "image_url";
    const auto kind = image ? DecoderMediaKind::image : DecoderMediaKind::video;
    const auto* payload = object(part, type);
    if (part.size() != 2 || !payload) {
        throw std::invalid_argument("Expected an image_url or video_url object");
    }
    const auto url = string(*payload, "url").value_or("");
#ifdef SGLANG_MEDIA_CODECS
    const auto compressed_url = image ? png_url : mp4_url;
    if (url.substr(0, compressed_url.size()) == compressed_url && payload->size() == 1) {
        const auto bytes = decode_compressed_base64(url.substr(compressed_url.size()));
        auto decoded = image ? decode_png(bytes) : decode_mp4(bytes, selected_video_frames(chat));
        return {kind, {}, decoded.height, decoded.width, std::move(decoded.video),
                std::move(decoded.rgb)};
    }
#endif
    if (url.substr(0, rgb_url.size()) != rgb_url) {
        throw std::invalid_argument("Expected an enabled inline media data URL with matching MIME");
    }
    if (payload->size() != (image ? 3 : 6)) {
        throw std::invalid_argument("Unexpected fields in decoded RGB8 media object");
    }
    MediaPart result{kind, url.substr(rgb_url.size()),
                     integer(*payload, "height", min_media_dimension, max_media_dimension),
                     integer(*payload, "width", min_media_dimension, max_media_dimension), {}, {}};
    if (!image) {
        result.video = parse_video(*payload);
    }
    validate_base64(result.encoded, rgb_bytes(result));
    return result;
}

std::optional<std::string_view> media_type(const OrderedObject& part) {
    const auto type = string(part, "type");
    if (type == "image_url" || type == "video_url") {
        const auto* payload = get(part, *type);
        if (payload && !payload->is_null()) {
            return type;
        }
    }
    return std::nullopt;
}

bool has_media(const Value& value) {
    const auto* turn = value.ordered_object();
    const auto* parts = turn ? array(*turn, "content") : nullptr;
    return parts && std::any_of(parts->begin(), parts->end(), [](const Value& value) {
        const auto* part = value.ordered_object();
        return part && media_type(*part).has_value();
    });
}

std::optional<Value> normalize_turn(const OrderedObject& turn, std::vector<MediaPart>& media,
                                    bool enabled, const OrderedObject& chat) {
    const auto* parts = array(turn, "content");
    if (!parts) {
        return std::nullopt;
    }
    json::Array normalized;
    for (const auto& value : *parts) {
        const auto* part = value.ordered_object();
        const auto type = part ? media_type(*part) : std::nullopt;
        if (!type) {
            normalized.push_back(value);
            continue;
        }
        if (!enabled) {
            throw std::invalid_argument("Decoded media is unavailable on this chat route");
        }
        if (string(turn, "role") != "user" || media.size() == max_media) {
            throw std::invalid_argument("Decoded media requires user content and up to four parts");
        }
        media.push_back(parse_part(*part, *type, chat));
        normalized.emplace_back(OrderedObject{{"type", *type == "image_url" ? "image" : "video"}});
    }
    OrderedObject result;
    for (const auto& [key, value] : turn) {
        result.emplace_back(key, key == "content" ? Value(std::move(normalized)) : value);
    }
    return Value(std::move(result));
}

std::string timestamp_text(double seconds) {
    char buffer[48];
    const auto formatted = std::to_chars(buffer, buffer + sizeof(buffer), seconds,
                                         std::chars_format::fixed, 1);
    if (formatted.ec != std::errc{}) {
        throw std::invalid_argument("Video timestamp cannot be represented");
    }
    return "<" + std::string(buffer, formatted.ptr) + " seconds>";
}

PreparedMedia prepare(const MediaPart& part, const Tokenizer& tokenizer, int& remaining_patches) {
    const auto compatibility_rgb = part.rgb.empty() ? decode_rgb(part) : std::vector<uint8_t>{};
    const auto& rgb = part.rgb.empty() ? compatibility_rgb : part.rgb;
    const DecodedRgb input{rgb.data(), rgb.size(), part.height, part.width,
                           static_cast<int>(frame_count(part))};
    auto patches = part.kind == DecoderMediaKind::image
        ? preprocess_image(input)
        : preprocess_video(input, part.video, VideoPreprocess::Checkpoint);
    const auto [pairs, height, width] = patches.grid_thw;
    if (height * width > max_frame_patches || pairs * height * width > remaining_patches) {
        throw std::invalid_argument("Decoded media exceeds the vision patch budget");
    }
    remaining_patches -= pairs * height * width;
    PreparedMedia result{{part.kind, pairs, height, width, {}}, std::move(patches.pixels)};
    for (const auto seconds : patches.timestamps_seconds) {
        const auto ids = tokenizer.encode(timestamp_text(seconds));
        result.layout.video_timestamp_tokens.emplace_back(ids.begin(), ids.end());
    }
    return result;
}

void validate_markers(const std::vector<int>& ids, const std::vector<DecoderMediaLayout>& parts) {
    std::vector<int> expected;
    for (const auto& part : parts) {
        expected.insert(expected.end(), {vision_start,
            part.kind == DecoderMediaKind::image ? image_pad : video_pad, vision_end});
    }
    std::size_t offset = 0;
    for (const auto id : ids) {
        if (id == vision_start || id == vision_end || id == image_pad || id == video_pad) {
            if (offset == expected.size() || id != expected[offset++]) {
                throw std::invalid_argument("Unexpected visual marker in chat text");
            }
        }
    }
    if (offset != expected.size()) {
        throw std::invalid_argument("Missing visual marker in rendered chat");
    }
}

}

std::optional<ChatMedia> parse_chat_media(const OrderedObject& chat, bool enabled) {
    const auto* messages = array(chat, "messages");
    if (!messages || !std::any_of(messages->begin(), messages->end(), has_media)) {
        return std::nullopt;
    }
    ChatMedia result;
    json::Array normalized;
    for (const auto& value : *messages) {
        const auto* turn = value.ordered_object();
        auto replacement = turn ? normalize_turn(*turn, result.parts, enabled, chat) : std::nullopt;
        normalized.push_back(replacement ? std::move(*replacement) : value);
    }
    int remaining = max_grid_patches;
    for (const auto& part : result.parts) {
        remaining -= bound_grid(part);
        if (remaining < 0) {
            throw std::invalid_argument("Decoded media exceeds the total vision patch budget");
        }
    }
    const bool inline_video = std::any_of(result.parts.begin(), result.parts.end(),
        [](const MediaPart& part) {
            return part.kind == DecoderMediaKind::video && !part.rgb.empty();
        });
    const bool inline_media = std::all_of(result.parts.begin(), result.parts.end(),
        [](const MediaPart& part) { return !part.rgb.empty(); });
    for (const auto& [key, value] : chat) {
        if (inline_video && (key == "media_io_kwargs" || key == "mm_processor_kwargs")) {
            continue;
        }
        if (inline_media && key == "model" && value.string() == "benchmark") {
            result.chat.emplace_back(key, std::string(model_name));
        } else {
            result.chat.emplace_back(key, key == "messages" ? Value(std::move(normalized)) : value);
        }
    }
    return result;
}

std::vector<PreparedMedia> prepare_chat_media(const std::vector<MediaPart>& parts,
                                             const Tokenizer& tokenizer) {
    std::vector<PreparedMedia> prepared;
    prepared.reserve(parts.size());
    int remaining_patches = max_grid_patches;
    for (const auto& part : parts) {
        prepared.push_back(prepare(part, tokenizer, remaining_patches));
    }
    return prepared;
}

std::vector<int> expand_prepared_chat_media(const std::vector<int>& template_ids,
                                            const std::vector<PreparedMedia>& parts) {
    std::vector<DecoderMediaLayout> layouts;
    layouts.reserve(parts.size());
    for (const auto& part : parts) {
        layouts.push_back(part.layout);
    }
    validate_markers(template_ids, layouts);
    return prepare_multimodal_prompt(template_ids, layouts).token_ids;
}

std::vector<int> expand_chat_media(MediaPrompt& prompt, const std::vector<MediaPart>& parts,
                                   const Tokenizer& tokenizer) {
    prompt.parts = prepare_chat_media(parts, tokenizer);
    auto ids = expand_prepared_chat_media(prompt.template_ids, prompt.parts);
    prompt.expanded_tokens = ids.size();
    return ids;
}

}
