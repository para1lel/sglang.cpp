#pragma once
#include "sglang/serving_http/media_codec.h"
#include "sglang/serving_http/model_client.h"

namespace sglang::serving_http {

struct MediaPart {
    std::int32_t kind;
    std::string_view encoded;
    int height;
    int width;
    VideoMetadata video;
    std::vector<std::uint8_t> rgb;
};

struct ChatMedia {
    json::OrderedObject chat;
    std::vector<MediaPart> parts;
};

struct PreparedMedia {
    std::int32_t kind;
    int temporal_pairs;
    int patch_height;
    int patch_width;
    std::vector<std::vector<int>> video_timestamps;
    std::vector<float> patches;
};

class MediaViews {
  public:
    explicit MediaViews(const std::vector<PreparedMedia>& src);
    const std::vector<SglangMediaPartV2>& parts() const;

  private:
    std::vector<std::vector<SglangTokenSpanV2>> timestamps_;
    std::vector<SglangMediaPartV2> parts_;
};

struct MediaPrompt {
    std::vector<int> template_ids;
    std::vector<PreparedMedia> parts;
    std::size_t expanded_tokens = 0;
};

std::optional<ChatMedia> parse_chat_media(const json::OrderedObject& chat, bool enabled,
                                          const Tokenizer& tok);
std::vector<PreparedMedia> prepare_chat_media(const std::vector<MediaPart>& parts,
                                              const Tokenizer& tok);
std::vector<int> expand_prepared_chat_media(const std::vector<int>& ids,
                                            const std::vector<PreparedMedia>& parts,
                                            const Tokenizer& tok);
std::vector<int> expand_chat_media(MediaPrompt& prompt, const std::vector<MediaPart>& parts,
                                   const Tokenizer& tok);

}
