#pragma once

#include "sglang/api_protocols/detail/media_codec.h"
#include "sglang/server/model_client.h"

namespace sglang::server {

struct MediaPart {
    SglangModelMediaKindV1 kind;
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
    SglangModelMediaKindV1 kind;
    int temporal_pairs;
    int patch_height;
    int patch_width;
    std::vector<std::vector<int>> video_timestamps;
    std::vector<float> patches;
};

class MediaViews {
  public:
    explicit MediaViews(const std::vector<PreparedMedia>& source);
    const std::vector<SglangModelMediaPartV1>& parts() const;

  private:
    std::vector<std::vector<SglangModelTokensV1>> timestamps_;
    std::vector<SglangModelMediaPartV1> parts_;
};

struct MediaPrompt {
    std::vector<int> template_ids;
    std::vector<PreparedMedia> parts;
    std::size_t expanded_tokens = 0;
};

std::optional<ChatMedia> parse_chat_media(const json::OrderedObject& chat, bool enabled,
                                          const Tokenizer& tokenizer);
std::vector<PreparedMedia> prepare_chat_media(const std::vector<MediaPart>& parts,
                                              const Tokenizer& tokenizer);
std::vector<int> expand_prepared_chat_media(const std::vector<int>& template_ids,
                                            const std::vector<PreparedMedia>& parts,
                                            const Tokenizer& tokenizer);
std::vector<int> expand_chat_media(MediaPrompt& prompt, const std::vector<MediaPart>& parts,
                                   const Tokenizer& tokenizer);

}
