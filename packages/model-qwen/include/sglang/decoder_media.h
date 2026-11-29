#pragma once

#include "sglang/multimodal_prompt.h"

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>

namespace sglang {

namespace model_qwen {
class VisionRuntime;
}

struct DecoderMedia;

class DecoderMediaCacheIdentity {
  public:
    bool matches(const DecoderMedia& media) const;
    std::string_view patches_digest() const;

  private:
    friend class model_qwen::VisionRuntime;
    DecoderMediaCacheIdentity(const DecoderMedia& media, std::string patches_digest);

    DecoderMediaLayout layout_;
    std::weak_ptr<const void> features_;
    const void* address_;
    std::size_t elements_;
    std::string patches_digest_;
};

inline constexpr int decoder_media_feature_width = 5120;

struct DecoderMedia {
    DecoderMediaLayout layout;
    std::shared_ptr<const void> features;
    std::size_t feature_elements = 0;
    std::shared_ptr<const DecoderMediaCacheIdentity> cache_identity;
};

}
