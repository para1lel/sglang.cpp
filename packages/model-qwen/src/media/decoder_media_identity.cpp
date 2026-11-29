#include "sglang/decoder_media.h"

#include <utility>

namespace sglang {

DecoderMediaCacheIdentity::DecoderMediaCacheIdentity(const DecoderMedia& media,
                                                     std::string patches_digest)
    : layout_(media.layout), features_(media.features), address_(media.features.get()),
      elements_(media.feature_elements), patches_digest_(std::move(patches_digest)) {
}

bool DecoderMediaCacheIdentity::matches(const DecoderMedia& media) const {
    const auto& other = media.layout;
    return address_ == media.features.get() && elements_ == media.feature_elements &&
           !features_.owner_before(media.features) && !media.features.owner_before(features_) &&
           layout_.kind == other.kind && layout_.temporal_pairs == other.temporal_pairs &&
           layout_.patch_height == other.patch_height && layout_.patch_width == other.patch_width &&
           layout_.video_timestamp_tokens == other.video_timestamp_tokens;
}

std::string_view DecoderMediaCacheIdentity::patches_digest() const {
    return patches_digest_;
}

}
