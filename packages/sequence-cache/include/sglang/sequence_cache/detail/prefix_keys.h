#pragma once

#include "sglang/sequence_cache_api.h"

#include <array>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace sglang::cache {

inline constexpr int prefix_gqa_chunk_tokens = 256;
inline constexpr int prefix_gdn_checkpoint_tokens = SGLANG_SEQUENCE_CACHE_GDN_CHECKPOINT_TOKENS;

struct TextPosition {
    int temporal;
    int height;
    int width;
};

using Digest = std::array<char, 32>;

class PrefixCacheKeys {
  public:
    explicit PrefixCacheKeys(const SglangCacheKeysInitV1& init);
    explicit PrefixCacheKeys(std::shared_ptr<const PrefixCacheKeys> prefix);
    int tokens() const;
    int cacheable_tokens() const;
    std::string key(int end) const;
    void append(int token);
    bool matches_rank(int world_size, int rank) const;
    bool same_prefix(const PrefixCacheKeys& other, int end) const;

  private:
    class DigestContext;

    const Digest& digest(int end) const;
    void append_row(int token, TextPosition position, std::string_view media, int feature_row,
                    const DigestContext* context = nullptr);
    std::shared_ptr<const PrefixCacheKeys> prefix_;
    int prefix_size_ = 0;
    std::vector<Digest> keys_;
    int tokens_ = 0;
    int next_position_ = 0;
    int world_size_;
    int rank_;
    int kv_heads_;
    int target_layers_;
    int max_tokens_;
};

std::string_view string_view(SglangStringV1 string);

}
