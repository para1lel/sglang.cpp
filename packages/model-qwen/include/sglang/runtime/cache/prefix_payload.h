#pragma once

#include "sglang/runtime/cache/mxfp8_cache_geometry.h"

#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace sglang {
struct DecoderMedia;
}

namespace sglang::decoder {

struct PrefixCacheLayout;
inline constexpr int prefix_gqa_chunk_tokens = 256;
inline constexpr int prefix_gdn_checkpoint_tokens = 64;
inline constexpr int prefix_prefill_retention_limit = 12;
inline constexpr std::size_t prefix_max_ranks = 2;

class PrefixCacheKeys {
  public:
    PrefixCacheKeys(const std::vector<int>& prompt, std::string_view salt,
                    const std::vector<DecoderMedia>* media = nullptr,
                    const PrefixCacheLayout* layout = nullptr);
    explicit PrefixCacheKeys(const std::shared_ptr<const PrefixCacheKeys>& prefix);
    ~PrefixCacheKeys();
    PrefixCacheKeys(const PrefixCacheKeys&) = delete;
    PrefixCacheKeys& operator=(const PrefixCacheKeys&) = delete;
    PrefixCacheKeys(PrefixCacheKeys&&) = delete;
    PrefixCacheKeys& operator=(PrefixCacheKeys&&) = delete;

    int tokens() const;
    int cacheable_tokens() const;
    std::string key(int end) const;
    void append(int token);
    bool matches_rank(int world_size, int rank) const;
    bool same_prefix(const PrefixCacheKeys& other, int end) const;

  private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

}
