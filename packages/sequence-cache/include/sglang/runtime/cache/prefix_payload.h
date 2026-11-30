#pragma once

#include "sglang/runtime/cache/mxfp8_cache_geometry.h"
#include "sglang/runtime/cache/sequence_cache_binding.h"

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
inline constexpr int prefix_gdn_checkpoint_tokens = SGLANG_SEQUENCE_CACHE_GDN_CHECKPOINT_TOKENS;
inline constexpr int prefix_prefill_retention_limit = SGLANG_SEQUENCE_CACHE_RETENTION_LIMIT;

class PrefixCacheKeys {
  public:
    PrefixCacheKeys(const std::vector<int>& prompt, std::string_view salt,
                    const std::vector<DecoderMedia>* media = nullptr,
                    const PrefixCacheLayout* layout = nullptr,
                    SglangCapabilityV1 binding = SglangCapabilityV1{});
    PrefixCacheKeys(const SglangCacheKeysV1* keys, SglangCapabilityV1 binding);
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
    const SglangCacheKeysV1* handle() const noexcept;
    SglangCapabilityV1 binding() const noexcept;

  private:
    SglangCapabilityV1 binding_;
    const SglangCacheKeysV1* keys_ = nullptr;
};

}
