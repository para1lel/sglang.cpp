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
inline constexpr int mxfp8_page_size = 128;
inline constexpr int mxfp8_head_dim = 256;
inline constexpr int mxfp8_group_size = 32;
inline constexpr int mxfp8_groups = mxfp8_head_dim / mxfp8_group_size;
inline constexpr std::size_t prefix_prefill_retention_limit = SGLANG_SEQUENCE_CACHE_RETENTION_LIMIT;
using PrefixDeviceTransfer = SglangCacheTransferV1;
using PrefixDeviceMxfp8 = SglangCacheMxfp8V1;
using PrefixDeviceGdn = SglangCacheGdnV1;
using PrefixDeviceAddress = SglangCacheAddressV1;

struct PrefixCacheRead {
    int matched_gqa = 0;
    int matched_gdn = 0;
    int usable_gqa = 0;
    int usable_gdn = 0;
    int usable_draft = 0;
    std::vector<int> matched_gdn_endpoints;
    std::vector<int> draft_ready_gdn_endpoints;
    int matched_draft = 0;
};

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
    int max_tokens() const;
    int target_layers() const;
    int kv_heads() const;
    std::string key(int end) const;
    void append(int token);
    bool matches_rank(int world_size, int rank) const;
    bool same_prefix(const PrefixCacheKeys& other, int end) const;
    void append_hex_keys(std::string& output) const;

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
