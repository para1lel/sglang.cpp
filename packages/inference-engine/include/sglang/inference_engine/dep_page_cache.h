#pragma once
#include "sglang/abi/kvcache.h"
#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>
namespace sglang::engine::cache {
inline constexpr int dep_page_tokens = 256;
inline constexpr int dep_kv_row_bytes = 288;
inline constexpr int dep_index_row_bytes = 68;
inline constexpr int dep_page_bytes =
    ((3 * (dep_page_tokens / 2)) + dep_page_tokens) * (dep_kv_row_bytes + dep_index_row_bytes);
struct DepMediaSpan {
    int offset;
    int length;
    std::array<uint8_t, 32> digest;
};
struct DepPrefix {
    int tail = -1;
    int pages = 0;
    int unpinned = 0;
};
struct DepMediaRoot {
    int tail = -1;
    int pages = 0;
    uint64_t generation = 0;
};
struct DepMediaMatch {
    DepPrefix prefix;
    int slot = -1;
};
struct DepPageLease {
    std::vector<int32_t> pages;
    std::vector<int32_t> canonical_pages;
    int published = 0;
};
struct DepPublishedPage {
    int32_t page_id = -1;
    SglangKvKeyV1 ext_key{};
};
struct DepCacheStats {
    int capacity = 0;
    int resident_pages = 0;
    int pinned_pages = 0;
    uint64_t stores = 0;
    uint64_t evictions = 0;
    uint64_t epoch = 0;
};
class DepPageCache {
  public:
    explicit DepPageCache(int capacity);
    ~DepPageCache();
    DepPageCache(const DepPageCache&) = delete;
    DepPageCache& operator=(const DepPageCache&) = delete;
    DepPageCache(DepPageCache&&) noexcept;
    DepPageCache& operator=(DepPageCache&&) noexcept;
    void set_cache_identity(std::string_view identity);
    DepPrefix probe(std::span<const int> toks, std::string_view salt, int limit,
                    std::span<const DepMediaSpan> media) const;
    DepMediaRoot media_root(const DepPageLease& lease, int n) const;
    bool live(DepMediaRoot root) const noexcept;
    DepMediaMatch probe_media(std::span<const int> toks, std::string_view salt, int limit,
                              std::span<const DepMediaSpan> media,
                              std::span<const DepMediaRoot> rts) const;
    bool acquire(DepPrefix pf, int n, DepPageLease& lease);
    bool reserve(DepPageLease& lease, int n);
    bool reserve_for_staging(int need, int decode_headroom, std::vector<int32_t>& out_pages);
    void free_staging_pages(std::span<const int32_t> pages);
    void pin_chain(int id);
    void unpin_chain(int id);
    void compute_suffix_keys(DepPrefix base, std::span<const int> toks, std::string_view salt,
                             int start_page, int page_count,
                             std::vector<SglangKvKeyV1>& out_keys) const;
    static void extend_suffix_keys(const SglangKvKeyV1& prev_key, std::span<const int> toks,
                                   int start_page, int page_count,
                                   std::vector<SglangKvKeyV1>& out_keys);
    DepPrefix install_external_pages(DepPrefix base, std::span<const int> toks,
                                     std::string_view salt, std::span<const int32_t> phys_ids,
                                     std::vector<int32_t>& installed_chain);
    void trim(DepPageLease& lease, int n);
    void publish(DepPageLease& lease, std::span<const int> prompt, std::span<const int> output,
                 std::string_view salt, int end, std::span<const DepMediaSpan> media,
                 std::vector<DepPublishedPage>* newly_created = nullptr);
    void publish_media(DepPageLease& lease, std::span<const int> prompt, std::string_view salt,
                       int end, std::span<const DepMediaSpan> media);
    void release(DepPageLease& lease);
    void reset();
    uint64_t page_generation(int id) const noexcept;
    bool revalidate_prefix(DepPrefix& pf, uint64_t tail_gen, bool detached = false) const noexcept;
    DepCacheStats stats() const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
