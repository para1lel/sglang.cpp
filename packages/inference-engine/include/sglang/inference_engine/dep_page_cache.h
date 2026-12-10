#pragma once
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
    DepPrefix probe(std::span<const int> toks, std::string_view salt, int limit,
                    std::span<const DepMediaSpan> media) const;
    DepMediaRoot media_root(const DepPageLease& lease, int n) const;
    bool live(DepMediaRoot root) const noexcept;
    DepMediaMatch probe_media(std::span<const int> toks, std::string_view salt, int limit,
                              std::span<const DepMediaSpan> media,
                              std::span<const DepMediaRoot> rts) const;
    bool acquire(DepPrefix pf, int n, DepPageLease& lease);
    bool reserve(DepPageLease& lease, int n);
    void trim(DepPageLease& lease, int n);
    void publish(DepPageLease& lease, std::span<const int> prompt, std::span<const int> output,
                 std::string_view salt, int end, std::span<const DepMediaSpan> media);
    void publish_media(DepPageLease& lease, std::span<const int> prompt, std::string_view salt,
                       int end, std::span<const DepMediaSpan> media);
    void release(DepPageLease& lease);
    void reset();
    DepCacheStats stats() const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
