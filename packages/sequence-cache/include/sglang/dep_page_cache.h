#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace sglang::cache {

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

struct DepPageRequest {
    int hit_limit;
    int page_count;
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
    DepPrefix probe(std::span<const int> tokens, std::string_view salt, int limit,
                    std::span<const DepMediaSpan> media) const;
    bool acquire(std::span<const int> tokens, std::string_view salt, DepPageRequest request,
                 DepPageLease& lease, int& hit, std::span<const DepMediaSpan> media);
    DepMediaRoot media_root(const DepPageLease& lease, int count) const;
    bool live(DepMediaRoot root) const noexcept;
    DepMediaMatch probe_media(std::span<const int> tokens, std::string_view salt, int limit,
                              std::span<const DepMediaSpan> media,
                              std::span<const DepMediaRoot> roots) const;
    bool acquire(DepPrefix prefix, int page_count, DepPageLease& lease);
    bool reserve(DepPageLease& lease, int page_count);
    void trim(DepPageLease& lease, int page_count);
    void publish(DepPageLease& lease, std::span<const int> prompt, std::span<const int> output,
                 std::string_view salt, int end, std::span<const DepMediaSpan> media);
    void publish_media(DepPageLease& lease, std::span<const int> prompt, std::string_view salt,
                       int end, std::span<const DepMediaSpan> media);
    void release(DepPageLease& lease);
    void reset();
    DepCacheStats stats() const noexcept;

  private:
    struct Block {
        std::span<const int> tokens;
        std::string_view salt;
        std::span<const DepMediaSpan> media;
        int begin;
    };

    struct MediaKey {
        int offset;
        std::array<uint8_t, 32> digest;
    };

    struct Record {
        uint64_t key = 0;
        int parent = -1;
        uint64_t generation = 0;
        bool detached = false;
        std::string salt;
        std::array<int, dep_page_tokens> tokens{};
        std::vector<MediaKey> media;
    };

    struct Page {
        std::unique_ptr<Record> record;
        uint64_t used = 0;
        int pins = 0;
        int children = 0;
    };

    uint64_t key(int parent, const Block& block) const;
    static uint64_t block_key(uint64_t hash, const Block& block);
    static bool matches(const Record& record, const Block& block);
    DepPrefix match_media(DepMediaRoot root, std::span<const int> tokens, std::string_view salt,
                          std::span<const DepMediaSpan> media) const;
    int lookup(int parent, const Block& block, uint64_t hash) const;
    void pin(int id);
    void unpin(int id);
    void remove_leaf(int id);
    void insert_leaf(int id);
    void evict();
    int insert(int id, int parent, const Block& block, uint64_t hash, bool detached);
    void publish(DepPageLease& lease, std::span<const int> prompt, std::span<const int> output,
                 std::string_view salt, int end, std::span<const DepMediaSpan> media,
                 bool detached);

    std::vector<Page> pages_;
    std::vector<int> free_;
    std::unordered_multimap<uint64_t, int> index_;
    std::set<std::pair<uint64_t, int>> lru_;
    DepCacheStats stats_;
    uint64_t clock_ = 0;
};

}
