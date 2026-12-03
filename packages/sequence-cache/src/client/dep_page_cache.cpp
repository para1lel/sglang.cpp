#include "sglang/dep_page_cache.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace sglang::cache {
namespace {

std::span<const DepMediaSpan> page_media(std::span<const DepMediaSpan>& media, int begin) {
    if (media.empty() || media.front().offset >= begin + dep_page_tokens)
        return {};
    if (media.back().offset + media.back().length <= begin) {
        media = {};
        return {};
    }
    if (media.front().offset + media.front().length <= begin) {
        const auto first = std::ranges::partition_point(media, [begin](const DepMediaSpan& span) {
            return span.offset + span.length <= begin;
        });
        media = media.subspan(first - media.begin());
    }
    const auto last = std::ranges::find_if(media, [begin](const DepMediaSpan& span) {
        return span.offset >= begin + dep_page_tokens;
    });
    return media.first(last - media.begin());
}

}

DepPageCache::DepPageCache(int capacity) : pages_(capacity), free_(capacity) {
    std::iota(free_.rbegin(), free_.rend(), 0);
    stats_.capacity = capacity;
}

uint64_t DepPageCache::key(int parent, const Block& block) const {
    constexpr uint64_t prime = 1099511628211ULL;
    uint64_t hash = parent == -1 ? 14695981039346656037ULL : pages_[parent].record->key;
    for (const unsigned char byte : block.salt)
        hash = (hash ^ byte) * prime;
    for (const auto token : block.tokens)
        hash = (hash ^ static_cast<uint32_t>(token)) * prime;
    if (!block.media.empty()) {
        hash = (hash ^ block.media.size()) * prime;
        for (const auto& span : block.media) {
            hash = (hash ^ static_cast<uint32_t>(span.offset - block.begin)) * prime;
            for (const auto byte : span.digest)
                hash = (hash ^ byte) * prime;
        }
    }
    return hash;
}

int DepPageCache::lookup(int parent, const Block& block, uint64_t hash) const {
    const auto [first, last] = index_.equal_range(hash);
    for (auto i = first; i != last; ++i) {
        const auto& record = *pages_[i->second].record;
        if (record.parent == parent && record.salt == block.salt &&
            std::ranges::equal(record.tokens, block.tokens) &&
            std::ranges::equal(record.media, block.media, [&](const auto& key, const auto& span) {
                return key.offset == span.offset - block.begin && key.digest == span.digest;
            }))
            return i->second;
    }
    return -1;
}

DepPrefix DepPageCache::probe(std::span<const int> tokens, std::string_view salt, int limit,
                              std::span<const DepMediaSpan> media) const {
    DepPrefix prefix;
    for (int row = 0; row <= limit - dep_page_tokens; row += dep_page_tokens) {
        const Block block{
            tokens.subspan(row, dep_page_tokens),
            row == 0 ? salt : std::string_view{},
            page_media(media, row),
            row,
        };
        const int next = lookup(prefix.tail, block, key(prefix.tail, block));
        if (next == -1)
            break;
        prefix.tail = next;
        ++prefix.pages;
        prefix.unpinned += static_cast<int>(pages_[next].pins == 0);
    }
    return prefix;
}

void DepPageCache::remove_leaf(int id) {
    const auto& page = pages_[id];
    if (page.record && page.pins == 0 && page.children == 0)
        lru_.erase({page.used, id});
}

void DepPageCache::insert_leaf(int id) {
    const auto& page = pages_[id];
    if (page.record && page.pins == 0 && page.children == 0)
        lru_.emplace(page.used, id);
}

void DepPageCache::pin(int id) {
    remove_leaf(id);
    auto& page = pages_[id];
    if (page.pins++ == 0)
        ++stats_.pinned_pages;
    page.used = ++clock_;
}

void DepPageCache::unpin(int id) {
    auto& page = pages_[id];
    if (--page.pins != 0)
        return;
    --stats_.pinned_pages;
    if (page.record)
        insert_leaf(id);
    else
        free_.push_back(id);
}

void DepPageCache::evict() {
    const int id = lru_.begin()->second;
    auto& page = pages_[id];
    const auto [first, last] = index_.equal_range(page.record->key);
    const auto entry =
        std::find_if(first, last, [id](const auto& row) { return row.second == id; });
    index_.erase(entry);
    lru_.erase(lru_.begin());
    const int parent = page.record->parent;
    page = Page{};
    if (parent != -1) {
        --pages_[parent].children;
        insert_leaf(parent);
    }
    free_.push_back(id);
    --stats_.resident_pages;
    ++stats_.evictions;
}

bool DepPageCache::acquire(std::span<const int> tokens, std::string_view salt,
                           DepPageRequest request, DepPageLease& lease, int& hit,
                           std::span<const DepMediaSpan> media) {
    const auto prefix = probe(tokens, salt, request.hit_limit, media);
    if (std::max(0, request.page_count - prefix.pages) + prefix.unpinned >
        stats_.capacity - stats_.pinned_pages)
        return false;
    lease.pages.resize(prefix.pages);
    lease.canonical_pages.resize(prefix.pages);
    int tail = prefix.tail;
    for (int i = prefix.pages; i-- > 0;) {
        lease.pages[i] = lease.canonical_pages[i] = tail;
        tail = pages_[tail].record->parent;
    }
    for (const int id : lease.pages)
        pin(id);
    lease.published = prefix.pages;
    if (!reserve(lease, request.page_count)) {
        release(lease);
        return false;
    }
    hit = prefix.pages * dep_page_tokens;
    return true;
}

bool DepPageCache::reserve(DepPageLease& lease, int page_count) {
    const int needed = page_count - static_cast<int>(lease.pages.size());
    if (needed <= 0)
        return true;
    if (needed > stats_.capacity - stats_.pinned_pages)
        return false;
    lease.pages.reserve(page_count);
    while (static_cast<int>(free_.size()) < needed)
        evict();
    for (int i = 0; i < needed; ++i) {
        const int id = free_.back();
        free_.pop_back();
        pin(id);
        lease.pages.push_back(id);
    }
    return true;
}

int DepPageCache::insert(int id, int parent, const Block& block, uint64_t hash) {
    auto record = std::make_unique<Record>();
    record->key = hash;
    record->parent = parent;
    record->salt = block.salt;
    std::ranges::copy(block.tokens, record->tokens.begin());
    record->media.reserve(block.media.size());
    for (const auto& span : block.media)
        record->media.push_back({span.offset - block.begin, span.digest});
    index_.emplace(hash, id);
    if (parent != -1) {
        remove_leaf(parent);
        ++pages_[parent].children;
    }
    pages_[id].record = std::move(record);
    ++stats_.resident_pages;
    ++stats_.stores;
    return id;
}

void DepPageCache::trim(DepPageLease& lease, int page_count) {
    page_count = std::max(page_count, lease.published);
    while (static_cast<int>(lease.pages.size()) > page_count) {
        unpin(lease.pages.back());
        lease.pages.pop_back();
    }
}

namespace {

std::span<const int> token_block(std::span<const int> prompt, std::span<const int> output,
                                 int index, std::span<int, dep_page_tokens> scratch) {
    const auto offset = static_cast<std::size_t>(index) * dep_page_tokens;
    if (offset + dep_page_tokens <= prompt.size())
        return prompt.subspan(offset, dep_page_tokens);
    if (offset >= prompt.size())
        return output.subspan(offset - prompt.size(), dep_page_tokens);
    const auto tail = std::ranges::copy(prompt.subspan(offset), scratch.begin()).out;
    std::copy_n(output.begin(), scratch.end() - tail, tail);
    return scratch;
}

}

void DepPageCache::publish(DepPageLease& lease, std::span<const int> prompt,
                           std::span<const int> output, std::string_view salt, int end,
                           std::span<const DepMediaSpan> media) {
    const auto count = end / dep_page_tokens;
    lease.canonical_pages.reserve(count);
    int parent = lease.canonical_pages.empty() ? -1 : lease.canonical_pages.back();
    std::array<int, dep_page_tokens> scratch{};
    for (int i = lease.published; i < count; ++i) {
        const int begin = i * dep_page_tokens;
        const Block block{
            token_block(prompt, output, i, scratch),
            i == 0 ? salt : std::string_view{},
            page_media(media, begin),
            begin,
        };
        const auto hash = key(parent, block);
        int id = lookup(parent, block, hash);
        if (id == -1)
            id = insert(lease.pages[i], parent, block, hash);
        else
            pin(id);
        parent = id;
        lease.canonical_pages.push_back(id);
        ++lease.published;
    }
}

void DepPageCache::release(DepPageLease& lease) {
    for (int i = 0; i < lease.published; ++i) {
        if (lease.canonical_pages[i] != lease.pages[i])
            unpin(lease.canonical_pages[i]);
    }
    for (const int id : lease.pages)
        unpin(id);
    lease.pages.clear();
    lease.canonical_pages.clear();
    lease.published = 0;
}

void DepPageCache::reset() {
    index_.clear();
    lru_.clear();
    free_.resize(pages_.size());
    std::iota(free_.rbegin(), free_.rend(), 0);
    for (auto& page : pages_)
        page = Page{};
    stats_.resident_pages = 0;
    ++stats_.epoch;
}

DepCacheStats DepPageCache::stats() const noexcept {
    return stats_;
}

}
