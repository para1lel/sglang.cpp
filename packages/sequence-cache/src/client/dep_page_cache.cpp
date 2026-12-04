#include "sglang/dep_page_cache.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace sglang::cache {
namespace {

constexpr uint64_t initial_key = 14695981039346656037ULL;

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
    return block_key(parent == -1 ? initial_key : pages_[parent].record->key, block);
}

uint64_t DepPageCache::block_key(uint64_t hash, const Block& block) {
    constexpr uint64_t prime = 1099511628211ULL;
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

bool DepPageCache::matches(const Record& record, const Block& block) {
    return record.salt == block.salt && std::ranges::equal(record.tokens, block.tokens) &&
           std::ranges::equal(record.media, block.media, [&](const auto& key, const auto& span) {
               return key.offset == span.offset - block.begin && key.digest == span.digest;
           });
}

int DepPageCache::lookup(int parent, const Block& block, uint64_t hash) const {
    const auto [first, last] = index_.equal_range(hash);
    for (auto i = first; i != last; ++i) {
        const auto& record = *pages_[i->second].record;
        if (record.parent == parent && matches(record, block))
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

DepMediaRoot DepPageCache::media_root(const DepPageLease& lease, int count) const {
    const int tail = lease.pages[count - 1];
    return {tail, count, pages_[tail].record->generation};
}

bool DepPageCache::live(DepMediaRoot root) const noexcept {
    if (root.tail < 0)
        return false;
    const auto& record = pages_[root.tail].record;
    return record && record->detached && record->generation == root.generation;
}

DepPrefix DepPageCache::match_media(DepMediaRoot root, std::span<const int> tokens,
                                    std::string_view salt,
                                    std::span<const DepMediaSpan> media) const {
    DepPrefix prefix{.tail = root.tail, .pages = root.pages};
    int id = root.tail;
    for (int i = root.pages; i-- > 0;) {
        const int begin = i * dep_page_tokens;
        auto spans = media;
        const Block block{
            tokens.subspan(begin, dep_page_tokens),
            i == 0 ? salt : std::string_view{},
            page_media(spans, begin),
            begin,
        };
        const auto& page = pages_[id];
        if (!matches(*page.record, block))
            return {};
        prefix.unpinned += static_cast<int>(page.pins == 0);
        id = page.record->parent;
    }
    return prefix;
}

DepMediaMatch DepPageCache::probe_media(std::span<const int> tokens, std::string_view salt,
                                        int limit, std::span<const DepMediaSpan> media,
                                        std::span<const DepMediaRoot> roots) const {
    int last = 0;
    for (const auto root : roots) {
        if (root.pages <= limit / dep_page_tokens && live(root))
            last = std::max(last, root.pages);
    }
    DepMediaMatch match;
    auto spans = media;
    uint64_t hash = initial_key;
    for (int i = 0; i < last; ++i) {
        const int begin = i * dep_page_tokens;
        const Block block{
            tokens.subspan(begin, dep_page_tokens),
            i == 0 ? salt : std::string_view{},
            page_media(spans, begin),
            begin,
        };
        hash = block_key(hash, block);
        for (size_t slot = 0; slot < roots.size(); ++slot) {
            const auto root = roots[slot];
            if (root.pages != i + 1 || !live(root) || pages_[root.tail].record->key != hash)
                continue;
            const auto prefix = match_media(root, tokens, salt, media);
            if (prefix.pages != 0) {
                match = {prefix, static_cast<int>(slot)};
                break;
            }
        }
    }
    return match;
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
    if (!page.record->detached) {
        const auto [first, last] = index_.equal_range(page.record->key);
        const auto entry =
            std::find_if(first, last, [id](const auto& row) { return row.second == id; });
        index_.erase(entry);
    }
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
    if (!acquire(prefix, request.page_count, lease))
        return false;
    hit = prefix.pages * dep_page_tokens;
    return true;
}

bool DepPageCache::acquire(DepPrefix prefix, int page_count, DepPageLease& lease) {
    if (std::max(0, page_count - prefix.pages) + prefix.unpinned >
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
    if (!reserve(lease, page_count)) {
        release(lease);
        return false;
    }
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

int DepPageCache::insert(int id, int parent, const Block& block, uint64_t hash, bool detached) {
    auto record = std::make_unique<Record>();
    record->key = hash;
    record->parent = parent;
    record->generation = stats_.stores + 1;
    record->detached = detached;
    record->salt = block.salt;
    std::ranges::copy(block.tokens, record->tokens.begin());
    record->media.reserve(block.media.size());
    for (const auto& span : block.media)
        record->media.push_back({span.offset - block.begin, span.digest});
    if (!detached)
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
    publish(lease, prompt, output, salt, end, media, false);
}

void DepPageCache::publish_media(DepPageLease& lease, std::span<const int> prompt,
                                 std::string_view salt, int end,
                                 std::span<const DepMediaSpan> media) {
    publish(lease, prompt, {}, salt, end, media, true);
}

void DepPageCache::publish(DepPageLease& lease, std::span<const int> prompt,
                           std::span<const int> output, std::string_view salt, int end,
                           std::span<const DepMediaSpan> media, bool detached) {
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
        int id = detached ? -1 : lookup(parent, block, hash);
        if (id == -1)
            id = insert(lease.pages[i], parent, block, hash, detached);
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
