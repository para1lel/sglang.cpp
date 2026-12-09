#include "sglang/dep_page_cache.h"
#include "sglang/runtime/cache/prefix_payload.h"
#include "sglang/runtime/cache/sequence_cache_binding.h"
#include <algorithm>
#include <array>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#ifndef SGLANG_SEQUENCE_CACHE_RESOLVED_ONLY
namespace sglang::cache {
SglangCapabilityV1 builtin();
}
#endif
namespace sglang::decoder {
namespace {
struct Scope {
    SglangCapabilityV1 binding{};
    std::string_view sem;
};
Scope& scope() {
    thread_local Scope s;
    return s;
}
}
SequenceCacheScope::SequenceCacheScope(SglangCapabilityV1 b, std::string_view sem)
    : previous_(scope().binding), semantics_(scope().sem) {
    auto& s = scope();
    s.binding = sequence_cache_binding(b);
    if (!sem.empty())
        s.sem = sem;
}
SequenceCacheScope::~SequenceCacheScope() {
    scope() = {previous_, semantics_};
}
SglangCapabilityV1 sequence_cache_binding(SglangCapabilityV1 req) {
    if (req.api != nullptr)
        return req;
    if (const auto a = scope().binding; a.api)
        return a;
#ifdef SGLANG_SEQUENCE_CACHE_RESOLVED_ONLY
    throw std::invalid_argument("Missing sequence-cache provider binding");
#else
    return cache::builtin();
#endif
}
std::string_view sequence_cache_semantics() noexcept {
    return scope().sem;
}
const SglangSequenceCacheV1& sequence_cache_api(SglangCapabilityV1 b) {
    const auto* api = static_cast<const SglangSequenceCacheV1*>(b.api);
    if ((api == nullptr) || api->struct_size != sizeof(SglangSequenceCacheV1))
        throw std::invalid_argument("Incompatible sequence-cache capability");
    return *api;
}
SglangStringV1 cache_string(std::string_view t) noexcept {
    return {t.data(), t.size()};
}
void check_cache_status(int st, const SglangErrorV1& e) {
    if (st != 0)
        throw std::runtime_error(e.message);
}
PrefixCacheKeys::PrefixCacheKeys(const std::shared_ptr<const PrefixCacheKeys>& p)
    : binding_(p->binding_) {
    SglangErrorV1 e{};
    SglangCacheKeysV1* k = nullptr;
    check_cache_status(sequence_cache_api(binding_).fork_keys(p->keys_, &k, &e), e), keys_ = k;
}
PrefixCacheKeys::PrefixCacheKeys(const SglangCacheKeysV1* k, SglangCapabilityV1 b)
    : binding_(sequence_cache_binding(b)), keys_(k) {
    if (k == nullptr)
        throw std::invalid_argument("Missing prefix-cache key handle");
    sequence_cache_api(binding_).retain_keys(keys_);
}
PrefixCacheKeys::~PrefixCacheKeys() {
    if (binding_.api != nullptr)
        static_cast<const SglangSequenceCacheV1*>(binding_.api)->release_keys(keys_);
}
const SglangCacheKeysV1* PrefixCacheKeys::handle() const noexcept {
    return keys_;
}
SglangCapabilityV1 PrefixCacheKeys::binding() const noexcept {
    return binding_;
}
bool PrefixCacheKeys::matches_rank(int ws, int rk) const {
    return sequence_cache_api(binding_).matches_rank(keys_, ws, rk) != 0;
}
bool PrefixCacheKeys::same_prefix(const PrefixCacheKeys& o, int end) const {
    return binding_.api == o.binding_.api && binding_.context == o.binding_.context &&
           sequence_cache_api(binding_).same_prefix(keys_, o.keys_, end) != 0;
}
std::string PrefixCacheKeys::key(int end) const {
    SglangErrorV1 e{};
    std::array<char, 64> v{};
    const auto st = sequence_cache_api(binding_).key(keys_, end, v.data(), &e);
    if (st == SGLANG_CACHE_MISS)
        return {};
    return check_cache_status(st, e), std::string{v.data(), v.size()};
}
void PrefixCacheKeys::append(int tok) {
    SglangErrorV1 e{};
    check_cache_status(sequence_cache_api(binding_).append_key(keys_, tok, &e), e);
}
int PrefixCacheKeys::tokens() const {
    return sequence_cache_api(binding_).tokens(keys_, 0);
}
int PrefixCacheKeys::cacheable_tokens() const {
    return sequence_cache_api(binding_).tokens(keys_, 1);
}
}
namespace sglang::cache {
namespace {
using Sv = std::string_view;
using Toks = std::span<const int>;
using Spans = std::span<const DepMediaSpan>;
constexpr int kTok = dep_page_tokens;
constexpr uint64_t kInit = 14695981039346656037ULL;
constexpr uint64_t kPrime = 1099511628211ULL;
struct Block {
    Toks tokens;
    Sv salt;
    Spans media;
    int begin;
};
struct MediaKey {
    int offset;
    std::array<uint8_t, 32> digest;
};
struct Record {
    uint64_t key = 0;
    int parent = -1;
    uint64_t gen = 0;
    bool detached = false;
    std::string salt;
    std::array<int, kTok> tokens{};
    std::vector<MediaKey> media;
};
struct Page {
    std::unique_ptr<Record> rec;
    uint64_t used = 0;
    int pins = 0;
    int children = 0;
};
Spans page_media(Spans& m, int beg) {
    if (m.empty() || m.front().offset >= beg + kTok)
        return {};
    if (m.back().offset + m.back().length <= beg)
        return m = {}, Spans{};
    if (m.front().offset + m.front().length <= beg)
        m = m.subspan(std::ranges::partition_point(
                          m, [beg](const auto& s) { return s.offset + s.length <= beg; }) -
                      m.begin());
    return m.first(
        std::ranges::find_if(m, [beg](const auto& s) { return s.offset >= beg + kTok; }) -
        m.begin());
}
Toks tok_block(Toks p, Toks o, int idx, std::span<int, kTok> tmp) {
    const auto off = static_cast<std::size_t>(idx) * kTok;
    if (off + kTok <= p.size())
        return p.subspan(off, kTok);
    if (off >= p.size())
        return o.subspan(off - p.size(), kTok);
    const auto tail = std::ranges::copy(p.subspan(off), tmp.begin()).out;
    return std::copy_n(o.begin(), tmp.end() - tail, tail), tmp;
}
uint64_t bkey(uint64_t h, const Block& b) {
    for (const unsigned char c : b.salt)
        h = (h ^ c) * kPrime;
    for (const auto t : b.tokens)
        h = (h ^ static_cast<uint32_t>(t)) * kPrime;
    if (!b.media.empty()) {
        h = (h ^ b.media.size()) * kPrime;
        for (const auto& s : b.media) {
            h = (h ^ static_cast<uint32_t>(s.offset - b.begin)) * kPrime;
            for (const auto c : s.digest)
                h = (h ^ c) * kPrime;
        }
    }
    return h;
}
constexpr auto matches = [](const Record& r, const Block& b) {
    return r.salt == b.salt && std::ranges::equal(r.tokens, b.tokens) &&
           std::ranges::equal(r.media, b.media, [&](const auto& k, const auto& s) {
               return k.offset == s.offset - b.begin && k.digest == s.digest;
           });
};
}
struct DepPageCache::Impl {
    std::vector<Page> pages;
    std::vector<int> free;
    std::unordered_multimap<uint64_t, int> index;
    std::set<std::pair<uint64_t, int>> lru;
    DepCacheStats stats;
    uint64_t clock = 0;
    uint64_t key(int par, const Block& b) const {
        return bkey(par == -1 ? kInit : pages[par].rec->key, b);
    }
    int lookup(int par, const Block& b, uint64_t h) const {
        for (auto [i, e] = index.equal_range(h); i != e; ++i)
            if (const auto& r = *pages[i->second].rec; r.parent == par && matches(r, b))
                return i->second;
        return -1;
    }
    void leaf(int id, bool rm) {
        if (const auto& p = pages[id]; p.rec && p.pins == 0 && p.children == 0)
            rm ? (void)lru.erase({p.used, id}) : (void)lru.emplace(p.used, id);
    }
    void pin(int id) {
        leaf(id, true);
        auto& p = pages[id];
        if (p.pins++ == 0)
            ++stats.pinned_pages;
        p.used = ++clock;
    }
    void unpin(int id) {
        auto& p = pages[id];
        if (--p.pins != 0)
            return;
        --stats.pinned_pages, p.rec ? leaf(id, false) : free.push_back(id);
    }
    void evict() {
        const int id = lru.begin()->second;
        auto& p = pages[id];
        if (!p.rec->detached) {
            const auto [f, l] = index.equal_range(p.rec->key);
            index.erase(std::find_if(f, l, [id](const auto& r) { return r.second == id; }));
        }
        const int par = p.rec->parent;
        lru.erase(lru.begin()), p = Page{};
        if (par != -1)
            --pages[par].children, leaf(par, false);
        free.push_back(id), --stats.resident_pages, ++stats.evictions;
    }
    int insert(int id, int par, const Block& b, uint64_t h, bool det) {
        auto r = std::make_unique<Record>();
        r->key = h, r->parent = par, r->gen = stats.stores + 1, r->detached = det, r->salt = b.salt;
        std::ranges::copy(b.tokens, r->tokens.begin()), r->media.reserve(b.media.size());
        for (const auto& s : b.media)
            r->media.push_back({s.offset - b.begin, s.digest});
        if (!det)
            index.emplace(h, id);
        if (par != -1)
            leaf(par, true), ++pages[par].children;
        return pages[id].rec = std::move(r), ++stats.resident_pages, ++stats.stores, id;
    }
    DepPrefix match_media(DepMediaRoot rt, Toks toks, Sv salt, Spans m) const {
        DepPrefix pf(rt.tail, rt.pages, 0);
        int id = rt.tail;
        for (int i = rt.pages; i-- > 0;) {
            const int beg = i * kTok;
            auto sp = m;
            const auto& p = pages[id];
            if (!matches(*p.rec,
                         {toks.subspan(beg, kTok), i == 0 ? salt : Sv{}, page_media(sp, beg), beg}))
                return {};
            pf.unpinned += static_cast<int>(p.pins == 0), id = p.rec->parent;
        }
        return pf;
    }
    void pub(DepPageLease& l, Toks pr, Toks out, Sv salt, int end, Spans m, bool det) {
        const int n = end / kTok;
        l.canonical_pages.reserve(n);
        int par = l.canonical_pages.empty() ? -1 : l.canonical_pages.back();
        std::array<int, kTok> tmp{};
        for (int i = l.published; i < n; ++i) {
            const int beg = i * kTok;
            const Block b{
                tok_block(pr, out, i, tmp),
                i == 0 ? salt : Sv{},
                page_media(m, beg),
                beg,
            };
            const auto h = key(par, b);
            int id = det ? -1 : lookup(par, b, h);
            id = id == -1 ? insert(l.pages[i], par, b, h, det) : (pin(id), id);
            par = id, l.canonical_pages.push_back(id), ++l.published;
        }
    }
};
DepPageCache::DepPageCache(int cap) : impl_(std::make_unique<Impl>()) {
    impl_->pages.resize(cap), impl_->free.resize(cap);
    std::iota(impl_->free.rbegin(), impl_->free.rend(), 0), impl_->stats.capacity = cap;
}
DepPageCache::~DepPageCache() = default;
DepPageCache::DepPageCache(DepPageCache&&) noexcept = default;
DepPageCache& DepPageCache::operator=(DepPageCache&&) noexcept = default;
DepPrefix DepPageCache::probe(Toks toks, Sv salt, int lim, Spans m) const {
    DepPrefix pf;
    for (int row = 0; row <= lim - kTok; row += kTok) {
        const Block b{toks.subspan(row, kTok), row == 0 ? salt : Sv{}, page_media(m, row), row};
        const int nxt = impl_->lookup(pf.tail, b, impl_->key(pf.tail, b));
        if (nxt == -1)
            break;
        pf.tail = nxt, ++pf.pages, pf.unpinned += static_cast<int>(impl_->pages[nxt].pins == 0);
    }
    return pf;
}
DepMediaRoot DepPageCache::media_root(const DepPageLease& l, int n) const {
    return {l.pages[n - 1], n, impl_->pages[l.pages[n - 1]].rec->gen};
}
bool DepPageCache::live(DepMediaRoot r) const noexcept {
    if (r.tail < 0)
        return false;
    const auto& rec = impl_->pages[r.tail].rec;
    return rec && rec->detached && rec->gen == r.generation;
}
DepMediaMatch DepPageCache::probe_media(Toks toks, Sv salt, int lim, Spans m,
                                        std::span<const DepMediaRoot> rts) const {
    int last = 0;
    for (const auto r : rts)
        if (r.pages <= lim / kTok && live(r))
            last = std::max(last, r.pages);
    DepMediaMatch res;
    auto sp = m;
    uint64_t h = kInit;
    for (int i = 0; i < last; ++i) {
        const int beg = i * kTok;
        h = bkey(h, {toks.subspan(beg, kTok), i == 0 ? salt : Sv{}, page_media(sp, beg), beg});
        for (size_t s = 0; s < rts.size(); ++s) {
            const auto r = rts[s];
            if (r.pages != i + 1 || !live(r) || impl_->pages[r.tail].rec->key != h)
                continue;
            if (const auto pf = impl_->match_media(r, toks, salt, m); pf.pages != 0) {
                res = {pf, static_cast<int>(s)};
                break;
            }
        }
    }
    return res;
}
bool DepPageCache::acquire(DepPrefix pf, int n, DepPageLease& l) {
    auto& d = *impl_;
    if (std::max(0, n - pf.pages) + pf.unpinned > d.stats.capacity - d.stats.pinned_pages)
        return false;
    l.pages.resize(pf.pages), l.canonical_pages.resize(pf.pages);
    int t = pf.tail;
    for (int i = pf.pages; i-- > 0;)
        l.pages[i] = l.canonical_pages[i] = t, t = d.pages[t].rec->parent;
    for (const int id : l.pages)
        d.pin(id);
    if (l.published = pf.pages; !reserve(l, n))
        return release(l), false;
    return true;
}
bool DepPageCache::reserve(DepPageLease& l, int n) {
    auto& d = *impl_;
    const int need = n - static_cast<int>(l.pages.size());
    if (need <= 0)
        return true;
    if (need > d.stats.capacity - d.stats.pinned_pages)
        return false;
    l.pages.reserve(n);
    while (static_cast<int>(d.free.size()) < need)
        d.evict();
    for (int i = 0; i < need; ++i) {
        const int id = d.free.back();
        d.free.pop_back(), d.pin(id), l.pages.push_back(id);
    }
    return true;
}
void DepPageCache::trim(DepPageLease& l, int n) {
    n = std::max(n, l.published);
    while (static_cast<int>(l.pages.size()) > n)
        impl_->unpin(l.pages.back()), l.pages.pop_back();
}
void DepPageCache::publish(DepPageLease& l, Toks pr, Toks out, Sv salt, int end, Spans m) {
    impl_->pub(l, pr, out, salt, end, m, false);
}
void DepPageCache::publish_media(DepPageLease& l, Toks pr, Sv salt, int end, Spans m) {
    impl_->pub(l, pr, {}, salt, end, m, true);
}
void DepPageCache::release(DepPageLease& l) {
    for (int i = 0; i < l.published; ++i)
        if (l.canonical_pages[i] != l.pages[i])
            impl_->unpin(l.canonical_pages[i]);
    for (const int id : l.pages)
        impl_->unpin(id);
    l.pages.clear(), l.canonical_pages.clear(), l.published = 0;
}
void DepPageCache::reset() {
    auto& d = *impl_;
    d.index.clear(), d.lru.clear(), d.free.resize(d.pages.size());
    std::iota(d.free.rbegin(), d.free.rend(), 0);
    for (auto& p : d.pages)
        p = Page{};
    d.stats.resident_pages = 0, ++d.stats.epoch;
}
DepCacheStats DepPageCache::stats() const noexcept {
    return impl_->stats;
}
}
