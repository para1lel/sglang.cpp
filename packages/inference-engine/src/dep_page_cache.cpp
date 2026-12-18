#include "sglang/inference_engine/dep_page_cache.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <numeric>
#include <set>
#include <string>
#include <unordered_map>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    #include <immintrin.h>
#endif
namespace sglang::engine::cache {
namespace {
using Sv = std::string_view;
using Toks = std::span<const int>;
using Spans = std::span<const DepMediaSpan>;
constexpr int kTok = dep_page_tokens;
constexpr uint64_t kInit = 14695981039346656037ULL;
constexpr uint64_t kPrime = 1099511628211ULL;
constexpr Sv kExtLayout = "ds-v41-kv256-v1";
constexpr std::array<uint32_t, 64> kShaK{
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U,
    0xab1c5ed5U, 0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU,
    0x9bdc06a7U, 0xc19bf174U, 0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU,
    0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU, 0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
    0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU,
    0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U, 0xa2bfe8a1U, 0xa81a664bU,
    0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U, 0x19a4c116U,
    0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U,
    0xc67178f2U,
};
constexpr uint32_t rotr32(uint32_t x, unsigned n) noexcept {
    return (x >> n) | (x << (32U - n));
}
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("sha,sse4.1"))) __m128i sha_add32(__m128i a, __m128i b) noexcept {
    auto va = std::bit_cast<std::array<uint32_t, 4>>(a);
    const auto vb = std::bit_cast<std::array<uint32_t, 4>>(b);
    for (int i = 0; i < 4; ++i)
        va[i] += vb[i];
    return std::bit_cast<__m128i>(va);
}
__attribute__((target("sha,sse4.1"))) __m128i sha_load_w(const uint8_t* blk, int off,
                                                         __m128i shuf) noexcept {
    return _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + off)), shuf);
}
__attribute__((target("sha,sse4.1"))) void sha_rounds4(__m128i& abef, __m128i& cdgh, __m128i msg,
                                                       int ki) noexcept {
    const __m128i wk =
        sha_add32(msg, _mm_loadu_si128(reinterpret_cast<const __m128i*>(kShaK.data() + ki)));
    cdgh = _mm_sha256rnds2_epu32(cdgh, abef, wk);
    abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32(wk, 0x0E));
}
__attribute__((target("sha,sse4.1"))) __m128i sha_next_msg(__m128i m0, __m128i m1, __m128i m2,
                                                           __m128i m3) noexcept {
    m0 = _mm_sha256msg1_epu32(m0, m1);
    m0 = sha_add32(m0, _mm_alignr_epi8(m3, m2, 4));
    return _mm_sha256msg2_epu32(m0, m3);
}
__attribute__((target("sha,sse4.1"))) void sha256_compress_ni(std::array<uint32_t, 8>& state,
                                                              const uint8_t* blk) noexcept {
    const __m128i shuf = _mm_set_epi64x(0x0c0d0e0f08090a0bLL, 0x0405060700010203LL);
    const __m128i s0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(state.data()));
    const __m128i s1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(state.data() + 4));
    __m128i abef = _mm_unpackhi_epi64(_mm_shuffle_epi32(s1, 0x1B), _mm_shuffle_epi32(s0, 0x1B));
    __m128i cdgh = _mm_unpacklo_epi64(_mm_shuffle_epi32(s1, 0x1B), _mm_shuffle_epi32(s0, 0x1B));
    const __m128i abef_save = abef;
    const __m128i cdgh_save = cdgh;
    __m128i m0 = sha_load_w(blk, 0, shuf);
    __m128i m1 = sha_load_w(blk, 16, shuf);
    __m128i m2 = sha_load_w(blk, 32, shuf);
    __m128i m3 = sha_load_w(blk, 48, shuf);
    sha_rounds4(abef, cdgh, m0, 0);
    sha_rounds4(abef, cdgh, m1, 4);
    sha_rounds4(abef, cdgh, m2, 8);
    sha_rounds4(abef, cdgh, m3, 12);
    for (int k = 16; k < 64; k += 16) {
        m0 = sha_next_msg(m0, m1, m2, m3);
        sha_rounds4(abef, cdgh, m0, k);
        m1 = sha_next_msg(m1, m2, m3, m0);
        sha_rounds4(abef, cdgh, m1, k + 4);
        m2 = sha_next_msg(m2, m3, m0, m1);
        sha_rounds4(abef, cdgh, m2, k + 8);
        m3 = sha_next_msg(m3, m0, m1, m2);
        sha_rounds4(abef, cdgh, m3, k + 12);
    }
    abef = sha_add32(abef, abef_save);
    cdgh = sha_add32(cdgh, cdgh_save);
    const __m128i out0 = _mm_shuffle_epi32(_mm_unpackhi_epi64(cdgh, abef), 0x1B);
    const __m128i out1 = _mm_shuffle_epi32(_mm_unpacklo_epi64(cdgh, abef), 0x1B);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(state.data()), out0);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(state.data() + 4), out1);
}
bool has_sha_ni() noexcept {
    static const bool supported = __builtin_cpu_supports("sha") && __builtin_cpu_supports("sse4.1");
    return supported;
}
#endif
struct Sha256 {
    std::array<uint32_t, 8> state{
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U,
    };
    std::array<uint8_t, 64> buf{};
    std::size_t buf_len = 0;
    uint64_t total_bytes = 0;
    void compress_scalar(const uint8_t* blk) noexcept {
        std::array<uint32_t, 64> w{};
        for (std::size_t i = 0; i < 16; ++i)
            w[i] = (static_cast<uint32_t>(blk[i * 4]) << 24U) |
                   (static_cast<uint32_t>(blk[(i * 4) + 1]) << 16U) |
                   (static_cast<uint32_t>(blk[(i * 4) + 2]) << 8U) |
                   static_cast<uint32_t>(blk[(i * 4) + 3]);
        for (std::size_t i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3U);
            const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10U);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0];
        uint32_t b = state[1];
        uint32_t c = state[2];
        uint32_t d = state[3];
        uint32_t e = state[4];
        uint32_t f = state[5];
        uint32_t g = state[6];
        uint32_t h = state[7];
        for (std::size_t i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + s1 + ch + kShaK[i] + w[i];
            const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;
            h = g, g = f, f = e, e = d + t1, d = c, c = b, b = a, a = t1 + t2;
        }
        state[0] += a, state[1] += b, state[2] += c, state[3] += d;
        state[4] += e, state[5] += f, state[6] += g, state[7] += h;
    }
    void compress(const uint8_t* blk) noexcept {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (has_sha_ni()) {
            sha256_compress_ni(state, blk);
            return;
        }
#endif
        compress_scalar(blk);
    }
    void update(const uint8_t* data, std::size_t len) noexcept {
        total_bytes += len;
        std::size_t off = 0;
        if (buf_len != 0) {
            const std::size_t take = std::min(len, 64 - buf_len);
            std::memcpy(buf.data() + buf_len, data, take);
            buf_len += take;
            off += take;
            if (buf_len == 64) {
                compress(buf.data());
                buf_len = 0;
            }
        }
        while (off + 64 <= len) {
            compress(data + off);
            off += 64;
        }
        if (off < len) {
            buf_len = len - off;
            std::memcpy(buf.data(), data + off, buf_len);
        }
    }
    void update_u32_le(uint32_t v) noexcept {
        const std::array<uint8_t, 4> b{
            static_cast<uint8_t>(v & 0xffU),
            static_cast<uint8_t>((v >> 8U) & 0xffU),
            static_cast<uint8_t>((v >> 16U) & 0xffU),
            static_cast<uint8_t>((v >> 24U) & 0xffU),
        };
        update(b.data(), b.size());
    }
    void update_str(Sv s) noexcept {
        update_u32_le(static_cast<uint32_t>(s.size()));
        if (!s.empty())
            update(reinterpret_cast<const uint8_t*>(s.data()), s.size());
    }
    void update_tokens(Toks toks) noexcept {
        if constexpr (std::endian::native == std::endian::little && sizeof(int) == 4) {
            update(reinterpret_cast<const uint8_t*>(toks.data()), toks.size() * 4);
            return;
        }
        std::array<uint8_t, static_cast<std::size_t>(kTok) * 4> raw{};
        for (std::size_t i = 0; i < toks.size(); ++i) {
            const auto v = static_cast<uint32_t>(toks[i]);
            raw[i * 4] = static_cast<uint8_t>(v & 0xffU);
            raw[(i * 4) + 1] = static_cast<uint8_t>((v >> 8U) & 0xffU);
            raw[(i * 4) + 2] = static_cast<uint8_t>((v >> 16U) & 0xffU);
            raw[(i * 4) + 3] = static_cast<uint8_t>((v >> 24U) & 0xffU);
        }
        update(raw.data(), toks.size() * 4);
    }
    SglangKvKeyV1 finish() noexcept {
        const uint64_t bits = total_bytes * 8ULL;
        const uint8_t pad_one = 0x80U;
        update(&pad_one, 1);
        const std::array<uint8_t, 64> zeros{};
        if (buf_len > 56)
            update(zeros.data(), 64 - buf_len);
        if (buf_len < 56)
            update(zeros.data(), 56 - buf_len);
        std::array<uint8_t, 8> len_be{};
        for (std::size_t i = 0; i < 8; ++i)
            len_be[i] = static_cast<uint8_t>((bits >> (56U - (i * 8U))) & 0xffU);
        update(len_be.data(), len_be.size());
        SglangKvKeyV1 out{};
        for (std::size_t i = 0; i < 8; ++i) {
            out.bytes[i * 4] = static_cast<uint8_t>((state[i] >> 24U) & 0xffU);
            out.bytes[(i * 4) + 1] = static_cast<uint8_t>((state[i] >> 16U) & 0xffU);
            out.bytes[(i * 4) + 2] = static_cast<uint8_t>((state[i] >> 8U) & 0xffU);
            out.bytes[(i * 4) + 3] = static_cast<uint8_t>(state[i] & 0xffU);
        }
        return out;
    }
};
struct Page0Seed {
    Sv cache_id;
    Sv salt;
};
SglangKvKeyV1 hash_page0(Page0Seed seed, Toks toks) noexcept {
    Sha256 h;
    h.update_str(kExtLayout);
    h.update_u32_le(static_cast<uint32_t>(kTok));
    h.update_str(seed.cache_id);
    h.update_str(seed.salt);
    h.update_tokens(toks);
    return h.finish();
}
SglangKvKeyV1 hash_next_page(const SglangKvKeyV1& parent, Toks toks) noexcept {
    Sha256 h;
    h.update(parent.bytes, SGLANG_KVCACHE_KEY_BYTES);
    h.update_tokens(toks);
    return h.finish();
}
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
    bool has_ext_key = false;
    SglangKvKeyV1 ext_key{};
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
    std::string cache_identity;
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
        if (!det && b.media.empty()) {
            if (par == -1) {
                r->ext_key = hash_page0({cache_identity, b.salt}, b.tokens);
                r->has_ext_key = true;
            } else if (pages[par].rec && pages[par].rec->has_ext_key) {
                r->ext_key = hash_next_page(pages[par].rec->ext_key, b.tokens);
                r->has_ext_key = true;
            }
        }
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
    void pub(DepPageLease& l, Toks pr, Toks out, Sv salt, int end, Spans m, bool det,
             std::vector<DepPublishedPage>* newly_created) {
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
            if (id == -1) {
                id = insert(l.pages[i], par, b, h, det);
                if (!det && newly_created != nullptr && pages[id].rec->has_ext_key)
                    newly_created->push_back({id, pages[id].rec->ext_key});
            } else {
                pin(id);
            }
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
void DepPageCache::set_cache_identity(Sv identity) {
    impl_->cache_identity.assign(identity.data(), identity.size());
}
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
bool DepPageCache::reserve_for_staging(int need, int decode_headroom,
                                       std::vector<int32_t>& out_pages) {
    out_pages.clear();
    if (need <= 0)
        return true;
    auto& d = *impl_;
    const int64_t avail =
        static_cast<int64_t>(d.stats.capacity) - static_cast<int64_t>(d.stats.pinned_pages);
    const int64_t req = static_cast<int64_t>(need) + std::max<int64_t>(0, decode_headroom);
    if (avail < req)
        return false;
    out_pages.reserve(static_cast<std::size_t>(need));
    while (static_cast<int>(d.free.size()) < need)
        d.evict();
    for (int i = 0; i < need; ++i) {
        const int id = d.free.back();
        d.free.pop_back(), d.pin(id), out_pages.push_back(id);
    }
    return true;
}
void DepPageCache::free_staging_pages(std::span<const int32_t> pages) {
    for (const int32_t id : pages)
        impl_->unpin(id);
}
void DepPageCache::pin_chain(int id) {
    auto& d = *impl_;
    for (int cur = id; cur >= 0 && cur < static_cast<int>(d.pages.size());) {
        d.pin(cur);
        cur = d.pages[cur].rec ? d.pages[cur].rec->parent : -1;
    }
}
void DepPageCache::unpin_chain(int id) {
    auto& d = *impl_;
    for (int cur = id; cur >= 0 && cur < static_cast<int>(d.pages.size());) {
        const int par = d.pages[cur].rec ? d.pages[cur].rec->parent : -1;
        d.unpin(cur);
        cur = par;
    }
}
void DepPageCache::compute_suffix_keys(DepPrefix base, Toks toks, Sv salt, int start_page,
                                       int page_count, std::vector<SglangKvKeyV1>& out_keys) const {
    out_keys.clear();
    if (page_count <= 0)
        return;
    const auto& d = *impl_;
    out_keys.reserve(static_cast<std::size_t>(page_count));
    SglangKvKeyV1 cur{};
    int idx = 0;
    if (start_page > 0 && base.pages == start_page && base.tail >= 0 &&
        base.tail < static_cast<int>(d.pages.size()) && d.pages[base.tail].rec &&
        d.pages[base.tail].rec->has_ext_key) {
        cur = d.pages[base.tail].rec->ext_key;
        idx = start_page;
    }
    const int end_page = start_page + page_count;
    for (; idx < end_page; ++idx) {
        const auto slice = toks.subspan(static_cast<std::size_t>(idx) * kTok, kTok);
        cur = idx == 0 ? hash_page0({d.cache_identity, salt}, slice) : hash_next_page(cur, slice);
        if (idx >= start_page)
            out_keys.push_back(cur);
    }
}
void DepPageCache::extend_suffix_keys(const SglangKvKeyV1& prev_key, Toks toks, int start_page,
                                      int page_count, std::vector<SglangKvKeyV1>& out_keys) {
    if (page_count <= 0)
        return;
    SglangKvKeyV1 cur = prev_key;
    out_keys.reserve(out_keys.size() + static_cast<std::size_t>(page_count));
    const int end_page = start_page + page_count;
    for (int idx = start_page; idx < end_page; ++idx) {
        const auto slice = toks.subspan(static_cast<std::size_t>(idx) * kTok, kTok);
        cur = hash_next_page(cur, slice);
        out_keys.push_back(cur);
    }
}
DepPrefix DepPageCache::install_external_pages(DepPrefix base, Toks toks, Sv salt,
                                               std::span<const int32_t> phys_ids,
                                               std::vector<int32_t>& installed_chain) {
    auto& d = *impl_;
    const int k = static_cast<int>(phys_ids.size());
    installed_chain.assign(static_cast<std::size_t>(base.pages) + static_cast<std::size_t>(k), -1);
    int t = base.tail;
    for (int i = base.pages; i-- > 0;) {
        installed_chain[static_cast<std::size_t>(i)] = t;
        t = d.pages[t].rec->parent;
    }
    int par = base.pages > 0 ? base.tail : -1;
    for (int i = 0; i < k; ++i) {
        const int pg_idx = base.pages + i;
        const int beg = pg_idx * kTok;
        const Block b{
            toks.subspan(static_cast<std::size_t>(beg), kTok),
            pg_idx == 0 ? salt : Sv{},
            {},
            beg,
        };
        const uint64_t h = d.key(par, b);
        const int existing = d.lookup(par, b, h);
        int chosen = -1;
        if (existing != -1) {
            d.unpin(phys_ids[static_cast<std::size_t>(i)]);
            d.pin(existing);
            chosen = existing;
        } else {
            chosen = d.insert(phys_ids[static_cast<std::size_t>(i)], par, b, h, false);
            d.pages[chosen].used = ++d.clock;
        }
        installed_chain[static_cast<std::size_t>(pg_idx)] = chosen;
        par = chosen;
    }
    return DepPrefix{par, base.pages + k, 0};
}
void DepPageCache::trim(DepPageLease& l, int n) {
    n = std::max(n, l.published);
    while (static_cast<int>(l.pages.size()) > n)
        impl_->unpin(l.pages.back()), l.pages.pop_back();
}
void DepPageCache::publish(DepPageLease& l, Toks pr, Toks out, Sv salt, int end, Spans m,
                           std::vector<DepPublishedPage>* newly_created) {
    impl_->pub(l, pr, out, salt, end, m, false, newly_created);
}
void DepPageCache::publish_media(DepPageLease& l, Toks pr, Sv salt, int end, Spans m) {
    impl_->pub(l, pr, {}, salt, end, m, true, nullptr);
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
uint64_t DepPageCache::page_generation(int id) const noexcept {
    const auto& d = *impl_;
    if (id < 0 || id >= static_cast<int>(d.pages.size()) || !d.pages[id].rec)
        return 0;
    return d.pages[id].rec->gen;
}
bool DepPageCache::revalidate_prefix(DepPrefix& pf, uint64_t tail_gen,
                                     bool detached) const noexcept {
    if (pf.pages == 0)
        return pf.tail == -1 && pf.unpinned == 0;
    const auto& d = *impl_;
    if (pf.tail < 0 || pf.tail >= static_cast<int>(d.pages.size()))
        return false;
    const auto& tail_rec = d.pages[pf.tail].rec;
    if (!tail_rec || tail_rec->detached != detached || tail_rec->gen != tail_gen)
        return false;
    int unpinned = 0;
    int cur = pf.tail;
    for (int i = 0; i < pf.pages; ++i) {
        if (cur < 0 || cur >= static_cast<int>(d.pages.size()) || !d.pages[cur].rec)
            return false;
        unpinned += static_cast<int>(d.pages[cur].pins == 0);
        cur = d.pages[cur].rec->parent;
    }
    if (cur != -1)
        return false;
    pf.unpinned = unpinned;
    return true;
}
DepCacheStats DepPageCache::stats() const noexcept {
    return impl_->stats;
}
}
