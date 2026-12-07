#include "sglang/runtime/cache/mxfp8_cache_geometry.h"
#include "sglang/sequence_cache/detail/cache.h"
#include <openssl/evp.h>
#include <algorithm>
#include <array>
#include <climits>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>
SglangCacheKeysV1::SglangCacheKeysV1(sglang::cache::Provider& p,
                                     std::shared_ptr<sglang::cache::PrefixCacheKeys> k)
    : ProviderRef(p), keys(std::move(k)) {
}
namespace sglang::cache {
namespace {
constexpr int kChunk = 512;
using U = std::size_t;
using Lk = std::scoped_lock<std::mutex>;
using Digest = std::array<char, 32>;
using Keys = SglangCacheKeysV1;
using Slab = SglangCacheSlabV1;
using Err = SglangErrorV1;
constexpr auto pbytes = [](int h) { return static_cast<U>(h) * mxfp8_head_dim * mxfp8_page_size; };
constexpr auto sbytes = [](int h) { return static_cast<U>(h) * mxfp8_groups * mxfp8_page_size; };
constexpr auto str_eq = [](SglangStringV1 a, SglangStringV1 b) {
    return a.data && b.data && a.size != 0 && a.size == b.size &&
           std::string_view(a.data, a.size) == std::string_view(b.data, b.size);
};
constexpr auto chk_mem = [](int st, const Err& e, const char* fb = "") {
    if (st != 0)
        throw std::runtime_error(e.message[0] ? e.message : fb);
};
struct DigestCtx {
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx;
    DigestCtx() : ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free) {
        const std::unique_ptr<EVP_MD, decltype(&EVP_MD_free)> md(
            EVP_MD_fetch(nullptr, "SHA256", nullptr), EVP_MD_free);
        if (!md || !ctx || EVP_DigestInit_ex2(ctx.get(), md.get(), nullptr) != 1)
            throw std::runtime_error("Cannot initialize prefix SHA-256 digest");
    }
    Digest hash(std::string_view b) const {
        Digest out;
        unsigned len = 0;
        if (EVP_DigestInit_ex2(ctx.get(), nullptr, nullptr) != 1 ||
            EVP_DigestUpdate(ctx.get(), b.data(), b.size()) != 1 ||
            EVP_DigestFinal_ex(ctx.get(), reinterpret_cast<unsigned char*>(out.data()), &len) !=
                1 ||
            len != out.size())
            throw std::runtime_error("Cannot compute prefix SHA-256 digest");
        return out;
    }
};
constexpr auto sha256 = [](std::string_view b, const DigestCtx* ctx = nullptr) {
    if (ctx)
        return ctx->hash(b);
    Digest out;
    U len = 0;
    if (EVP_Q_digest(nullptr, "SHA256", nullptr, b.data(), b.size(),
                     reinterpret_cast<unsigned char*>(out.data()), &len) != 1 ||
        len != out.size())
        throw std::runtime_error("Cannot compute prefix SHA-256 digest");
    return out;
};
struct KeysImpl final : PrefixCacheKeys {
    std::shared_ptr<const KeysImpl> prefix;
    int prefix_size = 0;
    std::vector<Digest> keys;
    int tokens = 0;
    int next_pos = 0;
    int world = 0;
    int rank = 0;
    int kv_heads = 0;
    int layers = 0;
    int max_tokens = 0;
    explicit KeysImpl(const SglangCacheKeysInitV1& in)
        : world(in.world_size), rank(in.rank), kv_heads(in.kv_heads), layers(in.target_layers),
          max_tokens(in.max_tokens) {
        req(max_tokens > 0 && max_tokens <= INT_MAX - kChunk && in.token_count >= 0 &&
                in.token_count <= max_tokens && in.next_position >= 0 && world > 0 &&
                world <= SGLANG_SEQUENCE_CACHE_MAX_RANKS && rank >= 0 && rank < world &&
                kv_heads > 0 && layers > 0 && in.row_count <= static_cast<U>(in.token_count) &&
                ((in.tokens != nullptr) || (in.rows != nullptr) || in.row_count == 0),
            "Invalid prefix key geometry");
        keys.reserve(in.row_count + 1);
        const DigestCtx ctx;
        keys.push_back(ctx.hash(sv(in.domain)));
        for (U i = 0; i < in.row_count; ++i)
            if (const int p = static_cast<int>(i); in.rows == nullptr)
                append_row(in.tokens[i], {p, p, p}, {}, -1, &ctx);
            else
                append_row(in.rows[i].token,
                           {in.rows[i].position[0], in.rows[i].position[1], in.rows[i].position[2]},
                           sv(in.rows[i].media_identity), in.rows[i].feature_row, &ctx);
        tokens = in.token_count, next_pos = in.next_position;
    }
    explicit KeysImpl(std::shared_ptr<const KeysImpl> p)
        : prefix(std::move(p)), prefix_size(prefix->cacheable() + 1), tokens(prefix->tokens),
          next_pos(prefix->next_pos), world(prefix->world), rank(prefix->rank),
          kv_heads(prefix->kv_heads), layers(prefix->layers), max_tokens(prefix->max_tokens) {
    }
    int cacheable() const override {
        return prefix_size + static_cast<int>(keys.size()) - 1;
    }
    const Digest& digest(int end) const {
        const auto* k = this;
        while (end < k->prefix_size)
            k = k->prefix.get();
        return k->keys[end - k->prefix_size];
    }
    bool matches_rank(int w, int r) const override {
        return world == w && rank == r;
    }
    bool same_prefix(const PrefixCacheKeys& o, int end) const override {
        const auto& x = dynamic_cast<const KeysImpl&>(o);
        return matches_rank(x.world, x.rank) && kv_heads == x.kv_heads && layers == x.layers &&
               end >= 0 && end <= cacheable() && end <= x.cacheable() &&
               digest(end) == x.digest(end);
    }
    std::string key(int end) const override {
        if (end < 0 || end > cacheable())
            return {};
        constexpr std::string_view hex = "0123456789abcdef";
        const auto& d = digest(end);
        std::string out(64, '\0');
        for (U i = 0; i < d.size(); ++i)
            out[i * 2] = hex[static_cast<unsigned char>(d[i]) >> 4],
                    out[(i * 2) + 1] = hex[static_cast<unsigned char>(d[i]) & 0xf];
        return out;
    }
    void append_row(int tok, std::array<int, 3> pos, std::string_view media, int feat,
                    const DigestCtx* ctx = nullptr) {
        constexpr U fixed = Digest{}.size() + (U{5} * 4);
        std::array<char, fixed + 64> buf{};
        req(media.size() <= buf.size() - fixed, "Invalid prefix media identity");
        const auto& prev = digest(cacheable());
        char* out = std::copy(prev.begin(), prev.end(), buf.begin());
        for (int const v : {tok, pos[0], pos[1], pos[2], feat})
            for (unsigned sh = 0; sh < 32; sh += 8)
                *out++ = static_cast<char>(static_cast<std::uint32_t>(v) >> sh);
        std::copy(media.begin(), media.end(), out),
            keys.push_back(sha256({buf.data(), fixed + media.size()}, ctx));
    }
    void append(int tok) {
        if (tokens >= max_tokens || next_pos == INT_MAX)
            throw std::length_error("Prefix keys exceed token capacity");
        if (tokens == cacheable())
            append_row(tok, {next_pos, next_pos, next_pos}, {}, -1);
        ++tokens, ++next_pos;
    }
};
constexpr auto guard = [](Err* err, auto&& fn) noexcept -> int {
    try {
        if constexpr (std::is_void_v<decltype(fn())>)
            return fn(), 0;
        else
            return fn();
    } catch (const std::exception& e) {
        return failure(err, e.what());
    } catch (...) {
        return failure(err, "Unknown sequence-cache error");
    }
};
int32_t keys_matches_rank(const Keys* k, int32_t w, int32_t r) {
    return static_cast<int32_t>(k != nullptr && k->keys->matches_rank(w, r));
}
int32_t keys_same_prefix(const Keys* a, const Keys* b, int32_t end) {
    return static_cast<int32_t>(a != nullptr && b != nullptr && &a->provider == &b->provider &&
                                a->keys->same_prefix(*b->keys, end));
}
int slab_view_cb(const Slab* s, int32_t r, int32_t l, SglangCacheSlabViewV1* out, Err* err) {
    return guard(err, [&] {
        req(s != nullptr && out != nullptr && l >= 0, "Missing sequence-cache slab view arguments");
        *out = reinterpret_cast<const PrefixSlab*>(s)->cache({r, l});
    });
}
int slab_copy_tail_cb(const Slab* s, int32_t r, int32_t d, int32_t src, int32_t rows, void* st,
                      Err* err) {
    return guard(err, [&] {
        req(s != nullptr, "Missing sequence-cache slab");
        reinterpret_cast<const PrefixSlab*>(s)->copy_tail({r, d, src, rows}, st);
    });
}
const SglangSequenceCacheV1* api_table() {
    SglangSequenceCacheV1 p{};
    p.create_keys = [](void* ctx, const SglangCacheKeysInitV1* in, Keys** out, Err* err) {
        return guard(err, [&] {
            req(ctx && in && out, "Missing sequence-cache key arguments");
            *out = new Keys(*static_cast<Provider*>(ctx), std::make_shared<KeysImpl>(*in));
        });
    };
    p.fork_keys = [](const Keys* k, Keys** out, Err* err) {
        return guard(err, [&] {
            req(k && out, "Missing sequence-cache fork arguments");
            *out = new Keys(k->provider, std::make_shared<KeysImpl>(
                                             std::static_pointer_cast<const KeysImpl>(k->keys)));
        });
    };
    p.retain_keys = [](const Keys* k) { k->refs.fetch_add(1, std::memory_order_relaxed); };
    p.release_keys = [](const Keys* k) {
        if (k && k->refs.fetch_sub(1, std::memory_order_acq_rel) == 1)
            delete k;
    };
    p.append_key = [](const Keys* k, int32_t tok, Err* err) {
        return guard(err, [&] {
            req(k != nullptr, "Missing sequence-cache keys");
            dynamic_cast<KeysImpl&>(*k->keys).append(tok);
        });
    };
    p.tokens = [](const Keys* k, int32_t c) {
        const auto& x = dynamic_cast<const KeysImpl&>(*k->keys);
        return c != 0 ? x.cacheable() : x.tokens;
    };
    p.key = [](const Keys* k, int32_t end, char out[64], Err* err) {
        return guard(err, [&] {
            req(k && out, "Missing sequence-cache key output");
            const auto d = k->keys->key(end);
            return d.empty() ? SGLANG_CACHE_MISS : (std::ranges::copy(d, out), 0);
        });
    };
    p.matches_rank = keys_matches_rank;
    p.same_prefix = keys_same_prefix;
    p.slab_view = slab_view_cb;
    p.slab_copy_tail = slab_copy_tail_cb;
    return make_api(p);
}
#ifndef SGLANG_SEQUENCE_CACHE_BUILTIN
constexpr SglangCapabilitySpecV1 capabilities[]{
    {SGLANG_SEQUENCE_CACHE_CAPABILITY, SGLANG_SEQUENCE_CACHE_VERSION},
};
    #ifdef SGLANG_SEQUENCE_CACHE_CUDA
constexpr SglangDependencyV1 cuda_deps[]{{"sglang.execution.cuda", "^2.0.0"}};
constexpr const SglangDependencyV1* dependencies = cuda_deps;
constexpr U dependency_count = std::size(cuda_deps);
    #else
constexpr const SglangDependencyV1* dependencies = nullptr;
constexpr U dependency_count = 0;
    #endif
constexpr SglangPluginV1 descriptor(
    SGLANG_PLUGIN_ABI_V1, sizeof(SglangPluginV1), "sequence-cache", "2.0.0", capabilities, 1,
    dependencies, dependency_count,
    [](const SglangHostV1*, const SglangPluginArgsV1*, void** instance, Err* err) {
        return guard(err, [&] { *instance = new Provider(); });
    },
    [](void* instance, Err* err) {
        auto* p = static_cast<Provider*>(instance);
        return p->live.load(std::memory_order_acquire) != 0
                   ? failure(err, "Sequence-cache provider still has live handles")
                   : (p->parked.reset(), delete p, 0);
    },
    [](void* instance, const char* name, SglangCapabilityV1* out, Err* err) {
        if (!name || std::strcmp(name, SGLANG_SEQUENCE_CACHE_CAPABILITY) != 0)
            return failure(err, "Unknown sequence-cache capability");
        return *out = {api_table(), instance}, 0;
    },
    nullptr, nullptr);
#endif
}
ProviderRef::ProviderRef(Provider& p) : provider(p) {
    provider.live.fetch_add(1, std::memory_order_relaxed);
}
ProviderRef::~ProviderRef() {
    provider.live.fetch_sub(1, std::memory_order_release);
}
PrefixCacheKeys::PrefixCacheKeys() = default;
PrefixCacheKeys::~PrefixCacheKeys() = default;
void req(bool ok, const char* msg) {
    if (!ok)
        throw std::invalid_argument(msg);
}
std::string_view sv(SglangStringV1 s) {
    if (s.size == 0)
        return {};
    return req(s.data != nullptr, "Missing sequence-cache string data"),
           std::string_view(s.data, s.size);
}
int failure(Err* err, const char* msg, int code) noexcept {
    if (err != nullptr) {
        const auto n = std::min(std::strlen(msg), sizeof(err->message) - 1);
        std::memcpy(err->message, msg, n), err->message[n] = '\0';
    }
    return code;
}
SglangCacheCompatibilityV1 pool_compat(const SglangCacheIdentityV1* a,
                                       const SglangCacheIdentityV1* b) {
    return (a != nullptr) && (b != nullptr) && a->storage_owner != 0 &&
                   a->storage_owner == b->storage_owner && str_eq(a->layout, b->layout) &&
                   str_eq(a->semantics, b->semantics)
               ? SGLANG_CACHE_PRESERVE
               : SGLANG_CACHE_REBUILD;
}
Memory::Memory(const SglangCacheMemoryV1& m) : api(m) {
    req((m.owner.context != nullptr) && (m.owner.retain != nullptr) &&
            (m.owner.release != nullptr) && (m.available != nullptr) && (m.allocate != nullptr) &&
            (m.deallocate != nullptr) && (m.quarantine != nullptr) && (m.copy != nullptr),
        "Incomplete sequence-cache memory table");
    m.owner.retain(m.owner.context), owner = {m.owner.context, m.owner.release};
}
U Memory::available() const {
    std::uint64_t b = 0;
    Err e{};
    return chk_mem(api.available(owner.get(), &b, &e), e), static_cast<U>(b);
}
void* Memory::allocate(U b) const {
    void* p = nullptr;
    Err e{};
    return chk_mem(api.allocate(owner.get(), b, &p, &e) != 0 || (p == nullptr) ? 1 : 0, e,
                   "Empty cache allocation"),
           p;
}
void Memory::copy(void* to, const void* from, U pitch, U w, U h, void* s) const {
    Err e{};
    chk_mem(api.copy(owner.get(), to, pitch, from, pitch, w, h, s, &e), e);
}
PoolRank::PoolRank(const SglangCachePoolRankV1& r) : memory(r.memory), kv_heads(r.kv_heads) {
    req(kv_heads > 0 && kv_heads <= 128, "Invalid sequence-cache KV heads");
    U tot = 255;
    for (U i = 0; i < 4; ++i)
        req(r.checkpoint_bytes[i] != 0 && r.checkpoint_bytes[i] <= SIZE_MAX - tot,
            "Invalid sequence-cache checkpoint plane size"),
            ckpt_bytes[i] = r.checkpoint_bytes[i], tot += ckpt_bytes[i];
}
U PoolRank::ckpt_stride() const {
    return ((std::accumulate(ckpt_bytes.begin(), ckpt_bytes.end(), U{0}) + 255) / 256) * 256;
}
CheckpointSlab::CheckpointSlab(std::vector<PoolRank> devs, int count)
    : free(count), devices(std::move(devs)), world(static_cast<int>(devices.size())) {
    std::iota(free.rbegin(), free.rend(), 0);
    try {
        for (int r = 0; r < world; ++r)
            ranks[r] = {&devices[r], nullptr, devices[r].ckpt_stride()},
            ranks[r].base =
                static_cast<std::byte*>(devices[r].memory.allocate(ranks[r].stride * count));
    } catch (...) {
        for (const auto& r : ranks)
            if (r.base != nullptr)
                r.arena->memory.api.deallocate(r.arena->memory.owner.get(), r.base);
        throw;
    }
}
CheckpointSlab::~CheckpointSlab() {
    for (const auto& r : ranks)
        if ((r.base != nullptr) && !quarantined)
            r.arena->memory.api.deallocate(r.arena->memory.owner.get(), r.base);
}
PrefixSnapshots CheckpointSlab::take() {
    int slot = -1;
    {
        const Lk lk(mutex);
        if (free.empty())
            return {};
        slot = free.back(), free.pop_back();
    }
    std::shared_ptr<void> const lease(nullptr, [s = shared_from_this(), slot](const void*) {
        const Lk lk(s->mutex);
        s->free.push_back(slot);
    });
    PrefixSnapshots out;
    for (int r = 0; r < world; ++r)
        out[r] = std::make_shared<Checkpoint>(ranks[r].base + (slot * ranks[r].stride),
                                              ranks[r].arena->ckpt_bytes, lease);
    return out;
}
PrefixSlab::PrefixSlab(const std::vector<PoolRank>& devs, int sc, int lc)
    : free(sc), slots(sc), layers(lc) {
    req(!devs.empty() && devs.size() <= kMaxRanks && slots >= 1 && layers >= 1,
        "Invalid resident prefix slab geometry");
    std::iota(free.rbegin(), free.rend(), 0), ranks.reserve(devs.size());
    for (const auto& d : devs) {
        const auto b = U{2} * layers * (pbytes(d.kv_heads) + sbytes(d.kv_heads));
        req(static_cast<U>(slots) <= SIZE_MAX / b, "Resident prefix slab exceeds address space");
        ranks.push_back(
            {d.memory, static_cast<std::uint8_t*>(d.memory.allocate(b * slots)), d.kv_heads});
    }
}
PrefixSlab::~PrefixSlab() {
    for (const auto& r : ranks)
        if (!quarantined)
            r.memory.api.deallocate(r.memory.owner.get(), r.base);
}
U PrefixSlab::bpp(int r) const {
    const auto h = ranks.at(r).heads;
    return U{2} * layers * (pbytes(h) + sbytes(h));
}
SglangCacheSlabViewV1 PrefixSlab::cache(SlabPos pos) const {
    const auto [r, l] = pos;
    req(l >= 0 && l < layers, "Invalid resident prefix layer");
    const auto& dev = ranks.at(r);
    const auto pp = pbytes(dev.heads) * slots;
    const auto sp = sbytes(dev.heads) * slots;
    auto* k = dev.base + (l * pp);
    auto* ks = dev.base + (2 * pp * layers) + (l * sp);
    return {k, k + (pp * layers), ks, ks + (sp * layers), slots, dev.heads};
}
void PrefixSlab::copy_tail(TailCopy op, void* st) const {
    const auto [r, dst, src, rows] = op;
    const auto& dev = ranks.at(r);
    req(rows > 0 && rows <= mxfp8_page_size && dst != src && dst >= 0 && dst < slots && src >= 0 &&
            src < slots,
        "Invalid resident MXFP8 tail copy");
    const auto pb = pbytes(dev.heads);
    const auto w = (pb / mxfp8_page_size) * rows;
    const auto sb = sbytes(dev.heads);
    constexpr auto pitch = (mxfp8_page_size / mxfp8_group_size) * mxfp8_groups;
    const int lanes = rows % mxfp8_group_size;
    const auto sw = (rows / mxfp8_group_size) * mxfp8_groups;
    for (int l = 0; l < layers; ++l) {
        const auto d = cache({r, l});
        for (auto* p : {d.key_payload, d.value_payload})
            dev.memory.copy(p + (dst * pb), p + (src * pb), w, w, 1, st);
        for (auto* p : {d.key_scales, d.value_scales}) {
            auto* to = p + (dst * sb);
            const auto* fr = p + (src * sb);
            if (lanes == 0)
                dev.memory.copy(to, fr, pitch, sw, static_cast<U>(dev.heads) * mxfp8_group_size,
                                st);
            else
                for (int h = 0; h < dev.heads; ++h) {
                    const U off = static_cast<U>(h) * mxfp8_group_size * pitch;
                    dev.memory.copy(to + off, fr + off, pitch, sw + mxfp8_groups, lanes, st);
                    if (sw > 0)
                        dev.memory.copy(to + off + (static_cast<U>(lanes) * pitch),
                                        fr + off + (static_cast<U>(lanes) * pitch), pitch, sw,
                                        mxfp8_group_size - lanes, st);
                }
        }
    }
}
PrefixPage PrefixSlab::acquire() {
    const Lk lk(mutex);
    if (free.empty())
        return {};
    const int id = free.back();
    free.pop_back();
    return {new int(id), [s = shared_from_this()](const int* p) {
                {
                    const Lk lk(s->mutex);
                    s->free.push_back(*p);
                }
                delete p;
            }};
}
void PrefixSlab::quarantine() noexcept {
    const Lk lk(mutex);
    quarantined = true;
    for (const auto& r : ranks)
        r.memory.api.quarantine(r.memory.owner.get());
}
#ifdef SGLANG_SEQUENCE_CACHE_BUILTIN
SglangCapabilityV1 builtin() {
    static Provider provider;
    return {api_table(), &provider};
}
#endif
}
#ifndef SGLANG_SEQUENCE_CACHE_BUILTIN
extern "C" const SglangPluginV1* sglang_plugin_v1() {
    return &sglang::cache::descriptor;
}
#endif
