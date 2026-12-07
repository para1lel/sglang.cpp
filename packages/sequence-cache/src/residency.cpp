#include "sglang/runtime/cache/mxfp8_cache_geometry.h"
#include "sglang/sequence_cache/detail/cache.h"
#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <functional>
#include <list>
#include <map>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>
namespace sglang::cache {
namespace {
constexpr int kChunk = 512;
constexpr int kDefaultPages = 16384;
constexpr int kDefaultCkpts = 128;
constexpr std::size_t kTarget = 0;
constexpr std::size_t kDraft = 1;
constexpr std::size_t kState = 2;
enum class CkptStore { any, primary, loan };
using U = std::size_t;
using Lk = std::scoped_lock<std::mutex>;
using Pool = SglangCachePoolV1;
using Keys = SglangCacheKeysV1;
using LeaseT = SglangCacheLeaseV1;
using SlabT = SglangCacheSlabV1;
using Recv = SglangCacheResidentResultV1;
using Err = SglangErrorV1;
constexpr auto req = [](bool ok, const char* msg) {
    if (!ok)
        throw std::invalid_argument(msg);
};
using PrefixPages = std::vector<PrefixPage>;
using PrefixRankKeys = std::vector<std::shared_ptr<const PrefixCacheKeys>>;
struct CapacityError : std::runtime_error {
    bool retryable;
    CapacityError(const char* m, bool r) : std::runtime_error(m), retryable(r) {
    }
};
struct CheckpointLoanError : std::runtime_error {
    using std::runtime_error::runtime_error;
};
constexpr auto pages_for = [](int r) { return r > 0 ? ((r - 1) / mxfp8_page_size) + 1 : 0; };
struct Entry {
    std::string key;
    PrefixRankKeys keys;
    PrefixPages pages;
    PrefixSnapshots snapshots;
    std::array<void*, kMaxRanks> loan{};
    int begin = 0;
    int end = 0;
};
using EntryQ = std::list<Entry>;
struct LoanLock {
    const SglangCacheLoanMemoryV1& mem;
    explicit LoanLock(const SglangCacheLoanMemoryV1& m) : mem(m) {
        if (mem.owner.context != nullptr)
            mem.enter(mem.owner.context);
    }
    ~LoanLock() {
        if (mem.owner.context != nullptr)
            mem.leave(mem.owner.context);
    }
    LoanLock(const LoanLock&) = delete;
    LoanLock& operator=(const LoanLock&) = delete;
    LoanLock(LoanLock&&) = delete;
    LoanLock& operator=(LoanLock&&) = delete;
};
constexpr auto ranked_tokens = [](const PrefixRankKeys& keys, int w) {
    if (keys.size() != static_cast<U>(w))
        return -1;
    int tok = INT_MAX;
    for (int r = 0; r < w; ++r) {
        if (!keys[r] || !keys[r]->matches_rank(w, r))
            return -1;
        tok = std::min(tok, keys[r]->cacheable());
    }
    return tok;
};
constexpr auto peers_match = [](const Entry& e, const PrefixRankKeys& keys, int end) {
    for (U r = 1; r < keys.size(); ++r)
        if (!keys[r]->same_prefix(*e.keys[r], end))
            return false;
    return true;
};
struct Family {
    EntryQ lru;
    std::unordered_map<std::string, EntryQ::iterator> index;
    std::map<int, int, std::greater<>> endpoints;
    std::unordered_map<int, int> page_refs;
    bool unpinned(const Entry& e) const {
        return std::ranges::all_of(
                   e.pages, [&](const auto& p) { return p.use_count() == page_refs.at(*p); }) &&
               std::ranges::all_of(e.snapshots,
                                   [](const auto& s) { return !s || s.use_count() == 1; });
    }
    const Entry* get(const PrefixRankKeys& keys, int end, bool touch = false) {
        const auto it = index.find(keys.front()->key(end));
        if (it == index.end() || !peers_match(*it->second, keys, end))
            return nullptr;
        if (touch)
            lru.splice(lru.end(), lru, it->second);
        return &*it->second;
    }
    const Entry* deepest(const PrefixRankKeys& keys, int mx, CkptStore st = CkptStore::any) {
        for (auto at = endpoints.lower_bound(mx); at != endpoints.end(); ++at)
            if (const auto* e = get(keys, at->first);
                (e != nullptr) &&
                (st == CkptStore::any || (e->loan.front() != nullptr) == (st == CkptStore::loan)))
                return e;
        return nullptr;
    }
    void insert(Entry&& entry, int kend) {
        if (const auto dup = index.find(entry.key); dup != index.end()) {
            if (peers_match(*dup->second, entry.keys, kend) && !entry.pages.empty())
                lru.splice(lru.end(), lru, dup->second);
            return;
        }
        const auto pos = lru.insert(lru.end(), std::move(entry));
        const auto& item = *pos;
        U refs = 0;
        bool counted = false;
        try {
            index.emplace(item.key, pos), ++endpoints[item.end], counted = true;
            for (const auto& p : item.pages)
                ++page_refs[*p], ++refs;
        } catch (...) {
            index.erase(item.key);
            if (counted)
                if (const auto e = endpoints.find(item.end); --e->second == 0)
                    endpoints.erase(e);
            while (refs != 0)
                if (const auto p = page_refs.find(*item.pages[--refs]); --p->second == 0)
                    page_refs.erase(p);
            lru.erase(pos);
            throw;
        }
    }
    void erase(EntryQ::iterator pos) {
        index.erase(pos->key);
        if (const auto e = endpoints.find(pos->end); --e->second == 0)
            endpoints.erase(e);
        for (const auto& p : pos->pages)
            if (const auto r = page_refs.find(*p); --r->second == 0)
                page_refs.erase(r);
        lru.erase(pos);
    }
    void lookup_pages(const PrefixRankKeys& keys, PrefixPages& out, int mx, bool dr, int& cov) {
        for (int beg = 0; beg < mx; beg += kChunk) {
            const int lim = std::min(mx, beg + kChunk);
            bool full = false;
            for (auto at = endpoints.lower_bound(lim); at != endpoints.end() && at->first > beg;
                 ++at)
                if (const auto* e = get(keys, at->first + static_cast<int>(dr), true);
                    (e != nullptr) && e->begin == beg) {
                    out.insert(out.end(), e->pages.begin(), e->pages.end()),
                        cov = at->first, full = (at->first - beg == kChunk);
                    break;
                }
            if (!full)
                break;
        }
    }
};
struct RankIdentity {
    std::array<U, 4> ckpt_bytes{};
    std::uint64_t storage_owner = 0;
    int device = 0;
    int kv_heads = 0;
    bool operator==(const RankIdentity&) const = default;
};
struct PoolIdentity {
    std::string semantics;
    std::string layout;
    std::uint64_t storage_owner = 0;
    std::array<int, 7> options{};
    std::vector<RankIdentity> ranks;
    explicit PoolIdentity(const SglangCachePoolOptionsV1& in)
        : semantics(sv(in.identity.semantics)), layout(sv(in.identity.layout)),
          storage_owner(in.identity.storage_owner),
          options{
              in.enabled,         in.draft,      in.lanes,         in.max_pages,
              in.max_checkpoints, in.max_tokens, in.target_layers,
          } {
        req((in.ranks != nullptr) && in.rank_count != 0 && in.rank_count <= kMaxRanks,
            "Invalid sequence-cache rank count");
        ranks.reserve(in.rank_count);
        for (U i = 0; i < in.rank_count; ++i) {
            const auto& r = in.ranks[i];
            RankIdentity id{{}, r.storage_owner, r.device, r.kv_heads};
            std::ranges::copy(r.checkpoint_bytes, id.ckpt_bytes.begin()), ranks.push_back(id);
        }
    }
    SglangCacheIdentityV1 view() const {
        return {
            {semantics.data(), semantics.size()},
            {layout.data(), layout.size()},
            storage_owner,
        };
    }
    bool compatible(const PoolIdentity& o) const {
        const auto a = view();
        const auto b = o.view();
        return pool_compat(&a, &b) == SGLANG_CACHE_PRESERVE && options == o.options &&
               ranks == o.ranks &&
               std::ranges::all_of(ranks, [](const auto& r) { return r.storage_owner != 0; });
    }
};
std::vector<PoolRank> make_ranks(const SglangCachePoolOptionsV1& o) {
    req((o.ranks != nullptr) && o.rank_count != 0 && o.rank_count <= kMaxRanks && o.lanes > 0 &&
            o.max_tokens >= mxfp8_page_size && o.target_layers > 0 && o.target_layers <= 1024 &&
            o.max_pages >= 0 && o.max_checkpoints >= 0 && o.lanes <= INT_MAX / o.max_tokens,
        "Invalid resident sequence-cache options");
    std::vector<PoolRank> out;
    out.reserve(o.rank_count);
    for (U i = 0; i < o.rank_count; ++i)
        out.emplace_back(o.ranks[i]);
    return out;
}
std::array<int, 3> compute_limits(const std::vector<PoolRank>& devs,
                                  const SglangCachePoolOptionsV1& o) {
    std::array<U, kMaxRanks> avail{};
    std::array<U, kMaxRanks> ckpt{};
    std::array<U, kMaxRanks> pcost{};
    int ckpts = o.max_checkpoints > 0 ? o.max_checkpoints : kDefaultCkpts;
    for (U r = 0; r < devs.size(); ++r) {
        avail[r] = devs[r].memory.available(), ckpt[r] = devs[r].ckpt_stride();
        ckpts = static_cast<int>(
            std::min<U>(ckpts, (o.max_checkpoints != 0 ? avail[r] / 2 : avail[r] / 12) / ckpt[r]));
        pcost[r] = U{2} * (o.target_layers + static_cast<int>(o.draft != 0)) * devs[r].kv_heads *
                   mxfp8_page_size * (mxfp8_head_dim + mxfp8_groups);
    }
    if (o.enabled == 0)
        ckpts = 0;
    int pages = o.max_pages > 0 ? o.max_pages : kDefaultPages * static_cast<int>(devs.size());
    for (U r = 0; r < devs.size(); ++r)
        pages = static_cast<int>(std::min<U>(pages, (avail[r] - (ckpt[r] * ckpts)) / pcost[r]));
    if (pages < 1 || (o.enabled != 0 && ckpts < 1))
        throw CapacityError("Device cache arena cannot hold resident prefix pools", false);
    if (o.enabled != 0 && o.max_checkpoints == 0) {
        auto fit = static_cast<U>(INT_MAX);
        for (U r = 0; r < devs.size(); ++r)
            fit = std::min(fit, (avail[r] - (pages * pcost[r])) / ckpt[r]);
        ckpts = std::max(ckpts, static_cast<int>(fit) - o.lanes);
    }
    return {pages, o.draft != 0 ? pages : 0, ckpts};
}
struct PoolResult {
    PrefixPages gqa;
    PrefixPages draft;
    PrefixSnapshots gdn;
    SglangCacheResidentV1 view{};
};
}
struct PoolStorage {
    PoolStorage(const PoolStorage&) = delete;
    PoolStorage& operator=(const PoolStorage&) = delete;
    PoolStorage(PoolStorage&&) = delete;
    PoolStorage& operator=(PoolStorage&&) = delete;
    PoolIdentity identity;
    std::vector<PoolRank> devices;
    std::array<int, 3> limits;
    bool auto_ckpts = false;
    std::shared_ptr<PrefixSlab> target;
    std::shared_ptr<PrefixSlab> draft;
    std::shared_ptr<CheckpointSlab> checkpoints;
    std::mutex loan_ops;
    mutable std::mutex mutex;
    std::array<Family, 3> fam;
    SglangCachePoolStatsV1 counters{};
    SglangCacheLoanMemoryV1 loan{};
    bool quarantined = false;
    PoolStorage(PoolIdentity id, const SglangCachePoolOptionsV1& o)
        : identity(std::move(id)), devices(make_ranks(o)), limits(compute_limits(devices, o)),
          auto_ckpts(o.max_checkpoints == 0),
          target(std::make_shared<PrefixSlab>(devices, limits[0], o.target_layers)),
          draft(o.draft != 0 ? std::make_shared<PrefixSlab>(devices, limits[1], 1) : nullptr),
          checkpoints(o.enabled != 0 ? std::make_shared<CheckpointSlab>(devices, limits[2])
                                     : nullptr) {
    }
    ~PoolStorage() {
        detach_loans();
    }
    bool evict(Family& f) {
        for (auto it = f.lru.begin(); it != f.lru.end(); ++it)
            if (f.unpinned(*it))
                return f.erase(it), ++counters.evictions, true;
        return false;
    }
    void quarantine_all() noexcept {
        quarantined = true, target->quarantine();
        if (draft)
            draft->quarantine();
        if (checkpoints) {
            checkpoints->quarantined = true;
            for (const auto& r : checkpoints->ranks)
                if (r.arena != nullptr)
                    r.arena->memory.api.quarantine(r.arena->memory.owner.get());
        }
    }
    void clear_loans(Family& f) const {
        for (auto at = f.lru.begin(); at != f.lru.end();)
            if (const auto it = at++; it->loan.front())
                loan.release(loan.owner.context, it->loan.data()), f.erase(it);
    }
    void evict_ckpt(Family& f, EntryQ::iterator v) {
        if (v->loan.front() != nullptr)
            loan.release(loan.owner.context, v->loan.data());
        f.erase(v), ++counters.evictions;
    }
    static void reclaim_loans(void* cache, size_t rank, const void* addr, size_t bytes) {
        auto& st = *static_cast<PoolStorage*>(cache);
        const Lk lk(st.mutex);
        auto& f = st.fam[kState];
        const auto beg = reinterpret_cast<uintptr_t>(addr);
        const auto stride = st.checkpoints->ranks[rank].stride;
        const auto newest = std::find_if(f.lru.rbegin(), f.lru.rend(), [&](const auto& it) {
            const auto p = reinterpret_cast<uintptr_t>(it.loan[rank]);
            return p != 0 && (p <= beg ? beg - p < stride : p - beg < bytes);
        });
        for (auto at = f.lru.begin(); at != newest.base();)
            if (const auto it = at++; f.unpinned(*it))
                st.evict_ckpt(f, it);
    }
    void detach_loans() {
        const Lk op(loan_ops);
        if (loan.owner.context == nullptr)
            return;
        const auto m = loan;
        {
            const LoanLock coord(m);
            const Lk lk(mutex);
            clear_loans(fam[kState]), m.set_reclaimer(m.owner.context, nullptr, nullptr), loan = {};
        }
        m.owner.release(m.owner.context);
    }
    void copy_ckpt(const SglangCacheLoanCopyRankV1* rks, const std::array<void*, kMaxRanks>& ptrs,
                   bool mig) {
        Err e{};
        int32_t ok = 0;
        if (loan.copy_and_wait(loan.owner.context, rks, &ok, &e) == 0 && ok != 0)
            return;
        if (ok == 0)
            loan.quarantine(loan.owner.context, ptrs.data()), quarantine_all();
        else if (mig)
            loan.release(loan.owner.context, ptrs.data());
        throw CheckpointLoanError((e.message[0] != 0) ? e.message
                                                      : "Checkpoint loan copy did not complete");
    }
    bool reclaim_ckpt() {
        auto& f = fam[kState];
        auto first =
            std::find_if(f.lru.begin(), f.lru.end(), [&](const auto& e) { return f.unpinned(e); });
        if (first == f.lru.end())
            return false;
        const auto victim = std::find_if(
            first, f.lru.end(), [&](const auto& e) { return !e.loan.front() && f.unpinned(e); });
        if (victim == f.lru.end())
            return false;
        std::array<U, kMaxRanks> bytes{};
        for (U r = 0; r < devices.size(); ++r)
            bytes[r] = checkpoints->ranks[r].stride;
        std::array<void*, kMaxRanks> ptrs{};
        for (;;) {
            Err e{};
            const int st = loan.try_allocate(loan.owner.context, bytes.data(), ptrs.data(), &e);
            if (st < 0)
                throw CheckpointLoanError(e.message);
            if (st != 0)
                break;
            if (first == victim)
                return evict_ckpt(f, victim), true;
            evict_ckpt(f, first++);
            first = std::find_if(first, victim, [&](const auto& e) { return f.unpinned(e); });
        }
        std::array<SglangCacheLoanCopyRankV1, kMaxRanks> copy{};
        for (U r = 0; r < devices.size(); ++r) {
            const auto& src = *victim->snapshots[r];
            auto* to = static_cast<std::byte*>(ptrs[r]);
            const auto* fr = src.data;
            for (U p = 0; p < 4; ++p)
                copy[r].destinations[p] = to, copy[r].sources[p] = fr,
                copy[r].bytes[p] = src.bytes[p], to += src.bytes[p], fr += src.bytes[p];
        }
        copy_ckpt(copy.data(), ptrs, true);
        victim->loan = ptrs;
        victim->snapshots = {};
        return true;
    }
};
}
struct SglangCachePoolV1 : sglang::cache::ProviderRef {
    std::shared_ptr<sglang::cache::PoolStorage> storage;
    SglangCachePoolV1(sglang::cache::Provider& p, std::shared_ptr<sglang::cache::PoolStorage> s)
        : ProviderRef(p), storage(std::move(s)) {
    }
};
struct SglangCacheLeaseV1 : sglang::cache::ProviderRef {
    using Value =
        std::variant<sglang::cache::PrefixPage, std::shared_ptr<sglang::cache::Checkpoint>>;
    std::shared_ptr<sglang::cache::PoolStorage> storage;
    Value value;
    SglangCacheLeaseV1(const SglangCachePoolV1& pool, Value v)
        : ProviderRef(pool.provider), storage(pool.storage), value(std::move(v)) {
    }
};
namespace sglang::cache {
namespace {
constexpr auto guard = [](Err* err, auto&& fn) noexcept -> int {
    try {
        if constexpr (std::is_void_v<decltype(fn())>)
            return fn(), 0;
        else
            return fn();
    } catch (const CapacityError& e) {
        return failure(err, e.what(), e.retryable ? SGLANG_CACHE_BUSY : SGLANG_CACHE_CAPACITY);
    } catch (const CheckpointLoanError& e) {
        return failure(err, e.what(), SGLANG_CACHE_LOAN_ERROR);
    } catch (const std::exception& e) {
        return failure(err, e.what());
    } catch (...) {
        return failure(err, "Unknown sequence-cache error");
    }
};
void release_lease(LeaseT* l) {
    if ((l != nullptr) && l->refs.fetch_sub(1, std::memory_order_acq_rel) == 1)
        delete l;
}
using Lease = std::unique_ptr<LeaseT, decltype(&release_lease)>;
PrefixRankKeys rank_keys(const Pool& pool, const Keys* const* keys, U count) {
    req((keys != nullptr) && count == pool.storage->identity.ranks.size(),
        "Missing resident prefix rank keys");
    PrefixRankKeys out;
    out.reserve(count);
    for (U r = 0; r < count; ++r)
        req((keys[r] != nullptr) && &keys[r]->provider == &pool.provider,
            "Resident prefix keys belong to a different provider"),
            out.push_back(keys[r]->keys);
    return out;
}
void deliver(const Pool& pool, PoolResult r, void* res, Recv recv) {
    req(recv != nullptr, "Missing resident prefix result receiver");
    std::vector<Lease> leases;
    leases.reserve(r.gqa.size() + r.draft.size() + r.gdn.size());
    auto const exp = [&](const PrefixPages& ps) {
        std::vector<SglangCachePageV1> out;
        out.reserve(ps.size());
        for (const auto& p : ps) {
            Lease l(new LeaseT(pool, p), release_lease);
            out.push_back({p.get(), l.get()}), leases.push_back(std::move(l));
        }
        return out;
    };
    const auto g = exp(r.gqa);
    const auto d = exp(r.draft);
    r.view.gqa = g.data(), r.view.gqa_count = g.size(), r.view.draft = d.data(),
    r.view.draft_count = d.size();
    for (U i = 0; i < r.gdn.size(); ++i)
        if (r.gdn[i]) {
            Lease l(new LeaseT(pool, r.gdn[i]), release_lease);
            r.view.gdn[i].data = r.gdn[i]->data,
            std::ranges::copy(r.gdn[i]->bytes, r.view.gdn[i].bytes), r.view.gdn[i].lease = l.get(),
            leases.push_back(std::move(l));
        }
    recv(res, &r.view);
}
constexpr auto local_lease = [](const Pool& pool, const LeaseT* l) -> const LeaseT& {
    return req(l && l->storage == pool.storage, "Resident allocation belongs to a different pool"),
           *l;
};
PrefixPages import_pages(const Pool& pool, const SglangCachePageV1* pages, U count) {
    req(count == 0 || pages != nullptr, "Missing resident prefix pages");
    PrefixPages out;
    out.reserve(count);
    for (U i = 0; i < count; ++i) {
        const auto* p = std::get_if<PrefixPage>(&local_lease(pool, pages[i].lease).value);
        req((p != nullptr) && p->get() == pages[i].id, "Invalid resident prefix page lease"),
            out.push_back(*p);
    }
    return out;
}
struct LookupArgs {
    std::size_t count = 0;
    int32_t maximum = 0;
    int32_t draft = 0;
};
void do_pool_lookup(const Pool& p, const Keys* const* keys, LookupArgs args, void* res, Recv recv) {
    auto& st = *p.storage;
    const auto rk = rank_keys(p, keys, args.count);
    PoolResult r;
    if (const int mx = ranked_tokens(rk, static_cast<int>(st.devices.size())); mx > 0) {
        const int mc = std::min(mx, args.maximum);
        const Lk lk(st.mutex);
        if ((st.loan.owner.context == nullptr) || !st.quarantined) {
            st.fam[kTarget].lookup_pages(rk, r.gqa, mx, false, r.view.gqa_tokens);
            if (args.draft != 0 && mx > 1)
                st.fam[kDraft].lookup_pages(rk, r.draft, mx - 1, true, r.view.draft_rows);
            r.view.gqa_private_from = r.view.gqa_tokens,
            r.view.draft_private_from = r.view.draft_rows;
            const int use = args.draft != 0
                                ? std::min({r.view.gqa_tokens, mc, r.view.draft_rows + 1})
                                : std::min(r.view.gqa_tokens, mc);
            if (const auto* m = st.fam[kState].deepest(rk, mc)) {
                r.view.matched_gdn = m->end;
                if (const auto* h = m->end <= use && (m->loan.front() == nullptr)
                                        ? m
                                        : st.fam[kState].deepest(rk, use, CkptStore::primary))
                    r.gdn = h->snapshots, r.view.gdn_tokens = h->end;
            }
        }
    }
    deliver(p, std::move(r), res, recv);
}
int pool_lookup(const Pool* p, const Keys* const* keys, std::size_t count, int32_t maximum,
                int32_t draft, void* res, Recv recv, Err* err) {
    return guard(err, [&] {
        req(p != nullptr, "Missing resident prefix pool");
        do_pool_lookup(*p, keys, {count, maximum, draft}, res, recv);
    });
}
int pool_lookup_ckpt(const Pool* p, SglangCacheCheckpointQueryV1 q, void* res, Recv recv,
                     Err* err) {
    return guard(err, [&] {
        req(p != nullptr, "Missing resident prefix pool");
        auto& st = *p->storage;
        const auto rk = rank_keys(*p, q.keys, q.count);
        PoolResult r;
        const int lim = ranked_tokens(rk, static_cast<int>(st.devices.size()));
        {
            const Lk lk(st.mutex);
            if (!st.loan.owner.context || !st.quarantined) {
                const Entry* e = nullptr;
                if (q.exact != 0) {
                    if (q.maximum > 0 && q.maximum % kChunk == 0 && q.maximum <= lim)
                        if (const auto* h = st.fam[kState].get(rk, q.maximum);
                            h && !h->loan.front())
                            e = h;
                } else if (const int m = std::min(q.maximum, lim); m > 0) {
                    e = st.fam[kState].deepest(rk, m, CkptStore::primary);
                }
                if (e)
                    r.gdn = e->snapshots, r.view.gdn_tokens = e->end;
            }
        }
        deliver(*p, std::move(r), res, recv);
    });
}
void acquire_pages(PoolStorage& st, PrefixSlab& slab, bool dr, int need, PrefixPages& pages) {
    const Lk lk(st.mutex);
    while (static_cast<int>(pages.size()) < need)
        if (auto pg = slab.acquire())
            pages.push_back(std::move(pg));
        else if (!st.evict(st.fam[dr ? kDraft : kTarget]))
            throw CapacityError("Resident KV pages are busy", true);
}
int pool_reserve_pages(const Pool* p, const SglangCacheResidentV1* hit, SglangCachePageRequestV1 q,
                       void* res, Recv recv, Err* err) {
    return guard(err, [&] {
        req(p && hit && q.capacity > 0 && q.capacity <= INT_MAX - mxfp8_page_size,
            "Invalid resident page reservation");
        const bool dr = q.draft != 0;
        const int rows = dr ? hit->draft_private_from : hit->gqa_private_from;
        const int need = pages_for(q.capacity);
        const int sh = std::min(rows / mxfp8_page_size, need);
        req(rows >= 0 && static_cast<U>(sh) <= (dr ? hit->draft_count : hit->gqa_count),
            "Resident prefix hit requires more pages than supplied");
        auto& st = *p->storage;
        const auto& slab = dr ? st.draft : st.target;
        if (!slab || need > slab->slots)
            throw CapacityError("Request exceeds resident KV page capacity", false);
        auto pages = import_pages(*p, dr ? hit->draft : hit->gqa, sh);
        pages.reserve(need);
        acquire_pages(st, *slab, dr, need, pages);
        PoolResult r;
        (dr ? r.draft : r.gqa) = std::move(pages),
                        (dr ? r.view.draft_private_from : r.view.gqa_private_from) = rows;
        deliver(*p, std::move(r), res, recv);
    });
}
int pool_set_loans(const Pool* p, const SglangCacheLoanMemoryV1* m, Err* err) {
    return guard(err, [&] {
        req(p != nullptr, "Missing resident prefix pool");
        auto& st = *p->storage;
        if (!m)
            return st.detach_loans(), 0;
        const auto& rks = st.identity.ranks;
        const auto& o = m->owner;
        if (m->struct_size < sizeof(SglangCacheLoanMemoryV1) || m->rank_count != rks.size() ||
            st.auto_ckpts || !st.checkpoints || st.limits[2] == 0 || !o.context || !o.retain ||
            !o.release || !m->enter || !m->leave || !m->set_reclaimer || !m->try_allocate ||
            !m->release || !m->copy_and_wait || !m->quarantine)
            return SGLANG_CACHE_DECLINED;
        for (U r = 0; r < rks.size(); ++r)
            if (rks[r].storage_owner == 0 || m->storage_owners[r] != rks[r].storage_owner)
                return SGLANG_CACHE_DECLINED;
        const Lk op(st.loan_ops);
        if (st.loan.owner.context)
            return st.loan.owner.context == o.context ? 0 : SGLANG_CACHE_DECLINED;
        const LoanLock coord(*m);
        const Lk lk(st.mutex);
        if (st.quarantined)
            return SGLANG_CACHE_DECLINED;
        return o.retain(o.context), st.loan = *m,
                                    m->set_reclaimer(o.context, &st, PoolStorage::reclaim_loans), 0;
    });
}
int pool_restore_loan(const Pool* p, SglangCacheCheckpointQueryV1 q, int32_t min_end,
                      const SglangCacheLoanRestoreRankV1* rks, int32_t* end, Err* err) {
    return guard(err, [&] {
        req(end != nullptr, "Missing checkpoint loan endpoint output");
        *end = 0;
        req(p && rks && min_end >= 0 && q.exact == 0, "Invalid checkpoint loan restore arguments");
        auto& st = *p->storage;
        const auto rk = rank_keys(*p, q.keys, q.count);
        const int lim = std::min(q.maximum, ranked_tokens(rk, static_cast<int>(st.devices.size())));
        if (lim <= min_end)
            return;
        const Lk op(st.loan_ops);
        if (!st.loan.owner.context)
            return;
        const LoanLock coord(st.loan);
        const Lk lk(st.mutex);
        if (st.quarantined)
            return;
        auto& f = st.fam[kState];
        const auto* e = f.deepest(rk, lim, CkptStore::loan);
        if (!e || e->end <= min_end)
            return;
        std::array<SglangCacheLoanCopyRankV1, kMaxRanks> copy{};
        for (U r = 0; r < st.devices.size(); ++r) {
            const auto* fr = static_cast<const std::byte*>(e->loan[r]);
            const auto& sz = st.checkpoints->devices[r].ckpt_bytes;
            req(rks[r].stream != nullptr, "Missing checkpoint loan restore stream");
            copy[r].stream = rks[r].stream;
            for (U i = 0; i < 4; ++i) {
                req(sz[i] == 0 || rks[r].planes[i] != nullptr,
                    "Missing checkpoint loan restore plane");
                copy[r].sources[i] = fr, copy[r].destinations[i] = rks[r].planes[i],
                copy[r].bytes[i] = sz[i], fr += sz[i];
            }
        }
        try {
            st.copy_ckpt(copy.data(), e->loan, false);
        } catch (...) {
            if (st.quarantined)
                f.erase(f.index.find(e->key)->second);
            throw;
        }
        f.lru.splice(f.lru.end(), f.lru, f.index.find(e->key)->second), *end = e->end;
    });
}
int pool_create(void* ctx, const SglangCachePoolOptionsV1* o, Pool** out, Err* err) {
    return guard(err, [&] {
        req(ctx && o && out, "Missing sequence-cache pool arguments");
        auto& p = *static_cast<Provider*>(ctx);
        PoolIdentity id(*o);
        std::shared_ptr<PoolStorage> st;
        {
            const Lk lk(p.mutex);
            if (p.parked && p.parked.use_count() == 1 && p.parked->identity.compatible(id))
                st = std::move(p.parked);
            else
                p.parked.reset(), st = std::make_shared<PoolStorage>(std::move(id), *o);
        }
        *out = new Pool(p, std::move(st));
    });
}
int pool_store_pages(const Pool* p, const Keys* const* keys, U n, const SglangCachePageRangeV1* r,
                     int32_t dr, Err* err) {
    return guard(err, [&] {
        req(p && r && r->begin >= 0 && r->end > r->begin && r->end <= INT_MAX - mxfp8_page_size,
            "Invalid resident prefix page range");
        const int cnt = pages_for(r->end) - (r->begin / mxfp8_page_size);
        req(static_cast<U>(cnt) == r->page_count, "Wrong resident prefix page range size");
        auto& st = *p->storage;
        const auto rk = rank_keys(*p, keys, n);
        auto pages = import_pages(*p, r->pages, cnt);
        const int kend = r->end + static_cast<int>(dr != 0);
        if (kend > ranked_tokens(rk, static_cast<int>(st.devices.size())))
            return;
        auto k = rk.front()->key(kend);
        if (k.empty())
            return;
        Entry e{
            std::move(k),
            rk,
            std::move(pages),
            PrefixSnapshots(),
            std::array<void*, kMaxRanks>(),
            r->begin,
            r->end,
        };
        const Lk lk(st.mutex);
        st.fam[dr != 0 ? kDraft : kTarget].insert(std::move(e), kend);
    });
}
int pool_store_ckpt(const Pool* p, const Keys* const* keys, U n, int32_t end,
                    const SglangCacheCheckpointV1* ckpts, Err* err) {
    return guard(err, [&] {
        req(p && ckpts, "Missing resident prefix checkpoint arguments");
        auto& st = *p->storage;
        PrefixSnapshots snaps;
        for (U r = 0; r < st.identity.ranks.size(); ++r) {
            const auto* c =
                std::get_if<std::shared_ptr<Checkpoint>>(&local_lease(*p, ckpts[r].lease).value);
            req(c && (*c)->data == ckpts[r].data, "Invalid resident prefix checkpoint lease");
            snaps[r] = *c;
        }
        const auto rk = rank_keys(*p, keys, n);
        if (end <= 0 || end % kChunk != 0 ||
            end > ranked_tokens(rk, static_cast<int>(st.devices.size())))
            return;
        Entry e{rk.front()->key(end), rk, {}, snaps, {}, 0, end};
        const Lk lk(st.mutex);
        st.fam[kState].insert(std::move(e), end);
    });
}
void pool_stats(const Pool* p, SglangCachePoolStatsV1* out) {
    const auto& st = *p->storage;
    const Lk lk(st.mutex);
    *out = st.counters, out->gqa_page_capacity = st.limits[0],
    out->gdn_slot_capacity = st.limits[2],
    out->entries = static_cast<int>(st.fam[kState].lru.size()),
    out->pages = static_cast<int>(st.fam[kTarget].page_refs.size()),
    out->draft_pages = static_cast<int>(st.fam[kDraft].page_refs.size()), out->device_bytes = 0,
    out->draft_device_bytes = 0;
    for (int r = 0; r < static_cast<int>(st.target->ranks.size()); ++r) {
        out->device_bytes += out->pages * st.target->bpp(r);
        if (st.draft)
            out->draft_device_bytes += out->draft_pages * st.draft->bpp(r);
    }
    if (st.checkpoints)
        for (const auto& r : st.checkpoints->ranks)
            out->device_bytes += out->entries * r.stride;
}
void pool_destroy(Pool* pool) {
    if (pool == nullptr)
        return;
    const std::unique_ptr<Pool> o(pool);
    const Lk lk(o->provider.mutex);
    o->storage->detach_loans();
    bool ok = false;
    {
        const Lk slk(o->storage->mutex);
        ok = !o->storage->quarantined;
    }
    if (ok && o->storage->identity.compatible(o->storage->identity))
        o->provider.parked = std::move(o->storage);
}
int pool_identity(const Pool* p, SglangCacheIdentityV1* id) {
    if ((p == nullptr) || (id == nullptr))
        return SGLANG_CACHE_ERROR;
    return *id = p->storage->identity.view(), 0;
}
const SlabT* pool_slab(const Pool* p, int32_t dr) {
    return reinterpret_cast<const SlabT*>((dr != 0 ? p->storage->draft : p->storage->target).get());
}
int pool_record_hit(const Pool* p, const Keys* const* keys, U n, SglangCacheHitV1 hit, Err* err) {
    return guard(err, [&] {
        req(p != nullptr && hit.gqa >= 0 && hit.matched_gdn >= 0, "Invalid resident prefix hit");
        auto& st = *p->storage;
        const auto rk = rank_keys(*p, keys, n);
        const Lk lk(st.mutex);
        if (hit.resident_gdn > 0 && hit.resident_gdn % kChunk == 0 &&
            hit.resident_gdn <= ranked_tokens(rk, static_cast<int>(st.devices.size())))
            st.fam[kState].get(rk, hit.resident_gdn, true);
        st.counters.gqa_resident_hits += static_cast<int>(hit.gqa > 0),
            st.counters.gqa_resident_tokens += hit.gqa,
            st.counters.gdn_resident_hits += static_cast<int>(hit.matched_gdn > 0),
            st.counters.gdn_resident_tokens += hit.matched_gdn;
    });
}
int pool_reserve_ckpt(const Pool* p, void* res, Recv recv, Err* err) {
    return guard(err, [&] {
        req(p != nullptr, "Missing resident prefix pool");
        auto& st = *p->storage;
        PoolResult r;
        if (st.checkpoints) {
            const Lk op(st.loan_ops);
            const LoanLock coord(st.loan);
            const Lk lk(st.mutex);
            if (st.loan.owner.context != nullptr && st.quarantined)
                throw CheckpointLoanError("Resident checkpoint storage is unavailable");
            while (
                !(r.gdn = st.checkpoints->take()).front() &&
                (st.loan.owner.context != nullptr ? st.reclaim_ckpt() : st.evict(st.fam[kState]))) {
            }
        }
        deliver(*p, std::move(r), res, recv);
    });
}
int pool_clear(const Pool* p, Err* err) {
    return guard(err, [&] {
        auto& st = *p->storage;
        const Lk op(st.loan_ops);
        const LoanLock coord(st.loan);
        const Lk lk(st.mutex);
        if (st.loan.owner.context != nullptr)
            st.clear_loans(st.fam[kState]);
        st.fam = {};
    });
}
void pool_quarantine(const Pool* p) {
    const Lk lk(p->storage->mutex);
    p->storage->quarantine_all();
}
void retain_lease(LeaseT* l) {
    l->refs.fetch_add(1, std::memory_order_relaxed);
}
SglangSequenceCacheV1 make_table(const SglangSequenceCacheV1& k) {
    SglangSequenceCacheV1 t = k;
    t.struct_size = sizeof(SglangSequenceCacheV1);
    t.compatibility = pool_compat;
    t.create_pool = pool_create;
    t.release_pool = pool_destroy;
    t.pool_identity = pool_identity;
    t.pool_slab = pool_slab;
    t.pool_lookup = pool_lookup;
    t.pool_lookup_checkpoint = pool_lookup_ckpt;
    t.pool_commit_lookup = pool_record_hit;
    t.pool_reserve_pages = pool_reserve_pages;
    t.pool_reserve_checkpoint = pool_reserve_ckpt;
    t.pool_publish_pages = pool_store_pages;
    t.pool_publish_checkpoint = pool_store_ckpt;
    t.pool_stats = pool_stats;
    t.pool_reset = pool_clear;
    t.pool_quarantine = pool_quarantine;
    t.retain_lease = retain_lease;
    t.release_lease = release_lease;
    t.pool_set_checkpoint_loans = pool_set_loans;
    t.pool_restore_checkpoint_loan = pool_restore_loan;
    return t;
}
}
const SglangSequenceCacheV1* make_api(const SglangSequenceCacheV1& k) {
    static const SglangSequenceCacheV1 table = make_table(k);
    return &table;
}
}
