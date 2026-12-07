#include "sglang/runtime/backend/cuda_resources.h"
#include "sglang/runtime/backend/device_arena.h"
#include "sglang/runtime/cache/kv_residency_policy.h"
#include "sglang/runtime/cache/prefix_cache_layout.h"
#include "sglang/runtime/cache/prefix_residency.h"
#include "sglang/runtime/cache/prefix_snapshot.h"
#include "sglang/runtime/model/qwen_text_model.h"
#include <algorithm>
#include <stdexcept>
#include <utility>
namespace sglang::decoder {
namespace {
using Sz = std::size_t;
using Err = SglangErrorV1;
constexpr auto kGdnLayers = qwen_text_model.layer_count -
                            (qwen_text_model.layer_count / qwen_text_model.full_attention_interval);
constexpr int kMaxR = SGLANG_SEQUENCE_CACHE_MAX_RANKS;
using RKeys = std::array<const SglangCacheKeysV1*, kMaxR>;
constexpr auto chk = [](bool ok, const char* msg) {
    if (!ok)
        throw std::invalid_argument(msg);
};
void chk_cu(cudaError_t st, const char* op) {
    if (st != cudaSuccess)
        if (const auto r = cudaGetLastError(); !CudaError::terminal(st) && CudaError::terminal(r))
            st = r;
    check(st, op);
}
void d2d(void* dst, const void* src, Sz n, cudaStream_t s, const char* op) {
    chk_cu(cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToDevice, s), op);
}
struct LeaseRel {
    SglangCacheLeaseV1* lease;
    void (*rel)(SglangCacheLeaseV1*);
    void operator()([[maybe_unused]] const void* p) const {
        rel(lease);
    }
};
RKeys ckeys(const PrefixRankKeys& keys) {
    chk(keys.size() <= kMaxR, "Too many resident prefix ranks");
    RKeys out{};
    for (Sz r = 0; r < keys.size(); ++r)
        chk(keys[r] != nullptr, "Missing resident prefix rank keys"), out[r] = keys[r]->handle();
    return out;
}
SglangCacheLeaseV1* clease(const auto& own) {
    const auto* r = std::get_deleter<LeaseRel>(own);
    return chk(r != nullptr, "Missing resident prefix storage lease"), r->lease;
}
std::vector<SglangCachePageV1> exp_pages(const PrefixPage* ps, Sz n) {
    std::vector<SglangCachePageV1> out;
    out.reserve(n);
    for (Sz i = 0; i < n; ++i)
        out.push_back({ps[i].get(), clease(ps[i])});
    return out;
}
PrefixPages imp_pages(const SglangSequenceCacheV1& api, const SglangCachePageV1* ps, Sz n) {
    PrefixPages out;
    out.reserve(n);
    for (Sz i = 0; i < n; ++i)
        api.retain_lease(ps[i].lease),
            out.emplace_back(ps[i].id, LeaseRel{ps[i].lease, api.release_lease});
    return out;
}
std::shared_ptr<PrefixPrefillSnapshot> imp_ckpt(const SglangSequenceCacheV1& api,
                                                const SglangCacheCheckpointV1& sl) {
    if (sl.lease == nullptr)
        return {};
    api.retain_lease(sl.lease);
    std::shared_ptr<void> st(sl.data, LeaseRel{sl.lease, api.release_lease});
    std::array<Sz, 4> sz{};
    std::ranges::copy(sl.bytes, sz.begin());
    return std::make_shared<PrefixPrefillSnapshot>(sz, std::move(st),
                                                   static_cast<std::byte*>(sl.data));
}
struct ResRecv {
    const SglangSequenceCacheV1* api = nullptr;
    ResidentPrefixRead read;
    static void recv(void* ctx, const SglangCacheResidentV1* v) {
        auto& x = *static_cast<ResRecv*>(ctx);
        auto& r = x.read;
        r.gqa = imp_pages(*x.api, v->gqa, v->gqa_count);
        r.draft = imp_pages(*x.api, v->draft, v->draft_count);
        for (Sz i = 0; i < r.gdn.size(); ++i)
            r.gdn[i] = imp_ckpt(*x.api, v->gdn[i]);
        r.gqa_tokens = v->gqa_tokens, r.draft_rows = v->draft_rows, r.gdn_tokens = v->gdn_tokens,
        r.matched_gdn = v->matched_gdn, r.gqa_private_from = v->gqa_private_from,
        r.draft_private_from = v->draft_private_from;
    }
};
auto ccall(auto&& fn) {
    Err e{};
    check_cache_status(fn(&e), e);
}
}
KvResidencyPolicy::KvResidencyPolicy(const Options& o)
    : resident_(o.resident_memory_limit.has_value()), requested_capacity_(o.resident_memory_limit),
      capacity_(std::nullopt) {
}
bool KvResidencyPolicy::resident() const {
    return resident_;
}
Sz KvResidencyPolicy::capacity() const {
    return capacity_.value_or(0);
}
void KvResidencyPolicy::measure_available(Sz free_b) {
    if (requested_capacity_.has_value())
        capacity_ =
            std::min(*requested_capacity_, free_b - std::min(free_b, decoder_shared_reserve));
}
std::pair<int, int> KvResidencyPolicy::request_storage(int prompt, int cap, bool inc) {
    return inc ? std::pair{prompt, cap} : std::pair{cap, 0};
}
PrefixPrefillSnapshot::PrefixPrefillSnapshot(std::array<Sz, 4> sz, std::shared_ptr<void> st,
                                             std::byte* d)
    : sizes_(sz), storage_(std::move(st)), data_(d) {
}
PrefixPrefillSnapshot::~PrefixPrefillSnapshot() = default;
TextGdnState PrefixPrefillSnapshot::state(int bank) const {
    return {
        reinterpret_cast<SglangOpsSm100Bf16*>(data_ + (bank * sizes_[0] / kGdnLayers)),
        reinterpret_cast<float*>(data_ + sizes_[0] + (bank * sizes_[1] / kGdnLayers)),
    };
}
void PrefixPrefillSnapshot::capture_row(const void* h, const void* r, cudaStream_t s) const {
    auto* dst = data_ + sizes_[0] + sizes_[1];
    d2d(dst, h, sizes_[2], s, "Capture prefill checkpoint hidden row");
    d2d(dst + sizes_[2], r, sizes_[3], s, "Capture prefill checkpoint residual row");
}
void PrefixPrefillSnapshot::capture_state(TextGdnState st, cudaStream_t s) const {
    d2d(data_, st.history, sizes_[0], s, "Capture prefill checkpoint convolution");
    d2d(data_ + sizes_[0], st.recurrent, sizes_[1], s,
        "Capture prefill checkpoint recurrent state");
}
void PrefixPrefillSnapshot::restore(const std::array<void*, 4>& dsts, cudaStream_t s) const {
    const auto* src = data_;
    for (Sz p = 0; p < 4; ++p)
        d2d(dsts[p], src, sizes_[p], s, "Restore pooled decoder checkpoint state"),
            src += sizes_[p];
}
std::byte* PrefixPrefillSnapshot::data() const {
    return data_;
}
const std::array<Sz, 4>& PrefixPrefillSnapshot::sizes() const {
    return sizes_;
}
PrefixCapacityError::PrefixCapacityError(const char* msg, bool retry)
    : std::runtime_error(msg), retryable(retry) {
}
struct PrefixResidency::State {
    SglangCapabilityV1 binding;
    const SglangSequenceCacheV1* api;
    std::shared_ptr<SglangCachePoolV1> pool;
    std::shared_ptr<PrefixSlab> target;
    std::shared_ptr<PrefixSlab> draft;
    bool loans = false;
    explicit State(SglangCapabilityV1 b) : binding(b), api(&sequence_cache_api(b)) {
    }
};
PrefixSlab::PrefixSlab(std::shared_ptr<SglangCachePoolV1> pool, const SglangSequenceCacheV1& api,
                       bool draft)
    : pool_(std::move(pool)), api_(&api),
      slab_(api_->pool_slab(pool_.get(), static_cast<int32_t>(draft))) {
}
PrefixSlab::~PrefixSlab() = default;
Mxfp8KvCache PrefixSlab::cache(CacheLocation loc) const {
    SglangCacheSlabViewV1 r{};
    ccall([&](Err* e) { return api_->slab_view(slab_, loc.rank, loc.layer, &r, e); });
    return {r.key_payload, r.value_payload, r.key_scales, r.value_scales, r.page_count, r.kv_heads};
}
void PrefixSlab::copy_tail(int rank, TailCopy t, cudaStream_t s) const {
    ccall([&](Err* e) {
        return api_->slab_copy_tail(slab_, rank, t.destination, t.source, t.rows, s, e);
    });
}
PrefixResidency::PrefixResidency(const std::vector<int>& devs, bool en, bool dr,
                                 PrefixResidencyCapacity cap)
    : state_(std::make_unique<State>(sequence_cache_binding())) {
    chk(!devs.empty() && devs.size() <= kMaxR, "Invalid resident prefix device count");
    std::array<std::shared_ptr<DeviceArena>, kMaxR> arenas{};
    std::array<SglangCachePoolRankV1, kMaxR> rks{};
    std::string lay;
    for (Sz i = 0; i < devs.size(); ++i) {
        arenas[i] = DeviceArena::current(devs[i]);
        const auto g = devs.size() == 1 ? tp1_prefix_cache_layout
                                        : tp2_prefix_cache_layout(static_cast<int>(i));
        std::ranges::copy(prefix_gdn_state_bytes(g), rks[i].checkpoint_bytes);
        rks[i].device = devs[i], rks[i].kv_heads = g.kv_heads,
        rks[i].memory = arenas[i]->cache_memory(), rks[i].storage_owner = arenas[i]->identity(),
        lay += prefix_cache_domain(g) + '\n';
    }
    const SglangCachePoolOptionsV1 opts(
        SglangCacheIdentityV1(cache_string(sequence_cache_semantics()), cache_string(lay),
                              rks.front().storage_owner),
        rks.data(), devs.size(), static_cast<int32_t>(en), static_cast<int32_t>(dr), cap.lanes,
        cap.max_pages, cap.max_checkpoints, QwenTextModel::max_position_embeddings,
        qwen_text_model.layer_count / qwen_text_model.full_attention_interval);
    SglangCachePoolV1* pool = nullptr;
    auto& st = *state_;
    ccall([&](Err* e) { return st.api->create_pool(st.binding.context, &opts, &pool, e); });
    st.pool = {pool, st.api->release_pool};
    if (st.api->pool_slab(pool, 0) != nullptr)
        st.target = std::make_shared<PrefixSlab>(st.pool, *st.api, false);
    if (st.api->pool_slab(pool, 1) != nullptr)
        st.draft = std::make_shared<PrefixSlab>(st.pool, *st.api, true);
}
PrefixResidency::~PrefixResidency() = default;
const std::shared_ptr<PrefixSlab>& PrefixResidency::target() const {
    return state_->target;
}
const std::shared_ptr<PrefixSlab>& PrefixResidency::draft() const {
    return state_->draft;
}
ResidentPrefixRead PrefixResidency::lookup(const PrefixRankKeys& keys, int max_r, bool dr) {
    const auto h = ckeys(keys);
    ResRecv res{state_->api, {}};
    ccall([&](Err* e) {
        return state_->api->pool_lookup(state_->pool.get(), h.data(), keys.size(), max_r,
                                        static_cast<int32_t>(dr), &res, ResRecv::recv, e);
    });
    return std::move(res.read);
}
PrefixPages PrefixResidency::reserve_pages(const ResidentPrefixRead& rd, int cap, bool dr) {
    const auto& ps = dr ? rd.draft : rd.gqa;
    const auto sh = exp_pages(ps.data(), ps.size());
    SglangCacheResidentV1 hit{};
    hit.gqa_private_from = rd.gqa_private_from, hit.draft_private_from = rd.draft_private_from;
    (dr ? hit.draft : hit.gqa) = sh.data(), (dr ? hit.draft_count : hit.gqa_count) = sh.size();
    ResRecv res{state_->api, {}};
    Err e{};
    const auto st = state_->api->pool_reserve_pages(
        state_->pool.get(), &hit, {cap, static_cast<int32_t>(dr)}, &res, ResRecv::recv, &e);
    if (st == SGLANG_CACHE_BUSY || st == SGLANG_CACHE_CAPACITY)
        throw PrefixCapacityError(e.message, st == SGLANG_CACHE_BUSY);
    return check_cache_status(st, e), dr ? std::move(res.read.draft) : std::move(res.read.gqa);
}
PrefixSnapshots PrefixResidency::lookup_checkpoint(const PrefixRankKeys& keys, int mx, int& end) {
    const auto h = ckeys(keys);
    ResRecv res{state_->api, {}};
    ccall([&](Err* e) {
        return state_->api->pool_lookup_checkpoint(
            state_->pool.get(), {h.data(), keys.size(), mx, 0}, &res, ResRecv::recv, e);
    });
    return end = res.read.gdn_tokens, std::move(res.read.gdn);
}
PrefixSnapshots PrefixResidency::find_checkpoint(const PrefixRankKeys& keys, int end) {
    const auto h = ckeys(keys);
    ResRecv res{state_->api, {}};
    ccall([&](Err* e) {
        return state_->api->pool_lookup_checkpoint(
            state_->pool.get(), {h.data(), keys.size(), end, 1}, &res, ResRecv::recv, e);
    });
    return std::move(res.read.gdn);
}
bool PrefixResidency::enable_checkpoint_loans(std::span<const int> devs) {
    auto& st = *state_;
    if (st.loans)
        return true;
    if (devs.empty() || devs.size() > kMaxR)
        return false;
    std::array<std::shared_ptr<DeviceArena>, kMaxR> arenas;
    for (Sz r = 0; r < devs.size(); ++r) {
        if (!DeviceArena::active(devs[r]))
            return false;
        arenas[r] = DeviceArena::current(devs[r]);
    }
    SglangCacheLoanMemoryV1 mem{};
    if (!DeviceArena::checkpoint_loan_memory({arenas.data(), devs.size()}, mem))
        return false;
    const std::unique_ptr<void, void (*)(void*)> own(mem.owner.context, mem.owner.release);
    Err e{};
    const auto rc = st.api->pool_set_checkpoint_loans(st.pool.get(), &mem, &e);
    if (rc == SGLANG_CACHE_DECLINED)
        return false;
    return check_cache_status(rc, e), st.loans = true, true;
}
void PrefixResidency::disable_checkpoint_loans() {
    auto& st = *state_;
    if (!st.loans)
        return;
    ccall([&](Err* e) { return st.api->pool_set_checkpoint_loans(st.pool.get(), nullptr, e); });
    st.loans = false;
}
int PrefixResidency::restore_checkpoint(const PrefixRankKeys& keys, int mx, int mn,
                                        const std::array<CacheLoanRestoreRank, kMaxR>& rks) {
    if (!state_->loans || mx <= mn)
        return 0;
    const auto h = ckeys(keys);
    int32_t end = 0;
    Err e{};
    const auto st = state_->api->pool_restore_checkpoint_loan(
        state_->pool.get(), {h.data(), keys.size(), mx, 0}, mn, rks.data(), &end, &e);
    if (st == SGLANG_CACHE_LOAN_ERROR)
        throw CheckpointLoanError(e.message);
    return check_cache_status(st, e), end;
}
void PrefixResidency::commit_lookup(const ResidentPrefixRead& r, const PrefixRankKeys& keys,
                                    int res_gdn) {
    const auto h = ckeys(keys);
    ccall([&](Err* e) {
        return state_->api->pool_commit_lookup(state_->pool.get(), h.data(), keys.size(),
                                               {r.gqa_tokens, r.matched_gdn, res_gdn}, e);
    });
}
PrefixSnapshots PrefixResidency::reserve_checkpoint() {
    ResRecv res{state_->api, {}};
    Err e{};
    const auto st =
        state_->api->pool_reserve_checkpoint(state_->pool.get(), &res, ResRecv::recv, &e);
    if (st == SGLANG_CACHE_LOAN_ERROR)
        throw CheckpointLoanError(e.message);
    return check_cache_status(st, e), std::move(res.read.gdn);
}
void PrefixResidency::publish_pages(const PrefixRankKeys& keys, ResidentPrefixPageRange rg,
                                    bool dr) {
    if ((rg.pages == nullptr) || rg.end <= rg.begin)
        return;
    const auto n = ((rg.end - 1) / mxfp8_page_size) + 1 - (rg.begin / mxfp8_page_size);
    const auto h = ckeys(keys);
    const auto ps = exp_pages(rg.pages, n);
    const SglangCachePageRangeV1 in{ps.data(), ps.size(), rg.begin, rg.end};
    ccall([&](Err* e) {
        return state_->api->pool_publish_pages(state_->pool.get(), h.data(), keys.size(), &in,
                                               static_cast<int32_t>(dr), e);
    });
}
void PrefixResidency::publish_checkpoint(const PrefixRankKeys& keys, int end,
                                         const PrefixSnapshots& snaps) {
    if (!snaps.front())
        return;
    const auto h = ckeys(keys);
    std::array<SglangCacheCheckpointV1, kMaxR> sl{};
    for (Sz r = 0; r < keys.size(); ++r) {
        chk(snaps[r] != nullptr, "Missing resident prefix checkpoint rank");
        sl[r].data = snaps[r]->data(), sl[r].lease = clease(snaps[r]->storage_),
        std::ranges::copy(snaps[r]->sizes(), sl[r].bytes);
    }
    ccall([&](Err* e) {
        return state_->api->pool_publish_checkpoint(state_->pool.get(), h.data(), keys.size(), end,
                                                    sl.data(), e);
    });
}
SglangCachePoolStatsV1 PrefixResidency::stats() const {
    SglangCachePoolStatsV1 v{};
    return state_->api->pool_stats(state_->pool.get(), &v), v;
}
void PrefixResidency::reset() {
    ccall([&](Err* e) { return state_->api->pool_reset(state_->pool.get(), e); });
}
void PrefixResidency::quarantine() noexcept {
    state_->api->pool_quarantine(state_->pool.get());
}
}
