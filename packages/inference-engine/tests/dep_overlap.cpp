#include "sglang/abi/kvcache.h"
#include "sglang/abi/model.h"
#include "sglang/inference_engine/detail/dep_state.h"
#include "sglang/inference_engine/detail/engine.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <source_location>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {
using namespace std::chrono_literals;
using Location = std::source_location;
namespace engine = sglang::engine;
namespace cache = sglang::engine::cache;

void expect(bool ok, const char* msg, Location loc = Location::current()) {
    if (!ok)
        throw std::runtime_error(std::to_string(loc.line()) + ": " + msg);
}

struct MockLane {
    bool active = false;
    int prompt_len = 0;
    int max_new = 0;
    int committed = 0;
    int generated = 0;
    const void* cb_ctx = nullptr;
    int32_t (*claim_completion)(const void*) = nullptr;
};

struct MockModelCtx {
    int dp_ranks = 4;
    int page_capacity = 256;
    std::atomic<int> advance_delay_ms{0};
    std::atomic<int> fail_on_wave{0};
    std::atomic<bool> in_advance{false};
    std::atomic<int> race_violations{0};
    std::atomic<int> advance_calls{0};
    std::atomic<int> claim_calls{0};
    std::atomic<int> api_calls{0};
    std::array<std::array<MockLane, engine::kMaxDepLanes>, SGLANG_MODEL_DEP_RANKS_V2> lanes{};
    std::mutex staging_mu;
    std::array<std::vector<uint8_t>, 64> staging_bufs;
    std::array<bool, 64> staging_used{};
};

struct KeyHash {
    std::size_t operator()(const SglangKvKeyV1& k) const noexcept {
        std::size_t h = 0;
        std::memcpy(&h, k.bytes, sizeof(h));
        return h;
    }
};
struct KeyEq {
    bool operator()(const SglangKvKeyV1& a, const SglangKvKeyV1& b) const noexcept {
        return std::memcmp(a.bytes, b.bytes, SGLANG_KVCACHE_KEY_BYTES) == 0;
    }
};

struct MockKvCtx {
    MockModelCtx* model = nullptr;
    std::mutex mu;
    std::unordered_set<SglangKvKeyV1, KeyHash, KeyEq> keys;
    std::atomic<int> stores{0};
    std::atomic<int> stores_during_advance{0};
    std::atomic<int> loads{0};
    std::atomic<int> info_calls{0};
};

void clear_err(SglangErrorV1* err) noexcept {
    if (err != nullptr)
        err->message[0] = '\0';
}

struct KvAcquireSpec {
    int32_t rank = 0;
    uint32_t page_count = 0;
};
struct KvWaitSpec {
    uint64_t handle = 0;
    int64_t timeout_ns = 0;
};
struct KvXferSpec {
    int32_t rank = 0;
    const uint32_t* page_ids = nullptr;
    uint32_t page_count = 0;
    uint64_t staging_handle = 0;
};

int32_t mock_session_create(void* ctx, SglangModelSessionOptionsV2* opts,
                            SglangModelSessionV2** out, SglangErrorV1* err) noexcept {
    clear_err(err);
    auto* m = static_cast<MockModelCtx*>(ctx);
    if (opts->dep_page_capacity == 0)
        opts->dep_page_capacity = m->page_capacity;
    *out = reinterpret_cast<SglangModelSessionV2*>(m);
    return SGLANG_MODEL_V2_OK;
}
void mock_session_destroy(SglangModelSessionV2* sess) noexcept {
    auto* m = reinterpret_cast<MockModelCtx*>(sess);
    m->api_calls.fetch_add(1, std::memory_order_relaxed);
}
int32_t mock_admit(SglangModelSessionV2* sess, int32_t rank, int32_t lane,
                   const SglangModelRequestV2* req, const SglangModelDepAdmitV2* dep,
                   int32_t* cached_out, SglangErrorV1* err) noexcept {
    clear_err(err);
    if (cached_out != nullptr)
        *cached_out = 0;
    auto* m = reinterpret_cast<MockModelCtx*>(sess);
    if (m->in_advance.load(std::memory_order_acquire))
        m->race_violations.fetch_add(1, std::memory_order_relaxed);
    auto& slot = m->lanes[static_cast<std::size_t>(rank)][static_cast<std::size_t>(lane)];
    slot = MockLane{
        true,
        static_cast<int>(req->prompt.size),
        req->max_new_tokens,
        dep->replay_begin,
        0,
        req->callback_ctx,
        req->claim_completion,
    };
    return SGLANG_MODEL_V2_OK;
}
int32_t mock_cancel(SglangModelSessionV2* sess, int32_t rank, int32_t lane,
                    SglangErrorV1* err) noexcept {
    clear_err(err);
    auto* m = reinterpret_cast<MockModelCtx*>(sess);
    if (m->in_advance.load(std::memory_order_acquire))
        m->race_violations.fetch_add(1, std::memory_order_relaxed);
    m->lanes[static_cast<std::size_t>(rank)][static_cast<std::size_t>(lane)] = MockLane{};
    return SGLANG_MODEL_V2_OK;
}
SglangModelStepV2 step_lane(MockModelCtx& m, int32_t rank, const SglangModelDepLanePlanV2& ln,
                            MockLane& slot, uint64_t seq) noexcept {
    SglangModelStepV2 step{};
    step.rank = rank;
    step.lane = ln.lane;
    step.token = -1;
    step.finish_reason = SGLANG_MODEL_FINISH_NONE_V2;
    if (ln.phase == SGLANG_MODEL_DEP_PHASE_PREFILL) {
        step.committed_end = ln.end;
        slot.committed = ln.end;
        if (ln.end == slot.prompt_len) {
            if (slot.max_new == 0) {
                step.finish_reason = SGLANG_MODEL_FINISH_LENGTH_V2;
            } else {
                step.token = static_cast<int32_t>((seq + ln.lane) % 1000);
                ++slot.generated;
                if (slot.generated >= slot.max_new)
                    step.finish_reason = SGLANG_MODEL_FINISH_LENGTH_V2;
            }
        }
    } else {
        step.committed_end = ln.begin + 1;
        step.decode = 1;
        slot.committed = ln.begin + 1;
        step.token = static_cast<int32_t>((seq + slot.generated) % 1000);
        ++slot.generated;
        if (slot.generated >= slot.max_new)
            step.finish_reason = SGLANG_MODEL_FINISH_LENGTH_V2;
    }
    if (step.finish_reason != SGLANG_MODEL_FINISH_NONE_V2 && slot.claim_completion != nullptr) {
        m.claim_calls.fetch_add(1, std::memory_order_relaxed);
        if (slot.claim_completion(slot.cb_ctx) == 0)
            step.finish_reason = SGLANG_MODEL_FINISH_CANCELLED_V2;
    }
    return step;
}
bool validate_lane_pages(MockModelCtx& m, const MockLane& slot,
                         const SglangModelDepLanePlanV2& ln) noexcept {
    if (!slot.active || ln.pages == nullptr || ln.page_count == 0) {
        m.race_violations.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    for (std::size_t p = 0; p < ln.page_count; ++p)
        if (ln.pages[p] < 0 || ln.pages[p] >= m.page_capacity)
            m.race_violations.fetch_add(1, std::memory_order_relaxed);
    return true;
}
int32_t mock_advance(SglangModelSessionV2* sess, uint64_t seq, const SglangModelAdvancePlanV2* plan,
                     SglangModelStepSinkV2 sink, void* sink_ctx, SglangErrorV1* err) noexcept {
    auto* m = reinterpret_cast<MockModelCtx*>(sess);
    m->in_advance.store(true, std::memory_order_release);
    const int wave_no = m->advance_calls.fetch_add(1, std::memory_order_acq_rel) + 1;
    const int delay = m->advance_delay_ms.load(std::memory_order_acquire);
    if (delay > 0)
        std::this_thread::sleep_for(std::chrono::milliseconds(delay));
    if (m->fail_on_wave.load(std::memory_order_acquire) == wave_no) {
        m->in_advance.store(false, std::memory_order_release);
        if (err != nullptr)
            std::strncpy(err->message, "Injected wave failure", sizeof(err->message) - 1);
        return SGLANG_MODEL_V2_ERROR;
    }
    for (std::size_t r = 0; r < plan->dep_rank_count; ++r) {
        const auto& rp = plan->dep_ranks[r];
        for (std::size_t i = 0; i < rp.lane_count; ++i) {
            const auto& ln = rp.lanes[i];
            auto& slot =
                m->lanes[static_cast<std::size_t>(rp.rank)][static_cast<std::size_t>(ln.lane)];
            if (!validate_lane_pages(*m, slot, ln)) {
                m->in_advance.store(false, std::memory_order_release);
                return SGLANG_MODEL_V2_ERROR;
            }
            const auto step = step_lane(*m, rp.rank, ln, slot, seq);
            if (sink(sink_ctx, &step) != SGLANG_MODEL_V2_OK) {
                m->in_advance.store(false, std::memory_order_release);
                return SGLANG_MODEL_V2_ERROR;
            }
        }
    }
    m->in_advance.store(false, std::memory_order_release);
    return SGLANG_MODEL_V2_OK;
}
int32_t mock_query_json(void* ctx, const SglangModelSessionV2* sess, const char* topic,
                        SglangByteSinkV2 write, void* wctx, SglangErrorV1* err) noexcept {
    (void)sess;
    (void)topic;
    clear_err(err);
    static_cast<MockModelCtx*>(ctx)->api_calls.fetch_add(1, std::memory_order_relaxed);
    constexpr const char kJson[] = R"({"present":false})";
    return write(wctx, {kJson, sizeof(kJson) - 1}) == 0 ? SGLANG_MODEL_V2_OK
                                                        : SGLANG_MODEL_V2_ERROR;
}
int32_t kv_acquire_impl(MockModelCtx& m, KvAcquireSpec spec, SglangModelKvStagingV2* out) noexcept {
    const std::scoped_lock lk(m.staging_mu);
    for (std::size_t i = 0; i < m.staging_used.size(); ++i) {
        if (m.staging_used[i])
            continue;
        m.staging_used[i] = true;
        const std::size_t n = std::min<std::size_t>(spec.page_count, 64);
        m.staging_bufs[i].resize(n * static_cast<std::size_t>(cache::dep_page_bytes));
        out->handle = i + 1;
        out->host_ptr = m.staging_bufs[i].data();
        out->byte_capacity = m.staging_bufs[i].size();
        out->max_pages = static_cast<uint32_t>(n);
        out->rank = spec.rank;
        return SGLANG_MODEL_V2_OK;
    }
    return SGLANG_MODEL_V2_RETRY;
}
int32_t mock_kv_acquire(SglangModelSessionV2* sess, int32_t rank, uint32_t page_count,
                        SglangModelKvStagingV2* out, SglangErrorV1* err) noexcept {
    clear_err(err);
    return kv_acquire_impl(*reinterpret_cast<MockModelCtx*>(sess), {rank, page_count}, out);
}
void mock_kv_release(SglangModelSessionV2* sess, uint64_t handle) noexcept {
    auto* m = reinterpret_cast<MockModelCtx*>(sess);
    const std::scoped_lock lk(m->staging_mu);
    if (handle >= 1 && handle <= m->staging_used.size())
        m->staging_used[static_cast<std::size_t>(handle - 1)] = false;
}
int32_t kv_xfer_impl(MockModelCtx& m, KvXferSpec spec, SglangErrorV1* err) noexcept {
    (void)spec;
    clear_err(err);
    m.api_calls.fetch_add(1, std::memory_order_relaxed);
    return SGLANG_MODEL_V2_OK;
}
int32_t mock_kv_xfer(SglangModelSessionV2* sess, int32_t rank, const uint32_t* page_ids,
                     uint32_t page_count, uint64_t staging_handle, SglangErrorV1* err) noexcept {
    return kv_xfer_impl(*reinterpret_cast<MockModelCtx*>(sess),
                        {rank, page_ids, page_count, staging_handle}, err);
}
int32_t kv_wait_impl(MockModelCtx& m, KvWaitSpec spec, int32_t* ready_out,
                     SglangErrorV1* err) noexcept {
    (void)spec;
    clear_err(err);
    m.api_calls.fetch_add(1, std::memory_order_relaxed);
    *ready_out = 1;
    return SGLANG_MODEL_V2_OK;
}
int32_t mock_kv_wait(SglangModelSessionV2* sess, uint64_t staging_handle, int64_t timeout_ns,
                     int32_t* ready_out, SglangErrorV1* err) noexcept {
    return kv_wait_impl(*reinterpret_cast<MockModelCtx*>(sess), {staging_handle, timeout_ns},
                        ready_out, err);
}

SglangModelV2 make_model_api() {
    SglangModelV2 api{};
    api.struct_size = sizeof(SglangModelV2);
    api.session_create = mock_session_create;
    api.session_destroy = mock_session_destroy;
    api.admit = mock_admit;
    api.cancel = mock_cancel;
    api.advance = mock_advance;
    api.query_json = mock_query_json;
    api.kv_staging_acquire = mock_kv_acquire;
    api.kv_staging_release = mock_kv_release;
    api.kv_pages_export_async = mock_kv_xfer;
    api.kv_pages_import_async = mock_kv_xfer;
    api.kv_transfer_wait = mock_kv_wait;
    return api;
}

int32_t kv_info(void* ctx, SglangKvCacheInfoV1* out) noexcept {
    static_cast<MockKvCtx*>(ctx)->info_calls.fetch_add(1, std::memory_order_relaxed);
    *out = {};
    out->enabled = 1;
    out->ready = 1;
    out->page_bytes = static_cast<uint32_t>(cache::dep_page_bytes);
    out->min_load_pages = 2;
    return SGLANG_KVCACHE_OK;
}
int32_t kv_ready(void* ctx) noexcept {
    static_cast<MockKvCtx*>(ctx)->info_calls.fetch_add(1, std::memory_order_relaxed);
    return 1;
}
int32_t kv_lookup_hint(void* ctx, const SglangKvKeyV1* keys, uint32_t count,
                       uint32_t* matched) noexcept {
    auto* kv = static_cast<MockKvCtx*>(ctx);
    const std::scoped_lock lk(kv->mu);
    uint32_t n = 0;
    while (n < count && kv->keys.contains(keys[n]))
        ++n;
    *matched = n;
    return SGLANG_KVCACHE_OK;
}
int32_t kv_store_async(void* ctx, const SglangKvStoreReqV1* req, SglangKvDoneFnV1 on_done,
                       void* user_ctx, SglangErrorV1* err) noexcept {
    clear_err(err);
    auto* kv = static_cast<MockKvCtx*>(ctx);
    kv->stores.fetch_add(1, std::memory_order_relaxed);
    if (kv->model->in_advance.load(std::memory_order_acquire))
        kv->stores_during_advance.fetch_add(1, std::memory_order_relaxed);
    {
        const std::scoped_lock lk(kv->mu);
        for (uint32_t i = 0; i < req->page_count; ++i)
            kv->keys.insert(req->keys[i]);
    }
    on_done(user_ctx, SGLANG_KVCACHE_OK, req->page_count);
    return SGLANG_KVCACHE_OK;
}
int32_t kv_load_sync(void* ctx, const SglangKvLoadReqV1* req, uint32_t* loaded,
                     SglangErrorV1* err) noexcept {
    clear_err(err);
    auto* kv = static_cast<MockKvCtx*>(ctx);
    const std::scoped_lock lk(kv->mu);
    uint32_t n = 0;
    while (n < req->page_count && kv->keys.contains(req->keys[n]))
        ++n;
    *loaded = n;
    if (n > 0)
        kv->loads.fetch_add(1, std::memory_order_relaxed);
    return SGLANG_KVCACHE_OK;
}
int32_t kv_drain(void* ctx, uint32_t timeout_ms, SglangErrorV1* err) noexcept {
    (void)timeout_ms;
    clear_err(err);
    static_cast<MockKvCtx*>(ctx)->info_calls.fetch_add(1, std::memory_order_relaxed);
    return SGLANG_KVCACHE_OK;
}
int32_t kv_clear(void* ctx, SglangErrorV1* err) noexcept {
    clear_err(err);
    auto* kv = static_cast<MockKvCtx*>(ctx);
    const std::scoped_lock lk(kv->mu);
    kv->keys.clear();
    return SGLANG_KVCACHE_OK;
}

SglangKvCacheExternalV1 make_kv_api() {
    SglangKvCacheExternalV1 api{};
    api.struct_size = sizeof(SglangKvCacheExternalV1);
    api.info = kv_info;
    api.ready = kv_ready;
    api.lookup_prefix_hint = kv_lookup_hint;
    api.store_async = kv_store_async;
    api.load_sync = kv_load_sync;
    api.drain = kv_drain;
    api.clear = kv_clear;
    return api;
}

struct OptsSpec {
    int dp_ranks = 4;
    int page_cap = 256;
};
struct PromptSpec {
    int len = 256;
    int seed = 0;
    int max_new = 1;
};

engine::SchedulerOptions make_opts(OptsSpec spec) {
    engine::SchedulerOptions o{};
    o.config.dp_size = spec.dp_ranks;
    o.config.ep_size = spec.dp_ranks;
    o.config.prefix_cache_enabled = 1;
    o.config.max_active = 16;
    o.dep.page_capacity = spec.page_cap;
    o.dep.max_lanes = 16;
    o.dep.max_target_rows = 32768;
    o.dep.mtp_steps = 0;
    o.dep_prefix_rewind = 140;
    o.dep_max_waiting = 64;
    return o;
}

engine::EnginePrompt make_prompt(PromptSpec spec) {
    engine::EnginePrompt p;
    p.prompt.resize(static_cast<std::size_t>(spec.len));
    for (int i = 0; i < spec.len; ++i)
        p.prompt[static_cast<std::size_t>(i)] = ((spec.seed * 131) + i) % 32000;
    p.options.max_new_tokens = spec.max_new;
    return p;
}

using StepCb = std::function<bool(const engine::EngineResult&, bool)>;

engine::EngineResult run_one(engine::EngineService& svc, int rank, engine::EnginePrompt prompt,
                             StepCb cb = StepCb{}) {
    std::vector<engine::EnginePrompt> batch;
    batch.push_back(std::move(prompt));
    const auto tk = svc.submit(rank, batch);
    engine::EngineResult last{};
    engine::EngineCallbacks ecb{};
    ecb.on_output = [&](std::size_t, const engine::EngineResult& r, bool fin) {
        last = r;
        return cb ? cb(r, fin) : true;
    };
    const bool ok = svc.run_engine(0, batch, tk, ecb);
    if (!ok) {
        svc.cancel_ticket(tk);
        svc.drain_ticket(tk);
    }
    expect(ok, "Engine run returned cancelled unexpectedly");
    return last;
}

void test_idle_and_prefix_hit() {
    MockModelCtx mctx{};
    const auto mapi = make_model_api();
    const engine::KvCacheProvider no_kv{};
    auto svc = engine::make_dep_engine({&mapi, &mctx}, no_kv, "overlap-test", make_opts({4, 256}));
    svc->open();
    const auto r1 = run_one(*svc, 0, make_prompt({1024, 7, 4}));
    expect(r1.output_token_ids.size() == 4, "Wrong token count on idle request");
    expect(r1.cached_prompt_tokens == 0, "Cold request reported cache hit");
    const auto m1 = svc->metrics();
    if (!m1.dep)
        throw std::runtime_error("Missing DEP metrics");
    const auto& d1 = *m1.dep;
    expect(d1.ranks[0].pinned_pages == 0, "Pages remained pinned after idle completion");
    expect(d1.ranks[0].resident_pages == 4, "Completed pages not published before return");
    const auto r2 = run_one(*svc, 0, make_prompt({1024, 7, 2}));
    expect(r2.cached_prompt_tokens == 768, "Immediate follow-up missed prefix cache");
    expect(mctx.race_violations.load() == 0, "Detected model concurrency violation");
    expect(mctx.claim_calls.load() >= 2, "claim_completion was not exercised");
}

void test_true_cpu_gpu_overlap_and_lmcache() {
    MockModelCtx mctx{};
    mctx.page_capacity = 512;
    mctx.advance_delay_ms.store(20);
    const auto mapi = make_model_api();
    MockKvCtx kvctx{};
    kvctx.model = &mctx;
    const auto kvapi = make_kv_api();
    auto svc = engine::make_dep_engine({&mapi, &mctx}, {&kvapi, &kvctx}, "overlap-lm",
                                       make_opts({4, 512}));
    svc->open();
    std::atomic<int> notify_during_advance{0};
    std::jthread decoder([&] {
        run_one(*svc, 0, make_prompt({256, 1, 8}), [&](const engine::EngineResult&, bool) {
            if (mctx.in_advance.load(std::memory_order_acquire))
                notify_during_advance.fetch_add(1, std::memory_order_relaxed);
            return true;
        });
    });
    std::jthread filler([&] { run_one(*svc, 1, make_prompt({9216, 42, 2})); });
    decoder.join();
    filler.join();
    svc->quiesce_engine();
    expect(notify_during_advance.load() > 0,
           "Token notifications did not overlap with next GPU wave");
    expect(kvctx.stores.load() > 0, "LMCache offload did not trigger");
    expect(kvctx.stores_during_advance.load() > 0,
           "Deferred publish and LMCache offload did not overlap with GPU wave");
    expect(mctx.race_violations.load() == 0, "Detected model race under overlap");
    const auto loaded = run_one(*svc, 2, make_prompt({9216, 42, 1}));
    expect(loaded.cached_prompt_tokens >= 8192, "Pre-probe LMCache load did not populate hit");
    expect(kvctx.loads.load() > 0, "LMCache load_sync was not invoked");
}

void test_finish_publish_visibility_under_overlap() {
    MockModelCtx mctx{};
    mctx.advance_delay_ms.store(12);
    const auto mapi = make_model_api();
    const engine::KvCacheProvider no_kv{};
    auto svc = engine::make_dep_engine({&mapi, &mctx}, no_kv, "overlap-vis", make_opts({4, 256}));
    svc->open();
    std::jthread bg([&] { run_one(*svc, 1, make_prompt({256, 99, 10})); });
    std::this_thread::sleep_for(5ms);
    const auto first = run_one(*svc, 0, make_prompt({1024, 55, 1}));
    expect(first.output_token_ids.size() == 1, "First request did not finish");
    const auto second = run_one(*svc, 0, make_prompt({1024, 55, 1}));
    expect(second.cached_prompt_tokens == 768,
           "Finished request returned before its KV pages were published");
    bg.join();
    svc->quiesce_engine();
    expect(mctx.race_violations.load() == 0, "Detected race during concurrent finish/publish");
}

void test_cancel_reset_and_lifecycle_stress() {
    MockModelCtx mctx{};
    mctx.advance_delay_ms.store(4);
    const auto mapi = make_model_api();
    const engine::KvCacheProvider no_kv{};
    auto svc =
        engine::make_dep_engine({&mapi, &mctx}, no_kv, "overlap-stress", make_opts({4, 256}));
    svc->open();
    std::atomic<int> reset_rejects{0};
    std::vector<std::jthread> clients;
    clients.reserve(8);
    for (int t = 0; t < 8; ++t) {
        clients.emplace_back([&, t] {
            for (int iter = 0; iter < 4; ++iter) {
                std::vector<engine::EnginePrompt> batch;
                batch.push_back(make_prompt({512, (t * 17) + iter, 6}));
                int seen = 0;
                engine::EngineCallbacks cb{};
                cb.on_output = [&](std::size_t, const engine::EngineResult&, bool) {
                    ++seen;
                    return (t % 2 != 0) || seen < 2;
                };
                try {
                    const auto tk = svc->submit(t % 4, batch);
                    if (!svc->run_engine(t, batch, tk, cb)) {
                        svc->cancel_ticket(tk);
                        svc->drain_ticket(tk);
                    }
                } catch (const engine::CacheResetUnavailable&) {
                    reset_rejects.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    std::jthread observer([&] {
        for (int i = 0; i < 20; ++i) {
            (void)svc->metrics();
            (void)svc->runtime_state();
            std::this_thread::sleep_for(2ms);
        }
    });
    clients.clear();
    observer.join();
    svc->quiesce_engine();
    const auto before_reset = svc->metrics();
    if (!before_reset.dep)
        throw std::runtime_error("Missing pre-reset DEP metrics");
    const auto& br = *before_reset.dep;
    for (int r = 0; r < 4; ++r)
        expect(br.ranks[r].pinned_pages == 0, "Pinned page leak after stress");
    expect(svc->reset_prefix_cache(), "reset_prefix_cache failed");
    const auto after_reset = svc->metrics();
    if (!after_reset.dep)
        throw std::runtime_error("Missing post-reset DEP metrics");
    const auto& ar = *after_reset.dep;
    expect(ar.cache_epoch == br.cache_epoch + 1, "cache_epoch did not advance on reset");
    for (int r = 0; r < 4; ++r)
        expect(ar.ranks[r].resident_pages == 0 && ar.ranks[r].pinned_pages == 0,
               "Cache not empty after reset_prefix_cache");
    const auto post = run_one(*svc, 0, make_prompt({512, 1, 2}));
    expect(post.output_token_ids.size() == 2, "Engine did not recover after reset");
    expect(mctx.race_violations.load() == 0, "Race violation during stress test");
    expect(reset_rejects.load() >= 0, "Invalid rejection counter");
}

void test_destruction_while_inflight_and_error_propagation() {
    const engine::KvCacheProvider no_kv{};
    {
        MockModelCtx mctx{};
        mctx.advance_delay_ms.store(30);
        const auto mapi = make_model_api();
        auto svc =
            engine::make_dep_engine({&mapi, &mctx}, no_kv, "overlap-dtor", make_opts({4, 256}));
        svc->open();
        std::vector<engine::EnginePrompt> batch;
        batch.push_back(make_prompt({256, 3, 2}));
        const auto tk = svc->submit(0, batch);
        (void)tk;
        while (mctx.advance_calls.load(std::memory_order_acquire) == 0)
            std::this_thread::sleep_for(1ms);
        svc.reset();
        expect(mctx.race_violations.load() == 0, "Race during destruction while wave inflight");
    }
    {
        MockModelCtx mctx{};
        mctx.advance_delay_ms.store(5);
        mctx.fail_on_wave.store(2);
        const auto mapi = make_model_api();
        auto svc =
            engine::make_dep_engine({&mapi, &mctx}, no_kv, "overlap-err", make_opts({4, 256}));
        svc->open();
        bool caught = false;
        try {
            (void)run_one(*svc, 0, make_prompt({256, 5, 6}));
        } catch (const std::runtime_error&) {
            caught = true;
        }
        expect(caught, "GPU launcher wave error did not propagate to client");
    }
    {
        MockModelCtx mctx{};
        const auto mapi = make_model_api();
        auto svc =
            engine::make_dep_engine({&mapi, &mctx}, no_kv, "overlap-val", make_opts({4, 256}));
        svc->open();
        engine::EnginePrompt bad;
        bad.prompt = {1, -5, 3};
        bad.options.max_new_tokens = 1;
        std::vector<engine::EnginePrompt> batch;
        batch.push_back(std::move(bad));
        bool rejected = false;
        try {
            (void)svc->submit(0, batch);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        expect(rejected, "Negative prompt token was not rejected in submit()");
    }
}
}

int main() {
    try {
        test_idle_and_prefix_hit();
        test_true_cpu_gpu_overlap_and_lmcache();
        test_finish_publish_visibility_under_overlap();
        test_cancel_reset_and_lifecycle_stress();
        test_destruction_while_inflight_and_error_propagation();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "dep_overlap.cpp:" << error.what() << '\n';
        return 1;
    }
}
