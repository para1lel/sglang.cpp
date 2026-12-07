#include "sglang/generation_scheduler/detail/engine.h"
#include "sglang/runtime/cache/prefix_payload.h"
#include "sglang/sequence_cache_api.h"
#include <algorithm>
#include <bitset>
#include <cstddef>
#include <iostream>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
namespace sglang::server {
namespace {
constexpr auto mcall = [](auto&& fn) {
    SglangErrorV1 e{};
    check_model_status(fn(&e), e);
};
struct ReqView {
    ReqView(const std::vector<int>& p, const SglangModelConstraintV1* c,
            const SglangModelMediaV1* m, const ModelReqCb& cb)
        : options(*cb.options, c) {
        const auto& o = *cb.options;
        keys.reserve(o.prefix_cache_keys.size());
        for (const auto& k : o.prefix_cache_keys)
            keys.push_back(k->handle());
        auto const ts = [](const void* ctx, SglangModelTokensV1 t,
                           int32_t term) noexcept -> int32_t {
            try {
                return static_cast<const ModelReqCb*>(ctx)->options->text_stop(
                    t.data, static_cast<int>(t.size), term != 0);
            } catch (...) {
                return -1;
            }
        };
        auto const cc = [](const void* ctx) noexcept -> int32_t {
            try {
                return static_cast<int32_t>(
                    static_cast<const ModelReqCb*>(ctx)->options->claim_completion());
            } catch (...) {
                return 0;
            }
        };
        value =
            SglangModelRequestV1(SglangModelTokensV1(p.data(), p.size()), options.value, m, &cb,
                                 o.text_stop ? +ts : nullptr, o.claim_completion ? +cc : nullptr,
                                 keys.data(), keys.size(), cb.model_instance);
    }
    ModelOptionView options;
    std::vector<const SglangCacheKeysV1*> keys;
    SglangModelRequestV1 value{};
};
void read_dep_output(const SglangModelStepV1& in, DepStep& res) {
    if (in.extra_tokens.size <= decoder_batch_max_mtp_steps) {
        read_model_step(in, res.output);
        return;
    }
    if (in.extra_tokens.size != decoder_batch_max_mtp_steps + 1 || in.token < 0)
        throw std::runtime_error("Model DEP provider returned too many output tokens");
    auto first = in;
    first.extra_tokens.size = decoder_batch_max_mtp_steps,
    first.finish_reason = SGLANG_MODEL_FINISH_NONE,
    first.mtp_accepted_tokens = std::min(in.mtp_accepted_tokens, decoder_batch_max_mtp_steps + 1),
    read_model_step(first, res.output);
    auto& tail = res.overflow;
    tail.token = in.extra_tokens.data[decoder_batch_max_mtp_steps],
    tail.finish_reason = read_model_finish(in.finish_reason),
    tail.mtp_accepted_tokens = in.mtp_accepted_tokens - first.mtp_accepted_tokens;
    if (in.extra_generated_logprobs != nullptr)
        tail.generated_logprobs =
            read_model_logprobs(in.extra_generated_logprobs[decoder_batch_max_mtp_steps]);
}
constexpr auto trace_cache = [](const DecoderPrefixCacheStats& s) {
    std::cerr << "prefix cache entries=" << s.entries << " pages=" << s.pages
              << " device_bytes=" << s.device_bytes << " hits=" << s.hits
              << " cached_tokens=" << s.cached_tokens << " prefill_tokens=" << s.prefill_tokens
              << " stores=" << s.stores << " evictions=" << s.evictions << '\n';
};
}
SchedulerEngine::SchedulerEngine() = default;
SchedulerEngine::~SchedulerEngine() = default;
SchedulerEngine::Ticket SchedulerEngine::submit(std::vector<BatchPrompt>& prompts) {
    (void)prompts;
    return {};
}
void SchedulerEngine::cancel_ticket(const Ticket& ticket) noexcept {
    (void)ticket;
}
void SchedulerEngine::drain_ticket(const Ticket& ticket) noexcept {
    (void)ticket;
}
ModelSession::ModelSession(SchedulerProviders p, const ModelSessionOptions& o)
    : api_(static_cast<const SglangModelBatchV1*>(p.model.api)), inst_(p.model_instance) {
    const SglangModelBatchOptionsV1 in(
        static_cast<int32_t>(o.cuda_graphs), o.max_active, o.max_num_batched_tokens,
        static_cast<int32_t>(o.tp_verification_graphs),
        static_cast<int32_t>(o.resident_prefix_cache), o.prefix_gqa_pages, o.prefix_gdn_slots);
    mcall(
        [&](SglangErrorV1* e) { return api_->session_create(p.model.context, &in, &session_, e); });
    if (session_ == nullptr)
        throw std::runtime_error("Model batch provider returned no session");
}
ModelSession::~ModelSession() {
    if (session_ != nullptr)
        api_->session_release(session_);
}
int ModelSession::admit(int slot, std::vector<int>&& prompt, const DecoderOptions& o,
                        const SglangModelConstraintV1* c, const SglangModelMediaV1* m) {
    auto& cb = cb_.at(slot);
    cb = {&o, inst_};
    const ReqView in(prompt, c, m, cb);
    int cached = 0;
    mcall([&](SglangErrorV1* e) { return api_->admit(session_, slot, &in.value, &cached, e); });
    const auto consumed = std::move(prompt);
    static_cast<void>(consumed);
    return cached;
}
void ModelSession::cancel(int slot) {
    mcall([&](SglangErrorV1* e) { return api_->cancel(session_, slot, e); });
}
ModelSession::Steps ModelSession::advance_chunked(const Selection& sel, std::span<const int> order,
                                                  DecoderBatchStepStats* st) {
    std::bitset<decoder_batch_max_lanes> lanes;
    for (std::size_t i = 0; i < sel.size(); ++i)
        lanes.set(i, sel[i]);
    Steps steps{};
    SglangModelStepStatsV1 out{};
    if (st != nullptr)
        out.prefill_rows = st->prefill_rows.data(),
        out.prefill_row_capacity = st->prefill_rows.size();
    auto cb = [](void* ctx, int32_t slot, const SglangModelStepV1* in) noexcept -> int {
        try {
            return read_model_step(*in, static_cast<Steps*>(ctx)->at(slot)), SGLANG_MODEL_OK;
        } catch (...) {
            return SGLANG_MODEL_ERROR;
        }
    };
    mcall([&](SglangErrorV1* e) {
        return api_->advance(session_, lanes.to_ullong(), order.data(), order.size(), +cb, &steps,
                             st ? &out : nullptr, e);
    });
    if (st != nullptr)
        st->prefill_workspace_bytes = out.prefill_workspace_bytes,
        st->graph_slots = out.graph_slots, st->peak_request_bytes = out.peak_request_bytes,
        st->verification_lanes = out.verification_lanes,
        st->verification_rows = out.verification_rows,
        st->sampling_workspace_bytes = out.sampling_workspace_bytes,
        st->constraint_workspace_bytes = out.constraint_workspace_bytes,
        st->target_rows = out.target_rows,
        st->verification_graph_slots = out.verification_graph_slots,
        st->layerwise_prefill_groups = out.layerwise_prefill_groups,
        st->layerwise_prefill_rows = out.layerwise_prefill_rows;
    return steps;
}
bool ModelSession::available() const {
    return api_->available(session_) != 0;
}
DecoderPrefixCacheStats ModelSession::prefix_cache_stats() const {
    SglangModelCacheStatsV1 st{};
    mcall([&](SglangErrorV1* e) { return api_->prefix_cache_stats(session_, &st, e); });
    return read_model_cache_stats(st);
}
void ModelSession::reset_prefix_cache() {
    mcall([&](SglangErrorV1* e) { return api_->reset_prefix_cache(session_, e); });
}
std::size_t ModelSession::request_device_allocation_bytes() const {
    std::size_t b = 0;
    mcall([&](SglangErrorV1* e) { return api_->request_device_allocation_bytes(session_, &b, e); });
    return b;
}
void ModelSession::release_retired_allocations() {
    mcall([&](SglangErrorV1* e) { return api_->release_retired_allocations(session_, e); });
}
BatchTrace::BatchTrace(bool tc, const DecoderPrefixCacheStats& c)
    : trace_cache_(tc), last_cache_(c) {
    if (trace_cache_)
        trace_cache(c);
}
void BatchTrace::failed(std::size_t bytes) {
    std::cerr << "batch width=0 decode=0 request_bytes=" << bytes << '\n', last_bytes_ = 0;
}
namespace {
void trace_mtp_lanes(const BatchTrace::Steps& steps, const DecoderBatchStepStats& s) {
    std::cerr << "batch verify lanes=" << s.verification_lanes << " rows=" << s.verification_rows
              << " peak_request_bytes=" << s.peak_request_bytes << '\n';
    for (int i = 0; i < decoder_batch_max_lanes; ++i)
        if (const auto& st = steps[i]; st.mtp_verified_rows != 0 || st.mtp_boundary)
            std::cerr << "batch mtp slot=" << i << " drafted=" << st.mtp_drafted_tokens
                      << " accepted=" << st.mtp_accepted_tokens
                      << " verified=" << st.mtp_verified_rows
                      << " replayed=" << st.mtp_replayed_rows
                      << " boundary=" << static_cast<int>(st.mtp_boundary) << '\n';
}
void trace_active_step(const BatchTrace::Steps& steps, const DecoderBatchStepStats& s,
                       BatchTrace::Limits lim) {
    std::cerr << "batch prefill_rows=";
    for (int i = 0; i < std::max(lim.max_active, decoder_batch_max_mtp_lanes); ++i)
        std::cerr << ((i != 0) ? "," : "") << s.prefill_rows[i];
    std::cerr << " workspace_bytes=" << s.prefill_workspace_bytes
              << "\nbatch target_rows=" << s.target_rows
              << " step_budget=" << lim.max_num_batched_tokens << '\n';
    if (s.layerwise_prefill_groups != 0)
        std::cerr << "batch layerwise_prefill_groups=" << s.layerwise_prefill_groups
                  << " rows=" << s.layerwise_prefill_rows << '\n';
    if (s.graph_slots != 0U)
        std::cerr << "batch graph_slots=" << s.graph_slots << '\n';
    if (s.verification_graph_slots != 0)
        std::cerr << "batch verification_graph_slots=" << s.verification_graph_slots << '\n';
    if (s.sampling_workspace_bytes != 0U)
        std::cerr << "batch sampling_workspace_bytes=" << s.sampling_workspace_bytes << '\n';
    if (s.constraint_workspace_bytes != 0U)
        std::cerr << "batch constraint_workspace_bytes=" << s.constraint_workspace_bytes << '\n';
    if (lim.mtp_steps != 0)
        trace_mtp_lanes(steps, s);
    else
        std::cerr << "batch peak_request_bytes=" << s.peak_request_bytes << '\n';
}
}
void BatchTrace::step(int width, const Steps& steps, const DecoderBatchStepStats& s,
                      std::size_t bytes, Limits lim) {
    if (width == 0 && bytes == last_bytes_)
        return;
    std::cerr << "batch width=" << width << " decode="
              << static_cast<int>(std::ranges::count_if(steps, &DecoderBatchStep::decode))
              << " request_bytes=" << bytes << '\n';
    if (width != 0)
        trace_active_step(steps, s, lim);
    last_bytes_ = bytes;
}
void BatchTrace::cache(const DecoderPrefixCacheStats& cur, const Steps& steps) {
    if (!trace_cache_)
        return;
    if (std::ranges::any_of(steps, [](const auto& s) { return s.finish_reason.has_value(); }) ||
        cur.hits != last_cache_.hits || cur.stores != last_cache_.stores)
        trace_cache(cur), last_cache_ = cur;
}
BatchProfileStep batch_profile_step(std::uint64_t elapsed, int width,
                                    const ModelSession::Steps& steps,
                                    const DecoderBatchStepStats& s) {
    return BatchProfileStep(
        elapsed, width, std::accumulate(s.prefill_rows.begin(), s.prefill_rows.end(), 0),
        static_cast<int>(std::ranges::count_if(steps, &DecoderBatchStep::decode)), s.graph_slots,
        s.verification_graph_slots);
}
DepModel::DepModel(SchedulerProviders p, SglangModelDepOptionsV1& o)
    : api_(static_cast<const SglangModelDepBatchV1*>(p.model.api)), inst_(p.model_instance) {
    constexpr auto kEnd = offsetof(SglangModelDepBatchV1, session_create_dep_planned) +
                          sizeof(SglangModelDepBatchV1::session_create_dep_planned);
    auto res = o;
    const bool planned =
        api_->base.struct_size >= kEnd && api_->session_create_dep_planned != nullptr;
    if (!planned && res.page_capacity == 0)
        throw std::invalid_argument("Model DEP batch provider requires --dep-cache-pages");
    SglangErrorV1 e{};
    const int st = planned ? api_->session_create_dep_planned(p.model.context, &res, &session_, &e)
                           : api_->session_create_dep(p.model.context, &res, &session_, &e);
    try {
        check_model_status(st, e);
        if (session_ == nullptr)
            throw std::runtime_error("Model DEP batch provider returned no session");
        if (res.page_capacity <= 0 || res.page_capacity > SGLANG_MODEL_DEP_MAX_PAGES ||
            (o.page_capacity != 0 && res.page_capacity != o.page_capacity))
            throw std::runtime_error("Model DEP batch provider returned an invalid cache capacity");
    } catch (...) {
        if (session_ != nullptr)
            api_->base.session_release(session_);
        throw;
    }
    o.page_capacity = res.page_capacity;
}
DepModel::~DepModel() {
    if (session_ != nullptr)
        api_->base.session_release(session_);
}
void DepModel::admit(int rank, int lane, const BatchPrompt& p, int hit, int replay_begin,
                     const SglangModelDepMediaReplayV1* m) {
    auto& cb = cb_[rank][lane];
    cb = {&p.options, inst_};
    const ReqView in(p.prompt, p.model_constraint.get(), p.model_media.get(), cb);
    mcall([&](SglangErrorV1* e) {
        return m ? api_->admit_media_rank(session_, rank, lane, &in.value, hit, replay_begin, m, e)
                 : api_->admit_rank(session_, rank, lane, &in.value, hit, replay_begin, e);
    });
}
void DepModel::retire(int rank, int lane) {
    mcall([&](SglangErrorV1* e) { return api_->cancel_rank(session_, rank, lane, e); }),
        cb_[rank][lane] = {};
}
namespace {
int dep_step_cb(void* ctx, int32_t rank, int32_t lane, const SglangModelDepStepV1* in) noexcept {
    try {
        auto& res = static_cast<DepSteps*>(ctx)->at(rank).at(lane);
        if ((in == nullptr) || res.committed_end != -1 || in->committed_end < 0)
            return SGLANG_MODEL_ERROR;
        res.committed_end = in->committed_end, res.draft_rows = in->draft_rows;
        if (in->output != nullptr)
            read_dep_output(*in->output, res);
        return SGLANG_MODEL_OK;
    } catch (...) {
        return SGLANG_MODEL_ERROR;
    }
}
}
void DepModel::advance(std::uint64_t seq, const DepPlans& plans, DepSteps& steps) {
    auto* const cb = &dep_step_cb;
    mcall([&](SglangErrorV1* e) {
        return api_->advance_wave(session_, seq, plans.data(), plans.size(), +cb, &steps, e);
    });
}
SglangModelBackendV1 read_model_backend(SchedulerProviders p) {
    const auto& api = *static_cast<const SglangModelBatchV1*>(p.model.api);
    SglangModelBackendV1 b{};
    mcall([&](SglangErrorV1* e) { return api.backend(p.model.context, &b, e); });
    return b;
}
bool read_model_tp_ar(SchedulerProviders p, int tp, decoder::TpArCounters& c) {
    const auto& api = *static_cast<const SglangModelBatchV1*>(p.model.api);
    if (tp <= 1 || (api.ar_counters == nullptr))
        return false;
    auto cb = [](void* ctx, const SglangModelArV1* a) noexcept -> int {
        try {
            return *static_cast<decoder::TpArCounters*>(ctx) = read_model_ar(*a), SGLANG_MODEL_OK;
        } catch (...) {
            return SGLANG_MODEL_ERROR;
        }
    };
    return mcall([&](SglangErrorV1* e) { return api.ar_counters(p.model.context, +cb, &c, e); }),
           true;
}
std::string read_model_cache_identity(SchedulerProviders p) {
    const auto& api = *static_cast<const SglangModelBatchV1*>(p.model.api);
    if ((api.cache_keys == nullptr) || (api.cache_identity == nullptr))
        throw std::invalid_argument("Model batch provider does not export prefix cache support");
    std::string id;
    auto cb = [](void* ctx, SglangStringV1 s) noexcept -> int {
        try {
            return static_cast<std::string*>(ctx)->assign(s.data, s.size), SGLANG_MODEL_OK;
        } catch (...) {
            return SGLANG_MODEL_ERROR;
        }
    };
    mcall([&](SglangErrorV1* e) { return api.cache_identity(p.model.context, +cb, &id, e); });
    return id;
}
ModelCacheKeys make_model_cache_keys(SchedulerProviders p, const SglangModelMediaV1* m) {
    return [p, m](const std::vector<int>& tok, std::string_view dom, int world, int rank) {
        const auto [model, cache, inst] = p;
        const auto& api = *static_cast<const SglangModelBatchV1*>(model.api);
        const auto& capi = *static_cast<const SglangSequenceCacheV1*>(cache.api);
        const SglangCacheKeysV1* keys = nullptr;
        mcall([&](SglangErrorV1* e) {
            return api.cache_keys(model.context, {tok.data(), tok.size()}, {dom.data(), dom.size()},
                                  m, inst, world, rank, &keys, e);
        });
        if (!keys)
            throw std::runtime_error("Model batch provider returned no cache keys");
        const std::unique_ptr<const SglangCacheKeysV1, decltype(capi.release_keys)> own(
            keys, capi.release_keys);
        return std::make_shared<decoder::PrefixCacheKeys>(keys, cache);
    };
}
}
