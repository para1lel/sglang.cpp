#include "sglang/server/batch_client.h"
#include "sglang/generation_scheduler/detail/common.h"
#include "sglang/server/text_stop.h"
#include <cstddef>
#include <span>
#include <stdexcept>
#include <utility>
namespace sglang::server {
namespace {
constexpr auto scall = [](auto&& fn) {
    SglangErrorV1 e{};
    check_scheduler_status(fn(&e), e);
};
struct RunCtx {
    const std::function<bool()>* cancelled;
    const std::function<bool()>* stream_poll;
    std::function<bool(std::size_t)> admitted;
    std::function<bool(std::size_t, const DecoderResult&, bool)> output;
    bool announced = false;
    std::exception_ptr err;
};
bool run_req(SglangCapabilityV1 cap, const void* inst, int slot,
             std::span<const BatchPrompt> prompts, RunCtx& ctx, bool buffered, bool per_token,
             bool indexed) {
    std::vector<BatchPrompt> reqs(prompts.begin(), prompts.end());
    for (auto& p : reqs) {
        if (p.legacy_media)
            throw std::invalid_argument("Expected opaque model media for scheduled generation");
        if (!p.native_text_stop) {
            if (auto fac = make_native_text_stop(p.text_stops))
                p.native_text_stop = std::move(fac);
            else if (p.options.text_stop)
                p.native_text_stop = [s = p.options.text_stop] {
                    return [s](const int* t, int c, bool term, std::optional<std::size_t>&) {
                        return s(t, c, term);
                    };
                };
        }
    }
    auto const is_c = [](void* p) noexcept -> int {
        auto& c = *static_cast<RunCtx*>(p);
        try {
            return static_cast<int>(c.err || (*c.cancelled && (*c.cancelled)()) ||
                                    (c.announced && *c.stream_poll && !(*c.stream_poll)()));
        } catch (...) {
            return c.err = std::current_exception(), 1;
        }
    };
    auto const on_a = [](void* p, std::size_t n) noexcept -> int {
        auto& c = *static_cast<RunCtx*>(p);
        try {
            return c.announced = true, static_cast<int>(!c.admitted || c.admitted(n));
        } catch (...) {
            return c.err = std::current_exception(), 0;
        }
    };
    auto const on_o = [](void* p, std::size_t i, const DecoderResult* r, int fin) noexcept -> int {
        auto& c = *static_cast<RunCtx*>(p);
        try {
            return static_cast<int>(!c.output || c.output(i, *r, fin != 0));
        } catch (...) {
            return c.err = std::current_exception(), 0;
        }
    };
    const SglangSchedulerRunCbV1 rcb(
        &ctx, +is_c, ctx.admitted || *ctx.stream_poll ? +on_a : nullptr, +on_o,
        static_cast<int>(buffered), static_cast<int>(per_token), static_cast<int>(indexed));
    const auto* api = static_cast<const SglangGenerationSchedulerV1*>(cap.api);
    int done = 0;
    scall([&](SglangErrorV1* e) {
        return api->generate(cap.context, slot, inst, reqs.data(), reqs.size(), &rcb, &done, e);
    });
    if (ctx.err)
        std::rethrow_exception(ctx.err);
    return done != 0;
}
}
TextStopFactory make_native_text_stop(std::shared_ptr<const NativeTextStops> stops) {
    if (!stops)
        return {};
    return [stops = std::move(stops)] {
        const std::shared_ptr<const TextStops> pat(stops, &stops->stops);
        return [stops, stop = TokenTextStop(pat)](const int* tok, int n, bool term,
                                                  std::optional<std::size_t>& m) mutable {
            return stop.match_native(*stops->tokenizer, tok, n, term, m);
        };
    };
}
namespace {
bool merge_stream_result(DecoderResult& res, const DecoderResult& r, bool fin,
                         const DecoderCallbacks& cb) {
    const auto pt = res.output_token_ids.size();
    const auto ps = res.generated_logprobs.size();
    if (pt < r.output_token_ids.size())
        res.output_token_ids.insert(res.output_token_ids.end(),
                                    r.output_token_ids.begin() + static_cast<std::ptrdiff_t>(pt),
                                    r.output_token_ids.end());
    if (ps < r.generated_logprobs.size())
        res.generated_logprobs.insert(res.generated_logprobs.end(),
                                      r.generated_logprobs.begin() +
                                          static_cast<std::ptrdiff_t>(ps),
                                      r.generated_logprobs.end());
    if (r.prompt_logprobs)
        res.prompt_logprobs = r.prompt_logprobs;
    if (r.label_logprobs)
        res.label_logprobs = r.label_logprobs;
    res.cached_prompt_tokens = r.cached_prompt_tokens,
    res.mtp_drafted_tokens = r.mtp_drafted_tokens, res.mtp_accepted_tokens = r.mtp_accepted_tokens,
    res.mtp_rounds = r.mtp_rounds;
    if (r.matched_text_stop)
        res.matched_text_stop = r.matched_text_stop;
    if (fin)
        res.finish_reason = r.finish_reason;
    for (std::size_t i = pt; i < res.output_token_ids.size(); ++i) {
        const auto si = ps + (i - pt);
        const bool sc =
            si < res.generated_logprobs.size() && res.generated_logprobs[si] && cb.on_scored_token;
        if (!(sc ? cb.on_scored_token(res.output_token_ids[i], res.generated_logprobs[si])
                 : !cb.on_token || cb.on_token(res.output_token_ids[i])))
            return false;
    }
    return true;
}
}
BatchService::BatchService(SglangCapabilityV1 cap, const void* inst)
    : capability_(cap), api_(static_cast<const SglangGenerationSchedulerV1*>(cap.api)),
      model_instance_(inst) {
    if ((api_ == nullptr) || api_->struct_size < sizeof(*api_) || (api_->config == nullptr))
        throw std::invalid_argument("Missing generation scheduler capability");
    config_ = api_->config(cap.context);
    if (config_ == nullptr)
        throw std::invalid_argument("Missing generation scheduler configuration");
}
DecoderResult BatchService::generate(int slot, const std::vector<int>& prompt,
                                     const DecoderOptions& options, const DecoderCallbacks& cb,
                                     std::shared_ptr<const SglangModelMediaV1> media,
                                     std::size_t expanded_tokens, BatchRequestId* request_id,
                                     std::shared_ptr<const SglangModelConstraintV1> constraint,
                                     const TextStopFactory& text_stop, int dp_rank,
                                     std::string_view session_id) const {
    BatchPrompt in;
    in.prompt = prompt, in.options = options, in.request_id = request_id,
    in.expanded_tokens = expanded_tokens, in.model_constraint = std::move(constraint),
    in.model_media = std::move(media), in.native_text_stop = text_stop,
    in.data_parallel_rank = dp_rank, in.session_id = session_id;
    DecoderResult res;
    RunCtx ctx(&cb.is_cancelled, &cb.on_stream_poll, {}, {}, false, nullptr);
    if (cb.on_prompt_admitted || cb.on_admitted)
        ctx.admitted = [&](std::size_t c) {
            return cb.on_prompt_admitted ? cb.on_prompt_admitted(c) : cb.on_admitted();
        };
    ctx.output = [&](std::size_t, const DecoderResult& r, bool fin) {
        return merge_stream_result(res, r, fin, cb);
    };
    if (!run_req(capability_, model_instance_, slot, std::span(&in, 1), ctx,
                 cb.buffer_decode_output, true, false))
        res.finish_reason = DecoderFinishReason::cancelled;
    return res;
}
std::optional<std::vector<DecoderResult>>
BatchService::generate_batch(int slot, const std::vector<BatchPrompt>& prompts,
                             const BatchCallbacks& cb) const {
    std::vector<DecoderResult> res(prompts.size());
    RunCtx ctx(&cb.is_cancelled, &cb.on_stream_poll, {}, {}, false, nullptr);
    if (cb.on_admitted)
        ctx.admitted = [&](std::size_t) { return cb.on_admitted(); };
    ctx.output = [&](std::size_t i, const DecoderResult& r, bool fin) {
        if (fin)
            res.at(i) = r;
        return !cb.on_output || cb.on_output(i, r, fin);
    };
    return run_req(capability_, model_instance_, slot, prompts, ctx, cb.buffer_decode_output, false,
                   true)
               ? std::optional(std::move(res))
               : std::nullopt;
}
const SglangSchedulerConfigV1& BatchService::config() const noexcept {
    return *config_;
}
bool BatchService::uses_mtp() const noexcept {
    return config_->mtp_steps > 0;
}
BatchTopology BatchService::topology() const noexcept {
    return {config_->dp_size, config_->tp_size, config_->pp_size};
}
bool BatchService::ready() const {
    return runtime_state().ready;
}
void BatchService::notify_abort() const {
    api_->notify_abort(capability_.context);
}
void BatchService::quiesce() const {
    scall([&](SglangErrorV1* e) { return api_->quiesce(capability_.context, e); });
}
void BatchService::rethrow_failure() const {
    scall([&](SglangErrorV1* e) { return api_->failure(capability_.context, e); });
}
BatchRuntimeState BatchService::runtime_state() const {
    BatchRuntimeState st{};
    return scall(
               [&](SglangErrorV1* e) { return api_->runtime_state(capability_.context, &st, e); }),
           st;
}
BatchMetrics BatchService::metrics() const {
    BatchMetrics m;
    return scall([&](SglangErrorV1* e) { return api_->metrics(capability_.context, &m, e); }), m;
}
bool BatchService::reset_prefix_cache() const {
    int r = 0;
    return scall([&](SglangErrorV1* e) {
               return api_->reset_prefix_cache(capability_.context, &r, e);
           }),
           r != 0;
}
bool BatchService::start_profile(std::string name, std::size_t iterations) const {
    int st = 0;
    return scall([&](SglangErrorV1* e) {
               return api_->start_profile(capability_.context, {name.data(), name.size()},
                                          iterations, &st, e);
           }),
           st != 0;
}
std::optional<BatchProfile> BatchService::stop_profile() const {
    BatchProfile p;
    int r = 0;
    scall([&](SglangErrorV1* e) { return api_->stop_profile(capability_.context, &p, &r, e); });
    return r != 0 ? std::optional(std::move(p)) : std::nullopt;
}
bool BatchService::wait_for_generation(std::chrono::steady_clock::time_point since,
                                       std::chrono::steady_clock::time_point deadline,
                                       const std::function<bool()>& cancelled) const {
    struct W {
        const std::function<bool()>* c;
        std::exception_ptr err;
    } w{&cancelled, nullptr};
    auto wc = [](void* ctx) noexcept -> int {
        auto& s = *static_cast<W*>(ctx);
        try {
            return static_cast<int>(*s.c && (*s.c)());
        } catch (...) {
            return s.err = std::current_exception(), 1;
        }
    };
    int r = 0;
    scall([&](SglangErrorV1* e) {
        return api_->wait_for_generation(capability_.context, clock_ns(since), clock_ns(deadline),
                                         +wc, &w, &r, e);
    });
    if (w.err)
        std::rethrow_exception(w.err);
    return r != 0;
}
}
