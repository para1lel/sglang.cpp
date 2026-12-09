#include "sglang/generation_scheduler/detail/engine.h"
#include "sglang/server/text_stop.h"
#include <algorithm>
#include <array>
#include <charconv>
#include <climits>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
namespace sglang::server {
namespace {
using Sz = std::size_t;
using Str = std::string;
using Sv = std::string_view;
using Lock = std::scoped_lock<std::mutex>;
using ULock = std::unique_lock<std::mutex>;
void chk(bool ok, const Str& msg) {
    if (!ok)
        throw std::invalid_argument(msg);
}
int parse_int(Sv name, int lo, Sv arg, int hi) {
    int v = 0;
    if (const auto [ptr, ec] = std::from_chars(arg.begin(), arg.end(), v);
        ec == std::errc{} && ptr == arg.end() && v >= lo && v <= hi)
        return v;
    chk(name != "--prefix-cache-entries", "Only --prefix-cache-entries 0 is supported");
    throw std::invalid_argument(Str(name == "--mtp-k" ? "--mtp-steps" : name) + " must be in [" +
                                std::to_string(lo) + ", " + std::to_string(hi) + ']');
}
SchedulerOptions parse_options(int argc, const char* const* argv) {
    SchedulerOptions o{{}, {SGLANG_MODEL_DEP_PAGE_TOKENS, 0, 24, 32768, 5, 0}, 140, 64, false};
    o.config.max_active = decoder_default_max_running_requests,
    o.config.max_num_batched_tokens = decoder_default_max_num_batched_tokens,
    o.config.mtp_steps = decoder_max_mtp_steps, o.config.prefix_cache_enabled = 1;
    struct Spec {
        Sv name;
        int* dst;
        int lo, hi;
    };
    const std::array specs{
        Spec("--max-active", &o.config.max_active, 1, 96),
        Spec("--max-num-batched-tokens", &o.config.max_num_batched_tokens, 1,
             decoder_batch_max_step_tokens),
        Spec("--mtp-steps", &o.config.mtp_steps, 0, 5),
        Spec("--mtp-k", &o.config.mtp_steps, 0, 5),
        Spec("--prefix-gqa-pages", &o.config.prefix_gqa_pages, 0, INT_MAX),
        Spec("--prefix-gdn-slots", &o.config.prefix_gdn_slots, 0, INT_MAX),
        Spec("--prefix-cache-entries", &o.config.prefix_cache_enabled, 0, 0),
        Spec("--dep-cache-pages", &o.dep.page_capacity, 0, SGLANG_MODEL_DEP_MAX_PAGES),
        Spec("--dep-max-active", &o.dep.max_lanes, 1, 24),
        Spec("--dep-max-target-rows", &o.dep.max_target_rows, 1, 32768),
        Spec("--dep-max-waiting", &o.dep_max_waiting, 1, 96),
        Spec("--dep-prefix-rewind", &o.dep_prefix_rewind, 0, 1048576),
        Spec("--dep-mtp-steps", &o.dep.mtp_steps, 0, 5),
    };
    for (int i = 1; i < argc; ++i) {
        const Sv name(argv[i]);
        if (name == "--trace-batches") {
            o.config.trace_batches = 1;
        } else if (name == "--eager") {
            o.config.eager = 1;
        } else if (const auto* sp = std::ranges::find(specs, name, &Spec::name);
                   sp != specs.end()) {
            chk(i + 1 < argc && !Sv(argv[i + 1]).starts_with("--"),
                "Missing value for " + Str(name));
            const int v = parse_int(name, sp->lo, argv[++i], sp->hi);
            *sp->dst = v, o.frontend_explicit |= name == "--max-active";
            if (name == "--max-num-batched-tokens")
                o.dep.max_target_rows = v;
            if (name == "--mtp-steps" || name == "--mtp-k")
                o.dep.mtp_steps = v;
        }
    }
    return o;
}
template <class T> void append_tail(std::vector<T>& dst, const std::vector<T>& src) {
    if (dst.size() < src.size())
        dst.insert(dst.end(), src.begin() + static_cast<std::ptrdiff_t>(dst.size()), src.end());
}
bool merge_stream_result(DecoderResult& res, const DecoderResult& r, bool fin,
                         const DecoderCallbacks& cb) {
    const auto pt = res.output_token_ids.size();
    const auto ps = res.generated_logprobs.size();
    append_tail(res.output_token_ids, r.output_token_ids);
    append_tail(res.generated_logprobs, r.generated_logprobs);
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
    for (Sz i = pt; i < res.output_token_ids.size(); ++i) {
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
TextStopFactory make_native_text_stop(std::shared_ptr<const NativeTextStops> stops) {
    if (!stops)
        return {};
    return [stops = std::move(stops)] {
        const std::shared_ptr<const TextStops> pat(stops, &stops->stops);
        return [stops, stop = TokenTextStop(pat)](const int* tok, int n, bool term,
                                                  std::optional<Sz>& m) mutable {
            return stop.match_native(*stops->tokenizer, tok, n, term, m);
        };
    };
}
BatchService::BatchService() = default;
BatchService::~BatchService() = default;
BatchService::Ticket BatchService::submit(std::vector<BatchPrompt>& prompts) {
    (void)prompts;
    return {};
}
void BatchService::cancel_ticket(const Ticket& ticket) noexcept {
    (void)ticket;
}
void BatchService::drain_ticket(const Ticket& ticket) noexcept {
    (void)ticket;
}
void BatchService::validate_args(int argc, const char* const* argv) {
    (void)parse_options(argc, argv);
}
std::unique_ptr<BatchService> BatchService::create(int argc, const char* const* argv,
                                                   SglangCapabilityV1 model_cap,
                                                   SglangCapabilityV1 cache_cap,
                                                   const void* model_instance) {
    auto o = parse_options(argc, argv);
    const SchedulerProviders p{model_cap, cache_cap, model_instance};
    const auto* api = static_cast<const SglangModelBatchV1*>(p.model.api);
    chk((api != nullptr) && api->struct_size >= sizeof(SglangModelBatchV1) &&
            (p.model.context != nullptr),
        "Missing model batch capability");
    std::unique_ptr<BatchService> svc;
    bool dep = false;
    if (api->struct_size < offsetof(SglangModelDepBatchV1, capabilities)) {
        chk(o.config.max_active <= decoder_batch_max_lanes &&
                o.config.mtp_steps <= decoder_max_mtp_steps,
            "Invalid model batch scheduler limits");
        svc = make_batch_engine(p, o.config);
    } else {
        const auto b = read_model_backend(p);
        chk(b.dp_size == SGLANG_MODEL_DEP_RANKS && b.tp_size == 1 && b.pp_size == 1,
            "DEP requires TP1, DP4 and PP1");
        const auto& d = *static_cast<const SglangModelDepBatchV1*>(p.model.api);
        constexpr auto kEnd = offsetof(SglangModelDepBatchV1, capabilities) +
                              sizeof(SglangModelDepBatchV1::capabilities);
        const bool graphs =
            api->struct_size >= kEnd && (d.capabilities & SGLANG_MODEL_DEP_DECODE_GRAPHS) != 0;
        o.config.dp_size = b.dp_size, o.config.tp_size = b.tp_size, o.config.pp_size = b.pp_size,
        o.config.max_active = o.frontend_explicit ? o.config.max_active : 64,
        o.config.max_num_batched_tokens = o.dep.max_target_rows,
        o.config.eager = static_cast<int32_t>(o.config.eager != 0 || !graphs),
        o.config.mtp_steps = o.dep.mtp_steps,
        o.dep.cuda_graphs = static_cast<int32_t>(o.config.eager == 0), dep = true;
        svc = make_dep_engine(p, o);
    }
    svc->cfg_ = o.config, svc->model_ = model_cap, svc->cache_ = cache_cap,
    svc->inst_ = model_instance, svc->dep_ = dep,
    svc->active_.assign(static_cast<Sz>(o.config.max_active), false);
    return svc;
}
void BatchService::open() {
    const Lock lk(mu_);
    rethrow_failure(), accepting_ = true;
}
bool BatchService::run(int slot, std::span<const BatchPrompt> prompts, const EngineCallbacks& ecb) {
    chk(!prompts.empty() && prompts.size() <= decoder_batch_max_lanes &&
            (ecb.indexed || prompts.size() == 1),
        "Invalid generation scheduler submission");
    std::vector<BatchPrompt> reqs(prompts.begin(), prompts.end());
    for (auto& p : reqs) {
        chk(!p.legacy_media, "Expected opaque model media for scheduled generation");
        chk(!p.prompt.empty(), "Expected model options and prompt tokens");
        chk(!dep_ || p.options.prefix_cache_salt.size() <= decoder_prefix_max_salt_bytes,
            "Invalid DEP route strings");
        if (!p.native_text_stop) {
            if (auto fac = make_native_text_stop(p.text_stops))
                p.native_text_stop = std::move(fac);
            else if (p.options.text_stop)
                p.native_text_stop = [s = p.options.text_stop] {
                    return [s](const int* t, int c, bool term, std::optional<Sz>&) {
                        return s(t, c, term);
                    };
                };
        }
        if (!dep_ && cfg_.prefix_cache_enabled != 0)
            p.model_cache_keys =
                make_model_cache_keys({model_, cache_, inst_}, p.model_media.get());
    }
    chk(slot >= 0 && slot < cfg_.max_active, "Invalid generation scheduler slot");
    {
        const Lock lk(mu_);
        if (!accepting_)
            throw std::runtime_error("Generation scheduler is quiescing");
        chk(!active_[slot], "Connection already has a generation scheduler request");
        active_[slot] = true;
    }
    struct Guard {
        BatchService* s;
        int sl;
        Guard(BatchService* svc, int slot_id) : s(svc), sl(slot_id) {
        }
        ~Guard() {
            const Lock lk(s->mu_);
            s->active_[sl] = false, s->cv_.notify_all();
        }
        Guard(const Guard&) = delete;
        Guard& operator=(const Guard&) = delete;
        Guard(Guard&&) = delete;
        Guard& operator=(Guard&&) = delete;
    } const guard(this, slot);
    const auto ticket = submit(reqs);
    bool ok = false;
    try {
        ok = run_engine(slot, reqs, ticket, ecb);
    } catch (...) {
        if (ticket)
            cancel_ticket(ticket), drain_ticket(ticket);
        throw;
    }
    if (ticket) {
        if (!ok)
            cancel_ticket(ticket);
        drain_ticket(ticket);
    }
    return ok;
}
void BatchService::quiesce() {
    {
        ULock lk(mu_);
        accepting_ = false;
        cv_.wait(lk, [this] { return std::ranges::none_of(active_, std::identity{}); });
    }
    quiesce_engine();
}
DecoderResult BatchService::generate(int slot, const std::vector<int>& prompt,
                                     const DecoderOptions& options, const DecoderCallbacks& cb,
                                     std::shared_ptr<const SglangModelMediaV1> media,
                                     Sz expanded_tokens, BatchRequestId* request_id,
                                     std::shared_ptr<const SglangModelConstraintV1> constraint,
                                     const TextStopFactory& text_stop, int dp_rank, Sv session_id) {
    BatchPrompt in;
    in.prompt = prompt, in.options = options, in.request_id = request_id,
    in.expanded_tokens = expanded_tokens, in.model_constraint = std::move(constraint),
    in.model_media = std::move(media), in.native_text_stop = text_stop,
    in.data_parallel_rank = dp_rank, in.session_id = session_id;
    DecoderResult res;
    bool announced = false;
    EngineCallbacks ecb;
    ecb.buffer_decode = cb.buffer_decode_output, ecb.per_token = true, ecb.indexed = false;
    ecb.is_cancelled = [&] {
        return (cb.is_cancelled && cb.is_cancelled()) ||
               (announced && cb.on_stream_poll && !cb.on_stream_poll());
    };
    if (cb.on_prompt_admitted || cb.on_admitted || cb.on_stream_poll)
        ecb.on_admitted = [&](Sz c) {
            announced = true;
            return cb.on_prompt_admitted ? cb.on_prompt_admitted(c)
                                         : (!cb.on_admitted || cb.on_admitted());
        };
    ecb.on_output = [&](Sz, const DecoderResult& r, bool fin) {
        return merge_stream_result(res, r, fin, cb);
    };
    if (!run(slot, std::span(&in, 1), ecb))
        res.finish_reason = DecoderFinishReason::cancelled;
    return res;
}
std::optional<std::vector<DecoderResult>>
BatchService::generate_batch(int slot, const std::vector<BatchPrompt>& prompts,
                             const BatchCallbacks& cb) {
    std::vector<DecoderResult> res(prompts.size());
    bool announced = false;
    EngineCallbacks ecb;
    ecb.buffer_decode = cb.buffer_decode_output, ecb.per_token = false, ecb.indexed = true;
    ecb.is_cancelled = [&] {
        return (cb.is_cancelled && cb.is_cancelled()) ||
               (announced && cb.on_stream_poll && !cb.on_stream_poll());
    };
    if (cb.on_admitted || cb.on_stream_poll)
        ecb.on_admitted = [&](Sz) {
            announced = true;
            return !cb.on_admitted || cb.on_admitted();
        };
    ecb.on_output = [&](Sz i, const DecoderResult& r, bool fin) {
        if (fin)
            res.at(i) = r;
        return !cb.on_output || cb.on_output(i, r, fin);
    };
    return run(slot, prompts, ecb) ? std::optional(std::move(res)) : std::nullopt;
}
const SglangSchedulerConfigV1& BatchService::config() const noexcept {
    return cfg_;
}
bool BatchService::uses_mtp() const noexcept {
    return cfg_.mtp_steps > 0;
}
BatchTopology BatchService::topology() const noexcept {
    return {cfg_.dp_size, cfg_.tp_size, cfg_.pp_size};
}
}
