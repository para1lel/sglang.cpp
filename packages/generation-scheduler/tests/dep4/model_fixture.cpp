#include "sglang/generation_scheduler/testing/dep4_fixture.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>
#include <utility>

using namespace sglang::scheduler_test;

namespace {

using namespace std::chrono_literals;

void require(bool condition, std::string_view message) {
    if (!condition)
        throw std::runtime_error(std::string(message));
}

}

struct SglangModelBatchSessionV1 {
    struct State {
        int marker = -1;
        int prompt_end = 0;
        int remaining = 0;
        int position = 0;
        int hit = 0;
        int replay_begin = 0;
        bool score = false;
        const void* callbacks = nullptr;
        decltype(SglangModelRequestV1::text_stop) text_stop = nullptr;
        decltype(SglangModelRequestV1::claim_completion) claim_completion = nullptr;
    };

    Observer* observer = nullptr;
    std::array<std::array<State, 64>, ranks> lanes{};
};

namespace {

constexpr auto backend = [](void*, SglangModelBackendV1* result, SglangErrorV1*) -> int {
    *result = {};
    result->tp_size = 1;
    result->dp_size = ranks;
    result->pp_size = 1;
    return SGLANG_MODEL_OK;
};

constexpr auto profile = [](void*) -> const SglangModelProfileV1* {
    static constexpr auto value = [] {
        SglangModelProfileV1 config{};
        config.vocab_size = 4096;
        config.context_limit = million;
        return config;
    }();
    return &value;
};

constexpr auto create = [](void* context, const SglangModelDepOptionsV1* options,
                           SglangModelBatchSessionV1** session, SglangErrorV1*) -> int {
    if (options->max_lanes > 64 || options->page_capacity <= 0)
        return SGLANG_MODEL_INVALID;
    *session = new SglangModelBatchSessionV1{static_cast<Observer*>(context)};
    return SGLANG_MODEL_OK;
};

constexpr auto media_spans = [](void*, const SglangModelMediaV1* media,
                                SglangModelTokensV1 expanded, SglangModelDepMediaSpanSinkV1 sink,
                                void* context, SglangErrorV1*) -> int {
    if (!std::ranges::equal(media->expanded_tokens, std::span(expanded.data, expanded.size)))
        return SGLANG_MODEL_INVALID;
    for (const auto& span : media->spans) {
        const int status = sink(context, &span);
        if (status != SGLANG_MODEL_OK)
            return status;
    }
    return SGLANG_MODEL_OK;
};

int fixture_error(SglangErrorV1* error, std::string_view message, int status) {
    if (error != nullptr) {
        const auto message_size = std::min(message.size(), sizeof(error->message) - 1);
        std::copy_n(message.begin(), message_size, error->message);
        error->message[message_size] = '\0';
    }
    return status;
}

int create_planned(void* context, SglangModelDepOptionsV1* options,
                   SglangModelBatchSessionV1** session, SglangErrorV1* error) {
    const auto plan = static_cast<const Observer*>(context)->cache_plan;
    const int available = plan == CachePlan::small ? 2 : fixture_pages;
    if (options->page_capacity > available)
        return fixture_error(error, "fixture cache budget exceeded", SGLANG_MODEL_INVALID);
    if (options->page_capacity == 0)
        options->page_capacity = available;
    const int status = create(context, options, session, error);
    if (plan == CachePlan::empty)
        options->page_capacity = 0;
    if (plan == CachePlan::changed)
        ++options->page_capacity;
    return status;
}

int admit(SglangModelBatchSessionV1* session, int32_t rank, int32_t lane,
          const SglangModelRequestV1* request, int32_t hit, int32_t replay_begin,
          SglangErrorV1* error) {
    auto& state = session->lanes[rank][lane];
    if (state.marker != -1 || request->prompt.size == 0)
        return fixture_error(error, "invalid prompt or busy fixture lane", SGLANG_MODEL_INVALID);
    if (request->media != nullptr) {
        const auto tokens = std::span(request->prompt.data, request->prompt.size);
        if (!std::ranges::equal(request->media->expanded_tokens, tokens))
            return fixture_error(error, "fixture media did not match prompt", SGLANG_MODEL_INVALID);
        request->media->admitted = true;
    }
    const int marker = request->prompt.data[request->prompt.size - 1];
    state = {
        marker,
        static_cast<int>(request->prompt.size),
        request->options.max_new_tokens,
        replay_begin,
        hit,
        replay_begin,
        request->options.score_prompt != 0,
        request->callback_context,
        request->text_stop,
        request->claim_completion,
    };
    const std::scoped_lock lock(session->observer->mutex);
    session->observer->admissions.push_back({marker, rank, hit, replay_begin, lane});
    return SGLANG_MODEL_OK;
}

int retire(SglangModelBatchSessionV1* session, int32_t rank, int32_t lane, SglangErrorV1* error) {
    auto& state = session->lanes[rank][lane];
    if (state.marker == -1)
        return fixture_error(error, "fixture lane was already empty", SGLANG_MODEL_INVALID);
    const std::scoped_lock lock(session->observer->mutex);
    session->observer->retirements.push_back(
        {state.marker, rank, state.hit, state.replay_begin, lane});
    state = {};
    return SGLANG_MODEL_OK;
}

void observe(SglangModelBatchSessionV1& session, const SglangModelDepRankPlanV1* plans,
             std::size_t count) {
    require(count == ranks, "model wave omitted a DEP rank");
    Wave wave;
    for (int rank = 0; rank < ranks; ++rank) {
        const auto& plan = plans[rank];
        require(plan.rank == rank, "DEP rank descriptors are out of order");
        for (std::size_t i = 0; i < plan.lane_count; ++i) {
            const auto& next = plan.lanes[i];
            const auto& state = session.lanes[rank].at(next.lane);
            require(state.marker >= 0 && state.position == next.begin && next.begin < next.end &&
                        state.hit == next.prefix_hit && state.replay_begin == next.replay_begin,
                    "lane plan repeated/skipped target rows or changed its prefix boundary");
            require(next.pages != nullptr && next.page_count > 0 && next.pages[0] >= 0,
                    "model wave did not carry a valid cache lease");
            wave.lanes[rank].push_back({
                state.marker,
                next.phase,
                next.begin,
                next.end,
                next.prefix_hit,
                next.replay_begin,
                next.page_count,
            });
        }
    }
    auto& trace = *session.observer;
    std::unique_lock lock(trace.mutex);
    trace.waves.push_back(std::move(wave));
    if (std::exchange(trace.block_next, false)) {
        trace.blocked = true;
        trace.changed.notify_all();
        const bool released = trace.changed.wait_for(lock, 4s, [&] { return !trace.blocked; });
        require(released, "test did not release the observed model wave");
    }
}

int advance_lane(SglangModelBatchSessionV1::State& state, const SglangModelDepLanePlanV1& next,
                 int rank, SglangModelDepStepSinkV1 sink, void* context) {
    const bool decode = next.phase == SGLANG_MODEL_DEP_DECODE;
    state.position = decode ? next.begin + 1 : next.end;
    const bool sample_prefill = next.end == state.prompt_end && state.marker != mixed_decode_marker;
    const bool emits = (decode || sample_prefill) && state.remaining > 0;
    if (emits)
        --state.remaining;
    SglangModelStepV1 output{};
    output.token = emits ? 17 : -1;
    output.finish_reason =
        state.remaining == 0 ? SGLANG_MODEL_FINISH_LENGTH : SGLANG_MODEL_FINISH_NONE;
    output.decode = decode ? 1 : 0;
    output.mtp_verified_rows = decode ? next.end - next.begin : 0;
    const SglangModelLogprobV1 alternative{42, -2.0F};
    const SglangModelTokenLogprobsV1 generated{{17 + state.remaining, -0.5F}, &alternative, 1};
    const SglangModelTokenLogprobsV1 prompt_score{{state.marker, -0.25F}, nullptr, 0};
    const std::array<const SglangModelTokenLogprobsV1*, 2> prompt_scores{nullptr, &prompt_score};
    if (state.score && emits) {
        output.token = generated.selected.token_id;
        output.generated_logprobs = &generated;
    }
    if (state.score && sample_prefill && !decode) {
        output.prompt_logprobs = prompt_scores.data();
        output.prompt_logprob_count = prompt_scores.size();
    }
    if (emits && state.text_stop != nullptr &&
        state.text_stop(state.callbacks, {&output.token, 1}, 0) == 1 &&
        state.claim_completion(state.callbacks) != 0)
        output.finish_reason = SGLANG_MODEL_FINISH_STOP;
    const auto presented = decode || next.end == state.prompt_end;
    const SglangModelDepStepV1 step{state.position, 0, presented ? &output : nullptr};
    return sink(context, rank, next.lane, &step);
}

int advance(SglangModelBatchSessionV1* session, [[maybe_unused]] uint64_t wave,
            const SglangModelDepRankPlanV1* plans, std::size_t count, SglangModelDepStepSinkV1 sink,
            void* context, SglangErrorV1* error) try {
    observe(*session, plans, count);
    for (int rank = 0; rank < ranks; ++rank) {
        for (const auto& next : std::span(plans[rank].lanes, plans[rank].lane_count)) {
            auto& state = session->lanes[rank][next.lane];
            const auto status = advance_lane(state, next, rank, sink, context);
            if (status != SGLANG_MODEL_OK)
                return status;
        }
    }
    return SGLANG_MODEL_OK;
} catch (const std::exception& failure) {
    return fixture_error(error, failure.what(), SGLANG_MODEL_ERROR);
}

const void* identity(const void* context) {
    return context;
}

constexpr SglangModelV1 make_model() noexcept {
    SglangModelV1 api{};
    api.struct_size = sizeof(api);
    api.profile = profile;
    api.instance_identity = identity;
    return api;
}

constexpr SglangModelDepBatchV1 make_batch(bool legacy) noexcept {
    SglangModelDepBatchV1 api{};
    api.base.struct_size =
        legacy ? offsetof(SglangModelDepBatchV1, session_create_dep_planned) : sizeof(api);
    api.base.backend = backend;
    api.base.session_create = [](void*, const SglangModelBatchOptionsV1*,
                                 SglangModelBatchSessionV1**,
                                 SglangErrorV1*) -> int { return SGLANG_MODEL_INVALID; };
    api.base.session_release = [](SglangModelBatchSessionV1* session) { delete session; };
    api.base.admit = [](SglangModelBatchSessionV1*, int32_t, const SglangModelRequestV1*, int32_t*,
                        SglangErrorV1*) -> int { return SGLANG_MODEL_INVALID; };
    api.base.cancel = [](SglangModelBatchSessionV1*, int32_t, SglangErrorV1*) -> int {
        return SGLANG_MODEL_INVALID;
    };
    api.base.advance = [](SglangModelBatchSessionV1*, uint64_t, const int32_t*, std::size_t,
                          SglangModelStepSinkV1, void*, SglangModelStepStatsV1*,
                          SglangErrorV1*) -> int { return SGLANG_MODEL_INVALID; };
    api.base.request_device_allocation_bytes = [](const SglangModelBatchSessionV1*, std::size_t*,
                                                  SglangErrorV1*) -> int {
        return SGLANG_MODEL_INVALID;
    };
    api.base.release_retired_allocations = [](SglangModelBatchSessionV1*, SglangErrorV1*) -> int {
        return SGLANG_MODEL_INVALID;
    };
    api.base.prefix_cache_stats = [](const SglangModelBatchSessionV1*, SglangModelCacheStatsV1*,
                                     SglangErrorV1*) -> int { return SGLANG_MODEL_INVALID; };
    api.base.reset_prefix_cache = [](SglangModelBatchSessionV1*, SglangErrorV1*) -> int {
        return SGLANG_MODEL_INVALID;
    };
    api.base.available = [](const SglangModelBatchSessionV1*) { return 1; };
    api.base.instance_identity = identity;
    api.session_create_dep = create;
    api.admit_rank = admit;
    api.cancel_rank = retire;
    api.advance_wave = advance;
    api.media_spans = media_spans;
    api.session_create_dep_planned = create_planned;
    return api;
}

constexpr auto model = make_model();
constexpr auto batch = make_batch(false);
constexpr auto legacy_batch = make_batch(true);

constexpr auto start = [](const SglangHostV1*, const SglangPluginArgsV1* args, void** instance,
                          SglangErrorV1* error) -> int {
    using Plan = std::pair<std::string_view, CachePlan>;
    constexpr Plan plans[]{
        {"small", CachePlan::small},
        {"legacy", CachePlan::legacy},
        {"empty", CachePlan::empty},
        {"changed", CachePlan::changed},
    };
    auto plan = CachePlan::normal;
    if (args->argc > 1) {
        const auto* const found =
            std::ranges::find(plans, std::string_view(args->argv[1]), &Plan::first);
        if (found == std::end(plans))
            return fixture_error(error, "unrecognized fixture cache plan", SGLANG_MODEL_INVALID);
        plan = found->second;
    }
    auto* observer = new Observer;
    observer->cache_plan = plan;
    *instance = observer;
    return 0;
};

constexpr auto stop = [](void* instance, SglangErrorV1*) -> int {
    delete static_cast<Observer*>(instance);
    return 0;
};

constexpr auto resolve = [](void* instance, const char* name, SglangCapabilityV1* found,
                            SglangErrorV1*) -> int {
    const std::string_view requested(name);
    const auto plan = static_cast<const Observer*>(instance)->cache_plan;
    const void* api = plan == CachePlan::legacy ? &legacy_batch : &batch;
    if (requested == SGLANG_MODEL_CAPABILITY)
        api = &model;
    else if (requested == observer_name)
        api = instance;
    else if (requested != SGLANG_MODEL_BATCH_CAPABILITY)
        return SGLANG_RESOLVE_NOT_FOUND;
    *found = {api, instance};
    return SGLANG_RESOLVE_FOUND;
};

constexpr SglangCapabilitySpecV1 capabilities[]{
    {SGLANG_MODEL_CAPABILITY, SGLANG_MODEL_VERSION},
    {SGLANG_MODEL_BATCH_CAPABILITY, SGLANG_MODEL_BATCH_VERSION},
    {observer_name, provider_version},
};

const SglangPluginV1 plugin{
    SGLANG_PLUGIN_ABI_V1,
    sizeof(SglangPluginV1),
    provider_name,
    provider_version,
    capabilities,
    std::size(capabilities),
    nullptr,
    0,
    start,
    stop,
    resolve,
    nullptr,
    nullptr,
};

}

extern "C" const SglangPluginV1* sglang_plugin_v1() {
    return &plugin;
}
