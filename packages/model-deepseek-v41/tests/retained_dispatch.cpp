#include "sglang/model_deepseek_v41/detail/attention/state.h"
#include "sglang/model_deepseek_v41/detail/megamoe.h"
#include "sglang/model_deepseek_v41/detail/mhc_prenorm.h"
#include "sglang/model_deepseek_v41/detail/vision/encoder.h"
#include "sglang/model_deepseek_v41/dspark/model.h"
#include "sglang/model_deepseek_v41/engram/engram.h"
#include "sglang/model_deepseek_v41/target.h"
#include "sglang/tokenizer/tokenizer.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <format>
#include <iostream>
#include <memory>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace model = sglang::deepseek_v41;

constexpr std::array retained_widths{6, 12, 48, 64, 72, 96};
constexpr int32_t page_tokens = 256;
constexpr int32_t verifier_rows = 6;
constexpr int32_t global_layers = model::target_layers - 2;
constexpr int32_t active_slots = 16;
constexpr int32_t used_pages = 5;
constexpr int32_t page_capacity = active_slots * used_pages;
constexpr int32_t long_context = 1023;
constexpr int32_t fixture_sms = 148;
constexpr size_t scratch_bytes = 1024;

struct Launch {
    bool retained;
    model::SparseAttentionPlan plan;
    const model::QuerySpan* spans;
    void* workspace;
    model::SparseAttentionOutput output;
};

struct Submission {
    bool retained;
    bool replayed;
    int32_t rows;
    int32_t top_k;
    int32_t page_rows;
    int32_t first_end;
    int32_t last_end;
    int32_t first_visible;
    const void* workspace;
    model::SparseAttentionOutput output;
};

}

struct CUstream_st {
    bool capturing = false;
    std::vector<Launch> launches;
};

struct CUgraph_st {
    std::vector<Launch> launches;
};

struct CUgraphExec_st {
    std::vector<Launch> launches;
};

struct SglangDeepSeekV41ContextV1 {
    cudaError_t retained_status = cudaSuccess;
    int32_t missing_workspace_width = 0;
    size_t legacy_workspace_bytes = 0;
};

struct SglangDepGroupV1 {
    std::vector<std::array<int32_t, model::dep_ranks>> ffn_rows;
};

namespace {

struct Runtime {
    int device = 0;
    int sms = fixture_sms;
    bool decline_all = false;
    bool decline_retained = false;
    int32_t capture_attempts = 0;
    std::vector<Submission> attention;
};

Runtime& runtime() {
    static Runtime state;
    return state;
}

void require(bool satisfied, std::string_view message) {
    if (!satisfied)
        throw std::runtime_error(std::string(message));
}

template <typename Call> void require_failure(Call call, std::string_view expected) {
    try {
        call();
    } catch (const std::exception& error) {
        require(std::string_view(error.what()).contains(expected), error.what());
        return;
    }
    throw std::runtime_error("Required retained provider failure was swallowed");
}

void record(Launch launch, bool replayed) {
    runtime().attention.push_back({
        launch.retained,
        replayed,
        launch.plan.rows,
        launch.plan.top_k,
        launch.plan.cache.page_rows,
        launch.spans[0].swa_end,
        launch.spans[launch.plan.rows - 1].swa_end,
        launch.spans[0].global_visible,
        launch.workspace,
        launch.output,
    });
}

void enqueue(Launch launch, void* stream) {
    auto* target = static_cast<CUstream_st*>(stream);
    if (target != nullptr && target->capturing)
        target->launches.push_back(launch);
    else
        record(launch, false);
}

template <typename Result, typename... Arguments>
auto ignore([[maybe_unused]] Result (*signature)(Arguments...)) -> Result (*)(Arguments...) {
    return +[](Arguments...) { return Result{}; };
}

SglangOpsDeepSeekV41V1 provider() {
    SglangOpsDeepSeekV41V1 api{};
    api.struct_size = sizeof(api);
    api.linear = ignore(api.linear);
    api.linear_bf16 = ignore(api.linear_bf16);
    api.grouped_linear = ignore(api.grouped_linear);
    api.grouped_linear_compact = ignore(api.grouped_linear_compact);
    api.grouped_linear_mxfp8 = ignore(api.grouped_linear_mxfp8);
    api.linear_mxfp8 = ignore(api.linear_mxfp8);
    api.linear_prefill_mxfp8 = ignore(api.linear_prefill_mxfp8);
    api.linear_prefill_mxfp8_wide = ignore(api.linear_prefill_mxfp8_wide);
    api.linear_pair_mxfp8 = ignore(api.linear_pair_mxfp8);
    api.linear_experts = ignore(api.linear_experts);
    api.linear_expert_mxfp8 = ignore(api.linear_expert_mxfp8);
    api.embedding = ignore(api.embedding);
    api.rms_norm = ignore(api.rms_norm);
    api.rms_norm_fp32 = ignore(api.rms_norm_fp32);
    api.rope = ignore(api.rope);
    api.quantize_mxfp8 = ignore(api.quantize_mxfp8);
    api.add = ignore(api.add);
    api.gather_rows = ignore(api.gather_rows);
    api.pack = ignore(api.pack);
    api.pack_global_nvfp4 = ignore(api.pack_global_nvfp4);
    api.commit_swa = ignore(api.commit_swa);
    api.copy_cache_rows = ignore(api.copy_cache_rows);
    api.compress_pairs = ignore(api.compress_pairs);
    api.sparse_attention = ignore(api.sparse_attention);
    api.sparse_attention_workspace = [](const SglangDeepSeekV41ContextV1* context, int32_t,
                                        int32_t) { return context->legacy_workspace_bytes; };
    api.sparse_attention_mxfp8 = [](const SglangDeepSeekV41ContextV1*, const void*, const float*,
                                    const model::QuerySpan* spans, const int32_t*, const float*,
                                    model::SparseAttentionOutput output,
                                    model::SparseAttentionPlan plan, auto... resources) -> int32_t {
        const auto [workspace, stream] = std::array{resources...};
        enqueue({false, plan, spans, workspace, output}, stream);
        return cudaSuccess;
    };
    api.attention_rotary_rows = ignore(api.attention_rotary_rows);
    api.index_selection_scratch_bytes = ignore(api.index_selection_scratch_bytes);
    api.index_select = ignore(api.index_select);
    api.index_workspace = ignore(api.index_workspace);
    api.index_select_bounded = ignore(api.index_select_bounded);
    api.mhc_expand = ignore(api.mhc_expand);
    api.mhc_mix = ignore(api.mhc_mix);
    api.mhc_pre = ignore(api.mhc_pre);
    api.mhc_post = ignore(api.mhc_post);
    api.mhc_post_standalone = ignore(api.mhc_post_standalone);
    api.mhc_mean = ignore(api.mhc_mean);
    api.swiglu = ignore(api.swiglu);
    api.dspark_tokens = ignore(api.dspark_tokens);
    api.dspark_markov = ignore(api.dspark_markov);
    api.retained_sparse_workspace = [](const SglangDeepSeekV41ContextV1* context, int32_t rows) {
        return rows != context->missing_workspace_width &&
                       std::ranges::find(retained_widths, rows) != retained_widths.end()
                   ? static_cast<uint64_t>(scratch_bytes)
                   : uint64_t{0};
    };
    api.retained_sparse_attention = [](const SglangDeepSeekV41ContextV1* context,
                                       SglangDeepSeekV41RetainedBatchV1 batch,
                                       void* stream) -> int32_t {
        enqueue({true, batch.plan, batch.spans, batch.workspace, batch.output}, stream);
        return context->retained_status;
    };
    return api;
}

SglangCudaArenaApiV1 host_arena() {
    SglangCudaArenaApiV1 api{};
    api.struct_size = sizeof(api);
    api.start_isolated = ignore(api.start_isolated);
    api.release_owner = [](SglangCudaArenaV1*) {};
    api.commit_workspace = ignore(api.commit_workspace);
    api.allocate = [](SglangCudaArenaV1*, size_t bytes, int32_t, void** pointer,
                      SglangErrorV1*) -> int32_t {
        *pointer = std::malloc(bytes);
        return *pointer == nullptr ? 1 : 0;
    };
    api.release = [](SglangCudaArenaV1*, void* pointer) { std::free(pointer); };
    return api;
}

SglangCudaExecutionV1 host_execution(const SglangCudaArenaApiV1& arena) {
    SglangCudaExecutionV1 api{};
    api.struct_size = sizeof(api);
    api.arena = &arena;
    return api;
}

struct Fixture {
    Fixture();
    model::TargetModel model(int32_t tokens = page_tokens) const;

    SglangDeepSeekV41ContextV1 context;
    SglangOpsDeepSeekV41V1 api = provider();
    SglangCudaArenaApiV1 arena = host_arena();
    SglangCudaExecutionV1 execution = host_execution(arena);
    std::array<int, 1> devices{0};
    model::DevicePools pools{{&execution, nullptr}, devices, 1.0};
    model::DevicePoolScope scope{pools};
    model::Operators operators{{&api, &context}};
    model::Checkpoint checkpoint{{}, {}, model::TargetFfn::nccl, false, {}, 1.0};
    sglang::Tokenizer tokenizer{{}};
    SglangDepV1 dep{};
    std::unique_ptr<SglangDepGroupV1> group = std::make_unique<SglangDepGroupV1>();
};

Fixture::Fixture() {
    runtime() = {};
}

model::TargetModel Fixture::model(int32_t tokens) const {
    return {checkpoint, tokenizer,     operators,
            dep,        group.get(),   active_slots,
            tokens,     page_capacity, retained_widths.back(),
            false};
}

struct Wave {
    Wave(int32_t lane_count, int32_t begin, int32_t rows = verifier_rows);
    model::TargetRankBatch rank(bool full_verification) const;
    std::array<model::TargetRankBatch, model::dep_ranks> batch(bool full_verification = true) const;

    std::vector<std::array<int32_t, used_pages>> pages;
    std::vector<model::AttentionLane> lanes;
    std::vector<int32_t> tokens;
    std::vector<std::array<int32_t, 4>> history;
};

Wave::Wave(int32_t lane_count, int32_t begin, int32_t rows)
    : pages(lane_count), tokens(static_cast<size_t>(lane_count) * rows), history(tokens.size()) {
    int32_t slot = 0;
    for (auto& table : pages) {
        std::iota(table.begin(), table.end(), slot * used_pages);
        lanes.push_back({slot, begin, begin + rows, 0, 0, table, -1, false, false, {}});
        ++slot;
    }
}

model::TargetRankBatch Wave::rank(bool full_verification) const {
    return {lanes, tokens, history, {}, full_verification};
}

std::array<model::TargetRankBatch, model::dep_ranks> Wave::batch(bool full_verification) const {
    std::array<model::TargetRankBatch, model::dep_ranks> batches{};
    batches.front() = rank(full_verification);
    return batches;
}

void prime(model::TargetModel& target, int32_t lane_count, int32_t begin) {
    const Wave wave(lane_count, 0, begin);
    target.forward(wave.batch(false));
    const std::vector<int32_t> ends(lane_count, begin);
    target.commit(0, ends, {});
    runtime().attention.clear();
}

void check_submissions(int32_t rows, bool retained, int32_t retained_replays,
                       std::array<int32_t, 2> ends) {
    const auto [first_end, last_end] = ends;
    const auto& submissions = runtime().attention;
    require(submissions.size() == model::target_layers,
            "Every target layer must produce attention");
    int32_t observed_replays = 0;
    for (size_t layer = 0; layer < submissions.size(); ++layer) {
        const auto& submission = submissions[layer];
        const auto permit_retained = retained && layer >= 2;
        require(submission.retained == permit_retained, "Wrong packed attention producer");
        require(submission.rows == rows && submission.first_end == first_end &&
                    submission.last_end == last_end,
                "Attention producer consumed the wrong padded verifier rows");
        if (!submission.retained)
            continue;
        observed_replays += static_cast<int32_t>(submission.replayed);
        require(submission.page_rows == (layer < 20 ? page_tokens / 2 : page_tokens),
                "Retained attention submitted the wrong compressed cache page size");
        require(submission.workspace != nullptr && submission.top_k == 512 &&
                    submission.first_visible > 0,
                "Retained attention submitted incompatible launch metadata");
        require(submission.output.values != nullptr && submission.output.scales != nullptr,
                "Retained attention requires packed output and scale buffers");
    }
    require(observed_replays == retained_replays, "Wrong retained graph replay count");
}

void attention_widths() {
    const Fixture fixture;
    model::TargetAttention attention(fixture.checkpoint.rank(0), fixture.operators, active_slots,
                                     page_tokens, page_capacity);
    attention.reserve_retained_decode(retained_widths.back());
    const Wave one(1, 115);
    const Wave two(2, 115);
    const Wave too_many(3, 115);
    require(attention.can_replay_retained_decode(6, one.tokens.size(), one.lanes),
            "Width 6 must accept the first fully visible verification lane");
    require(attention.can_replay_retained_decode(12, two.tokens.size(), two.lanes),
            "Width 12 must accept two full verification lanes");
    require(!attention.can_replay_retained_decode(12, one.tokens.size(), one.lanes),
            "Width 12 cannot pad a half-full verification wave");
    require(!attention.can_replay_retained_decode(12, too_many.tokens.size(), too_many.lanes),
            "A narrow bucket cannot truncate a verification lane");
    const Wave earliest(1, 1);
    for (const auto width : {48, 64, 72, 96}) {
        require(attention.can_replay_retained_decode(width, earliest.tokens.size(), earliest.lanes),
                "A wide retained bucket must accept an early padded verification lane");
    }
    for (const auto width : {4, 8, 16, 24, 32, 47, 49, 95, 97, 144}) {
        require(!attention.can_replay_retained_decode(width, one.tokens.size(), one.lanes),
                "An unqualified width cannot select retained attention");
    }
}

void attention_state() {
    const Fixture fixture;
    model::TargetAttention attention(fixture.checkpoint.rank(0), fixture.operators, active_slots,
                                     page_tokens, page_capacity);
    attention.reserve_retained_decode(retained_widths.back());
    const Wave too_few_visible(1, 114);
    const Wave at_origin(1, 0);
    const Wave short_lane(1, long_context, verifier_rows - 1);
    auto at_floor = Wave(1, 313);
    at_floor.lanes[0].swa_floor = 256;
    at_floor.lanes[0].prefix_hit = 256;
    require(attention.can_replay_retained_decode(6, 6, at_floor.lanes),
            "Width 6 must accept a 58-token sliding window");
    --at_floor.lanes[0].begin;
    --at_floor.lanes[0].end;
    require(!attention.can_replay_retained_decode(6, 6, at_floor.lanes),
            "Width 6 must decline a 57-token sliding window");
    require(!attention.can_replay_retained_decode(6, 6, too_few_visible.lanes),
            "Width 6 must decline 57 visible ratio-two tokens");
    require(!attention.can_replay_retained_decode(48, 6, at_origin.lanes),
            "Wide retained attention still requires a visible ratio-two token");
    require(!attention.can_replay_retained_decode(48, 5, short_lane.lanes),
            "A shortened verification lane cannot use the qualified producer");
    at_floor.lanes[0].prefill = true;
    require(!attention.can_replay_retained_decode(48, 6, at_floor.lanes),
            "A prefill lane cannot use verifier attention");
}

void graph_dispatch(bool decline_all, bool decline_retained) {
    const Fixture fixture;
    auto target = fixture.model();
    prime(target, 1, long_context);
    runtime().decline_all = decline_all;
    runtime().decline_retained = decline_retained;
    target.prepare_decode_graphs(verifier_rows);
    const Wave wave(1, long_context);
    const auto runs = target.forward(wave.batch(), true);
    require(runs[0].retained_replayed_layers ==
                static_cast<uint32_t>(decline_all || decline_retained ? 0 : global_layers),
            "Serving graph replay statistics must match the observed producer");
    check_submissions(verifier_rows, true, decline_all || decline_retained ? 0 : global_layers,
                      {long_context + 1, long_context + verifier_rows});
}

void legacy_dispatch() {
    const Fixture fixture;
    auto target = fixture.model();
    prime(target, 1, 114);
    target.prepare_decode_graphs(verifier_rows);
    const Wave wave(1, 114);
    target.forward(wave.batch(), true);
    check_submissions(verifier_rows, false, 0, {115, 114 + verifier_rows});
}

void declined_narrow_history() {
    const Fixture fixture;
    auto target = fixture.model();
    prime(target, 1, 114);
    runtime().decline_all = true;
    target.prepare_decode_graphs(48);
    const Wave wave(1, 114);
    target.forward(wave.batch(), true);
    check_submissions(verifier_rows, false, 0, {115, 114 + verifier_rows});
}

void ragged_verification() {
    const Fixture fixture;
    auto target = fixture.model();
    prime(target, 2, 115);
    target.prepare_decode_graphs(12);
    Wave wave(2, 115);
    --wave.lanes.back().end;
    wave.tokens.pop_back();
    wave.history.pop_back();
    target.forward(wave.batch(), true);
    check_submissions(12, false, 0, {116, 0});
}

void retained_dispatch_widths() {
    struct Trial {
        int32_t width;
        int32_t lanes;
        int32_t begin;
        int32_t last_end;
    };
    const std::array trials{
        Trial{6, 1, 115, 121}, Trial{12, 2, 115, 121}, Trial{48, 6, 1, 0},
        Trial{64, 9, 1, 0},    Trial{72, 12, 1, 7},    Trial{96, 16, 1, 7},
    };
    enum class GraphMode { replay, decline, disabled };
    for (const auto mode : {GraphMode::replay, GraphMode::decline, GraphMode::disabled}) {
        const bool graph = mode != GraphMode::disabled;
        const int32_t replayed_layers = mode == GraphMode::replay ? global_layers : 0;
        for (const auto& trial : trials) {
            const Fixture fixture;
            auto target = fixture.model();
            prime(target, trial.lanes, trial.begin);
            fixture.group->ffn_rows.clear();
            runtime().decline_all = mode == GraphMode::decline;
            target.prepare_decode_graphs(trial.width, graph);
            const Wave wave(trial.lanes, trial.begin);
            const auto runs = target.forward(wave.batch(), graph);
            check_submissions(trial.width, true, replayed_layers,
                              {trial.begin + 1, trial.last_end});
            require(runs[0].retained_eager_layers ==
                        static_cast<uint32_t>(global_layers - replayed_layers),
                    "Serving statistics must count each retained layer's observed route");
            require(graph == (runtime().capture_attempts > 0),
                    "Graph-off startup and forward must skip graph capture");
            const auto& ffn_rows = fixture.group->ffn_rows;
            const auto active_rows = trial.lanes * verifier_rows;
            require(
                ffn_rows.size() == model::target_layers &&
                    std::ranges::all_of(
                        ffn_rows, [&](const auto& rows) { return rows.front() == active_rows; }),
                "Packed attention padding must not reach FFN dispatch");
        }
    }
}

void mixed_rank_dispatch() {
    const Fixture fixture;
    auto target = fixture.model();
    prime(target, 6, 1);
    target.prepare_decode_graphs(48);
    const Wave verifier(6, 1);
    Wave prefill(1, 0, 2);
    prefill.lanes.front().prefill = true;
    auto batch = verifier.batch();
    batch[1] = prefill.rank(false);
    const auto runs = target.forward(batch, false);
    require(runs[0].retained_eager_layers == global_layers && runs[1].retained_eager_layers == 0,
            "A verifier rank retains its producer during a mixed DEP wave");
    const auto& submissions = runtime().attention;
    require(submissions.size() == size_t{2} * model::target_layers,
            "Both ranks must submit attention");
    for (size_t layer = 0; layer < model::target_layers; ++layer) {
        const auto& verify = submissions[2 * layer];
        const auto& ordinary = submissions[(2 * layer) + 1];
        require(verify.retained == (layer >= 2) && verify.rows == 48 && !verify.replayed &&
                    !ordinary.retained && ordinary.rows == 2 && !ordinary.replayed,
                "Each rank must use its own packed attention producer and geometry");
    }
}

void ineligible_eager_dispatch() {
    const Fixture fixture;
    auto target = fixture.model();
    target.prepare_decode_graphs(48, false);
    const Wave cold(6, 0);
    target.forward(cold.batch(), false);
    check_submissions(36, false, 0, {1, 6});
    prime(target, 8, 1);
    const Wave shortened(8, 1, verifier_rows - 1);
    target.forward(shortened.batch(), false);
    check_submissions(40, false, 0, {2, 6});
    prime(target, 3, 115);
    const Wave unsupported_bucket(3, 115);
    target.forward(unsupported_bucket.batch(), false);
    check_submissions(18, false, 0, {116, 121});
}

void graph_recapture() {
    Fixture fixture;
    auto target = fixture.model();
    prime(target, 1, long_context);
    target.prepare_decode_graphs(verifier_rows);
    const Wave wave(1, long_context);
    target.forward(wave.batch(), true);
    check_submissions(verifier_rows, true, global_layers,
                      {long_context + 1, long_context + verifier_rows});
    const auto* prior_workspace = runtime().attention.back().workspace;

    fixture.context.legacy_workspace_bytes = 2 * scratch_bytes;
    target.forward(wave.batch(false), false);
    runtime().attention.clear();
    const auto runs = target.forward(wave.batch(), true);
    check_submissions(verifier_rows, true, global_layers,
                      {long_context + 1, long_context + verifier_rows});
    require(runs[0].captured_segments > 0 &&
                runtime().attention.back().workspace != prior_workspace,
            "Scratch growth must recapture graphs before replay with the replacement workspace");

    runtime().attention.clear();
    fixture.context.legacy_workspace_bytes = 4 * scratch_bytes;
    target.forward(wave.batch(false), false);
    runtime().attention.clear();
    runtime().decline_all = true;
    const auto failed_recapture = target.forward(wave.batch(), true);
    check_submissions(verifier_rows, true, 0, {long_context + 1, long_context + verifier_rows});
    require(failed_recapture[0].retained_eager_layers == global_layers,
            "A failed recapture must use retained eager attention");
}

void required_raw_geometry() {
    const Fixture fixture;
    model::TargetAttention attention(fixture.checkpoint.rank(0), fixture.operators, active_slots,
                                     page_tokens, page_capacity);
    attention.reserve_retained_decode(48);
    const Wave wave(1, 0);
    attention.prepare(wave.lanes, nullptr);
    require_failure([&] { attention.forward_layer(2, nullptr, nullptr, nullptr, true); },
                    "Invalid retained target attention decode plan or workspace");
    require(runtime().attention.empty(), "Required retained attention cannot submit raw rows");
}

void invalid_provider() {
    enum class Provider { missing_callback, truncated, zero_workspace };
    for (const bool graph : {true, false}) {
        for (const auto mode :
             {Provider::missing_callback, Provider::truncated, Provider::zero_workspace}) {
            Fixture fixture;
            if (mode == Provider::truncated) {
                fixture.api.struct_size =
                    offsetof(SglangOpsDeepSeekV41V1, retained_sparse_attention);
            } else if (mode == Provider::missing_callback) {
                fixture.api.retained_sparse_attention = nullptr;
            } else {
                fixture.context.missing_workspace_width = verifier_rows;
            }
            require_failure([&] { fixture.model().prepare_decode_graphs(verifier_rows, graph); },
                            mode == Provider::zero_workspace
                                ? "zero retained sparse attention workspace for 6 rows"
                                : "provider is missing retained sparse attention callbacks");
            require(runtime().attention.empty(), "A malformed provider must fail before attention");
        }
    }
}

void other_device_or_pages() {
    for (const auto tokens : {page_tokens, page_tokens / 2}) {
        Fixture fixture;
        if (tokens == page_tokens)
            runtime().sms = fixture_sms - 1;
        fixture.api.retained_sparse_attention = nullptr;
        auto target = fixture.model(tokens);
        prime(target, 1, 115);
        target.prepare_decode_graphs(verifier_rows);
        const Wave wave(1, 115);
        target.forward(wave.batch(), true);
        check_submissions(verifier_rows, false, 0, {116, 115 + verifier_rows});
    }
}

void verification_disabled() {
    Fixture fixture;
    fixture.api.retained_sparse_attention = nullptr;
    auto target = fixture.model();
    prime(target, 2, 115);
    target.prepare_decode_graphs(12, true, false);
    const Wave wave(2, 115);
    target.forward(wave.batch(false), true);
    check_submissions(12, false, 0, {116, 121});
}

void required_provider_error() {
    for (const bool graph : {true, false}) {
        Fixture fixture;
        auto target = fixture.model();
        prime(target, 1, long_context);
        runtime().decline_all = graph;
        target.prepare_decode_graphs(verifier_rows, graph);
        fixture.context.retained_status = cudaErrorInvalidValue;
        const Wave wave(1, long_context);
        require_failure([&] { target.forward(wave.batch(), graph); },
                        "retained target sparse attention");
        const auto& submissions = runtime().attention;
        require(submissions.size() == 3 && submissions.back().retained,
                "A failed retained provider must never submit a legacy global-cache replacement");
    }
    Fixture fixture;
    fixture.context.retained_status = cudaErrorInvalidValue;
    require_failure([&] { fixture.model().prepare_decode_graphs(verifier_rows); },
                    "retained target sparse attention");
    require(runtime().attention.empty(), "A failed capture must not submit legacy attention");
}

}

extern "C" cudaError_t cudaGetDevice(int* device) {
    *device = runtime().device;
    return cudaSuccess;
}

extern "C" cudaError_t cudaSetDevice(int device) {
    runtime().device = device;
    return cudaSuccess;
}

extern "C" cudaError_t cudaGetDeviceProperties(cudaDeviceProp* properties,
                                               [[maybe_unused]] int device) {
    properties->major = 10;
    properties->minor = 0;
    properties->multiProcessorCount = runtime().sms;
    return cudaSuccess;
}

extern "C" const char* cudaGetErrorString([[maybe_unused]] cudaError_t status) {
    return "host fixture CUDA error";
}

extern "C" cudaError_t cudaMemcpy(void* destination, const void* source, size_t bytes,
                                  [[maybe_unused]] cudaMemcpyKind kind) {
    if (bytes != 0)
        std::memmove(destination, source, bytes);
    return cudaSuccess;
}

extern "C" cudaError_t cudaMemcpyAsync(void* destination, const void* source, size_t bytes,
                                       cudaMemcpyKind kind, [[maybe_unused]] cudaStream_t stream) {
    return cudaMemcpy(destination, source, bytes, kind);
}

extern "C" cudaError_t cudaMemsetAsync(void* destination, int value, size_t bytes,
                                       [[maybe_unused]] cudaStream_t stream) {
    std::memset(destination, value, bytes);
    return cudaSuccess;
}

extern "C" cudaError_t cudaFreeHost(void* pointer) {
    std::free(pointer);
    return cudaSuccess;
}

extern "C" cudaError_t cudaStreamCreateWithFlags(cudaStream_t* stream,
                                                 [[maybe_unused]] unsigned int flags) {
    *stream = new (std::nothrow) CUstream_st;
    return *stream == nullptr ? cudaErrorMemoryAllocation : cudaSuccess;
}

extern "C" cudaError_t cudaStreamDestroy(cudaStream_t stream) {
    delete stream;
    return cudaSuccess;
}

extern "C" cudaError_t cudaStreamSynchronize([[maybe_unused]] cudaStream_t stream) {
    return cudaSuccess;
}

extern "C" cudaError_t cudaStreamBeginCapture(cudaStream_t stream,
                                              [[maybe_unused]] cudaStreamCaptureMode mode) {
    ++runtime().capture_attempts;
    if (runtime().decline_all)
        return cudaErrorNotSupported;
    stream->capturing = true;
    stream->launches.clear();
    return cudaSuccess;
}

extern "C" cudaError_t cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* graph) {
    stream->capturing = false;
    *graph = new CUgraph_st{std::move(stream->launches)};
    return cudaSuccess;
}

extern "C" cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t* executable, cudaGraph_t graph,
                                                     [[maybe_unused]] unsigned long long flags) {
    if (runtime().decline_retained && std::ranges::any_of(graph->launches, &Launch::retained))
        return cudaErrorNotSupported;
    *executable = new CUgraphExec_st{std::move(graph->launches)};
    return cudaSuccess;
}

extern "C" cudaError_t cudaGraphDestroy(cudaGraph_t graph) {
    delete graph;
    return cudaSuccess;
}

extern "C" cudaError_t cudaGraphExecDestroy(cudaGraphExec_t executable) {
    delete executable;
    return cudaSuccess;
}

extern "C" cudaError_t cudaGraphLaunch(cudaGraphExec_t executable,
                                       [[maybe_unused]] cudaStream_t stream) {
    for (const auto& launch : executable->launches)
        record(launch, true);
    return cudaSuccess;
}

namespace sglang {

struct Tokenizer::Model {};

Tokenizer::Tokenizer([[maybe_unused]] const std::filesystem::path& path) {
}

Tokenizer::~Tokenizer() = default;

namespace deepseek_v41 {

class WeightStorage {
  public:
    int device = 0;
};

RankWeights::RankWeights() : storage_(std::make_unique<WeightStorage>()) {
    tensors_.emplace("head.weight",
                     Matrix{nullptr, nullptr, vocabulary, hidden_width, WeightFormat::bf16});
    tensors_.emplace("attention.weight",
                     Matrix{nullptr, nullptr, head_width, hidden_width, WeightFormat::mxfp8});
}
RankWeights::~RankWeights() = default;

const Matrix& RankWeights::at(std::string_view name) const {
    return tensors_.at(name == "head.weight" ? "head.weight" : "attention.weight");
}

int RankWeights::device() const noexcept {
    return storage_->device;
}

Checkpoint::Checkpoint([[maybe_unused]] const std::filesystem::path& directory,
                       [[maybe_unused]] const std::array<int, dep_ranks>& devices, TargetFfn ffn,
                       [[maybe_unused]] bool load_draft,
                       [[maybe_unused]] SglangCapabilityV1 execution,
                       [[maybe_unused]] double utilization)
    : target_ffn_(ffn) {
}

const RankWeights& Checkpoint::rank(size_t rank) const {
    return ranks_.at(rank);
}

TargetFfn Checkpoint::target_ffn() const noexcept {
    return target_ffn_;
}

WideAttentionProjection::WideAttentionProjection(int device)
    : device_(device), sm_count_(runtime().sms) {
}

bool WideAttentionProjection::enabled(int32_t rows) const noexcept {
    return rows >= wide_projection_threshold && sm_count_ == fixture_sms;
}

bool WideAttentionProjection::prepared() const noexcept {
    return weight_scales_.size() != 0;
}

void WideAttentionProjection::prepare(std::span<WideAttentionWeights> weights,
                                      [[maybe_unused]] cudaStream_t stream) {
    weight_scales_.reserve(device_, weights.size_bytes());
}

void WideAttentionProjection::reserve() {
    input_.reserve(device_, wide_projection_tile);
}

void WideAttentionProjection::project([[maybe_unused]] Matrix weight,
                                      [[maybe_unused]] const WideProjectionBatch& batch) const {
    throw std::logic_error("Unexpected wide projection on device " + std::to_string(device_));
}

bool WideAttentionProjection::try_project_packed_output(
    [[maybe_unused]] Matrix weight, [[maybe_unused]] const uint8_t* input_scales,
    [[maybe_unused]] const WideProjectionBatch& batch) const {
    return prepared();
}

void WideAttentionProjection::project_output(const WideAttentionWeights& weights,
                                             [[maybe_unused]] const uint8_t* input_scales,
                                             const WideProjectionBatch& batch) const {
    project(weights.output_b, batch);
}

TargetMhcPrenorm::TargetMhcPrenorm(int device) : device_(device) {
}

void TargetMhcPrenorm::reserve([[maybe_unused]] int rows) {
}

void TargetMhcPrenorm::initial([[maybe_unused]] const Operators& operators,
                               [[maybe_unused]] const MhcWeights& weights,
                               [[maybe_unused]] void* input, [[maybe_unused]] float* coefficients,
                               [[maybe_unused]] int rows, [[maybe_unused]] cudaStream_t stream) {
}

void TargetMhcPrenorm::delayed([[maybe_unused]] const MhcWeights& weights,
                               [[maybe_unused]] const MhcPrenormBatch& batch) {
}

void TargetMhcPrenorm::shifted([[maybe_unused]] const MhcWeights& weights,
                               [[maybe_unused]] const MhcPrenormBatch& batch) {
}

bool TargetMhcPrenorm::shifted_post([[maybe_unused]] const MhcWeights& weights,
                                    [[maybe_unused]] const MhcPrenormBatch& batch,
                                    const void* branch, void* post) {
    return branch != post;
}

size_t TargetMhcPrenorm::device_bytes() const noexcept {
    return partials_.size();
}

MhcWeights load_mhc([[maybe_unused]] const RankWeights& weights,
                    [[maybe_unused]] std::string_view layer_prefix,
                    [[maybe_unused]] MhcBranch branch) {
    return {};
}

FfnWeights load_ffn([[maybe_unused]] const RankWeights& weights,
                    [[maybe_unused]] std::string_view layer_prefix, [[maybe_unused]] int rank,
                    [[maybe_unused]] const Operators* operators) {
    return {};
}

class FfnStaging {};

FfnWorkspace::FfnWorkspace() = default;
FfnWorkspace::~FfnWorkspace() = default;

void forward_ffn([[maybe_unused]] const SglangDepV1& dep, SglangDepGroupV1* group,
                 const std::array<FfnRank, dep_ranks>& ranks) {
    std::array<int32_t, dep_ranks> rows{};
    std::ranges::transform(ranks, rows.begin(), &FfnRank::rows);
    group->ffn_rows.push_back(rows);
}

struct Engram::Storage {};

Engram::Engram([[maybe_unused]] const Operators& operators,
               [[maybe_unused]] const Tokenizer& tokenizer,
               [[maybe_unused]] const std::array<const RankWeights*, dep_ranks>& weights,
               [[maybe_unused]] const std::array<int, dep_ranks>& devices,
               [[maybe_unused]] int max_rows, [[maybe_unused]] const SglangDepV1& dep,
               [[maybe_unused]] SglangDepGroupV1* group) {
}

Engram::~Engram() = default;

void Engram::apply([[maybe_unused]] int layer,
                   [[maybe_unused]] const std::array<EngramRankBatch, dep_ranks>& batches) {
}

class MegaMoeWorkspace::State {};

MegaMoeWorkspace::MegaMoeWorkspace(
    [[maybe_unused]] const std::array<int, dep_ranks>& devices,
    [[maybe_unused]] const std::array<cudaStream_t, dep_ranks>& streams,
    [[maybe_unused]] bool use_draft) {
    std::abort();
}

MegaMoeWorkspace::~MegaMoeWorkspace() = default;

void MegaMoeWorkspace::bind(
    [[maybe_unused]] int layer,
    [[maybe_unused]] const std::array<const MegaMoeWeights*, dep_ranks>& weights,
    [[maybe_unused]] const std::array<int, dep_ranks>& devices, [[maybe_unused]] MegaMoePass pass) {
    throw std::logic_error(state_ == nullptr ? "Unexpected MegaMoE binding without state"
                                             : "Unexpected MegaMoE binding with state");
}

void MegaMoeWorkspace::forward([[maybe_unused]] int layer,
                               [[maybe_unused]] const std::array<FfnRank, dep_ranks>& ranks,
                               [[maybe_unused]] MegaMoePass pass) const {
    throw std::logic_error(state_ == nullptr ? "Unexpected MegaMoE forward without state"
                                             : "Unexpected MegaMoE forward with state");
}

struct DraftModelState {};

DraftModel::DraftModel([[maybe_unused]] const Operators& operators,
                       [[maybe_unused]] const RankWeights& weights, int32_t rank, int32_t device,
                       int32_t lanes, [[maybe_unused]] cudaStream_t stream,
                       [[maybe_unused]] FfnWorkspace& ffn) {
    throw std::logic_error(
        std::format("Unexpected draft on rank {}, device {}, {} lanes", rank, device, lanes));
}

DraftModel::~DraftModel() = default;

void DraftModel::bind_ffn([[maybe_unused]] MegaMoeWorkspace& workspace,
                          [[maybe_unused]] const std::array<DraftModel*, dep_ranks>& ranks) {
    std::abort();
}

void DraftModel::record_context([[maybe_unused]] std::span<const DraftContext> contexts) {
    throw std::logic_error(state_ == nullptr ? "Unexpected draft context without state"
                                             : "Unexpected draft context with state");
}

class VisionEncoder::State {};

VisionEncoder::~VisionEncoder() = default;

void VisionEncoder::encode([[maybe_unused]] std::span<const float> patches,
                           [[maybe_unused]] std::span<const VisionGrid> grids,
                           [[maybe_unused]] void* output, [[maybe_unused]] cudaStream_t stream) {
    throw std::logic_error(state_ == nullptr ? "Unexpected vision encoding without state"
                                             : "Unexpected vision encoding with state");
}

}
}

namespace {

void run_case(std::string_view name, void (*test)()) {
    try {
        test();
    } catch (const std::exception& error) {
        throw std::runtime_error(std::string(name) + " failed: " + error.what());
    }
    std::cout << name << " passed\n";
}

}

int main() {
    try {
        run_case("Supported bucket widths", attention_widths);
        run_case("History and verifier shape", attention_state);
        run_case("Retained graph replay", [] { graph_dispatch(false, false); });
        run_case("Declined retained graph", [] { graph_dispatch(false, true); });
        run_case("Declined graph bucket", [] { graph_dispatch(true, false); });
        run_case("Insufficient narrow history", legacy_dispatch);
        run_case("Insufficient narrow history with declined capture", declined_narrow_history);
        run_case("Ragged verification", ragged_verification);
        run_case("Retained graph and eager bucket widths", retained_dispatch_widths);
        run_case("Mixed DEP rank dispatch", mixed_rank_dispatch);
        run_case("Ineligible eager verification", ineligible_eager_dispatch);
        run_case("Graph recapture after scratch growth", graph_recapture);
        run_case("Required retained raw geometry", required_raw_geometry);
        run_case("Invalid retained provider", invalid_provider);
        run_case("Verification-disabled startup", verification_disabled);
        run_case("Unsupported device or page geometry", other_device_or_pages);
        run_case("Required retained launch failure", required_provider_error);
        std::cout << "DeepSeek retained dispatch oracle passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
