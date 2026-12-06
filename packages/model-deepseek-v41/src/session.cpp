#include "sglang/model_deepseek_v41/detail/session.h"

#include "sglang/api_protocols/detail/deepseek_v41_media.h"
#include "sglang/model_deepseek_v41/device.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>

namespace sglang::deepseek_v41 {
namespace {

constexpr int verifier_rows = draft_block_size + 1;
constexpr size_t driver_headroom = size_t{2} * 1024 * 1024 * 1024;

struct DeviceMemory {
    size_t capacity = 0;
    size_t free = 0;
};

DeviceMemory device_memory(int device) {
    const DeviceGuard guard(device);
    DeviceMemory memory;
    check_cuda(cudaMemGetInfo(&memory.free, &memory.capacity), "Read DeepSeek device memory");
    return memory;
}

size_t allocation_ceiling(size_t capacity, double utilization) noexcept {
    return std::min(memory_budget(capacity, utilization),
                    capacity - std::min(capacity, driver_headroom));
}

bool allows_device_verification(const Request& request) {
    const auto& options = request.options;
    return options.temperature == 1 && options.top_p == 1 && options.min_p == 0 &&
           (options.top_k == -1 || options.top_k >= vocabulary) &&
           options.generated_top_logprobs == -1 && options.score_prompt == 0 &&
           request.labels.empty();
}

bool allows_upper_prefill(const Request& request) {
    const auto& options = request.options;
    return request.images.empty() && options.score_prompt == 0 && options.top_logits == 0 &&
           options.generated_top_logprobs < 0 && request.labels.empty();
}

void append_image_slices(RankWave& wave, const WaveLane& lane) {
    const auto first = lane.plan->begin;
    for (auto& image : lane.request->images) {
        const auto begin = std::max(first, image.offset);
        const auto end = std::min(lane.end, image.offset + image.input->rows);
        if (begin < end)
            wave.images.push_back(
                {&image, begin - image.offset, lane.start_row + begin - first, end - begin});
    }
}

void mask_image_history(const Request& request, int32_t position, std::array<int32_t, 4>& history) {
    const auto prompt_end = static_cast<int32_t>(request.prompt.size());
    if (request.images.empty() || position - 3 >= prompt_end)
        return;
    bool blocked = false;
    for (auto& value : history) {
        blocked |= position < 0 || (static_cast<size_t>(position) < request.prompt.size() &&
                                    value == image_token_id);
        if (blocked)
            value = padding_id;
        --position;
    }
}

bool rank_enables_upper_prefill(const RankWave& wave) {
    int32_t rows = 0;
    for (const auto& lane : wave.lanes)
        rows += lane.end - lane.plan->begin;
    return upper_prefill_enabled(rows);
}

void trace_verification(uint64_t wave_id, int32_t rank, const RankWave& wave) {
    const size_t device = wave.verifications.size();
    const size_t cpu = wave.drafts.size() - device;
    const size_t ordinary = wave.lanes.size() - wave.drafts.size();
    std::cerr << ("DeepSeek-V4.1-Flash verifier wave=" + std::to_string(wave_id) + " rank=" +
                  std::to_string(rank) + " device_verify_lanes=" + std::to_string(device) +
                  " cpu_verify_lanes=" + std::to_string(cpu) +
                  " ordinary_lanes=" + std::to_string(ordinary) +
                  " device_ordinary_lanes=" + std::to_string(wave.samples.size()) +
                  " host_logit_rows=" + std::to_string(wave.host_score_rows) + '\n');
}

void report_memory(const Runtime& runtime, int rank, const char* phase, size_t rows,
                   const SglangModelDepOptionsV1& options, const AttentionMemory& attention) {
    const auto [capacity, free] = device_memory(runtime.devices[rank]);
    const size_t cache = size_t{SGLANG_MODEL_DEP_PAGE_BYTES} * options.page_capacity;
    std::cerr << ("DeepSeek-V4.1-Flash rank=" + std::to_string(rank) + " phase=" + phase +
                  " target_rows=" + std::to_string(rows) +
                  " max_rows=" + std::to_string(options.max_target_rows) + " max_lanes=" +
                  std::to_string(options.max_lanes) + " cache_bytes=" + std::to_string(cache) +
                  " global_index_pages_bytes=" + std::to_string(attention.global_index_pages) +
                  " swa_ring_bytes=" + std::to_string(attention.swa_ring) +
                  " swa_chunk_bytes=" + std::to_string(attention.swa_chunk) +
                  " swa_staged_bytes=" + std::to_string(attention.swa_staged) +
                  " hbm_used_bytes=" + std::to_string(capacity - free) +
                  " hbm_free_bytes=" + std::to_string(free) + '\n');
}

std::array<size_t, dep_ranks> free_graph_memory(const Runtime& runtime) {
    std::array<size_t, dep_ranks> free{};
    for (int rank = 0; rank < dep_ranks; ++rank)
        free[rank] = device_memory(runtime.devices[rank]).free;
    return free;
}

SglangModelDepOptionsV1 validate_options(const Runtime& runtime,
                                         const SglangModelDepOptionsV1& options) {
    if (options.page_tokens != SGLANG_MODEL_DEP_PAGE_TOKENS || options.page_capacity < 0 ||
        options.page_capacity > SGLANG_MODEL_DEP_MAX_PAGES || options.max_lanes < 1 ||
        options.max_lanes > lane_limit || options.max_target_rows < 1 ||
        options.max_target_rows > row_limit ||
        (options.mtp_steps != 0 && options.mtp_steps != draft_block_size) ||
        options.mtp_steps > runtime.settings.draft_steps ||
        (options.cuda_graphs != 0 && options.cuda_graphs != 1))
        throw std::invalid_argument("Invalid DeepSeek DEP model session options");
    return options;
}

void validate_lane(const SglangModelDepLanePlanV1& plan, const Request& request,
                   const SglangModelDepOptionsV1& options) {
    const auto prompt = static_cast<int32_t>(request.prompt.size());
    const auto generated = static_cast<int32_t>(request.generated.size());
    if (plan.begin != request.committed || plan.end <= plan.begin || plan.end > max_positions ||
        plan.prefix_hit != request.prefix_hit || plan.replay_begin != request.replay_begin ||
        plan.page_count <
            static_cast<size_t>((plan.end + options.page_tokens - 1) / options.page_tokens))
        throw std::invalid_argument("Invalid DeepSeek committed positions or page leases");
    if (plan.phase == SGLANG_MODEL_DEP_PREFILL && plan.end <= prompt && generated == 0)
        return;
    if (plan.phase == SGLANG_MODEL_DEP_DECODE && generated > 0 && request.remaining() > 0 &&
        plan.begin == prompt + generated - 1 && plan.end - plan.begin <= verifier_rows)
        return;
    throw std::invalid_argument("Invalid DeepSeek lane phase or anchor position");
}

std::span<const float> score_row(std::span<const float> logits, size_t row) {
    return logits.subspan(row * vocabulary, vocabulary);
}

int deliver_output(const WaveLane& lane, const Output& result, int rank,
                   SglangModelDepStepSinkV1 sink, void* context) {
    std::array<const SglangModelTokenLogprobsV1*, verifier_rows> scores{};
    for (size_t i = 0; i < result.scores.size(); ++i)
        scores[i] = &result.scores[i]->value;
    const SglangModelTokenLogprobsV1* empty_prompt_score = nullptr;
    const auto* prompt_scores = result.prompt_scored ? &empty_prompt_score : nullptr;
    if (!result.prompt_scores.empty())
        prompt_scores = result.prompt_scores.data();
    const SglangModelStepV1 output{
        .token = result.tokens.empty() ? -1 : result.tokens.front(),
        .finish_reason = result.finish,
        .decode = static_cast<int32_t>(result.decode),
        .mtp_drafted_tokens = result.drafted,
        .mtp_accepted_tokens = result.accepted,
        .mtp_replayed_rows = 0,
        .mtp_boundary = 0,
        .extra_tokens = result.tokens.size() > 1 ? SglangModelTokensV1{result.tokens.data() + 1,
                                                                       result.tokens.size() - 1,}
                                                 : SglangModelTokensV1{},
        .sampling_failed = static_cast<int32_t>(result.sampling_failed),
        .constraint_failed = static_cast<int32_t>(result.constraint_failed),
        .mtp_verified_rows = result.drafted == 0 ? 0 : result.drafted + 1,
        .generated_logprobs = scores.front(),
        .extra_generated_logprobs = scores.data() + 1,
        .prompt_logprobs = prompt_scores,
        .prompt_logprob_count = result.prompt_scores.size(),
        .label_logprobs = result.labels.data(),
        .label_logprob_count = result.labels.size(),
    };
    const SglangModelDepStepV1 step{
        result.committed,
        result.drafted,
        result.present ? &output : nullptr,
    };
    return sink(context, rank, lane.plan->lane, &step);
}

}

namespace {

TargetModel make_target(const Runtime& runtime, const SglangModelDepOptionsV1& options,
                        SglangDepGroupV1* group, const DevicePools& pools) {
    const DevicePoolScope scope(pools);
    return {runtime.checkpoint,
            runtime.tokenizer,
            runtime.operators,
            runtime.dep,
            group,
            options.max_lanes,
            options.page_tokens,
            1,
            options.max_target_rows,
            options.mtp_steps != 0};
}

}

Group::Group(const Runtime& runtime) : runtime_(runtime) {
    SglangErrorV1 error{};
    if (runtime_.dep.create(runtime_.dep_context, runtime_.devices.data(), &group_, &error) != 0)
        throw std::runtime_error(error.message);
}

Group::~Group() {
    SglangErrorV1 error{};
    static_cast<void>(runtime_.dep.destroy(runtime_.dep_context, group_, &error));
}

SglangDepGroupV1* Group::get() const noexcept {
    return group_;
}

void Group::quiesce() const {
    SglangErrorV1 error{};
    if (runtime_.dep.quiesce(group_, &error) != 0)
        throw std::runtime_error(error.message);
}

Session::Session(Runtime& runtime, const SglangModelDepOptionsV1& options)
    : runtime_(runtime), options_(validate_options(runtime, options)), group_(runtime),
      pools_(runtime.execution, runtime.devices, runtime.settings.utilization),
      model_(make_target(runtime, options_, group_.get(), pools_)), seed_(std::random_device{}()),
      bytes_(0) {
    for (auto& rank : requests_)
        rank.resize(options_.max_lanes);
    plan_cache();
    for (int rank = 0; rank < dep_ranks; ++rank)
        report_memory(runtime_, rank, "ready", 0, options_, model_.attention_memory(rank));
}

void Session::plan_cache() {
    const DevicePoolScope scope(pools_);
    model_.reserve_workspace(options_.max_target_rows);
    model_.prepare_transport();
    const int32_t graph_rows =
        std::min(options_.max_target_rows, options_.max_lanes * (options_.mtp_steps + 1));
    model_.prepare_decode_graphs(graph_rows, options_.cuda_graphs != 0, options_.mtp_steps != 0);
    if (options_.cuda_graphs != 0) {
        for (auto* draft : model_.draft()) {
            if (draft != nullptr)
                draft->prepare_graphs();
        }
    }
    model_.synchronize();

    const int32_t requested = options_.page_capacity;
    const size_t page_bytes = SGLANG_MODEL_DEP_PAGE_BYTES;
    const size_t workspace = workspace_backing_bytes(
        model_.workspace_reserve({options_.max_target_rows, options_.max_lanes}));
    size_t safe_pages = SGLANG_MODEL_DEP_MAX_PAGES;
    std::array<size_t, dep_ranks> rank_pages{};
    for (int rank = 0; rank < dep_ranks; ++rank) {
        const auto memory = device_memory(runtime_.devices[rank]);
        const size_t ceiling = allocation_ceiling(memory.capacity, runtime_.settings.utilization);
        const size_t fixed = memory.capacity - memory.free - page_bytes;
        const size_t room = ceiling - std::min(ceiling, fixed);
        rank_pages[rank] = (room - std::min(room, workspace)) / page_bytes;
        safe_pages = std::min(rank_pages[rank], safe_pages);
    }
    if (safe_pages == 0 || static_cast<size_t>(requested) > safe_pages) {
        throw std::invalid_argument("DeepSeek GPU memory budget allows " +
                                    std::to_string(safe_pages) + " DEP pages per rank, requested " +
                                    std::to_string(requested));
    }
    options_.page_capacity = requested == 0 ? static_cast<int32_t>(safe_pages) : requested;
    fit_cache_pages(workspace, requested == 0);
    pools_.commit(workspace, model_.streams());
    report_cache_plan(requested, rank_pages, workspace);
    bytes_.store(model_.device_bytes());
}

void Session::report_cache_plan(int32_t requested, const std::array<size_t, dep_ranks>& rank_pages,
                                size_t workspace) const {
    const size_t page_bytes = SGLANG_MODEL_DEP_PAGE_BYTES;
    const auto drafts = model_.draft();
    for (int rank = 0; rank < dep_ranks; ++rank) {
        const auto memory = device_memory(runtime_.devices[rank]);
        const size_t budget = memory_budget(memory.capacity, runtime_.settings.utilization);
        const size_t ceiling = allocation_ceiling(memory.capacity, runtime_.settings.utilization);
        const auto attention = model_.attention_memory(rank);
        const size_t cache = attention.global_index_pages;
        const size_t used = memory.capacity - memory.free;
        if (cache != static_cast<size_t>(options_.page_capacity) * page_bytes || used > ceiling)
            throw std::runtime_error("DeepSeek DEP page allocation exceeds the GPU memory budget");
        const size_t draft = drafts[rank] == nullptr ? 0 : drafts[rank]->window_bytes();
        std::cerr << ("DeepSeek-V4.1-Flash rank=" + std::to_string(rank) +
                      " phase=cache-plan requested_pages=" + std::to_string(requested) +
                      " page_capacity=" + std::to_string(options_.page_capacity) +
                      " safe_pages=" + std::to_string(rank_pages[rank]) +
                      " page_bytes=" + std::to_string(page_bytes) +
                      " hbm_capacity_bytes=" + std::to_string(memory.capacity) +
                      " hbm_budget_bytes=" + std::to_string(budget) +
                      " allocation_ceiling_bytes=" + std::to_string(ceiling) +
                      " ceiling_residual_bytes=" + std::to_string(ceiling - used) +
                      " fixed_bytes=" + std::to_string(used - cache - workspace) +
                      " workspace_reserve_bytes=" + std::to_string(workspace) +
                      " driver_headroom_bytes=" + std::to_string(driver_headroom) +
                      " cache_bytes=" + std::to_string(cache) +
                      " swa_ring_bytes=" + std::to_string(attention.swa_ring) +
                      " media_root_bytes=" + std::to_string(attention.media_roots) +
                      " draft_window_bytes=" + std::to_string(draft) +
                      " hbm_free_bytes=" + std::to_string(memory.free) + '\n');
    }
}

void Session::fit_cache_pages(size_t workspace, bool automatic) {
    const size_t page_bytes = SGLANG_MODEL_DEP_PAGE_BYTES;
    for (;;) {
        if (options_.cuda_graphs != 0)
            model_.prepare_decode_graphs(0);
        model_.allocate_pages(options_.page_capacity);
        if (options_.cuda_graphs != 0)
            prepare_graphs();

        size_t excess = 0;
        for (int rank = 0; rank < dep_ranks; ++rank) {
            const auto memory = device_memory(runtime_.devices[rank]);
            const auto ceiling = allocation_ceiling(memory.capacity, runtime_.settings.utilization);
            const auto used = memory.capacity - memory.free + workspace;
            excess = std::max(excess, used - std::min(ceiling, used));
        }
        if (excess == 0)
            return;
        const size_t reduce = (excess + page_bytes - 1) / page_bytes;
        if (!automatic || reduce >= static_cast<size_t>(options_.page_capacity))
            throw std::invalid_argument("DeepSeek DEP pages exceed the GPU memory budget");
        options_.page_capacity -= static_cast<int32_t>(reduce);
    }
}

void Session::prepare_graphs() {
    const auto free_before = free_graph_memory(runtime_);
    const size_t bytes_before = model_.device_bytes();
    const auto start = std::chrono::steady_clock::now();
    const int32_t rows =
        std::min(options_.max_target_rows, options_.max_lanes * (options_.mtp_steps + 1));
    const auto runs = model_.prepare_decode_graphs(rows, true, options_.mtp_steps != 0);
    const auto drafts = model_.draft();
    for (auto* draft : drafts) {
        if (draft != nullptr)
            draft->prepare_graphs();
    }
    model_.synchronize();
    const auto free_after = free_graph_memory(runtime_);
    const size_t bytes_after = model_.device_bytes();
    bytes_.store(bytes_after);
    const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                             std::chrono::steady_clock::now() - start)
                             .count();
    std::cerr << ("DeepSeek-V4.1-Flash graph ready max_rows=" + std::to_string(rows) +
                  " capture_us=" + std::to_string(elapsed) +
                  " device_bytes_before=" + std::to_string(bytes_before) +
                  " device_bytes_after=" + std::to_string(bytes_after) + '\n');
    for (int rank = 0; rank < dep_ranks; ++rank) {
        const auto stats =
            drafts[rank] != nullptr ? drafts[rank]->graph_stats() : DraftGraphStats{};
        std::cerr << ("DeepSeek-V4.1-Flash graph memory rank=" + std::to_string(rank) +
                      " hbm_free_before=" + std::to_string(free_before[rank]) +
                      " hbm_free_after=" + std::to_string(free_after[rank]) +
                      " target_captures=" + std::to_string(runs[rank].captured_segments) +
                      " target_resident=" + std::to_string(runs[rank].resident_segments) +
                      " draft_captures=" + std::to_string(stats.proposal_captures) +
                      " verification_captures=" + std::to_string(stats.verification_captures) +
                      '\n');
    }
}

Session::~Session() {
    try {
        quiesce();
    } catch (const std::exception& error) {
        pools_.quarantine();
        std::cerr << (std::string("DeepSeek-V4.1-Flash shutdown: ") + error.what() + '\n');
    }
}

void Session::admit(int32_t rank, int32_t lane, const SglangModelRequestV1& request, int32_t hit,
                    int32_t replay, const SglangModelDepMediaReplayV1* media) {
    if (rank < 0 || rank >= dep_ranks || lane < 0 || lane >= options_.max_lanes)
        throw std::invalid_argument("Invalid DeepSeek rank or lane");
    if (!available())
        throw std::runtime_error("DeepSeek execution session failed");
    if (request.model_instance != &runtime_ || requests_[rank][lane])
        throw std::invalid_argument("DeepSeek lane is already in use or belongs to another model");
    const auto seed = request.options.has_seed != 0 ? static_cast<uint64_t>(request.options.seed)
                                                    : seed_ + ++admissions_;
    Request admitted(request, ReplayPrefix{hit, replay}, seed);
    admitted.images = request_images(request.model_instance, request.media, admitted.prompt);
    if (media != nullptr) {
        if (admitted.images.empty() || media->restore_slot >= SGLANG_MODEL_DEP_MEDIA_ROOTS)
            throw std::invalid_argument("Invalid DeepSeek media replay root");
        const auto prompt_size = static_cast<int>(admitted.prompt.size());
        for (const auto& capture : media->capture) {
            if (capture.slot >= SGLANG_MODEL_DEP_MEDIA_ROOTS ||
                (capture.slot >= 0 &&
                 (capture.replay_begin < replay || capture.replay_begin >= prompt_size)))
                throw std::invalid_argument("Invalid DeepSeek media replay capture");
        }
        if (media->restore_slot >= 0)
            model_.restore_media_root(rank, lane, media->restore_slot, replay, hit);
        media_[rank][lane] = *media;
    } else {
        media_[rank][lane] = {-1, {{-1, 0}, {-1, 0}}};
    }
    auto* draft = model_.draft()[rank];
    if (draft != nullptr)
        draft->reset(lane);
    requests_[rank][lane].emplace(std::move(admitted));
}

void Session::cancel(int32_t rank, int32_t lane) {
    if (rank < 0 || rank >= dep_ranks || lane < 0 || lane >= options_.max_lanes)
        throw std::invalid_argument("Invalid DeepSeek rank or lane");
    auto& entry = requests_[rank][lane];
    size_t image_bytes = 0;
    if (entry && available()) {
        for (const auto& image : entry->images)
            image_bytes += image.embedding.size();
    }
    entry.reset();
    if (image_bytes != 0)
        bytes_.fetch_sub(image_bytes);
}

void Session::prepare_rank(RankWave& wave, const SglangModelDepRankPlanV1& plan,
                           DraftModel* draft) {
    const std::span lanes(plan.lanes, plan.lane_count);
    std::array<bool, lane_limit> occupied{};
    wave.lanes.clear();
    wave.drafts.clear();
    wave.proposals.clear();
    int32_t total = 0;
    for (const auto& lane : lanes) {
        if (lane.lane < 0 || lane.lane >= options_.max_lanes || occupied[lane.lane])
            throw std::invalid_argument("Invalid or duplicate DeepSeek wave lane");
        auto& entry = requests_[plan.rank][lane.lane];
        if (!entry)
            throw std::invalid_argument("DeepSeek wave lane has no admitted request");
        occupied[lane.lane] = true;
        auto& request = *entry;
        validate_lane(lane, request, options_);
        WaveLane assigned{&lane, &request, total, lane.end, {}, {}, {}};
        assigned.media = &media_[plan.rank][lane.lane];
        if (lane.phase == SGLANG_MODEL_DEP_DECODE) {
            if (draft != nullptr && request.allows_draft() &&
                lane.end - lane.begin == verifier_rows && draft->ready(lane.lane, lane.begin)) {
                assigned.proposal = wave.drafts.size();
                wave.drafts.push_back({
                    lane.lane,
                    request.token_at(lane.begin),
                    lane.begin,
                    request.options.temperature,
                    request.random,
                    allows_device_verification(request),
                });
            } else {
                assigned.end = lane.begin + 1;
            }
        }
        total += assigned.end - lane.begin;
        if (total > options_.max_target_rows)
            throw std::invalid_argument("DeepSeek target wave exceeds the rank row budget");
        wave.lanes.push_back(assigned);
    }
}

void Session::build_rows(RankWave& wave, bool allow_trim) {
    wave.attention.clear();
    wave.tokens.clear();
    wave.history.clear();
    wave.images.clear();
    for (const auto& lane : wave.lanes) {
        const auto& plan = *lane.plan;
        auto& request = *lane.request;
        const auto first = plan.begin;
        const auto* draft = lane.proposal ? &wave.proposals[*lane.proposal] : nullptr;
        const auto token = [&](int position) {
            return draft && position > first ? draft->tokens[position - first - 1]
                                             : request.token_at(position);
        };
        wave.attention.push_back({
            plan.lane,
            first,
            lane.end,
            plan.prefix_hit,
            lane.media->restore_slot < 0 ? plan.replay_begin
                                         : TargetAttention::media_floor(plan.replay_begin),
            {plan.pages, plan.page_count},
            plan.phase == SGLANG_MODEL_DEP_PREFILL ? lane.end : first + 1,
            plan.phase == SGLANG_MODEL_DEP_PREFILL,
            allow_trim && allows_upper_prefill(request),
            plan.phase == SGLANG_MODEL_DEP_PREFILL
                ? std::span<const SglangModelDepMediaCaptureV1>{lane.media->capture}
                : std::span<const SglangModelDepMediaCaptureV1>{},
        });
        if (plan.phase == SGLANG_MODEL_DEP_PREFILL)
            append_image_slices(wave, lane);
        for (auto position = first; position < lane.end; ++position) {
            const int32_t current = token(position);
            wave.tokens.push_back(current);
            std::array history{
                current,
                token(position - 1),
                token(position - 2),
                token(position - 3),
            };
            mask_image_history(request, position, history);
            wave.history.push_back(history);
        }
    }
}

void Session::score_prompt(int32_t rank, const WaveLane& lane) {
    auto& request = *lane.request;
    if (request.options.score_prompt == 0)
        return;
    const int32_t begin = lane.plan->begin;
    const int32_t last = std::min(lane.end, static_cast<int32_t>(request.prompt.size()) - 1);
    std::array<int32_t, target_prompt_score_rows> indices{};
    for (int32_t position = std::max(begin, request.options.prompt_logprob_start);
         position < last;) {
        const int32_t count = std::min(last - position, target_prompt_score_rows);
        std::iota(indices.begin(), indices.begin() + count, lane.start_row + position - begin);
        const auto logits = model_.logits(rank, {indices.data(), static_cast<size_t>(count)});
        for (int i = 0; i < count; ++i)
            request.score_prompt(position + i + 1, score_row(logits, i));
        position += count;
    }
}

void RankWave::begin_scores() {
    score_indices.clear();
    host_ranges.clear();
    verifications.clear();
    samples.clear();
    host_score_rows = 0;
}

void RankWave::route_scores(WaveLane& lane, size_t offset, bool device_sampling) {
    lane.score_count = score_indices.size() - offset;
    lane.verification.reset();
    lane.ordinary.reset();
    if (lane.proposal && drafts[*lane.proposal].device_verify) {
        lane.verification = verifications.size();
        verifications.push_back(
            {static_cast<int32_t>(*lane.proposal), static_cast<int32_t>(offset)});
        return;
    }
    const auto& request = *lane.request;
    const auto& options = request.options;
    if (device_sampling && lane.score_count == 1 && !lane.proposal && !request.constraint &&
        !request.has_penalties() && request.biases.empty() && request.labels.empty() &&
        request.generated.size() >= static_cast<size_t>(options.min_new_tokens) &&
        options.generated_top_logprobs == -1 &&
        (options.temperature == 0 || allows_device_verification(request))) {
        const bool greedy = options.temperature == 0;
        auto random = request.random;
        lane.ordinary = samples.size();
        samples.push_back({greedy ? 0.0 : random.uniform(), static_cast<int32_t>(offset), greedy});
        return;
    }
    lane.host_score_offset = host_score_rows;
    host_score_rows += lane.score_count;
    if (lane.score_count == 0)
        return;
    if (!host_ranges.empty() && host_ranges.back().offset + host_ranges.back().count == offset)
        host_ranges.back().count += lane.score_count;
    else
        host_ranges.push_back({offset, lane.score_count});
}

void Session::launch_scores(uint64_t wave_id, int32_t rank, RankWave& wave, DraftModel* draft,
                            bool graph_eligible) {
    wave.begin_scores();
    auto& indices = wave.score_indices;
    for (auto& lane : wave.lanes) {
        const auto& plan = *lane.plan;
        const auto& request = *lane.request;
        const size_t offset = indices.size();
        if (plan.phase == SGLANG_MODEL_DEP_DECODE) {
            for (int32_t row = lane.start_row; row < lane.start_row + lane.end - plan.begin; ++row)
                indices.push_back(row);
        } else {
            score_prompt(rank, lane);
            if (static_cast<size_t>(lane.end) == request.prompt.size() &&
                (request.remaining() != 0 || !request.labels.empty()))
                indices.push_back(lane.start_row + lane.end - plan.begin - 1);
        }
        wave.route_scores(lane, offset, !runtime_.settings.force_host_sampling);
    }
    auto* const logits = model_.launch_logits(rank, indices, wave.host_ranges, wave.samples,
                                              !wave.verifications.empty());
    if (!wave.verifications.empty())
        draft->launch_verification(logits, wave.verifications, graph_eligible);
    if (runtime_.settings.trace_batches)
        trace_verification(wave_id, rank, wave);
}

void Session::collect_output(Output& output, Request& request, int32_t token,
                             std::span<const float> logits) {
    if (token < 0) {
        output.constraint_failed = static_cast<bool>(request.constraint);
        output.sampling_failed = !output.constraint_failed;
        output.finish = SGLANG_MODEL_FINISH_ABORTED;
        return;
    }
    output.tokens.push_back(token);
    if (request.options.generated_top_logprobs >= 0)
        output.scores.push_back(
            logprob(logits, {token, static_cast<size_t>(request.options.generated_top_logprobs)}));
    output.finish = request.append(token);
}

Output Session::prefill(const WaveLane& lane, std::span<const float> logits,
                        std::optional<int32_t> sampled) {
    auto& request = *lane.request;
    Output output;
    output.committed = lane.end;
    if (static_cast<size_t>(lane.end) != request.prompt.size())
        return output;
    output.present = true;
    output.prompt_scored = request.options.score_prompt != 0;
    for (const auto& score : request.prompt_scores)
        output.prompt_scores.push_back(&score->value);
    if (request.remaining() == 0 && request.labels.empty()) {
        output.finish = SGLANG_MODEL_FINISH_LENGTH;
        return output;
    }
    if (!request.labels.empty()) {
        output.labels = label_logprobs(logits, request.labels);
        output.finish = SGLANG_MODEL_FINISH_LENGTH;
    } else {
        collect_output(output, request, sampled ? *sampled : sampler_.sample(request, logits),
                       logits);
    }
    return output;
}

DraftCommit Session::verify_on_host(size_t proposal, Request& request, DraftModel& draft,
                                    std::span<const float> logits) {
    if (request.options.temperature == 0)
        return draft.verify(proposal, logits, request.random);
    target_probabilities_.resize(size_t{verifier_rows} * vocabulary);
    const std::span probabilities(target_probabilities_);
    for (size_t i = 0; i < verifier_rows; ++i) {
        if (!sampler_.distribution(request, score_row(logits, i),
                                   probabilities.subspan(i * vocabulary, vocabulary)))
            return {0, -1};
    }
    return draft.verify(proposal, probabilities, request.random);
}

Output Session::decode(const WaveLane& lane, const RankWave& wave, DraftModel* draft,
                       std::span<const float> logits,
                       std::span<const DraftVerificationResult> results,
                       std::optional<int32_t> sampled) {
    auto& request = *lane.request;
    Output output;
    output.committed = lane.plan->begin + 1;
    output.decode = true;
    output.present = true;
    if (!lane.proposal) {
        collect_output(output, request, sampled ? *sampled : sampler_.sample(request, logits),
                       logits);
        return output;
    }
    const auto proposal = *lane.proposal;
    request.random = wave.proposals[proposal].random;
    output.drafted = draft_block_size;
    DraftCommit verified{};
    if (lane.verification) {
        const auto& result = results[*lane.verification];
        if (result.commit.next_token >= 0)
            request.random = result.random;
        verified = result.commit;
    } else {
        verified = verify_on_host(proposal, request, *draft, logits);
    }
    if (verified.next_token < 0) {
        collect_output(output, request, -1, {});
        return output;
    }
    const auto& candidates = wave.proposals[proposal].tokens;
    for (int i = 0; i < verified.accepted; ++i) {
        collect_output(output, request, candidates[i],
                       lane.verification ? std::span<const float>{} : score_row(logits, i));
        ++output.accepted;
        ++output.committed;
        if (output.finish != SGLANG_MODEL_FINISH_NONE)
            return output;
    }
    collect_output(output, request, verified.next_token,
                   lane.verification ? std::span<const float>{}
                                     : score_row(logits, verified.accepted));
    return output;
}

void Session::commit(int32_t rank, const RankWave& wave, std::span<const Output> outputs) {
    std::array<int32_t, lane_limit> ends{};
    std::array<TargetContext, lane_limit> contexts{};
    for (size_t i = 0; i < wave.lanes.size(); ++i) {
        const auto& lane = wave.lanes[i];
        const auto first = lane.plan->begin;
        ends[i] = outputs[i].committed;
        contexts[i] = {lane.plan->lane, first, lane.start_row, ends[i] - first};
        lane.request->committed = ends[i];
    }
    model_.commit(rank, {ends.data(), outputs.size()}, {contexts.data(), outputs.size()});
}

int32_t Session::consume_sample(int32_t rank, int32_t token, const OrdinarySample& sample,
                                Request& request) {
    const auto logits = token == ordinary_sample_host
                            ? model_.read_sample_logits(rank, sample.score_offset)
                            : std::span<const float>{};
    return finish_ordinary_sample(sampler_, request, sample, token, logits);
}

std::vector<Output> Session::consume_rank(int32_t rank, const RankWave& wave, DraftModel* draft) {
    const auto scores = model_.read_logits(rank);
    const auto samples = model_.read_samples(rank);
    const auto verifications = wave.verifications.empty()
                                   ? std::span<const DraftVerificationResult>{}
                                   : draft->verification_results();
    std::vector<Output> outputs;
    outputs.reserve(wave.lanes.size());
    for (const auto& lane : wave.lanes) {
        std::span<const float> logits;
        std::optional<int32_t> sampled;
        if (lane.ordinary) {
            const auto index = *lane.ordinary;
            sampled = consume_sample(rank, samples[index], wave.samples[index], *lane.request);
        } else if (!lane.verification) {
            logits =
                scores.subspan(lane.host_score_offset * vocabulary, lane.score_count * vocabulary);
        }
        outputs.push_back(lane.plan->phase == SGLANG_MODEL_DEP_DECODE
                              ? decode(lane, wave, draft, logits, verifications, sampled)
                              : prefill(lane, logits, sampled));
    }
    commit(rank, wave, outputs);
    return outputs;
}

void Session::finish_wave() {
    model_.synchronize();
    size_t bytes = model_.device_bytes();
    for (int rank = 0; rank < dep_ranks; ++rank) {
        for (auto& entry : requests_[rank]) {
            if (!entry)
                continue;
            auto& request = *entry;
            for (auto& image : request.images) {
                if (request.committed >= image.offset + image.input->rows)
                    image.embedding = DeviceBuffer{};
                bytes += image.embedding.size();
            }
        }
        const size_t rows = waves_[rank].tokens.size();
        if (!first_wave_reported_[rank] && rows != 0) {
            report_memory(runtime_, rank, "first-wave", rows, options_,
                          model_.attention_memory(rank));
            first_wave_reported_[rank] = true;
        }
        if (!full_width_reported_[rank] && rows == static_cast<size_t>(options_.max_target_rows)) {
            report_memory(runtime_, rank, "full-width", rows, options_,
                          model_.attention_memory(rank));
            full_width_reported_[rank] = true;
        }
    }
    bytes_.store(bytes);
}

void Session::trace_graphs(uint64_t wave_id, bool eligible,
                           const std::array<TargetGraphRun, dep_ranks>& runs,
                           const std::array<DraftModel*, dep_ranks>& drafts,
                           const std::array<std::vector<Output>, dep_ranks>& results) {
    const bool replayed =
        std::ranges::any_of(runs, [](const auto& run) { return run.replayed_segments != 0; });
    const bool retained_eager =
        std::ranges::any_of(runs, [](const auto& run) { return run.retained_eager_layers != 0; });
    if (!runtime_.settings.trace_batches && (!replayed || graph_replay_reported_) &&
        (!retained_eager || retained_eager_reported_))
        return;
    graph_replay_reported_ |= replayed;
    retained_eager_reported_ |= retained_eager;
    for (int rank = 0; rank < dep_ranks; ++rank) {
        const auto& wave = waves_[rank];
        const auto& run = runs[rank];
        const auto stats =
            drafts[rank] != nullptr ? drafts[rank]->graph_stats() : DraftGraphStats{};
        uint32_t active_mask = 0;
        int32_t accepted = 0;
        for (const auto& lane : wave.lanes)
            active_mask |= 1U << static_cast<uint32_t>(lane.plan->lane);
        for (const auto& output : results[rank])
            accepted += output.accepted;
        const auto rows = wave.tokens.size();
        const bool proposed = eligible && !wave.drafts.empty();
        const auto padded = run.bucket_rows > rows ? run.bucket_rows - rows : 0;
        std::cerr << ("DeepSeek-V4.1-Flash graph wave=" + std::to_string(wave_id) +
                      " rank=" + std::to_string(rank) +
                      " eligible=" + std::to_string(static_cast<int>(eligible)) + " actual_rows=" +
                      std::to_string(rows) + " active_mask=" + std::to_string(active_mask) +
                      " accepted=" + std::to_string(accepted) +
                      " target_bucket_rows=" + std::to_string(run.bucket_rows) +
                      " target_padding_rows=" + std::to_string(padded) +
                      " target_replayed_layers=" + std::to_string(run.replayed_layers) +
                      " target_retained_layers=" + std::to_string(run.retained_replayed_layers) +
                      " target_retained_eager_layers=" + std::to_string(run.retained_eager_layers) +
                      " target_replayed_segments=" + std::to_string(run.replayed_segments) +
                      " target_captured_segments=" + std::to_string(run.captured_segments) +
                      " target_resident_segments=" + std::to_string(run.resident_segments) +
                      " draft_bucket=" + std::to_string(proposed ? stats.proposal_bucket : 0) +
                      " draft_segments=" + std::to_string(proposed ? stats.proposal_segments : 0) +
                      " draft_replays_total=" + std::to_string(stats.proposal_replays) +
                      " verification_bucket=" +
                      std::to_string(wave.verifications.empty() ? 0 : stats.verification_bucket) +
                      " verification_replays_total=" + std::to_string(stats.verification_replays) +
                      '\n');
    }
}

int Session::advance(uint64_t wave_id, std::span<const SglangModelDepRankPlanV1> plans,
                     SglangModelDepStepSinkV1 sink, void* context, SglangErrorV1* error) {
    if (!available())
        throw std::runtime_error("DeepSeek execution session failed");
    if (plans.size() != dep_ranks)
        throw std::invalid_argument("DeepSeek wave requires four rank plans");
    const auto drafts = model_.draft();
    std::array<std::span<const DraftRequest>, dep_ranks> draft_requests{};
    bool propose = false;
    bool pure_decode = options_.cuda_graphs != 0;
    bool has_rows = false;
    for (int rank = 0; rank < dep_ranks; ++rank) {
        if (plans[rank].rank != rank)
            throw std::invalid_argument("DeepSeek wave rank plans must be in rank order");
        prepare_rank(waves_[rank], plans[rank], drafts[rank]);
        draft_requests[rank] = waves_[rank].drafts;
        propose |= !draft_requests[rank].empty();
        has_rows |= !waves_[rank].lanes.empty();
        pure_decode &= std::ranges::all_of(waves_[rank].lanes, [](const auto& lane) {
            return lane.plan->phase == SGLANG_MODEL_DEP_DECODE;
        });
    }
    const bool graph_eligible = pure_decode && has_rows;
    try {
        const DevicePoolScope scope(pools_);
        if (propose) {
            auto proposals = DraftModel::propose_wave(runtime_.dep, group_.get(), drafts,
                                                      draft_requests, graph_eligible);
            for (int rank = 0; rank < dep_ranks; ++rank)
                waves_[rank].proposals = std::move(proposals[rank]);
        }
        const bool allow_trim = std::ranges::any_of(waves_, rank_enables_upper_prefill);
        std::array<TargetRankBatch, dep_ranks> batches{};
        for (int rank = 0; rank < dep_ranks; ++rank) {
            auto& wave = waves_[rank];
            build_rows(wave, allow_trim);
            const bool full_verification = std::ranges::all_of(wave.lanes, [](const auto& lane) {
                return lane.proposal.has_value() && lane.end - lane.plan->begin == verifier_rows;
            });
            batches[rank] = {
                wave.attention, wave.tokens, wave.history, wave.images, full_verification,
            };
        }
        const auto graph_runs = model_.forward(batches, graph_eligible);
        for (int rank = 0; rank < dep_ranks; ++rank)
            launch_scores(wave_id, rank, waves_[rank], drafts[rank], graph_eligible);
        std::array<std::vector<Output>, dep_ranks> results;
        for (int rank = 0; rank < dep_ranks; ++rank)
            results[rank] = consume_rank(rank, waves_[rank], drafts[rank]);
        finish_wave();
        trace_graphs(wave_id, graph_eligible, graph_runs, drafts, results);
        for (int rank = 0; rank < dep_ranks; ++rank) {
            const auto& lanes = waves_[rank].lanes;
            for (size_t i = 0; i < lanes.size(); ++i) {
                const auto& lane = lanes[i];
                auto& output = results[rank][i];
                if (output.finish != SGLANG_MODEL_FINISH_NONE &&
                    lane.request->claim_completion != nullptr &&
                    lane.request->claim_completion(lane.request->callbacks) == 0)
                    output.finish = SGLANG_MODEL_FINISH_CANCELLED;
                if (deliver_output(lane, output, rank, sink, context) != 0)
                    throw std::runtime_error("DeepSeek wave consumer failed");
            }
        }
        return SGLANG_MODEL_OK;
    } catch (...) {
        available_.store(false);
        return exception_status(error);
    }
}

int32_t Session::page_capacity() const noexcept {
    return options_.page_capacity;
}

size_t Session::workspace_available(size_t rank) const {
    return pools_.available(rank);
}

size_t Session::device_bytes() const noexcept {
    return bytes_.load();
}

bool Session::available() const noexcept {
    return available_.load();
}

void Session::quiesce() {
    group_.quiesce();
    model_.synchronize();
}

}
