#include "sglang/core/plugin_runtime.h"
#include "sglang/generation_scheduler/testing/dep4_fixture.h"
#include "sglang/generation_scheduler_api.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace sglang::scheduler_test;
using namespace std::chrono_literals;

void require(bool condition, std::string_view message) {
    if (!condition)
        throw std::runtime_error(std::string(message));
}

using Api = SglangGenerationSchedulerV1;
using Request = std::unique_ptr<SglangSchedulerRequestV1, decltype(Api::release)>;

struct Route {
    int rank = -1;
    int max_new = 1;
    const char* salt = nullptr;
    int expected_status = SGLANG_SCHEDULER_OK;
    uint32_t flags = 0;
    bool score = false;
    bool stop = false;
    const SglangModelMediaV1* media = nullptr;
};

struct Runtime {
    explicit Runtime(
        char** paths,
        std::initializer_list<std::string> overrides = std::initializer_list<std::string>(),
        std::string_view fixture_plan = "", std::string_view startup_error = "");
    Observer& observer() const;
    SglangSchedulerDepMetricsV1 metrics() const;
    uint64_t all_ranks_active_waves() const;
    Request submit(std::span<const int32_t> prompt, Route routing);
    Request submit(int marker, Route route = Route());
    SglangSchedulerEventV1 poll(const Request& request) const;
    void cancel(const Request& request) const;
    void close();

    sglang::core::PluginRuntime runtime;
    const Api* api = nullptr;
    void* context = nullptr;
    Observer* trace = nullptr;
    int slot = 0;
};

Runtime::Runtime(char** paths, std::initializer_list<std::string> overrides,
                 std::string_view fixture_plan, std::string_view startup_error) {
    std::vector<std::string> args{"generation-scheduler-dep4-check", "--service-warm-seconds=0"};
    args.insert(args.end(), overrides.begin(), overrides.end());
    std::vector<std::string> fixture_args;
    if (!fixture_plan.empty())
        fixture_args.emplace_back(fixture_plan);
    const auto opened = runtime.apply(
        {
            {paths[1], provider_name, provider_version, std::move(fixture_args)},
            {paths[2], "generation-scheduler", "2.0.0"},
            {paths[3], "sequence-cache", "2.0.0"},
            {paths[4], "service-control", "1.0.0"},
            {paths[5], "telemetry", "1.0.0"},
        },
        std::move(args), "service-control");
    if (!startup_error.empty()) {
        require(!opened.applied && opened.error.find(startup_error) != std::string::npos,
                "expected startup failure " + std::string(startup_error) + ": " + opened.error);
        return;
    }
    require(opened.applied, opened.error);
    const auto binding = runtime.resolve(SGLANG_GENERATION_SCHEDULER_CAPABILITY, "2.0.0");
    const auto observed = runtime.resolve(observer_name, provider_version);
    if (!binding || !observed)
        throw std::runtime_error("DEP scheduler or fixture observation capability unavailable");
    api = static_cast<const Api*>(binding->api);
    context = binding->context;
    trace = static_cast<Observer*>(observed->context);
    require(api->struct_size >= sizeof(Api) && api->submit_routed != nullptr &&
                api->dep_metrics != nullptr && api->dep_metrics_with_waves != nullptr,
            "scheduler 2.0.0 did not export its DEP serving entry");
}

Observer& Runtime::observer() const {
    return *trace;
}

SglangSchedulerDepMetricsV1 Runtime::metrics() const {
    SglangSchedulerDepMetricsV1 value{};
    SglangErrorV1 error{};
    require(api->dep_metrics(context, &value, &error) == SGLANG_SCHEDULER_OK, error.message);
    return value;
}

uint64_t Runtime::all_ranks_active_waves() const {
    SglangSchedulerDepMetricsV1 value{};
    uint64_t waves = 0;
    SglangErrorV1 error{};
    require(api->dep_metrics_with_waves(context, &value, &waves, &error) == SGLANG_SCHEDULER_OK,
            error.message);
    return waves;
}

Request Runtime::submit(std::span<const int32_t> prompt, Route routing) {
    SglangModelOptionsV1 options{};
    options.max_new_tokens = routing.max_new;
    options.stop_token_id = -1;
    options.top_p = 1;
    options.repetition_penalty = 1;
    options.publish_prefix_checkpoints = 1;
    options.score_prompt = routing.score ? 1 : 0;
    options.generated_top_logprobs = routing.score ? 1 : -1;
    SglangSchedulerItemV1 item{};
    item.tokens = prompt.data();
    item.media = routing.media;
    if (item.media != nullptr)
        item.model_instance = trace;
    item.token_count = prompt.size();
    item.options = &options;
    item.expanded_tokens = prompt.size();
    if (routing.stop) {
        item.text_stop = [](void*, const int32_t* tokens, int32_t count, int32_t, size_t* match) {
            if (count != 1 || tokens[0] != 18)
                return 0;
            *match = 7;
            return 1;
        };
    }
    SglangSchedulerRouteV1 route{};
    route.data_parallel_rank = routing.rank;
    const std::string_view salt = routing.salt == nullptr ? std::string_view{} : routing.salt;
    route.cache_salt = {salt.data(), salt.size()};
    SglangSchedulerRequestV1* receipt = nullptr;
    SglangErrorV1 error{};
    const auto status =
        api->submit_routed(context, slot++, &item, 1, routing.flags, &route, &receipt, &error);
    Request result(receipt, api->release);
    require(status == routing.expected_status &&
                (receipt != nullptr) == (status == SGLANG_SCHEDULER_OK),
            "submit_routed status " + std::to_string(status) + ", expected " +
                std::to_string(routing.expected_status) + ": " + error.message);
    return result;
}

Request Runtime::submit(int marker, Route route) {
    const std::array<int32_t, 1> prompt{marker};
    return submit(prompt, route);
}

SglangSchedulerEventV1 Runtime::poll(const Request& request) const {
    SglangSchedulerEventV1 event{};
    SglangErrorV1 error{};
    require(api->poll(request.get(), 2000, &event, &error) == SGLANG_SCHEDULER_OK, error.message);
    require(event.kind != SGLANG_SCHEDULER_TIMEOUT, "scheduler request timed out");
    return event;
}

void Runtime::cancel(const Request& request) const {
    api->cancel(request.get());
}

void Runtime::close() {
    const auto closed = runtime.shutdown();
    require(closed.applied, closed.error);
}

struct Gate {
    explicit Gate(Observer& observer) : trace(&observer) {
        const std::scoped_lock lock(trace->mutex);
        trace->block_next = true;
    }

    Gate(const Gate&) = delete;
    Gate& operator=(const Gate&) = delete;
    Gate(Gate&&) = delete;
    Gate& operator=(Gate&&) = delete;

    ~Gate() {
        release();
    }

    void await() const {
        std::unique_lock lock(trace->mutex);
        wait(lock);
    }

    void advance() const {
        std::unique_lock lock(trace->mutex);
        trace->block_next = true;
        trace->blocked = false;
        trace->changed.notify_all();
        wait(lock);
    }

    void release() const {
        const std::scoped_lock lock(trace->mutex);
        trace->block_next = false;
        trace->blocked = false;
        trace->changed.notify_all();
    }

    void wait(std::unique_lock<std::mutex>& lock) const {
        require(trace->changed.wait_for(lock, 2s, [&] { return trace->blocked; }),
                "next model wave never reached the observation gate");
    }

    Observer* trace;
};

SglangSchedulerEventV1 final_output(const Runtime& runtime, const Request& request,
                                    std::size_t cached, std::size_t tokens) {
    const auto event = runtime.poll(request);
    const std::string_view reason = event.error != nullptr ? event.error->message : "";
    require(event.kind == SGLANG_SCHEDULER_OUTPUT && event.output != nullptr &&
                event.output->final != 0 && event.output->cached_prompt_tokens == cached &&
                event.output->token_count == tokens,
            "unexpected terminal output or cache accounting " + std::to_string(event.kind) + "/" +
                std::to_string(event.status) + " " + std::string(reason));
    return event;
}

void done(const Runtime& runtime, const Request& request, int status = SGLANG_SCHEDULER_OK) {
    const auto event = runtime.poll(request);
    const std::string_view reason = event.error != nullptr ? event.error->message : "";
    require(event.kind == SGLANG_SCHEDULER_DONE && event.status == status,
            "expected done status " + std::to_string(status) + ", observed " +
                std::to_string(event.kind) + "/" + std::to_string(event.status) + " " +
                std::string(reason));
}

void finish(const Runtime& runtime, const Request& request, std::size_t cached = 0,
            std::size_t tokens = 1) {
    const auto event = final_output(runtime, request, cached, tokens);
    for (const int token : std::span(event.output->tokens, event.output->token_count))
        require(token == 17, "fixture token was lost or corrupted at the scheduler boundary");
    done(runtime, request);
}

Admission admission(const Runtime& runtime, int marker) {
    auto& trace = runtime.observer();
    const std::scoped_lock lock(trace.mutex);
    const auto found = std::ranges::find(trace.admissions, marker, &Admission::marker);
    require(found != trace.admissions.end(), "provider never admitted " + std::to_string(marker));
    return *found;
}

struct Prompt {
    std::size_t length{};
    int marker{};
    int body = 11;
};

std::vector<int32_t> prompt(Prompt sample) {
    std::vector<int32_t> tokens(sample.length, sample.body);
    tokens.back() = sample.marker;
    return tokens;
}

void check_locality(Runtime& runtime, int rewind) {
    finish(runtime, runtime.submit(prompt({257, 101}), {.rank = 1, .salt = "shared"}));
    const int rank = rewind >= 256 ? 1 : -1;
    finish(runtime, runtime.submit(prompt({257, 102}), {.rank = rank, .salt = "shared"}), 256);
    const auto warm = admission(runtime, 102);
    require(warm.rank == 1 && warm.hit == 256 && warm.replay_begin == 256 - std::min(256, rewind),
            "warm route did not choose the cache owner or honor the requested rewind");
    if (rewind != 140)
        return;
    finish(runtime, runtime.submit(prompt({257, 103}), {.rank = 2, .salt = "shared"}));
    finish(runtime, runtime.submit(prompt({257, 104}), {.rank = 1, .salt = "other"}));
    finish(runtime, runtime.submit(prompt({256, 11}), {.rank = 1, .salt = "shared"}));
    for (const int marker : {103, 104, 11}) {
        const auto cold = admission(runtime, marker);
        require(cold.hit == 0 && cold.replay_begin == 0, "a forced miss reused leased rows");
    }
    const auto now = runtime.metrics();
    require(now.ranks[1].matched_rows == 256 && now.ranks[1].replay_rows == 140 &&
                now.ranks[2].matched_rows == 0,
            "rank-local cache counters did not isolate warm replay from cold work");
}

void check_replay_chunks(const Runtime& runtime) {
    auto& trace = runtime.observer();
    const std::scoped_lock lock(trace.mutex);
    std::vector<std::pair<int, int>> intervals;
    for (const auto& wave : trace.waves) {
        for (const auto& lane : wave.lanes[1]) {
            if (lane.marker == 102)
                intervals.emplace_back(lane.begin, lane.end);
        }
    }
    const std::vector<std::pair<int, int>> expected{{117, 213}, {213, 257}};
    require(intervals == expected,
            "odd replay did not preserve its fixed cursor across two chunks and one fresh row");
}

void check_chunks(Runtime& runtime) {
    const auto before = runtime.metrics();
    const auto before_all_active = runtime.all_ranks_active_waves();
    finish(runtime, runtime.submit(prompt({million, 110, 29}), {.rank = 0, .max_new = 0}), 0, 0);
    const auto after = runtime.metrics();
    const auto resident = after.ranks[0].resident_pages - before.ranks[0].resident_pages;
    require(resident == 4096 && 933232640 == static_cast<uint64_t>(after.page_bytes) * resident &&
                after.ranks[0].fresh_rows - before.ranks[0].fresh_rows == million,
            "1M prompt did not retain 4096 aligned pages with exactly 933232640 payload bytes");
    require(after.ranks[0].pinned_pages == 0 && after.ranks[0].max_target_rows_observed == 32768,
            "1M request left a live lease or exceeded the target budget");
    require(after.waves - before.waves == 32, "1M prompt did not execute exactly 32 waves");
    require(runtime.all_ranks_active_waves() == before_all_active,
            "one-rank 1M prompt counted as an all-ranks-active wave");
    for (int rank = 1; rank < ranks; ++rank)
        require(after.ranks[rank].dummy_waves - before.ranks[rank].dummy_waves == 32,
                "another rank failed to participate as idle during a 1M sample");
    auto& trace = runtime.observer();
    const std::scoped_lock lock(trace.mutex);
    for (int chunk = 0; chunk < 32; ++chunk) {
        const auto& wave = trace.waves[trace.waves.size() - 32 + chunk];
        require(wave.lanes[0].size() == 1, "1M command did not own the only active lane");
        const auto& lane = wave.lanes[0][0];
        require(lane.marker == 110 && lane.phase == SGLANG_MODEL_DEP_PREFILL &&
                    lane.begin == chunk * 32768 && lane.end == (chunk + 1) * 32768 &&
                    lane.hit == 0 && lane.pages == 4096,
                "1M prefill intervals, lease footprint, or starting cursor differ");
        for (int rank = 1; rank < ranks; ++rank)
            require(wave.lanes[rank].empty(), "1M request leaked data-plane work to another rank");
    }
}

void wait_load(const Runtime& runtime, int rank, int waiting, int active = -1) {
    const auto deadline = std::chrono::steady_clock::now() + 1500ms;
    for (;;) {
        const auto current = runtime.metrics().ranks[rank];
        if (current.waiting == waiting && (active == -1 || current.active == active))
            return;
        require(std::chrono::steady_clock::now() < deadline,
                "rank " + std::to_string(rank) + " did not reach waiting/active " +
                    std::to_string(waiting) + "/" + std::to_string(active) + ", observed " +
                    std::to_string(current.waiting) + "/" + std::to_string(current.active));
        std::this_thread::sleep_for(1ms);
    }
}

void check_load(Runtime& runtime) {
    const auto before_all_active = runtime.all_ranks_active_waves();
    std::vector<Request> tickets;
    const Gate gate(runtime.observer());
    tickets.push_back(runtime.submit(120, {.rank = 0}));
    gate.await();
    int marker = 121;
    for (int rank = 0; rank < 3; ++rank) {
        const int waiters = 3 - rank;
        for (int i = 0; i < waiters; ++i)
            tickets.push_back(runtime.submit(marker++, {.rank = rank}));
        wait_load(runtime, rank, waiters);
    }
    tickets.push_back(runtime.submit(127));
    wait_load(runtime, 3, 1, 0);
    gate.release();
    for (const auto& ticket : tickets)
        finish(runtime, ticket);
    require(admission(runtime, 127).rank == 3, "cold route ignored distinct rank loads");
    require(runtime.all_ranks_active_waves() - before_all_active == 1,
            "gated submissions did not count exactly one all-ranks-active wave");
}

void check_admission(Runtime& runtime) {
    std::vector<Request> tickets;
    const auto before = runtime.metrics();
    Request blocker(nullptr, runtime.api->release);
    const Gate gate(runtime.observer());
    blocker = runtime.submit(prompt({65536, 200, 37}), {.rank = 0});
    gate.await();
    for (int i = 0; i < 25; ++i) {
        tickets.push_back(runtime.submit(201 + i, {.rank = 0}));
        wait_load(runtime, 0, i + 1, 1);
    }
    runtime.cancel(tickets[23]);
    runtime.cancel(blocker);
    gate.release();
    done(runtime, tickets[23], SGLANG_SCHEDULER_CANCELLED);
    done(runtime, blocker, SGLANG_SCHEDULER_CANCELLED);
    for (int i = 0; i < 25; ++i) {
        if (i != 23)
            finish(runtime, tickets[i]);
    }
    const auto after = runtime.metrics();
    require(after.ranks[0].max_active_observed == 24 && after.ranks[0].active == 0 &&
                after.ranks[0].waiting == 0 && after.ranks[0].pinned_pages == 0,
            "rank did not fill its 24-lane cap or clean up after cancellation");
    require(after.ranks[0].resident_pages == before.ranks[0].resident_pages,
            "cancelled in-flight target rows were published as a reusable prefix");
    require(after.ranks[0].cancelled_waiters - before.ranks[0].cancelled_waiters == 1 &&
                after.ranks[0].cancelled_active - before.ranks[0].cancelled_active == 1,
            "active and waiting cancels did not take distinct retirement paths");
    auto& trace = runtime.observer();
    const std::scoped_lock lock(trace.mutex);
    std::vector<int> order;
    for (const auto& entry : trace.admissions) {
        if (entry.marker >= 200 && entry.marker <= 225)
            order.push_back(entry.marker);
    }
    std::vector<int> expected;
    for (int marker = 200; marker <= 225; ++marker) {
        if (marker != 224)
            expected.push_back(marker);
    }
    require(order == expected &&
                std::ranges::count(trace.retirements, 200, &Admission::marker) == 1,
            "rank admission broke FCFS or failed to fence the cancelled active lane");
}

void check_mixed_budget(Runtime& runtime) {
    finish(runtime, runtime.submit(prompt({257, 300, 42}), {.rank = 1}));
    Request long_request(nullptr, runtime.api->release);
    Request decode(nullptr, runtime.api->release);
    const Gate gate(runtime.observer());
    decode = runtime.submit(mixed_decode_marker, {.rank = 1, .max_new = 12});
    gate.await();
    long_request = runtime.submit(prompt({131072, 302, 42}), {.rank = 1});
    wait_load(runtime, 1, 1, 1);
    gate.release();
    finish(runtime, decode, 0, 12);
    finish(runtime, long_request, 256);
    auto& trace = runtime.observer();
    const std::scoped_lock lock(trace.mutex);
    bool mixed_at_cap = false;
    for (const auto& wave : trace.waves) {
        int total = 0;
        int verify = 0;
        int prefill = 0;
        int replay = 0;
        for (const auto& lane : wave.lanes[1]) {
            const int rows = lane.end - lane.begin;
            total += rows;
            if (lane.marker == mixed_decode_marker && lane.phase == SGLANG_MODEL_DEP_DECODE)
                verify += rows;
            if (lane.marker == 302) {
                prefill += rows;
                replay += std::max(0, std::min(lane.end, 256) - lane.begin);
            }
        }
        require(total <= target_budget, "verification exceeded the shared rank target row budget");
        mixed_at_cap |= verify == 6 && replay == 140 && prefill == target_budget - 6;
    }
    require(mixed_at_cap, "the saturated wave did not charge verification and replay together");
}

struct RowInterval {
    int marker;
    int phase;
    int begin;
    int end;
};

void require_rank_zero_wave(const Runtime& runtime, std::initializer_list<RowInterval> expected,
                            int active_ranks, std::string_view message) {
    auto& trace = runtime.observer();
    const std::scoped_lock lock(trace.mutex);
    const auto& wave = trace.waves.back();
    const auto& lanes = wave.lanes[0];
    require(std::ranges::count_if(wave.lanes, [](const auto& rank) { return !rank.empty(); }) ==
                active_ranks,
            "FCFS fixture wave had the wrong active rank count");
    require(lanes.size() == expected.size(), message);
    auto actual = lanes.begin();
    for (const auto& next : expected) {
        if (actual->marker != next.marker || actual->phase != next.phase ||
            actual->begin != next.begin || actual->end != next.end) {
            throw std::runtime_error(
                std::string(message) + ": expected marker " + std::to_string(next.marker) + " [" +
                std::to_string(next.begin) + "," + std::to_string(next.end) + "), planned marker " +
                std::to_string(actual->marker) + " [" + std::to_string(actual->begin) + "," +
                std::to_string(actual->end) + ")");
        }
        ++actual;
    }
}

void check_prefill_fcfs(char** paths) {
    constexpr int prefill = SGLANG_MODEL_DEP_PREFILL;
    constexpr int decode = SGLANG_MODEL_DEP_DECODE;
    constexpr int rows = target_budget;
    constexpr int two_chunks = 2 * rows;
    Runtime runtime(paths);
    const auto before = runtime.metrics();
    const auto before_all_active = runtime.all_ranks_active_waves();
    std::vector<Request> requests;
    const Gate gate(runtime.observer());
    requests.push_back(runtime.submit(mixed_decode_marker, {.rank = 0}));
    gate.await();
    require_rank_zero_wave(runtime, {{mixed_decode_marker, prefill, 0, 1}}, 1,
                           "decode fixture did not reach its prefill boundary");
    requests.push_back(
        runtime.submit(prompt({3 * static_cast<std::size_t>(rows), 501, 51}), {.rank = 0}));
    requests.push_back(runtime.submit(prompt({two_chunks + 1, 502, 52}), {.rank = 0}));
    wait_load(runtime, 0, 2, 1);
    gate.advance();
    require_rank_zero_wave(runtime,
                           {{mixed_decode_marker, decode, 1, 2}, {501, prefill, 0, rows - 1}}, 1,
                           "oldest prefill did not receive the saturated wave budget after decode");
    gate.advance();
    require_rank_zero_wave(runtime, {{501, prefill, rows - 1, two_chunks - 1}}, 1,
                           "younger prefill displaced the oldest unfinished request");
    runtime.cancel(requests[1]);
    requests.push_back(runtime.submit(prompt({two_chunks + 3, 503, 53}), {.rank = 0}));
    for (int rank = 1; rank < ranks; ++rank)
        requests.push_back(runtime.submit(503 + rank, {.rank = rank}));
    gate.advance();
    require_rank_zero_wave(runtime, {{502, prefill, 0, rows}}, ranks,
                           "cancellation did not pass the budget to the next oldest request");
    const auto oldest = admission(runtime, 501);
    const auto next = admission(runtime, 502);
    const auto reused = admission(runtime, 503);
    require(reused.slot == admission(runtime, mixed_decode_marker).slot &&
                reused.slot < next.slot && oldest.slot != next.slot,
            "younger request did not reuse a lower physical slot beside its older peer");
    gate.advance();
    require_rank_zero_wave(runtime, {{502, prefill, rows, two_chunks}}, 1,
                           "physical lane reuse displaced the older prefill's second chunk");
    gate.advance();
    require_rank_zero_wave(
        runtime, {{502, prefill, two_chunks, two_chunks + 1}, {503, prefill, 0, rows - 1}}, 1,
        "younger prefill did not take only the oldest request's residual budget");
    gate.release();
    finish(runtime, requests[0]);
    done(runtime, requests[1], SGLANG_SCHEDULER_CANCELLED);
    for (std::size_t i = 2; i < requests.size(); ++i)
        finish(runtime, requests[i]);
    require(runtime.all_ranks_active_waves() - before_all_active == 1,
            "FCFS workload changed DEP4 all-rank participation");
    const auto after = runtime.metrics();
    require(after.waves - before.waves == 8 && after.ranks[0].max_target_rows_observed == rows,
            "FCFS workload did not preserve the rank row budget");
    for (int rank = 1; rank < ranks; ++rank)
        require(after.ranks[rank].dummy_waves - before.ranks[rank].dummy_waves == 7,
                "FCFS workload changed idle rank participation");
    auto& trace = runtime.observer();
    const std::scoped_lock lock(trace.mutex);
    std::vector<int> order;
    for (const auto& entry : trace.admissions) {
        if (entry.rank == 0)
            order.push_back(entry.marker);
    }
    const std::vector<int> expected{mixed_decode_marker, 501, 502, 503};
    require(order == expected, "FCFS prefill fixture did not admit rank-zero requests in order");
}

void check_default(char** paths) {
    Runtime runtime(paths);
    const auto start = runtime.metrics();
    require(runtime.api->config(runtime.context)->max_active == 64 && start.rank_count == 4 &&
                start.max_active_per_rank == 24 &&
                start.max_target_rows_per_rank == target_budget && start.rewind_rows == 140 &&
                start.page_tokens == 256 && start.page_bytes == 227840 &&
                start.page_capacity_per_rank == fixture_pages && start.max_waiting_per_rank == 64,
            "native DEP defaults or 890-byte aligned persistent payload differ");
    check_locality(runtime, 140);
    check_load(runtime);
    check_admission(runtime);
    check_mixed_budget(runtime);
    check_chunks(runtime);
    runtime.close();
}
void check_scored_mailbox_output(const Runtime& runtime, const Request& ticket, int marker,
                                 bool stop) {
    require(runtime.poll(ticket).kind == SGLANG_SCHEDULER_ADMITTED, "missing admission event");
    const int token_count = stop ? 2 : 3;
    int tokens = 0;
    int generated = 0;
    int prompt = 0;
    for (;;) {
        const auto event = runtime.poll(ticket);
        require(event.kind == SGLANG_SCHEDULER_OUTPUT && event.output != nullptr &&
                    event.output->index == 0,
                "mailbox reported premature DONE or delivered the wrong output");
        const auto& output = *event.output;
        for (const int token : std::span(output.tokens, output.token_count))
            require(token == 19 - tokens++, "mailbox reordered or corrupted committed tokens");
        for (const auto& score :
             std::span(output.generated_logprobs, output.generated_logprob_count))
            require(score.present != 0 && score.selected.token_id == 19 - generated++ &&
                        score.selected.value == -0.5F && score.alternative_count == 1 &&
                        score.alternatives[0].token_id == 42 &&
                        score.alternatives[0].value == -2.0F,
                    "mailbox reordered or corrupted generated scores");
        if (output.prompt_logprob_count != 0) {
            const auto* scores = output.prompt_logprobs;
            require(output.prompt_logprob_count == 2 && prompt++ == 0 && scores[0].present == 0 &&
                        scores[1].present != 0 && scores[1].selected.token_id == marker &&
                        scores[1].selected.value == -0.25F,
                    "mailbox duplicated or corrupted prompt scores");
        }
        if (output.final == 0)
            continue;
        require(tokens == token_count && generated == token_count && prompt == 1 &&
                    output.finish_reason ==
                        (stop ? SGLANG_SCHEDULER_STOP : SGLANG_SCHEDULER_LENGTH) &&
                    (!stop || output.matched_text_stop == 7),
                "mailbox terminal frame overtook output or lost its finish reason");
        break;
    }
    done(runtime, ticket);
}
void check_mailbox(char** paths) {
    Runtime runtime(paths, {"--dep-mtp-steps", "0"});
    const auto all_active = runtime.all_ranks_active_waves();
    std::vector<Request> tickets;
    Request blocker(nullptr, runtime.api->release);
    const Gate gate(runtime.observer());
    blocker = runtime.submit(510, {.rank = 0});
    gate.await();
    for (int rank = 0; rank < ranks; ++rank) {
        const uint32_t flags = SGLANG_SCHEDULER_STREAM | SGLANG_SCHEDULER_ADMISSION_EVENT |
                               (rank % 2 == 0 ? 0 : SGLANG_SCHEDULER_INDEXED);
        const std::array<int32_t, 2> tokens{509, 511 + rank};
        tickets.push_back(runtime.submit(
            tokens,
            {.rank = rank, .max_new = 3, .flags = flags, .score = true, .stop = rank == 1}));
    }
    gate.advance();
    gate.advance();
    gate.release();
    finish(runtime, blocker);
    finish(runtime, runtime.submit(515, {.rank = 1}));
    require(runtime.all_ranks_active_waves() - all_active == 2,
            "stalled receipts did not run exactly two all-rank waves before backpressure");
    for (const auto& rank : runtime.metrics().ranks)
        require(rank.verify_rows == 1, "mailbox lookahead exceeded one stalled decode step");
    runtime.cancel(tickets[3]);
    done(runtime, tickets[3], SGLANG_SCHEDULER_CANCELLED);
    tickets[2].reset();
    const auto drained = runtime.metrics();
    for (int rank = 2; rank < ranks; ++rank)
        require(drained.ranks[rank].cancelled_active == 1 && drained.ranks[rank].pinned_pages == 0,
                "cancelled or released full mailbox retained its active lease");
    finish(runtime, runtime.submit(516, {.rank = 2}));
    require(admission(runtime, 515).slot == admission(runtime, 512).slot &&
                admission(runtime, 516).slot == admission(runtime, 513).slot,
            "STOP and disconnect fixtures did not reuse their retired physical lanes");
    check_scored_mailbox_output(runtime, tickets[0], 511, false);
    check_scored_mailbox_output(runtime, tickets[1], 512, true);
}
void check_capacity(char** paths) {
    Runtime runtime(paths, {"--dep-cache-pages", "2", "--dep-max-waiting", "2"});
    runtime.submit(prompt({513, 401}), {.rank = 1, .expected_status = SGLANG_SCHEDULER_CAPACITY});
    std::vector<Request> tickets;
    {
        const Gate gate(runtime.observer());
        tickets.push_back(runtime.submit(402, {.rank = 0, .max_new = 2}));
        gate.await();
        tickets.push_back(runtime.submit(prompt({257, 403, 41}), {.rank = 0}));
        tickets.push_back(runtime.submit(404, {.rank = 0}));
        wait_load(runtime, 0, 2, 1);
        runtime.submit(405, {.rank = 0, .expected_status = SGLANG_SCHEDULER_RETRY});
        gate.release();
        finish(runtime, tickets[0], 0, 2);
        finish(runtime, tickets[1]);
        finish(runtime, tickets[2]);
    }
    const auto stats = runtime.metrics();
    require(stats.ranks[0].queue_rejections == 1 && stats.ranks[1].capacity_rejections == 1,
            "rank pressure counters mixed temporary queue and permanent capacity rejection");
    auto& trace = runtime.observer();
    {
        const std::scoped_lock lock(trace.mutex);
        const bool blocker_ran_alone = std::ranges::any_of(trace.waves, [](const auto& wave) {
            const auto& lanes = wave.lanes[0];
            return lanes.size() == 1 && lanes[0].marker == 402 &&
                   lanes[0].phase == SGLANG_MODEL_DEP_DECODE;
        });
        require(blocker_ran_alone && trace.admissions.size() == 3 &&
                    trace.admissions[1].marker == 403 && trace.admissions[2].marker == 404,
                "one-page tail bypassed the two-page FCFS head while a live lease held a page");
    }
    tickets.clear();
    runtime.close();
}

void check_rewind(char** paths, int rewind, std::initializer_list<std::string> options) {
    Runtime runtime(paths, options);
    check_locality(runtime, rewind);
    const auto expected_replay = static_cast<uint64_t>(std::min(256, rewind));
    require(runtime.metrics().ranks[1].replay_rows == expected_replay,
            "observed replay rows exceeded the configured rewind or available hit");
    if (rewind == 139)
        check_replay_chunks(runtime);
    runtime.close();
}

struct ImageRange {
    int offset;
    int length;
};

SglangModelDepMediaSpanV1 image_span(ImageRange range, uint8_t identity) {
    SglangModelDepMediaSpanV1 image{range.offset, range.length, {}};
    image.digest[31] = identity;
    return image;
}

struct MediaRoute {
    int submit_rank = -1;
    int admit_rank = -1;
    int hit = 0;
    const char* salt = "images";
};

void check_media_request(Runtime& runtime, int marker, std::vector<SglangModelDepMediaSpanV1> spans,
                         MediaRoute route) {
    const auto expanded = prompt({1537, marker});
    const SglangModelMediaV1 media{expanded, std::move(spans)};
    const auto request =
        runtime.submit(expanded, {.rank = route.submit_rank, .salt = route.salt, .media = &media});
    finish(runtime, request, route.hit);
    const auto observed = admission(runtime, marker);
    require(media.admitted && observed.rank == route.admit_rank && observed.hit == route.hit,
            "prepared image request lost its receipt or chose an incompatible prefix owner");
}

void check_media(char** paths) {
    Runtime runtime(paths, {"--dep-max-target-rows", "96"});
    const auto first = image_span({512, 390}, 1);
    const auto second = image_span({1024, 256}, 2);
    const auto different_first = image_span({512, 390}, 3);
    finish(runtime, runtime.submit(prompt({513, 640}), {.rank = 2, .salt = "images"}));
    check_media_request(runtime, 641, {first, second}, {2, 2, 512});
    check_media_request(runtime, 642, {different_first, second}, {1, 1, 0});
    check_media_request(runtime, 643, {first, second}, {-1, 2, 1536});
    check_media_request(runtime, 644, {different_first, second}, {2, 2, 512});
    check_media_request(runtime, 645, {first, image_span({1024, 256}, 4)}, {2, 2, 1024});
    check_media_request(runtime, 646, {first, image_span({1025, 256}, 2)}, {2, 2, 1024});
    check_media_request(runtime, 647, {first, image_span({1024, 257}, 2)}, {2, 2, 1280});
    check_media_request(runtime, 648, {first, second}, {2, 2, 0, "other"});
    finish(runtime, runtime.submit(prompt({1537, 649}), {.rank = 2, .salt = "images"}), 512);
    const auto adjacent = image_span({770, 25}, 5);
    check_media_request(runtime, 651, {adjacent, image_span({795, 60}, 6)}, {3, 3, 0, "adjacent"});
    check_media_request(runtime, 652, {adjacent, image_span({795, 60}, 7)},
                        {3, 3, 768, "adjacent"});
    const auto expanded = prompt({513, 650});
    const SglangModelMediaV1 invalid{expanded, {image_span({512, 2}, 1)}};
    runtime.submit(expanded,
                   {.rank = 2, .expected_status = SGLANG_SCHEDULER_INVALID, .media = &invalid});
    runtime.close();
}

void check_cache_planning(char** paths) {
    const Runtime missing_legacy(paths, {}, "legacy", "requires --dep-cache-pages");
    const Runtime empty(paths, {}, "empty", "invalid cache capacity");
    const Runtime changed(paths, {"--dep-cache-pages", "2"}, "changed", "invalid cache capacity");
    const Runtime over_budget(paths, {"--dep-cache-pages", "3"}, "small",
                              "fixture cache budget exceeded");

    const std::initializer_list<std::string> legacy_flags{"--dep-cache-pages", "2"};
    for (const std::string_view plan : {"small", "legacy"}) {
        const auto flags = plan == "legacy" ? legacy_flags : std::initializer_list<std::string>();
        Runtime runtime(paths, flags, plan);
        require(runtime.metrics().page_capacity_per_rank == 2,
                "scheduler did not expose the model's usable cache capacity");
        runtime.submit(prompt({513, 660}),
                       {.rank = 2, .expected_status = SGLANG_SCHEDULER_CAPACITY});
        const auto expanded = prompt({257, 661});
        const SglangModelMediaV1 media{expanded, {image_span({64, 64}, 1)}};
        finish(runtime, runtime.submit(expanded, {.rank = 2, .media = &media}));
        require(media.admitted && runtime.metrics().ranks[2].pinned_pages == 0,
                "two-page media lease was lost on admission or leaked on retirement");
        runtime.close();
    }
}
}

int main(int argc, char** argv) try {
    require(argc == 6 || (argc == 7 && std::string_view(argv[6]) == "--media"),
            "expected model fixture, scheduler, cache, control and telemetry DSOs");
    check_media(argv);
    if (argc == 7) {
        check_rewind(argv, 139, {"--dep-prefix-rewind", "139", "--dep-max-target-rows", "96"});
        std::cout << "DEP4 prepared media and text prefix routing checks passed.\n";
        return 0;
    }
    check_mailbox(argv);
    check_prefill_fcfs(argv);
    check_default(argv);
    check_rewind(argv, 139, {"--dep-prefix-rewind", "139", "--dep-max-target-rows", "96"});
    check_rewind(argv, 141, {"--dep-prefix-rewind", "141"});
    check_rewind(argv, 257, {"--dep-prefix-rewind", "257"});
    check_capacity(argv);
    check_cache_planning(argv);
    std::cout << "DEP4 routing, FCFS prefill, replay, admission and mailbox checks passed.\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
