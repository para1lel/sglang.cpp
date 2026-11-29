#include "fixtures/service_mtp_mailbox_fixture.h"

#include "sglang/server/text_stop.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <future>
#include <iostream>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace sglang::server::mailbox_fixture {

using namespace std::chrono_literals;

BatchService Fixture::start(ServiceOptions options) const {
    return test::make_service(decoder,
                              {
                                  true,
                                  max_lanes,
                                  options.prefix_entries,
                                  decoder_default_max_num_batched_tokens,
                                  false,
                                  options.resident_prefix,
                              },
                              options.trace, options.mtp_steps);
}

std::future<DecoderResult> start_request(BatchService& service, int slot, std::vector<int> prompt,
                                         DecoderOptions options, DecoderCallbacks callbacks,
                                         BatchRequestId* id) {
    return std::async(std::launch::async, &BatchService::generate, &service, slot,
                      std::move(prompt), std::move(options), std::move(callbacks),
                      std::vector<DecoderMedia>(), 0, id, nullptr);
}

void Fixture::await(std::unique_lock<std::mutex>& lock, const std::function<bool()>& ready,
                    const char* message) {
    require(changed.wait_for(lock, 5s, ready), message);
}

void Fixture::await(std::unique_lock<std::mutex>& lock, const Barrier& barrier) {
    await(lock, [&] { return barrier.entered; });
}

void Fixture::hold(Barrier& barrier) {
    std::unique_lock lock(mutex);
    hold(lock, barrier);
}

void Fixture::wait_for(const Barrier& barrier) {
    std::unique_lock lock(mutex);
    await(lock, barrier);
}

void Fixture::wait_for(const std::function<bool()>& ready) {
    std::unique_lock lock(mutex);
    await(lock, ready);
}

void Fixture::hold(std::unique_lock<std::mutex>& lock, Barrier& barrier) {
    barrier.entered = true;
    changed.notify_all();
    await(lock, [&] { return barrier.released; });
}

void Fixture::release(Barrier& barrier) {
    barrier.released = true;
    changed.notify_all();
}

}

namespace {
using namespace sglang;
using namespace sglang::server;
using namespace sglang::server::mailbox_fixture;
using namespace std::chrono_literals;
using Finish = DecoderFinishReason;

enum class Outcome { length, abort, disconnect, failure };
enum class Arrival { none, during_admit, during_advance, aborted, disconnected, blocked_writer };
enum class Claim { aborted, completed, failed };

struct ScalarScenario {
    Outcome outcome;
    Finish finish;
    std::size_t tokens;
    unsigned int accepted;
};

std::vector<int> prefix(std::size_t length) {
    std::vector<int> ids(length);
    std::iota(ids.begin(), ids.end(), 100);
    return ids;
}

template <class T> void expect_fault(std::future<T>& result) {
    try {
        static_cast<void>(result.get());
        require(false, "Decoder failure did not reach the request");
    } catch (const std::runtime_error& error) {
        require(std::string_view(error.what()) == "fixture step failure",
                "Unexpected decoder error");
    }
}

DecoderResult generate_one(BatchService& service, int slot, int token) {
    const DecoderOptions options;
    const DecoderCallbacks callbacks;
    return service.generate(slot, {token}, options, callbacks);
}

void run_arrival(BatchService& service) {
    const auto peer = generate_one(service, 2, 300);
    require(peer.output_token_ids == std::vector{300} && peer.finish_reason == Finish::length,
            "Blocked writer stalled a new arrival");
}

void check_scalar_output(const ScalarScenario& scenario) {
    const auto outcome = scenario.outcome;
    Fixture observed;
    if (outcome == Outcome::failure) {
        observed.fail_at = 3;
        observed.fault.released = true;
    }
    auto service = observed.start();
    BatchRequestId id("scalar-mailbox");
    std::vector<int> delivered;
    DecoderOptions options;
    options.max_new_tokens = 16;
    DecoderCallbacks callbacks;
    callbacks.buffer_decode_output = true;
    callbacks.on_token = [&](int token) {
        delivered.push_back(token);
        std::unique_lock lock(observed.mutex);
        if (token == 100)
            observed.hold(lock, observed.seed);
        if (token == 102) {
            observed.hold(lock, observed.writer);
            return outcome != Outcome::disconnect;
        }
        return true;
    };
    auto request = start_request(service, 0, {100}, options, callbacks, &id);
    observed.wait_for(observed.seed);
    run_arrival(service);
    {
        std::unique_lock lock(observed.mutex);
        require(observed.primary_steps == 1, "First acknowledgement did not gate lookahead");
        observed.release(observed.seed);
        observed.await(
            lock, [&] { return observed.writer.entered && observed.primary_steps >= 3; },
            "No lookahead behind a claimed MTP round");
    }
    if (outcome != Outcome::failure)
        run_arrival(service);
    {
        std::unique_lock lock(observed.mutex);
        require(observed.primary_steps == 3, "Full mailbox allowed another lookahead step");
        if (outcome == Outcome::abort) {
            require(id.abort(true), "Named abort did not win active-request arbitration");
            lock.unlock();
            service.notify_abort();
            lock.lock();
            observed.await(lock, [&] { return observed.cancels == 1; });
        }
        observed.release(observed.writer);
    }
    if (outcome == Outcome::failure) {
        expect_fault(request);
        require(delivered == prefix(scenario.tokens),
                "Worker failure dropped the acknowledged prefix");
    } else {
        const auto result = request.get();
        require(result.finish_reason == scenario.finish && delivered == prefix(scenario.tokens) &&
                    result.output_token_ids == delivered &&
                    result.mtp_accepted_tokens == scenario.accepted,
                "Wrong scalar prefix, acceptance count, or terminal reason");
    }
    require(observed.cancels ==
                    static_cast<int>(outcome == Outcome::abort || outcome == Outcome::disconnect) &&
                generate_one(service, 0, 100).output_token_ids == prefix(1),
            "Unexpected retirement or slot reuse after scalar output");
}

struct Backpressure {
    int steps;
    unsigned int drafted;
};

void check_backpressure(DecoderOptions options, bool opt_in, Backpressure expected) {
    Fixture observed;
    auto service = observed.start();
    options.max_new_tokens = 16;
    DecoderCallbacks callbacks;
    callbacks.buffer_decode_output = opt_in;
    callbacks.on_token = [&](int token) {
        if (token == 101)
            observed.hold(observed.writer);
        return true;
    };
    auto request = start_request(service, 0, {100}, options, callbacks);
    observed.wait_for([&] {
        return observed.writer.entered && (expected.steps != 3 || observed.primary_steps >= 3);
    });
    run_arrival(service);
    {
        const std::scoped_lock lock(observed.mutex);
        require(observed.primary_steps == expected.steps,
                "Scalar writer overlap exceeded its bound");
        observed.release(observed.writer);
    }
    const auto result = request.get();
    require(result.output_token_ids == prefix(16) && result.finish_reason == Finish::length &&
                result.mtp_drafted_tokens == expected.drafted,
            "Wrong scalar backpressure result");
}

template <class Result, class... Args>
Result unexpected_model_operation([[maybe_unused]] Args... args) noexcept {
    std::abort();
}

template <class Context>
const SglangModelProfileV1* fixture_model_profile([[maybe_unused]] Context* context) noexcept {
    static constexpr int32_t eos = 0;
    static constexpr auto profile = [] {
        SglangModelProfileV1 result{};
        result.served_name = {"mailbox", 7};
        result.vocab_size = 1000;
        result.base_vocab_size = result.vocab_size;
        result.context_limit = decoder_default_max_num_batched_tokens;
        result.eos_tokens = {&eos, 1};
        return result;
    }();
    return &profile;
}

template <class Context, class SkipSpecial, class Error>
int fixture_token_piece([[maybe_unused]] Context* context, int32_t id,
                        [[maybe_unused]] SkipSpecial skip_special, SglangStringV1* piece,
                        [[maybe_unused]] Error* error) noexcept {
    *piece = id == 108 ? SglangStringV1{"STOP", 4} : SglangStringV1{"x", 1};
    return SGLANG_MODEL_OK;
}

SglangCapabilityV1 fixture_model() {
    static constexpr auto api = [] {
        SglangModelV1 result{};
        result.struct_size = sizeof(result);
        result.profile = fixture_model_profile;
        result.piece = fixture_token_piece;
        result.generation_config = unexpected_model_operation;
        result.encode = unexpected_model_operation;
        result.matching_pieces = unexpected_model_operation;
        result.normalize_chat = unexpected_model_operation;
        result.is_chat_template_option = unexpected_model_operation;
        result.select_chat_tools = unexpected_model_operation;
        result.render_chat = unexpected_model_operation;
        result.prepare_output = unexpected_model_operation;
        result.parser_create = unexpected_model_operation;
        result.parser_push = unexpected_model_operation;
        result.parser_finish = unexpected_model_operation;
        result.parser_calls = unexpected_model_operation;
        result.parser_release = unexpected_model_operation;
        result.separate_reasoning = unexpected_model_operation;
        result.parse_tool_calls = unexpected_model_operation;
        result.compile_constraint = unexpected_model_operation;
        result.constraint_minimum_tokens = unexpected_model_operation;
        result.constraint_budget_error = unexpected_model_operation;
        result.constraint_release = unexpected_model_operation;
        result.prepare_rgb = unexpected_model_operation;
        result.expand_media = unexpected_model_operation;
        result.encode_media = unexpected_model_operation;
        result.media_release = unexpected_model_operation;
        return result;
    }();
    return {&api, nullptr};
}

void check_step_delivery(bool stop, bool permanent) {
    Fixture observed;
    observed.permanent = permanent;
    observed.fault.released = true;
    const Tokenizer tokenizer(fixture_model());
    auto service = observed.start();
    BatchPrompt prompt;
    prompt.prompt = {100};
    prompt.options.max_new_tokens = 16;
    prompt.native_text_stop = make_native_text_stop(std::make_shared<NativeTextStops>(
        NativeTextStops{&tokenizer, TextStops({stop ? "STOP" : "unreachable"})}));
    std::vector<DecoderResult> delivered;
    bool terminal = false;
    BatchCallbacks callbacks;
    callbacks.buffer_decode_output = true;
    callbacks.on_admitted = [] { return true; };
    callbacks.on_stream_poll = [&] {
        if (delivered.size() == 2 && !observed.writer.entered) {
            observed.hold(observed.writer);
        }
        return true;
    };
    callbacks.on_output = [&](std::size_t index, const DecoderResult& result, bool done) {
        require(index == 0 && !terminal, "Bad step stream index or extra terminal frame");
        delivered.push_back(result);
        terminal = done;
        return true;
    };
    auto request = std::async(std::launch::async,
                              [&] { return service.generate_batch(0, {prompt}, callbacks); });
    observed.wait_for([&] { return observed.writer.entered && observed.primary_steps >= 3; });
    run_arrival(service);
    {
        const std::scoped_lock lock(observed.mutex);
        require(observed.primary_steps == 3, "Step stream overlapped an unacknowledged output");
        if (!stop)
            observed.fail_at = 4;
        observed.release(observed.writer);
    }
    if (stop) {
        const auto result = request.get();
        require(result && result->size() == 1 && terminal &&
                    result->front().finish_reason == Finish::stop &&
                    result->front().matched_text_stop == 0,
                "Missing matched text stop or terminal frame");
    } else {
        expect_fault(request);
        require(!terminal, "Step stream returned a false terminal frame");
    }
    require(delivered.size() == 3 && delivered[0].output_token_ids == prefix(1) &&
                delivered[1].output_token_ids == prefix(6) &&
                delivered[2].output_token_ids == prefix(stop ? 9 : 11) &&
                delivered[2].mtp_drafted_tokens == 8 &&
                delivered[2].mtp_accepted_tokens == (stop ? 7U : 8U),
            "Step stream lost or miscounted the delivered prefix");
}

void check_abort_fault(bool permanent) {
    Fixture observed;
    observed.fail_at = 3;
    observed.permanent = permanent;
    auto service = observed.start();
    BatchRequestId id("abort-during-fault");
    DecoderOptions options;
    options.max_new_tokens = 16;
    DecoderCallbacks peer_callbacks;
    peer_callbacks.on_token = [&](int token) {
        require(token == 200, "Nonaborted peer advanced while its writer was blocked");
        observed.hold(observed.peer);
        return true;
    };
    auto peer = start_request(service, 1, {200}, options, peer_callbacks);
    observed.wait_for(observed.peer);
    DecoderCallbacks callbacks;
    callbacks.buffer_decode_output = true;
    callbacks.on_token = [&](int token) {
        if (token == 102)
            observed.hold(observed.writer);
        return true;
    };
    auto request = start_request(service, 0, {100}, options, callbacks, &id);
    observed.wait_for([&] { return observed.writer.entered && observed.fault.entered; });
    require(id.abort(true), "Named abort did not win active-request arbitration");
    service.notify_abort();
    {
        const std::scoped_lock lock(observed.mutex);
        observed.release(observed.fault);
        observed.release(observed.peer);
    }
    expect_fault(peer);
    {
        const std::scoped_lock lock(observed.mutex);
        require(id.finished() && id.aborted(), "Failure stranded the winning abort ID");
        observed.release(observed.writer);
    }
    const auto result = request.get();
    require(result.finish_reason == Finish::aborted && result.output_token_ids == prefix(6) &&
                result.mtp_accepted_tokens == 4 && result.mtp_drafted_tokens == 4,
            "Failure replaced the abort or dropped the output prefix");
    require(service.runtime_state().running_requests == 0 && service.ready() != permanent,
            "Worker failure left active lanes or wrong health");
    if (permanent) {
        auto rejected = start_request(service, 0, {100});
        expect_fault(rejected);
    } else {
        require(generate_one(service, 0, 100).output_token_ids == prefix(1),
                "Recoverable failure prevented slot reuse");
    }
}

void check_completion_claim(Claim outcome) {
    const bool abort_first = outcome == Claim::aborted;
    const bool fail_after_claim = outcome == Claim::failed;
    Fixture observed;
    observed.claim_terminal = true;
    observed.fail_after_claim = fail_after_claim;
    auto service = observed.start({.prefix_entries = 1});
    BatchRequestId id("terminal-claim");
    auto request = start_request(service, 0, {100}, DecoderOptions(), DecoderCallbacks(), &id);
    {
        std::unique_lock lock(observed.mutex);
        observed.await(lock, observed.before_claim);
        if (abort_first)
            require(id.abort(true), "Abort lost before terminal claim");
        observed.release(observed.before_claim);
        observed.await(lock, observed.after_claim);
        require(!id.finished(), "Request ID became reusable before terminal publication");
        if (!abort_first)
            require(!id.abort(true), "Abort won after terminal claim");
        require(observed.terminal_stores == 0, "Terminal store preceded the claim barrier");
        observed.release(observed.after_claim);
    }
    if (fail_after_claim) {
        expect_fault(request);
    } else {
        const auto result = request.get();
        require(result.finish_reason == (abort_first ? Finish::aborted : Finish::length),
                "Wrong completion reason after claim arbitration");
        require(result.output_token_ids == (abort_first ? std::vector<int>{} : prefix(1)),
                "Losing terminal output was published");
    }
    require(id.finished() && id.aborted() == abort_first, "Request ID did not settle");
    require(observed.terminal_stores == static_cast<int>(!abort_first && !fail_after_claim),
            "Only the successful claimed completion may store the terminal endpoint");
}

std::future<DecoderResult> start_prefill_request(Fixture& observed, BatchService& service, int slot,
                                                 Arrival arrival = Arrival::none,
                                                 BatchRequestId* id = nullptr) {
    DecoderCallbacks callbacks;
    callbacks.is_cancelled = [&observed, slot] {
        observed.hold(observed.consumers[slot]);
        return false;
    };
    if (arrival == Arrival::disconnected) {
        callbacks.on_admitted = [&] {
            observed.hold(observed.writer);
            return false;
        };
    }
    if (arrival == Arrival::blocked_writer) {
        callbacks.on_token = [&](int) {
            observed.hold(observed.writer);
            return true;
        };
    }
    auto prompt = prefix(decoder_default_max_num_batched_tokens);
    prompt.front() += slot;
    return start_request(service, slot, std::move(prompt), DecoderOptions(), std::move(callbacks),
                         id);
}

void check_prefill_output(const DecoderResult& result, int token) {
    require(result.finish_reason == Finish::length && result.output_token_ids == std::vector{token},
            "Prefill owner did not receive exactly one output");
}

void release_prefill_roster(Fixture& observed, Arrival arrival) {
    std::unique_lock lock(observed.mutex);
    if (arrival != Arrival::during_advance) {
        observed.release(observed.prefill_admit);
        observed.await(lock, observed.prefill_advance);
    }
    observed.release(observed.consumers[0]);
    observed.release(observed.consumers[1]);
    if (arrival == Arrival::disconnected) {
        observed.await(lock, observed.writer);
        observed.release(observed.writer);
    }
    observed.release(observed.prefill_advance);
}

void check_late_prefill(const DecoderResult& result, Arrival arrival, const BatchRequestId& id) {
    if (arrival == Arrival::aborted || arrival == Arrival::disconnected) {
        const auto reason = arrival == Arrival::aborted ? Finish::aborted : Finish::cancelled;
        require(result.finish_reason == reason && result.output_token_ids.empty(),
                "Cancelled prefill owner published output or settled incorrectly");
    } else {
        check_prefill_output(result, 101);
    }
    require(id.finished(), "Late request ID remained live after retirement");
}

void check_prefill_roster(Arrival arrival, bool trace = false) {
    Fixture observed;
    observed.inspect_prefill = true;
    const bool in_flight = arrival == Arrival::during_advance;
    observed.prefill_admit.released = in_flight || arrival == Arrival::none;
    observed.prefill_advance.released = arrival == Arrival::none;
    if (arrival == Arrival::none)
        observed.consumers[0].released = true;
    auto service = observed.start({.prefix_entries = 1, .trace = trace});
    BatchRequestId late_id("late-prefill");
    auto first = start_prefill_request(observed, service, 0);
    std::future<DecoderResult> late;
    if (arrival != Arrival::none) {
        observed.wait_for(in_flight ? observed.prefill_advance : observed.prefill_admit);
        late = start_prefill_request(observed, service, 1, arrival, &late_id);
        observed.wait_for(
            [&] { return observed.consumers[0].entered && observed.consumers[1].entered; });
        if (arrival == Arrival::aborted) {
            require(late_id.abort(true), "Late prefill abort did not win");
            service.notify_abort();
        }
        require(!service.reset_prefix_cache(), "Cache reset took ownership of a live prefill slot");
        release_prefill_roster(observed, arrival);
    }
    check_prefill_output(first.get(), 100);
    if (arrival == Arrival::blocked_writer) {
        std::unique_lock lock(observed.mutex);
        observed.await(lock, observed.writer);
        require(late.wait_for(0s) == std::future_status::timeout,
                "Blocked writer retired before its output was delivered");
        observed.release(observed.writer);
    }
    if (late.valid()) {
        check_late_prefill(late.get(), arrival, late_id);
    }
    const bool joined = arrival != Arrival::none && arrival != Arrival::aborted && !in_flight;
    {
        const std::scoped_lock lock(observed.mutex);
        require(observed.prefill_grants.size() == (in_flight ? 2U : 1U) &&
                    observed.prefill_grants.front() == Selection{true, joined},
                "A prefill grant selected the wrong roster");
        if (in_flight)
            require(observed.prefill_grants.back() == Selection{false, true},
                    "In-flight arrival did not select its own next grant");
        require(observed.admissions[0] == 1 &&
                    observed.admissions[1] == static_cast<int>(joined || in_flight) &&
                    observed.cancels == 0,
                "A roster member was admitted or retired twice");
    }
    if (!trace) {
        require((service.runtime_state().running_requests == 0) && service.reset_prefix_cache(),
                "Retired prefill roster did not release cache ownership");
        DecoderOptions options;
        options.max_new_tokens = 1;
        check_prefill_output(service.generate(1, {200}, options, {}), 200);
    }
}

void release_prefill(Fixture& observed, int older, int newer, Barrier& worker) {
    std::unique_lock lock(observed.mutex);
    observed.await(lock, observed.consumers[newer]);
    observed.release(observed.consumers[older]);
    observed.release(observed.consumers[newer]);
    observed.release(worker);
}

void check_prefill_publication_order() {
    Fixture observed(8);
    observed.inspect_prefill = true;
    observed.prefill_admit.released = true;
    observed.consumers[1].released = true;
    auto service = observed.start();
    auto blocker = start_prefill_request(observed, service, 1);
    observed.wait_for(observed.prefill_advance);
    auto older = start_prefill_request(observed, service, 7);
    observed.wait_for(observed.consumers[7]);
    auto newer = start_prefill_request(observed, service, 0);
    release_prefill(observed, 7, 0, observed.prefill_advance);
    check_prefill_output(blocker.get(), 101);
    check_prefill_output(older.get(), 107);
    check_prefill_output(newer.get(), 100);
    require(observed.admission_order == std::vector{1, 7, 0},
            "Worker admitted newer slot 0 before published slot 7");
}

void check_prefill_replacement_order(bool fail_admission) {
    Fixture observed;
    observed.inspect_prefill = true;
    observed.hold_prefill_slot = 2;
    observed.fail_admission_slot = fail_admission ? 0 : -1;
    observed.consumers[1].released = true;
    observed.consumers[2].released = true;
    auto service = observed.start();
    auto blocker = start_prefill_request(observed, service, 1);
    observed.wait_for(observed.prefill_advance);
    BatchRequestId old_id("retiring-cold-slot");
    auto old = start_prefill_request(observed, service, 0, Arrival::none, &old_id);
    observed.wait_for(observed.consumers[0]);
    auto head = start_prefill_request(observed, service, 2);
    if (!fail_admission) {
        require(old_id.abort(true), "Old cold slot did not accept abort");
        service.notify_abort();
    }
    {
        std::unique_lock lock(observed.mutex);
        observed.await(lock, observed.consumers[2]);
        observed.release(observed.prefill_advance);
        observed.await(lock, observed.prefill_admit);
        observed.release(observed.consumers[0]);
    }
    if (fail_admission) {
        expect_fault(old);
    } else {
        require(old.get().finish_reason == Finish::aborted, "Old cold slot did not retire");
    }
    {
        std::scoped_lock const lock(observed.mutex);
        observed.consumers[0] = {};
    }
    auto older = start_prefill_request(observed, service, 0);
    observed.wait_for(observed.consumers[0]);
    auto newer = start_prefill_request(observed, service, 3);
    release_prefill(observed, 0, 3, observed.prefill_admit);
    check_prefill_output(blocker.get(), 101);
    check_prefill_output(head.get(), 102);
    check_prefill_output(older.get(), 100);
    check_prefill_output(newer.get(), 103);
    require(observed.admission_order == std::vector{1, 2, 0, 3} &&
                observed.prefill_grants[1] == Selection{true, false, true, true},
            "Cold refresh admitted a newer job before a replacement in the same turn");
}

void check_prefill_trace() {
    std::ostringstream const output;
    auto* const previous = std::cerr.rdbuf(output.rdbuf());
    check_prefill_roster(Arrival::none, true);
    std::cerr.rdbuf(previous);
    const std::string cache = "prefix cache entries=0 pages=0 device_bytes=0 hits=0"
                              " cached_tokens=0 prefill_tokens=0 stores=0 evictions=0\n";
    std::string rows = "batch prefill_rows=0";
    for (int slot = 1; slot < decoder_batch_max_mtp_lanes; ++slot)
        rows += ",0";
    require(output.str() == cache + "batch width=1 decode=0 request_bytes=0\n" + rows +
                                " workspace_bytes=0\nbatch target_rows=0 step_budget=" +
                                std::to_string(decoder_default_max_num_batched_tokens) +
                                "\nbatch verify lanes=0 rows=0 peak_request_bytes=0\n" + cache,
            "Prefill trace records or ordering changed");
}
}

namespace sglang::server::mailbox_fixture {
using namespace test;

Fixture::Fixture(int lanes) : max_lanes(lanes) {
    script.draft_rounds = true;
    script.start = [this](const DecoderBatchOptions& options) {
        require(options.max_lanes == max_lanes && options.cuda_graphs,
                "Unexpected worker configuration");
    };
    script.admit = [this](int slot, const auto& prompt, const auto&, auto media,
                          const Lanes& lanes) {
        require(media.value_or(0) == 0, "Unexpected multimodal admission");
        return admit(slot, prompt, lanes);
    };
    script.schedule = [this](const Selection& selected, const Lanes&, DecoderBatchStepStats*) {
        if (inspect_prefill) {
            std::unique_lock lock(mutex);
            prefill_grants.push_back(selected);
            if (prefill_grants.size() == 1)
                hold(lock, prefill_advance);
        }
    };
    script.advance = [this](int slot, Lanes& lanes) {
        if (slot == 0 && lanes[slot].options.max_new_tokens == 16) {
            std::unique_lock lock(mutex);
            if (++primary_steps == fail_at) {
                hold(lock, fault);
                script.available = !permanent;
                lanes = {};
                throw std::runtime_error("fixture step failure");
            }
            changed.notify_all();
        }
        return true;
    };
    script.finish = [this](int, const Lane& lane, DecoderBatchStep& step, DecoderBatchStepStats*) {
        if (step.finish_reason && claim_terminal) {
            publish_checkpoint(lane.options.claim_completion, step);
        }
    };
    script.cancel = [this](int) {
        const std::scoped_lock lock(mutex);
        ++cancels;
        changed.notify_all();
    };
}

TokenSequence Fixture::admit(int slot, const std::vector<int>& prompt, const Lanes& lanes) {
    require(prompt.size() == 1 || inspect_prefill, "Bad or reused live slot");
    if (limit_capacity) {
        const bool busy =
            slot == 1 ? exhaust_capacity || lanes[0].live || lanes[2].live : lanes[1].live;
        std::unique_lock lock(mutex);
        if (busy) {
            if (++capacity_rejections == 1)
                hold(lock, capacity_rejected);
            changed.notify_all();
            throw DecoderCapacityError("fixture resident capacity busy", true);
        }
        capacity_admissions.push_back(slot);
    }
    if (slot == fail_admission_slot) {
        fail_admission_slot = -1;
        throw std::runtime_error("fixture step failure");
    }
    if (inspect_prefill) {
        std::unique_lock lock(mutex);
        if (slot == hold_prefill_slot && admissions[slot] == 0)
            hold(lock, prefill_admit);
        ++admissions[slot];
        admission_order.push_back(slot);
    }
    return {prompt.front()};
}

void Fixture::publish_checkpoint(const std::function<bool()>& claim, DecoderBatchStep& step) {
    std::unique_lock lock(mutex);
    hold(lock, before_claim);
    lock.unlock();
    const bool allowed = claim();
    lock.lock();
    hold(lock, after_claim);
    if (!allowed) {
        step.finish_reason = Finish::cancelled;
    } else if (fail_after_claim) {
        throw std::runtime_error("fixture step failure");
    } else {
        ++terminal_stores;
    }
}
}

int main(int argc, char* const* argv) {
    const std::string_view mode = argc == 2 ? argv[1] : "all";
    require(argc <= 2, "Unknown mailbox scenario");
    const auto scalar = [] {
        const ScalarScenario scenarios[]{
            {Outcome::length, Finish::length, 16, 12},
            {Outcome::abort, Finish::aborted, 6, 4},
            {Outcome::disconnect, Finish::cancelled, 3, 2},
            {Outcome::failure, Finish::length, 6, 0},
        };
        for (const auto& scenario : scenarios)
            check_scalar_output(scenario);
        std::cout << "Scalar mailbox gating, bounded FIFO, and settlement passed\n";
    };
    const auto backpressure = [] {
        check_backpressure(DecoderOptions(), false, {2, 12});
        DecoderOptions options;
        options.logit_bias = std::make_shared<const std::vector<DecoderLogitBias>>(
            std::vector<DecoderLogitBias>{{101, 1.0F}});
        check_backpressure(options, true, {2, 0});
        options = {};
        options.frequency_penalty = 1.0;
        check_backpressure(options, true, {2, 0});
        options = {};
        options.min_new_tokens = 1;
        check_backpressure(options, true, {3, 12});
        std::cout << "Scalar opt-out and target-only backpressure passed\n";
    };
    const auto step = [] {
        check_step_delivery(false, false);
        check_step_delivery(false, true);
        check_step_delivery(true, false);
        std::cout << "Singleton step prefix, text stop, and failure passed\n";
    };
    const auto abort = [] {
        check_abort_fault(false);
        check_abort_fault(true);
        for (const auto outcome : {Claim::aborted, Claim::completed, Claim::failed})
            check_completion_claim(outcome);
        std::cout << "Abort ownership across recoverable and permanent failures passed\n";
    };
    const auto prefill = [] {
        for (auto const arrival : {
                 Arrival::none,
                 Arrival::during_admit,
                 Arrival::during_advance,
                 Arrival::aborted,
                 Arrival::disconnected,
                 Arrival::blocked_writer,
             }) {
            check_prefill_roster(arrival);
        }
        check_prefill_publication_order();
        check_prefill_replacement_order(false);
        check_prefill_replacement_order(true);
        std::cout << "Cold prefill roster, late arrival, and output ownership passed\n";
    };
    struct Scenario {
        std::string_view name;
        void (*run)();
    };
    const Scenario scenarios[]{
        {"scalar", scalar},   {"backpressure", backpressure}, {"step", step},
        {"abort", abort},     {"progress", check_progress},   {"trace", check_prefill_trace},
        {"prefill", prefill},
    };
    const auto* const scenario = std::ranges::find(scenarios, mode, &Scenario::name);
    require(mode == "all" || scenario != std::end(scenarios), "Unknown mailbox scenario");
    for (const auto& entry : scenarios) {
        if (mode == "all" || &entry == scenario)
            entry.run();
    }
}
