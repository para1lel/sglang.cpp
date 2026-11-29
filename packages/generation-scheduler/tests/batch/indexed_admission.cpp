#include "sglang/generation_scheduler/testing/batch/fixtures/service_script.h"

#include "sglang/runtime/server/single_device_batch_executor.h"
#include "sglang/server/indexed_admission.h"
#include "sglang/tokenizer/tokenizer.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <future>
#include <iostream>
#include <mutex>
#include <utility>

namespace {

using namespace std::chrono_literals;
using namespace sglang;
using namespace sglang::server;
using namespace sglang::server::test;

struct Gate {
    bool hold() {
        entered.set_value();
        return release.get_future().wait_for(5s) == std::future_status::ready;
    }

    void wait() {
        require(entered.get_future().wait_for(5s) == std::future_status::ready,
                "Timed out waiting for the admission callback");
    }

    std::promise<void> entered;
    std::promise<void> release;
};

struct Admissions {
    void add(int token, int slot) {
        std::scoped_lock const lock(mutex);
        events.emplace_back(token, slot);
        changed.notify_all();
    }

    std::vector<std::pair<int, int>> wait(std::size_t count) {
        std::unique_lock lock(mutex);
        require(changed.wait_for(lock, 5s, [&] { return events.size() >= count; }),
                "Timed out waiting for decoder admissions");
        return events;
    }

    void clear() {
        std::scoped_lock const lock(mutex);
        events.clear();
    }

    std::mutex mutex;
    std::condition_variable changed;
    std::vector<std::pair<int, int>> events;
    std::atomic<bool> hold_first_lane = false;
};

std::vector<BatchPrompt> prompts(int first, int count) {
    std::vector<BatchPrompt> items;
    for (int index = 0; index < count; ++index) {
        BatchPrompt item;
        item.prompt = {first + index};
        item.options.max_new_tokens = 2;
        items.push_back(std::move(item));
    }
    return items;
}

void check_results(const std::optional<std::vector<DecoderResult>>& results, int first, int count) {
    if (!results || results->size() != static_cast<std::size_t>(count)) {
        require(false, "Wrong indexed result count");
        return;
    }
    for (int index = 0; index < count; ++index) {
        const auto token = first + index;
        const auto& result = results->at(index);
        require(result.output_token_ids == std::vector{token, token + 1000} &&
                    result.finish_reason == DecoderFinishReason::length,
                "Wrong indexed result or finish reason");
    }
}

void check_tickets() {
    IndexedAdmission admission;
    const auto now = IndexedAdmission::Clock::time_point{};
    using Lane = IndexedAdmission::Lane;
    using SlotMask = IndexedAdmission::SlotMask;
    admission.wait(0, SlotMask{0b0011});
    admission.wait(1, SlotMask{0b0111});
    require(!admission.can_claim(1, Lane{0}, now) && admission.can_claim(1, Lane{2}, now),
            "An older request must only claim lanes it can use");
    admission.claimed(0, Lane{0});
    require(admission.can_claim(1, Lane{1}, now) && !admission.can_claim(0, Lane{1}, now),
            "A successful refill must rotate priority to the other waiter");
    admission.poll(1, now + 10ms);
    require(!admission.can_claim(0, Lane{1}, now + 9ms) &&
                admission.can_claim(0, Lane{1}, now + 10ms),
            "A polling request must keep its turn only until the poll deadline");
    admission.wait(1, SlotMask{0b0010});
    require(!admission.can_claim(0, Lane{1}, now + 11ms),
            "A returned polling request must regain eligibility with the same ticket");
    admission.pause(1);
    require(admission.can_claim(0, Lane{1}, now), "A blocked writer retained its admission claim");
    admission.wait(1, SlotMask{0b0010});
    require(!admission.can_claim(0, Lane{1}, now), "A paused waiter lost its earlier ticket");
    admission.finish(1);
    require(admission.can_claim(0, Lane{1}, now), "A retired request retained its admission claim");
}

auto start_group(BatchService& service, Gate& gate, int owner, int count) {
    return std::async(std::launch::async, [&service, &gate, owner, count] {
        BatchCallbacks callbacks;
        callbacks.on_admitted = [&] { return gate.hold(); };
        return service.generate_batch(owner, prompts(10, count), callbacks);
    });
}

void check_two_owners(const Decoder& decoder, Admissions& admissions) {
    admissions.clear();
    auto service = make_service(decoder, {false, 4, 0, decoder_default_max_num_batched_tokens});
    Gate gate;
    auto left = start_group(service, gate, 2, 2);
    gate.wait();
    require(!service.reset_prefix_cache(), "An indexed request must prevent prefix reset");
    require(admissions.wait(2) == (std::vector<std::pair<int, int>>{{10, 0}, {11, 1}}),
            "Indexed physical placement still depends on the HTTP owner");
    auto right = std::async(std::launch::async,
                            [&] { return service.generate_batch(3, prompts(20, 2), {}); });
    require(right.wait_for(3s) == std::future_status::ready,
            "A waiting indexed group cannot use all free lanes");
    check_results(right.get(), 20, 2);
    require(admissions.wait(4) ==
                (std::vector<std::pair<int, int>>{{10, 0}, {11, 1}, {20, 2}, {21, 3}}),
            "Concurrent owners stranded a decoder lane");
    gate.release.set_value();
    check_results(left.get(), 10, 2);
    check_results(service.generate_batch(3, prompts(30, 2), {}), 30, 2);
    check_results(service.generate_batch(3, prompts(40, 1), {}), 40, 1);
    const auto events = admissions.wait(7);
    require(events[4] == std::pair{30, 0} && events[5] == std::pair{31, 1} &&
                events[6] == std::pair{40, 3},
            "Isolated indexed or singleton placement changed");
}

void check_refill(const Decoder& decoder, Admissions& admissions) {
    admissions.clear();
    auto service = make_service(decoder, {false, 2, 0, decoder_default_max_num_batched_tokens});
    Gate gate;
    auto left = start_group(service, gate, 1, 8);
    gate.wait();
    admissions.wait(2);
    std::promise<void> waiting;
    auto right = std::async(std::launch::async, [&] {
        int polls = 0;
        BatchCallbacks callbacks;
        callbacks.is_cancelled = [&] {
            if (++polls == 2) {
                waiting.set_value();
            }
            return false;
        };
        return service.generate_batch(0, prompts(30, 8), callbacks);
    });
    require(waiting.get_future().wait_for(5s) == std::future_status::ready,
            "Competing group did not reach the saturated queue");
    gate.release.set_value();
    check_results(left.get(), 10, 8);
    check_results(right.get(), 30, 8);
    const auto events = admissions.wait(16);
    require(events[2].first == 30 || events[3].first == 30,
            "An oversubscribed group refilled twice ahead of a waiting peer");
}

void check_paused_cancellation(const Decoder& decoder, Admissions& admissions) {
    admissions.clear();
    auto service = make_service(decoder, {false, 2, 0, decoder_default_max_num_batched_tokens});
    Gate incumbent_gate;
    auto incumbent = start_group(service, incumbent_gate, 0, 2);
    incumbent_gate.wait();
    admissions.wait(2);

    Gate poll_gate;
    auto paused = std::async(std::launch::async, [&] {
        int polls = 0;
        BatchCallbacks callbacks;
        callbacks.is_cancelled = [&] {
            if (++polls == 2) {
                require(poll_gate.hold(), "Cancellation callback was never released");
                return true;
            }
            return false;
        };
        return service.generate_batch(1, prompts(30, 2), callbacks);
    });
    poll_gate.wait();
    incumbent_gate.release.set_value();
    check_results(incumbent.get(), 10, 2);

    auto replacement = std::async(std::launch::async,
                                  [&] { return service.generate_batch(0, prompts(70, 2), {}); });
    const bool progressed = replacement.wait_for(500ms) == std::future_status::ready;
    poll_gate.release.set_value();
    require(!paused.get(), "Cancelled group returned a result");
    check_results(replacement.get(), 70, 2);
    const auto events = admissions.wait(4);
    require(progressed &&
                events == (std::vector<std::pair<int, int>>{{10, 0}, {11, 1}, {70, 0}, {71, 1}}),
            "A paused cancellation callback stranded available decoder lanes");
    check_results(service.generate_batch(1, prompts(90, 2), {}), 90, 2);
}

void check_scalar_reservation(const Decoder& decoder, Admissions& admissions) {
    admissions.clear();
    auto service = make_service(decoder, {false, 2, 0, decoder_default_max_num_batched_tokens});
    Gate gate;
    auto group = start_group(service, gate, 1, 4);
    gate.wait();
    admissions.wait(2);
    std::promise<void> reserved;
    auto scalar = std::async(std::launch::async, [&] {
        bool reported = false;
        DecoderCallbacks callbacks;
        callbacks.is_cancelled = [&] {
            if (!std::exchange(reported, true)) {
                reserved.set_value();
            }
            return false;
        };
        const auto item = prompts(99, 1).front();
        return service.generate(0, item.prompt, item.options, callbacks);
    });
    require(reserved.get_future().wait_for(5s) == std::future_status::ready,
            "Scalar did not reserve its busy physical lane");
    gate.release.set_value();
    check_results(group.get(), 10, 4);
    require(scalar.get().output_token_ids == std::vector{99, 1099}, "Wrong scalar output");
    const auto events = admissions.wait(5);
    const auto refill = std::find_if(events.begin() + 2, events.end(),
                                     [](const auto& event) { return event.second == 0; });
    require(refill != events.end() && refill->first == 99,
            "An indexed refill took a scalar's reserved lane");
}

void check_singleton_owner(const Decoder& decoder, Admissions& admissions) {
    admissions.clear();
    admissions.hold_first_lane = true;
    auto service = make_service(decoder, {false, 2, 0, decoder_default_max_num_batched_tokens});
    std::promise<void> peer_finished;
    auto const peer_finished_signal = peer_finished.get_future();
    auto group = std::async(std::launch::async, [&] {
        BatchCallbacks callbacks;
        callbacks.on_output = [&](std::size_t index, const DecoderResult&, bool terminal) {
            if (terminal && index == 1) {
                peer_finished.set_value();
            }
            return true;
        };
        return service.generate_batch(1, prompts(10, 2), callbacks);
    });
    require(admissions.wait(2) == (std::vector<std::pair<int, int>>{{10, 0}, {11, 1}}),
            "Indexed incumbent did not occupy both lanes");
    require(peer_finished_signal.wait_for(5s) == std::future_status::ready,
            "The non-owner lane did not finish");

    std::promise<void> polled;
    auto singleton = std::async(std::launch::async, [&] {
        int polls = 0;
        BatchCallbacks callbacks;
        callbacks.is_cancelled = [&] {
            if (++polls == 1) {
                polled.set_value();
            }
            return false;
        };
        return service.generate_batch(0, prompts(90, 1), callbacks);
    });
    require(polled.get_future().wait_for(5s) == std::future_status::ready,
            "One-item request did not start polling");
    const bool waited_for_owner = singleton.wait_for(150ms) == std::future_status::timeout;
    admissions.hold_first_lane = false;
    check_results(group.get(), 10, 2);
    check_results(singleton.get(), 90, 1);
    require(waited_for_owner && admissions.wait(3).back() == std::pair{90, 0},
            "One-item batch used another physical lane while its owner's lane was occupied");
}

}

namespace sglang {
std::string_view Tokenizer::piece([[maybe_unused]] TokenId id,
                                  [[maybe_unused]] bool skip_special) const {
    server::test::require(!model_, "Unexpected tokenizer in indexed admission fixture");
    std::abort();
}
}

namespace {
void script_indexed(Script& script, Admissions& admissions) {
    script.admit = [&](int slot, const auto& prompt, const auto& options, auto media,
                       const Lanes&) {
        require(media.value_or(0) == 0, "Unexpected multimodal admission");
        require(prompt.size() == 1 && options.max_new_tokens == 2, "Unexpected decoder admission");
        admissions.add(prompt.front(), slot);
        return TokenSequence{prompt.front(), 1000};
    };
    script.advance = [&](int slot, Lanes& lanes) {
        const auto& lane = lanes[slot];
        return slot != 0 || lane.tokens.first != 10 || lane.produced != 1 ||
               !admissions.hold_first_lane;
    };
}
}

int main(int argc, char* const* argv) try {
    Admissions admissions;
    Script script;
    script_indexed(script, admissions);
    const Decoder decoder({}, 0, false);
    if (argc == 2) {
        std::vector<std::array<std::uint8_t, 16>> devices(2);
        devices[0][0] = 1;
        devices[1][0] = 2;
        BatchService service(
            std::make_unique<SingleDeviceBatchExecutor>(
                decoder,
                BatchExecutor::Options{false, 2, 0, decoder_default_max_num_batched_tokens}),
            false, 0, decoder::LmCacheConfig{argv[1], "service", 2000}, devices, "service");
        check_results(service.generate_batch(0, prompts(90, 1), {}), 90, 1);
        return 0;
    }
    check_tickets();
    check_two_owners(decoder, admissions);
    check_refill(decoder, admissions);
    check_paused_cancellation(decoder, admissions);
    check_scalar_reservation(decoder, admissions);
    check_singleton_owner(decoder, admissions);
    std::cout << "Indexed capacity, refill fairness, cancellation progress "
                 "and reservations passed\n";
} catch (const std::exception& failure) {
    std::cerr << failure.what() << '\n';
    return 1;
}
