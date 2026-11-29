#pragma once

#include "sglang/generation_scheduler/testing/batch/fixtures/service_script.h"

#include <condition_variable>
#include <functional>
#include <future>
#include <mutex>

namespace sglang::server::mailbox_fixture {

using test::require;
using test::Selection;

void check_progress();
std::future<DecoderResult> start_request(BatchService& service, int slot, std::vector<int> prompt,
                                         DecoderOptions options = DecoderOptions(),
                                         DecoderCallbacks callbacks = DecoderCallbacks(),
                                         BatchRequestId* id = nullptr);

struct Barrier {
    bool entered = false;
    bool released = false;
};

struct ServiceOptions {
    int prefix_entries = 0;
    int mtp_steps = 4;
    bool trace = false;
    bool resident_prefix = false;
};

struct Fixture {
    test::Script script;
    std::mutex mutex;
    std::condition_variable changed;
    Barrier seed;
    Barrier writer;
    Barrier peer;
    Barrier fault;
    Barrier before_claim;
    Barrier after_claim;
    Barrier prefill_admit;
    Barrier prefill_advance;
    Barrier capacity_rejected;
    std::array<Barrier, decoder_batch_max_lanes> consumers{};
    std::array<int, decoder_batch_max_lanes> admissions{};
    std::vector<int> admission_order;
    std::vector<Selection> prefill_grants;
    std::vector<int> capacity_admissions;
    int capacity_rejections = 0;
    bool limit_capacity = false;
    bool exhaust_capacity = false;
    bool inspect_prefill = false;
    int hold_prefill_slot = 0;
    int fail_admission_slot = -1;
    int primary_steps = 0;
    int fail_at = 0;
    int cancels = 0;
    bool arbitrate_completion = false;
    bool fail_after_claim = false;
    bool permanent = false;

    explicit Fixture(int lanes = 4);
    BatchService start(ServiceOptions options = ServiceOptions()) const;

    void await(std::unique_lock<std::mutex>& lock, const std::function<bool()>& ready,
               const char* message = "Timed out at a decoder or writer barrier");
    void wait_for(const Barrier& barrier);
    void wait_for(const std::function<bool()>& ready);
    void hold(std::unique_lock<std::mutex>& lock, Barrier& barrier);
    void await(std::unique_lock<std::mutex>& lock, const Barrier& barrier);
    void hold(Barrier& barrier);
    void release(Barrier& barrier);

  private:
    const Decoder decoder{{}, 0, true};
    const int max_lanes;
    test::TokenSequence admit(int slot, const std::vector<int>& prompt, const test::Lanes& lanes);
    void claim_completion(const std::function<bool()>& claim, DecoderBatchStep& step);
};

}
