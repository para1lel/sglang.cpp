#include "sglang/generation_scheduler/testing/batch/fixtures/service_script.h"

#include "sglang/decoder_media.h"
#include "sglang/runtime/server/single_device_batch_executor.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <utility>

namespace sglang::server::test {
namespace {
const Script*& active_script() {
    static const Script* script = nullptr;
    return script;
}
}

void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << message << '\n';
        std::abort();
    }
}

BatchService make_service(const Decoder& decoder, BatchExecutor::Options options, bool trace,
                          int mtp_steps) {
    return {std::make_unique<SingleDeviceBatchExecutor>(decoder, options), trace, mtp_steps};
}

Script::Script() {
    require(active_script() == nullptr, "Overlapping scheduler scenarios");
    active_script() = this;
}

Script::~Script() {
    active_script() = nullptr;
}

const Script& Script::current() {
    require(active_script() != nullptr, "Decoder constructed outside a scheduler scenario");
    return *active_script();
}

}

namespace sglang {
namespace {
using namespace server::test;

std::shared_ptr<const DecoderTokenLogprobs> score(int token) {
    const DecoderLogprob value{token, -0.25F * static_cast<float>(token)};
    return std::make_shared<const DecoderTokenLogprobs>(DecoderTokenLogprobs{value, {value}});
}
}

struct DecoderBatch::State {
    const Script* script;
    int width;
    Lanes lanes{};

    int admit(int slot, std::vector<int>&& prompt, const DecoderOptions& options,
              std::optional<std::size_t> media);
};

int DecoderBatch::State::admit(int slot, std::vector<int>&& prompt, const DecoderOptions& options,
                               std::optional<std::size_t> media) {
    auto owned = std::move(prompt);
    try {
        auto& lane = lanes.at(slot);
        script->check(slot < width && !lane.live, "Admitted over a live decoder lane");
        lane = {script->admit(slot, owned, options, media, lanes), 0, options, true};
        return 0;
    } catch (...) {
        prompt = std::move(owned);
        throw;
    }
}

DecoderBatch::DecoderBatch([[maybe_unused]] const Decoder& decoder, DecoderBatchOptions options)
    : state_(new State{&Script::current(), options.max_lanes}) {
    const auto& script = *state_->script;
    if (script.start) {
        script.start(options);
    }
}

DecoderBatch::~DecoderBatch() = default;

int DecoderBatch::admit(int slot, std::vector<int>&& prompt, const DecoderOptions& options) {
    return state_->admit(slot, std::move(prompt), options, std::nullopt);
}

int DecoderBatch::admit_multimodal(int slot, std::vector<int>&& prompt,
                                   const DecoderOptions& options,
                                   const std::vector<DecoderMedia>& media) {
    return state_->admit(slot, std::move(prompt), options, media.size());
}

void DecoderBatch::cancel(int slot) {
    const auto& script = *state_->script;
    auto& lane = state_->lanes.at(slot);
    script.check(lane.live, "Cancelled a retired decoder lane");
    lane.live = false;
    if (script.cancel) {
        script.cancel(slot);
    }
}

bool DecoderBatch::available() const {
    return state_->script->available;
}

void DecoderBatch::reset_prefix_cache() {
    if (state_->script->reset) {
        state_->script->reset();
    }
}

namespace {
int emit_round(const Script& script, const Lane& lane, DecoderBatchStep& step) {
    const auto& options = lane.options;
    const int remaining = options.max_new_tokens - lane.produced;
    script.check(remaining > 0, "Selected a lane with no output budget");
    step.decode = lane.produced > 0;
    const bool drafted = script.draft_rounds && step.decode && remaining >= 5 &&
                         options.mtp_steps > 0 && !options.requires_target_only() &&
                         !options.label_token_ids;
    const int width = drafted ? 5 : 1;
    std::array<int, 5> ids{};
    for (int index = 0; index < width; ++index) {
        ids[index] = lane.tokens.first + (lane.tokens.stride * (lane.produced + index));
    }
    const bool terminal = remaining == width;
    const int cutoff = options.text_stop ? options.text_stop(ids.data(), width, terminal) : 0;
    const int emitted = cutoff != 0 ? cutoff : width;
    step.token = ids.front();
    if (drafted) {
        step.mtp_drafted_tokens = 4;
        step.mtp_accepted_tokens = std::min(4, emitted);
        step.extra_token_count = emitted - 1;
        std::copy_n(ids.begin() + 1, step.extra_token_count, step.extra_tokens.begin());
    }
    if (options.generated_top_logprobs == 1) {
        step.generated_logprobs = score(*step.token);
        for (int index = 0; index < step.extra_token_count; ++index) {
            step.extra_generated_logprobs[index] = score(step.extra_tokens[index]);
        }
    }
    if (cutoff != 0 || options.stops_at(*step.token)) {
        step.finish_reason = DecoderFinishReason::stop;
    } else if (terminal) {
        step.finish_reason = DecoderFinishReason::length;
    }
    return emitted;
}
}

Steps DecoderBatch::advance_chunked(const Selection& selected, DecoderBatchStepStats* stats) {
    const auto& script = *state_->script;
    auto& lanes = state_->lanes;
    std::unique_lock<std::mutex> lock;
    if (script.round_mutex != nullptr) {
        lock = std::unique_lock(*script.round_mutex);
    }
    if (script.schedule) {
        script.schedule(selected, lanes, stats);
    }
    Steps steps{};
    for (int slot = 0; slot < decoder_batch_max_lanes; ++slot) {
        if (!selected[slot]) {
            continue;
        }
        auto& lane = lanes[slot];
        script.check(lane.live, "Selected a retired decoder lane");
        if (script.advance && !script.advance(slot, lanes)) {
            continue;
        }
        auto& step = steps[slot];
        lane.produced += emit_round(script, lane, step);
        if (step.finish_reason) {
            lane.live = false;
        }
        if (script.finish) {
            script.finish(slot, lane, step, stats);
        }
    }
    if (script.after_round) {
        script.after_round(selected);
    }
    return steps;
}

}
