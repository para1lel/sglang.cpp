#pragma once

#include "sglang/decoder_batch.h"
#include "sglang/server/batch_service.h"

#include <functional>
#include <mutex>
#include <optional>

namespace sglang::server::test {

using Selection = std::array<bool, decoder_batch_max_lanes>;
using Steps = std::array<DecoderBatchStep, decoder_batch_max_lanes>;

void require(bool condition, const char* message);
BatchService make_service(const Decoder& decoder, BatchExecutor::Options options,
                          bool trace = false, int mtp_steps = 0);

struct TokenSequence {
    int first = 0;
    int stride = 1;
};

struct Lane {
    TokenSequence tokens{};
    int produced = 0;
    DecoderOptions options;
    bool live = false;
};

using Lanes = std::array<Lane, decoder_batch_max_lanes>;

class Script {
  public:
    Script();
    ~Script();
    Script(const Script&) = delete;
    Script& operator=(const Script&) = delete;
    Script(Script&&) = delete;
    Script& operator=(Script&&) = delete;

    void (*check)(bool, const char*) = require;
    std::mutex* round_mutex = nullptr;
    bool draft_rounds = false;
    bool available = true;
    std::function<void(const DecoderBatchOptions&)> start;
    std::function<TokenSequence(int, const std::vector<int>&, const DecoderOptions&,
                                std::optional<std::size_t>, const Lanes&)>
        admit;
    std::function<void(const Selection&, const Lanes&, DecoderBatchStepStats*)> schedule;
    std::function<bool(int, Lanes&)> advance;
    std::function<void(int, const Lane&, DecoderBatchStep&, DecoderBatchStepStats*)> finish;
    std::function<void(const Selection&)> after_round;
    std::function<void(int)> cancel;
    std::function<void()> reset;

    static const Script& current();
};

}
