#include "sglang/generation_scheduler/testing/batch/fixtures/service_script.h"

#include <algorithm>
#include <array>
#include <iostream>
#include <sstream>
#include <span>
#include <stdexcept>
#include <utility>

namespace {

using Finish = sglang::DecoderFinishReason;
using sglang::server::test::Lane;
using sglang::server::test::Lanes;
using sglang::server::test::make_service;
using sglang::server::test::Script;
using sglang::server::test::Selection;
using sglang::server::test::TokenSequence;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

enum class Interrupt { none, callback, poll };

struct Scenario {
    const char* name{};
    Interrupt interrupt = Interrupt::none;
    std::size_t expected_count{};
    std::size_t expected_accepted{};
    Finish finish = Finish::length;
    bool scored = false;
};

bool check(const Scenario& scenario) {
    constexpr std::array sequence{100, 101, 102, 103, 104, 105};
    const auto expected = std::span{sequence}.first(scenario.expected_count);
    const bool seed_only = expected.size() == 1;
    sglang::DecoderOptions options;
    options.max_new_tokens = seed_only ? 1 : 6;
    if (scenario.scored)
        options.generated_top_logprobs = 1;
    std::vector<int> emitted;
    std::vector<std::shared_ptr<const sglang::DecoderTokenLogprobs>> scores;
    bool admitted = false;
    sglang::DecoderCallbacks callbacks;
    callbacks.on_admitted = [&] {
        require(!admitted, "Duplicate admission notification");
        admitted = true;
        return true;
    };
    const auto emit = [&](int token) {
        require(admitted, "Token callback before admission callback");
        emitted.push_back(token);
        return scenario.interrupt != Interrupt::callback || emitted.size() < expected.size();
    };
    callbacks.on_token = [&](int token) {
        require(!scenario.scored, "Scored token used the unscored callback");
        return emit(token);
    };
    callbacks.on_scored_token = [&](int token, const auto& score) {
        require(scenario.scored && score && score->selected.token_id == token &&
                    score->selected.value == -0.25F * static_cast<float>(token) &&
                    score->alternatives.size() == 1 && score->alternatives[0].token_id == token &&
                    score->alternatives[0].value == score->selected.value,
                "Missing or misordered score at token callback");
        scores.push_back(score);
        return emit(token);
    };
    callbacks.is_cancelled = [&] {
        return scenario.interrupt == Interrupt::poll && emitted.size() >= expected.size();
    };
    std::ostringstream const trace;
    auto* original = std::cerr.rdbuf(trace.rdbuf());
    sglang::DecoderResult result;
    try {
        const sglang::Decoder decoder("unused");
        auto service = make_service(
            decoder, {false, 4, 0, sglang::decoder_default_max_num_batched_tokens}, true, 4);
        result = service.generate(3, {7}, options, callbacks);
    } catch (...) {
        std::cerr.rdbuf(original);
        throw;
    }
    std::cerr.rdbuf(original);

    require(std::ranges::equal(emitted, expected) && result.output_token_ids == emitted,
            "Unexpected callback or result token IDs");
    require(scores == result.generated_logprobs &&
                scores.size() == (scenario.scored ? emitted.size() : 0),
            "Result score rows differ from committed callback score rows");
    require(result.finish_reason == scenario.finish, "Unexpected finish reason");
    require(result.mtp_drafted_tokens == (seed_only ? 0 : 4) &&
                result.mtp_rounds == (seed_only ? 0 : 1),
            "Unexpected proposal or round counters");
    const std::string observed = trace.str();
    const std::string round = "batch mtp slot=3 drafted=4 accepted=4 verified=5 "
                              "replayed=0 boundary=0\n";
    if (seed_only) {
        require(observed.find("batch mtp slot=") == std::string::npos &&
                    observed.find("batch verify lanes=0 rows=0 ") != std::string::npos,
                "Seed-only request performed verification");
    } else {
        require(observed.find("batch verify lanes=1 rows=5 ") != std::string::npos &&
                    observed.find(round) != std::string::npos &&
                    observed.find("batch mtp slot=") == observed.rfind("batch mtp slot="),
                "Missing committed-round scheduler trace");
    }
    const bool exact = result.mtp_accepted_tokens == scenario.expected_accepted;
    std::cout << scenario.name << " emitted=" << emitted.size()
              << " accepted=" << result.mtp_accepted_tokens
              << " expected=" << scenario.expected_accepted << ' ' << (exact ? "passed" : "failed")
              << '\n';
    return exact;
}

void check_media_callbacks() {
    const sglang::Decoder decoder("unused");
    auto service = make_service(
        decoder, {false, 4, 0, sglang::decoder_default_max_num_batched_tokens}, true, 4);
    sglang::DecoderOptions options;
    options.max_new_tokens = 1;
    const std::vector<sglang::DecoderMedia> media(1);
    constexpr std::size_t expanded_rows = 9;
    sglang::DecoderCallbacks single;
    std::optional<std::size_t> admitted;
    single.on_prompt_admitted = [&](std::size_t cached) {
        require(!admitted, "Duplicate media admission notification");
        admitted = cached;
        return true;
    };
    const auto result = service.generate(3, {7}, options, single, media, expanded_rows);
    require(admitted == 0 && result.cached_prompt_tokens == 0 &&
                result.output_token_ids == std::vector{100},
            "Uncached media admission or scalar output was lost");

    bool emitted = false;
    sglang::server::BatchCallbacks indexed;
    indexed.on_output = [&](std::size_t index, const sglang::DecoderResult& output, bool final) {
        require(!emitted && index == 0 && final && output.cached_prompt_tokens == 0 &&
                    output.output_token_ids == std::vector{100},
                "Unexpected indexed media output");
        emitted = true;
        return true;
    };
    sglang::server::BatchPrompt prompt;
    prompt.prompt = {7};
    prompt.options = std::move(options);
    prompt.legacy_media = std::make_shared<const std::vector<sglang::DecoderMedia>>(media);
    prompt.expanded_tokens = expanded_rows;
    const auto results = service.generate_batch(3, {prompt}, indexed);
    require(emitted && results && results->size() == 1 &&
                results->front().cached_prompt_tokens == 0 &&
                results->front().output_token_ids == std::vector{100},
            "Uncached media admission or indexed output was lost");
    std::cout << "Media admission and indexed output passed with LMCache disabled\n";
}

}

namespace {
void script_mtp(Script& script) {
    script.check = require;
    script.draft_rounds = true;
    script.start = [](const sglang::DecoderBatchOptions& options) {
        require(!options.cuda_graphs && options.max_lanes == 4 &&
                    options.prefix_cache_entries == 0 && options.max_num_batched_tokens == 32768,
                "Unexpected service scheduler configuration");
    };
    script.admit = [](int slot, const auto& prompt, const auto& options, auto media, const Lanes&) {
        require(!media || *media == 1, "Unexpected media count");
        require(slot == 3 && prompt == std::vector<int>{7} && options.mtp_steps == 4 &&
                    (options.max_new_tokens == 1 || options.max_new_tokens == 6),
                "Unexpected admission");
        return TokenSequence{100};
    };
    script.schedule = [](const Selection& selected, const Lanes& lanes, auto* stats) {
        require(selected == Selection{false, false, false, true} && lanes[3].live && stats,
                "Unexpected scheduler selection");
    };
    script.finish = [](int slot, const Lane&, sglang::DecoderBatchStep& step, auto* stats) {
        if (!step.decode) {
            stats->prefill_rows[slot] = 1;
            stats->target_rows = 1;
        } else {
            step.extra_token = 102;
            step.mtp_verified_rows = 5;
            stats->verification_lanes = 1;
            stats->verification_rows = 5;
            stats->target_rows = 5;
        }
    };
    script.cancel = [](int slot) { require(slot == 3, "Cancelled a retired slot"); };
    script.reset = [] { throw std::logic_error("Unexpected prefix cache reset"); };
}
}

int main() {
    try {
        Script script;
        script_mtp(script);
        require(sglang::DecoderOptions{}.max_num_batched_tokens == 32768,
                "Unexpected standalone decoder budget default");
        require(sglang::DecoderBatchOptions{}.max_num_batched_tokens == 32768,
                "Unexpected batch decoder budget default");
        const Scenario scenarios[]{
            {"seed only", Interrupt::none, 1, 0, Finish::length},
            {"callback false", Interrupt::callback, 2, 1, Finish::cancelled},
            {"mid-round cancel", Interrupt::poll, 3, 2, Finish::cancelled},
            {"full round", Interrupt::none, 6, 4, Finish::length},
            {"scored full round", Interrupt::none, 6, 4, Finish::length, true},
            {"scored callback false", Interrupt::callback, 3, 2, Finish::cancelled, true},
            {"scored mid-round cancel", Interrupt::poll, 4, 3, Finish::cancelled, true},
        };
        bool passed = true;
        for (const auto& scenario : scenarios) {
            passed = check(scenario) && passed;
        }
        check_media_callbacks();
        return passed ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 2;
    }
}
