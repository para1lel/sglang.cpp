#include "sglang/api_protocols/testing/chat/clock.h"

#include "sglang/decoder_batch.h"
#ifdef SGLANG_TEST_BACKEND_POLICY
    #include "sglang/runtime/backend/cuda_backend_policy.h"
#endif
#include "sglang/parallel/counters.h"
#include "sglang/runtime/cache/prefix_payload.h"
#include "sglang/tokenizer/tokenizer.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>

namespace sglang {
namespace {

constexpr std::array<int, 7> sequence{172, 253, 239, 102, 32, 248046, 33};
constexpr std::array<int, 7> sampling_sequence{32, 248046, 33, 248044, 34, 35, 36};
constexpr std::size_t han_partial_prompt_tokens = 41;

void validate_token_ids(const std::vector<int>& prompt, const DecoderOptions& options,
                        TokenId vocabulary = model_vocab_size) {
    const auto valid = [vocabulary](int token) {
        return token >= 0 && static_cast<TokenId>(token) < vocabulary;
    };
    if (prompt.empty() || !std::all_of(prompt.begin(), prompt.end(), valid)) {
        throw std::invalid_argument("Prompt must contain token IDs in [0, 248320)");
    }
    if (options.stop_token_id && !valid(*options.stop_token_id)) {
        throw std::invalid_argument("Stop token ID falls outside the vocabulary");
    }
}

bool sampling_probe() {
    return std::getenv("SGLANG_TEST_SAMPLING_RECEIPTS") != nullptr;
}

void record_sampling(const DecoderOptions& options, std::size_t prompt_size) {
    if (!sampling_probe()) {
        return;
    }
    std::ostringstream output;
    output << std::setprecision(std::numeric_limits<double>::max_digits10)
           << "cpu sampling {\"temperature\":" << options.temperature
           << ",\"top_k\":" << options.top_k << ",\"top_p\":" << options.top_p
           << ",\"min_p\":" << options.min_p
           << ",\"frequency_penalty\":" << options.frequency_penalty
           << ",\"presence_penalty\":" << options.presence_penalty
           << ",\"repetition_penalty\":" << options.repetition_penalty
           << ",\"minimum\":" << options.min_new_tokens << ",\"budget\":" << options.max_new_tokens
           << ",\"seed\":";
    if (options.seed) {
        output << *options.seed;
    } else {
        output << "null";
    }
    output << ",\"sampled\":" << (options.samples() ? "true" : "false")
           << ",\"prompt_tokens\":" << prompt_size << ",\"stops\":[";
    std::vector<int> stops(options.additional_stop_token_ids.begin(),
                           options.additional_stop_token_ids.end());
    if (options.stop_token_id) {
        stops.push_back(*options.stop_token_id);
    }
    std::sort(stops.begin(), stops.end());
    stops.erase(std::unique(stops.begin(), stops.end()), stops.end());
    stops.erase(std::remove_if(stops.begin(), stops.end(),
                               [&](const auto token) { return !options.stops_at(token); }),
                stops.end());
    for (std::size_t index = 0; index < stops.size(); ++index) {
        output << (index == 0 ? "" : ",") << stops[index];
    }
    output << "],\"logit_bias\":[";
    if (options.logit_bias) {
        const auto& entries = *options.logit_bias;
        for (std::size_t index = 0; index < entries.size(); ++index) {
            const auto [token, bias] = entries[index];
            output << (index == 0 ? "" : ",") << '[' << token << ',' << bias << ']';
        }
    }
    output << "]}\n";
    std::cerr << output.str();
}

std::map<std::int64_t, std::vector<int>> read_id_scripts(const char* variable) {
    std::map<std::int64_t, std::vector<int>> scripts;
    const auto* path = std::getenv(variable);
    if (path == nullptr) {
        return scripts;
    }
    std::ifstream input(path);
    for (std::string line; std::getline(input, line);) {
        std::istringstream values(line);
        std::int64_t seed = 0;
        std::vector<int> ids;
        if (!(values >> seed)) {
            throw std::runtime_error("Missing scripted output seed");
        }
        for (int id = 0; values >> id;) {
            ids.push_back(id);
        }
        if (!values.eof() || ids.empty() || !scripts.emplace(seed, std::move(ids)).second) {
            throw std::runtime_error("Invalid scripted output token IDs");
        }
    }
    if (!input.eof() || scripts.empty()) {
        throw std::runtime_error("Cannot read scripted chat outputs");
    }
    return scripts;
}

const std::vector<int>* scripted_output(const DecoderOptions& options) {
    static const auto scripts = read_id_scripts("SGLANG_TEST_CHAT_OUTPUT_IDS");
    const auto found = scripts.find(options.seed.value_or(0));
    return found == scripts.end() ? nullptr : &found->second;
}

const std::vector<int>* scripted_top_ids(int token) {
    static const auto scripts = read_id_scripts("SGLANG_TEST_CHAT_TOP_IDS");
    const auto found = scripts.find(token);
    return found == scripts.end() ? nullptr : &found->second;
}

struct Lane {
    Lane(DecoderOptions generation, std::size_t tokens_in_prompt)
        : options(std::move(generation)), prompt_size(tokens_in_prompt) {
    }

    DecoderOptions options;
    std::size_t prompt_size;
    const std::vector<int>* script = scripted_output(options);
    int tokens = 0;
    bool health = false;
    std::shared_ptr<const DecoderPromptLogprobs> prompt_scores = nullptr;
    std::vector<int> resident_prompt;

    bool prefix_restore_pending = false;
    DecoderBatchStep step() {
        if (tokens == options.max_new_tokens) {
            return {std::nullopt, DecoderFinishReason::length, false};
        }
        const auto offset =
            prompt_size == han_partial_prompt_tokens
                ? 0
                : ((prompt_size % sequence.size()) + sequence.size() - (17 % sequence.size()));
        const auto index = (static_cast<std::size_t>(tokens) + offset) % sequence.size();
        auto token = sequence[index];
        if (script != nullptr) {
            token = script->at(static_cast<std::size_t>(tokens) % script->size());
        } else if (sampling_probe()) {
            token = sampling_sequence[static_cast<std::size_t>(tokens) % sampling_sequence.size()];
        }
        ++tokens;
        DecoderBatchStep step{
            token,
            tokens == options.max_new_tokens ? std::optional{DecoderFinishReason::length}
                                             : std::nullopt,
            true,
        };
        if (options.stops_at(token)) {
            step.finish_reason = DecoderFinishReason::stop;
        }
        if (options.generated_top_logprobs >= 0) {
            const DecoderLogprob selected{token, -0.25F * static_cast<float>(tokens)};
            std::vector<DecoderLogprob> alternatives;
            const auto* top_ids = scripted_top_ids(token);
            for (int rank = 0; rank < options.generated_top_logprobs; ++rank) {
                auto id = rank == 0 ? token : rank;
                if (top_ids != nullptr) {
                    id = top_ids->at(static_cast<std::size_t>(rank));
                }
                alternatives.push_back({id, selected.value - static_cast<float>(rank)});
            }
            step.generated_logprobs = std::make_shared<const DecoderTokenLogprobs>(
                DecoderTokenLogprobs{selected, std::move(alternatives)});
        }
        return step;
    }

    void apply_text_stop(DecoderBatchStep& result) {
        if (!options.text_stop || !result.token)
            return;
        std::array<int, decoder_max_mtp_steps + 1> ids{};
        ids.front() = *result.token;
        std::copy_n(result.extra_tokens.begin(), result.extra_token_count, ids.begin() + 1);
        const int count = result.extra_token_count + 1;
        const int cutoff = options.text_stop(ids.data(), count, result.finish_reason.has_value());
        if (cutoff != 0) {
            tokens -= count - cutoff;
            result.extra_token_count = cutoff - 1;
            result.finish_reason = DecoderFinishReason::stop;
        }
    }

    DecoderBatchStep advance() {
        const bool speculative = (script != nullptr) && tokens != 0 && options.mtp_steps > 0 &&
                                 (std::getenv("SGLANG_TEST_SCRIPTED_MTP") != nullptr);
        auto result = step();
        result.prompt_logprobs = std::exchange(prompt_scores, nullptr);
        if (options.label_token_ids) {
            std::vector<double> scores;
            scores.reserve(options.label_token_ids->size());
            for (std::size_t index = 0; index < options.label_token_ids->size(); ++index) {
                scores.push_back(-2.0 - static_cast<double>(index));
            }
            result.label_logprobs = std::make_shared<const std::vector<double>>(std::move(scores));
        }
        if (!speculative || !result.token || result.finish_reason) {
            apply_text_stop(result);
            return result;
        }
        result.mtp_drafted_tokens = options.mtp_steps;
        while (result.extra_token_count < options.mtp_steps && !result.finish_reason) {
            const auto extra = step();
            if (!extra.token) {
                throw std::bad_optional_access{};
            }
            result.extra_tokens[result.extra_token_count++] = *extra.token;
            result.extra_generated_logprobs[result.extra_token_count - 1] =
                extra.generated_logprobs;
            result.finish_reason = extra.finish_reason;
        }
        apply_text_stop(result);
        if (result.extra_token_count != 0)
            result.extra_token = result.extra_tokens.front();
        result.mtp_accepted_tokens = 1 + result.extra_token_count;
        std::cerr << ("cpu scripted mtp tokens=" + std::to_string(result.mtp_accepted_tokens) +
                      " terminal=" +
                      std::to_string(static_cast<int>(result.finish_reason.has_value())) + '\n');
        return result;
    }
};

std::shared_ptr<const DecoderPromptLogprobs> scripted_prompt_scores(const std::vector<int>& prompt,
                                                                    const DecoderOptions& options) {
    auto scores = std::make_shared<DecoderPromptLogprobs>();
    for (std::size_t index = options.prompt_logprob_start + 1; index < prompt.size(); ++index) {
        DecoderTokenLogprobs row{{prompt[index], -1.5F * static_cast<float>(index)}, {}};
        for (int rank = 0; rank < options.generated_top_logprobs; ++rank) {
            row.alternatives.push_back({32 + rank, -0.125F * static_cast<float>(rank + 1)});
        }
        scores->push_back(std::make_shared<const DecoderTokenLogprobs>(std::move(row)));
    }
    return scores;
}

bool health_control(std::string_view name) {
    const auto* path = std::getenv("SGLANG_TEST_HEALTH_CONTROL");
    return (path != nullptr) && std::filesystem::exists(std::filesystem::path(path) / name);
}

}

struct Decoder::Model {
    TokenId vocabulary = model_vocab_size;
    std::string_view accelerator;
    bool b200_operators = false;
    bool int8_draft_head = false;
    bool certified_vocab = false;
    int paired_prefill_threshold = 256;
    std::optional<int> cuda_device;
#ifdef SGLANG_TEST_BACKEND_POLICY
    decoder::CudaBackendPolicy backend{};
#endif
};
struct Decoder::TpRuntime {
    decoder::TpArCounters counters{};
};
Decoder::Decoder(const std::filesystem::path& checkpoint, int cuda_device, bool enable_mtp,
                 int tensor_parallel, [[maybe_unused]] DecoderMemoryOptions memory)
    : Decoder(checkpoint, cuda_device, enable_mtp) {
    if (tensor_parallel != 1)
        throw std::invalid_argument("CPU decoder fixture supports one rank");
}

const decoder::TpRuntimeInfo* Decoder::tensor_parallel_info() const {
    return tp_ ? &tp_info_ : nullptr;
}

Decoder::Decoder([[maybe_unused]] const std::filesystem::path& checkpoint,
                 [[maybe_unused]] int cuda_device, [[maybe_unused]] bool enable_mtp)
    : model_(std::make_unique<Model>()) {
}
Decoder::~Decoder() = default;

decoder::TpArCounters Decoder::tp_ar_counters() const {
    return tp_ ? tp_->counters : decoder::TpArCounters{};
}

std::string_view Decoder::accelerator_name() const {
    return model_->accelerator;
}

#ifdef SGLANG_TEST_CUDA_DEVICE_FOR_RANK
std::optional<int> Decoder::cuda_device_for_rank(int rank) const {
    return rank == 0 ? model_->cuda_device : std::nullopt;
}
#endif

#ifdef SGLANG_TEST_BACKEND_POLICY
const decoder::CudaBackendPolicy& Decoder::backend_policy() const {
    return model_->backend;
}
#endif

bool Decoder::uses_b200_operators() const {
    return model_->b200_operators;
}

bool Decoder::has_int8_draft_head() const {
    return model_->int8_draft_head;
}

bool Decoder::has_certified_vocab() const {
    return model_->certified_vocab;
}

#ifdef SGLANG_TEST_PAIRED_PREFILL_THRESHOLD
int Decoder::paired_prefill_threshold() const {
    return model_->paired_prefill_threshold;
}
#endif

DecoderResult Decoder::generate(const std::vector<int>& prompt, const DecoderOptions& options,
                                const DecoderCallbacks& callbacks) const {
    validate_token_ids(prompt, options, model_->vocabulary);
    record_sampling(options, prompt.size());
    Lane lane{options, prompt.size()};
    DecoderResult result;
    while (true) {
        if (callbacks.is_cancelled && callbacks.is_cancelled()) {
            result.finish_reason = DecoderFinishReason::cancelled;
            return result;
        }
        auto step = lane.step();
        lane.apply_text_stop(step);
        if (step.token) {
            result.output_token_ids.push_back(*step.token);
            if (callbacks.on_token && !callbacks.on_token(*step.token)) {
                result.finish_reason = DecoderFinishReason::cancelled;
                return result;
            }
        }
        if (step.finish_reason) {
            result.finish_reason = *step.finish_reason;
            return result;
        }
    }
}

namespace {

struct ResidentPrompt {
    std::string salt;
    std::vector<int> tokens;
};

class ResidentPrompts {
  public:
    explicit ResidentPrompts(const DecoderBatchOptions& options);
    int read(const std::vector<int>& prompt, Lane& lane);
    void publish(Lane& lane, DecoderBatchStep& output);
    DecoderPrefixCacheStats stats() const;
    void reset();

  private:
    int capacity_;
    std::deque<ResidentPrompt> prompts_;
    DecoderPrefixCacheStats stats_{};
};

ResidentPrompts::ResidentPrompts(const DecoderBatchOptions& options)
    : capacity_(options.prefix_gqa_pages > 0 ? options.prefix_gqa_pages : decoder_batch_max_lanes) {
    if (!options.resident_prefix_cache) {
        capacity_ = 0;
    }
    stats_.gqa_page_capacity = capacity_;
}

int ResidentPrompts::read(const std::vector<int>& prompt, Lane& lane) {
    constexpr auto chunk = static_cast<std::size_t>(decoder::prefix_gqa_chunk_tokens);
    const auto rows = prompt.size() / chunk * chunk;
    if (capacity_ == 0 || rows == 0 || lane.options.score_prompt) {
        return 0;
    }
    lane.resident_prompt.assign(prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(rows));
    std::size_t cached = 0;
    for (const auto& source : prompts_) {
        if (source.salt == lane.options.prefix_cache_salt && source.tokens.size() <= rows &&
            std::equal(source.tokens.begin(), source.tokens.end(), prompt.begin())) {
            cached = std::max(cached, source.tokens.size());
        }
    }
    stats_.hits += static_cast<std::uint64_t>(cached != 0);
    stats_.cached_tokens += cached;
    stats_.prefill_tokens += prompt.size() - cached;
    return static_cast<int>(cached);
}

void ResidentPrompts::publish(Lane& lane, DecoderBatchStep& output) {
    if (lane.resident_prompt.empty() || output.finish_reason == DecoderFinishReason::cancelled) {
        return;
    }
    if (lane.options.claim_completion && !lane.options.claim_completion()) {
        output.finish_reason = DecoderFinishReason::cancelled;
        return;
    }
    if (std::ranges::any_of(prompts_, [&](const ResidentPrompt& prompt) {
            return prompt.salt == lane.options.prefix_cache_salt &&
                   prompt.tokens == lane.resident_prompt;
        })) {
        return;
    }
    if (prompts_.size() == static_cast<std::size_t>(capacity_)) {
        prompts_.pop_front();
        ++stats_.evictions;
    }
    prompts_.push_back({lane.options.prefix_cache_salt, std::move(lane.resident_prompt)});
    ++stats_.stores;
}

DecoderPrefixCacheStats ResidentPrompts::stats() const {
    auto result = stats_;
    result.entries = static_cast<int>(prompts_.size());
    return result;
}

void ResidentPrompts::reset() {
    prompts_.clear();
    stats_ = {};
    stats_.gqa_page_capacity = capacity_;
}

}

struct DecoderBatch::State {
    explicit State(const DecoderBatchOptions& options) : prefix_cache(options) {
    }

    std::array<std::optional<Lane>, decoder_batch_max_lanes> lanes;
    ResidentPrompts prefix_cache;
    bool available = true;
};

DecoderBatch::DecoderBatch([[maybe_unused]] const Decoder& decoder, DecoderBatchOptions options)
    : state_(std::make_unique<State>(options)) {
    std::cerr << (options.cuda_graphs ? "cpu batch cuda_graphs=1\n" : "cpu batch cuda_graphs=0\n");
}

DecoderBatch::~DecoderBatch() = default;

int DecoderBatch::admit(int slot, const std::vector<int>& prompt, const DecoderOptions& options) {
    validate_token_ids(prompt, options);
    auto& lane = state_->lanes.at(slot);
    if (lane) {
        throw std::logic_error("Invalid CPU lane admission");
    }
    const auto* rejected_seed = std::getenv("SGLANG_TEST_BATCH_ADMISSION_FAILURE");
    if ((rejected_seed != nullptr) && options.seed &&
        std::to_string(*options.seed) == rejected_seed) {
        std::cerr << ("cpu reject seed=" + std::to_string(*options.seed) + '\n');
        if (std::getenv("SGLANG_TEST_BATCH_ADMISSION_RETRYABLE") != nullptr) {
            throw DecoderCapacityError("Injected batch admission failure", true);
        }
        throw DecoderCapacityError("Injected batch admission failure", false);
    }
    const bool health = (std::getenv("SGLANG_TEST_HEALTH_CONTROL") != nullptr) &&
                        prompt.size() == 1 && prompt.front() == 0;
    if (health) {
        std::cerr << "cpu health prompt=0\n";
        if (health_control("reject")) {
            throw DecoderCapacityError("Injected health admission failure", false);
        }
    }
    lane.emplace(options, prompt.size());
    lane->health = health;
    if (options.score_prompt) {
        lane->prompt_scores = scripted_prompt_scores(prompt, options);
    }
    record_sampling(options, prompt.size());
    std::cerr << ("cpu admit slot=" + std::to_string(slot) +
                  " prompt=" + std::to_string(prompt.size()) +
                  " budget=" + std::to_string(options.max_new_tokens) + '\n');
    return state_->prefix_cache.read(prompt, *lane);
}

int DecoderBatch::admit(int slot, std::vector<int>&& prompt, const DecoderOptions& options) {
    const auto cached = admit(slot, prompt, options);
    auto consumed = std::move(prompt);
    consumed.clear();
    prompt = std::move(consumed);
    return cached;
}

#ifdef SGLANG_TEST_BATCH_MEDIA
int DecoderBatch::admit_multimodal(int slot, std::vector<int>&& prompt,
                                   const DecoderOptions& options,
                                   const std::vector<DecoderMedia>& media) {
    if (!media.empty()) {
        throw std::logic_error("The CPU decoder does not accept media");
    }
    return admit(slot, std::move(prompt), options);
}
#endif

void DecoderBatch::cancel(int slot) {
    auto& lane = state_->lanes.at(slot);
    if (!lane) {
        throw std::logic_error("Cancelling an empty CPU lane");
    }
    std::cerr << ("cpu cancel slot=" + std::to_string(slot) +
                  " prompt=" + std::to_string(lane->prompt_size) +
                  " budget=" + std::to_string(lane->options.max_new_tokens) + '\n');
    lane.reset();
}

namespace {

bool wait_for_step_gate(const Lane& lane) {
    const auto* gate = std::getenv("SGLANG_TEST_BATCH_STEP_GATE");
    const auto* gate_unseeded = std::getenv("SGLANG_TEST_BATCH_STEP_GATE_UNSEEDED");
    if (gate == nullptr ||
        (lane.options.seed != -41 && (gate_unseeded == nullptr || lane.options.seed))) {
        return false;
    }
    return !std::filesystem::exists(std::string(gate) + "." + std::to_string(lane.tokens));
}

bool wait_for_lane(const Lane& lane, bool& available, DecoderBatchStep& result) {
    const auto* failure = std::getenv("SGLANG_TEST_MESSAGES_FAILURE_AFTER");
    if ((failure != nullptr) && std::to_string(lane.tokens) == failure) {
        available = false;
        throw std::runtime_error("Injected Messages decoder failure");
    }
    if (lane.health && !health_control("release")) {
        return true;
    }
    if (lane.health && health_control("fail")) {
        available = false;
        throw std::runtime_error("Injected permanent health decoder failure");
    }
    if (lane.health && health_control("finish-empty")) {
        result.finish_reason = DecoderFinishReason::length;
        return true;
    }
    return wait_for_step_gate(lane);
}

}

std::array<DecoderBatchStep, decoder_batch_max_lanes>
DecoderBatch::advance_chunked(const std::array<bool, decoder_batch_max_lanes>& selected,
                              [[maybe_unused]] DecoderBatchStepStats* stats) {
    std::this_thread::sleep_for(std::chrono::milliseconds(3));
    std::array<DecoderBatchStep, decoder_batch_max_lanes> result{};
    bool has_greedy = false;
    bool has_sampled = false;
    for (std::size_t slot = 0; slot < selected.size(); ++slot) {
        if (!selected[slot]) {
            continue;
        }
        auto& lane = state_->lanes[slot];
        if (!lane) {
            throw std::logic_error("Selected an empty CPU lane");
        }
        if (wait_for_lane(*lane, state_->available, result[slot])) {
            if (result[slot].finish_reason) {
                lane.reset();
            }
            continue;
        }
        has_greedy |= !lane->options.samples();
        has_sampled |= lane->options.samples();
        if (test::simulate_stream_clock() && lane->tokens != 0) {
            test::advance_stream_clock();
        }
        result[slot] = lane->advance();
        if (lane->health && result[slot].token) {
            std::cerr << "cpu health token\n";
        }
        if (result[slot].finish_reason) {
            state_->prefix_cache.publish(*lane, result[slot]);
            if (sampling_probe()) {
                std::cerr << ("cpu finish budget=" + std::to_string(lane->options.max_new_tokens) +
                              '\n');
            }
            lane.reset();
        }
    }
    if (sampling_probe() && has_greedy && has_sampled) {
        std::cerr << "cpu sampling mixed step\n";
    }
    return result;
}

std::size_t DecoderBatch::request_device_allocation_bytes() const {
    return std::count_if(state_->lanes.begin(), state_->lanes.end(),
                         [](const auto& lane) { return lane.has_value(); });
}

bool DecoderBatch::available() const {
    return state_->available;
}

DecoderPrefixCacheStats DecoderBatch::prefix_cache_stats() const {
    return state_->prefix_cache.stats();
}

bool DecoderBatch::prefix_backup_pending() const {
    const auto stats = prefix_cache_stats();
    return stats.backups_started > stats.backups_completed + stats.backups_failed;
}

void DecoderBatch::reset_prefix_cache() {
    if (request_device_allocation_bytes() != 0) {
        throw std::logic_error("Cannot reset prefix cache with active CPU lanes");
    }
    state_->prefix_cache.reset();
}

bool DecoderBatch::prefix_restore_waiting(int slot) const {
    if (slot < 0 || std::cmp_greater_equal(slot, state_->lanes.size())) {
        return false;
    }
    const auto& lane = state_->lanes[slot];
    return lane && lane->prefix_restore_pending;
}

DecoderBatchPrefixUpdate DecoderBatch::poll_prefix(int slot) {
    if (slot < 0 || std::cmp_greater_equal(slot, state_->lanes.size())) {
        throw std::logic_error("Unexpected CPU prefix transfer");
    }
    auto& requested = state_->lanes[slot];
    if (!requested || !requested->prefix_restore_pending) {
        throw std::logic_error("Unexpected CPU prefix transfer");
    }
    requested->prefix_restore_pending = false;
    return {.pending = false, .restored = std::nullopt};
}

void DecoderBatch::release_retired_allocations() {
}

}
