#include "sglang/decoder_batch.h"

#define SGLANG_TEST_PLUGIN_FIXTURE "sglang/testing/model_execution_fixture.h"
#if __has_include(SGLANG_TEST_PLUGIN_FIXTURE)
    #include SGLANG_TEST_PLUGIN_FIXTURE
extern "C" const SglangPluginV1* sglang_cuda_execution_test_plugin_v1();
#endif

#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sglang::decoder {
class TensorParallel;
}

namespace {

using namespace sglang;
using namespace sglang::decoder;
using Clock = std::chrono::steady_clock;
using Selection = std::array<bool, decoder_batch_max_lanes>;

struct ReplayCounts {
    int submissions = 0;
    int rows = 0;
    int collectives = 0;
    int two_shot = 0;
};

struct GraphProbe {
    ReplayCounts counts;
};

GraphProbe& graph_probe() {
    static GraphProbe probe;
    return probe;
}

struct ReplayCase {
    int world;
    int width;
    int depth;
    bool sample;
    bool graphs;
    std::string_view shape;
};

struct Admission {
    int slot;
    int length;
};

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

void cuda_check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

std::uint64_t device_clock() {
    using Timestamp = std::uint64_t (*)();
    static const auto timestamp =
        reinterpret_cast<Timestamp>(dlsym(RTLD_DEFAULT, "batch_graph_activity_timestamp"));
    return timestamp != nullptr ? timestamp() : 0;
}

void trace_devices(int world) {
    using Identify = std::uint32_t (*)();
    const auto identify =
        reinterpret_cast<Identify>(dlsym(RTLD_DEFAULT, "batch_graph_activity_device"));
    if (identify == nullptr)
        return;
    int caller = -1;
    cuda_check(cudaGetDevice(&caller), "Identify trace caller");
    for (int rank = 0; rank < world; ++rank) {
        cuda_check(cudaSetDevice(rank), "Select trace rank");
        std::cout << "device\t" << rank << '\t' << identify() << '\n';
    }
    cuda_check(cudaSetDevice(caller), "Restore trace caller device");
}

void memory(const char* stage, int index, const ReplayCase& config, std::size_t requests) {
    int caller = -1;
    cuda_check(cudaGetDevice(&caller), "Identify memory snapshot caller");
    for (int rank = 0; rank < config.world; ++rank) {
        cuda_check(cudaSetDevice(rank), "Select memory snapshot rank");
        std::size_t free = 0;
        std::size_t total = 0;
        cuda_check(cudaMemGetInfo(&free, &total), "Read rank memory snapshot");
        std::cout << "memory\t" << stage << '\t' << index << '\t' << rank << '\t' << requests
                  << '\t' << free << '\t' << total << '\n';
    }
    cuda_check(cudaSetDevice(caller), "Restore memory snapshot caller");
}

int prompt_length(std::string_view shape, int ordinal) {
    if (shape == "short")
        return 127 + (ordinal % 3);
    if (shape == "split")
        return 2039 + (ordinal % 3);
    if (shape == "edge")
        return 32761 + (ordinal % 3);
    if (shape == "max")
        return 262144 - 26;
    if (shape == "mixed-max") {
        if (ordinal == 0)
            return 262144 - 26;
        if (ordinal <= 2)
            return 32760 + ordinal;
        return 127 + (ordinal % 3);
    }
    constexpr std::array lengths{32761, 127, 32771, 128, 16382};
    return lengths[ordinal % lengths.size()];
}

std::uint32_t bits(const Selection& selection) {
    std::uint32_t result = 0;
    for (int slot = 0; slot < decoder_batch_max_lanes; ++slot) {
        if (selection[slot])
            result |= std::uint32_t{1} << static_cast<unsigned>(slot);
    }
    return result;
}

constexpr int output_budget = 26;

void admit(DecoderBatch& runner, Admission admission, const ReplayCase& config) {
    const int slot = admission.slot;
    const int length = admission.length;
    constexpr std::array pool{
        13,   198, 279,  826,   760, 6511, 314, 9338, 369,
        1570, 315, 4950, 31784, 303, 806,  352, 952,  969,
    };
    std::vector<int> tokens;
    tokens.reserve(length);
    for (int row = 0; row < length; ++row) {
        tokens.push_back(pool[(row + (slot * 3)) % pool.size()]);
    }
    DecoderOptions options;
    options.max_new_tokens = output_budget;
    options.mtp_steps = config.depth;
    options.ignore_eos = true;
    if (config.sample) {
        options.temperature = 0.8;
        options.top_k = 12;
        options.seed = 7103 + slot;
    }
    require(runner.admit(slot, std::move(tokens), options) == 0,
            "Cold graph fixture admission reused a prefix");
    std::cout << "admit\t" << slot << '\t' << length << '\t' << output_budget << '\n';
}

struct Prefill {
    std::array<DecoderBatchStep, decoder_batch_max_lanes> output;
    DecoderBatchStepStats stats;
};

Prefill prefill(DecoderBatch& runner, Selection pending,
                const std::array<int, decoder_batch_max_lanes>& lengths) {
    Prefill result{};
    while (bits(pending) != 0) {
        DecoderBatchStepStats stats;
        auto rows = runner.advance_chunked(pending, &stats);
        result.stats.target_rows += stats.target_rows;
        result.stats.peak_request_bytes =
            std::max(result.stats.peak_request_bytes, stats.peak_request_bytes);
        result.stats.prefill_workspace_bytes =
            std::max(result.stats.prefill_workspace_bytes, stats.prefill_workspace_bytes);
        require(stats.graph_slots == 0 && stats.verification_graph_slots == 0 &&
                    stats.verification_lanes == 0 && stats.verification_rows == 0,
                "Prompt prefill entered a decode or verification graph");
        bool advanced = false;
        for (int slot = 0; slot < decoder_batch_max_lanes; ++slot) {
            auto& row = rows[slot];
            if (!pending[slot]) {
                require(stats.prefill_rows[slot] == 0 && !row.token && !row.decode &&
                            !row.finish_reason,
                        "Inactive slot advanced during prefill");
                continue;
            }
            require(!row.decode && !row.finish_reason && !row.sampling_failed &&
                        !row.constraint_failed,
                    "Prompt prefill did not complete normally");
            result.stats.prefill_rows[slot] += stats.prefill_rows[slot];
            const int covered = result.stats.prefill_rows[slot];
            require(covered <= lengths[slot] && row.token.has_value() == (covered == lengths[slot]),
                    "First token did not follow complete prompt prefill");
            advanced |= stats.prefill_rows[slot] > 0;
            if (row.token) {
                pending[slot] = false;
                result.output[slot] = std::move(row);
            }
        }
        require(advanced, "Prompt prefill did not advance any lane");
    }
    for (int slot = 0; slot < decoder_batch_max_lanes; ++slot) {
        if (lengths[slot] > 0) {
            std::cout << "prefill\t" << slot << '\t' << result.stats.prefill_rows[slot] << '\n';
        }
    }
    return result;
}

void exercise(const Decoder& decoder, const ReplayCase& config) {
    DecoderBatch runner(decoder, {
                                     .cuda_graphs = config.graphs,
                                     .max_lanes = decoder_batch_max_lanes,
                                     .max_num_batched_tokens = decoder_batch_max_step_tokens,
                                     .tp_verification_graphs = config.graphs,
                                 });
    Selection active{};
    std::array<int, decoder_batch_max_lanes> lengths{};
    std::array<int, decoder_batch_max_lanes> emitted{};
    for (int ordinal = 0; ordinal < config.width; ++ordinal) {
        const int slot = ((ordinal * 7) + 3) % decoder_batch_max_lanes;
        active[slot] = true;
        lengths[slot] = prompt_length(config.shape, ordinal);
        admit(runner, {.slot = slot, .length = lengths[slot]}, config);
    }
    const auto& counts = graph_probe().counts;
    memory("admitted", -1, config, runner.request_device_allocation_bytes());
    for (int step = 0; std::any_of(active.begin(), active.end(), [](bool live) { return live; });
         ++step) {
        require(step <= output_budget, "Graph fixture requests did not make progress");
        const auto begin = step == 0 ? 0 : device_clock();
        const auto start = Clock::now();
        const auto before = counts;
        Prefill current{};
        if (step == 0) {
            current = prefill(runner, active, lengths);
        } else {
            current.output = runner.advance_chunked(active, &current.stats);
        }
        const auto elapsed = std::chrono::duration<double, std::micro>(Clock::now() - start);
        const auto end = step == 0 ? 0 : device_clock();
        const auto& stats = current.stats;
        const auto selected = bits(active);
        std::cout << "step\t" << step << '\t' << selected << '\t' << stats.graph_slots << '\t'
                  << stats.verification_graph_slots << '\t' << stats.target_rows << '\t'
                  << stats.verification_lanes << '\t' << stats.verification_rows << '\t' << begin
                  << '\t' << end << '\t' << elapsed.count() << '\t' << stats.peak_request_bytes
                  << '\t' << stats.prefill_workspace_bytes << '\t'
                  << (counts.submissions - before.submissions) << '\t'
                  << (counts.rows - before.rows) << '\t'
                  << (counts.collectives - before.collectives) << '\t'
                  << (counts.two_shot - before.two_shot) << '\n';
        require(((stats.graph_slots | stats.verification_graph_slots) & ~selected) == 0,
                "Graph replay included an inactive slot");
        for (int slot = 0; slot < decoder_batch_max_lanes; ++slot) {
            const auto& output = current.output[slot];
            require(!output.sampling_failed && !output.constraint_failed, "Graph request failed");
            if (!active[slot]) {
                require(!output.token && !output.decode && !output.finish_reason,
                        "Inactive graph request advanced");
                continue;
            }
            require(output.token.has_value() && output.decode == (step != 0),
                    "Unexpected graph step output");
            require(stats.prefill_rows[slot] == (step == 0 ? lengths[slot] : 0),
                    "Prompt prefill overlapped decode");
            require(output.extra_token_count >= 0 && output.extra_token_count <= config.depth,
                    "Invalid speculative output width");
            const int input_position = lengths[slot] + emitted[slot] - 1;
            std::cout << "lane\t" << step << '\t' << slot << '\t' << input_position << '\t'
                      << output.mtp_drafted_tokens << '\t' << output.mtp_accepted_tokens << '\t'
                      << output.mtp_verified_rows << '\t' << output.mtp_replayed_rows << '\t'
                      << output.mtp_boundary << '\t' << output.finish_reason.has_value() << '\t'
                      << output.token.value_or(-1);
            for (int index = 0; index < output.extra_token_count; ++index) {
                std::cout << '\t' << output.extra_tokens[index];
            }
            std::cout << '\n';
            emitted[slot] += 1 + output.extra_token_count;
            require(emitted[slot] <= output_budget, "Synthetic request exceeded its output budget");
            if (output.finish_reason) {
                require(*output.finish_reason == DecoderFinishReason::length &&
                            emitted[slot] == output_budget,
                        "Synthetic request stopped incorrectly");
                active[slot] = false;
            }
        }
        memory("step", step, config, runner.request_device_allocation_bytes());
    }
    runner.release_retired_allocations();
    require(runner.request_device_allocation_bytes() == 0, "Retired lanes retained request state");
    memory("retired", -1, config, runner.request_device_allocation_bytes());
}

}

extern "C" void real_replay(TensorParallel* group) asm(
    "__real__ZN6sglang7decoder14TensorParallel25record_fused_graph_replayEv") __attribute__((weak));
extern "C" void wrap_replay(TensorParallel* group) asm(
    "__wrap__ZN6sglang7decoder14TensorParallel25record_fused_graph_replayEv");
extern "C" void wrap_replay(TensorParallel* group) {
    ++graph_probe().counts.submissions;
    real_replay(group);
}

extern "C" void real_replay_rows(TensorParallel* group, int rows, int collectives) asm(
    "__real__ZN6sglang7decoder14TensorParallel25record_fused_graph_replayEii")
    __attribute__((weak));
extern "C" void wrap_replay_rows(TensorParallel* group, int rows, int collectives) asm(
    "__wrap__ZN6sglang7decoder14TensorParallel25record_fused_graph_replayEii");
extern "C" void wrap_replay_rows(TensorParallel* group, int rows, int collectives) {
    auto& counts = graph_probe().counts;
    ++counts.submissions;
    counts.rows += rows;
    counts.collectives += collectives;
    real_replay_rows(group, rows, collectives);
}

extern "C" void real_replay_transport(
    TensorParallel* group, int rows, int collectives,
    int two_shot) asm("__real__ZN6sglang7decoder14TensorParallel25record_fused_graph_replayEiii")
    __attribute__((weak));
extern "C" void wrap_replay_transport(
    TensorParallel* group, int rows, int collectives,
    int two_shot) asm("__wrap__ZN6sglang7decoder14TensorParallel25record_fused_graph_replayEiii");
extern "C" void wrap_replay_transport(TensorParallel* group, int rows, int collectives,
                                      int two_shot) {
    auto& counts = graph_probe().counts;
    ++counts.submissions;
    counts.rows += rows;
    counts.collectives += collectives;
    counts.two_shot += two_shot;
    real_replay_transport(group, rows, collectives, two_shot);
}

int main(int argc, const char* const* argv) try {
    require(argc == 8, "Expected CHECKPOINT TP WIDTH DEPTH eager|graph greedy|sample SHAPE");
    const int world = std::stoi(argv[2]);
    const int width = std::stoi(argv[3]);
    const int depth = std::stoi(argv[4]);
    const std::string_view path = argv[5];
    const std::string_view mode = argv[6];
    const std::string_view shape = argv[7];
    require((world == 1 || world == 2) && width >= 1 && width <= decoder_batch_max_lanes &&
                (depth == 0 || depth == 1 || depth == 4) && (path == "graph" || path == "eager") &&
                (mode == "sample" || mode == "greedy") &&
                (shape == "short" || shape == "split" || shape == "edge" || shape == "max" ||
                 shape == "mixed" || shape == "mixed-max"),
            "Invalid graph replay case");
    std::cout << std::unitbuf;
    std::cout << "case\t" << world << '\t' << width << '\t' << depth << '\t' << path << '\t' << mode
              << '\t' << shape << '\n';
#if __has_include(SGLANG_TEST_PLUGIN_FIXTURE)
    const sglang::testing::ModelExecutionFixture model(
        {.cuda = sglang_cuda_execution_test_plugin_v1()});
    DecoderMemoryOptions options;
    options.parallel = model.parallel();
    const Decoder decoder(argv[1], 0, depth != 0, world, options);
#else
    const Decoder decoder(argv[1], 0, depth != 0, world);
#endif
    trace_devices(world);
    require(decoder.uses_b200_operators(), "Expected native Blackwell operators");
    const ReplayCase config{world, width, depth, mode == "sample", path == "graph", shape};
    memory("model", -1, config, 0);
    exercise(decoder, config);
    memory("released", -1, config, 0);
} catch (const std::exception& error) {
    std::cerr << "graph-generalization: " << error.what() << '\n';
    return 1;
}
