#include "sglang/testing/model_execution_fixture.h"
#include "sglang/ops/sm100_test_provider.h"
#include "sglang/sequence_cache/testing/prefix_fixture.h"
#include "sglang/decoder_internal.h"
#include "sglang/runtime/backend/device_arena.h"
#include "sglang/text_ops.h"
#include "sglang/text/gqa_verify_batch.h"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

using namespace sglang;
using Clock = std::chrono::steady_clock;
constexpr int slots = decoder_batch_max_lanes;
using Selection = std::array<bool, slots>;
constexpr int gqa_layers = 16;
constexpr int vocabulary = model_vocab_size;
constexpr int wide_slots = 5;

struct Routes {
    int split = 0;
    int merge = 0;
    int replay = 0;
    int combine = 0;
    unsigned width = 0;
    int tensor = 0;
    bool consistent = true;
};
struct MtpRoutes {
    int readers = 0;
    int merges = 0;
    int legacy = 0;
    unsigned requests = slots;
    unsigned splits = gqa_decode::max_splits;
    unsigned kv_heads = mxfp8_kv_heads;
};
struct SerialRoutes {
    int scores = 0;
    int replays = 0;
    int tiled = 0;
    bool ordered = true;
};
void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

void check_serial_launches(const SerialRoutes& launches, int rows, const char* label) {
    constexpr int chunks_per_row = 3;
    const int expected = rows * gqa_layers * chunks_per_row;
    std::cout << label << " scores=" << launches.scores << " replays=" << launches.replays
              << " tiled=" << launches.tiled << '\n';
    check(launches.scores == expected && launches.replays == expected && launches.tiled == 0 &&
              launches.ordered,
          "Restored serial prefill did not use ordered score/replay chunk pairs");
}

struct LogitCapture {
    explicit LogitCapture(const char* path) {
        if (path != nullptr) {
            file.open(path, std::ios::binary);
            check(file.good(), "Unable to open logits output");
            check(cudaMallocHost(reinterpret_cast<void**>(&scores),
                                 std::size_t{wide_slots} * vocabulary * sizeof(*scores)) ==
                      cudaSuccess,
                  "Unable to allocate logits capture");
            if (cudaMallocHost(reinterpret_cast<void**>(&targets), wide_slots * sizeof(*targets)) !=
                cudaSuccess) {
                cudaFreeHost(scores);
                check(false, "Unable to allocate teacher targets");
            }
        }
    }
    ~LogitCapture() {
        if (scores != nullptr)
            cudaFreeHost(scores);
        if (targets != nullptr)
            cudaFreeHost(targets);
    }
    LogitCapture(const LogitCapture&) = delete;
    LogitCapture& operator=(const LogitCapture&) = delete;
    LogitCapture(LogitCapture&&) = delete;
    LogitCapture& operator=(LogitCapture&&) = delete;

    cudaError_t copy(const __nv_bfloat16* source, int count, cudaStream_t stream) {
        check(count == vocabulary && rows < wide_slots, "Unexpected logits shape");
        return cudaMemcpyAsync(scores + (std::ptrdiff_t{rows++} * vocabulary), source,
                               static_cast<std::size_t>(count) * sizeof(*scores),
                               cudaMemcpyDeviceToHost, stream);
    }
    void flush() {
        if (scores == nullptr)
            return;
        check(rows == wide_slots, "Missing decode logits rows");
        file.write(reinterpret_cast<const char*>(scores),
                   std::streamsize{rows} * vocabulary * std::streamsize{sizeof(*scores)});
        check(file.good(), "Unable to write logits");
        rows = 0;
    }
    std::ofstream file;
    __nv_bfloat16* scores = nullptr;
    int* targets = nullptr;
    int rows = 0;
    bool force = false;
    bool force_initial = false;
};
struct RouteTrace {
    Routes routes{};
    MtpRoutes* mtp = nullptr;
    SerialRoutes* serial = nullptr;
    LogitCapture* logits = nullptr;
    bool watch = false;
};
RouteTrace& route_trace() {
    static RouteTrace trace{};
    return trace;
}

Selection select(std::initializer_list<int> lanes) {
    Selection selected{};
    for (int const lane : lanes)
        selected[lane] = true;
    return selected;
}

std::vector<int> read_prompt(const char* file) {
    std::ifstream input(file);
    std::vector<int> ids{std::istream_iterator<int>(input), {}};
    check(!ids.empty() && input.eof(), "Expected a whitespace-delimited token ID fixture");
    return ids;
}

struct PromptLane {
    int lane;
    int length;
};
void admit(DecoderBatch& batch, const std::vector<int>& source, PromptLane prompt_lane,
           const DecoderOptions& options) {
    const auto [lane, length] = prompt_lane;
    std::vector<int> prompt;
    prompt.reserve(length);
    for (int index = 0; index < length; ++index) {
        prompt.push_back(source[(index + (lane * 19)) % source.size()]);
    }
    check(batch.admit(lane, std::move(prompt), options) == 0, "Unexpected prefix cache hit");
}

std::array<int, slots> prefill(DecoderBatch& batch, Selection remaining) {
    std::array<int, slots> first{};
    first.fill(-1);
    for (int iteration = 0;
         std::any_of(remaining.begin(), remaining.end(), [](bool selected) { return selected; });
         ++iteration) {
        check(iteration < 12, "Prefill failed to make progress");
        DecoderBatchStepStats stats;
        route_trace().routes = {};
        route_trace().watch = true;
        const auto outputs = batch.advance_chunked(remaining, &stats);
        route_trace().watch = false;
        check(route_trace().routes.split == 0 && route_trace().routes.merge == 0 &&
                  route_trace().routes.replay == 0 && route_trace().routes.combine == 0,
              "Prefill invoked long decode");
        for (int slot = 0; slot < slots; ++slot) {
            const auto& output = outputs[slot];
            check(!output.decode && !output.finish_reason && !output.sampling_failed &&
                      !output.constraint_failed && (!output.token || remaining[slot]),
                  "Unexpected prefill response");
            if (output.token) {
                first[slot] = *output.token;
                std::cout << "token prefill " << slot << ' ' << *output.token << '\n';
                remaining[slot] = false;
            }
        }
        std::cout << "prefill_step " << iteration << '\n';
    }
    return first;
}

struct StepRoute {
    int split_lanes;
    std::uint32_t graph_mask = 0;
};
std::array<int, slots> step(DecoderBatch& batch, const char* label, const Selection& selected,
                            StepRoute expected, LogitCapture* capture = nullptr) {
    const auto [split_lanes, graph_mask] = expected;
    DecoderBatchStepStats stats;
    route_trace().routes = {};
    route_trace().watch = true;
    route_trace().logits = (capture != nullptr) && (capture->scores != nullptr) ? capture : nullptr;
    const auto start = Clock::now();
    const auto outputs = batch.advance_chunked(selected, &stats);
    const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    route_trace().logits = nullptr;
    route_trace().watch = false;
    const auto expected_launches = split_lanes * gqa_layers;
    std::cout << "route " << label << " split=" << route_trace().routes.split
              << " merge=" << route_trace().routes.merge
              << " replay=" << route_trace().routes.replay
              << " combine=" << route_trace().routes.combine
              << " width=" << route_trace().routes.width << " graph_mask=" << stats.graph_slots
              << " target_rows=" << stats.target_rows << " tensor=" << route_trace().routes.tensor
              << " wall_ms=" << elapsed << '\n';
    check(route_trace().routes.consistent &&
              route_trace().routes.width == static_cast<unsigned>(split_lanes != 0) &&
              route_trace().routes.split == expected_launches &&
              route_trace().routes.combine == expected_launches &&
              route_trace().routes.merge == 0 && route_trace().routes.replay == 0 &&
              route_trace().routes.tensor == 0,
          "Unexpected long decode launch sequence");
    check(stats.graph_slots == graph_mask, "Unexpected decode graph mask");
    if (capture != nullptr)
        capture->flush();
    std::array<int, slots> tokens{};
    tokens.fill(-1);
    for (int slot = 0; slot < slots; ++slot) {
        const auto& output = outputs[slot];
        check(stats.prefill_rows[slot] == 0 && output.decode == selected[slot] &&
                  output.token.has_value() == selected[slot] && !output.sampling_failed &&
                  !output.constraint_failed && !output.finish_reason,
              "Unexpected decode response");
        if (output.token) {
            tokens[slot] = *output.token;
            std::cout << "token " << label << ' ' << slot << ' ' << *output.token << '\n';
        }
    }
    return tokens;
}

void all_long(DecoderBatch& batch, const std::vector<int>& prompt, const DecoderOptions& greedy,
              LogitCapture& capture, const std::vector<int>& teacher) {
    constexpr std::array selected_slots{3, 8, 17, 24, 29};
    constexpr std::array labels{"long-first", "long-second", "long-third"};
    const auto all = select({3, 8, 17, 24, 29});
    for (int index = 0; index < wide_slots; ++index) {
        admit(batch, prompt, {selected_slots[index], 32767 + (index * 2)}, greedy);
    }
    const bool force_initial = teacher.size() == (labels.size() * wide_slots) + 1;
    if (force_initial) {
        capture.targets[0] = teacher.front();
        capture.force_initial = true;
        route_trace().logits = &capture;
    }
    const auto first = prefill(batch, all);
    route_trace().logits = nullptr;
    capture.force_initial = false;
    for (int lane = 0; force_initial && lane < wide_slots; ++lane) {
        check(first[selected_slots[lane]] == teacher.front(),
              "Initial teacher ID did not reach the corresponding slot");
    }
    capture.force = !teacher.empty();
    for (std::size_t index = 0; index < labels.size(); ++index) {
        if (capture.force) {
            const auto first_target =
                (index * wide_slots) + static_cast<std::size_t>(force_initial);
            std::copy_n(teacher.data() + first_target, wide_slots, capture.targets);
        }
        const auto tokens = step(batch, labels[index], all, {wide_slots, 0}, &capture);
        for (int lane = 0; capture.force && lane < wide_slots; ++lane) {
            check(tokens[selected_slots[lane]] == capture.targets[lane],
                  "Teacher ID did not reach the corresponding slot");
        }
    }
    capture.force = false;
    step(batch, "long-four", select({3, 8, 17, 24}), {4});
    step(batch, "long-four-repeat", select({3, 8, 17, 24}), {4});
}

void mixed_lengths(DecoderBatch& batch, const std::vector<int>& prompt,
                   const DecoderOptions& greedy, LogitCapture& capture) {
    DecoderOptions sample = greedy;
    sample.temperature = 0.65;
    sample.top_k = 8;
    sample.top_p = 0.9;
    sample.seed = 416;
    admit(batch, prompt, {29, 32767}, greedy);
    admit(batch, prompt, {3, 32769}, sample);
    admit(batch, prompt, {17, 32773}, greedy);
    admit(batch, prompt, {8, 193}, sample);
    admit(batch, prompt, {24, 127}, greedy);
    const auto all = select({29, 3, 17, 8, 24});
    const auto first = prefill(batch, all);
    const auto wide = step(batch, "wide", all, {3, 0}, &capture);
    const auto retained = select({29, 3, 17, 24});
    step(batch, "four", retained, {3});
    batch.cancel(8);
    admit(batch, prompt, {8, 193}, sample);
    const auto reused_first = prefill(batch, select({8}));
    check(reused_first[8] == first[8], "Reused sampled lane changed first ID");
    const auto reused = step(batch, "reused", all, {3, 0}, &capture);
    check(reused[8] == wide[8], "Reused sampled lane changed second ID");
    const auto sparse = select({3, 24});
    step(batch, "sparse", sparse, {1});
    step(batch, "regroup", all, {3, 0}, &capture);
    const auto short_lanes = select({8, 24});
    step(batch, "short-pair", short_lanes, {0});
    step(batch, "short-pair-repeat", short_lanes, {0});
    for (const int slot : {3, 8, 17, 24, 29})
        batch.cancel(slot);
}

void narrow_lengths(DecoderBatch& batch, const std::vector<int>& prompt,
                    const DecoderOptions& greedy) {
    const auto lanes = select({1, 9, 21});
    admit(batch, prompt, {1, 8192}, greedy);
    admit(batch, prompt, {9, 8212}, greedy);
    admit(batch, prompt, {21, 100}, greedy);
    prefill(batch, lanes);
    step(batch, "mixed-first", lanes, {2});
    step(batch, "mixed-second", lanes, {2});
    step(batch, "mixed-third", lanes, {2});
    const auto singleton = select({21});
    constexpr std::uint32_t single_mask = 1U << 21;
    step(batch, "single-eager", singleton, {0});
    step(batch, "single-capture", singleton, {1, single_mask});
    step(batch, "single-replay", singleton, {0, single_mask});
    for (const int slot : {1, 9, 21})
        batch.cancel(slot);
}

void check_crossing_tokens(const DecoderBatchStep& result, int& ordinal) {
    constexpr std::array cycle{760, 45366, 369, 7629, 13, 198};
    check(result.decode && !result.finish_reason && result.mtp_drafted_tokens == 4 &&
              result.mtp_accepted_tokens == 4 && result.mtp_verified_rows == 5 &&
              result.mtp_replayed_rows == 0 && result.extra_token_count == 4,
          "K4 crossing acceptance changed");
    check(result.token == cycle[ordinal++ % cycle.size()], "K4 crossing first ID changed");
    for (int index = 0; index < result.extra_token_count; ++index) {
        check(result.extra_tokens[index] == cycle[ordinal++ % cycle.size()], "Draft ID changed");
    }
}

struct RankedExpectation {
    int count;
    unsigned readers;
    int left;
    unsigned splits = gqa_decode::max_splits;
};
template <typename Setup, typename Expect>
void check_mtp_ranked_wide(Setup setup_lane, Expect expect, decoder::VerificationRow& last) {
    constexpr int lanes = gqa_decode::long_rank_wide_requests;
    constexpr int steps = decoder::target_verify_max_rows;
    constexpr int full = lanes * steps;
    constexpr auto extra_splits = gqa_decode::long_rank_wide_splits;
    expect({full, lanes, 0, extra_splits});
    expect({full - 1, lanes, 0});
    setup_lane(0, gqa_decode::long_min_position - 1);
    expect({full, lanes, 1});
    for (int lane = 0; lane < lanes; ++lane) {
        setup_lane(lane, gqa_decode::long_rank_wide_end - 1);
    }
    expect({full, lanes, 0, extra_splits});
    setup_lane(0, gqa_decode::long_rank_wide_end);
    expect({full, lanes, 0});
    setup_lane(0, gqa_decode::long_rank_wide_end - 1);
    ++last.position;
    expect({full, 0, 0});
    --last.position;
    const decoder::VerificationGraphBinding binding{};
    last.binding = &binding;
    expect({full, 0, 0});
    last.binding = nullptr;
    last.constrained = true;
    expect({full, lanes - 1, steps});
}

template <typename Setup, typename Expect>
void check_mtp_ranked_narrow(Setup setup_lane, Expect expect, decoder::Request& first,
                             decoder::Request& last, decoder::VerificationRow& row) {
    constexpr int lanes = decoder::wide_mtp_lanes;
    constexpr int steps = decoder::target_verify_max_rows;
    constexpr int full = lanes * steps;
    expect({full, lanes, 0});
    expect({full - 1, 0, 0});
    const auto saved_pages = last.pages;
    last.pages = first.pages;
    expect({full, 0, 0});
    last.pages = saved_pages;
    last.caches[0].kv_heads = mxfp8_kv_heads;
    expect({full, 0, 0});
    last.caches[0].kv_heads = gqa_rank_geometry.kv_heads;
    last.pages.page_count = 64;
    expect({full, 0, 0});
    last.pages = saved_pages;
    row.constrained = true;
    expect({full, 0, 0});
    row.constrained = false;
    setup_lane(0, 8190);
    expect({full, 0, 0});
    setup_lane(0, 10235);
    expect({full, lanes, 0});
    setup_lane(0, 10236);
    expect({full, 0, 0});
    setup_lane(0, gqa_decode::long_min_position - 1);
    expect({full, 1, full - steps + 1, gqa_decode::long_single_rank_splits});
}

template <bool Wide> void mtp_rank_long() {
    using namespace decoder;
    constexpr int lanes = Wide ? gqa_decode::long_rank_wide_requests : wide_mtp_lanes;
    constexpr int steps = target_verify_max_rows;
    constexpr int last_position =
        Wide ? gqa_decode::long_rank_wide_end + steps - 1 : gqa_decode::long_min_position;
    constexpr int logical_pages = (last_position / mxfp8_page_size) + 1;
    constexpr int physical_pages = lanes * logical_pages;
    constexpr int kv_heads = gqa_rank_geometry.kv_heads;
    const auto payload = physical_pages * gqa_payload_bytes_per_page(kv_heads);
    const auto scales = physical_pages * gqa_scale_bytes_per_page(kv_heads);
    const auto arena = DeviceArena::start(0, default_gpu_memory_utilization);
    arena->commit();
    Allocations memory(0);
    memory.open_stream();
    auto* const stream = memory.stream();
    const auto zeros = [&]<typename T>(std::size_t count) {
        auto* buffer = memory.allocate<T>(count);
        zero_cuda_async(buffer, count * sizeof(T), stream, "Initialize ranked fixture");
        return buffer;
    };
    const Mxfp8KvCache cache{
        zeros.template operator()<std::uint8_t>(payload),
        zeros.template operator()<std::uint8_t>(payload),
        zeros.template operator()<std::uint8_t>(scales),
        zeros.template operator()<std::uint8_t>(scales),
        physical_pages,
        kv_heads,
    };
    std::array<std::int32_t, physical_pages> page_ids{};
    std::iota(page_ids.begin(), page_ids.end(), 0);
    auto* table = memory.allocate<std::int32_t>(physical_pages);
    copy_cuda_async(table, page_ids.data(), sizeof(page_ids), cudaMemcpyHostToDevice, stream,
                    "Upload ranked page tables");
    std::array<std::unique_ptr<Request>, lanes> requests;
    std::array<Workspace, static_cast<std::size_t>(lanes * steps)> work;
    std::array<VerificationRow, static_cast<std::size_t>(lanes * steps)> rows;
    const auto setup_lane = [&](int lane, int position) {
        for (int step = 0; step < steps; ++step) {
            const int packet = lane / decoder_batch_max_mtp_lanes;
            const int row = (packet * verification_packet_rows) +
                            (step * decoder_batch_max_mtp_lanes) +
                            (lane % decoder_batch_max_mtp_lanes);
            rows[row] = {requests[lane].get(), &work[row], position + step, nullptr, step == 0};
        }
    };
    for (int lane = 0; lane < lanes; ++lane) {
        requests[lane] = std::make_unique<Request>(0);
        requests[lane]->pages = {table + (std::ptrdiff_t{lane} * logical_pages), logical_pages};
        requests[lane]->caches[0] = cache;
        setup_lane(lane, Wide ? gqa_decode::long_min_position : 8191 + lane);
    }
    for (auto& row : work) {
        row = Workspace(memory);
        zero_cuda_async(row.q_gate, text_gqa_q_gate_width * sizeof(Bf16), stream, "Clear Q/gate");
        zero_cuda_async(row.keys, text_gqa_kv_width * sizeof(Bf16), stream, "Clear K");
        zero_cuda_async(row.values, text_gqa_kv_width * sizeof(Bf16), stream, "Clear V");
    }
    GqaLayer layer{};
    layer.query_norm = layer.key_norm = zeros.template operator()<Bf16>(mxfp8_head_dim);
    const auto expect = [&](RankedExpectation expected) {
        const auto [count, readers, left, splits] = expected;
        MtpRoutes launches;
        launches.requests = readers;
        launches.splits = splits;
        launches.kv_heads = kv_heads;
        int remaining = 0;
        route_trace().mtp = &launches;
        const auto remainder = [&](const GqaVerifySelection& selected) {
            remaining =
                static_cast<int>(std::count(selected.begin(), selected.begin() + count, false));
        };
        const bool launched = try_gqa_verify_long(
            layer, rows.data(), count, 0, true, text_attention_max_tokens, stream,
            {
                &remainder,
                [](const void* context, const GqaVerifySelection& selected) {
                    (*static_cast<const decltype(remainder)*>(context))(selected);
                },
            });
        route_trace().mtp = nullptr;
        check(launched == (readers != 0) && launches.readers == static_cast<int>(readers != 0) &&
                  launches.merges == launches.readers && !launches.legacy && remaining == left,
              "Unexpected ranked shared-KV routing or remainder");
    };
    if constexpr (Wide) {
        check_mtp_ranked_wide(setup_lane, expect, rows.back());
        synchronize_cuda(stream, "Complete wide ranked route regression");
        std::cout << "wide_ranked_routes=pass\n";
        return;
    }
    check_mtp_ranked_narrow(setup_lane, expect, *requests.front(), *requests.back(), rows.back());
    synchronize_cuda(stream, "Complete narrow ranked route regression");
    std::cout << "narrow_ranked_routes=pass\n";
}

struct RoutePaths {
    const char* checkpoint;
    const char* fixture;
};

void mtp_crossings(RoutePaths paths) {
    const auto [checkpoint, fixture] = paths;
    constexpr int prompt_length = 32768;
    constexpr int quota = 8192;
    constexpr std::array ahead{0, 2, 3, 4, 7, 10, 12, 24, 27, 29, 30, 31};
    const Decoder decoder(checkpoint, 0, true);
    check(slots == 32 && decoder.uses_b200_operators(), "K4 crossing check requires a B200");
    DecoderBatch batch(decoder, {true, slots, 0, quota});
    DecoderOptions options;
    options.mtp_steps = 4;
    options.max_new_tokens = 192;
    options.ignore_eos = true;
    std::ifstream file(fixture);
    for (int slot = 0; slot < slots; ++slot) {
        std::string line;
        check(static_cast<bool>(std::getline(file, line)), "Missing K4 crossing fixture lane");
        std::istringstream ids(line);
        std::vector<int> prompt{std::istream_iterator<int>(ids), {}};
        check(ids.eof() && prompt.size() == prompt_length, "Invalid K4 crossing fixture lane");
        check(batch.admit(slot, std::move(prompt), options) == 0, "Unexpected prefix hit");
    }
    Selection all;
    all.fill(true);
    DecoderBatchStepStats stats;
    for (int start = 0; start < prompt_length; start += quota / slots) {
        const auto steps = batch.advance_chunked(all, &stats);
        check(stats.target_rows == quota && stats.verification_lanes == 0, "K4 prefill changed");
        if (start + (quota / slots) == prompt_length) {
            for (const auto& step : steps)
                check(step.token == 760, "K4 seed changed");
        }
    }
    std::array<int, slots> ordinals{};
    ordinals.fill(1);
    Selection lead{};
    for (int const slot : ahead)
        lead[slot] = true;
    const auto first = batch.advance_chunked(lead, &stats);
    check(stats.verification_lanes == static_cast<int>(ahead.size()), "K4 lead roster changed");
    for (int const slot : ahead)
        check_crossing_tokens(first[slot], ordinals[slot]);

    int crossing_waves = 0;
    for (int wave = 0; wave <= 25; ++wave) {
        int crossings = 0;
        for (int const ordinal : ordinals) {
            const int position = prompt_length + ordinal - 1;
            crossings += static_cast<int>(position / 64 != (position + 4) / 64);
        }
        MtpRoutes launches;
        route_trace().mtp = &launches;
        const auto steps = batch.advance_chunked(all, &stats);
        route_trace().mtp = nullptr;
        check(stats.verification_lanes == slots && stats.verification_rows == 5 * slots &&
                  std::all_of(stats.prefill_rows.begin(), stats.prefill_rows.end(),
                              [](int rows) { return rows == 0; }),
              "K4 verify geometry changed");
        check(launches.readers == gqa_layers && launches.merges == gqa_layers &&
                  (launches.legacy == 0),
              "K4 verification lost its grouped long reader or merge");
        for (int slot = 0; slot < slots; ++slot)
            check_crossing_tokens(steps[slot], ordinals[slot]);
        if (crossings != 0) {
            check(crossings == (crossing_waves % 2 == 0 ? 12 : 20), "K4 crossing setup changed");
            ++crossing_waves;
            std::cout << "K4 crossing lanes=" << crossings << " readers=" << launches.readers
                      << " merges=" << launches.merges << " legacy=" << launches.legacy << '\n';
        }
    }
    check(crossing_waves == 4, "Missing mixed K64 and P128 crossing waves");
}

std::vector<std::vector<int>> read_mtp_cohort(const char* fixture) {
    std::ifstream file(fixture);
    check(file.good(), "Cannot open 32K MTP cohort");
    std::vector<std::vector<int>> prompts;
    for (std::string line; std::getline(file, line);) {
        std::istringstream ids(line);
        auto& prompt = prompts.emplace_back();
        prompt.assign(std::istream_iterator<int>(ids), {});
        check(ids.eof() && prompt.size() == 32768, "Invalid 32K MTP fixture lane");
    }
    check(prompts.size() == 16 || prompts.size() == slots, "Expected 16 or 32 MTP lanes");
    return prompts;
}

void prefill_mixed_mtp(DecoderBatch& batch, Selection& selected, int count) {
    DecoderBatchStepStats stats;
    for (int pass = 0; std::any_of(selected.begin(), selected.end(), [](bool x) { return x; });
         ++pass) {
        check(pass < 140, "Mixed MTP prefill did not reach ready width");
        const auto steps = batch.advance_chunked(selected, &stats);
        check(stats.verification_lanes == 0, "A parked mixed MTP lane entered verification");
        for (int slot = 0; slot < count; ++slot) {
            if (!steps[slot].token)
                continue;
            if (slot % 4 != 1) {
                check(steps[slot].token == (slot % 4 == 0 ? 7629 : 760), "Mixed MTP seed changed");
            }
            selected[slot] = false;
        }
    }
}

void mtp_mixed(RoutePaths paths) {
    const auto [checkpoint, fixture] = paths;
    auto prompts = read_mtp_cohort(fixture);
    const int count = static_cast<int>(prompts.size());
    const Decoder decoder(checkpoint, 0, true);
    check(decoder.uses_b200_operators(), "Mixed MTP route check requires a B200");
    DecoderBatch batch(decoder, {true, count, 0, 8192});
    DecoderOptions options;
    options.mtp_steps = 4;
    options.max_new_tokens = 96;
    options.ignore_eos = true;
    Selection selected{};
    std::fill_n(selected.begin(), count, true);
    for (int slot = 0; slot < count; ++slot) {
        if (slot % 4 == 0)
            prompts[slot].resize(32765);
        if (slot % 4 == 1)
            prompts[slot].resize(32384);
        check(batch.admit(slot, std::move(prompts[slot]), options) == 0, "Unexpected prefix hit");
    }
    DecoderBatchStepStats stats;
    prefill_mixed_mtp(batch, selected, count);
    std::fill_n(selected.begin(), count, true);
    MtpRoutes launches;
    launches.requests = count / 4 * 3;
    route_trace().mtp = &launches;
    const auto steps = batch.advance_chunked(selected, &stats);
    route_trace().mtp = nullptr;
    check(stats.verification_lanes == count && stats.verification_rows == 5 * count,
          "Mixed MTP verification geometry changed");
    check(launches.readers == gqa_layers && launches.merges == gqa_layers && (launches.legacy != 0),
          "Eligible partial verification suffix lost its long reader or eager remainder");
    for (int slot = 0; slot < count; ++slot) {
        if (slot % 4 != 1) {
            int ordinal = slot % 4 == 0 ? 4 : 1;
            check_crossing_tokens(steps[slot], ordinal);
        } else {
            check(steps[slot].decode && steps[slot].token && !steps[slot].finish_reason,
                  "Below-threshold verification lane failed");
        }
    }
    std::cout << "Mixed K4 lanes=" << count << " readers=" << launches.readers
              << " merges=" << launches.merges << " legacy=" << launches.legacy << '\n';
}

void exhaust_prefill_arena(decoder::DeviceArena& arena, decoder::Allocations& held) {
    std::size_t bytes = 256;
    while (bytes <= arena.available_bytes() / 2)
        bytes *= 2;
    for (; bytes >= 256; bytes /= 2) {
        for (;;) {
            try {
                held.allocate<std::byte>(bytes);
            } catch (const decoder::CudaError& error) {
                if (error.status != cudaErrorMemoryAllocation)
                    throw;
                break;
            }
        }
    }
    check(held.bytes() > 0 && arena.available_bytes() == 0,
          "Unable to exhaust the committed prefill arena");
}

void serial_prefill(RoutePaths paths) {
    const auto [checkpoint, fixture] = paths;
    constexpr int seed_rows = 9216;
    constexpr int prefix = seed_rows - 1024;
    const Decoder decoder(checkpoint, 0, false);
    check(decoder.uses_b200_operators(), "Serial prefill route check requires a B200");
    DecoderBatch batch(decoder, {.max_lanes = 1});
    const auto cache = prefix_fixture::client();
    constexpr auto salt = "serial-prefill";
    const auto tokens = read_prompt(fixture);
    check(tokens.size() >= seed_rows, "Expected at least 9216 prompt IDs");
    DecoderOptions options;
    options.max_new_tokens = 2;
    options.generated_top_logprobs = 2;
    options.ignore_eos = true;
    options.publish_prefix_checkpoints = false;
    const auto selected = select({0});
    DecoderOptions export_options;
    export_options.max_new_tokens = 1;
    export_options.ignore_eos = true;
    const std::vector<int> cached(tokens.begin(), tokens.begin() + seed_rows);
    const auto stores = prefix_fixture::attach(export_options, cache, cached, salt);
    check(batch.admit(0, cached, export_options) == 0, "Unexpected initial prefix hit");
    for (int remaining = seed_rows; remaining > 0;) {
        DecoderBatchStepStats stats;
        const auto step = batch.advance_chunked(selected, &stats)[0];
        const int rows = stats.prefill_rows[0];
        check(rows > 0 && rows <= remaining, "Seed prefill did not advance to its endpoint");
        remaining -= rows;
        const bool finished = step.finish_reason == DecoderFinishReason::length;
        check(finished == (remaining == 0) && !step.prefix_pending,
              "Unexpected completion or deferred store during seed prefill");
    }
    stores->wait();
    prefix_fixture::read_checkpoint(cache, cached, salt, seed_rows);
    batch.release_retired_allocations();
    const auto tail = [&](int rows, bool without_arena, SerialRoutes* launches) {
        const std::vector<int> prompt(tokens.begin(), tokens.begin() + prefix + rows);
        auto restore = options;
        restore.prefix_cache_read = prefix_fixture::read_checkpoint(cache, prompt, salt, prefix);
        prefix_fixture::attach(restore, cache, prompt, salt);
        check(batch.admit(0, prompt, restore) == 0, "Restore should complete asynchronously");
        const auto restored = prefix_fixture::wait(batch, 0).restored;
        check(restored == prefix, "Missing restored interior prefix");
        const auto arena = decoder::DeviceArena::current(0);
        decoder::Allocations held(0);
        if (without_arena) {
            exhaust_prefill_arena(*arena, held);
        }
        DecoderBatchStepStats stats;
        route_trace().serial = launches;
        const auto step = batch.advance_chunked(selected, &stats)[0];
        route_trace().serial = nullptr;
        held.close();
        check(step.token && step.generated_logprobs && stats.prefill_rows[0] == rows,
              "Missing token, scores, or restored prefill rows");
        check((stats.prefill_workspace_bytes == 0) == (without_arena || rows == 1),
              "Unexpected prefill arena outcome");
        check(std::isfinite(step.generated_logprobs->selected.value), "Nonfinite selected score");
        batch.cancel(0);
        batch.release_retired_allocations();
        check(batch.request_device_allocation_bytes() == 0, "Request allocations remained live");
        return step.generated_logprobs->selected;
    };
    SerialRoutes singleton_routes;
    SerialRoutes fallback_routes;
    tail(1, false, &singleton_routes);
    const auto control = tail(3, false, nullptr);
    const auto fallback = tail(3, true, &fallback_routes);
    const auto recovered = tail(3, false, nullptr);
    const auto repeated = tail(3, true, nullptr);
    check(control.token_id == recovered.token_id && control.value == recovered.value &&
              fallback.token_id == repeated.token_id && fallback.value == repeated.value,
          "Allocation fallback or recovery changed its token or score");
    check_serial_launches(singleton_routes, 1, "Restored singleton");
    check_serial_launches(fallback_routes, 3, "Restored arena-exhausted tail");
    std::cout << "Restored singleton and allocation-limited prefill passed\n";
}

}

using namespace sglang::decoder;

void real_select(
    RequestProgress*, Request&, Workspace&, const DecoderOptions&, const ConstraintWorkspace&,
    const SamplingParameters*, void*, cudaStream_t,
    const AdjustedLogitsWorkspace*) asm("__real__ZN6sglang7decoder15RequestProgress6selectERNS0_"
                                        "7RequestERNS0_9WorkspaceERKNS_"
                                        "14DecoderOptionsERKNS0_19ConstraintWorkspaceEPK"
                                        "30SglangQwenSamplingParametersV1EPvP11CUstream_st"
                                        "PKNS0_23AdjustedLogitsWorkspaceE");
extern "C" void
wrap_select(RequestProgress* progress, Request& request, Workspace& work,
            const DecoderOptions& options, const ConstraintWorkspace& scratch,
            const SamplingParameters* sampling, void* sampling_workspace, cudaStream_t stream,
            const AdjustedLogitsWorkspace*
                adjusted) asm("__wrap__ZN6sglang7decoder15RequestProgress6selectERNS0_"
                              "7RequestERNS0_9WorkspaceERKNS_"
                              "14DecoderOptionsERKNS0_19ConstraintWorkspaceEPK"
                              "30SglangQwenSamplingParametersV1EPvP11CUstream_st"
                              "PKNS0_23AdjustedLogitsWorkspaceE");

void wrap_select(RequestProgress* progress, Request& request, Workspace& work,
                 const DecoderOptions& options, const ConstraintWorkspace& scratch,
                 const SamplingParameters* sampling, void* sampling_workspace, cudaStream_t stream,
                 const AdjustedLogitsWorkspace* adjusted) {
    const int* teacher = nullptr;
    if (route_trace().logits != nullptr) {
        if (route_trace().logits->force_initial) {
            check(progress->generated == 0, "Unexpected long prefill scoring");
            teacher = route_trace().logits->targets;
        } else {
            decoder::check(route_trace().logits->copy(work.logits, vocabulary, stream),
                           "Capture raw logits");
            if (route_trace().logits->force) {
                teacher = route_trace().logits->targets + route_trace().logits->rows - 1;
            }
        }
    }
    if (teacher != nullptr) {
        check((sampling == nullptr) && !options.constraint, "Teacher forcing needs greedy scoring");
        decoder::check(cudaMemcpyAsync(&work.argmax->token_id, teacher, sizeof(*teacher),
                                       cudaMemcpyHostToDevice, stream),
                       "Upload forced token");
    }
    real_select(progress, request, work, options, scratch, sampling, sampling_workspace, stream,
                adjusted);
}

extern "C" cudaError_t real_cudaLaunchKernel(const void*, dim3, dim3, void**, std::size_t,
                                             cudaStream_t) asm("__real_cudaLaunchKernel");

static void record_launch(std::string_view symbol, dim3 grid, dim3 block) {
    if (auto* launches = route_trace().serial; launches != nullptr) {
        if (symbol.find("exact_scores_kernel") != std::string_view::npos) {
            launches->ordered &= launches->scores == launches->replays;
            ++launches->scores;
        }
        if (symbol.find("draft_range_replay_kernel") != std::string_view::npos) {
            launches->ordered &= launches->scores == launches->replays + 1;
            ++launches->replays;
        }
        if (symbol.find("tiled_prefill_attention") != std::string_view::npos) {
            ++launches->tiled;
        }
        return;
    }
    if (auto* mtp = route_trace().mtp; mtp != nullptr) {
        const bool reader = symbol.find("decode_long") != std::string_view::npos;
        const bool merge = symbol.find("target_split_combine") != std::string_view::npos &&
                           grid.z == 5 * mtp->requests;
        const bool legacy =
            (symbol.find("gqa_decode") != std::string_view::npos &&
             symbol.find("split_kernel") != std::string_view::npos && grid.z != 4) ||
            symbol.find("reuse_split_kernel") != std::string_view::npos;
        if (reader) {
            check(grid.x == mtp->splits && grid.y == route_trace().mtp->kv_heads &&
                      grid.z == mtp->requests && block.x == 480,
                  "Unexpected MTP long reader geometry");
            check(mtp->readers == route_trace().mtp->merges, "Missing previous MTP merge");
            ++mtp->readers;
        }
        if (merge) {
            check(
                grid.x == static_cast<unsigned>(gqa_query_heads(static_cast<int>(mtp->kv_heads))) &&
                    grid.y == 1 && block.x == 256 && mtp->readers == route_trace().mtp->merges + 1,
                "Unexpected MTP merge");
            ++mtp->merges;
        }
        mtp->legacy += static_cast<int>(legacy);
        return;
    }
    const bool split = symbol.find("split_kernel") != std::string_view::npos &&
                       symbol.find("gqa_decode") != std::string_view::npos;
    const bool combine = symbol.find("target_split_combine") != std::string_view::npos;
    if (!split && !combine)
        return;
    auto& routes = route_trace().routes;
    const bool next = split ? routes.split == routes.combine : routes.split == routes.combine + 1;
    routes.width = grid.z;
    routes.consistent &= grid.z == 1 && next && block.x == (split ? 128 : 256) && block.y == 1 &&
                         block.z == 1 && grid.x == (split ? 16 : 24) && grid.y == (split ? 4 : 1);
    routes.split += static_cast<int>(split);
    routes.combine += static_cast<int>(combine);
}

extern "C" cudaError_t launch_cuda_kernel(cudaKernel_t kernel, dim3 grid, dim3 block, void** args,
                                          std::size_t shared,
                                          cudaStream_t stream) asm("__cudaLaunchKernel");
extern "C" cudaError_t launch_cuda_kernel(cudaKernel_t kernel, dim3 grid, dim3 block, void** args,
                                          std::size_t shared, cudaStream_t stream) {
    static const auto launch =
        reinterpret_cast<decltype(&launch_cuda_kernel)>(dlsym(RTLD_NEXT, "__cudaLaunchKernel"));
    check(launch != nullptr, "Cannot resolve CUDA kernel launch");
    if (route_trace().watch || route_trace().mtp != nullptr || route_trace().serial != nullptr) {
        static void* const driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
        check(driver != nullptr, "Cannot load the CUDA driver");
        static const auto get_name =
            reinterpret_cast<decltype(&cuKernelGetName)>(dlsym(driver, "cuKernelGetName"));
        const char* name = nullptr;
        check((get_name != nullptr) && get_name(&name, kernel) == CUDA_SUCCESS,
              "Cannot identify compiler-generated CUDA launch");
        record_launch(name, grid, block);
    }
    return launch(kernel, grid, block, args, shared, stream);
}

static void record_legacy_launch(std::string_view symbol, dim3 grid, dim3 block) {
    const bool tensor = symbol.find("split_long_decode_tensor") != std::string_view::npos;
    const bool split =
        tensor || symbol.find("split_long_decode_attention") != std::string_view::npos;
    const bool replay = symbol.find("replay_long_paged_decode") != std::string_view::npos;
    const bool merge = symbol.find("merge_decode_attention") != std::string_view::npos &&
                       symbol.find("Li32E") != std::string_view::npos;
    if (split || merge || replay) {
        auto& routes = route_trace().routes;
        if (routes.width == 0)
            routes.width = grid.z;
        bool next = routes.replay + 1 == route_trace().routes.merge;
        if (split) {
            next = routes.split == route_trace().routes.replay;
        } else if (merge) {
            next = routes.merge + 1 == route_trace().routes.split;
        }
        auto expected_y = split ? 12U : 1U;
        if (tensor) {
            expected_y = 4U;
        }
        routes.consistent &= grid.z == route_trace().routes.width &&
                             block.x == (tensor ? 128U : 256U) && grid.x == (split ? 16U : 24U) &&
                             grid.y == expected_y && block.y == 1 && block.z == 1 && next;
        routes.split += static_cast<int>(split);
        routes.tensor += static_cast<int>(tensor);
        routes.merge += static_cast<int>(merge);
        routes.replay += static_cast<int>(replay);
    }
}

extern "C" cudaError_t wrap_cudaLaunchKernel(const void* function, dim3 grid, dim3 block,
                                             void** args, std::size_t shared,
                                             cudaStream_t stream) asm("__wrap_cudaLaunchKernel");
extern "C" cudaError_t wrap_cudaLaunchKernel(const void* function, dim3 grid, dim3 block,
                                             void** args, std::size_t shared, cudaStream_t stream) {
    if (route_trace().watch || route_trace().mtp != nullptr || route_trace().serial != nullptr) {
        const char* name = nullptr;
        check(cudaFuncGetName(&name, function) == cudaSuccess, "Cannot identify decode kernel");
        record_launch(name, grid, block);
        if (route_trace().mtp != nullptr || route_trace().serial != nullptr) {
            return real_cudaLaunchKernel(function, grid, block, args, shared, stream);
        }
        record_legacy_launch(name, grid, block);
    }
    return real_cudaLaunchKernel(function, grid, block, args, shared, stream);
}

int main(int argc, char* const* argv) try {
    const sglang::testing::ModelExecutionFixture model({.ops = sglang_ops_sm100_test_plugin_v1()});
    if (argc == 2 && std::string_view(argv[1]) == "--mtp-ranked-narrow") {
        mtp_rank_long<false>();
        return 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--mtp-ranked-wide") {
        mtp_rank_long<true>();
        return 0;
    }
    if (argc == 4 && std::string_view(argv[2]) == "--mtp-crossings") {
        mtp_crossings({argv[1], argv[3]});
        return 0;
    }
    if (argc == 4 && std::string_view(argv[2]) == "--mtp-mixed") {
        mtp_mixed({argv[1], argv[3]});
        return 0;
    }
    if (argc == 4 && std::string_view(argv[2]) == "--serial-prefill") {
        serial_prefill({argv[1], argv[3]});
        return 0;
    }
    check(argc >= 3 && argc <= 5,
          "Usage: long-decode-routes CHECKPOINT "
          "{PROMPT [LOGITS [TEACHER]]|--mtp-crossings IDS|--mtp-mixed IDS|--serial-prefill IDS} "
          "or long-decode-routes --mtp-ranked-narrow|--mtp-ranked-wide");
    const Decoder decoder(argv[1], 0, false);
    check(decoder.uses_b200_operators(), "Long decode route check requires a B200");
    const DecoderBatchOptions options{
        .cuda_graphs = true,
        .max_lanes = slots,
        .max_num_batched_tokens = 32768,
    };
    const auto prompt = read_prompt(argv[2]);
    const auto teacher = argc == 5 ? read_prompt(argv[4]) : std::vector<int>{};
    check(teacher.empty() ||
              ((teacher.size() == 3 * std::size_t{wide_slots} ||
                teacher.size() == (3 * std::size_t{wide_slots}) + 1) &&
               std::all_of(teacher.begin(), teacher.end(),
                           [](int token) { return token >= 0 && token < vocabulary; })),
          "Expected 15 in-vocabulary teacher IDs with an optional shared first ID");
    LogitCapture capture(argc >= 4 ? argv[3] : nullptr);
    DecoderOptions greedy;
    greedy.max_new_tokens = 24;
    greedy.seed = 9001;
    {
        DecoderBatch batch(decoder, options);
        mixed_lengths(batch, prompt, greedy, capture);
    }
    {
        DecoderBatch batch(decoder, options);
        all_long(batch, prompt, greedy, capture, teacher);
    }
    DecoderBatch batch(decoder, options);
    narrow_lengths(batch, prompt, greedy);
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
