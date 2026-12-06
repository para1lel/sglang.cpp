#include "sglang/model_deepseek_v41/detail/session.h"
#include "sglang/model_deepseek_v41/device.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>

extern "C" const SglangPluginV1* sglang_cuda_execution_test_plugin_v1();

namespace ds = sglang::deepseek_v41;

namespace {

constexpr uint16_t neg_inf = 0xff80;
constexpr uint16_t pos_inf = 0x7f80;
constexpr uint16_t nan_score = 0x7fc0;
constexpr uint16_t zero = 0;
constexpr int32_t first = 7;
constexpr int32_t second = 4098;
constexpr int32_t no_mass = 0;
constexpr int32_t ties = 1;
constexpr int32_t infinite_max = 2;
constexpr int32_t nan_first = 3;
constexpr int32_t nan_inside = 4;
constexpr int32_t score_rows = 5;
constexpr uint64_t boundary_seed = 0xe1f58ac49f48e405;
constexpr uint64_t wrap_counter = std::numeric_limits<uint64_t>::max();

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

SglangModelRequestV1 input(bool greedy) {
    static constexpr int32_t prompt = 100;
    SglangModelRequestV1 request{};
    request.prompt = {&prompt, 1};
    request.options.max_new_tokens = 16;
    request.options.stop_token_id = -1;
    request.options.temperature = greedy ? 0 : 1;
    request.options.top_k = -1;
    request.options.top_p = 1;
    request.options.repetition_penalty = 1;
    request.options.generated_top_logprobs = -1;
    return request;
}

std::vector<uint16_t> packed_scores() {
    std::vector<uint16_t> scores(size_t{score_rows} * ds::vocabulary, neg_inf);
    const std::span packed(scores);
    const auto row = [&](size_t index) {
        return packed.subspan(index * ds::vocabulary, ds::vocabulary);
    };
    row(ties)[first] = zero;
    row(ties)[second] = zero;
    row(infinite_max)[first] = pos_inf;
    row(nan_first).front() = nan_score;
    row(nan_first)[first] = zero;
    row(nan_inside)[first] = zero;
    row(nan_inside)[second] = nan_score;
    return scores;
}

SglangCapabilityV1 execution_binding(void* instance) {
    SglangCapabilityV1 binding{};
    SglangErrorV1 error{};
    const auto& api = *sglang_cuda_execution_test_plugin_v1();
    require(api.get_capability(instance, SGLANG_CUDA_EXECUTION_CAPABILITY, &binding, &error) == 0,
            error.message);
    return binding;
}

std::vector<int32_t> device_tokens(std::span<const uint16_t> scores,
                                   std::span<const ds::OrdinarySample> samples) {
    const ds::DeviceGuard guard(0);
    const ds::DeviceStream stream(0);
    const auto& api = *sglang_cuda_execution_test_plugin_v1();
    void* instance = nullptr;
    SglangErrorV1 error{};
    require(api.start(nullptr, nullptr, &instance, &error) == 0, error.message);
    const auto stop = [&api](void* owner) { static_cast<void>(api.stop(owner, nullptr)); };
    const std::unique_ptr<void, decltype(stop)> execution(instance, stop);
    constexpr std::array devices{0};
    const ds::DevicePools pools(execution_binding(instance), devices, 0.92);
    const ds::DevicePoolScope scope(pools);
    const auto count = static_cast<int32_t>(samples.size());
    const bool stochastic =
        std::ranges::any_of(samples, [](const auto& sample) { return !sample.greedy; });
    std::vector<int32_t> output(samples.size());
    const ds::DeviceBuffer logits(0, scores.size_bytes());
    const ds::DeviceBuffer inputs(0, samples.size_bytes());
    const ds::DeviceBuffer tokens(0, output.size() * sizeof(int32_t));
    const ds::DeviceBuffer tiles(0, ds::ordinary_sampling_tile_bytes(count));
    const size_t weights_bytes = samples.size() * ds::vocabulary * sizeof(float);
    const ds::DeviceBuffer weights(0, stochastic ? weights_bytes : 0);
    ds::check_cuda(
        cudaMemcpy(logits.data(), scores.data(), scores.size_bytes(), cudaMemcpyHostToDevice),
        "Upload oracle logits");
    ds::check_cuda(
        cudaMemcpy(inputs.data(), samples.data(), samples.size_bytes(), cudaMemcpyHostToDevice),
        "Upload oracle draws");
    const ds::OrdinarySampling batch{
        static_cast<const uint16_t*>(logits.data()),
        static_cast<const ds::OrdinarySample*>(inputs.data()),
        static_cast<int32_t*>(tokens.data()),
        tiles.data(),
        static_cast<float*>(weights.data()),
    };
    ds::check_cuda(ds::sample_ordinary(batch, count, stream.get()), "Launch ordinary sampler");
    stream.synchronize();
    ds::check_cuda(cudaMemcpy(output.data(), tokens.data(), tokens.size(), cudaMemcpyDeviceToHost),
                   "Read oracle tokens");
    return output;
}

void check_cdf(std::span<const uint16_t> scores) {
    const std::array samples{
        ds::OrdinarySample{0.5 - 0x1p-18, ties, false},
        ds::OrdinarySample{0.5 - 0x1p-22, ties, false},
        ds::OrdinarySample{0.5, ties, false},
        ds::OrdinarySample{0.5 + 0x1p-22, ties, false},
        ds::OrdinarySample{0.5 + 0x1p-18, ties, false},
        ds::OrdinarySample{1.0 - 0x1p-52, ties, false},
    };
    const int32_t fallback = ds::ordinary_sample_host;
    const std::array expected{first, fallback, fallback, fallback, second, fallback};
    require(std::ranges::equal(device_tokens(scores, samples), expected), "CDF boundary selection");
}

void check_sample_and_rng(std::span<const uint16_t> scores) {
    struct Case {
        int32_t row;
        bool greedy;
        uint64_t seed;
        uint64_t counter;
        int32_t device_token;
        int32_t token;
    };
    const std::array cases{
        Case{ties, false, boundary_seed, wrap_counter, ds::ordinary_sample_host, second},
        Case{ties, false, boundary_seed, 0, first, first},
        Case{ties, true, boundary_seed, 0, first, first},
        Case{no_mass, false, boundary_seed, 0, -1, -1},
        Case{infinite_max, false, boundary_seed, 0, -1, -1},
        Case{nan_first, false, boundary_seed, 0, -1, -1},
        Case{nan_inside, false, boundary_seed, 0, -1, -1},
        Case{infinite_max, true, boundary_seed, 0, -1, -1},
        Case{nan_first, true, boundary_seed, 0, -1, -1},
        Case{nan_inside, true, boundary_seed, 0, first, first},
    };
    std::array<ds::OrdinarySample, cases.size()> samples{};
    for (size_t i = 0; i < cases.size(); ++i) {
        const auto& test = cases[i];
        ds::DraftRandom random{test.seed, test.counter};
        samples[i] = {test.greedy ? 0.0 : random.uniform(), test.row, test.greedy};
    }
    const auto tokens = device_tokens(scores, samples);
    ds::Sampler host_sampler;
    ds::Sampler candidate_sampler;
    std::vector<float> logits(ds::vocabulary);
    for (size_t i = 0; i < cases.size(); ++i) {
        const auto& test = cases[i];
        const auto row =
            scores.subspan(static_cast<size_t>(test.row) * ds::vocabulary, ds::vocabulary);
        std::ranges::transform(row, logits.begin(), [](uint16_t bits) {
            return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16);
        });
        ds::Request host_request(input(test.greedy), {}, test.seed);
        ds::Request candidate_request(input(test.greedy), {}, test.seed);
        host_request.random.counter = candidate_request.random.counter = test.counter;
        const int32_t host = host_sampler.sample(host_request, logits);
        const auto fallback = tokens[i] == ds::ordinary_sample_host ? std::span<const float>{logits}
                                                                    : std::span<const float>{};
        const int32_t candidate = ds::finish_ordinary_sample(candidate_sampler, candidate_request,
                                                             samples[i], tokens[i], fallback);
        require(tokens[i] == test.device_token && candidate == test.token && candidate == host,
                "Ordinary sample differs from the host token");
        require(candidate_request.random.seed == host_request.random.seed &&
                    candidate_request.random.counter == host_request.random.counter,
                "Ordinary sample differs from the host RNG state");
    }
    const std::array greedy{ds::OrdinarySample{0, ties, true}};
    require(device_tokens(scores, greedy).front() == first, "Greedy-only launch changed tie order");
}

void check_greedy_draft() {
    constexpr int width = 4;
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    constexpr float inf = std::numeric_limits<float>::infinity();
    const std::array<int32_t, ds::draft_block_size> tokens{1, 1, 1, 1, 1};
    const std::array<std::span<const float>, ds::draft_block_size> proposals{};
    constexpr auto steps = static_cast<size_t>(ds::draft_block_size);
    std::array<float, (steps + 1) * width> logits{};
    for (size_t step = 0; step <= steps; ++step) {
        const size_t offset = step * width;
        logits[offset] = -inf;
        logits[offset + 1] = 2;
        logits[offset + 2] = 2;
        logits[offset + 3] = nan;
    }
    ds::DraftRandom random{17, 9};
    const auto verify = [&] {
        return ds::verify_draft(tokens, logits, proposals, width, true, random);
    };
    const auto bonus = verify();
    require(bonus.accepted == ds::draft_block_size && bonus.next_token == 1,
            "Greedy draft did not retain the lowest tied token");
    logits[width] = 3;
    const auto correction = verify();
    require(correction.accepted == 1 && correction.next_token == 0,
            "Greedy draft did not return the first correction");
    logits[steps * width] = inf;
    require(verify().next_token == -1, "Greedy draft accepted a later infinite maximum");
    logits[steps * width] = nan;
    const auto invalid = verify();
    require(invalid.accepted == 0 && invalid.next_token == -1,
            "Greedy draft accepted a later leading NaN");
    require(random.counter == 9, "Greedy draft advanced the RNG");
}

void check_force_host() {
    constexpr char env_var[] = "SGLANG_DEEPSEEK_V41_FORCE_HOST_SAMPLING";
    SglangPluginArgsV1 args{};
    const auto check_route = [&](bool force) {
        ds::RankWave wave;
        wave.score_indices.push_back(32);
        ds::Request request(input(false), {}, 61000);
        ds::WaveLane lane;
        lane.request = &request;
        const auto settings = ds::read_settings(args);
        wave.route_scores(lane, 0, !settings.force_host_sampling);
        require(lane.ordinary.has_value() == !force &&
                    wave.host_score_rows == static_cast<size_t>(force),
                "Force-host score route");
        require(request.random.counter == 0, "Score routing advanced the RNG");
    };
    require(setenv(env_var, "1", 1) == 0, "Could not enable force-host sampling");
    check_route(true);
    require(unsetenv(env_var) == 0, "Could not restore ordinary sampling");
    check_route(false);
}

}

int main() {
    try {
        const auto scores = packed_scores();
        check_cdf(scores);
        check_sample_and_rng(scores);
        check_force_host();
        check_greedy_draft();
        std::cout << "DeepSeek ordinary sampler oracle passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
