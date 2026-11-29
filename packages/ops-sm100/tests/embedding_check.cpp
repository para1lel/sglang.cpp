#include "sglang/ops_sm100/testing/cuda_fixture.h"

#include "sglang/core/plugin_runtime.h"
#include "sglang/ops/sm100.h"
#include "sglang/text_attention.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <type_traits>

namespace {

using cuda_fixture::check;
using cuda_fixture::DeviceBuffer;

constexpr int vocabulary = 4;
constexpr int width = 513;
using Row = std::array<std::uint16_t, width>;
using Weights = std::array<Row, vocabulary>;

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void check_rows(const SglangOpsSm100V1& api, const SglangOpsSm100ContextV1* context,
                const Weights& host, const DeviceBuffer<Row::value_type>& weight,
                cudaStream_t stream) {
    const DeviceBuffer<Row::value_type> output(3 * static_cast<std::size_t>(width));
    Row actual{};
    check(static_cast<cudaError_t>(
              api.embedding(context, weight.data, vocabulary, width, 2, output.data, stream)),
          "submit embedding");
    check(cudaStreamSynchronize(stream), "complete embedding");
    output.download(actual.data(), actual.size());
    require(actual == host[2], "single embedding differs from its source row");

    const std::array<std::int32_t, 3> tokens{3, 1, 3};
    check(static_cast<cudaError_t>(api.embedding_rows(context, weight.data, vocabulary, width,
                                                      tokens.data(), 3, output.data, stream)),
          "submit batched embedding");
    check(cudaStreamSynchronize(stream), "complete batched embedding");
    const auto gathered = output.read();
    for (std::size_t row = 0; row < tokens.size(); ++row) {
        const auto& expected = host[tokens[row]];
        require(std::equal(expected.begin(), expected.end(), gathered.data() + (row * width)),
                "batched embedding differs from its source row");
    }
}

void check_graph(const SglangOpsSm100V1& api, const SglangOpsSm100ContextV1* context,
                 const Weights& host, const DeviceBuffer<Row::value_type>& weight,
                 cudaStream_t stream) {
    const DeviceBuffer<Row::value_type> output(width);
    const DeviceBuffer<std::byte> candidate(sizeof(SglangOpsSm100LogitCandidateV1));
    const DeviceBuffer<std::uint16_t> q_gate(sglang::text_gqa_q_gate_width);
    const DeviceBuffer<std::uint16_t> attention(sglang::text_gqa_q_width);
    const DeviceBuffer<std::uint16_t> gated(sglang::text_gqa_q_width);
    check(cudaMemset(q_gate.data, 0, q_gate.count * sizeof(std::uint16_t)));
    std::array<std::uint16_t, sglang::text_gqa_q_width> ones{};
    ones.fill(0x3f80);
    attention.upload(ones.data(), ones.size());
    const auto* previous = reinterpret_cast<const SglangOpsSm100LogitCandidateV1*>(candidate.data);
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    const auto decode = static_cast<cudaError_t>(api.decode_embedding(
        context, weight.data, vocabulary, width, previous, output.data, stream));
    const auto postgate = static_cast<cudaError_t>(api.attention->text_gqa_postgate(
        context, 1, reinterpret_cast<const SglangOpsSm100Bf16*>(q_gate.data),
        reinterpret_cast<const SglangOpsSm100Bf16*>(attention.data),
        reinterpret_cast<SglangOpsSm100Bf16*>(gated.data), stream));
    cudaGraph_t captured = nullptr;
    const auto capture = cudaStreamEndCapture(stream, &captured);
    const std::unique_ptr<std::remove_pointer_t<cudaGraph_t>, decltype(&cudaGraphDestroy)> graph(
        captured, cudaGraphDestroy);
    check(decode, "capture decode embedding");
    check(postgate, "capture GQA postgate");
    check(capture, "end composed graph capture");
    cudaGraphExec_t executable = nullptr;
    check(cudaGraphInstantiateWithFlags(&executable, graph.get(), 0), "instantiate composed graph");
    const std::unique_ptr<std::remove_pointer_t<cudaGraphExec_t>, decltype(&cudaGraphExecDestroy)>
        replay(executable, cudaGraphExecDestroy);

    for (const int token : {1, 3, -1, vocabulary}) {
        const SglangOpsSm100LogitCandidateV1 next{.score = 0.0F, .token_id = token};
        const auto* bytes = reinterpret_cast<const std::byte*>(&next);
        candidate.upload(bytes, candidate.count);
        check(cudaGraphLaunch(replay.get(), stream), "launch composed graph");
        check(cudaStreamSynchronize(stream), "complete composed graph");
        Row actual{};
        output.download(actual.data(), actual.size());
        const int expected = token >= 0 && token < vocabulary ? token : 0;
        require(actual == host[expected], "captured decode differs from its source row");
    }
    require(std::ranges::all_of(gated.read(), [](std::uint16_t value) { return value == 0x3f00; }),
            "captured attention differs from the gated input");
}

void run(const char* library, const char* version, std::string_view implementation,
         const char* attention_library, const char* attention_version) {
    sglang::core::PluginRuntime runtime;
    const auto loaded = runtime.apply(
        {
            {library, "ops-sm100", version},
            {attention_library, "ops-sm100-attention", attention_version},
        },
        {});
    require(loaded.applied, loaded.error.c_str());
    const auto capability = runtime.resolve(SGLANG_OPS_SM100_CAPABILITY, SGLANG_OPS_SM100_VERSION);
    if (!capability) {
        throw std::runtime_error("CUDA operator capability unavailable");
    }
    const auto* api = static_cast<const SglangOpsSm100V1*>(capability->api);
    require(api != nullptr && api->struct_size >= sizeof(*api) && api->implementation != nullptr &&
                api->embedding != nullptr && api->embedding_rows != nullptr &&
                api->decode_embedding != nullptr && api->attention != nullptr &&
                api->attention->text_gqa_postgate != nullptr &&
                implementation == api->implementation,
            "unexpected CUDA operator implementation");

    Weights host{};
    const DeviceBuffer<Row::value_type> weight(static_cast<std::size_t>(vocabulary) * width);
    for (int row = 0; row < vocabulary; ++row) {
        for (int column = 0; column < width; ++column) {
            host[row][column] = static_cast<Row::value_type>(0x3f00 + (row * width) + column);
        }
        check(cudaMemcpy(weight.data + (static_cast<std::size_t>(row) * width), host[row].data(),
                         sizeof(Row), cudaMemcpyHostToDevice));
    }
    const cuda_fixture::Stream stream;
    const auto* context = static_cast<const SglangOpsSm100ContextV1*>(capability->context);
    check_rows(*api, context, host, weight, stream.get());
    check_graph(*api, context, host, weight, stream.get());
    const auto missing = runtime.apply({{library, "ops-sm100", version}}, {});
    require(!missing.applied, "CUDA operators loaded without the attention provider");
    check_rows(*api, context, host, weight, stream.get());
    const auto stopped = runtime.shutdown();
    require(stopped.applied, stopped.error.c_str());
}
}

int main(int argc, const char* const* argv) {
    if (argc != 6) {
        std::cerr << "Usage: ops-sm100-embedding-check LIBRARY VERSION IMPLEMENTATION "
                     "ATTENTION_LIBRARY ATTENTION_VERSION\n";
        return 2;
    }
    try {
        run(argv[1], argv[2], argv[3], argv[4], argv[5]);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
