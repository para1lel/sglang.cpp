#include "sglang/core/plugin_runtime.h"
#include "sglang/parallel/dep_api.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

constexpr int ranks = 4;
constexpr int caller_device = 3;
constexpr int stride = 32;
constexpr std::uint8_t sentinel = 0xda;
using Buffer = std::array<std::uint8_t, static_cast<std::size_t>(stride) * ranks>;
using Traffic = std::array<std::array<std::size_t, ranks>, ranks>;
using Wave = std::array<SglangDepRankExchangeV1, ranks>;

struct RankBuffers {
    cudaStream_t stream = nullptr;
    std::uint8_t* source = nullptr;
    std::uint8_t* destination = nullptr;
};

struct Transport {
    Transport(const SglangDepV1* api, void* context) : api(api), context(context) {
    }
    Transport(const Transport&) = delete;
    Transport& operator=(const Transport&) = delete;
    Transport(Transport&&) = delete;
    Transport& operator=(Transport&&) = delete;
    ~Transport();

    const SglangDepV1* api;
    void* context;
    SglangDepGroupV1* group = nullptr;
    std::array<int32_t, ranks> devices{};
    std::array<RankBuffers, ranks> buffers{};
};

struct Payload {
    int bias{};
    int inplace = -1;
};

void require(bool condition, std::string_view reason) {
    if (!condition)
        throw std::runtime_error(std::string(reason));
}

void check(cudaError_t status, std::string_view operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

void check_abi(int status, const SglangErrorV1& error) {
    require(status == 0, error.message);
}

void check_caller() {
    int device = -1;
    check(cudaGetDevice(&device), "read caller device");
    require(device == caller_device, "DEP changed the caller device");
}

Transport::~Transport() {
    SglangErrorV1 error{};
    if (group != nullptr && api->destroy(context, group, &error) != 0) {
        std::cerr << "DEP cleanup failed: " << error.message << '\n';
        return;
    }
    for (int rank = 0; rank < ranks; ++rank) {
        const auto& buffer = buffers[rank];
        if (buffer.stream == nullptr)
            continue;
        static_cast<void>(cudaSetDevice(devices[rank]));
        static_cast<void>(cudaFree(buffer.source));
        static_cast<void>(cudaFree(buffer.destination));
        static_cast<void>(cudaStreamDestroy(buffer.stream));
    }
}

void check_arguments(Transport& transport) {
    const auto& api = *transport.api;
    require(api.struct_size == sizeof(SglangDepV1) && api.place != nullptr &&
                api.create != nullptr && api.exchange != nullptr && api.quiesce != nullptr &&
                api.destroy != nullptr,
            "incomplete DEP 1.0.0 table");
    SglangErrorV1 error{};
    auto* const context = transport.context;
    auto& group = transport.group;
    require(api.place(context, 0, nullptr, &error) == -2, "place accepted missing device output");
    require(api.create(context, nullptr, &group, &error) == -2 && group == nullptr,
            "create accepted missing device inputs");
    require(api.exchange(nullptr, nullptr, &error) == -2, "exchange accepted a missing group");
    require(api.quiesce(nullptr, &error) == -2, "quiesce accepted a missing group");
    require(api.destroy(context, nullptr, &error) == -2, "destroy accepted a missing group");
    std::cout << "DEP 1.0.0 argument validation passed\n";
}

void allocate(Transport& transport) {
    int count = 0;
    check(cudaGetDeviceCount(&count), "count visible devices");
    require(count == ranks, "expose exactly four reserved GPUs");
    check(cudaSetDevice(caller_device), "select DEP caller");
    SglangErrorV1 error{};
    const auto& api = *transport.api;
    auto& devices = transport.devices;
    check_abi(api.place(transport.context, 0, devices.data(), &error), error);
    require(devices == std::array{0, 1, 2, 3}, "unexpected DEP rank placement");
    require(api.place(transport.context, 1, devices.data(), &error) == -2,
            "placement accepted a primary outside the visible group");
    const std::array duplicate{0, 1, 1, 3};
    require(api.create(transport.context, duplicate.data(), &transport.group, &error) == -2 &&
                transport.group == nullptr,
            "creation accepted duplicate rank devices");
    check_abi(api.create(transport.context, devices.data(), &transport.group, &error), error);
    check_caller();
    for (int rank = 0; rank < ranks; ++rank) {
        auto& buffer = transport.buffers[rank];
        check(cudaSetDevice(devices[rank]), "select rank for allocations");
        check(cudaStreamCreateWithFlags(&buffer.stream, cudaStreamNonBlocking), "create stream");
        check(cudaMalloc(&buffer.source, sizeof(Buffer)), "allocate send buffer");
        check(cudaMalloc(&buffer.destination, sizeof(Buffer)), "allocate receive buffer");
    }
}

std::uint8_t payload(int source, int offset, int round_bias) {
    return static_cast<std::uint8_t>(1 + (29 * source) + offset + round_bias);
}

Wave prepare(const Transport& transport, const Traffic& traffic, Payload pattern) {
    Wave descriptors{};
    for (int rank = 0; rank < ranks; ++rank) {
        const auto& buffer = transport.buffers[rank];
        check(cudaSetDevice(transport.devices[rank]), "select rank for initialization");
        Buffer source{};
        for (int offset = 0; offset < stride * ranks; ++offset)
            source[offset] = payload(rank, offset % stride, pattern.bias);
        check(cudaMemcpyAsync(buffer.source, source.data(), source.size(), cudaMemcpyHostToDevice,
                              buffer.stream),
              "write known traffic");
        check(cudaMemsetAsync(buffer.destination, sentinel, sizeof(Buffer), buffer.stream),
              "fill receive guard bytes");
        check(cudaStreamSynchronize(buffer.stream), "finish traffic initialization");
        descriptors[rank].stream = buffer.stream;
        for (int peer = 0; peer < ranks; ++peer) {
            const auto send = traffic[rank][peer];
            const auto receive = traffic[peer][rank];
            auto* destination =
                rank == peer && rank == pattern.inplace ? buffer.source : buffer.destination;
            const auto offset = static_cast<std::size_t>(peer) * stride;
            descriptors[rank].peers[peer] = {
                send != 0 ? buffer.source + offset : nullptr,
                send,
                receive != 0 ? destination + offset : nullptr,
                receive,
            };
        }
    }
    check(cudaSetDevice(caller_device), "restore DEP caller");
    return descriptors;
}

void compare(const Transport& transport, const Traffic& traffic, Payload pattern) {
    for (int rank = 0; rank < ranks; ++rank) {
        const auto& buffer = transport.buffers[rank];
        check(cudaSetDevice(transport.devices[rank]), "select rank for readback");
        Buffer source{};
        Buffer destination{};
        check(cudaMemcpy(source.data(), buffer.source, source.size(), cudaMemcpyDeviceToHost),
              "read source guards");
        check(cudaMemcpy(destination.data(), buffer.destination, destination.size(),
                         cudaMemcpyDeviceToHost),
              "read exchanged bytes");
        for (int peer = 0; peer < ranks; ++peer) {
            for (int offset = 0; offset < stride; ++offset) {
                const auto index = (peer * stride) + offset;
                const bool copied = (rank != peer || rank != pattern.inplace) &&
                                    std::cmp_less(offset, traffic[peer][rank]);
                const auto expected = copied ? payload(peer, offset, pattern.bias) : sentinel;
                const auto source_byte = payload(rank, offset, pattern.bias);
                if (destination[index] != expected || source[index] != source_byte) {
                    throw std::runtime_error("Unexpected DEP byte at rank " + std::to_string(rank) +
                                             " from peer " + std::to_string(peer) + " offset " +
                                             std::to_string(offset));
                }
            }
        }
    }
    check(cudaSetDevice(caller_device), "restore DEP caller after readback");
}

void run_exchange(const Transport& transport, const Wave& descriptors) {
    SglangErrorV1 error{};
    check_abi(transport.api->exchange(transport.group, descriptors.data(), &error), error);
    check_caller();
    check_abi(transport.api->quiesce(transport.group, &error), error);
    check_caller();
}

void check_waves(Transport& transport) {
    const Traffic empty{};
    run_exchange(transport, prepare(transport, empty, {0}));
    compare(transport, empty, {0});
    const Traffic sparse{{{0, 7, 0, 0}, {0, 5, 13, 0}, {19, 0, 3, 0}, {0, 0, 0, 0}}};
    const auto valid = prepare(transport, sparse, {17, 2});
    auto mismatch = valid;
    mismatch[0].peers[2].receive_bytes = 18;
    SglangErrorV1 error{};
    require(transport.api->exchange(transport.group, mismatch.data(), &error) == -2 &&
                std::string_view(error.message).contains("byte counts must match"),
            "a mismatched receive did not report the expected argument error");
    check_caller();
    check_abi(transport.api->quiesce(transport.group, &error), error);
    compare(transport, empty, {17});
    run_exchange(transport, valid);
    compare(transport, sparse, {17, 2});
    const Traffic full{{{0, 11, 0, 0}, {0, 0, 14, 0}, {0, 0, 0, 17}, {20, 0, 0, 0}}};
    run_exchange(transport, prepare(transport, full, {64}));
    compare(transport, full, {64});
    check_abi(transport.api->destroy(transport.context, transport.group, &error), error);
    transport.group = nullptr;
    check_caller();
    std::cout << "DEP4 delivered 44 sparse-wave bytes and 62 full-wave bytes, with byte-exact "
                 "sources and guards. Empty and mismatched waves changed zero payload bytes.\n";
}

}

int main(int argc, char* const* argv) try {
    require(argc == 5 || (argc == 6 && std::string_view(argv[5]) == "--abi-only"),
            "expected execution-cuda, service-control, telemetry and parallel-runtime DSOs");
    const bool abi_only = argc == 6;
    std::vector<sglang::core::PluginSelection> plugins;
    plugins.emplace_back(argv[1], "execution-cuda", "2.0.0");
    plugins.emplace_back(argv[2], "service-control", "1.0.0");
    plugins.emplace_back(argv[3], "telemetry", "1.0.0");
    plugins.emplace_back(argv[4], "parallel-runtime", "2.0.0");
    sglang::core::PluginRuntime runtime;
    const auto opened = runtime.apply(std::move(plugins), {"dep4-transport-check"});
    require(opened.applied, opened.error);
    const auto binding = runtime.resolve("sglang.parallel.dep", "1.0.0");
    if (!binding || runtime.resolve("sglang.parallel.dep", "2.0.0"))
        throw std::runtime_error("DEP capability version mismatch");
    {
        Transport transport{static_cast<const SglangDepV1*>(binding->api), binding->context};
        check_arguments(transport);
        if (!abi_only) {
            allocate(transport);
            check_waves(transport);
        }
    }
    const auto closed = runtime.shutdown();
    require(closed.applied, closed.error);
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
