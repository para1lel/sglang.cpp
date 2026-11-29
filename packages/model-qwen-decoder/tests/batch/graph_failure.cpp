#include "sglang/decoder_verify.h"

#include <dlfcn.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string_view>

namespace {

struct Failure {
    bool injected = false;
    bool pending = false;
    bool fail_drain = false;
    int launches = 0;
    const std::byte* verifier_host_binding = nullptr;
};

Failure& graph_failure() {
    static Failure failure;
    return failure;
}

bool enabled(std::string_view boundary) {
    const auto* mode = std::getenv("BATCH_GRAPH_FAILURE");
    return (mode != nullptr) && mode == boundary;
}

bool inject(std::string_view boundary) {
    auto& failure = graph_failure();
    if (!failure.injected && enabled(boundary)) {
        failure.injected = true;
        std::cerr << "inject: " << boundary << '\n';
        return true;
    }
    return false;
}

}

extern "C" cudaError_t cudaMallocHost(void** address, std::size_t bytes) {
    using Function = cudaError_t (*)(void**, std::size_t);
    static const auto real = reinterpret_cast<Function>(dlsym(RTLD_NEXT, "cudaMallocHost"));
    const bool verifier = bytes == sizeof(sglang::decoder::VerificationGraphBinding);
    if (verifier && inject("prepare")) {
        return cudaErrorMemoryAllocation;
    }
    const auto status = real(address, bytes);
    if (verifier && status == cudaSuccess && enabled("upload")) {
        graph_failure().verifier_host_binding = static_cast<const std::byte*>(*address);
    }
    return status;
}

extern "C" cudaError_t cudaFreeHost(void* address) {
    static const auto real =
        reinterpret_cast<decltype(&cudaFreeHost)>(dlsym(RTLD_NEXT, "cudaFreeHost"));
    const auto status = real(address);
    auto& binding = graph_failure().verifier_host_binding;
    if (address == binding && status == cudaSuccess) {
        binding = nullptr;
    }
    return status;
}

extern "C" cudaError_t cudaMemcpyAsync(void* destination, const void* source, std::size_t bytes,
                                       cudaMemcpyKind kind, cudaStream_t stream) {
    using Function = cudaError_t (*)(void*, const void*, std::size_t, cudaMemcpyKind, cudaStream_t);
    static const auto real = reinterpret_cast<Function>(dlsym(RTLD_NEXT, "cudaMemcpyAsync"));
    constexpr auto token_offset = offsetof(sglang::decoder::VerificationGraphBinding, tokens);
    constexpr std::size_t k1_token_bytes = 2 * sizeof(int);
    const auto& failure = graph_failure();
    const auto* binding = failure.verifier_host_binding;
    if (failure.launches == 1 && binding != nullptr && kind == cudaMemcpyHostToDevice &&
        source == binding + token_offset && bytes == k1_token_bytes && inject("upload")) {
        return cudaErrorInvalidValue;
    }
    return real(destination, source, bytes, kind, stream);
}

extern "C" cudaError_t cudaStreamBeginCapture(cudaStream_t stream, cudaStreamCaptureMode mode) {
    static const auto real = reinterpret_cast<decltype(&cudaStreamBeginCapture)>(
        dlsym(RTLD_NEXT, "cudaStreamBeginCapture"));
    if (inject("begin")) {
        return cudaErrorStreamCaptureUnsupported;
    }
    return real(stream, mode);
}

extern "C" cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t* executable, cudaGraph_t graph,
                                                     unsigned long long flags) {
    static const auto real = reinterpret_cast<decltype(&cudaGraphInstantiateWithFlags)>(
        dlsym(RTLD_NEXT, "cudaGraphInstantiateWithFlags"));
    if (inject("instantiate")) {
        return cudaErrorNotSupported;
    }
    if (inject("instantiate-oom")) {
        return cudaErrorMemoryAllocation;
    }
    return real(executable, graph, flags);
}

extern "C" cudaError_t cudaGraphLaunch(cudaGraphExec_t executable, cudaStream_t stream) {
    static const auto real =
        reinterpret_cast<decltype(&cudaGraphLaunch)>(dlsym(RTLD_NEXT, "cudaGraphLaunch"));
    auto& failure = graph_failure();
    if (++failure.launches == 2 && inject("launch")) {
        return cudaErrorInvalidResourceHandle;
    }
    if (failure.launches == 2 && enabled("exec-cleanup")) {
        return cudaErrorInvalidResourceHandle;
    }
    const auto status = real(executable, stream);
    failure.pending = status == cudaSuccess;
    if (failure.pending && failure.launches == 2 && inject("submitted")) {
        return cudaErrorInvalidResourceHandle;
    }
    return status;
}

extern "C" cudaError_t cudaGraphDestroy(cudaGraph_t graph) {
    static const auto real =
        reinterpret_cast<decltype(&cudaGraphDestroy)>(dlsym(RTLD_NEXT, "cudaGraphDestroy"));
    if (inject("cleanup")) {
        return cudaErrorInvalidResourceHandle;
    }
    return real(graph);
}

extern "C" cudaError_t cudaGraphExecDestroy(cudaGraphExec_t executable) {
    static const auto real =
        reinterpret_cast<decltype(&cudaGraphExecDestroy)>(dlsym(RTLD_NEXT, "cudaGraphExecDestroy"));
    if (inject("exec-cleanup")) {
        return cudaErrorInvalidResourceHandle;
    }
    return real(executable);
}

extern "C" cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    static const auto real = reinterpret_cast<decltype(&cudaStreamSynchronize)>(
        dlsym(RTLD_NEXT, "cudaStreamSynchronize"));
    auto& failure = graph_failure();
    if (failure.fail_drain) {
        failure.fail_drain = false;
        (void)std::fputs("inject: terminal drain failure\n", stderr);
        return cudaErrorIllegalAddress;
    }
    if (failure.pending && inject("hard-drain")) {
        failure.pending = false;
        failure.fail_drain = true;
        return cudaErrorInvalidValue;
    }
    if (failure.pending && inject("hard")) {
        failure.pending = false;
        return cudaErrorIllegalAddress;
    }
    return real(stream);
}
