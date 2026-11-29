#include "sglang/decoder_verify.h"

#include <dlfcn.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace {

bool failed = false;
bool pending = false;
bool fail_drain = false;
int launches = 0;

const std::byte*& verifier_host_binding() {
    static const std::byte* binding = nullptr;
    return binding;
}

bool enabled(std::string_view boundary) {
    const auto* mode = std::getenv("BATCH_GRAPH_FAILURE");
    return mode && mode == boundary;
}

bool inject(std::string_view boundary) {
    if (!failed && enabled(boundary)) {
        failed = true;
        std::fprintf(stderr, "inject: %.*s\n", static_cast<int>(boundary.size()), boundary.data());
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
        verifier_host_binding() = static_cast<const std::byte*>(*address);
    }
    return status;
}

extern "C" cudaError_t cudaFreeHost(void* address) {
    static const auto real =
        reinterpret_cast<decltype(&cudaFreeHost)>(dlsym(RTLD_NEXT, "cudaFreeHost"));
    const auto status = real(address);
    if (address == verifier_host_binding() && status == cudaSuccess) {
        verifier_host_binding() = nullptr;
    }
    return status;
}

extern "C" cudaError_t cudaMemcpyAsync(void* destination, const void* source, std::size_t bytes,
                                       cudaMemcpyKind kind, cudaStream_t stream) {
    using Function = cudaError_t (*)(void*, const void*, std::size_t, cudaMemcpyKind, cudaStream_t);
    static const auto real = reinterpret_cast<Function>(dlsym(RTLD_NEXT, "cudaMemcpyAsync"));
    constexpr auto token_offset = offsetof(sglang::decoder::VerificationGraphBinding, tokens);
    constexpr std::size_t k1_token_bytes = 2 * sizeof(int);
    const auto* binding = verifier_host_binding();
    if (launches == 1 && binding != nullptr && kind == cudaMemcpyHostToDevice &&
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

extern "C" cudaError_t cudaGraphInstantiate(cudaGraphExec_t* executable,
                                            cudaGraph_t graph, unsigned long long flags) {
    using Function = cudaError_t (*)(cudaGraphExec_t*, cudaGraph_t, unsigned long long);
    static const auto real = reinterpret_cast<Function>(dlsym(RTLD_NEXT, "cudaGraphInstantiate"));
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
    if (++launches == 2 && inject("launch")) {
        return cudaErrorInvalidResourceHandle;
    }
    const auto* mode = std::getenv("BATCH_GRAPH_FAILURE");
    if (launches == 2 && mode && std::string_view(mode) == "exec-cleanup") {
        return cudaErrorInvalidResourceHandle;
    }
    const auto status = real(executable, stream);
    pending = status == cudaSuccess;
    if (pending && launches == 2 && inject("submitted")) {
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
    static const auto real = reinterpret_cast<decltype(&cudaGraphExecDestroy)>(
        dlsym(RTLD_NEXT, "cudaGraphExecDestroy"));
    if (inject("exec-cleanup")) {
        return cudaErrorInvalidResourceHandle;
    }
    return real(executable);
}

extern "C" cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    static const auto real = reinterpret_cast<decltype(&cudaStreamSynchronize)>(
        dlsym(RTLD_NEXT, "cudaStreamSynchronize"));
    if (fail_drain) {
        fail_drain = false;
        std::fputs("inject: terminal drain failure\n", stderr);
        return cudaErrorIllegalAddress;
    }
    if (pending && inject("hard-drain")) {
        pending = false;
        fail_drain = true;
        return cudaErrorInvalidValue;
    }
    if (pending && inject("hard")) {
        pending = false;
        return cudaErrorIllegalAddress;
    }
    return real(stream);
}
