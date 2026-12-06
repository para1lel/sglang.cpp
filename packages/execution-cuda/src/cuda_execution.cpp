#include "sglang/execution_cuda/detail/arena.h"
#include "sglang/execution_cuda/detail/row_copy.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <format>
#include <mutex>
#include <string_view>
#include <utility>
#include <new>
#include <vector>

namespace {

struct Execution {
    std::mutex mutex;
    std::vector<int> devices;
    std::atomic_size_t resources;
    sglang::execution::ArenaRegistry arenas;
    std::atomic_size_t captures;
};

Execution& execution(void* context) noexcept {
    return *static_cast<Execution*>(context);
}

cudaError_t add_device(Execution& state, int device) noexcept {
    try {
        const std::scoped_lock lock(state.mutex);
        if (std::find(state.devices.begin(), state.devices.end(), device) == state.devices.end())
            state.devices.push_back(device);
        return cudaSuccess;
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    } catch (...) {
        return cudaErrorUnknown;
    }
}

cudaError_t remember_device(Execution& state) noexcept {
    int device = 0;
    const auto status = cudaGetDevice(&device);
    return status != cudaSuccess ? status : add_device(state, device);
}

int32_t create_stream(void* context, uint32_t flags, SglangCudaStreamV1** stream,
                      void** native_stream) noexcept {
    if (stream == nullptr || native_stream == nullptr)
        return cudaErrorInvalidValue;
    auto& state = execution(context);
    if (const auto status = remember_device(state); status != cudaSuccess)
        return status;
    cudaStream_t native = nullptr;
    const auto status = cudaStreamCreateWithFlags(&native, flags);
    if (status == cudaSuccess) {
        state.resources.fetch_add(1, std::memory_order_relaxed);
        *stream = reinterpret_cast<SglangCudaStreamV1*>(native);
        *native_stream = native;
    }
    return status;
}

int32_t synchronize_stream([[maybe_unused]] const void* const context, void* stream) noexcept {
    return cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
}

template <typename Handle, typename Destroy>
int32_t release(Execution& state, Handle handle, Destroy destroy) noexcept {
    if (handle == nullptr)
        return cudaErrorInvalidValue;
    const auto status = destroy(handle);
    if (status == cudaSuccess)
        state.resources.fetch_sub(1, std::memory_order_relaxed);
    return status;
}

int32_t destroy_stream(void* context, SglangCudaStreamV1* stream) noexcept {
    return release(execution(context), reinterpret_cast<cudaStream_t>(stream), cudaStreamDestroy);
}

int32_t allocate_workspace(void* context, size_t bytes, SglangCudaWorkspaceV1** workspace,
                           void** device_address) noexcept {
    if (bytes == 0 || workspace == nullptr || device_address == nullptr)
        return cudaErrorInvalidValue;
    auto& state = execution(context);
    if (const auto status = remember_device(state); status != cudaSuccess)
        return status;
    void* pointer = nullptr;
    const auto status = cudaMalloc(&pointer, bytes);
    if (status == cudaSuccess) {
        state.resources.fetch_add(1, std::memory_order_relaxed);
        *workspace = static_cast<SglangCudaWorkspaceV1*>(pointer);
        *device_address = pointer;
    }
    return status;
}

int32_t release_workspace(void* context, SglangCudaWorkspaceV1* workspace) noexcept {
    return release(execution(context), static_cast<void*>(workspace), cudaFree);
}

int32_t begin_capture(void* const context, void* stream) noexcept {
    auto& state = execution(context);
    if (const auto status = remember_device(state); status != cudaSuccess)
        return status;
    const auto status =
        cudaStreamBeginCapture(static_cast<cudaStream_t>(stream), cudaStreamCaptureModeThreadLocal);
    if (status == cudaSuccess)
        state.captures.fetch_add(1, std::memory_order_relaxed);
    return status;
}

int32_t end_capture(void* const context, void* stream, SglangCudaGraphV1** graph) noexcept {
    if (graph == nullptr)
        return cudaErrorInvalidValue;
    auto& state = execution(context);
    cudaGraph_t native = nullptr;
    const auto status = cudaStreamEndCapture(static_cast<cudaStream_t>(stream), &native);
    if (status == cudaSuccess || status == cudaErrorStreamCaptureInvalidated ||
        status == cudaErrorStreamCaptureUnjoined)
        state.captures.fetch_sub(1, std::memory_order_relaxed);
    if (native != nullptr) {
        state.resources.fetch_add(1, std::memory_order_relaxed);
        *graph = reinterpret_cast<SglangCudaGraphV1*>(native);
    }
    return status;
}

int32_t instantiate_graph(void* context, SglangCudaGraphV1* graph,
                          SglangCudaGraphExecV1** executable) noexcept {
    if (graph == nullptr || executable == nullptr)
        return cudaErrorInvalidValue;
    cudaGraphExec_t native = nullptr;
    const auto status =
        cudaGraphInstantiateWithFlags(&native, reinterpret_cast<cudaGraph_t>(graph), 0);
    if (status == cudaSuccess) {
        execution(context).resources.fetch_add(1, std::memory_order_relaxed);
        *executable = reinterpret_cast<SglangCudaGraphExecV1*>(native);
    }
    return status;
}

int32_t launch_graph([[maybe_unused]] const void* context, SglangCudaGraphExecV1* executable,
                     void* stream) noexcept {
    return cudaGraphLaunch(reinterpret_cast<cudaGraphExec_t>(executable),
                           static_cast<cudaStream_t>(stream));
}

int32_t destroy_graph(void* context, SglangCudaGraphV1* graph) noexcept {
    return release(execution(context), reinterpret_cast<cudaGraph_t>(graph), cudaGraphDestroy);
}

int32_t destroy_graph_exec(void* context, SglangCudaGraphExecV1* executable) noexcept {
    return release(execution(context), reinterpret_cast<cudaGraphExec_t>(executable),
                   cudaGraphExecDestroy);
}

int32_t quiesce_device([[maybe_unused]] const void* context, int32_t device) noexcept {
    int previous = 0;
    const auto current = cudaGetDevice(&previous);
    if (current != cudaSuccess)
        return current;
    if (previous == device)
        return cudaDeviceSynchronize();
    if (const auto select = cudaSetDevice(device); select != cudaSuccess)
        return select;
    const auto status = cudaDeviceSynchronize();
    const auto restore = cudaSetDevice(previous);
    return status != cudaSuccess ? status : restore;
}

const SglangCudaExecutionV1 api{
    sizeof(SglangCudaExecutionV1),
    create_stream,
    synchronize_stream,
    destroy_stream,
    allocate_workspace,
    release_workspace,
    begin_capture,
    end_capture,
    instantiate_graph,
    launch_graph,
    destroy_graph,
    destroy_graph_exec,
    quiesce_device,
    &sglang::execution::arena_api(),
    &sglang::execution::row_copy_api(),
};

template <typename... Args>
int fail(SglangErrorV1* error, std::format_string<Args...> message, Args&&... args) noexcept {
    if (error != nullptr) {
        try {
            const auto end = std::format_to_n(error->message, sizeof(error->message) - 1, message,
                                              std::forward<Args>(args)...);
            *end.out = '\0';
        } catch (...) {
            constexpr std::string_view generic = "CUDA execution failed";
            std::memcpy(error->message, generic.data(), generic.size());
            error->message[generic.size()] = '\0';
        }
    }
    return 1;
}

int start([[maybe_unused]] const SglangHostV1* host,
          [[maybe_unused]] const SglangPluginArgsV1* args, void** instance,
          SglangErrorV1* error) noexcept {
    if (instance == nullptr)
        return fail(error, "Missing CUDA execution instance output");
    auto* state = new (std::nothrow) Execution;
    if (state == nullptr)
        return fail(error, "Allocate CUDA execution instance");
    *instance = state;
    return 0;
}

int stop(void* instance, SglangErrorV1* error) noexcept {
    auto& state = execution(instance);
    if (state.captures.load(std::memory_order_relaxed) != 0)
        return fail(error, "CUDA execution still has active captures");
    int failed_device = -1;
    int32_t quiesce_error = cudaSuccess;
    for (const int device : state.devices) {
        const auto status = quiesce_device(instance, device);
        if (status != cudaSuccess && quiesce_error == cudaSuccess) {
            failed_device = device;
            quiesce_error = status;
        }
    }
    if (quiesce_error != cudaSuccess) {
        return fail(error, "Quiesce CUDA execution device {}: {}", failed_device,
                    cudaGetErrorString(static_cast<cudaError_t>(quiesce_error)));
    }
    if (state.resources.load(std::memory_order_relaxed) != 0)
        return fail(error, "CUDA execution still owns streams, workspaces, or graphs");
    if (const auto status = state.arenas.cleanup_error.load(); status != cudaSuccess)
        return fail(error, "Release CUDA arena: {}", cudaGetErrorString(status));
    if (state.arenas.isolated_owners.load() != 0)
        return fail(error, "CUDA execution still owns isolated arenas");
    for (const auto& [device, arena] : state.arenas.devices) {
        if (!arena.expired())
            return fail(error, "CUDA execution device {} still owns an arena", device);
    }
    delete &state;
    return 0;
}

int get_capability(void* instance, const char* name, SglangCapabilityV1* capability,
                   SglangErrorV1* error) noexcept {
    if (name == nullptr || std::strcmp(name, SGLANG_CUDA_EXECUTION_CAPABILITY) != 0 ||
        capability == nullptr)
        return fail(error, "Unknown CUDA execution capability");
    *capability = {&api, instance};
    return 0;
}

constexpr SglangCapabilitySpecV1 capabilities[]{
    {SGLANG_CUDA_EXECUTION_CAPABILITY, SGLANG_CUDA_EXECUTION_VERSION},
};
constexpr SglangPluginV1 plugin{
    SGLANG_PLUGIN_ABI_V1,
    sizeof(SglangPluginV1),
    "execution-cuda",
    SGLANG_CUDA_EXECUTION_VERSION,
    capabilities,
    1,
    nullptr,
    0,
    start,
    stop,
    get_capability,
    nullptr,
    nullptr,
};
}

extern "C" [[gnu::visibility("default")]] const SglangPluginV1* sglang_plugin_v1() {
    return &plugin;
}

namespace sglang::execution {

ArenaRegistry& arena_registry(void* context) noexcept {
    return ::execution(context).arenas;
}

cudaError_t track_device(void* context, int device) noexcept {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status != cudaSuccess)
        return status;
    if (device < 0 || device >= count)
        return cudaErrorInvalidDevice;
    return add_device(::execution(context), device);
}

}
