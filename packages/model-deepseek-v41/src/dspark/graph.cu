#include "sglang/model_deepseek_v41/dspark/graph.h"

#include "sglang/model_deepseek_v41/device.h"

#include <cuda_runtime.h>

#include <exception>
#include <memory>
#include <type_traits>

namespace sglang::deepseek_v41 {
namespace {

__global__ void select_draft_width(cudaGraphConditionalHandle handle, const int32_t* active,
                                   int32_t first, int32_t last) {
    const int32_t count = *active;
    const auto body =
        static_cast<unsigned>(count >= first && count <= last ? count - first : last - first + 1);
    cudaGraphSetConditional(handle, body);
}

bool accept(cudaError_t status, const char* operation) {
    if (status == cudaErrorMemoryAllocation || status == cudaErrorNotSupported ||
        status == cudaErrorStreamCaptureUnsupported ||
        status == cudaErrorStreamCaptureInvalidated) {
        return false;
    }
    check_cuda(status, operation);
    return true;
}

cudaError_t capture_body(cudaStream_t stream, cudaGraph_t body, int32_t count,
                         const std::function<void(int32_t)>& enqueue) {
    const auto begin = cudaStreamBeginCaptureToGraph(stream, body, nullptr, nullptr, 0,
                                                     cudaStreamCaptureModeThreadLocal);
    if (begin != cudaSuccess) {
        return begin;
    }
    std::exception_ptr failure;
    try {
        enqueue(count);
    } catch (...) {
        failure = std::current_exception();
    }
    cudaGraph_t captured = nullptr;
    const auto end = cudaStreamEndCapture(stream, &captured);
    if (failure) {
        std::rethrow_exception(failure);
    }
    return end;
}

}

DraftGraphSwitch::DraftGraphSwitch(int device, cudaStream_t stream)
    : device_(device), stream_(stream) {
}

DraftGraphSwitch::~DraftGraphSwitch() {
    if (exec_ == nullptr) {
        return;
    }
    int previous = 0;
    if (cudaGetDevice(&previous) == cudaSuccess && cudaSetDevice(device_) == cudaSuccess) {
        static_cast<void>(cudaGraphExecDestroy(exec_));
        static_cast<void>(cudaSetDevice(previous));
    }
}

bool DraftGraphSwitch::capture(const int32_t* active, int32_t first, int32_t last,
                               const std::function<void(int32_t)>& enqueue) {
    const DeviceGuard guard(device_);
    cudaGraph_t graph = nullptr;
    if (!accept(cudaGraphCreate(&graph, 0), "create DSpark bucket graph")) {
        return false;
    }
    const std::unique_ptr<std::remove_pointer_t<cudaGraph_t>, decltype(&cudaGraphDestroy)> root(
        graph, cudaGraphDestroy);
    cudaGraphConditionalHandle handle{};
    if (!accept(cudaGraphConditionalHandleCreate(&handle, graph, 0, 0),
                "create DSpark bucket selector")) {
        return false;
    }
    void* arguments[] = {&handle, static_cast<void*>(&active), &first, &last};
    cudaKernelNodeParams selector{};
    selector.func = reinterpret_cast<void*>(select_draft_width);
    selector.gridDim = dim3(1);
    selector.blockDim = dim3(1);
    selector.kernelParams = arguments;
    cudaGraphNode_t selection = nullptr;
    if (!accept(cudaGraphAddKernelNode(&selection, graph, nullptr, 0, &selector),
                "add DSpark bucket selector")) {
        return false;
    }
    cudaGraphNodeParams dispatch{};
    dispatch.type = cudaGraphNodeTypeConditional;
    dispatch.conditional.handle = handle;
    dispatch.conditional.type = cudaGraphCondTypeSwitch;
    dispatch.conditional.size = static_cast<unsigned>(last - first + 1);
    cudaGraphNode_t branch = nullptr;
    if (!accept(cudaGraphAddNode(&branch, graph, &selection, nullptr, 1, &dispatch),
                "add DSpark bucket dispatch")) {
        return false;
    }
    for (int32_t count = first; count <= last; ++count) {
        if (!accept(capture_body(stream_, dispatch.conditional.phGraph_out[count - first], count,
                                 enqueue),
                    "capture DSpark bucket body")) {
            return false;
        }
    }
    return accept(cudaGraphInstantiateWithFlags(&exec_, graph, 0), "instantiate DSpark bucket");
}

void DraftGraphSwitch::launch() const {
    const DeviceGuard guard(device_);
    check_cuda(cudaGraphLaunch(exec_, stream_), "launch DSpark bucket");
}

}
