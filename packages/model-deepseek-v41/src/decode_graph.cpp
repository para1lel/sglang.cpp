#include "sglang/model_deepseek_v41/detail/decode_graph.h"

#include "sglang/model_deepseek_v41/device.h"

#include <exception>

namespace sglang::deepseek_v41 {
namespace {

bool capture_declined(cudaError_t status) noexcept {
    return status == cudaErrorMemoryAllocation || status == cudaErrorNotSupported ||
           status == cudaErrorStreamCaptureUnsupported ||
           status == cudaErrorStreamCaptureInvalidated;
}

}

DecodeGraph::DecodeGraph(int device, cudaStream_t stream) : device_(device), stream_(stream) {
}

DecodeGraph::~DecodeGraph() {
    if (exec_ == nullptr)
        return;
    int previous = 0;
    if (cudaGetDevice(&previous) == cudaSuccess && cudaSetDevice(device_) == cudaSuccess) {
        static_cast<void>(cudaGraphExecDestroy(exec_));
        static_cast<void>(cudaSetDevice(previous));
    }
}

bool DecodeGraph::capture(const std::function<void()>& enqueue) {
    if (exec_ != nullptr)
        return true;
    const DeviceGuard guard(device_);
    const auto begin = cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal);
    if (capture_declined(begin))
        return false;
    check_cuda(begin, "Begin DeepSeek decode graph capture");
    std::exception_ptr failure;
    try {
        enqueue();
    } catch (...) {
        failure = std::current_exception();
    }
    cudaGraph_t graph = nullptr;
    const auto end = cudaStreamEndCapture(stream_, &graph);
    if (failure) {
        if (graph != nullptr)
            static_cast<void>(cudaGraphDestroy(graph));
        std::rethrow_exception(failure);
    }
    if (capture_declined(end))
        return false;
    check_cuda(end, "End DeepSeek decode graph capture");
    const auto instantiate = cudaGraphInstantiateWithFlags(&exec_, graph, 0);
    check_cuda(cudaGraphDestroy(graph), "Destroy captured DeepSeek decode graph");
    if (capture_declined(instantiate))
        return false;
    check_cuda(instantiate, "Instantiate DeepSeek decode graph");
    return true;
}

void DecodeGraph::launch() const {
    const DeviceGuard guard(device_);
    check_cuda(cudaGraphLaunch(exec_, stream_), "Launch DeepSeek decode graph");
}

uint32_t DecodeBucket::capture(int device, cudaStream_t stream, int32_t first_global_layer,
                               const std::function<void(int32_t, bool)>& enqueue) {
    uint32_t captured = 0;
    for (int32_t segment = 0; segment <= target_layers; ++segment) {
        auto graph = std::make_unique<DecodeGraph>(device, stream);
        if (!graph->capture([&] { enqueue(segment, false); }))
            break;
        segments[segment] = std::move(graph);
        ++captured;
        if (retained_decode && segment > first_global_layer) {
            auto global = std::make_unique<DecodeGraph>(device, stream);
            if (global->capture([&] { enqueue(segment, true); })) {
                retained[segment - 1] = std::move(global);
                ++captured;
            }
        }
    }
    return captured;
}
}
