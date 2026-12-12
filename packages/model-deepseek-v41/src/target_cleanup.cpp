#include "sglang/model_deepseek_v41/detail/target_cleanup.h"
#include "sglang/model_deepseek_v41/detail/target_state.h"
#include <atomic>
#include <cstdio>
#include <exception>
namespace sglang::deepseek_v41::detail {
struct TargetEvents {
    int device = -1;
    std::array<cudaEvent_t, 6> handles{};
    cudaStream_t prefetch = nullptr;
    TargetEvents* next_retired = nullptr;
};
namespace {
template <class T> std::atomic<T*>& retired() noexcept {
    static std::atomic<T*> head{nullptr};
    return head;
}
void retire(TargetState& state) {
    state.synchronize();
    state.tp_graphs.clear(), state.tp_commit_graphs.clear();
    for (const auto& r : state.ranks)
        if (r)
            r->graphs.clear(), r->empty_graph.reset();
}
void retire(TargetEvents& events) {
    const DeviceGuard guard(events.device);
    for (auto& event : events.handles)
        if (event != nullptr) {
            check_cuda(cudaEventDestroy(event));
            event = nullptr;
        }
    if (events.prefetch != nullptr) {
        check_cuda(cudaStreamDestroy(events.prefetch), "cudaStreamDestroy(Engram prefetch)");
        events.prefetch = nullptr;
    }
}
template <class T> void release(T* item) noexcept {
    try {
        retire(*item);
        delete item;
    } catch (const std::exception& e) {
        static_cast<void>(std::fputs("DeepSeek-V4.1-Flash deferring cleanup: ", stderr));
        static_cast<void>(std::fputs(e.what(), stderr));
        static_cast<void>(std::fputc('\n', stderr));
        auto& head = retired<T>();
        item->next_retired = head.load();
        while (!head.compare_exchange_weak(item->next_retired, item)) {
        }
    }
}
template <class T> bool retry() noexcept {
    auto* item = retired<T>().exchange(nullptr);
    while (item != nullptr) {
        auto* next = item->next_retired;
        release(item);
        item = next;
    }
    return retired<T>().load() == nullptr;
}
}
TargetEventOwner create_target_events(int device, const std::array<cudaEvent_t*, 6>& outputs,
                                      cudaStream_t* prefetch) {
    const DeviceGuard guard(device);
    TargetEventOwner owner(new TargetEvents);
    owner->device = device;
    if (prefetch != nullptr) {
        cudaStream_t stream = nullptr;
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        owner->prefetch = stream;
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
        if (outputs[i] == nullptr)
            continue;
        cudaEvent_t handle = nullptr;
        check_cuda(cudaEventCreateWithFlags(&handle, cudaEventDisableTiming));
        owner->handles[i] = handle;
        *outputs[i] = handle;
    }
    if (prefetch != nullptr)
        *prefetch = owner->prefetch;
    return owner;
}
void ReleaseTargetEvents::operator()(TargetEvents* events) const noexcept {
    release(events);
}
void release_target(TargetState* state) noexcept {
    release(state);
}
bool drain_retired_targets() noexcept {
    const bool targets = retry<TargetState>();
    const bool events = retry<TargetEvents>();
    return targets && events;
}
}
