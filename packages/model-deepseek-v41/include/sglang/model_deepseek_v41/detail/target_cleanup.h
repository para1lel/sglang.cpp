#pragma once
#include <cuda_runtime_api.h>
#include <array>
#include <memory>
namespace sglang::deepseek_v41 {
struct TargetState;
namespace detail {
struct TargetEvents;
struct ReleaseTargetEvents {
    void operator()(TargetEvents* events) const noexcept;
};
using TargetEventOwner = std::unique_ptr<TargetEvents, ReleaseTargetEvents>;
TargetEventOwner create_target_events(int device, const std::array<cudaEvent_t*, 6>& outputs,
                                      cudaStream_t* prefetch = nullptr);
void release_target(TargetState* state) noexcept;
bool drain_retired_targets() noexcept;
}
}
