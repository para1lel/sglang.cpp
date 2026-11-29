#include "sglang/model_qwen_decoder/testing/faults/kv_admission_fault_state.h"

#include <atomic>
#include <cstdio>

namespace {

struct FaultState {
    std::atomic_bool active{false};
    std::atomic_bool reported{false};
};

FaultState& fault_state() {
    static FaultState state;
    return state;
}

}

void sglang_test_set_kv_context_fault(bool enabled) noexcept {
    fault_state().active.store(enabled);
}

bool sglang_test_kv_context_fault() noexcept {
    auto& state = fault_state();
    if (!state.active.load()) {
        return false;
    }
    if (!state.reported.exchange(true)) {
        (void)std::fputs("test: terminal context fault persisted at synchronization\n", stderr);
    }
    return true;
}
