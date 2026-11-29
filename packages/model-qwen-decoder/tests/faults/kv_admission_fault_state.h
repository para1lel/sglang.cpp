#pragma once

extern "C" __attribute__((visibility("default"))) void
sglang_test_set_kv_context_fault(bool enabled) noexcept;
extern "C" __attribute__((visibility("default"))) bool sglang_test_kv_context_fault() noexcept;
