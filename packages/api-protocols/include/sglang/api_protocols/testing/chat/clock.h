#pragma once

#include <chrono>

std::chrono::steady_clock::time_point wrap_steady_now() noexcept
    asm("__wrap__ZNSt6chrono3_V212steady_clock3nowEv");

namespace sglang::test {

bool simulate_stream_clock();
std::chrono::steady_clock::time_point stream_clock_now() noexcept;
void advance_stream_clock();

}
