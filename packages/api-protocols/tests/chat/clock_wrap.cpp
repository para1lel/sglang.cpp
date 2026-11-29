#include "sglang/api_protocols/testing/chat/clock.h"

std::chrono::steady_clock::time_point wrap_steady_now() noexcept {
    return sglang::test::stream_clock_now();
}
