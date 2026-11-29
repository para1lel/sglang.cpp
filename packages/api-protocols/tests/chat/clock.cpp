#include "sglang/api_protocols/testing/chat/clock.h"

#include <atomic>
#include <cstdlib>
#include <fstream>

namespace sglang::test {
namespace {

std::atomic<int>& simulated_seconds() {
    static std::atomic<int> seconds{0};
    return seconds;
}

int stream_clock_seconds() {
    if (const auto* path = std::getenv("SGLANG_TEST_STREAM_CLOCK_FILE"); path != nullptr) {
        int seconds = 0;
        std::ifstream(path) >> seconds;
        return seconds;
    }
    return simulated_seconds().load();
}

}

bool simulate_stream_clock() {
    return std::getenv("SGLANG_TEST_STREAM_CLOCK") != nullptr;
}

std::chrono::steady_clock::time_point stream_clock_now() noexcept {
    using Clock = std::chrono::steady_clock;
    if (!simulate_stream_clock() && std::getenv("SGLANG_TEST_STREAM_CLOCK_FILE") == nullptr) {
        return Clock::now();
    }
    static const auto start = Clock::now();
    return start + std::chrono::seconds(stream_clock_seconds());
}

void advance_stream_clock() {
    simulated_seconds().fetch_add(3);
}

}
