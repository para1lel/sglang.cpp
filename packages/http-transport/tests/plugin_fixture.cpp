#include "sglang/http_transport/testing/plugin_fixture.h"

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>

std::filesystem::path fixture_dir() {
    return std::getenv("SGLANG_FIXTURE_DIR");
}

void fixture_event(std::string_view subject, const char* event) {
    std::string line(subject);
    line.append(1, ' ').append(event).append(1, '\n');
    std::ofstream(fixture_dir() / "events", std::ios::app) << line;
}

extern "C" void fixture_event_c(const char* subject, const char* event) {
    fixture_event(subject, event);
}

extern "C" int fixture_consume_flag(const char* name) {
    std::error_code error;
    return std::filesystem::remove(fixture_dir() / name, error) ? 1 : 0;
}

bool wait_for_fixture(std::string_view name) {
    using namespace std::chrono_literals;
    const auto path = fixture_dir() / name;
    const auto deadline = std::chrono::steady_clock::now() + 8s;
    while (!std::filesystem::exists(path)) {
        if (std::chrono::steady_clock::now() >= deadline) {
            return false;
        }
        std::this_thread::sleep_for(10ms);
    }
    return true;
}
