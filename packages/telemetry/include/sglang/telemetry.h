#pragma once
#include <cstdint>
#include <mutex>
#include <string>
#include <utility>
#include <vector>
namespace sglang::server {
struct TelemetrySnapshot {
    std::uint64_t generation = 0, requests = 0, errors = 0, active = 0, rejected = 0;
    double duration_s = 0, rps = 0, mean_ms = 0;
    std::vector<std::pair<std::string, std::string>> plugins;
};
class Telemetry {
  public:
    void publish(std::vector<std::pair<std::string, std::string>> plugins);
    std::uint64_t admit();
    void complete(std::uint64_t admitted_ns, bool bad, bool discard) noexcept;
    void record_rejection() noexcept;
    TelemetrySnapshot snapshot() const;

  private:
    mutable std::mutex mu_;
    std::uint64_t gen_ = 0, start_ns_ = 0, req_ = 0, err_ = 0, act_ = 0, rej_ = 0, lat_ns_ = 0;
    std::vector<std::pair<std::string, std::string>> plugins_;
};
}
