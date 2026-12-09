#pragma once
#include <cstdint>
#include <mutex>

namespace sglang::serving_http {

struct TelemetrySnapshot {
    std::uint64_t epoch = 0;
    std::uint64_t requests = 0;
    std::uint64_t errors = 0;
    std::uint64_t active = 0;
    std::uint64_t rejected = 0;
    double duration_s = 0;
    double rps = 0;
    double mean_ms = 0;
};

class Telemetry {
  public:
    Telemetry();
    void start_epoch(std::uint64_t epoch);
    void sync_epoch(std::uint64_t epoch);
    std::uint64_t admit();
    void complete(std::uint64_t admitted_ns, bool bad, bool discard) noexcept;
    void record_rejection() noexcept;
    TelemetrySnapshot snapshot() const;

  private:
    mutable std::mutex mu_;
    std::uint64_t epoch_ = 0;
    std::uint64_t start_ns_ = 0;
    std::uint64_t req_ = 0;
    std::uint64_t err_ = 0;
    std::uint64_t act_ = 0;
    std::uint64_t rej_ = 0;
    std::uint64_t lat_ns_ = 0;
};

}
