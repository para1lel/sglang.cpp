#pragma once
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>

namespace sglang::serving_http {

class Telemetry;

enum class ServicePhase { offline, active, draining };

struct ServiceState {
    std::uint64_t generation = 0;
    std::uint64_t active_requests = 0;
    ServicePhase phase = ServicePhase::offline;
};

class ServiceControl {
  public:
    explicit ServiceControl(Telemetry& telemetry);
    ~ServiceControl();
    ServiceControl(const ServiceControl&) = delete;
    ServiceControl& operator=(const ServiceControl&) = delete;
    ServiceControl(ServiceControl&&) = delete;
    ServiceControl& operator=(ServiceControl&&) = delete;
    void activate(std::uint64_t epoch = 1);
    void begin_shutdown();
    bool wait_idle_for(std::chrono::milliseconds timeout);
    bool admit(std::uint64_t& admitted_ns);
    void complete(std::uint64_t admitted_ns, bool bad, bool discard) noexcept;
    void record_rejection() noexcept;
    ServiceState state() const noexcept;
    bool active() const noexcept;

  private:
    Telemetry* tel_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    ServiceState st_{};
};

}
