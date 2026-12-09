#include "sglang/telemetry.h"
#include <chrono>
namespace sglang::server {
namespace {
std::uint64_t now_ns() noexcept {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                          std::chrono::steady_clock::now().time_since_epoch())
                                          .count());
}
}
void Telemetry::publish(std::vector<std::pair<std::string, std::string>> plugins) {
    const std::scoped_lock lk(mu_);
    gen_ = 1, start_ns_ = now_ns(), plugins_ = std::move(plugins);
}
std::uint64_t Telemetry::admit() {
    const std::scoped_lock lk(mu_);
    return ++act_, now_ns();
}
void Telemetry::complete(std::uint64_t admitted_ns, bool bad, bool discard) noexcept {
    const std::scoped_lock lk(mu_);
    if (act_ > 0)
        --act_;
    if (discard)
        return;
    ++req_, err_ += static_cast<std::uint64_t>(bad),
        lat_ns_ += now_ns() > admitted_ns ? now_ns() - admitted_ns : 0;
}
void Telemetry::record_rejection() noexcept {
    const std::scoped_lock lk(mu_);
    ++rej_;
}
TelemetrySnapshot Telemetry::snapshot() const {
    const std::scoped_lock lk(mu_);
    TelemetrySnapshot s{gen_, req_, err_, act_, rej_, 0, 0, 0, plugins_};
    const auto now = now_ns();
    if (gen_ != 0 && now > start_ns_)
        s.duration_s = static_cast<double>(now - start_ns_) / 1e9;
    if (s.duration_s > 0)
        s.rps = static_cast<double>(req_) / s.duration_s;
    if (req_ != 0)
        s.mean_ms = static_cast<double>(lat_ns_) / (static_cast<double>(req_) * 1e6);
    return s;
}
}
