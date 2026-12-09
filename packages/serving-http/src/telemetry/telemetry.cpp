#include "sglang/serving_http/telemetry.h"
#include <chrono>

namespace sglang::serving_http {
namespace {

std::uint64_t now_ns() noexcept {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                          std::chrono::steady_clock::now().time_since_epoch())
                                          .count());
}

}

Telemetry::Telemetry() = default;

void Telemetry::start_epoch(std::uint64_t epoch) {
    const std::scoped_lock lk(mu_);
    epoch_ = epoch;
    start_ns_ = now_ns();
    req_ = 0;
    err_ = 0;
    rej_ = 0;
    lat_ns_ = 0;
}

void Telemetry::sync_epoch(std::uint64_t epoch) {
    if (epoch == 0)
        return;
    const std::scoped_lock lk(mu_);
    if (epoch_ == 0) {
        epoch_ = epoch;
        start_ns_ = now_ns();
    } else if (epoch_ != epoch) {
        epoch_ = epoch;
        start_ns_ = now_ns();
        req_ = 0;
        err_ = 0;
        rej_ = 0;
        lat_ns_ = 0;
    }
}

std::uint64_t Telemetry::admit() {
    const std::scoped_lock lk(mu_);
    ++act_;
    return now_ns();
}

void Telemetry::complete(std::uint64_t admitted_ns, bool bad, bool discard) noexcept {
    const std::scoped_lock lk(mu_);
    if (act_ > 0)
        --act_;
    if (discard)
        return;
    ++req_;
    err_ += static_cast<std::uint64_t>(bad);
    const auto now = now_ns();
    lat_ns_ += now > admitted_ns ? now - admitted_ns : 0;
}

void Telemetry::record_rejection() noexcept {
    const std::scoped_lock lk(mu_);
    ++rej_;
}

TelemetrySnapshot Telemetry::snapshot() const {
    const std::scoped_lock lk(mu_);
    TelemetrySnapshot s{epoch_, req_, err_, act_, rej_, 0, 0, 0};
    const auto now = now_ns();
    if (epoch_ != 0 && now > start_ns_)
        s.duration_s = static_cast<double>(now - start_ns_) / 1e9;
    if (s.duration_s > 0)
        s.rps = static_cast<double>(req_) / s.duration_s;
    if (req_ != 0)
        s.mean_ms = static_cast<double>(lat_ns_) / (static_cast<double>(req_) * 1e6);
    return s;
}

}
