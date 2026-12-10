#include "sglang/serving_http/service_control.h"
#include "sglang/serving_http/telemetry.h"

namespace sglang::serving_http {

ServiceControl::ServiceControl(Telemetry& telemetry) : tel_(&telemetry) {
}

ServiceControl::~ServiceControl() = default;

void ServiceControl::activate(std::uint64_t epoch) {
    {
        const std::scoped_lock lk(mu_);
        st_.generation = epoch;
        st_.phase = ServicePhase::active;
    }
    tel_->start_epoch(epoch);
}

void ServiceControl::begin_shutdown() {
    const std::scoped_lock lk(mu_);
    st_.phase = ServicePhase::draining;
    cv_.notify_all();
}

bool ServiceControl::wait_idle_for(std::chrono::milliseconds timeout) {
    std::unique_lock lk(mu_);
    return cv_.wait_for(lk, timeout, [this] { return st_.active_requests == 0; });
}

bool ServiceControl::admit(std::uint64_t& admitted_ns) {
    const std::scoped_lock lk(mu_);
    if (st_.phase != ServicePhase::active)
        return false;
    ++st_.active_requests;
    admitted_ns = tel_->admit();
    return true;
}

void ServiceControl::complete(std::uint64_t admitted_ns, bool bad, bool discard) noexcept {
    {
        const std::scoped_lock lk(mu_);
        if (st_.active_requests > 0) {
            --st_.active_requests;
            if (st_.active_requests == 0)
                cv_.notify_all();
        }
    }
    tel_->complete(admitted_ns, bad, discard);
}

void ServiceControl::record_rejection() noexcept {
    tel_->record_rejection();
}

ServiceState ServiceControl::state() const noexcept {
    const std::scoped_lock lk(mu_);
    return st_;
}

bool ServiceControl::active() const noexcept {
    const std::scoped_lock lk(mu_);
    return st_.phase == ServicePhase::active;
}

}
