#include "sglang/service_control.h"
#include "sglang/telemetry.h"
#include <algorithm>
#include <cstring>
#include <ranges>
#include <stdexcept>
namespace sglang::server {
namespace {
int fail(SglangErrorV1* e, const char* m) noexcept {
    if (e != nullptr)
        std::strncpy(e->message, m, sizeof(e->message) - 1),
            e->message[sizeof(e->message) - 1] = '\0';
    return -1;
}
}
ServiceControl::ServiceControl(Telemetry& telemetry) : tel_(&telemetry) {
}
ServiceControl::~ServiceControl() = default;
int ServiceControl::c_add(void* ctx, const SglangServiceHooksV1* h, void* hc, uint64_t* id,
                          SglangErrorV1* e) noexcept {
    if (ctx == nullptr || h == nullptr || h->struct_size < sizeof(*h) || id == nullptr)
        return fail(e, "Invalid service hook registration");
    try {
        auto& s = *static_cast<ServiceControl*>(ctx);
        const std::scoped_lock lk(s.mu_);
        return *id = s.next_id_++, s.hooks_.push_back({*id, *h, hc}), 0;
    } catch (...) {
        return fail(e, "Failed to register service hooks");
    }
}
int ServiceControl::c_rem(void* ctx, uint64_t id, SglangErrorV1* e) noexcept {
    if (ctx == nullptr || id == 0)
        return fail(e, "Invalid service hook removal");
    auto& s = *static_cast<ServiceControl*>(ctx);
    const std::scoped_lock lk(s.mu_);
    return std::erase_if(s.hooks_, [id](const Hook& h) { return h.id == id; }), 0;
}
SglangCapabilityV1 ServiceControl::capability() noexcept {
    static constexpr SglangServiceControlV1 kApi{sizeof(SglangServiceControlV1), c_add, c_rem};
    return {&kApi, this};
}
void ServiceControl::activate(std::vector<std::pair<std::string, std::string>> plugins) {
    {
        const std::scoped_lock lk(mu_);
        st_.generation = 1, st_.phase = ServicePhase::active;
    }
    tel_->publish(std::move(plugins));
}
void ServiceControl::begin_shutdown() {
    const std::scoped_lock lk(mu_);
    st_.phase = ServicePhase::draining, cv_.notify_all();
}
void ServiceControl::wait_idle() {
    std::unique_lock lk(mu_);
    cv_.wait(lk, [this] { return st_.active_requests == 0; });
}
void ServiceControl::quiesce_hooks() {
    std::vector<Hook> snap;
    {
        const std::scoped_lock lk(mu_);
        snap = hooks_;
    }
    for (const auto& h : std::views::reverse(snap))
        if (h.api.quiesce != nullptr) {
            SglangErrorV1 err{};
            if (h.api.quiesce(h.ctx, &err) != 0)
                throw std::runtime_error(err.message[0] != '\0' ? err.message
                                                                : "Service hook quiesce failed");
        }
}
bool ServiceControl::admit(std::uint64_t& admitted_ns) {
    const std::scoped_lock lk(mu_);
    if (st_.phase != ServicePhase::active)
        return false;
    return ++st_.active_requests, admitted_ns = tel_->admit(), true;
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
