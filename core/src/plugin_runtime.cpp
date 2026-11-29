#include "sglang/core/detail/plugin_registry.h"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <sys/eventfd.h>
#include <system_error>
#include <unistd.h>
#include <utility>

namespace sglang::core::detail {
namespace {

std::string current_failure() {
    try {
        throw;
    } catch (const std::exception& error) {
        return error.what();
    } catch (...) {
        return "Plugin operation failed with an unknown exception";
    }
}

}

RuntimeFailure::RuntimeFailure() : fd_(::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK)) {
    if (fd_ < 0)
        throw std::system_error(errno, std::generic_category(), "Create plugin notification");
}

RuntimeFailure::~RuntimeFailure() {
    ::close(fd_);
}

int RuntimeFailure::fd() const noexcept {
    return fd_;
}

std::optional<std::string> RuntimeFailure::message() const {
    if (!ready_.load(std::memory_order_acquire))
        return std::nullopt;
    return failure_.message;
}

void RuntimeFailure::report(const char* message) noexcept {
    if (reported_.test_and_set(std::memory_order_relaxed))
        return;
    const char* const text =
        message == nullptr || *message == '\0' ? "Plugin reported a fatal error" : message;
    const auto size = ::strnlen(text, sizeof(failure_.message) - 1);
    std::memcpy(failure_.message, text, size);
    ready_.store(true, std::memory_order_release);
    while (::eventfd_write(fd_, 1) < 0 && errno == EINTR) {
    }
}

class RuntimeImpl {
  public:
    RuntimeImpl();
    ~RuntimeImpl();
    RuntimeImpl(const RuntimeImpl&) = delete;
    RuntimeImpl& operator=(const RuntimeImpl&) = delete;
    RuntimeImpl(RuntimeImpl&&) = delete;
    RuntimeImpl& operator=(RuntimeImpl&&) = delete;

    RuntimeUpdate apply(std::vector<PluginSelection> selections, std::vector<std::string> args,
                        std::string_view coordinator);
    std::optional<SglangCapabilityV1> resolve(CapabilityRequirement requirement) const;
    RuntimeUpdate shutdown();

    const std::shared_ptr<RuntimeFailure> failure = std::make_shared<RuntimeFailure>();

  private:
    void discard_candidate(bool shutting_down);
    void activate(Plan& plan);
    void recover();
    RuntimeUpdate replace(std::unique_ptr<Plan> candidate);
    RuntimeUpdate restore(std::string error);

    mutable std::mutex operation_mutex_;
    bool closing_ = false;
    bool active_ = false;
    bool interrupted_quiescence_ = false;
    std::uint64_t generation_ = 0;
    std::unique_ptr<Plan> installed_;
    std::unique_ptr<Plan> failed_candidate_;
    std::unique_ptr<Plan> interrupted_replacement_;
};

RuntimeImpl::RuntimeImpl() = default;

RuntimeImpl::~RuntimeImpl() {
    const char* failure_message = "Plugin runtime shutdown failed; retaining loaded packages\n";
    try {
        if (shutdown().applied)
            return;
    } catch (...) {
        failure_message = "Plugin runtime shutdown threw; retaining loaded packages\n";
    }
    static_cast<void>(std::fputs(failure_message, stderr));
    [[maybe_unused]] const auto* pending = failed_candidate_.release();
    [[maybe_unused]] const auto* installed = installed_.release();
}

void RuntimeImpl::discard_candidate(bool shutting_down) {
    failed_candidate_->before_change(shutting_down);
    failed_candidate_->stop_restarted();
    failed_candidate_.reset();
}

void RuntimeImpl::activate(Plan& plan) {
    plan.start();
    plan.after_change(generation_ + 1);
    ++generation_;
    active_ = true;
}

void RuntimeImpl::recover() {
    if (failed_candidate_) {
        discard_candidate(false);
    } else if (interrupted_replacement_) {
        installed_->stop(interrupted_replacement_.get());
        interrupted_replacement_.reset();
    } else {
        installed_->before_change(false);
        installed_->stop(nullptr);
        installed_.reset();
        return;
    }
    if (installed_)
        activate(*installed_);
}

RuntimeUpdate RuntimeImpl::apply(std::vector<PluginSelection> selections,
                                 std::vector<std::string> args, std::string_view coordinator) {
    const std::scoped_lock operation(operation_mutex_);
    if (closing_)
        return {false, "Runtime is shutting down"};
    if (args.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        return {false, "Too many plugin arguments"};
    try {
        const auto* previous =
            active_ || failed_candidate_ || interrupted_replacement_ ? installed_.get() : nullptr;
        auto candidate = std::make_unique<Plan>(std::move(selections), std::move(args), coordinator,
                                                previous, failure);
        if (!active_ && (installed_ || failed_candidate_))
            recover();
        if (installed_ && !interrupted_quiescence_ && installed_->equivalent(*candidate))
            return {true, {}};
        return replace(std::move(candidate));
    } catch (...) {
        return {false, current_failure()};
    }
}

RuntimeUpdate RuntimeImpl::replace(std::unique_ptr<Plan> candidate) {
    if (installed_) {
        interrupted_quiescence_ = true;
        installed_->before_change(false);
        interrupted_quiescence_ = false;
        active_ = false;
        try {
            installed_->stop(candidate.get());
        } catch (...) {
            interrupted_replacement_ = std::move(candidate);
            return {false, current_failure()};
        }
    }
    failed_candidate_ = std::move(candidate);
    try {
        activate(*failed_candidate_);
    } catch (...) {
        return restore(current_failure());
    }
    installed_ = std::move(failed_candidate_);
    return {true, {}};
}

RuntimeUpdate RuntimeImpl::restore(std::string error) {
    try {
        discard_candidate(false);
    } catch (...) {
        return {false, error + "; candidate teardown: " + current_failure()};
    }
    if (installed_) {
        try {
            activate(*installed_);
        } catch (...) {
            error += "; previous composition restoration: " + current_failure();
        }
    }
    return {false, std::move(error)};
}

std::optional<SglangCapabilityV1> RuntimeImpl::resolve(CapabilityRequirement requirement) const {
    const std::scoped_lock operation(operation_mutex_);
    return active_ ? installed_->resolve(requirement) : std::nullopt;
}

RuntimeUpdate RuntimeImpl::shutdown() {
    const std::scoped_lock operation(operation_mutex_);
    closing_ = true;
    active_ = false;
    try {
        if (failed_candidate_)
            discard_candidate(true);
        if (installed_) {
            installed_->before_change(true);
            installed_->stop(nullptr);
            installed_.reset();
        }
        interrupted_replacement_.reset();
    } catch (...) {
        return {false, current_failure()};
    }
    return {true, {}};
}

}

namespace sglang::core {

PluginSelection::PluginSelection() = default;

PluginSelection::PluginSelection(std::string path, std::string name, std::string version,
                                 std::optional<std::vector<std::string>> args)
    : path(std::move(path)), name(std::move(name)), version(std::move(version)),
      args(std::move(args)) {
}

PluginRuntime::PluginRuntime() : implementation_(std::make_unique<detail::RuntimeImpl>()) {
}

PluginRuntime::~PluginRuntime() = default;

RuntimeUpdate PluginRuntime::apply(std::vector<PluginSelection> plugins,
                                   std::vector<std::string> args, std::string_view coordinator) {
    return implementation_->apply(std::move(plugins), std::move(args), coordinator);
}

std::optional<SglangCapabilityV1> PluginRuntime::resolve(std::string_view name,
                                                         std::string_view version_range) const {
    return implementation_->resolve({name, version_range});
}

int PluginRuntime::notification_fd() const noexcept {
    return implementation_->failure->fd();
}

std::optional<std::string> PluginRuntime::fatal_error() const {
    return implementation_->failure->message();
}

RuntimeUpdate PluginRuntime::shutdown() {
    return implementation_->shutdown();
}

}
