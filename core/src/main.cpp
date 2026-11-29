#include "sglang/core/detail/plugin_registry.h"
#include "sglang/core/plugin_manifest.h"

#include <array>
#include <cerrno>
#include <csignal>
#include <exception>
#include <iostream>
#include <poll.h>
#include <pthread.h>
#include <stdexcept>
#include <sys/signalfd.h>
#include <system_error>
#include <unistd.h>
#include <utility>

namespace {

using sglang::core::PluginRuntime;
using sglang::core::RuntimeUpdate;

struct HostArguments {
    std::filesystem::path manifest;
    std::vector<std::string> package;
    bool help = false;
};

HostArguments parse_arguments(int argc, const char* const* argv) {
    HostArguments arguments;
    arguments.package.emplace_back(argv[0]);
    int index = 1;
    for (; index < argc; ++index) {
        const std::string_view option = argv[index];
        if (option == "--") {
            ++index;
            break;
        }
        if (option == "--help" || option == "-h") {
            arguments.help = true;
        } else if (option == "--plugin-manifest") {
            ++index;
            if (index == argc || std::string_view(argv[index]).empty())
                throw std::invalid_argument("Missing value for --plugin-manifest");
            arguments.manifest = std::filesystem::absolute(argv[index]);
        } else {
            arguments.package.emplace_back(option);
        }
    }
    for (; index < argc; ++index)
        arguments.package.emplace_back(argv[index]);
    if (!arguments.help && arguments.manifest.empty())
        arguments.manifest = sglang::core::adjacent_manifest();
    return arguments;
}

enum class Event { reload, stop, fatal };

class ControlSignals {
  public:
    ControlSignals();
    ~ControlSignals();
    ControlSignals(const ControlSignals&) = delete;
    ControlSignals& operator=(const ControlSignals&) = delete;
    ControlSignals(ControlSignals&&) = delete;
    ControlSignals& operator=(ControlSignals&&) = delete;
    Event wait(int notification_fd) const;

  private:
    int fd_;
};

ControlSignals::ControlSignals() {
    sigset_t signals;
    sigemptyset(&signals);
    sigaddset(&signals, SIGHUP);
    sigaddset(&signals, SIGINT);
    sigaddset(&signals, SIGTERM);
    if (const int result = pthread_sigmask(SIG_BLOCK, &signals, nullptr); result != 0)
        throw std::system_error(result, std::generic_category(), "Block control signals");
    fd_ = signalfd(-1, &signals, SFD_CLOEXEC);
    if (fd_ < 0)
        throw std::system_error(errno, std::generic_category(), "Listen for control signals");
}

ControlSignals::~ControlSignals() {
    close(fd_);
}

Event ControlSignals::wait(int notification_fd) const {
    std::array<pollfd, 2> fds{{{notification_fd, POLLIN, 0}, {fd_, POLLIN, 0}}};
    auto result = poll(fds.data(), fds.size(), -1);
    while (result < 0 && errno == EINTR)
        result = poll(fds.data(), fds.size(), -1);
    if (result < 0)
        throw std::system_error(errno, std::generic_category(), "Wait for runtime events");
    if ((static_cast<unsigned int>(fds[0].revents) & POLLIN) != 0)
        return Event::fatal;
    if ((static_cast<unsigned int>(fds[1].revents) & POLLIN) == 0)
        throw std::runtime_error("Runtime event descriptor failed");

    signalfd_siginfo signal{};
    auto size = read(fd_, &signal, sizeof(signal));
    while (size < 0 && errno == EINTR)
        size = read(fd_, &signal, sizeof(signal));
    if (size < 0)
        throw std::system_error(errno, std::generic_category(), "Read control signal");
    if (size != sizeof(signal))
        throw std::runtime_error("Incomplete control signal");
    return signal.ssi_signo == SIGHUP ? Event::reload : Event::stop;
}

RuntimeUpdate apply_manifest(PluginRuntime& runtime, const HostArguments& arguments) {
    try {
        auto manifest = sglang::core::read_manifest(arguments.manifest);
        return runtime.apply(std::move(manifest.plugins), arguments.package, manifest.coordinator);
    } catch (const std::exception& error) {
        return {false, error.what()};
    }
}

int run(const HostArguments& arguments) {
    const ControlSignals signals;
    PluginRuntime runtime;
    const auto started = apply_manifest(runtime, arguments);
    if (started.applied) {
        while (signals.wait(runtime.notification_fd()) == Event::reload) {
            const auto update = apply_manifest(runtime, arguments);
            if (!update.applied)
                std::cerr << "Plugin update failed: " << update.error << '\n';
        }
    } else {
        std::cerr << "Startup failed: " << started.error << '\n';
    }
    const auto stopped = runtime.shutdown();
    if (!stopped.applied)
        std::cerr << "Shutdown failed: " << stopped.error << '\n';
    const auto fatal = runtime.fatal_error();
    if (fatal)
        std::cerr << "Plugin fatal error: " << *fatal << '\n';
    return started.applied && stopped.applied && !fatal ? 0 : 1;
}

void print_usage(const HostArguments& arguments, const char* program) {
    std::cout << "Usage: " << program << " [--plugin-manifest PATH] [--] [package options]\n";
    const bool implicit_manifest = arguments.manifest.empty();
    const auto path = implicit_manifest ? sglang::core::adjacent_manifest() : arguments.manifest;
    if (implicit_manifest && !std::filesystem::exists(path))
        return;
    const auto manifest = sglang::core::read_manifest(path);
    for (const auto& selection : manifest.plugins) {
        const sglang::core::detail::SharedLibrary library(
            std::filesystem::canonical(selection.path).string());
        if (const char* usage = library.usage(selection); usage != nullptr && *usage != '\0') {
            const std::string_view text(usage);
            std::cout << text;
            if (text.back() != '\n')
                std::cout << '\n';
        }
    }
}
}

int main(int argc, const char* const* argv) {
    try {
        const auto arguments = parse_arguments(argc, argv);
        if (!arguments.help)
            return run(arguments);
        print_usage(arguments, argv[0]);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
