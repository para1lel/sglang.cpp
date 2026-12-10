#include "sglang/core/plugin_runtime.h"
#include <cerrno>
#include <csignal>
#include <iostream>
#include <poll.h>
#include <string>
#include <string_view>
#include <sys/signalfd.h>
#include <unistd.h>
#include <vector>
namespace sglang::core {
namespace {
struct HostCli {
    std::string manifest;
    std::vector<std::string> passthrough;
    bool help = false;
    bool version = false;
};
HostCli parse_host_cli(int argc, const char* const* argv) {
    HostCli cli;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--help" || arg == "-h") {
            cli.help = true;
        } else if (arg == "--version") {
            cli.version = true;
        } else if (arg == "--plugin-manifest") {
            if (i + 1 >= argc)
                throw std::invalid_argument("Missing value for --plugin-manifest");
            cli.manifest = argv[++i];
        } else if (arg.starts_with("--plugin-manifest=")) {
            cli.manifest = std::string(arg.substr(18));
        } else {
            cli.passthrough.emplace_back(arg);
        }
    }
    return cli;
}
int handle_signal_event(int sfd, PluginRuntime& rt) {
    signalfd_siginfo info{};
    const auto n = read(sfd, &info, sizeof(info));
    if (n != static_cast<ssize_t>(sizeof(info)))
        return 0;
    if (info.ssi_signo == SIGHUP) {
        try {
            rt.reload_manifest();
        } catch (const std::exception& e) {
            std::cerr << "SIGHUP reload failed: " << e.what() << "\n";
        }
        return 0;
    }
    return 1;
}
void run_host_loop(int sfd, PluginRuntime& rt) {
    pollfd pfds[3] = {{sfd, POLLIN, 0}, {rt.failure_fd(), POLLIN, 0}, {rt.control_fd(), POLLIN, 0}};
    for (;;) {
        const int pr = poll(pfds, 3, -1);
        if (pr < 0) {
            if (errno == EINTR)
                continue;
            break;
        }
        if ((static_cast<unsigned>(pfds[1].revents) & static_cast<unsigned>(POLLIN)) != 0U)
            break;
        if ((static_cast<unsigned>(pfds[2].revents) & static_cast<unsigned>(POLLIN)) != 0U)
            rt.drain_control_queue();
        if ((static_cast<unsigned>(pfds[0].revents) & static_cast<unsigned>(POLLIN)) != 0U &&
            handle_signal_event(sfd, rt) != 0)
            break;
    }
}
}
int run_dynamic_host(int argc, const char* const* argv) {
    (void)signal(SIGPIPE, SIG_IGN);
    HostCli cli;
    try {
        cli = parse_host_cli(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    if (cli.version) {
        std::cout << "sglang-server 2.0.0\n";
        return 0;
    }
    const std::string manifest =
        cli.manifest.empty() ? PluginRuntime::default_manifest_path() : cli.manifest;
    if (cli.help) {
        std::cout << "Usage: sglang-server [options]\n"
                  << "  --plugin-manifest <path>  Plugin manifest JSON\n"
                  << "  --version                 Print host version\n";
        PluginRuntime::print_plugin_usage(manifest);
        return 0;
    }
    sigset_t mask{};
    sigemptyset(&mask);
    sigaddset(&mask, SIGINT);
    sigaddset(&mask, SIGTERM);
    sigaddset(&mask, SIGHUP);
    pthread_sigmask(SIG_BLOCK, &mask, nullptr);
    const int sfd = signalfd(-1, &mask, SFD_NONBLOCK | SFD_CLOEXEC);
    if (sfd < 0) {
        std::cerr << "Error: signalfd creation failed\n";
        return 1;
    }
    PluginRuntime rt;
    int code = 0;
    try {
        rt.load(manifest, cli.passthrough);
        run_host_loop(sfd, rt);
        if (const auto msg = rt.failure_message(); msg && !msg->empty())
            std::cerr << "Fatal runtime error: " << *msg << "\n", code = 1;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n", code = 1;
    }
    rt.quiesce();
    rt.stop();
    close(sfd);
    return code;
}
}
