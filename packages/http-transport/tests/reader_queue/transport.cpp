#include "sglang/http_transport/testing/reader_queue/transport.h"

#include "sglang/http_transport/testing/reader_queue/fixture.h"
#include "sglang/core/plugin_manifest.h"
#include "sglang/server/batch_client.h"
#include "sglang/server/http.h"
#include "sglang/server/prefix_controls.h"

#include <array>
#include <cerrno>
#include <filesystem>
#include <functional>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <stdexcept>
#include <string_view>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <system_error>
#include <unistd.h>
#include <utility>

namespace reader_queue {
namespace {

using sglang::core::PluginRuntime;
using sglang::server::BatchService;
using sglang::server::ServingConnections;
using sglang::server::Socket;

struct Endpoint {
    std::reference_wrapper<ServingConnections> queue;
    std::reference_wrapper<const BatchService> service;
    int reader_capacity;
};

Endpoint*& active_endpoint() {
    static Endpoint* endpoint = nullptr;
    return endpoint;
}

int validate(void* context, const SglangHttpRequestV1* request) {
    return validate_http_headers(static_cast<Endpoint*>(context)->queue.get(), nullptr, *request);
}

void dispatch(void* context, const SglangHttpRequestV1* request) {
    dispatch_http_request(static_cast<Endpoint*>(context)->queue.get(), *request);
}

int ready(void* context) {
    return static_cast<int>(static_cast<Endpoint*>(context)->service.get().ready());
}

void shutdown(void* context) {
    const auto& endpoint = *static_cast<Endpoint*>(context);
    endpoint.queue.get().shutdown();
}

void framing_error(void* context, const SglangHttpRequestV1* request, const char* status,
                   const char* message) {
    write_http_framing_error(static_cast<Endpoint*>(context)->queue.get(), nullptr, *request,
                             status, message);
}

int get_capability(void* instance, const char* name, SglangCapabilityV1* capability,
                   SglangErrorV1* error) {
    static constexpr SglangHttpV1 api{
        sizeof(SglangHttpV1),
        validate,
        dispatch,
        ready,
        [](void* context) { return static_cast<Endpoint*>(context)->reader_capacity; },
        shutdown,
        nullptr,
        framing_error,
    };
    if (std::string_view(name) != SGLANG_HTTP_CAPABILITY) {
        *error = {};
        return SGLANG_RESOLVE_NOT_FOUND;
    }
    *capability = {&api, instance};
    return SGLANG_RESOLVE_FOUND;
}

const SglangPluginV1& reader_queue_plugin() {
    static constexpr SglangCapabilitySpecV1 capability{SGLANG_HTTP_CAPABILITY, SGLANG_HTTP_VERSION};
    static constexpr SglangPluginV1 plugin{
        SGLANG_PLUGIN_ABI_V1,
        sizeof(SglangPluginV1),
        "reader-queue",
        "1.0.0",
        &capability,
        1,
        nullptr,
        0,
        [](const SglangHostV1*, const SglangPluginArgsV1*, void** instance, SglangErrorV1*) {
            *instance = active_endpoint();
            return 0;
        },
        [](void* instance, SglangErrorV1*) {
            auto& queue = static_cast<Endpoint*>(instance)->queue.get();
            queue.shutdown();
            queue.join();
            return 0;
        },
        get_capability,
        nullptr,
        nullptr,
    };
    return plugin;
}

void wait_for_shutdown(int stop, int notification) {
    std::array<pollfd, 2> descriptors{{{stop, POLLIN, 0}, {notification, POLLIN, 0}}};
    for (;;) {
        const int status = poll(descriptors.data(), descriptors.size(), -1);
        if (status < 0 && errno == EINTR) {
            continue;
        }
        const auto events = static_cast<unsigned>(descriptors.front().revents) |
                            static_cast<unsigned>(descriptors.back().revents);
        require(status > 0 && (events & POLLIN) != 0, "Cannot wait for host shutdown");
        return;
    }
}

}

extern "C" {
[[gnu::visibility("default")]] const SglangPluginV1* sglang_reader_queue_plugin();
}

const SglangPluginV1* sglang_reader_queue_plugin() {
    return &reader_queue_plugin();
}

ReaderQueueTransport::ReaderQueueTransport(int reader_capacity)
    : listener_(fixture().listener), reader_capacity_(reader_capacity),
      stop_fd_(eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK)) {
    if (stop_fd_ < 0) {
        throw std::system_error(errno, std::generic_category(), "Create shutdown event");
    }
}

ReaderQueueTransport::~ReaderQueueTransport() {
    close(stop_fd_);
}

bool ReaderQueueTransport::listening() const {
    return listener_.get().load() >= 0;
}

Socket ReaderQueueTransport::connect(bool reset_on_close, bool small_window) const {
    Socket client(socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0));
    require(client.get() >= 0, "Cannot create client socket");
    if (reset_on_close) {
        const linger rst{1, 0};
        require(setsockopt(client.get(), SOL_SOCKET, SO_LINGER, &rst, sizeof(rst)) == 0,
                "Cannot enable reset on close");
    }
    if (small_window) {
        const int bytes = 4096;
        require(setsockopt(client.get(), SOL_SOCKET, SO_RCVBUF, &bytes, sizeof(bytes)) == 0,
                "Cannot set a small client window");
    }
    sockaddr_in address{};
    socklen_t length = sizeof(address);
    require(getsockname(listener_.get().load(), reinterpret_cast<sockaddr*>(&address), &length) ==
                0,
            "Cannot query test listener address");
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    require(::connect(client.get(), reinterpret_cast<const sockaddr*>(&address), length) == 0,
            "Cannot connect to test listener");
    return client;
}

unsigned ReaderQueueTransport::listen_backlog() const {
    tcp_info info{};
    socklen_t size = sizeof(info);
    require(getsockopt(listener_.get().load(), IPPROTO_TCP, TCP_INFO, &info, &size) == 0,
            "Cannot read the listener backlog limit");
    return info.tcpi_sacked;
}

void ReaderQueueTransport::stop() const noexcept {
    while (eventfd_write(stop_fd_, 1) == -1 && errno == EINTR) {
    }
}

void ReaderQueueTransport::serve(ServingConnections& queue, const BatchService& service) const {
    Endpoint context{queue, service, reader_capacity_};
    const auto path = std::filesystem::read_symlink("/proc/self/exe").parent_path();
    auto manifest = sglang::core::read_manifest(path / "reader-queue.runtime.json");
    active_endpoint() = &context;
    PluginRuntime runtime;
    const auto started =
        runtime.apply(std::move(manifest.plugins), {"reader-queue"}, manifest.coordinator);
    if (started.applied) {
        wait_for_shutdown(stop_fd_, runtime.notification_fd());
    }
    const auto stopped = runtime.shutdown();
    active_endpoint() = nullptr;
    require(started.applied, started.error.c_str());
    require(stopped.applied, stopped.error.c_str());
    if (const auto fatal = runtime.fatal_error()) {
        throw std::runtime_error(*fatal);
    }
}

}
