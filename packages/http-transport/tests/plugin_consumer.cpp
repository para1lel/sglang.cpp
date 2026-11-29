#include "sglang/http_transport/testing/plugin_fixture.h"
#include "sglang/core/plugin_api.h"
#include "sglang/http_transport.h"
#include "sglang/service_control.h"

#include <cerrno>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <sys/socket.h>
#include <thread>

namespace {

constexpr char name[] = "fixture-http";
constexpr SglangCapabilitySpecV1 capabilities[] = {{SGLANG_HTTP_CAPABILITY, SGLANG_HTTP_VERSION}};
constexpr SglangDependencyV1 dependencies[] = {
    {fixture_capability, ">=1.0.0 <2.0.0"},
    {SGLANG_SERVICE_CONTROL_CAPABILITY, SGLANG_SERVICE_CONTROL_VERSION},
};

struct Consumer {
    SglangCapabilityV1 provider{};
    const SglangServiceControlV1* service = nullptr;
    void* service_context = nullptr;
    uint64_t registration = 0;
    std::mutex mutex;
    std::jthread unary;
    std::jthread stream;
};

std::string_view provider_version(const Consumer& consumer) {
    const auto* api = static_cast<const FixtureIdentity*>(consumer.provider.api);
    return api->get(consumer.provider.context);
}

int dispose(void* context, SglangErrorV1* error) {
    auto* pointer = static_cast<Consumer*>(context);
    if (pointer->registration != 0 &&
        pointer->service->remove_hooks(pointer->service_context, pointer->registration, error) !=
            0) {
        return -1;
    }
    const std::unique_ptr<Consumer> consumer(pointer);
    fixture_event(provider_version(*consumer), "http-cleanup");
    return 0;
}
int quiesce(void* context, [[maybe_unused]] auto* error) {
    auto& consumer = *static_cast<Consumer*>(context);
    if (consumer.unary.joinable()) {
        consumer.unary.join();
    }
    if (consumer.stream.joinable()) {
        fixture_event(provider_version(consumer), "producer-fence");
        consumer.stream.join();
    }
    return 0;
}

int start(const SglangHostV1* host, [[maybe_unused]] const SglangPluginArgsV1* args,
          void** instance, SglangErrorV1* error) {
    auto consumer = std::make_unique<Consumer>();
    SglangCapabilityV1 service{};
    if (host->resolve(host->context, fixture_capability, &consumer->provider, error) != 0 ||
        host->resolve(host->context, SGLANG_SERVICE_CONTROL_CAPABILITY, &service, error) != 0 ||
        host->track_cleanup(host->context, dispose, consumer.get(), error) != 0) {
        return -1;
    }
    consumer->service = static_cast<const SglangServiceControlV1*>(service.api);
    consumer->service_context = service.context;
    auto* owned = consumer.release();
    constexpr SglangServiceHooksV1 hooks{
        sizeof(SglangServiceHooksV1), nullptr, nullptr, quiesce, nullptr,
    };
    if (owned->service->add_hooks(owned->service_context, &hooks, owned, &owned->registration,
                                  error) != 0) {
        return -1;
    }
    fixture_event(provider_version(*owned), "http-start");
    *instance = owned;
    return 0;
}

int stop(void* context, SglangErrorV1* error) {
    const auto& consumer = *static_cast<Consumer*>(context);
    if (quiesce(context, error) != 0) {
        return -1;
    }
    fixture_event(provider_version(consumer), "http-stop");
    return 0;
}

bool send_all(int socket, std::string_view bytes) {
    while (!bytes.empty()) {
        const auto sent = ::send(socket, bytes.data(), bytes.size(), MSG_NOSIGNAL);
        if (sent < 0 && errno == EINTR) {
            continue;
        }
        if (sent <= 0) {
            return false;
        }
        bytes.remove_prefix(static_cast<std::size_t>(sent));
    }
    return true;
}

void reply(int socket, SglangHttpReceiptV1 receipt, std::string_view value, int status) {
    std::string response = "HTTP/1.1 " + std::to_string(status) + " Fixture\r\n";
    response += "Content-Type: text/plain\r\nConnection: close\r\nContent-Length: ";
    response += std::to_string(value.size()) + "\r\n\r\n";
    response += value;
    const bool sent = send_all(socket, response);
    receipt.record_response(receipt.context, status, sent ? 0 : 1);
}

void stream_response(const Consumer& consumer, int socket, SglangHttpReceiptV1 receipt) {
    const auto version = provider_version(consumer);
    constexpr auto headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                             "Connection: close\r\n\r\n";
    const auto start = "data: " + std::string(version) + " start\n\n";
    const auto end = "data: " + std::string(version) + " end\n\n";
    const bool sent_first = send_all(socket, headers) && send_all(socket, start);
    fixture_event(version, "stream-held");
    const bool released = wait_for_fixture("release-stream");
    const bool sent = sent_first && released && send_all(socket, end);
    fixture_event(version, "stream-done");
    receipt.record_response(receipt.context, 200, sent ? 0 : 1);
    receipt.release(receipt.context);
    fixture_event(version, "receipt-released");
    const bool producer_returned = wait_for_fixture("release-producer");
    fixture_event(version, producer_returned ? "producer-returned" : "producer-timed-out");
}

void unary_response(const Consumer& consumer, int socket, SglangHttpReceiptV1 receipt) {
    const auto version = provider_version(consumer);
    fixture_event(version, "unary-held");
    if (wait_for_fixture("release-unary")) {
        fixture_event(version, "unary-done");
        reply(socket, receipt, version, 200);
    } else {
        reply(socket, receipt, "unary fixture timed out", 500);
    }
    receipt.release(receipt.context);
}

void start_async(Consumer& consumer, const SglangHttpRequestV1& request, std::jthread& worker,
                 decltype(&unary_response) respond) {
    const std::scoped_lock lock(consumer.mutex);
    const auto receipt = request.receipt;
    receipt.retain(receipt.context);
    try {
        worker = std::jthread(respond, std::cref(consumer), request.socket_fd, receipt);
    } catch (...) {
        receipt.release(receipt.context);
        reply(request.socket_fd, receipt, "thread start failed", 500);
    }
}

void dispatch(void* context, const SglangHttpRequestV1* request) {
    auto& consumer = *static_cast<Consumer*>(context);
    const std::string_view path(request->path.data, request->path.size);
    const auto receipt = request->receipt;
    if (path == "/fixture/stream") {
        start_async(consumer, *request, consumer.stream, stream_response);
        return;
    }
    if (path == "/fixture/hold") {
        start_async(consumer, *request, consumer.unary, unary_response);
        return;
    }
    reply(request->socket_fd, receipt, provider_version(consumer),
          path == "/fixture/error" ? 500 : 200);
}

int ready([[maybe_unused]] auto* context) {
    return std::filesystem::exists(fixture_dir() / "not-ready") ? 0 : 1;
}

int validate_headers(auto* context, const SglangHttpRequestV1* request) {
    if (std::string_view(request->path.data, request->path.size) == "/fixture/partial") {
        fixture_event(provider_version(*static_cast<const Consumer*>(context)), "body-admitted");
    }
    return 1;
}

int reader_capacity([[maybe_unused]] auto* context) {
    return 3;
}

constexpr SglangHttpV1 http{
    sizeof(SglangHttpV1), validate_headers, dispatch, ready,
    reader_capacity,      nullptr,          nullptr,  nullptr,
};

int get_capability(void* instance, const char* capability_name, SglangCapabilityV1* capability,
                   [[maybe_unused]] auto* error) {
    if (std::strcmp(capability_name, SGLANG_HTTP_CAPABILITY) != 0) {
        return -1;
    }
    *capability = {&http, instance};
    return 0;
}

constexpr SglangPluginV1 plugin{
    SGLANG_PLUGIN_ABI_V1,
    sizeof(SglangPluginV1),
    name,
    "1.0.0",
    capabilities,
    1,
    dependencies,
    2,
    start,
    stop,
    get_capability,
    nullptr,
    nullptr,
};
}

const SglangPluginV1* sglang_plugin_v1() {
    return &plugin;
}
