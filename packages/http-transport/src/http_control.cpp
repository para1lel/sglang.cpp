#include "sglang/http_transport/detail/http.h"

#include "sglang/json.h"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <system_error>
#include <unistd.h>
#include <utility>

namespace sglang::http_transport {
namespace {

constexpr int default_port = 17384;
constexpr int default_reader_capacity = 9;
constexpr std::size_t mib = 1024 * std::size_t{1024};
#ifdef SGLANG_HTTP_DEEPSEEK_V41
constexpr std::size_t default_max_body_bytes = 16 * mib;
#else
constexpr std::size_t default_max_body_bytes = 2 * mib;
#endif
constexpr std::size_t max_configured_body_bytes = 64 * mib;
constexpr std::string_view runtime_path = "/_runtime";
constexpr std::string_view readiness_path = "/ready";

int fail(SglangErrorV1* error, std::string_view message) noexcept {
    if (error != nullptr) {
        const auto count = std::min(message.size(), sizeof(error->message) - 1);
        std::memcpy(error->message, message.data(), count);
        error->message[count] = '\0';
    }
    return 1;
}

int parse_port(const SglangPluginArgsV1& args) {
    int port = default_port;
    for (int index = 0; index < args.argc; ++index) {
        if (std::string_view(args.argv[index]) != "--port") {
            continue;
        }
        if (++index == args.argc) {
            throw std::invalid_argument("Missing value for --port");
        }
        const std::string_view value(args.argv[index]);
        const auto parsed = std::from_chars(value.data(), value.data() + value.size(), port);
        if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || port < 1 ||
            port > 65535) {
            throw std::invalid_argument("Expected a TCP port in [1, 65535]");
        }
    }
    return port;
}

std::size_t parse_max_body_bytes(const SglangPluginArgsV1& args) {
    std::size_t bytes = default_max_body_bytes;
    constexpr std::string_view prefix = "--http-max-body-bytes=";
    for (int index = 0; index < args.argc; ++index) {
        const std::string_view option(args.argv[index]);
        if (!option.starts_with(prefix)) {
            continue;
        }
        const auto value = option.substr(prefix.size());
        const auto parsed = std::from_chars(value.data(), value.data() + value.size(), bytes);
        if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || bytes == 0 ||
            bytes > max_configured_body_bytes) {
            throw std::invalid_argument("Expected --http-max-body-bytes in [1, 67108864]");
        }
    }
    return bytes;
}

FileDescriptor notification_fd() {
    FileDescriptor fd(eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK));
    if (fd.get() < 0) {
        throw std::system_error(errno, std::generic_category(), "Create HTTP notification");
    }
    return fd;
}

std::string_view state_name(std::uint32_t phase) {
    switch (phase) {
    case SGLANG_SERVICE_ACTIVE:
        return "active";
    case SGLANG_SERVICE_DRAINING:
        return "draining";
    case SGLANG_SERVICE_STOPPING:
        return "stopping";
    default:
        return "offline";
    }
}

void append_packages(std::string& body, const SglangTelemetryEpochStatsV1* epoch) {
    body += '[';
    if (epoch != nullptr) {
        for (std::size_t index = 0; index < epoch->package_count; ++index) {
            if (index != 0) {
                body += ',';
            }
            const auto& package = epoch->packages[index];
            body += R"({"name":)";
            json::append_quoted(body, package.name);
            body += R"(,"version":)";
            json::append_quoted(body, package.version);
            body += '}';
        }
    }
    body += ']';
}

template <typename Number>
void append_number(std::string& body, std::string_view field, Number value) {
    char buffer[32];
    const auto converted = std::to_chars(buffer, buffer + sizeof(buffer), value);
    body += field;
    body.append(buffer, converted.ptr);
}

void append_window(std::string& body, const SglangTelemetryWindowV1& window) {
    append_number(body, R"("requests":)", window.requests);
    append_number(body, R"(,"errors":)", window.errors);
    append_number(body, R"(,"active_requests":)", window.active_requests);
    append_number(body, R"(,"rejected_requests":)", window.rejected_requests);
    append_number(body, R"(,"duration_seconds":)", window.duration_seconds);
    append_number(body, R"(,"requests_per_second":)", window.requests_per_second);
    append_number(body, R"(,"mean_latency_ms":)", window.mean_latency_ms);
}

void append_epoch(std::string& body, const SglangTelemetryEpochStatsV1& epoch) {
    append_number(body, R"({"epoch":)", epoch.generation);
    body += R"(,"plugins":)";
    append_packages(body, &epoch);
    body += ',';
    append_window(body, epoch.total);
    body += R"(,"steady":{)";
    append_window(body, epoch.steady);
    body += R"(},"update":{)";
    append_window(body, epoch.update);
    body += R"(},"warm":{)";
    append_window(body, epoch.warm);
    body += "}}";
}

int open_transport(void* context, const SglangCompositionV1* composition,
                   SglangErrorV1* error) noexcept {
    try {
        return static_cast<Transport*>(context)->open(*composition, error);
    } catch (const std::exception& failure) {
        return fail(error, failure.what());
    } catch (...) {
        return fail(error, "Unknown HTTP activation failure");
    }
}

void close_transport(void* context, int shutting_down) {
    static_cast<Transport*>(context)->close(shutting_down != 0);
}

int quiesce_transport(void* context, SglangErrorV1* error) noexcept {
    try {
        static_cast<Transport*>(context)->quiesce();
        return 0;
    } catch (const std::exception& failure) {
        return fail(error, failure.what());
    } catch (...) {
        return fail(error, "Unknown HTTP quiescence failure");
    }
}

int transport_ready(void* context) {
    return static_cast<int>(static_cast<Transport*>(context)->ready());
}

constexpr SglangServiceHooksV1 hooks{
    sizeof(SglangServiceHooksV1),
    open_transport,
    close_transport,
    quiesce_transport,
    transport_ready,
};

int start_transport(const SglangHostV1* host, const SglangPluginArgsV1* args, void** instance,
                    SglangErrorV1* error) noexcept {
    *instance = nullptr;
    try {
        if (host->struct_size < sizeof(*host) || host->report_fatal == nullptr) {
            return fail(error, "HTTP transport requires the host fatal notification callback");
        }
        SglangCapabilityV1 service{};
        SglangCapabilityV1 telemetry{};
        if (host->resolve(host->context, SGLANG_SERVICE_CONTROL_CAPABILITY, &service, error) != 0 ||
            host->resolve(host->context, SGLANG_TELEMETRY_CAPABILITY, &telemetry, error) != 0) {
            return 1;
        }
        const auto* service_api = static_cast<const SglangServiceControlV1*>(service.api);
        const auto* telemetry_api = static_cast<const SglangTelemetryV1*>(telemetry.api);
        if (service_api == nullptr || service_api->struct_size < sizeof(*service_api) ||
            service_api->admit == nullptr || service_api->ready == nullptr ||
            service_api->add_hooks == nullptr || service_api->remove_hooks == nullptr ||
            service_api->state == nullptr || service_api->record_rejection == nullptr ||
            telemetry_api == nullptr || telemetry_api->struct_size < sizeof(*telemetry_api) ||
            telemetry_api->snapshot == nullptr) {
            return fail(error, "Invalid HTTP transport dependency table");
        }
        auto transport = std::make_unique<Transport>(
            parse_port(*args), *host, parse_max_body_bytes(*args), service, telemetry);
        if (transport->start(error) != 0) {
            return 1;
        }
        *instance = transport.release();
        return 0;
    } catch (const std::exception& failure) {
        return fail(error, failure.what());
    } catch (...) {
        return fail(error, "Unknown HTTP transport startup failure");
    }
}

int stop_transport(void* instance, SglangErrorV1* error) noexcept {
    try {
        auto* transport = static_cast<Transport*>(instance);
        if (transport != nullptr) {
            if (transport->stop(error) != 0) {
                return 1;
            }
            delete transport;
        }
        return 0;
    } catch (const std::exception& failure) {
        return fail(error, failure.what());
    } catch (...) {
        return fail(error, "Unknown HTTP transport shutdown failure");
    }
}

constexpr SglangDependencyV1 dependencies[]{
    {SGLANG_SERVICE_CONTROL_CAPABILITY, ">=1.0.0 <2.0.0"},
    {SGLANG_TELEMETRY_CAPABILITY, ">=1.0.0 <2.0.0"},
};

constexpr SglangPluginV1 plugin{
    SGLANG_PLUGIN_ABI_V1,
    sizeof(SglangPluginV1),
    "http-transport",
    "1.0.0",
    nullptr,
    0,
    dependencies,
    std::size(dependencies),
    start_transport,
    stop_transport,
    nullptr,
    nullptr,
    "  --port PORT  Listen on 127.0.0.1 (default 17384).\n",
};
}

Admission::Admission() noexcept = default;

Admission::Admission(Transport& transport) {
    if (transport.claim(endpoint_, receipt_)) {
        transport_ = &transport;
    }
}

Admission::~Admission() {
    release();
}

Admission::Admission(Admission&& other) noexcept
    : transport_(std::exchange(other.transport_, nullptr)), endpoint_(other.endpoint_),
      receipt_(other.receipt_) {
}

Admission::operator bool() const {
    return transport_ != nullptr;
}

const SglangHttpV1& Admission::api() const {
    return *static_cast<const SglangHttpV1*>(endpoint_.api);
}

void* Admission::context() const {
    return endpoint_.context;
}

void Admission::finish(bool failed) const {
    receipt_.record_result(receipt_.context, static_cast<int>(failed));
}

void Admission::discard() {
    if (transport_ != nullptr) {
        receipt_.discard(receipt_.context);
        release();
    }
}

void Admission::release() {
    if (auto* transport = std::exchange(transport_, nullptr)) {
        receipt_.release(receipt_.context);
        transport->release();
    }
}

Transport::Transport(int port, const SglangHostV1& host, std::size_t max_body_bytes,
                     SglangCapabilityV1 service, SglangCapabilityV1 telemetry)
    : listener_(listen_http(port)), notification_(notification_fd()), port_(port),
      max_body_bytes_(max_body_bytes), report_fatal_(host.report_fatal),
      host_context_(host.context),
      service_(*static_cast<const SglangServiceControlV1*>(service.api)),
      service_context_(service.context),
      telemetry_(*static_cast<const SglangTelemetryV1*>(telemetry.api)),
      telemetry_context_(telemetry.context) {
}

Transport::~Transport() = default;

int Transport::start(SglangErrorV1* error) {
    reader_available_ = true;
    reader_ = std::thread(&Transport::run, this);
    if (service_.add_hooks(service_context_, &hooks, this, &registration_, error) != 0) {
        stopping_.store(true);
        notify();
        if (reader_.joinable()) {
            reader_.join();
        }
        return 1;
    }
    registered_ = true;
    return 0;
}

int Transport::stop(SglangErrorV1* error) {
    close(false);
    quiesce();
    if (registered_) {
        if (service_.remove_hooks(service_context_, registration_, error) != 0) {
            return 1;
        }
        registered_ = false;
    }
    stopping_.store(true);
    notify();
    if (reader_.joinable()) {
        reader_.join();
    }
    return 0;
}

int Transport::open(const SglangCompositionV1& composition, SglangErrorV1* error) {
    SglangCapabilityV1 endpoint{};
    const int found = composition.resolve(composition.context, SGLANG_HTTP_CAPABILITY,
                                          SGLANG_HTTP_VERSION, &endpoint, error);
    if (found != SGLANG_RESOLVE_FOUND && found != SGLANG_RESOLVE_NOT_FOUND) {
        return 1;
    }
    const auto* api = http_api(endpoint);
    if (found == SGLANG_RESOLVE_FOUND && api == nullptr) {
        return fail(error, "Invalid HTTP application capability");
    }
    int capacity = default_reader_capacity;
    if (api != nullptr && api->reader_capacity != nullptr) {
        const int supplied = api->reader_capacity(endpoint.context);
        if (supplied > 0) {
            capacity = supplied;
        }
    }
    {
        const std::scoped_lock lock(mutex_);
        if (failed_.load()) {
            return fail(error, "HTTP listener has failed");
        }
        const auto backlog = std::max(capacity, minimum_listen_backlog);
        if (backlog != std::max(reader_capacity_.load(), minimum_listen_backlog) &&
            listen(listener_.get(), backlog) < 0) {
            return fail(error, "Cannot set HTTP listener backlog");
        }
        endpoint_ = endpoint;
        reader_capacity_.store(capacity);
        accepting_ = api != nullptr;
        draining_.store(false);
    }
    notify();
    return 0;
}

void Transport::close(bool shutting_down) {
    SglangCapabilityV1 endpoint{};
    {
        const std::scoped_lock lock(mutex_);
        accepting_ = false;
        draining_.store(true);
        if (shutting_down) {
            stopping_.store(true);
        }
        endpoint = endpoint_;
    }
    notify();
    const auto* api = http_api(endpoint);
    if (shutting_down && api != nullptr && api->shutdown != nullptr) {
        api->shutdown(endpoint.context);
    }
}

void Transport::quiesce() {
    std::unique_lock lock(mutex_);
    idle_.wait(lock, [&] { return active_ == 0; });
    fence_requested_ = true;
    notify();
    idle_.wait(lock, [&] { return !reader_available_ || !fence_requested_; });
    endpoint_ = {};
}

bool Transport::ready() const {
    const std::scoped_lock lock(mutex_);
    const auto* api = http_api(endpoint_);
    return accepting_ && !failed_.load() && api != nullptr &&
           (api->ready == nullptr || api->ready(endpoint_.context) != 0);
}

bool Transport::claim(SglangCapabilityV1& endpoint, SglangServiceReceiptV1& receipt) {
    {
        const std::scoped_lock lock(mutex_);
        if (!accepting_) {
            return false;
        }
        endpoint = endpoint_;
        ++active_;
    }
    SglangErrorV1 error{};
    if (service_.admit(service_context_, &receipt, &error) == SGLANG_SERVICE_ADMITTED) {
        return true;
    }
    release();
    return false;
}

void Transport::release() {
    const std::scoped_lock lock(mutex_);
    if (--active_ == 0) {
        idle_.notify_all();
    }
}

int Transport::reader_capacity() const {
    return reader_capacity_.load();
}

bool Transport::draining() const {
    return draining_.load();
}

bool Transport::stopping() const {
    return stopping_.load();
}

void Transport::reject() const {
    service_.record_rejection(service_context_);
}

std::size_t Transport::max_body_bytes() const noexcept {
    return max_body_bytes_;
}

void Transport::notify() const noexcept {
    const std::uint64_t one = 1;
    while (::write(notification_.get(), &one, sizeof(one)) < 0 && errno == EINTR) {
    }
}

void Transport::consume_notification() {
    std::uint64_t notifications = 0;
    while (::read(notification_.get(), &notifications, sizeof(notifications)) < 0 &&
           errno == EINTR) {
    }
    const std::scoped_lock lock(mutex_);
    if (fence_requested_) {
        fence_requested_ = false;
        idle_.notify_all();
    }
}

void Transport::run() noexcept {
    try {
        std::cerr << "Listening on http://127.0.0.1:" << port_ << '\n';
        serve_http(listener_, notification_, *this);
    } catch (const std::exception& failure) {
        failed_.store(true);
        report_fatal_(host_context_, failure.what());
    } catch (...) {
        failed_.store(true);
        report_fatal_(host_context_, "Unknown HTTP listener failure");
    }
    const std::scoped_lock lock(mutex_);
    accepting_ = false;
    reader_available_ = false;
    idle_.notify_all();
}

bool is_probe(std::string_view method, std::size_t body_size, std::string_view path) {
    return path == runtime_path || (path == readiness_path && method == "GET" && body_size == 0);
}

void Transport::respond(int fd, std::string_view method, std::size_t body_size,
                        std::string_view path) const {
    if (path == readiness_path) {
        write_readiness(fd);
    } else if (method != "GET") {
        write_http_json(fd, "405 Method Not Allowed", R"({"detail":"Method Not Allowed"})",
                        method == "HEAD", "\r\nAllow: GET");
    } else if (body_size != 0) {
        write_http_json(fd, "400 Bad Request", R"({"detail":"Expected an empty runtime request"})");
    } else {
        write_status(fd);
    }
}

void Transport::write_readiness(int fd) const {
    SglangServiceStateV1 state{};
    service_.state(service_context_, &state);
    if (state.phase != SGLANG_SERVICE_ACTIVE) {
        std::string body = R"({"ready":false,"reason":)";
        json::append_quoted(body, state_name(state.phase));
        body += '}';
        write_http_json(fd, "503 Service Unavailable", body);
        return;
    }
    bool has_endpoint = false;
    {
        const std::scoped_lock lock(mutex_);
        has_endpoint = endpoint_.api != nullptr;
    }
    if (!has_endpoint) {
        write_http_json(fd, "503 Service Unavailable",
                        R"({"ready":false,"reason":"http_unavailable"})");
    } else if (service_.ready(service_context_) == 0) {
        write_http_json(fd, "503 Service Unavailable",
                        R"({"ready":false,"reason":"worker_failed"})");
    } else {
        write_http_json(fd, "200 OK", R"({"ready":true})");
    }
}

void Transport::write_status(int fd) const {
    SglangServiceStateV1 state{};
    service_.state(service_context_, &state);
    SglangTelemetrySnapshotV1 snapshot{};
    SglangErrorV1 error{};
    if (telemetry_.snapshot(telemetry_context_, &snapshot, &error) != 0) {
        write_http_json(fd, "503 Service Unavailable", R"({"detail":"Telemetry unavailable"})");
        return;
    }
    const std::unique_ptr<void, decltype(snapshot.release)> owner(snapshot.context,
                                                                  snapshot.release);
    const SglangTelemetryEpochStatsV1* active = nullptr;
    for (std::size_t index = 0; index < snapshot.epoch_count; ++index) {
        const auto& epoch = snapshot.epochs[index];
        if (epoch.generation == state.generation) {
            active = &epoch;
            break;
        }
    }
    std::string body = R"({"state":)";
    json::append_quoted(body, state_name(state.phase));
    if (active == nullptr) {
        body += R"(,"epoch":null)";
    } else {
        append_number(body, R"(,"epoch":)", state.generation);
    }
    body += R"(,"plugins":)";
    append_packages(body, active);
    append_number(body, R"(,"active_requests":)", state.active_requests);
    body += R"(,"epochs":[)";
    for (std::size_t index = 0; index < snapshot.epoch_count; ++index) {
        if (index != 0) {
            body += ',';
        }
        append_epoch(body, snapshot.epochs[index]);
    }
    body += "]}";
    write_http_json(fd, "200 OK", body);
}

}

extern "C" const SglangPluginV1* sglang_plugin_v1() {
    return &sglang::http_transport::plugin;
}
