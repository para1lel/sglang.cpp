#include "sglang/serving_http/http_transport.h"
#include "sglang/json.h"
#include "sglang/serving_http/detail/http_request.h"
#include "sglang/serving_http/detail/http_write.h"
#include "sglang/serving_http/service_control.h"
#include "sglang/serving_http/telemetry.h"
#include <algorithm>
#include <arpa/inet.h>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <new>
#include <poll.h>
#include <sstream>
#include <stdexcept>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace sglang::serving_http {
namespace {

using Str = std::string;
using Sv = std::string_view;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

using detail::ParsedHttpReq;
using detail::ReadSt;

constexpr std::size_t kMaxConns = 1536;
constexpr int kIdle = -1;
constexpr int kExit = -2;
constexpr std::size_t kMaxRejects = 64;

struct BusyReplies {
    Str head = detail::busy_response(true, false);
    Str marked = detail::busy_response(false, true);
    Str regular = detail::busy_response(false, false);

    Sv select(Sv headers) const {
        if (headers.starts_with("HEAD "))
            return head;
        return detail::wants_trailers(headers) ? marked : regular;
    }
};

bool retry_io(ssize_t n) {
    return n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK);
}

struct Rejection {
    std::array<char, detail::kMaxHdr> input{};
    std::size_t used = 0;
    std::size_t drain_left = 0;
    Sv pending;
    Clock::time_point deadline;
    bool draining = false;

    void start() {
        used = 0;
        pending = {};
        draining = false;
        deadline = Clock::now() + 500ms;
    }

    bool advance(pollfd& p, const BusyReplies& replies, std::size_t max_body) {
        if (Clock::now() >= deadline)
            return false;
        if (p.revents == 0)
            return true;
        if (!pending.empty()) {
            const auto n = send(p.fd, pending.data(), pending.size(), MSG_DONTWAIT | MSG_NOSIGNAL);
            if (n <= 0)
                return retry_io(n);
            pending.remove_prefix(static_cast<std::size_t>(n));
            if (!pending.empty())
                return true;
            if (shutdown(p.fd, SHUT_WR) != 0)
                return false;
            draining = true;
            p.events = POLLIN;
            deadline = Clock::now() + 1s;
            return drain_left != 0;
        }
        if (draining) {
            const auto n =
                recv(p.fd, input.data(), std::min(drain_left, input.size()), MSG_DONTWAIT);
            if (n <= 0)
                return retry_io(n);
            drain_left -= static_cast<std::size_t>(n);
            return drain_left != 0;
        }
        const auto n = recv(p.fd, input.data() + used, input.size() - used, MSG_DONTWAIT);
        if (n <= 0)
            return retry_io(n);
        const auto prev = used;
        used += static_cast<std::size_t>(n);
        const Sv bytes(input.data(), used);
        const auto end = bytes.find("\r\n\r\n", prev > 3 ? prev - 3 : 0);
        if (end == Sv::npos)
            return used < input.size();
        pending = replies.select(bytes.substr(0, end));
        drain_left = max_body - std::min(max_body, used - (end + 4));
        p.events = POLLOUT;
        deadline = Clock::now() + detail::kWriteTimeout;
        return true;
    }
};

struct Responder {
    int fd;
    const std::atomic<bool>* stop;
    bool head;
    bool trailers;

    bool operator()(Sv status, Sv body, Sv extra = "") const {
        return write_http(fd, status, {.ctype = "application/json", .body = body}, extra, true,
                          head, stop, trailers);
    }
};

int bind_loopback(int port) {
    const int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
    if (fd < 0)
        throw std::runtime_error("Create loopback listener: " + Str(std::strerror(errno)));
    constexpr int kOne = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &kOne, sizeof(kOne));
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &kOne, sizeof(kOne));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(static_cast<std::uint16_t>(port));
    if (bind(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
        const int err = errno;
        close(fd);
        throw std::runtime_error("Failed to bind 127.0.0.1:" + std::to_string(port) + ": " +
                                 std::strerror(err));
    }
    return fd;
}

const char* phase_name(ServicePhase p) {
    if (p == ServicePhase::active)
        return "active";
    return p == ServicePhase::draining ? "draining" : "offline";
}

const char* host_state_name(std::int32_t s) {
    switch (s) {
    case SGLANG_HOST_STATE_STARTING:
        return "starting";
    case SGLANG_HOST_STATE_ACTIVE:
        return "active";
    case SGLANG_HOST_STATE_RELOADING:
        return "reloading";
    case SGLANG_HOST_STATE_DRAINING:
        return "draining";
    case SGLANG_HOST_STATE_STOPPING:
        return "stopping";
    default:
        return "unknown";
    }
}

Str json_error_body(Sv msg) {
    Str out = R"({"error":)";
    json::append_quoted(out, msg);
    out += '}';
    return out;
}

Sv control_http_status(int rc) {
    if (rc == SGLANG_CONTROL_INVALID)
        return "400 Bad Request";
    if (rc == SGLANG_CONTROL_NOT_FOUND)
        return "404 Not Found";
    if (rc == SGLANG_CONTROL_BUSY)
        return "409 Conflict";
    return "500 Internal Server Error";
}

int sink_append(void* ctx, SglangStringV1 data) noexcept {
    try {
        if (data.size != 0 && data.data != nullptr)
            static_cast<Str*>(ctx)->append(data.data, data.size);
        return 0;
    } catch (...) {
        return 1;
    }
}

void write_win(std::ostringstream& o, const TelemetrySnapshot& sn, bool zero = false) {
    o << "\"requests\":" << (zero ? 0 : sn.requests) << ",\"errors\":" << (zero ? 0 : sn.errors)
      << ",\"active_requests\":" << (zero ? 0 : sn.active)
      << ",\"rejected_requests\":" << (zero ? 0 : sn.rejected)
      << ",\"duration_seconds\":" << (zero ? 0.0 : sn.duration_s)
      << ",\"requests_per_second\":" << (zero ? 0.0 : sn.rps)
      << ",\"mean_latency_ms\":" << (zero ? 0.0 : sn.mean_ms);
}

Str extract_plugins_json(Sv host_status) {
    const Sv key = R"("plugins":)";
    const auto pos = host_status.find(key);
    if (pos == Sv::npos)
        return "[]";
    const auto arr_start = host_status.find('[', pos + key.size());
    if (arr_start == Sv::npos)
        return "[]";
    int depth = 0;
    bool in_str = false;
    bool esc = false;
    for (std::size_t i = arr_start; i < host_status.size(); ++i) {
        const char ch = host_status[i];
        if (in_str) {
            if (esc)
                esc = false;
            else if (ch == '\\')
                esc = true;
            else if (ch == '"')
                in_str = false;
            continue;
        }
        if (ch == '"')
            in_str = true;
        else if (ch == '[')
            ++depth;
        else if (ch == ']' && --depth == 0)
            return Str(host_status.substr(arr_start, i - arr_start + 1));
    }
    return "[]";
}

struct HostRuntimeInfo {
    Str state;
    std::uint64_t epoch = 0;
    Str plugins = "[]";
};

HostRuntimeInfo query_host_runtime(const SglangHostV2* host, const ServiceState& st) {
    HostRuntimeInfo out{phase_name(st.phase), st.generation, "[]"};
    if (host == nullptr || host->control == nullptr)
        return out;
    Str raw;
    SglangErrorV1 err{};
    const int rc = host->control(host->ctx, "status", {"", 0}, sink_append, &raw, &err);
    if (rc != SGLANG_CONTROL_OK || raw.empty()) {
        if (host->state != nullptr)
            out.state = host_state_name(host->state(host->ctx));
        return out;
    }
    try {
        const auto parsed = json::parse(raw);
        if (const auto* obj = parsed.object()) {
            if (const auto s = json::get_string(*obj, "state"))
                out.state = Str(*s);
            if (const auto* ep = json::get(*obj, "epoch"))
                if (const auto u = ep->unsigned_integer())
                    out.epoch = *u;
            out.plugins = extract_plugins_json(raw);
        }
    } catch (...) {
        if (host->state != nullptr)
            out.state = host_state_name(host->state(host->ctx));
    }
    return out;
}

Str runtime_json(const SglangHostV2* host, const ServiceControl& svc, Telemetry& tel,
                 std::uint64_t overload_drops) {
    const auto st = svc.state();
    const auto info = query_host_runtime(host, st);
    if (info.epoch != 0)
        tel.sync_epoch(info.epoch);
    const auto sn = tel.snapshot();
    Str quoted_state;
    json::append_quoted(quoted_state, info.state);
    std::ostringstream o;
    o << std::fixed << std::setprecision(3) << R"({"state":)" << quoted_state << R"(,"epoch":)";
    if (info.epoch == 0)
        o << "null";
    else
        o << info.epoch;
    o << ",\"plugins\":" << info.plugins << ",\"active_requests\":" << st.active_requests
      << ",\"overload_drops\":" << overload_drops << ",\"epochs\":[";
    if (info.epoch != 0) {
        o << "{\"epoch\":" << info.epoch << ",\"plugins\":" << info.plugins << ",";
        write_win(o, sn);
        o << ",\"steady\":{";
        write_win(o, sn);
        o << "},\"update\":{";
        write_win(o, sn, true);
        o << "},\"warm\":{";
        write_win(o, sn, true);
        o << "}}";
    }
    o << "]}";
    return o.str();
}

Sv frame_status(const ParsedHttpReq& r) {
    if (r.hdr_large)
        return "431 Request Header Fields Too Large";
    return r.body_large ? "413 Payload Too Large" : "400 Bad Request";
}

bool is_control_path(Sv path) {
    return path == "/ready" || path == "/health" || path == "/_runtime" ||
           path == "/_runtime/reload" || path == "/_runtime/plug" || path == "/_runtime/unplug";
}

}

struct HttpTransport::Impl {
    struct ConnJob {
        int fd;
        std::uint32_t rank;
    };
    struct ConnEntry {
        std::thread th;
        std::atomic<int> fd{kIdle};
        std::uint32_t rank = 0;
    };
    int port = 17384;
    std::size_t max_body = std::size_t{2} * 1024U * 1024U;
    const SglangHostV2* host = nullptr;
    ServiceControl* svc = nullptr;
    Telemetry* tel = nullptr;
    HttpApp* app = nullptr;
    std::vector<pollfd> pfds;
    std::size_t listeners = 0;
    std::size_t rejecting = 0;
    std::array<Rejection, kMaxRejects> rejects;
    const BusyReplies busy;
    std::atomic<std::uint64_t> overload_drops{0};
    std::atomic<bool> stop_{false};
    std::array<ConnEntry, kMaxConns> readers;
    std::thread accept_th;

    Impl(const SglangHostV2* h, int p, ServiceControl& s, std::size_t mb, Telemetry& t, HttpApp* a)
        : port(p), max_body(mb), host(h), svc(&s), tel(&t), app(a) {
    }

    void start(int dp_size) {
        if (port < 1 || dp_size < 1 || port > 65536 - dp_size)
            throw std::invalid_argument("Expected --port through --port + dp_size - 1 in 1..65535");
        listeners = static_cast<std::size_t>(dp_size);
        pfds.resize(listeners + 1 + rejects.size(), pollfd{-1, POLLIN, 0});
        for (int rank = 0; rank < dp_size; ++rank)
            pfds[static_cast<std::size_t>(rank)].fd = bind_loopback(port + rank);
        pfds[listeners].fd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        if (pfds[listeners].fd < 0)
            throw std::runtime_error("eventfd failed");
        for (int rank = 0; rank < dp_size; ++rank) {
            if (listen(pfds[static_cast<std::size_t>(rank)].fd, 1024) != 0) {
                const int err = errno;
                throw std::runtime_error("Failed to listen on 127.0.0.1:" +
                                         std::to_string(port + rank) + ": " + std::strerror(err));
            }
        }
        accept_th = std::thread([this] { accept_loop(); });
    }

    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;
    Impl(Impl&&) = delete;
    Impl& operator=(Impl&&) = delete;

    ~Impl() {
        stop_.store(true);
        if (accept_th.joinable()) {
            constexpr std::uint64_t kOne = 1;
            const auto ignored = write(pfds[listeners].fd, &kOne, sizeof(kOne));
            (void)ignored;
            accept_th.join();
        }
        for (const auto& p : pfds)
            if (p.fd >= 0)
                close(p.fd);
        for (auto& reader : readers) {
            if (!reader.th.joinable())
                continue;
            const int fd = reader.fd.load();
            if (fd >= 0)
                reader.fd.wait(fd);
            reader.fd.store(kExit);
            reader.fd.notify_one();
            reader.th.join();
        }
    }

    void reader_loop(ConnEntry& reader) const {
        for (;;) {
            reader.fd.wait(kIdle);
            const int fd = reader.fd.load();
            if (fd == kExit)
                return;
            handle_conn({.fd = fd, .rank = reader.rank});
            reader.fd.store(kIdle);
            reader.fd.notify_one();
        }
    }

    void accept_one(std::uint32_t rank) {
        const int fd = accept4(pfds[rank].fd, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
        if (fd < 0)
            return;
        for (auto& reader : readers) {
            if (reader.fd.load() != kIdle)
                continue;
            if (!reader.th.joinable()) {
                try {
                    reader.th = std::thread([this, &reader] { reader_loop(reader); });
                } catch (const std::system_error&) {
                    break;
                } catch (const std::bad_alloc&) {
                    break;
                }
            }
            reader.rank = rank;
            reader.fd.store(fd);
            reader.fd.notify_one();
            return;
        }
        svc->record_rejection();
        for (std::size_t i = 0; i < rejects.size(); ++i) {
            auto& p = pfds[listeners + 1 + i];
            if (p.fd >= 0)
                continue;
            p = {fd, POLLIN, 0};
            rejects[i].start();
            ++rejecting;
            return;
        }
        ++overload_drops;
        close(fd);
    }

    void advance_rejections() {
        for (std::size_t i = 0; i < rejects.size() && !stop_.load(); ++i) {
            auto& p = pfds[listeners + 1 + i];
            auto& reject = rejects[i];
            if (p.fd < 0 || reject.advance(p, busy, max_body))
                continue;
            if (!reject.draining)
                ++overload_drops;
            close(std::exchange(p.fd, -1));
            --rejecting;
        }
    }

    void accept_loop() {
        while (!stop_.load()) {
            const auto count = rejecting == 0 ? listeners + 1 : pfds.size();
            if (poll(pfds.data(), count, 100) < 0)
                continue;
            if (rejecting != 0)
                advance_rejections();
            for (std::size_t i = 0; i < listeners && !stop_.load(); ++i)
                if ((static_cast<unsigned>(pfds[i].revents) & static_cast<unsigned>(POLLIN)) != 0U)
                    accept_one(static_cast<std::uint32_t>(i));
        }
    }

    void handle_reload(const Responder& reply, const ParsedHttpReq& r) const {
        if (r.method != "POST") {
            reply("405 Method Not Allowed", R"({"detail":"Method Not Allowed"})",
                  "Allow: POST\r\n");
            return;
        }
        if (host == nullptr || host->control == nullptr) {
            reply("500 Internal Server Error", json_error_body("Host control unavailable"));
            return;
        }
        Str payload = R"({"async":true})";
        if (!r.body.empty()) {
            try {
                const auto root = json::parse(r.body);
                const auto* obj = root.object();
                if (obj == nullptr) {
                    reply("400 Bad Request", json_error_body("Expected a JSON object"));
                    return;
                }
                if (const auto* mf = json::get(*obj, "manifest"); mf != nullptr && !mf->is_null()) {
                    const auto ms = mf->string();
                    if (!ms) {
                        reply("400 Bad Request", json_error_body("manifest must be a string"));
                        return;
                    }
                    payload = R"({"manifest":)";
                    json::append_quoted(payload, *ms);
                    payload += R"(,"async":true})";
                }
            } catch (const json::ParseError&) {
                reply("400 Bad Request", json_error_body("Invalid JSON request body"));
                return;
            }
        }
        Str resp;
        SglangErrorV1 err{};
        const int rc = host->control(host->ctx, "reload", {payload.data(), payload.size()},
                                     sink_append, &resp, &err);
        if (rc == SGLANG_CONTROL_OK) {
            reply("202 Accepted", R"({"accepted":true})");
        } else {
            reply(control_http_status(rc),
                  json_error_body(err.message[0] != '\0' ? err.message : "Reload failed"));
        }
    }

    void handle_plug(const Responder& reply, const ParsedHttpReq& r) const {
        if (r.method != "POST") {
            reply("405 Method Not Allowed", R"({"detail":"Method Not Allowed"})",
                  "Allow: POST\r\n");
            return;
        }
        if (host == nullptr || host->control == nullptr) {
            reply("500 Internal Server Error", json_error_body("Host control unavailable"));
            return;
        }
        try {
            const auto root = json::parse(r.body);
            const auto* obj = root.object();
            const auto mp = obj != nullptr ? json::get_string(*obj, "path") : std::nullopt;
            if (obj == nullptr || !mp || mp->empty()) {
                reply("400 Bad Request", json_error_body("Missing plugin path"));
                return;
            }
        } catch (const json::ParseError&) {
            reply("400 Bad Request", json_error_body("Invalid JSON request body"));
            return;
        }
        Str resp;
        SglangErrorV1 err{};
        const int rc = host->control(host->ctx, "plug", {r.body.data(), r.body.size()}, sink_append,
                                     &resp, &err);
        if (rc == SGLANG_CONTROL_OK) {
            reply("200 OK", resp.empty() ? Sv("{}") : Sv(resp));
        } else {
            reply(control_http_status(rc),
                  json_error_body(err.message[0] != '\0' ? err.message : "Plug failed"));
        }
    }

    struct UnplugRequest {
        Str name;
        bool cascade = false;
    };

    static bool parse_unplug_body(Sv body, UnplugRequest& out, Str& err_msg) {
        try {
            const auto root = json::parse(body);
            const auto* obj = root.object();
            const auto nm = obj != nullptr ? json::get_string(*obj, "name") : std::nullopt;
            if (obj == nullptr || !nm || nm->empty()) {
                err_msg = "Missing plugin name";
                return false;
            }
            out.name = Str(*nm);
            if (const auto* cv_val = json::get(*obj, "cascade");
                cv_val != nullptr && !cv_val->is_null()) {
                const auto b = cv_val->boolean();
                if (!b) {
                    err_msg = "cascade must be a boolean";
                    return false;
                }
                out.cascade = *b;
            }
            return true;
        } catch (const json::ParseError&) {
            err_msg = "Invalid JSON request body";
            return false;
        }
    }

    void handle_unplug(const Responder& reply, const ParsedHttpReq& r) const {
        if (r.method != "POST") {
            reply("405 Method Not Allowed", R"({"detail":"Method Not Allowed"})",
                  "Allow: POST\r\n");
            return;
        }
        if (host == nullptr || host->control == nullptr) {
            reply("500 Internal Server Error", json_error_body("Host control unavailable"));
            return;
        }
        UnplugRequest req{};
        Str parse_err;
        if (!parse_unplug_body(r.body, req, parse_err)) {
            reply("400 Bad Request", json_error_body(parse_err));
            return;
        }
        const bool async_op = (req.name == "serving-http") || req.cascade;
        Str payload = r.body;
        if (async_op) {
            payload = R"({"name":)";
            json::append_quoted(payload, req.name);
            payload += req.cascade ? R"(,"cascade":true,"async":true})"
                                   : R"(,"cascade":false,"async":true})";
        }
        Str resp;
        SglangErrorV1 err{};
        const int rc = host->control(host->ctx, "unplug", {payload.data(), payload.size()},
                                     sink_append, &resp, &err);
        if (rc != SGLANG_CONTROL_OK) {
            reply(control_http_status(rc),
                  json_error_body(err.message[0] != '\0' ? err.message : "Unplug failed"));
            return;
        }
        if (async_op)
            reply("202 Accepted", R"({"accepted":true})");
        else
            reply("200 OK", resp.empty() ? Sv("{}") : Sv(resp));
    }

    void handle_ctrl(const Responder& reply, const ParsedHttpReq& r) const {
        if (r.path == "/ready") {
            if (r.method != "GET") {
                reply("405 Method Not Allowed", R"({"detail":"Method Not Allowed"})",
                      "Allow: GET\r\n");
                return;
            }
            if (!r.body.empty()) {
                reply("400 Bad Request", R"({"detail":"Expected an empty ready request"})");
                return;
            }
            const auto st = svc->state();
            if (st.phase != ServicePhase::active) {
                const auto* ph = phase_name(st.phase);
                reply("503 Service Unavailable",
                      Str(R"({"ready":false,"state":")") + ph + R"(","reason":")" + ph + "\"}");
            } else if (app != nullptr && !app->ready()) {
                reply("503 Service Unavailable",
                      R"({"ready":false,"state":"active","reason":"worker_failed"})");
            } else {
                reply("200 OK", R"({"ready":true})");
            }
            return;
        }
        if (r.path == "/health") {
            if (r.method != "GET") {
                reply("405 Method Not Allowed", R"({"detail":"Method Not Allowed"})",
                      "Allow: GET\r\n");
            } else if (!r.body.empty()) {
                reply("400 Bad Request", R"({"detail":"Expected an empty health request"})");
            } else if (app != nullptr) {
                reply("200 OK", app->health_json());
            } else {
                reply("200 OK", R"({"status":"ok"})");
            }
            return;
        }
        if (r.path == "/_runtime/reload") {
            handle_reload(reply, r);
            return;
        }
        if (r.path == "/_runtime/plug") {
            handle_plug(reply, r);
            return;
        }
        if (r.path == "/_runtime/unplug") {
            handle_unplug(reply, r);
            return;
        }
        if (r.method != "GET")
            reply("405 Method Not Allowed", R"({"detail":"Method Not Allowed"})", "Allow: GET\r\n");
        else if (!r.body.empty())
            reply("400 Bad Request", R"({"detail":"Expected an empty runtime request"})");
        else
            reply("200 OK", runtime_json(host, *svc, *tel, overload_drops.load()));
    }

    bool dispatch(int& fd, const ParsedHttpReq& r, std::uint32_t rank, ReadSt st) const {
        const Responder reply{fd, &stop_, r.method == "HEAD", r.trailers};
        if (st == ReadSt::timeout) {
            reply("408 Request Timeout", R"({"error":"Request timeout"})");
            return false;
        }
        const bool invalid = r.hdr_large || r.bad_hdr || r.body_large;
        if (invalid && app == nullptr) {
            reply(frame_status(r), R"({"error":"Bad request"})");
            return false;
        }
        if (!invalid && is_control_path(r.path)) {
            handle_ctrl(reply, r);
            return false;
        }
        const auto rec = app != nullptr ? std::make_shared<HttpReceipt>(rank) : nullptr;
        std::uint64_t admitted_ns = 0;
        if (!svc->admit(admitted_ns)) {
            svc->record_rejection();
            const bool draining = svc->state().phase == ServicePhase::draining;
            reply("503 Service Unavailable", draining ? R"({"error":"Service draining"})"
                                                      : R"({"error":"Service unavailable"})");
            return false;
        }
        if (app == nullptr) {
            const bool ok = reply("404 Not Found", R"({"error":"Not found"})");
            svc->complete(admitted_ns, !ok, false);
            return false;
        }
        rec->head = reply.head;
        rec->trailers = r.trailers;
        rec->keep_alive = r.keep_alive;
        rec->fd = std::exchange(fd, -1);
        rec->service = svc;
        rec->admitted_ns = admitted_ns;
        const std::optional<Sv> ct =
            r.content_type ? std::optional<Sv>(*r.content_type) : std::nullopt;
        app->handle({
            rec->fd,
            r.method,
            r.path,
            r.query,
            r.host,
            r.body,
            r.err,
            ct,
            r.content_length,
            r.hdr_large,
            r.bad_hdr,
            r.body_large,
            rec,
        });
        if (!rec->keep_alive || !rec->reusable.load() || rec.use_count() != 1)
            return false;
        fd = std::exchange(rec->fd, -1);
        return true;
    }

    void handle_conn(ConnJob job) const {
        detail::RequestReader reader{job.fd, &stop_, svc, {}};
        while (!stop_.load() && (!reader.reused || svc->active())) {
            ParsedHttpReq r;
            const auto st = reader.read(r, max_body);
            if ((st != ReadSt::ok && st != ReadSt::timeout) || stop_.load())
                break;
            if (!dispatch(reader.fd, r, job.rank, st))
                break;
            reader.reused = true;
        }
        if (reader.fd >= 0)
            close(reader.fd);
    }
};

HttpApp::HttpApp() = default;
HttpApp::~HttpApp() = default;
HttpReceipt::HttpReceipt(std::uint32_t rank) noexcept : dp_rank(rank) {
}

HttpReceipt::~HttpReceipt() noexcept {
    complete(500, true, false);
    if (fd >= 0)
        close(fd);
}

void HttpReceipt::complete(int status, bool failed, bool discard, bool reuse) noexcept {
    if (auto* svc = std::exchange(service, nullptr)) {
        svc->complete(admitted_ns, failed || status >= 500, discard);
        if (reuse && keep_alive && status == 200 && !failed && !discard)
            reusable.store(true);
    }
}

HttpTransport::HttpTransport(int port, std::size_t max_body_bytes, const SglangHostV2* host,
                             ServiceControl& svc, Telemetry& tel, HttpApp* app, int dp_size)
    : impl_(std::make_unique<Impl>(host, port, svc, max_body_bytes, tel, app)) {
    impl_->start(dp_size);
}

HttpTransport::~HttpTransport() = default;
}
