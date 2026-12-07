#include "sglang/http_transport.h"
#include "sglang/json.h"
#include "sglang/service_control.h"
#include "sglang/telemetry.h"
#include "sglang/utf8.h"
#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <list>
#include <memory>
#include <mutex>
#include <netinet/tcp.h>
#include <optional>
#include <poll.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>
namespace {
using Clock = std::chrono::steady_clock;
using Sv = std::string_view;
using Str = std::string;
using Sz = std::size_t;
using Lock = std::scoped_lock<std::mutex>;
using sglang::json::append_quoted;
constexpr int kDefaultPort = 17384;
constexpr int kDefaultCap = 9;
constexpr int kMinBacklog = 16;
constexpr Sz kMiB = Sz{1024} * 1024;
#ifdef SGLANG_HTTP_DEEPSEEK_V41
constexpr Sz kDefaultMaxBody = 16 * kMiB;
#else
constexpr Sz kDefaultMaxBody = 2 * kMiB;
#endif
constexpr Sz kMaxConfigBody = 64 * kMiB;
constexpr Sz kMaxHeaders = 8192;
constexpr auto kIoTimeout = std::chrono::seconds(5);
constexpr auto kIdleGrace = std::chrono::milliseconds(250);
constexpr unsigned kTermEvents = POLLHUP | POLLERR | POLLNVAL;
constexpr auto fail = [](SglangErrorV1* e, Sv m) noexcept -> int {
    if (e) {
        const auto n = std::min(m.size(), sizeof(e->message) - 1);
        std::memcpy(e->message, m.data(), n), e->message[n] = '\0';
    }
    return 1;
};
constexpr auto guard = [](SglangErrorV1* e, const char* fb, auto&& fn) noexcept -> int {
    try {
        return fn();
    } catch (const std::exception& x) {
        return fail(e, x.what());
    } catch (...) {
        return fail(e, fb);
    }
};
[[noreturn]] void sys_err(const char* op) {
    throw std::system_error(errno, std::generic_category(), op);
}
struct Fd {
    int fd = -1;
    explicit Fd(int v = -1) noexcept : fd(v) {
    }
    ~Fd() {
        if (fd >= 0)
            ::close(fd);
    }
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
    Fd(Fd&& o) noexcept : fd(std::exchange(o.fd, -1)) {
    }
    Fd& operator=(Fd&&) = delete;
};
struct FramingError : std::exception {
    const char* status;
    Str message;
    FramingError(const char* s, Str m) : status(s), message(std::move(m)) {
    }
};
struct Request {
    Sv method;
    Str path;
    Sv host;
    Sv query;
    Str body;
    std::optional<Sv> content_type;
    std::optional<Sz> content_length;
};
constexpr auto http_api = [](const SglangCapabilityV1& c) noexcept {
    const auto* a = static_cast<const SglangHttpV1*>(c.api);
    return a && a->struct_size >= sizeof(SglangHttpV1) && a->dispatch ? a : nullptr;
};
constexpr auto has_ev = [](short rev, unsigned m) noexcept {
    return (static_cast<unsigned short>(rev) & m) != 0;
};
constexpr auto poll_ms = [](Clock::time_point dl) noexcept -> int {
    return dl == Clock::time_point::max()
               ? -1
               : static_cast<int>(std::max<std::int64_t>(
                     0, std::chrono::ceil<std::chrono::milliseconds>(dl - Clock::now()).count()));
};
constexpr auto sv_view = [](Sv s) noexcept {
    return SglangStringV1(s.empty() ? "" : s.data(), s.size());
};
constexpr auto route_path = [](Sv p) noexcept {
    return !p.empty() && p.back() == '\n' ? p.substr(0, p.size() - 1) : p;
};
constexpr auto is_probe = [](Sv m, Sz n, Sv p) noexcept {
    return p == "/_runtime" || (p == "/ready" && m == "GET" && n == 0);
};
constexpr auto state_name = [](std::uint32_t p) noexcept {
    constexpr Sv kN[] = {"offline", "active", "draining", "stopping"};
    return p <= SGLANG_SERVICE_STOPPING ? kN[p] : "offline";
};
constexpr auto tok_char = [](char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
           Sv("!#$%&'*+-.^_`|~").find(c) != Sv::npos;
};
constexpr auto ieq = [](Sv a, Sv b) noexcept {
    constexpr auto lo = [](char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c + 32) : c; };
    return std::equal(a.begin(), a.end(), b.begin(), b.end(),
                      [&](char x, char y) { return lo(x) == lo(y); });
};
void write_http_json(int fd, Sv status, Sv body, bool head_only = false, Sv extra = "") {
    Str out = "HTTP/1.1 ";
    out.append(status)
        .append("\r\nConnection: close\r\nContent-Type: application/json")
        .append(extra)
        .append("\r\nContent-Length: ")
        .append(std::to_string(body.size()))
        .append("\r\n\r\n");
    if (!head_only)
        out += body;
    Sv rem = out;
    const auto dl = Clock::now() + kIoTimeout;
    while (!rem.empty()) {
        const auto n = ::send(fd, rem.data(), rem.size(), MSG_NOSIGNAL);
        if (n > 0) {
            rem.remove_prefix(static_cast<Sz>(n));
        } else if (n == 0 || (errno != EINTR && errno != EAGAIN)) {
            return;
        } else if (errno == EAGAIN) {
            pollfd p{fd, POLLOUT, 0};
            if (const int r = ::poll(&p, 1, poll_ms(dl));
                r == 0 || (r < 0 && errno != EINTR) || has_ev(p.revents, kTermEvents))
                return;
        }
        if (!rem.empty() && Clock::now() >= dl)
            return;
    }
}
void write_error(int fd, const char* status, const char* msg, bool head_only) {
    Str b = R"({"error":{"message":)";
    append_quoted(b, msg), write_http_json(fd, status, b + "}}", head_only);
}
Str decode_path(Sv s) {
    Str out;
    out.reserve(s.size());
    for (Sz i = 0; i < s.size();) {
        unsigned b = 0;
        if (s[i] == '%' && i + 3 <= s.size() &&
            std::from_chars(s.data() + i + 1, s.data() + i + 3, b, 16).ptr == s.data() + i + 3)
            out += static_cast<char>(b), i += 3;
        else
            out += s[i++];
    }
    return sglang::valid_utf8(out) ? out : sglang::repair_utf8(out);
}
void bad_req(const char* m) {
    throw FramingError("400 Bad Request", m);
}
void parse_header_line(Sv hl, Request& req) {
    const auto col = hl.find(':');
    const auto name = hl.substr(0, col);
    if (col == Sv::npos || name.empty() || !std::all_of(name.begin(), name.end(), tok_char))
        bad_req("Invalid HTTP header");
    const auto raw = hl.substr(col + 1);
    const auto b = raw.find_first_not_of(" \t");
    const auto val = b == Sv::npos ? Sv{} : raw.substr(b, raw.find_last_not_of(" \t") - b + 1);
    if (std::any_of(val.begin(), val.end(),
                    [](unsigned char c) { return (c < 32 && c != '\t') || c == 127; }))
        bad_req("Invalid HTTP header value");
    if (ieq(name, "Host")) {
        if (!req.host.empty() || val.empty())
            bad_req("Expected one nonempty Host header");
        req.host = val;
    } else if (ieq(name, "Content-Length")) {
        Sz sz = 0;
        const auto r = std::from_chars(val.data(), val.data() + val.size(), sz);
        if (req.content_length || val.empty() || r.ec != std::errc{} ||
            r.ptr != val.data() + val.size())
            bad_req("Invalid Content-Length");
        req.content_length = sz;
    } else if (ieq(name, "Content-Type")) {
        if (req.content_type)
            bad_req("Expected one Content-Type header");
        req.content_type = val;
    } else if (ieq(name, "Transfer-Encoding") || ieq(name, "Content-Encoding") ||
               ieq(name, "Expect")) {
        bad_req("Unsupported HTTP request encoding or expectation");
    }
}
Request parse_head(Sv hdrs) {
    auto const take = [&] {
        const auto end = hdrs.find("\r\n");
        if (end == Sv::npos)
            bad_req("Expected CRLF in HTTP headers");
        const auto l = hdrs.substr(0, end);
        return hdrs.remove_prefix(end + 2), l;
    };
    const auto line = take();
    const auto sp1 = line.find(' ');
    const auto sp2 = line.rfind(' ');
    const auto meth = line.substr(0, sp1);
    if (sp1 == sp2 || meth.empty() || line.substr(sp2 + 1) != "HTTP/1.1" ||
        !std::all_of(meth.begin(), meth.end(), tok_char))
        bad_req("Expected an HTTP/1.1 request line");
    const auto tgt = line.substr(sp1 + 1, sp2 - sp1 - 1);
    if (tgt.empty() || tgt.front() != '/' ||
        std::any_of(tgt.begin(), tgt.end(), [](unsigned char c) { return c <= 32 || c >= 127; }))
        bad_req("Expected an HTTP origin-form request target");
    const auto q = tgt.find('?');
    Request req(meth, decode_path(tgt.substr(0, q)), Sv{}, q == Sv::npos ? Sv{} : tgt.substr(q + 1),
                Str{}, std::nullopt, std::nullopt);
    while (!hdrs.empty())
        parse_header_line(take(), req);
    if (req.host.empty())
        bad_req("Missing Host header");
    return req;
}
constexpr auto append_num = [](Str& b, Sv field, auto v) {
    char buf[64];
    b.append(field).append(buf, std::to_chars(buf, buf + sizeof(buf), v).ptr);
};
void append_pkgs(Str& b, const SglangTelemetryEpochStatsV1* ep) {
    b += '[';
    for (Sz i = 0; (ep != nullptr) && i < ep->package_count; ++i) {
        if (i != 0)
            b += ',';
        b += R"({"name":)", append_quoted(b, ep->packages[i].name), b += R"(,"version":)",
            append_quoted(b, ep->packages[i].version), b += '}';
    }
    b += ']';
}
void append_win(Str& b, const SglangTelemetryWindowV1& w) {
    append_num(b, R"("requests":)", w.requests), append_num(b, R"(,"errors":)", w.errors),
        append_num(b, R"(,"active_requests":)", w.active_requests),
        append_num(b, R"(,"rejected_requests":)", w.rejected_requests),
        append_num(b, R"(,"duration_seconds":)", w.duration_seconds),
        append_num(b, R"(,"requests_per_second":)", w.requests_per_second),
        append_num(b, R"(,"mean_latency_ms":)", w.mean_latency_ms);
}
Fd make_listener(int port) {
    Fd s(::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0));
    const int one = 1;
    if (s.fd < 0 || ::setsockopt(s.fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one)) < 0)
        sys_err("Create loopback listener");
    sockaddr_in a{};
    a.sin_family = AF_INET, a.sin_port = htons(static_cast<std::uint16_t>(port)),
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::bind(s.fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) < 0 ||
        ::listen(s.fd, kMinBacklog) < 0)
        sys_err("Listen on 127.0.0.1");
    return s;
}
struct Transport {
    Fd listener;
    Fd notify_fd;
    int port;
    Sz max_body;
    decltype(SglangHostV1::report_fatal) report_fatal;
    void* host_ctx;
    const SglangServiceControlV1& service;
    void* service_ctx;
    const SglangTelemetryV1& telemetry;
    void* telemetry_ctx;
    std::uint64_t reg_id = 0;
    bool registered = false;
    std::thread reader;
    mutable std::mutex mu;
    std::condition_variable idle;
    SglangCapabilityV1 endpoint{};
    Sz active = 0;
    bool accepting = false;
    bool reader_alive = false;
    bool fence = false;
    std::atomic<int> cap{kDefaultCap};
    std::atomic<bool> draining{false};
    std::atomic<bool> stopping{false};
    std::atomic<bool> failed{false};
    Transport(int p, const SglangHostV1& h, Sz max_b, SglangCapabilityV1 svc,
              SglangCapabilityV1 tel)
        : listener(make_listener(p)), notify_fd(::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK)), port(p),
          max_body(max_b), report_fatal(h.report_fatal), host_ctx(h.context),
          service(*static_cast<const SglangServiceControlV1*>(svc.api)), service_ctx(svc.context),
          telemetry(*static_cast<const SglangTelemetryV1*>(tel.api)), telemetry_ctx(tel.context) {
        if (notify_fd.fd < 0)
            sys_err("Create HTTP notification");
    }
    void notify() const noexcept {
        const std::uint64_t one = 1;
        while (::write(notify_fd.fd, &one, sizeof(one)) < 0 && errno == EINTR) {
        }
    }
    void consume_notify() {
        std::uint64_t n = 0;
        while (::read(notify_fd.fd, &n, sizeof(n)) < 0 && errno == EINTR) {
        }
        const Lock lk(mu);
        if (std::exchange(fence, false))
            idle.notify_all();
    }
    bool claim(SglangCapabilityV1& ep, SglangServiceReceiptV1& rcpt) {
        SglangErrorV1 err{};
        const Lock lk(mu);
        if (!accepting || (endpoint.api == nullptr) ||
            service.admit(service_ctx, &rcpt, &err) != SGLANG_SERVICE_ADMITTED)
            return false;
        return ep = endpoint, ++active, true;
    }
    void release() {
        const Lock lk(mu);
        if (--active == 0)
            idle.notify_all();
    }
    int open(const SglangCompositionV1& comp, SglangErrorV1* err) {
        SglangCapabilityV1 ep{};
        const int r =
            comp.resolve(comp.context, SGLANG_HTTP_CAPABILITY, SGLANG_HTTP_VERSION, &ep, err);
        if (r != SGLANG_RESOLVE_FOUND && r != SGLANG_RESOLVE_NOT_FOUND)
            return 1;
        const auto* api = http_api(ep);
        if (r == SGLANG_RESOLVE_FOUND && (api == nullptr))
            return fail(err, "Invalid HTTP application capability");
        const int sup = (api != nullptr) && (api->reader_capacity != nullptr)
                            ? api->reader_capacity(ep.context)
                            : 0;
        const int c = sup > 0 ? sup : kDefaultCap;
        {
            const Lock lk(mu);
            if (failed.load())
                return fail(err, "HTTP listener has failed");
            if (const int bl = std::max(c, kMinBacklog);
                bl != std::max(cap.load(), kMinBacklog) && ::listen(listener.fd, bl) < 0)
                return fail(err, "Cannot set HTTP listener backlog");
            endpoint = ep, cap.store(c), accepting = api != nullptr, draining.store(false);
        }
        return notify(), 0;
    }
    void close(bool shutdown) {
        SglangCapabilityV1 ep{};
        {
            const Lock lk(mu);
            accepting = false, draining.store(true), ep = endpoint;
            if (shutdown)
                stopping.store(true);
        }
        notify();
        if (const auto* api = http_api(ep);
            shutdown && (api != nullptr) && (api->shutdown != nullptr))
            api->shutdown(ep.context);
    }
    void quiesce() {
        std::unique_lock lk(mu);
        idle.wait(lk, [&] { return active == 0; });
        fence = true, notify();
        idle.wait(lk, [&] { return !reader_alive || !fence; });
        endpoint = {};
    }
    bool ready() const {
        SglangCapabilityV1 ep{};
        {
            const Lock lk(mu);
            if (failed.load() || !reader_alive || !accepting || (endpoint.api == nullptr))
                return false;
            ep = endpoint;
        }
        const auto* api = http_api(ep);
        return (api != nullptr) && ((api->ready == nullptr) || api->ready(ep.context) != 0);
    }
    void respond(int fd, Sv method, Sz body_sz, Sv path) const {
        SglangServiceStateV1 st{};
        service.state(service_ctx, &st);
        if (path == "/ready") {
            if (st.phase != SGLANG_SERVICE_ACTIVE) {
                Str b = R"({"ready":false,"reason":)";
                append_quoted(b, state_name(st.phase));
                write_http_json(fd, "503 Service Unavailable", b + '}');
                return;
            }
            bool has_ep = false;
            {
                const Lock lk(mu);
                has_ep = endpoint.api != nullptr;
            }
            if (!has_ep) {
                write_http_json(fd, "503 Service Unavailable",
                                R"({"ready":false,"reason":"http_unavailable"})");
                return;
            }
            if (service.ready(service_ctx) == 0)
                write_http_json(fd, "503 Service Unavailable",
                                R"({"ready":false,"reason":"worker_failed"})");
            else
                write_http_json(fd, "200 OK", R"({"ready":true})");
            return;
        }
        if (method != "GET") {
            write_http_json(fd, "405 Method Not Allowed", R"({"detail":"Method Not Allowed"})",
                            method == "HEAD", "\r\nAllow: GET");
            return;
        }
        if (body_sz != 0) {
            write_http_json(fd, "400 Bad Request",
                            R"({"detail":"Expected an empty runtime request"})");
            return;
        }
        SglangTelemetrySnapshotV1 snap{};
        SglangErrorV1 err{};
        if (telemetry.snapshot(telemetry_ctx, &snap, &err) != 0) {
            write_http_json(fd, "503 Service Unavailable", R"({"detail":"Telemetry unavailable"})");
            return;
        }
        const std::unique_ptr<void, decltype(snap.release)> g(snap.context, snap.release);
        const SglangTelemetryEpochStatsV1* act = nullptr;
        for (Sz i = 0; i < snap.epoch_count; ++i)
            if (snap.epochs[i].generation == st.generation)
                act = &snap.epochs[i];
        Str b = R"({"state":)";
        append_quoted(b, state_name(st.phase));
        if (act == nullptr)
            b += R"(,"epoch":null)";
        else
            append_num(b, R"(,"epoch":)", st.generation);
        b += R"(,"plugins":)", append_pkgs(b, act),
            append_num(b, R"(,"active_requests":)", st.active_requests), b += R"(,"epochs":[)";
        for (Sz i = 0; i < snap.epoch_count; ++i) {
            if (i != 0)
                b += ',';
            const auto& ep = snap.epochs[i];
            append_num(b, R"({"epoch":)", ep.generation), b += R"(,"plugins":)",
                append_pkgs(b, &ep), b += ',', append_win(b, ep.total), b += R"(,"steady":{)",
                append_win(b, ep.steady), b += R"(},"update":{)", append_win(b, ep.update),
                b += R"(},"warm":{)", append_win(b, ep.warm), b += "}}";
        }
        write_http_json(fd, "200 OK", b + "]}");
    }
    void serve();
    void run() noexcept {
        try {
            std::cerr << "Listening on http://127.0.0.1:" << port << '\n';
            serve();
        } catch (const std::exception& e) {
            failed.store(true), report_fatal(host_ctx, e.what());
        } catch (...) {
            failed.store(true), report_fatal(host_ctx, "Unknown HTTP listener failure");
        }
        const Lock lk(mu);
        accepting = false, reader_alive = false, idle.notify_all();
    }
};
struct Receipt {
    Transport* owner;
    SglangServiceReceiptV1 svc_rcpt;
    Fd fd;
    std::atomic<unsigned> refs{1};
    std::atomic<int> status{0};
    std::atomic<bool> failed{false};
    Receipt(Transport* o, SglangServiceReceiptV1 sr, Fd&& f)
        : owner(o), svc_rcpt(sr), fd(std::move(f)) {
    }
    ~Receipt() {
        const int st = status.load(std::memory_order_relaxed);
        const bool bad = failed.load(std::memory_order_relaxed) || st < 200 || st >= 400;
        svc_rcpt.record_result(svc_rcpt.context, static_cast<int>(bad)),
            svc_rcpt.release(svc_rcpt.context), owner->release();
    }
    Receipt(const Receipt&) = delete;
    Receipt& operator=(const Receipt&) = delete;
    Receipt(Receipt&&) = delete;
    Receipt& operator=(Receipt&&) = delete;
    static void retain(void* p) noexcept {
        static_cast<Receipt*>(p)->refs.fetch_add(1, std::memory_order_relaxed);
    }
    static void release(void* p) noexcept {
        if (static_cast<Receipt*>(p)->refs.fetch_sub(1, std::memory_order_acq_rel) == 1)
            delete static_cast<Receipt*>(p);
    }
    static void record(void* p, int st, int bad) noexcept {
        auto* r = static_cast<Receipt*>(p);
        if (st >= 200) {
            int exp = 0;
            r->status.compare_exchange_strong(exp, st, std::memory_order_relaxed);
        }
        if (bad != 0 || st >= 400)
            r->failed.store(true, std::memory_order_relaxed);
    }
};
struct Incoming {
    Transport* owner = nullptr;
    SglangCapabilityV1 ep{};
    SglangServiceReceiptV1 svc_rcpt{};
    Fd conn;
    bool ctrl_only;
    std::unique_ptr<Receipt, decltype(&Receipt::release)> rcpt{nullptr, Receipt::release};
    Clock::time_point last_read = Clock::now();
    Clock::time_point deadline = last_read + kIoTimeout;
    Str hdrs;
    std::optional<Request> req;
    Incoming(Fd c, bool ctrl, Transport& t) : conn(std::move(c)), ctrl_only(ctrl) {
        if (!ctrl && t.claim(ep, svc_rcpt))
            owner = &t;
    }
    ~Incoming() {
        release_adm(false);
    }
    Incoming(const Incoming&) = delete;
    Incoming& operator=(const Incoming&) = delete;
    Incoming(Incoming&&) = delete;
    Incoming& operator=(Incoming&&) = delete;
    void release_adm(bool discard) {
        if (auto* t = std::exchange(owner, nullptr)) {
            if (discard)
                svc_rcpt.discard(svc_rcpt.context);
            svc_rcpt.release(svc_rcpt.context), t->release();
        }
    }
    int fd() const noexcept {
        return rcpt ? rcpt->fd.fd : conn.fd;
    }
    Clock::time_point replace_after(bool dr) const noexcept {
        return dr && ((owner != nullptr) || rcpt) ? Clock::time_point::max()
                                                  : last_read + kIdleGrace;
    }
    SglangHttpRequestV1 view(const Request& r) const noexcept {
        return SglangHttpRequestV1(
            sv_view(r.method), sv_view(r.path), sv_view(r.body), sv_view(r.host), sv_view(r.query),
            sv_view(r.content_type.value_or(Sv{})), r.content_length.value_or(0),
            static_cast<int>(r.content_type.has_value()),
            static_cast<int>(r.content_length.has_value()), fd(),
            SglangHttpReceiptV1(rcpt.get(), Receipt::retain, Receipt::release, Receipt::record));
    }
    void prep_rcpt() {
        rcpt.reset(new Receipt(std::exchange(owner, nullptr), svc_rcpt, std::move(conn)));
    }
    void fail_frame(const FramingError& e) {
        if (!req) {
            write_error(fd(), e.status, e.message.c_str(), false);
            return;
        }
        const auto& r = *req;
        if (is_probe(r.method, r.content_length.value_or(0), route_path(r.path))) {
            release_adm(true);
        } else if (owner != nullptr) {
            prep_rcpt();
            if (const auto* api = static_cast<const SglangHttpV1*>(ep.api);
                api->write_framing_error) {
                const auto v = view(r);
                api->write_framing_error(ep.context, &v, e.status, e.message.c_str());
                return;
            }
        }
        write_error(fd(), e.status, e.message.c_str(), r.method == "HEAD");
    }
    bool read_headers(Transport& t) {
        const auto end = hdrs.find("\r\n\r\n");
        if (end == Str::npos) {
            if (hdrs.size() == kMaxHeaders)
                throw FramingError("431 Request Header Fields Too Large",
                                   "HTTP headers exceed 8 KiB");
            return true;
        }
        auto& r = req.emplace(parse_head(Sv(hdrs.data(), end + 2)));
        const auto len = r.content_length.value_or(0);
        if (len > t.max_body) {
            const auto msg = t.max_body == 2 * kMiB
                                 ? Str("Request body exceeds 2 MiB")
                                 : "Request body exceeds " + std::to_string(t.max_body) + " bytes";
            return fail_frame(FramingError("413 Content Too Large", msg)), false;
        }
        if (is_probe(r.method, len, route_path(r.path))) {
            release_adm(true);
        } else {
            if (owner == nullptr)
                return t.service.record_rejection(t.service_ctx),
                       write_error(fd(), "503 Service Unavailable",
                                   ctrl_only ? "HTTP readers are occupied"
                                             : "No HTTP package is ready",
                                   r.method == "HEAD"),
                       false;
            prep_rcpt();
            if (const auto* api = static_cast<const SglangHttpV1*>(ep.api); api->validate_headers) {
                const auto v = view(r);
                if (api->validate_headers(ep.context, &v) == 0)
                    return false;
            }
        }
        return r.body.assign(Sv(hdrs).substr(end + 4, len)), true;
    }
    bool read(short rev, Transport& t) {
        if (deadline <= Clock::now() || has_ev(rev, kTermEvents))
            return false;
        if (!has_ev(rev, POLLIN))
            return true;
        char buf[16 * 1024];
        auto& dst = req ? req->body : hdrs;
        const auto lim = req ? req->content_length.value_or(0) : kMaxHeaders;
        const auto n = ::recv(fd(), buf, std::min(sizeof(buf), lim - dst.size()), 0);
        if (n <= 0)
            return n < 0 && (errno == EAGAIN || errno == EINTR);
        last_read = Clock::now(), dst.append(buf, static_cast<Sz>(n));
        try {
            if (!req && !read_headers(t))
                return false;
        } catch (const FramingError& e) {
            return fail_frame(e), false;
        }
        if (!req || req->body.size() != req->content_length.value_or(0))
            return true;
        if (rcpt) {
            const auto v = view(*req);
            static_cast<const SglangHttpV1*>(ep.api)->dispatch(ep.context, &v);
        } else {
            t.respond(fd(), req->method, req->body.size(), route_path(req->path));
        }
        return false;
    }
};
struct ServeState {
    Sz cap;
    Sz lim;
    bool dr;
};
Clock::time_point build_pfds(const Transport& t, const std::list<Incoming>& inc,
                             std::vector<pollfd>& pfds, ServeState st) {
    const auto now = Clock::now();
    auto dl = Clock::time_point::max();
    short acc_ev = inc.size() < st.lim ? POLLIN : 0;
    pfds.assign({{t.listener.fd, 0, 0}, {t.notify_fd.fd, POLLIN, 0}});
    for (const auto& r : inc) {
        pfds.push_back({r.fd(), POLLIN, 0}), dl = std::min(dl, r.deadline);
        if (inc.size() == st.lim) {
            if (const auto rep = r.replace_after(st.dr); rep <= now)
                acc_ev = POLLIN;
            else
                dl = std::min(dl, rep);
        }
    }
    return pfds.front().events = acc_ev, dl;
}
void accept_one(Transport& t, std::list<Incoming>& inc, ServeState st) {
    auto rep = inc.end();
    if (inc.size() == st.lim) {
        const auto tnow = Clock::now();
        rep = std::find_if(inc.begin(), inc.end(), [&](const Incoming& r) {
            pollfd p{r.fd(), POLLIN, 0};
            return r.replace_after(st.dr) <= tnow && ::poll(&p, 1, 0) == 0;
        });
        if (rep == inc.end())
            return;
    }
    Fd cli(::accept4(t.listener.fd, nullptr, nullptr, SOCK_CLOEXEC | SOCK_NONBLOCK));
    if (cli.fd < 0) {
        if (errno != EINTR && errno != EAGAIN && errno != ECONNABORTED)
            sys_err("Accept connection");
        return;
    }
    const int one = 1;
    if (::setsockopt(cli.fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one)) < 0)
        return;
    if (rep != inc.end())
        inc.erase(rep);
    inc.emplace_back(std::move(cli), inc.size() >= st.cap, t);
}
void Transport::serve() {
    std::list<Incoming> inc;
    std::vector<pollfd> pfds;
    while (!stopping.load()) {
        const auto c = static_cast<Sz>(cap.load());
        const bool dr = draining.load();
        const ServeState st{c, c + static_cast<Sz>(dr), dr};
        const auto dl = build_pfds(*this, inc, pfds, st);
        if (::poll(pfds.data(), pfds.size(), poll_ms(dl)) < 0) {
            if (errno == EINTR)
                continue;
            sys_err("Poll HTTP connections");
        }
        if (has_ev(pfds[0].revents, kTermEvents) || has_ev(pfds[1].revents, kTermEvents))
            throw std::runtime_error("HTTP listener or control descriptor closed unexpectedly");
        if (has_ev(pfds[1].revents, POLLIN)) {
            consume_notify();
            continue;
        }
        Sz idx = 2;
        for (auto it = inc.begin(); it != inc.end();)
            it = it->read(pfds[idx++].revents, *this) ? std::next(it) : inc.erase(it);
        if (has_ev(pfds.front().revents, POLLIN) && inc.size() <= st.lim)
            accept_one(*this, inc, st);
    }
}
constexpr SglangServiceHooksV1 kHooks(
    sizeof(SglangServiceHooksV1),
    [](void* ctx, const SglangCompositionV1* comp, SglangErrorV1* err) noexcept -> int {
        return guard(err, "Unknown HTTP activation failure",
                     [&] { return static_cast<Transport*>(ctx)->open(*comp, err); });
    },
    [](void* ctx, int down) { static_cast<Transport*>(ctx)->close(down != 0); },
    [](void* ctx, SglangErrorV1* err) noexcept -> int {
        return guard(err, "Unknown HTTP quiescence failure",
                     [&] { return static_cast<Transport*>(ctx)->quiesce(), 0; });
    },
    [](void* ctx) -> int { return static_cast<int>(static_cast<Transport*>(ctx)->ready()); });
constexpr SglangDependencyV1 kDeps[]{
    {SGLANG_SERVICE_CONTROL_CAPABILITY, ">=1.0.0 <2.0.0"},
    {SGLANG_TELEMETRY_CAPABILITY, ">=1.0.0 <2.0.0"},
};
struct HttpArgs {
    int port = kDefaultPort;
    Sz max_b = kDefaultMaxBody;
};
HttpArgs parse_http_args(const SglangPluginArgsV1& args) {
    HttpArgs out;
    constexpr Sv pfx = "--http-max-body-bytes=";
    for (int i = 0; i < args.argc; ++i) {
        const Sv opt(args.argv[i]);
        if (opt == "--port") {
            if (++i == args.argc)
                throw std::invalid_argument("Missing value for --port");
            const Sv v(args.argv[i]);
            const auto r = std::from_chars(v.data(), v.data() + v.size(), out.port);
            if (r.ec != std::errc{} || r.ptr != v.data() + v.size() || out.port < 1 ||
                out.port > 65535)
                throw std::invalid_argument("Expected a TCP port in [1, 65535]");
        } else if (opt.starts_with(pfx)) {
            const auto v = opt.substr(pfx.size());
            const auto r = std::from_chars(v.data(), v.data() + v.size(), out.max_b);
            if (r.ec != std::errc{} || r.ptr != v.data() + v.size() || out.max_b == 0 ||
                out.max_b > kMaxConfigBody)
                throw std::invalid_argument("Expected --http-max-body-bytes in [1, 67108864]");
        }
    }
    return out;
}
int start_plugin(const SglangHostV1* host, const SglangPluginArgsV1* args, void** inst,
                 SglangErrorV1* err) noexcept {
    return *inst = nullptr, guard(err, "Unknown HTTP transport startup failure", [&] {
        if (host->struct_size < sizeof(*host) || !host->report_fatal)
            return fail(err, "HTTP transport requires the host fatal notification callback");
        SglangCapabilityV1 svc{};
        SglangCapabilityV1 tel{};
        if (host->resolve(host->context, SGLANG_SERVICE_CONTROL_CAPABILITY, &svc, err) != 0 ||
            host->resolve(host->context, SGLANG_TELEMETRY_CAPABILITY, &tel, err) != 0)
            return 1;
        const auto* sa = static_cast<const SglangServiceControlV1*>(svc.api);
        const auto* ta = static_cast<const SglangTelemetryV1*>(tel.api);
        if (!sa || sa->struct_size < sizeof(*sa) || !sa->admit || !sa->ready || !sa->add_hooks ||
            !sa->remove_hooks || !sa->state || !sa->record_rejection || !ta ||
            ta->struct_size < sizeof(*ta) || !ta->snapshot)
            return fail(err, "Invalid HTTP transport dependency table");
        const auto [port, max_b] = parse_http_args(*args);
        auto t = std::make_unique<Transport>(port, *host, max_b, svc, tel);
        t->reader_alive = true, t->reader = std::thread(&Transport::run, t.get());
        if (t->service.add_hooks(t->service_ctx, &kHooks, t.get(), &t->reg_id, err) != 0) {
            t->stopping.store(true), t->notify();
            if (t->reader.joinable())
                t->reader.join();
            return 1;
        }
        return t->registered = true, *inst = t.release(), 0;
    });
}
int stop_plugin(void* inst, SglangErrorV1* err) noexcept {
    return guard(err, "Unknown HTTP transport shutdown failure", [&] {
        auto* t = static_cast<Transport*>(inst);
        if (!t)
            return 0;
        t->close(false), t->quiesce();
        if (t->registered) {
            if (t->service.remove_hooks(t->service_ctx, t->reg_id, err) != 0)
                return 1;
            t->registered = false;
        }
        t->stopping.store(true), t->notify();
        if (t->reader.joinable())
            t->reader.join();
        return delete t, 0;
    });
}
constexpr SglangPluginV1 kPlugin(SGLANG_PLUGIN_ABI_V1, sizeof(SglangPluginV1), "http-transport",
                                 "1.0.0", nullptr, 0, kDeps, 2, start_plugin, stop_plugin, nullptr,
                                 nullptr, "  --port PORT  Listen on 127.0.0.1 (default 17384).\n");
}
extern "C" const SglangPluginV1* sglang_plugin_v1() {
    return &kPlugin;
}
