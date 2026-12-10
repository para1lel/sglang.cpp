#include "sglang/serving_http/http_transport.h"
#include "sglang/json.h"
#include "sglang/serving_http/service_control.h"
#include "sglang/serving_http/telemetry.h"
#include "sglang/utf8.h"
#include <algorithm>
#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <condition_variable>
#include <cstring>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sstream>
#include <stdexcept>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

namespace sglang::serving_http {
namespace {

using Str = std::string;
using Sv = std::string_view;

constexpr Sv kJson = "application/json";
constexpr std::size_t kMaxHdr = 65536;
constexpr std::size_t kMaxConns = 512;
constexpr int kHdrMs = 5000;
constexpr int kBodyMs = 10000;

struct ParsedHttpReq {
    Str method;
    Str path;
    Str query;
    Str host;
    Str body;
    Str err;
    std::optional<Str> content_type;
    std::optional<std::size_t> content_length;
    bool hdr_large = false;
    bool bad_hdr = false;
    bool body_large = false;
};

enum class ReadSt { ok, eof, timeout, bad };

bool low_eq(Sv a, Sv b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](char x, char y) {
               return std::tolower(static_cast<unsigned char>(x)) ==
                      std::tolower(static_cast<unsigned char>(y));
           });
}

bool tok_char(char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
           Sv("!#$%&'*+-.^_`|~").contains(c);
}

Sv trim_ows(Sv v) {
    while (!v.empty() && (v.front() == ' ' || v.front() == '\t'))
        v.remove_prefix(1);
    while (!v.empty() && (v.back() == ' ' || v.back() == '\t'))
        v.remove_suffix(1);
    return v;
}

template <typename T> bool parse_num(Sv t, T& o, T lo, T hi) {
    T v{};
    const auto r = std::from_chars(t.begin(), t.end(), v);
    if (r.ec != std::errc{} || r.ptr != t.end() || v < lo || v > hi)
        return false;
    o = v;
    return true;
}

std::int64_t now_ms() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (static_cast<std::int64_t>(ts.tv_sec) * 1000) + (ts.tv_nsec / 1000000);
}

Str decode_path(Sv s) {
    Str out;
    out.reserve(s.size());
    for (std::size_t i = 0; i < s.size();) {
        unsigned b = 0;
        if (s[i] == '%' && i + 3 <= s.size() &&
            std::from_chars(s.data() + i + 1, s.data() + i + 3, b, 16).ptr == s.data() + i + 3) {
            out += static_cast<char>(b);
            i += 3;
        } else {
            out += s[i++];
        }
    }
    return valid_utf8(out) ? out : repair_utf8(out);
}

int bind_listen(int port) {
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
    if (bind(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0 ||
        listen(fd, 512) != 0) {
        const int err = errno;
        close(fd);
        throw std::runtime_error("Failed to bind 127.0.0.1:" + std::to_string(port) + ": " +
                                 std::strerror(err));
    }
    return fd;
}

ReadSt read_more(int fd, Str& buf, std::size_t cap, const std::atomic<bool>& stop,
                 std::int64_t dl) {
    char tmp[8192];
    while (!stop.load()) {
        const auto n = recv(fd, tmp, std::min(sizeof(tmp), cap - buf.size()), 0);
        if (n > 0) {
            buf.append(tmp, static_cast<std::size_t>(n));
            return ReadSt::ok;
        }
        if (n == 0)
            return ReadSt::eof;
        if (errno == EINTR)
            continue;
        if (errno != EAGAIN && errno != EWOULDBLOCK)
            return ReadSt::bad;
        const auto rem = dl - now_ms();
        if (rem <= 0)
            return ReadSt::timeout;
        pollfd p{fd, POLLIN, 0};
        if (poll(&p, 1, static_cast<int>(std::min<std::int64_t>(rem, 100))) < 0 && errno != EINTR)
            return ReadSt::bad;
    }
    return ReadSt::eof;
}

bool set_bad_hdr(ParsedHttpReq& r, Sv m) {
    r.bad_hdr = true;
    r.err = Str(m);
    return false;
}

bool apply_hdr(Sv h, ParsedHttpReq& r) {
    const auto col = h.find(':');
    const Sv k = h.substr(0, col);
    if (col == Sv::npos || k.empty() || !std::all_of(k.begin(), k.end(), tok_char))
        return set_bad_hdr(r, "Invalid HTTP header");
    const Sv v = trim_ows(h.substr(col + 1));
    if (std::any_of(v.begin(), v.end(),
                    [](unsigned char c) { return (c < 32 && c != '\t') || c == 127; }))
        return set_bad_hdr(r, "Invalid HTTP header value");
    if (low_eq(k, "host")) {
        if (!r.host.empty() || v.empty())
            return set_bad_hdr(r, "Expected one nonempty Host header");
        r.host = Str(v);
    } else if (low_eq(k, "content-length")) {
        std::size_t n = 0;
        if (r.content_length || v.empty() || !parse_num(v, n, std::size_t{0}, std::size_t{1} << 30))
            return set_bad_hdr(r, "Invalid Content-Length");
        r.content_length = n;
    } else if (low_eq(k, "content-type")) {
        if (r.content_type)
            return set_bad_hdr(r, "Expected one Content-Type header");
        r.content_type = Str(v);
    } else if (low_eq(k, "transfer-encoding") || low_eq(k, "content-encoding") ||
               low_eq(k, "expect")) {
        return set_bad_hdr(r, "Unsupported HTTP request encoding or expectation");
    }
    return true;
}

bool parse_hdrs(Sv blk, ParsedHttpReq& r) {
    const auto rl = blk.find("\r\n");
    const Sv line = rl == Sv::npos ? blk : blk.substr(0, rl);
    const auto s1 = line.find(' ');
    const auto s2 = line.rfind(' ');
    const Sv meth = line.substr(0, s1);
    if (s1 == s2 || meth.empty() || line.substr(s2 + 1) != "HTTP/1.1" ||
        !std::all_of(meth.begin(), meth.end(), tok_char))
        return set_bad_hdr(r, "Expected an HTTP/1.1 request line");
    const Sv tgt = line.substr(s1 + 1, s2 - s1 - 1);
    if (tgt.empty() || tgt.front() != '/' ||
        std::any_of(tgt.begin(), tgt.end(), [](unsigned char c) { return c <= 32 || c >= 127; }))
        return set_bad_hdr(r, "Expected an HTTP origin-form request target");
    const auto q = tgt.find('?');
    r.method = Str(meth);
    r.path = decode_path(tgt.substr(0, q));
    if (q != Sv::npos)
        r.query = Str(tgt.substr(q + 1));
    for (std::size_t p = rl == Sv::npos ? blk.size() : rl + 2; p < blk.size();) {
        const auto nl = std::min(blk.find("\r\n", p), blk.size());
        const Sv h = blk.substr(p, nl - p);
        p = nl + 2;
        if (!h.empty() && !apply_hdr(h, r))
            return false;
    }
    return !r.host.empty() || set_bad_hdr(r, "Missing Host header");
}

ReadSt read_req(int fd, ParsedHttpReq& r, std::size_t max_body, const std::atomic<bool>& stop) {
    Str buf;
    const auto hdl = now_ms() + kHdrMs;
    auto hend = buf.find("\r\n\r\n");
    while (hend == Str::npos) {
        if (buf.size() >= kMaxHdr) {
            r.hdr_large = true;
            return ReadSt::ok;
        }
        if (const auto st = read_more(fd, buf, kMaxHdr, stop, hdl); st != ReadSt::ok)
            return st;
        hend = buf.find("\r\n\r\n");
    }
    if (!parse_hdrs(Sv(buf).substr(0, hend), r) || !r.content_length)
        return ReadSt::ok;
    const std::size_t clen = *r.content_length;
    if (clen > max_body) {
        r.body_large = true;
        return ReadSt::ok;
    }
    const std::size_t off = hend + 4;
    const auto bdl = now_ms() + kBodyMs;
    while (buf.size() - off < clen) {
        if (const auto st = read_more(fd, buf, off + clen, stop, bdl); st != ReadSt::ok)
            return st;
    }
    r.body.assign(buf, off, clen);
    return ReadSt::ok;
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

Str runtime_json(const SglangHostV2* host, const ServiceControl& svc, Telemetry& tel) {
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
      << ",\"epochs\":[";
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
        int fd = -1;
        std::uint64_t id = 0;
    };
    struct ConnEntry {
        std::uint64_t id = 0;
        std::thread th;
        bool done = false;
    };
    int port = 17384;
    std::size_t max_body = std::size_t{2} * 1024U * 1024U;
    const SglangHostV2* host = nullptr;
    ServiceControl* svc = nullptr;
    Telemetry* tel = nullptr;
    HttpApp* app = nullptr;
    int lfd = -1;
    int wake_fd = -1;
    std::atomic<bool> stop_{false};
    std::mutex mu;
    std::condition_variable cv;
    std::size_t active_conns = 0;
    std::uint64_t next_conn_id = 1;
    std::vector<ConnEntry> conn_threads;
    std::thread accept_th;

    Impl(const SglangHostV2* h, int p, ServiceControl& s, std::size_t mb, Telemetry& t, HttpApp* a)
        : port(p), max_body(mb), host(h), svc(&s), tel(&t), app(a) {
    }

    void reply(int fd, Sv st, Sv body, Sv extra = "", bool head = false) const {
        write_http(fd, st, kJson, body, extra, true, head, &stop_);
    }

    void start() {
        lfd = bind_listen(port);
        wake_fd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        if (wake_fd < 0) {
            close(lfd);
            lfd = -1;
            throw std::runtime_error("eventfd failed");
        }
        accept_th = std::thread([this] { accept_loop(); });
    }

    void reap_done() {
        std::vector<std::thread> finished;
        {
            const std::scoped_lock lk(mu);
            std::size_t keep = 0;
            for (std::size_t i = 0; i < conn_threads.size(); ++i) {
                if (conn_threads[i].done) {
                    finished.push_back(std::move(conn_threads[i].th));
                } else {
                    if (keep != i)
                        conn_threads[keep] = std::move(conn_threads[i]);
                    ++keep;
                }
            }
            conn_threads.resize(keep);
        }
        for (auto& t : finished)
            if (t.joinable())
                t.join();
    }

    void stop() noexcept {
        stop_.store(true);
        if (wake_fd >= 0) {
            constexpr std::uint64_t kOne = 1;
            const auto ignored = write(wake_fd, &kOne, sizeof(kOne));
            (void)ignored;
        }
        if (accept_th.joinable())
            accept_th.join();
        if (lfd >= 0) {
            close(lfd);
            lfd = -1;
        }
        if (wake_fd >= 0) {
            close(wake_fd);
            wake_fd = -1;
        }
        std::vector<ConnEntry> remaining;
        {
            const std::scoped_lock lk(mu);
            remaining = std::move(conn_threads);
            conn_threads.clear();
        }
        for (auto& e : remaining)
            if (e.th.joinable())
                e.th.join();
    }

    void accept_loop() {
        while (!stop_.load()) {
            reap_done();
            pollfd pfds[2] = {{lfd, POLLIN, 0}, {wake_fd, POLLIN, 0}};
            if (poll(pfds, 2, 100) <= 0 ||
                (static_cast<unsigned>(pfds[0].revents) & static_cast<unsigned>(POLLIN)) == 0U)
                continue;
            for (int cfd = accept4(lfd, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC); cfd >= 0;
                 cfd = accept4(lfd, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC)) {
                reap_done();
                bool ok = false;
                {
                    const std::scoped_lock lk(mu);
                    if (active_conns < kMaxConns) {
                        const auto cid = next_conn_id++;
                        conn_threads.push_back({
                            cid,
                            std::thread([this, cfd, cid] { handle_conn({cfd, cid}); }),
                            false,
                        });
                        ++active_conns;
                        ok = true;
                    }
                }
                if (!ok) {
                    svc->record_rejection();
                    reply(cfd, "503 Service Unavailable", R"({"error":"Too many connections"})");
                    close(cfd);
                    continue;
                }
            }
        }
    }

    void handle_reload(int fd, const ParsedHttpReq& r) const {
        if (r.method != "POST") {
            reply(fd, "405 Method Not Allowed", R"({"detail":"Method Not Allowed"})",
                  "Allow: POST\r\n", r.method == "HEAD");
            return;
        }
        if (host == nullptr || host->control == nullptr) {
            reply(fd, "500 Internal Server Error", json_error_body("Host control unavailable"));
            return;
        }
        Str payload = R"({"async":true})";
        if (!r.body.empty()) {
            try {
                const auto root = json::parse(r.body);
                const auto* obj = root.object();
                if (obj == nullptr) {
                    reply(fd, "400 Bad Request", json_error_body("Expected a JSON object"));
                    return;
                }
                if (const auto* mf = json::get(*obj, "manifest"); mf != nullptr && !mf->is_null()) {
                    const auto ms = mf->string();
                    if (!ms) {
                        reply(fd, "400 Bad Request", json_error_body("manifest must be a string"));
                        return;
                    }
                    payload = R"({"manifest":)";
                    json::append_quoted(payload, *ms);
                    payload += R"(,"async":true})";
                }
            } catch (const json::ParseError&) {
                reply(fd, "400 Bad Request", json_error_body("Invalid JSON request body"));
                return;
            }
        }
        Str resp;
        SglangErrorV1 err{};
        const int rc = host->control(host->ctx, "reload", {payload.data(), payload.size()},
                                     sink_append, &resp, &err);
        if (rc == SGLANG_CONTROL_OK) {
            reply(fd, "202 Accepted", R"({"accepted":true})");
        } else {
            reply(fd, control_http_status(rc),
                  json_error_body(err.message[0] != '\0' ? err.message : "Reload failed"));
        }
    }

    void handle_plug(int fd, const ParsedHttpReq& r) const {
        if (r.method != "POST") {
            reply(fd, "405 Method Not Allowed", R"({"detail":"Method Not Allowed"})",
                  "Allow: POST\r\n", r.method == "HEAD");
            return;
        }
        if (host == nullptr || host->control == nullptr) {
            reply(fd, "500 Internal Server Error", json_error_body("Host control unavailable"));
            return;
        }
        try {
            const auto root = json::parse(r.body);
            const auto* obj = root.object();
            const auto mp = obj != nullptr ? json::get_string(*obj, "path") : std::nullopt;
            if (obj == nullptr || !mp || mp->empty()) {
                reply(fd, "400 Bad Request", json_error_body("Missing plugin path"));
                return;
            }
        } catch (const json::ParseError&) {
            reply(fd, "400 Bad Request", json_error_body("Invalid JSON request body"));
            return;
        }
        Str resp;
        SglangErrorV1 err{};
        const int rc = host->control(host->ctx, "plug", {r.body.data(), r.body.size()}, sink_append,
                                     &resp, &err);
        if (rc == SGLANG_CONTROL_OK) {
            reply(fd, "200 OK", resp.empty() ? Sv("{}") : Sv(resp));
        } else {
            reply(fd, control_http_status(rc),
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

    void handle_unplug(int fd, const ParsedHttpReq& r) const {
        if (r.method != "POST") {
            reply(fd, "405 Method Not Allowed", R"({"detail":"Method Not Allowed"})",
                  "Allow: POST\r\n", r.method == "HEAD");
            return;
        }
        if (host == nullptr || host->control == nullptr) {
            reply(fd, "500 Internal Server Error", json_error_body("Host control unavailable"));
            return;
        }
        UnplugRequest req{};
        Str parse_err;
        if (!parse_unplug_body(r.body, req, parse_err)) {
            reply(fd, "400 Bad Request", json_error_body(parse_err));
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
            reply(fd, control_http_status(rc),
                  json_error_body(err.message[0] != '\0' ? err.message : "Unplug failed"));
            return;
        }
        if (async_op)
            reply(fd, "202 Accepted", R"({"accepted":true})");
        else
            reply(fd, "200 OK", resp.empty() ? Sv("{}") : Sv(resp));
    }

    void handle_ctrl(int fd, const ParsedHttpReq& r) const {
        if (r.path == "/ready") {
            if (r.method != "GET") {
                reply(fd, "405 Method Not Allowed", R"({"detail":"Method Not Allowed"})",
                      "Allow: GET\r\n", r.method == "HEAD");
                return;
            }
            if (!r.body.empty()) {
                reply(fd, "400 Bad Request", R"({"detail":"Expected an empty ready request"})");
                return;
            }
            const auto st = svc->state();
            if (st.phase != ServicePhase::active) {
                const auto* ph = phase_name(st.phase);
                reply(fd, "503 Service Unavailable",
                      Str(R"({"ready":false,"state":")") + ph + R"(","reason":")" + ph + "\"}");
            } else if (app != nullptr && !app->ready()) {
                reply(fd, "503 Service Unavailable",
                      R"({"ready":false,"state":"active","reason":"worker_failed"})");
            } else {
                reply(fd, "200 OK", R"({"ready":true})");
            }
            return;
        }
        if (r.path == "/health") {
            if (r.method != "GET") {
                reply(fd, "405 Method Not Allowed", R"({"detail":"Method Not Allowed"})",
                      "Allow: GET\r\n", r.method == "HEAD");
            } else if (!r.body.empty()) {
                reply(fd, "400 Bad Request", R"({"detail":"Expected an empty health request"})");
            } else if (app != nullptr) {
                reply(fd, "200 OK", app->health_json());
            } else {
                reply(fd, "200 OK", R"({"status":"ok"})");
            }
            return;
        }
        if (r.path == "/_runtime/reload") {
            handle_reload(fd, r);
            return;
        }
        if (r.path == "/_runtime/plug") {
            handle_plug(fd, r);
            return;
        }
        if (r.path == "/_runtime/unplug") {
            handle_unplug(fd, r);
            return;
        }
        if (r.method != "GET")
            reply(fd, "405 Method Not Allowed", R"({"detail":"Method Not Allowed"})",
                  "Allow: GET\r\n", r.method == "HEAD");
        else if (!r.body.empty())
            reply(fd, "400 Bad Request", R"({"detail":"Expected an empty runtime request"})");
        else
            reply(fd, "200 OK", runtime_json(host, *svc, *tel));
    }

    void dispatch(int& fd, const ParsedHttpReq& r) const {
        if (!r.hdr_large && !r.bad_hdr && !r.body_large && is_control_path(r.path)) {
            handle_ctrl(fd, r);
            return;
        }
        std::uint64_t admitted_ns = 0;
        if (!svc->admit(admitted_ns)) {
            svc->record_rejection();
            const bool draining = svc->state().phase == ServicePhase::draining;
            reply(fd, "503 Service Unavailable",
                  draining ? R"({"error":"Service draining"})"
                           : R"({"error":"Service unavailable"})");
            return;
        }
        if (app == nullptr) {
            svc->complete(admitted_ns, false, false);
            reply(fd, "404 Not Found", R"({"error":"Not found"})");
            return;
        }
        const auto rec = std::make_shared<HttpReceipt>();
        rec->fd = fd;
        fd = -1;
        rec->done = [s = this->svc, admitted_ns](int st, bool fail, bool disc) {
            s->complete(admitted_ns, fail || st >= 500, disc);
        };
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
    }

    void handle_conn(ConnJob job) {
        ParsedHttpReq r;
        const auto st = read_req(job.fd, r, max_body, stop_);
        if (st == ReadSt::timeout) {
            reply(job.fd, "408 Request Timeout", R"({"error":"Request timeout"})");
        } else if (st == ReadSt::ok) {
            if (app == nullptr && (r.hdr_large || r.bad_hdr || r.body_large))
                reply(job.fd, frame_status(r), R"({"error":"Bad request"})");
            else
                dispatch(job.fd, r);
        }
        if (job.fd >= 0)
            close(job.fd);
        const std::scoped_lock lk(mu);
        for (auto& e : conn_threads)
            if (e.id == job.id) {
                e.done = true;
                break;
            }
        if (--active_conns == 0)
            cv.notify_all();
    }
};

HttpApp::HttpApp() = default;
HttpApp::~HttpApp() = default;
HttpReceipt::HttpReceipt() = default;

HttpReceipt::~HttpReceipt() noexcept {
    if (!finished)
        complete(500, true, false);
    if (fd >= 0)
        close(fd);
}

void HttpReceipt::complete(int status, bool failed, bool discard) noexcept {
    if (finished)
        return;
    finished = true;
    if (done)
        done(status, failed, discard);
}

bool send_all(int fd, Sv data, const std::atomic<bool>* stop) {
    std::size_t sent = 0;
    while (sent < data.size()) {
        if (stop != nullptr && stop->load())
            return false;
        const auto n = send(fd, data.data() + sent, data.size() - sent, MSG_NOSIGNAL);
        if (n > 0) {
            sent += static_cast<std::size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR)
            continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            pollfd p{fd, POLLOUT, 0};
            if (poll(&p, 1, 100) < 0 && errno != EINTR)
                return false;
            continue;
        }
        return false;
    }
    return true;
}

bool write_http(int fd, Sv status, Sv ctype, Sv body, Sv extra, bool close_conn, bool head,
                const std::atomic<bool>* stop) {
    Str out;
    out.reserve(128 + extra.size() + (head ? 0 : body.size()));
    out.append("HTTP/1.1 ")
        .append(status)
        .append("\r\nContent-Type: ")
        .append(ctype)
        .append("\r\nContent-Length: ")
        .append(std::to_string(body.size()))
        .append("\r\nConnection: ")
        .append(close_conn ? "close" : "keep-alive")
        .append("\r\n")
        .append(extra)
        .append("\r\n");
    if (!head)
        out.append(body);
    return send_all(fd, out, stop);
}

HttpTransport::HttpTransport(int port, std::size_t max_body_bytes, const SglangHostV2* host,
                             ServiceControl& svc, Telemetry& tel, HttpApp* app)
    : impl_(std::make_unique<Impl>(host, port, svc, max_body_bytes, tel, app)) {
}

HttpTransport::~HttpTransport() {
    if (impl_)
        impl_->stop();
}

void HttpTransport::start() {
    impl_->start();
}

void HttpTransport::stop() noexcept {
    if (impl_)
        impl_->stop();
}

}
