#include "sglang/http_transport.h"
#include "sglang/json.h"
#include "sglang/service_control.h"
#include "sglang/telemetry.h"
#include "sglang/utf8.h"
#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <charconv>
#include <condition_variable>
#include <csignal>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <poll.h>
#include <sstream>
#include <stdexcept>
#include <sys/eventfd.h>
#include <sys/signalfd.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
namespace sglang::http {
namespace {
using Str = std::string;
using Sv = std::string_view;
using server::ServiceControl;
using server::ServicePhase;
using server::Telemetry;
using server::TelemetrySnapshot;
constexpr Sv kJson = "application/json";
constexpr std::size_t kMaxHdr = 65536;
constexpr std::size_t kMaxConns = 128;
constexpr int kHdrMs = 5000;
constexpr int kBodyMs = 10000;
struct Req {
    Str method, path, query, host, body, err;
    std::optional<Str> content_type;
    std::optional<std::size_t> content_length;
    bool hdr_large = false, bad_hdr = false, body_large = false;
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
Sv trim(Sv v) {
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
    return o = v, true;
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
            std::from_chars(s.data() + i + 1, s.data() + i + 3, b, 16).ptr == s.data() + i + 3)
            out += static_cast<char>(b), i += 3;
        else
            out += s[i++];
    }
    return valid_utf8(out) ? out : repair_utf8(out);
}
struct Cli {
    int port = 17384;
    std::size_t max_body = 67108864;
    Str manifest;
    bool help = false;
    std::vector<Str> passthrough;
};
bool take_opt(int argc, const char* const* argv, int& i, Sv flag, Sv& val) {
    const Sv a = argv[i];
    if (a == flag) {
        if (i + 1 >= argc)
            throw std::invalid_argument("Missing value for " + Str(flag));
        return val = argv[++i], true;
    }
    if (a.size() > flag.size() + 1 && a.starts_with(flag) && a[flag.size()] == '=')
        return val = a.substr(flag.size() + 1), true;
    return false;
}
Cli parse_cli(int argc, const char* const* argv) {
    Cli c;
    c.passthrough.emplace_back(argc > 0 && argv[0] != nullptr ? argv[0] : "sglang-server");
    for (int i = 1; i < argc; ++i) {
        Sv v;
        const Sv a = argv[i];
        if (a == "--help" || a == "-h") {
            c.help = true;
        } else if (take_opt(argc, argv, i, "--plugin-manifest", v)) {
            c.manifest = Str(v);
        } else if (take_opt(argc, argv, i, "--port", v)) {
            if (!parse_num<int>(v, c.port, 1, 65535))
                throw std::invalid_argument("Expected --port in 1..65535");
            c.passthrough.emplace_back("--port"), c.passthrough.emplace_back(v);
        } else if (take_opt(argc, argv, i, "--http-max-body-bytes", v)) {
            if (!parse_num<std::size_t>(v, c.max_body, 1, 67108864))
                throw std::invalid_argument("Expected --http-max-body-bytes in [1, 67108864]");
            c.passthrough.emplace_back("--http-max-body-bytes=" + Str(v));
        } else {
            c.passthrough.emplace_back(a);
        }
    }
    return c;
}
int bind_listen(int port) {
    const int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
    if (fd < 0)
        throw std::runtime_error("Create loopback listener: " + Str(std::strerror(errno)));
    constexpr int kOne = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &kOne, sizeof(kOne));
    sockaddr_in addr{};
    addr.sin_family = AF_INET, addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK),
    addr.sin_port = htons(static_cast<std::uint16_t>(port));
    if (bind(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0 ||
        listen(fd, 128) != 0) {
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
        if (n > 0)
            return buf.append(tmp, static_cast<std::size_t>(n)), ReadSt::ok;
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
bool bad_hdr(Req& r, Sv m) {
    return r.bad_hdr = true, r.err = Str(m), false;
}
bool apply_hdr(Sv h, Req& r) {
    const auto col = h.find(':');
    const Sv k = h.substr(0, col);
    if (col == Sv::npos || k.empty() || !std::all_of(k.begin(), k.end(), tok_char))
        return bad_hdr(r, "Invalid HTTP header");
    const Sv v = trim(h.substr(col + 1));
    if (std::any_of(v.begin(), v.end(),
                    [](unsigned char c) { return (c < 32 && c != '\t') || c == 127; }))
        return bad_hdr(r, "Invalid HTTP header value");
    if (low_eq(k, "host")) {
        if (!r.host.empty() || v.empty())
            return bad_hdr(r, "Expected one nonempty Host header");
        r.host = Str(v);
    } else if (low_eq(k, "content-length")) {
        std::size_t n = 0;
        if (r.content_length || v.empty() || !parse_num(v, n, std::size_t{0}, std::size_t{1} << 30))
            return bad_hdr(r, "Invalid Content-Length");
        r.content_length = n;
    } else if (low_eq(k, "content-type")) {
        if (r.content_type)
            return bad_hdr(r, "Expected one Content-Type header");
        r.content_type = Str(v);
    } else if (low_eq(k, "transfer-encoding") || low_eq(k, "content-encoding") ||
               low_eq(k, "expect")) {
        return bad_hdr(r, "Unsupported HTTP request encoding or expectation");
    }
    return true;
}
bool parse_hdrs(Sv blk, Req& r) {
    const auto rl = blk.find("\r\n");
    const Sv line = rl == Sv::npos ? blk : blk.substr(0, rl);
    const auto s1 = line.find(' ');
    const auto s2 = line.rfind(' ');
    const Sv meth = line.substr(0, s1);
    if (s1 == s2 || meth.empty() || line.substr(s2 + 1) != "HTTP/1.1" ||
        !std::all_of(meth.begin(), meth.end(), tok_char))
        return bad_hdr(r, "Expected an HTTP/1.1 request line");
    const Sv tgt = line.substr(s1 + 1, s2 - s1 - 1);
    if (tgt.empty() || tgt.front() != '/' ||
        std::any_of(tgt.begin(), tgt.end(), [](unsigned char c) { return c <= 32 || c >= 127; }))
        return bad_hdr(r, "Expected an HTTP origin-form request target");
    const auto q = tgt.find('?');
    r.method = Str(meth), r.path = decode_path(tgt.substr(0, q));
    if (q != Sv::npos)
        r.query = Str(tgt.substr(q + 1));
    for (std::size_t p = rl == Sv::npos ? blk.size() : rl + 2; p < blk.size();) {
        const auto nl = std::min(blk.find("\r\n", p), blk.size());
        const Sv h = blk.substr(p, nl - p);
        p = nl + 2;
        if (!h.empty() && !apply_hdr(h, r))
            return false;
    }
    return !r.host.empty() || bad_hdr(r, "Missing Host header");
}
ReadSt read_req(int fd, Req& r, std::size_t max_body, const std::atomic<bool>& stop) {
    Str buf;
    const auto hdl = now_ms() + kHdrMs;
    auto hend = buf.find("\r\n\r\n");
    while (hend == Str::npos) {
        if (buf.size() >= kMaxHdr)
            return r.hdr_large = true, ReadSt::ok;
        if (const auto st = read_more(fd, buf, kMaxHdr, stop, hdl); st != ReadSt::ok)
            return st;
        hend = buf.find("\r\n\r\n");
    }
    if (!parse_hdrs(Sv(buf).substr(0, hend), r) || !r.content_length)
        return ReadSt::ok;
    const std::size_t clen = *r.content_length;
    if (clen > max_body)
        return r.body_large = true, ReadSt::ok;
    const std::size_t off = hend + 4;
    const auto bdl = now_ms() + kBodyMs;
    while (buf.size() - off < clen)
        if (const auto st = read_more(fd, buf, off + clen, stop, bdl); st != ReadSt::ok)
            return st;
    return r.body.assign(buf, off, clen), ReadSt::ok;
}
const char* phase_name(ServicePhase p) {
    if (p == ServicePhase::active)
        return "active";
    return p == ServicePhase::draining ? "draining" : "offline";
}
void write_win(std::ostringstream& o, const TelemetrySnapshot& sn, bool zero = false) {
    o << "\"requests\":" << (zero ? 0 : sn.requests) << ",\"errors\":" << (zero ? 0 : sn.errors)
      << ",\"active_requests\":" << (zero ? 0 : sn.active)
      << ",\"rejected_requests\":" << (zero ? 0 : sn.rejected)
      << ",\"duration_seconds\":" << (zero ? 0.0 : sn.duration_s)
      << ",\"requests_per_second\":" << (zero ? 0.0 : sn.rps)
      << ",\"mean_latency_ms\":" << (zero ? 0.0 : sn.mean_ms);
}
Str runtime_json(const ServiceControl& svc, const Telemetry& tel) {
    const auto st = svc.state();
    const auto sn = tel.snapshot();
    Str plugs = "[";
    for (std::size_t i = 0; i < sn.plugins.size(); ++i) {
        plugs += i != 0 ? ",{\"name\":" : "{\"name\":";
        json::append_quoted(plugs, sn.plugins[i].first), plugs += R"(,"version":)",
            json::append_quoted(plugs, sn.plugins[i].second), plugs += '}';
    }
    plugs += ']';
    std::ostringstream o;
    o << std::fixed << std::setprecision(3) << R"({"state":")" << phase_name(st.phase)
      << R"(","epoch":)";
    if (st.generation == 0)
        o << "null";
    else
        o << st.generation;
    o << ",\"plugins\":" << plugs << ",\"active_requests\":" << st.active_requests
      << ",\"epochs\":[";
    if (sn.generation != 0) {
        o << "{\"epoch\":" << sn.generation << ",\"plugins\":" << plugs << ",";
        write_win(o, sn), o << ",\"steady\":{", write_win(o, sn), o << "},\"update\":{",
            write_win(o, sn, true), o << "},\"warm\":{", write_win(o, sn, true), o << "}}";
    }
    return o << "]}", o.str();
}
Sv frame_status(const Req& r) {
    if (r.hdr_large)
        return "431 Request Header Fields Too Large";
    return r.body_large ? "413 Payload Too Large" : "400 Bad Request";
}
struct Transport {
    int port;
    std::size_t max_body;
    ServiceControl* svc;
    Telemetry* tel;
    HttpApp* app;
    int lfd = -1, wake_fd = -1;
    std::atomic<bool> stop_{false};
    std::mutex mu;
    std::condition_variable cv;
    std::size_t active_conns = 0;
    std::thread accept_th;
    Transport(int p, ServiceControl& s, std::size_t mb, Telemetry& t, HttpApp* a)
        : port(p), max_body(mb), svc(&s), tel(&t), app(a) {
    }
    void reply(int fd, Sv st, Sv body, Sv extra = "", bool head = false) const {
        write_http(fd, st, kJson, body, extra, true, head, &stop_);
    }
    void start() {
        lfd = bind_listen(port);
        if (wake_fd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC); wake_fd < 0)
            throw std::runtime_error("eventfd failed");
        accept_th = std::thread([this] { accept_loop(); });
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
        if (lfd >= 0)
            close(lfd), lfd = -1;
        if (wake_fd >= 0)
            close(wake_fd), wake_fd = -1;
        std::unique_lock lk(mu);
        cv.wait(lk, [this] { return active_conns == 0; });
    }
    void accept_loop() {
        while (!stop_.load()) {
            pollfd pfds[2] = {{lfd, POLLIN, 0}, {wake_fd, POLLIN, 0}};
            if (poll(pfds, 2, 100) <= 0 ||
                (static_cast<unsigned>(pfds[0].revents) & static_cast<unsigned>(POLLIN)) == 0U)
                continue;
            for (int cfd = accept4(lfd, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC); cfd >= 0;
                 cfd = accept4(lfd, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC)) {
                bool ok = false;
                {
                    const std::scoped_lock lk(mu);
                    if (active_conns < kMaxConns)
                        ++active_conns, ok = true;
                }
                if (!ok) {
                    svc->record_rejection();
                    reply(cfd, "503 Service Unavailable", R"({"error":"Too many connections"})");
                    close(cfd);
                    continue;
                }
                std::thread([this, cfd] { handle_conn(cfd); }).detach();
            }
        }
    }
    void handle_ctrl(int fd, const Req& r) const {
        if (r.path == "/ready") {
            const auto st = svc->state();
            if (st.phase != ServicePhase::active)
                reply(fd, "503 Service Unavailable",
                      Str(R"({"ready":false,"reason":")") + phase_name(st.phase) + "\"}");
            else if (app != nullptr && !app->ready())
                reply(fd, "503 Service Unavailable", R"({"ready":false,"reason":"worker_failed"})");
            else
                reply(fd, "200 OK", R"({"ready":true})");
            return;
        }
        if (r.method != "GET")
            reply(fd, "405 Method Not Allowed", R"({"detail":"Method Not Allowed"})",
                  "Allow: GET\r\n", r.method == "HEAD");
        else if (!r.body.empty())
            reply(fd, "400 Bad Request", R"({"detail":"Expected an empty runtime request"})");
        else
            reply(fd, "200 OK", runtime_json(*svc, *tel));
    }
    void dispatch(int& fd, const Req& r) const {
        if (r.path == "/_runtime" || (r.path == "/ready" && r.method == "GET" && r.body.empty())) {
            handle_ctrl(fd, r);
            return;
        }
        std::uint64_t admitted_ns = 0;
        if (!svc->admit(admitted_ns)) {
            svc->record_rejection(),
                reply(fd, "503 Service Unavailable", R"({"error":"Service unavailable"})");
            return;
        }
        if (app == nullptr) {
            svc->complete(admitted_ns, true, false),
                reply(fd, "404 Not Found", R"({"error":"Not found"})");
            return;
        }
        const auto rec = std::make_shared<HttpReceipt>();
        rec->fd = fd, fd = -1;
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
    void handle_conn(int fd) {
        Req r;
        const auto st = read_req(fd, r, max_body, stop_);
        if (st == ReadSt::timeout) {
            reply(fd, "408 Request Timeout", R"({"error":"Request timeout"})");
        } else if (st == ReadSt::ok) {
            if (app == nullptr && (r.hdr_large || r.bad_hdr || r.body_large))
                reply(fd, frame_status(r), R"({"error":"Bad request"})");
            else
                dispatch(fd, r);
        }
        if (fd >= 0)
            close(fd);
        const std::scoped_lock lk(mu);
        if (--active_conns == 0)
            cv.notify_all();
    }
};
void try_run(const char* label, const std::function<void()>& fn) {
    try {
        fn();
    } catch (const std::exception& e) {
        std::cerr << label << ": " << e.what() << "\n";
    }
}
}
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
int run_transport_server(int argc, const char* const* argv, HttpApp* app,
                         SglangCapabilityV1 extra_cap, const char* extra_name,
                         const char* extra_ver) {
    (void)signal(SIGPIPE, SIG_IGN);
    const auto cli = parse_cli(argc, argv);
    const Str manifest =
        cli.manifest.empty() ? core::PluginRuntime::default_manifest_path() : cli.manifest;
    if (cli.help) {
        std::cout << "Usage: sglang-server [options]\n"
                  << "  --plugin-manifest <path>  Plugin manifest JSON\n"
                  << "  --port PORT               Listen on 127.0.0.1 (default 17384)\n";
        if (app != nullptr && !app->usage().empty())
            std::cout << app->usage();
        return core::PluginRuntime::print_plugin_usage(manifest), 0;
    }
    std::vector<const char*> pargv;
    pargv.reserve(cli.passthrough.size());
    for (const auto& s : cli.passthrough)
        pargv.push_back(s.c_str());
    if (app != nullptr)
        app->validate_args(static_cast<int>(pargv.size()), pargv.data());
    sigset_t mask;
    sigemptyset(&mask), sigaddset(&mask, SIGINT), sigaddset(&mask, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &mask, nullptr);
    const int sfd = signalfd(-1, &mask, SFD_NONBLOCK | SFD_CLOEXEC);
    Telemetry tel;
    ServiceControl svc(tel);
    core::PluginRuntime rt;
    rt.add_builtin(SGLANG_SERVICE_CONTROL_CAPABILITY, SGLANG_SERVICE_CONTROL_VERSION,
                   svc.capability());
    if (extra_name != nullptr && extra_cap.api != nullptr)
        rt.add_builtin(extra_name, extra_ver != nullptr ? extra_ver : "1.0.0", extra_cap);
    Transport tr(cli.port, svc, cli.max_body, tel, app);
    int code = 0;
    try {
        tr.start();
        std::cerr << "Listening on http://127.0.0.1:" << cli.port << "\n";
        rt.load(manifest, {cli.passthrough.begin() + 1, cli.passthrough.end()});
        if (app != nullptr)
            app->start(rt, static_cast<int>(pargv.size()), pargv.data());
        std::vector<std::pair<Str, Str>> plugs;
        for (const auto& p : rt.plugins())
            plugs.emplace_back(p.name, p.version);
        svc.activate(std::move(plugs));
        pollfd pfds[2] = {{sfd, POLLIN, 0}, {rt.failure_fd(), POLLIN, 0}};
        while (poll(pfds, 2, -1) >= 0 || errno == EINTR)
            if (((static_cast<unsigned>(pfds[0].revents) | static_cast<unsigned>(pfds[1].revents)) &
                 static_cast<unsigned>(POLLIN)) != 0U)
                break;
        if (const auto msg = rt.failure_message(); msg && !msg->empty())
            std::cerr << "Fatal runtime error: " << *msg << "\n", code = 1;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n", code = 1;
    }
    svc.begin_shutdown();
    try_run("Quiesce error", [&] { svc.quiesce_hooks(); });
    if (app != nullptr)
        try_run("App quiesce error", [&] { app->quiesce(); });
    tr.stop(), svc.wait_idle();
    if (app != nullptr)
        app->stop();
    rt.stop();
    if (sfd >= 0)
        close(sfd);
    return code;
}
}
#ifdef SGLANG_HTTP_STANDALONE
namespace sglang::core {
int run_server(int argc, const char* const* argv) {
    return http::run_transport_server(argc, argv, nullptr);
}
}
#endif
