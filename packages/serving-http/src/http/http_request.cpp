#include "sglang/serving_http/detail/http_request.h"
#include "sglang/serving_http/service_control.h"
#include "sglang/utf8.h"
#include <algorithm>
#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <poll.h>
#include <string_view>
#include <sys/socket.h>

namespace sglang::serving_http::detail {
namespace {

using Str = std::string;
using Sv = std::string_view;

using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

constexpr auto kHeaderTimeout = 5s;
constexpr auto kBodyTimeout = 10s;

bool low_eq(Sv a, Sv b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](char x, char y) {
               return std::tolower(static_cast<unsigned char>(x)) ==
                      std::tolower(static_cast<unsigned char>(y));
           });
}

bool alnum(char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
}

bool tok_char(char c) noexcept {
    return alnum(c) || Sv("!#$%&'*+-.^_`|~").contains(c);
}

Sv trim_ows(Sv v) {
    while (!v.empty() && (v.front() == ' ' || v.front() == '\t'))
        v.remove_prefix(1);
    while (!v.empty() && (v.back() == ' ' || v.back() == '\t'))
        v.remove_suffix(1);
    return v;
}

bool parse_num(Sv t, std::size_t& out, std::size_t max) {
    if (t.empty())
        return false;
    const auto r = std::from_chars(t.begin(), t.end(), out);
    return r.ec == std::errc{} && r.ptr == t.end() && out <= max;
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
    if (!valid_utf8(out))
        return repair_utf8(out);
    return out;
}

bool valid_host(Sv host) {
    if (host.empty())
        return false;
    if (host.front() == '[') {
        const auto end = host.find(']');
        if (end == Sv::npos || end > INET6_ADDRSTRLEN)
            return false;
        char literal[INET6_ADDRSTRLEN]{};
        host.copy(literal, end - 1, 1);
        in6_addr addr{};
        if (inet_pton(AF_INET6, literal, &addr) != 1)
            return false;
        host.remove_prefix(end + 1);
    } else {
        const auto name = host.substr(0, host.find(':'));
        if (name.empty() || !std::all_of(name.begin(), name.end(), [](char c) {
                return alnum(c) || Sv("-._~!$&'()*+,;=").contains(c);
            }))
            return false;
        host.remove_prefix(name.size());
    }
    std::size_t port = 0;
    return host.empty() || (host.front() == ':' && parse_num(host.substr(1), port, 65535));
}

void set_bad_hdr(ParsedHttpReq& r, Sv msg) {
    if (!r.bad_hdr)
        r.err = msg;
    r.bad_hdr = true;
}

void parse_connection(Sv value, ParsedHttpReq& r) {
    while (true) {
        const auto comma = value.find(',');
        const auto item = trim_ows(value.substr(0, comma));
        if (!std::all_of(item.begin(), item.end(), tok_char)) {
            set_bad_hdr(r, "Invalid Connection header");
            return;
        }
        if (low_eq(item, "close"))
            r.close = true;
        if (comma == Sv::npos)
            return;
        value.remove_prefix(comma + 1);
    }
}

void parse_content_length(Sv value, ParsedHttpReq& r) {
    std::size_t n = 0;
    if (r.content_length || !parse_num(value, n, std::size_t{1} << 30))
        set_bad_hdr(r, "Invalid Content-Length");
    else
        r.content_length = n;
}

void apply_hdr(Sv h, ParsedHttpReq& r, bool marker_only) {
    const auto col = h.find(':');
    const Sv k = h.substr(0, col);
    if (col == Sv::npos || k.empty() || !std::all_of(k.begin(), k.end(), tok_char)) {
        if (!marker_only)
            set_bad_hdr(r, "Invalid HTTP header");
        return;
    }
    const Sv v = trim_ows(h.substr(col + 1));
    if (low_eq(k, "x-sglang-ext-proc")) {
        r.trailers = !r.ext_proc && v == "trailers";
        r.ext_proc = true;
    }
    if (marker_only)
        return;
    if (std::any_of(v.begin(), v.end(),
                    [](unsigned char c) { return (c < 32 && c != '\t') || c == 127; })) {
        set_bad_hdr(r, "Invalid HTTP header value");
        return;
    }
    if (low_eq(k, "host")) {
        if (!r.host.empty() || !valid_host(v))
            set_bad_hdr(r, "Expected one valid Host header");
        else
            r.host = v;
    } else if (low_eq(k, "connection")) {
        parse_connection(v, r);
    } else if (low_eq(k, "content-length")) {
        parse_content_length(v, r);
    } else if (low_eq(k, "content-type")) {
        if (r.content_type)
            set_bad_hdr(r, "Expected one Content-Type header");
        else
            r.content_type.emplace(v);
    } else if (low_eq(k, "transfer-encoding") || low_eq(k, "content-encoding") ||
               low_eq(k, "expect")) {
        set_bad_hdr(r, "Unsupported HTTP request encoding or expectation");
    }
}

void parse_request_line(Sv line, ParsedHttpReq& r) {
    const auto s1 = line.find(' ');
    const auto s2 = line.rfind(' ');
    const Sv meth = line.substr(0, s1);
    if (!meth.empty() && std::all_of(meth.begin(), meth.end(), tok_char))
        r.method = meth;
    if (r.method.empty() || s1 == s2 || line.substr(s2 + 1) != "HTTP/1.1") {
        set_bad_hdr(r, "Expected an HTTP/1.1 request line");
        return;
    }
    const Sv tgt = line.substr(s1 + 1, s2 - s1 - 1);
    if (tgt.empty() || tgt.front() != '/' ||
        std::any_of(tgt.begin(), tgt.end(), [](unsigned char c) { return c <= 32 || c >= 127; })) {
        set_bad_hdr(r, "Expected an HTTP origin-form request target");
        return;
    }
    const auto q = tgt.find('?');
    r.metrics = meth == "GET" && tgt == "/metrics/dep_prefill";
    r.path = decode_path(tgt.substr(0, q));
    if (q != Sv::npos)
        r.query = tgt.substr(q + 1);
}

void parse_hdrs(Sv blk, ParsedHttpReq& r, bool marker_only = false) {
    const auto rl = blk.find("\r\n");
    if (!marker_only)
        parse_request_line(blk.substr(0, rl), r);
    for (std::size_t p = rl == Sv::npos ? blk.size() : rl + 2; p < blk.size();) {
        const auto nl = std::min(blk.find("\r\n", p), blk.size());
        apply_hdr(blk.substr(p, nl - p), r, marker_only);
        p = nl + 2;
    }
    if (!marker_only && r.host.empty())
        set_bad_hdr(r, "Missing Host header");
}
}

bool wants_trailers(Sv headers) {
    ParsedHttpReq r;
    parse_hdrs(headers, r, true);
    return r.trailers;
}

ReadSt RequestReader::read_more(Str& out, std::size_t cap, Clock::time_point deadline) const {
    char tmp[8192];
    while (!stop->load() && (!reused || service->active())) {
        if (Clock::now() >= deadline)
            return ReadSt::timeout;
        const auto n = recv(fd, tmp, std::min(sizeof(tmp), cap - out.size()), MSG_DONTWAIT);
        if (n > 0) {
            out.append(tmp, static_cast<std::size_t>(n));
            return ReadSt::ok;
        }
        if (n == 0)
            return ReadSt::eof;
        if (errno == EINTR)
            continue;
        if (errno != EAGAIN && errno != EWOULDBLOCK)
            return ReadSt::bad;
        const auto rem = std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now());
        if (rem <= 0ms)
            return ReadSt::timeout;
        pollfd p{fd, POLLIN, 0};
        if (poll(&p, 1, static_cast<int>(std::min(rem, 100ms).count())) < 0 && errno != EINTR)
            return ReadSt::bad;
    }
    return ReadSt::eof;
}

ReadSt RequestReader::read(ParsedHttpReq& r, std::size_t max_body) {
    const auto hdl = Clock::now() + kHeaderTimeout;
    auto hend = buffer.find("\r\n\r\n");
    while (hend == Str::npos) {
        const auto prev = buffer.size();
        if (prev >= kMaxHdr) {
            parse_hdrs(Sv(buffer).substr(0, buffer.rfind("\r\n")), r);
            r.hdr_large = true;
            return ReadSt::ok;
        }
        const auto st = read_more(buffer, kMaxHdr, hdl);
        if (st == ReadSt::timeout) {
            if (reused && buffer.empty())
                return ReadSt::eof;
            parse_hdrs(Sv(buffer).substr(0, buffer.rfind("\r\n")), r);
        }
        if (st != ReadSt::ok)
            return st;
        hend = buffer.find("\r\n\r\n", prev > 3 ? prev - 3 : 0);
    }
    parse_hdrs(Sv(buffer).substr(0, hend), r);
    if (r.bad_hdr)
        return ReadSt::ok;
    const auto clen = r.content_length.value_or(0);
    if (clen > max_body) {
        r.body_large = true;
        return ReadSt::ok;
    }
    const std::size_t off = hend + 4;
    if (clen == 0) {
        r.keep_alive = r.metrics && !r.close && !r.ext_proc;
        if (r.keep_alive)
            buffer.erase(0, off);
        return ReadSt::ok;
    }
    r.body.assign(buffer, off, clen);
    const auto bdl = Clock::now() + kBodyTimeout;
    while (r.body.size() < clen) {
        if (const auto st = read_more(r.body, clen, bdl); st != ReadSt::ok)
            return st;
    }
    return ReadSt::ok;
}

}
