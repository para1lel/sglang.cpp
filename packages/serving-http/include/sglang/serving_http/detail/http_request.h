#pragma once
#include <atomic>
#include <chrono>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

namespace sglang::serving_http {

class ServiceControl;

namespace detail {

inline constexpr std::size_t kMaxHdr = 65536;

bool wants_trailers(std::string_view headers);

struct ParsedHttpReq {
    std::string method;
    std::string path;
    std::string query;
    std::string host;
    std::string body;
    std::string err;
    std::optional<std::string> content_type;
    std::optional<std::size_t> content_length;
    bool hdr_large = false;
    bool bad_hdr = false;
    bool body_large = false;
    bool ext_proc = false;
    bool trailers = false;
    bool close = false;
    bool metrics = false;
    bool keep_alive = false;
};

enum class ReadSt { ok, eof, timeout, bad };

struct RequestReader {
    int fd;
    const std::atomic<bool>* stop;
    const ServiceControl* service;
    std::string buffer;
    bool reused = false;
    ReadSt read(ParsedHttpReq& req, std::size_t max_body);

  private:
    ReadSt read_more(std::string& out, std::size_t cap,
                     std::chrono::steady_clock::time_point deadline) const;
};

}
}
