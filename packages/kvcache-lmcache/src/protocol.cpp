#include "sglang/kvcache_lmcache/protocol.h"
#include <cerrno>
#include <cstring>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>
#include <utility>
namespace sglang::kvcache_lmcache {
namespace {
constexpr uint32_t kMagic = 0x34434C53U;
constexpr uint16_t kVersion = 2U;
constexpr size_t kHeaderSize = 16;
constexpr uint16_t kOpHello = 1U;
constexpr uint16_t kOpStorePrepare = 2U;
constexpr uint16_t kOpStoreCommit = 3U;
constexpr uint16_t kOpLoadPrepare = 4U;
constexpr uint16_t kOpLoadCommit = 5U;
constexpr uint16_t kOpClear = 6U;
constexpr uint16_t kOpStats = 7U;
constexpr uint32_t kStatusOk = 0U;

void append_u16(std::vector<uint8_t>& buf, uint16_t v) {
    const size_t pos = buf.size();
    buf.resize(pos + sizeof(v));
    std::memcpy(buf.data() + pos, &v, sizeof(v));
}

void append_u32(std::vector<uint8_t>& buf, uint32_t v) {
    const size_t pos = buf.size();
    buf.resize(pos + sizeof(v));
    std::memcpy(buf.data() + pos, &v, sizeof(v));
}

void append_u64(std::vector<uint8_t>& buf, uint64_t v) {
    const size_t pos = buf.size();
    buf.resize(pos + sizeof(v));
    std::memcpy(buf.data() + pos, &v, sizeof(v));
}

bool read_u16(const uint8_t* data, size_t size, size_t& off, uint16_t& out) {
    if (off + sizeof(out) > size)
        return false;
    std::memcpy(&out, data + off, sizeof(out));
    off += sizeof(out);
    return true;
}

bool read_u32(const uint8_t* data, size_t size, size_t& off, uint32_t& out) {
    if (off + sizeof(out) > size)
        return false;
    std::memcpy(&out, data + off, sizeof(out));
    off += sizeof(out);
    return true;
}

bool read_u64(const uint8_t* data, size_t size, size_t& off, uint64_t& out) {
    if (off + sizeof(out) > size)
        return false;
    std::memcpy(&out, data + off, sizeof(out));
    off += sizeof(out);
    return true;
}

bool send_all(int fd, const uint8_t* data, size_t size, std::string& err, bool& timed_out) {
    size_t sent = 0;
    while (sent < size) {
        const ssize_t n = ::send(fd, data + sent, size - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR)
                continue;
            const int code = errno;
            timed_out = code == EAGAIN || code == EWOULDBLOCK;
            err = std::string("AF_UNIX send failed: ") + std::strerror(code);
            return false;
        }
        if (n == 0) {
            err = "AF_UNIX peer closed during send";
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool recv_all(int fd, uint8_t* data, size_t size, std::string& err, bool& timed_out) {
    size_t got = 0;
    while (got < size) {
        const ssize_t n = ::recv(fd, data + got, size - got, 0);
        if (n < 0) {
            if (errno == EINTR)
                continue;
            const int code = errno;
            timed_out = code == EAGAIN || code == EWOULDBLOCK;
            err = std::string("AF_UNIX recv failed: ") + std::strerror(code);
            return false;
        }
        if (n == 0) {
            err = "AF_UNIX peer closed during recv";
            return false;
        }
        got += static_cast<size_t>(n);
    }
    return true;
}

std::string resp_error_text(const std::vector<uint8_t>& resp, uint32_t status) {
    if (resp.empty())
        return "LMCache daemon returned error status " + std::to_string(status);
    return {reinterpret_cast<const char*>(resp.data()), resp.size()};
}

bool parse_slots(const std::vector<uint8_t>& resp, uint64_t& txn_id, std::vector<ShmSlot>& slots,
                 std::string& err) {
    size_t off = 0;
    uint32_t count = 0;
    if (!read_u64(resp.data(), resp.size(), off, txn_id) ||
        !read_u32(resp.data(), resp.size(), off, count)) {
        err = "Truncated slot header in RPC response";
        return false;
    }
    if (resp.size() != off + (static_cast<size_t>(count) * 16U)) {
        err = "Invalid slot payload size in RPC response";
        return false;
    }
    slots.clear();
    slots.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        ShmSlot slot;
        (void)read_u64(resp.data(), resp.size(), off, slot.offset);
        (void)read_u32(resp.data(), resp.size(), off, slot.length);
        (void)read_u32(resp.data(), resp.size(), off, slot.flags);
        slots.push_back(slot);
    }
    return true;
}
}

UnixClient::UnixClient() noexcept = default;

UnixClient::~UnixClient() {
    close();
}

UnixClient::UnixClient(UnixClient&& other) noexcept
    : fd_(std::exchange(other.fd_, -1)), timed_out_(other.timed_out_) {
}

UnixClient& UnixClient::operator=(UnixClient&& other) noexcept {
    if (this != &other) {
        close();
        fd_ = std::exchange(other.fd_, -1);
        timed_out_ = other.timed_out_;
    }
    return *this;
}

bool UnixClient::connect(const std::string& socket_path, uint32_t timeout_ms, std::string& err) {
    close();
    timed_out_ = false;
    if (socket_path.empty() || socket_path.size() >= sizeof(sockaddr_un{}.sun_path)) {
        err = "AF_UNIX socket path is empty or too long";
        return false;
    }
    const int fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) {
        err = std::string("socket(AF_UNIX) failed: ") + std::strerror(errno);
        return false;
    }
    timeval tv{};
    tv.tv_sec = static_cast<time_t>(timeout_ms / 1000U);
    tv.tv_usec = static_cast<suseconds_t>((timeout_ms % 1000U) * 1000U);
    if (::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) != 0 ||
        ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv)) != 0) {
        err = std::string("AF_UNIX timeout setup failed: ") + std::strerror(errno);
        ::close(fd);
        return false;
    }
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, socket_path.data(), socket_path.size());
    for (;;) {
        if (::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0)
            break;
        if (errno == EINTR)
            continue;
        const int code = errno;
        timed_out_ = code == EAGAIN || code == EWOULDBLOCK;
        err = std::string("connect(") + socket_path + ") failed: " + std::strerror(code);
        ::close(fd);
        return false;
    }
    fd_ = fd;
    return true;
}

void UnixClient::close() noexcept {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

bool UnixClient::connected() const noexcept {
    return fd_ >= 0;
}

bool UnixClient::timed_out() const noexcept {
    return timed_out_;
}

int32_t UnixClient::call(uint16_t op, const std::vector<uint8_t>& req, std::vector<uint8_t>& resp,
                         std::string& err) {
    timed_out_ = false;
    if (fd_ < 0) {
        err = "AF_UNIX client is not connected";
        return SGLANG_KVCACHE_ERROR;
    }
    std::vector<uint8_t> hdr;
    hdr.reserve(kHeaderSize);
    append_u32(hdr, kMagic);
    append_u16(hdr, kVersion);
    append_u16(hdr, op);
    append_u32(hdr, kStatusOk);
    append_u32(hdr, static_cast<uint32_t>(req.size()));
    uint8_t rhdr[kHeaderSize]{};
    if (!send_all(fd_, hdr.data(), hdr.size(), err, timed_out_) ||
        !send_all(fd_, req.data(), req.size(), err, timed_out_) ||
        !recv_all(fd_, rhdr, kHeaderSize, err, timed_out_)) {
        close();
        return timed_out_ ? SGLANG_KVCACHE_TIMEOUT : SGLANG_KVCACHE_ERROR;
    }
    size_t off = 0;
    uint32_t magic = 0;
    uint16_t ver = 0;
    uint16_t rop = 0;
    uint32_t status = 0;
    uint32_t len = 0;
    if (!read_u32(rhdr, kHeaderSize, off, magic) || !read_u16(rhdr, kHeaderSize, off, ver) ||
        !read_u16(rhdr, kHeaderSize, off, rop) || !read_u32(rhdr, kHeaderSize, off, status) ||
        !read_u32(rhdr, kHeaderSize, off, len) || magic != kMagic || ver != kVersion || rop != op ||
        len > kProtoMaxPayloadBytes) {
        err = "Protocol mismatch in RPC response header";
        close();
        return SGLANG_KVCACHE_ERROR;
    }
    resp.resize(len);
    if (!recv_all(fd_, resp.data(), resp.size(), err, timed_out_)) {
        close();
        return timed_out_ ? SGLANG_KVCACHE_TIMEOUT : SGLANG_KVCACHE_ERROR;
    }
    if (status != kStatusOk) {
        err = resp_error_text(resp, status);
        timed_out_ = status == SGLANG_KVCACHE_TIMEOUT;
        close();
    }
    return static_cast<int32_t>(status);
}

bool UnixClient::hello(HelloInfo& out, std::string& err) {
    std::vector<uint8_t> resp;
    if (call(kOpHello, {}, resp, err) != SGLANG_KVCACHE_OK)
        return false;
    size_t off = 0;
    uint32_t shm_len = 0;
    if (!read_u64(resp.data(), resp.size(), off, out.pool_size) ||
        !read_u32(resp.data(), resp.size(), off, out.align_bytes) ||
        !read_u32(resp.data(), resp.size(), off, shm_len) || shm_len == 0 ||
        off + shm_len != resp.size()) {
        err = "Malformed OP_HELLO response";
        return close(), false;
    }
    out.shm_name.assign(reinterpret_cast<const char*>(resp.data() + off), shm_len);
    return true;
}

bool UnixClient::store_prepare(uint32_t page_bytes, const SglangKvKeyV1* keys, uint32_t count,
                               StorePrepareReply& out, std::string& err) {
    if (count > kProtoMaxPages) {
        err = "Store request exceeds maximum number of pages";
        return false;
    }
    std::vector<uint8_t> req;
    req.reserve(8U + (static_cast<size_t>(count) * SGLANG_KVCACHE_KEY_BYTES));
    append_u32(req, page_bytes);
    append_u32(req, count);
    if (count > 0) {
        const size_t pos = req.size();
        const size_t bytes = static_cast<size_t>(count) * SGLANG_KVCACHE_KEY_BYTES;
        req.resize(pos + bytes);
        std::memcpy(req.data() + pos, keys, bytes);
    }
    std::vector<uint8_t> resp;
    if (call(kOpStorePrepare, req, resp, err) != SGLANG_KVCACHE_OK)
        return false;
    if (!parse_slots(resp, out.txn_id, out.slots, err))
        return close(), false;
    return true;
}

bool UnixClient::store_commit(uint64_t txn_id, bool ok, uint32_t& committed_out, std::string& err) {
    std::vector<uint8_t> req;
    req.reserve(12);
    append_u64(req, txn_id);
    append_u32(req, ok ? 1U : 0U);
    std::vector<uint8_t> resp;
    if (call(kOpStoreCommit, req, resp, err) != SGLANG_KVCACHE_OK)
        return false;
    size_t off = 0;
    if (!read_u32(resp.data(), resp.size(), off, committed_out) || off != resp.size()) {
        err = "Malformed OP_STORE_COMMIT response";
        return close(), false;
    }
    return true;
}

bool UnixClient::load_prepare(uint32_t page_bytes, uint32_t timeout_ms, const SglangKvKeyV1* keys,
                              uint32_t count, LoadPrepareReply& out, int32_t& status_out,
                              std::string& err) {
    if (count > kProtoMaxPages) {
        err = "Load request exceeds maximum number of pages";
        status_out = SGLANG_KVCACHE_INVALID;
        return false;
    }
    std::vector<uint8_t> req;
    req.reserve(12U + (static_cast<size_t>(count) * SGLANG_KVCACHE_KEY_BYTES));
    append_u32(req, page_bytes);
    append_u32(req, timeout_ms);
    append_u32(req, count);
    if (count > 0) {
        const size_t pos = req.size();
        const size_t bytes = static_cast<size_t>(count) * SGLANG_KVCACHE_KEY_BYTES;
        req.resize(pos + bytes);
        std::memcpy(req.data() + pos, keys, bytes);
    }
    std::vector<uint8_t> resp;
    status_out = call(kOpLoadPrepare, req, resp, err);
    if (status_out != SGLANG_KVCACHE_OK)
        return false;
    if (!parse_slots(resp, out.txn_id, out.slots, err)) {
        status_out = SGLANG_KVCACHE_ERROR;
        return close(), false;
    }
    return true;
}

bool UnixClient::load_commit(uint64_t txn_id, uint32_t& released_out, std::string& err) {
    std::vector<uint8_t> req;
    req.reserve(8);
    append_u64(req, txn_id);
    std::vector<uint8_t> resp;
    if (call(kOpLoadCommit, req, resp, err) != SGLANG_KVCACHE_OK)
        return false;
    size_t off = 0;
    if (!read_u32(resp.data(), resp.size(), off, released_out) || off != resp.size()) {
        err = "Malformed OP_LOAD_COMMIT response";
        return close(), false;
    }
    return true;
}

bool UnixClient::clear(uint64_t& new_salt_gen_out, std::string& err) {
    std::vector<uint8_t> resp;
    if (call(kOpClear, {}, resp, err) != SGLANG_KVCACHE_OK)
        return false;
    size_t off = 0;
    if (!read_u64(resp.data(), resp.size(), off, new_salt_gen_out) || off != resp.size()) {
        err = "Malformed OP_CLEAR response";
        return false;
    }
    return true;
}

std::optional<std::string> UnixClient::stats_json(std::string& err) {
    std::vector<uint8_t> resp;
    if (call(kOpStats, {}, resp, err) != SGLANG_KVCACHE_OK)
        return std::nullopt;
    return std::string(reinterpret_cast<const char*>(resp.data()), resp.size());
}
}
