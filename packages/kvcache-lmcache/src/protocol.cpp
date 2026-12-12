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
constexpr uint16_t kVersion = 1U;
constexpr size_t kHeaderSize = 16;
constexpr uint32_t kMaxPayloadBytes = 16U * 1024U * 1024U;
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

bool send_all(int fd, const uint8_t* data, size_t size, std::string& err) {
    size_t sent = 0;
    while (sent < size) {
        const ssize_t n = ::send(fd, data + sent, size - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR)
                continue;
            err = std::string("AF_UNIX send failed: ") + std::strerror(errno);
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

bool recv_all(int fd, uint8_t* data, size_t size, std::string& err) {
    size_t got = 0;
    while (got < size) {
        const ssize_t n = ::recv(fd, data + got, size - got, 0);
        if (n < 0) {
            if (errno == EINTR)
                continue;
            err = std::string("AF_UNIX recv failed: ") + std::strerror(errno);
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

struct RpcReq {
    int fd = -1;
    uint16_t op = 0;
    const uint8_t* data = nullptr;
    size_t size = 0;
};

bool rpc_call(const RpcReq& call, uint32_t& status_out, std::vector<uint8_t>& resp,
              std::string& err) {
    if (call.fd < 0) {
        err = "AF_UNIX client is not connected";
        return false;
    }
    if (call.size > kMaxPayloadBytes) {
        err = "RPC request payload exceeds maximum limit";
        return false;
    }
    std::vector<uint8_t> hdr;
    hdr.reserve(kHeaderSize);
    append_u32(hdr, kMagic);
    append_u16(hdr, kVersion);
    append_u16(hdr, call.op);
    append_u32(hdr, kStatusOk);
    append_u32(hdr, static_cast<uint32_t>(call.size));
    if (!send_all(call.fd, hdr.data(), hdr.size(), err))
        return false;
    if (call.size > 0 && !send_all(call.fd, call.data, call.size, err))
        return false;
    uint8_t rhdr[kHeaderSize]{};
    if (!recv_all(call.fd, rhdr, kHeaderSize, err))
        return false;
    size_t off = 0;
    uint32_t magic = 0;
    uint16_t ver = 0;
    uint16_t rop = 0;
    uint32_t len = 0;
    if (!read_u32(rhdr, kHeaderSize, off, magic) || !read_u16(rhdr, kHeaderSize, off, ver) ||
        !read_u16(rhdr, kHeaderSize, off, rop) || !read_u32(rhdr, kHeaderSize, off, status_out) ||
        !read_u32(rhdr, kHeaderSize, off, len)) {
        err = "Malformed RPC response header";
        return false;
    }
    if (magic != kMagic || ver != kVersion || rop != call.op || len > kMaxPayloadBytes) {
        err = "Protocol mismatch in RPC response header";
        return false;
    }
    resp.resize(len);
    return len == 0 || recv_all(call.fd, resp.data(), len, err);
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

UnixClient::UnixClient(UnixClient&& other) noexcept : fd_(std::exchange(other.fd_, -1)) {
}

UnixClient& UnixClient::operator=(UnixClient&& other) noexcept {
    if (this != &other) {
        close();
        fd_ = std::exchange(other.fd_, -1);
    }
    return *this;
}

bool UnixClient::connect(const std::string& socket_path, uint32_t timeout_ms, std::string& err) {
    close();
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
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, socket_path.data(), socket_path.size());
    for (;;) {
        if (::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0)
            break;
        if (errno == EINTR)
            continue;
        err = std::string("connect(") + socket_path + ") failed: " + std::strerror(errno);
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

bool UnixClient::hello(HelloInfo& out, std::string& err) {
    uint32_t status = 0;
    std::vector<uint8_t> resp;
    if (!rpc_call({fd_, kOpHello, nullptr, 0}, status, resp, err))
        return close(), false;
    if (status != kStatusOk) {
        err = resp_error_text(resp, status);
        return false;
    }
    size_t off = 0;
    uint32_t shm_len = 0;
    uint32_t dir_len = 0;
    if (!read_u64(resp.data(), resp.size(), off, out.pool_size) ||
        !read_u32(resp.data(), resp.size(), off, out.align_bytes) ||
        !read_u32(resp.data(), resp.size(), off, shm_len) || off + shm_len > resp.size()) {
        err = "Malformed OP_HELLO response";
        return false;
    }
    out.shm_name.assign(reinterpret_cast<const char*>(resp.data() + off), shm_len);
    off += shm_len;
    if (!read_u32(resp.data(), resp.size(), off, dir_len) || off + dir_len != resp.size()) {
        err = "Malformed disk_dir in OP_HELLO response";
        return false;
    }
    out.disk_dir.assign(reinterpret_cast<const char*>(resp.data() + off), dir_len);
    return true;
}

bool UnixClient::store_prepare(uint32_t page_bytes, const SglangKvKeyV1* keys, uint32_t count,
                               StorePrepareReply& out, std::string& err) {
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
    uint32_t status = 0;
    std::vector<uint8_t> resp;
    if (!rpc_call({fd_, kOpStorePrepare, req.data(), req.size()}, status, resp, err))
        return close(), false;
    if (status != kStatusOk) {
        err = resp_error_text(resp, status);
        return false;
    }
    return parse_slots(resp, out.txn_id, out.slots, err);
}

bool UnixClient::store_commit(uint64_t txn_id, bool ok, uint32_t& committed_out, std::string& err) {
    std::vector<uint8_t> req;
    req.reserve(12);
    append_u64(req, txn_id);
    append_u32(req, ok ? 1U : 0U);
    uint32_t status = 0;
    std::vector<uint8_t> resp;
    if (!rpc_call({fd_, kOpStoreCommit, req.data(), req.size()}, status, resp, err))
        return close(), false;
    if (status != kStatusOk) {
        err = resp_error_text(resp, status);
        return false;
    }
    size_t off = 0;
    if (!read_u32(resp.data(), resp.size(), off, committed_out) || off != resp.size()) {
        err = "Malformed OP_STORE_COMMIT response";
        return false;
    }
    return true;
}

bool UnixClient::load_prepare(uint32_t page_bytes, uint32_t timeout_ms, const SglangKvKeyV1* keys,
                              uint32_t count, LoadPrepareReply& out, int32_t& status_out,
                              std::string& err) {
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
    uint32_t status = 0;
    std::vector<uint8_t> resp;
    if (!rpc_call({fd_, kOpLoadPrepare, req.data(), req.size()}, status, resp, err)) {
        status_out = SGLANG_KVCACHE_ERROR;
        return close(), false;
    }
    status_out = static_cast<int32_t>(status);
    if (status != kStatusOk) {
        err = resp_error_text(resp, status);
        return false;
    }
    return parse_slots(resp, out.txn_id, out.slots, err);
}

bool UnixClient::load_commit(uint64_t txn_id, uint32_t& released_out, std::string& err) {
    std::vector<uint8_t> req;
    req.reserve(8);
    append_u64(req, txn_id);
    uint32_t status = 0;
    std::vector<uint8_t> resp;
    if (!rpc_call({fd_, kOpLoadCommit, req.data(), req.size()}, status, resp, err))
        return close(), false;
    if (status != kStatusOk) {
        err = resp_error_text(resp, status);
        return false;
    }
    size_t off = 0;
    if (!read_u32(resp.data(), resp.size(), off, released_out) || off != resp.size()) {
        err = "Malformed OP_LOAD_COMMIT response";
        return false;
    }
    return true;
}

bool UnixClient::clear(uint64_t& new_salt_gen_out, std::string& err) {
    uint32_t status = 0;
    std::vector<uint8_t> resp;
    if (!rpc_call({fd_, kOpClear, nullptr, 0}, status, resp, err))
        return close(), false;
    if (status != kStatusOk) {
        err = resp_error_text(resp, status);
        return false;
    }
    size_t off = 0;
    if (!read_u64(resp.data(), resp.size(), off, new_salt_gen_out) || off != resp.size()) {
        err = "Malformed OP_CLEAR response";
        return false;
    }
    return true;
}

std::optional<std::string> UnixClient::stats_json(std::string& err) {
    uint32_t status = 0;
    std::vector<uint8_t> resp;
    if (!rpc_call({fd_, kOpStats, nullptr, 0}, status, resp, err)) {
        close();
        return std::nullopt;
    }
    if (status != kStatusOk) {
        err = resp_error_text(resp, status);
        return std::nullopt;
    }
    return std::string(reinterpret_cast<const char*>(resp.data()), resp.size());
}
}
