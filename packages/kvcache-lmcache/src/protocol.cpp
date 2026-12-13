#include "sglang/kvcache_lmcache/protocol.h"
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <functional>
#include <limits>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <type_traits>
#include <unistd.h>
#include <utility>
namespace sglang::kvcache_lmcache {
namespace {
constexpr uint32_t kMagic = 0x34434C53U;
constexpr uint16_t kVersion = 4U;
constexpr size_t kHeaderSize = 16;
constexpr uint16_t kOpHello = 1U;
constexpr uint16_t kOpStorePrepare = 2U;
constexpr uint16_t kOpStoreCommit = 3U;
constexpr uint16_t kOpLoadPrepare = 4U;
constexpr uint16_t kOpLoadCommit = 5U;
constexpr uint16_t kOpClear = 6U;
constexpr uint16_t kOpStats = 7U;
constexpr uint32_t kStatusOk = 0U;
constexpr uint32_t kClearDiskProgress = 256U;
constexpr uint32_t kClearRetry = 257U;
constexpr uint32_t kClearDramProgress = 258U;
constexpr int kClearMaxIntervals = 20;

struct FrameHeader {
    uint32_t magic;
    uint16_t version;
    uint16_t op;
    uint32_t status;
    uint32_t length;
};
static_assert(sizeof(FrameHeader) == kHeaderSize);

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

int64_t remaining_ms(RpcDeadline deadline) {
    const auto left = deadline - std::chrono::steady_clock::now();
    return std::chrono::ceil<std::chrono::milliseconds>(left).count();
}

struct FrameIO {
    int fd;
    RpcDeadline deadline;
    std::reference_wrapper<std::string> err;
    std::reference_wrapper<bool> timed_out;

    bool send_request(uint16_t op, const std::vector<uint8_t>& req) const {
        const FrameHeader hdr{kMagic, kVersion, op, kStatusOk, static_cast<uint32_t>(req.size())};
        return send_all(reinterpret_cast<const uint8_t*>(&hdr), sizeof(hdr)) &&
               send_all(req.data(), req.size());
    }

    bool receive(uint16_t op, uint32_t& status, std::vector<uint8_t>& resp) const {
        FrameHeader hdr{};
        if (!recv_all(reinterpret_cast<uint8_t*>(&hdr), sizeof(hdr)))
            return false;
        const auto limit = op == kOpClear ? 16U : kProtoMaxPayloadBytes;
        if (hdr.magic != kMagic || hdr.version != kVersion || hdr.op != op || hdr.length > limit) {
            err.get() = "Protocol mismatch in RPC response header";
            return false;
        }
        status = hdr.status;
        resp.resize(hdr.length);
        return recv_all(resp.data(), resp.size());
    }

  private:
    bool send_all(const uint8_t* data, size_t size) const {
        return transfer<POLLOUT>(size, [&](size_t pos, int flags) {
            const auto send_flags =
                static_cast<unsigned>(flags) | static_cast<unsigned>(MSG_NOSIGNAL);
            return ::send(fd, data + pos, size - pos, static_cast<int>(send_flags));
        });
    }

    bool recv_all(uint8_t* data, size_t size) const {
        return transfer<POLLIN>(
            size, [&](size_t pos, int flags) { return ::recv(fd, data + pos, size - pos, flags); });
    }

    bool wait(short events) const {
        pollfd descriptor{fd, events, 0};
        for (;;) {
            const int64_t left = remaining_ms(deadline);
            if (left <= 0) {
                errno = EAGAIN;
                return false;
            }
            const auto ms = std::min<int64_t>(left, std::numeric_limits<int>::max());
            const int rc = ::poll(&descriptor, 1, static_cast<int>(ms));
            if (rc > 0)
                return true;
            if (rc < 0 && errno != EINTR)
                return false;
        }
    }

    template <short Events, typename Operation>
    bool transfer(size_t size, const Operation& operation) const {
        const bool bounded = deadline != RpcDeadline::max();
        size_t pos = 0;
        while (pos < size) {
            if (bounded && std::chrono::steady_clock::now() >= deadline) {
                timed_out.get() = true;
                err.get() = "LMCache RPC timed out";
                return false;
            }
            const ssize_t n = operation(pos, bounded ? MSG_DONTWAIT : 0);
            if (n < 0) {
                if (errno == EINTR)
                    continue;
                if (bounded && (errno == EAGAIN || errno == EWOULDBLOCK) && wait(Events))
                    continue;
                const int code = errno;
                timed_out.get() = code == EAGAIN || code == EWOULDBLOCK;
                err.get() = std::string("AF_UNIX transfer failed: ") + std::strerror(code);
                return false;
            }
            if (n == 0) {
                err.get() = "AF_UNIX peer closed during transfer";
                return false;
            }
            pos += static_cast<size_t>(n);
        }
        return true;
    }
};

std::string resp_error_text(const std::vector<uint8_t>& resp, uint32_t status) {
    if (resp.empty())
        return "LMCache daemon returned error status " + std::to_string(status);
    return {reinterpret_cast<const char*>(resp.data()), resp.size()};
}

struct ClearProgress {
    uint64_t completed = 0;
    uint64_t total = 0;

    bool advance(const std::vector<uint8_t>& resp, uint64_t limit) {
        size_t off = 0;
        uint64_t next = 0;
        uint64_t bound = 0;
        if (!read_u64(resp.data(), resp.size(), off, next) ||
            !read_u64(resp.data(), resp.size(), off, bound) || off != resp.size() ||
            next <= completed || next > bound || bound > limit || (total != 0 && total != bound))
            return false;
        completed = next;
        total = bound;
        return true;
    }
};

template <typename Reply>
bool parse_slots(const std::vector<uint8_t>& resp, uint32_t requested, Reply& out,
                 std::string& err) {
    size_t off = 0;
    uint32_t count = 0;
    if (!read_u64(resp.data(), resp.size(), off, out.txn_id) ||
        !read_u32(resp.data(), resp.size(), off, count)) {
        err = "Truncated slot header in RPC response";
        return false;
    }
    constexpr bool store = std::is_same_v<Reply, StorePrepareReply>;
    if constexpr (!store) {
        uint32_t terminal = 0;
        if (!read_u32(resp.data(), resp.size(), off, terminal) || terminal > 1 ||
            (count == 0) != (out.txn_id == 0) || (count == 0 && terminal == 0) ||
            (terminal != 0 && count >= requested)) {
            err = "Invalid LMCache read transaction";
            return false;
        }
        out.terminal_miss = terminal != 0;
    }
    constexpr size_t slot_bytes = store ? 24U : 16U;
    if (count > requested || resp.size() != off + (static_cast<size_t>(count) * slot_bytes)) {
        err = "Invalid slot payload size in RPC response";
        return false;
    }
    out.slots.clear();
    out.slots.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        auto& slot = out.slots.emplace_back();
        (void)read_u64(resp.data(), resp.size(), off, slot.offset);
        (void)read_u32(resp.data(), resp.size(), off, slot.length);
        (void)read_u32(resp.data(), resp.size(), off, slot.flags);
        if constexpr (store)
            (void)read_u64(resp.data(), resp.size(), off, slot.logical_id);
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
                         std::string& err, RpcDeadline deadline) {
    timed_out_ = false;
    if (fd_ < 0) {
        err = "AF_UNIX client is not connected";
        return SGLANG_KVCACHE_ERROR;
    }
    const FrameIO io{fd_, deadline, err, timed_out_};
    uint32_t status = 0;
    if (!io.send_request(op, req) || !io.receive(op, status, resp)) {
        close();
        return timed_out_ ? SGLANG_KVCACHE_TIMEOUT : SGLANG_KVCACHE_ERROR;
    }
    if (status == kStatusOk)
        return SGLANG_KVCACHE_OK;
    err = resp_error_text(resp, status);
    if (op == kOpLoadPrepare && status == SGLANG_KVCACHE_BUSY && resp.empty())
        return SGLANG_KVCACHE_BUSY;
    timed_out_ = status == SGLANG_KVCACHE_TIMEOUT;
    close();
    return timed_out_ ? SGLANG_KVCACHE_TIMEOUT : SGLANG_KVCACHE_ERROR;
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
        off + shm_len + sizeof(uint64_t) != resp.size()) {
        err = "Malformed OP_HELLO response";
        return close(), false;
    }
    out.shm_name.assign(reinterpret_cast<const char*>(resp.data() + off), shm_len);
    off += shm_len;
    return read_u64(resp.data(), resp.size(), off, out.disk_capacity_bytes);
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
    if (!parse_slots(resp, count, out, err))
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

bool UnixClient::load_prepare(uint32_t page_bytes, RpcDeadline deadline, const SglangKvKeyV1* keys,
                              uint32_t count, LoadPrepareReply& out, int32_t& status_out,
                              std::string& err) {
    if (count > kProtoMaxPages) {
        err = "Load request exceeds maximum number of pages";
        status_out = SGLANG_KVCACHE_INVALID;
        return false;
    }
    const auto left = remaining_ms(deadline);
    if (left <= 0) {
        err = "LMCache load timed out";
        status_out = SGLANG_KVCACHE_TIMEOUT;
        return false;
    }
    std::vector<uint8_t> req;
    req.reserve(12U + (static_cast<size_t>(count) * SGLANG_KVCACHE_KEY_BYTES));
    append_u32(req, page_bytes);
    append_u32(req, static_cast<uint32_t>(left));
    append_u32(req, count);
    if (count > 0) {
        const size_t pos = req.size();
        const size_t bytes = static_cast<size_t>(count) * SGLANG_KVCACHE_KEY_BYTES;
        req.resize(pos + bytes);
        std::memcpy(req.data() + pos, keys, bytes);
    }
    std::vector<uint8_t> resp;
    status_out = call(kOpLoadPrepare, req, resp, err, deadline);
    if (status_out != SGLANG_KVCACHE_OK)
        return false;
    if (!parse_slots(resp, count, out, err)) {
        status_out = SGLANG_KVCACHE_ERROR;
        return close(), false;
    }
    return true;
}

bool UnixClient::load_commit(uint64_t txn_id, RpcDeadline deadline, uint32_t& released_out,
                             std::string& err) {
    std::vector<uint8_t> req;
    req.reserve(8);
    append_u64(req, txn_id);
    std::vector<uint8_t> resp;
    if (call(kOpLoadCommit, req, resp, err, deadline) != SGLANG_KVCACHE_OK)
        return false;
    size_t off = 0;
    if (!read_u32(resp.data(), resp.size(), off, released_out) || off != resp.size()) {
        err = "Malformed OP_LOAD_COMMIT response";
        return close(), false;
    }
    return true;
}

ClearResult UnixClient::clear(ClearRequest req, std::string& err) {
    timed_out_ = false;
    const auto start = std::chrono::steady_clock::now();
    const auto idle = std::chrono::milliseconds(req.timeout_ms);
    const auto limit = start + kClearMaxIntervals * idle;
    FrameIO io{fd_, start + idle, err, timed_out_};
    if (!io.send_request(kOpClear, {}))
        return close(), ClearResult::uncertain;
    ClearProgress disk;
    ClearProgress dram;
    std::vector<uint8_t> resp;
    uint32_t status = 0;
    for (;;) {
        if (!io.receive(kOpClear, status, resp))
            return close(), ClearResult::uncertain;
        bool progress = false;
        if (status == kClearDiskProgress && dram.total == 0)
            progress = disk.advance(resp, req.disk_slots);
        else if (status == kClearDramProgress && disk.completed == disk.total)
            progress = dram.advance(resp, req.dram_slots);
        if (!progress)
            break;
        const auto now = std::chrono::steady_clock::now();
        if (now >= io.deadline) {
            err = "LMCache clear timed out";
            timed_out_ = true;
            return close(), ClearResult::uncertain;
        }
        io.deadline = std::min(limit, now + idle);
    }
    size_t off = 0;
    uint64_t generation = 0;
    if (read_u64(resp.data(), resp.size(), off, generation) && off == resp.size()) {
        if (status == kStatusOk && disk.completed == disk.total && dram.completed == dram.total &&
            generation != 0 && generation - 1 == req.generation)
            return ClearResult::cleared;
        if (status == kClearRetry && dram.total == 0 && generation == req.generation &&
            (disk.total == 0 || disk.completed < disk.total)) {
            err = "LMCache disk deletion failed during clear";
            return ClearResult::retry;
        }
    }
    err = "Invalid LMCache clear progress or generation";
    return close(), ClearResult::uncertain;
}

std::optional<std::string> UnixClient::stats_json(std::string& err) {
    std::vector<uint8_t> resp;
    if (call(kOpStats, {}, resp, err) != SGLANG_KVCACHE_OK)
        return std::nullopt;
    return std::string(reinterpret_cast<const char*>(resp.data()), resp.size());
}
}
