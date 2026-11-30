#include "sglang/sequence_cache/detail/lmcache_pidfd.h"

#include "sglang/sequence_cache/detail/lmcache_client.h"
#include "sglang/sequence_cache/detail/wire_types.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <poll.h>
#include <span>
#include <stdexcept>
#include <string_view>
#include <sys/socket.h>
#include <sys/un.h>
#include <type_traits>
#include <unistd.h>
#include <utility>

namespace sglang::cache {
namespace {

using Clock = std::chrono::steady_clock;
constexpr std::string_view magic = "SLC3";
constexpr std::string_view daemon_version = "0.5.8+native-v5";
constexpr std::size_t max_record = std::size_t{1} << 30;
constexpr std::uint64_t max_allocation = std::uint64_t{1} << 40;
constexpr std::uint32_t mapped_pages_flag = std::uint32_t{1} << 31;
constexpr std::size_t max_metadata = std::size_t{64} << 20;
constexpr std::size_t max_keys = std::size_t{1} << 20;
constexpr std::size_t max_error = 1024;
constexpr std::size_t max_namespace = 128;
constexpr std::uint64_t error_status = 2;
constexpr std::uint64_t active_status = 4;
constexpr std::size_t receipt_size = 28;
constexpr std::size_t admission_size = 36;
constexpr std::size_t header_size = 16;
constexpr unsigned int process_exit_events = POLLIN | POLLHUP;
enum class Operation {
    ready = 1,
    lookup = 2,
    reset = 5,
    lease = 8,
    lookup_prefix = 9,
    retrieve = 10,
    store = 11,
};

[[noreturn]] void transport_error(std::string detail) {
    throw std::runtime_error("LMCache: " + std::move(detail));
}

[[noreturn]] void socket_error(std::string_view operation) {
    const int error = errno;
    transport_error(std::string(operation) + ": " + std::strerror(error));
}

void encode_number(char* output, std::size_t width, std::uint64_t value) {
    while (width != 0) {
        output[--width] = static_cast<char>(value & 0xff);
        value >>= 8;
    }
}

std::uint64_t decode_number(std::string_view input) {
    std::uint64_t value = 0;
    for (const unsigned char byte : input)
        value = (value << 8) | byte;
    return value;
}

void append_number(std::string& output, std::size_t width, std::uint64_t value) {
    const std::size_t offset = output.size();
    output.resize(offset + width);
    encode_number(output.data() + offset, width, value);
}

void append_key(std::string& output, const LmCacheKey& key) {
    const int family = static_cast<int>(key.family);
    if (family < 1 || family > 3 || key.identity.empty() || key.identity.size() > 65535) {
        throw std::invalid_argument("Invalid LMCache record key");
    }
    if (output.size() + 3 + key.identity.size() > max_metadata) {
        throw std::invalid_argument("LMCache lookup metadata is too large");
    }
    append_number(output, 1, family);
    append_number(output, 2, key.identity.size());
    output += key.identity;
}

class FileDescriptor {
  public:
    FileDescriptor(int value, std::string_view operation) : value_(value) {
        if (value_ < 0)
            socket_error(operation);
    }
    ~FileDescriptor() {
        close(value_);
    }
    FileDescriptor(const FileDescriptor&) = delete;
    FileDescriptor& operator=(const FileDescriptor&) = delete;
    FileDescriptor(FileDescriptor&&) = delete;
    FileDescriptor& operator=(FileDescriptor&&) = delete;
    int get() const {
        return value_;
    }

  private:
    int value_;
};

class Connection {
  public:
    explicit Connection(const LmCacheConfig& config, int stop_fd = -1)
        : deadline_(Clock::now() + std::chrono::milliseconds(config.timeout_ms)),
          fd_(socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0), "socket"),
          stop_fd_(stop_fd) {
        sockaddr_un address{};
        address.sun_family = AF_UNIX;
        std::memcpy(address.sun_path, config.endpoint.c_str(), config.endpoint.size() + 1);
        connect_to(address);
        struct ucred credentials{};
        socklen_t size = sizeof(credentials);
        if (getsockopt(fd_.get(), SOL_SOCKET, SO_PEERCRED, &credentials, &size) != 0)
            socket_error("peer credentials");
        if (size != sizeof(credentials) || credentials.uid != geteuid())
            transport_error("unexpected daemon user");
    }

    void disconnect() const noexcept {
        shutdown(fd_.get(), SHUT_RDWR);
    }

    void request(Operation op, std::string_view metadata) const {
        std::array<char, header_size> header{};
        std::copy(magic.begin(), magic.end(), header.begin());
        encode_number(header.data() + 4, 4, static_cast<unsigned>(op));
        encode_number(header.data() + 8, 8, metadata.size());
        send_all({header.data(), header.size()});
        send_all(metadata);
    }

    std::pair<std::uint64_t, std::uint64_t> response_header() const {
        std::array<char, header_size> header{};
        read_all(header);
        const std::string_view frame(header.data(), header.size());
        if (frame.substr(0, 4) != magic)
            transport_error("invalid daemon frame");
        const auto status = decode_number(frame.substr(4, 4));
        const auto size = decode_number(frame.substr(8, 8));
        if (status == error_status && size <= max_error) {
            std::string detail(size, '\0');
            read_all(detail);
            transport_error(std::move(detail));
        }
        return {status, size};
    }

    void response(std::size_t expected) const {
        const auto [status, size] = response_header();
        if (status != 0 || size != expected)
            transport_error("invalid daemon response");
    }

    LmCacheStatus transfer_response(LmCacheReceipt* receipt) const {
        const auto [status, size] = response_header();
        if (status == 1 && size == 0)
            return LmCacheStatus::miss;
        if (status == 3 && size == 0)
            return LmCacheStatus::declined;
        if (status != 0 || size != receipt_size)
            transport_error("invalid GPU transfer response");
        std::array<char, receipt_size> raw{};
        read_all(raw);
        if (receipt != nullptr) {
            const std::string_view frame(raw.data(), raw.size());
            for (std::size_t family = 0; family < receipt->bytes.size(); ++family)
                receipt->bytes[family] = decode_number(frame.substr(8 * family, 8));
            receipt->gqa_written_tokens =
                static_cast<std::uint32_t>(decode_number(frame.substr(24)));
        }
        return LmCacheStatus::complete;
    }

    void read_all(std::span<char> bytes) const {
        transfer_all(bytes);
    }

    void arm_transfer(int process_fd) {
        if (stop_fd_ >= 0)
            wait_for(POLLOUT);
        send_all({"\1", 1});
        deadline_ = Clock::time_point::max();
        process_fd_ = process_fd;
    }

  private:
    void connect_to(const sockaddr_un& address) const {
        for (;;) {
            check_deadline();
            if (connect(fd_.get(), reinterpret_cast<const sockaddr*>(&address), sizeof(address)) ==
                0)
                return;
            if (errno == EINTR)
                continue;
            if (errno != EINPROGRESS && errno != EALREADY)
                socket_error("connect");
            wait_for(POLLOUT);
            int error = 0;
            socklen_t size = sizeof(error);
            if (getsockopt(fd_.get(), SOL_SOCKET, SO_ERROR, &error, &size) != 0) {
                socket_error("connect status");
            }
            if (error == 0)
                return;
            errno = error;
            socket_error("connect");
        }
    }

    void send_all(std::string_view bytes) const {
        transfer_all(std::span(bytes.data(), bytes.size()));
    }

    template <typename Byte> void transfer_all(std::span<Byte> bytes) const {
        constexpr bool writing = std::is_const_v<Byte>;
        constexpr auto closed = writing ? "daemon stopped receiving" : "daemon closed connection";
        constexpr auto operation = writing ? "send" : "receive";
        constexpr short events = writing ? POLLOUT : POLLIN;
        const auto transfer = [&](std::span<Byte> remaining) {
            if constexpr (writing)
                return send(fd_.get(), remaining.data(), remaining.size(), MSG_NOSIGNAL);
            else
                return recv(fd_.get(), remaining.data(), remaining.size(), 0);
        };
        while (!bytes.empty()) {
            check_deadline();
            const auto count = transfer(bytes);
            if (count == 0)
                transport_error(closed);
            if (count < 0) {
                if (errno == EINTR)
                    continue;
                if (errno != EAGAIN && errno != EWOULDBLOCK)
                    socket_error(operation);
                wait_for(events);
                continue;
            }
            bytes = bytes.subspan(static_cast<std::size_t>(count));
        }
    }

    void check_deadline(Clock::time_point now = Clock::now()) const {
        if (now >= deadline_)
            transport_error("daemon request timed out");
    }

    void wait_for(short events) const {
        std::array wake{
            pollfd{fd_.get(), events, 0},
            pollfd{process_fd_, POLLIN, 0},
            pollfd{stop_fd_, POLLIN, 0},
        };
        for (;;) {
            const auto now = Clock::now();
            check_deadline(now);
            const int timeout =
                deadline_ == Clock::time_point::max()
                    ? -1
                    : static_cast<int>(
                          std::chrono::ceil<std::chrono::milliseconds>(deadline_ - now).count());
            const int status = poll(wake.data(), wake.size(), timeout);
            if (status > 0) {
                if (wake[2].revents != 0)
                    transport_error("restore stopped");
                if (wake[0].revents != 0)
                    return;
                if ((static_cast<unsigned int>(wake[1].revents) & process_exit_events) != 0)
                    transport_error("daemon process exited");
            }
            if (status < 0 && errno != EINTR)
                socket_error("poll");
        }
    }

    Clock::time_point deadline_;
    FileDescriptor fd_;
    int process_fd_ = -1;
    int stop_fd_;
};

std::string request_prefix(const LmCacheConfig& config) {
    std::string metadata;
    append_number(metadata, 2, config.name_space.size());
    metadata += config.name_space;
    return metadata;
}

template <std::size_t N> void append_bytes(std::string& output, const std::uint8_t (&bytes)[N]) {
    output.append(reinterpret_cast<const char*>(bytes), N);
}

template <std::size_t N>
void append_bytes(std::string& output, const std::array<std::uint8_t, N>& bytes) {
    output.append(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

void append_address(std::string& output, const PrefixDeviceAddress& address) {
    append_number(output, 4, address.allocation);
    append_number(output, 8, address.offset);
}

void append_mxfp8(std::string& output, const PrefixCacheKeys& keys, const PrefixDeviceMxfp8& view,
                  int layers, bool draft) {
    constexpr int chunk = prefix_gqa_chunk_tokens;
    const std::span page_map(view.physical_pages, view.physical_page_count);
    const int max_native_tokens = keys.max_tokens();
    const int last_page = view.end > 0 ? 1 + ((view.end - 1) / mxfp8_page_size) : 0;
    const int mapped_count = last_page - (view.begin / mxfp8_page_size);
    const bool valid_shape =
        view.end == 0 || (view.begin < view.end && view.layers == layers && view.page_count > 0 &&
                          view.kv_heads > 0 && view.kv_heads <= 128);
    const bool valid_map =
        page_map.empty()
            ? view.end == 0 || (view.page_count >= last_page &&
                                view.page_count <= max_native_tokens / mxfp8_page_size)
            : mapped_count > 0 && page_map.size() == static_cast<std::size_t>(mapped_count);
    if (view.begin < 0 || view.begin > view.end || view.end > max_native_tokens ||
        view.begin % chunk != 0 || !valid_shape || !valid_map ||
        (view.end != 0 && view.end > keys.cacheable_tokens() - static_cast<int>(draft))) {
        throw std::invalid_argument("Invalid native MXFP8 transfer extent");
    }
    append_number(output, 4, view.begin);
    append_number(output, 4, view.end);
    if (view.end == 0)
        return;
    append_number(output, 4, view.kv_heads);
    append_number(output, 4,
                  static_cast<std::uint32_t>(view.page_count) |
                      (page_map.empty() ? 0 : mapped_pages_flag));
    for (const auto& plane : view.planes)
        append_address(output, plane);
    for (const auto page : page_map) {
        if (page < 0 || page >= view.page_count) {
            throw std::invalid_argument("Invalid native MXFP8 physical page");
        }
        append_number(output, 4, static_cast<std::uint32_t>(page));
    }
    for (int begin = view.begin; begin < view.end; begin += chunk) {
        output += keys.key(std::min(begin + chunk, view.end) + static_cast<int>(draft));
    }
}

void append_gdn(std::string& output, const PrefixCacheKeys& keys, const PrefixDeviceGdn& view) {
    if (view.end < 0 || view.end % prefix_gdn_checkpoint_tokens != 0 ||
        view.end > keys.cacheable_tokens()) {
        throw std::invalid_argument("Invalid native GDN endpoint");
    }
    append_number(output, 4, view.end);
    if (view.end == 0)
        return;
    output += keys.key(view.end);
    for (const auto& plane : view.planes) {
        if (plane.bytes == 0 || plane.bytes > max_record) {
            throw std::invalid_argument("Invalid native GDN operand size");
        }
        append_address(output, plane.address);
        append_number(output, 8, plane.bytes);
    }
}

std::string encode_transfer(const LmCacheConfig& config, const PrefixCacheKeys& keys,
                            const PrefixDeviceTransfer& view) {
    if (view.allocation_count == 0 || view.allocation_count > 64 ||
        (view.gqa.end == 0 && view.draft.end == 0 && view.gdn.end == 0)) {
        throw std::invalid_argument("Invalid native LMCache transfer");
    }
    auto output = request_prefix(config);
    append_bytes(output, view.device);
    append_bytes(output, view.ready_event);
    append_number(output, 4, view.allocation_count);
    for (const auto& allocation : std::span(view.allocations, view.allocation_count)) {
        if (allocation.bytes == 0 || allocation.bytes > max_allocation) {
            throw std::invalid_argument("Invalid GPU allocation size");
        }
        append_bytes(output, allocation.handle);
        append_number(output, 8, allocation.bytes);
    }
    append_mxfp8(output, keys, view.gqa, keys.target_layers(), false);
    append_mxfp8(output, keys, view.draft, 1, true);
    append_gdn(output, keys, view.gdn);
    return output;
}

void append_retention(std::string& output, const PrefixCacheKeys& keys,
                      const PrefixDeviceTransfer& transfer) {
    const auto count = transfer.retention_endpoint_count;
    const bool draft = transfer.retention_requires_draft != 0;
    if (count > prefix_prefill_retention_limit || (count == 0 && draft)) {
        throw std::invalid_argument("Invalid native LMCache retention count");
    }
    append_number(output, 1, count);
    append_number(output, 1, static_cast<std::uint64_t>(draft));
    int last = 0;
    for (std::size_t index = 0; index < count; ++index) {
        const int end = transfer.retention_endpoints[index];
        if (end <= last || end >= transfer.gdn.end || end > keys.cacheable_tokens() ||
            end % prefix_gdn_checkpoint_tokens != 0) {
            throw std::invalid_argument("Invalid native LMCache retention endpoint");
        }
        append_number(output, 4, end);
        output += keys.key(end);
        last = end;
    }
    constexpr int chunk = prefix_gqa_chunk_tokens;
    const auto append_missing = [&](const PrefixDeviceMxfp8& view, int shift) {
        for (int rows = chunk; rows + shift < last; rows += chunk) {
            if (rows <= view.begin || rows > view.end)
                output += keys.key(rows + shift);
        }
    };
    append_missing(transfer.gqa, 0);
    if (draft)
        append_missing(transfer.draft, 1);
}

class GpuLease {
  public:
    explicit GpuLease(const Connection& connection)
        : pidfd_(open_process(connection, admission_), "open daemon pidfd") {
    }

    int process_fd() const {
        return pidfd_.get();
    }

    void wait_for_release(const LmCacheConfig& config) const noexcept {
        std::array<char, 2 + max_namespace + 32> body{};
        encode_number(body.data(), 2, config.name_space.size());
        auto* next = std::copy(config.name_space.begin(), config.name_space.end(), body.data() + 2);
        const auto* end = std::copy_n(admission_.begin(), 32, next);
        const std::string_view metadata(body.data(), end - body.data());
        for (;;) {
            pollfd process{pidfd_.get(), POLLIN, 0};
            if (poll(&process, 1, 100) > 0 &&
                (static_cast<unsigned int>(process.revents) & process_exit_events) != 0) {
                return;
            }
            if (released(config, metadata))
                return;
        }
    }

  private:
    static int open_process(const Connection& connection, std::span<char> admission) {
        connection.read_all(admission);
        const auto pid = decode_number(std::string_view(admission.data() + 32, 4));
        if (pid == 0 || pid > 0x7fffffff)
            transport_error("invalid daemon process ID");
        return sglang_lmcache_pidfd_open(static_cast<pid_t>(pid));
    }

    static bool released(const LmCacheConfig& config, std::string_view metadata) noexcept {
        try {
            const Connection status(config);
            status.request(Operation::lease, metadata);
            const auto [state, bytes] = status.response_header();
            return state == 0 && bytes == 0;
        } catch (const std::exception&) {
            return false;
        }
    }

    std::array<char, admission_size> admission_{};
    FileDescriptor pidfd_;
};

LmCacheStatus transfer_records(const LmCacheConfig& config, Operation operation,
                               std::string_view metadata, LmCacheReceipt* receipt,
                               int stop_fd = -1) {
    if (receipt != nullptr)
        *receipt = {};
    Connection connection(config, stop_fd);
    connection.request(operation, metadata);
    const auto [admission, size] = connection.response_header();
    if (admission == 3 && size == 0)
        return LmCacheStatus::declined;
    if (admission != active_status || size != admission_size) {
        transport_error("GPU transfer admission rejected");
    }
    const GpuLease lease(connection);
    connection.arm_transfer(lease.process_fd());
    try {
        return connection.transfer_response(receipt);
    } catch (...) {
        connection.disconnect();
        lease.wait_for_release(config);
        throw;
    }
}

}

LmCacheClient::LmCacheClient(LmCacheConfig config) : config_(std::move(config)) {
    constexpr std::string_view namespace_characters =
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-";
    if (config_.endpoint.empty() || config_.endpoint.front() != '/' ||
        config_.endpoint.find('\0') != std::string::npos ||
        config_.endpoint.size() >= sizeof(sockaddr_un::sun_path) || config_.timeout_ms <= 0 ||
        config_.name_space.empty() || config_.name_space.size() > max_namespace ||
        config_.name_space.find_first_not_of(namespace_characters) != std::string::npos) {
        throw std::invalid_argument("Invalid LMCache endpoint, namespace, or timeout");
    }
}

bool LmCacheClient::ready() const {
    return ready({});
}

bool LmCacheClient::ready(const std::vector<std::array<std::uint8_t, 16>>& devices) const {
    const Connection connection(config_);
    auto metadata = request_prefix(config_);
    for (const auto& device : devices)
        append_bytes(metadata, device);
    connection.request(Operation::ready, metadata);
    const auto [status, size] = connection.response_header();
    if (!devices.empty() && status == 3 && size == 0)
        return false;
    if (status != 0 || size != daemon_version.size())
        transport_error("unsupported daemon version");
    std::array<char, daemon_version.size()> version{};
    connection.read_all(version);
    if (std::string_view(version.data(), version.size()) != daemon_version)
        transport_error("unsupported daemon version");
    return true;
}

std::vector<bool> LmCacheClient::lookup(const std::vector<LmCacheKey>& keys) const {
    if (keys.empty())
        return {};
    if (keys.size() > max_keys)
        throw std::invalid_argument("Too many LMCache lookup keys");
    std::string metadata = request_prefix(config_);
    append_number(metadata, 4, keys.size());
    for (const auto& key : keys)
        append_key(metadata, key);
    const Connection connection(config_);
    connection.request(Operation::lookup, metadata);
    connection.response(keys.size());
    std::vector<char> raw(keys.size());
    connection.read_all(raw);
    std::vector<bool> found;
    found.reserve(keys.size());
    for (const auto byte : raw) {
        if (byte != '\0' && byte != '\1')
            transport_error("invalid lookup result");
        found.push_back(byte != 0);
    }
    return found;
}

LmCachePrefixDetail LmCacheClient::lookup_prefix(const PrefixCacheKeys& keys, bool draft) const {
    const int limit = keys.cacheable_tokens();
    if (limit <= 0)
        return {};
    const auto count = static_cast<std::size_t>(limit);
    constexpr std::size_t digest_bytes = 64;
    auto metadata = request_prefix(config_);
    if (count > static_cast<std::size_t>(keys.max_tokens()) ||
        count > (max_metadata - metadata.size() - 5) / digest_bytes) {
        throw std::invalid_argument("Invalid LMCache prefix lookup metadata");
    }
    append_number(metadata, 4, count);
    append_number(metadata, 1, static_cast<std::uint64_t>(draft));
    keys.append_hex_keys(metadata);
    const Connection connection(config_);
    connection.request(Operation::lookup_prefix, metadata);
    const auto [status, size] = connection.response_header();
    constexpr std::size_t lead = 12;
    constexpr std::size_t entry = 5;
    if (status != 0 || size < lead || (size - lead) % entry != 0 || (size - lead) / entry > count) {
        transport_error("invalid LMCache prefix coverage inventory frame");
    }
    std::string raw(size, '\0');
    connection.read_all(raw);
    const std::string_view frame(raw.data(), raw.size());
    const auto gqa = decode_number(frame.substr(0, 4));
    const auto draft_rows = decode_number(frame.substr(4, 4));
    const auto listed = decode_number(frame.substr(8, 4));
    if (gqa > count || (draft_rows != 0 && (!draft || draft_rows >= count)) ||
        listed != (frame.size() - lead) / entry) {
        transport_error("invalid prefix coverage inventory");
    }
    LmCachePrefixDetail detail{static_cast<int>(gqa), {}, static_cast<int>(draft_rows)};
    detail.endpoints.reserve(std::min<std::size_t>(listed, count / prefix_gdn_checkpoint_tokens));
    auto previous = count + 1;
    for (std::size_t index = 0; index < listed; ++index) {
        const auto offset = lead + (index * entry);
        const auto end = decode_number(frame.substr(offset, 4));
        const auto draft_ok = decode_number(frame.substr(offset + 4, 1));
        if (end == 0 || end >= previous || draft_ok > 1 || (!draft && draft_ok != 0) ||
            (draft && end == 1 && draft_ok == 0)) {
            transport_error("invalid prefix coverage inventory");
        }
        previous = end;
        if (end % prefix_gdn_checkpoint_tokens == 0)
            detail.endpoints.push_back({static_cast<int>(end), draft_ok != 0});
    }
    return detail;
}

std::string LmCacheClient::prepare_store(const PrefixCacheKeys& keys,
                                         const PrefixDeviceTransfer& transfer) const {
    auto metadata = encode_transfer(config_, keys, transfer);
    append_retention(metadata, keys, transfer);
    return metadata;
}

LmCacheStatus LmCacheClient::store(const PrefixCacheKeys& keys,
                                   const PrefixDeviceTransfer& transfer,
                                   LmCacheReceipt* receipt) const {
    return store_prepared(prepare_store(keys, transfer), receipt);
}

LmCacheStatus LmCacheClient::store_prepared(std::string_view metadata, LmCacheReceipt* receipt,
                                            int stop_fd) const {
    return transfer_records(config_, Operation::store, metadata, receipt, stop_fd);
}

LmCacheStatus LmCacheClient::retrieve(const PrefixCacheKeys& keys,
                                      const PrefixDeviceTransfer& transfer, LmCacheReceipt* receipt,
                                      int stop_fd) const {
    return transfer_records(config_, Operation::retrieve, encode_transfer(config_, keys, transfer),
                            receipt, stop_fd);
}

void LmCacheClient::reset() const {
    const Connection connection(config_);
    connection.request(Operation::reset, request_prefix(config_));
    connection.response(0);
}

}
