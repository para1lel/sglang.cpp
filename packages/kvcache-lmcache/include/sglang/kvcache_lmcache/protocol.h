#pragma once
#include "sglang/abi/kvcache.h"
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
namespace sglang::kvcache_lmcache {
inline constexpr uint32_t kProtoMaxPayloadBytes = 16U * 1024U * 1024U;
inline constexpr uint32_t kProtoMaxPages = (kProtoMaxPayloadBytes - 12U) / SGLANG_KVCACHE_KEY_BYTES;
inline constexpr uint32_t kProtoSlotReserved = 1U;
inline constexpr uint32_t kProtoSlotPresent = 2U;
inline constexpr uint32_t kProtoSlotHitL1 = 1U;
struct ShmSlot {
    uint64_t offset = 0;
    uint32_t length = 0;
    uint32_t flags = 0;
};
struct HelloInfo {
    uint64_t pool_size = 0;
    uint32_t align_bytes = 4096;
    std::string shm_name;
};
struct StorePrepareReply {
    uint64_t txn_id = 0;
    std::vector<ShmSlot> slots;
};
struct LoadPrepareReply {
    uint64_t txn_id = 0;
    std::vector<ShmSlot> slots;
};
class UnixClient {
  public:
    UnixClient() noexcept;
    ~UnixClient();
    UnixClient(const UnixClient&) = delete;
    UnixClient& operator=(const UnixClient&) = delete;
    UnixClient(UnixClient&& other) noexcept;
    UnixClient& operator=(UnixClient&& other) noexcept;
    bool connect(const std::string& socket_path, uint32_t timeout_ms, std::string& err);
    void close() noexcept;
    bool connected() const noexcept;
    bool timed_out() const noexcept;
    bool hello(HelloInfo& out, std::string& err);
    bool store_prepare(uint32_t page_bytes, const SglangKvKeyV1* keys, uint32_t count,
                       StorePrepareReply& out, std::string& err);
    bool store_commit(uint64_t txn_id, bool ok, uint32_t& committed_out, std::string& err);
    bool load_prepare(uint32_t page_bytes, uint32_t timeout_ms, const SglangKvKeyV1* keys,
                      uint32_t count, LoadPrepareReply& out, int32_t& status_out, std::string& err);
    bool load_commit(uint64_t txn_id, uint32_t& released_out, std::string& err);
    bool clear(uint64_t& new_salt_gen_out, std::string& err);
    std::optional<std::string> stats_json(std::string& err);

  private:
    int32_t call(uint16_t op, const std::vector<uint8_t>& req, std::vector<uint8_t>& resp,
                 std::string& err);
    int fd_ = -1;
    bool timed_out_ = false;
};
}
