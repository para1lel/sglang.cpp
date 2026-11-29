#pragma once

#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace sglang::server {

struct BatchTopology {
    int dp_size;
    int tp_size;
    int pp_size;

    int device_count() const noexcept;
};

inline constexpr BatchTopology single_device_batch_topology{1, 1, 1};

struct LmCacheMetrics {
    bool enabled = false;
    bool available = false;
    std::uint64_t lookup_misses = 0;
    std::uint64_t io_errors = 0;
    std::uint64_t stores = 0;
    std::uint64_t prefill_checkpoint_stores = 0;
    std::uint64_t prefill_checkpoint_failures = 0;
    std::uint64_t declined_stores = 0;
    std::uint64_t pending_stores = 0;
    std::uint64_t gqa_written_tokens = 0;
    std::uint64_t gqa_read_bytes = 0, gdn_read_bytes = 0, draft_read_bytes = 0;
    std::uint64_t gqa_written_bytes = 0, gdn_written_bytes = 0, draft_written_bytes = 0;
    std::uint64_t lookup_ns = 0;
    std::uint64_t write_ns = 0;
    std::uint64_t restore_ns = 0;
    int world_size = 1;
    std::vector<std::uint64_t> rank_stores;
    std::vector<std::uint64_t> rank_restores;
    std::vector<std::array<std::uint64_t, 3>> rank_read_bytes;
    std::vector<std::array<std::uint64_t, 3>> rank_written_bytes;
};

class CacheResetUnavailable : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

}
