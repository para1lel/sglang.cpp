#pragma once

#include <stdexcept>

namespace sglang::server {

struct BatchTopology {
    int dp_size;
    int tp_size;
    int pp_size;

    int device_count() const noexcept;
};

inline constexpr BatchTopology single_device_batch_topology{1, 1, 1};

class CacheResetUnavailable : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

}
