#pragma once

#include "sglang/sequence_cache_api.h"

#include <string_view>

namespace sglang::decoder {

class SequenceCacheScope {
  public:
    explicit SequenceCacheScope(SglangCapabilityV1 binding = SglangCapabilityV1{},
                                std::string_view semantics = std::string_view{});
    ~SequenceCacheScope();
    SequenceCacheScope(const SequenceCacheScope&) = delete;
    SequenceCacheScope& operator=(const SequenceCacheScope&) = delete;
    SequenceCacheScope(SequenceCacheScope&&) = delete;
    SequenceCacheScope& operator=(SequenceCacheScope&&) = delete;

  private:
    SglangCapabilityV1 previous_;
    std::string_view semantics_;
};

SglangCapabilityV1 sequence_cache_binding(SglangCapabilityV1 requested = SglangCapabilityV1{});
std::string_view sequence_cache_semantics() noexcept;
const SglangSequenceCacheV1& sequence_cache_api(SglangCapabilityV1 binding);
SglangStringV1 cache_string(std::string_view text) noexcept;
void check_cache_status(int status, const SglangErrorV1& error);

}
