#include "sglang/runtime/cache/prefix_payload.h"

#include <array>
#include <stdexcept>

namespace sglang::decoder {

PrefixCacheKeys::PrefixCacheKeys(const std::shared_ptr<const PrefixCacheKeys>& prefix)
    : binding_(prefix->binding_) {
    SglangErrorV1 error{};
    const auto& api = sequence_cache_api(binding_);
    SglangCacheKeysV1* keys = nullptr;
    check_cache_status(api.fork_keys(prefix->keys_, &keys, &error), error);
    keys_ = keys;
}

PrefixCacheKeys::PrefixCacheKeys(const SglangCacheKeysV1* keys, SglangCapabilityV1 binding)
    : binding_(sequence_cache_binding(binding)), keys_(keys) {
    if (keys == nullptr)
        throw std::invalid_argument("Missing prefix-cache key handle");
    sequence_cache_api(binding_).retain_keys(keys_);
}

PrefixCacheKeys::~PrefixCacheKeys() {
    sequence_cache_api(binding_).release_keys(keys_);
}

const SglangCacheKeysV1* PrefixCacheKeys::handle() const noexcept {
    return keys_;
}

SglangCapabilityV1 PrefixCacheKeys::binding() const noexcept {
    return binding_;
}

bool PrefixCacheKeys::matches_rank(int world_size, int rank) const {
    return sequence_cache_api(binding_).matches_rank(keys_, world_size, rank) != 0;
}

bool PrefixCacheKeys::same_prefix(const PrefixCacheKeys& other, int end) const {
    return binding_.api == other.binding_.api && binding_.context == other.binding_.context &&
           sequence_cache_api(binding_).same_prefix(keys_, other.keys_, end) != 0;
}

std::string PrefixCacheKeys::key(int end) const {
    SglangErrorV1 error{};
    std::array<char, 64> value{};
    const auto status = sequence_cache_api(binding_).key(keys_, end, value.data(), &error);
    if (status == SGLANG_CACHE_MISS)
        return {};
    check_cache_status(status, error);
    return {value.data(), value.size()};
}

void PrefixCacheKeys::append(int token) {
    SglangErrorV1 error{};
    check_cache_status(sequence_cache_api(binding_).append_key(keys_, token, &error), error);
}

int PrefixCacheKeys::tokens() const {
    return sequence_cache_api(binding_).tokens(keys_, 0);
}

int PrefixCacheKeys::cacheable_tokens() const {
    return sequence_cache_api(binding_).tokens(keys_, 1);
}

}
