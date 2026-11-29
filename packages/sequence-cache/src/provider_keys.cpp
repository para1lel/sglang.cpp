#include "sglang/sequence_cache/detail/provider.h"

#include "sglang/sequence_cache/detail/provider_methods.h"

#include <algorithm>

SglangCacheKeysV1::SglangCacheKeysV1(sglang::cache::Provider& provider,
                                     std::shared_ptr<sglang::cache::PrefixCacheKeys> keys)
    : ProviderRef(provider), keys(std::move(keys)) {
}

namespace sglang::cache {

int create_keys(void* context, const SglangCacheKeysInitV1* init, SglangCacheKeysV1** result,
                SglangErrorV1* error) try {
    if (context == nullptr || init == nullptr || result == nullptr)
        throw std::invalid_argument("Missing sequence-cache key arguments");
    *result = new SglangCacheKeysV1(*static_cast<Provider*>(context),
                                    std::make_shared<PrefixCacheKeys>(*init));
    return 0;
} catch (...) {
    return current_failure(error);
}

int fork_keys(const SglangCacheKeysV1* keys, SglangCacheKeysV1** result, SglangErrorV1* error) try {
    if (keys == nullptr || result == nullptr)
        throw std::invalid_argument("Missing sequence-cache fork arguments");
    *result = new SglangCacheKeysV1(keys->provider, std::make_shared<PrefixCacheKeys>(keys->keys));
    return 0;
} catch (...) {
    return current_failure(error);
}

void retain_keys(const SglangCacheKeysV1* keys) {
    keys->refs.fetch_add(1, std::memory_order_relaxed);
}

void release_keys(const SglangCacheKeysV1* keys) {
    if (keys != nullptr && keys->refs.fetch_sub(1, std::memory_order_acq_rel) == 1)
        delete keys;
}

int append_key(const SglangCacheKeysV1* keys, int32_t token, SglangErrorV1* error) try {
    if (keys == nullptr)
        throw std::invalid_argument("Missing sequence-cache keys");
    keys->keys->append(token);
    return 0;
} catch (...) {
    return current_failure(error);
}

int32_t tokens(const SglangCacheKeysV1* keys, int32_t cacheable) {
    return cacheable != 0 ? keys->keys->cacheable_tokens() : keys->keys->tokens();
}

int key(const SglangCacheKeysV1* keys, int32_t end, char output[64], SglangErrorV1* error) try {
    if (keys == nullptr || output == nullptr)
        throw std::invalid_argument("Missing sequence-cache key output");
    const auto digest = keys->keys->key(end);
    if (digest.empty())
        return SGLANG_CACHE_MISS;
    std::ranges::copy(digest, output);
    return 0;
} catch (...) {
    return current_failure(error);
}

int32_t matches_rank(const SglangCacheKeysV1* keys, int32_t world_size, int32_t rank) {
    return static_cast<int32_t>(keys != nullptr && keys->keys->matches_rank(world_size, rank));
}

int32_t same_prefix(const SglangCacheKeysV1* first, const SglangCacheKeysV1* second, int32_t end) {
    return static_cast<int32_t>(first != nullptr && second != nullptr &&
                                &first->provider == &second->provider &&
                                first->keys->same_prefix(*second->keys, end));
}

}
