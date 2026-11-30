#include "sglang/sequence_cache/detail/provider.h"

#include "sglang/sequence_cache/detail/provider_methods.h"

#include <cstring>
#include <algorithm>
#include <stdexcept>

namespace sglang::cache {

ProviderRef::ProviderRef(Provider& provider) : provider(provider) {
    provider.live.fetch_add(1, std::memory_order_relaxed);
}

ProviderRef::~ProviderRef() {
    provider.live.fetch_sub(1, std::memory_order_release);
}

int failure(SglangErrorV1* error, const char* message, int code) noexcept {
    if (error != nullptr) {
        const auto size = std::min(std::strlen(message), sizeof(error->message) - 1);
        std::memcpy(error->message, message, size);
        error->message[size] = '\0';
    }
    return code;
}

int current_failure(SglangErrorV1* error) noexcept {
    try {
        throw;
    } catch (const CapacityError& exception) {
        return failure(error, exception.what(),
                       exception.retryable ? SGLANG_CACHE_BUSY : SGLANG_CACHE_CAPACITY);
    } catch (const CheckpointLoanError& exception) {
        return failure(error, exception.what(), SGLANG_CACHE_LOAN_ERROR);
    } catch (const std::exception& exception) {
        return failure(error, exception.what());
    } catch (...) {
        return failure(error, "Unknown sequence-cache error");
    }
}

void require(bool valid, const char* message) {
    if (!valid)
        throw std::invalid_argument(message);
}

SglangStringV1 view(std::string_view text) noexcept {
    return {text.data(), text.size()};
}

constinit const SglangSequenceCacheV1 api{
    .struct_size = sizeof(SglangSequenceCacheV1),
    .compatibility = compatibility,
    .create_keys = create_keys,
    .fork_keys = fork_keys,
    .retain_keys = retain_keys,
    .release_keys = release_keys,
    .append_key = append_key,
    .tokens = tokens,
    .key = key,
    .matches_rank = matches_rank,
    .same_prefix = same_prefix,
    .create_lmcache = create_lmcache,
    .retain_lmcache = retain_lmcache,
    .release_lmcache = release_lmcache,
    .lmcache_ready = lmcache_ready,
    .lmcache_lookup = lmcache_lookup,
    .lmcache_lookup_prefix = lmcache_lookup_prefix,
    .lmcache_prepare = lmcache_prepare,
    .lmcache_store_prepared = lmcache_store_prepared,
    .lmcache_transfer = lmcache_transfer,
    .lmcache_metrics = lmcache_metrics,
    .lmcache_reset = lmcache_reset,
    .lmcache_world_size = lmcache_world_size,
    .create_pool = create_pool,
    .release_pool = release_pool,
    .pool_identity = pool_identity,
    .pool_slab = pool_slab,
    .pool_lookup = pool_lookup,
    .pool_lookup_checkpoint = pool_lookup_checkpoint,
    .pool_commit_lookup = pool_commit_lookup,
    .pool_reserve_pages = pool_reserve_pages,
    .pool_reserve_checkpoint = pool_reserve_checkpoint,
    .pool_notify = pool_notify,
    .pool_wait_checkpoint = pool_wait_checkpoint,
    .pool_publish_pages = pool_publish_pages,
    .pool_publish_checkpoint = pool_publish_checkpoint,
    .pool_stats = pool_stats,
    .pool_reset = pool_reset,
    .pool_quarantine = pool_quarantine,
    .slab_view = slab_view,
    .slab_copy_tail = slab_copy_tail,
    .retain_lease = retain_lease,
    .release_lease = release_lease,
    .pool_set_checkpoint_loans = pool_set_checkpoint_loans,
    .pool_restore_checkpoint_loan = pool_restore_checkpoint_loan,
};

#ifdef SGLANG_SEQUENCE_CACHE_BUILTIN
SglangCapabilityV1 builtin() {
    static Provider provider;
    return {&api, &provider};
}
#else
namespace {

int start([[maybe_unused]] const SglangHostV1* host,
          [[maybe_unused]] const SglangPluginArgsV1* args, void** instance, SglangErrorV1* error) {
    try {
        *instance = new Provider;
        return 0;
    } catch (const std::exception& exception) {
        return failure(error, exception.what());
    }
}

int stop(void* instance, SglangErrorV1* error) {
    auto* provider = static_cast<Provider*>(instance);
    if (provider->live.load(std::memory_order_acquire) != 0)
        return failure(error, "Sequence-cache provider still has live handles");
    provider->parked.reset();
    delete provider;
    return 0;
}

int get_capability(void* instance, const char* name, SglangCapabilityV1* result,
                   SglangErrorV1* error) {
    if (name == nullptr || std::strcmp(name, SGLANG_SEQUENCE_CACHE_CAPABILITY) != 0)
        return failure(error, "Unknown sequence-cache capability");
    *result = {&api, instance};
    return 0;
}

constexpr SglangCapabilitySpecV1 capabilities[]{
    {SGLANG_SEQUENCE_CACHE_CAPABILITY, SGLANG_SEQUENCE_CACHE_VERSION},
};

    #ifdef SGLANG_SEQUENCE_CACHE_CUDA
constexpr SglangDependencyV1 cuda_dependencies[]{{"sglang.execution.cuda", "^1.0.0"}};
constexpr const SglangDependencyV1* dependencies = cuda_dependencies;
constexpr std::size_t dependency_count = std::size(cuda_dependencies);
    #else
constexpr const SglangDependencyV1* dependencies = nullptr;
constexpr std::size_t dependency_count = 0;
    #endif

constexpr SglangPluginV1 descriptor{
    .abi_version = SGLANG_PLUGIN_ABI_V1,
    .struct_size = sizeof(SglangPluginV1),
    .name = "sequence-cache",
    .version = "1.0.1",
    .capabilities = capabilities,
    .capability_count = 1,
    .dependencies = dependencies,
    .dependency_count = dependency_count,
    .start = start,
    .stop = stop,
    .get_capability = get_capability,
    .validate_args = nullptr,
    .usage = nullptr,
};
}
#endif

}

#ifndef SGLANG_SEQUENCE_CACHE_BUILTIN
extern "C" const SglangPluginV1* sglang_plugin_v1() {
    return &sglang::cache::descriptor;
}
#endif
