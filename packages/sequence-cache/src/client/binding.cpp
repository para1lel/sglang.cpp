#include "sglang/runtime/cache/sequence_cache_binding.h"

#include <stdexcept>

#ifndef SGLANG_SEQUENCE_CACHE_RESOLVED_ONLY
namespace sglang::cache {
SglangCapabilityV1 builtin();
}
#endif

namespace sglang::decoder {
namespace {

struct BindingScope {
    SglangCapabilityV1 binding{};
    std::string_view semantics;
};

BindingScope& active_scope() {
    thread_local BindingScope scope;
    return scope;
}

}

SequenceCacheScope::SequenceCacheScope(SglangCapabilityV1 binding, std::string_view semantics)
    : previous_(active_scope().binding), semantics_(active_scope().semantics) {
    auto& scope = active_scope();
    scope.binding = sequence_cache_binding(binding);
    if (!semantics.empty())
        scope.semantics = semantics;
}

SequenceCacheScope::~SequenceCacheScope() {
    active_scope() = {previous_, semantics_};
}

SglangCapabilityV1 sequence_cache_binding(SglangCapabilityV1 requested) {
    if (requested.api != nullptr)
        return requested;
    const auto active = active_scope().binding;
    if (active.api != nullptr)
        return active;
#ifdef SGLANG_SEQUENCE_CACHE_RESOLVED_ONLY
    throw std::invalid_argument("Missing sequence-cache provider binding");
#else
    return cache::builtin();
#endif
}

std::string_view sequence_cache_semantics() noexcept {
    return active_scope().semantics;
}

const SglangSequenceCacheV1& sequence_cache_api(SglangCapabilityV1 binding) {
    const auto* api = static_cast<const SglangSequenceCacheV1*>(binding.api);
    if (api == nullptr ||
        api->struct_size < offsetof(SglangSequenceCacheV1, pool_set_checkpoint_loans))
        throw std::invalid_argument("Missing sequence-cache v1 capability");
    return *api;
}

SglangStringV1 cache_string(std::string_view text) noexcept {
    return {text.data(), text.size()};
}

void check_cache_status(int status, const SglangErrorV1& error) {
    if (status != 0)
        throw std::runtime_error(error.message);
}

}
