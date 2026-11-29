#include "sglang/ops_sm100/detail/client/binding.h"

#include "sglang/ops/sm100_client.h"

namespace sglang::ops_sm100 {
namespace {

SglangCapabilityV1& provider() {
    static SglangCapabilityV1 capability{};
    return capability;
}

}

bool bind(const SglangCapabilityV1& capability) {
    const auto* table = static_cast<const SglangOpsSm100V1*>(capability.api);
    if (provider().api != nullptr || table == nullptr || table->struct_size < sizeof(*table) ||
        table->implementation == nullptr || table->numerical_semantics == nullptr ||
        table->numerical_semantics[0] == '\0' || table->embedding == nullptr ||
        table->embedding_rows == nullptr || table->decode_embedding == nullptr ||
        table->vision == nullptr || table->vision->struct_size < sizeof(*table->vision)) {
        return false;
    }
    const auto& vision = *table->vision;
    if (vision.cast_patches == nullptr || vision.linear == nullptr || vision.positions == nullptr ||
        vision.add == nullptr || vision.normalize == nullptr || vision.gelu == nullptr ||
        vision.make_rotary == nullptr || vision.rotate == nullptr || vision.attend == nullptr) {
        return false;
    }
    if (!valid_decode(table->decode) || !valid_gqa(table->gqa) || !valid_fp8(table->fp8) ||
        !valid_attention(table->attention) || !valid_text(table->text) ||
        !valid_projection(table->projection) || !valid_replay(table->replay) ||
        !valid_gdn(table->gdn) || !valid_prefill(table->prefill) || !valid_draft(table->draft) ||
        !valid_vocabulary(table->vocabulary) || !valid_verify(table->verify)) {
        return false;
    }
    provider() = capability;
    return true;
}

void unbind() {
    provider() = {};
}

const SglangOpsSm100V1* api() {
    return static_cast<const SglangOpsSm100V1*>(provider().api);
}

const SglangOpsSm100ContextV1* context() {
    return static_cast<const SglangOpsSm100ContextV1*>(provider().context);
}

}
