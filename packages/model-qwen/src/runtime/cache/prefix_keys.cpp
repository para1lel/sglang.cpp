#include "sglang/decoder_media.h"
#include "sglang/runtime/backend/cuda_resources.h"
#include "sglang/runtime/cache/kv_residency_policy.h"
#include "sglang/runtime/cache/prefix_cache_layout.h"
#include "sglang/runtime/cache/prefix_payload.h"
#include "sglang/runtime/cache/prefix_residency.h"
#include "sglang/runtime/cache/prefix_snapshot.h"
#include "sglang/sha256.h"

#include <openssl/evp.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sglang::decoder {
namespace {

using Sz = std::size_t;
using Digest = std::array<char, 32>;
constexpr int kRows = QwenTextModel::max_position_embeddings;
constexpr int kTgtL = qwen_text_model.layer_count / qwen_text_model.full_attention_interval;
constexpr int kGdnL = qwen_text_model.layer_count - kTgtL;

void chk_cu(cudaError_t st, const char* op) {
    if (st != cudaSuccess)
        if (const auto r = cudaGetLastError(); !CudaError::terminal(st) && CudaError::terminal(r))
            st = r;
    check(st, op);
}

void d2d(void* dst, const void* src, Sz n, cudaStream_t s, const char* op) {
    chk_cu(cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToDevice, s), op);
}

void req(bool ok, const char* msg) {
    if (!ok)
        throw std::invalid_argument(msg);
}

struct DigestCtx {
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx;
    DigestCtx() : ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free) {
        const std::unique_ptr<EVP_MD, decltype(&EVP_MD_free)> md(
            EVP_MD_fetch(nullptr, "SHA256", nullptr), EVP_MD_free);
        if (!md || !ctx || EVP_DigestInit_ex2(ctx.get(), md.get(), nullptr) != 1)
            throw std::runtime_error("Cannot initialize prefix SHA-256 digest");
    }
    Digest hash(std::string_view b) const {
        Digest out{};
        unsigned len = 0;
        if (EVP_DigestInit_ex2(ctx.get(), nullptr, nullptr) != 1 ||
            EVP_DigestUpdate(ctx.get(), b.data(), b.size()) != 1 ||
            EVP_DigestFinal_ex(ctx.get(), reinterpret_cast<unsigned char*>(out.data()), &len) !=
                1 ||
            len != out.size())
            throw std::runtime_error("Cannot compute prefix SHA-256 digest");
        return out;
    }
};

Digest sha256_bytes(std::string_view b, const DigestCtx* ctx = nullptr) {
    if (ctx != nullptr)
        return ctx->hash(b);
    Digest out{};
    Sz len = 0;
    if (EVP_Q_digest(nullptr, "SHA256", nullptr, b.data(), b.size(),
                     reinterpret_cast<unsigned char*>(out.data()), &len) != 1 ||
        len != out.size())
        throw std::runtime_error("Cannot compute prefix SHA-256 digest");
    return out;
}

std::string media_digest(const DecoderMedia& m) {
    if (!m.cache_identity || !m.cache_identity->matches(m))
        return {};
    const auto& l = m.layout;
    std::string mat;
    mat.reserve(16 + m.cache_identity->patches_digest().size());
    for (int const v : {static_cast<int>(l.kind), l.temporal_pairs, l.patch_height, l.patch_width})
        for (unsigned sh = 0; sh < 32; sh += 8)
            mat.push_back(static_cast<char>(static_cast<std::uint32_t>(v) >> sh));
    return mat.append(m.cache_identity->patches_digest()), sha256(mat);
}

}

struct PrefixCacheKeys::Impl {
    std::shared_ptr<const Impl> prefix;
    int prefix_size = 0;
    std::vector<Digest> keys;
    int tokens = 0;
    int next_pos = 0;
    int world = 1;
    int rank = 0;
    int kv_heads = mxfp8_kv_heads;
    int layers = kTgtL;
    int max_tokens = kRows;

    int cacheable() const noexcept {
        return prefix_size + static_cast<int>(keys.size()) - 1;
    }

    const Digest& digest(int end) const noexcept {
        const auto* k = this;
        while (end < k->prefix_size)
            k = k->prefix.get();
        return k->keys[static_cast<Sz>(end - k->prefix_size)];
    }

    void append_row(int tok, std::array<int, 3> pos, std::string_view media, int feat,
                    const DigestCtx* ctx = nullptr) {
        constexpr Sz fixed = Digest{}.size() + (Sz{5} * 4);
        std::array<char, fixed + 64> buf{};
        req(media.size() <= buf.size() - fixed, "Invalid prefix media identity");
        const auto& prev = digest(cacheable());
        char* out = std::copy(prev.begin(), prev.end(), buf.begin());
        for (int const v : {tok, pos[0], pos[1], pos[2], feat})
            for (unsigned sh = 0; sh < 32; sh += 8)
                *out++ = static_cast<char>(static_cast<std::uint32_t>(v) >> sh);
        std::copy(media.begin(), media.end(), out);
        keys.push_back(sha256_bytes({buf.data(), fixed + media.size()}, ctx));
    }

    void append(int tok) {
        if (tokens >= max_tokens || next_pos == INT_MAX)
            throw std::length_error("Prefix keys exceed token capacity");
        if (tokens == cacheable())
            append_row(tok, {next_pos, next_pos, next_pos}, {}, -1);
        ++tokens;
        ++next_pos;
    }
};

PrefixCacheLayout tp2_prefix_cache_layout(int rank) {
    return {
        2,
        rank,
        mxfp8_kv_heads / 2,
        QwenTextModel::gdn_key_heads / 2,
        QwenTextModel::gdn_value_heads / 2,
        true,
    };
}

std::array<Sz, 4> prefix_gdn_state_bytes(const PrefixCacheLayout& l) {
    constexpr auto L = qwen_text_model.layer_count - kTgtL;
    constexpr auto T = QwenTextModel::gdn_conv_kernel_dim - 1;
    constexpr auto B = sizeof(std::uint16_t);
    constexpr auto D = QwenTextModel::gdn_head_dim;
    const auto qkv = (static_cast<Sz>(l.gdn_key_heads) * 2) + l.gdn_value_heads;
    return {
        static_cast<Sz>(L) * qkv * D * T * B,
        static_cast<Sz>(L) * l.gdn_value_heads * D * D * sizeof(float),
        qwen_text_model.hidden_size * B,
        qwen_text_model.hidden_size * B,
    };
}

std::string prefix_cache_domain(const PrefixCacheLayout& l) {
    if (l.world_size == 1)
        return "sglang/qwen3_5/split-prefix-mxfp8-v2/";
    return "sglang/qwen3_5/split-prefix-mxfp8-v4/tp" + std::to_string(l.world_size) + "-r" +
           std::to_string(l.rank) + "/kv" + std::to_string(l.kv_heads) + "/gdn" +
           std::to_string(l.gdn_key_heads) + "x" + std::to_string(l.gdn_value_heads) + "/draft" +
           std::to_string(l.draft_lane ? l.kv_heads : 0) + "/";
}

PrefixCacheKeys::PrefixCacheKeys(const std::vector<int>& prompt, std::string_view salt,
                                 const std::vector<DecoderMedia>* media,
                                 const PrefixCacheLayout* layout)
    : impl_(std::make_shared<Impl>()) {
    const auto& g = (layout != nullptr) ? *layout : tp1_prefix_cache_layout;
    req(prompt.size() <= static_cast<Sz>(std::numeric_limits<int>::max()),
        "Too many prefix-cache token rows");
    req(g.world_size > 0 && static_cast<Sz>(g.world_size) <= prefix_max_ranks && g.rank >= 0 &&
            g.rank < g.world_size && g.kv_heads > 0,
        "Invalid prefix key geometry");
    auto& x = *impl_;
    x.world = g.world_size;
    x.rank = g.rank;
    x.kv_heads = g.kv_heads;
    x.layers = kTgtL;
    x.max_tokens = kRows;
    std::string dom = prefix_cache_domain(g);
    dom.append(salt);
    const DigestCtx ctx;
    if ((media == nullptr) || media->empty()) {
        req(static_cast<int>(prompt.size()) <= kRows, "Invalid prefix key geometry");
        x.keys.reserve(prompt.size() + 1);
        x.keys.push_back(ctx.hash(dom));
        for (Sz i = 0; i < prompt.size(); ++i) {
            const int p = static_cast<int>(i);
            x.append_row(prompt[i], {p, p, p}, {}, -1, &ctx);
        }
        x.tokens = static_cast<int>(prompt.size());
        x.next_pos = x.tokens;
        return;
    }
    std::vector<DecoderMediaLayout> lays;
    std::vector<std::string> ids;
    lays.reserve(media->size());
    ids.reserve(media->size());
    for (const auto& it : *media) {
        lays.push_back(it.layout);
        ids.push_back(media_digest(it));
    }
    const auto exp = prepare_multimodal_prompt(prompt, lays);
    req(static_cast<int>(exp.token_ids.size()) <= kRows && exp.next_position >= 0,
        "Invalid prefix key geometry");
    x.keys.reserve(exp.token_ids.size() + 1);
    x.keys.push_back(ctx.hash(dom));
    auto sp = exp.spans.begin();
    for (int r = 0; r < static_cast<int>(exp.token_ids.size()); ++r) {
        if (sp != exp.spans.end() && r == sp->token_begin + sp->rows)
            ++sp;
        const auto& p = exp.positions[r];
        std::string_view mid;
        int feat = -1;
        if (sp != exp.spans.end() && r >= sp->token_begin) {
            const auto& id = ids[sp->media_index];
            if (id.empty())
                break;
            mid = id;
            feat = sp->feature_begin + r - sp->token_begin;
        }
        x.append_row(exp.token_ids[r], {p.temporal, p.height, p.width}, mid, feat, &ctx);
    }
    x.tokens = static_cast<int>(exp.token_ids.size());
    x.next_pos = exp.next_position;
}

PrefixCacheKeys::PrefixCacheKeys(const std::shared_ptr<const PrefixCacheKeys>& p)
    : impl_(std::make_shared<Impl>()) {
    req(p != nullptr && p->impl_ != nullptr, "Missing prefix-cache keys");
    const auto& src = *p->impl_;
    auto& dst = *impl_;
    dst.prefix = p->impl_;
    dst.prefix_size = src.cacheable() + 1;
    dst.tokens = src.tokens;
    dst.next_pos = src.next_pos;
    dst.world = src.world;
    dst.rank = src.rank;
    dst.kv_heads = src.kv_heads;
    dst.layers = src.layers;
    dst.max_tokens = src.max_tokens;
}

PrefixCacheKeys::~PrefixCacheKeys() = default;

int PrefixCacheKeys::tokens() const {
    return impl_->tokens;
}

int PrefixCacheKeys::cacheable_tokens() const {
    return impl_->cacheable();
}

std::string PrefixCacheKeys::key(int end) const {
    if (end < 0 || end > impl_->cacheable())
        return {};
    constexpr std::string_view hex = "0123456789abcdef";
    const auto& d = impl_->digest(end);
    std::string out(64, '\0');
    for (Sz i = 0; i < d.size(); ++i) {
        out[i * 2] = hex[static_cast<unsigned char>(d[i]) >> 4];
        out[(i * 2) + 1] = hex[static_cast<unsigned char>(d[i]) & 0xf];
    }
    return out;
}

void PrefixCacheKeys::append(int tok) {
    impl_->append(tok);
}

bool PrefixCacheKeys::matches_rank(int world_size, int rank) const {
    return impl_->world == world_size && impl_->rank == rank;
}

bool PrefixCacheKeys::same_prefix(const PrefixCacheKeys& o, int end) const {
    const auto& a = *impl_;
    const auto& b = *o.impl_;
    return a.world == b.world && a.rank == b.rank && a.kv_heads == b.kv_heads &&
           a.layers == b.layers && end >= 0 && end <= a.cacheable() && end <= b.cacheable() &&
           a.digest(end) == b.digest(end);
}

KvResidencyPolicy::KvResidencyPolicy(const Options& o)
    : resident_(o.resident_memory_limit.has_value()), requested_capacity_(o.resident_memory_limit),
      capacity_(std::nullopt) {
}

bool KvResidencyPolicy::resident() const {
    return resident_;
}

Sz KvResidencyPolicy::capacity() const {
    return capacity_.value_or(0);
}

void KvResidencyPolicy::measure_available(Sz free_b) {
    if (requested_capacity_.has_value())
        capacity_ =
            std::min(*requested_capacity_, free_b - std::min(free_b, decoder_shared_reserve));
}

std::pair<int, int> KvResidencyPolicy::request_storage(int prompt, int cap, bool inc) {
    return inc ? std::pair{prompt, cap} : std::pair{cap, 0};
}

PrefixPrefillSnapshot::PrefixPrefillSnapshot(std::array<Sz, 4> sizes, std::shared_ptr<void> storage,
                                             std::byte* data)
    : sizes_(sizes), storage_(std::move(storage)), data_(data) {
}

PrefixPrefillSnapshot::~PrefixPrefillSnapshot() = default;

TextGdnState PrefixPrefillSnapshot::state(int bank) const {
    return {
        reinterpret_cast<SglangOpsSm100Bf16*>(data_ + (bank * sizes_[0] / kGdnL)),
        reinterpret_cast<float*>(data_ + sizes_[0] + (bank * sizes_[1] / kGdnL)),
    };
}

void PrefixPrefillSnapshot::capture_row(const void* h, const void* r, cudaStream_t s) const {
    auto* dst = data_ + sizes_[0] + sizes_[1];
    d2d(dst, h, sizes_[2], s, "Capture prefill checkpoint hidden row");
    d2d(dst + sizes_[2], r, sizes_[3], s, "Capture prefill checkpoint residual row");
}

void PrefixPrefillSnapshot::capture_state(TextGdnState st, cudaStream_t s) const {
    d2d(data_, st.history, sizes_[0], s, "Capture prefill checkpoint convolution");
    d2d(data_ + sizes_[0], st.recurrent, sizes_[1], s,
        "Capture prefill checkpoint recurrent state");
}

void PrefixPrefillSnapshot::restore(const std::array<void*, 4>& destinations,
                                    cudaStream_t stream) const {
    const auto* src = data_;
    for (Sz p = 0; p < 4; ++p) {
        d2d(destinations[p], src, sizes_[p], stream, "Restore pooled decoder checkpoint state");
        src += sizes_[p];
    }
}

std::byte* PrefixPrefillSnapshot::data() const {
    return data_;
}

const std::array<Sz, 4>& PrefixPrefillSnapshot::sizes() const {
    return sizes_;
}

PrefixCapacityError::PrefixCapacityError(const char* message, bool retryable)
    : std::runtime_error(message), retryable(retryable) {
}

}
