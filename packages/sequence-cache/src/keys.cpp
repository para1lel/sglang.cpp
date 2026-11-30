#include "sglang/sequence_cache/detail/wire_types.h"

#include <openssl/evp.h>

#include <algorithm>
#include <climits>
#include <stdexcept>
#include <utility>

namespace sglang::cache {
namespace {

void encode_integer(char*& destination, int value) {
    const auto bits = static_cast<std::uint32_t>(value);
    for (unsigned int offset = 0; offset < 32; offset += 8)
        *destination++ = static_cast<char>(bits >> offset);
}

Digest sha256(std::string_view bytes) {
    Digest digest;
    std::size_t length = 0;
    if (EVP_Q_digest(nullptr, "SHA256", nullptr, bytes.data(), bytes.size(),
                     reinterpret_cast<unsigned char*>(digest.data()), &length) != 1 ||
        length != digest.size()) {
        throw std::runtime_error("Cannot compute prefix SHA-256 digest");
    }
    return digest;
}

void hex_digest(char* output, const Digest& digest) {
    constexpr std::string_view hex = "0123456789abcdef";
    for (std::size_t index = 0; index < digest.size(); ++index) {
        const auto byte = static_cast<unsigned char>(digest[index]);
        output[index * 2] = hex[byte >> 4];
        output[(index * 2) + 1] = hex[byte & 0xf];
    }
}

}

std::string_view string_view(SglangStringV1 string) {
    if (string.size == 0)
        return {};
    if (string.data == nullptr)
        throw std::invalid_argument("Missing sequence-cache string data");
    return {string.data, string.size};
}

class PrefixCacheKeys::DigestContext {
  public:
    DigestContext() : context_(EVP_MD_CTX_new(), EVP_MD_CTX_free) {
        const std::unique_ptr<EVP_MD, decltype(&EVP_MD_free)> algorithm(
            EVP_MD_fetch(nullptr, "SHA256", nullptr), EVP_MD_free);
        if (!algorithm || !context_ ||
            EVP_DigestInit_ex2(context_.get(), algorithm.get(), nullptr) != 1) {
            throw std::runtime_error("Cannot initialize prefix SHA-256 digest");
        }
    }

    Digest hash(std::string_view bytes) const {
        Digest digest;
        unsigned int length = 0;
        if (EVP_DigestInit_ex2(context_.get(), nullptr, nullptr) != 1 ||
            EVP_DigestUpdate(context_.get(), bytes.data(), bytes.size()) != 1 ||
            EVP_DigestFinal_ex(context_.get(), reinterpret_cast<unsigned char*>(digest.data()),
                               &length) != 1 ||
            length != digest.size()) {
            throw std::runtime_error("Cannot compute prefix SHA-256 digest");
        }
        return digest;
    }

  private:
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> context_;
};

PrefixCacheKeys::PrefixCacheKeys(const SglangCacheKeysInitV1& init)
    : world_size_(init.world_size), rank_(init.rank), kv_heads_(init.kv_heads),
      target_layers_(init.target_layers), max_tokens_(init.max_tokens) {
    if (max_tokens_ <= 0 || max_tokens_ > INT_MAX - prefix_gqa_chunk_tokens ||
        init.token_count < 0 || init.token_count > max_tokens_ || init.next_position < 0 ||
        world_size_ <= 0 || world_size_ > SGLANG_SEQUENCE_CACHE_MAX_RANKS || rank_ < 0 ||
        rank_ >= world_size_ || kv_heads_ <= 0 || target_layers_ <= 0 ||
        init.row_count > static_cast<std::size_t>(init.token_count) ||
        (init.tokens == nullptr && init.rows == nullptr && init.row_count != 0)) {
        throw std::invalid_argument("Invalid prefix key geometry");
    }
    keys_.reserve(init.row_count + 1);
    const auto domain = string_view(init.domain);
    const DigestContext context;
    keys_.push_back(context.hash(domain));
    for (std::size_t index = 0; index < init.row_count; ++index) {
        if (init.rows == nullptr) {
            const auto position = static_cast<int>(index);
            append_row(init.tokens[index], {position, position, position}, {}, -1, &context);
        } else {
            const auto& row = init.rows[index];
            append_row(row.token, {row.position[0], row.position[1], row.position[2]},
                       string_view(row.media_identity), row.feature_row, &context);
        }
    }
    tokens_ = init.token_count;
    next_position_ = init.next_position;
}

PrefixCacheKeys::PrefixCacheKeys(std::shared_ptr<const PrefixCacheKeys> prefix)
    : prefix_(std::move(prefix)), prefix_size_(prefix_->cacheable_tokens() + 1),
      tokens_(prefix_->tokens_), next_position_(prefix_->next_position_),
      world_size_(prefix_->world_size_), rank_(prefix_->rank_), kv_heads_(prefix_->kv_heads_),
      target_layers_(prefix_->target_layers_), max_tokens_(prefix_->max_tokens_) {
}

const Digest& PrefixCacheKeys::digest(int end) const {
    const auto* keys = this;
    while (end < keys->prefix_size_)
        keys = keys->prefix_.get();
    return keys->keys_[end - keys->prefix_size_];
}

bool PrefixCacheKeys::matches_rank(int world_size, int rank) const {
    return world_size_ == world_size && rank_ == rank;
}

bool PrefixCacheKeys::same_prefix(const PrefixCacheKeys& other, int end) const {
    return matches_rank(other.world_size_, other.rank_) && kv_heads_ == other.kv_heads_ &&
           target_layers_ == other.target_layers_ && end >= 0 && end <= cacheable_tokens() &&
           end <= other.cacheable_tokens() && digest(end) == other.digest(end);
}

std::string PrefixCacheKeys::key(int end) const {
    if (end < 0 || end > cacheable_tokens())
        return {};
    std::string value(64, '\0');
    hex_digest(value.data(), digest(end));
    return value;
}

void PrefixCacheKeys::append_hex_keys(std::string& output) const {
    constexpr std::size_t width = 2 * Digest{}.size();
    output.resize(output.size() + (static_cast<std::size_t>(cacheable_tokens()) * width));
    char* out = output.data() + output.size();
    for (const auto* keys = this; keys != nullptr; keys = keys->prefix_.get()) {
        const std::size_t first = keys->prefix_ ? 0 : 1;
        for (std::size_t i = keys->keys_.size(); i > first;) {
            out -= width;
            hex_digest(out, keys->keys_[--i]);
        }
    }
}

void PrefixCacheKeys::append(int token) {
    if (tokens_ >= max_tokens_ || next_position_ == INT_MAX)
        throw std::length_error("Prefix keys exceed token capacity");
    if (tokens_ == cacheable_tokens())
        append_row(token, {next_position_, next_position_, next_position_}, {}, -1);
    ++tokens_;
    ++next_position_;
}

void PrefixCacheKeys::append_row(int token, TextPosition position, std::string_view media,
                                 int feature_row, const DigestContext* context) {
    constexpr std::size_t fixed = Digest{}.size() + (std::size_t{5} * 4);
    std::array<char, fixed + 64> input{};
    if (media.size() > input.size() - fixed)
        throw std::invalid_argument("Invalid prefix media identity");
    const auto& previous = digest(cacheable_tokens());
    char* out = std::copy(previous.begin(), previous.end(), input.begin());
    encode_integer(out, token);
    encode_integer(out, position.temporal);
    encode_integer(out, position.height);
    encode_integer(out, position.width);
    encode_integer(out, feature_row);
    std::copy(media.begin(), media.end(), out);
    const std::string_view encoded(input.data(), fixed + media.size());
    keys_.push_back(context != nullptr ? context->hash(encoded) : sha256(encoded));
}

int PrefixCacheKeys::tokens() const {
    return tokens_;
}

int PrefixCacheKeys::cacheable_tokens() const {
    return prefix_size_ + static_cast<int>(keys_.size()) - 1;
}

int PrefixCacheKeys::max_tokens() const {
    return max_tokens_;
}

int PrefixCacheKeys::target_layers() const {
    return target_layers_;
}

int PrefixCacheKeys::kv_heads() const {
    return kv_heads_;
}

}
