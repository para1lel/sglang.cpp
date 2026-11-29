#include "sglang/tokenizer/digest.h"

#include <openssl/evp.h>

#include <memory>
#include <stdexcept>

namespace sglang::tokenizer {
namespace {

using DigestContext = std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)>;

DigestContext make_digest_context() {
    const std::unique_ptr<EVP_MD, decltype(&EVP_MD_free)> algorithm(
        EVP_MD_fetch(nullptr, "SHA256", nullptr), EVP_MD_free);
    DigestContext context(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    if (!algorithm || !context ||
        EVP_DigestInit_ex2(context.get(), algorithm.get(), nullptr) != 1) {
        throw std::runtime_error("Cannot initialize SHA-256 digest");
    }
    return context;
}
}

Sha256Digest sha256_digest(std::string_view bytes) {
    thread_local const auto context = make_digest_context();
    Sha256Digest digest;
    if (EVP_DigestInit_ex2(context.get(), nullptr, nullptr) != 1 ||
        EVP_DigestUpdate(context.get(), bytes.data(), bytes.size()) != 1 ||
        EVP_DigestFinal_ex(context.get(), reinterpret_cast<unsigned char*>(digest.data()),
                           nullptr) != 1) {
        throw std::runtime_error("Cannot compute SHA-256 digest");
    }
    return digest;
}

std::string format_sha256(const Sha256Digest& digest) {
    constexpr std::string_view hex = "0123456789abcdef";
    std::string output(2 * digest.size(), '\0');
    std::size_t offset = 0;
    for (const unsigned char byte : digest) {
        output[offset++] = hex[byte >> 4];
        output[offset++] = hex[byte & 0xf];
    }
    return output;
}

std::string sha256(std::string_view bytes) {
    Sha256Digest digest;
    if (EVP_Q_digest(nullptr, "SHA256", nullptr, bytes.data(), bytes.size(),
                     reinterpret_cast<unsigned char*>(digest.data()), nullptr) != 1) {
        throw std::runtime_error("Cannot compute SHA-256 digest");
    }
    return format_sha256(digest);
}

}
