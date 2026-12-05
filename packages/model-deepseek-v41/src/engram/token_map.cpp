#include "sglang/model_deepseek_v41/engram/hash.h"

#include "sglang/model_deepseek_v41/checkpoint.h"
#include "sglang/tokenizer/digest.h"
#include "sglang/tokenizer/tokenizer.h"
#include "sglang/utf8.h"

#include <unicode/normalizer2.h>
#include <unicode/uchar.h>

#include <array>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

namespace sglang::deepseek_v41 {
namespace {

constexpr uint32_t compressed_vocabulary = 99092;
constexpr std::string_view map_sha256 =
    "c60a86322ec17b4142bfef3c57a8d81fb428550cdf487f88a4320cb59fe46481";

std::array<char32_t, 256> byte_alphabet() {
    std::array<char32_t, 256> alphabet{};
    char32_t extra = 256;
    for (char32_t byte = 0; byte < alphabet.size(); ++byte) {
        const bool direct =
            (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        alphabet[byte] = direct ? byte : extra++;
    }
    return alphabet;
}

std::string raw_token(std::string_view piece, const std::array<char32_t, 256>& alphabet) {
    std::string token;
    for (const unsigned char byte : piece) {
        append_utf8(token, alphabet[byte]);
    }
    return token;
}

bool ascii_space(UChar32 scalar) {
    return scalar == ' ' || scalar == '\t' || scalar == '\r' || scalar == '\n';
}

std::string normalize(std::string_view piece, const icu::Normalizer2& nfkd) {
    UErrorCode error = U_ZERO_ERROR;
    const auto source = icu::UnicodeString::fromUTF8(
        icu::StringPiece(piece.data(), static_cast<int32_t>(piece.size())));
    const auto decomposed = nfkd.normalize(source, error);
    if (U_FAILURE(error) != 0) {
        throw std::runtime_error("Cannot normalize DeepSeek V4.1 Engram token");
    }
    icu::UnicodeString filtered;
    bool space = false;
    for (int32_t i = 0; i < decomposed.length();) {
        const auto scalar = decomposed.char32At(i);
        i += U16_LENGTH(scalar);
        const auto category = u_charType(scalar);
        if (category == U_NON_SPACING_MARK || category == U_COMBINING_SPACING_MARK ||
            category == U_ENCLOSING_MARK) {
            continue;
        }
        if (!ascii_space(scalar)) {
            filtered.append(u_tolower(scalar));
            space = false;
        } else if (!space) {
            filtered.append(static_cast<UChar32>(' '));
            space = true;
        }
    }
    if (filtered.length() == 1 && filtered.char32At(0) == ' ') {
        return " ";
    }
    int32_t begin = 0;
    int32_t end = filtered.length();
    while (begin < end && u_isUWhiteSpace(filtered.char32At(begin)) != 0) {
        begin = filtered.moveIndex32(begin, 1);
    }
    while (begin < end) {
        const auto previous = filtered.moveIndex32(end, -1);
        if (u_isUWhiteSpace(filtered.char32At(previous)) == 0) {
            break;
        }
        end = previous;
    }
    if (begin == end) {
        return std::string(piece);
    }
    std::string result;
    for (int32_t i = begin; i < end;) {
        const auto scalar = filtered.char32At(i);
        i += U16_LENGTH(scalar);
        append_utf8(result, scalar == 0xe000 ? U' ' : static_cast<char32_t>(scalar));
    }
    return result;
}

}

std::vector<uint32_t> engram_token_map(const Tokenizer& tokenizer) {
    if (tokenizer.vocab_size() != vocabulary) {
        throw std::invalid_argument("DeepSeek V4.1 Engram needs the checkpoint tokenizer");
    }
    UErrorCode error = U_ZERO_ERROR;
    const auto* nfkd = icu::Normalizer2::getNFKDInstance(error);
    if (U_FAILURE(error) != 0) {
        throw std::runtime_error("Cannot initialize DeepSeek V4.1 Engram Unicode normalization");
    }
    const auto alphabet = byte_alphabet();
    std::unordered_map<std::string, uint32_t> compressed;
    compressed.reserve(compressed_vocabulary);
    std::vector<uint32_t> map(vocabulary);
    for (uint32_t id = 0; id < map.size(); ++id) {
        const auto piece = tokenizer.piece(id);
        const bool raw = !valid_utf8(piece) || piece.find("\xef\xbf\xbd") != std::string_view::npos;
        auto key = raw ? raw_token(piece, alphabet) : normalize(piece, *nfkd);
        const auto offset = static_cast<uint32_t>(compressed.size());
        map[id] = compressed.try_emplace(std::move(key), offset).first->second;
    }
    const std::string_view bytes(reinterpret_cast<const char*>(map.data()),
                                 map.size() * sizeof(uint32_t));
    if (compressed.size() != compressed_vocabulary || tokenizer::sha256(bytes) != map_sha256) {
        throw std::runtime_error("DeepSeek V4.1 Engram compressed tokenizer map differs");
    }
    return map;
}

}
