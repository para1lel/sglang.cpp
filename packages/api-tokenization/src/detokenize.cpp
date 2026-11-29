#include "sglang/api_tokenization/detail/tokenization.h"

#include "sglang/server/tokenization_validation.h"
#include "sglang/utf8.h"

#include <charconv>
#include <cmath>

namespace sglang::server {
namespace {

[[noreturn]] void invalid_ids() {
    throw TokenizationRequestError("Expected tokens to be integers in a flat or nested array");
}

std::string integer_text(std::string_view text) {
    const auto number = detail::scan_integer_text(text);
    if (!number || number->digit_count > 4300) {
        invalid_ids();
    }
    if (number->digit_count == 0) {
        return "0";
    }

    std::string digits;
    digits.reserve(number->digit_count + static_cast<std::size_t>(number->negative));
    if (number->negative) {
        digits += '-';
    }
    for (const char digit : number->significant) {
        if (digit != '_') {
            digits += digit;
        }
    }
    return digits;
}

TokenId checked_id(const json::Value& value, std::optional<std::string>& invalid,
                   TokenId vocab_size) {
    if (const auto integer = value.unsigned_integer(); integer && *integer < vocab_size) {
        return static_cast<TokenId>(*integer);
    }
    if (const auto boolean = value.boolean()) {
        return static_cast<TokenId>(*boolean);
    }
    std::string digits;
    if (const auto integer = value.signed_integer()) {
        digits = std::to_string(*integer);
    } else if (const auto integer = value.unsigned_integer()) {
        digits = std::to_string(*integer);
    } else if (const auto* wide = value.wide_integer()) {
        digits = wide->digits;
    } else if (const auto text = value.string()) {
        digits = integer_text(*text);
    } else if (const auto number = value.number();
               number && std::trunc(*number) == *number && *number > -0x1p63 && *number < 0x1p63) {
        const auto integer = static_cast<std::int64_t>(*number);
        if (integer >= 0 && static_cast<std::uint64_t>(integer) < vocab_size) {
            return static_cast<TokenId>(integer);
        }
        digits = std::to_string(integer);
    } else {
        invalid_ids();
    }
    TokenId id = 0;
    const auto* end = digits.data() + digits.size();
    const auto parsed = std::from_chars(digits.data(), end, id);
    if (parsed.ec == std::errc{} && parsed.ptr == end && id < vocab_size) {
        return id;
    }
    if (!invalid) {
        invalid = std::move(digits);
    }
    return 0;
}

std::vector<TokenId> read_ids(const json::Array& values, std::optional<std::string>& invalid,
                              TokenId vocab_size) {
    std::vector<TokenId> ids;
    ids.reserve(values.size());
    for (const auto& value : values) {
        ids.push_back(checked_id(value, invalid, vocab_size));
    }
    return ids;
}

void append_text(std::string& output, const Tokenizer& tokenizer, const std::vector<TokenId>& ids,
                 bool skip_special) {
    Utf8Stream utf8;
    std::string text;
    for (const auto id : ids) {
        text += utf8.push(tokenizer.piece(id, skip_special));
    }
    text += utf8.finish();
    json::append_quoted(output, text);
}
}

int detokenize(const TokenizationReply& reply, const Tokenizer& tokenizer,
               const json::Object& body) {
    const auto* tokens = json::get(body, "tokens");
    const auto* values = (tokens != nullptr) ? tokens->array() : nullptr;
    if (values == nullptr) {
        invalid_ids();
    }
    const bool skip_special =
        boolean_option(json::get(body, "skip_special_tokens"), "skip_special_tokens");
    if (values->empty()) {
        return reply.json("200 OK", R"({"text":""})");
    }
    const bool nested = values->front().array() != nullptr;
    std::optional<std::string> invalid;
    const auto vocab_size = tokenizer.vocab_size();
    std::vector<std::vector<TokenId>> items;
    if (nested) {
        items.reserve(values->size());
        for (const auto& value : *values) {
            const auto* item = value.array();
            if (item == nullptr) {
                invalid_ids();
            }
            items.push_back(read_ids(*item, invalid, vocab_size));
        }
    } else {
        items.push_back(read_ids(*values, invalid, vocab_size));
    }
    if (invalid) {
        const auto message = "Invalid input: token id " + *invalid +
                             " is out of vocabulary; valid range is [0, " +
                             std::to_string(vocab_size) + ").";
        return reply.error(tokenization_bad_request, "BadRequestError", message);
    }
    std::string output = R"({"text":)";
    if (nested) {
        output += '[';
    }
    for (const auto& ids : items) {
        if (&ids != &items.front()) {
            output += ',';
        }
        append_text(output, tokenizer, ids, skip_special);
    }
    if (nested) {
        output += ']';
    }
    output += '}';
    return reply.json("200 OK", output);
}

}
