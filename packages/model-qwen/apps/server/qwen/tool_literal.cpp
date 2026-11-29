#include "sglang/model_qwen/detail/plugin/tool_literal.h"

#include "sglang/utf8.h"

#include <array>
#include <charconv>
#include <cstdint>

namespace sglang::model_qwen {
namespace {

bool decimal_digit(char character) {
    return character >= '0' && character <= '9';
}

class Literal {
  public:
    explicit Literal(std::string_view text) : text_(text) {
    }
    std::optional<json::Value> parse();

  private:
    struct Collection {
        std::size_t start;
        char closer;
        bool after_value;
        bool has_separator;
    };

    char peek() const {
        return text_.empty() ? '\0' : text_.front();
    }
    bool take(char character);
    void whitespace();
    bool value();
    struct Keyword {
        std::string_view spelling;
        std::string_view replacement;
    };

    bool keyword(Keyword word);
    bool open_collection(char closer);
    bool read_collection();
    bool object_key();
    bool string();
    bool escape(std::string& decoded);
    bool unicode(std::string& decoded, unsigned count);
    bool number();
    void digits(std::string& output);

    std::string_view text_;
    std::array<Collection, 32> collections_{};
    std::size_t depth_ = 0;
    std::string json_;
};

bool Literal::take(char character) {
    if (text_.empty() || peek() != character)
        return false;
    text_.remove_prefix(1);
    return true;
}

void Literal::whitespace() {
    const auto first = text_.find_first_not_of(" \t\r\n\f");
    text_.remove_prefix(first == std::string_view::npos ? text_.size() : first);
}

std::optional<json::Value> Literal::parse() {
    if (!value())
        return std::nullopt;
    while (depth_ != 0) {
        if (!read_collection())
            return std::nullopt;
    }
    whitespace();
    if (!text_.empty())
        return std::nullopt;
    try {
        return json::parse(json_, json::ordered_last_key_wins);
    } catch (const json::ParseError&) {
        return std::nullopt;
    }
}

bool Literal::value() {
    whitespace();
    switch (peek()) {
    case '{':
        return open_collection('}');
    case '[':
        return open_collection(']');
    case '(':
        return open_collection(')');
    case '\'':
    case '"':
        return string();
    case 'T':
        return keyword({"True", "true"});
    case 'F':
        return keyword({"False", "false"});
    case 'N':
        return keyword({"None", "null"});
    default:
        return number();
    }
}

bool Literal::keyword(Keyword word) {
    const auto [spelling, replacement] = word;
    if (text_.substr(0, spelling.size()) != spelling)
        return false;
    text_.remove_prefix(spelling.size());
    json_ += replacement;
    return true;
}

bool Literal::open_collection(char closer) {
    if (depth_ == collections_.size())
        return false;
    text_.remove_prefix(1);
    collections_[depth_++] = {json_.size(), closer, false, false};
    json_ += closer == '}' ? '{' : '[';
    return true;
}

bool Literal::read_collection() {
    auto& frame = collections_[depth_ - 1];
    const bool object = frame.closer == '}';
    whitespace();
    if (take(frame.closer)) {
        if (frame.closer == ')' && frame.after_value && !frame.has_separator) {
            json_.erase(frame.start, 1);
        } else {
            json_ += object ? '}' : ']';
        }
        --depth_;
        return true;
    }
    if (frame.after_value) {
        if (!take(','))
            return false;
        frame.after_value = false;
        frame.has_separator = true;
        return true;
    }
    if (frame.has_separator)
        json_ += ',';
    if (object && !object_key())
        return false;
    frame.after_value = true;
    return value();
}

bool Literal::object_key() {
    if (!string())
        return false;
    whitespace();
    if (!take(':'))
        return false;
    json_ += ':';
    return true;
}

bool Literal::string() {
    const auto quote = peek();
    if (quote != '\'' && quote != '"')
        return false;
    text_.remove_prefix(1);
    std::string decoded;
    while (!text_.empty()) {
        const auto character = peek();
        text_.remove_prefix(1);
        if (character == quote) {
            json::append_quoted(json_, decoded, true);
            return true;
        }
        if (character == '\\') {
            if (!escape(decoded))
                return false;
        } else {
            if (character == '\n' || character == '\r' || character == '\0')
                return false;
            decoded += character;
        }
    }
    return false;
}

bool Literal::unicode(std::string& decoded, unsigned count) {
    if (text_.size() < count)
        return false;
    std::uint32_t scalar = 0;
    const auto* begin = text_.data();
    const auto* end = begin + count;
    const auto parsed = std::from_chars(begin, end, scalar, 16);
    if (parsed.ec != std::errc{} || parsed.ptr != end) {
        return false;
    }
    if (scalar > 0x10ffff || (scalar >= 0xd800 && scalar <= 0xdfff))
        return false;
    text_.remove_prefix(count);
    append_utf8(decoded, scalar);
    return true;
}

bool Literal::escape(std::string& decoded) {
    if (text_.empty())
        return false;
    const auto character = peek();
    text_.remove_prefix(1);
    switch (character) {
    case '\\':
    case '\'':
    case '"':
        decoded += character;
        return true;
    case 'a':
        decoded += '\a';
        return true;
    case 'b':
        decoded += '\b';
        return true;
    case 'f':
        decoded += '\f';
        return true;
    case 'n':
        decoded += '\n';
        return true;
    case 'r':
        decoded += '\r';
        return true;
    case 't':
        decoded += '\t';
        return true;
    case 'v':
        decoded += '\v';
        return true;
    case 'x':
        return unicode(decoded, 2);
    case 'u':
        return unicode(decoded, 4);
    case 'U':
        return unicode(decoded, 8);
    case '\r':
        take('\n');
        return true;
    case '\n':
        return true;
    case 'N':
    case '\0':
        return false;
    default:
        if (character >= '0' && character <= '7') {
            char32_t scalar = character - '0';
            for (unsigned count = 1; count < 3 && peek() >= '0' && peek() <= '7'; ++count) {
                scalar = (scalar * 8) + (peek() - '0');
                text_.remove_prefix(1);
            }
            append_utf8(decoded, scalar);
        } else {
            decoded += '\\';
            decoded += character;
        }
        return true;
    }
}

void Literal::digits(std::string& output) {
    while (decimal_digit(peek())) {
        output += peek();
        text_.remove_prefix(1);
        if (peek() == '_' && text_.size() > 1 && decimal_digit(text_[1])) {
            text_.remove_prefix(1);
        }
    }
}

bool Literal::number() {
    const bool negative = take('-');
    if (negative || take('+'))
        whitespace();
    std::string whole;
    std::string fraction;
    digits(whole);
    const bool has_point = take('.');
    if (has_point)
        digits(fraction);
    if (whole.empty() && fraction.empty())
        return false;
    const bool has_exponent = take('e') || take('E');
    const auto first = whole.find_first_not_of('0');
    if (!has_point && !has_exponent && first != std::string::npos && first != 0)
        return false;
    if (negative)
        json_ += '-';
    if (first == std::string::npos) {
        json_ += '0';
    } else {
        json_ += std::string_view(whole).substr(first);
    }
    if (has_point) {
        json_ += '.';
        json_ += fraction.empty() ? "0" : fraction;
    }
    if (has_exponent) {
        json_ += 'e';
        if (take('-'))
            json_ += '-';
        else
            take('+');
        const auto start = json_.size();
        digits(json_);
        if (start == json_.size())
            return false;
    }
    return true;
}

}

std::optional<json::Value> parse_tool_literal(std::string_view text) {
    return Literal(text).parse();
}

}
