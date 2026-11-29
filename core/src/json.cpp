#include "sglang/json.h"

#include "sglang/utf8.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <charconv>
#include <cmath>
#include <limits>
#include <locale>
#include <sstream>
#include <type_traits>

namespace sglang::json {
namespace {

bool digit(char character) {
    return character >= '0' && character <= '9';
}

constexpr std::size_t max_depth = 32;

struct CopyNode {
    const Value* source;
    Value* target;
};

template <typename Container> struct CopyEntries {
    Container::const_iterator current{};
    Container::const_iterator end{};
    Container* target = nullptr;

    std::optional<CopyNode> next() {
        if (current == end) {
            return std::nullopt;
        }
        const auto& entry = *current++;
        if constexpr (std::is_same_v<Container, Array>) {
            return CopyNode{&entry, &target->emplace_back()};
        } else if constexpr (std::is_same_v<Container, OrderedObject>) {
            return CopyNode{&entry.second, &target->emplace_back(entry.first, Value{}).second};
        } else {
            const auto added = target->try_emplace(target->end(), entry.first);
            return CopyNode{&entry.second, &added->second};
        }
    }
};

using CopyFrame = std::variant<CopyEntries<Array>, CopyEntries<Object>, CopyEntries<OrderedObject>>;

template <typename Storage>
std::optional<CopyFrame> copy_node(const Storage& source, Storage& target) {
    return std::visit(
        [&target](const auto& value) -> std::optional<CopyFrame> {
            using Type = std::decay_t<decltype(value)>;
            if constexpr (std::is_same_v<Type, Array> || std::is_same_v<Type, Object> ||
                          std::is_same_v<Type, OrderedObject>) {
                auto& output = target.template emplace<Type>();
                if constexpr (!std::is_same_v<Type, Object>) {
                    output.reserve(value.size());
                }
                if (!value.empty()) {
                    return CopyEntries<Type>{value.begin(), value.end(), &output};
                }
            } else {
                target.template emplace<Type>(value);
            }
            return std::nullopt;
        },
        source);
}

struct Frame {
    Frame(char delimiter, bool ordered_members);

    char closing;
    bool ordered;
    Array array;
    Object object;
    OrderedObject entries;
    std::map<std::string, std::size_t, std::less<>> positions;
    std::string key;

    Value finish();
    void append(Value&& value, bool last_key_wins);
};

Frame::Frame(char delimiter, bool ordered_members) : closing(delimiter), ordered(ordered_members) {
}

Value Frame::finish() {
    if (closing == ']') {
        return {std::move(array)};
    }
    return ordered ? Value(std::move(entries)) : Value(std::move(object));
}

void Frame::append(Value&& value, bool last_key_wins) {
    if (closing == ']') {
        array.push_back(std::move(value));
    } else if (ordered) {
        const auto [position, inserted] = positions.try_emplace(key, entries.size());
        if (inserted) {
            entries.emplace_back(std::move(key), std::move(value));
        } else if (last_key_wins) {
            entries[position->second].second = std::move(value);
        } else {
            throw ParseError("duplicate JSON object key");
        }
    } else if (last_key_wins) {
        object.insert_or_assign(std::move(key), std::move(value));
    } else if (!object.emplace(std::move(key), std::move(value)).second) {
        throw ParseError("duplicate JSON object key");
    }
}

class Parser {
  public:
    Parser(std::string_view input, const ParseOptions& options)
        : input_(input), options_(&options) {
    }

    Value document();

  private:
    char peek() const {
        return input_.empty() ? '\0' : input_.front();
    }
    bool accept(char character);
    void whitespace();
    void literal(std::string_view word);
    [[noreturn]] static void fail(const char* message);
    Value value(bool ordered);
    Value scalar();
    bool next_entry(Frame& frame, std::size_t depth);
    void close_container(char closing);
    Value number();
    bool digits();
    void strict_number();
    std::string string();
    char32_t hex_quad();
    void unicode(std::string& output);

    std::string_view input_;
    const ParseOptions* options_;
};

bool Parser::accept(char character) {
    if (input_.empty() || peek() != character) {
        return false;
    }
    input_.remove_prefix(1);
    return true;
}

void Parser::whitespace() {
    const auto next = input_.find_first_not_of(" \t\r\n");
    input_.remove_prefix(next == std::string_view::npos ? input_.size() : next);
}

void Parser::literal(std::string_view word) {
    if (input_.compare(0, word.size(), word) != 0) {
        fail("Invalid JSON literal");
    }
    input_.remove_prefix(word.size());
}

void Parser::fail(const char* message) {
    throw ParseError(message);
}

Value Parser::document() {
    auto result = value(options_->ordered);
    whitespace();
    if (!input_.empty()) {
        fail("Unexpected data after JSON document");
    }
    return result;
}

Value Parser::scalar() {
    switch (peek()) {
    case 'n':
        literal("null");
        return {};
    case 't':
        literal("true");
        return true;
    case 'f':
        literal("false");
        return false;
    case '"':
        return string();
    default:
        return number();
    }
}

bool Parser::next_entry(Frame& frame, std::size_t depth) {
    whitespace();
    if (frame.closing == ']') {
        return frame.ordered;
    }
    frame.key = string();
    whitespace();
    if (!accept(':')) {
        fail("Expected a JSON object colon");
    }
    whitespace();
    return frame.ordered || std::ranges::any_of(options_->ordered_members, [&](const auto& member) {
               return member.key == frame.key && (!member.root_only || depth == 1);
           });
}

void Parser::close_container(char closing) {
    if (!accept(closing)) {
        fail(closing == ']' ? "Expected a JSON array delimiter"
                            : "Expected a JSON object delimiter");
    }
}

Value Parser::value(bool ordered) {
    std::array<std::optional<Frame>, max_depth> frames;
    std::size_t depth = 0;
    whitespace();
    for (;;) {
        Value result;
        if (const char opening = peek(); opening == '{' || opening == '[') {
            if (depth == max_depth) {
                fail("JSON nesting exceeds the limit");
            }
            accept(opening);
            whitespace();
            auto& frame = frames[depth].emplace(opening == '[' ? ']' : '}', ordered);
            if (!accept(frame.closing)) {
                ++depth;
                ordered = next_entry(frame, depth);
                continue;
            }
            result = frame.finish();
            frames[depth].reset();
        } else {
            result = scalar();
        }

        for (;;) {
            if (depth == 0) {
                return result;
            }
            auto& slot = frames[depth - 1];
            assert(slot.has_value());
            auto& frame = *slot;
            frame.append(std::move(result), options_->last_key_wins);
            whitespace();
            if (accept(',')) {
                ordered = next_entry(frame, depth);
                break;
            }
            close_container(frame.closing);
            result = frame.finish();
            frames[--depth].reset();
        }
    }
}

bool Parser::digits() {
    const auto before = input_.size();
    while (digit(peek())) {
        input_.remove_prefix(1);
    }
    return input_.size() != before;
}

void Parser::strict_number() {
    accept('-');
    if (!accept('0') && !digits()) {
        fail("Invalid JSON number");
    }
    if (accept('.') && !digits()) {
        fail("Expected a digit after the decimal point");
    }
    if (accept('e') || accept('E')) {
        if (!accept('+')) {
            accept('-');
        }
        if (!digits()) {
            fail("Expected a digit in the JSON exponent");
        }
    }
}

std::optional<double> ranged_number(std::string_view text) {
    std::istringstream fallback{std::string(text)};
    fallback.imbue(std::locale::classic());
    double result = 0;
    fallback >> result;
    if (!fallback.eof()) {
        return std::nullopt;
    }
    if (!fallback.fail()) {
        return result;
    }
    if (std::abs(result) == std::numeric_limits<double>::max()) {
        return std::copysign(std::numeric_limits<double>::infinity(), result);
    }
    return std::nullopt;
}

Value Parser::number() {
    const auto before = input_;
    strict_number();
    const auto text = before.substr(0, before.size() - input_.size());
    const auto* begin = text.data();
    const auto* end = begin + text.size();
    if (text.front() == '-') {
        std::int64_t integer = 0;
        const auto parsed = std::from_chars(begin, end, integer);
        if (parsed.ec == std::errc{} && parsed.ptr == end) {
            return integer;
        }
    } else {
        std::uint64_t integer = 0;
        const auto parsed = std::from_chars(begin, end, integer);
        if (parsed.ec == std::errc{} && parsed.ptr == end) {
            return integer;
        }
    }
    if (options_->wide_integers && text.find_first_of(".eE") == std::string_view::npos) {
        if (text.size() > 4300 + static_cast<std::size_t>(text.front() == '-')) {
            fail("JSON integer exceeds the digit limit");
        }
        return WideInteger{std::string(text)};
    }
    double result = 0;
    const auto parsed = std::from_chars(begin, end, result);
    if (parsed.ec == std::errc{} && parsed.ptr == end && std::isfinite(result)) {
        return result;
    }
    if (parsed.ec == std::errc::result_out_of_range && parsed.ptr == end) {
        if (options_->float_range != FloatRange::reject) {
            const auto ranged = ranged_number(text);
            if (ranged && (options_->float_range == FloatRange::allow_underflow_and_overflow ||
                           *ranged == 0.0)) {
                return *ranged;
            }
        }
        throw NumberRangeError("Invalid JSON number");
    }
    fail("Invalid JSON number");
}

char32_t Parser::hex_quad() {
    if (input_.size() < 4) {
        fail("Incomplete JSON Unicode escape");
    }
    std::uint32_t scalar = 0;
    const auto* begin = input_.data();
    const auto* end = begin + 4;
    const auto parsed = std::from_chars(begin, end, scalar, 16);
    if (parsed.ec != std::errc{} || parsed.ptr != end) {
        fail("Invalid hex digit in JSON Unicode escape");
    }
    input_.remove_prefix(4);
    return scalar;
}

void Parser::unicode(std::string& output) {
    const auto scalar = hex_quad();
    if (scalar >= 0xd800 && scalar < 0xdc00 && input_.compare(0, 2, "\\u") == 0) {
        input_.remove_prefix(2);
        const auto trailing = hex_quad();
        if (trailing >= 0xdc00 && trailing < 0xe000) {
            append_utf8(output, 0x10000 + ((scalar - 0xd800) * 1024) + trailing - 0xdc00);
            return;
        }
    }
    if (scalar >= 0xd800 && scalar < 0xe000) {
        fail("Unpaired surrogate in JSON string");
    }
    append_utf8(output, scalar);
}

std::string Parser::string() {
    if (!accept('"')) {
        fail("Expected a JSON string");
    }
    std::string result;
    while (!input_.empty()) {
        if (accept('"')) {
            return result;
        }
        const unsigned char character = peek();
        input_.remove_prefix(1);
        if (character < 0x20) {
            fail("Unescaped control character in JSON string");
        }
        if (character != '\\') {
            result.push_back(static_cast<char>(character));
            continue;
        }
        const char escape = peek();
        if (input_.empty()) {
            fail("Incomplete JSON escape");
        }
        input_.remove_prefix(1);
        switch (escape) {
        case '"':
        case '\\':
        case '/':
            result.push_back(escape);
            break;
        case 'b':
            result.push_back('\b');
            break;
        case 'f':
            result.push_back('\f');
            break;
        case 'n':
            result.push_back('\n');
            break;
        case 'r':
            result.push_back('\r');
            break;
        case 't':
            result.push_back('\t');
            break;
        case 'u':
            unicode(result);
            break;
        default:
            fail("Invalid JSON escape");
        }
    }
    fail("Unterminated JSON string");
}

}

Value::Value() noexcept = default;
Value::Value(const Value& other) {
    const auto root = copy_node(other.data_, data_);
    if (!root.has_value()) {
        return;
    }

    std::array<CopyFrame, max_depth> frames;
    std::vector<CopyFrame> overflow;
    frames.front() = *root;
    std::size_t depth = 1;
    while (depth != 0) {
        auto& frame = depth <= frames.size() ? frames[depth - 1] : overflow.back();
        const auto child = std::visit([](auto& entries) { return entries.next(); }, frame);
        if (!child.has_value()) {
            if (depth > frames.size()) {
                overflow.pop_back();
            }
            --depth;
            continue;
        }
        if (const auto next = copy_node(child->source->data_, child->target->data_);
            next.has_value()) {
            if (depth < frames.size()) {
                frames[depth] = *next;
            } else {
                overflow.push_back(*next);
            }
            ++depth;
        }
    }
}

Value::Value(Value&& other) noexcept = default;
Value& Value::operator=(const Value& other) {
    if (this != &other) {
        *this = Value(other);
    }
    return *this;
}

Value& Value::operator=(Value&& other) noexcept = default;
Value::~Value() = default;
Value::Value(bool value) : data_(value) {
}
Value::Value(int value) : data_(static_cast<std::int64_t>(value)) {
}
Value::Value(std::int64_t value) : data_(value) {
}
Value::Value(std::uint64_t value) : data_(value) {
}
Value::Value(double value) : data_(value) {
}
Value::Value(const char* value) : data_(std::string(value)) {
}
Value::Value(std::string value) : data_(std::move(value)) {
}
Value::Value(Array value) : data_(std::move(value)) {
}
Value::Value(Object value) : data_(std::move(value)) {
}
Value::Value(OrderedObject value) : data_(std::move(value)) {
}
Value::Value(WideInteger value) : data_(std::move(value)) {
}

Object* Value::object() {
    return std::get_if<Object>(&data_);
}
const Object* Value::object() const {
    return std::get_if<Object>(&data_);
}
OrderedObject* Value::ordered_object() {
    return std::get_if<OrderedObject>(&data_);
}
const OrderedObject* Value::ordered_object() const {
    return std::get_if<OrderedObject>(&data_);
}
Array* Value::array() {
    return std::get_if<Array>(&data_);
}
const Array* Value::array() const {
    return std::get_if<Array>(&data_);
}
const WideInteger* Value::wide_integer() const {
    return std::get_if<WideInteger>(&data_);
}
bool Value::is_null() const {
    return std::holds_alternative<std::monostate>(data_);
}

std::optional<std::string_view> Value::string() const {
    const auto* value = std::get_if<std::string>(&data_);
    return value != nullptr ? std::optional<std::string_view>(*value) : std::nullopt;
}

std::optional<std::int64_t> Value::signed_integer() const {
    const auto* value = std::get_if<std::int64_t>(&data_);
    return value != nullptr ? std::optional(*value) : std::nullopt;
}

std::optional<std::uint64_t> Value::unsigned_integer() const {
    if (const auto* value = std::get_if<std::uint64_t>(&data_)) {
        return *value;
    }
    if (const auto* value = std::get_if<std::int64_t>(&data_); value != nullptr && *value >= 0) {
        return static_cast<std::uint64_t>(*value);
    }
    return std::nullopt;
}

std::optional<bool> Value::boolean() const {
    const auto* value = std::get_if<bool>(&data_);
    return value != nullptr ? std::optional<bool>(*value) : std::nullopt;
}

std::optional<double> Value::number() const {
    if (const auto* value = std::get_if<double>(&data_)) {
        return *value;
    }
    if (const auto value = signed_integer()) {
        return static_cast<double>(*value);
    }
    if (const auto value = unsigned_integer()) {
        return static_cast<double>(*value);
    }
    return std::nullopt;
}

Value parse(std::string_view input) {
    return parse(input, ParseOptions{});
}

Value parse(std::string_view input, const ParseOptions& options) {
    if (!valid_utf8(input)) {
        throw ParseError("Invalid UTF-8 in JSON document");
    }
    return Parser(input, options).document();
}

const Value* get(const Object& object, std::string_view key) {
    const auto entry = object.find(key);
    return entry == object.end() ? nullptr : &entry->second;
}

const Value* get(const OrderedObject& object, std::string_view key) {
    for (const auto& [name, value] : object) {
        if (name == key) {
            return &value;
        }
    }
    return nullptr;
}

const Value* get_ordered(const Value& value, std::string_view key) {
    const auto* object = value.ordered_object();
    return object != nullptr ? get(*object, key) : nullptr;
}

std::optional<std::string_view> get_string(const Object& object, std::string_view key) {
    const auto* value = get(object, key);
    return value != nullptr ? value->string() : std::nullopt;
}

std::optional<bool> get_boolean(const Object& object, std::string_view key) {
    const auto* value = get(object, key);
    return value != nullptr ? value->boolean() : std::nullopt;
}

void append_quoted(std::string& output, std::string_view value) {
    append_quoted(output, value, false);
}

void append_quoted(std::string& output, std::string_view value, bool short_control_escapes) {
    constexpr std::string_view hex = "0123456789abcdef";
    output += '"';
    for (const unsigned char character : value) {
        switch (character) {
        case '"':
            output += "\\\"";
            break;
        case '\\':
            output += "\\\\";
            break;
        case '\t':
            output += "\\t";
            break;
        case '\n':
            output += "\\n";
            break;
        case '\r':
            output += "\\r";
            break;
        default:
            if (short_control_escapes && (character == '\b' || character == '\f')) {
                output += character == '\b' ? "\\b" : "\\f";
                break;
            }
            if (character < 0x20) {
                output += "\\u00";
                output += hex[character >> 4];
                output += hex[character & 0xf];
            } else {
                output += static_cast<char>(character);
            }
        }
    }
    output += '"';
}

}
