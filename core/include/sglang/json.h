#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace sglang::json {

class Value;
using Array = std::vector<Value>;
using Object = std::map<std::string, Value, std::less<>>;
using OrderedObject = std::vector<std::pair<std::string, Value>>;

struct WideInteger {
    std::string digits;
};

enum class FloatRange { reject, allow_underflow, allow_underflow_and_overflow };

struct OrderedMember {
    std::string_view key;
    bool root_only = false;
};

inline constexpr std::span<const OrderedMember> no_ordered_members;

struct ParseOptions {
    bool ordered = false;
    bool last_key_wins = false;
    bool wide_integers = false;
    FloatRange float_range = FloatRange::reject;
    std::span<const OrderedMember> ordered_members = no_ordered_members;
};

inline constexpr ParseOptions ordered{.ordered = true, .wide_integers = true};
inline constexpr ParseOptions last_key_wins{.last_key_wins = true};
inline constexpr ParseOptions ordered_last_key_wins{
    .ordered = true,
    .last_key_wins = true,
    .wide_integers = true,
};

class Value {
  public:
    Value() noexcept;
    Value(const Value& other);
    Value(Value&& other) noexcept;
    Value& operator=(const Value& other);
    Value& operator=(Value&& other) noexcept;
    ~Value();
    explicit(false) Value(bool value);
    explicit(false) Value(int value);
    explicit(false) Value(std::int64_t value);
    explicit(false) Value(std::uint64_t value);
    explicit(false) Value(double value);
    explicit(false) Value(const char* value);
    explicit(false) Value(std::string value);
    explicit(false) Value(Array value);
    explicit(false) Value(Object value);
    explicit(false) Value(OrderedObject value);
    explicit(false) Value(WideInteger value);

    Object* object();
    const Object* object() const;
    OrderedObject* ordered_object();
    const OrderedObject* ordered_object() const;
    Array* array();
    const Array* array() const;
    const WideInteger* wide_integer() const;
    bool is_null() const;
    std::optional<std::string_view> string() const;
    std::optional<std::int64_t> signed_integer() const;
    std::optional<std::uint64_t> unsigned_integer() const;
    std::optional<double> number() const;
    std::optional<bool> boolean() const;

  private:
    std::variant<std::monostate, bool, std::string, std::int64_t, std::uint64_t, double, Array,
                 Object, OrderedObject, WideInteger>
        data_;
};

class ParseError : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

class NumberRangeError : public ParseError {
  public:
    using ParseError::ParseError;
};

Value parse(std::string_view input);
Value parse(std::string_view input, const ParseOptions& options);
const Value* get(const Object& object, std::string_view key);
const Value* get(const OrderedObject& object, std::string_view key);
const Value* get_ordered(const Value& value, std::string_view key);
std::optional<std::string_view> get_string(const Object& object, std::string_view key);
std::optional<bool> get_boolean(const Object& object, std::string_view key);
void append_quoted(std::string& output, std::string_view value);
void append_quoted(std::string& output, std::string_view value, bool short_control_escapes);

}
