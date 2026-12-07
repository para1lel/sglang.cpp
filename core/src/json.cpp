#include "sglang/json.h"
#include "sglang/utf8.h"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <locale>
#include <sstream>
namespace sglang::json {
namespace {
using Sv = std::string_view;
constexpr std::size_t kMaxDepth = 32;
constexpr auto chk = [](bool ok, const char* m) {
    if (!ok)
        throw ParseError(m);
};
std::optional<double> ranged_number(Sv text) {
    std::istringstream ss{std::string(text)};
    ss.imbue(std::locale::classic());
    double res = 0;
    ss >> res;
    if (!ss.eof())
        return std::nullopt;
    if (!ss.fail())
        return res;
    return std::abs(res) == std::numeric_limits<double>::max()
               ? std::optional(std::copysign(std::numeric_limits<double>::infinity(), res))
               : std::nullopt;
}
struct Parser {
    Sv in;
    const ParseOptions* opts;
    Value document() {
        auto const v = parse_value(opts->ordered);
        return ws(), chk(in.empty(), "Unexpected data after JSON document"), v;
    }
    char peek() const {
        return in.empty() ? '\0' : in.front();
    }
    bool accept(char c) {
        return !in.empty() && in.front() == c && (in.remove_prefix(1), true);
    }
    void ws() {
        const auto p = in.find_first_not_of(" \t\r\n");
        in.remove_prefix(p == Sv::npos ? in.size() : p);
    }
    void literal(Sv word) {
        chk(in.starts_with(word), "Invalid JSON literal"), in.remove_prefix(word.size());
    }
    bool digits() {
        const auto n = in.size();
        while (peek() >= '0' && peek() <= '9')
            in.remove_prefix(1);
        return in.size() != n;
    }
    char32_t hex4() {
        chk(in.size() >= 4, "Incomplete JSON Unicode escape");
        std::uint32_t v = 0;
        const auto h = in.substr(0, 4);
        const auto [p, ec] = std::from_chars(h.begin(), h.end(), v, 16);
        chk(ec == std::errc{} && p == h.end(), "Invalid hex digit in JSON Unicode escape");
        return in.remove_prefix(4), v;
    }
    std::string parse_string() {
        chk(accept('"'), "Expected a JSON string");
        constexpr Sv kEsc = "\"\\/bfnrt";
        constexpr Sv kOut = "\"\\/\b\f\n\r\t";
        std::string out;
        while (!in.empty()) {
            if (accept('"'))
                return out;
            const auto ch = static_cast<unsigned char>(peek());
            in.remove_prefix(1), chk(ch >= 0x20, "Unescaped control character in JSON string");
            if (ch != '\\') {
                out.push_back(static_cast<char>(ch));
                continue;
            }
            chk(!in.empty(), "Incomplete JSON escape");
            const char esc = peek();
            in.remove_prefix(1);
            if (const auto idx = kEsc.find(esc); idx != Sv::npos) {
                out.push_back(kOut[idx]);
            } else if (esc == 'u') {
                const auto sc = hex4();
                if (sc >= 0xd800 && sc < 0xdc00 && in.starts_with("\\u")) {
                    in.remove_prefix(2);
                    const auto lo = hex4();
                    chk(lo >= 0xdc00 && lo < 0xe000, "Unpaired surrogate in JSON string");
                    append_utf8(out, 0x10000 + ((sc - 0xd800) * 1024) + lo - 0xdc00);
                } else {
                    chk(sc < 0xd800 || sc >= 0xe000, "Unpaired surrogate in JSON string");
                    append_utf8(out, sc);
                }
            } else {
                throw ParseError("Invalid JSON escape");
            }
        }
        throw ParseError("Unterminated JSON string");
    }
    Value parse_number() {
        const auto start = in;
        accept('-');
        chk(accept('0') || digits(), "Invalid JSON number");
        chk(!accept('.') || digits(), "Expected a digit after the decimal point");
        if (accept('e') || accept('E'))
            accept('+') || accept('-'), chk(digits(), "Expected a digit in the JSON exponent");
        const auto text = start.substr(0, start.size() - in.size());
        const auto* b = text.data();
        const auto* e = b + text.size();
        if (text.front() == '-') {
            std::int64_t iv = 0;
            if (const auto r = std::from_chars(b, e, iv); r.ec == std::errc{} && r.ptr == e)
                return iv;
        } else {
            std::uint64_t uv = 0;
            if (const auto r = std::from_chars(b, e, uv); r.ec == std::errc{} && r.ptr == e)
                return uv;
        }
        if (opts->wide_integers && text.find_first_of(".eE") == Sv::npos)
            return chk(text.size() <= 4300 + static_cast<std::size_t>(text.front() == '-'),
                       "JSON integer exceeds the digit limit"),
                   WideInteger{std::string(text)};
        return parse_double(text, b, e);
    }
    Value parse_double(Sv text, const char* b, const char* e) const {
        double dv = 0;
        const auto r = std::from_chars(b, e, dv);
        if (r.ec == std::errc{} && r.ptr == e && std::isfinite(dv))
            return dv;
        if (r.ec == std::errc::result_out_of_range && r.ptr == e) {
            if (opts->float_range != FloatRange::reject)
                if (const auto rng = ranged_number(text);
                    rng &&
                    (opts->float_range == FloatRange::allow_underflow_and_overflow || *rng == 0.0))
                    return *rng;
            throw NumberRangeError("Invalid JSON number");
        }
        throw ParseError("Invalid JSON number");
    }
    struct Frame {
        bool is_obj = false;
        bool ordered = false;
        Array arr;
        OrderedObject entries;
        Object obj;
        std::map<std::string, std::size_t, std::less<>> pos;
        std::string key;
    };
    bool read_key(Frame& f, std::size_t depth) {
        f.key = parse_string();
        ws(), chk(accept(':'), "Expected a JSON object colon"), ws();
        return f.ordered || std::ranges::any_of(opts->ordered_members, [&](const auto& m) {
                   return m.key == f.key && (!m.root_only || depth == 0);
               });
    }
    void attach(Frame& f, Value val) const {
        if (!f.is_obj) {
            f.arr.push_back(std::move(val));
            return;
        }
        if (f.ordered) {
            if (const auto [it, ins] = f.pos.try_emplace(f.key, f.entries.size()); ins)
                f.entries.emplace_back(std::move(f.key), std::move(val));
            else
                chk(opts->last_key_wins, "duplicate JSON object key"),
                    f.entries[it->second].second = std::move(val);
        } else if (opts->last_key_wins) {
            f.obj.insert_or_assign(std::move(f.key), std::move(val));
        } else {
            chk(f.obj.emplace(std::move(f.key), std::move(val)).second,
                "duplicate JSON object key");
        }
    }
    Value parse_scalar() {
        switch (peek()) {
        case 'n':
            return literal("null"), Value{};
        case 't':
            return literal("true"), Value(true);
        case 'f':
            return literal("false"), Value(false);
        case '"':
            return parse_string();
        default:
            return parse_number();
        }
    }
    static Value finish_frame(Frame& f) {
        if (!f.is_obj)
            return {std::move(f.arr)};
        return f.ordered ? Value(std::move(f.entries)) : Value(std::move(f.obj));
    }
    bool unwind(std::vector<Frame>& stack, Value& val, bool& ordered) {
        while (!stack.empty()) {
            auto& f = stack.back();
            attach(f, std::move(val)), ws();
            if (accept(',')) {
                ws();
                ordered = f.is_obj ? read_key(f, stack.size() - 1) : f.ordered;
                return false;
            }
            chk(accept(f.is_obj ? '}' : ']'),
                f.is_obj ? "Expected a JSON object delimiter" : "Expected a JSON array delimiter");
            val = finish_frame(f);
            stack.pop_back();
        }
        return true;
    }
    Value parse_value(bool root_ordered) {
        std::vector<Frame> stack;
        bool ordered = root_ordered;
        for (;;) {
            ws();
            Value val;
            if (peek() == '{') {
                chk(stack.size() != kMaxDepth, "JSON nesting exceeds the limit"), accept('{'), ws();
                if (!accept('}')) {
                    stack.push_back(Frame{true, ordered, {}, {}, {}, {}, {}});
                    ordered = read_key(stack.back(), stack.size() - 1);
                    continue;
                }
                val = ordered ? Value(OrderedObject{}) : Value(Object{});
            } else if (peek() == '[') {
                chk(stack.size() != kMaxDepth, "JSON nesting exceeds the limit"), accept('['), ws();
                if (!accept(']')) {
                    stack.push_back(Frame{false, ordered, {}, {}, {}, {}, {}});
                    continue;
                }
                val = Value(Array{});
            } else {
                val = parse_scalar();
            }
            if (unwind(stack, val, ordered))
                return val;
        }
    }
};
}
Value::Value() noexcept = default;
Value::Value(const Value& other) {
    std::vector<std::pair<const Value*, Value*>> todo{{&other, this}};
    while (!todo.empty()) {
        const auto [src, dst] = todo.back();
        todo.pop_back();
        if (const auto* a = std::get_if<Array>(&src->data_)) {
            auto& d = dst->data_.emplace<Array>(a->size());
            for (std::size_t i = 0; i < a->size(); ++i)
                todo.emplace_back(&(*a)[i], &d[i]);
        } else if (const auto* o = std::get_if<Object>(&src->data_)) {
            auto& d = dst->data_.emplace<Object>();
            for (const auto& [k, v] : *o)
                todo.emplace_back(&v, &d.emplace(k, Value{}).first->second);
        } else if (const auto* oo = std::get_if<OrderedObject>(&src->data_)) {
            auto& d = dst->data_.emplace<OrderedObject>();
            d.reserve(oo->size());
            for (const auto& [k, v] : *oo)
                d.emplace_back(k, Value{}), todo.emplace_back(&v, &d.back().second);
        } else {
            std::visit(
                [&](const auto& v) {
                    using T = std::decay_t<decltype(v)>;
                    if constexpr (!std::is_same_v<T, Array> && !std::is_same_v<T, Object> &&
                                  !std::is_same_v<T, OrderedObject>)
                        dst->data_ = v;
                },
                src->data_);
        }
    }
}
Value::Value(Value&&) noexcept = default;
Value& Value::operator=(const Value& other) {
    if (this != &other) {
        Value copy(other);
        *this = std::move(copy);
    }
    return *this;
}
Value& Value::operator=(Value&&) noexcept = default;
Value::~Value() = default;
Value::Value(bool v) : data_(v) {
}
Value::Value(int v) : data_(static_cast<std::int64_t>(v)) {
}
Value::Value(std::int64_t v) : data_(v) {
}
Value::Value(std::uint64_t v) : data_(v) {
}
Value::Value(double v) : data_(v) {
}
Value::Value(const char* v) : data_(std::string(v)) {
}
Value::Value(std::string v) : data_(std::move(v)) {
}
Value::Value(Array v) : data_(std::move(v)) {
}
Value::Value(Object v) : data_(std::move(v)) {
}
Value::Value(OrderedObject v) : data_(std::move(v)) {
}
Value::Value(WideInteger v) : data_(std::move(v)) {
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
std::optional<Sv> Value::string() const {
    const auto* v = std::get_if<std::string>(&data_);
    return (v != nullptr) ? std::optional<Sv>(*v) : std::nullopt;
}
std::optional<std::int64_t> Value::signed_integer() const {
    const auto* v = std::get_if<std::int64_t>(&data_);
    return (v != nullptr) ? std::optional(*v) : std::nullopt;
}
std::optional<std::uint64_t> Value::unsigned_integer() const {
    if (const auto* v = std::get_if<std::uint64_t>(&data_))
        return *v;
    if (const auto* v = std::get_if<std::int64_t>(&data_); (v != nullptr) && *v >= 0)
        return static_cast<std::uint64_t>(*v);
    return std::nullopt;
}
std::optional<bool> Value::boolean() const {
    const auto* v = std::get_if<bool>(&data_);
    return (v != nullptr) ? std::optional(*v) : std::nullopt;
}
std::optional<double> Value::number() const {
    if (const auto* v = std::get_if<double>(&data_))
        return *v;
    if (const auto v = signed_integer())
        return static_cast<double>(*v);
    if (const auto v = unsigned_integer())
        return static_cast<double>(*v);
    return std::nullopt;
}
Value parse(Sv input) {
    return parse(input, ParseOptions{});
}
Value parse(Sv input, const ParseOptions& options) {
    return chk(valid_utf8(input), "Invalid UTF-8 in JSON document"),
           Parser{input, &options}.document();
}
const Value* get(const Object& obj, Sv key) {
    const auto it = obj.find(key);
    return it == obj.end() ? nullptr : &it->second;
}
const Value* get(const OrderedObject& obj, Sv key) {
    for (const auto& [name, val] : obj)
        if (name == key)
            return &val;
    return nullptr;
}
const Value* get_ordered(const Value& value, Sv key) {
    const auto* obj = value.ordered_object();
    return (obj != nullptr) ? get(*obj, key) : nullptr;
}
std::optional<Sv> get_string(const Object& obj, Sv key) {
    const auto* v = get(obj, key);
    return (v != nullptr) ? v->string() : std::nullopt;
}
std::optional<bool> get_boolean(const Object& obj, Sv key) {
    const auto* v = get(obj, key);
    return (v != nullptr) ? v->boolean() : std::nullopt;
}
void append_quoted(std::string& out, Sv val) {
    append_quoted(out, val, false);
}
void append_quoted(std::string& out, Sv val, bool short_ctrl) {
    constexpr Sv hex = "0123456789abcdef";
    constexpr Sv kRaw = "\"\\\t\n\r\b\f";
    constexpr Sv kRep = "\"\\tnrbf";
    out += '"';
    for (const unsigned char ch : val) {
        if (const auto pos = kRaw.find(static_cast<char>(ch));
            pos != Sv::npos && (pos < 5 || short_ctrl))
            out += '\\', out += kRep[pos];
        else if (ch < 0x20)
            out += "\\u00", out += hex[ch >> 4], out += hex[ch & 0xf];
        else
            out += static_cast<char>(ch);
    }
    out += '"';
}
}
