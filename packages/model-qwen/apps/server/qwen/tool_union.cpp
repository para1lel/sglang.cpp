#include "sglang/model_qwen/detail/plugin/tool_union.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <span>

namespace sglang::model_qwen {
namespace {

enum class Match { yes, no, unknown };

std::string integer_spelling(const json::Value& value) {
    if (const auto integer = value.signed_integer())
        return std::to_string(*integer);
    if (const auto integer = value.unsigned_integer())
        return std::to_string(*integer);
    if (const auto* integer = value.wide_integer())
        return integer->digits;
    if (const auto number = value.number();
        number && std::isfinite(*number) && std::trunc(*number) == *number) {
        char buffer[320];
        const auto result = std::to_chars(buffer, buffer + sizeof(buffer), *number + 0.0,
                                          std::chars_format::fixed, 0);
        return {buffer, result.ptr};
    }
    return {};
}

Match equal(const json::Value& value, const json::Value& expected) {
    bool same = false;
    if (expected.ordered_object() != nullptr) {
        return (value.ordered_object() != nullptr) ? Match::unknown : Match::no;
    }
    if (expected.array() != nullptr) {
        return (value.array() != nullptr) ? Match::unknown : Match::no;
    }
    if (expected.is_null()) {
        same = value.is_null();
    } else if (const auto text = expected.string()) {
        same = value.string() == text;
    } else if (const auto flag = expected.boolean()) {
        same = value.boolean() == flag;
    } else {
        const auto integer = integer_spelling(expected);
        same = !integer.empty()
                   ? integer_spelling(value) == integer
                   : value.wide_integer() == nullptr && value.number() == expected.number();
    }
    return same ? Match::yes : Match::no;
}

Match type_match(const json::Value& value, std::string_view type) {
    bool matches = false;
    if (type == "object") {
        matches = value.ordered_object() != nullptr;
    } else if (type == "array") {
        matches = value.array() != nullptr;
    } else if (type == "string") {
        matches = value.string().has_value();
    } else if (type == "boolean") {
        matches = value.boolean().has_value();
    } else if (type == "null") {
        matches = value.is_null();
    } else if (type == "number") {
        matches = (value.wide_integer() != nullptr) || value.number();
    } else if (type == "integer") {
        const auto number = value.number();
        matches = (value.wide_integer() != nullptr) || (number && std::trunc(*number) == *number);
    } else {
        return Match::unknown;
    }
    return matches ? Match::yes : Match::no;
}

template <typename Check>
Match one_or_more(const json::Array& entries, bool exactly_one, const Check& check) {
    unsigned matches = 0;
    bool unknown = false;
    for (const auto& entry : entries) {
        switch (check(entry)) {
        case Match::yes:
            if (!exactly_one)
                return Match::yes;
            if (++matches > 1)
                return Match::no;
            break;
        case Match::unknown:
            unknown = true;
            break;
        case Match::no:
            break;
        }
    }
    if (unknown)
        return Match::unknown;
    return matches == 1 ? Match::yes : Match::no;
}

Match type_match(const json::Value& value, const json::Value* rule) {
    if (const auto type = rule->string())
        return type_match(value, *type);
    if (const auto* types = rule->array()) {
        return one_or_more(*types, false, [&](const json::Value& candidate) {
            const auto type = candidate.string();
            return type ? type_match(value, *type) : Match::unknown;
        });
    }
    return Match::unknown;
}

Match combined(Match left, Match right) {
    if (left == Match::no || right == Match::no)
        return Match::no;
    return left == Match::yes && right == Match::yes ? Match::yes : Match::unknown;
}

bool supported_dialect(const json::OrderedObject& object) {
    const auto* dialect = json::get(object, "$schema");
    if (dialect == nullptr)
        return true;
    const auto uri = dialect->string();
    return uri == "https://json-schema.org/draft/2020-12/schema" ||
           uri == "https://json-schema.org/draft/2020-12/schema#";
}

std::optional<std::string> pointer_key(std::string_view token) {
    std::string key;
    for (std::size_t index = 0; index < token.size(); ++index) {
        if (token[index] != '~') {
            key += token[index];
        } else {
            ++index;
            if (index == token.size() || (token[index] != '0' && token[index] != '1')) {
                return std::nullopt;
            }
            key += token[index] == '0' ? '~' : '/';
        }
    }
    return key;
}

struct Node {
    const json::Value* value;
    const json::Value* rule;
};

enum class MatchGroup { all, any, one };

struct Children {
    std::span<const json::Value> array;
    std::span<const json::OrderedObject::value_type> object;
    const json::OrderedObject* properties = nullptr;
    const json::Value* repeated_rule = nullptr;
    MatchGroup group = MatchGroup::all;
    Match result = Match::yes;
    unsigned matches = 0;
    bool unknown = false;
    bool active = false;
};

struct RuleFrame {
    const json::Value* value = nullptr;
    const json::OrderedObject* enclosing = nullptr;
    std::size_t keyword_index = 0;
    Match result = Match::unknown;
    Children children{};
};

class UnionMatch {
  public:
    explicit UnionMatch(const json::Value* root) : root_(root) {
    }
    Match schema(Node node);

  private:
    bool consume(std::size_t count);
    const json::Value* reference(const json::Value& rule);
    RuleFrame start(Node node);
    std::optional<Node> keyword(RuleFrame& frame);
    void object_keyword(RuleFrame& frame, std::string_view key, const json::Value& rule);
    void array_keyword(RuleFrame& frame, std::string_view key, const json::Value& rule);
    std::optional<Node> next_child(RuleFrame& frame);
    static void accept_child(Children& group, Match result);
    static Match finish_children(const Children& group);
    Match required(const json::OrderedObject& value, const json::Array& names);
    const json::Value* root_;
    unsigned remaining_ = 16'384;
};

bool UnionMatch::consume(std::size_t count) {
    if (count > remaining_) {
        remaining_ = 0;
        return false;
    }
    remaining_ -= static_cast<unsigned>(count);
    return true;
}

const json::Value* UnionMatch::reference(const json::Value& rule) {
    const auto uri = rule.string();
    if (!uri || !consume(uri->size()) || uri->find('%') != std::string_view::npos)
        return nullptr;
    if (*uri == "#")
        return root_;
    if (uri->substr(0, 2) != "#/")
        return nullptr;
    auto pointer = uri->substr(1);
    const auto* target = root_;
    while (!pointer.empty()) {
        pointer.remove_prefix(1);
        const auto separator = pointer.find('/');
        const auto* object = target->ordered_object();
        if ((object == nullptr) || !consume(1 + object->size()) ||
            (target != root_ && json::get(*object, "$id") != nullptr)) {
            return nullptr;
        }
        const auto key = pointer_key(pointer.substr(0, separator));
        target = key ? json::get(*object, *key) : nullptr;
        if (target == nullptr || separator == std::string_view::npos)
            return target;
        pointer.remove_prefix(separator);
    }
    return target;
}

RuleFrame UnionMatch::start(Node node) {
    RuleFrame frame{node.value};
    if (!consume(1))
        return frame;
    if (const auto boolean = node.rule->boolean()) {
        frame.result = *boolean ? Match::yes : Match::no;
        return frame;
    }
    const auto* object = node.rule->ordered_object();
    if (object == nullptr || !consume(object->size()) || !supported_dialect(*object) ||
        (node.rule != root_ && json::get(*object, "$id") != nullptr)) {
        return frame;
    }
    const auto* type = json::get(*object, "type");
    if (type != nullptr && type->array() != nullptr && !consume(type->array()->size()))
        return frame;
    frame.result = type != nullptr ? type_match(*node.value, type) : Match::yes;
    frame.enclosing = object;
    return frame;
}

void UnionMatch::accept_child(Children& group, Match result) {
    if (group.group == MatchGroup::all) {
        group.result = combined(group.result, result);
    } else if (result == Match::yes) {
        ++group.matches;
    } else if (result == Match::unknown) {
        group.unknown = true;
    }
}

Match UnionMatch::finish_children(const Children& group) {
    if (group.group == MatchGroup::all)
        return group.result;
    if (group.group == MatchGroup::any && group.matches != 0)
        return Match::yes;
    if (group.matches > 1)
        return Match::no;
    if (group.unknown)
        return Match::unknown;
    return group.matches == 1 ? Match::yes : Match::no;
}

std::optional<Node> UnionMatch::next_child(RuleFrame& frame) {
    auto& group = frame.children;
    if (group.result == Match::no || group.matches > 1 ||
        (group.group == MatchGroup::any && group.matches != 0)) {
        group.array = {};
        group.object = {};
        return std::nullopt;
    }
    if (!group.array.empty()) {
        const auto* entry = &group.array.front();
        group.array = group.array.subspan(1);
        return group.repeated_rule != nullptr ? Node{entry, group.repeated_rule}
                                              : Node{frame.value, entry};
    }
    while (!group.object.empty()) {
        const auto& [name, entry] = group.object.front();
        group.object = group.object.subspan(1);
        if (!consume(1 + (group.properties != nullptr ? group.properties->size() : 0))) {
            group.result = Match::unknown;
            group.object = {};
            break;
        }
        const auto* rule =
            group.properties != nullptr ? json::get(*group.properties, name) : nullptr;
        if (group.repeated_rule != nullptr) {
            if (rule == nullptr)
                return Node{&entry, group.repeated_rule};
        } else if (rule != nullptr) {
            return Node{&entry, rule};
        }
    }
    return std::nullopt;
}

Match UnionMatch::required(const json::OrderedObject& value, const json::Array& names) {
    for (const auto& entry : names) {
        if (!consume(1 + value.size()))
            return Match::unknown;
        const auto name = entry.string();
        if (!name)
            return Match::unknown;
        if (json::get(value, *name) == nullptr)
            return Match::no;
    }
    return Match::yes;
}

Match minimum_items(const json::Value& value, const json::Value* rule) {
    const auto* items = value.array();
    if (items == nullptr)
        return Match::yes;
    const auto minimum = rule->number();
    if (!minimum || *minimum < 0 || std::trunc(*minimum) != *minimum)
        return Match::unknown;
    return static_cast<double>(items->size()) >= *minimum ? Match::yes : Match::no;
}

void UnionMatch::object_keyword(RuleFrame& frame, std::string_view key, const json::Value& rule) {
    const auto* object = frame.value->ordered_object();
    if (object == nullptr)
        return;
    auto& group = frame.children;
    if (key == "required") {
        const auto* names = rule.array();
        group.result = names != nullptr ? required(*object, *names) : Match::unknown;
    } else if (key == "properties") {
        group.properties = rule.ordered_object();
        if (group.properties != nullptr)
            group.object = *object;
        else
            group.result = Match::unknown;
    } else if (json::get(*frame.enclosing, "patternProperties") != nullptr) {
        group.result = Match::unknown;
    } else {
        const auto* declared = json::get(*frame.enclosing, "properties");
        group.properties = declared != nullptr ? declared->ordered_object() : nullptr;
        group.object = *object;
        group.repeated_rule = &rule;
    }
}

void UnionMatch::array_keyword(RuleFrame& frame, std::string_view key, const json::Value& rule) {
    auto& group = frame.children;
    if (key == "items") {
        if (json::get(*frame.enclosing, "prefixItems") != nullptr) {
            group.result = Match::unknown;
        } else if (const auto* items = frame.value->array()) {
            group.array = *items;
            group.repeated_rule = &rule;
        }
        return;
    }
    const auto* entries = rule.array();
    if (entries == nullptr) {
        group.result = Match::unknown;
    } else if (key == "enum") {
        group.result = one_or_more(*entries, false, [&](const json::Value& entry) {
            return consume(1) ? equal(*frame.value, entry) : Match::unknown;
        });
    } else {
        group.array = *entries;
        if (key == "oneOf")
            group.group = MatchGroup::one;
        else if (key == "anyOf")
            group.group = MatchGroup::any;
    }
}

bool annotation(std::string_view key) {
    constexpr std::array<std::string_view, 14> keys{
        "$schema",  "$id",         "$defs",         "$anchor",  "$comment",
        "title",    "description", "default",       "examples", "deprecated",
        "readOnly", "writeOnly",   "discriminator", "format",
    };
    return std::ranges::find(keys, key) != keys.end();
}

std::optional<Node> UnionMatch::keyword(RuleFrame& frame) {
    const auto& [key, rule] = (*frame.enclosing)[frame.keyword_index++];
    auto& group = frame.children;
    group = {};
    group.active = true;
    if (key == "$ref") {
        if (const auto* target = reference(rule))
            return Node{frame.value, target};
        group.result = Match::unknown;
    } else if (key == "minItems") {
        group.result = minimum_items(*frame.value, &rule);
    } else if (key == "const") {
        group.result = equal(*frame.value, rule);
    } else if (key == "properties" || key == "required" || key == "additionalProperties") {
        object_keyword(frame, key, rule);
    } else if (key == "items" || key == "enum" || key == "allOf" || key == "anyOf" ||
               key == "oneOf") {
        array_keyword(frame, key, rule);
    } else if (key != "type" && !annotation(key)) {
        group.result = Match::unknown;
    }
    return std::nullopt;
}

Match UnionMatch::schema(Node node) {
    std::array<RuleFrame, 32> stack;
    stack.front() = start(node);
    std::size_t depth = 0;
    while (true) {
        auto& frame = stack[depth];
        if (frame.result == Match::no || frame.enclosing == nullptr ||
            (!frame.children.active && frame.keyword_index == frame.enclosing->size())) {
            if (depth == 0)
                return frame.result;
            --depth;
            accept_child(stack[depth].children, frame.result);
            continue;
        }
        const auto child = frame.children.active ? next_child(frame) : keyword(frame);
        if (child) {
            if (depth + 1 == stack.size())
                accept_child(frame.children, Match::unknown);
            else
                stack[++depth] = start(*child);
        } else if (frame.children.active && frame.children.array.empty() &&
                   frame.children.object.empty()) {
            frame.result = combined(frame.result, finish_children(frame.children));
            frame.children.active = false;
        }
    }
}

}

bool matches_tool_union(ToolUnionInput input) {
    const auto* object = input.root->ordered_object();
    return object != nullptr && supported_dialect(*object) &&
           UnionMatch(input.root).schema({.value = input.value, .rule = input.schema}) ==
               Match::yes;
}

}
