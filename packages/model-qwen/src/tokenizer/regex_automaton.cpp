#include "sglang/tokenizer/regex.h"

#include "sglang/utf8.h"

#include <algorithm>
#include <bitset>
#include <map>
#include <optional>
#include <utility>
#include <stdexcept>

namespace sglang::tokenizer::regex {
namespace {

constexpr int max_nfa_states = 4096;
constexpr int max_schema_subsets = 1024;
constexpr int max_tool_subsets = 4096;
using Kind = Expression::Kind;
using Utf8Bytes = std::array<unsigned, 4>;

struct Edge {
    unsigned first;
    unsigned last;
    int next;
};

struct Node {
    std::vector<int> empty;
    std::vector<Edge> bytes;
};

struct Endpoints {
    int start;
    int finish;
};

struct ByteRange {
    Utf8Bytes low;
    Utf8Bytes high;
    unsigned offset;
};

struct ByteBranch {
    ByteRange range;
    int start;
};

struct Emission {
    const Expression* expression;
    Endpoints endpoints;
    std::size_t child = 0;
    int loop_end = -1;
};
Utf8Bytes utf8_bytes(char32_t scalar) {
    std::string text;
    append_utf8(text, scalar);
    Utf8Bytes bytes{};
    std::copy(text.begin(), text.end(), bytes.begin());
    for (auto& byte : bytes) {
        byte &= 0xff;
    }
    return bytes;
}

class Nfa {
  public:
    Nfa() {
        add_node();
        add_node();
    }
    void emit(const Expression& expression);
    std::vector<State> determinize(int limit) const;

  private:
    int add_node();
    void character(const std::vector<Range>& ranges, Endpoints endpoints);
    void byte_range(ByteRange range, Endpoints endpoints, unsigned size);
    std::optional<Emission> sequence(Emission& frame);
    std::optional<Emission> alternate(Emission& frame);
    std::optional<Emission> repeat(Emission& frame);
    void xml_text(Endpoints endpoints);
    std::vector<int> subset(const std::vector<int>& states, unsigned byte) const;

    std::vector<Node> nodes_;
};

int Nfa::add_node() {
    if (nodes_.size() == max_nfa_states) {
        throw std::invalid_argument("regex exceeds the 4096-state NFA limit");
    }
    const int state = static_cast<int>(nodes_.size());
    nodes_.emplace_back();
    return state;
}

void push_byte_branches(std::array<ByteBranch, 7>& pending, std::size_t& count, ByteBranch branch,
                        unsigned size) {
    const auto& [low, high, offset] = branch.range;
    if (low[offset] == high[offset]) {
        pending[count++] = branch;
        return;
    }
    Utf8Bytes floor{};
    Utf8Bytes ceiling{};
    floor.fill(0x80);
    ceiling.fill(0xbf);
    const auto* const lower_suffix = low.begin() + offset + 1;
    const auto* const upper_suffix = high.begin() + offset + 1;
    const bool lower_partial =
        !std::all_of(lower_suffix, low.begin() + size, [](unsigned byte) { return byte == 0x80; });
    const bool upper_partial =
        !std::all_of(upper_suffix, high.begin() + size, [](unsigned byte) { return byte == 0xbf; });
    const auto push = [&](ByteRange range) { pending[count++] = {range, branch.start}; };
    if (upper_partial) {
        floor[offset] = high[offset];
        push({floor, high, offset});
    }
    const unsigned first = low[offset] + static_cast<unsigned>(lower_partial);
    const unsigned last = high[offset] - static_cast<unsigned>(upper_partial);
    if (first <= last) {
        floor[offset] = first;
        ceiling[offset] = last;
        push({floor, ceiling, offset});
    }
    if (lower_partial) {
        ceiling[offset] = low[offset];
        push({low, ceiling, offset});
    }
}

void Nfa::byte_range(ByteRange range, Endpoints endpoints, unsigned size) {
    std::array<ByteBranch, 7> pending{};
    std::size_t count = 0;
    int start = endpoints.start;
    while (true) {
        if (range.offset + 1 == size) {
            nodes_[start].bytes.push_back({
                range.low[range.offset],
                range.high[range.offset],
                endpoints.finish,
            });
        } else {
            push_byte_branches(pending, count, {range, start}, size);
        }
        if (count == 0) {
            return;
        }
        const auto branch = pending[--count];
        range = branch.range;
        start = add_node();
        nodes_[branch.start].bytes.push_back({
            range.low[range.offset],
            range.high[range.offset],
            start,
        });
        ++range.offset;
    }
}

void Nfa::character(const std::vector<Range>& ranges, Endpoints endpoints) {
    constexpr std::array scalar_groups{
        std::pair{Range{0, 0x7f}, 1U},           std::pair{Range{0x80, 0x7ff}, 2U},
        std::pair{Range{0x800, 0xd7ff}, 3U},     std::pair{Range{0xe000, 0xffff}, 3U},
        std::pair{Range{0x10000, 0x10ffff}, 4U},
    };
    for (const auto range : ranges) {
        for (const auto& [group, size] : scalar_groups) {
            const auto low = std::max(range.first, group.first);
            const auto high = std::min(range.last, group.last);
            if (low <= high) {
                byte_range({utf8_bytes(low), utf8_bytes(high), 0}, endpoints, size);
            }
        }
    }
}

std::optional<Emission> Nfa::sequence(Emission& frame) {
    const auto& children = frame.expression->children;
    if (frame.child == children.size()) {
        nodes_[frame.endpoints.start].empty.push_back(frame.endpoints.finish);
        return std::nullopt;
    }
    const int next = add_node();
    const int start = std::exchange(frame.endpoints.start, next);
    return Emission{&children[frame.child++], {start, next}};
}

std::optional<Emission> Nfa::alternate(Emission& frame) {
    const auto& children = frame.expression->children;
    if (frame.child == children.size()) {
        return std::nullopt;
    }
    const int branch = add_node();
    nodes_[frame.endpoints.start].empty.push_back(branch);
    return Emission{&children[frame.child++], {branch, frame.endpoints.finish}};
}

std::optional<Emission> Nfa::repeat(Emission& frame) {
    const auto& expression = *frame.expression;
    const auto minimum = static_cast<std::size_t>(expression.minimum);
    const auto& child = expression.children.front();
    auto& [start, finish] = frame.endpoints;
    if (frame.child < minimum ||
        (expression.maximum >= 0 && frame.child < static_cast<std::size_t>(expression.maximum))) {
        if (frame.child++ >= minimum) {
            nodes_[start].empty.push_back(finish);
        }
        const int next = add_node();
        return Emission{&child, {std::exchange(start, next), next}};
    }
    if (expression.maximum < 0) {
        if (frame.loop_end < 0) {
            frame.loop_end = add_node();
            return Emission{&child, {start, frame.loop_end}};
        }
        nodes_[frame.loop_end].empty.push_back(start);
    }
    nodes_[start].empty.push_back(finish);
    return std::nullopt;
}

using MarkerTransitions = std::array<int, 128>;

std::vector<MarkerTransitions> xml_marker_trie() {
    constexpr std::string_view markers[] = {
        "</parameter>",
        "<parameter=",
        "</function>",
        "</tool_call>",
    };
    std::vector<MarkerTransitions> trie(1);
    for (const auto marker : markers) {
        std::size_t parent = 0;
        for (std::size_t index = 0; index < marker.size(); ++index) {
            const auto byte = static_cast<unsigned char>(marker[index]);
            int next = trie[parent][byte];
            if (index + 1 == marker.size()) {
                trie[parent][byte] = dead_state;
                break;
            }
            if (next == 0) {
                next = static_cast<int>(trie.size());
                trie[parent][byte] = next;
                trie.emplace_back();
            }
            parent = next;
        }
    }
    return trie;
}

void Nfa::xml_text(Endpoints endpoints) {
    const auto [start, finish] = endpoints;
    static const auto trie = xml_marker_trie();
    const int root = add_node();
    nodes_[start].empty.push_back(root);
    for (std::size_t index = 1; index < trie.size(); ++index) {
        add_node();
    }
    const int unicode = add_node();
    character({{0x80, 0x10ffff}}, {unicode, root});
    for (std::size_t index = 0; index < trie.size(); ++index) {
        auto& state = nodes_[root + index];
        state.empty = {finish, unicode};
        auto transitions = trie[index];
        transitions['<'] = trie.front()['<'];
        for (unsigned first = 0; first < transitions.size();) {
            const int next = transitions[first];
            unsigned end = first + 1;
            while (end < transitions.size() && transitions[end] == next) {
                ++end;
            }
            if (next != dead_state) {
                state.bytes.push_back({first, end - 1, root + next});
            }
            first = end;
        }
    }
}

void Nfa::emit(const Expression& expression) {
    std::vector<Emission> pending{{&expression, {0, 1}}};
    while (!pending.empty()) {
        auto& frame = pending.back();
        std::optional<Emission> child;
        switch (frame.expression->kind) {
        case Kind::character:
            character(frame.expression->ranges, frame.endpoints);
            break;
        case Kind::sequence:
            child = sequence(frame);
            break;
        case Kind::alternate:
            child = alternate(frame);
            break;
        case Kind::repeat:
            child = repeat(frame);
            break;
        case Kind::xml_text:
            xml_text(frame.endpoints);
            break;
        }
        if (child) {
            pending.push_back(*child);
        } else {
            pending.pop_back();
        }
    }
}

std::vector<int> Nfa::subset(const std::vector<int>& states, unsigned byte) const {
    std::bitset<max_nfa_states> seen;
    std::vector<int> next;
    const auto enqueue = [&](int state) {
        if (!seen.test(state)) {
            seen.set(state);
            next.push_back(state);
        }
    };
    if (states.empty()) {
        enqueue(0);
    }
    for (const int state : states) {
        for (const auto edge : nodes_[state].bytes) {
            if (edge.first <= byte && byte <= edge.last) {
                enqueue(edge.next);
            }
        }
    }
    std::size_t index = 0;
    while (index < next.size()) {
        for (const int state : nodes_[next[index++]].empty) {
            enqueue(state);
        }
    }
    std::sort(next.begin(), next.end());
    return next;
}

std::vector<State> Nfa::determinize(int limit) const {
    std::array<bool, 257> split{};
    split.front() = split.back() = true;
    for (const auto& node : nodes_) {
        for (const auto edge : node.bytes) {
            split[edge.first] = split[edge.last + 1] = true;
        }
    }
    std::vector<unsigned> alphabet;
    for (unsigned byte = 0; byte < split.size(); ++byte) {
        if (split[byte]) {
            alphabet.push_back(byte);
        }
    }
    std::map<std::vector<int>, int> indices;
    const auto initial = indices.emplace(subset({}, 0), 0).first;
    std::vector<const std::vector<int>*> subsets{&initial->first};
    std::vector<State> states;
    for (std::size_t index = 0; index < subsets.size(); ++index) {
        const auto& current = *subsets[index];
        State state{{}, std::binary_search(current.begin(), current.end(), 1)};
        for (std::size_t letter = 1; letter < alphabet.size(); ++letter) {
            const unsigned start = alphabet[letter - 1];
            auto next = subset(current, start);
            int target = dead_state;
            if (!next.empty()) {
                const auto [entry, inserted] =
                    indices.try_emplace(std::move(next), static_cast<int>(subsets.size()));
                target = entry->second;
                if (inserted) {
                    if (subsets.size() == static_cast<std::size_t>(limit)) {
                        throw std::invalid_argument("regex exceeds the " + std::to_string(limit) +
                                                    "-state DFA limit");
                    }
                    subsets.push_back(&entry->first);
                }
            }
            std::fill(state.next.begin() + start, state.next.begin() + alphabet[letter], target);
        }
        states.push_back(state);
    }
    return states;
}

std::array<int, 257> signature(const State& state, const std::vector<int>& classes) {
    std::array<int, 257> result{};
    result.front() = static_cast<int>(state.accepting);
    std::transform(state.next.begin(), state.next.end(), result.begin() + 1,
                   [&](int target) { return target == dead_state ? dead_state : classes[target]; });
    return result;
}

std::vector<State> minimize(const std::vector<State>& states, std::size_t limit) {
    std::vector<int> classes(states.size(), 0);
    while (true) {
        std::map<std::array<int, 257>, int> groups;
        std::vector<int> next;
        next.reserve(states.size());
        for (const auto& state : states) {
            const int number = static_cast<int>(groups.size());
            const auto [entry, inserted] = groups.try_emplace(signature(state, classes), number);
            next.push_back(entry->second);
        }
        if (groups.size() > limit) {
            throw std::invalid_argument("schema exceeds the " + std::to_string(limit) +
                                        "-state minimized DFA limit");
        }
        if (classes == next) {
            std::vector<State> result(groups.size());
            for (const auto& [key, index] : groups) {
                auto& state = result[index];
                state.accepting = key.front() != 0;
                std::copy(key.begin() + 1, key.end(), state.next.begin());
            }
            return result;
        }
        classes = std::move(next);
    }
}

std::vector<State> build(const Expression& expression, int subset_limit) {
    Nfa automaton;
    automaton.emit(expression);
    return automaton.determinize(subset_limit);
}
}

std::vector<State> determinize(const Expression& expression) {
    return build(expression, max_dfa_states);
}

std::vector<State> determinize_schema(const Expression& expression) {
    return minimize(build(expression, max_schema_subsets), max_dfa_states);
}

std::vector<State> determinize_tool(const Expression& expression) {
    return minimize(build(expression, max_tool_subsets), max_tool_dfa_states);
}

}
