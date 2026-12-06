#include "sglang/tokenizer/tokenizer.h"

#include "sglang/json.h"
#include "sglang/tokenizer/digest.h"
#include "sglang/tokenizer/unicode.h"
#include "sglang/utf8.h"

#include <algorithm>
#include <array>
#include <bit>
#include <fstream>
#include <iterator>
#include <mutex>
#include <optional>
#include <queue>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>

namespace sglang {
namespace {

struct Profile {
    std::size_t file_size;
    std::string_view sha256;
    TokenId vocab_size;
    TokenId mapped_vocab_size;
    std::span<const TokenId> eos_ids;
    std::string_view added_starts;
    decltype(&tokenizer::split_pieces) split;
};

const Profile& profile_for(TokenizerProfile profile) {
    static constexpr std::array qwen_eos{end_of_text, end_of_message};
    static constexpr std::array<TokenId, 1> deepseek_eos{1};
    static constexpr TokenId deepseek_vocab_size = 129280;
    static constexpr Profile qwen{
        model::qwen_tokenizer_size,
        model::qwen_tokenizer_sha256,
        model_vocab_size,
        model::qwen_tokenizer_mapped_vocab,
        qwen_eos,
        "<",
        tokenizer::split_pieces,
    };
    static constexpr Profile deepseek_v41{
        6367257,
        "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b",
        deepseek_vocab_size,
        deepseek_vocab_size,
        deepseek_eos,
        "<\xef",
        tokenizer::split_deepseek_v41_pieces,
    };
    switch (profile) {
    case TokenizerProfile::qwen:
        return qwen;
    case TokenizerProfile::deepseek_v41:
        return deepseek_v41;
    }
    throw std::invalid_argument("Unknown tokenizer profile");
}

json::Value read_checkpoint(const std::filesystem::path& path, const Profile& profile) {
    std::ifstream input(path, std::ios::binary);
    std::string bytes(profile.file_size, '\0');
    if (!input.read(bytes.data(), static_cast<std::streamsize>(bytes.size())) ||
        input.peek() != std::char_traits<char>::eof() || input.bad() ||
        tokenizer::sha256(bytes) != profile.sha256) {
        throw std::runtime_error("Cannot read pinned tokenizer.json or SHA-256 differs");
    }
    return json::parse(bytes);
}

std::uint64_t pair_key(TokenId left, TokenId right) {
    return (static_cast<std::uint64_t>(left) << 32) | right;
}

std::uint64_t mix_pair(std::uint64_t key) {
    key = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9ULL;
    key = (key ^ (key >> 27)) * 0x94d049bb133111ebULL;
    return key ^ (key >> 31);
}

template <typename Value> Value required(std::optional<Value> value) {
    if (!value.has_value())
        throw std::bad_optional_access();
    return *value;
}

std::array<unsigned char, 324> inverse_alphabet() {
    std::array<unsigned char, 324> inverse{};
    unsigned extra = 256;
    for (unsigned byte = 0; byte < 256; ++byte) {
        const bool direct =
            (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        inverse[direct ? byte : extra++] = static_cast<unsigned char>(byte);
    }
    return inverse;
}
}

struct Tokenizer::Model {
    struct Merge {
        std::uint64_t key = UINT64_MAX;
        std::uint32_t rank{};
        TokenId result{};
    };

    Model(const json::Object& root, const Profile& settings);
    std::size_t merge_slot(std::uint64_t key) const;
    void bpe(std::string_view bytes, std::vector<TokenId>& output, std::size_t limit) const;

    const Profile& profile;
    std::vector<std::string> pieces;
    std::vector<bool> special;
    std::array<TokenId, 256> byte_ids{};
    std::vector<TokenId> added;
    std::vector<Merge> merges;
    mutable std::once_flag piece_index_ready;
    mutable std::unordered_multimap<std::string_view, TokenId> piece_index;
};

Tokenizer::Model::Model(const json::Object& root, const Profile& settings)
    : profile(settings), pieces(profile.mapped_vocab_size), special(profile.mapped_vocab_size) {
    for (const auto& value : *root.at("added_tokens").array()) {
        const auto& entry = *value.object();
        const auto id = static_cast<TokenId>(required(entry.at("id").unsigned_integer()));
        special[id] = required(entry.at("special").boolean());
        pieces[id] = required(entry.at("content").string());
        added.push_back(id);
    }
    std::ranges::sort(added, {}, [&](TokenId id) -> std::string_view { return pieces[id]; });
    const auto inverse = inverse_alphabet();
    const auto& model = *root.at("model").object();
    const auto& vocab = *model.at("vocab").object();
    std::unordered_map<std::string_view, TokenId> ids;
    ids.reserve(vocab.size());
    for (const auto& [text, value] : vocab) {
        const auto id = static_cast<TokenId>(required(value.unsigned_integer()));
        ids.emplace(text, id);
        auto& bytes = pieces[id];
        if (!bytes.empty()) {
            continue;
        }
        for (const auto scalar : read_utf8(text)) {
            bytes.push_back(static_cast<char>(inverse.at(scalar)));
        }
        if (bytes.size() == 1) {
            byte_ids[static_cast<unsigned char>(bytes.front())] = id;
        }
    }
    const auto& rules = *model.at("merges").array();
    merges.resize(std::bit_ceil(rules.size() * 2));
    for (std::uint32_t rank = 0; rank < rules.size(); ++rank) {
        const auto rule = required(rules[rank].string());
        const auto divider = rule.find(' ');
        const auto left = rule.substr(0, divider);
        const auto right = rule.substr(divider + 1);
        const auto key = pair_key(ids.at(left), ids.at(right));
        auto combined = std::string(left);
        combined += right;
        const auto result = ids.at(combined);
        auto& merge = merges[merge_slot(key)];
        if (merge.key == UINT64_MAX) {
            merge = {key, rank, result};
        }
    }
}

std::size_t Tokenizer::Model::merge_slot(std::uint64_t key) const {
    const auto mask = merges.size() - 1;
    auto slot = mix_pair(key) & mask;
    while (merges[slot].key != UINT64_MAX && merges[slot].key != key) {
        slot = (slot + 1) & mask;
    }
    return slot;
}

void Tokenizer::Model::bpe(std::string_view bytes, std::vector<TokenId>& output,
                           std::size_t limit) const {
    const auto append = [&](TokenId id) {
        if (output.size() == limit) {
            throw std::length_error("Prompt exceeds the available token budget");
        }
        output.push_back(id);
    };
    if (bytes.size() == 1) {
        append(byte_ids[static_cast<unsigned char>(bytes.front())]);
        return;
    }
    struct Node {
        TokenId id;
        std::size_t previous;
        std::size_t next;
    };
    const auto end = bytes.size();
    std::vector<Node> nodes;
    nodes.reserve(end);
    for (std::size_t index = 0; index < end; ++index) {
        nodes.push_back({
            byte_ids[static_cast<unsigned char>(bytes[index])],
            index == 0 ? end : index - 1,
            index + 1,
        });
    }
    using Candidate =
        std::tuple<std::uint32_t, std::size_t, std::size_t, TokenId, TokenId, TokenId>;
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> pending;
    const auto push_pair = [&](std::size_t index) {
        if (index == end || nodes[index].next == end) {
            return;
        }
        const auto next = nodes[index].next;
        const auto left = nodes[index].id;
        const auto right = nodes[next].id;
        const auto& merge = merges[merge_slot(pair_key(left, right))];
        if (merge.key != UINT64_MAX) {
            pending.emplace(merge.rank, index, next, left, right, merge.result);
        }
    };
    for (std::size_t index = 0; index < end; ++index) {
        push_pair(index);
    }
    while (!pending.empty()) {
        const auto [rank, index, next, left, right, result] = pending.top();
        pending.pop();
        auto& node = nodes[index];
        if (node.next != next || node.id != left || nodes[next].id != right) {
            continue;
        }
        node.id = result;
        node.next = nodes[next].next;
        nodes[next].next = end;
        if (node.next != end) {
            nodes[node.next].previous = index;
        }
        push_pair(node.previous);
        push_pair(index);
    }
    for (std::size_t index = 0; index != end; index = nodes[index].next) {
        append(nodes[index].id);
    }
}

Tokenizer::Tokenizer(const std::filesystem::path& path) : Tokenizer(path, TokenizerProfile::qwen) {
}

Tokenizer::Tokenizer(const std::filesystem::path& path, TokenizerProfile profile)
    : model_(std::make_unique<Model>(*read_checkpoint(path, profile_for(profile)).object(),
                                     profile_for(profile))) {
}

Tokenizer::~Tokenizer() = default;

std::vector<TokenId> Tokenizer::encode(std::string_view input, std::size_t limit,
                                       bool split_special) const {
    return encode_impl(input, limit, split_special, {});
}

std::vector<TokenId> Tokenizer::encode_excluding(
    std::string_view input, std::size_t limit,
    std::span<const std::pair<std::size_t, std::size_t>> literal_ranges) const {
    return encode_impl(input, limit, false, literal_ranges);
}

std::vector<TokenId>
Tokenizer::encode_impl(std::string_view input, std::size_t limit, bool split_special,
                       std::span<const std::pair<std::size_t, std::size_t>> literal_ranges) const {
    std::vector<TokenId> output;
    const auto ordinary = [&](std::string_view span) {
        model_->profile.split(span,
                              [&](std::string_view bytes) { model_->bpe(bytes, output, limit); });
    };
    std::size_t start = 0;
    const auto spelling = [&](TokenId id) -> std::string_view { return model_->pieces[id]; };
    const auto markers = model_->profile.added_starts;
    for (auto offset = input.find_first_of(markers); offset != std::string_view::npos;) {
        const auto suffix = input.substr(offset);
        const auto after = std::ranges::upper_bound(model_->added, suffix, {}, spelling);
        if (after == model_->added.begin()) {
            offset = input.find_first_of(markers, offset + 1);
            continue;
        }
        const auto match = *std::prev(after);
        const auto marker = piece(match, split_special);
        if (marker.empty() || !suffix.starts_with(marker)) {
            offset = input.find_first_of(markers, offset + 1);
            continue;
        }
        const auto end = offset + marker.size();
        while (!literal_ranges.empty() &&
               (literal_ranges.front().second <= offset ||
                literal_ranges.front().first == literal_ranges.front().second)) {
            literal_ranges = literal_ranges.subspan(1);
        }
        if (!literal_ranges.empty() && literal_ranges.front().first < end) {
            offset = input.find_first_of(markers, offset + 1);
            continue;
        }
        ordinary(input.substr(start, offset - start));
        if (output.size() == limit) {
            throw std::length_error("Prompt exceeds the available token budget");
        }
        output.push_back(match);
        start = end;
        offset = input.find_first_of(markers, start);
    }
    ordinary(input.substr(start));
    return output;
}

std::string Tokenizer::decode(std::span<const TokenId> ids, bool skip_special) const {
    std::string bytes;
    for (const auto id : ids) {
        bytes += piece(id, skip_special);
    }
    if (!valid_utf8(bytes)) {
        return repair_utf8(bytes);
    }
    return bytes;
}

TokenId Tokenizer::vocab_size() const {
    return model_->profile.vocab_size;
}

std::span<const TokenId> Tokenizer::eos_ids() const {
    return model_->profile.eos_ids;
}

std::string_view Tokenizer::piece(TokenId id, bool skip_special) const {
    if (id >= model_->pieces.size() || (skip_special && model_->special[id])) {
        return {};
    }
    return model_->pieces[id];
}

void Tokenizer::matching_pieces(std::string_view bytes, std::vector<TokenId>& ids) const {
    std::call_once(model_->piece_index_ready, [this] {
        decltype(model_->piece_index) index;
        index.reserve(model_->pieces.size());
        for (TokenId token = 0; token < model_->pieces.size(); ++token) {
            const auto bytes = piece(token, true);
            if (!bytes.empty()) {
                index.emplace(bytes, token);
            }
        }
        model_->piece_index = std::move(index);
    });
    const auto [first, last] = model_->piece_index.equal_range(bytes);
    for (auto entry = first; entry != last; ++entry) {
        ids.push_back(entry->second);
    }
}

}
