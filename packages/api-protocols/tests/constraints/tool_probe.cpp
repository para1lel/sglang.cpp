#include "sglang/model_qwen/detail/plugin/model_state.h"
#include "sglang/decoder_constraint.h"
#include "sglang/server/http.h"
#include "sglang/server/text_completion.h"

#include <iostream>

namespace {

using namespace sglang;

bool allowed(const ConstraintCursor& cursor, int token) {
    return std::binary_search(cursor.ids().begin(), cursor.ids().end(), token);
}

void check_mask(const ConstraintCursor& cursor) {
    const auto& ids = cursor.ids();
    const auto& mask = cursor.mask();
    if (!std::is_sorted(ids.begin(), ids.end()) ||
        std::adjacent_find(ids.begin(), ids.end()) != ids.end() ||
        (ids.size() > constraint_max_candidates) != !mask.empty()) {
        throw std::logic_error("Invalid candidate representation");
    }
    if (!mask.empty()) {
        std::vector<std::uint32_t> expected(constraint_mask_words);
        for (const auto id : ids) {
            expected.at(id / 32) |= std::uint32_t{1} << (static_cast<unsigned int>(id) % 32U);
        }
        if (mask != expected) {
            throw std::logic_error("Dense mask differs from the allowed token IDs");
        }
    }
}

void print_state(const ConstraintCursor& cursor, bool terminal) {
    std::cout << "state " << cursor.ids().size() << ' ' << !cursor.mask().empty() << ' '
              << allowed(cursor, end_of_text) << ' ' << allowed(cursor, end_of_message) << ' '
              << terminal << '\n';
}

void walk(const TokenConstraint& constraint, const json::Array& tokens, int remaining) {
    ConstraintCursor live;
    ConstraintCursor draft;
    bool terminal = false;
    std::cout << "minimum " << constraint.minimum_tokens() << '\n';
    for (const auto& value : tokens) {
        const auto id = value.unsigned_integer().value_or(model_vocab_size);
        if (id >= model_vocab_size) {
            throw std::invalid_argument("Expected a checkpoint token ID");
        }
        const auto token = static_cast<int>(id);
        live.candidates(constraint, remaining);
        check_mask(live);
        print_state(live, terminal);
        if (!allowed(live, token) || remaining == 0 || terminal) {
            std::cout << "rejected " << token << '\n';
            return;
        }
        draft.reset_to(live);
        terminal = draft.commit(token, constraint, remaining - 1);
        live.candidates(constraint, remaining);
        if (!allowed(live, token)) {
            throw std::logic_error("Trial commit changed the live cursor");
        }
        --remaining;
        if (live.commit(token, constraint, remaining) != terminal) {
            throw std::logic_error("Live and trial commits returned different stop decisions");
        }
        std::cout << "accepted " << token << '\n';
    }
    live.candidates(constraint, remaining);
    check_mask(live);
    print_state(live, terminal);
}

void probe(const server::CompletionTokenizer& tokenizer, std::string_view input) {
    const auto parsed = json::parse(input);
    const auto* values = parsed.array();
    if (values == nullptr || values->size() != 2) {
        throw std::invalid_argument("Expected a request body string and output text or token IDs");
    }
    const auto body = values->at(0).string();
    if (!body) {
        throw std::invalid_argument("Expected a request body string and output text or token IDs");
    }
    const auto request = server::parse_chat_request(*body, tokenizer);
    const auto& output = values->at(1);
    json::Array encoded;
    if (const auto text = output.string()) {
        for (const auto token : tokenizer.get().encode(*text)) {
            encoded.emplace_back(static_cast<int>(token));
        }
    } else if (const auto* ids = output.array()) {
        encoded = *ids;
    } else {
        throw std::invalid_argument("Expected output text or token IDs");
    }
    std::string prompt;
    std::string quoted;
    for (const auto token : request.prompt) {
        prompt += tokenizer.get().piece(token);
    }
    json::append_quoted(quoted, prompt);
    std::cout << "prompt " << quoted << '\n';
    if (const auto& constraint = request.model_constraint) {
        SglangQwenConstraintV1 view{};
        constraint->borrow(constraint.get(), &view);
        walk(TokenConstraint(view), encoded, request.options.max_new_tokens);
    } else {
        std::cout << "unconstrained\n";
    }
}

}

int main(int argc, char* const* argv) try {
    if (argc != 2) {
        std::cerr << "Usage: tool_probe CHECKPOINT\n";
        return 64;
    }
    const auto model = model_qwen::create_model({
        .checkpoint = argv[1],
        .accelerator = {},
        .use_model_sampling = true,
        .reasoning = true,
        .tool_calls = true,
    });
    const server::CompletionTokenizer tokenizer({&model_qwen::model_api(), model.get()});
    for (std::string line; std::getline(std::cin, line);) {
        try {
            probe(tokenizer, line);
        } catch (const std::invalid_argument& error) {
            std::cout << "invalid " << error.what() << '\n';
        } catch (const server::HttpError& error) {
            std::cout << "invalid " << error.what() << '\n';
        }
        std::cout << "end\n";
    }
} catch (...) {
    std::terminate();
}
