#pragma once
#include "sglang/serving_http/model_client.h"
#include "sglang/serving_http/types.h"
#include "sglang/utf8.h"

namespace sglang::serving_http {

class TextStops {
  public:
    explicit TextStops(const std::vector<std::string>& stops);
    struct Pattern {
        std::string text;
        std::vector<std::uint32_t> border;
    };
    std::vector<Pattern> patterns;
};

class TextStopMatcher {
  public:
    explicit TextStopMatcher(const TextStops& stops);
    void push(std::string_view t);
    std::optional<std::size_t> match(bool ord) const;
    std::size_t bytes() const;
    bool has_match(std::size_t i) const;
    std::size_t matched_start(std::size_t i) const;
    std::size_t matched_end(std::size_t i) const;
    std::size_t safe_end() const;

  private:
    struct State {
        std::size_t prefix = 0;
        std::size_t end = 0;
        std::optional<std::size_t> start;
    };
    const TextStops* stops_;
    std::vector<State> states_;
    std::size_t seen_ = 0;
};

class TextStopBuffer {
  public:
    explicit TextStopBuffer(const TextStops& stops);
    void push(std::string_view t);
    std::optional<std::size_t> match() const;
    bool pending() const;
    std::string take(bool fin, std::optional<std::size_t> m, bool inc = false);

  private:
    TextStopMatcher matcher_;
    std::string pending_;
    std::size_t offset_ = 0;
    std::size_t consumed_ = 0;
};

struct NativeTextStops {
    const Tokenizer* tokenizer = nullptr;
    TextStops stops;
};

class TokenTextStop {
  public:
    explicit TokenTextStop(std::shared_ptr<const TextStops> stops);
    void push(std::string_view piece, bool term);
    int match_native(const Tokenizer& tok, const int* ids, int n, bool term,
                     std::optional<std::size_t>& m);
    std::optional<std::size_t> match(bool ord) const;

  private:
    std::shared_ptr<const TextStops> stops_;
    TextStopMatcher matcher_;
    Utf8Stream utf8_;
};

using TextStopMatch = std::function<int(const int*, int, bool, std::optional<std::size_t>&)>;
using TextStopFactory = std::function<TextStopMatch()>;
TextStopFactory make_native_text_stop(std::shared_ptr<const NativeTextStops> stops);

}
