#pragma once

#include <optional>
#include <regex>
#include <string>
#include <string_view>

namespace sglang::server {

class Socket;
class NativeGenerate;
class Tokenizer;
struct HttpRequest;
struct QueuedGenerate;

class OllamaDiscovery {
  public:
    enum class Route { unmatched, responded, chat, generate };

    OllamaDiscovery(NativeGenerate& native_generate, const Tokenizer& model);
    bool overrides_count(std::string_view path) const;
    Route respond_exact(const Socket& connection, const HttpRequest& request, bool later_full,
                        std::string_view earlier_allow) const;
    bool respond_unmatched(const Socket& connection, const HttpRequest& request) const;
    QueuedGenerate prepare_generate(const Socket& connection, const HttpRequest& request,
                                    Route route) const;

  private:
    struct Path {
        explicit Path(std::string_view path);
        bool matches(std::string_view path) const;

        std::string literal;
        std::optional<std::regex> pattern;
    };

    bool matches(std::string_view path) const;
    static bool matches(const Path& route, std::string_view path);
    NativeGenerate* native_generate_;
    const Tokenizer* model_;
    bool ollama_root_;
    Path root_;
    Path chat_;
    Path generate_;
    Path tags_;
    Path show_;
};

}
