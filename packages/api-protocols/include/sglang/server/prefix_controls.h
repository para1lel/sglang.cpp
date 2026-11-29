#pragma once

#include <functional>
#include <atomic>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace sglang::server {

struct HttpRequest;
class BatchService;
class NativeGenerate;
class OllamaDiscovery;
class ResponseStore;
class Socket;
class Tokenizer;
enum class TokenizationRoute;

using BatchCompletion = std::function<void(const Socket&, int, std::string_view, bool)>;
struct QueuedGenerate {
    std::function<void(const Socket&, std::optional<int>)> complete;
    std::function<bool()> aborted;
};
using BatchGenerate = std::function<QueuedGenerate(std::string_view)>;
using NativeAbort = std::function<void(const Socket&, std::string_view)>;
using Tokenization = std::function<void(const Socket&, TokenizationRoute, std::string_view)>;
using ServerInfo = std::function<std::string()>;
using BatchScore = std::function<void(const Socket&, int, std::string_view)>;
using BatchMessages = BatchScore;
using BatchResponses = BatchScore;
using BatchDecisions = std::function<void(const Socket&, int, std::string_view, bool)>;

class ServingConnections {
  public:
    ServingConnections(BatchService& service, int max_active, const BatchCompletion& complete,
                       std::string_view health, bool prefix_controls, const BatchGenerate& generate,
                       const Tokenization& tokenize, std::string_view model_info,
                       const NativeAbort& abort, const ServerInfo& server_info,
                       const BatchScore& score, const OllamaDiscovery* discovery,
                       const BatchMessages& messages, const BatchResponses& responses,
                       ResponseStore* response_store, const BatchDecisions& decisions,
                       std::string_view accelerator, NativeGenerate* session_control,
                       const Tokenizer& model);
    ~ServingConnections();
    ServingConnections(const ServingConnections&) = delete;
    ServingConnections& operator=(const ServingConnections&) = delete;
    ServingConnections(ServingConnections&&) = delete;
    ServingConnections& operator=(ServingConnections&&) = delete;
    void dispatch(Socket& connection, HttpRequest request);
    void shutdown();
    void quiesce();
    void join();
    const std::atomic<bool>& cancelled() const;

  private:
    struct State;
    std::unique_ptr<State> state_;
};

}
