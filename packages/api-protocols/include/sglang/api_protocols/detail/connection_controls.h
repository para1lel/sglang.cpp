#pragma once

#include <string_view>

namespace sglang::server {

class BatchService;
class Socket;
class Tokenizer;
struct HttpRequest;
struct RouteTarget;

inline constexpr std::string_view model_prefix = "/v1/models/";

struct NativeRoute {
    std::string_view allow;
    bool full = false;
    bool after_discovery = false;
};

struct NativeRouteOptions {
    bool responses;
    bool session_control;
    bool generate;
    bool tokenize;
    bool messages;
    bool decisions;
    bool model_info;
    bool prefix_controls;
    bool metrics;
    bool abort;
    bool score;
    bool server_info;
};

bool model_retrieval_route(std::string_view path);
NativeRoute match_native_route(RouteTarget target, const NativeRouteOptions& options);
void require_empty_body(const HttpRequest& request);
void start_profile(const Socket& connection, const BatchService& service,
                   const HttpRequest& request);
void stop_profile(const Socket& connection, const BatchService& service,
                  const HttpRequest& request);
void write_models(const Socket& connection, const Tokenizer& model);
void retrieve_model(const Socket& connection, const HttpRequest& request, std::string_view name,
                    const Tokenizer& model);

}
