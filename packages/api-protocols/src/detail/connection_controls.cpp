#include "sglang/api_protocols/detail/connection_controls.h"

#include "sglang/server/flush_cache.h"
#include "sglang/server/loads.h"
#include "sglang/server/native_generate.h"
#include "sglang/server/parse_function_call.h"
#include "sglang/server/responses.h"
#include "sglang/server/score.h"
#include "sglang/server/decisions.h"
#include "sglang/server/tokenization.h"

#include "sglang/server/batch_client.h"
#include "sglang/server/http.h"
#include "sglang/server/model_client.h"

#include <ctime>

namespace sglang::server {
namespace {

json::Value control_body(const HttpRequest& request) {
    try {
        return json::parse(request.body);
    } catch (const json::ParseError&) {
        throw HttpError("400 Bad Request", "Expected a JSON control object");
    }
}

std::string model_card(const Tokenizer& model) {
    std::string body = R"({"id":)";
    json::append_quoted(body, model.model_name());
    body += R"(,"object":"model","created":)" + std::to_string(std::time(nullptr));
    body += R"(,"owned_by":"sglang","root":)";
    json::append_quoted(body, model.model_name());
    body += R"(,"parent":null,"max_model_len":)" + std::to_string(model.context_limit()) + '}';
    return body;
}

}

void require_empty_body(const HttpRequest& request) {
    const auto body = control_body(request);
    if ((body.object() == nullptr) || !body.object()->empty()) {
        throw HttpError("400 Bad Request", "Expected an empty JSON control object");
    }
}

void start_profile(const Socket& connection, const BatchService& service,
                   const HttpRequest& request) {
    const auto body = control_body(request);
    const auto* object = body.object();
    const auto* limit = (object != nullptr) ? json::get(*object, "max_iterations") : nullptr;
    const auto* options = (object != nullptr) ? json::get(*object, "profiler_kwargs") : nullptr;
    const auto iterations = (limit != nullptr) ? limit->unsigned_integer() : std::nullopt;
    const auto name =
        (object != nullptr) ? json::get_string(*object, "profile_prefix") : std::nullopt;
    const auto* kwargs = (options != nullptr) ? options->object() : nullptr;
    if ((object == nullptr) || object->size() != 3 || !iterations || *iterations < 1 ||
        *iterations > 64 || !name || name->empty() || name->size() > 64 || (kwargs == nullptr) ||
        kwargs->size() != 1 || json::get_boolean(*kwargs, "with_stack") != false) {
        throw HttpError("400 Bad Request", "Expected a bounded native profile without stacks");
    }
    if (!service.start_profile(std::string(*name), *iterations)) {
        throw HttpError("409 Conflict", "A native profile is already active");
    }
    write_json(connection, "200 OK", R"({"success":true,"profiler":"native-batch-steps"})");
}

void stop_profile(const Socket& connection, const BatchService& service,
                  const HttpRequest& request) {
    require_empty_body(request);
    const auto profile = service.stop_profile();
    if (!profile) {
        throw HttpError("409 Conflict", "No native profile is active");
    }
    std::string report = R"({"success":true,"profiler":"native-batch-steps","profile_prefix":)";
    json::append_quoted(report, profile->name);
    report += R"(,"steps":[)";
    for (const auto& step : profile->steps) {
        if (&step != &profile->steps.front()) {
            report += ',';
        }
        report += R"({"elapsed_ns":)" + std::to_string(step.elapsed_ns);
        report += R"(,"width":)" + std::to_string(step.width);
        report += R"(,"prefill_rows":)" + std::to_string(step.prefill_rows);
        report += R"(,"decode_lanes":)" + std::to_string(step.decode_lanes);
        report += R"(,"graph_slots":)" + std::to_string(step.graph_slots);
        report +=
            R"(,"verification_graph_slots":)" + std::to_string(step.verification_graph_slots) + '}';
    }
    write_json(connection, "200 OK", report + "]}");
}

void write_models(const Socket& connection, const Tokenizer& model) {
    write_json(connection, "200 OK", R"({"object":"list","data":[)" + model_card(model) + "]}");
}

void retrieve_model(const Socket& connection, const HttpRequest& request, std::string_view name,
                    const Tokenizer& model) {
    if (request.method != "GET") {
        write_get_only(connection, request.method == "HEAD");
        return;
    }
    if (name == model.model_name()) {
        write_json(connection, "200 OK", model_card(model));
        return;
    }
    std::string body = R"({"error":{"message":)";
    json::append_quoted(body, "The model '" + std::string(name) + "' does not exist");
    body += R"(,"type":"invalid_request_error","param":"model","code":"model_not_found"}})";
    write_json(connection, "404 Not Found", body);
}

bool model_retrieval_route(std::string_view path) {
    return path.substr(0, model_prefix.size()) == model_prefix &&
           path.find('\n') == std::string_view::npos;
}

static bool native_get_route(std::string_view path, const NativeRouteOptions& options) {
    return path == "/health" || path == "/health_generate" || path == "/ready" ||
           path == "/v1/models" || path == loads_route || model_retrieval_route(path) ||
           (options.server_info && (path == "/server_info" || path == "/get_server_info")) ||
           (options.model_info && (path == "/model_info" || path == "/get_model_info")) ||
           (options.prefix_controls && path == "/metrics");
}

static bool native_post_route(std::string_view path, const NativeRouteOptions& options) {
    return path == "/v1/completions" || path == "/v1/chat/completions" ||
           path == separate_reasoning_route || path == parse_function_call_route ||
           (options.abort && path == "/abort_request") || (options.score && path == score_route) ||
           (options.decisions && path == decisions_route) ||
           (options.tokenize && (path == "/tokenize" || path == "/v1/tokenize" ||
                                 path == "/detokenize" || path == "/v1/detokenize")) ||
           (options.prefix_controls &&
            (path == "/reset_prefix_cache" || path == "/start_profile" || path == "/stop_profile"));
}

NativeRoute match_native_route(RouteTarget target, const NativeRouteOptions& options) {
    const auto [method, path] = target;
    if (const auto allowed = options.responses ? responses_method(path) : std::string_view{};
        !allowed.empty()) {
        return {allowed, method == allowed};
    }
    if (path == "/flush_cache" || (options.session_control && session_control_route(path))) {
        return {"GET, POST", method == "GET" || method == "POST"};
    }
    if (options.generate && path == "/generate") {
        return {"POST, PUT", method == "POST" || method == "PUT"};
    }
    if ((options.tokenize && path == anthropic_count_route) ||
        (options.messages && path == anthropic_messages_route) ||
        (options.decisions && path == systemone_route)) {
        return {"POST", method == "POST", true};
    }
    if (native_get_route(path, options)) {
        return {"GET", method == "GET"};
    }
    if (native_post_route(path, options)) {
        return {"POST", method == "POST"};
    }
    return {};
}

}
