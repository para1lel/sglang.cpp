#include "sglang/server/tokenization.h"

#include "sglang/server/http.h"
#include "sglang/server/model_client.h"

#include <exception>

namespace sglang::server {
namespace {

static_assert(static_cast<int>(TokenizationRoute::tokenize) == SGLANG_API_TOKENIZE);
static_assert(static_cast<int>(TokenizationRoute::detokenize) == SGLANG_API_DETOKENIZE);
static_assert(static_cast<int>(TokenizationRoute::anthropic_count) == SGLANG_API_ANTHROPIC_COUNT);

struct TokenizationWrite {
    const Socket* connection;
    TokenizationRoute route;
    std::exception_ptr failure;
};

int write_result(void* context, const SglangTokenizationResponseV1* response) noexcept {
    auto& write = *static_cast<TokenizationWrite*>(context);
    const auto& connection = *write.connection;
    try {
        const auto status = view(response->status);
        const auto type = view(response->error_type);
        if (type.empty()) {
            write_json(connection, status, view(response->json));
        } else if (write.route == TokenizationRoute::anthropic_count) {
            write_anthropic_error(connection, status, type, view(response->error_message));
        } else {
            write_tokenization_error(connection, {status, type, view(response->error_message)});
        }
        return 0;
    } catch (...) {
        write.failure = std::current_exception();
        return 1;
    }
}
}

TokenizationClient::TokenizationClient(const SglangApiTokenizationV1& api, const void* context)
    : api_(&api), context_(context) {
}

TokenizationClient::TokenizationClient(SglangCapabilityV1 capability, const void* model_instance)
    : api_(static_cast<const SglangApiTokenizationV1*>(capability.api)),
      context_(capability.context) {
    if (api_ == nullptr || api_->struct_size < sizeof(*api_) || api_->respond == nullptr ||
        api_->model_instance == nullptr || context_ == nullptr) {
        throw std::invalid_argument("Invalid API tokenization capability");
    }
    if (api_->model_instance(context_) != model_instance) {
        throw std::invalid_argument(
            "API tokenization capability must use the serving model instance");
    }
}

void TokenizationClient::serve(const Socket& connection, TokenizationRoute route,
                               std::string_view body) const {
    TokenizationWrite write{&connection, route, {}};
    if (api_->respond(context_, static_cast<int32_t>(route), bytes(body), write_result, &write) !=
        0) {
        if (write.failure != nullptr) {
            std::rethrow_exception(write.failure);
        }
        throw std::runtime_error("API tokenization response could not be written");
    }
}

}
