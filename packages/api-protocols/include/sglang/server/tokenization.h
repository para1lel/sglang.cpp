#pragma once

#include "sglang/api_tokenization.h"

#include <string_view>

namespace sglang::server {

class Socket;
enum class TokenizationRoute;

class TokenizationClient {
  public:
    TokenizationClient(SglangCapabilityV1 capability, const void* model_instance);
    TokenizationClient(const SglangApiTokenizationV1& api, const void* context);
    void serve(const Socket& connection, TokenizationRoute route, std::string_view body) const;

  private:
    const SglangApiTokenizationV1* api_;
    const void* context_;
};
}
