#pragma once

#include "sglang/server/responses.h"

namespace sglang::server::responses_detail {

inline constexpr auto store_disabled =
    "Response store is disabled. Stateful Responses require "
    "--enable-response-store on a standalone server; response storage is unavailable in PD mode.";
inline constexpr auto store_limit = "Stored response exceeds the 256 KiB retention limit";

struct RequestError : std::runtime_error {
    RequestError(unsigned code, const std::string& message, const char* parameter = nullptr);

    unsigned code;
    const char* parameter;
};

const json::Value& field(const json::OrderedObject& body, std::string_view key);
ResponsesRequest parse_responses_request(std::string_view body, ResponseStore& store,
                                         std::string_view model_name);

}
