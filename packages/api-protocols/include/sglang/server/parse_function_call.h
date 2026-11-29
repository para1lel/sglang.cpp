#pragma once

#include <string_view>

namespace sglang::server {

class Socket;
class Tokenizer;

void parse_function_call(const Socket& connection, std::string_view body, const Tokenizer& model);
void separate_reasoning(const Socket& connection, std::string_view body, const Tokenizer& model);
}
