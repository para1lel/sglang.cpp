#include "sglang/server/score.h"

#include "sglang/server/http.h"

namespace sglang::server {

void serve_score(const Socket& connection, const BatchService& service, int slot,
                 const Tokenizer& tokenizer, std::string_view body) {
    try {
        const auto request = parse_score_request(body, tokenizer);
        BatchCallbacks callbacks;
        callbacks.is_cancelled = [&] { return disconnected(connection); };
        const auto results = request.prompts.empty()
                                 ? std::vector<DecoderResult>{}
                                 : service.generate_batch(slot, request.prompts, callbacks);
        if (results)
            write_json(connection, "200 OK", score_response(request, *results));
    } catch (const ScoreValidationError& error) {
        write_tokenization_error(connection, {"400 Bad Request", "Bad Request", error.what()});
    } catch (const json::ParseError& error) {
        write_tokenization_error(connection, {"400 Bad Request", "Bad Request", error.what()});
    } catch (const std::invalid_argument& error) {
        write_tokenization_error(connection, {"400 Bad Request", "BadRequestError", error.what()});
    } catch (const std::length_error& error) {
        write_tokenization_error(connection, {"400 Bad Request", "BadRequestError", error.what()});
    } catch (const std::exception&) {
        write_tokenization_error(connection, {
                                                 "500 Internal Server Error",
                                                 "InternalServerError",
                                                 "Score request failed",
                                             });
    }
}
}
