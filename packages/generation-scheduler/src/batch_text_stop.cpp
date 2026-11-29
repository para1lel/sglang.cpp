#include "sglang/server/batch_request.h"

#include "sglang/server/text_stop.h"

namespace sglang::server {

TextStopFactory make_native_text_stop(std::shared_ptr<const NativeTextStops> stops) {
    if (!stops)
        return {};
    return [stops = std::move(stops)] {
        const std::shared_ptr<const TextStops> patterns(stops, &stops->stops);
        return
            [stops, stop = TokenTextStop(patterns)](const int* tokens, int count, bool terminal,
                                                    std::optional<std::size_t>& matched) mutable {
                return stop.match_native(*stops->tokenizer, tokens, count, terminal, matched);
            };
    };
}

}
