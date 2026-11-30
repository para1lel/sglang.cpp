#include "sglang/decoder_prefix_cache.h"

#include "sglang/runtime/model/qwen_request.h"

namespace sglang::decoder {
void restore_prefill_snapshot(Request& request, const PrefixPrefillSnapshot& snapshot,
                              cudaStream_t stream) {
    snapshot.restore(
        {
            request.states.front().history,
            request.states.front().recurrent,
            request.work.hidden,
            request.work.residual,
        },
        stream);
}
}
