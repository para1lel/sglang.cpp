#pragma once

#include "sglang/runtime/cache/prefix_snapshot.h"

namespace sglang::decoder {

struct Request;

void restore_prefill_snapshot(Request& request, const PrefixPrefillSnapshot& snapshot,
                              cudaStream_t stream);
}
