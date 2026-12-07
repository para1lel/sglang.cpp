#pragma once

#include "sglang/ops/sm100/gqa_records.h"

struct SglangOpsSm100PairedPrefillScratchV1 {
    void* keys = nullptr;
    uint64_t key_bytes = 0;
    void* values = nullptr;
    uint64_t value_bytes = 0;
};
