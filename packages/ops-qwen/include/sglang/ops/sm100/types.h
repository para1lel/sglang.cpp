#pragma once
#include <stdint.h>
#if __has_include(<cuda_bf16.h>)
    #include <cuda_bf16.h>
using SglangOpsSm100Bf16 = __nv_bfloat16;
#else
typedef struct SglangOpsSm100Bf16 SglangOpsSm100Bf16;
#endif
namespace sglang {
struct TextLogitCandidate {
    float score;
    int32_t token_id;
};
}
