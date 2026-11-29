#pragma once

#include <stdint.h>

#ifdef __cplusplus
    #if __has_include(<cuda_bf16.h>)
        #include <cuda_bf16.h>
using SglangOpsSm100Bf16 = __nv_bfloat16;
    #else
struct SglangOpsSm100Bf16;
    #endif

struct SglangOpsSm100ContextV1;
#else
typedef struct SglangOpsSm100ContextV1 SglangOpsSm100ContextV1;
typedef struct SglangOpsSm100Bf16 SglangOpsSm100Bf16;
#endif

#ifdef __cplusplus
inline constexpr int32_t SGLANG_OPS_SM100_UNSUPPORTED = -1;
#else
enum { SGLANG_OPS_SM100_UNSUPPORTED = -1 };
#endif

#ifndef __cplusplus
typedef struct SglangOpsSm100LogitCandidateV1 SglangOpsSm100LogitCandidateV1;
#endif

struct SglangOpsSm100LogitCandidateV1 {
    float score;
    int32_t token_id;
};
