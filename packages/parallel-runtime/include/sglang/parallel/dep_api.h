#ifndef SGLANG_PARALLEL_DEP_API_H
#define SGLANG_PARALLEL_DEP_API_H

#include "sglang/parallel/api.h"

#define SGLANG_DEP_CAPABILITY "sglang.parallel.dep"
#define SGLANG_DEP_VERSION "1.0.0"

#ifdef __cplusplus
struct SglangDepGroupV1;
inline constexpr int SGLANG_DEP_RANKS = 4;
#else
typedef struct SglangDepGroupV1 SglangDepGroupV1;
typedef struct SglangDepPeerExchangeV1 SglangDepPeerExchangeV1;
typedef struct SglangDepRankExchangeV1 SglangDepRankExchangeV1;
typedef struct SglangDepV1 SglangDepV1;
enum { SGLANG_DEP_RANKS = 4 };
#endif

struct SglangDepPeerExchangeV1 {
    const void* send;
    size_t send_bytes;
    void* receive;
    size_t receive_bytes;
};

struct SglangDepRankExchangeV1 {
    SglangParallelStreamV1 stream;
    SglangDepPeerExchangeV1 peers[SGLANG_DEP_RANKS];
};

struct SglangDepV1 {
    uint32_t struct_size;
    int (*place)(void* context, int32_t primary, int32_t* devices, SglangErrorV1* error);
    int (*create)(void* context, const int32_t* devices, SglangDepGroupV1** group,
                  SglangErrorV1* error);
    int (*exchange)(SglangDepGroupV1* group, const SglangDepRankExchangeV1* ranks,
                    SglangErrorV1* error);
    int (*quiesce)(SglangDepGroupV1* group, SglangErrorV1* error);
    int (*destroy)(void* context, SglangDepGroupV1* group, SglangErrorV1* error);
};

#endif
