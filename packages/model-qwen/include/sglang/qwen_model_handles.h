#ifndef SGLANG_QWEN_MODEL_HANDLES_H
#define SGLANG_QWEN_MODEL_HANDLES_H

#include "sglang/model_api.h"

struct SglangModelConstraintV1 {
    const void* (*borrow)(const SglangModelConstraintV1*);
};

struct SglangModelMediaV1 {
    size_t (*count)(const SglangModelMediaV1*);
    const SglangModelMediaInfoV1* (*info)(const SglangModelMediaV1*, size_t);
    void (*release)(SglangModelMediaV1*);
};

#endif
