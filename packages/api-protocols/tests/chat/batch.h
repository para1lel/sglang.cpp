#pragma once

#include "sglang/model_batch_api.h"

#include <memory>

namespace sglang::model_qwen {
struct State;
}

namespace sglang::test {

struct BatchContext {
    std::unique_ptr<model_qwen::State> model;
    SglangCapabilityV1 cache;
};

const SglangModelBatchV1& batch_api();

}
