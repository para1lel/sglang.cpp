#pragma once

#include "sglang/decoder.h"
#include "sglang/model_qwen/detail/plugin/model_state.h"

namespace sglang::model_qwen {

struct RuntimeSettings {
    Settings serving;
    int device = 0;
    int ranks = 1;
    int mtp_steps = 4;
    double utilization = decoder_default_gpu_memory_utilization;
    bool help = false;
};

RuntimeSettings parse_runtime_settings(const SglangPluginArgsV1& args);

}
