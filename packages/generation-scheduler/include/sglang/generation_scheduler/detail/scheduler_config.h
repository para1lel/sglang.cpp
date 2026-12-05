#pragma once

#include "sglang/generation_scheduler_api.h"
#include "sglang/model_dep_batch_api.h"

namespace sglang::server {

struct SchedulerOptions {
    SglangSchedulerConfigV1 config;
    SglangModelDepOptionsV1 dep;
    int dep_prefix_rewind;
    int dep_max_waiting;
    bool frontend_explicit;
};

SchedulerOptions parse_scheduler_options(const SglangPluginArgsV1& arguments);
}
