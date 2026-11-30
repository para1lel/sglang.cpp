#pragma once

#include "sglang/generation_scheduler_api.h"

namespace sglang::server {

SglangSchedulerConfigV1 parse_scheduler_options(const SglangPluginArgsV1& arguments);
}
