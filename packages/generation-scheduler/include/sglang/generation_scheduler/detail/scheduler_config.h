#pragma once

#include "sglang/runtime/cache/lmcache_client.h"
#include "sglang/generation_scheduler_api.h"

#include <optional>

namespace sglang::server {

struct SchedulerOptions {
    SglangSchedulerConfigV1 config;
    std::optional<decoder::LmCacheConfig> lmcache;
};

SchedulerOptions parse_scheduler_options(const SglangPluginArgsV1& arguments);

}
