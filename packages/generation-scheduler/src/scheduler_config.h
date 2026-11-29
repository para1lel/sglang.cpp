#pragma once

#include "sglang/runtime/cache/lmcache_client.h"
#include "sglang/generation_scheduler_api.h"

namespace sglang::server {

struct SchedulerOptions {
    SglangSchedulerConfigV1 config;
    decoder::LmCacheConfig lmcache;
};

SchedulerOptions parse_scheduler_options(const SglangPluginArgsV1& arguments);

}
