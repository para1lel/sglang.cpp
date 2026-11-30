#pragma once

#include "sglang/server/batch_service.h"

#include <optional>

namespace sglang::server {

struct SchedulerProviders {
    SglangCapabilityV1 model;
    SglangCapabilityV1 cache;
    const void* model_instance;
};

std::unique_ptr<BatchService>
make_model_batch_service(SchedulerProviders providers, SglangSchedulerConfigV1& config,
                         const std::optional<decoder::LmCacheConfig>& lmcache);
ModelCacheKeys make_model_cache_keys(SchedulerProviders providers, const SglangModelMediaV1* media);

}
