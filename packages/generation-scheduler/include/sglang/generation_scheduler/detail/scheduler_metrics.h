#pragma once

#include "sglang/generation_scheduler/detail/batch_abi.h"

namespace sglang::server {

bool write_scheduler_metrics(const BatchMetrics& metrics, SglangSchedulerMetricsSinkV1 sink,
                             void* context);
BatchMetrics read_scheduler_metrics(const SglangSchedulerMetricsV1& input);

}
