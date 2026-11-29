#pragma once

#include "sglang/server/model_client.h"

namespace sglang::server {

int collect_model_bytes(void* context, SglangStringV1 value) noexcept;
ModelConstraint own_constraint(const SglangModelV1& api, SglangModelConstraintV1* constraint);

}
