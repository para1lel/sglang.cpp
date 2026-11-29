#pragma once

#include "sglang/core/plugin_api.h"

namespace sglang::ops_sm100 {

bool bind(const SglangCapabilityV1& capability);
void unbind();

}
