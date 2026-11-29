#pragma once

#include "sglang/decoder_mtp.h"
#include "sglang/decoder_verify.h"
#include "sglang/ops/verify_launch.h"

namespace sglang::decoder {

inline constexpr int draft_fc_input_values = draft_projection_rows * 2 * hidden_size;
static_assert(draft_fc_input_values * sizeof(Bf16) >=
              static_cast<std::size_t>(draft_projection_rows) * intermediate_size);
static_assert((draft_fc_input_values + (draft_projection_rows * hidden_size)) * sizeof(Bf16) <=
              static_cast<std::size_t>(draft_projection_rows) * target_verify_max_rows *
                  intermediate_size);

}
