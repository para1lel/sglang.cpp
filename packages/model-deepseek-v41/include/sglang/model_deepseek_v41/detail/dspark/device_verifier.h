#pragma once

#include "sglang/model_deepseek_v41/dspark/model.h"

namespace sglang::deepseek_v41 {

struct VerificationDraws {
    DraftVerification item{};
    double uniform[draft_block_size + 1]{};
    DraftRandom random;
};

struct VerificationRow {
    double target_mass;
    double proposal_inverse_mass;
    double prefix;
    bool accepted;
};

struct VerificationGeometry {
    float* target_logits;
    int32_t proposal_count;
    int32_t active;
};

struct DeviceVerification {
    float* target_logits;
    const float* proposal_weights;
    const int32_t* tokens;
    const VerificationDraws* items;
    VerificationRow* rows;
    DraftVerificationResult* results;
    int32_t proposal_count;
    const VerificationGeometry* geometry = nullptr;
};

cudaError_t draft_verify_device(const DeviceVerification& wave, int32_t count, cudaStream_t stream);

}
