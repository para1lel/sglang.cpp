#pragma once

#include "sglang/generation_scheduler/detail/batch_abi.h"

namespace sglang::server {

struct OutputCursor {
    std::size_t tokens = 0;
    std::size_t scores = 0;
    std::shared_ptr<const DecoderPromptLogprobs> prompt;
    std::shared_ptr<const std::vector<double>> labels;
};

struct OutputFrame {
    void set(std::size_t index, const DecoderResult& result, bool final, OutputCursor& cursor);
    void set_token(int token, const std::shared_ptr<const DecoderTokenLogprobs>& score);

    SglangSchedulerOutputV1 output{};
    std::vector<int32_t> tokens;
    std::vector<SglangSchedulerLogprobsV1> scores;
    std::vector<SglangSchedulerLogprobsV1> prompt_scores;
    std::vector<SglangSchedulerLogprobV1> alternatives;
    std::shared_ptr<const std::vector<double>> labels;
};

}
