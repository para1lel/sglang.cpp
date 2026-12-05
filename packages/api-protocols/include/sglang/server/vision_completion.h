#pragma once

#include "sglang/server/text_completion.h"

namespace sglang::server {

class VisionCompletion {
  public:
    explicit VisionCompletion(const Tokenizer& model);

    DecoderResult generate(const BatchService& service, int slot, const MediaPrompt& prompt,
                           const std::vector<int>& expanded_ids, const DecoderOptions& options,
                           const DecoderCallbacks& callbacks, const ModelConstraint& constraint,
                           int data_parallel_rank);
    ModelMedia encode(const MediaPrompt& prompt, const DecoderCallbacks& callbacks);

  private:
    const Tokenizer* model_;
};

}
