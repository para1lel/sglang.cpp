# Qwen sampling plugin

## Responsibilities and sources of truth

`model-qwen-sampling` owns CUDA operators for sampling, token constraints, score adjustments and generated log probabilities. The Qwen decoder calls the versioned `sglang.model.qwen-sampling` capability during generation. [Sampling capability](../include/sglang/qwen_sampling_api.h#L10-L11)<!-- prefix: "#define SGLA" --> · [Operation table](../include/sglang/qwen_sampling_api.h#L110)<!-- prefix: "struct Sglan" --> · [Decoder contract](../../model-qwen-decoder/docs/README.md)

## Constraints and failure behavior

Request options and token constraint state follow the serving model's identity and lifetime rules. The sampling ABI accepts the CUDA stream and workspace supplied by the decoder. [Model identity](../../model-qwen/docs/serving.md#model-capability-identity) · [Output constraints](../../model-qwen/docs/output-constraints.md) · [Score adjustments](../../model-qwen/docs/output-penalties.md)

## Verification

The text-serving tests cover generated scores, sampling and logit bias through the installed composition. [Text-serving checks](../../api-protocols/tests/text/README.md) · [Generated log-probability contract](../../api-protocols/docs/serving/openai-logprobs.md)
