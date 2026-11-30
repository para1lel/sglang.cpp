# Qwen package

## Responsibilities and sources of truth

The `model-qwen` package exposes the serving and batch capabilities for Qwen3.8-27B-FP8 on one or two NVIDIA B200s. It owns checkpoint metadata, tokenizer and prompt preparation, output constraints, and model identity. The serving graph uses `model-qwen-decoder` for native decoding and decoder state, `model-qwen-sampling` for CUDA sampling and token scores, and `model-qwen-vision` for image and video encoding. [Decoder capability](../../model-qwen-decoder/docs/README.md) · [Sampling capability](../../model-qwen-sampling/docs/README.md) · [Vision capability](../../model-qwen-vision/docs/vision-encoder.md) · [Checkpoint identity](research/checkpoint.md) · [Development guide](development.md) · [Package map](../../../docs/plugins.md)

## Runtime path

Build `sglang-server` to produce the host and its default packages. The independent `sglang-generate` binary provides the direct generation path. [Build prerequisites](../../../README.md#build-on-the-project-host) · [Host installation and reload](../../http-transport/docs/http-server.md)

```sh
xmake build -P . -y sglang-server
./build/bin/sglang-server --checkpoint "$checkpoint" --port 17384
```

| Topic | Package documentation |
| --- | --- |
| Serving and transport | [HTTP routes and scheduling](../../api-protocols/docs/http-server.md) · [TP2](../../parallel-runtime/docs/serving/tp2.md) · [Model and server information](../../api-protocols/docs/native-model-info.md) |
| Completion formats | [Native generation](../../api-protocols/docs/native-generate.md) · [OpenAI text](../../api-protocols/docs/text-serving.md) · [OpenAI chat](../../api-protocols/docs/chat-serving.md) · [OpenAI Responses](../../api-protocols/docs/serving/openai-responses.md) · [Anthropic Messages](../../api-protocols/docs/serving/anthropic-messages.md) · [Ollama](../../api-protocols/docs/serving/ollama.md) |
| Model behavior | [Tokenization](../../api-protocols/docs/native-tokenization.md) · [Tokenizer Unicode data](unicode/README.md) · [Output constraints](output-constraints.md) · [Multimodal decoding](../../model-qwen-decoder/docs/multimodal-decoder.md) · [Multi-token prediction](mtp.md) |
| Runtime state | [Prefix cache](../../sequence-cache/docs/prefix-cache.md) · [LMCache](../../sequence-cache/docs/serving/lmcache.md) · [Request memory](../../sequence-cache/docs/serving/request-memory.md) · [Native sessions](../../generation-scheduler/docs/serving/native-sessions.md) |

### Model capability identity

The installed `sglang.model` and `sglang.model.batch` tables both require `instance_identity`. Call each callback with its capability context. A compatible pair returns the same non-null opaque token for the live provider instance. Compare the token by pointer equality and keep it within that instance's lifetime. The generation scheduler and API protocols reject startup when the resolved providers report different tokens or omit the identity contract. [Serving ABI](../include/sglang/model_api.h#L267)<!-- prefix: "const void* " --> · [Batch ABI](../include/sglang/model_batch_api.h#L319)<!-- prefix: "const void* " --> · [Scheduler activation](../../generation-scheduler/src/scheduler_plugin.cpp#L175-L184)<!-- prefix: "const void* " --> · [Protocol activation](../../api-protocols/src/protocol.cpp#L350-L365)<!-- prefix: "const void* " -->

Media and constraint handles belong to the serving instance that created them. Pass that instance's token in `SglangModelRequestV1.model_instance` when supplying either handle to batch admission. The Qwen provider checks it before using the handles. Keep the issuing provider active until the handles are released through its serving table. [Model request ABI](../include/sglang/model_batch_api.h#L110-L124)<!-- prefix: "struct Sglan" --> · [Model admission](../../model-qwen-decoder/src/plugin/model_batch.cpp#L62-L77)<!-- prefix: "int admit(Sg" --> · [Scheduler submission](../../generation-scheduler/docs/batch-admission.md#constraints-and-failure-behavior)

## Constraints and failure behavior

Pass package launch options at process startup. The runtime passes those options when starting or replacing packages. A model replacement recreates model-owned state. Packages that consume its changed capability are restarted and rebind to the restored or replacement model. Service control and transport determine when admission and readiness resume. [Shared lifecycle contract](../../../docs/plugins.md#load-drain-and-update) · [Qwen readiness and shutdown](../../api-protocols/docs/http-server.md#health-and-readiness)

## Verification

Use the [package development workflow](development.md#development-workflow) and the relevant endpoint, decoder or scheduler fixtures. Run correctness checks before performance measurement. [Qwen diagnostics](performance.md) · [AgentX runbook](agentx-256k.md)
