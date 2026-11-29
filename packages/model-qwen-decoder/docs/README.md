# Qwen decoder plugin

## Responsibilities and sources of truth

`model-qwen-decoder` owns native CUDA inference for the Qwen model, including decoder state, prefill and decode execution, and media orchestration. It provides the versioned `sglang.model.qwen-decoder` capability used by the Qwen serving plugin. [Decoder capability](../include/sglang/qwen_decoder_api.h#L6-L7)<!-- prefix: "#define SGLA" --> · [Qwen serving contract](../../model-qwen/docs/serving.md)

## Runtime path

Use the default CUDA serving manifest or include all four Qwen packages in an explicit CUDA composition. The serving package passes the checkpoint, model instance identity and execution settings when it creates a decoder. The decoder returns the batch capability for that instance and provides calls for media encoding and direct generation. [Decoder configuration](../include/sglang/qwen_decoder_api.h#L14-L34)<!-- prefix: "struct Sglan" --> · [Decoder function table](../include/sglang/qwen_decoder_api.h#L36-L54)<!-- prefix: "struct Sglan" -->

## Constraints and failure behavior

Keep the decoder provider active while the serving instance uses any of its batch or media operations. Match request media and constraint handles to the model instance that created them. The CUDA composition also needs CUDA execution, SM100 operators, sequence cache, parallel runtime, and the Qwen sampling and vision providers. [Model instance identity](../../model-qwen/docs/serving.md#model-capability-identity) · [Package contracts](../../../docs/plugins.md#responsibilities-and-sources-of-truth) · [Decoder dependencies](../src/plugin/model_runtime.cpp#L131-L138)<!-- prefix: "constexpr Sg" -->

## Verification

Use a matching Release build and the package fixtures for native decoder execution. Verify service behavior through the installed package graph. [Decoder CUDA checks](../tests/decoder/README.md) · [Mixed media decoder contract](../tests/media/decoder-contract.md) · [Prefix checks](../../sequence-cache/tests/prefix/README.md) · [Composition checks](../../model-qwen/docs/serving.md#verification)
