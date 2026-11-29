# API tokenization

## Responsibilities and sources of truth

The `api-tokenization` package provides `sglang.api-tokenization` version `1.0.0` for native text and chat tokenization, detokenization, and Anthropic prompt token counting. It uses `sglang.model` version `^1.0.0` for checkpoint encoding, decoding, and prompt rendering. [Tokenization ABI](../include/sglang/api_tokenization.h#L18-L32)<!-- prefix: "struct Sglan" --> · [Native and Anthropic route contract](../../api-protocols/docs/native-tokenization.md)

## Runtime path

Include `api-tokenization` alongside `api-protocols` in explicit serving manifests. The protocol package matches routes, admits jobs to its CPU queue, and writes the HTTP responses. Its CPU worker calls the tokenization capability synchronously. These operations use the configured checkpoint without taking a decoder slot. [Protocol dependency](../../api-protocols/docs/README.md) · [HTTP admission](../../api-protocols/docs/http-server.md#http-admission-and-shutdown)

The provider passes response byte spans to a synchronous sink. The protocol package writes the response during that callback. The spans stay borrowed for the duration of the callback. [Response writer](../../api-protocols/src/detail/tokenization_client.cpp#L21-L39)<!-- prefix: "int write_re" -->

At startup, the protocol package checks that the tokenization capability uses the same live model instance as serving. [Identity check](../../api-protocols/src/detail/tokenization_client.cpp#L46-L57)<!-- prefix: "Tokenization" --> · [Model instance contract](../../model-qwen/docs/serving.md#model-capability-identity)

## Verification

From the repository root in the default Pixi environment, build the CPU test server and run the three checkpoint-backed suites.

```bash
checkpoint=/data0/shared/Qwen3.8-27B-FP8
output=artifacts/api-tokenization-cpu
bash packages/api-protocols/tests/text/build_chat_cpu.sh . - "$output/sglang-server-cpu"
for suite in test_native_tokenization_cpu test_chat_tokenize_cpu test_anthropic_count_cpu; do
    python -IB "packages/api-tokenization/tests/$suite.py" --binary "$output/sglang-server-cpu" \
        --checkpoint "$checkpoint" --output "$output"
done
```

Require exit status zero for each suite. They cover text, chat rendering, decode errors, and Anthropic prompt token counts through the composed server. [Requests and expected responses](../../api-protocols/docs/native-tokenization.md#verification)
