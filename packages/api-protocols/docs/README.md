# API protocols

The `api-protocols` package implements HTTP request validation, route dispatch, response encoding,
and protocol state for OpenAI-compatible, Anthropic-compatible, Ollama, and native SGLang clients.
Its installed library is `packages/api-protocols/libsglang-api-protocols.so.2.0.0`. Put the library
in the service manifest as `api-protocols` version `2.0.0`.

The package provides `sglang.http` version `1.0.0` through
[`SglangHttpV1`](../../http-transport/include/sglang/http_transport.h#L36-L46)<!-- prefix: "struct Sglan" -->.
It requires `sglang.model.batch` and `sglang.generation-scheduler` with range `^2.0.0`, and
`sglang.model`, `sglang.service-control`, and `sglang.api-tokenization` with range `^1.0.0`.
The model supplies tokenization, rendering,
parsing, output constraints, and media preparation. The tokenization provider handles standalone
encoding, decoding, and Anthropic prompt token counts. Include `api-tokenization` in explicit
serving manifests. [Tokenization capability](../../api-tokenization/docs/README.md)
The scheduler accepts generation requests and returns typed token, scoring, and completion events.
The protocol package converts scheduler events into the response format for each route.

During startup, the protocol requires both model tables to expose `instance_identity` and return
the same non-null token. It sends that token with scheduler items so opaque constraints and media
stay with their issuing model. [Startup validation](../src/protocol.cpp#L345-L360)<!-- prefix: "const void* " --> · [Model instance contract](../../model-qwen/docs/serving.md#model-capability-identity)
The tokenization provider must also report the same model instance. [Tokenization capability](../../api-tokenization/docs/README.md)

Request spans supplied by transport are valid during the HTTP callback. The protocol copies data
retained by its queues and holds the HTTP receipt through the last socket operation. During a live
update, service-control drains the admitted HTTP receipts before invoking the protocol's worker
fence. The fence waits until completion and receipt callbacks have returned. Protocol stop closes
its queues and joins the workers before releasing the package instance.

`--enable-response-store` enables in-memory state for the OpenAI Responses API. The package owns
that state and the native generation sessions. Restarting the protocol package starts new stores.

See the [text](text-serving.md), [chat](chat-serving.md), [native generation](native-generate.md),
and [tokenization](native-tokenization.md) reference pages for request and response details.
