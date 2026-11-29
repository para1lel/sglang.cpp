# HTTP transport

`libsglang-http-transport.so.1.0.0` owns the Linux loopback listener and HTTP/1.1 request framing. The `http-transport` package uses the `sglang.service-control` and `sglang.telemetry` capabilities. Its listener defaults to `127.0.0.1:17384`. Pass `--port PORT` to select a port from 1 through 65535.

The transport looks up an optional `sglang.http` 1.0.0 provider each time the service coordinator opens a composition. The base composition starts the listener without an application provider. `GET /_runtime` still returns the service phase, active requests, package versions and telemetry by generation. `GET /ready` reports an active composition with healthy service owners and an HTTP provider. It returns 503 when no HTTP provider is installed or while the service drains. Both endpoints remain available during an application update. New application requests receive 503 during the drain.

## Request framing and admission

Each connection carries one request with an origin-form target and a nonempty `Host` header. Headers are limited to 8 KiB, the declared body to 2 MiB and request reading to five seconds from acceptance. The listener rejects transfer encodings, content encodings and `Expect`. The application can validate headers before the transport reads the complete body. Clients should send `Content-Length` on uploads and follow the application route's content type requirements.

The transport acquires admission on socket acceptance, before reading headers. A recognized operational probe releases its provisional admission without counting as an application request. The transport leaves an extra reader slot available during the drain for probes even when admitted uploads occupy every application reader. Admitted requests retain their original provider through framing, dispatch and the final streaming receipt release. The service coordinator also waits for registered owner fences before stopping the old packages.

Final shutdown closes connections with incomplete headers or bodies. Dispatched requests keep their sockets until their last receipt is released.

## Implement an HTTP provider

Advertise `SGLANG_HTTP_CAPABILITY` with `SGLANG_HTTP_VERSION` and return an `SglangHttpV1` table. Set `struct_size` to `sizeof(SglangHttpV1)` and supply `dispatch`. If `validate_headers` rejects a request, it owns the response. A positive `reader_capacity` sets the maximum number of incomplete framed application requests. The transport calls the optional `shutdown` callback when the service begins final shutdown.

[C provider header](include/sglang/http_transport.h#L36)<!-- prefix: "struct Sglan" -->

Request string views are borrowed for the duration of the callback. Copy any views used asynchronously. The transport holds the request's socket for the callback and closes it when the last `receipt` reference is released. Retain the receipt before returning from a callback that hands work to another thread, record the response status and failure result, and release the retained receipt when response work finishes. A package with asynchronous producers must register a service-control quiescence hook for any work that can outlive its receipts, including code that runs after the final release.

## Checks

`xmake build transport-abi-check` compiles the C consumer's ABI assertions. Build and run `plugin-lifecycle-check` with XMake to exercise the live listener and versioned CPU fixtures. It covers application replacement during a partial upload and a streaming response, operational probes during drain, provider teardown after the producer fence, and final shutdown with incomplete requests.
