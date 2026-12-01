# HTTP host operations

## Responsibilities and sources of truth

The `http-transport` package owns the loopback listener, framing, probes and response receipts. It works with `service-control` for admission and drain and with `telemetry` for request measurements. The transport binds the active `sglang.http` application as the composition changes. The application owns routes, response formats and its readiness signal. [Application routes](../../api-protocols/docs/http-server.md) · [Plugin lifecycle](../../../docs/plugins.md#load-drain-and-update)

## Runtime path

### Build and install

Run from the repository root in the supported host environment. The build puts `sglang-server` and its default `runtime.json` in `build/bin/` and versioned shared libraries in `build/packages/`. Configure with `xmake f -P . --qwen=n` to use the CPU profile with transport, service control and telemetry. That profile exposes runtime probes without an application and reports HTTP 503 for readiness. [Host build prerequisites](../../../README.md#build-on-the-project-host) · [Isolated build](../../../docs/isolated-builds.md)

```sh
xmake build -P . -y sglang-server
xmake install -P . -o "$install_prefix" sglang-server
```

Keep the installed `bin/` and `packages/` directories together so the manifest's relative library paths resolve. The transport binds to `127.0.0.1` on port `17384` by default. Select a manifest with `--plugin-manifest PATH`. Otherwise the process checks for `<executable-name>.runtime.json` next to the executable and falls back to `runtime.json` in the same directory. Transport consumes `--port` and Qwen consumes `--checkpoint`. [Qwen launch settings](../../model-qwen/docs/serving.md)

```sh
"$install_prefix/bin/sglang-server" --port 17384 --checkpoint "$checkpoint" &
server_pid=$!
```

Run `sglang-server --help` to list launch options for the packages selected by the adjacent manifest. Add `--plugin-manifest PATH` to inspect a specific candidate. The command reads package descriptors and exits without starting the service.

### Request targets and framing

Send an HTTP/1.1 origin-form request with one nonempty `Host` header. The reader splits the target at the first literal `?`, keeps the original query and decodes the path once, preserving `+`. It accepts up to 8 KiB of headers and a 2 MiB body with a valid `Content-Length`. It rejects `Transfer-Encoding`, `Content-Encoding` and `Expect`. The read deadline is five seconds. At capacity a new connection can replace a reader idle for at least 250 ms. The provider supplies the incomplete-reader limit and route-specific header checks. The TCP listen backlog uses that reader limit with a minimum of 16. [Request parsing](../src/http.cpp#L222-L289)<!-- prefix: "Request pars" --> · [Reader limits](../src/http.cpp#L26-L29)<!-- prefix: "constexpr st" --> · [Listener backlog](../src/http_control.cpp#L359-L394)<!-- prefix: "int Transpor" -->

The reader can hold admission for a socket before its headers are complete, so an incomplete read can pin the old application until its normal deadline. During drain, one extra reader serves only readiness and runtime probes. Recognized probes release any admission they acquired without counting as application traffic. [Saturated-reader verification](#verification)

The application receives borrowed byte spans and a socket descriptor owned by the response receipt. A header validator can write a rejection and return zero to skip dispatch. Copy spans needed after the callback returns. Retain the receipt before handing work to an asynchronous worker. Report the HTTP status and any transport or stream failure, then release the receipt after the last use of the socket and application. The final release completes traffic accounting and ends admission. [Request and receipt ABI](../include/sglang/http_transport.h#L15-L45)<!-- prefix: "struct Sglan" -->

### Readiness

Send `GET /ready` with an empty body. HTTP 200 with `{"ready":true}` indicates an active application with either no readiness callback or a successful one. HTTP 503 includes `{"ready":false,"reason":"..."}`. The reason is `offline`, `draining` or `stopping` when service control has closed admission, `http_unavailable` when there is no usable application, or `worker_failed` when the application reports it is unready. [Readiness handler](../src/http_control.cpp#L527-L551)<!-- prefix: "void Transpo" --> · [Qwen health and generation probes](../../api-protocols/docs/http-server.md#health-and-readiness)

### Load, drain and replace

Give the process a local manifest writable by its administrator. Each `plugins` entry pins one library's `path`, `name` and `version`. The default serving manifest selects `"coordinator":"service-control"`. Start from the generated manifest to retain the packages and dependencies needed by the application. [Manifest generation and installation](../../../core/xmake.lua#L45-L69)<!-- prefix: "rule(\"sglang" -->

An entry can add `"args": ["--flag", "value"]` to replace the arguments after `argv[0]` for that package. An omitted `args` inherits the process arguments and an empty array supplies none. The manifest rejects non-string entries and embedded NUL bytes before any live change. If several packages consume a shared option, put it in each applicable explicit array. Changes to the effective arguments restart the affected package and its consumers. A successful rollback restores the previous arguments. [Argument parsing](../../../core/src/plugin_manifest.cpp#L12-L27)<!-- prefix: "std::optiona" -->

Install replacement libraries alongside the current files and keep old artifacts available for rollback. Publish the complete manifest with an atomic local replacement, then signal the process. Service control gates admission and waits for held receipts before the runtime tears down affected packages. Transport uses the new application binding after activation. To unload the application while retaining probes, replace the manifest with the CPU profile's transport, service-control and telemetry entries, including its coordinator. An empty graph removes transport and closes the listener. [Plugin lifecycle](../../../docs/plugins.md#load-drain-and-update)

This manifest keeps probes available and returns `http_unavailable` from `/ready`. Save it beside `sglang-server` or adjust the relative paths for its directory. Keep the package versions and filenames from the installed artifacts.

```json
{
  "coordinator": "service-control",
  "plugins": [
    {"name": "http-transport", "version": "1.0.0", "path": "../packages/http-transport/libsglang-http-transport.so.1.0.0"},
    {"name": "service-control", "version": "1.0.0", "path": "../packages/service-control/libsglang-service-control.so.1.0.0"},
    {"name": "telemetry", "version": "1.0.0", "path": "../packages/telemetry/libsglang-telemetry.so.1.0.0"}
  ]
}
```

Signal the process and inspect the installed identities and readiness. `kill` returns after submitting the signal; an asynchronous update can still be draining when the probes run.

```sh
kill -HUP "$server_pid"
curl -sS http://127.0.0.1:17384/_runtime
curl -i http://127.0.0.1:17384/ready
```

### Real-traffic feedback

Send `GET /_runtime` with an empty body. The response includes `state` (`offline`, `active`, `draining` or `stopping`), `epoch` (an integer or `null`), installed package identities and `active_requests` for the current epoch. The `epochs` array retains observations across updates while the telemetry package stays running. Replacing telemetry starts a new history. Reload errors go to standard error. [Runtime response](../src/http_control.cpp#L553-L591)<!-- prefix: "void Transpo" --> · [Telemetry contract](../../telemetry/docs/README.md)

| Field per epoch | Meaning |
| --- | --- |
| `epoch`, `plugins` | Generation number and package identities attributed to the request. A successful update that changes the composition creates a new epoch. A successful rollback after draining also creates a new epoch. An unchanged composition keeps its epoch. |
| `requests`, `active_requests` | Completed requests and currently retained traffic receipts. Host probes do not count as package traffic. |
| `errors` | Completed requests with a failed write or stream, no final status, or an HTTP status of 400 or greater. |
| `rejected_requests` | Classified application requests rejected before admission. |
| `duration_seconds` | For total, steady and warm, time from the earliest admission of a completed request to the latest completion. Zero before any completion. In `update`, time from gate closure through the next publication, including drain and recovery. |
| `requests_per_second` | Completed requests divided by `duration_seconds`, or zero when the duration is zero. |
| `mean_latency_ms` | Mean time from admission to the final release of a completed receipt. Includes the remaining body read, queueing, and streaming. Zero before any completion. |
| `steady`, `update`, `warm` | Observations split by service phase, including the warm interval after a graph change. Set its duration with `--service-warm-seconds=N` (default 30 seconds). |

The transport records completion for requests handed to the application, including application-facing framing errors. Classified refusals before admission contribute to rejections. Recognized probes contribute to neither. A request that finishes during an update keeps the steady or warm window it entered at admission. Use the runtime view to verify that the intended package versions serve traffic. Compare windows under similar workloads. [Window calculations](../../telemetry/src/telemetry.cpp#L104-L154)<!-- prefix: "void finish(" --> · [Performance and diagnostic checks](../../../docs/performance.md)

## Constraints and failure behavior

The process accepts updates from a trusted local manifest on `SIGHUP`; HTTP controls are read-only. If a reload fails, inspect standard error for the cause and use `/ready` and `/_runtime` to check the resulting service state. A retained receipt delays drain. A failed stop or cleanup can keep a package loaded until the remaining work succeeds on retry. [Plugin failure handling](../../../docs/plugins.md#constraints-and-failure-behavior)

## Verification

Record the installed library paths and artifact hashes and snapshot `/ready` and `/_runtime` before updating. Send a request through the package, retain a stream across the update, and check that admitted work completes, temporary unavailability is visible and subsequent requests are attributed to the expected composition. The CPU regression fills the reader pool with admitted partial bodies, waits beyond the idle replacement interval, then checks both the host probe and completion of every admitted body under the original provider. Exercise a rejected manifest and restore the prior manifest to verify recovery. [Saturated-reader check](../tests/plugin_lifecycle.py#L294-L314)<!-- prefix: "def drain_pa" --> · [CPU lifecycle check](../../../docs/plugins.md#verification) · [Qwen HTTP checks](../../api-protocols/docs/http-server.md#verification)
