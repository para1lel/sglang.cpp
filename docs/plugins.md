# Versioned plugins

`sglang.cpp` links its serving stack statically into `sglang-server` and loads GPU runtime and model packages as versioned shared libraries selected by a trusted local manifest (`runtime.json`). Each package stays within the [30,000-line plugin code limit](development.md#plugin-code-size). Dynamic plugins exchange named SemVer C function tables with opaque contexts (`core/include/sglang/core/plugin_api.h`).

## Package map

### Static serving libraries (linked into `sglang-server`)

| Package | Role |
| --- | --- |
| `api-protocols` | Maps OpenAI, Anthropic, Ollama, Decisions, and native routes to model and scheduler services. |
| `api-tokenization` | Serves native tokenize/detokenize requests, Anthropic prompt token counts, and media codecs. |
| `generation-scheduler` | Admits requests, plans batch waves and graph steps, and publishes outputs. |
| `http-transport` | Runs loopback HTTP/1.1 listener, framing, `/ready`, `/_runtime`, and response receipts. |
| `sequence-cache` | Owns GPU-resident prefix storage, checkpoint loans, and request memory accounting (also exposed to model plugins as built-in `sglang.sequence-cache`). |
| `service-control` | Coordinates request admission, shutdown drain, and quiesce hooks (also exposed to runtime plugins as built-in `sglang.service.control`). |
| `telemetry` | Records request outcomes and timing for `/_runtime`. |

### Dynamic `.so` plugins (loaded from `runtime.json`) and model/operator libraries

| Package | Role |
| --- | --- |
| `execution-cuda` | Dynamic `.so` plugin owning CUDA device arena, row-copy helpers, prefill workspaces, and graph recovery. |
| `parallel-runtime` | Dynamic `.so` plugin owning TP2 MNNVL/NCCL collective transport and four-rank DEP placement/exchange (`sglang.parallel.dep`). |
| `model-qwen` | Dynamic `.so` plugin providing Qwen `sglang.model`, `sglang.model.batch`, checkpoint metadata, tokenizer, and prompt prep. |
| `model-qwen-decoder` | Static library linked into `model-qwen` for Qwen CUDA prefill, decode, decoder state, and multimodal orchestration. |
| `model-qwen-sampling` | Static library linked into `model-qwen` for CUDA sampling, grammar constraints, and log-probability operators. |
| `model-qwen-vision` | Static library linked into `model-qwen` for Qwen CUDA vision encoder weights, workspace, and inference. |
| `ops-qwen` | Static library linked into `model-qwen` implementing SM100 FP8 projections, GDN/ReplaySSM, and shared CUDA operators. |
| `ops-qwen-attention` | Static library linked into `model-qwen` implementing SM100 MXFP8 grouped-query attention for prefill and decode. |
| `model-deepseek-v41` | Dynamic `.so` plugin loading DeepSeek-V4.1-Flash weights and providing DEP4 `sglang.model` and `sglang.model.batch`. |
| `ops-deepseek-v41` | Static library linked into `model-deepseek-v41` implementing DeepSeek native CUDA operators. |

Qwen is the default composition (`runtime.json` lists `execution-cuda`, `parallel-runtime`, and `model-qwen`). `--qwen=n --deepseek-v41=y` builds the DeepSeek composition (`runtime.json` lists `execution-cuda`, `parallel-runtime`, and `model-deepseek-v41`), where `model-deepseek-v41` resolves `sglang.parallel.dep` `^1.0.0` and `sglang.execution.cuda` `^2.0.0`.

## ABI, resolution, and lifetimes

Each dynamic plugin exports `sglang_plugin_v1` with `abi_version = SGLANG_PLUGIN_ABI_V1` and `struct_size = sizeof(SglangPluginV1)`, keeping descriptors, strings, and tables valid while loaded. Built-in host capabilities (`sglang.service.control` and `sglang.sequence-cache`) are registered before loading manifest plugins. Capability dependencies use exact versions, `*`, caret ranges, or whitespace-separated comparisons; the host topologically sorts plugins and rejects duplicate capabilities, missing dependencies, and cycles.

| Value | Ownership and lifetime |
| --- | --- |
| `SglangPluginArgsV1` | Host-owned; copy retained arguments. |
| `SglangHostV1` | Host-owned; call `resolve` and `track_cleanup` synchronously inside `start`. |
| Instance | Package-owned; returned by `start`, passed to `get_capability` and `stop`. |
| `SglangCapabilityV1` | Borrowed table + context; valid while the consumer runs and admitted work drains. |
| `SglangErrorV1` | Caller-owned 512-byte buffer; callbacks return `0` on success or nonzero with a NUL-terminated diagnostic. |

Contain C++ exceptions at the C ABI boundary and release resources inside their owning package. Register external side effects via `track_cleanup` in acquisition order (including partial failed starts); cleanup runs in reverse order after `stop`. Optional `validate_args` runs side-effect-free in dependency order before startup; optional `usage` serves `--help` without starting packages. Live workers may call `report_fatal` (guarded by host `struct_size`) and exit so the launcher shuts down with status 1.

## Startup, readiness, and shutdown

Select a trusted local manifest with `--plugin-manifest PATH` (defaulting to `runtime.json` beside the binary); relative library paths resolve from the manifest. `sglang-server` opens its loopback HTTP listener before loading plugins and weights so `GET /ready` returns `503` (`"offline"`) during startup and `200` (`{"ready":true}`) once active. Inspect `GET /ready` and `GET /_runtime` before sending traffic. On `SIGINT`, `SIGTERM`, or fatal worker failure, the server enters shutdown, runs registered quiesce hooks and scheduler drain, stops the HTTP listener, waits for in-flight requests to finish, and tears down plugins in reverse dependency order.
