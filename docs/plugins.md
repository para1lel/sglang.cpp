# Versioned plugins

`sglang.cpp` composes serving and generation binaries from versioned native shared libraries selected by a trusted local manifest (`runtime.json`). Each package ships headers, implementation, tests, and a versioned library, stays within the [30,000-line plugin code limit](development.md#plugin-code-size), and exchanges named SemVer C function tables with opaque contexts (`core/include/sglang/core/plugin_api.h`).

## Package map

| Package | Role |
| --- | --- |
| `api-protocols` | Maps OpenAI, Anthropic, Ollama, Decisions, and native routes to model and scheduler capabilities. |
| `api-tokenization` | Serves native tokenize/detokenize requests, Anthropic prompt token counts, and media codecs. |
| `execution-cuda` | Owns CUDA device arena, row-copy helpers, prefill workspaces, and graph recovery. |
| `generation-scheduler` | Admits requests, plans batch waves and graph steps, and publishes outputs. |
| `http-transport` | Runs loopback HTTP/1.1 listener, framing, `/ready`, `/_runtime`, and response receipts. |
| `model-deepseek-v41` | Loads DeepSeek-V4.1-Flash weights and provides DEP4 `sglang.model` and `sglang.model.batch`. |
| `model-qwen` | Provides Qwen `sglang.model`, `sglang.model.batch`, checkpoint metadata, tokenizer, and prompt prep. |
| `model-qwen-decoder` | Owns Qwen CUDA prefill, decode, decoder state, and multimodal orchestration. |
| `model-qwen-sampling` | Owns CUDA sampling, grammar constraints, and log-probability operators. |
| `model-qwen-vision` | Owns Qwen CUDA vision encoder weights, workspace, and inference. |
| `ops-deepseek-v41` | Exposes DeepSeek native CUDA operators (`sglang.ops.cuda.deepseek.v41` `^3.0.0`). |
| `ops-sm100` | Implements SM100 FP8 projections, GDN/ReplaySSM, and shared CUDA operators. |
| `ops-sm100-attention` | Implements SM100 MXFP8 grouped-query attention for prefill and decode. |
| `parallel-runtime` | Owns TP2 MNNVL/NCCL collective transport and four-rank DEP placement/exchange (`sglang.parallel.dep`). |
| `sequence-cache` | Owns GPU-resident prefix storage, checkpoint loans, and request memory accounting. |
| `service-control` | Coordinates admission and drain around composition updates (`sglang.lifecycle` `1.0.0`). |
| `telemetry` | Records request outcomes and timing across composition epochs. |

Qwen is the default composition. `--qwen=n --deepseek-v41=y` builds the DeepSeek composition, where `model-deepseek-v41` resolves `sglang.ops.cuda.deepseek.v41` `^3.0.0`, `sglang.parallel.dep` `^1.0.0`, and `sglang.execution.cuda` `^2.0.0` (upgrade model and operator libraries together; optional operator callbacks check table size and nonnull function pointers).

## ABI, resolution, and lifetimes

Each library exports `sglang_plugin_v1` with `abi_version = SGLANG_PLUGIN_ABI_V1` and `struct_size = sizeof(SglangPluginV1)`, keeping descriptors, strings, and tables valid while loaded. Manifests pin exact package SemVer; capability dependencies use exact versions, `*`, caret ranges, or whitespace-separated comparisons. The host selects the highest matching SemVer precedence (including prereleases, ignoring build metadata) and rejects ties, missing dependencies, and cycles.

| Value | Ownership and lifetime |
| --- | --- |
| `SglangPluginArgsV1` | Host-owned; copy retained arguments. |
| `SglangHostV1` | Host-owned; call `resolve` and `track_cleanup` synchronously inside `start`. |
| Instance | Package-owned; returned by `start`, passed to `get_capability` and `stop`. |
| `SglangCapabilityV1` | Borrowed table + context; valid while the consumer runs and admitted work drains. |
| `SglangErrorV1` | Caller-owned 512-byte buffer; callbacks return `0` on success or nonzero with a NUL-terminated diagnostic. |

Contain C++ exceptions at the C ABI boundary and release resources inside their owning package. Register external side effects via `track_cleanup` in acquisition order (including partial failed starts); cleanup runs in reverse order after `stop`. Optional `validate_args` runs side-effect-free in dependency order before activation, drain, or recovery; optional `usage` serves `--help` without starting packages. Live workers may call `report_fatal` (guarded by host `struct_size`) and exit so the launcher shuts down with status 1.

## Load, drain, update, and recovery

Select a trusted local manifest with `--plugin-manifest PATH` (defaulting to `<exe>.runtime.json` or `runtime.json` beside the binary); relative library paths resolve from the manifest. To hot-swap, atomically replace the manifest with entries pointing to immutable versioned libraries and send `SIGHUP`.

- **Reuse vs. restart**: A running package is reused only if its canonical path, descriptor identity, effective `args`, and bound provider instances are all unchanged. Replacing a bound provider stops consumers before providers and starts providers before consumers.
- **Admission and drain**: The manifest `coordinator` (`service-control`, exporting `sglang.lifecycle` `1.0.0`) gates new admission and drains in-flight requests and streams during `before_change`. Consumers must release all borrowed capabilities before `before_change` succeeds (including borrows from a failed `after_change`).
- **Rollback and recovery**: A rejected manifest, validation failure, or broken dependency graph leaves the active composition serving. A failed `start` after drain cleans up the candidate and attempts to restore the prior graph. A failed `stop` or cleanup leaves the runtime offline with unfinished obligations and libraries retained; the next reload resumes teardown, attempts prior restoration, then applies the new manifest. Inspect `GET /ready` and `GET /_runtime` before sending traffic.

## Verification

Configure the CPU profile (`xmake f -P . --qwen=n`), build `sglang-server`, and run `xmake run -P . composition-lifecycle-check` and `xmake run -P . plugin-lifecycle-check` to verify dependency resolution, reverse teardown, rollback, deferred cleanup, argument validation, and in-flight stream drain across replacement.
