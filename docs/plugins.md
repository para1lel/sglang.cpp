# Dynamic plugin architecture and governance

`sglang.cpp` splits its inference runtime into a thin, business-logic-free host (`core/`, building `sglang-server`) and **9 all-dynamic V2 `.so` plugins** under `packages/`. The host links only `sglang_runtime`, `sglang_json`, `dl`, and `pthread`—never CUDA, NCCL, ICU, OpenSSL, HTTP, scheduler, or model libraries—and loads plugins selected by a trusted local manifest (`--plugin-manifest`, defaulting to `runtime.json` beside `sglang-server`).

Built-in manifests compose subsets without recompiling the host:

| Composition | Build flags | Manifest plugins |
| --- | --- | --- |
| Standalone CPU | `--qwen=n --deepseek-v41=n` | `serving-http` |
| Qwen (default) | `--qwen=y` | `runtime-cuda`, `tokenizer-codec`, `ops-qwen`, `model-qwen`, `inference-engine`, `serving-http` |
| DeepSeek (TP4/TEP4/DEP4) | `--qwen=n --deepseek-v41=y` | `runtime-cuda`, `tokenizer-codec`, `kvcache-lmcache`, `ops-deepseek-v41`, `model-deepseek-v41`, `inference-engine`, `serving-http` |

## Nine-plugin tiered map (Tiers 0–4)

Dependencies form a strict acyclic DAG from higher tiers to lower tiers. Sibling plugins never depend on each other.

| Tier | Package | Capability provided | DAG dependencies | Responsibilities |
| --- | --- | --- | --- | --- |
| 0 | `core/` (`sglang-server`, host) | Host control plane (`SglangHostV2`) | None | `dlopen`/`dlclose`, manifest diffing, SemVer topo-sort, `signalfd`, async control queue, CUDA DSO pinning. |
| 1 | `runtime-cuda` (`1.0.0`) | `sglang.runtime.gpu` `1.0.0` | None | CUDA arenas, stream-ordered loans, TP2/4-GPU MNNVL/NCCL collectives, TP4/TEP4/DEP4 placement/exchange, graph recovery. |
| 1 | `tokenizer-codec` (`1.0.0`) | `sglang.tokenizer` `1.0.0` | None | BPE/ICU tokenization, EBNF/regex/JSON-Schema/Qwen-tools constraints, CPU RGB image/video preprocessing. |
| 1 | `kvcache-lmcache` (`1.0.0`) | `sglang.kvcache.external` `1.0.0` | None | DeepSeek composition only: standalone CPU-only LMCache `v0.5.9` supervisor, POSIX `AF_UNIX`/SHM IPC, `O_DIRECT` L2 disk KV pool, `<1 µs` key directory, telemetry. |
| 1 | `ops-qwen` (`1.0.0`) | `sglang.ops.qwen` `1.0.0` | None | Qwen SM100 `.cu` kernels (FP8/BF16 GEMM, MXFP8 GQA, GDN/ReplaySSM, MTP vocab, sampling, vision, rows). |
| 1 | `ops-deepseek-v41` (`1.0.0`) | `sglang.ops.deepseek_v41` `1.0.0` | None | DeepSeek-V4.1-Flash SM100 `.cu` kernels (zero-DeepGEMM FP8/FP4 GEMM, MegaMoE, sparse MLA, mHC, DSpark, vision, 256-token KV gather/scatter) via pure-C11 `include/sglang/ops_deepseek_v41/abi.h`. |
| 2 | `model-qwen` (`2.0.0`) | `sglang.model` `2.0.0` | `sglang.runtime.gpu ^1.0.0`, `sglang.ops.qwen ^1.0.0`, `sglang.tokenizer ^1.0.0` | Pure-C++ Qwen3.8-27B-FP8 weights, TP1/TP2 sessions, prefix/GDN cache, MTP4 graphs, templates, parsers. |
| 2 | `model-deepseek-v41` (`2.0.0`) | `sglang.model` `2.0.0` | `sglang.runtime.gpu ^1.0.0`, `sglang.ops.deepseek_v41 ^1.0.0`, `sglang.tokenizer ^1.0.0` | Pure-C++23 DeepSeek-V4.1-Flash weights, TP4/TEP4/DEP4 sessions, Engram/mHC, DSpark K0/K5, async KV page staging/transfer, templates, parsers (split from `ops-deepseek-v41`). |
| 3 | `inference-engine` (`1.0.0`) | `sglang.engine` `1.0.0` | `sglang.model ^2.0.0`, optional `sglang.kvcache.external ^1.0.0` | Model-agnostic request admission, batch/DEP4 wave scheduler, generic page cache directory, optional async external KV offload/staging, profiling, cancellation. |
| 4 | `serving-http` (`1.0.0`) | `sglang.serving.http` `1.0.0` | Optional `sglang.engine ^1.0.0`, optional `sglang.model ^2.0.0` | Loopback HTTP/1.1 listener, OpenAI/Anthropic/Ollama/Decisions/native APIs, media codecs, telemetry, `/_runtime` endpoints. |

## Narrow C11 ABI and ownership contract

Every plugin exports only `sglang_plugin_v2` returning `const SglangPluginV2*` (`abi_version = SGLANG_PLUGIN_ABI_V2`, `struct_size = sizeof(SglangPluginV2)`). Six pure-C11 headers define the public ABI:

- `core/include/sglang/core/plugin_api.h`: `SglangPluginV2`, `SglangHostV2` (`resolve`, `report_fatal`, `control`, `state`), `SglangDepV2`, `SglangCapabilityV1`, `SglangErrorV1`.
- `core/include/sglang/abi/gpu_runtime.h`: `sglang.runtime.gpu` (`SglangGpuRuntimeV2`, arena and collective tables).
- `core/include/sglang/abi/tokenizer.h`: `sglang.tokenizer` (`SglangTokenizerV2`, tokenization, constraints, media prep).
- `core/include/sglang/abi/kvcache.h`: `sglang.kvcache.external` (`SglangKvCacheExternalV1`, `info`, `ready`, `lookup_prefix_hint`, `store_async`, `load_sync`, `load_async`, `drain`, `clear`, `query_json`).
- `core/include/sglang/abi/model.h`: `sglang.model` (`SglangModelV2`, scalar profile, chat/parser/media/session lifecycle, plus optional async KV page staging/transfer hooks: `SglangModelKvStagingV2`, `kv_staging_acquire`, `kv_staging_release`, `kv_pages_export_async`, `kv_pages_import_async`, `kv_transfer_wait`).
- `core/include/sglang/abi/engine.h`: `sglang.engine` (`SglangEngineV2`, submit, cancel, control, status, ready).

Model-private kernel splits may use a private flat POD launcher table between one `ops-<family>` and one `model-<family>` (for example, `sglang.ops.qwen` in `packages/ops-qwen/include/sglang/ops_qwen/abi.h` and `sglang.ops.deepseek_v41` in `packages/ops-deepseek-v41/include/sglang/ops_deepseek_v41/abi.h`). Private kernel ABIs are not shipped in the core SDK and must not be consumed by other packages.

| Object / mechanism | Ownership and contract |
| --- | --- |
| `SglangPluginArgsV1`, `SglangHostV2` | Host-owned. Copy retained arguments; keep descriptor strings and tables valid while loaded. |
| `instance` | Plugin-owned opaque pointer allocated in `start` and released in `stop`. |
| `SglangCapabilityV1` | Borrowed `api` table + `context`, valid while the provider runs and dependents drain. |
| `SglangErrorV1` | Caller-owned 512-byte buffer. Catch all C++ exceptions at the C boundary; return `0` on success or nonzero with a NUL-terminated error. |
| `SGLANG_DEP_OPTIONAL` | Allows optional resolution (`SGLANG_RESOLVE_NOT_FOUND`), enabling standalone `serving-http` without a model/engine and optional `sglang.kvcache.external` in `inference-engine`. |
| `SGLANG_PLUGIN_FLAG_PIN_CUDA` | Host pins loaded CUDA/NCCL/cuBLAS DSOs with `RTLD_LAZY \| RTLD_NOLOAD \| RTLD_NODELETE` on load and before `dlclose`, keeping CUDA context alive while plugin `.so` files unload safely. |
| `SGLANG_PLUGIN_FLAG_NO_DLCLOSE` | Intentionally skips `dlclose` on teardown. A failed `stop` also skips `dlclose` and calls `report_fatal`. |

Plugins load with `RTLD_NOW | RTLD_LOCAL` and unload in reverse-topological order (respecting both declared dependencies and runtime `resolve` edges). Because `dlclose` unmaps plugin code, non-trivial `thread_local` destructors (`__cxa_thread_atexit`), `atexit` handlers, and `STB_GNU_UNIQUE` symbols (`-fno-gnu-unique`) are forbidden in all plugins.

## Dynamic plug, unplug, and incremental hot-reload

Startup executes `dlopen -> topo-sort -> validate_args -> start -> get_capability -> activate`, then increments `epoch` and sets `SGLANG_HOST_STATE_ACTIVE`. Teardown executes reverse-topological `quiesce -> unpublish -> stop -> pin CUDA libs -> dlclose`. `--help` prints host flags and each manifest plugin's `usage` string without starting plugins.

Incremental hot-reload (`SIGHUP` or `POST /_runtime/reload`) diffs each target manifest entry by canonical path, SHA-256 digest, and per-plugin arguments:

1. Unchanged plugins with clean dependencies stay resident (reloading `serving-http` or `inference-engine` keeps `runtime-cuda`, `ops-*`, and loaded `model-*` weights untouched).
2. Dirty plugins and their transitive dependents pass preflight topo-sort and `validate_args` before live plugins are touched, then quiesce, stop, and reload cleanly with rollback on start failure.

Local loopback HTTP control endpoints exposed by `serving-http`:

- `GET /ready`: `200 {"ready":true}` when active and healthy, else `503` (`offline`, `draining`, or `worker_failed`).
- `GET /_runtime`: host state, monotonic `epoch`, loaded plugin metadata (`name`, `version`, `abi`, canonical `path`, `capabilities`), `active_requests`, and per-epoch telemetry.
- `POST /_runtime/plug`: `{"path": "...", "args": [...]}` synchronously plugs and activates a plugin (`200` + runtime JSON).
- `POST /_runtime/unplug`: `{"name": "...", "cascade": false|true}` unplugs a leaf (`200`), or queues asynchronously (`202 {"accepted":true}`) when targeting `serving-http` or `cascade: true`.
- `POST /_runtime/reload`: `{}` or `{"manifest": "..."}` always queues asynchronously on the host control queue (`202 {"accepted":true}`) so `serving-http` can safely self-reload without unmapping its active call stack.

## Plugin partitioning and extension rules

Use these rules when adding features so the framework stays modular, hot-swappable, and within the [30,000-line plugin code limit](development.md#plugin-code-size).

### When to add to an existing plugin

Add a feature to an existing plugin when **all three** hold: (1) it shares the same lifecycle and state boundary, (2) it introduces no heavy optional external runtime, and (3) the plugin stays at or below a **24,000 physical LOC soft buffer** (keeping 6,000 lines of headroom under the hard 30,000-line cap).

| Feature area | Target plugin |
| --- | --- |
| HTTP/API routes, framing, OpenAI/Anthropic/Ollama schemas, image/video container codecs, metrics, control endpoints | `serving-http` |
| Admission control, batch/DEP4 wave scheduling, cancellation, generic prefix/page cache coordination, profiling hooks | `inference-engine` |
| CUDA memory arenas, stream-ordered loans, TP/DEP collectives, GPU placement, graph capture/recovery | `runtime-cuda` |
| Tokenizers, constrained decoding grammars (EBNF/regex/JSON Schema), CPU RGB media preprocessing | `tokenizer-codec` |
| External L2 KV cache supervision, POSIX IPC/SHM staging, shared disk offload/reload, L2 telemetry | `kvcache-lmcache` |
| Model weights, layer execution, KV/SSM cache layout, chat templates, reasoning/tool parsers, model-specific kernels | `model-<family>` (or `ops-<family>` if kernel-split) |

### When to create a new plugin

Create a new dynamic `.so` plugin under `packages/<name>/` whenever **any** of these four triggers applies:

1. **Swappable implementation variant**: adding a new model family (`model-<family>`), accelerator backend (`runtime-<backend>`, e.g., ROCm or CPU), serving transport (`serving-<proto>`, e.g., gRPC or offline CLI), or scheduler architecture (`inference-engine-<variant>`, e.g., disaggregated prefill/decode) behind a narrow C11 ABI.
2. **Optional or heavy external runtime**: isolating large or optional runtimes (e.g., NIXL/Mooncake KV transfer, audio codecs, external tracers) so default builds stay lean and failures remain contained.
3. **Shared multi-consumer Tier-1 leaf**: extracting an infrastructure capability needed by two or more sibling plugins, preventing horizontal sibling-to-sibling dependencies.
4. **30,000-line cap split**: splitting a model family strictly along the host/device boundary—pure-C++ orchestration in `model-<family>` and CUDA `.cu` kernels in `ops-<family>` communicating via a model-private flat POD launcher table (`sglang.ops.<family>`).

### Enforced mechanical invariants

Pre-commit and `tests/test_plugin_architecture_contract.py` enforce these structural rules on every change:

- **100% dynamic plugins**: every directory in `packages/*` builds a shared V2 plugin (`set_kind("shared")` + `sglang.plugin` or `sglang.plugin.v2`), with zero cross-package `.a` exports.
- **Strict isolation**: zero cross-package `detail/` includes, zero `.cu` symlinks, and zero model compile macros (such as `SGLANG_HTTP_DEEPSEEK_V41` or `SGLANG_HTTP_STANDALONE`) in shared plugins—branch at runtime on `SglangModelScalarProfileV2::feature_flags`.
- **Clean ABI and binary hygiene**: pure-C11 public ABI headers under `core/include/sglang/`, `sglang_plugin_v2` as the sole exported symbol, zero `STB_GNU_UNIQUE` symbols, zero `atexit` / `__cxa_thread_atexit` imports, and `<= 30,000` physical lines per plugin.
