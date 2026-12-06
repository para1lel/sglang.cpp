# Versioned plugins

## Responsibilities and sources of truth

A plugin ships headers, implementation, tests, documentation and a versioned shared library. A trusted local manifest selects the graph. Callers bind named, versioned C function tables with opaque contexts. [C ABI](../core/include/sglang/core/plugin_api.h#L7-L88)<!-- prefix: "#define SGLA" --> · [Composition rationale](research/plugin-composition.md)

| Package | Role | Package contract |
| --- | --- | --- |
| `api-protocols` | Maps model-serving routes and protocols to model and scheduler capabilities. | [Protocol ABI](../packages/api-protocols/docs/README.md) · [API guide](../packages/api-protocols/docs/http-server.md) |
| `api-tokenization` | Runs native tokenize and detokenize requests and Anthropic prompt token counts. | [Tokenization capability](../packages/api-tokenization/docs/README.md) · [Route contract](../packages/api-protocols/docs/native-tokenization.md) |
| `execution-cuda` | Owns CUDA execution resources used by model orchestration. | [CUDA row-copy ABI and lifetimes](../packages/execution-cuda/docs/cuda-row-copy.md) · [Prefill workspace](../packages/execution-cuda/docs/native-prefill-workspace.md) |
| `generation-scheduler` | Admits requests, batches work and publishes results. | [Scheduler ABI and admission](../packages/generation-scheduler/docs/batch-admission.md) · [Batch graphs](../packages/generation-scheduler/docs/batch-graphs.md) |
| `http-transport` | Listens on loopback and handles HTTP framing, controls and receipts. | [HTTP operations](../packages/http-transport/docs/http-server.md) |
| `model-deepseek-v41` | Owns DeepSeek V4.1 checkpoint loading, request preparation, and the DEP4 model and batch capabilities. | [DeepSeek serving composition](../packages/model-deepseek-v41/docs/README.md) |
| `model-qwen` | Exposes the serving and batch model capabilities, checkpoint metadata, tokenizer and prompt preparation. | [Model ABI and instance identity](../packages/model-qwen/docs/serving.md#model-capability-identity) |
| `model-qwen-decoder` | Owns CUDA prefill, decode, decoder state and media orchestration. | [Decoder capability](../packages/model-qwen-decoder/docs/README.md) |
| `model-qwen-sampling` | Owns CUDA sampling, constraints and log-probability operators. | [Sampling capability](../packages/model-qwen-sampling/docs/README.md) |
| `model-qwen-vision` | Owns CUDA vision encoder weights, workspace and inference. | [Vision capability](../packages/model-qwen-vision/docs/vision-encoder.md) |
| `ops-deepseek-v41` | Exposes the native CUDA operators used by the DeepSeek model. | [CUDA operator ABI](../packages/ops-deepseek-v41/include/sglang/ops/deepseek_v41_api.h#L7-L8)<!-- prefix: "#define SGLA" --> |
| `ops-sm100` | Implements SM100 projections, GDN, and other model operators. | [Launch descriptors and GPU lifetimes](../packages/ops-sm100/docs/fp8-prefill-projections.md#responsibilities-and-sources-of-truth) |
| `ops-sm100-attention` | Implements SM100 grouped-query attention for prefill and decode. | [Attention capability and prefill operators](../packages/ops-sm100-attention/docs/flash-prefill.md) |
| `parallel-runtime` | Owns TP2 collective transport and four-rank DEP placement and exchange. | [TP2 collective ABI](../packages/parallel-runtime/docs/capability.md) · [TP2 serving](../packages/parallel-runtime/docs/serving/tp2.md) · [DEP transport ABI](../packages/parallel-runtime/include/sglang/parallel/dep_api.h#L6-L7)<!-- prefix: "#define SGLA" --> |
| `sequence-cache` | Owns GPU-resident prefix storage and request memory accounting. | [Prefix cache](../packages/sequence-cache/docs/prefix-cache.md) |
| `service-control` | Coordinates service admission and drain around graph changes. | [Service-control contract](../packages/service-control/docs/README.md) |
| `telemetry` | Records request outcomes and timing per installed generation. | [Telemetry contract](../packages/telemetry/docs/README.md) |

Qwen is the default. `--qwen=n --deepseek-v41=y` generates `runtime.json` with DeepSeek model, operator and serving providers. The model resolves `sglang.ops.cuda.deepseek.v41` `^3.0.0`, `sglang.parallel.dep` `^1.0.0` and `sglang.execution.cuda` `^2.0.0`. Activate the model and operator together because the operator ABI carries attention phase in each query span. [Build and launch](../README.md#build-and-serve-deepseek-v41-flash) · [Provider list](../xmake.lua#L109-L113)<!-- prefix: "elseif deeps" --> · [Manifest generation](../xmake.lua#L135-L143)<!-- prefix: "target(\"sgla" --> · [Model requirements](../packages/model-deepseek-v41/src/runtime.cpp#L228-L232)<!-- prefix: "constexpr Sg" --> · [Startup resolution](../packages/model-deepseek-v41/src/runtime.cpp#L178-L192)<!-- prefix: "SglangCapabi" --> · [Query span ABI](../packages/ops-deepseek-v41/include/sglang/ops/deepseek_v41_api.h#L74-L84)<!-- prefix: "struct Sglan" -->

The operator shared library exports a function table and links private static kernels. `parallel-runtime` links native NCCL. [Operator build](../packages/ops-deepseek-v41/xmake.lua#L4-L43)<!-- prefix: "target(\"sgla" --> · [Operator descriptor](../packages/ops-deepseek-v41/src/plugin.cpp#L120-L138)<!-- prefix: "constexpr Sg" --> · [NCCL linkage](../packages/parallel-runtime/xmake.lua#L38)<!-- prefix: "add_links(nc" --> · [Backend selection](../packages/model-deepseek-v41/docs/README.md#runtime-path)

Operator 2.1 added routed TMA and wide sparse prefill, then optional banked and fused prefill. Optional calls check table size and callback pointers. Operator 3.0 reserves the former DSpark Markov slot and propagates tensor-map encoding errors for selected paths. [Slots](../packages/ops-deepseek-v41/include/sglang/ops/deepseek_v41_api.h#L337-L365)<!-- prefix: "int32_t (*en" --> · [Markov slot](../packages/ops-deepseek-v41/include/sglang/ops/deepseek_v41_api.h#L331)<!-- prefix: "void (*reser" --> · [Routed guard](../packages/model-deepseek-v41/src/operator_client.cpp#L124-L129)<!-- prefix: "bool Operato" --> · [Banked guard](../packages/model-deepseek-v41/src/operator_client.cpp#L269-L274)<!-- prefix: "bool Operato" --> · [Fused guard](../packages/model-deepseek-v41/src/operator_client.cpp#L294-L301)<!-- prefix: "size_t Opera" -->

Compact prefill is optional in operator 3.0. Check table size, callbacks and workspace before dispatch. [Slots](../packages/ops-deepseek-v41/include/sglang/ops/deepseek_v41_api.h#L368-L373)<!-- prefix: "size_t (*com" --> · [Provider guard](../packages/model-deepseek-v41/src/operator_client.cpp#L308-L314)<!-- prefix: "size_t Opera" --> · [Routing](../packages/model-deepseek-v41/docs/README.md#graphs-and-target-execution)

Keep every package within the [30,000-line per-plugin limit](development.md#plugin-code-size).

### Paged index scoring

On supported B200s, layers 2, 8 and 14 can score MXFP4 index keys from KV pages. A paged run contains contiguous prefill rows sharing one page map, including within a mixed wave. Tiles require 32–256 rows, 32 heads, top-k 512, width ≥16,384, 128- or 256-row pages and sufficient existing scratch. Scores accumulate in head order and apply the scale after reduction. Other rows use the existing scorer. [Model run planner](../packages/model-deepseek-v41/src/attention/forward.cpp#L53-L71)<!-- prefix: "PagedIndexRu" --> · [Scorer dispatch](../packages/ops-deepseek-v41/src/index.cu#L605-L635)<!-- prefix: "const bool p" --> · [Device guard](../packages/ops-deepseek-v41/src/index_paged_score.cu#L178-L200)<!-- prefix: "bool paged_i" -->

### Restricted index scoring

On supported B200s, layers 24, 28, 32 and 36 use the retained candidate roster from layer 20. The restricted path requires 24–144 query rows, 32 heads, top-k 512, 2,048 candidate blocks, 64-key packed subpages, and 128- or 256-row physical pages. The selector uses four cooperating thread blocks per query row. It preserves logical index order and chooses the lower logical index at a score tie. Other shapes use the standard scorer and selector. [Restricted dispatch](../packages/ops-deepseek-v41/src/index.cu#L587-L603)<!-- prefix: "const size_t" -->

Query packing, per-call scheduling and BF16 scores share the existing index workspace. The operator reserves 3,391,872 bytes at 48 rows and 6,783,744 bytes at 96 rows for either path. The restricted path adds no persistent allocation or KV cache charge. [Workspace implementation](../packages/ops-deepseek-v41/src/index_restricted.cu#L319-L323)<!-- prefix: "size_t restr" -->

### Adaptive graph indexing

CUDA 13+ dense H32/K512 graphs at W6–W144 select compact indexing at ≤196,608 visible index rows per live span. Eligible plans use 128-row lower-layer pages or 256-row layer-20 candidate pages. Longer spans, eager calls and unsupported captures use stock indexing. [Eligibility](../packages/ops-deepseek-v41/src/index_compact_graph.inc#L75-L91)<!-- prefix: "bool compact" --> · [Predicate](../packages/ops-deepseek-v41/src/index_compact_selector.inc#L199-L208)<!-- prefix: "int32_t leng" -->

DeepGEMM, CUTLASS and the FlashMLA source used by fused prefill ship notices in `share/licenses/sglang-ops-deepseek-v41`. [License installation](../packages/ops-deepseek-v41/xmake.lua#L42-L45)<!-- prefix: "add_installf" -->

## Runtime path

### Package identity and versions

Export `sglang_plugin_v1`. Its descriptor declares the package, capabilities, dependencies and callbacks. Set `abi_version` to `SGLANG_PLUGIN_ABI_V1` and `struct_size` to `sizeof(SglangPluginV1)`. Keep the descriptor, strings and tables valid while the library is loaded. The integer ABI identifies the host layout. The manifest pins an exact package SemVer. Each capability has independent SemVer. Bump its major version for incompatible layout or meaning changes. [Descriptor](../core/include/sglang/core/plugin_api.h#L83-L115)<!-- prefix: "struct Sglan" --> · [Library rule](../core/xmake.lua#L1-L12)<!-- prefix: "rule(\"sglang" -->

Dependencies name capabilities with exact versions, `*`, caret ranges or whitespace-separated comparisons. The host selects the highest matching SemVer precedence, including prereleases and ignoring build metadata. It rejects ties, missing dependencies and cycles. Resolve declared dependencies in `start`, after providers start. [Ranges](../core/src/semver.cpp#L138-L159)<!-- prefix: "std::optiona" --> · [Selection](../core/src/plugin_registry.cpp#L169-L186)<!-- prefix: "std::optiona" --> · [Host callbacks](../core/include/sglang/core/plugin_api.h#L72-L80)<!-- prefix: "struct Sglan" -->

### Data and lifetime

| Value | Ownership and lifetime |
| --- | --- |
| `SglangPluginArgsV1` | Host-owned. Copy retained arguments. |
| `SglangHostV1` | Host-owned. Call `resolve` and `track_cleanup` synchronously in `start`. |
| Instance | Package-owned. `start` returns it. `stop` and `get_capability` receive it. |
| `SglangCapabilityV1` | Borrowed table and context. Declared dependencies stay valid while the consumer runs. Hold admission until the last in-flight use. |
| `SglangErrorV1` | Caller-owned 512-byte buffer. Lifecycle and host callbacks return zero on success and nonzero with a terminated diagnostic on failure. |

Use C-compatible data and contain C++ exceptions. Release resources in their owning package. `SglangStringV1` has a pointer and byte count. Copy borrowed data before retaining it and require a terminator if the interface needs one. [Shared types](../core/include/sglang/core/plugin_api.h#L25-L37)<!-- prefix: "typedef stru" -->

Embedders serialize use of `PluginRuntime::resolve` results with graph updates and shutdown. The internal lock covers lookup only. [Runtime interface](../core/include/sglang/core/plugin_runtime.h#L33-L48)<!-- prefix: "class Plugin" -->

Workers can call `report_fatal` while live. Check host `struct_size` for compatibility with older hosts. Return from the worker so shutdown can join it. The first fatal report wakes the launcher, which shuts down and exits with status 1. [Host table](../core/include/sglang/core/plugin_api.h#L72-L81)<!-- prefix: "struct Sglan" --> · [Launcher](../core/src/main.cpp#L121-L141)<!-- prefix: "int run(cons" -->

### Load, drain and update

Select a trusted manifest with `--plugin-manifest PATH`. Entries pin descriptor `name` and `version` and locate `path` relative to the manifest when needed. Atomically replace the manifest with one pointing to immutable, versioned libraries, then send `SIGHUP`. Optional entry `args` supply package-local options. Validation and startup receive the same effective `argv`. [Operator procedure](../packages/http-transport/docs/http-server.md#load-drain-and-replace) · [Canonical paths](../core/src/plugin_registry.cpp#L40-L52)<!-- prefix: "std::shared_" --> · [Argument handling](../core/src/plugin_registry.cpp#L243-L272)<!-- prefix: "void Plan::p" -->

Reuse requires identical canonical paths, descriptor identities, effective arguments and dependency bindings. Replacing a bound provider restarts affected consumers. Stop consumers before providers and start providers before consumers. The optional manifest `coordinator` exports `sglang.lifecycle` `1.0.0`. `service-control` gates admission and drains admitted work, including streams. [Restart decision](../core/src/plugin_registry.cpp#L191-L224)<!-- prefix: "Plan::Plan(s" --> · [Lifecycle ABI](../core/include/sglang/core/plugin_api.h#L117-L136)<!-- prefix: "struct Sglan" --> · [Readiness](../packages/http-transport/docs/http-server.md#readiness)

Use the `SglangCompositionV1` view and resolver synchronously in `after_change`. Results are `SGLANG_RESOLVE_FOUND`, `SGLANG_RESOLVE_NOT_FOUND` or `SGLANG_RESOLVE_ERROR`. Copy retained identities. Release all borrowed capabilities before a successful `before_change`, including borrows from failed `after_change`. [Callback order](../core/src/plugin_registry.cpp#L304-L344)<!-- prefix: "int Plan::re" -->

### Implement a package

1. Define the function table and data contract in the package's public header. Declare exported capabilities and dependencies in the descriptor.
2. Resolve dependencies and create instance state in `start`. Register external effects with `track_cleanup` in acquisition order, including effects from failed starts. Cleanup runs in reverse order after stop.
3. Publish each table and its context in `get_capability`. Verify each dependency table before calling it. [Scheduler example](../packages/generation-scheduler/docs/batch-admission.md) · [Native generate API](../packages/api-protocols/docs/native-generate.md)
4. Quiesce callbacks and join workers before `stop` succeeds. Make failed stop and cleanup operations retryable.
5. Verify dependency binding, real traffic and replacement with an active request using the versioned artifact.

Optional `validate_args` runs synchronously in dependency order before activation, drain or recovery. Keep validation side-effect-free. Return a diagnostic on rejection. The launcher reports `<package> validate_args failed: <diagnostic>`. Older descriptors may end at `get_capability`. The host calls an appended validator only if size and pointer permit. [Validation order](../core/src/plugin_registry.cpp#L235-L239)<!-- prefix: "packages = o" --> · [Size guard](../core/src/plugin_library.cpp#L125-L133)<!-- prefix: "void Package" -->

Optional `usage` points to static NUL-terminated launch help. `--help` loads descriptors without startup or validation. A missing default manifest permits generic help. Explicit manifest read or identity errors still surface. [Launcher help](../core/src/main.cpp#L143-L159)<!-- prefix: "void print_u" --> · [Usage guard](../core/src/plugin_library.cpp#L94-L98)<!-- prefix: "const char* " -->

## Constraints and failure behavior

A rejected candidate manifest or dependency graph leaves the active composition serving. A failed start after drain triggers candidate cleanup and an attempt to restore the prior graph. Failed stop or cleanup leaves the runtime offline with unfinished obligations and their libraries retained. The next update resumes unfinished teardown, attempts to republish any prior graph, then applies the new manifest. Inspect readiness and the update error before sending traffic. Restrict manifest writes and library installation to the administrator. Plugins run with host privileges. [Recovery](../core/src/plugin_runtime.cpp#L121-L135)<!-- prefix: "void Runtime" --> · [HTTP controls](../packages/http-transport/docs/http-server.md#load-drain-and-replace)

## Verification

Configure the CPU profile with `xmake f -P . --qwen=n` and build `sglang-server`. Run `xmake run -P . composition-lifecycle-check` for resolution, rebinding, reverse teardown, rollback, deferred cleanup, help, malformed arguments, argument validation and replacement. Run `xmake run -P . plugin-lifecycle-check` for traffic retained across replacement and probes during drain. Record installed identities and traffic before and after updates. [Core fixture](../core/tests/composition_lifecycle.py#L459)<!-- prefix: "def main() -" --> · [Help and validation](../core/tests/composition_lifecycle.py#L357-L381)<!-- prefix: "def exercise" --> · [Argument recovery](../core/tests/composition_lifecycle.py#L384-L447)<!-- prefix: "def exercise" --> · [Traffic feedback](../packages/http-transport/docs/http-server.md#real-traffic-feedback)
