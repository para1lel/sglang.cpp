# Versioned plugins

## Responsibilities and sources of truth

A plugin package supplies headers, implementation, tests, documentation and a shared library with its own release version. The loader activates the graph selected by a trusted local manifest and binds named, versioned function tables with opaque contexts. Callers depend on capability names and version ranges. Service coordination and metrics belong to packages in the graph. [C ABI](../core/include/sglang/core/plugin_api.h#L7-L88)<!-- prefix: "#define SGLA" --> · [Composition rationale](research/plugin-composition.md)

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

Qwen is the default model provider. The DeepSeek build selects `--qwen=n --deepseek-v41=y`. Its generated `runtime.json` loads `model-deepseek-v41`, the `ops-deepseek-v41` shared library and the serving providers. At startup the model resolves `sglang.ops.cuda.deepseek.v41` at `^2.0.0` and `sglang.parallel.dep` at `^1.0.0`. Activate the model and operator libraries together because the operator ABI includes the attention phase in each query span. [DeepSeek build and launch](../README.md#build-and-serve-deepseek-v41-flash) · [Provider list](../xmake.lua#L109-L113)<!-- prefix: "elseif deeps" --> · [Manifest generation](../xmake.lua#L135-L143)<!-- prefix: "target(\"sgla" --> · [Model requirements](../packages/model-deepseek-v41/src/runtime.cpp#L212-L215)<!-- prefix: "constexpr Sg" --> · [Startup resolution](../packages/model-deepseek-v41/src/runtime.cpp#L167-L175)<!-- prefix: "SglangCapabi" --> · [Query span ABI](../packages/ops-deepseek-v41/include/sglang/ops/deepseek_v41_api.h#L71-L81)<!-- prefix: "struct Sglan" -->

The operator plugin builds its kernels into a private static implementation target and exports a versioned function table from its shared library. The separate `parallel-runtime` plugin links native NCCL for DEP transport. Point the generated manifest at immutable library paths when activating a replacement. [Operator build](../packages/ops-deepseek-v41/xmake.lua#L4-L41)<!-- prefix: "target(\"sgla" --> · [Operator descriptor](../packages/ops-deepseek-v41/src/plugin.cpp#L108-L129)<!-- prefix: "constexpr Sg" --> · [NCCL linkage](../packages/parallel-runtime/xmake.lua#L38)<!-- prefix: "add_links(nc" --> · [Canonical library selection](../core/src/plugin_registry.cpp#L40-L52)<!-- prefix: "std::shared_" -->

Compact peer-mapped FFN requires the optional bounded expert operator introduced in the DeepSeek 2.0 function table. The model checks the table size and function pointer before setting up peer mappings. Providers without this entry use DEP over NCCL. [Bounded expert slot](../packages/ops-deepseek-v41/include/sglang/ops/deepseek_v41_api.h#L291-L295)<!-- prefix: "int32_t (*li" --> · [Function table guard](../packages/model-deepseek-v41/src/operator_client.cpp#L119-L123)<!-- prefix: "bool Operato" --> · [Model startup guard](../packages/model-deepseek-v41/src/target.cpp#L699-L704)<!-- prefix: "if (operator" -->

The 2.1 function table appends two pairs in order. The routed tensor-map encoder and TMA projection precede the wide sparse prefill initializer and packed operator. The model checks table size and both pointers independently for each pair. If a pair is unavailable, the model uses the existing routed projection or sparse attention path. [2.1 slots](../packages/ops-deepseek-v41/include/sglang/ops/deepseek_v41_api.h#L296-L310)<!-- prefix: "int32_t (*en" --> · [Routed guard](../packages/model-deepseek-v41/src/operator_client.cpp#L133-L138)<!-- prefix: "bool Operato" --> · [Wide prefill guard](../packages/model-deepseek-v41/src/operator_client.cpp#L258-L263)<!-- prefix: "bool Operato" -->

Keep every package within the [30,000-line per-plugin limit](development.md#plugin-code-size).

### Paged index scoring

On supported B200s, layers 2, 8 and 14 can score MXFP4 index keys from the existing KV pages. All query spans in the plan must be prefill and share one page map. Each scoring tile needs 32–256 rows, 32 heads, top-k 512, and a score width of at least 16,384. It uses 128- or 256-row pages and must fit the existing scratch. The kernel accumulates scores in head order and uses the existing selection step. Other plans use the existing scorer. [Model eligibility](../packages/model-deepseek-v41/src/attention/forward.cpp#L91-L104)<!-- prefix: "int32_t phys" --> · [Scorer dispatch](../packages/ops-deepseek-v41/src/index.cu#L586-L616)<!-- prefix: "const bool p" --> · [Device requirements](../packages/ops-deepseek-v41/src/index_paged_score.cu#L178-L200)<!-- prefix: "bool paged_i" -->

The operator installs the MIT license for its DeepGEMM-derived scorer at `share/licenses/sglang-ops-deepseek-v41/DeepGEMM.LICENSE`. [License installation](../packages/ops-deepseek-v41/xmake.lua#L35-L36)<!-- prefix: "add_installf" -->

## Runtime path

### Package identity and versions

Export `sglang_plugin_v1` using the declaration in `plugin_api.h`. It returns a descriptor with ABI version `SGLANG_PLUGIN_ABI_V1`, `struct_size`, the package name and exact SemVer, exported capabilities, dependency declarations and lifecycle callbacks. Set `struct_size` to `sizeof(SglangPluginV1)`. Keep the descriptor and the names, versions and tables it points to valid for the whole loaded-library lifetime. [Descriptor and entry point](../core/include/sglang/core/plugin_api.h#L83-L115)<!-- prefix: "struct Sglan" --> · [Linux shared library rule](../core/xmake.lua#L1-L12)<!-- prefix: "rule(\"sglang" -->

Three versions participate in loading. The integer ABI version identifies the host and plugin layout. The manifest pins the package name and exact package version. Each capability declares a semantic version of its own function table. Bump a capability's major version when changing the meaning or layout of its existing contract incompatibly. Keep package and capability versions independent.

A dependency names a capability and gives a version range. Supported forms include an exact version, `*`, a caret range such as `^1.0.0`, and whitespace-separated comparisons such as `>=1.0.0 <2.0.0`. Comparisons use SemVer precedence, including prereleases. SemVer build metadata does not affect precedence. The host selects the highest matching capability version and rejects a tie at that precedence. It rejects missing dependencies and dependency cycles before starting a candidate composition. A consumer calls `host->resolve` for its declared dependency during `start`, after its provider has started. Use the capability header to interpret the returned API and context. [Range syntax](../core/src/semver.cpp#L138-L159)<!-- prefix: "std::optiona" --> · [Provider selection](../core/src/plugin_registry.cpp#L169-L186)<!-- prefix: "std::optiona" --> · [Host callbacks](../core/include/sglang/core/plugin_api.h#L72-L80)<!-- prefix: "struct Sglan" -->

### Data and lifetime

| Value | Ownership and lifetime |
| --- | --- |
| `SglangPluginArgsV1` | Host-owned argument storage passed to `start`. Copy retained configuration into the instance. |
| `SglangHostV1` | Host-owned callbacks and context. Call `resolve` and `track_cleanup` synchronously inside `start`. A worker can use `report_fatal` while its package is live. |
| Plugin instance | Package-owned state returned by `start` and passed to `stop` and `get_capability`. Complete shutdown work before reporting successful stop. |
| `SglangCapabilityV1` | Borrowed API and context from the running provider. A consumer can use its declared dependencies while the consumer runs. A service must hold admission until its last use of any capability borrowed by an in-flight operation. |
| `SglangErrorV1` | Caller-supplied 512-byte message buffer. Lifecycle and host callbacks return zero on success and nonzero on failure. On failure, write a terminated diagnostic within the buffer. |

Use C-compatible data at the boundary. Contain exceptions inside the originating C++ library. Pair package-owned resources with package-owned release operations, so the host and other packages can treat the state as opaque. `SglangStringV1` is a pointer and byte count. Copy borrowed data before retaining it and require a terminator explicitly if the capability's interface uses one. [Shared C types](../core/include/sglang/core/plugin_api.h#L25-L37)<!-- prefix: "typedef stru" -->

An embedding application can use `PluginRuntime::resolve` to borrow a capability. It must serialize that borrow's use with graph updates and shutdown. The resolver's internal lock covers only the lookup. [Runtime interface](../core/include/sglang/core/plugin_runtime.h#L33-L48)<!-- prefix: "class Plugin" -->

`report_fatal` was appended to `SglangHostV1`. A package that supports earlier host tables checks `struct_size` before reading the callback. After reporting, the worker returns so the package can join it. The first fatal report wakes the launcher, which coordinates shutdown and exits with status 1. [Host table](../core/include/sglang/core/plugin_api.h#L72-L81)<!-- prefix: "struct Sglan" --> · [Launcher](../core/src/main.cpp#L121-L141)<!-- prefix: "int run(cons" -->

### Load, drain and update

The process reads a trusted local manifest at startup. Supply an alternate file with `--plugin-manifest PATH`. Each entry supplies `path`, `name` and `version`, with relative paths resolved from the manifest directory. The descriptor must match the manifest. Point updates at immutable, versioned library paths and send `SIGHUP` to the process after updating the local manifest. [Launch and operator procedure](../packages/http-transport/docs/http-server.md)

Use the optional manifest entry field `args` to provide package-local options. The host compares effective arguments when deciding which packages can remain running and supplies the same effective `argv` to validation and startup. [Manifest arguments](../packages/http-transport/docs/http-server.md#load-drain-and-replace) · [Restart decision](../core/src/plugin_registry.cpp#L191-L224)<!-- prefix: "Plan::Plan(s" --> · [Argument view and startup](../core/src/plugin_registry.cpp#L243-L272)<!-- prefix: "void Plan::p" -->

The neutral runtime stops affected consumers before providers and starts providers before consumers. A package can stay running when its canonical library path, descriptor identity, startup arguments and dependency bindings stay the same. Replacing a statically bound provider restarts its affected consumers so they obtain new capability pointers and contexts. A manifest can name a `coordinator` package exporting `sglang.lifecycle` `1.0.0`. In a serving composition, `service-control` uses those callbacks to gate new requests and wait for admitted operations, including streams, before teardown. [Lifecycle ABI](../core/include/sglang/core/plugin_api.h#L117-L136)<!-- prefix: "struct Sglan" --> · [HTTP readiness and update](../packages/http-transport/docs/http-server.md#readiness)

The coordinator uses the `SglangCompositionV1` view and its resolver synchronously in `after_change`. The resolver returns `SGLANG_RESOLVE_FOUND`, `SGLANG_RESOLVE_NOT_FOUND` or `SGLANG_RESOLVE_ERROR`. Copy identities needed beyond the callback. Release capabilities obtained through this resolver before returning success from `before_change`, including resources borrowed during a failed `after_change`. [Resolution and callback order](../core/src/plugin_registry.cpp#L304-L344)<!-- prefix: "int Plan::re" -->

### Implement a package

1. Define the function table and its data contract in the package's public header. Declare the capability and any dependencies in the plugin descriptor.
2. Implement `start` to resolve its declared dependencies, create its instance and register cleanup for effects that must be undone even if startup fails. Keep the error diagnostic specific to the failed operation.
3. Have `get_capability` publish the table and instance-owned context for each exported name. Keep both valid until the consumers relinquish them.
4. Implement `stop` to quiesce callbacks and join background work. Register external effects with `track_cleanup` in acquisition order so the host runs them in reverse order after stop. Cleanup and stop must allow a failed operation to be retried.
5. Build a new versioned artifact and exercise it in the host using a manifest with the expected package versions. Verify start, dependency binding, traffic through the capability and replacement under an active request.

Use the optional descriptor callback `validate_args` to reject invalid package arguments before startup, drain or recovery. It receives the same host-owned arguments as `start`. The host calls validators synchronously in dependency order after validating the candidate composition. Keep validation side-effect-free and defer resource creation and worker startup to `start`. Return nonzero with a diagnostic in `SglangErrorV1` to reject the candidate. The launcher reports `<package> validate_args failed: <diagnostic>` through the normal startup or reload error. The host accepts ABI-v1 descriptors that end at `get_capability` and only calls a non-null validator when `struct_size` covers the appended callback. [Validation order](../core/src/plugin_registry.cpp#L235-L239)<!-- prefix: "packages = o" --> · [Size and callback guard](../core/src/plugin_library.cpp#L125-L133)<!-- prefix: "void Package" -->

Set the optional descriptor field `usage` to a static NUL-terminated string describing the package's launch options. The launcher shows usage from the selected packages with `--help` and keeps each library loaded while reading its text. Help inspects descriptors without starting packages or running argument validation. An absent default manifest leaves the generic launcher help available. An explicitly selected manifest still reports read and package identity errors. [Launcher help](../core/src/main.cpp#L143-L159)<!-- prefix: "void print_u" --> · [Usage field guard](../core/src/plugin_library.cpp#L94-L98)<!-- prefix: "const char* " -->

Set a dependency on the capability you call and verify its table before using it. For example, the protocol package uses the scheduler to submit generation requests. The scheduler documents request admission and slot behavior, and the protocol package documents the HTTP contract. [Scheduler admission](../packages/generation-scheduler/docs/batch-admission.md) · [Native generate API](../packages/api-protocols/docs/native-generate.md)

## Constraints and failure behavior

A rejected manifest or dependency graph leaves the current composition in service. If startup fails after the old graph drains, the runtime cleans up candidate effects and attempts to restore the previous composition. If teardown is interrupted by a failed stop or cleanup, the runtime stays offline and retains the unfinished obligations and their libraries. On the next update, it resumes that teardown without replaying completed work and, when a previous composition exists, attempts to republish it before applying the newly requested manifest. Inspect readiness and the update error before sending traffic again. Plugin libraries execute with the host process's privileges. Limit manifest write access and package installation to the administrator who controls the host process. [Offline recovery](../core/src/plugin_runtime.cpp#L121-L135)<!-- prefix: "void Runtime" --> · [HTTP controls](../packages/http-transport/docs/http-server.md#load-drain-and-replace)

## Verification

Configure with `xmake f -P . --qwen=n` for the default CPU-only service profile. Build `sglang-server`, then run `xmake run -P . composition-lifecycle-check` for neutral runtime coverage and `xmake run -P . plugin-lifecycle-check` for serving integration. The core fixture checks version resolution, dependency rebinding, reverse teardown, rollback and deferred cleanup. The transport fixture exercises real requests, graph replacement with retained traffic and continued probe availability during drain. Record installed artifact identities and the traffic view before and after a live update. [Neutral runtime fixture](../core/tests/composition_lifecycle.py#L459)<!-- prefix: "def main() -" --> · [Traffic feedback](../packages/http-transport/docs/http-server.md#real-traffic-feedback)

The neutral runtime fixture also checks descriptor-only help, argument validation before activation, malformed manifest arguments, argument-only replacement and restoration of prior values after a rejected start or deferred cleanup. [Help and preflight checks](../core/tests/composition_lifecycle.py#L357-L381)<!-- prefix: "def exercise" --> · [Argument replacement checks](../core/tests/composition_lifecycle.py#L384-L447)<!-- prefix: "def exercise" -->
