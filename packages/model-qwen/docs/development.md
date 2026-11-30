# Qwen development guide

Qwen3.8-27B-FP8 serves on one or two NVIDIA B200s. Defaults and acceptance depend on tensor-parallel width. [Checkpoint identity](research/checkpoint.md) · [TP2 serving](../../parallel-runtime/docs/serving/tp2.md)

<a id="scope-at-adoption"></a>
## Current architecture and scope

The CUDA backend accepts `sm_100` devices. The exact `NVIDIA B200` name enables the B200 operator set. Follow the shared [development guide](../../../docs/development.md) for repository and verification standards. [Device resolution](../../model-qwen-decoder/src/runtime/backend/cuda_backend_policy.cpp#L13)<!-- prefix: "CudaBackendP" -->

| Part | Responsibility | Source |
| --- | --- | --- |
| Model | `QwenTextModel` defines checkpoint identity, geometry, and layers. | [Model descriptor](../include/sglang/runtime/model/qwen_text_model.h#L7)<!-- prefix: "struct QwenT" --> |
| Backend | `CudaBackendPolicy` resolves device capabilities. The CUDA backend owns allocation, stream, graph, and deferred cleanup primitives. `DecoderExecutionPolicy` selects operators within request limits. | [Backend capabilities](../../model-qwen-decoder/include/sglang/runtime/backend/cuda_backend_policy.h#L22)<!-- prefix: "struct CudaB" --> · [Execution policy](../../model-qwen-decoder/include/sglang/runtime/execution/decoder_execution_policy.h#L7)<!-- prefix: "struct Decod" --> |
| Service | Startup supplies the executor to the scheduler. The scheduler owns admission and output publication. The executor owns the worker session and reports topology. | [Executor contract](../../generation-scheduler/include/sglang/runtime/server/batch_executor.h#L10)<!-- prefix: "class BatchE" --> · [Session contract](../../generation-scheduler/include/sglang/runtime/server/batch_session.h#L11)<!-- prefix: "class BatchS" --> · [Topology](../../generation-scheduler/include/sglang/server/batch_service.h#L48)<!-- prefix: "BatchTopolog" --> |
| Wire protocols and model profile | The model supplies tokenizer, chat template, parser and tool-constraint operations. API protocols handles the wire formats. Generation scheduler owns service state, traces and output mailboxes. | [Model profile](../src/plugin/model_state.cpp#L65)<!-- prefix: "SglangModelP" --> · [Service state](../../generation-scheduler/include/sglang/server/detail/batch_service_state.h#L94)<!-- prefix: "struct Batch" --> |
| Prefix cache | `KvResidencyPolicy` accounts for request reservations. `PrefixResidency` manages separate GQA pages and GDN checkpoints. LMCache stores pressure backups and restores them on demand. | [Prefix cache](../../sequence-cache/docs/prefix-cache.md) · [Request residency](../../sequence-cache/include/sglang/runtime/cache/kv_residency_policy.h#L13)<!-- prefix: "class KvResi" --> · [GPU pools](../../sequence-cache/docs/serving/request-memory.md) |
| Build | Use XMake, default Pixi, user CUDA 13.4 compatibility libraries, and the host driver. Use private output and cache directories for concurrent work. | [Host build](../../../README.md#build-on-the-project-host) · [Isolated XMake builds](../../../docs/isolated-builds.md) |

The managed Pixi build uses GCC 15.3.0 for host code and CUDA 13.4.92 for NVCC and NVRTC. XMake sets C++23 for both host and CUDA source through `set_languages("cxx23")`. Native lint uses Clang 23.1.5 in C++23 mode. Use `-std=c++23` for standalone host compilation and `--std=c++23` for standalone NVCC compilation. The NVRTC probe passes `--std=c++23` explicitly. [XMake dialect](../../../xmake.lua#L3)<!-- prefix: "set_language" --> · [CUDA lint dialect](../../../.agents/checks/native_lint.py#L243)<!-- prefix: "\"-std=c++23\"" --> · [Host lint dialect](../../../.agents/checks/native_lint.py#L275)<!-- prefix: "flags = [\"-s" --> · [NVRTC options](../../../tools/nvrtc-probe.cpp#L124)<!-- prefix: "const std::a" -->

Keep production CUDA operators in this project. Use CUDA and NVIDIA open-source building blocks such as CUTLASS. Reference engines may use their own operators, and tests may use PyTorch as a numerical reference. Record the license, version, and execution path of host dependencies. Keep explanations in the docs and record verified model failures in [Qwen development lessons](lessons.md). [Repository rules](../../../AGENTS.md)

The native tokenizer, prefix cache, Qwen chat templates, and media identities use OpenSSL 3.6.5 for SHA-256. The managed Pixi environment pins the conda-forge `openssl-3.6.5-h781a0a9_0` Apache-2.0 package. OpenSSL chooses the CPU implementation and can fall back to its generic implementation. The native library reuses one EVP context per calling thread and releases it when the thread exits. XMake propagates `libcrypto` through the tokenizer target. Standalone links using system libraries require OpenSSL 3 or later and `-lcrypto`. [SHA-256 implementation](../src/tokenizer/digest.cpp#L25)<!-- prefix: "Sha256Digest" --> · [XMake link](../xmake.lua#L25)<!-- prefix: "add_links(\"i" --> · [Linux package lock](../../../benchmarks/agentx/pixi.lock#L384)<!-- prefix: "- conda: htt" --> · [Release runtime libraries](../../api-protocols/docs/text-serving.md#run-with-bundled-libraries)

### CUDA build dependency

XMake installs CUTLASS/CuTe headers from CUTLASS v4.9.0dev, commit `f8acf1aa78f96ff2f1ba7662fe495e5535c461bf`, with archive SHA-256 `773d01d7a901646dd9efff90c6bff183399e7330eefb03684ef0c7a984cb42f2`. The package uses the header-only dependency for the shared SM100 prefill projection, including rank-local TP2 MLP down. [Package pin](../../ops-sm100/xmake.lua#L19)<!-- prefix: "add_versions" --> · [Required package](../../ops-sm100/xmake.lua#L27)<!-- prefix: "add_requires" --> · [SM100 binding](../../ops-sm100/xmake.lua#L131)<!-- prefix: "add_packages" -->

The build wrapper uses private XMake repository mode. It verifies and reuses `$SGLANG_HOST_ROOT/cache/cutlass/<sha256>/cutlass-4.9.0dev.tar.gz` and fetches the pinned archive if the cache is missing or fails verification. The offline hook uses `bash tools/build.sh --offline` with installed tools and a verified archive. Run the default invocation to fill a missing archive cache. [Archive cache](../../../tools/build-probe.sh#L39)<!-- prefix: "cached_cutla" --> · [Private configure](../../../tools/build-probe.sh#L93)<!-- prefix: "\"$xmake\" g -" -->

Set `SGLANG_CUTLASS_ARCHIVE` to an absolute path to use a specific copy of the original archive. XMake verifies its hash. For a direct network-free configure, run `xmake g --network=private` after exporting `XMAKE_GLOBALDIR` and before `xmake f`. Record the archive hash with the build evidence. [Wrapper forwarding](../../../tools/build.sh#L54)<!-- prefix: "SGLANG_CUTLA" --> · [Archive override](../../ops-sm100/xmake.lua#L12)<!-- prefix: "local archiv" -->

The [plugin code-size standard](../../../docs/development.md#plugin-code-size) applies to `model-qwen` and `model-qwen-decoder` individually, including their checks and build files.

### Historical architecture measurements

Production C/C++/CUDA grew from 67,153 physical lines at the baseline to 68,714 at the declaration-only cutover, then fell to 68,663 after prefill and dependency consolidation. Internal include directives changed from 704 to 757 to 743. Upward directives fell from 85 across 16 layer pairs to 74 across 14, then to 66 across the same 14 pairs. The last cut removed three backend-to-execution, three kernel-to-execution, and two cache-to-execution directives. Model and runtime server together went from 14 direct HTTP includes and 13 transitively reachable HTTP files to zero. [Baseline source](https://github.com/para1lel/sglang.cpp/tree/a5974ba4eb99bd8e8f890c2e7262a27dbc3aace1)

For this architecture comparison, count physical lines in `.c`, `.cc`, `.cpp`, `.cxx`, `.cu`, `.h`, `.hh`, `.hpp`, `.cuh`, `.inl`, and `.ipp` files under `apps/`, `src/`, and `include/sglang/`, excluding `include/sglang/testing/`. Count repeated and conditional literal includes. Resolve quoted paths beside the including file first, then resolve both forms under `include/`. Count targets among the measured files. A directive is upward when its source layer precedes its target. The layer order is utility, tokenizer, backend, media, kernels, cache, model, execution, runtime server, HTTP server, application.

Assign `runtime/` files to their named layer and `apps/server/` and `include/sglang/server/` to HTTP. Other `apps/` files are application. Under `src/` and `include/sglang/`, assign `json.*` and `utf8.*` to utility, `tokenizer/` to tokenizer, `media*`, `multimodal_prompt.*`, `vision*`, and `decoder_media.*` to media, and `checkpoint.*` to model. `text/`, `text_*`, `mxfp8_*`, `prefill_fp8*`, `decoder_cuda.*`, `decoder_sampling.*`, and `decoder_constraint_cuda.*` are kernels. The remaining `decoder*` files are execution.

The cutover and consolidation were measured on canonical Git trees `6a745945d81ecdd78102b5f0a6cd3bb9cf3a9fac` and `2e18e98c29ab0cc35c5de645fc625da9bc834caf`, respectively. The consolidated production trees are `6e4b41639ba24254a426d76103f92863592c0f40` for `apps/`, `37929c2c714603ab3694f100443eb72683241653` for `src/`, and `9d8f3e3b2498176820bbae8289a71cd88a7d3027` for `include/sglang/`.

<a id="p2-gqa-cache-contract"></a>
## CUDA operator contracts

K and V use four 256-channel E4M3 heads and one E8M0 scale per 32 contiguous channels. E4M3 weights use BF16 inverse scales per 128×128 block. [Checkpoint investigation](research/checkpoint.md)

Each 128-token page holds 131,072 payload bytes and 4,096 scale bytes per tensor. The device table maps logical pages to distinct physical pages. [Cache layout](../../ops-sm100/include/sglang/ops/sm100/gqa_records.h#L23)<!-- prefix: "struct Sglan" --> · [Page table](../../ops-sm100/include/sglang/ops/sm100/gqa_records.h#L41)<!-- prefix: "struct Sglan" -->

`gqa_geometry_valid` and `gqa_geometry_matches` are runtime predicates. For compile-time checks, use the fields of a `constexpr GqaGeometry` directly. Check geometry against the live cache with `gqa_geometry_matches` at runtime. [Geometry constants](../../ops-sm100/include/sglang/mxfp8_gqa.h#L17)<!-- prefix: "inline const" --> · [Runtime predicates](../../ops-sm100-attention/src/text/gqa/geometry.cpp#L10)<!-- prefix: "bool gqa_geo" -->

```cpp
constexpr auto geometry = sglang::gqa_rank_geometry;
static_assert(geometry.kv_heads == sglang::mxfp8_kv_heads / 2);
static_assert(geometry.query_heads == sglang::mxfp8_queries_per_kv_head * geometry.kv_heads);
```

Link `sglang_ops_sm100_client` and bind the operator capability before calling the client. Apply RoPE to Q and K. Append contiguous BF16 K and V `[tokens, 4, 256]`. Pass the ready prefix length and first query position to `mxfp8_gqa_attention`. BF16 Q and output are `[queries, 24, 256]`. Row `r` sees through `first_query_position + r` inclusive. Check launch status. Retain storage through stream completion. [Operator capability](../../ops-sm100/include/sglang/ops/sm100.h#L17)<!-- prefix: "#define SGLA" --> · [Library](../../ops-sm100/xmake.lua#L198)<!-- prefix: "target(\"sgla" --> · [Append](../../ops-sm100/include/sglang/mxfp8_gqa.h#L26)<!-- prefix: "cudaError_t " --> · [Attention](../../ops-sm100/include/sglang/mxfp8_gqa.h#L49)<!-- prefix: "cudaError_t " -->

For group maximum magnitude `amax`, clamp `ceil(log2(max(amax, 1e-30) / 448)) + 127` to `[0, 254]`. See the [scratch-free reader](../../ops-sm100-attention/docs/singleton-gqa-decode.md#scratch-free-ordered-attention) for direct attention. [Scale calculation](../../ops-sm100-attention/src/text/gqa/kv_append.cu#L14)<!-- prefix: "__device__ i" -->

Exact scoring reduces eight groups in FP32, sums in group order, and scales by `1/16`. Ordered replay uses token-ordered FMAs and divides in FP32 before BF16 rounding. [Score](../../ops-sm100-attention/src/mxfp8_gqa.cu#L72)<!-- prefix: "__device__ _" --> · [Replay](../../ops-sm100-attention/src/mxfp8_gqa.cu#L367)<!-- prefix: "__device__ v" -->

See [singleton and grouped split decode](../../ops-sm100-attention/docs/singleton-gqa-decode.md) for current routes, and [archived packed decode](../../ops-sm100-attention/docs/long-paged-decode.md#fused-packed-gqa) for the former K0 implementation.

### Ordered multirow GQA prefill

The [ordered prefill contract](../../ops-sm100-attention/docs/ordered-gqa-prefill.md) covers dispatch, tile selection, causal scoring, and FP64 recovery.

<a id="p2-gqa-verification"></a>
### GQA verification

```bash
bash tools/build.sh --build-dir build --mxfp8-check
```

Run from the repository root. Use the printed build directory and reserved B200 UUID.

```bash
export CUDA_VISIBLE_DEVICES="${GPU_UUID:?set the reserved B200 UUID}"
checker="${BUILD_WORK_DIR:?set the printed build directory}/build/bin/mxfp8-gqa-check"
"$checker"
```

Expect `compute_capability=10.0`, `MXFP8 GQA check passed`, and exit zero. The
[Flash checks](../../ops-sm100-attention/docs/flash-prefill.md#verification) cover automatic dispatch,
regular Flash, split graph nodes, and ordered replay. The [verifier](../../ops-sm100-attention/tests/mxfp8_gqa_check.cu#L614)<!-- prefix: "void run_che" --> covers append, attention, and page reuse with packed KV and BF16.

The [ordered decode check](../../ops-sm100-attention/tests/mxfp8_gqa_check.cu#L535)<!-- prefix: "void check_e" --> covers BF16 parity, tile and page boundaries, graph and eager execution, input preservation, and validation.

Check [exponents 0 and 255](../../ops-sm100-attention/tests/mxfp8_gqa_prefill_check.cu#L621)<!-- prefix: "void check_o" -->, [remaps and graphs](../../ops-sm100-attention/tests/mxfp8_gqa_check.cu#L813)<!-- prefix: "void check_o" -->, [chunk edges and tails](../../ops-sm100-attention/tests/mxfp8_gqa_prefill_check.cu#L621)<!-- prefix: "void check_o" -->, [rounding](../../ops-sm100-attention/tests/mxfp8_gqa_prefill_check.cu#L621)<!-- prefix: "void check_o" -->, and [masked-score recovery](../../ops-sm100-attention/tests/mxfp8_gqa_check.cu#L869)<!-- prefix: "void check_o" -->.

Use the [ordered prefill replay checks](../../ops-sm100-attention/docs/ordered-gqa-prefill.md#verification) for staged tails and overflow controls.

## Native text decoder

The [checkpoint loader](../include/sglang/checkpoint.h#L24)<!-- prefix: "class Checkp" --> validates text config before opening the tensor index and shards. Use `Checkpoint::text_model()` for validated model geometry. Metadata parsing preserves underflow to signed zero and overflow to signed infinity, including in ignored fields. Required values, shapes, and offsets are validated independently. The decoder validates tensor names, shapes, and dtypes before upload and keeps weights and mappings live through asynchronous use. [Metadata parser](../src/checkpoint.cpp#L98)<!-- prefix: "json::Object" --> · [Weight upload](../../model-qwen-decoder/src/runtime/model/decoder_weights.cpp#L104)<!-- prefix: "Decoder::Mod" -->

### Runtime path

The shared layer loop uses the model layout to select each layer's KV or GDN bank. Tile and row adapters supply buffers and operator dispatch. The outer paths own embedding, draft seeding, and scoring. [Layer mapping](../src/runtime/model/qwen_text_model.cpp#L17)<!-- prefix: "QwenTextMode" --> · [Execution bank selection](../../model-qwen-decoder/src/decoder_prefill.cpp#L35)<!-- prefix: "const auto r" --> · [Tile adapter](../../model-qwen-decoder/src/decoder_prefill.cpp#L417)<!-- prefix: "model.backen" --> · [Row adapter](../../model-qwen-decoder/src/decoder_forward.cpp#L76)<!-- prefix: "void Decoder" -->

Serial K0 reuses its stream and grows storage on demand. Prefill rebuilds [MXFP8 pages](#p2-gqa-cache-contract) with an identity page table. Reset clears BF16 convolution history and FP32 recurrent state across the GDN layers. The final prompt row supplies the initial logits. Overlapping calls use private eager storage. [Generation loop](../../model-qwen-decoder/src/decoder.cpp#L649)<!-- prefix: "void Decoder" --> · [State reset](../../model-qwen-decoder/src/runtime/model/qwen_request.cpp#L451)<!-- prefix: "void Request" -->

Use the feature contracts for dispatch and numerical details.

| Path | Contract |
| --- | --- |
| Text prefill | [Serial tiles](../../api-protocols/docs/text-serving.md#serial-prefill), [batch tiles and workspace](../../execution-cuda/docs/native-prefill-workspace.md), [FP8 projections and activation rounding](../../ops-sm100/docs/fp8-prefill-projections.md), [GDN recurrence](../../ops-sm100/docs/gdn-prefill.md), and [GQA dispatch](../../ops-sm100-attention/docs/flash-prefill.md#runtime-path) |
| Decode | [Singleton GQA and exact/direct fallback](../../ops-sm100-attention/docs/singleton-gqa-decode.md), [batch and graph selection](../../generation-scheduler/docs/batch-graphs.md#runtime-path), and [GDN state updates](../../ops-sm100/docs/gdn-decode.md) |
| Speculation and reuse | [MTP seeding, verification, and rollback](mtp.md#runtime-path) and [prefix restoration](../../sequence-cache/docs/prefix-cache.md#checkpoint-compatibility-and-resume) |
| Media and scoring | [Multimodal decoder](../../model-qwen-decoder/docs/multimodal-decoder.md) and [pointwise scoring](../../api-protocols/docs/serving/pointwise-score.md) |

### Constraints and failure behavior

Use the [generator contract](../../api-protocols/docs/native-generate.md) for token validation, budgets, sampling, stops, and exit status. The checkpoint has 248,320 vocabulary IDs and a 262,144-token context.

The decoder retains CUDA resources and transfer buffers while completion is uncertain. Model and request setup retry cleanup on the same device. Persistent errors block setup. Terminal errors and ambiguous frees quarantine resources until exit. [Deferred cleanup](../../execution-cuda/src/cuda_resources.cpp#L143)<!-- prefix: "static void " --> · [Destructor diagnostics](../../execution-cuda/src/cuda_resources.cpp#L638)<!-- prefix: "Allocations:" -->

Workspace sizing, row-wise fallback, and pool retention are documented with the prefill allocation contract. [Prefill workspace](../../execution-cuda/docs/native-prefill-workspace.md#constraints-and-failure-behavior)

Use `--top-logits N` for raw scores sorted by descending score then ascending ID. [Logit output](../../model-qwen-decoder/apps/generate_model.cpp#L275)<!-- prefix: "void write_r" -->

### Verification

Compare layer outputs and state on model shapes with frozen independent inputs and precision-aware tolerances. Require exact tensor names, shapes, dtypes, scales, and packed bytes. Run the [checkpoint metadata checks](../../model-qwen-decoder/tests/decoder/README.md#checkpoint-metadata).

Use the [operator qualification procedure](performance.md#operator-qualification) when changing arithmetic or dispatch.

Use the [P2 verifier](#p2-gqa-verification) for MXFP8 encoding, causal attention, and page reuse. Check KV positions and ownership through append and decode. Check BF16 convolution history and FP32 recurrent state. Compare supported cache restores and continuations with fresh native execution under the same precision policy. [Independent GDN check](../../ops-sm100/tests/decoder/gdn_check.cu#L210)<!-- prefix: "void verify_" -->

Build the [host generator](../../../README.md#build-on-the-project-host). Set `SGLANG_GENERATE` to its path and `GPU_UUID` to the reserved B200 UUID. CUDA exposes it as ordinal 0. The default checkpoint is `/data0/shared/Qwen3.8-27B-FP8`. [Generator build](../../../tools/build-probe.sh#L122)<!-- prefix: "\"$xmake\" bui" -->

```bash
CUDA_VISIBLE_DEVICES="${GPU_UUID:?set the reserved B200 UUID}" \
    "${SGLANG_GENERATE:?set the printed generator path}" \
    --device 0 --prompt-ids 760,6511,314,9338,369 --max-new-tokens 8 --repeats 2 --mtp-steps 0
```

Check the prompt echo, eight in-range IDs, and `length`. Require identical IDs and finish reasons across runs. At budget one, set `--stop-token` to the first native ID. Require one ID and `stop`. At zero budget, require no IDs and `length`. Check reset by repeating the prompt after another request on the same decoder.

Check BF16 argmax and lowest-ID tie breaking. Compare logits with independent calculations. Use `--top-logits 248320` to check vocabulary shape and ranking on a short request. [Request ranking check](../../model-qwen-decoder/tests/decoder/request_check.cpp#L187)<!-- prefix: "void check_r" -->

For cross-engine diagnostics, compare frozen inputs and logits on identical token histories. Treat ID drift under different KV or projection precision as diagnostic. [Cross-engine verifier](../tests/decoder/run_native.py#L165)<!-- prefix: "def validate" --> · [Precision controls](performance.md#gqa-cache-comparison)

### Chunked prefill verification

Run the [prefill checks](../../generation-scheduler/tests/prefill/README.md). Compare exact scoring and cache storage with their frozen oracles. Check 511-token prompts, chunk boundaries, mixed steps, reset, and slot reuse. Use the [Tensor Core verification criteria](performance.md#fp8-tensor-core-prefill) for eligible B200 text.

## Native streaming server

Use `--max-active` for the 1–32 HTTP lane limit and `--max-num-batched-tokens` for the 1–32,768 aggregate step budget. `--gpu-memory-utilization` sets the arena’s startup HBM fraction and defaults to `0.88`. `--prefix-gqa-pages` and `--prefix-gdn-slots` default to [automatic sizing](../../sequence-cache/docs/prefix-cache.md#runtime-path). Verify lane and token caps at `/health`, configuration at `/server_info`, and pool capacity at `/metrics`. [HTTP application](../../api-protocols/docs/http-server.md) · [Server information](../../api-protocols/docs/native-model-info.md#server-information)

The protocol application binds the Qwen profile and generation scheduler at startup. The scheduler worker owns the batch session and waits for the first cache snapshot before accepting work. On shutdown it closes the queue and wakes the worker before joining. [Application bindings](../../api-protocols/src/protocol.cpp#L368)<!-- prefix: "Server(Argum" --> · [Startup handshake](../../generation-scheduler/src/batch_service.cpp#L50)<!-- prefix: "void BatchSe" -->

The scheduler uses the session for admission, cancellation, and whole batch steps. The [batch planner](../../generation-scheduler/docs/batch-graphs.md#runtime-path) allocates rows. Operator dispatch runs within each planned step. Lanes share device weights and own request KV, GDN state, and output. The [resident-memory limit](../../generation-scheduler/docs/batch-graphs.md#resident-memory-admission) applies separately from row and lane limits. [Scheduler loop](../../generation-scheduler/src/batch_service.cpp#L375)<!-- prefix: "void BatchSe" -->

Validate immutable request shape once at the external adapter that owns the schema. Keep checks that depend on current lane availability or memory in the admission owner under its existing synchronization. Preserve the order of observable errors and state changes.

Call `BatchSession` operations on the worker thread that owns the session. `admit()` returns the number of prompt positions restored. After an admission exception, the scheduler checks `available()` to see whether the session can continue. If it can, the scheduler ends the affected request. Otherwise, the scheduler rethrows the exception. [Worker session](../../generation-scheduler/tests/fixtures/single_device_batch_executor.cpp#L76)<!-- prefix: "void SingleD" --> · [Admission and failure](../../generation-scheduler/src/batch_service_cache.cpp#L112)<!-- prefix: "bool BatchSe" -->

Use the serving contracts for [native generation](../../api-protocols/docs/native-generate.md), [text](../../api-protocols/docs/text-serving.md), [chat](../../api-protocols/docs/chat-serving.md), [benchmark token-ID streams](../../api-protocols/docs/text-serving.md#token-id-streaming-alias), and [launch migration](../../api-protocols/docs/native-model-info.md#migrate-old-launch-commands).

### Streaming verification

Run the [CPU transport checks](../../api-protocols/docs/http-server.md#verification) and [admission checks](../../generation-scheduler/docs/batch-graphs.md#verification). Use the locked Pixi environment, a Release server, the pinned checkpoint, `nsys` on `PATH`, the reserved B200 UUID, and a fresh evidence directory.

```bash
CUDA_VISIBLE_DEVICES="${GPU_UUID:?set the reserved B200 UUID}" \
    python -B packages/generation-scheduler/tests/batch/run_native.py --binary build/bin/sglang-server \
    --checkpoint /data0/shared/Qwen3.8-27B-FP8 --evidence artifacts/native-batch-check
```

Require `"result": "passed"` in `status.json`. Check widths one, two, and four, eligible singleton graph launches, mixed stops, KV transitions, queueing, reset, and zero retired request bytes. Keep `identity.json` and raw evidence. [Live batch regression](../../generation-scheduler/tests/batch/run_native.py#L1)<!-- prefix: "\"\"\"Opt-in li" -->

After the runner exits, start a separate server on the same reserved B200 using the same Release binary and checkpoint. Use a free loopback port and `--max-active 1` to exercise single-slot queueing and disconnect recovery.

```bash
CUDA_VISIBLE_DEVICES="${GPU_UUID:?set the reserved B200 UUID}" \
    build/bin/sglang-server --checkpoint /data0/shared/Qwen3.8-27B-FP8 \
    --mtp-steps 0 --port 17384 --max-active 1
```

Once the server is listening, run `python -B packages/api-protocols/tests/test_native_streaming.py --port 17384` from another shell at the repository root, using the same port. Check zero budget, half-close, zero temperature forms, strict JSON, queueing, and disconnect recovery. Stop the dedicated server when the smoke ends. [Streaming smoke](../../api-protocols/tests/test_native_streaming.py#L1)<!-- prefix: "\"\"\"Loopback " -->

Use the batch runbook for graph and eager parity at widths one through four and for wide K0 serving at capacities 16 and 32. [Batch checks](../../generation-scheduler/tests/batch/README.md) · [Wide K0 serving](../../generation-scheduler/tests/batch/README.md#wide-k0-serving)

## Runtime and state ownership

Share one execution path across supported features and batch sizes. Specialize by shape and resource limits at the operator boundary. Keep fixture IDs and scenario names out of dispatch.

Verify [prefix checkpoints](../../sequence-cache/docs/prefix-cache.md#verification), [MTP state](mtp.md#verification), and stream completion before storage reuse.

## Development workflow

Start with source and checkpoint identity and an [isolated Release build](../../../docs/isolated-builds.md). Run the applicable [GQA](#gqa-verification), [decoder](#verification), [chunked prefill](#chunked-prefill-verification), [MTP](mtp.md#verification), and [streaming checks](#streaming-verification) before measuring end to end. Keep raw evidence in ignored `artifacts/` and accepted procedures in maintained documentation.

Profile separately from formal measurement. Match the pinned vLLM dispatch by shape, visible length, precision, and fusion boundary for operator comparisons. Record reference source and revision. Validate changes at the operator and execution-step boundaries before comparing end-to-end performance. [AgentX performance standard](../../../docs/performance.md#agentx-performance-standard)

See the pinned decoder notes for additional operator details and diagnostic inputs. [Decoder notes](https://github.com/para1lel/sglang.cpp/blob/4dd8c887c278c67744ed80e7feb2a825a92197a2/docs/development.md#native-text-decoder)

### Historical handoff proof

To replay the historical handoff proof, use a disposable clone and follow the original README's pinned Python and toolchain setup at this revision. Write the JSONL outside the checkout. [Original setup and proof](https://github.com/para1lel/sglang.cpp/blob/569818d31ee2d54b21dc41e8381e99b81762c97f/README.md#L42-L63)

```bash
git switch --detach 569818d31ee2d54b21dc41e8381e99b81762c97f
git config --local core.hooksPath .githooks
python -B tests/prove_handoff.py --revision 569818d31ee2d54b21dc41e8381e99b81762c97f > /outside/checkout/handoff.jsonl
```
