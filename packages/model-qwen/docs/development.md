# Qwen development guide

Qwen3.8-27B-FP8 serves on one or two NVIDIA B200s. Use the [checkpoint identity](research/checkpoint.md), [TP2 serving contract](../../parallel-runtime/docs/serving/tp2.md), and shared [development guide](../../../docs/development.md).

<a id="scope-at-adoption"></a>
## Current architecture and scope

The CUDA backend accepts `sm_100`. The exact name `NVIDIA B200` enables B200 operators. [Device resolution](../../model-qwen-decoder/src/runtime/backend/cuda_backend_policy.cpp#L13)<!-- prefix: "CudaBackendP" -->

| Part | Responsibility | Source |
| --- | --- | --- |
| Model | Define checkpoint geometry, tokenizer, chat parsing and tool constraints. | [Geometry](../include/sglang/runtime/model/qwen_text_model.h#L7)<!-- prefix: "struct QwenT" --> · [Profile](../src/plugin/model_state.cpp#L65)<!-- prefix: "SglangModelP" --> |
| Execution | Resolve device capabilities and operator eligibility. CUDA owns streams, allocation, graphs and cleanup. | [Backend](../../model-qwen-decoder/include/sglang/runtime/backend/cuda_backend_policy.h#L22)<!-- prefix: "struct CudaB" --> · [Dispatch](../../model-qwen-decoder/include/sglang/runtime/execution/decoder_execution_policy.h#L7)<!-- prefix: "struct Decod" --> |
| Serving | Protocols own the wire. Scheduler owns admission and publication. Executor owns the worker session and reports topology. | [Executor](../../generation-scheduler/include/sglang/runtime/server/batch_executor.h#L10)<!-- prefix: "class BatchE" --> · [Session](../../generation-scheduler/include/sglang/runtime/server/batch_session.h#L11)<!-- prefix: "class BatchS" --> |
| Prefix cache | Account for request residency and manage separate GQA and GDN pools. | [Prefix cache](../../sequence-cache/docs/prefix-cache.md) · [Request memory](../../sequence-cache/docs/serving/request-memory.md) |

Use [isolated XMake builds](../../../docs/isolated-builds.md) with the default Pixi environment, host driver and user CUDA 13.4 compatibility libraries. Managed versions are GCC 15.3.0, CUDA NVCC/NVRTC 13.4.92 and lint Clang 23.1.5. Use `-std=c++23` for standalone host compilation and `--std=c++23` for NVCC/NVRTC. Keep native CUDA operators in the project. Tests can use PyTorch as a reference. Record dependency license, version and execution path. Apply the [plugin code-size limit](../../../docs/development.md#plugin-code-size) separately to `model-qwen` and `model-qwen-decoder`. Record verified failures in [Qwen lessons](lessons.md). [XMake dialect](../../../xmake.lua#L3)<!-- prefix: "set_language" -->

Tokenizer, cache, chat and media identities use SHA-256 through OpenSSL 3.6.5. Pixi pins Apache-2.0 conda-forge `openssl-3.6.5-h781a0a9_0`. OpenSSL selects the CPU path with generic fallback. The native library reuses one EVP context per thread until exit. XMake propagates `libcrypto`. Standalone system builds need OpenSSL ≥3 and `-lcrypto`. [Digest](../src/tokenizer/digest.cpp#L25)<!-- prefix: "Sha256Digest" --> · [Package lock](../../../benchmarks/agentx/pixi.lock#L384)<!-- prefix: "- conda: htt" --> · [Bundled libraries](../../api-protocols/docs/text-serving.md#run-with-bundled-libraries)

### CUDA build dependency

CUTLASS/CuTe v4.9.0dev headers support SM100 prefill projection, including TP2 rank-local MLP down. Commit `f8acf1aa78f96ff2f1ba7662fe495e5535c461bf`, archive SHA-256 `773d01d7a901646dd9efff90c6bff183399e7330eefb03684ef0c7a984cb42f2`. [Pin](../../../core/cutlass.lua#L10)<!-- prefix: "add_versions" --> · [SM100 binding](../../ops-sm100/xmake.lua#L53)<!-- prefix: "add_packages" -->

The wrapper verifies `$SGLANG_HOST_ROOT/cache/cutlass/<sha256>/cutlass-4.9.0dev.tar.gz`. Run the default build to fill or repair the cache. `bash tools/build.sh --offline` requires installed tools and a verified archive. Set `SGLANG_CUTLASS_ARCHIVE` to an absolute archive path to override it. For direct offline configure, export `XMAKE_GLOBALDIR` and run `xmake g --network=private` before `xmake f`. Record the archive hash. [Cache](../../../tools/build-probe.sh#L39)<!-- prefix: "cached_cutla" --> · [Override](../../../core/cutlass.lua#L3)<!-- prefix: "local archiv" -->

<a id="p2-gqa-cache-contract"></a>
## CUDA operator contracts

K/V have four 256-channel E4M3 heads and one E8M0 scale per 32 channels. Each 128-token page holds 131,072 payload bytes and 4,096 scale bytes per tensor. The device table maps distinct physical pages. Weights use BF16 inverse scales per 128×128 block. Clamp `ceil(log2(max(amax, 1e-30) / 448)) + 127` to `[0, 254]`. Exact scoring sums eight FP32 groups in order and scales by `1/16`. Ordered replay uses token-ordered FMAs and FP32 division before BF16 rounding. [Layout](../../ops-sm100/include/sglang/ops/sm100/gqa_records.h#L23)<!-- prefix: "struct Sglan" --> · [Scale](../../ops-sm100-attention/src/text/gqa/kv_append.cu#L14)<!-- prefix: "__device__ i" --> · [Replay](../../ops-sm100-attention/src/mxfp8_gqa.cu#L367)<!-- prefix: "__device__ v" -->

Link `sglang_ops_sm100_client` and bind its capability. Apply RoPE to Q/K. Append contiguous BF16 K/V `[tokens, 4, 256]`. Call `mxfp8_gqa_attention` with BF16 Q and output `[queries, 24, 256]`, the ready prefix and first query position. Row `r` sees through `first_query_position + r`. Check launch status and keep storage through stream completion. Use `gqa_geometry_matches` against the live cache and `constexpr GqaGeometry` fields for compile-time assertions. [Append](../../ops-sm100/include/sglang/mxfp8_gqa.h#L26)<!-- prefix: "cudaError_t " --> · [Attention](../../ops-sm100/include/sglang/mxfp8_gqa.h#L49)<!-- prefix: "cudaError_t " --> · [Geometry](../../ops-sm100-attention/src/text/gqa/geometry.cpp#L10)<!-- prefix: "bool gqa_geo" -->

### Ordered multirow GQA prefill

Use [ordered prefill](../../ops-sm100-attention/docs/ordered-gqa-prefill.md) for dispatch, tiles, causality and FP64 recovery. See [decode readers](../../ops-sm100-attention/docs/singleton-gqa-decode.md) and [archived K0 packed decode](../../ops-sm100-attention/docs/long-paged-decode.md#fused-packed-gqa).

<a id="p2-gqa-verification"></a>
### GQA verification

Build from the root and set `BUILD_WORK_DIR` from the printed path. Reserve a B200 and set `GPU_UUID`.

```bash
bash tools/build.sh --build-dir build --mxfp8-check
CUDA_VISIBLE_DEVICES="${GPU_UUID:?set the reserved B200 UUID}" \
  "${BUILD_WORK_DIR:?set the printed build directory}/build/bin/mxfp8-gqa-check"
```

Require `compute_capability=10.0`, `MXFP8 GQA check passed` and exit zero. Check packed KV, exponents 0/255, remaps, page reuse, tails, rounding, graphs, input preservation and masked-score recovery. [Flash checks](../../ops-sm100-attention/docs/flash-prefill.md#verification) · [Ordered replay](../../ops-sm100-attention/docs/ordered-gqa-prefill.md#verification) · [Decode parity](../../ops-sm100-attention/tests/mxfp8_gqa_check.cu#L535)<!-- prefix: "void check_e" -->

## Native text decoder

`Checkpoint::text_model()` validates text configuration before reopening index and shards. Metadata preserves signed zero on underflow and signed infinity on overflow, including ignored fields. The loader validates required values, shapes, offsets, weight names and dtypes. [Checkpoint](../include/sglang/checkpoint.h#L24)<!-- prefix: "class Checkp" --> · [Upload](../../model-qwen-decoder/src/runtime/model/decoder_weights.cpp#L104)<!-- prefix: "Decoder::Mod" -->

### Runtime path

The layer loop selects KV or GDN banks. Row and tile adapters supply buffers and dispatch. Outer paths embed, seed drafts and score. Serial K0 reuses its stream and grows storage on demand. Prefill builds identity-mapped KV pages, clears BF16 GDN history and FP32 recurrence, and scores the last prompt row. Concurrent calls use private eager storage. [Layer mapping](../src/runtime/model/qwen_text_model.cpp#L17)<!-- prefix: "QwenTextMode" --> · [Reset](../../model-qwen-decoder/src/runtime/model/qwen_request.cpp#L448)<!-- prefix: "void Request" -->

Use [prefill workspace](../../execution-cuda/docs/native-prefill-workspace.md), [FP8 projections](../../ops-sm100/docs/fp8-prefill-projections.md), [GDN](../../ops-sm100/docs/gdn-prefill.md), [MTP](mtp.md), [restore](../../sequence-cache/docs/prefix-cache.md#checkpoint-compatibility-and-resume), [media](../../model-qwen-decoder/docs/multimodal-decoder.md) and [pointwise scoring](../../api-protocols/docs/serving/pointwise-score.md) for feature dispatch.

### Constraints and failure behavior

The checkpoint supports 248,320 IDs and 262,144 positions. `--top-logits N` sorts raw scores descending with ascending ID ties. Use the [generator contract](../../api-protocols/docs/native-generate.md) for budgets and finishes. Completion uncertainty retains CUDA resources and transfer buffers. Setup retries cleanup on the same device. Persistent errors block setup. Terminal errors and ambiguous frees quarantine resources until exit. [Deferred cleanup](../../execution-cuda/src/cuda_resources.cpp#L92)<!-- prefix: "static void " -->

### Verification

Run [checkpoint metadata](../../model-qwen-decoder/tests/decoder/README.md#checkpoint-metadata) and [operator qualification](performance.md#operator-qualification). Match tensor names, shapes, dtypes, scales and packed bytes. Compare independent layer results, KV positions, BF16 history and FP32 state. Match restored continuation against fresh native execution with the same precision. [GDN check](../../ops-sm100/tests/decoder/gdn_check.cu#L210)<!-- prefix: "void verify_" -->

Build the [host generator](../../../README.md#build-on-the-project-host), set `SGLANG_GENERATE`, and expose a reserved B200 as device zero. Default checkpoint is `/data0/shared/Qwen3.8-27B-FP8`.

```bash
CUDA_VISIBLE_DEVICES="${GPU_UUID:?set the reserved B200 UUID}" \
  "${SGLANG_GENERATE:?set the printed generator path}" \
  --device 0 --prompt-ids 760,6511,314,9338,369 --max-new-tokens 8 --repeats 2 --mtp-steps 0
```

Require prompt echo, eight identical in-range IDs and `length` on both runs. At budget one, use the first ID as `--stop-token` and require one ID and `stop`. At zero require no IDs and `length`. Check reuse after another request. Compare BF16 argmax and lowest-ID ties with independent logits and check full ranking with `--top-logits 248320`. [Cross-engine controls](performance.md#gqa-cache-comparison)

### Chunked prefill verification

Run the [prefill fixtures](../../generation-scheduler/tests/prefill/README.md) on 511-token prompts, chunk boundaries, mixed steps, reset and slot reuse. Compare exact scores and cache bytes with frozen oracles. Apply [Tensor Core criteria](performance.md#fp8-tensor-core-prefill).

## Native streaming server

`--max-active` allows 1–32 lanes and `--max-num-batched-tokens` allows 1–32,768 rows. `--gpu-memory-utilization` defaults to `0.92`. Prefix pages and slots use [automatic sizing](../../sequence-cache/docs/prefix-cache.md#runtime-path). Inspect `/health`, `/server_info` and `/metrics` for caps, configuration and pool capacity. Resident memory is [independently limited](../../generation-scheduler/docs/batch-graphs.md#resident-memory-admission).

Startup waits for the worker's first cache snapshot. Shutdown closes the queue and wakes the worker before joining. Only the worker calls `BatchSession`. `admit()` returns restored positions. After an admission exception, `available()` decides whether to end the request or propagate. Validate immutable request shape at the schema adapter and live capacity under admission synchronization. [Worker startup](../../generation-scheduler/src/batch_service.cpp#L34)<!-- prefix: "void BatchSe" --> · [Admission](../../generation-scheduler/src/batch_service_cache.cpp#L64)<!-- prefix: "bool BatchSe" --> · [Serving API](../../api-protocols/docs/http-server.md)

### Streaming verification

Run [CPU transport checks](../../api-protocols/docs/http-server.md#verification). Use default Pixi, Release server, pinned checkpoint, `nsys` and a reserved B200. Use a fresh evidence path.

```bash
CUDA_VISIBLE_DEVICES="${GPU_UUID:?set the reserved B200 UUID}" \
  python -B packages/generation-scheduler/tests/batch/run_native.py --binary build/bin/sglang-server \
  --checkpoint /data0/shared/Qwen3.8-27B-FP8 --evidence artifacts/native-batch-check
CUDA_VISIBLE_DEVICES="$GPU_UUID" \
  build/bin/sglang-server --checkpoint /data0/shared/Qwen3.8-27B-FP8 \
  --mtp-steps 0 --port 17384 --max-active 1
```

Require `"result": "passed"` in `status.json` and retain `identity.json`. Check widths 1/2/4, replay, stops, KV transitions, queueing, reset and zero retired bytes. Start the second command after the runner exits. From another shell run `python -B packages/api-protocols/tests/test_native_streaming.py --port 17384`. Check zero budget, half-close, zero temperature, strict JSON, queueing and disconnect recovery. Stop the dedicated server after the smoke. [Wide K0 at 16/32](../../generation-scheduler/tests/batch/README.md#wide-k0-serving)

## Development workflow

Record source, checkpoint and build identity. Share execution across feature combinations and specialize by shape and resource limits at the operator boundary. Run applicable checks above and [MTP](mtp.md#verification) before measuring. Match vLLM shape, visible length, precision and fusion boundary. Separate profiling and formal [AgentX evaluation](../../../docs/performance.md#agentx-performance-standard). Keep evidence in `artifacts/`. [Architecture baselines](https://github.com/para1lel/sglang.cpp/blob/667633240f097f63823274c735dfcec8f2d21799/packages/model-qwen/docs/development.md#historical-architecture-measurements) · [Pinned decoder notes](https://github.com/para1lel/sglang.cpp/blob/4dd8c887c278c67744ed80e7feb2a825a92197a2/docs/development.md#native-text-decoder) · [Historical handoff](https://github.com/para1lel/sglang.cpp/blob/667633240f097f63823274c735dfcec8f2d21799/packages/model-qwen/docs/development.md#historical-handoff-proof)

### Historical handoff proof

In a disposable clone, follow the pinned setup and write the JSONL outside the checkout. [Pinned setup](https://github.com/para1lel/sglang.cpp/blob/569818d31ee2d54b21dc41e8381e99b81762c97f/README.md#L42-L63)

```bash
git switch --detach 569818d31ee2d54b21dc41e8381e99b81762c97f
git config --local core.hooksPath .githooks
python -B tests/prove_handoff.py --revision 569818d31ee2d54b21dc41e8381e99b81762c97f > /outside/checkout/handoff.jsonl
```
