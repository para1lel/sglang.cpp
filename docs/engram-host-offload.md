# DeepSeek-V4.1-Flash Engram Host Offload Plan

## Current amendments

These amendments take precedence. Stage 3 accepts driver-selected pages including 4 KiB (`huge_pages=false`). Scope includes `kvcache-lmcache` for [tiered storage](plugins.md#deepseek-external-kv-storage) and `inference-engine`, `serving-http`, AgentX and tests for [llm-d routing](deepseek-v41-agentx.md#native-dep4-gateway). Record minor external GPU activity and continue. The user authorized formal replay after two 1,200 s tiered screens reusing the archived disabled control. Parity remained mandatory.

**[Stage 5 parity failed](deepseek-v41-agentx.md#formal-dep4-result).** Valid submission `bbbb555a28` trailed sealed baseline `082c5b54`.

## All remaining sections are historical

Status: planned implementation contract (not yet implemented or executed).
Owner: DeepSeek-V4.1-Flash (`ops-deepseek-v41`, `model-deepseek-v41`, minimal `serving-http` telemetry).

## Goal and branch workflow

Implement host-memory offload for DeepSeek-V4.1-Flash Engram tables, enabled by default across all 4-GPU modes (`DEP4`, `TP4`, `TEP4`), with zero regression on formal AgentX `DEP4 · c=128` qualification.

1. Create a feature branch from `main` (for example `feat/deepseek-v41-engram-host-offload`) and open a Draft PR to `main` early.
2. Commit each independently verified milestone using Conventional Commits and push after every commit.
3. Keep `kvcache-lmcache` product defaults unchanged (default-on), **pass `--lmcache-disable` for all routine iteration, unit/accuracy checks, and short screens**, and **enable LMCache only for the final 3,600 s full qualification**.

### Memory math and expected impact

DeepSeek-V4.1-Flash has two Engram tables (`layers.1.engram.embed.weight` with `384,006,168` rows in `model-00047-of-00048.safetensors`; `layers.14.engram.embed.weight` with `384,016,682` rows in `model-00048-of-00048.safetensors`). Each row stores `256 B` E4M3 values plus `8 B` UE8M0 scales (`264 B/row`), totaling `202,758,032,400 B` (`188.83 GiB`).

Because `sglang.cpp` runs all four B200s in one process, one shared host copy (`188.83 GiB` on the GPUs' local NUMA node, out of `1.0 TiB/node` host RAM) replaces four `47.21 GiB` HBM shards. At `227,840 B` per 256-token page, freeing `47.21 GiB/GPU` increases auto-`0.92` DEP4 KV capacity from `~112,920` to `~335,000+` pages/rank (`~85.8M` tokens/rank; well below `SGLANG_MODEL_DEP_MAX_PAGES_V2 = 1,048,576`). Keep `wkv.weight`, `q_weight`, and `k_weight` in HBM.

## Plugin scope and hard boundaries

| Component | Modify? | Exact scope and constraints |
| --- | --- | --- |
| `core/` & `core/include/sglang/abi/*.h` | No | Zero public C11 ABI changes. |
| `packages/runtime-cuda` | No | Keep GPU arena/collectives untouched; `model-deepseek-v41` already links `cudart` and `cuda`. |
| `packages/tokenizer-codec` | No | Existing token map path is unchanged. |
| `packages/ops-qwen`, `packages/model-qwen` | No | Unaffected; run Qwen offline build once as regression check. |
| `packages/kvcache-lmcache` | No | Keep default-on product behavior and `tests/test_kvcache_lmcache.py` intact. |
| `packages/inference-engine` | No | `dep_page_cache.cpp` already supports up to `1,048,576` pages/rank. |
| `packages/ops-deepseek-v41` | Yes | Add `src/ops/engram_host.cu`, append private ABI entry in `include/sglang/ops_deepseek_v41/abi.h`, register in `src/plugin.cpp`. |
| `packages/model-deepseek-v41` | Yes | Add host VMM allocator (`detail/engram_host.h`, `src/engram/host_table.cpp`), update checkpoint loader, async prefetch + CUDA graph overlap, CLI flags, backend JSON. |
| `packages/serving-http` | Yes (minimal) | Pass optional `engram_offload` JSON from `query_json("backend")` into `GET /server_info` without model macros. |
| `benchmarks/agentx/serve-deepseek-v41.sh` | Yes (small) | Allow forwarding `--lmcache-disable` and Engram offload flags in `parse_native_args`. |
| `tests/`, `docs/`, `README.md` | Yes | Add Engram host offload unit/parity tests; update `docs/architecture.md`, `docs/deepseek-v41-agentx.md`, `README.md` after final qualification. |

### Pre-commit mechanical constraints

- `packages/ops-deepseek-v41/src/mhc_prenorm.cu` is `999/1000` lines and `packages/model-deepseek-v41/src/session.cpp` is `1000/1000` lines. Put new code in new files (`src/ops/engram_host.cu`, `src/engram/host_table.cpp`) instead of appending there.
- Enforce zero comments in touched code files, `<= 1,000` lines/file, `<= 100` lines/function, `<= 100` chars/line, declaration-only headers under `include/`, `<= 30,000` LOC/plugin, zero `STB_GNU_UNIQUE`, and zero `atexit`/`__cxa_thread_atexit`.

## Detailed implementation design

### 1. `ops-deepseek-v41`: packed host gather kernel

1. **Private ABI (`include/sglang/ops_deepseek_v41/abi.h`)**:
   - Add POD struct `SglangOpsDeepSeekEngramHostTableV1` (`const void* packed_rows; uint32_t total_rows; uint32_t row_stride_bytes;`).
   - Append `engram_gather_host` to the end of `SglangOpsDeepSeekSamplingEngramV1`:
     `cudaError_t (*engram_gather_host)(const int32_t* h, const uint32_t* tm, SglangOpsDeepSeekEngramHashLayoutV1 l, SglangOpsDeepSeekEngramHostTableV1 table, void* out, int32_t rows, int32_t max_ctas, cudaStream_t s);`
   - Declare in `detail/kernels.h`, register in `src/plugin.cpp`, and expose via `packages/model-deepseek-v41/src/ops_client.cpp` and `include/sglang/ops/deepseek_v41.h`.
2. **Kernel (`packages/ops-deepseek-v41/src/ops/engram_host.cu`)**:
   - Use interleaved `264 B` packed rows (`struct alignas(8) { uint64_t values[32]; uint64_t scales; };`), eliminating split values/scales reads so every lookup hits one 2 MiB TLB entry and adjacent 64 B cache lines with zero extra RAM.
   - Hash `hist[row * 4 + 0..3]` via `tmap` and `EngramHashLayout` into unsharded `id in [0, table.total_rows)` (no `shard_end` or `owner` routing).
   - Use a persistent warp-strided grid (`8` warps/CTA = `256` threads; `grid = min(ceil(rows * 24 / 8), max_ctas)`).
   - Use standard L2-cached global loads so Zipfian hot n-grams hit B200 L2 cache instead of traversing PCIe.
   - Keep FP8 E4M3 x UE8M0 -> BF16 dequantization arithmetic bitwise identical to `engram_gather_p2p` in `mhc_prenorm.cu`.
   - Use `max_ctas = 24` (tunable in `[16, 48]`) for overlapped background prefetch to avoid starving Layer 0..13 SMs; use `max_ctas = 148` for inline calls.

### 2. `model-deepseek-v41`: host VMM allocator and checkpoint loading

1. **Host allocator (`detail/engram_host.h`, `src/engram/host_table.cpp`)**:
   - Allocate one shared host table per Engram layer (`~94.42 GiB` x 2), owned by `Checkpoint` via `std::shared_ptr`.
   - **Primary path (`cumem_host_numa`)**: query `CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID` on `devs[0]`. Allocate in `2 GiB` chunks aligned to `cuMemGetAllocationGranularity(CU_MEM_ALLOC_GRANULARITY_MINIMUM)` using `cuMemCreate` with `CU_MEM_ALLOCATION_TYPE_PINNED` and `CU_MEM_LOCATION_TYPE_HOST_NUMA` (2 MiB GPU hugepages, zero `/dev/shm` or IPC overhead). Reserve one contiguous VA with `cuMemAddressReserve`, map chunks with `cuMemMap`, and call `cuMemSetAccess(PROT_READWRITE)` for host NUMA plus all four `CU_MEM_LOCATION_TYPE_DEVICE` devices. Before each chunk, verify `/proc/meminfo` `MemAvailable` keeps `>= 32 GiB` reserve to prevent OOM kills.
   - **Fallback path (`mmap_thp_pinned`)**: if `cumem_host_numa` fails (e.g., `numa_id < 0` or driver error), allocate via `mmap(MAP_PRIVATE | MAP_ANONYMOUS)` + `madvise(MADV_HUGEPAGE)` + parallel prefault + `cudaHostRegister(..., cudaHostRegisterMapped)` + best-effort `madvise(MADV_COLLAPSE)`.
   - Clean RAII destructor releases all mappings/handles without `atexit`.
2. **Checkpoint loader (`src/checkpoint.cpp`, `include/.../core.h`)**:
   - Pass `bool engram_host_offload` into `Checkpoint` (default `true`).
   - When `true`, skip HBM slab planning/upload for `layers.{1,14}.engram.embed.weight` and `.scale`; pack rows (`256 B` values + `8 B` scales -> `264 B`) directly from the mmapped shard into the shared host table using a bounded parallel thread pool (e.g., 16 threads, completing `189 GB` in `~2–4 s`). Keep checkpoint SHA-256 identity identical.
   - When `false`, retain the existing 4-rank HBM sharded P2P path unchanged for A/B testing.

### 3. `model-deepseek-v41`: async prefetch and CUDA graph overlap

Decode (`6..384` rows/rank) reads `0.04–2.43 MB/GPU` per Engram layer (`~30–120 us` over PCIe Gen5), while Layer 0 takes `~400–800 us` and Layers 1–13 take `~5–10 ms`. Overlapping gather hides `~100%` of PCIe latency.

1. **Per-rank resources (`src/engram/engram.cpp`)**:
   - Add per-rank `DeviceStream engram_stream`, `cudaEvent_t ev_fork`, `ev_ready[2]`, `ev_consumed[2]` (`cudaEventDisableTiming`), and two fixed-address ping-pong buffers `gathered[2]` (`tile_rows * 6144 * 2 B`, `tile_rows = min(max_rows, 2048)`).
   - Expose `prefetch_rank(layer, hist, rows, main_stream, rank)` and `apply_prefetched_rank(layer, batch, rank)` alongside existing HBM `apply_rank_p2p`.
2. **Single-tile path (`rows <= 2048`, all CUDA graphs `1..384` and mixed prefills `<= 2048`)**:
   - Before Layer 0 (in `capture_full` before `embed_tokens`; in `enqueue_tp_body` after `r0.ev_fork` wait and before `embed_tokens`; in eager before layer 0): `main_stream` records `ev_fork` -> `engram_stream` waits `ev_fork`, runs `engram_gather_host(L1, slot 0, bg_ctas)`, records `ev_ready[0]`.
   - At Layer 1: `main_stream` waits `ev_ready[0]`, runs `linear_prefill_mxfp8` + `engram_gate`, then records `ev_fork` -> `engram_stream` waits `ev_fork`, runs `engram_gather_host(L14, slot 0, bg_ctas)`, records `ev_ready[0]`.
   - At Layer 14: `main_stream` waits `ev_ready[0]`, runs `linear_prefill_mxfp8` + `engram_gate`.
   - Every fork rejoins `main_stream` by Layer 14, so `capture_full` and `capture_tp_full` remain single-entry, single-exit CUDA graphs with zero graph breaks. Skip Engram when `n == 0` (`empty_graph`).
3. **Multi-tile prefill path (`rows > 2048`, up to `8192`)**:
   - Prefetch tile 0 before Layer 0 (and after Layer 1 for L14). Inside `apply_prefetched_rank`, overlap tile `t + 1` on `engram_stream` (waiting `ev_consumed[(t + 1) % 2]`) with `wkv` + `engram_gate` on tile `t`, then record `ev_consumed[t % 2]`.
4. **CLI & telemetry (`src/runtime.cpp`, `include/.../runtime.h`, `serving-http`)**:
   - Add `Settings::engram_host_offload = true`. Accept `--engram-host-offload[=true|false|1|0|on|off]` and `--no-engram-host-offload`; update `usage[]`.
   - Emit `"engram_offload":{"enabled":...,"backing":...,"numa_node":...,"host_bytes":...,"huge_pages":...,"prefetch_overlap":...,"background_ctas":...}` in `format_backend_json`.
   - Forward optional `"engram_offload"` raw JSON in `packages/serving-http/src/protocols/protocol.cpp` (`GET /server_info`).
5. **Launcher (`benchmarks/agentx/serve-deepseek-v41.sh`)**:
   - Extend `parse_native_args` to accept and forward `--lmcache-disable`, `--lmcache-disable=*`, `--engram-host-offload`, `--engram-host-offload=*`, and `--no-engram-host-offload`.

## Verification and acceptance gates

Execute stages strictly in order. Do not start Stage 5 until Stages 1–4 pass.

| Stage | LMCache | Procedure | Pass criteria |
| --- | --- | --- | --- |
| 1. Static & build | Off | Build standalone CPU, Qwen offline Release, and DeepSeek offline Release (`tools/build.sh --deepseek-v41 --offline ...`). Run `.githooks/pre-commit`, `test_plugin_runtime_v2.py`, `test_plugin_architecture_contract.py`. | Zero warnings/errors, clean ELF audit, all plugin contract tests pass. |
| 2. Kernel & VMM unit | Off | Add and run `tests/test_engram_host_offload.py` (or native probe) + `compute-sanitizer --tool memcheck`. Test `rows = 1, 6, 48, 96, 384, 2048, 2500`, image masks, CUDA graph capture/replay, and VMM teardown. | Bitwise-identical BF16 output vs `engram_gather_p2p`, zero memcheck errors, zero leaks. |
| 3. Live smoke & accuracy | Off (`--lmcache-disable`) | Launch DEP4 (plus TP4/TEP4 smoke) with `--lmcache-disable`. Inspect `/server_info`; run `tests/test_http_api_contract.py` and `tests/test_inference_accuracy.py` (including Host vs `--no-engram-host-offload` peer parity). | `engram_offload.enabled=true`, `backing="cumem_host_numa"`, `huge_pages=true`, `lmcache.enabled=false`, `dep_cache_pages_per_rank >= 300,000`, all contract/accuracy tests pass. |
| 4. Short AgentX screen | Off (`--lmcache-disable`) | Run matched `deepseek-v41-c128-screen` (`600–1200 s`) comparing default Host Offload vs `--no-engram-host-offload` on the same NUMA-aligned B200 quad (`0,1,2,3` or `4,5,6,7`). | Zero throughput/TTFT/ITL regression. If regressed, capture one short `nsys` trace to verify overlap and tune `background_ctas` before re-screening. |
| 5. Full qualification | **On** (default) | Run sealed 3,600 s `deepseek-v41-c128` via `serve-deepseek-v41.sh` without `--lmcache-disable`; score via `benchmarks/agentx/score.py --chips 4 --require-valid`; run `tests/test_kvcache_lmcache.py`. | `submission_valid=true`, `0` errors (hard cap `<=10%`), no regression vs `082c5b54` (`1,338.29` out tok/s/chip, `167,273.28` in tok/s/chip, `68.44` P90 E2E tok/s/user, `785.78 / 11.88 ms` P90 TTFT/ITL, `96.57%` KV hit), clean exit cleanup. |

After Stage 5 passes, update `docs/architecture.md`, `docs/deepseek-v41-agentx.md`, `README.md`, and this document with the sealed revision and results.

## Anti-drift guardrails

- Do not alter `core/` public C11 ABIs, `runtime-cuda`, `kvcache-lmcache`, or `inference-engine`.
- Do not build multi-process FABRIC IPC or `/dev/shm` sharing; one-process `cuMemCreate(HOST_NUMA)` covers all four GPUs.
- Do not change BF16 gather output format unless `nsys`/`ncu` proves BF16 requantization causes a regression.
- Do not run 3,600 s full qualification or enable LMCache before Stage 4 passes cleanly.
