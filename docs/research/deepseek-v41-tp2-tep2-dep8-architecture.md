# DeepSeek-V4.1-Flash TP2, TEP2, and DEP8 Architecture Specification

## Answer and confidence

- **Verdict (high confidence, verified at `73b812a3633243073339ba006efff9d70d033eb0`)**:
  - **TP2 (`TP2/DP1/EP1`, c=8)** and **TEP2 (`TP2/DP1/EP2`, c=24)** require **mandatory Engram host offload** (weights alone are 144.89 GiB/GPU; HBM Engram needs 239.31 GiB > 179.06 GiB B200 HBM). Tuning `--dep-max-active` (16/32) and `--dep-max-target-rows` (8192) lifts HBM KV from ~33k to ~46k–50k pages (11.9M–12.7M tok), backed by ~768 GiB LMCache DRAM.
  - **DEP8 (`TP1/DP8/EP8`, c=512)** should **default to Dual-NUMA Host Engram** (188.83 GiB × 2 on NUMA0+NUMA1; ~486k KV pages/rank = 124.5M tok/rank), while generalizing HBM-sharded P2P Engram (23.60 GiB/GPU; ~375k pages/rank) behind `--no-engram-host-offload` for A/B screening.
  - **Five blockers**: (1) rank-4 ABIs/arrays (`SGLANG_MODEL_DEP_RANKS_V2`, `SGLANG_GPU_DEP_MAX_RANKS`, `dep_ranks`, `ranks[4]`); (2) TP4 asymmetric `tp_layer_inter` (640/512 vs uniform 1152 for TP2); (3) `target.cpp:673` disabling CUDA graphs above 2,048 global rows (DEP8 c=512 reaches 3,072); (4) `http_transport.cpp:39` `kMaxConns=512` saturating at c=512 + probes; (5) rank-4 hardcodes in `benchmarks/agentx/`.

## Scope and hardware pins

Host (observed via `nvidia-smi`, `numactl -H`, `df -h`): 8× B200 (183,359 MiB = 179.062 GiB HBM3e; `0.92` budget/ceiling = 164.737 GiB/GPU; NV18 NVLink). NUMA0: CPUs 0–47/96–143, 1,007.4 GiB RAM, GPUs 0–3. NUMA1: CPUs 48–95/144–191, 1,008.0 GiB RAM, GPUs 4–7. Free RAM: 1.5 TiB; `/dev/shm`: 1,008 GiB; `/data0`: 6.1 TiB free. Checkpoint: `/data1/shared/dongwu.chen/DeepSeek-V4.1-Flash` (48 shards, 40 target + 3 DSpark layers, 227,840 B per 256-tok page). Targets: **TP2 c=8** (P90 E2E ≥ 150 tok/s/user), **TEP2 c=24** (≥ 110), **DEP8 c=512** (64 lanes/rank, ≥ 50), max output tok/s/chip.

## 1. HBM and host memory budgets

Weight bytes are exact sums from all 48 safetensors headers. `Other` (CUDA + NCCL/MNNVL + `TargetWork` + DSpark + graphs) is calibrated from measured DEP4 (333,538 pg/rk → 10.08 GiB) and pre-offload TP4 (144,558 pg/rk → 9.81 GiB); projected KV capacities are inferences assuming equal overhead (+0.5 GiB for 8-rank comms).

| Config | Weights | Arena | `ws` | Other | Est. HBM KV / Rank | Host Engram | LMCache DRAM/Disk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TP2 (64L/32k) | 144.89G | 0.62G | 2.19G | 9.81G | 7.10G (33,472 pg; 8.6M) | 188.83G (N0) | ~768G / 56.6G |
| TP2 (16L/8k) | 144.89G | 0.62G | 0.55G | 8.01G | 10.54G (49,687 pg; 12.7M) | 188.83G (N0) | ~768G / 56.6G |
| TEP2 (64L/32k) | 144.89G | 0.74G | 2.19G | 9.81G | 6.99G (32,920 pg; 8.4M) | 188.83G (N0) | ~768G / 56.6G |
| TEP2 (32L/8k) | 144.89G | 0.74G | 1.02G | 8.11G | 9.86G (46,454 pg; 11.9M) | 188.83G (N0) | ~768G / 56.6G |
| DEP8 Dual-NUMA | 45.20G | 3.46G | 2.19G | 10.58G | **103.19G (486,294 pg; 124.5M)** | 377.66G (N0+N1) | 512G cap / 56.6G |
| DEP8 HBM P2P | 68.80G | 3.46G | 2.19G | 10.58G | 79.58G (375,055 pg; 96.0M) | 0G | ~768G / 56.6G |

- **TP2 / TEP2**: Target routed FFN 134.47G, non-routed + vision 6.61G, DSpark draft 3.81G. Tightening `--dep-max-active` (16/32) and `--dep-max-target-rows 8192` (matching max `dep_prefill_cap`) frees 2.9–3.4 GiB (`+13.5k–16.2k` KV pages). LMCache DRAM (~768 GiB = 3.57M pages) is essential to hold ~97% hit rate over 8–13M HBM tokens.
- **DEP8 Engram (Dual-NUMA Host vs HBM P2P)**:
  - *KV tradeoff*: At c=512 (64 lanes/rank = 2× DEP4), pinned context (~3.8M–5M tok/rank) and session churn double. DEP4 (333.5k pg/rk) already evicted 35,867 pages to LMCache. Dual-NUMA Host gives **+111,239 pg/rk (+29.7%, +227.8M tok cluster-wide)** over HBM P2P (7.60k vs 5.86k pg/lane), reducing evictions and restore stalls.
  - *Bandwidth*: At 384 rows/rank, each Engram layer reads 2.43 MB/GPU (9.73 MB/NUMA node). Local PCIe Gen5 (~45–90 µs) hides behind Layer 0 (~1–2 ms) and Layers 1–13 (~10–25 ms) via `engram_stream` (24 CTAs) with zero cross-NUMA UPI traffic. HBM P2P uses inline NVLink (~15 µs, zero background CTAs/PCIe) at a 23.60 GiB/GPU cost.
  - *Decision*: Default DEP8 to **Dual-NUMA Host Engram** (`host_table.cpp` groups devices by `HOST_NUMA_ID` and populates per-rank `packed_rows[rank]`). Generalize HBM P2P to 8 ranks for A/B screening.
- **LMCache sizing**: `xmake.lua:98-99` starts `kvcache-lmcache` before `model-deepseek-v41`. Default `dram_budget` (`kvcache-lmcache/src/config.cpp:250`) lazily reserves `min(MemAvailable/2, /dev/shm - 1G) ≈ 768 GiB`; disk caps at 262,144 slots (56.6 GiB on `/data0`). For DEP8 Dual-NUMA, pass `--lmcache-dram-gb 512` (peak host RAM 377.7 + 512 = 890 GiB < 1.5 TiB free) and `--lmcache-io-threads 8`.

## 2. Hardcoded rank-4, topology, and limit inventory

| File | Hardcoded lines / symbols | Required change |
| --- | --- | --- |
| `core/include/sglang/abi/model.h` | `:86` `SGLANG_MODEL_DEP_RANKS_V2 4` | Raise to `8` (no ABI struct embeds it). Keep `SGLANG_MODEL_KIND_DEP4 1`. |
| `core/include/sglang/abi/gpu_runtime.h` | `:44,137` `SGLANG_GPU_DEP_MAX_RANKS 4`, `peers[4]` | Raise `DEP_MAX_RANKS` to `8` (`TP_MAX_RANKS=4` suffices for TP2/TP4). |
| `model-deepseek-v41/include/.../core.h`, `runtime.h`, `detail/target_state.h`, `detail/engram_host.h`, `megamoe_gemm.h` | `core.h:24,119-513`; `dep_ranks=4` arrays & APIs | Split into `max_ranks=8` capacity + runtime `world_size = tp * dp`; pass `tp_size` to `tp_layer_inter`. |
| `model-deepseek-v41/src/runtime.cpp` | `:269-274,288-295,494,759` | Allow `(2,1,1)`, `(2,1,2)`, `(1,8,8)`; pass `world_size` to `comm.place` and `format_devices_json`. |
| `model-deepseek-v41/src/checkpoint.cpp` | `:210,300,321,360,400,670-680,731-775` | Fix `tp_layer_inter` (`tp==2` → uniform `1152`, not 640/512); loop `world_size`. |
| `model-deepseek-v41/src/engram/host_table.cpp`, `engram.cpp` | `host_table.cpp:24,305-414`; `engram.cpp:18,168,224-289` | Per-NUMA VMM/anon allocation via `HOST_NUMA_ID`; map `packed_rows[rank]`; loop `world_size` & shard `shard_end`. |
| `model-deepseek-v41/src/attention/plan.cpp` | `:510` `(tp_size != 1 && tp_size != 4)` | Allow `tp_size == 2` (`:508-509` already yield 32 Q heads, 8 groups). |
| `model-deepseek-v41/src/ffn/megamoe.cpp` | `:48-49` `640` inter; `:62,104,157-795` | Fix `r_inter`/`s_inter` (`tp==2` → `1152`); loop `world_size`; size `barrier_flags` to `world_size`. |
| `model-deepseek-v41/src/mhc.cpp`, `ops_client.cpp` | `mhc.cpp:33,41`; `ops_client.cpp:120-499` | Use `world_size` (coordinate `ops-deepseek-v41` ABI with kernel team). |
| `model-deepseek-v41/src/target.cpp` | `:16,499-800`; **`:673` `(total_rows*6)<(32*384)`** | Loop `world_size`. **Raise `:673` to `56*384` (3,584 rows) or capture 2-SM graphs** so DEP8 c=512 keeps CUDA graphs. |
| `model-deepseek-v41/src/target_tp.cpp`, `dspark/model.cpp`, `session.cpp`, `kv_transfer.cpp` | `kRanks`/`dep_ranks` loops, `kV/kRanks`, `comm->create`, `gpu_end` | Parameterize by `parallel.tp` (2/4) and `world_size` (`tp_replicated` import loop, `plan_cache`). |
| `inference-engine/` | `types.h:204` `ranks[4]`; `engine_service.cpp:41,121-125`; `dep_state.cpp:263-386`; `dep_lmcache.cpp:138` | `ranks[8]`; `--max-active` cap `512→1024`; allow TP2/TEP2/DEP8; `mixed=(any_decode && rank_count>1)`; scale pacing; `load_workers=min(8,dp_ranks)`. |
| `serving-http/` | `http_transport.cpp:39,42,363`; `types.h:262`; `engine_client.cpp:297,311`; `protocol.cpp:193` | **`kMaxConns 512→1536`**, `kMaxRejects 32→64`, `listen` 1024; `ranks[8]`; replace literal `4` clamps with `SGLANG_MODEL_DEP_RANKS_V2`. |
| `kvcache-lmcache/` | `config.h:24,26` `io_threads=2`, `max_queue_depth=64` | Raise `max_queue_depth` to `128`; launch DEP8 with `--lmcache-io-threads 8`. |
| `benchmarks/agentx/` | `serve-deepseek-v41.sh`, `llmd_config.py`, `llmd_gateway.py`, `capture-deepseek-v41-memory.py`, `run-agentx.sh`, `score.py` | Add `tp2/tep2/dep8`, 2/4/8-GPU `reserve_devices`, 12-port gateway, `--chips 2|4|8`, `c=512`, dataset-gated DeepSeek scoring. |

## 3. DEP8 llm-d gateway, HTTP transport, and CPU pinning

- **Ports (12 consecutive IPv4 loopback ports, `G ≤ 65524`)**: `G` (17384) Envoy; `G+1..G+8` (17385–17392) DP ranks 0–7; `G+9` (17393) EPP gRPC mTLS; `G+10` (17394) EPP health; `G+11` (17395) EPP metrics. Parameterize `RANKS` (`4|8`) in `llmd_config.py`, `llmd_gateway.py`, and `capture-deepseek-v41-memory.py`.
- **Transport and admission**:
  - `http_transport.cpp:39` shares `kMaxConns=512` across all DP ports. At c=512, turn bursts + 80 Hz EPP `/metrics/dep_prefill` polls + `/metrics`/`/health` exceed 512, causing 503s or drops. Raise `kMaxConns=1536` (`kMaxRejects=64`).
  - `engine_service.cpp:41,131` sizes `ServingConnections` workers to `max_active` (capped at 512). Raise cap to `1024` and run DEP8 with `--max-active 640` (`--dep-max-active 64`, `--dep-max-waiting 128`) so excess requests enter `DepRank::q` (visible to `PendingPrefillRows`) instead of `ServingConnections::pend`.
  - Add Envoy cluster `circuit_breakers` (`2048`) and HTTP/2 `max_concurrent_streams=2048` on `epp` (`llmd_config.py:126`). Raise EPP `--request-body-memory-limit=2GiB` (`llmd_gateway.py:137`).
- **EPP scorer at c=512**: Keep `session-affinity-filter` (7,200 s) → `concurrency-detector` (`maxConcurrency=64, failOpen=True`). `active-request-scorer` (weight `1`) steps by `1/peak`. At `peak=64`, one request costs `0.015625` (half DEP4's `0.03125`). Set `endpoint-attribute-scorer` (`PendingPrefillRows`, `[0, 131072]`) weight to **`0.015625`** for DEP8 so a 131k-row backlog offsets at most 1 active request without causing 2-lane skew.
- **CPU pinning**:
  - **TP2 / TEP2** (GPUs 0,1 on NUMA0): `AGENTX_SERVER_CPUS=0-47`, `AGENTX_CLIENT_CPUS=48-63`.
  - **DEP8** (GPUs 0–7): `AGENTX_SERVER_CPUS=0-79`, `AGENTX_CLIENT_CPUS=80-95` (16 cores). Set `PROXY_CPUS=4` for DP8 in `llmd_gateway.py`: native + LMCache `0-71` (48 NUMA0 + 24 NUMA1), Envoy (`--concurrency 4`) `72-75`, EPP `76-79`.

## 4. Wave scheduler and mixed-wave pacing

Existing CUDA graph buckets (`target_graph_widths` up to `384`; DSpark `kFusedBkts` up to `64`, `kCtxBkts` up to `384`), 140-row rewind, and post-layer-20 compaction (`session.cpp:617`) already cover W48 (TP2), W144 (TEP2), and W384 (DEP8).

- **DEP8 c=512 (W384, 3,072 global rows)**:
  - Fix `target.cpp:673` (`32*384 → 56*384` or 2-SM graph capture) and `dep_state.cpp:305` (`rank_count > 1`).
  - Scale `dep_state.cpp` thresholds proportionally to `dp_ranks` (identical to DEP4 when `dp_ranks==4`): raise mixed `dep_prefill_cap` 2,048 → 3,072 at `ready*2 >= dp_ranks` (≥4/8 ranks) and cap mixed DEP8 at 3,072 (test 4,096 only at `heavy*4 >= 3*dp_ranks`). Normalize `dec_lanes` (`>= 4,9,14,19 * dp_ranks`) and `heavy*2 >= dp_ranks` in `dep_decide_skip_prefill` so 1–3 prefill ranks coalesce rather than pulling 5–7 decode ranks out of graphs.
- **TP2 c=8 (W48) and TEP2 c=24 (W144)**:
  - With `dp_ranks==1`, `dep_decide_skip_prefill` is off and every mixed wave admits up to 2,048 prefill rows. Because TP2/TEP2 prefill is ~2× slower than TP4/TEP4, 32k+ uncached prompts can stall active decoders below 150 / 110 tok/s/user. Preserve default contract (`dep_wave.cpp:575`) and add an optional `--dep-mixed-prefill-cap` (test 1,024–1,536) or opt-in single-rank decode debt (1–2).

## 5. HTML report generation flow

- `benchmarks/agentx/report_data.py`: Add `tp2:(2,1,1)`, `tep2:(2,1,2)`, `dep8:(1,8,8)` to `TOPOLOGY_META` (`:14-18`); default `chips = tp * dp` when `chips=` is omitted (`:34,83`); propagate `lmcache_enabled` and `engram_offload` from `server-memory.json`.
- `benchmarks/agentx/report_charts.py`: Expand `RANK_COLORS` (`:5`) from 6 to 8 colors for DP 0–7; drive `c7`/`c9`/`a4` HBM vs `HBM + LMCache` labels from `run.lmcache_enabled`.
- `benchmarks/agentx/report_template.py`: Update `topoRank` (`:231`) to `{tp2:1, tep2:2, tp4:3, tep4:4, dep4:5, dep8:6}`.
- `benchmarks/agentx/render_report.py`: Update help (`:47`); pass `--run` specs for `TP2 · c=8`, `TEP2 · c=24`, (optionally `DEP4 · c=128`), and `DEP8 · c=512`.

## Contract impact, next steps, and unresolved questions

- **Contract impact**: Raises `SGLANG_MODEL_DEP_RANKS_V2=8` and `SGLANG_GPU_DEP_MAX_RANKS=8` (requires rebuilding `runtime-cuda`, `ops-deepseek-v41`, `model-deepseek-v41`, `inference-engine`, `serving-http`); adds TP2/TEP2/DEP8 and higher HTTP/engine concurrency limits.
- **Next step**: Assign Coding to implement the Section 2–5 changes (coordinating kernel ABI with `@kernel-research`), then run unit/oracle checks and 1,200 s screens.
- **Unresolved (require measurement)**: (1) DEP8 c=512 A/B: Dual-NUMA Host Engram (486k pg) vs HBM P2P (375k pg); (2) TP2/TEP2 optimal mixed prefill chunk (1,024 vs 2,048) for P90 E2E ≥ 150 / 110; (3) DEP8 mixed cap 3,072 vs 4,096 for P90 E2E ≥ 50.
