# DeepSeek-V4.1-Flash AgentX on four B200s

**[Stage 5 parity failed](#formal-dep4-result).** The DEP4 gateway submission was valid. The sealed baseline remains `082c5b54`. See the [AgentX standard](performance.md#agentx-performance-standard), [Engram contract](engram-host-offload.md) and `benchmarks/agentx/deepseek_v41_report.html`.

## Frozen inputs

| Input | Pin |
| --- | --- |
| Checkpoint & tokenizer | `/data1/shared/dongwu.chen/DeepSeek-V4.1-Flash`, alias `DeepSeek-V4.1-Flash`, base `314113f8a7dadb388215396ba5fbee2c610a04d6` |
| vLLM & router | `/data1/shared/dongwu.chen/environments/vllm-08c86d27333c/venv`, commit `08c86d27333cce0d8ac73c587e562394bf1ae0be`, wheel `0.34.1rc1.dev457+g08c86d273`, `vllm-router==0.1.17` |
| Reference recipe | `b200_agentx_dep` / `dep4_c66` (local run uses real K5 DSpark, not published InferenceX C66 synthetic 3.51 acceptance) |
| Replay harness | `agentx-harness==1.0.14` (`benchmarks/agentx/pixi.lock`) |
| CUTLASS headers | Official NVIDIA CUTLASS `v4.9.0` (`0383f97e16189dd5872503395e2f9be7dcf26c3f`, `cutlass-4.9.0.tar.gz`) |
| Native LMCache | Standalone CPU-only LMCache `v0.5.9` (`1f3b3a4732d912fb91d93828f83f2e374a234671`, `/data1/shared/dongwu.chen/environments/lmcache-0.5.9`) |
| Trace | `semianalysis_cc_traces_weka_062126`, rev `23f152f6f0f9399a85901b89a6458def0ef16729`, SHA-256 `29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276` |

## Runtime and coverage invariants

- Match GPU UUID order, CPU placement, sampling, empty prefix pools and 1,048,576-token context. Leave `AGENTX_GPU_MEMORY_UTILIZATION` unset for automatic `0.92` sizing.
- Native TP/DP/EP sizes are 4/1/1 (TP4), 4/1/4 (TEP4) or 1/4/4 (DEP4). See [admission limits](architecture.md#deepseek-v41-flash). Native rewinds up to 140 rows. vLLM uses Rust `consistent_hash`, DP Engram, FP8/NVFP4 KV, 32,768 batch tokens, 128 slots/rank, `FULL_AND_PIECEWISE` and 128-row rewind. Both use probabilistic drafting and block rejection without adaptive verification.
- Use 393 traces, seed 42, 25–75% starts, `first_turn_prefix` busting and 10 warmups/lane (1,800 s grace). Stream Chat Completions with `ignore_eos`, `stream_options.include_usage`, `X-Correlation-ID` and high-effort thinking. Require `usage.prompt_tokens_details.cached_tokens` before `[DONE]`. Formal validity requires `submission_valid=true`, 3,600 s dispatch, 30 s drain, TTFT/ITL through 3,420 s and ≤10% errors.

## Numerical acceptance

Pass independent operator checks and teacher-forced held-out top-20 logprob checks (`packages/model-deepseek-v41/tests/production_oracle.py`, ≥12 shared tokens/step, peak ≤0.5 nats, mean ≤0.25 nats; see [L017](lessons.md#l017--golden-generation-missed-held-out-score-failures)) before screening.

| Operator | Acceptance criteria |
| --- | --- |
| Sparse prefill (pre-quant) | vs. FP32 reference: per-element abs `<8e-4` or rel `<3.01/128`; cosine diff `≤1e-5` (FlashMLA) / `≤7e-6` (vLLM). |
| Fused E4M3 | Dequantized normal inputs: abs `<1.1e-3` or rel `<1.01/8`; cosine diff `≤1e-3`. |
| FP8/FP4 GEMM | vs. original BF16 operands: `calc_diff <0.001` (FP8×FP8), `<0.01` (FP8×FP4), `<0.02` (FP4×FP4). |
| MegaMoE SM100 | Emulated `calc_diff <1e-5` aggregate, `<1e-4` max/token, `<2e-3` vs. FP64; exact outputs and receive counts on exact-input/replay cases. |

## Native DEP4 gateway

Install the default DEP4 gateway with `bash benchmarks/agentx/install-llmd.sh`. Verify offline with `bash benchmarks/agentx/install-llmd.sh --check`. Envoy `v1.40.2` uses the llm-d-router `v1.1.0` endpoint picker (EPP). The user-local build changes only two bind addresses in `16d145f3078621f2ed4a7b795259be4692c58505` to IPv4 loopback. The launcher requires Python and OpenSSL.

Reserve eight consecutive ports on `127.0.0.1` starting at `G` (`--port`, default 17384, maximum 65528).

| Port | Example | Owner |
| --- | --- | --- |
| `G` | 17384 | Envoy client endpoint |
| `G+1` through `G+4` | 17385–17388 | One `sglang-server` process and engine, DP ranks 0–3 in order |
| `G+5` | 17389 | EPP gRPC with mutual TLS |
| `G+6`, `G+7` | 17390, 17391 | Local plaintext EPP health and metrics, respectively |

Reuse `X-Correlation-ID` across turns. Omit `data_parallel_rank` for gateway requests. EPP keeps strict affinity to an eligible session rank (7,200 s TTL). The 64-request concurrency filter fails open. Among eligible ranks, EPP maximizes the weighted sum of two scores.

| Scorer | Weight | Preference |
| --- | ---: | --- |
| `active-request-scorer` | 1 | Fewer active requests relative to the busiest candidate |
| `endpoint-attribute-scorer` | 0.13 | `PendingPrefillRows` with `linear_lower_is_better` over a fixed 0–8,192 rows. Zero rows score 1. Missing values and counts ≥8,192 score 0. |

Every 100 ms, `metrics-data-source` polls `GET /metrics/dep_prefill` directly on each native listener. Each response contains one Prometheus gauge `sglang_cpp:dep_pending_prefill_rows` per `dp_rank`, including zeros, without an aggregate. With `filterByRank=true`, `core-metrics-extractor` matches `dp_rank` to the file discovery `rankIndex` for `PendingPrefillRows`.

The gauge sums remaining admitted prefill rows, including rewind and in-flight rows until wave commit. It excludes queued, staging, cancelled, health and decode requests. The snapshot skips full metrics collection, LMCache queries and GPU synchronization. See [wave order](architecture.md#deepseek-v41-flash).

Envoy forwards shared controls, `/metrics` and `GET /metrics/dep_prefill` to rank 0 without EPP. The gateway returns all four labelled gauges. Direct `sglang-server --port B` starts rank listeners at `B` without a gateway. TP4 and TEP4 keep one endpoint.

Wait for `gateway_ready=1` and `server_ready` in the launch log. Use the reported gateway URL for [replay preflight](performance.md#short-agentx-plugin-comparisons) and [live tests](development.md#plugin-boundaries-and-verification). Preserve `gateway_logs`. Send `SIGTERM` to the launcher to drain all services.

## Native memory checks

All topologies default to host Engram and [tiered LMCache](plugins.md#deepseek-external-kv-storage). The launcher accepts `--engram-host-offload` with optional separated or attached Boolean (`true|false|1|0|on|off`). Use `--no-engram-host-offload` for HBM P2P. `--lmcache-disable` affects only KV storage. Pass custom limits directly to `sglang-server`.

Check `GET /server_info` before replay.

- For **Engram**, expect `engram_offload.enabled=true`, `host_bytes=202758032400` and the first GPU's `numa_node` for `backing=cumem_host_numa`. Allocation requires 32 GiB of spare host memory. Registered anonymous memory gives `mmap_thp_pinned`. Different backings give `mixed`. Node `-1` indicates unknown or inconsistent placement. `prefetch_overlap` and `background_ctas` (cap 24) describe scheduling. Actual overlap requires a trace.
- **Page size** comes from the driver. `vmm_alignment_bytes` reports alignment. `huge_pages=true` requires full host `smaps` coverage. Driver records indicated 4 KiB pages across 96 DEP4 allocations and 384 GPU mappings. The observer did not inspect GPU page tables.
- For **capacity**, require `dep_cache_pages_per_rank` ≥300,000 on DEP4 with host Engram. Under `lmcache`, require `enabled=true`, `ready=true` and `storage=dram_disk`. Check `dram_capacity_bytes` against `startup_mem_available_bytes` and `startup_shm_available_bytes`. `staging_capacity_bytes` repeats the DRAM capacity. Check `disk_capacity_bytes` against `startup_disk_available_bytes` and any smaller limit.
- For **activity**, record `lmcache.pages_stored`, `pages_loaded`, `stores_partial`, `loads_busy` and `shm_population_failures`. Engine `lmcache_load_miss_pages` includes missing prefix hints. Under `lmcache.daemon`, verify `healthy`, `l2_adapter_count=1`, `l2_backend=fs_native` and `l2_use_odirect=true`. Track `l1_entries`, `l1_used_bytes`, `l2_used_bytes`, `spill_pages`, `spill_errors`, `disk_read_pages` and `disk_read_errors`. Report zero activity explicitly.
- Use the [small-pool control](development.md#plugin-boundaries-and-verification) to exercise disk reads.

## Host setup, launch, and replay

Confirm an idle NUMA-aligned B200 quad (0–3 or 4–7). Stage the trace before offline replay.

```bash
export PATH="/data1/shared/dongwu.chen/bin:$PATH"
export CUDA_VISIBLE_DEVICES=0,1,2,3
export AGENTX_SERVER_CPUS=0-47 AGENTX_CLIENT_CPUS=48-63
bash benchmarks/agentx/run-agentx.sh fetch-deepseek-v41
```

Start one arm at a time. For native Release, set `install_prefix`. Require HTTP 200 from `/ready`. Check topology, `mtp_steps=5`, `resident_prefix_cache=true`, `dep_prefix_rewind_rows=140`, `eager=false` and `batch_cuda_graphs=true` in `/server_info`.

```bash
# Reference arm
server_log=$(mktemp "$PWD/artifacts/vllm-deepseek-v41-startup.XXXXXX.log")
bash benchmarks/agentx/serve-hbm.sh vllm-deepseek-v41 > "$server_log" 2>&1

# Native arm (--topology tp4 | tep4 | dep4)
server_log=$(mktemp "$PWD/artifacts/native-deepseek-v41-startup.XXXXXX.log")
bash benchmarks/agentx/serve-deepseek-v41.sh native-deepseek-v41 17384 \
    "$install_prefix/bin/sglang-server" "$install_prefix/bin/runtime.json" \
    --topology dep4 > "$server_log" 2>&1
```

Run the client separately with matching `server_log`, `arm` and `server_url` (`server_ready`). Use `native` on port 17384 or `vllm` on 8000. Leave `AGENTX_CONCURRENCY` unset.

Keep both LMCache tiers enabled. For diagnostics, substitute `deepseek-v41-c128-screen` and `--screen` below. Record external activity. Review the screen before formal replay. Require zero errors, clean shutdown and no headline regression against `082c5b54`.

```bash
run=$(mktemp -d "$PWD/artifacts/deepseek-v41-${arm}.XXXXXX")
AGENTX_SERVER_LOG="$server_log" bash benchmarks/agentx/run-agentx.sh deepseek-v41-c128 \
    "$server_url" DeepSeek-V4.1-Flash "$run/replay" &&
python3 benchmarks/agentx/score.py "$run/replay" --chips 4 --concurrency 128 \
    --manifest "$run/replay/dataset-manifest.json" --require-valid > "$run/score.json"
```

## DEP4 gateway screen

The 1,200 s c=128 screens used 333,538 pages/rank. Only `68345b85a1` used prefill scoring and the new wave order. CPU overlap in all tiered runs limits attribution. The archived control also saw GPU contention.

| Configuration | Output / input tok/s/chip | P90 TTFT / ITL (ms) | P90 tok/s/user | KV hit |
| --- | ---: | ---: | ---: | ---: |
| Archived, LMCache disabled `c2412f82` | 1,375.21 / 146,262.95 | 1,108.22 / 12.934 | 61.36 | 95.446% |
| Tiered direct `52101754da` | 1,372.11 / 145,473.62 | 1,081.55 / 13.279 | 59.99 | 95.554% |
| Tiered gateway `bbbb555a28` | 1,357.47 / 142,603.12 | 1,131.15 / 13.236 | 59.26 | 95.475% |
| `bbbb555a28` vs. direct | −1.07% / −1.97% | +4.59% / −0.32% | −1.22% | −0.079 pp |
| Tuned gateway `68345b85a1` (diagnostic) | 1,351.27 / 141,456.02 | 837.65 / 13.558 | 60.29 | 95.488% |

The `bbbb555a28` gateway finalized 6,738 profiling turns without errors. All 8,164 EPP assignments matched Envoy counts by rank. None of 1,521 sessions switched ranks.

Compared with `bbbb555a28`, P90 TTFT fell 25.95% on `68345b85a1`, but P90 ITL rose 2.43%. Turns with TTFT above 20 s increased from 1 to 7. Among 325 matched turns with equal cached and output counts and 8,193–16,384 uncached control tokens, P90 TTFT rose from 4,428 to 6,176 ms.

## Formal DEP4 result

**`submission_valid=true`, failed parity.** The 3,600 s c=128 gateway run achieved 100% TTFT and ITL duration coverage. Changes use unrounded candidate scores against published baseline values. Displayed figures are rounded.

| Metric | Sealed `082c5b54` | Gateway `bbbb555a28` | Change |
| --- | ---: | ---: | ---: |
| Output tok/s/chip | 1,338.29 | 1,318.19 | −1.50% |
| Input tok/s/chip | 167,273.28 | 162,729.29 | −2.72% |
| P90 interactivity tok/s/user | 68.44 | 64.45 | −5.84% |
| P90 TTFT (ms) | 785.78 | 890.95 | +13.38% |
| P90 ITL (ms) | 11.88 | 12.54 | +5.56% |
| Actual KV hit | 96.57% | 96.519% | −0.051 pp |
| Theoretical KV hit | 96.94% | 96.902% | −0.038 pp |
| HBM pages/rank | 112,920 | 333,538 | +220,618 |

All 18,281 profiling turns finalized with zero errors or exclusions. Drain cancelled two additional requests. Seven of 1,422 HTTP 200 warmup streams had empty content and triggered `InvalidInferenceResultError`. All 19,705 assignments matched by rank. All 3,032 sessions retained affinity.

LMCache stored 525,954 pages and restored 36,450 without spills, disk reads or transfer errors. The cache recorded 14 partial stores and did not admit 139 pages. Cleanup succeeded and all 34 LMCache tests passed. CPU overlap appeared in 484 of 816 client samples and 11 startup samples. One client sample showed another GPU context.

## Historical results (auto 0.92 KV)

These 3,600 s NUMA0 runs predate host Engram, tiered storage and llm-d.

| Sealed 3,600 s config (commit) | Out tok/s/chip | In tok/s/chip | P90 E2E tok/s/user | P90 TTFT / ITL (ms) | KV hit act / theo | Turns (err) | Pages/rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `TP4 · c=8` (`ac085115`) | 105.78 | 14,357.9 | 168.66 | 328.2 / 4.88 | 97.43% / 97.73% | 1,367 (0) | 144,558 |
| `TEP4 · c=24` (`1cf85aea`) | 263.55 | 42,508.9 | 128.68 | 373.8 / 6.20 | 97.32% / 97.80% | 3,821 (0) | 144,147 |
| `DEP4 · c=128` HBM-only (`d2984cd6`) | 1,333.65 | 166,219.5 | 66.04 | 846.1 / 12.25 | 96.45% / 96.93% | 18,404 (1) | 112,989 |
| `DEP4 · c=128` disk L2 `v0.5.9` (`082c5b54`) | **1,338.29** | **167,273.28** | **68.44** | **785.78 / 11.88** | **96.57% / 96.94%** | **18,522 (0)** | 112,920 |

- **Disk baseline** wrote 543,237 pages directly to disk (113.55 GiB) and reloaded 16,672 without transfer errors.
- **Earlier C64 DEP4** compared `187cc6f3` with vLLM PR #11 ([L024](lessons.md#l024--single-rank-dep4-prefills-stalled-decode-behind-ep-barriers)).
