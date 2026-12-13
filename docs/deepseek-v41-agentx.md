# DeepSeek-V4.1-Flash AgentX on four B200s

[Formal DEP4 result](#formal-dep4-result) · [AgentX standard](performance.md#agentx-performance-standard) · [Engram contract](engram-host-offload.md)

## Frozen inputs

| Input | Pin |
| --- | --- |
| Checkpoint & tokenizer | `/data1/shared/dongwu.chen/DeepSeek-V4.1-Flash`, alias `DeepSeek-V4.1-Flash`, base `314113f8a7dadb388215396ba5fbee2c610a04d6` |
| vLLM & router | `/data1/shared/dongwu.chen/environments/vllm-08c86d27333c/venv`, commit `08c86d27333cce0d8ac73c587e562394bf1ae0be`, wheel `0.34.1rc1.dev457+g08c86d273`, `vllm-router==0.1.17` |
| Reference recipe | `b200_agentx_dep` / `dep4_c66` (local K5 DSpark) |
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

Run `bash benchmarks/agentx/install-llmd.sh`. Verify with `bash benchmarks/agentx/install-llmd.sh --check`. The launcher requires Python, OpenSSL, Envoy `v1.40.2` and `llm-d-epp-1.1.0-loopback-trailers`. The llm-d endpoint picker (EPP) overlay patches loopback binding and completion trailers on `16d145f3078621f2ed4a7b795259be4692c58505`.

Reserve eight consecutive IPv4 loopback ports without IPv6 conflicts (`G=--port`, default 17384, maximum 65528).

| Port | Example | Owner |
| --- | --- | --- |
| `G` | 17384 | Envoy client endpoint |
| `G+1` through `G+4` | 17385–17388 | One `sglang-server` process and engine, DP ranks 0–3 in order |
| `G+5` | 17389 | EPP gRPC with mutual TLS |
| `G+6`, `G+7` | 17390, 17391 | Local plaintext EPP health and metrics, respectively |

Reuse `X-Correlation-ID` across turns. Omit `data_parallel_rank`. EPP applies strict affinity (7,200 s idle TTL), then a 64-request concurrency filter that fails open. The highest weighted score wins.

| Scorer | Weight | Preference |
| --- | ---: | --- |
| `active-request-scorer` | 1 | `1 − active/peak` across eligible ranks, or 1 when all are idle. |
| `endpoint-attribute-scorer` | 0.03125 | The `PendingPrefillRows` score falls linearly from 1 at zero rows to 0 at 131,072. Missing or larger values score zero. |

Every 100 ms, EPP polls `GET /metrics/dep_prefill` on each listener. Replies include all four `sglang_cpp:dep_pending_prefill_rows` gauges. `filterByRank=true` matches `dp_rank` to `rankIndex`. Below 32 peak requests, rows break ties only. At 32 they can offset one request. Above 32 they can outweigh it.

**Estimated backlog** counts queued prompts in full. Staging credits pinned local hits. Ready requests credit installed hits. Both include rewind. Future hits can reduce actual work. Admitted rows count until [wave commit](architecture.md#deepseek-v41-flash). Health, cancelled, aborted and decode jobs contribute nothing.

Envoy routes controls and metrics to rank 0 without EPP. It replaces client markers with `X-Sglang-Ext-Proc: trailers` for inference. EPP receives `FULL_DUPLEX_STREAMED` requests, response headers and [trailers](architecture.md#http-transport-and-sglang-api-invariants). Response bodies bypass EPP (`NONE`). EPP validates and removes the completion marker. The 5 s timeout covers response processing events. Requests can take longer.

Wait for `gateway_ready=1` and `server_ready`. Use the gateway URL for [preflight](performance.md#short-agentx-plugin-comparisons) and [live tests](development.md#plugin-boundaries-and-verification). Preserve `gateway_logs`. Send `SIGTERM` to the launcher. Check final snapshots and child exits. File discovery skips EPP’s `--drain-timeout=1s` wait.

## Native memory checks

All topologies default to host Engram and [tiered LMCache](plugins.md#deepseek-external-kv-storage). `--engram-host-offload` accepts attached or separate values (`true|false|1|0|on|off`). Prefix Boolean-like executable names with `./`. `--no-engram-host-offload` selects HBM P2P. `--lmcache-disable` disables external KV reuse. Pass limits to `sglang-server`.

Check `GET /server_info`. Allow [32 GiB spare](development.md#plugin-boundaries-and-verification) during Engram allocation.

- **Engram** requires `engram_offload.enabled=true` and `host_bytes=202758032400`. Expect the first GPU’s `numa_node` for `backing=cumem_host_numa`. Registered anonymous memory gives `mmap_thp_pinned`. Different backings give `mixed`. Node `-1` indicates unknown or inconsistent placement. Check `prefetch_overlap` and `background_ctas` (cap 24). [Measure overlap](performance.md#operator-qualification) separately.
- **Page size** follows driver policy. `vmm_alignment_bytes` measures alignment. `huge_pages=true` requires full host `smaps` coverage. Use driver allocation and mapping records to infer page size. They do not directly expose GPU page tables.
- **Capacity** requires DEP4 `dep_cache_pages_per_rank` ≥300,000. Expect `lmcache.enabled=true`, `ready=true` and `storage=dram_disk`. Compare `dram_capacity_bytes` and `disk_capacity_bytes` against [limits](plugins.md#deepseek-external-kv-storage) from `startup_mem_available_bytes`, `startup_shm_available_bytes` and `startup_disk_available_bytes`. `staging_capacity_bytes` repeats `dram_capacity_bytes`.
- Verify [LMCache counters and disk control](development.md#plugin-boundaries-and-verification).

## Host setup, launch, and replay

Use B200s 0–3 or 4–7 on one NUMA node. The launcher sorts physical cores by lowest allowed sibling. With ≥8 cores, EPP gets the last two, Envoy the preceding two. Native and LMCache share the rest. Fewer cores or missing topology force sharing (`cpu_sharing`).

```bash
export PATH="/data1/shared/dongwu.chen/bin:$PATH"
export CUDA_VISIBLE_DEVICES=0,1,2,3
export AGENTX_SERVER_CPUS=0-47 AGENTX_CLIENT_CPUS=48-63
bash benchmarks/agentx/run-agentx.sh fetch-deepseek-v41
```

Start one arm at a time. For native Release, set `install_prefix`. Require HTTP 200 from `/ready`. Check topology, `mtp_steps=5`, `resident_prefix_cache=true`, `dep_prefix_rewind_rows=140`, `eager=false` and `batch_cuda_graphs=true` in `/server_info`.

```bash
# Reference arm
mkdir -p "$PWD/artifacts"
server_log=$(mktemp "$PWD/artifacts/vllm-deepseek-v41-startup.XXXXXX.log")
bash benchmarks/agentx/serve-hbm.sh vllm-deepseek-v41 > "$server_log" 2>&1

# Native arm (--topology tp4 | tep4 | dep4)
mkdir -p "$PWD/artifacts"
server_log=$(mktemp "$PWD/artifacts/native-deepseek-v41-startup.XXXXXX.log")
bash benchmarks/agentx/serve-deepseek-v41.sh native-deepseek-v41 17384 \
    "$install_prefix/bin/sglang-server" "$install_prefix/bin/runtime.json" \
    --topology dep4 > "$server_log" 2>&1
```

Match `server_log`, `arm` and `server_url` (`server_ready`). Use `native` on port 17384 or `vllm` on 8000. Leave `AGENTX_CONCURRENCY` unset.

Keep both tiers enabled. Record external activity. For the 1,200 s diagnostic, substitute `deepseek-v41-c128-screen` and `--screen` for `deepseek-v41-c128` and `--require-valid`. Proceed only without material throughput or P90 interactivity regression. Apply the [Stage 5 acceptance criteria](engram-host-offload.md#verification-and-acceptance-gates) separately from submission validity.

```bash
mkdir -p "$PWD/artifacts"
run=$(mktemp -d "$PWD/artifacts/deepseek-v41-${arm}.XXXXXX")
AGENTX_SERVER_LOG="$server_log" bash benchmarks/agentx/run-agentx.sh deepseek-v41-c128 \
    "$server_url" DeepSeek-V4.1-Flash "$run/replay" &&
python3 benchmarks/agentx/score.py "$run/replay" --chips 4 --concurrency 128 \
    --manifest "$run/replay/dataset-manifest.json" --require-valid > "$run/score.json"
```

## Formal DEP4 result

**Revision `05115c69ba8e7b3e7c43dbcfe8fe1998f9fc1a96` passed AgentX validation** (`--require-valid` exited 0, `submission_valid=true`). The run did not meet the [Stage 5 no-regression requirements](engram-host-offload.md#verification-and-acceptance-gates).

The native gateway served 128 lanes on four NUMA0 B200s with host Engram and both LMCache tiers enabled. Dispatch lasted 3,600 s with a 30 s drain. TTFT and ITL each covered 100% of the profiling duration.

| Metric | Formal result |
| --- | ---: |
| Output tok/s/chip | 1,325.50 |
| Input tok/s/chip | 165,194.41 |
| P90 normalized end-to-end interactivity (tok/s/user) | 66.44 |
| P90 TTFT | 753.60 ms |
| P90 ITL | 12.36 ms |
| Actual KV hit | 96.5396% |
| Theoretical KV hit | 96.9160% |
| HBM pages/rank | 333,538 |

- **Coverage.** All 18,343 finalized profiling turns scored without errors or exclusions. Drain cancelled three additional requests. Five of 1,422 warmup streams returned HTTP 200 and `[DONE]` without content, triggering `InvalidInferenceResultError`.
- **First-token latency.** P99 reached 6,659.17 ms. TTFT exceeded 5 s on 256 turns, 10 s on 84 and 20 s on 13. All 13 had at least 32,768 uncached tokens. The maximum was 75.29 s.
- **Routing.** All 19,768 admissions reconciled by rank. Ranks 0–3 admitted 4,882, 5,186, 5,131 and 4,569 requests respectively. All 3,024 sessions retained affinity.
- **LMCache.** The daemon stored 528,553 pages and restored 35,867 without spills, disk reads or transfer errors. It recorded 250 unadmitted pages, 13 partial stores and four dropped stores. The engine skipped 313 offloads.
- **Placement.** Native and LMCache used CPUs 0–43, Envoy 44–45, EPP 46–47 and the client 48–63. CPU overlap appeared in 483 of 799 client samples and 21 additional startup samples. No client sample showed foreign GPU owners. Cleanup succeeded.
