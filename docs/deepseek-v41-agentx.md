# DeepSeek-V4.1-Flash AgentX on B200

[Formal results](#formal-agentx-results) · [Formal DEP4 result](#formal-dep4-result) · [AgentX standard](performance.md#agentx-performance-standard) · [Engram contract](engram-host-offload.md)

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
- Native TP/DP/EP topologies are 2/1/1 (`tp2`), 2/1/2 (`tep2`), 4/1/1 (`tp4`), 4/1/4 (`tep4`), 1/4/4 (`dep4`, default `c=256`, `max_active=320`) and 1/8/8 (`dep8`, default `c=512`). See [admission limits](architecture.md#deepseek-v41-flash). Native rewinds up to 140 rows; `tp2` and `tep2` default `--dep-mixed-prefill-cap` to 4,096; optional `--dep-prefill-interval` and `--dep-prefill-flush-cap` default to 0. vLLM uses Rust `consistent_hash`, DP Engram, FP8/NVFP4 KV, 32,768 batch tokens, 128 slots/rank, `FULL_AND_PIECEWISE` and 128-row rewind. Both use probabilistic drafting and block rejection without adaptive verification.
- Use 393 traces, seed 42, 25–75% starts, `first_turn_prefix` busting and 10 warmups/lane (1,800 s grace). Stream Chat Completions with `ignore_eos`, `stream_options.include_usage`, `X-Correlation-ID` and high-effort thinking. Require `usage.prompt_tokens_details.cached_tokens` before `[DONE]`. Formal validity requires `submission_valid=true`, 3,600 s dispatch, 30 s drain, TTFT/ITL through 3,420 s and ≤10% errors.

## Numerical acceptance

Pass independent operator checks and teacher-forced held-out top-20 logprob checks (`packages/model-deepseek-v41/tests/production_oracle.py`, ≥12 shared tokens/step, peak ≤0.5 nats, mean ≤0.25 nats; see [L017](lessons.md#l017--golden-generation-missed-held-out-score-failures)) before screening.

| Operator | Acceptance criteria |
| --- | --- |
| Sparse prefill (pre-quant) | vs. FP32 reference: per-element abs `<8e-4` or rel `<3.01/128`; cosine diff `≤1e-5` (FlashMLA) / `≤7e-6` (vLLM). |
| Fused E4M3 | Dequantized normal inputs: abs `<1.1e-3` or rel `<1.01/8`; cosine diff `≤1e-3`. |
| FP8/FP4 GEMM | vs. original BF16 operands: `calc_diff <0.001` (FP8×FP8), `<0.01` (FP8×FP4), `<0.02` (FP4×FP4). |
| MegaMoE SM100 | Emulated `calc_diff <1e-5` aggregate, `<1e-4` max/token, `<2e-3` vs. FP64; exact outputs and receive counts on exact-input/replay cases. |

<a id="native-dep4-gateway"></a>
## Native DEP gateway

Run `bash benchmarks/agentx/install-llmd.sh`. Verify with `bash benchmarks/agentx/install-llmd.sh --check`. The launcher requires Python, OpenSSL, Envoy `v1.40.2` and `llm-d-epp-1.1.0-loopback-trailers` (overlay on `16d145f3078621f2ed4a7b795259be4692c58505`).

Reserve `DP + 4` consecutive IPv4 loopback ports without IPv6 conflicts (`G=--port`, default 17384): 8 ports for DEP4 (`G..G+7`, `G ≤ 65528`) and 12 ports for DEP8 (`G..G+11`, `G ≤ 65524`).

| Port (DEP4 / DEP8) | Example (`G=17384`) | Owner |
| --- | --- | --- |
| `G` | 17384 | Envoy client endpoint |
| `G+1..G+4` / `G+1..G+8` | 17385–17388 / 17385–17392 | One `sglang-server` process, DP ranks 0–3 or 0–7 in order |
| `G+5` / `G+9` | 17389 / 17393 | EPP gRPC with mutual TLS (`1GiB` / `2GiB` body memory limit) |
| `G+6, G+7` / `G+10, G+11` | 17390–17391 / 17394–17395 | Local plaintext EPP health and metrics |

Reuse `X-Correlation-ID` across turns. Omit `data_parallel_rank`. EPP applies strict affinity (7,200 s idle TTL), then a 64-request concurrency filter that fails open. The highest weighted score wins.

| Scorer | DEP4 / DEP8 weight | Preference |
| --- | ---: | --- |
| `active-request-scorer` | `1` / `1` | `1 − active/peak` across eligible ranks, or 1 when all are idle. |
| `endpoint-attribute-scorer` | `0.015625` / `0.015625` | `PendingPrefillRows` falls linearly from 1 at 0 to 0 at 131,072 (missing or larger scores 0). |

Every 100 ms, EPP polls `GET /metrics/dep_prefill` on each listener (`sglang_cpp:dep_pending_prefill_rows`, `filterByRank=true`). **Estimated backlog** counts queued prompts in full, credits pinned local hits during staging and installed hits when ready (including rewind), and keeps admitted rows until [wave commit](architecture.md#deepseek-v41-flash). Health, cancelled, aborted and decode jobs contribute nothing.

Envoy routes controls and metrics to rank 0 without EPP and sets `X-Sglang-Ext-Proc: trailers` on inference. EPP receives `FULL_DUPLEX_STREAMED` requests, response headers and [trailers](architecture.md#http-transport-and-sglang-api-invariants); response bodies bypass EPP (`NONE`). Wait for `gateway_ready=1` and `server_ready`. Preserve `gateway_logs`, stop with `SIGTERM`, and check final snapshots and child exits.

## Native memory checks

`tp2`, `tep2`, `tp4`, `tep4` and `dep4` default to host Engram and [tiered LMCache](plugins.md#deepseek-external-kv-storage). `dep4` defaults to `~305K` KV pages/rank (`305,133` with `round_cap=16384`), `--lmcache-dram-gb 256`, `--lmcache-io-threads 8`, `max_active=320`, and `--dep-prefill-interval 0`. `dep8` defaults to HBM P2P Engram (`--no-engram-host-offload`, `321,637` KV pages/rank with `round_cap=16384`, `--lmcache-dram-gb 512`, `--lmcache-io-threads 8`, `--dep-prefill-interval 0`). Set `AGENTX_ENGRAM_HOST_OFFLOAD=1` or `--engram-host-offload` for optional Dual-NUMA host Engram (one NUMA-local host copy per socket). `--engram-host-offload` accepts `true|false|1|0|on|off`; `--lmcache-disable` disables external KV reuse.

Check `GET /server_info`. Allow [32 GiB spare](development.md#plugin-boundaries-and-verification) during host Engram allocation.

- **Engram**: Host offload expects `engram_offload.enabled=true` and `host_bytes=202758032400` per NUMA copy (`backing=cumem_host_numa`, `mmap_thp_pinned`, or `mixed`; `background_ctas` cap 24). DEP8 default HBM P2P reports `backing=hbm`. [Measure overlap](performance.md#operator-qualification) separately.
- **Page size and capacity**: `vmm_alignment_bytes` measures alignment; `huge_pages=true` requires full host `smaps` coverage. Expect `dep_cache_pages_per_rank` ≥300,000 on DEP4/DEP8, `lmcache.enabled=true`, `ready=true`, `storage=dram_disk`, and verified [LMCache counters and disk control](development.md#plugin-boundaries-and-verification).

## Host setup, launch, and replay

Use same-NUMA B200s for 2- and 4-GPU runs (`0,1` for TP2/TEP2; `0,1,2,3` default for DEP4) and `0-7` across both NUMA nodes for DEP8. The launcher sorts physical cores by lowest allowed sibling. With ≥16 cores on DEP4 or DEP8, Envoy and EPP each get 4 cores (`--concurrency 4`). Native and LMCache share the rest; fewer cores trigger `cpu_sharing`. Default DEP4 CPUs are server `0-31` and client `48-79`. Default DEP8 CPUs are NUMA-symmetric: server `0-31,48-79` and client `32-47,80-95,128-143,176-191`. TP2/TEP2 default to server `0-47` and client `48-63`.

```bash
export PATH="/data1/shared/dongwu.chen/bin:$PATH"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
bash benchmarks/agentx/run-agentx.sh fetch-deepseek-v41
```

Start one arm at a time with Release `install_prefix`. Require HTTP 200 from `/ready` and check topology, `mtp_steps=5`, `resident_prefix_cache=true`, `dep_prefix_rewind_rows=140`, `eager=false` and `batch_cuda_graphs=true` in `/server_info`.

```bash
# Native arm (--topology tp2 | tep2 | tp4 | tep4 | dep4 | dep8)
mkdir -p "$PWD/artifacts"
server_log=$(mktemp "$PWD/artifacts/native-deepseek-v41-startup.XXXXXX.log")
bash benchmarks/agentx/serve-deepseek-v41.sh native-deepseek-v41 17384 \
    "$install_prefix/bin/sglang-server" "$install_prefix/bin/runtime.json" \
    --topology dep8 > "$server_log" 2>&1
```

Match `server_log`, `arm`, `server_url` (`server_ready`), `--chips` (`2|4|8`) and `--concurrency`. Leave `AGENTX_CONCURRENCY` unset. For 1,200 s screens, append `-screen` and pass `--screen`.

```bash
run=$(mktemp -d "$PWD/artifacts/deepseek-v41-${arm}.XXXXXX")
AGENTX_SERVER_LOG="$server_log" bash benchmarks/agentx/run-agentx.sh deepseek-v41-dep8-c512 \
    "$server_url" DeepSeek-V4.1-Flash "$run/replay" &&
python3 benchmarks/agentx/score.py "$run/replay" --chips 8 --concurrency 512 \
    --manifest "$run/replay/dataset-manifest.json" --require-valid > "$run/score.json"
```

## Formal AgentX results

All rows below passed full 3,600 s + 30 s drain AgentX validation (`score.py --require-valid`, `submission_valid=true`, `issues=[]`, zero LMCache errors, zero coredumps).

| Topology | Rev | GPUs | Lanes | Finalized (Err) | P90 E2E (tok/s/u) | P90 TTFT (ms) | P90 ITL (ms) | Out/chip (tok/s) | In/chip (tok/s) | KV hit (Theo) | KV pg/rank | Engram |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| TP2 | `8e5c48bb` | 2 | 8 | 1,354 (0.0%) | 167.36 | 356.5 | 4.95 | 212.33 | 29,161 | 97.52% (97.81%) | 57,343 | Host NUMA |
| TEP2 | `8e5c48bb` | 2 | 24 | 3,726 (0.0%) | 107.30 | 375.7 | 8.02 | 518.81 | 85,272 | 97.50% (97.91%) | 53,247 | Host NUMA |
| DEP4 | `636ade5d` | 4 | 256 | 33,068 (0.0%) | 43.15 | 1,831.5 | 17.48 | 2,250.81 | 319,519 | 96.74% (97.17%) | 305,133 | Host NUMA |
| DEP8 | `636ade5d` | 8 | 512 | 69,142 (0.0014%) | 53.21 | 930.0 | 15.10 | 2,413.58 | 324,939 | 96.59% (97.02%) | 321,637 | HBM P2P |

- **DEP8 `636ade5d` (`636ade5d250b9b92ff02c165d117df84b33cd72a`)**: Improved over `8e5c48bb` DEP8 c=512 (`2,236.85` Out/chip, `41.80` P90 E2E) by `+7.90%` Out/chip and `+27.30%` P90 E2E (`76.44` Med E2E, `95,879` waves, `37.82 ms` avg wave, `50.45%` MTP accept). LMCache stored `2,039,505` pages, restored `191,255`, and spilled `258,099` to disk with zero errors.

### Formal DEP4 result

**Revision `636ade5d250b9b92ff02c165d117df84b33cd72a` passed AgentX validation at `c=256`** (`submission_valid=true`, `issues=[]`, `33,068` finalized turns, `0.0%` errors, `66.18` Med E2E, `83,791` waves, `43.30 ms` avg wave, `50.38%` MTP accept). Four NUMA0 B200s (`0–3`, server CPUs `0–31`, client CPUs `48–79`) ran NUMA-local host Engram (`305,133` KV pages/rank) and 256 GiB DRAM LMCache (`983,525` pages stored, `70,574` hit, zero errors).

- **Historical DEP4 c=128 (`05115c69`)**: Revision `05115c69ba8e7b3e7c43dbcfe8fe1998f9fc1a96` passed `c=128` validation (`1,325.50` Out/chip, `66.44` P90 E2E, `753.60 ms` P90 TTFT, `12.36 ms` P90 ITL, `18,343` turns, `0` errors, `333,538` KV pg/rank; did not meet [Stage 5 no-regression gates](engram-host-offload.md#verification-and-acceptance-gates)). Revision `636ade5d` raised DEP4 output by `+69.81%` at `2×` concurrency.
