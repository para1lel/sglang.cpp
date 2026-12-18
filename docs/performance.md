# Performance and diagnostic checks

## AgentX performance standard

Evaluate each model and placement with its pinned AgentX workload. Match checkpoint, tokenizer, physical GPU UUIDs, rank order, and CPU placement across native Release and pinned vLLM. Both arms use GPU-resident prefix reuse. Complete affected correctness checks before timing, and seal revisions, commands, effective settings, manifests, binary hashes, and raw exports under `artifacts/`.

| Model | Formal local comparison | Runbook |
| --- | --- | --- |
| DeepSeek-V4.1-Flash | 1,048,576 ctx, full WEKA trace, TP2 c=8 (2 B200s), TEP2 c=24 (2 B200s), DEP4 c=256 (4 B200s), DEP8 c=512 (8 B200s), `--chips 2\|4\|8`, 3,600 s dispatch + 30 s drain | [DeepSeek AgentX](deepseek-v41-agentx.md) · [Formal results](deepseek-v41-agentx.md#formal-agentx-results) · [Formal DEP4 result](deepseek-v41-agentx.md#formal-dep4-result) |
| Qwen3.8-27B-FP8 | 262,144 ctx, 256k WEKA trace, TP1 or TP2 on B200, 8 lanes/GPU, 1,800 s dispatch + 30 s drain | [Qwen AgentX 256k](../packages/model-qwen/docs/agentx-256k.md) |

Report P90 normalized interactivity, input and output tokens/s per physical chip, actual and theoretical KV hit rates, request coverage, and phase boundaries. Missing baselines, failed correctness checks, or changed workloads leave performance claims open.

## Short AgentX plugin comparisons

Match scheduler settings, TP, draft depth, cache capacity, GPU UUIDs, rank order and CPU sets across short replays. Before and after replay, check `GET /server_info` settings, `GET /metrics` capacity and a single active epoch in `GET /_runtime`. After probes, send `POST /reset_prefix_cache` with `{}` while idle. Require `200 {"reset":true}` and confirm the cache epoch change.

For native DeepSeek DEP4 and DEP8, use the [gateway runbook](deepseek-v41-agentx.md#native-dep-gateway). Set `AGENTX_SERVER_LOG` to the matching launch log. Use its `server_ready` URL. Before replay, `capture-deepseek-v41-memory.py` checks the live commands, executable hashes, EPP mutual TLS settings, admin socket and loopback listeners (8 for DEP4, 12 for DEP8). It verifies each child’s parent, process group and [CPU allocation](deepseek-v41-agentx.md#host-setup-launch-and-replay), including thread affinity and `cpu_sharing` fallback reasons. It rejects backend URLs, incorrect port owners and extra Envoy or EPP listeners. The native process may own unrelated sockets outside the reserved range.

Leave `AGENTX_CONCURRENCY` and `AGENTX_SCREEN_SECONDS` unset. Use `--chips 2|4|8` and the matching `--concurrency` in `score.py`.

| DeepSeek topology | `--chips` | Lanes | 1,200 s mode (`--screen`) | 3,600 s mode (`--require-valid`) |
| --- | ---: | ---: | --- | --- |
| TP2 (host Engram + LMCache) | 2 | 8 | `deepseek-v41-tp2-c8-screen` | `deepseek-v41-tp2-c8` |
| TEP2 (host Engram + LMCache) | 2 | 24 | `deepseek-v41-tep2-c24-screen` | `deepseek-v41-tep2-c24` |
| DEP4 standard (legacy c=64) | 4 | 64 | `deepseek-v41-c64-screen` | `deepseek-v41-c64` |
| DEP4 (host Engram + LMCache 256 GiB) | 4 | 256 | `deepseek-v41-dep4-c256-screen` | `deepseek-v41-dep4-c256` |
| DEP8 (HBM P2P Engram + LMCache 512 GiB) | 8 | 512 | `deepseek-v41-dep8-c512-screen` | `deepseek-v41-dep8-c512` |

`deepseek-v41` and `deepseek-v41-screen` default to DEP4 `c=256` when `topology=dep4`. Formal `636ade5d` results reach `2,250.81` Out/chip (`43.15` P90 E2E) on DEP4 `c=256` and `2,413.58` Out/chip (`53.21` P90 E2E) on DEP8 `c=512`; see [Formal results](deepseek-v41-agentx.md#formal-agentx-results).

Review diagnostic results before formal qualification. A screen is ineligible for submission. Follow the [DeepSeek client commands](deepseek-v41-agentx.md#host-setup-launch-and-replay) for these topologies. The numeric TP example below applies to other comparisons.

Copy `benchmarks/agentx/{run-agentx.sh,pixi.toml,pixi.lock}` into an ignored directory under `artifacts/`. Symlink `benchmarks/agentx/.pixi` for offline `pixi run --no-config --locked` reuse. For DeepSeek copies, include `deepseek-v41.sh`, `capture-deepseek-v41-memory.py`, `scrape_metrics.py` and `score.py`. Use `deepseek-v41-screen` directly for standard 1,200 s DeepSeek screens. Match `--benchmark-duration`, trace, tokenizer, seed, warmup and drain across arms. Below 900 s add `--unsafe-override`, which sets `submission_valid=false`.

```bash
taskset --cpu-list "$CLIENT_CPUS" bash "$CLIENT_DIR/run-agentx.sh" \
    "$TP" "$SERVER_URL" "$SERVED_MODEL" "$RUN_DIR" &&
python3 benchmarks/agentx/score.py "$RUN_DIR" --chips "$TP" \
    --manifest "$RUN_DIR/dataset-manifest.json"
```

Compare matched finalized turns and inspect exclusions. Report warmup failures, profiling errors and drain cancellations separately. Record external GPU activity and CPU overlap by phase.

## DEP4 latency diagnostic

Match DEP4 turns by conversation, turn, source trace and cached and output token counts. Report uncached token ranges, boundary conventions and cohort sizes. Record per-rank assignments, P90 and P99 TTFT and ITL, maximum TTFT and counts above 5, 10 and 20 s. Separate turns overlapping earlier acknowledged same-rank requests awaiting first content. These timestamps cannot establish wave order, remaining work or [bypass debt](lessons.md#l025--fitting-prefill-chunks-bypassed-the-fairness-limit).

Verify all 48 [checkpoint](deepseek-v41-agentx.md#frozen-inputs) shards against their SHA-256 digests. The weight version is `bbee5c9d4a2a8536a77a7060d0c8b25d1f0ce089f7acd609e8edd56bd8b597ba`. A different checkpoint path can change the AIPerf cache key.

## Streaming diagnostics

Capture submission, headers, frames, terminal usage and EOF on one monotonic clock. Exclude keepalive comments and empty events. Count response bytes at Envoy or the client. DEP4 EPP receives no response body. A completed stream can contain an application error. Check [transport completion](architecture.md#http-transport-and-sglang-api-invariants) and application terminals separately.

| Metric | Definition |
| --- | --- |
| TTFT | Submission to first output token, including queueing and prefill (N/A for 0 output tokens). |
| TPOT | First to last output token divided by `(output_tokens - 1)` (N/A for <2 tokens). |
| End-to-end latency | Submission to terminal response. |

## Operator qualification

Compare outputs and state against an independent higher-precision mathematical reference or matching public upstream operator under established tolerances. Check causality on history-dependent ops and model quality on frozen teacher-forced histories (record free-running divergence separately). Require bitwise equality for copied bytes, exact replay, and arithmetic-preserving rewrites. Select the fastest validated route via repeated matched measurements, keep validated fallbacks for declined shapes/resources, and run instrumentation or correctness checks separately from timed runs.

For DeepSeek Engram, compare repeated matched batches in both orders. Keep outputs, MTP choices and wave shapes fixed. Measure long prefill, decode and whole-batch times separately. Inspect actual stream priority and overlap before changing dispatch. A gather microbenchmark cannot determine AgentX ITL.
