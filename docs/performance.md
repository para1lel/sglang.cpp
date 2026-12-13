# Performance and diagnostic checks

## AgentX performance standard

Evaluate each model and placement with its pinned AgentX workload. Match checkpoint, tokenizer, physical GPU UUIDs, rank order, and CPU placement across native Release and pinned vLLM. Both arms use GPU-resident prefix reuse. Complete affected correctness checks before timing, and seal revisions, commands, effective settings, manifests, binary hashes, and raw exports under `artifacts/`.

| Model | Formal local comparison | Runbook |
| --- | --- | --- |
| DeepSeek-V4.1-Flash | 1,048,576 ctx, full WEKA trace, TP1/DP4/EP4 on 4 B200s, 64 lanes, 3,600 s dispatch + 30 s drain | [DeepSeek AgentX](deepseek-v41-agentx.md) |
| Qwen3.8-27B-FP8 | 262,144 ctx, 256k WEKA trace, TP1 or TP2 on B200, 8 lanes/GPU, 1,800 s dispatch + 30 s drain | [Qwen AgentX 256k](../packages/model-qwen/docs/agentx-256k.md) |

Report P90 normalized interactivity, input and output tokens/s per physical chip, actual and theoretical KV hit rates, request coverage, and phase boundaries. Missing baselines, failed correctness checks, or changed workloads leave performance claims open.

## Short AgentX plugin comparisons

Match scheduler settings, TP, draft depth, cache capacity, GPU UUIDs, rank order and CPU sets across short replays. Before and after replay, check `GET /server_info` settings, `GET /metrics` capacity and a single active epoch in `GET /_runtime`. After probes, send `POST /reset_prefix_cache` with `{}` while idle. Require `200 {"reset":true}` and confirm the cache epoch change.

For native DeepSeek DEP4, use the [gateway runbook](deepseek-v41-agentx.md#native-dep4-gateway). Set `AGENTX_SERVER_LOG` to the matching launch log. Use its `server_ready` URL. Before replay, `capture-deepseek-v41-memory.py` checks the live commands, executable hashes, EPP mutual TLS settings, admin socket and eight loopback listeners. It verifies each child’s parent, process group and [CPU allocation](deepseek-v41-agentx.md#host-setup-launch-and-replay), including thread affinity and `cpu_sharing` fallback reasons. It rejects backend URLs, incorrect port owners and extra Envoy or EPP listeners. The native process may own unrelated sockets outside the reserved range.

Leave `AGENTX_CONCURRENCY` and `AGENTX_SCREEN_SECONDS` unset. Use `--chips 4` and the matching `--concurrency` in `score.py`.

| DEP4 comparison | Lanes | 1,200 s mode (`--screen`) | 3,600 s mode (`--require-valid`) |
| --- | ---: | --- | --- |
| Standard | 64 | `deepseek-v41-screen` | `deepseek-v41` |
| Engram with both LMCache tiers | 128 | `deepseek-v41-c128-screen` | `deepseek-v41-c128` |

Review [gateway diagnostics](deepseek-v41-agentx.md#dep4-gateway-screen) before formal qualification. A screen is ineligible for submission. Follow the [DEP4 client commands](deepseek-v41-agentx.md#host-setup-launch-and-replay) for this topology. The numeric TP example below applies to other comparisons.

Copy `benchmarks/agentx/{run-agentx.sh,pixi.toml,pixi.lock}` into an ignored directory under `artifacts/`. Symlink `benchmarks/agentx/.pixi` for offline `pixi run --no-config --locked` reuse. For DeepSeek copies, include `deepseek-v41.sh`, `capture-deepseek-v41-memory.py`, `scrape_metrics.py` and `score.py`. Use `deepseek-v41-screen` directly for standard 1,200 s DeepSeek screens. Match `--benchmark-duration`, trace, tokenizer, seed, warmup and drain across arms. Below 900 s add `--unsafe-override`, which sets `submission_valid=false`.

```bash
taskset --cpu-list "$CLIENT_CPUS" bash "$CLIENT_DIR/run-agentx.sh" \
    "$TP" "$SERVER_URL" "$SERVED_MODEL" "$RUN_DIR" &&
python3 benchmarks/agentx/score.py "$RUN_DIR" --chips "$TP" \
    --manifest "$RUN_DIR/dataset-manifest.json"
```

Compare matched finalized turns and inspect exclusions. Report warmup failures, profiling errors and drain cancellations separately. Record external GPU activity and CPU overlap by phase.

For DEP4, [compare screens](deepseek-v41-agentx.md#dep4-gateway-screen) against `68345b85a1`, `d804ae8f5f`, `6fa43988` and `2530922c`. Match conversation, turn, source trace and cached and output counts. Report uncached token ranges, boundary conventions and cohort sizes. Keep per-rank assignments, P90 and P99 TTFT and ITL, maximum TTFT and counts above 5, 10 and 20 s. Separate turns overlapping earlier acknowledged same-rank requests awaiting first content. These timestamps cannot establish wave order, remaining work or [bypass debt](lessons.md#l025--fitting-prefill-chunks-bypassed-the-fairness-limit).

## DEP4 latency diagnostic

These historical c=128 screens ran for 1,200 s each. `6fa43988` combined the revised planner and request ID lifetime fix. It finalized 6,819 profiling turns with zero errors or exclusions and full TTFT and ITL coverage. Drain cancelled two requests. Of 1,422 warmup requests, four returned HTTP 200 and `[DONE]` without content. All 8,243 assignments reconciled by rank, including two drain cancellations.

LMCache stored 286,695 pages and restored 15,642 without disk activity or transfer errors. Counters recorded 44 unadmitted pages, six partial stores, one dropped store and 43 skipped offloads.

**Matched P90 / P99 TTFT (ms).** Of 6,644 common turns, 6,558 matched on cached and output counts across all three runs. The bins use uncached tokens from `68345b85a1`.

| Tokens | Turns | `68345b85a1` | `d804ae8f5f` | `6fa43988` |
| --- | ---: | ---: | ---: | ---: |
| All | 6,558 | 832 / 8,512 | 1,517 / 9,432 | 1,017 / 10,931 |
| ≤4,096 | 5,247 | 481 / 829 | 613 / 4,733 | 518 / 2,049 |
| 4,097–8,192 | 678 | 999 / 3,282 | 3,005 / 10,936 | 1,256 / 9,015 |
| 8,193–16,384 | 326 | 6,414 / 13,824 | 4,831 / 13,533 | 4,609 / 15,036 |
| 16,385–32,768 | 162 | 6,889 / 18,724 | 6,266 / 12,169 | 6,867 / 21,517 |
| >32,768 | 145 | 12,785 / 22,928 | 12,094 / 21,119 | 15,551 / 22,445 |

Across the full runs, waits above 20 s numbered 7, 3 and 13 respectively. Nine of the last 13 occurred on rank 1. Seven returning sessions submitted requests there within 5.51 s. Excluding those seven matched triples left P99 TTFT at 8,518, 9,438 and 10,486 ms. No prompt above 32,768 uncached tokens belonged to that cluster.

CPU overlap affected 237, 204 and 110 of 237 samples respectively during the nominal profiling windows. One of 317 client samples on `6fa43988` showed a foreign 14 MiB GPU process after the cluster. These observations cannot isolate a scheduler effect.

`6fa43988` reduced P90 TTFT versus `d804ae8f5f` but trailed `68345b85a1`. Overall P99 and long-prompt P90 TTFT regressed against both.

### Two heavy ranks

**Diagnostic only.** With ≥36 decode lanes, `2530922c` skips the extra prefill hold if ≥2 ranks each exceed 2,048 runnable prefill rows. Decode debt still takes precedence. Two heavy ranks retain the 3,072-row cap. Three raise it to 4,096.

The 1,200 s screen used 128 lanes. It finalized 6,803 profiling turns with zero errors, no exclusions and full TTFT and ITL coverage. Drain cancelled four requests. Five of 1,422 warmups returned HTTP 200 and `[DONE]` without content. All 8,229 assignments reconciled by rank.

| Full screen | P90 TTFT / ITL (ms) | P99 TTFT (ms) | Maximum TTFT (s) | TTFT >5 / 10 / 20 s |
| --- | ---: | ---: | ---: | ---: |
| `68345b85a1` | 837.65 / 13.558 | 8,462 | 29.90 | 138 / 56 / 7 |
| `6fa43988` | 1,032.84 / 12.851 | 10,933 | 27.81 | 187 / 81 / 13 |
| `2530922c` | 922.11 / 13.115 | 8,147 | 23.45 | 141 / 46 / 1 |

Against `68345b85a1`, P90 TTFT rose 10.08%, ITL fell 3.27% and interactivity rose 2.41%. Against `6fa43988`, P90 TTFT fell 10.72%, ITL rose 2.06% and output throughput fell 0.86%.

**Matched P90 TTFT (ms), control → `2530922c`.** Each pair matches conversation, turn, trace, cached tokens and output count. Both turns must fall in the listed uncached range. These boundaries differ from the three-way comparison above.

| Uncached tokens | Turns | `68345b85a1` → candidate | Turns | `6fa43988` → candidate |
| --- | ---: | ---: | ---: | ---: |
| All | 6,635 | 833 → 913 | 6,686 | 1,017 → 914 |
| 0–4,095 | 5,308 | 481 → 483 | 5,349 | 521 → 485 |
| 4,096–8,191 | 687 | 1,000 → 1,146 | 690 | 1,255 → 1,147 |
| 8,192–16,383 | 325 | 6,338 → 2,216 | 329 | 4,458 → 2,203 |
| 16,384–32,767 | 168 | 7,070 → 5,769 | 169 | 7,110 → 5,759 |
| ≥32,768 | 147 | 12,627 → 13,361 | 149 | 15,363 → 13,324 |

LMCache stored 286,025 pages and restored 16,758 without disk transfers or transfer errors. Counters recorded 49 unadmitted pages, nine partial stores and 36 skipped offloads. No foreign GPU process appeared in 318 client samples. The monitor recorded 213 CPU overlap samples across the run. Historical comparisons cannot isolate the scheduling effect.

The diagnostic used a temporary checkpoint path and assigned proxies by logical CPU ID. Its AIPerf cache key changed with the path. Dataset and index bytes matched. The [canonical checkpoint](deepseek-v41-agentx.md#frozen-inputs) now contains shard 1 locally and links to shards 2–48. All 48 shard SHA-256 digests and weight version `bbee5c9d4a2a8536a77a7060d0c8b25d1f0ce089f7acd609e8edd56bd8b597ba` remain unchanged.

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

**Historical B200 diagnostic.** The comparison used tree `139abefe`, variant-specific binaries and disabled LMCache. Medians cover two blocks in opposite orders, with 12 matched batches per block. The background stream used priority 0, the device’s lowest.

| Gather variant | 4,096 rows/rank (ms) | 128-lane decode wave (ms) | Batch (ms) |
| --- | ---: | ---: | ---: |
| Original, 24 CTAs with overlap | 89.060 | 25.092 | 773.141 |
| Experimental, 24 CTAs with overlap | 90.176 | 25.179 | 775.033 |
| Experimental, inline cap 148 | 90.381 | 25.167 | 777.324 |

Keep the original kernel and overlap policy. These model timings exclude gateway and AgentX costs.
