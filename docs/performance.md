# Performance and diagnostic checks

## AgentX performance standard

Evaluate each model and placement with its pinned AgentX workload. Match checkpoint, tokenizer, physical GPU UUIDs, rank order, and CPU placement across native Release and pinned vLLM. Both arms use GPU-resident prefix reuse. Complete affected correctness checks before timing, and seal revisions, commands, effective settings, manifests, binary hashes, and raw exports under `artifacts/`.

| Model | Formal local comparison | Runbook |
| --- | --- | --- |
| DeepSeek-V4.1-Flash | 1,048,576 ctx, full WEKA trace, TP1/DP4/EP4 on 4 B200s, 64 lanes, 3,600 s dispatch + 30 s drain | [DeepSeek AgentX](deepseek-v41-agentx.md) |
| Qwen3.8-27B-FP8 | 262,144 ctx, 256k WEKA trace, TP1 or TP2 on B200, 8 lanes/GPU, 1,800 s dispatch + 30 s drain | [Qwen AgentX 256k](../packages/model-qwen/docs/agentx-256k.md) |

Report P90 normalized interactivity, input and output tokens/s per physical chip, actual and theoretical KV hit rates, request coverage, and phase boundaries. Missing baselines, failed correctness checks, or changed workloads leave performance claims open.

## Short AgentX plugin comparisons

Match scheduler settings, TP, draft depth, cache capacity, GPU UUIDs, rank order and CPU sets across short replays. Before and after replay, check `GET /server_info` settings, `GET /metrics` capacity and a single active epoch in `GET /_runtime`. After probes, send `POST /reset_prefix_cache` with `{}` while idle. Require `200 {"reset":true}`.

For native DeepSeek DEP4, use the [gateway runbook](deepseek-v41-agentx.md#native-dep4-gateway). Set `AGENTX_SERVER_LOG` to the matching launch log. Use its `server_ready` URL. Before replay, `capture-deepseek-v41-memory.py` checks the live commands, executable hashes, EPP mutual TLS settings, admin socket and eight loopback listeners. It rejects backend URLs, incorrect port owners and extra Envoy or EPP listeners. The native process may own unrelated sockets outside the reserved range.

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

Compare matched finalized turns to attribute cache-reuse changes, inspect exclusions, and label short runs as diagnostics.

## Streaming diagnostics

Capture submission, headers, frames, terminal usage, and EOF on one monotonic clock, excluding keepalive comments and empty events.

| Metric | Definition |
| --- | --- |
| TTFT | Submission to first output token, including queueing and prefill (N/A for 0 output tokens). |
| TPOT | First to last output token divided by `(output_tokens - 1)` (N/A for <2 tokens). |
| End-to-end latency | Submission to terminal response. |

## Operator qualification

Compare outputs and state against an independent higher-precision mathematical reference or matching public upstream operator under established tolerances. Check causality on history-dependent ops and model quality on frozen teacher-forced histories (record free-running divergence separately). Require bitwise equality for copied bytes, exact replay, and arithmetic-preserving rewrites. Select the fastest validated route via repeated matched measurements, keep validated fallbacks for declined shapes/resources, and run instrumentation or correctness checks separately from timed runs.
