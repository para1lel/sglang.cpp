# Performance and diagnostic checks

## AgentX performance standard

Evaluate each model and placement with its pinned AgentX workload. Match checkpoint, tokenizer, physical GPU UUIDs, rank order, and CPU placement across native Release and pinned vLLM. Both arms use GPU-resident prefix reuse. Complete affected correctness checks before timing, and seal revisions, commands, effective settings, manifests, binary hashes, and raw exports under `artifacts/`.

| Model | Formal local comparison | Runbook |
| --- | --- | --- |
| DeepSeek-V4.1-Flash | 1,048,576 ctx, full WEKA trace, TP1/DP4/EP4 on 4 B200s, 64 lanes, 3,600 s dispatch + 30 s drain | [DeepSeek AgentX](deepseek-v41-agentx.md) |
| Qwen3.8-27B-FP8 | 262,144 ctx, 256k WEKA trace, TP1 or TP2 on B200, 8 lanes/GPU, 1,800 s dispatch + 30 s drain | [Qwen AgentX 256k](../packages/model-qwen/docs/agentx-256k.md) |

Report P90 normalized interactivity, input and output tokens/s per physical chip, actual and theoretical KV hit rates, request coverage, and phase boundaries. Missing baselines, failed correctness checks, or changed workloads leave performance claims open.

## Short AgentX plugin comparisons

Use matched short replays to screen candidates while holding scheduler settings, TP, draft depth, cache capacity, GPU UUIDs, rank order, and CPU sets constant. Verify effective settings in `GET /server_info`, capacity in `GET /metrics`, and a single active epoch in `GET /_runtime` before and after replay. Start with empty resident pools (send idle `POST /reset_prefix_cache` with `{}` and require `200 {"success":true}` after probes).

Copy `benchmarks/agentx/{run-agentx.sh,pixi.toml,pixi.lock}` into an ignored directory under `artifacts/` (symlinking `benchmarks/agentx/.pixi` for offline `pixi run --no-config --locked` reuse, and copying `deepseek-v41.sh`, `capture-deepseek-v41-memory.py`, and `score.py` for DeepSeek modes; use `deepseek-v41-screen` directly for standard 1,200 s DeepSeek screens), set an identical shorter `--benchmark-duration` across arms (adding `--unsafe-override` below 900 s, which sets `submission_valid=false`), and keep trace, tokenizer, seed, warmup, and drain fixed:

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
