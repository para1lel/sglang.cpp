# Performance and diagnostic checks

## AgentX performance standard

AgentX 256k is the repository’s formal performance benchmark. Use Qwen3.8-27B-FP8 and GPU-resident prefix reuse on both native and pinned vLLM. Match checkpoint, tokenizer, B200 devices and pinned replay inputs. [Frozen inputs](../packages/model-qwen/docs/agentx-256k.md#frozen-inputs) · [Run matrix](../packages/model-qwen/docs/agentx-256k.md#run-matrix)

Build the native Release server and run the reference in its separate environment. Record the exact revisions, effective configurations, artifact hashes, GPU UUIDs and CPU sets. Include the active plugin versions and the manifest used for the native arm. Complete the affected correctness checks before measuring. [Host build](../README.md#build-on-the-project-host) · [Development workflow](../packages/model-qwen/docs/development.md#development-workflow)

Use the pinned AgentX client for the 1,800-second closed-loop replay at eight live agent clients per GPU. Follow the documented setup, warmup, dispatch and drain boundaries. Report P90 normalized interactivity, input and output tokens per second per chip, actual and theoretical KV hit rates and request coverage. [Execution](../packages/model-qwen/docs/agentx-256k.md#execution) · [Scoring and evidence](../packages/model-qwen/docs/agentx-256k.md#scoring-and-evidence) · [Archived results](../packages/model-qwen/docs/agentx-256k.md#timed-agentx-results)

## Short AgentX plugin comparisons

Use matched short replays to screen plugin candidates. Keep scheduler code and settings fixed. Match model, TP, draft depth, cache capacity, GPU UUIDs, rank order and CPU placement. Retain each candidate's source revision, executable, manifest, resolved plugin libraries and their hashes in immutable run artifacts. Verify effective settings in `/server_info` and cache capacity in `/metrics`. [Server information](../packages/api-protocols/docs/native-model-info.md#server-information) · [Capacity checks](../packages/model-qwen/docs/development.md#development-workflow)

Launch each candidate with `--plugin-manifest`, or reload its manifest after the previous replay drains and the runtime is idle. Use immutable library paths and distinct versions for replacement plugins in a reload. Wait for `/ready` and an active `/_runtime` epoch with the intended package versions. Require a new epoch after reload. Capture `/_runtime` before and after each replay to verify that it ran in one epoch. [Plugin loading and reload](plugins.md#load-drain-and-update) · [Readiness](../packages/http-transport/docs/http-server.md#readiness) · [Runtime feedback](../packages/http-transport/docs/http-server.md#real-traffic-feedback)

From the repository root, copy the wrapper and both Pixi files into an ignored directory for the comparison.

```bash
mkdir -p artifacts/agentx-256k
CLIENT_DIR=$(mktemp -d "$PWD/artifacts/agentx-256k/short-client.XXXXXX")
cp benchmarks/agentx/{run-agentx.sh,pixi.toml,pixi.lock} "$CLIENT_DIR/"
```

In the copy, replace `--benchmark-duration 1800` with the same shorter duration for every arm. Below 900 seconds, add `--unsafe-override` to the copied AgentX command. With that override, dispatches below the pinned client's duration floor carry `submission_valid=false`. Keep the other replay options fixed. [Wrapper duration](../benchmarks/agentx/run-agentx.sh#L42)<!-- prefix: "--benchmark-" --> · [Harness pin](../benchmarks/agentx/pixi.toml#L10)<!-- prefix: "agentx-harne" -->

Start each arm with empty resident prefix pools. After cache-populating probes, send `POST /reset_prefix_cache` with `{}` after readiness and while idle. Require HTTP 200 with `{"success":true}`. Verify GPU prefix reuse is enabled and LMCache is disabled. [Idle reset](../packages/api-protocols/src/prefix_controls.cpp#L284)<!-- prefix: "void Connect" --> · [Server information](../packages/api-protocols/docs/native-model-info.md#server-information)

Keep the pinned trace, tokenizer, seed, warmup and drain settings. Sample cache counters at phase boundaries. Compare counter deltas across arms. Use the same client CPU set and a new `RUN_DIR` for each arm. [Execution and prerequisites](../packages/model-qwen/docs/agentx-256k.md#execution)

```bash
taskset --cpu-list "$CLIENT_CPUS" bash "$CLIENT_DIR/run-agentx.sh" \
  "$TP" "$SERVER_URL" "$SERVED_MODEL" "$RUN_DIR" &&
python3 benchmarks/agentx/score.py "$RUN_DIR" --chips "$TP" \
  --manifest "$RUN_DIR/dataset-manifest.json"
```

Retain the copied client files, commands, phase timestamps, raw exports, dataset manifest and scores. Inspect harness violations, scorer coverage and exclusions even when both commands succeed. Report P90 normalized interactivity and input and output throughput per chip. Include actual and theoretical KV hit rates and the observed profiling span. Use matched finalized turns to attribute changes in cache reuse. Label short-run results as diagnostics. [Scoring and evidence](../packages/model-qwen/docs/agentx-256k.md#scoring-and-evidence)

## Streaming diagnostics

Use one monotonic clock to capture submission, headers, output frames, terminal usage and EOF. Read token counts from usage or diagnostic IDs. Exclude keepalive comments and empty events from counts. Record how the provider groups output into frames and when the first visible text arrives. [Qwen completion streams](../packages/api-protocols/docs/http-server.md#completion-streams)

| Metric | Definition |
| --- | --- |
| TTFT | Time from submission to the first output token, including queueing and prefill. Unavailable for zero output tokens. |
| TPOT | Time from first to last output token divided by the number of output tokens minus one. Unavailable for fewer than two tokens. |
| End-to-end latency | Time from submission to the terminal response. |

## Operator qualification

Compare outputs and state with an independent mathematical reference under the operator’s established error criteria. Check causality where the operation uses token history, and model quality on frozen inputs and shared token histories. Record free-running divergence separately. Require bitwise equality for copied bytes, exact replay and comparisons that preserve arithmetic.

Use repeated matched measurements to select the fastest validated implementation per supported case. Use validated fallbacks where shape, device or resources prevent the primary route. Freeze diagnostic inputs and numerical expectations before comparing candidates.

## Correctness, memory, and diagnosis

Run correctness checks separately from timed runs when instrumentation affects latency. Record post-load and peak HBM, capacity and headroom, initial cache state, evictions, replay and reclamation. Collect kernel, scheduler, queue and utilization diagnostics separately and record how they were collected. [Qwen checks](../packages/model-qwen/docs/performance.md)

Retain the run manifest, commands, environment, fixture hashes, raw samples and failures in ignored `artifacts/` storage. Record a missing counter as unavailable. A missing baseline, failed correctness check or changed workload leaves the performance claim open. The host’s [runtime feedback](../packages/http-transport/docs/http-server.md#real-traffic-feedback) can help attribute changes to a deployment epoch. Formal measurements still use the pinned replay and its scoring rules.
