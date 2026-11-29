# Performance and diagnostic checks

## AgentX performance standard

AgentX 256k is the repository’s formal performance benchmark. The current comparison uses Qwen3.8-27B-FP8 with LMCache and pinned vLLM with Simple KV Offload at TP1 and TP2 on matching B200 devices. Use the same checkpoint, tokenizer and pinned replay inputs. [Frozen inputs](../packages/model-qwen/docs/agentx-256k.md#frozen-inputs) · [Run matrix](../packages/model-qwen/docs/agentx-256k.md#run-matrix)

Build the native Release server and run the reference in its separate environment. Record the exact revisions, effective configurations, artifact hashes, GPU UUIDs and CPU sets. Include the active plugin versions and the manifest used for the native arm. Complete the affected correctness checks before measuring. [Host build](../README.md#build-on-the-project-host) · [Development workflow](../packages/model-qwen/docs/development.md#development-workflow)

Use the pinned AgentX client for the 1,800-second closed-loop replay at eight live agent clients per GPU. Follow the documented setup, warmup, dispatch and drain boundaries. Report P90 normalized interactivity, input and output tokens per second per chip, actual and theoretical KV hit rates and request coverage. [Execution](../packages/model-qwen/docs/agentx-256k.md#execution) · [Scoring and evidence](../packages/model-qwen/docs/agentx-256k.md#scoring-and-evidence) · [Timed results](../packages/model-qwen/docs/agentx-256k.md#timed-agentx-results)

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
