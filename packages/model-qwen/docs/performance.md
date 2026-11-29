# Qwen performance and diagnostic checks

Follow the [AgentX performance standard](../../../docs/performance.md#agentx-performance-standard) and the [Qwen runbook](agentx-256k.md) for the formal comparison.

## GQA cache comparison

Native [MXFP8 GQA](development.md#p2-gqa-cache-contract) uses E4M3 payloads with
E8M0 scales per 32 channels. The pinned vLLM comparison uses `fp8_e4m3` and plain
E4M3 GQA dispatch. It defaults the per-tensor K and V scales to `1.0` when the
checkpoint supplies neither. This checkpoint has no attention scales.
[vLLM cache setting](https://github.com/vllm-project/vllm/blob/81a8cb063e6247fe254d7caf7e98a6691d71022a/vllm/config/cache.py#L251)<!-- prefix: "CUDA 11.8+ s" -->

Record the actual KV format and scale policy, Q dtype and scaling, attention
backend and fallback, and GDN state dtypes. Match GDN dtypes for controlled
comparisons and record FP8 weight scales separately. Compare logits and output
IDs on shared histories for diagnosis. [vLLM scale initialization](https://github.com/vllm-project/vllm/blob/81a8cb063e6247fe254d7caf7e98a6691d71022a/vllm/model_executor/layers/quantization/kv_cache.py#L118)<!-- prefix: "elif layer.k" -->

## Streaming diagnostics

Apply the shared [streaming diagnostics](../../../docs/performance.md#streaming-diagnostics) to Qwen output frames. Capture `[DONE]` for protocols that emit it. [Text verification](../../api-protocols/docs/text-serving.md#verification) · [Completion streams](../../api-protocols/docs/http-server.md#completion-streams)

## Native diagnostics

### GPU pool engineering checks

Use the [prefix cache fixtures](../../sequence-cache/docs/prefix-cache.md#verification) at TP1 and TP2. Check cold prefill, HBM-only reuse, mixed-tier restore, and CPU reload on the same token history. Hold one TP2 STORE reply to verify that the backup stays pending until both ranks acknowledge it.

Check physical device allocations and frees in the server and daemon from readiness to shutdown start. Count IPC maps and module-static symbols separately. Retain the route receipts and exported trace.

### Operator qualification

Apply the shared [operator qualification](../../../docs/performance.md#operator-qualification) to each supported Qwen shape and execution path. Keep one production implementation per case.

### Fused FP8 decode

Match BF16 logits and IDs with native controls. Compare eager, fresh graphs, and reused graphs at matching visible lengths and KV capacities. Cover exact and direct GQA bounds, groups of two through five, mixed steps, [packed K0 buckets](../../generation-scheduler/docs/batch-graphs.md#packed-paged-gqa-decode), and shape and alignment fallbacks.

Compare fused SwiGLU BF16 results with identical and disjoint gate and up output spans. Require `cudaErrorInvalidValue` before launch for identical gate and up spans in fallback, partial output overlaps, and output overlaps with inputs.

### Exact decode bandwidth

Match BF16 projections, E4M3 payloads, and FP32 scales bitwise against the native control. Include nonfinite inputs, shape and alignment fallbacks, and fresh and reused graphs. Compare full logits and greedy IDs on shared histories. Run the [MTP checks](mtp.md#verification).

### Chunked prefill

Run the [prefill checks](development.md#chunked-prefill-verification). Match exact-policy BF16 logits, KV, and GDN state with row-wise control. Measure device prefill through the operation before the first LM head and measure HTTP TTFT separately. Record tiles, tails, active lanes, and decode gaps.

Record peak HBM and [logical workspace and request bytes](../../execution-cuda/docs/native-prefill-workspace.md#constraints-and-failure-behavior). Record pool used and reserved bytes after synchronization. Require zero live scratch after retirement, including recovered free-enqueue failures. Use a fresh process for cold allocation timing.

### FP8 tensor-core prefill

Use `--mtp-steps 0` for the native control. Compare reordered arithmetic with an independent reference and require bitwise parity for exact projections and arithmetic-preserving fusions. Cover chunks, tails, mixed steps, unsupported dispatch, raw MXFP8 exponents 0 and 255, page crossings, and eager and graph decode. For changed fusions, verify staged values and committed state, including positive MTP depth. [Projection checks](../../ops-sm100/docs/fp8-prefill-projections.md#verification) · [GQA checks](../../ops-sm100-attention/docs/flash-prefill.md#verification)

For cross-policy diagnostics, compare logits on identical token histories and prefill boundaries. After greedy divergence, use shared teacher-forced tokens. Report logit error, ranks, winner margins, labeled-token NLL, and first divergence. Run [serial tile checks](../../api-protocols/docs/text-serving.md#serial-prefill-verification) before timing.

### Native concurrent workloads

Verify offered and observed concurrency, streamed output, decode width, and graph replay under the fixed scheduler. Use [streaming checks](development.md#streaming-verification) and [wide decode checks](../../ops-sm100-attention/docs/long-paged-decode.md#verification).

### Native MTP

Run [MTP verification](mtp.md#verification). Compare with `--mtp-steps 0` at the same width and measure K0 graph replay separately. Match prompt IDs, arrivals, budgets, stops, and precision. Disable tracing and `--top-logits` for timing. Alternate arms and report samples, medians, ranges, and paired ratios.

For layer-major verification, keep depth fixed against a row-wise control. For tiled draft seeding, keep verifier and depth fixed. Time target prefill and draft seeding through workspace release before the first LM head. Include short, boundary, and long prompts. [Graph limit](mtp.md#target-verification-graph)

In separate `--trace-batches` runs, require `accepted ≤ compared ≤ drafted` and `drafted ≤ rounds × K`. A first mismatch counts as compared. Zero or one output requires zero drafts. With normal completion, consumed decode rows equal committed outputs minus the initial token. Computed or replayed rows can exceed consumed rows. Report accepted/drafted and accepted/rounds for positive denominators. [Batch trace](../../generation-scheduler/src/batch_trace.cpp#L11)<!-- prefix: "void trace_v" -->

## Correctness, memory, and diagnosis

Run [native correctness checks](development.md#verification) separately from timed runs when instrumentation affects latency. Record HBM after load and peak, capacity and headroom, initial cache state, evictions, replay, and reclamation. [Sampling](../../api-protocols/docs/text-serving.md#verification) · [Constraints](../../api-protocols/docs/text-serving.md#finite-choice-verification) · [Multimodal](../../model-qwen-decoder/docs/multimodal-decoder.md#verification)

Collect kernel, scheduler, queue, and utilization diagnostics separately. Record the collection method and link each change to its measured bottleneck. [Native scheduler samples](../../sequence-cache/docs/prefix-cache.md#native-http-controls)

Retain the run manifest, commands, environment, fixture hashes, raw samples, and failures in ignored `artifacts/` storage. A missing counter is unavailable. A missing baseline, failed correctness check, or changed workload leaves that performance claim open.

The campaign directory `artifacts/pool-w6/campaign/official-b0596c25eab5-59748dd6424d/` contains the saved streams, clock receipts, and placements. The independent replay record is `artifacts/pool-w6/verification/audit-formal-digest-b0596c25eab5.json`.