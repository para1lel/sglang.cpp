# Batch CUDA graphs

## Responsibilities and sources of truth

| Part | Responsibility | Source |
| --- | --- | --- |
| HTTP and scheduler | Publish model-ready jobs, admit lanes, and report step work. | [HTTP bindings](../../api-protocols/src/protocol.cpp#L418)<!-- prefix: "Server(Argum" --> · [Scheduler ABI](../include/sglang/generation_scheduler_api.h#L6)<!-- prefix: "#define SGLA" --> · [Trace](../src/batch_trace.cpp#L39)<!-- prefix: "std::cerr <<" --> |
| Decoder batch | Plan row grants, bind live state, dispatch forwards, and return winners by slot. | [Planner](../../model-qwen-decoder/src/text/decoder_batch_plan.cpp#L9)<!-- prefix: "StepPlan pla" --> · [Dispatch](../../model-qwen-decoder/src/decoder_batch_step.cpp#L190)<!-- prefix: "run = run_de" --> · [Readback](../../model-qwen-decoder/src/decoder_batch_step.cpp#L300)<!-- prefix: "void Decoder" --> |
| CUDA resources | Recover eligible graph failures and retain storage while completion is uncertain. | [Fallback](../../execution-cuda/src/cuda_resources.cpp#L627)<!-- prefix: "bool Allocat" --> · [Cleanup](../../execution-cuda/src/cuda_resources.cpp#L373)<!-- prefix: "CleanupError" --> |

## Runtime path

C++ defaults to eight lanes and 32,768 rows per step. Grant ready decode lanes up to `1 + legal MTP proposals` in admission order. Give ready prompts the remainder in order, up to each prompt end or next [checkpoint](../../sequence-cache/docs/prefix-cache.md#checkpoint-boundaries). Plain `advance` caps each prompt at one row. Zero-cap mode plans with 128 rows and reserves one per ready decoder, but execution can verify its legal proposals. [Options](../../model-qwen-decoder/include/sglang/decoder_batch.h#L61)<!-- prefix: "struct Decod" --> · [Zero-cap execution](../../model-qwen-decoder/src/decoder_batch_step.cpp#L108)<!-- prefix: "const int de" -->

HTTP order begins at model-ready publication after validation and tokenization. C++ order begins at successful admission. Restores and chunks retain order. Reused slots join the tail. Mixed steps can enqueue prefill before MTP verification. [Admission](batch-admission.md#runtime-path) · [Submission](../../model-qwen-decoder/src/decoder_batch_step.cpp#L70)<!-- prefix: "dispatch_ste" -->

`--trace-batches` reports `target_rows` and `step_budget`. Charge executed prompt rows, including the first-output row, one row per ordinary decode lane, and computed MTP verification rows. Exclude restores, full-hit scoring, draft work, commit replays, vision encoding, and emitted IDs. `prefill_rows` lists configured slots with at least four entries. `width` includes selected zero-row slots. `decode` counts executed decode lanes.

The server enables eligible ordinary replay at TP1 and TP2 and separate TP2 verification replay. `--eager` disables both independently of prefix reuse. The server accepts legacy `--batch-cuda-graphs`. C++ defaults `cuda_graphs` and `tp_verification_graphs` to `false`. [Server policy](../../api-protocols/src/protocol.cpp#L236)<!-- prefix: "body += R\"(," -->

Ordinary replay covers target-only decode, including final single-token MTP steps. Separate prefill and full-hit scoring can share the step. TP1 warms each shape before thread-local capture. Replay binds live tokens, positions, and state at fixed addresses with device page tables. It runs embedding, decoder layers and scoring. Greedy, sampled and constrained selection share row logits. [TP1 binding](../../model-qwen-decoder/src/text/decoder_graph.cpp#L122)<!-- prefix: "bool replay_" -->

B200 K0 graphs cover eligible text groups of 1–32 lanes. TP1 uses [split attention](../../ops-sm100-attention/docs/singleton-gqa-decode.md#split-kv-target-attention) when eligible. Legacy replay can decline for inadequate score capacity. TP2 requires ordered and vector GQA, valid live page tables, and joined MNNVL eligibility on both ranks. It binds one target row per lane and selects outputs outside capture. A selected eager lane makes the group eager. [TP2 layout](../../model-qwen-decoder/src/runtime/execution/tp_verify_graph.cpp#L245)<!-- prefix: "std::optiona" -->

Eligible Tensor Core FP8 ordinary decode packs each input once across 2–32 lanes in eager or replay. Balanced target projection groups hold at most eight lanes and use the existing fallback for declined rows. [Projection dispatch](../../model-qwen-decoder/src/runtime/execution/decoder_forward_layers.cpp#L471)<!-- prefix: "} else if (b" -->

Nonzero `graph_slots` and `verification_graph_slots` identify replayed logical slots only. `request_bytes` includes legacy scores. Batch scratch, graphs, and prefix storage are separate. Active steps report `workspace_bytes`, allocated `sampling_workspace_bytes` and `constraint_workspace_bytes`, and K0 `peak_request_bytes`. Batch constraint scratch uses 24,576 bytes for IDs and scores or 552,256 bytes with the wide mask. Each selection uploads at most 16,384 ID bytes or a 31,040-byte mask. Host inputs stay live through the step, with [separate per-row inputs](../../model-qwen/docs/mtp.md#constraints-and-failure-behavior) for speculative constraints. [Scratch](../../model-qwen-decoder/src/decoder_constraint.cpp#L21)<!-- prefix: "std::size_t " -->

### TP2 target verification graph

On eligible B200 TP2, 1–4 lanes replay 1–5 contiguous verification rows each, including sampled groups and mixed row counts. Complete packed greedy groups use 8 lanes (M40) or 16 (M80). All-sampled unconstrained groups can join 5–16 lanes despite shorter proposal counts or final packets. GQA and head scoring keep four-lane packet boundaries. Capture uses one-shot MNNVL through 51 rows and two-shot at 52–80 with enough workspace and kernel residency. Both ranks need matching layouts, live GQA pages and GDN bindings, vector GQA, and the 262,144-token split policy. Constraints and forced eager selection bypass capture. [Group layout](../../model-qwen-decoder/src/runtime/execution/tp_verify_graph.cpp#L219)<!-- prefix: "std::optiona" -->

The resident stream pair caches shapes. Replay refreshes tokens, rotary positions, page maps and recurrence bindings. Capture runs target forward. Proposal, scoring, sampling, acceptance, commit and repair run outside capture. Clean decline uses eager forward. Partial submission failures fail the transport and retain resources through safe cleanup. [Replay](../../model-qwen-decoder/src/runtime/execution/tp_verify_graph.cpp#L819)<!-- prefix: "bool replay(" -->

### Eager TP2 singleton verification

On B200 TP2, an unbound greedy singleton with 3–5 target rows and Tensor Core vocabulary scratch can write packed FP8 directly. Both ranks need Tensor Core projections and no external packed buffer. Sampling, constraints and requested logits or logprobs bypass this route. Healthy eager MNNVL can fuse reduction, RMSNorm and quantization with BF16 rounding, E4M3 values and FP32 scales. Clean transport decline uses allreduce and local fused preparation. [Selection](../../model-qwen-decoder/src/runtime/execution/decoder_forward_tp.cpp#L293)<!-- prefix: "const bool n" -->

<a id="eight-row-tp2-draft-repair"></a>

### TP2 draft repair

After eager or replayed target commit, both ranks repair their own draft KV in proposal-depth order using their bound rounds. [Ranked draft state](../../parallel-runtime/docs/serving/tp2.md#two-rank-wide-verification) · [Repair](../../model-qwen-decoder/src/decoder_tp.cpp#L270)<!-- prefix: "void Decoder" -->

## Resident memory admission

HTTP checks each rank's fixed limit and live general-arena headroom after shared workspace allowance. The C++ `DecoderBatchOptions::resident_memory_limit` can lower the per-rank limit in bytes. Row and lane caps apply independently. Requests reserve encoded or expanded prompt length plus output budget minus one. The prefix pool covers page-rounded target and draft KV. General memory covers page tables, GDN, workspaces, verifier and media state. Zero output without scoring skips reservation. [Rank-local budget](../../sequence-cache/docs/serving/request-memory.md#per-rank-resident-admission) · [Charge](../../model-qwen-decoder/src/runtime/model/qwen_request.cpp#L107)<!-- prefix: "std::size_t " -->

Clip implicit chat budgets to the largest all-rank fit. Fixed-capacity explicit refusal returns HTTP 413. Temporary shortage preserves the budget. Retry the oldest eligible prefix admission first while peers advance. Exhausted retries or recoverable admission OOM return 503. Capacity errors precede SSE headers. C++ exposes `DecoderCapacityError::retryable()`. Terminal CUDA errors or failed drain disable the batch and fail current jobs. [Retry](../src/batch_service_cache.cpp#L117)<!-- prefix: "bool BatchSe" --> · [HTTP failures](../../api-protocols/docs/http-server.md#completion-streams)

## Constraints and failure behavior

TP1 graph identity includes width and ordered split/paged lane positions. Sparse slots can rebind after retirement. Prefill stays outside the executable. [Binding](../../model-qwen-decoder/src/text/decoder_graph.cpp#L155)<!-- prefix: "auto* slot =" --> · [Former packed K0 rules](https://github.com/para1lel/sglang.cpp/blob/6debe50edccdeda34ff307235ed38e74b6b8f2ee/docs/batch-graphs.md#constraints-and-failure-behavior)

Batch execution owns the winner pin from first eligible use. Clean OOM keeps per-lane reads. Other errors reach batch recovery. Drain the stream and destroy graphs before freeing the pin. A rejected release retains ownership for retry. [Allocation](https://github.com/para1lel/sglang.cpp/blob/93648269d852e0fee78f7af4d1c3ffe4897aa361/src/decoder_resources.cpp#L556)<!-- prefix: "TextLogitCan" --> · [Retry](../../execution-cuda/src/cuda_resources.cpp#L92)<!-- prefix: "static void " -->

Legacy long-score OOM forces eager when the affected request needs scores. Slot reuse restores eligibility. Width-local scratch OOM or eligible capture, instantiation or synchronous launch rejection can disable one width. End capture, drain, and destroy handles before eager fallback. Target-only errors outside graph or [prefix recovery](../../sequence-cache/docs/prefix-cache.md#constraints-and-failure-behavior) disable the batch. Invalid token selections retire only their lane. Retain resources while completion is uncertain. [Recovery](../../model-qwen-decoder/src/decoder_batch_step.cpp#L605)<!-- prefix: "} catch (con" -->

### Score-backed singleton GQA decode

See [singleton dispatch and score storage](../../ops-sm100-attention/docs/singleton-gqa-decode.md#generic-sm100-singleton).

### Page-parallel GQA decode

Generic SM100 width-one replay selects page-parallel attention with live positions at 1,536–2,560 visible tokens. Scratch needs 495,360 of 496,640 logits bytes. The 128-token partials merge in FP32 before BF16 rounding. Out-of-window positions or insufficient scratch use ordered replay. Nonfinite scores or invalid merged mass or numerators trigger ordered recomputation for the affected head and tile within the node. Reduction can change logits or IDs. [Dispatch](../../ops-sm100-attention/docs/singleton-gqa-decode.md#generic-sm100-singleton) · [Merge guard](../../ops-sm100-attention/src/mxfp8_gqa.cu#L603)<!-- prefix: "const bool i" -->

### Packed paged GQA decode

[Former packed K0 dispatch and bindings](https://github.com/para1lel/sglang.cpp/blob/6debe50edccdeda34ff307235ed38e74b6b8f2ee/docs/batch-graphs.md#packed-paged-gqa-decode)

### Legacy narrow paged GQA decode

Legacy width 2–4 graphs append, attend and gate per lane. Split at 8,192–16,384 visible tokens. Use ordered scoring and replay elsewhere. Sixteen partitions use 399,360 of 496,640 logits bytes. The FP32 merge rounds to BF16. Nonfinite scores, visible V scale above 160, or invalid partials or merge trigger ordered FP64 replay per affected head. [Bounds](../../ops-sm100-attention/src/text/gqa/device_geometry.cu#L22)<!-- prefix: "SGLANG_GQA_H" --> · [Head replay](../../ops-sm100-attention/src/text/gqa/paged_decode.cu#L224)<!-- prefix: "__device__ v" --> · [Pinned launch geometry](https://github.com/para1lel/sglang.cpp/blob/667633240f097f63823274c735dfcec8f2d21799/packages/generation-scheduler/docs/batch-graphs.md#legacy-narrow-paged-gqa-decode)

## Verification

- On reserved B200s, follow the [batch runbook](../tests/batch/README.md) with Release and `--mxfp8-gqa-check=y --batch-graph-lanes=y`. Compare greedy IDs and full BF16 rows at eligible widths 1–32. Cover sparse rebind, cancellation, score-scratch decline and cleanup. Run CPU mask rejection for zero-budget slots. Check both page-parallel and narrow window edges and adjacent lengths with FP64 packed-KV controls. Include remaps, overflow fallback, unaffected heads, and boundaries near 2,047 and 5,120. [Attention checks](../../ops-sm100-attention/docs/singleton-gqa-decode.md#verification) · [Packed drift](../../ops-sm100-attention/docs/long-paged-decode.md#packed-route-drift-evidence)
- Compare default and `--eager` [K0 streams](../../model-qwen/docs/development.md#streaming-verification) for greedy and seeded IDs, text, finish and usage. Match masks to launches and require zero eager replay. Check [wide K0](../tests/batch/README.md#wide-k0-serving) at 16 and 32 lanes, narrower reuse and slot 31. Compare width-two TP2 HTTP separately from direct TP2 widths 8, 16 and 32. [Pinned K0 evidence](https://github.com/para1lel/sglang.cpp/blob/667633240f097f63823274c735dfcec8f2d21799/packages/generation-scheduler/docs/batch-graphs.md#verification)
- Run [MTP graph checks](../../model-qwen/docs/mtp.md#verification-graph-checks). Compare both ranks' KV, GDN, hidden and residual state, proposals, winner scores and continuation IDs. Cover acceptance, forced rejection, mixed depths and slot reuse. Require 127 fused sites per rank for eligible 3–5-row eager singletons and the two-lane ten-row control. Require zero for two-row, sampled and scored singleton controls.
- Use [grouped head checks](../../model-qwen-decoder/tests/decoder/README.md#grouped-decode-lm-head) for BF16, greedy and seeded parity and one winner copy per eligible group. Require lane copies for pin OOM, diagnostic, sampled or constrained rows. Include [rejected pin release](../../model-qwen/docs/lessons.md#l010--rejected-packed-winner-pin-release).
- Run [scheduler admission](../tests/batch/README.md#scheduler-admission) for caps, FIFO, reuse, row counts and peer progress after recoverable OOM. Terminal faults yield 500 for fresh completions and 503 for readiness with unchanged health limits. Check reuse under Compute Sanitizer.

### Capture and replay diagnostics

On a reserved B200, compare default replay and `--eager` in the same binary with fixed inputs, active lanes, prefill schedule and prefix reuse. Time capture and isolated replay separately. Verify widths in untimed traces. For divergent IDs, compare full BF16 logits and winner margins on the first differing common-history step.
