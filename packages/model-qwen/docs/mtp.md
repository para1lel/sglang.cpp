# Native MTP

Multi-token prediction (MTP) verifies greedy draft proposals against the target model in causal order. The target can select greedily or sample.

## Responsibilities and sources of truth

| Part | Responsibility | Source |
| --- | --- | --- |
| Entry points | Select proposal depth and request options. | [Server](../../api-protocols/src/protocol.cpp#L418)<!-- prefix: "Server(Argum" --> · [Generator](../../model-qwen-decoder/apps/generate_model.cpp#L178)<!-- prefix: "arguments.op" --> |
| Round | Draft, score, and commit the accepted prefix and any correction or bonus. | [Proposals](../../model-qwen-decoder/src/decoder_verify.cpp#L184)<!-- prefix: "bool MtpRoun" --> · [Commit](../../model-qwen-decoder/src/decoder_verify.cpp#L297)<!-- prefix: "bool MtpRoun" --> |
| Verifier | Process causal rows by layer and commit consumed state. | [Forward](../../model-qwen-decoder/src/decoder_verify.cpp#L904)<!-- prefix: "bool Decoder" --> · [State commit](../../model-qwen-decoder/src/runtime/execution/decoder_verify_workspace.cpp#L416)<!-- prefix: "void TargetV" --> |

## Runtime path

The server and generator default to `--mtp-steps 4` (K4), accept 0–4 and alias `--mtp-k`. C++ defaults to K0 and selects depth per lane. Positive depth applies to eligible requests at capacities 1–32, including greedy [token logprobs](../../api-protocols/docs/native-generate.md#token-logprobs). Pointwise scoring uses K0. `Decoder::generate` uses one lane for MTP. Lanes own target state, draft MXFP8 KV, verifier storage, and can [restore paired prefixes](../../sequence-cache/docs/prefix-cache.md#checkpoint-compatibility-and-resume). TP2 shards draft weights and KV across both ranks. [C++ options](../include/sglang/decoder.h#L64)<!-- prefix: "int mtp_step" -->

B200 prompt tiles reach 1,024 rows, with a 128-row cap on other devices. Single rows or insufficient scratch use scalar prefill. Seed joins the final-normalized target row with the next prompt embedding and media coordinates. Two normalizations, FC/KV projection and key rotation precede the MXFP8 append. Seed omits query projection, attention, MLP and scoring. [Draft input](../../model-qwen-decoder/src/decoder_prefill.cpp#L206)<!-- prefix: "seed.seed_dr" --> · [Draft seed](../../model-qwen-decoder/src/text/draft_projection.cpp#L658)<!-- prefix: "void MtpDraf" -->

For B200 Tensor Core prompts ≥4,096, TMA seed FC supports 64–128 rows at 10,240×5,120 channels. It needs 16-byte-aligned inputs and weights, 4-byte-aligned output, image, tensor maps and shared memory. Clean decline uses 32×64 WMMA. Ineligible FC uses SIMT, which can change drafts. At that width and 16-byte alignment, SIMT groups 32–128 packed rows by four with scalar tails. B200 multirow seed prepares FP8 in ≤128-row slices, projects K/V in separate grid banks, then normalizes, rotates and appends once per request tile. Other devices and single rows process each slice separately. [FC dispatch](../../ops-sm100/src/text/draft_seed_fc.cu#L136)<!-- prefix: "cudaError_t " --> · [Seed scratch](../../execution-cuda/docs/native-prefill-workspace.md#seed-scratch)

The last prompt row scores the first output. It and that token start drafting at `L-1`. Later proposals use the preceding draft's normalized row and ID. Drafting synchronizes before reading winners and BF16 retries. [Draft attention and heads](../../api-protocols/docs/native-model-info.md#draft-attention)

### Draft winner readback

B200 shares two argmax launches across 2–4 unconstrained lanes with pinned mappings. The second writes winners directly, preserving ties and nonfinite handling. Capture reuses mappings and eager can allocate them. Missing mappings, singletons, constraints and other devices use per-lane selection and copy. CUDA submission errors propagate. [Dispatch](../../model-qwen-decoder/src/decoder_mtp.cpp#L281)<!-- prefix: "void MtpDraf" -->

### Target round

Start with the last committed token. Proposals are capped by K, remaining outputs minus one, and granted rows minus one. One row allows zero proposals. One output left uses eager decode. Zero budget without scoring allocates no request state. [Assignment](../../model-qwen-decoder/src/decoder_batch_step.cpp#L157)<!-- prefix: "void Decoder" -->

Ordinary packets interleave up to four lanes and 20 causal rows. B200 BF16 heads can stage 2–80 normalized rows and write each logits row directly. Joined packets all need staging. Clean declines use packet scoring. Serial callers can request raw BF16 logits. Eligible greedy rounds use the [certified head](../../api-protocols/docs/native-model-info.md#certified-tensor-core-target-head). [BF16 dispatch](../../model-qwen-decoder/src/decoder_verify.cpp#L500)<!-- prefix: "bool score_w" -->

B200 greedy K4 can join adjacent packets of 8/16/32 lanes (40/80/160 rows), limited to 8/16 lanes on TP2. Each lane needs five granted and remaining rows, with no constraints or raw logits. TP2 greedy logprobs stay packet-local. TP2 can join 5–16 uniformly sampled unconstrained lanes across unequal depths, in slot order. Acceptance and commit remain packet-local. [Wide FP8](../../ops-sm100/docs/fp8-prefill-projections.md#multi-lane-target-verification) · [Long GQA](../../ops-sm100-attention/docs/singleton-gqa-decode.md#tensor-core-reads-across-long-k4-packets) · [Compact GDN](../../ops-sm100/docs/gdn-prefill.md#grouped-target-verification)

Commit matching proposals, then a correction on first mismatch or a bonus after full acceptance, subject to stop and budget. Stop wins over length. Commit retains only consumed [ReplaySSM](../../ops-sm100/docs/gdn-decode.md#runtime-path) and target KV rows. Causal bounds hide rejected slots until overwritten. Draft KV rewinds to the round start and continuing lanes rebuild accepted rows from target-normalized rows. C++ reads `token` then `extra_token_count` entries of `extra_tokens`. `extra_token` mirrors the first extra. HTTP publishes after commit and checks cancellation between IDs. [Step delivery](../../api-protocols/docs/native-generate.md#text-stops) · [Output buffering](../../api-protocols/docs/http-server.md#bounded-decode-output)

### Target verification graph

TP1 can replay mixed-depth and packed groups through 32 lanes. Split GQA spans 262,144 tokens. Direct attention retains its inline score guard. Unpacked 8×5 joins both long-attention groups when all 40 rows qualify and both use 16 splits. Shapes warm eagerly, track up to 16 entries, and share scratch sized for the largest capture. Replay refreshes tokens, rotary positions, pages and ReplaySSM bindings. Drafting, scoring, readback and commit run outside replay. TP1 can fall back to packets. TP2 sampled joins retain a wide eager forward on decline. [TP2 graph eligibility](../../generation-scheduler/docs/batch-graphs.md#tp2-target-verification-graph)

`verification_graph_slots` reports logical MTP replay slots in step stats, `/stop_profile` and nonzero batch traces. `graph_slots` reports ordinary decode. `--eager` zeros both masks. C++ TP2 uses `tp_verification_graphs`.

### Sampled MTP

Active [penalties](output-penalties.md) or [logit bias](../../api-protocols/docs/serving/openai-logprobs.md#logit-bias) select K0. Positive minimum masks EOS per row and selects K0 for constraints or raw top logits. The [sampler](../../api-protocols/docs/text-serving.md#sampling) draws from the filtered target law with resolved seed and prospective output index, including the first output. It emits that draw, accepting the greedy proposal when IDs match. Discarded rows leave their indices available. Identical effective rows and sampler inputs match K0.

Unconstrained BF16 samples skip greedy reduction without an active minimum mask or logprobs. Packet sampling shares five launches and reuses head staging. Single rows or insufficient multirow space use scalar scratch or one staging slot. Nonempty packets missing both return `cudaErrorInvalidValue` before submission. [Sampler dispatch](../../model-qwen-sampling/src/decoder_sampling.cu#L417)<!-- prefix: "cudaError_t " -->

### Constrained MTP

Draft from the committed cursor with a private cursor and each row's remaining budget. A terminal proposal skips the bonus row. Target rows use [ordinary selection](output-constraints.md#selection-and-finish) for each candidate prefix. Only emitted IDs advance the live cursor.

## Constraints and failure behavior

Verifier storage reserves up to K+1 rows within initial budget minus one and step cap. Constraints stage 16,384 pinned bytes for IDs or 31,040 for a mask per row. Batches reject top logits. Recoverable failures drain. Binding upload failure follows speculative step recovery. TP1 setup fallback requires ended capture, drained stream and successful handle cleanup. Launch or uncertain cleanup disables the batch and retains storage. Seed advances on append submission. Later preparation failure flushes ready rows where possible. Draft preparation, projection or append failure marks draft failed. Target normalization failure leaves that flag clear when the flush succeeds. [Seed failure](../../model-qwen-decoder/src/text/draft_projection.cpp#L716)<!-- prefix: "append_prepa" --> · [Graph recovery](../../execution-cuda/src/cuda_resources.cpp#L656)<!-- prefix: "bool Allocat" -->

An invalid constrained draft winner ends proposing. A consumed invalid target row throws `DecoderConstraintError` or `DecoderSamplingError`; batch reports `constraint_failed` or `sampling_failed`. HTTP drops unpublished step IDs.

## Verification

Run [MTP acceptance](../tests/mtp/README.md) with both Release binaries, the pinned checkpoint and a reserved B200. Require exit zero, default/K4 parity and matched-policy K0 controls. Compare IDs, finishes, usage and wide SSE. Use `--reference-generate` for row-wise seeds with the same verifier.

Compare grouped winners at widths 2–4, including ties and invalid rows. Trace mapped writes and fallback. Cover seed positions 1/127/128/129/257, long and partial tiles, media and restore. Compare TMA/WMMA/SIMT and paired rotary/projection with per-slice controls. Require one paired projection and append per tile. Inject second-slice failure and check first-slice-only advance and lane reuse.

Compare KV, state and logits on shared histories across zero, partial and full acceptance, rewind, mixed depths and widths 8/16/32. Cover sparse K1 beyond four lanes, one-row grants, zero budget and final eager decode. Exercise clean declines, terminal faults, reset and zero retired bytes at capacity 32. [Wide checks](../../ops-sm100/docs/fp8-prefill-projections.md#wide-verifier-checks)

### Verification graph checks

Use the [batch runbook](../../generation-scheduler/tests/batch/README.md). Compare eager and replay BF16 rows, IDs and counters via CUPTI. Cover sparse slots, warmup, mixed K0/K1, page 127/128, position 2,047, the former 5,120 bound and near 262,144. Exercise capture and launch faults, sampled rejection, constrained eager fallback, EOS, reset and depth clipped to two rows. [Scoped TP1/TP2 fixtures](https://github.com/para1lel/sglang.cpp/blob/667633240f097f63823274c735dfcec8f2d21799/packages/model-qwen/docs/mtp.md#verification-graph-checks)

### Sampled verification

Use the [CPU target-law oracle and HTTP fixtures](../tests/mtp/README.md#sampled-mtp). Run both text routes at capacities 1 and 4. Match JSON/SSE IDs, usage and finish under shared histories. Cover different seeds, greedy peers, rejection, EOS and one output. Compare packet scratch with scalar controls, 13 rows in 12 slots, and no graph nodes on empty or invalid calls. [Scratch regression](../../model-qwen-sampling/tests/text/sampling_check.cpp#L100)<!-- prefix: "void check_p" -->

```sh
for depth in 0 1 2 3 4; do
  sglang-generate --checkpoint "$CHECKPOINT" --device 0 \
    --prompt-ids 48,25,220,16,10,16,28 --max-new-tokens 21 \
    --temperature 1.8 --top-p 0.89 --top-k 56 --min-p 0.04 \
    --seed -9223372036854775808 --top-logits 32 --mtp-steps "$depth" \
    > "sampled-k${depth}.json" || break
done
```

Set `CHECKPOINT` to the pinned directory and expose the reserved GPU as device zero. Require 21 outputs, `length`, no K0 draft counters and positive-depth drafting and rejection. Compare `output_token_ids`, `step_top_logits` and full BF16 rows on shared histories.

### Constrained verification

Follow the [positive-depth checks](output-constraints.md#positive-depth-checks) and compare committed state and continuation.

### Measured trade-offs

Early rejection can waste precomputed rows and require GDN replay. Keep prompts and seed policy fixed for [AgentX](../../../docs/performance.md#agentx-performance-standard). A fixed-schedule TP2 fixture matched all 80 terminal payloads byte for byte, plus IDs and acceptance. [Fixed BF16 head diagnostic](https://github.com/para1lel/sglang.cpp/blob/667633240f097f63823274c735dfcec8f2d21799/packages/model-qwen/docs/mtp.md#target-round)
