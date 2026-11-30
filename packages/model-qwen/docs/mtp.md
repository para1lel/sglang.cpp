# Native MTP

Multi-token prediction (MTP) verifies draft candidates in order against the
target model. It supports greedy decoding and sampling.

## Responsibilities and sources of truth

| Part | Responsibility | Source |
| --- | --- | --- |
| Generator and server | Set the proposal limit and pass request options to the decoder. | [Generator options](../../model-qwen-decoder/apps/generate_model.cpp#L45)<!-- prefix: "void usage(s" --> · [Server batch service](../../api-protocols/src/protocol.cpp#L370)<!-- prefix: "Server(Argum" --> |
| MTP round | Draft proposals and commit target outputs in order. | [Proposals](../../model-qwen-decoder/src/decoder_verify.cpp#L184)<!-- prefix: "bool MtpRoun" --> · [Commit](../../model-qwen-decoder/src/decoder_verify.cpp#L297)<!-- prefix: "bool MtpRoun" --> |
| Target verifier | Process causal rows by layer and commit each request's consumed prefix. | [Forward](../../model-qwen-decoder/src/decoder_verify.cpp#L901)<!-- prefix: "bool Decoder" --> · [State commit](../../model-qwen-decoder/src/runtime/execution/decoder_verify_workspace.cpp#L374)<!-- prefix: "void TargetV" --> |

## Runtime path

`sglang-server` and `sglang-generate` default to MTP depth four (K4). Use `--mtp-steps 0` to disable MTP (K0). Values `1`–`4` limit draft proposals per round. Both commands accept `--mtp-k` as an alias. C++ `DecoderOptions` defaults to K0. [Depth option](../../api-protocols/src/protocol.cpp#L298)<!-- prefix: "constexpr ch" --> · [Server default](../../api-protocols/src/protocol.cpp#L156)<!-- prefix: "body += R\"(," --> · [Generator default](../../model-qwen-decoder/apps/generate_model.cpp#L177)<!-- prefix: "arguments.op" --> · [C++ options](../include/sglang/decoder.h#L67)<!-- prefix: "int mtp_step" -->

At capacities 1–32, configured positive depth applies to eligible generation. Greedy [token logprobs](../../api-protocols/docs/native-generate.md#token-logprobs), [sampling](#sampled-mtp), and [constraints](#constrained-mtp) apply their own verification paths. Pointwise scores and target-only options use K0. `Decoder::generate` uses one batch lane for MTP. Each request owns target state, draft MXFP8 KV, and verifier storage. TP2 loads rank-local draft weights and KV on both ranks. C++ selects depth per lane. Positive-depth lanes can [restore paired prefixes](../../sequence-cache/docs/prefix-cache.md#checkpoint-compatibility-and-resume). [Primary draft weights](../../model-qwen-decoder/src/runtime/model/decoder_lifecycle.cpp#L83)<!-- prefix: "model_->mtp_" --> · [Peer draft weights](../../model-qwen-decoder/src/runtime/model/decoder_lifecycle.cpp#L89)<!-- prefix: "peer.mtp_wei" -->

Eligible B200 prompt tiles hold up to 1,024 rows. Other devices cap at 128. Draft seeding joins each final-normalized target row with the next prompt embedding, including media coordinates. After two normalizations and FC/KV projection it rotates keys and appends MXFP8. It skips query projection, attention, MLP, and scoring. Single rows or insufficient scratch use scalar prefill. [Tile cap](../../model-qwen-decoder/src/runtime/execution/decoder_execution_policy.cpp#L21)<!-- prefix: "int DecoderE" --> · [Draft input](../../model-qwen-decoder/src/decoder_prefill.cpp#L206)<!-- prefix: "seed.seed_dr" --> · [Draft seed](../../model-qwen-decoder/src/text/draft_projection.cpp#L649)<!-- prefix: "void MtpDraf" -->

For prompts ≥4,096 tokens, eligible B200 Tensor Core seed FC can use TMA for 64–128 rows at 10,240×5,120 channels. Input and weights need 16-byte alignment. TMA also needs 4-byte output alignment, the image, tensor-map support and shared memory. Preflight decline uses 32×64 WMMA. Ineligible FC shapes or inputs use SIMT, which can change draft KV and proposals. CUDA errors propagate. [Prefill selection](../../model-qwen-decoder/src/decoder_prefill.cpp#L203)<!-- prefix: "const bool w" --> · [FC dispatch](../../ops-sm100/src/text/draft_seed_fc.cu#L136)<!-- prefix: "cudaError_t " --> · [TMA preflight](../../ops-sm100/src/text/draft_seed_fc_sm100.cu#L158)<!-- prefix: "std::optiona" --> · [Submission](../../ops-sm100/src/text/draft_seed_fc_sm100.cu#L224)<!-- prefix: "return submi" -->

B200 multi-row seed prepares FP8 in slices of at most 128 rows, then projects K and V in separate grid banks and issues one key normalization/rotation and one append. Each grouped request seeds separately. Other devices and single rows process each slice separately. [existing prefill workspace](../../execution-cuda/docs/native-prefill-workspace.md#seed-scratch) · [Paired projection](../../ops-sm100/src/text/fp8_projection_rows.cu#L313)<!-- prefix: "cudaError_t " -->

The target scores the last prompt row and selects the first token. If generation continues, that token and the last normalized target row start the draft round at `L-1`. Later proposals use the previous draft's final-normalized row and prediction. The proposal loop synchronizes the stream before reading winners and again before reading BF16 retry results. [Proposal loop](../../model-qwen-decoder/src/decoder_verify.cpp#L184)<!-- prefix: "bool MtpRoun" -->

Eligible B200 draft lanes select [grouped online attention](../../api-protocols/docs/native-model-info.md#draft-attention) automatically.

### Draft winner readback

On B200, two to four unconstrained lanes with mapped pinned storage share two argmax launches. The first reduces tiles. The second writes each winner directly to the mapped record. Both follow per-lane tie and nonfinite rules. [Dispatch](../../model-qwen-decoder/src/decoder_mtp.cpp#L292)<!-- prefix: "void MtpDraf" --> · [Launcher](../../ops-sm100/src/text_ops.cu#L544)<!-- prefix: "cudaError_t " --> · [Selection](../../ops-sm100/src/text_ops.cu#L226)<!-- prefix: "__device__ T" -->

Capture can reuse mappings. Eager requests can allocate them on demand. Singletons, constrained lanes, and other devices use per-lane selection and copy. If any mapping allocation fails or capture prevents it, the group uses per-lane selection. Other CUDA errors propagate. [Mapping](../../model-qwen-decoder/src/decoder_mtp.cpp#L314)<!-- prefix: "bool MtpDraf" --> · [Allocation](../../model-qwen-decoder/src/decoder_verify.cpp#L437)<!-- prefix: "std::shared_" --> · [Per-lane selection](../../model-qwen-decoder/src/decoder_mtp.cpp#L292)<!-- prefix: "void MtpDraf" -->

### Target round

Each target round starts with the latest committed token. Proposals supply subsequent inputs. The batch limits proposals to `K`, remaining outputs minus one, and assigned target rows minus one. A one-row verification makes no proposals. One remaining output uses ordinary eager decode. Zero budget without scoring allocates no request state. [Batch assignment](../../model-qwen-decoder/src/decoder_batch_step.cpp#L163)<!-- prefix: "}" --> · [Zero-budget finish](../../model-qwen-decoder/src/decoder_batch.cpp#L268)<!-- prefix: "if (options." -->

Ordinary packets interleave causal rows by position across up to four slots and 20 rows. Each lane commits independently. Packets of 2–20 rows can share BF16 head projection, with grouped fallback on clean decline and CUDA error propagation. Serial routes can request raw BF16 logits. Eligible greedy rounds use the [certified head](../../api-protocols/docs/native-model-info.md#certified-tensor-core-target-head).

B200 BF16 verification can pack the normalized inputs of 2–80 rows and write each score row directly into its own logits buffer. Ordinary packets stay within 20 rows. Joined groups require at least two rows and staging in every constituent packet. The path uses existing head staging, a single projection split, and the original BF16 accumulation. Sampled rows draw directly from the target logits when no minimum-token stop mask, constraint, or generated logprob request applies. Unsupported shapes or a clean backend decline use the existing packet head. CUDA errors propagate. [Head selection](../../model-qwen-decoder/src/decoder_verify.cpp#L500)<!-- prefix: "bool score_w" --> · [Sampled winner selection](../../model-qwen-decoder/src/decoder_verify.cpp#L481)<!-- prefix: "void select_" --> · [Direct score writes](../../ops-sm100/src/text/decode_proj_bf16.cu#L47)<!-- prefix: "__global__ _" -->

A fixed-input TP2 diagnostic used a 67,968-token prompt with 64,896 cached tokens. For the actual five-row and 80-row packets, all 42,214,400 BF16 logits bytes and all 85 seeded draws matched the prior head. In a separate one-B200 projection-and-copy probe, captured M80 CUDA-event time was 1,662.904 µs before the change and 385.258 µs after it. The fixture also checked eager M2–80 and unsupported widths and scratch alignment. See `artifacts/generalization/loc/projection/sampled-head/report.txt`.

Eligible B200 wide greedy K4 rounds combine adjacent packets into eight, sixteen or thirty-two lanes and 40, 80 or 160 rows. TP2 uses eight or sixteen lanes for these complete greedy groups. Each lane needs five granted and remaining rows, no constraint and no raw logits. TP2 greedy scored logprobs keep the packet path. When all selected TP2 speculative lanes are sampled and unconstrained, groups of 5–16 can instead share a target pass across unequal proposal depths. Sparse slots preserve their order. Scoring, acceptance and commit retain four-lane packets. Mixed sampling modes and constraints use the existing packet eligibility. See [wide FP8](../../ops-sm100/docs/fp8-prefill-projections.md#multi-lane-target-verification), [long GQA](../../ops-sm100-attention/docs/singleton-gqa-decode.md#tensor-core-reads-across-long-k4-packets) and [compact GDN](../../ops-sm100/docs/gdn-prefill.md#grouped-target-verification). [Sampled grouping](../../model-qwen-decoder/src/text/decoder_batch_plan.cpp#L150)<!-- prefix: "WideMtpGroup" --> · [Sampled verifier](../../model-qwen-decoder/src/decoder_verify.cpp#L800)<!-- prefix: "bool Decoder" --> · [Width and commit](../../model-qwen-decoder/src/decoder_batch_step.cpp#L535)<!-- prefix: "if (wave.joi" -->

The controller commits matching proposals in order. The first mismatch commits a target correction and ends the round. It leaves later proposals unconsumed. Full acceptance can commit a target bonus within the stop rule and output budget. A stop match takes precedence over length. A correction or bonus becomes the next target input if generation continues. Draft KV rewinds to the first target position of the round. Continuing lanes rebuild only the accepted draft KV rows from target-normalized rows. [Round commit](../../model-qwen-decoder/src/decoder_verify.cpp#L297)<!-- prefix: "bool MtpRoun" -->

Verification appends tentative GDN rows to the request's [ReplaySSM log](../../ops-sm100/docs/gdn-decode.md#runtime-path). Commit keeps the consumed prefix and clears the pending count. The target KV prefix advances by the same number of rows. Later forwards bound GQA reads by position and overwrite rejected slots before they become visible. [Causal attention](../../model-qwen-decoder/src/runtime/execution/decoder_forward_attention.cpp#L777)<!-- prefix: "void attend_" --> · [State commit](../../model-qwen-decoder/src/runtime/execution/decoder_verify_workspace.cpp#L374)<!-- prefix: "void TargetV" -->

C++ callers consume `token` followed by the first `extra_token_count` entries of `extra_tokens`; `extra_token` mirrors the first extra. HTTP publishes only after batch commit. Per-token callbacks check cancellation between IDs. See [native step delivery](../../api-protocols/docs/native-generate.md#text-stops) and [bounded output](../../api-protocols/docs/http-server.md#bounded-decode-output). [Batch API](../../model-qwen-decoder/include/sglang/decoder_batch.h#L119)<!-- prefix: "class Decode" --> · [Token delivery](../../generation-scheduler/src/batch_state.cpp#L65)<!-- prefix: "bool emit_st" --> · [Step delivery](../../generation-scheduler/src/batch_service.cpp#L588)<!-- prefix: "bool BatchSe" -->

### Target verification graph

TP1 [replay](../../generation-scheduler/docs/batch-graphs.md) includes eligible joined groups up to 32 lanes, mixed packet depths, and packed greedy K4 groups. On B200 Tensor Core backends the captured target forward can share layer projections across a joined group even when packet depths differ. GQA keeps causal packet boundaries and retains separate long-attention shapes where required. Row bounds follow the effective rotary position and the selected attention policy. B200 split attention covers the full 262,144-token context. The legacy direct path checks its inline score capacity. The first use of a shape runs eagerly. The next eligible use can capture and replay. The verifier keeps up to 16 tracked shapes and grows batch-owned scratch with the largest captured shape. [Row eligibility](../../model-qwen-decoder/src/decoder_verify.cpp#L407)<!-- prefix: "bool TargetV" --> · [Shape and scratch](../../model-qwen-decoder/src/runtime/execution/decoder_verify_workspace.cpp#L288)<!-- prefix: "bool Verific" --> · [Shared forward](../../model-qwen-decoder/src/runtime/execution/decoder_verify_workspace.cpp#L299)<!-- prefix: "const bool w" --> · [Long GQA bindings](../../model-qwen-decoder/src/runtime/execution/decoder_forward_attention.cpp#L421)<!-- prefix: "void read_bo" -->

Each launch refreshes tokens, rotary positions, page tables and ReplaySSM bindings from live requests. Draft proposals, scoring and sampling, result readback, acceptance and state commit run outside target-forward replay. C++ step statistics and each `/stop_profile` sample report replayed MTP logical slots in `verification_graph_slots`. With `--trace-batches`, nonzero masks appear on a dedicated line. `graph_slots` identifies ordinary decode replay slots, and both masks are zero with `--eager`. [Binding upload](../../model-qwen-decoder/src/runtime/execution/decoder_verify_workspace.cpp#L346)<!-- prefix: "[&] { return" --> · [Verification mask](../../model-qwen-decoder/src/decoder_batch_step.cpp#L510)<!-- prefix: "if (replayed" --> · [Verification trace](../../generation-scheduler/src/batch_trace.cpp#L49)<!-- prefix: "if (stats.ve" -->

An ineligible joined TP1 group can fall back to packet verification. TP2 sampled joins keep one wide eager target forward when replay declines. One output remaining uses ordinary decode. [TP2 verification replay](../../generation-scheduler/docs/batch-graphs.md#tp2-target-verification-graph) has separate eligibility and takes `tp_verification_graphs` in C++. `--eager` disables both server paths. [Packet fallback](../../model-qwen-decoder/src/decoder_batch_step.cpp#L535)<!-- prefix: "if (wave.joi" -->

### Sampled MTP

An item with active [output penalties](output-penalties.md) or [logit bias](../../api-protocols/docs/serving/openai-logprobs.md#logit-bias) uses K0. Unconstrained batch decoding applies a positive [output minimum](output-penalties.md#minimum-output) at each verification row’s generated position. A positive minimum keeps constrained decoding and raw top-logit diagnostics on K0. Eligible peers in the same batch keep their configured depth. [Target-only selection](../src/runtime/execution/decoder_options.cpp#L18)<!-- prefix: "bool Decoder" -->

The draft proposes greedy IDs. On each causal row the [target sampler](../../api-protocols/docs/text-serving.md#sampling) draws `T` from its filtered law `P`, including the first output. Each draw uses the resolved seed and prospective output index. It emits `T`, accepting draft `d` if `T == d` (probability `P(d)`). The target draw supplies the correction directly. Full acceptance permits a bonus under the budget and stop rules.

Discarded rows leave their output indices available on the corrected history. Identical effective rows, sampler settings, seeds, and output indices match K0. Prefill, forward precision, and batch grouping can change logits and draws. [Verifier sampler](../../model-qwen-decoder/src/decoder_verify.cpp#L597)<!-- prefix: "void read_ro" -->

Independent unconstrained BF16 rows share the five selection kernel launches across each packet chunk. Each row retains its own settings, draw, scratch, and token result. After the score rows are scattered, the sampler reuses projection staging for packet scratch. It uses the scalar sampler for a single row, including a packet tail, and when staging cannot hold multiple rows. If separate scalar scratch is absent, the scalar sampler can reuse the first scratch slot in staging on the same CUDA stream. A nonempty packet with neither a scalar workspace nor one full staging slot returns `cudaErrorInvalidValue` before enqueuing work. Rows with an active stop mask use the ordinary adjusted-score selector until their output position reaches the minimum. [Packet selection](../../model-qwen-sampling/src/decoder_sampling.cu#L417)<!-- prefix: "cudaError_t " --> · [Scratch selection](../../model-qwen-sampling/src/decoder_sampling.cu#L426)<!-- prefix: "if (single_w" -->

The packet-scratch regression compares seeded results across scalar-only, batch-only, and combined staging, including 13 rows in 12 slots. It also checks that invalid-workspace and empty-packet calls add no CUDA graph nodes. [Regression](../../model-qwen-sampling/tests/text/sampling_check.cpp#L100)<!-- prefix: "void check_p" -->

### Constrained MTP

The first target output uses the [ordinary constraint selection](output-constraints.md#selection-and-finish). Each round starts from the committed cursor. The draft chooses the highest-scoring allowed ID and advances a private cursor. Each row uses its own remaining output budget. If a proposal completes the constraint, the target verifies it and skips the bonus row. [Round cursor](../../model-qwen-decoder/src/decoder_verify.cpp#L73)<!-- prefix: "void MtpCons" -->

The target filters each verified row with the allowed IDs for that candidate prefix. It uses the ordinary greedy rule or samples with the prospective output index. Only emitted target IDs advance the live cursor. A mismatch or finish discards later proposals and their cursor states. A correction or bonus can also complete the constraint. Identical score rows, cursors, sampler options, and output indices give identical target decisions. [Target selection](../../model-qwen-decoder/src/runtime/execution/decoder_verify_workspace.cpp#L405)<!-- prefix: "void TargetV" -->

## Constraints and failure behavior

The verifier reserves up to K+1 rows, limited by the initial budget minus one and the step cap. Resident batches reserve on admission. Other paths reserve before first verification. The request owns the [ReplaySSM log](../../ops-sm100/docs/gdn-decode.md#runtime-path) independently of verifier workspace. The batch API rejects top logits. Constraints add up to 16,384 pinned bytes per row for IDs or 31,040 for a wide mask. [Resident batch path](../../generation-scheduler/docs/batch-graphs.md#resident-memory-admission) · [Verifier workspace](../../model-qwen-decoder/src/runtime/execution/decoder_verify_workspace.cpp#L25)<!-- prefix: "Verification" --> · [Constraint staging](../../model-qwen-decoder/src/decoder_verify.cpp#L58)<!-- prefix: "MtpConstrain" -->

Batch steps release prefill scratch. Check cancellation during steps and [prefix operations](../../sequence-cache/docs/prefix-cache.md#constraints-and-failure-behavior). On recoverable failure, fail current jobs and drain; outstanding restores retire their slots when complete while peers can admit replacements. Uncertain GPU completion disables the batch and retains storage. [Step recovery](../../model-qwen-decoder/src/decoder_batch_step.cpp#L621)<!-- prefix: "} catch (con" --> · [Cleanup](../../execution-cuda/src/cuda_resources.cpp#L424)<!-- prefix: "CleanupError" -->

Draft prefix advances after successful append submission. On a later preparation failure the paired path attempts to append prepared rows before reporting it. Draft preparation, projection, and append failures mark the draft failed. A target normalization failure leaves its flag clear if the flush succeeds. [Append](../../model-qwen-decoder/src/text/draft_projection.cpp#L642)<!-- prefix: "check(mxfp8_" --> · [Target normalization failure](../../model-qwen-decoder/src/text/draft_projection.cpp#L707)<!-- prefix: "append_prepa" --> · [Draft preparation failure](../../model-qwen-decoder/src/text/draft_projection.cpp#L733)<!-- prefix: "append_prepa" -->

For recoverable TP1 verifier setup failures, eager fallback requires ended capture, a drained stream, and successful handle cleanup. This disables only the verifier executable. A binding upload failure follows speculative step recovery without replaying the failed round. A verification launch error or unconfirmed capture cleanup disables the batch without reevaluating the target. Resources stay live until safe cleanup. [Graph recovery](../../execution-cuda/src/cuda_resources.cpp#L728)<!-- prefix: "bool Allocat" --> · [Launch](../../execution-cuda/src/cuda_resources.cpp#L787)<!-- prefix: "const auto l" -->

If a constrained draft row has no valid winner, drafting stops and the target can still select an output. For an invalid winner on a consumed constrained row, direct generation throws `DecoderConstraintError`. The batch reports `constraint_failed` and retires the lane. For an invalid unconstrained sample, direct generation throws `DecoderSamplingError`. The batch reports `sampling_failed`. HTTP drops the failed lane's unpublished step tokens. Rows discarded after a mismatch or stop have no effect. [Batch consumption](../../model-qwen-decoder/include/sglang/runtime/model/decoder_batch_lane.h#L56)<!-- prefix: "void finish_" --> · [HTTP failure](../../generation-scheduler/src/batch_service.cpp#L290)<!-- prefix: "if (step.sam" -->

## Verification

Run the [MTP acceptance procedure](../tests/mtp/README.md) with both release binaries, the pinned checkpoint, and a reserved B200. Require exit zero. Compare default against explicit K4 and compare K0 on matched target and prompt tiles. Check IDs, finishes, usage, and wide SSE. For seed parity pass a row-wise seed generator with the same target verifier to `--reference-generate`.

For grouped winners compare full BF16 rows, IDs and scores at widths 2–4, including ties and invalid inputs. Trace mapped writes and lane fallback in eager and graph. Seed probes cover positions 1/127/128/129/257, long, partial, media and restored tiles and scores. Compare paired projection/rotary against per-slice controls and TMA FC against WMMA, and exercise SIMT. Match target state, draft KV and later logits when arithmetic is preserved. Require one paired projection and append per tile. Inject a second-slice failure and require first-slice-only advance and lane reuse.

Compare target state with row-wise controls across zero, partial and full acceptance, rewind, KV crossings, mixed depths and score capacity. At widths 8/16/32 match grants, target dispatch, and fixed histories with four-lane drafting. Cover sparse K1 wider than four, one-row no-proposal grants, final eager token, zero budget, decline, hard errors, reset and zero retired bytes at capacity 32. Match IDs, finish and usage, distinguishing draft drift from committed state. [Wide projection controls](../../ops-sm100/docs/fp8-prefill-projections.md#wide-verifier-checks) · [Native MTP diagnostics](performance.md#native-mtp)

### Verification graph checks

Use the [batch graph runbook](../../generation-scheduler/tests/batch/README.md) on a reserved B200 for BF16 row and ID parity, sparse replacement, mixed K0/K1 steps, eager exclusions, capture decline and terminal launch or cleanup faults. [Runner](../tests/mtp/run_native.py#L1)<!-- prefix: "\"\"\"Opt-in re" -->

The HTTP probe checks text and chat SSE IDs, finishes, usage and verifier counters against eager using CUPTI request intervals. Cover page edges 127/128 and the 2,047-position attention transition, row ends on both sides of the former 5,120 limit, and replay near 262,144. Include warmup, sampled rejection, constrained acceptance or eager fallback, stop/EOS, one output remaining, reset/replacement and higher draft depth clipped to two target rows. Check [constraint gates](#constrained-verification).

The isolated B200 TP1 joined-forward fixture matched emitted records at widths 8, 16 and 32 with full and shortened packets. It included a separate width-eight eager control and a warm long-context width-eight case. The isolated TP2 sampled target-only ablation matched native lane records at the tested widths. Its fixed-ID 80-row round matched all 19,865,600 BF16 vocabulary logits bitwise. Keep these scoped comparisons separate from public throughput measurements.

Focused B200 checks matched eager continuation IDs for singleton K4 near 262,144 tokens at both TP widths. A TP1 nine-lane sampled case matched per-lane commit transitions through partial replay and subsequent full replay. A mixed TP2 sampled case observed both ranks’ proposal and repair rows and selected tokens from rank 1. For CPU-cache restart coverage, see [ranked restore checks](../../sequence-cache/docs/prefix-cache.md#verification).

### Sampled verification

Follow [sampled MTP](../tests/mtp/README.md#sampled-mtp) for the CPU target-law oracle and live HTTP commands. Cover first rejection, partial/full acceptance, stop, and budget at depths 0–4. On a reserved B200, compare fixed seeds with matched prefill, prompt and budget. Compare [sampler filters](../../api-protocols/tests/text/README.md#sampling) with a CPU row oracle. For a differing ID inspect ordered scores and margins with `--top-logits 32` and compare full BF16 rows on shared histories.

With `CHECKPOINT` set to the pinned model directory and the reserved GPU visible as device zero, run each depth with the same options:

```sh
for depth in 0 1 2 3 4; do
  sglang-generate --checkpoint "$CHECKPOINT" --device 0 \
    --prompt-ids 48,25,220,16,10,16,28 --max-new-tokens 21 \
    --temperature 1.8 --top-p 0.89 --top-k 56 --min-p 0.04 \
    --seed -9223372036854775808 --top-logits 32 --mtp-steps "$depth" \
    > "sampled-k${depth}.json" || break
done
```

Require 21 outputs and `length` at each depth. Compare `output_token_ids` and `step_top_logits`. Check K0 has no draft counters and positive depths record drafting and rejection.

Run both HTTP text routes at configured capacities one and four. Match JSON and SSE IDs, usage, and finish reasons for the same seeded cases. Exercise different seeds, greedy peers, rejection, EOS, and a one-token budget. Trace draft counts and dispatch separately from timing.

### Constrained verification

Follow the [positive-depth constraint checks](output-constraints.md#positive-depth-checks) for the HTTP and C++ routes. Check target state and continuation as for other verifier changes.

### Measured trade-offs

Early rejection can waste precomputed rows and require GDN replay. Check the intended depth and seed policy on fixed prompts. Follow [AgentX](../../../docs/performance.md#agentx-performance-standard) for performance evaluation. A fixed-schedule TP2 state fixture matched all 80 terminal payloads byte for byte, along with output IDs and acceptance.
