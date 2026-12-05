# GQA decode and target verification

## Responsibilities and sources of truth

| Part | Responsibility | Source |
| --- | --- | --- |
| Backend/executor | Select B200 or generic SM100, own replay and scratch. | [Device policy](../../model-qwen-decoder/src/runtime/backend/cuda_backend_policy.cpp#L17)<!-- prefix: "const bool b" -->, [Batch selection](../../model-qwen-decoder/src/decoder_batch_step.cpp#L190)<!-- prefix: "run = run_de" -->, [Graph dispatch](../../model-qwen-decoder/src/text/decoder_graph.cpp#L187)<!-- prefix: "DecodeRun ru" -->, [Score allocation](../../model-qwen-decoder/src/text/decoder_graph.cpp#L10)<!-- prefix: "ExactGqaWork" --> |
| Target attention | Append KV, read causally and gate outputs. | [Eager attention](../../model-qwen-decoder/src/runtime/execution/decoder_forward_attention.cpp#L655)<!-- prefix: "if (batch.ta" -->, [Bound singleton](../../model-qwen-decoder/src/runtime/execution/decoder_forward_attention.cpp#L404)<!-- prefix: "for (int ind" -->, [Bound verification](../../model-qwen-decoder/src/runtime/execution/decoder_forward_attention.cpp#L510)<!-- prefix: "void attend_" --> |

## Runtime path

After eager warmup, B200 binds live singleton state. Vector replay switches to split-KV at position 2,047 through configured split end. Legacy direct needs inline or replacement scores. Serial stays eager if split is reachable. Positive MTP follows [verification graph policy](../../model-qwen/docs/mtp.md#target-verification-graph). [Replay policy](../../model-qwen-decoder/src/runtime/execution/decoder_execution_policy.cpp#L17)<!-- prefix: "bool Decoder" -->, [Shape and score guard](../../model-qwen-decoder/src/text/decoder_graph.cpp#L139)<!-- prefix: "const bool s" -->, [Serial selection](../../model-qwen-decoder/src/decoder.cpp#L606)<!-- prefix: "bool Decoder" -->

### Generic SM100 singleton

| Generic one-lane route | Guard and workspace | Sources |
| --- | --- | --- |
| Page-parallel narrow | 1,536–2,560 visible with workspace. | [Narrow selection](../../model-qwen-decoder/src/text/decoder_graph.cpp#L195)<!-- prefix: "first.narrow" -->, [Narrow window](../src/mxfp8_gqa.cu#L468)<!-- prefix: "constexpr in" --> |
| Ordered | Inline scores enable replay. Beyond capacity, eager uses scratch-free unless shared scores qualify. | [Inline scores](../../model-qwen-decoder/src/runtime/model/qwen_request.cpp#L282)<!-- prefix: "ExactGqaWork" -->, [Direct reader](../../model-qwen-decoder/src/runtime/execution/decoder_forward_attention.cpp#L288)<!-- prefix: "return mxfp8" --> |
| Shared scores | Eager/replay at 32,768–36,864 visible with readable pages. Reuse 3,538,944 B in stream order (24 FP32/position, stride aligned to 128). | [Eligibility and stride](../../model-qwen-decoder/src/text/decoder_graph.cpp#L35)<!-- prefix: "ExactGqaWork" -->, [Replay binding](../../model-qwen-decoder/src/text/decoder_graph.cpp#L95)<!-- prefix: "if (lane.sin" -->, [Score and replay](../src/mxfp8_gqa.cu#L814)<!-- prefix: "cudaError_t " --> |

<a id="scratch-free-ordered-attention"></a>

### Ordered single-row attention

B200 eager vector prefill above inline capacity uses 4,096-token ordered score/replay tiles plus FP32 carry when scratch and context fit. Last tile writes BF16. Selected errors propagate. [Eager route](../../model-qwen-decoder/src/runtime/execution/decoder_forward_attention.cpp#L281)<!-- prefix: "if (mode == " -->, [Eligibility](../src/text/gqa/draft_attention.cu#L446)<!-- prefix: "decoder::try" -->, [Score and replay order](../src/text/gqa/draft_attention.cu#L352)<!-- prefix: "cudaError_t " -->

On decline, scratch-free uses tiny below eight visible, else 32 keys/two heads with causal token-order accumulation. Serial graphs above inline capacity read tiled KV at live position. [Tiled dispatch](../src/text/gqa/ordered_prefill.cu#L426)<!-- prefix: "cudaError_t " -->, [Serial graph dispatch](../../model-qwen-decoder/src/runtime/execution/decoder_forward_attention.cpp#L296)<!-- prefix: "if (capacity" -->, [Ordered kernel](../src/text/gqa/ordered_prefill.cu#L12)<!-- prefix: "__global__ v" -->, [Tile geometry](../include/sglang/text/mxfp8_gqa_prefill_common.cuh#L40-L41)<!-- prefix: "inline const" -->

### Draft singleton reroute

Scored singleton draft uses batch dispatch; unscored seed skips attention. Eligible B200 lanes use online split from 2,048 visible, others per row. Geometry mismatch rejects after possible partial submission. Approximate probabilities may change proposals. [Scored singleton](../../model-qwen-decoder/src/decoder_mtp.cpp#L534)<!-- prefix: "const DraftA" -->, [Batch entry](../src/text/gqa/draft_attention.cu#L547)<!-- prefix: "cudaError_t " -->, [Draft attention](../../api-protocols/docs/native-model-info.md#draft-attention)

### Grouped long draft reads

Outside capture, B200 groups exactly 16 scored draft rows in one split read/combine per rank (TP2 2KV, unsharded 4KV). Each needs position ≥32,768, visibility ≤262,144, readable pages, aligned buffers, scratch and matching KV width. Short waves, capture and clean decline use ≤4-row packets. Propagate CUDA errors.

Test 16 eligible TP2 lanes: one read/rank, matching four-row proposals, commits and restored state. Cover partial/decline. Mixed probe: 127–32,771, three long lanes. Short prefill covers scalar. [Ranked proposal wave](../../model-qwen-decoder/src/decoder_tp.cpp#L252)<!-- prefix: "MtpDraftRequ" -->, [Per-rank draft read](../../model-qwen-decoder/src/text/draft_projection.cpp#L464)<!-- prefix: "work.read_at" -->, [Draft dispatch](../../model-qwen-decoder/src/text/draft_projection.cpp#L285)<!-- prefix: "void DraftPr" -->, [Grouped eligibility](../src/text/gqa/draft_attention.cu#L414)<!-- prefix: "std::optiona" -->, [Multistage split](../src/text/gqa_decode_split.cu#L980)<!-- prefix: "cudaError_t " -->, [Scalar draft fixture](../tests/mxfp8_gqa_short_prefill_check.cu#L83)<!-- prefix: "check(decode" -->

## Split-KV target attention

B200 text splits at 2,048–262,144 visible including current. Eligible positive-MTP vector uses [compensated split-KV at 1,024–2,047](long-paged-decode.md#compensated-short-target-gqa), then ordered below or on clean decline. Replay checks live position. MXFP8→BF16; merge FP32, round BF16, recover flagged heads in FP64. Reductions may change IDs. [Lower bound](../../ops-sm100/include/sglang/decoder_cuda.cuh#L244)<!-- prefix: "inline const" -->, [B200 upper bound](../../model-qwen-decoder/src/runtime/backend/cuda_backend_policy.cpp#L27)<!-- prefix: "backend.targ" -->, [Bound route and fallback](../src/text/gqa/target_split.cu#L157)<!-- prefix: "cudaError_t " -->, [Combine and FP64 replay](../src/text/gqa/target_split.cu#L84)<!-- prefix: "__global__ v" -->

### Batched eager verification

| Eager verify route | Eligibility, grouping, and fallback |
| --- | --- |
| Fused preprocessing to gate | Full-context vector: 2–20 ordinary split rows or all compensated short (including singleton). Mixed groups may append per row and group reads by route. Preserve row bindings; replay dispatches separately. [Eligibility and launch order](../../model-qwen-decoder/src/text/gqa/verify_batch.cpp#L18)<!-- prefix: "bool try_gqa" -->, [Eager fallback](../../model-qwen-decoder/src/runtime/execution/decoder_forward_attention.cpp#L811)<!-- prefix: "if (lower \u007c\u007c" --> |
| Ordered short | Eligible TP2 pairs heads. Constrained/non-vector reads per row. [Short verify](../src/text/gqa/draft_attention.cu#L817)<!-- prefix: "cudaError_t " -->, [Eligibility](../src/text/gqa/draft_attention.cu#L797)<!-- prefix: "bool decoder" --> |
| Ordinary split | Aligned full-context groups of 10–20 average ≤10 64-token chunks/split/row and launch one stage. QK transposes 16 keys across eight slots (six active), restores order before masking/softmax. Other groups ≤5. Narrow/singleton/bound use two stages. Scratch fits 16 splits/row. [Grouping](../src/text/gqa/target_split.cu#L240)<!-- prefix: "gqa_decode::" -->, [Launch geometry](../src/text/gqa_decode_split.cu#L973)<!-- prefix: "cudaError_t " -->, [Transposed scores](../src/text/gqa_decode_split.cu#L353)<!-- prefix: "__device__ v" --> |

The [MTP verifier](../../model-qwen/docs/mtp.md#runtime-path) owns acceptance and committed KV.

### TP1 short verification

TP1 shares decoded KV across 2–5 same-request ordered vector rows. Compensated wins. Replay selects direct rows; eager needs readable pages, score scratch and unconstrained rows. Decline reads per row. Preserve causal masks, chronological FP32 and BF16 rounding. [Rows](../../model-qwen-decoder/src/runtime/execution/decoder_forward_attention.cpp#L441)<!-- prefix: "ShortVerifyR" -->, [Replay](../../model-qwen-decoder/src/runtime/execution/decoder_forward_attention.cpp#L532)<!-- prefix: "const bool s" -->, [Eager](../../model-qwen-decoder/src/runtime/execution/decoder_forward_attention.cpp#L777)<!-- prefix: "ShortVerifyR" -->, [Scratch](../src/text/gqa/draft_attention.cu#L797)<!-- prefix: "bool decoder" -->, [Shared scores](../src/text/gqa/draft_attention.cu#L677)<!-- prefix: "__global__ v" -->, [Shared values](../src/text/gqa/draft_attention.cu#L729)<!-- prefix: "__global__ v" -->

### TP2 short verification

TP2 pairs adjacent queries per six-query group (12Q/2KV per rank). Share KV with independent chronological FP32 scores/softmax/accumulation and BF16 outputs. Eligible ordered eager/replay pair heads; other shapes use one head. [Paired launch](../src/text/gqa/draft_attention.cu#L627)<!-- prefix: "cudaError_t " -->, [Exact scores](../src/mxfp8_gqa.cu#L81)<!-- prefix: "__device__ _" -->, [Ordered replay](../src/mxfp8_gqa.cu#L219)<!-- prefix: "__device__ _" -->, [Bound reader](../src/text/gqa/draft_attention.cu#L866)<!-- prefix: "cudaError_t " -->

B200 `ff9bb93` vs `cfa5163c`: 14 symbols; BF16 parity at rebound 129/1,792/2,046, eager/replay 5/20/40/80 rows; legacy 645,120 B. At 1,792, mean 5/80-row replay 120.605→108.735/1,028.544→666.752 µs. Greedy/seeded TP1/TP2 HTTP parity (IDs/text/finish), 28 drafted, 18 accepted, 2/6 graph launches.

Two-rank 16-lane ABBA at 1,792 (32 outputs/lane): matched IDs, acceptance and transitions. Warm verification advances averaged 549.529→501.147 ms greedy (14/14 replay), 1,095.420→975.402 ms seeded (24/27). Single A/B mixed-threshold replay/eager, post-threshold replay and short seeded eager: 426.800→439.909 (27/27), 502.915→506.094 (0/27), 347.896→349.545 (17/17), 1,047.830→949.725 ms (0/27).

Supplemental 835,584 B parity. Narrow 24Q/4KV at 1,789 and rank narrow-to-ordered at 126 regressed +5.34%/+6.98%. Bound grouped 2KV at 129: 18.574→18.563 µs fixed, +5.76% supplemental. B200 defaults to vector. [B200 policy](../../model-qwen-decoder/src/runtime/backend/cuda_backend_policy.cpp#L17)<!-- prefix: "const bool b" -->, [Bound route](../../model-qwen-decoder/src/runtime/execution/decoder_forward_attention.cpp#L336)<!-- prefix: "cudaError_t " --> `artifacts/generalization/mini-profile/compact-842267cb.XcmaAudS`

### Shared KV reads for long K4 packets

Full-context 20-row sharing needs four distinct caches/tables, five consecutive positions/request within one 64-token chunk, positions 32,768–40,959, readable aligned KV and scratch. CTA per request/KV-head/split shares KV/scales with independent masks/partials. Otherwise ordinary split. [Packet dispatch](../src/text/gqa/target_split.cu#L228)<!-- prefix: "if (count ==" -->, [Eligibility](../src/text/gqa_decode_split.cu#L838)<!-- prefix: "bool make_re" -->, [Causal operands](../src/text/gqa_decode_split.cu#L811)<!-- prefix: "if (chunk < " -->

### Tensor Core reads across long K4 packets

Full-context vector requires unconstrained rows, readable aligned KV, valid buffers and distinct packet tables. Positions are zero-based. [Selection](../../model-qwen-decoder/src/text/gqa/verify_batch.cpp#L206)<!-- prefix: "int plan_gqa" -->

| Shape | Selection | Splits and scratch |
| --- | --- | --- |
| TP2 8×5, 12Q/2KV per rank | Starts 8,191–10,235, fifth ≤10,239, mean ≤10 chunks/split. Crossings allowed. Ineligible wave uses ordinary packets. [Shape guard](../../model-qwen-decoder/src/text/gqa/verify_batch.cpp#L189)<!-- prefix: "bool is_rank" -->, [Split packing rule](../src/text/gqa/geometry.cpp#L25)<!-- prefix: "bool support" --> | ≤16 splits. |
| TP2 16×5, 12Q/2KV | Starts 32,768–36,863 (32,769–36,864 visible). [Wide dispatch](../src/text/gqa_decode_long.cu#L825)<!-- prefix: "bool rank_wi" -->, [Scratch bound](../../ops-sm100/include/sglang/text/gqa/gqa_decode_long.cuh#L16)<!-- prefix: "static_asser" --> | 9 splits, 112,320 B/row. |
| Selected TP2 12Q/2KV | 1–5 suffix rows starting ≥32,768. [Selection](../src/text/gqa_decode_long.cu#L836)<!-- prefix: "if (requests" -->, [Combine](../src/text/gqa/target_split.cu#L298)<!-- prefix: "if (splits =" --> | 32 splits, 399,360 B/row of 496,640 B score buffer. [Scratch bound](../../ops-sm100/include/sglang/text/gqa/gqa_decode_long.cuh#L18)<!-- prefix: "static_asser" -->, [Buffer reuse](../../model-qwen-decoder/src/text/gqa/verify_batch.cpp#L8)<!-- prefix: "PagedDecodeB" --> |
| Other long waves, including TP1 singleton | 1–5 consecutive suffix rows ≥32,768, including chunk/page crossings. [Sequence collection](../../model-qwen-decoder/src/text/gqa/verify_batch.cpp#L155)<!-- prefix: "int collect_" -->, [Eager dispatch](../../model-qwen-decoder/src/text/gqa/verify_batch.cpp#L251)<!-- prefix: "bool try_gqa" --> | 16 splits. [Split count](../src/text/gqa/decode_layout.cu#L14)<!-- prefix: "SGLANG_GQA_H" --> |

After append, stage 64-token TMA tiles per request/KV-head/split, read and combine. BF16 QK produces FP32 scores; PV uses BF16 weights/residuals. Producer row XOR preserves KV layout; vector FP32 stores XOR columns for softmax. [Reader](../src/text/gqa_decode_long.cu#L345)<!-- prefix: "__device__ v" -->, [Bounds](../src/text/gqa_decode_long.cu#L682-L685)<!-- prefix: "const int to" -->, [Weights](../src/text/gqa_decode_long.cu#L554)<!-- prefix: "const auto h" -->, [Operands](../src/text/gqa_decode_long.cu#L188)<!-- prefix: "struct align" -->, [Refill](../src/text/gqa_decode_long.cu#L431-L437)<!-- prefix: "wait(&shared" -->, [Release](../src/text/gqa_decode_long.cu#L475)<!-- prefix: "commit(&shar" -->, [Combine](../src/text/gqa/target_split.cu#L308)<!-- prefix: "cudaError_t " -->, [KV unpack](long-paged-decode.md#fused-long-reader-kv-unpack), [Producer assignment](../src/text/gqa_decode_long.cu#L392-L393)<!-- prefix: "const auto r" -->, [Shape selection](../src/text/gqa_decode_long.cu#L824)<!-- prefix: "LongDecodeSh" -->, [Column permutation](../src/text/gqa_decode_long.cu#L518)<!-- prefix: "__device__ _" -->, [Vector store](../src/text/gqa_decode_long.cu#L597)<!-- prefix: "asm volatile" -->

Mask causal tails; full tiles skip masks. Fixed splits preserve softmax grouping. Flag Q magnitudes outside `[2⁻¹⁰⁰, 2³⁰)` except zero, invalid visible KV, V scale codes >129, nonfinite visible scores or base-2 exponents <−126. Combine recovers flagged/invalid heads in FP64 then rounds BF16. Split count affects rounding. [Q flags](../src/text/gqa_decode_long.cu#L266)<!-- prefix: "__device__ v" -->, [Softmax](../src/text/gqa_decode_long.cu#L524)<!-- prefix: "__device__ _" -->, [Tail selection](../src/text/gqa_decode_long.cu#L629)<!-- prefix: "if (first_to" -->, [KV range flag](../src/text/gqa_decode_long.cu#L405)<!-- prefix: "if (invalid " -->, [Row repair flag](../src/text/gqa_decode_long.cu#L653)<!-- prefix: "const unsign" -->, [Combine fallback](../src/text/gqa/target_split.cu#L94)<!-- prefix: "if (!gqa_dec" -->, [FP64 head](../src/text/gqa/paged_decode.cu#L224)<!-- prefix: "__device__ v" -->

B200 operand matrix: 32 cases, 9,093,120 B parity. TP2 at 67,968 matched 144 IDs/trace, 16 read + 16 combine nodes/rank. Reader sums 2.169–2.174→2.064–2.066 ms (2 lanes), 2.212–2.215→2.107–2.109 ms (4). Public timings used different warm packets. XOR store: 44 eager/replay cases matched; 16×5 at 67,968 496.344→487.798 µs, mixed 364.999→360.490 µs. `artifacts/generalization/TensorGraphs.long-operands.ayFejLXK/public.X9xfG7jF/comparison.json`

## Constraints and failure behavior

| Failure | Result |
| --- | --- |
| Shared-score OOM | Remember clean decline. Long eager direct, short replay eligible. Other allocation errors recover. [Allocation fallback](../../model-qwen-decoder/src/text/decoder_graph.cpp#L10)<!-- prefix: "ExactGqaWork" --> |
| Recoverable graph rejection | Drain, destroy, disable shape replay. Eager may reuse scores. Drain/destroy before freeing. [Graph recovery](../../execution-cuda/src/cuda_resources.cpp#L656)<!-- prefix: "bool Allocat" -->, [Teardown](../../execution-cuda/src/cuda_resources.cpp#L373)<!-- prefix: "CleanupError" --> |
| 20-row rejection | Clean/recognized optional rejection falls back for packet. Later packets retry. Pending/distinct errors stay recorded and block fallback. Clear matching status only. Hard return wins. [Rejection handling](../src/text/gqa_decode_split.cu#L878)<!-- prefix: "std::optiona" --> |
| Eager long decline | Clean device/shared-memory/map decline falls back to packet split after append, before gate. Pending, setup/read/combine errors propagate without retry. Recorded terminal wins over nonterminal return. [Long setup](../src/text/gqa_decode_long.cu#L893)<!-- prefix: "std::optiona" -->, [Fallback after append](../../model-qwen-decoder/src/text/gqa/verify_batch.cpp#L301)<!-- prefix: "if (const au" -->, [Status precedence](../src/text/gqa_decode_long.cu#L815)<!-- prefix: "cudaError_t " --> |

## Verification

Reserved B200: slot 31 eager ID/BF16 parity, replacement, local rejection and split warmup at 5,120/5,121. Run `mxfp8-gqa-check` for reversed pages, invalid inputs and bound replay. [Batch graph runbook](../../generation-scheduler/tests/batch/README.md), [Singleton](../../model-qwen-decoder/tests/batch/batch_graph_lanes.cpp#L253)<!-- prefix: "void singlet" -->, [Operator](../tests/mxfp8_gqa_check.cu#L535)<!-- prefix: "void check_e" -->

Check split/combine geometry, alignment, full context, FP64 recovery and dispatch. Build/run `gqa-split-fp64-check` with `--long-decode-check=y`. [Runbook](../../model-qwen-decoder/tests/decoder/README.md#wide-long-context-decode), [Reduction qualification](../../model-qwen/docs/performance.md#operator-qualification), [FP64 check](../tests/decoder/gqa_split_fp64_check.cpp#L159)<!-- prefix: "int main() t" -->

Check launch counts, IDs, remainder, decline, errors, acceptance cuts and continuation. [K4 crossing fixture](../../model-qwen-decoder/tests/decoder/README.md#k4-boundary-crossings), [mixed-request fixture](../../model-qwen-decoder/tests/decoder/README.md#mixed-k4-verification), [MTP verification runbook](../../model-qwen/docs/mtp.md#verification)

### TP2 8×5 shared-KV operator probe

Check bounds/adjacent declines. At 32,767, suffix from 32,768 uses 32 splits and matching combine, with 36 ordinary rows. Compare fixed Q/KV BF16 and FP64. Time read+combine without enqueue. [Routes](../../model-qwen-decoder/tests/decoder/long_decode_routes.cpp#L386)<!-- prefix: "void check_m" -->, [Crossing](../../model-qwen-decoder/tests/decoder/long_decode_routes.cpp#L413)<!-- prefix: "expect({full" -->

### TP2 single-request split probe

B200 32-split FP64 probe: 15 cases/595,968 elements, absolute 0.000489123, normalized RMSE 0.00168134, intact guards. Five rows at 203,776: 353.551→188.096 µs (16→32 splits). Ranked routes passed. Production: 16 cases/340,992 values, 0.00049132/0.00167659.

### TP2 16×5 nine-split operator probe

Check 16×5 boundary order: 16 splits for 79 rows/outside band, one ordinary row below. Cover nonconsecutive rows, bindings, constraints and 8×5. Compare guarded 9/18 splits with FP64. At 34,768 read+combine 263.0933→239.9573 µs (18→9). [Routes](../../model-qwen-decoder/tests/decoder/long_decode_routes.cpp#L358)<!-- prefix: "void check_m" -->, [Launches](../../model-qwen-decoder/tests/decoder/long_decode_routes.cpp#L812)<!-- prefix: "static void " -->

### K/V producer remap probe

Two B200s: compare winners, acceptance, rank states and scoring carry at 16×5 (32,768–36,863) and 8×5 (≥131,072). Narrow/shallow and deep singleton controls skip remap.

### Ordered single-row attention checks

Build both binaries. Set `serial_ids` to ≥9,216 whitespace-delimited checkpoint IDs. Use reserved B200 and runbook `out`/`checkpoint`. [long decode runbook](../../model-qwen-decoder/tests/decoder/README.md#wide-long-context-decode)

```bash
CUDA_VISIBLE_DEVICES="$GPU_UUID" "$out/bin/long-decode-check" serial
CUDA_VISIBLE_DEVICES="$GPU_UUID" \
    "$out/bin/long-decode-routes" "$checkpoint" --serial-prefill "$serial_ids"
```

Compare tiled eager and one graph node at changing device position. Prime 9,216; restore 8,192; check one-row tail and force arena OOM for three-row tail. Require three score/replay pairs/row, zero tiled readers and next-request recovery.

Fixed Q/remapped KV chunked/tiled BF16 parity across both ranks, five spans (8,193–196,609) each. Sampled FP64 error ≤0.000083808. [Operator](../tests/decoder/long_decode_check.cu#L525)<!-- prefix: "void check_s" -->, [Checkpoint](../../model-qwen-decoder/tests/decoder/long_decode_routes.cpp#L686)<!-- prefix: "const auto [" -->, [Counts](../../model-qwen-decoder/tests/decoder/long_decode_routes.cpp#L67)<!-- prefix: "void check_s" -->
