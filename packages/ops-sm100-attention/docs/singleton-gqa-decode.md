# GQA decode and target verification

## Responsibilities and sources of truth

The backend picks B200 split-KV or generic SM100. The batch executor owns replay and scratch. Target attention owns KV append, causal reads, and output gating. [Device policy](../../model-qwen-decoder/src/runtime/backend/cuda_backend_policy.cpp#L17)<!-- prefix: "const bool b" --> · [Batch selection](../../model-qwen-decoder/src/decoder_batch_step.cpp#L201)<!-- prefix: "run = run_de" --> · [Graph dispatch](../../model-qwen-decoder/src/text/decoder_graph.cpp#L187)<!-- prefix: "DecodeRun ru" --> · [Score allocation](../../model-qwen-decoder/src/text/decoder_graph.cpp#L10)<!-- prefix: "ExactGqaWork" --> · [Eager attention](../../model-qwen-decoder/src/runtime/execution/decoder_forward_attention.cpp#L613)<!-- prefix: "if (batch.ta" --> · [Bound singleton](../../model-qwen-decoder/src/runtime/execution/decoder_forward_attention.cpp#L360)<!-- prefix: "for (int ind" --> · [Bound verification](../../model-qwen-decoder/src/runtime/execution/decoder_forward_attention.cpp#L467)<!-- prefix: "void attend_" -->

## Runtime path

B200 batch replay binds live singleton state after eager warmup. In vector attention, the bound shape switches from direct to split-KV at zero-based position 2,047 and can replay through the configured split end. The inline score capacity still guards the legacy direct route where no replacement score span applies. Positive MTP uses the [verification graph policy](../../model-qwen/docs/mtp.md#target-verification-graph). Serial generation stays eager when its request can enter the split window. [Replay policy](../../model-qwen-decoder/src/runtime/execution/decoder_execution_policy.cpp#L17)<!-- prefix: "bool Decoder" --> · [Shape and score guard](../../model-qwen-decoder/src/text/decoder_graph.cpp#L139)<!-- prefix: "const bool s" --> · [Serial selection](../../model-qwen-decoder/src/decoder.cpp#L606)<!-- prefix: "bool Decoder" -->

### Generic SM100 singleton

| Generic one-lane route | Guard and workspace | Sources |
| --- | --- | --- |
| Page-parallel narrow | 1,536–2,560 visible tokens with sufficient workspace. | [Narrow selection](../../model-qwen-decoder/src/text/decoder_graph.cpp#L195)<!-- prefix: "first.narrow" --> · [Narrow window](../src/mxfp8_gqa.cu#L468)<!-- prefix: "constexpr in" --> |
| Ordered scores and replay | Other rows with inline scores. Beyond that capacity, eager uses the scratch-free reader unless shared scores qualify. | [Inline scores](../../model-qwen-decoder/src/runtime/model/qwen_request.cpp#L285)<!-- prefix: "ExactGqaWork" --> · [Direct reader](../../model-qwen-decoder/src/runtime/execution/decoder_forward_attention.cpp#L244)<!-- prefix: "return mxfp8" --> |
| Shared scores, eager or replay | 32,768–36,864 visible tokens. Every GQA cache and page table must cover live rows. First use allocates 3,538,944 bytes (24 FP32 scores per position); each bind rounds stride to 128 tokens. Layers and requests reuse it in stream order. | [Eligibility and stride](../../model-qwen-decoder/src/text/decoder_graph.cpp#L35)<!-- prefix: "ExactGqaWork" --> · [Replay binding](../../model-qwen-decoder/src/text/decoder_graph.cpp#L95)<!-- prefix: "if (lane.sin" --> · [Score and replay](../src/mxfp8_gqa.cu#L814)<!-- prefix: "cudaError_t " --> |

<a id="scratch-free-ordered-attention"></a>

### Ordered single-row attention

On B200, eager vector prefill can use the same chunked ordered reader as draft attention. The visible span must exceed inline score capacity and fit the model context. Existing score scratch must hold one 4,096-token tile plus the FP32 carry. Each tile scores first and then replays in token order. The last tile writes the BF16 output. Invalid inputs or CUDA errors after selection propagate. [Eager route](../../model-qwen-decoder/src/runtime/execution/decoder_forward_attention.cpp#L237)<!-- prefix: "if (mode == " --> · [Eligibility](../src/text/gqa/draft_attention.cu#L446)<!-- prefix: "decoder::try" --> · [Score and replay order](../src/text/gqa/draft_attention.cu#L352)<!-- prefix: "cudaError_t " -->

When that route declines, eager prefill can use the scratch-free reader. It uses the tiny kernel below eight visible tokens, then stages 32 keys for two query heads with causal masking and token-order accumulation. Serial graphs with reserved KV beyond inline capacity use the tiled reader and reload device position on replay. [Tiled dispatch](../src/text/gqa/ordered_prefill.cu#L426)<!-- prefix: "cudaError_t " --> · [Serial graph dispatch](../../model-qwen-decoder/src/runtime/execution/decoder_forward_attention.cpp#L252)<!-- prefix: "if (capacity" --> · [Ordered kernel](../src/text/gqa/ordered_prefill.cu#L12)<!-- prefix: "__global__ v" --> · [Tile geometry](../include/sglang/text/mxfp8_gqa_prefill_common.cuh#L40-L41)<!-- prefix: "inline const" -->

### Draft singleton reroute

Scored draft singletons use the batch entry. Unscored seed skips attention. On B200, eligible lanes use grouped online split GQA at 2,048 or more visible tokens; other lanes stay per row. A geometry mismatch rejects the batch after possible earlier submission. Target scores choose winners and verified rows repair draft state, while approximate probabilities can change draft proposals. [Scored singleton](../../model-qwen-decoder/src/decoder_mtp.cpp#L542)<!-- prefix: "const DraftA" --> · [Batch entry](../src/text/gqa/draft_attention.cu#L547)<!-- prefix: "cudaError_t " --> · [Draft attention](../../api-protocols/docs/native-model-info.md#draft-attention)

### Grouped long draft reads

On B200, a scored draft wave with exactly 16 rows can launch one grouped online split read and combine per rank outside CUDA capture. Public TP2 submits the same wave to both draft shards. Each rank uses its two local KV heads, while an unsharded draft uses four. Every row must have a zero-based position of at least 32,768, a visible length of at most 262,144, readable pages, aligned buffers, and enough existing scratch. Rows in a group must agree on KV width. Shorter waves, capture, and clean declines use four-row packets or smaller tails. CUDA errors propagate. [Ranked proposal wave](../../model-qwen-decoder/src/decoder_tp.cpp#L275)<!-- prefix: "MtpDraftRequ" --> · [Per-rank draft read](../../model-qwen-decoder/src/text/draft_projection.cpp#L455)<!-- prefix: "work.read_at" --> · [Draft dispatch](../../model-qwen-decoder/src/text/draft_projection.cpp#L276)<!-- prefix: "void DraftPr" --> · [Grouped eligibility](../src/text/gqa/draft_attention.cu#L414)<!-- prefix: "std::optiona" --> · [Multistage split](../src/text/gqa_decode_split.cu#L980)<!-- prefix: "cudaError_t " -->

The scoped TP2 width-16 probe exercises ranked drafting with mixed prompt lengths from 127 to 32,771 tokens, including three lanes at or above 32,768. The direct short-prefill fixture exercises scalar draft attention. To verify the grouped long route, compare proposals, committed IDs, and restored state against four-row execution on 16 eligible long B200 TP2 lanes and confirm one grouped read on each rank. Also cover partial waves and clean decline. [Scalar draft fixture](../tests/mxfp8_gqa_short_prefill_check.cu#L83)<!-- prefix: "check(decode" -->

## Split-KV target attention

B200 ordinary text target rows use split-KV for 2,048–262,144 visible tokens, including the current token. Eligible positive-MTP vector verification also uses [compensated split-KV at 1,024–2,047](long-paged-decode.md#compensated-short-target-gqa), with ordered attention below and on a clean short-route decline. Bound replay tests live position on device. Split-KV expands paged MXFP8 to BF16, merges FP32 partials, rounds to BF16, and replays flagged heads in FP64. The reductions can change scores and greedy IDs. [Lower bound](../../ops-sm100/include/sglang/decoder_cuda.cuh#L244)<!-- prefix: "inline const" --> · [B200 upper bound](../../model-qwen-decoder/src/runtime/backend/cuda_backend_policy.cpp#L27)<!-- prefix: "backend.targ" --> · [Bound route and fallback](../src/text/gqa/target_split.cu#L157)<!-- prefix: "cudaError_t " --> · [Combine and FP64 replay](../src/text/gqa/target_split.cu#L84)<!-- prefix: "__global__ v" -->

### Batched eager verification

| Eager verify route | Eligibility, grouping, and fallback |
| --- | --- |
| Fused preprocessing through gating | Vector attention, full-context policy and 2–20 rows in the ordinary split window, or an eligible packet entirely in the compensated short window, including a singleton. Each row retains workspace, pages and position. Mixed groups can preprocess and append per row while sharing reads by route. Bound replay dispatches separately. [Eligibility and launch order](../../model-qwen-decoder/src/text/gqa/verify_batch.cpp#L18)<!-- prefix: "bool try_gqa" --> · [Eager fallback](../../model-qwen-decoder/src/runtime/execution/decoder_forward_attention.cpp#L770)<!-- prefix: "if (lower \u007c\u007c" --> |
| Ordered short scores | Eligible TP2 vector packets on the ordered path pair query heads in one score/replay kernel pair. Constrained or non-vector groups use per-row reads. [Short verify](../src/text/gqa/draft_attention.cu#L817)<!-- prefix: "cudaError_t " --> · [Eligibility](../src/text/gqa/draft_attention.cu#L797)<!-- prefix: "bool decoder" --> |
| Ordinary split launches | With full-context policy, alignment, and at most ten 64-token chunks per split on average per row, group 10–20 rows in one stage. QK transposes 16 keys across eight slots (six active) and restores token order before masking and softmax. Other eligible groups use up to five rows. Narrow, singleton, and bound launches use two stages. Scratch fits 16 splits per row. [Grouping](../src/text/gqa/target_split.cu#L240)<!-- prefix: "gqa_decode::" --> · [Launch geometry](../src/text/gqa_decode_split.cu#L973)<!-- prefix: "cudaError_t " --> · [Transposed scores](../src/text/gqa_decode_split.cu#L353)<!-- prefix: "__device__ v" --> |

The [MTP verifier](../../model-qwen/docs/mtp.md#runtime-path) owns acceptance and the committed KV prefix.

### TP1 short verification

The TP1 verifier shares decoded keys and values across two to five ordered vector attention rows from the same request. The selector can take these rows from within a packet and dispatch the other rows separately. The compensated splitter takes precedence in its eligible window. [Row selection](../../model-qwen-decoder/src/runtime/execution/decoder_forward_attention.cpp#L398)<!-- prefix: "ShortVerifyR" -->

Bound replay selects direct rows. Eager execution requires readable pages and sufficient score scratch, and excludes constrained rows. If the eager group declines, the existing per-row reader handles its rows. [Bound selection](../../model-qwen-decoder/src/runtime/execution/decoder_forward_attention.cpp#L490)<!-- prefix: "const bool s" --> · [Eager selection](../../model-qwen-decoder/src/runtime/execution/decoder_forward_attention.cpp#L736)<!-- prefix: "ShortVerifyR" --> · [Scratch guard](../src/text/gqa/draft_attention.cu#L797)<!-- prefix: "bool decoder" -->

Each row keeps its causal mask and existing score storage. The reader preserves the chronological FP32 recurrence before BF16 rounding. [Shared scores](../src/text/gqa/draft_attention.cu#L677)<!-- prefix: "__global__ v" --> · [Shared values](../src/text/gqa/draft_attention.cu#L729)<!-- prefix: "__global__ v" -->

### TP2 short verification

TP2 vector verification pairs adjacent query heads within each six-query group on the 12-query, two-KV-head shard. One score block dequantizes a key fragment for both queries, and one replay block shares the decoded value fragment. Each query retains its own FP32 scores, ordered softmax and accumulation, and BF16 output. Eligible ordered eager packets and bound replay share the paired dispatch. Other geometries keep the one-head specialization. [Paired launch](../src/text/gqa/draft_attention.cu#L627)<!-- prefix: "cudaError_t " --> · [Exact scores](../src/mxfp8_gqa.cu#L81)<!-- prefix: "__device__ _" --> · [Ordered replay](../src/mxfp8_gqa.cu#L219)<!-- prefix: "__device__ _" --> · [Bound reader](../src/text/gqa/draft_attention.cu#L866)<!-- prefix: "cudaError_t " -->

The canonical B200 qualification used server `ff9bb93` and its CUDA code against parent `cfa5163c`. All 14 normalized CUDA symbols were observed. Scalar and paired eager and replay controls matched bitwise in BF16, including rebound pages at positions 129, 1,792, and 2,046 for 5, 20, 40, and 80 rows. The fixed legacy operator suite matched 645,120 BF16 output bytes. At 1,792, the rank-local replay mean went from 120.605 to 108.735 µs for five rows and from 1,028.544 to 666.752 µs for 80 rows. The TP1 and TP2 HTTP controls matched greedy and seeded IDs, text, and finish, with 28 drafted, 18 accepted, and two and six graph launches respectively.

The two-rank Qwen C++ ABBA used 16 lanes at 1,792 and 32 output tokens per lane. The sum of full-model `DecoderBatch` advances with verification rows in the last warm wave averaged 549.529 → 501.147 ms for greedy and 1,095.420 → 975.402 ms for seeded sampling. Greedy arm ranges were 545.680–553.378 and 493.800–508.493 ms. Sampled arm ranges were 1,082.007–1,108.832 and 973.031–977.772 ms. Tokens, acceptance, and step transitions matched. Replay marked all 14 greedy advances and 24 of 27 sampled advances. The times include other model work within those advances and cover one phase of the C++ program.

Each exact boundary timing used one A/B pair. An eight-lane mixed-threshold replay marked all 27 advances in each arm and took 426.800 → 439.909 ms (+3.07%). The mixed forced-eager control marked zero of 27 and took 502.915 → 506.094 ms (+0.63%). The fully post-threshold control replayed all 17 advances and took 347.896 → 349.545 ms (+0.47%). The short seeded forced-eager control marked zero of 27 and took 1,047.830 → 949.725 ms. The repeated short replay arms and the single-pair threshold controls describe different fixture shapes.

Supplemental legacy fixtures matched 835,584 BF16 output bytes and exposed two narrow-reader slowdowns in uninstrumented CUDA-event ABBA. The 24Q/4KV device-bound narrow partition at zero-based row 1,789 took 45.170–45.210 → 47.534–47.669 µs (+5.34% in the means). The 12Q/2KV rank-cache case binds enough scratch to force narrow selection, then takes the ordered fallback at row 126. It took 17.251–17.476 → 18.574–18.577 µs (+6.98%). The bound grouped two-KV-head control at position 129 was near neutral in the fixed suite (18.574 → 18.563 µs) and +5.76% in the supplemental call sequence. Default B200 attention uses the vector path. These measurements characterize the exercised operator fixtures. [B200 attention policy](../../model-qwen-decoder/src/runtime/backend/cuda_backend_policy.cpp#L17)<!-- prefix: "const bool b" --> · [Direct bound selection](../../model-qwen-decoder/src/runtime/execution/decoder_forward_attention.cpp#L292)<!-- prefix: "cudaError_t " -->

Canonical receipts are under `artifacts/generalization/mini-profile/compact-842267cb.XcmaAudS`.


### Compensated short reader on the public wire

Hot raw-token SSE phases on B200 measured the following parent / compensated / pinned vLLM results.

| Native width and sampler | P90 score, output tok/s/user | Output tok/s/chip |
| --- | ---: | ---: |
| TP1 × 8 sampled | 28.299 / 35.012 / 43.392 | 291.200 / 397.812 / 372.307 |
| TP1 × 8 greedy | 51.895 / 51.499 / 45.572 | 442.545 / 503.262 / 434.759 |
| TP2 × 16 sampled | 37.003 / 42.369 / 87.752 | 277.220 / 327.592 / 678.027 |
| TP2 × 16 greedy | 53.832 / 49.034 / 149.551 | 420.977 / 384.747 / 1194.920 |

The sampled phases improved against the native parent. TP2 greedy lost score and throughput despite earlier first tokens. [Builds, threshold regressions, cache state and token differences](long-paged-decode.md#compensated-short-target-gqa-wire-controls)

### Shared KV reads for long K4 packets

Under the full-context policy, a 20-row eager packet can share reads across four distinct caches and page tables, with five consecutive positions in one 64-token chunk per request. Every zero-based position is 32,768–40,959, with readable KV, alignment and valid scratch. Each request/KV-head/split CTA shares staged K/V and scales across five rows, with independent masks and partials. Other packets use ordinary split. [Packet dispatch](../src/text/gqa/target_split.cu#L228)<!-- prefix: "if (count ==" --> · [Eligibility](../src/text/gqa_decode_split.cu#L838)<!-- prefix: "bool make_re" --> · [Causal operands](../src/text/gqa_decode_split.cu#L811)<!-- prefix: "if (chunk < " -->

### Tensor Core reads across long K4 packets

Full-context vector attention needs unconstrained rows, readable aligned KV, valid buffers, and distinct page tables per packet. Positions are zero-based. [Selection](../../model-qwen-decoder/src/text/gqa/verify_batch.cpp#L206)<!-- prefix: "int plan_gqa" -->

| Shape | Selection | Splits and scratch |
| --- | --- | --- |
| TP2, 8×5, 12 Q and 2 KV heads per rank | Starts 8,191–10,235 can cross chunks and pages. The fifth row reaches at most 10,239, averaging ≤10 chunks per split. An ineligible row sends the round to ordinary packets. [Shape guard](../../model-qwen-decoder/src/text/gqa/verify_batch.cpp#L189)<!-- prefix: "bool is_rank" --> · [Split packing rule](../src/text/gqa/geometry.cpp#L25)<!-- prefix: "bool support" --> | Up to 16 splits. |
| TP2, 16×5, 12 Q and 2 KV heads per rank | Starts 32,768–36,863 (32,769–36,864 visible). [Wide dispatch](../src/text/gqa_decode_long.cu#L825)<!-- prefix: "bool rank_wi" --> · [Scratch bound](../../ops-sm100/include/sglang/text/gqa/gqa_decode_long.cuh#L16)<!-- prefix: "static_asser" --> | 9 splits. 112,320 B per row. |
| One selected TP2 request, 12 Q and 2 KV heads per rank | One to five suffix rows starting at 32,768 or later. [Selection](../src/text/gqa_decode_long.cu#L836)<!-- prefix: "if (requests" --> · [Combine](../src/text/gqa/target_split.cu#L298)<!-- prefix: "if (splits =" --> | 32 splits. 399,360 B per row in the 496,640 B score buffer. [Scratch bound](../../ops-sm100/include/sglang/text/gqa/gqa_decode_long.cuh#L18)<!-- prefix: "static_asser" --> · [Buffer reuse](../../model-qwen-decoder/src/text/gqa/verify_batch.cpp#L8)<!-- prefix: "PagedDecodeB" --> |
| Other long waves, including TP1 singletons | One to five consecutive suffix rows from 32,768, including chunk and page crossings. [Sequence collection](../../model-qwen-decoder/src/text/gqa/verify_batch.cpp#L155)<!-- prefix: "int collect_" --> · [Eager dispatch](../../model-qwen-decoder/src/text/gqa/verify_batch.cpp#L251)<!-- prefix: "bool try_gqa" --> | 16 splits. [Split count](../src/text/gqa/decode_layout.cu#L14)<!-- prefix: "SGLANG_GQA_H" --> |

The reader stages 64-token tiles by TMA per request, KV head and split. BF16 QK produces FP32 scores. PV uses BF16 probabilities and residuals. KV append precedes the reader and combine. [Paged read](../src/text/gqa_decode_long.cu#L345)<!-- prefix: "__device__ v" --> · [Split bounds](../src/text/gqa_decode_long.cu#L682-L685)<!-- prefix: "const int to" --> · [Probability split](../src/text/gqa_decode_long.cu#L554)<!-- prefix: "const auto h" --> · [Operand slots](../src/text/gqa_decode_long.cu#L188)<!-- prefix: "struct align" --> · [Refill](../src/text/gqa_decode_long.cu#L431-L437)<!-- prefix: "wait(&shared" --> · [K release](../src/text/gqa_decode_long.cu#L475)<!-- prefix: "commit(&shar" --> · [Combine](../src/text/gqa/target_split.cu#L308)<!-- prefix: "cudaError_t " --> · [KV unpack](long-paged-decode.md#fused-long-reader-kv-unpack)

The K/V producer row XOR preserves operand layout. [Producer assignment](../src/text/gqa_decode_long.cu#L392-L393)<!-- prefix: "const auto r" --> · [Shape selection](../src/text/gqa_decode_long.cu#L824)<!-- prefix: "LongDecodeSh" -->

A B200 matrix matched 9,093,120 BF16 bytes across 32 cases. The TP2 first wave reused 67,968 cached tokens per lane and matched 144 output IDs and the verifier trace. Replay used 16 reader and 16 combine nodes per rank. Median reader sums fell from 2.169–2.174 to 2.064–2.066 ms at two active lanes and from 2.212–2.215 to 2.107–2.109 ms at four. Public wall-time runs used different later warm packets. See `artifacts/generalization/TensorGraphs.long-operands.ayFejLXK/public.X9xfG7jF/comparison.json`.

Vectorized FP32 score stores use an XOR column permutation for conflict-free softmax reads. On a B200, TP2 rank-shaped 16×5 reader-plus-combine replay at 67,968 tokens fell from 496.344 to 487.798 µs, and mixed widths from 364.999 to 360.490 µs. Both rank geometries and remapped pages matched bitwise across 44 eager and graph cases. [Column permutation](../src/text/gqa_decode_long.cu#L518)<!-- prefix: "__device__ _" --> · [Vector store](../src/text/gqa_decode_long.cu#L597)<!-- prefix: "asm volatile" -->

Complete tiles skip visibility checks. Tails mask later keys per row. At fixed splits, the warp shuffle keeps the softmax sum grouping. Query range checks flag nonzero magnitudes outside [2⁻¹⁰⁰, 2³⁰). Invalid visible KV, value scale codes above 129, nonfinite visible scores and base-2 softmax exponents below −126 also flag individual heads. Combine recomputes flagged or invalid heads over their visible histories in FP64, then rounds to BF16. Different split counts can change rounding. [Query flags](../src/text/gqa_decode_long.cu#L266)<!-- prefix: "__device__ v" --> · [Softmax](../src/text/gqa_decode_long.cu#L524)<!-- prefix: "__device__ _" --> · [Tail selection](../src/text/gqa_decode_long.cu#L629)<!-- prefix: "if (first_to" --> · [KV range flag](../src/text/gqa_decode_long.cu#L405)<!-- prefix: "if (invalid " --> · [Row repair flag](../src/text/gqa_decode_long.cu#L653)<!-- prefix: "const unsign" --> · [Combine fallback](../src/text/gqa/target_split.cu#L94)<!-- prefix: "if (!gqa_dec" --> · [FP64 head](../src/text/gqa/paged_decode.cu#L224)<!-- prefix: "__device__ v" -->

## Constraints and failure behavior

| Failure | Result |
| --- | --- |
| Clean shared-score OOM | Remember the failure. Long singleton steps use direct eager attention, and short replay stays eligible. Other allocation errors reach recovery. [Allocation fallback](../../model-qwen-decoder/src/text/decoder_graph.cpp#L10)<!-- prefix: "ExactGqaWork" --> |
| Recoverable graph rejection | Drain, destroy graph handles, and disable replay for the rejected shape. Eager may use the retained scores. Teardown drains and destroys graphs before freeing the buffer. [Graph recovery](../../execution-cuda/src/cuda_resources.cpp#L728)<!-- prefix: "bool Allocat" --> · [Teardown](../../execution-cuda/src/cuda_resources.cpp#L424)<!-- prefix: "CleanupError" --> |
| 20-row shared reader decline | Clean decline or recognized optional setup/launch rejection falls back for this packet. Later packets may retry. A pending or distinct recorded CUDA error blocks fallback and stays recorded. Clear only a matching recorded status. The returned status wins on hard failure. [Rejection handling](../src/text/gqa_decode_split.cu#L878)<!-- prefix: "std::optiona" --> |
| Eager long-reader decline | Clean device, shared-memory or tensor-map setup decline uses packet split on already appended KV, before gating. Pending errors and failed setup, reader or combine calls propagate without retry. A recorded terminal status wins over a nonterminal returned status. [Long setup](../src/text/gqa_decode_long.cu#L893)<!-- prefix: "std::optiona" --> · [Fallback after append](../../model-qwen-decoder/src/text/gqa/verify_batch.cpp#L301)<!-- prefix: "if (const au" --> · [Status precedence](../src/text/gqa_decode_long.cu#L815)<!-- prefix: "cudaError_t " --> |

## Verification

- Run the [batch CUDA Graph checks](../../generation-scheduler/tests/batch/README.md) on a reserved B200. At slot 31, the singleton fixture compares IDs and full BF16 scores against eager. It checks replacement and shape-local launch rejection. Split-KV still replays after its own warmup, including at 5,120 and 5,121 visible tokens. The `mxfp8-gqa-check` target compares BF16 scores on reversed pages and checks invalid arguments and bound replay. [Singleton fixture](../../model-qwen-decoder/tests/batch/batch_graph_lanes.cpp#L253)<!-- prefix: "void singlet" --> · [Exact operator check](../tests/mxfp8_gqa_check.cu#L535)<!-- prefix: "void check_e" -->
- Follow the [long decode runbook](../../model-qwen-decoder/tests/decoder/README.md#wide-long-context-decode). It covers split and combine geometry, shuffled pages, alignment, full context, FP64 recovery, and decode dispatch. Enable `--long-decode-check=y` and build `gqa-split-fp64-check`. Run it on the same reserved GPU for independent FP64 attention checks. For a changed reduction, use the [operator qualification policy](../../model-qwen/docs/performance.md#operator-qualification). [FP64 check](../tests/decoder/gqa_split_fp64_check.cpp#L159)<!-- prefix: "int main() t" -->
- Run the [K4 crossing fixture](../../model-qwen-decoder/tests/decoder/README.md#k4-boundary-crossings) and [mixed-request fixture](../../model-qwen-decoder/tests/decoder/README.md#mixed-k4-verification) for long attention. Check reader and combine counts, output IDs, ordinary remainder, clean decline, and error propagation. Follow the [MTP verification runbook](../../model-qwen/docs/mtp.md#verification) for acceptance cuts and continuation.

### TP2 8×5 shared-KV operator probe

On B200, check both first-position bounds, adjacent declines, and ineligible waves. The crossing case starts one request at 32,767. Its suffix starts at 32,768 and requires a 32-split reader and matching combine, with 36 rows on ordinary attention. Compare BF16 output and independent FP64 at fixed Q and KV. Time reader plus combine separately from enqueue. [Route cases](../../model-qwen-decoder/tests/decoder/long_decode_routes.cpp#L386)<!-- prefix: "void check_m" --> · [Crossing assertion](../../model-qwen-decoder/tests/decoder/long_decode_routes.cpp#L413)<!-- prefix: "expect({full" -->

### TP2 single-request split probe

On a B200, the isolated 32-split probe covered 15 cases and 595,968 output elements against independent FP64. Maximum absolute error was 0.000489123 and maximum normalized RMSE was 0.00168134. Scratch guards passed. At first position 203,776 with five rows, reader plus combine measured 353.551 µs at 16 splits and 188.096 µs at 32.

The ranked narrow and wide route checks passed. The production reader and combine passed 16 FP64 boundary and scratch guard cases on B200 covering 340,992 output values. Maximum absolute error was 0.00049132 and maximum normalized RMSE was 0.00167659.

### TP2 16×5 nine-split operator probe

On a B200, check launch order and geometry at the first-position bounds for 16×5. Require 16 splits for 79 rows and for sequences outside either bound, plus one ordinary row below the band. Cover nonconsecutive positions, graph bindings and constraints, and rerun the 8×5 coverage. Compare 9 and 18 splits against FP64 with guarded scratch. At first position 34,768, isolated reader plus combine took 263.0933 µs at 18 splits and 239.9573 µs at 9. The split count changes rounding. [Wide route cases](../../model-qwen-decoder/tests/decoder/long_decode_routes.cpp#L358)<!-- prefix: "void check_m" --> · [Launch checks](../../model-qwen-decoder/tests/decoder/long_decode_routes.cpp#L817)<!-- prefix: "static void " -->

### K/V producer remap probe

On two B200s, compare winners, acceptance, both rank states, and scoring-rank carry for 16×5 at positions 32,768–36,863 and 8×5 at positions starting at 131,072 or later. Check that narrower or shallower controls and deep singletons skip remapping.

### Ordered single-row attention checks

Build both binaries with the [long decode runbook](../../model-qwen-decoder/tests/decoder/README.md#wide-long-context-decode). Set `serial_ids` to a whitespace-delimited file of at least 9,216 valid checkpoint token IDs. Keep the reserved B200 and the `out` and `checkpoint` settings from that runbook. For the checkpoint fixture, start an isolated [LMCache daemon](../../sequence-cache/docs/serving/lmcache.md#start-the-daemon) on the same GPU with namespace `sglang`.

```bash
CUDA_VISIBLE_DEVICES="$GPU_UUID" "$out/bin/long-decode-check" serial
CUDA_VISIBLE_DEVICES="$GPU_UUID" LMCACHE_SOCKET="$LMCACHE_SOCKET" \
    "$out/bin/long-decode-routes" "$checkpoint" --serial-prefill "$serial_ids"
```

The operator fixture compares direct tiled output against a single captured node while changing the device position. The checkpoint fixture primes 9,216 tokens and restores the exact suffix checkpoint at 8,192 (`9,216 − 1,024`). It checks a one-row tail and forces arena allocation failure for a three-row tail. Each attention row must run three ordered score/replay pairs and no tiled reader. A subsequent unforced request must recover. [Operator fixture](../tests/decoder/long_decode_check.cu#L525)<!-- prefix: "void check_s" --> · [Checkpoint fixture](../../model-qwen-decoder/tests/decoder/long_decode_routes.cpp#L686)<!-- prefix: "const auto [" --> · [Launch counts](../../model-qwen-decoder/tests/decoder/long_decode_routes.cpp#L67)<!-- prefix: "void check_s" -->

On a B200 with fixed Q and remapped KV pages, the chunked reader matched the full tiled BF16 row bitwise in both rank geometries. The operator probe covered five visible spans from 8,193 to 196,609 tokens per geometry. Sampled FP64 error was at most 0.000083808.
