# Native MXFP8 flash prefill

## Responsibilities and sources of truth

| Part | Responsibility | Source |
| --- | --- | --- |
| Attention provider | Expose `sglang.ops.cuda.sm100.attention` 1.0.0. | [Attention ABI](../include/sglang/ops/sm100_attention.h#L208-L215)<!-- prefix: "struct Sglan" --> |
| SM100 provider | Bind attention at startup. Include both packages in explicit manifests. | [Provider binding](../../ops-sm100/src/plugin.cpp#L84-L106)<!-- prefix: "int start(co" --> |
| Decoder | Select tiles and append uncovered KV. | [Policy](../../model-qwen-decoder/src/decoder_prefill.cpp#L681)<!-- prefix: "void Decoder" --> · [Attention call](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_tiles.cpp#L371)<!-- prefix: "void Chunk::" --> · [Serial prefill](../../api-protocols/docs/text-serving.md#serial-prefill) · [Batch planner](../../generation-scheduler/docs/batch-graphs.md#runtime-path) |
| Native dispatcher | Select Flash, ordered or protected attention. | [Dispatch](../src/text/gqa/ordered_prefill.cu#L426)<!-- prefix: "cudaError_t " --> · [Paired attention](../src/text/mxfp8_gqa_prefill_tmem.cu#L595)<!-- prefix: "__global__ v" --> · [Single-CTA attention](../src/text/mxfp8_gqa_prefill_tmem.cu#L357)<!-- prefix: "__global__ v" --> |

## Runtime path

B200 automatic dispatch checks zero-based starts, alignment and device resources. Restored, media and scored requests use the same planner with lane-local inputs and scoring.

| Automatic single-lane TMEM route | Start position for 1,024 query rows |
| --- | --- |
| [Staged paired ordered](../src/text/gqa/tmem_staged.cu#L632)<!-- prefix: "if (position" --> | With eligible workspace, aligned 1,024-token starts at 1,024–31,744 and in-page offsets at 8,192–31,744. |
| [Raw paired ordered](../src/text/gqa/ordered_prefill.cu#L360)<!-- prefix: "return launc" --> | Any start 0–261,120 after staging declines or lacks workspace. |

| Other automatic path | Selection |
| --- | --- |
| Ordered partial TMEM | 148-SM SM100 tries stock 64-query for 1–1,023 rows at 32,769–262,144 visible. Tuned ragged selection and scale alignment apply through 32,768. Try [grouped attention](ordered-gqa-prefill.md#grouped-partial-grants) and [long serial TP2 staging](ordered-gqa-prefill.md#long-serial-tp2-tiles) before per-lane dispatch. [Partial TMEM selection](../src/text/gqa/ordered_prefill.cu#L364)<!-- prefix: "std::optiona" --> |
| [Paired raw TP2](ordered-gqa-prefill.md#paired-raw-tp2-partials) | Staging first, then eligible independent two-lane raw launch per rank. |
| Matched full tiles | Distinct text owners with equal aligned starts. Stage 4/2/1 lanes through 32,768/65,536/131,072 visible. Pairs start at 8,192–64,512. [Staging layout](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_staged_gqa.cpp#L470)<!-- prefix: "bool can_bat" --> |
| Mixed full tiles | Pair later owners at equal aligned starts 8,192–64,512. In 4,096-row groups, unmatched text at ≥32,768 can stage alone. Clean decline reads per lane. [Mixed dispatch](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_staged_gqa.cpp#L437)<!-- prefix: "void prefill" --> |
| Regular Flash | Causal 64-key tiles, BF16 products, FP32 online normalization, overlapped loads and masked tails. Full tile at 1,024 tries 88 rows/CTA. For aligned partials starting ≥4,096, try 32/48 if one SM wave fits, or 88 if it fits and 64 needs two waves. At 148 SMs, bands are 144–384/385–576/769–1,023. [Regular Flash](../src/mxfp8_gqa_prefill.cu#L471)<!-- prefix: "__global__ v" --> · [Partial dispatch](../src/mxfp8_gqa_prefill.cu#L639)<!-- prefix: "if (aligned_" --> |

### Long-tile TMEM pipeline

TMEM uses `sm_100a`, TMA, FP32 value accumulators and BF16 probabilities. Regular Flash uses `sm_100`. [TMEM build target](../xmake.lua#L36)<!-- prefix: "target(\"sgla" -->

| TMEM reader | Geometry and selection |
| --- | --- |
| Single CTA | Tuned 32-query at 144–384 rows, 64-query at eligible 385–512 and grouped ragged shapes, stock 64-query for long partials. Four-lane staging tries 64-query, then paired on clean decline. [Pipeline selection](../src/text/mxfp8_gqa_prefill_tmem.cu#L797)<!-- prefix: "const bool t" --> · [Setup and fallback](../src/text/gqa/tmem_staged.cu#L461)<!-- prefix: "std::optiona" --> |
| Paired | 128 queries/head pair in 64-key order. Synchronize before output and repair. Capture one raw node, maps by value, no global scratch. Keep operands live. [Arguments](../src/text/mxfp8_gqa_prefill_tmem.cu#L595)<!-- prefix: "__global__ v" --> |
| Page-wide | Eligible four-lane partials or one-/two-lane long groups. 128 keys, 64 queries and two heads per CTA. Ordered 64-key chunks with lane-local mask and repair. Multi-lane range validation and long-page setup need 16 B output alignment. On clean decline, long subgroups try paired and partials use grouped fallback. Only grouped partials allow listed launch rejections. Other submission errors propagate. [Page kernel](../src/text/gqa/tmem_staged_kernels.cu#L588)<!-- prefix: "__global__ _" --> · [Long-page setup](../src/text/gqa/tmem_staged.cu#L356)<!-- prefix: "std::optiona" --> · [Submission checks](../src/text/gqa/tmem_staged.cu#L498)<!-- prefix: "const bool s" --> · [Pipeline synchronization and layout](https://github.com/para1lel/sglang.cpp/blob/6debe50edccdeda34ff307235ed38e74b6b8f2ee/docs/flash-prefill.md#long-tile-tmem-pipeline) |

### Same-request causal GQA

The [causal projection path](../../execution-cuda/docs/native-prefill-workspace.md#causal-segments-within-one-grant) stages four consecutive 1,024-row text tiles at 1,024-aligned starts, including zero. Preserve Q/K norm and RoPE. Append uncovered KV, then predecode and read 4,096 queries. The 128-key reader covers 8,192–131,072 visible for TP2 (12Q/2KV per rank) and 32,769–131,072 otherwise. [Decoder guard](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_staged_gqa.cpp#L100)<!-- prefix: "bool prefill" --> · [Launcher](../src/text/gqa/tmem_staged.cu#L642)<!-- prefix: "launch_causa" --> · [Combined preparation](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_staged_gqa.cpp#L129)<!-- prefix: "auto combine" -->

TP2 issues next-page scores in a separate slot while waiting for current V and probabilities. Preserve softmax, rounding, value order, causal limits and FP64 repair. Through 32,768, clean page setup decline including descriptor OOM tries single-CTA staging. Allowlisted single-CTA predecode/read rejection falls back per segment on the same stream after append. Page submission and unexpected errors propagate. [Score issue](../src/text/gqa/tmem_staged_kernels.cu#L531)<!-- prefix: "static __dev" --> · [Descriptor setup](../src/text/gqa/tmem_staged.cu#L382)<!-- prefix: "if (const au" --> · [Reader fallback](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_staged_gqa.cpp#L144)<!-- prefix: "for (int lan" --> · [Page submission](../src/text/gqa/tmem_staged.cu#L498)<!-- prefix: "const bool s" -->

Compare with per-segment reads at fixed grants/policy. Match full BF16 vocabulary rows, sampled scores and IDs, hidden/residual rows, target/draft KV and GDN. Cover zero, 8,192, 32,768, 131,072, unequal grants and clean decline. [B200 operator replay](../../execution-cuda/docs/native-prefill-workspace.md#tp2-causal-gqa-operator-replay)

### Warm cached GQA through the full context

Eager Tensor Core TP1/TP2 resident BF16 needs text, ≥16,384 cached GQA tokens, start ≥16,384 and end ≤262,144. Floor 128 rows, or 1–127 for TP2 above 32,768 visibility. Final short segments can extend the lease. Consecutive three-/four-full-tile groups need start and cached tokens ≥32,768. Both TP2 planes must fit. [Warm grant selection](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_plan.cpp#L275)<!-- prefix: "bool wants_r" -->, [Sizing and retry](../../execution-cuda/docs/native-prefill-workspace.md#dedicated-long-context-staging), [Both-rank staging](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_tiles.cpp#L324)<!-- prefix: "PrefillGqaSt" -->

Unaligned starts are eligible. Append uncovered KV, predecode and apply absolute masks. A clean group decline reads prepared tiles individually. Clean tile decline tries ordinary long-serial staging, then ordinary attention. [Causal group](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_staged_gqa.cpp#L100)<!-- prefix: "bool prefill" -->, [Tile reader](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_tiles.cpp#L345)<!-- prefix: "void Chunk::" -->, [Warm launcher](../src/text/gqa/tmem_staged.cu#L707)<!-- prefix: "decoder::try" -->, [scheduler preference](../../execution-cuda/docs/native-prefill-workspace.md#causal-segments-within-one-grant)

At fixed grants/pages check starts 16,383/16,384, rows 127/128 and 991/992, short TP2 at 32,768/32,769, three-/four-tile groups, unaligned starts, scalar grants and visible-KV repair through 262,144. Test both rank-pressure orders and the original extent retry. Row scratch on either rank disables dedicated staging on both. Propagate unexpected CUDA errors. [Earlier resident floor checks](../../model-qwen-decoder/tests/decoder/tp2/prefill_plan_check.cpp#L259)<!-- prefix: "void check_e" -->, [Planner boundary checks](../../model-qwen-decoder/tests/decoder/tp2/prefill_plan_check.cpp#L231)<!-- prefix: "void check_r" -->, [TP2 short-tail checks](../../model-qwen-decoder/tests/decoder/tp2/prefill_plan_check.cpp#L284)<!-- prefix: "void check_r" -->

22 B200 cases matched 98,463,744 BF16 values. Fixed TP1/TP2 grants matched BF16 and winners at 383/383, 992/992, 640/800 and 640/640 then 2,432/2,432. Matched public TP2 warm output used 640 then 2,432 rows/lane and 64→96 staged launches/rank. Ordered and paired cold-primer controls each matched across builds but chose different tokens between schedules.

FP64 comparison of 198,180,864 values in 24 cases peaked at 0.0086611 absolute and 0.0023062 normalized RMSE. Clean scratch declines covered missing/short/overlapping spans and capture. Production stays eager. Isolated raw/staged probes matched eager bitwise in 24 remaps/rebinds. Raw replay saved 0.158–1.066 µs/call. Staged replay ranged from +0.136 to −1.321 µs. `artifacts/generalization/proof/composed-tail-bridge.WQFYkDyH/{validated.log,native-aa-validation.log,pair-validation.log}` · `artifacts/generalization/prefill-capture/device.q7pjAJ50/{raw,staged}.log`

## Constraints and failure behavior

| Route | Eligibility or dynamic shared bytes, plus static allocation |
| --- | --- |
| Regular Flash | 144–1,024 rows, 16 B payload alignment, visible = start + rows ≤262,144. Public/model multirow dispatch is shared. Model singleton uses ordinary forward. [Eligibility](../src/text/gqa/ordered_prefill.cu#L448)<!-- prefix: "if (flash_el" --> · [Public entry](../src/text/gqa/ordered_prefill.cu#L458)<!-- prefix: "cudaError_t " --> · [Decoder](../../model-qwen-decoder/src/decoder_prefill.cpp#L548)<!-- prefix: "if (rows == " --> |
| Regular variants | 32/48/88 rows use 135,440/152,464/195,024 dynamic B. 64-row async/sync use 169,488/135,696 B. Async needs both scale bases 8 B aligned. Select a fitting variant. |
| Ordered TMEM | Capability 10.0, signed 32-bit TMA token coordinates, single CTA 214,016 B. Raw dispatch uses one stock/tuned kernel without device scratch allocation. [Resource checks](../src/text/mxfp8_gqa_prefill_tmem.cu#L772)<!-- prefix: "std::optiona" --> |
| Raw paired TMEM | Four 16 B-aligned KV bases, 416 threads, resident two-CTA cluster, 218,112 B. [Paired checks](../src/text/mxfp8_gqa_prefill_tmem.cu#L883)<!-- prefix: "std::optiona" --> · [Device and occupancy](../src/text/mxfp8_gqa_prefill_tmem.cu#L728)<!-- prefix: "std::optiona" --> |

Clean raw/partial TMEM decline tries eligible regular Flash. Unaligned payloads or known Flash resource shortfall use [ordered fallback dispatch](ordered-gqa-prefill.md#constraints-and-failure-behavior). Missing buffers, short pages or explicit Flash tensor-map failure return `cudaErrorInvalidValue`. [staged scratch and fallback](../../execution-cuda/docs/native-prefill-workspace.md#constraints-and-failure-behavior) · [Encoder](../src/text/gqa/tmem_staged.cu#L53)<!-- prefix: "std::optiona" --> · [Submission](../src/text/mxfp8_gqa_prefill_tmem.cu#L907)<!-- prefix: "return cudaL" -->

Clean 32-query setup decline returns to ordinary dispatch at 144–255 rows and can try stock 64-query for eligible ragged shapes. Clean tensor-map decline returns to ordinary dispatch. Pending/unexpected CUDA errors propagate. Recorded terminal status wins over nonterminal launch failure. Successful launch returns recorded status. [Setup fallback](../src/text/mxfp8_gqa_prefill_tmem.cu#L810)<!-- prefix: "if (pipeline" --> · [Submission status](../src/text/gqa/tmem_staged.cu#L17)<!-- prefix: "cudaError_t " -->

Out-of-range Q or visible KV triggers protected repair for affected rows and head pairs. Ordered TMEM repairs after release. Invalid KV affects only rows that can see it. Protected attention retains selective FP64 recovery. [Single-CTA ordered repair](../src/text/gqa/tmem_ops.cu#L592)<!-- prefix: "__device__ _" -->

### Reference implementations

See the [upstream attention and operand-precision references](https://github.com/para1lel/sglang.cpp/blob/6debe50edccdeda34ff307235ed38e74b6b8f2ee/docs/flash-prefill.md#reference-implementations) for SGLang, FlashInfer, CUTLASS, FlashAttention-4, and DeepGEMM.

## Verification

Run [Flash regression](../tests/mxfp8_gqa_flash_check.cu#L928)<!-- prefix: "void check_f" --> on a reserved B200 using [checker commands](../../model-qwen/docs/development.md#gqa-verification). Require FP64 sampled absolute error <0.08 and normalized RMSE <0.005. [FP64 limits](../tests/mxfp8_gqa_flash_check.cu#L378)<!-- prefix: "if (max_abs " -->

Cover 143/144, 191/192/193 and unaligned scales; final-row nonfinite channels; 32,768/32,769 partials; 131,072/131,073 full tiles; and aligned/unaligned replay through 262,144. At 32,769 compare wide and sync Flash. [partial boundary cases](../tests/mxfp8_gqa_flash_check.cu#L769)<!-- prefix: "void check_p" --> · [Tail recovery](../tests/mxfp8_gqa_flash_check.cu#L813)<!-- prefix: "void check_t" --> · [long-context cases](../tests/mxfp8_gqa_flash_check.cu#L719)<!-- prefix: "void check_l" -->

Require ordered/protected BF16 bitwise parity for finite ordered FP32 results and independent FP64 recovery. Follow [exact prefill runbook](../../generation-scheduler/tests/prefill/README.md) for exact. For preserved arithmetic match all BF16 attention and vocabulary outputs, and greedy IDs with fixed grants, checkpoint Q/KV and teacher tokens. Use [operator qualification procedure](../../model-qwen/docs/performance.md#operator-qualification) for reordered arithmetic. Cover remaps, unwritten tails and unchanged shapes.

Check dispatch/alignment at 4,096 and require one automatic graph node. [lower-edge cases](../tests/mxfp8_gqa_flash_check.cu#L702)<!-- prefix: "void check_p" --> · [Graph checks](../tests/mxfp8_gqa_flash_check.cu#L323)<!-- prefix: "void check_d" --> · [historical split checks](https://github.com/para1lel/sglang.cpp/blob/93648269d852e0fee78f7af4d1c3ffe4897aa361/tests/mxfp8_gqa_flash_check.cu#L352)<!-- prefix: "void check_t" -->

### Paired ordered TMEM verification

Check aligned/unaligned 1,024-row remapped capture with one paired node and BF16 parity. Compare 1,023-row sync Flash with unaligned V scales. Cover page offsets 1/63/64/127, short page counts and causal repair after visible V mutation. Check unaffected rows/heads, unwritten tails with memcheck/initcheck/synccheck, and record racecheck coverage. [aligned regression](../tests/mxfp8_gqa_flash_check.cu#L605)<!-- prefix: "void check_p" --> · [unaligned regression](../tests/mxfp8_gqa_flash_check.cu#L682)<!-- prefix: "void check_u" -->

Check raw at zero, singleton at 31,744/32,768, groups at 1,024/7,168/8,192/130,048, both visibility transitions, off-grid starts, mixed order and misalignment. Compare staged 1/2 lanes with paired for full BF16 scores, IDs, GDN, hidden/residual, target KV and draft continuation. Use FP64 causality samples. Match clean fallback, propagate submission errors and time isolated B200 raw paired graphs A/B/B/A. Record grant shape and visibility. For 256/512-row grants, run [partial-grant checks](ordered-gqa-prefill.md#verification)

### Ordered TMEM operator verification

Repeat remaps and causal boundaries with visible KV NaNs and query infinity. Compare BF16 against wide Flash. For isolated timing, report the B200 rank configuration, row count and visible span.

### Split TMEM operator verification

Verify graph replay, output guards, and causal invariance at 65,536, 98,304, and 131,072 visible tokens. Compare with FP64 on identical packed KV. Inject unsupported device or resource settings and split or merge failures to check fallback, error propagation, and scratch release. The archived probe measured lower operator latency including the merge.

### TMEM checkpoint verification

The split TMEM checkpoint probe changed greedy first tokens at 65,536 and 98,304 tokens. The retired page-128 study changed first tokens at 16,384 and 32,768 tokens. [Page-128 study](https://github.com/para1lel/sglang.cpp/blob/4dd8c887c278c67744ed80e7feb2a825a92197a2/docs/sm100-page128-prefill.md)
