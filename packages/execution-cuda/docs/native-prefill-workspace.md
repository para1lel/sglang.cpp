# Native prefill workspace

## Responsibilities and sources of truth

The decoder lends arena spans to singleton and grouped GQA. Attention dispatch selects staged, raw grouped, or per-lane work. The paired launcher checks eligibility and submits on the workspace stream. [Tile layout](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_tiles.cpp#L76)<!-- prefix: "TileBuffers:" --> · [Scratch view](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_tiles.cpp#L101)<!-- prefix: "PairedPrefil" --> · [Singleton selection](../../ops-sm100-attention/src/text/gqa/ordered_prefill.cu#L345)<!-- prefix: "std::optiona" --> · [Grouped dispatch](../../model-qwen-decoder/src/decoder_prefill.cpp#L402)<!-- prefix: "void prefill" --> · [Staged launch](../../ops-sm100-attention/src/text/gqa/tmem_staged.cu#L573)<!-- prefix: "std::optiona" -->

## Runtime path

B200 lends projection workspace to eligible eager 1,024-row text tiles and [partial-grant subgroups](../../ops-sm100-attention/docs/ordered-gqa-prefill.md#grouped-partial-grants). A 1,024-row tile at start zero uses raw paired attention. [Attention dispatch](../../ops-sm100-attention/docs/flash-prefill.md#runtime-path) · [Singleton bound](../../ops-sm100-attention/src/text/gqa/tmem_staged.cu#L632)<!-- prefix: "if (position" -->

| Scratch | Physical span (inclusive start, exclusive end) | One tile capacity | Contents at start 31,744 | Four-tile capacity | Subgroup maximum contents |
| --- | --- | ---: | ---: | ---: | ---: |
| BF16 K | `mlp_gate` through `mlp_up`, bounded by `q_gate` | 68 MiB | 64 MiB | 272 MiB | 256 MiB |
| BF16 V and invalid-token indices | `gdn_qkv`, `gdn_z`, `gdn_b`, `gdn_a` and GDN scratch, bounded by `activation.values` | 64.1875 MiB | 64 MiB + 4 KiB | 256.75 MiB | 256 MiB + 16 KiB |

Each disjoint span allows 127 bytes of 128-byte alignment padding. A [staged subgroup](../../ops-sm100-attention/docs/flash-prefill.md#runtime-path) covers up to 131,072 visible tokens total. Partial groups round each span to whole pages and assign lane offsets. Both spans must fit the combined page count. Subgroups reuse them on one stream without device allocation. GQA keeps exclusive use through the last read, then MLP/GDN can overwrite them. Allocation release follows on the same stream. [Arena allocation](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_workspace.cpp#L77)<!-- prefix: "PrefillWorks" --> · [Scratch sizing](../../ops-sm100-attention/src/text/gqa/tmem_staged.cu#L590)<!-- prefix: "const auto p" --> · [Layer loop](../../model-qwen-decoder/src/decoder_prefill.cpp#L440)<!-- prefix: "run_layers(" --> · [Release](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_workspace.cpp#L258)<!-- prefix: "cudaError_t " -->

Predecode expands paged MXFP8 to BF16 and zero-fills partial-group lanes past their visible end. See [the paired kernel](../../ops-sm100-attention/docs/flash-prefill.md#long-tile-tmem-pipeline) for separate K/V TMA producers and alternating stages. [Predecode](../../ops-sm100-attention/src/text/gqa/tmem_staged_kernels.cu#L77)<!-- prefix: "__global__ v" --> · [Producers](../../ops-sm100-attention/src/text/gqa/tmem_staged_kernels.cu#L173)<!-- prefix: "static __dev" -->

The [CUDA 13.4 stream ordering guide](https://docs.nvidia.com/cuda/archive/13.4.3/cuda-programming-guide/02-basics/asynchronous-execution.html#cuda-stream-ordering) defines the execution order. The [CUTLASS SM100 MLA change](https://github.com/NVIDIA/cutlass/pull/2472) illustrates a two-CTA asynchronous attention pipeline. The native route uses its own MXFP8 layout and arithmetic.

### Dedicated long-context staging

The prefill workspace takes one general-arena lease for row scratch and optional BF16 K/V staging. The staging planes are disjoint from each other and from the row scratch. Both start on 128-byte boundaries. The V span ends with one `int` per page and local KV head for invalid-token metadata. [Layout and lease](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_workspace.cpp#L93)<!-- prefix: "const auto b" --> · [Plane views](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_workspace.cpp#L117)<!-- prefix: "auto* keys =" -->

Cap visibility at 262,144 and round up to 128-token pages. At that limit, TP1's four local KV heads require 512 MiB per BF16 plane plus 32 KiB of metadata. TP2's two local KV heads require 256 MiB per plane plus 16 KiB of metadata per rank. These sizes exclude row scratch and its alignment padding. [Page and head sizing](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_workspace.cpp#L96)<!-- prefix: "const auto p" -->

The preferred lease covers resident segments of at least 128 rows with both cached length and segment start at least 32,768. Without such a segment, it also considers a cached length and start of at least 16,384. The fallback keeps the 992-row resident extent, or the 128-row extent when neither the 992-row nor ordinary long-serial route applies. A larger ordinary long-serial span takes precedence in either lease. TP2 also sizes staging for eligible final segments of 1–127 rows within multirow grants. All extents use the same page rounding and visibility limit. [Staging plan](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_plan.cpp#L321)<!-- prefix: "PrefillStagi" --> · [Ranked extent](../../model-qwen-decoder/src/decoder_prefill.cpp#L638)<!-- prefix: "const auto s" --> · [Short-tail extent](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_plan.cpp#L303)<!-- prefix: "int ranked_t" -->

For two 640-row grants starting at 64,896, the fixed-grant workspace rose from 319,447,040 to 587,890,688 B in TP1 and from 319,447,040 to 453,668,864 B in TP2. In the matched TP2 serving pair, the first warm grant had the same 134,221,824 B increase. The second grant retained a 649,531,520 B workspace and the reported request peak stayed at 897,739,232 B. Earlier fixed-grant pressure controls kept the original 319,447,040 B workspace and matched full logits and saved state. See `artifacts/generalization/proof/composed-tail-bridge.WQFYkDyH/{validated.log,pair-validation.log}` and `artifacts/generalization/prefill-plan/partial-promotion.Xuj4sXKG/{tp1.Iij4LDg7,tp2.VOXj2aci}/compare.jsonl`.

If the TP2 short-tail extent fits the preferred span, the workspace enables resident reads within that span. If the tail needs more pages, try its larger span first. On clean allocation pressure, retry the original preferred span, then a smaller fallback if it saves pages, then row scratch alone. TP2 uses the common minimum K/V capacities and requires both resident flags for resident reads. If either rank only has row scratch, both dispatch without dedicated staging. A fitting rank can retain its larger span until prefill completes. The arena releases each lease on its owning stream after all users finish. [Lease retry](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_workspace.cpp#L123)<!-- prefix: "const auto p" --> · [Both-rank gate](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_tiles.cpp#L324)<!-- prefix: "PrefillGqaSt" --> · [Stream-ordered release](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_workspace.cpp#L258)<!-- prefix: "cudaError_t " -->

In a fixed TP2 check, two 2,432-row grants starting at 65,536 used three groups. The per-rank workspace rose from 649,531,520 to 650,317,976 B. With one rank under contiguous allocation pressure, that rank kept 649,531,520 B and both followed the original attention routes. The fitting rank retained the extra 786,456 B until prefill completion. A row-scratch-only peer leased 511,115,264 B and both ranks used unstaged attention. A matched TP2 request-local check used grants of 640 and 2,432 rows, matched output and verification rows, and increased the second reserve from 393,973,888 to 394,760,344 B. A separate public TP2 pair had different grant schedules across builds. See `artifacts/generalization/prefill-plan/resident-extent.naBXVp5D/run.n6YPFKs2/tp2/{baseline,candidate}.{tsv,stderr}` and `artifacts/generalization/prefill-plan/resident-extent.naBXVp5D/run.IPFfYqDF/tp2/{baseline,candidate}/result.json`.

A matched one-request greedy MTP4 check restored 29,952 rows and computed 3,072 in indexed grants of 2,816 and 256. Eight token IDs, cache counters, and verification work matched. TTFT changed from 302.195 to 231.910 ms at TP1 and from 243.140 to 195.011 ms at TP2. The first grant temporarily used 134,221,824 additional bytes at TP1 and 67,110,912 B per TP2 rank. The second stayed at 63,889,408 B per rank. A separate fixed-grant pressure probe held one rank to its 383,336,448 B row lease. TP2 fell back on both ranks even when the other leased the preferred planes. Output and cache contents matched and elapsed time stayed near 163 ms at TP1 and 126 ms at TP2. Receipts are under `artifacts/generalization/prefill-plan/stage-floor.cDfOa4EU/{service-run.CmgcecbN,model-run.oFjcwdDi}`.

## Constraints and failure behavior

`workspace_bytes` includes active staging spans leased from the shared [device arena](../../sequence-cache/docs/serving/request-memory.md). The backing allocation stays committed for later leases. [Workspace accounting](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_workspace.cpp#L137)<!-- prefix: "std::size_t " -->

| Condition | Outcome |
| --- | --- |
| Arena exhaustion | See [staging lease retry](#dedicated-long-context-staging). Ordinary prefill tries 128 rows on a large decline, then goes row-wise if scratch remains unavailable. Single rows use row-wise. Other allocation errors propagate. [Lease retry](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_workspace.cpp#L123)<!-- prefix: "const auto p" --> · [Ordinary retry](../../model-qwen-decoder/src/decoder_prefill.cpp#L701)<!-- prefix: "if (workspac" --> |
| Release event failure | The arena fences the owning stream before returning the span. Explicit workspace close checks the release status. [Arena release](../src/arena.cpp#L481)<!-- prefix: "cudaError_t " --> · [Workspace close](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_workspace.cpp#L268)<!-- prefix: "void Prefill" --> |
| Missing/undersized scratch, capture or optional setup rejection | Decline before staging (including resource, tensor-map and descriptor OOM setup rejection). Batch requires an explicit current-context stream and disjoint output/scratch/live ranges in each subgroup. [Capture check](../../ops-sm100-attention/src/text/gqa/tmem_staged.cu#L605)<!-- prefix: "const auto c" --> · [Stream check](../../ops-sm100-attention/src/text/gqa/tmem_staged.cu#L231)<!-- prefix: "std::optiona" --> · [Range check](../../ops-sm100-attention/src/text/gqa/tmem_staged.cu#L617)<!-- prefix: "if (!valid_s" --> · [Tensor maps](../../ops-sm100-attention/src/text/gqa/tmem_staged.cu#L425)<!-- prefix: "const auto e" --> |
| Recognized staged launch rejection | A clean staged decline uses the eligible raw or lane-local route. Already submitted predecode orders fallback and reuse on the same stream. Unexpected and pending submission errors propagate. [Submission handling](../../ops-sm100-attention/src/text/gqa/tmem_staged.cu#L261)<!-- prefix: "std::optiona" --> · [Full-tile fallback](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_staged_gqa.cpp#L378)<!-- prefix: "const int vi" --> |
| Paired graph capture | Record raw with maps by value and no staging scratch. Keep cache, page table, queries and output valid through replay. [Raw launch](../../ops-sm100-attention/src/text/mxfp8_gqa_prefill_tmem.cu#L883)<!-- prefix: "std::optiona" --> · [CUDA graph capture](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-programming-guide/04-special-topics/cuda-graphs.html#stream-capture) |

## Multi-request text prefill

The [batch planner](../../generation-scheduler/docs/batch-graphs.md#runtime-path) sends generation and scoring to one prefill executor, separate from decode. Compatible work groups into tiles of at most 1,024 rows. Order, KV, recurrence, rotary positions, media, scores and outputs stay request-local. On [Cache restore](../../sequence-cache/docs/prefix-cache.md#checkpoint-compatibility-and-resume), fully covered GQA tiles project only queries and gates. Others append only uncovered KV. [Attention dispatch](../../ops-sm100-attention/docs/flash-prefill.md#runtime-path) · [Step dispatch](../../model-qwen-decoder/src/decoder_batch_step.cpp#L205)<!-- prefix: "if (max_rows" --> · [Grant assembly](../../model-qwen-decoder/src/decoder_batch_step.cpp#L245)<!-- prefix: "void Decoder" --> · [Cached GQA append](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_tiles.cpp#L282)<!-- prefix: "void Chunk::" -->

### Projection pairs for MTP

The planner visits the first unconsumed grant. It first tries the eligible [resident causal preference](#causal-segments-within-one-grant), then a ranked cold pair, distinct full tiles, three or four causal tiles within one grant, or compatible terminal partials. Each tile carries its source grant and offset. Each lane keeps its own KV, recurrence, absolute position and draft state. [Cursor](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_plan.cpp#L152)<!-- prefix: "bool next(Pr" -->

| Group per tile offset | Eligibility and example | Active workspace |
| --- | --- | ---: |
| 4,096 rows | Up to four distinct full tiles, two cold TP2 grants contributing two tiles each, or four causal tiles from one grant. | 1,022,230,528 B |
| 2,048 rows | Two independent 1,024-row tiles. The planner can choose a nonadjacent matching pair; eligibility is local to the tiles available for the step. | 511,115,264 B |
| 1,024 rows | Ordinary tile. | 255,557,632 B |

The scheduler sizes one reusable workspace for the largest planned group or ordinary tile. It tries a larger lease when the resident-first plan needs more rows, and uses that plan only with the required resident planes. On a clean decline it tries the ordinary group plan with its original workspace size. If that lease also declines, it replans with a 2,048-row group cap or returns to ordinary prefill. TP2 acquires both rank-local leases before grouped submission and releases provisional leases before retrying. [Sizing and fallback](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_plan.cpp#L390)<!-- prefix: "const auto p" --> · [Plan retry](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_plan.cpp#L395)<!-- prefix: "for (;;) {" --> · [Ranked lease](../../model-qwen-decoder/src/decoder_prefill.cpp#L663)<!-- prefix: "[&](int capa" -->

[Grouped GDN](../../ops-sm100/docs/gdn-prefill.md#runtime-path) uses disjoint request spans. Four aligned tiles can use [batched staged GQA](../../ops-sm100-attention/docs/flash-prefill.md#runtime-path). Mixed groups can choose nonadjacent long pairs and retain per-lane dispatch for uncovered tiles. [Layerwise plan](../../model-qwen-decoder/src/decoder_prefill.cpp#L104)<!-- prefix: "PrefillGroup" --> · [Attention partners](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_staged_gqa.cpp#L401)<!-- prefix: "std::optiona" -->

### Paired 2,048-token TP2 prompts

B200 TP2 can group the first two 1,024-row tiles from each of two distinct cold text grants starting at zero. Each grant may continue beyond the selected 2,048 rows. Attention and recurrence advance in request order. A clean peer allocation decline releases the provisional primary workspace before a narrower retry. Unexpected CUDA errors propagate. [Cold pair selection](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_plan.cpp#L57)<!-- prefix: "bool cold_pa" --> · [Ranked schedule](../../model-qwen-decoder/src/decoder_prefill.cpp#L630)<!-- prefix: "bool try_pre" --> · [Clean allocation fallback](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_plan.cpp#L391)<!-- prefix: "auto& candid" -->

### Seed scratch

TP2 seed projects and appends the rank-local KV shard on each rank and validates equal starting draft prefixes. Draft rows use the shifted prompt tokens and matched rank-local seed buffers. Verify both ranks’ seeds at the prefill/first-target boundary. [Ranked draft seed](../../model-qwen-decoder/src/text/draft_projection.cpp#L741)<!-- prefix: "void MtpDraf" -->

### Partial-grant projection groups

After full-tile and causal options, the planner can group compatible terminal partials from distinct grants in source order. Each partial fits within one tile, starts at the grant’s unconsumed offset, and has 256–1,024 rows on TP1 or 128–1,024 on TP2. The total fits the selected group cap, up to 4,096 rows. [Partial cursor](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_plan.cpp#L172)<!-- prefix: "add(step, fi" -->

Groups share projections and MLP. Uniform 8×512 or 16×256 groups can share [RMSNorm and GQA postgate preparation](../../ops-sm100/docs/fp8-prefill-projections.md#attention-output-quantization). [Grouped staged and ordered GQA](../../ops-sm100-attention/docs/ordered-gqa-prefill.md#grouped-partial-grants) and [grouped GDN](../../ops-sm100/docs/gdn-prefill.md#grouped-partial-grants) qualify separately, with per-lane fallback. [Layerwise dispatch](../../model-qwen-decoder/src/decoder_prefill.cpp#L402)<!-- prefix: "void prefill" -->

Eligible groups can use [dedicated staging](#dedicated-long-context-staging). If the base workspace cannot be leased for the selected plan, the executor declines before grouped submission. [Workspace selection](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_plan.cpp#L387)<!-- prefix: "int max_rows" -->

With `--trace-batches`, `layerwise_prefill_groups` counts groups, `rows` counts combined rows and `workspace_bytes` reports the step’s largest active prefill workspace. [Batch trace](../../generation-scheduler/src/batch_trace.cpp#L41)<!-- prefix: "if (stats.la" -->

### Causal segments within one grant

The resident preference gives a causal group priority over pairing when the first unconsumed text grant has three or four complete 1,024-row tiles and starts on a 1,024-token boundary. The request must have at least 32,768 cached GQA tokens, the group must start at or beyond 32,768 and end by 262,144, and the lease must provide the dedicated planes on both TP2 ranks. Otherwise the ordinary order applies: pair eligible grants first, then try the causal group. GDN advances in causal order. A clean staged decline reads the prepared segments individually. Ordinary prefill resumes at the first unprocessed row. TP2 mirrors the source grant and offset. [Resident eligibility](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_plan.cpp#L141)<!-- prefix: "bool prefer_" --> · [Selection order](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_plan.cpp#L152)<!-- prefix: "bool next(Pr" --> · [Causal GQA](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_staged_gqa.cpp#L100)<!-- prefix: "bool prefill" --> · [Ranked schedule](../../model-qwen-decoder/src/decoder_prefill.cpp#L630)<!-- prefix: "bool try_pre" -->

In a scoped B200 comparison of a 65,536-token cached prefix and a 3,072-row suffix, TP1 and TP2 each matched all 258 output IDs, text, and usage against the prior planner. The resident-first group increased transient prefill workspace by 255,557,632 B per rank. In the separate TP2 case with 64,896 cached tokens and a 3,072-row continuation, the retained schedule used 640- and 2,432-row grants. Neither contains three full tiles, so the new preference cannot apply to that decomposition. See `artifacts/generalization/proof/wide-warm-intersection.gwnaDf24/{combined-warm-attribution,aligned-physical-attention}.log`.

### TP2 prefill reduction fusion

Eager TP2 Tensor Core prefill can combine the peer BF16 sum, RMSNorm and E4M3 quantization in one step. The 4,096-row causal path uses the existing vector operation. Other eligible native groups require the peer-row operation and use it when neither MNNVL one-shot nor two-shot applies. Both paths require two distinct SM100 devices, bidirectional peer access at performance rank 0 with native peer atomics, and access to both pools. Capture and clean setup declines use ordinary reduction and local normalization. First-input normalization stays local and final MLP reduces separately. [Caller gate](../../model-qwen-decoder/src/decoder_prefill.cpp#L363)<!-- prefix: "const auto r" --> · [Peer setup](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_workspace.cpp#L171)<!-- prefix: "void Prefill" -->

Both streams record projection-ready before waiting for each other, and read-complete before buffer reuse. Each rank rounds the joint sum to BF16 before residual, normalization and quantization. Submission errors synchronize both streams and prioritize terminal CUDA status. [Event ordering](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_workspace.cpp#L201)<!-- prefix: "bool Prefill" --> · [BF16 sum](../../ops-sm100/src/text_normalization.cu#L41)<!-- prefix: "__device__ _" --> · [Error handling](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_workspace.cpp#L241)<!-- prefix: "check(termin" -->

Compare both B200 ranks against ordinary reduction and local normalization. Check BF16 residuals, normalized rows, E4M3 values and scales for full and partial groups, including signed zero and cancellation. Confirm ordinary MNNVL at eligible 51- and 80-row groups, exercise pressure and capture declines, then verify MTP4 continuation and graph replay with changed row bindings after an injected submission failure.

The two-rank byte check uses NCCL Ring LL as its reference. Build the Release server and run from the repository root with the two reserved GPU UUIDs and the project’s Pixi environment.

```sh
source packages/model-qwen-decoder/tests/fixtures/native_build.sh
native_provider_environment "$build"
xmake f -o "$build" -m release --tp2-collective-check=y
xmake build tp2-prefill-peer-parity
NCCL_ALGO=Ring NCCL_PROTO=LL \
  bash packages/parallel-runtime/tests/decoder/tp2/run_collective_check.sh \
  "$gpu0" "$gpu1" "$build/bin/tp2-prefill-peer-parity"
```

## Verification

The `decoder-batch-plan-check` CPU target checks decode reservations, MTP budget clipping, prompt order, slot reuse, and full occupancy. Enable it with `xmake f --decoder-batch-plan-check=y`. [Planner assertions](../../model-qwen-decoder/tests/decoder/decoder_batch_plan_check.cpp#L23)<!-- prefix: "void check_d" --> · [Planner target](../../model-qwen-decoder/checks.lua#L67)<!-- prefix: "target(\"deco" -->

On a reserved B200, compare staged and raw readers on checkpoint Q, MXFP8 KV, and remapped pages. Cover bounds, nonzero page offsets, masks, short tails, invalid V, and repair. Require canaries, raw parity with scratch one byte short or rejected setup, one raw node at cold capture, and parity after selector changes. Count allocations and time eager predecode plus attention in A/B/B/A order.

Compare four-, two-, and one-lane staging bitwise against per-lane dispatch. Cover mixed starts, invalid KV, aliasing, stream rejection, and either launch rejected. Later groups may still stage after a clean decline. Unexpected errors after predecode must propagate without relaunch. Record allocation counts and arena high-water marks.

Fix admissions and grants. Compare scores, KV and scales, GDN carry and history, hidden and residual values, IDs and terminal records. Include unequal long grants with nonadjacent matching tiles, trailing partials, restored unaligned starts, mixed decode, and four 8,192-row grants under the 32,768-row budget. Deny the 4,096-row workspace and then both workspace sizes. Require a 2,048-row replan before grouped work or ordinary prefill on clean decline. Measure active and retained memory separately.

### TP2 paired prefill replay

Compare state and first-token logits on both ranks, proposals, acceptances, and each rank’s target and draft cache objects. Apply allocation pressure separately to both ranks and require zero transient pool bytes after synchronization.

<a id="tp2-grouped-rmsnorm-replay"></a>
<a id="tp2-causal-gqa-operator-replay"></a>
<a id="tp2-grouped-gateup-replay"></a>
<a id="tp2-packed-qkv-replay"></a>
<a id="tp2-grouped-attention-output-replay"></a>
<a id="tp2-long-down-projection-replay"></a>

Compare both rank shards for grouped RMSNorm, causal GQA, gate/up, packed QKV, attention output, and the long down projection. Match BF16 tensors, quantized values and scales, and teacher logits where arithmetic is preserved. Exercise eager, replay, clean fallback, and injected submission failures. Include zero and nonzero cached rows, two 4,096-row grants, and 4,096/1,024-row down with a 1,004-row decline. Check committed state and MTP continuation after priming.
