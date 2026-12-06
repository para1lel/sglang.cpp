# Gated DeltaNet prefill

## Responsibilities and sources of truth

| Part | Responsibility | Source |
| --- | --- | --- |
| Decoder | Select precision and lend scratch. | [Policy](../../model-qwen-decoder/src/decoder_prefill.cpp#L681)<!-- prefix: "void Decoder" --> · [First-layer guard](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_tiles.cpp#L213)<!-- prefix: "const bool c" --> |
| GDN | Prepare rows, advance recurrence and write outputs and history. | [Prefill submission](../src/text_attention_gdn.cu#L241)<!-- prefix: "prefill_segm" --> |
| Probes | Check segmented parity, chunked error and default routes. | [Segmented probe](../tests/decoder/gdn_check.cu#L414)<!-- prefix: "void check_s" --> · [Chunked probe](../tests/decoder/gdn_check.cu#L572)<!-- prefix: "void check_c" --> · [Default route](../../model-qwen-decoder/tests/decoder/gdn_routes.cpp#L77)<!-- prefix: "void check_d" --> [Prefix fallback](../../model-qwen-decoder/tests/decoder/gdn_routes.cpp#L120)<!-- prefix: "void check_p" --> |

## Runtime path

SM100 projects both 48-channel gates in 32-row normalized BF16 blocks over 512 input elements. It sums ten FP32 partials in slice order before BF16 rounding, which can change gates and scores. Fused SIMT shares operands across four rows while preserving FP32 accumulation, warp reduction and BF16 rounding. [Partial products](../src/text/prefill_gdn_gates_sm100.cu#L55)<!-- prefix: "__global__ _" --> · [Ordered reduction](../src/text/prefill_gdn_gates_sm100.cu#L120)<!-- prefix: "__global__ v" --> · [Fused SIMT projection](../src/text_decode_bandwidth.cu#L73)<!-- prefix: "__global__ v" --> · [Separate projection order](../src/text_ops.cu#L85)<!-- prefix: "for (std::si" -->

Single and grouped GDN share rank-local and full dispatch. Exact recurrence follows token order. Eligible B200 GDN prepares convolution, normalized Q/K and gates, then solves 32-row causal matrices with BF16 Tensor Cores and FP32 accumulation. Carry projection uses BF16 operands and persistent FP32 carry. Finish saves BF16 history and feeds [attention output projection](fp8-prefill-projections.md#attention-output-quantization). [Matrix preparation](../src/text/gdn_chunk.cu#L195)<!-- prefix: "__global__ v" --> · [Chunked recurrence](../src/text/gdn_chunk.cu#L734)<!-- prefix: "__global__ v" --> · [Common submission](../src/text_attention_gdn.cu#L241)<!-- prefix: "prefill_segm" -->

| Native route | Shape and state |
| --- | --- |
| Grouped recurrence | Convolution uses four rows/128 threads, three raw BF16 history samples and ordered Q/K norm. TP2 `GdnLocal` uses 24×4 with four recurrence warps. `GdnFull` uses 48×2 with eight. Three value heads share Q/K staging and FP32 products, then solve separately. Optional staging adds four producer warps. [Matrix launch](../src/text/gdn_chunk.cu#L905)<!-- prefix: "const auto s" --> · [Recurrence launch](../src/text/gdn_chunk.cu#L912)<!-- prefix: "kernels.recu" --> · [Value staging](../src/text/gdn_chunk.cu#L449)<!-- prefix: "__device__ _" --> |
| Projection groups | Two/four 1,024-row tiles in [projection groups](../../execution-cuda/docs/native-prefill-workspace.md#projection-pairs-for-mtp) or two/three layerwise grants. Up to four unequal segments retain independent rows, state and scratch. Any zero start forces per-grant recurrence for the first GDN layer. Clean decline uses per-grant dispatch. CUDA errors propagate. [Segment limit](../include/sglang/decoder_cuda.cuh#L119)<!-- prefix: "inline const" --> · [Decoder dispatch](../../model-qwen-decoder/src/decoder_prefill.cpp#L400)<!-- prefix: "void prefill" --> · [Position guard](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_staged_gqa.cpp#L185)<!-- prefix: "grouped_recu" --> · [Grouped submission](../src/text_attention_gdn.cu#L384)<!-- prefix: "std::optiona" --> · [Grouped staging and matrix layout](https://github.com/para1lel/sglang.cpp/blob/6debe50edccdeda34ff307235ed38e74b6b8f2ee/docs/gdn-prefill.md#runtime-path) |
| Ordered fallback | From 32 rows, 16-byte-aligned scratch enables pairing adjacent channels, sharing Q/K and gates. SM100 packed FP32 preserves token, update and reduction order. Other architectures use scalar arithmetic; other shapes use the original kernel. [Paired kernel](../src/text/gdn_prefill.cu#L437)<!-- prefix: "recur_ordere" --> · [Paired guard](../src/text/gdn_prefill.cu#L623)<!-- prefix: "const bool p" --> |
| TP2 within one grant | Four contiguous 1,024-row tiles, tile-aligned text start, Tensor Core FP8 and rank-local GDN. Bank zero at position zero keeps the ordered first tile and groups the remaining 3,072 rows. Otherwise group all 4,096. [Run detection](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_staged_gqa.cpp#L263)<!-- prefix: "while (index" --> · [Native gate](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_staged_gqa.cpp#L272)<!-- prefix: "if (chunk.te" --> · [Bank zero](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_staged_gqa.cpp#L275)<!-- prefix: "const bool o" --> |

### Grouped partial grants

For a 4,096-row [partial-grant projection group](../../execution-cuda/docs/native-prefill-workspace.md#partial-grant-projection-groups) of 8×512 or 16×256, submit four grants at a time with separate history, FP32 carry and scratch. In bank zero, a zero start in any of the four forces per-grant recurrence. Clean decline also takes that path. CUDA errors propagate and matching error records clear. [Shape guard](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_staged_gqa.cpp#L231)<!-- prefix: "bool is_full" --> · [Four-grant dispatch](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_staged_gqa.cpp#L244)<!-- prefix: "void prefill" --> · [Bank guard](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_staged_gqa.cpp#L185)<!-- prefix: "grouped_recu" --> · [Error handling](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_staged_gqa.cpp#L215)<!-- prefix: "if (status) " -->

## Former vendor prefill opt-in

Rank-local GDN prefill uses the native BF16 or FP8 path. [Frozen former opt-in and reference comparisons](https://github.com/para1lel/sglang.cpp/blob/a5974ba4eb99bd8e8f890c2e7262a27dbc3aace1/docs/gdn-prefill.md#vendor-prefill-opt-in)

## Grouped target verification

Target verification projects each lane and sends ordered rows to [ReplaySSM decode](gdn-decode.md#packed-eager-and-captured-verification) for tentative history and per-lane commit. Prefill snapshots state at [persistent checkpoint boundaries](../../sequence-cache/docs/prefix-cache.md#checkpoint-boundaries).

Use [batched target GDN check](../../model-qwen-decoder/tests/decoder/README.md#batched-target-gdn) against scalar decode for 0–5 consumed rows plus replacement. Match compact and four-lane BF16 scores, normalized output/history, FP32 carry/scales and FP8 bytes. Check decline, errors and reuse. [frozen dense verifier and compact check](https://github.com/para1lel/sglang.cpp/blob/fad939383840a545e03ae2d2fe17277b52403cf3/docs/gdn-prefill.md#grouped-target-verification) [Forward](../../model-qwen-decoder/src/runtime/execution/decoder_forward_attention.cpp#L922)<!-- prefix: "void run_gdn" --> · [Capture](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_tiles.cpp#L555)<!-- prefix: "void capture" -->

## Constraints and failure behavior

B/A fast paths need Tensor Core prefill and two BF16 48×5,120 weight matrices. CUDA errors propagate from both fused paths.

| B/A projection | Eligibility and fallback |
| --- | --- |
| SM100 | 512–4,096 rows, including partial 32-row tails. Nonnull buffers, weights/input/scratch aligned to 16 B, and supported TMA. Borrow 3,840 B per row from MLP gate; consume on the same stream before reuse. [Decoder dispatch](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_tiles.cpp#L176)<!-- prefix: "if (tensor_c" --> · [SM100 preflight](../src/text/prefill_gdn_gates_sm100.cu#L221)<!-- prefix: "std::optiona" --> |
| Fused SIMT, then separate | On clean SM100 decline, try multiples of four from 16–65,535 rows with aligned weights/input. A further decline projects B then A separately. [SIMT preflight](../src/text_decode_bandwidth.cu#L542)<!-- prefix: "if (rows < 1" --> · [Descriptor errors](../src/text/prefill_gdn_gates_sm100.cu#L150)<!-- prefix: "std::optiona" --> · [Separate fallback](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_tiles.cpp#L202)<!-- prefix: "project(laye" --> |

At absolute position zero the first GDN layer uses ordered recurrence. Later layers and tiles may use chunked recurrence. Resume uses the restored absolute position.

| Recurrence stage | Eligibility and resources |
| --- | --- |
| Grouped preparation | ≥128 rows, multiple of four. Otherwise use one row/block. Independent of recurrence and scratch, including ordered first layer at zero. Groups write disjoint rows and gates. Same-stream finish saves three raw BF16 samples/channel. [Shape guard](../src/text/gdn_prefill.cu#L581)<!-- prefix: "const bool f" --> · [History write](../src/text/gdn_prefill.cu#L175)<!-- prefix: "__device__ v" --> |
| Native chunked | Capability 10.0, ≥128 rows and 32-byte-aligned MLP gate matrix scratch. Use ordered on decline and single-row tails. Propagate CUDA errors. Each 32 rows need 4,480 B/value head (3,440,640 B at 1,024 TP2 rows). BF16 pitches are 32 global and 40 shared. [Scratch guard](../src/text/gdn_chunk.cu#L804)<!-- prefix: "template <ty" --> · [Configuration](../src/text/gdn_chunk.cu#L844)<!-- prefix: "cudaError_t " --> |
| TP2 value staging | Ungrouped `GdnLocal` at ≥1,024 rows uses three frames at ≥111,232 opt-in shared B/block, two at 77,568–111,231 B, earlier staging at 68,864–77,567 B. Two/three frames use four producer warps. The third preserves arithmetic and global scratch. Otherwise use unstaged at ≥64,768 B and ordered below. [Capacity guard](../src/text/gdn_chunk.cu#L865)<!-- prefix: "if (status !" --> · [Frame selection](../src/text/gdn_chunk.cu#L869)<!-- prefix: "if (stage_va" --> · [Dynamic frame bytes](../src/text/gdn_chunk.cu#L411-L412)<!-- prefix: "constexpr in" --> · [Static plus dynamic bytes](../src/text/gdn_chunk.cu#L418-L419)<!-- prefix: "constexpr in" --> |

Chunked recurrence can reorder arithmetic. BF16 output, FP32 carry, logits, and generated IDs can differ from ordered execution. Chunked GDN and [flash GQA](../../ops-sm100-attention/docs/flash-prefill.md#runtime-path) qualify independently within the same prefill tile.

## Verification

On a reserved B200, build with `SGLANG_TEST_GDN_TILED` and wrap `cudaLaunchKernel`. Run `segmented paired CAPTURE` against the scalar paired control through eight segments from nonzero carry/history. Cover 31/32/33 rows and a two-byte workspace offset. Match BF16 output/history and FP32 carry bitwise. Against FP64, require exact history and probe tolerances for output/carry. Run `short paired CAPTURE` under memcheck, racecheck, initcheck and synccheck with zero findings.

Run `gdn-check chunked` on a reserved B200 using [CUDA check instructions](../../model-qwen-decoder/tests/decoder/README.md#gdn-prefill). Cover 127/128/129 rows, a 193-row tail, [Runtime path](#runtime-path) launch geometry, scratch alignment and one-byte shortfall, guards and cross-group causality. Apply FP64 output/carry limits, exact BF16 history and ordered bitwise parity.

Use `gdn-routes` to check the first tile and a tile restored from a prefix while another lane decodes. Expect one ordered and 47 chunked calls on the first eligible tile, and 48 chunked calls on the restored tile. Decode-only steps use no chunked GDN. Check lane retirement and reuse. Compare exact-policy IDs and scores across builds.

Compare cold and resumed continuation with [resident prefix checks](../../sequence-cache/docs/prefix-cache.md#verification). The [archived teacher-forced probe](https://github.com/para1lel/sglang.cpp/blob/8b4e3f62e0a7a053ffdefe85da99a841fabeb5d3/tests/decoder/gdn_checkpoint.cpp#L67-L112) used two 1,024-row tiles and eight teacher IDs with `SGLANG_SERIAL_PREFILL_ROWS` unset. It captured all 48 layers’ carry/history after each tile and decode, with full BF16 logits and winners.

Fix GQA, grants, positions and B/A dispatch. Compare both 4,096-row shapes, smaller/unequal groups and bank zero at zero/later starts against per-grant execution. Match BF16 output/history, FP32 carry and positive-depth draft continuation for unchanged arithmetic. Perturb a later row at 127/128/129 rows. Trace grouping, clean decline, setup/launch error propagation and a fresh cohort after recovery. [workspace pressure checks](../../execution-cuda/docs/native-prefill-workspace.md#verification)

Compare SM100/SIMT B/A with FP64 at 511/512, a partial 32-row block and 4,096 rows. Keep attention and recurrence fixed and test fallback/errors. B200 projection-plus-reduction took less time at tested 512–4,096 rows. Fixed-history top predictions changed, with mean loss bootstrap intervals spanning zero.

For reordered arithmetic, compare matched-history logits and labeled-token loss, record greedy divergence, and trace position-zero, tails, exact and MTP. Hold grants, graph settings and Flash dispatch fixed. For preserved arithmetic, match BF16 output/history and FP32 carry bitwise from nonzero carry. Report isolated B200 row counts, rank width, samples, variability and peak device memory. [operator qualification procedure](../../model-qwen/docs/performance.md#operator-qualification)

### Native TP2 four-warp replay

Compare preparation through finish on both rank shards at 1,024, 4,096, and 8,192 rows and check the 127/128/129 dispatch boundary. Match FP8 codes, FP32 scales and carry, and raw BF16 history. Cover split restore, a 128-row suffix, and BF16 decode. Force missing, short, and unaligned scratch and a pre-SM100 device.

One B200 replayed layer zero by TP2 shard with 28 rotated CUDA-event samples per arm. Warm medians compare eight-warp scalar with four-warp paired preparation through finish.

| Start position | Rows | Rank 0 (ms) | Rank 1 (ms) |
| --- | ---: | ---: | ---: |
| 4,096 | 4,096 | 0.5892 → 0.4570 | 0.5892 → 0.4580 |
| 4,096 | 8,192 | 1.1732 → 0.9090 | 1.1737 → 0.9087 |
| 40,960 | 1,024 | 0.1547 → 0.1232 | 0.1544 → 0.1219 |
| 40,960 | 4,096 | 0.5868 → 0.4553 | 0.5869 → 0.4549 |
| 40,960 | 8,192 | 1.1701 → 0.9053 | 1.1696 → 0.9056 |

### Native TP2 staged value replay

Compare unstaged and staged four-warp output on both B200 shards at bank zero and later banks. Match FP8 codes, BF16 output/history, FP32 scales/carry, restore and continuation. Time preparation through finish on fixed rank-local inputs and record rows and shared-memory setting. Isolated 8,192-row replay with 1,024-row spans at banks 0/15 matched bitwise and reduced medians 14.12–14.31%.

For three frames, compare the original and candidate with fixed inputs, states and grants. Require bitwise BF16 output and history, FP32 carry and scales, and E4M3 codes in eager and graph replay, including changed inputs at stable addresses. Wrap CUDA device queries, kernel configuration and submissions. Check the 24×4 recurrence grid, dynamic and total shared bytes, 1,023/1,024 rows, and both sides of each capacity threshold. Exercise old devices, scratch declines, and injected query, attribute, matrix and recurrence launch failures. Clean eligibility decline uses the documented fallback. CUDA errors propagate without retry.
