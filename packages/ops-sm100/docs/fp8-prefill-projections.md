# FP8 prefill projections

## Responsibilities and sources of truth

| Part | Responsibility | Source |
| --- | --- | --- |
| Decoder | Select precision and buffers. | [Packed call](../../model-qwen-decoder/include/sglang/runtime/execution/decoder_prefill_tiles.h#L95)<!-- prefix: "bool project" --> |
| Quantizers | Produce packed activations and scales. | [Launcher](../src/text_normalization.cu#L689)<!-- prefix: "cudaError_t" --> · [Row launcher](../src/text_ops.cu#L529)<!-- prefix: "cudaError_t " --> |
| SM100 operator | Select and submit the BF16-output tile. | [Separate dispatch](../src/prefill_fp8_sm100.cu#L554)<!-- prefix: "if (rows > 1" --> · [Packed dispatch](../src/prefill_fp8_sm100.cu#L651)<!-- prefix: "bool prefer_" --> |

Launches borrow host descriptors and optional FP8 producer/context for the call. The producer runs synchronously on the host and may enqueue stream work. The active provider lends the opaque tensor encoder until shutdown. Device buffers and stream live through GPU completion. Graph-bound cache, page tables and workspace retain their recorded addresses through replay. [Projection descriptors and callback](../include/sglang/ops/sm100/projection.h#L19-L58)<!-- prefix: "struct Sglan" --> · [GQA device records](../include/sglang/ops/sm100/gqa_records.h#L23-L55)<!-- prefix: "struct Sglan" --> · [CUDA row-copy lifetimes](../../execution-cuda/docs/cuda-row-copy.md)

## Runtime path

### Exact SIMT projections

Exact SIMT tries eight-row tiles at ≥64 rows and >1,024 outputs. Inputs 5,120/6,144/17,408 with output ≤65,535 and divisible by four use four-channel groups. At 64–128 rows with width divisible by eight, eight-channel groups share decoded operands. Both preserve ordered FP32 accumulation and BF16 rounding. [Row dispatch](../src/text/fp8_projection_rows.cu#L285)<!-- prefix: "if (rows > 1" --> · [Tile selection](../src/text/fp8_projection_rows.cu#L245)<!-- prefix: "if constexpr" -->

### Tensor-core projections

Packed B200 Tensor Core supports eligible media and scoring. Swap-AB covers 1–5 rows. Multirow TMA reads row-major E4M3 and FP32 activation/BF16 weight scales into BF16 slices. GDN QKV/Z, GQA QKV and gate/up share activation packing. Split reductions can change scores. Packed GDN may fuse BF16 B/A with separate-path arithmetic. [Verification dispatch](../../model-qwen-decoder/src/runtime/execution/decoder_forward_attention.cpp#L119)<!-- prefix: "void project" --> · [packet sizes and fallback](gdn-decode.md#packed-eager-and-captured-verification)

### Multi-lane target verification

Packed TP1 gate/up with 5,120 inputs and two 17,408 outputs tries four stages for 5/10/15 live rows in 8/16/16-row tiles. Preserve K-group order and BF16 rounding. Clean decline uses ordinary dispatch. Compact GDN can fuse E4M3 output and FP32 scales. [Low-row dispatch](../src/text/decode_proj_fp8.cu#L714)<!-- prefix: "if (target_c" --> · [Pipeline depth](../src/text/decode_proj_fp8.cu#L17)<!-- prefix: "constexpr in" --> · [Eight-row producer](../src/text/decode_proj_sm100.cu#L437)<!-- prefix: "template __d" --> · [Eight-row multiply](../src/text/decode_proj_sm100.cu#L474)<!-- prefix: "template __d" -->

| Route | Activations and B200 MMA geometry |
| --- | --- |
| Four-lane packets | Pack 6–20 rows. Through 20 rows use 8/16/32 MMA columns. |
| [Wide K4 verification](../../model-qwen/docs/mtp.md#target-round) | With scratch, packed B200 TP1 ragged groups use M40/M80/M160 at 48/80/160 MMA columns and 4/4/3 stages. M40 gate/up and clean declines use 64 columns. M80/M160 divide work across two consumer warp groups. Store live rows only with fixed FP32 accumulation and BF16 rounding. [Wide dispatch](../src/text/decode_proj_fp8.cu#L653)<!-- prefix: "std::optiona" --> · [K-group accumulation](../src/text/decode_proj_fp8.cu#L208)<!-- prefix: "for (int ind" --> · [Live output rows](../src/text/decode_proj_fp8.cu#L298)<!-- prefix: "__device__ v" --> |

Rank-local B200 TP2 packed projections use M40 descriptor capacity for 25–39 live rows or M80 for 41–79, plus exact 40/80-row groups. M40 uses 48 columns, 64 for gate/up. Store live rows only. Nonpacked inputs use ordinary projection. [M40 dispatch](../../model-qwen-decoder/src/runtime/execution/decoder_forward_layers.cpp#L433)<!-- prefix: "if (batch.te" --> · [M80 dispatch](../../model-qwen-decoder/src/runtime/execution/decoder_forward_layers.cpp#L438)<!-- prefix: "if (batch.te" -->

Clean decline can try 40-row chunks for complete multiples. Ragged/smaller work tries packet projections, then balanced ≤5-row groups. Pending/recorded CUDA errors propagate except optional setup with no returned status and only recorded `cudaErrorNotSupported`. [Wide dispatch](../../model-qwen-decoder/src/runtime/execution/decoder_forward_layers.cpp#L467)<!-- prefix: "if constexpr" --> · [Packet fallback](../../model-qwen-decoder/src/runtime/execution/decoder_forward_layers.cpp#L504)<!-- prefix: "void LayerBa" --> · [Device dispatch](../src/text/decode_proj_fp8.cu#L663)<!-- prefix: "if (count > " -->

Stream scratch costs 87,040 B/lane, capped at 2,785,280 B. Eight TP2 lanes reserve 696,320 B with 409,600 live for scoring. The 2 GiB shared reserve or OOM can decline. TP1 halves width and replans until success or no wide group. TP2 keeps groups and falls back to draft packets for depth scoring. Propagate other CUDA errors. [Scratch reserve](../../model-qwen-decoder/src/decoder_batch_step.cpp#L332)<!-- prefix: "bool Decoder" --> · [Group preparation](../../model-qwen-decoder/src/decoder_batch_step.cpp#L367)<!-- prefix: "bool& contai" -->

### Large prefill tiles

Separate K0 Tensor Core requires ≥3 rows, input width divisible by 128 and 16 B-aligned contiguous FP8. At 129–1,023 rows, ≥8,192 outputs or ≥6,144 inputs selects paired 128×128 TMA. Packed weights/scales must be contiguous with slices divisible by 128. [Eligibility](../src/prefill_fp8_sm100.cu#L716)<!-- prefix: "const int pr" --> · [Separate projection tiles](../src/prefill_fp8_sm100.cu#L554)<!-- prefix: "if (rows > 1" -->

| Packed shape | First eligible tile |
| --- | --- |
| Complete 128-row tiles, 256-column slices, ≥1.5 CTAs/SM | 128×256, copy batch one, grouped by column tile. |
| 2,048/4,096 grouped rows, 5,120 inputs | 128×256, copy batch one. At 4,096 includes TP2 GDN/GQA/gate-up. |
| Other packed shapes | Compact, paired or narrow. |
| Grouped 4,096-row GDN/GQA, 5,120 outputs | 128×256, three stages for 3,072 inputs or four for 6,144. Clean decline uses narrow TMA. |

Row caps are 4,096 grouped and 2,048 ordinary. CUTLASS/CuTe writes 5,120 BF16 channels for grouped GDN/GQA with 6,144 inputs, and MLP down at 1,024 or grouped 4,096 rows (TP1 17,408 inputs, TP2 8,704). Transpose FP32 activation scales and widen BF16 weight scales in idle gate/up storage on the same stream. Clean decline uses existing dispatch, including paired 128×128 down at 1,024 with large-row prefill. Setup/submission errors propagate. [Whole-tile MTP pairs](../../execution-cuda/docs/native-prefill-workspace.md#projection-pairs-for-mtp) · [partial-grant projection groups](../../execution-cuda/docs/native-prefill-workspace.md#partial-grant-projection-groups) · [Group guard](../../model-qwen-decoder/src/decoder_prefill.cpp#L421)<!-- prefix: "const bool s" --> · [Shape guard](../src/text/prefill_down_sm100.cu#L179)<!-- prefix: "const bool d" --> · [Tile layout and pipeline details](https://github.com/para1lel/sglang.cpp/blob/6debe50edccdeda34ff307235ed38e74b6b8f2ee/docs/fp8-prefill-projections.md#large-prefill-tiles)

### Attention output quantization

Tensor Core GDN can fuse gated RMSNorm/FP8. Separate BF16 GDN/GQA quantize 6,144 channels. B200 fused GQA postgate requires eligible 4,096-row strict, partial or causal groups and TP2 rank agreement. On decline gate then quantize by group, or grant for partials. [Fused finish](../src/text_attention_gdn.cu#L133)<!-- prefix: "__global__ v" --> · [TP2 dispatch](../../model-qwen-decoder/src/decoder_prefill.cpp#L178)<!-- prefix: "if (plan.pac" --> · [Eligibility and launch](../../ops-sm100-attention/src/text_attention_gqa.cu#L575)<!-- prefix: "std::optiona" -->

Warp quantization needs full 128-channel groups and 4 B-aligned BF16/E4M3 for any valid row count. Width 6,144/3,072 uses 6/3 CTAs and 48/24 FP32 scales per row. Floor maxima at `1e-10`, divide by 448 with FP32 round-to-nearest and saturate E4M3. [Dispatch](../src/text_ops.cu#L536)<!-- prefix: "if (width % " --> · [Scale and conversion](../src/text/text_cuda_primitives.cu#L48)<!-- prefix: "const float " -->

### Fused activation quantization

| Fused RMSNorm path | Shape and fallback |
| --- | --- |
| Eight-lane | 2–32 launch rows, width 5,120 and residual. Packed decode uses bucket width. Align branch/residual/gain to 16 B and E4M3 to 8 B. Other valid shapes try ordinary fused or separate normalization and quantization. [Packed decode](https://github.com/para1lel/sglang.cpp/blob/93648269d852e0fee78f7af4d1c3ffe4897aa361/src/text/decoder_graph_packed.cpp#L270)<!-- prefix: "void PackedD" --> · [Prefill](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_tiles.cpp#L418)<!-- prefix: "void Chunk::" --> · [Selection](../src/text_normalization.cu#L721)<!-- prefix: "if (residual" --> |
| Grouped | 4,096×5,120, optional residual. Eligible eager B200 TP2 stages asynchronously, quantizes BF16-rounded values and stores normalized BF16 for GDN only. Align BF16/E4M3/scales to 16/8/4 B. Capture or misalignment uses ordinary normalization with BF16 store. CUDA errors propagate. [Grouped dispatch](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_tiles.cpp#L432)<!-- prefix: "void Chunk::" --> · [Launcher](../src/text_normalization.cu#L689)<!-- prefix: "cudaError_t" --> · [Vector kernel](../src/text_normalization.cu#L122)<!-- prefix: "template <bo" --> · [BF16 consumers](../../model-qwen-decoder/src/decoder_prefill.cpp#L48)<!-- prefix: "normalize(ou" --> |

Packed decode can use [programmatic launch](../../ops-sm100-attention/docs/long-paged-decode.md#packed-rmsnorm-programmatic-launch) to start projection weight loads during fused RMSNorm.

RMS uses FP32 accumulation, BF16 residuals and rounded normalized values, and one FP32 scale per 128 channels. Scale and reciprocal use FP32 round-to-nearest division. Saturate E4M3. [RMS arithmetic](../src/text/rms_quantize.cu#L109)<!-- prefix: "float values" --> · [Quantizer](../src/text/rms_quantize.cu#L62)<!-- prefix: "static __dev" -->

## Constraints and failure behavior

`sm_100a` TMA/TMEM/`tcgen05` requires capability 10.0, matching image, opt-in shared memory and tensor maps. Keep output slices disjoint from each other and inputs. On clean decline, retry uncached preparation or remaining tiles, then separate projections. Ineligible Tensor Core uses SIMT. Propagate CUDA errors. [Build](../xmake.lua#L47)<!-- prefix: "target(\"sgla" --> · [Narrow packed launch](../src/prefill_fp8_sm100.cu#L691)<!-- prefix: "return launc" --> · [Cached preparation](../src/prefill_fp8_sm100.cu#L759)<!-- prefix: "const auto p" --> · [Separate projection](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_tiles.cpp#L621)<!-- prefix: "void Prefill" -->

Quantization requires float-aligned scales. Partial groups or valid addresses without 4 B packing use scalar. Reject nulls, nonpositive widths and rows outside 1–65,535. Fused SwiGLU preserves BF16 rounding. Its warp path also needs gate/up/output 4 B aligned and ≥256 rows or ≥4,096 full groups (31 rows at TP1 17,408, 61 at TP2 8,704). Otherwise use scalar. [Row launcher](../src/text_ops.cu#L529)<!-- prefix: "cudaError_t " --> · [SwiGLU launcher](../src/text_ops.cu#L548)<!-- prefix: "cudaError_t " -->

Recorded terminal errors outrank nonterminal returns. Wide activation launches consume matching records and leave unrelated nonterminal records. [Launch status](../src/text_normalization.cu#L493)<!-- prefix: "cudaError_t " -->

## Verification

On a reserved B200, compare complete BF16 slices against 128×128 for both checkpoint QKV shapes, ragged rows and 128-column tails. Check gate/up, E4M3/scales and down around 1,024 rows. Build `packages/model-qwen-decoder/tests/text/fp8_prefill_tiling_check.cpp` with `packages/ops-sm100/tests/cuda_fixture.cpp` against both releases using [standalone operator build](../../model-qwen-decoder/tests/decoder/README.md#wide-long-context-decode), `-Wl,--wrap=cudaLaunchKernel` and `-Wl,--wrap=cudaFuncGetAttributes`. Use one checkpoint and fresh reference directory.

```bash
"$control_check" "$checkpoint" wide-base "$reference_dir"
"$candidate_check" "$checkpoint" paired "$reference_dir"
```

Require BF16 bitwise parity and 320×1 grid. Cover ineligible/unavailable kernels and hard errors. Check collective at fixed grants/readers for four full tiles, unequal 4,096 groups and ordinary down. Match normalized/committed target and draft state and continuation. Distinguish clean decline from setup, descriptor and GEMM failures.

Check packed CTA counts below and at threshold, BF16 eager/replay parity, slice gaps, mixed alignment, overlap rejection and setup errors. Check BF16/E4M3/scales for normalization and output quantization against ordinary paths. Include residual/no residual, TP1/TP2 buckets, partial groups, scalar floor and packing, one-float scale offset and SwiGLU thresholds. Compare four 1,024-row tiles, 8×512 and 16×256 with staged/per-lane/raw readers at fixed grants/teacher histories.

Ragged TP2 checks match logits, lane records, rank checkpoints and fallback call sequence. B200 normal/decline matched 127,636,480 logits, 237 records and 32 checkpoints. Two-B200 six sparse seeded lanes near 67,889 tokens at 27/29/30 rows matched 95,851,520 logits, 101 records and 12 checkpoints. Warm 30-row replay used 512→256 FP8 nodes/rank. Isolated five-shape 25/30/39/40/79/80-row check matched 12,601,344 outputs. [serving workloads](../../model-qwen/docs/performance.md#native-concurrent-workloads) · [Full projection and quantization matrix](https://github.com/para1lel/sglang.cpp/blob/6debe50edccdeda34ff307235ed38e74b6b8f2ee/docs/fp8-prefill-projections.md#verification) · `artifacts/generalization/DraftParallel/tp2-fp8.CaInLX37/final.NaOxaC4C/result.sha256` · `artifacts/generalization/DraftParallel/tp2-m30.sirq9iQI/physical-results.txt`

### Wide verifier checks

At fixed checkpoint, grants and attention, compare M40 with two M20 packets and wide with packet quantization. Fix split plan. Match BF16 logits, normalized/residual outputs, E4M3 and FP32 scales with/without residual, and IDs/finish/draft/acceptance counts. Trace compact GDN bypass.

At widths 8/16/32 compare depth-major with packet scoring. Match full BF16 scores, winners and committed state. Require one head launch/active depth. Invalid INT8 winner retries BF16, then stops only that draft if no finite winner. Cover sparse slots, short drafts, K0–K4, sampling, constraints, caps, cancellation, reuse, TP-specific scratch fallback, error precedence and zero retired bytes. [Full verifier controls and timing](https://github.com/para1lel/sglang.cpp/blob/6debe50edccdeda34ff307235ed38e74b6b8f2ee/docs/fp8-prefill-projections.md#wide-verifier-checks)

### Held-out model quality

The short held-out checkpoint study compared exact and Tensor Core with pinned SGLang on reasoning, typed JSON, teacher scores, and seeded sampling. Use matched histories to diagnose divergence. [Frozen quality results and source identity](https://github.com/para1lel/sglang.cpp/blob/4dd8c887c278c67744ed80e7feb2a825a92197a2/docs/fp8-prefill-projections.md#held-out-model-quality) · [Earlier short-text probe](https://github.com/para1lel/sglang.cpp/blob/4dd8c887c278c67744ed80e7feb2a825a92197a2/docs/fp8-prefill-projections.md#historical-short-text-observations) · [Current flags](../../api-protocols/docs/native-model-info.md#migrate-old-launch-commands)
