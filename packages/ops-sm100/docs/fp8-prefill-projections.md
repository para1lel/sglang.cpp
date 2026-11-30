# FP8 prefill projections

## Responsibilities and sources of truth

The decoder selects precision and buffers. Fused RMSNorm and attention quantizers provide packed activations and scales. The SM100 operator selects and runs the BF16-output tile. [Packed call](../../model-qwen-decoder/include/sglang/runtime/execution/decoder_prefill_tiles.h#L95)<!-- prefix: "bool project" --> · [Launcher](../src/text_normalization.cu#L689)<!-- prefix: "cudaError_t" --> · [Row launcher](../src/text_ops.cu#L529)<!-- prefix: "cudaError_t " --> · [Separate dispatch](../src/prefill_fp8_sm100.cu#L554)<!-- prefix: "if (rows > 1" --> · [Packed dispatch](../src/prefill_fp8_sm100.cu#L651)<!-- prefix: "bool prefer_" -->

SM100 launch calls borrow ordinary host descriptors and the optional FP8 projection producer callback and context for the duration of the call. The producer runs synchronously on the host and can enqueue work on the stream. A projection launch target's opaque tensor encoder is borrowed from the active operator provider until it stops. Device buffers and the stream must stay valid through GPU completion. Keep graph-bound cache, page-table and workspace storage at the recorded device addresses through all replays that use it. [Projection descriptors and callback](../include/sglang/ops/sm100/projection.h#L19-L58)<!-- prefix: "struct Sglan" --> · [GQA device records](../include/sglang/ops/sm100/gqa_records.h#L23-L55)<!-- prefix: "struct Sglan" --> · [CUDA row-copy lifetimes](../../execution-cuda/docs/cuda-row-copy.md)

## Runtime path

### Exact SIMT projections

Exact SIMT tries eight-row projection at ≥64 rows and >1,024 output channels. Inputs of 5,120/6,144/17,408 and output ≤65,535 use four-channel groups if output is divisible by four. At 64–128 rows and width divisible by eight, eight-channel groups reuse decoded operands. Both retain ordered FP32 accumulation and BF16 rounding. [Row dispatch](../src/text/fp8_projection_rows.cu#L285)<!-- prefix: "if (rows > 1" --> · [Tile selection](../src/text/fp8_projection_rows.cu#L245)<!-- prefix: "if constexpr" -->

### Tensor-core projections

B200 packed Tensor Core FP8 includes eligible media and scoring rows. Swap-AB covers 1–5 rows. Multi-row TMA reads row-major E4M3 and FP32 activation/BF16 weight scales into BF16 slices. Fused quantizers or projection packing supply activations; GDN QKV/Z, GQA QKV and gate/up share packing. Split reductions can change scores. [Verification dispatch](../../model-qwen-decoder/src/runtime/execution/decoder_forward_attention.cpp#L123)<!-- prefix: "void project" -->

Eligible packed GDN verification fuses BF16 B/A with separate-path arithmetic. See [packet sizes and fallback](gdn-decode.md#packed-eager-and-captured-verification).

### Multi-lane target verification

Verification preserves BF16 rounding, E4M3 activations and FP32 scales. Compact GDN may fuse output quantization.

Packed TP1 gate/up with 5,120 input channels and two 17,408-wide outputs can use four pipeline stages for 5, 10, or 15 live rows. The MMA tiles hold 8, 16, or 16 rows, respectively. K-group accumulation and BF16 rounding follow the existing dispatch. A clean no-launch result falls through to that dispatch. [Low-row dispatch](../src/text/decode_proj_fp8.cu#L714)<!-- prefix: "if (target_c" --> · [Pipeline depth](../src/text/decode_proj_fp8.cu#L17)<!-- prefix: "constexpr in" --> · [Eight-row producer](../src/text/decode_proj_sm100.cu#L437)<!-- prefix: "template __d" --> · [Eight-row multiply](../src/text/decode_proj_sm100.cu#L474)<!-- prefix: "template __d" -->

| Route | Activations and B200 MMA geometry |
| --- | --- |
| Four-lane packets | Pack 6–20 rows. Through 20 rows use 8/16/32 MMA columns. |
| [Wide K4 verification](../../model-qwen/docs/mtp.md#target-round) | With adequate scratch, B200 packed TP1 verification can project ragged groups in M40, M80, or M160. These tiles use 48/80/160 MMA columns and 4/4/3 stages. M40 gate/up and clean declines can use 64 columns. M80 and M160 divide output rows between two consumer warp groups and store only live rows. The kernels preserve FP32 accumulation order and BF16 rounding. [Wide dispatch](../src/text/decode_proj_fp8.cu#L653)<!-- prefix: "std::optiona" --> · [K-group accumulation](../src/text/decode_proj_fp8.cu#L208)<!-- prefix: "for (int ind" --> · [Live output rows](../src/text/decode_proj_fp8.cu#L298)<!-- prefix: "__device__ v" --> |

B200 TP2 packed target verification can use rank-local FP8 projections for 25–39 live rows with M40 descriptor capacity or 41–79 with M80 capacity. The decoder can also submit exact 40- and 80-row groups. M40 uses 48 MMA columns or 64 for gate/up. These routes write only live output rows. Nonpacked inputs and clean declines use the established projection sequence. [M40 dispatch](../../model-qwen-decoder/src/runtime/execution/decoder_forward_layers.cpp#L433)<!-- prefix: "if (batch.te" --> · [M80 dispatch](../../model-qwen-decoder/src/runtime/execution/decoder_forward_layers.cpp#L438)<!-- prefix: "if (batch.te" -->

Complete wide multiples can try 40-row chunks on clean decline. Smaller or ragged verification work can fall back to packet projections, then balanced groups of up to five rows. Pending or recorded CUDA errors propagate, except optional setup reporting no status with only recorded `cudaErrorNotSupported`. [Wide dispatch](../../model-qwen-decoder/src/runtime/execution/decoder_forward_layers.cpp#L467)<!-- prefix: "if constexpr" --> · [Packet fallback](../../model-qwen-decoder/src/runtime/execution/decoder_forward_layers.cpp#L504)<!-- prefix: "void LayerBa" --> · [Device dispatch](../src/text/decode_proj_fp8.cu#L663)<!-- prefix: "if (count > " -->

Stream-owned scratch is 87,040 B/lane (up to 2,785,280 B). Eight TP2 lanes reserve 696,320 B with 409,600 live for depth scoring. Scratch setup can decline to preserve the 2 GiB shared reserve or on allocation OOM. TP1 halves the candidate width and replans until scratch preparation succeeds or no wide group remains. TP2 keeps the planned groups and uses ordinary draft packets when depth scoring cannot use scratch. Other CUDA errors propagate. [Scratch reserve](../../model-qwen-decoder/src/decoder_batch_step.cpp#L350)<!-- prefix: "bool Decoder" --> · [Group preparation](../../model-qwen-decoder/src/decoder_batch_step.cpp#L385)<!-- prefix: "bool& contai" -->

### Large prefill tiles

Separate K0 Tensor Core projections need at least three rows, input width divisible by 128, and 16-byte-aligned contiguous FP8. At 129–1,023 rows, output width ≥8,192 or input width ≥6,144 selects paired 128×128 TMA. Packed projections need contiguous weights and scales and slices divisible by 128. [Eligibility](../src/prefill_fp8_sm100.cu#L716)<!-- prefix: "const int pr" --> · [Separate projection tiles](../src/prefill_fp8_sm100.cu#L554)<!-- prefix: "if (rows > 1" -->

| Packed shape | First eligible tile |
| --- | --- |
| Complete 128-row tiles and 256-column slices with at least 1.5 CTAs per device SM | 128×256 with copy batch one. The grid groups all row tiles for each column tile. |
| Preferred grouped shapes at 2,048 or 4,096 rows with 5,120 input channels | 128×256 with copy batch one. At 4,096 rows this includes TP2 GDN, GQA, and gate/up. |
| Other packed shapes | The shape selects the compact, paired, or narrow tile. |
| Grouped 4,096-row GDN/GQA output to 5,120 channels | 128×256 with three stages at 3,072 input channels and four at 6,144. Clean decline uses narrow TMA. |

Grouped routes allow 4,096 rows and ordinary calls 2,048. [Whole-tile MTP pairs](../../execution-cuda/docs/native-prefill-workspace.md#projection-pairs-for-mtp) and [partial-grant projection groups](../../execution-cuda/docs/native-prefill-workspace.md#partial-grant-projection-groups) share this guard. The SM100 CUTLASS/CuTe collective writes 5,120 BF16 channels for grouped GQA/GDN output at 6,144 inputs and MLP down at 1,024 or grouped 4,096 rows (17,408 inputs TP1, 8,704 TP2). It transposes FP32 activation scales and widens BF16 weight scales in idle gate/up storage on the workspace stream. Clean decline uses existing dispatch, including paired 128×128 down at 1,024 rows when large-row prefill is enabled. Setup and submission errors propagate. [Group guard](../../model-qwen-decoder/src/decoder_prefill.cpp#L423)<!-- prefix: "const bool s" --> · [Shape guard](../src/text/prefill_down_sm100.cu#L179)<!-- prefix: "const bool d" --> · [Tile layout and pipeline details](https://github.com/para1lel/sglang.cpp/blob/6debe50edccdeda34ff307235ed38e74b6b8f2ee/docs/fp8-prefill-projections.md#large-prefill-tiles)

### Attention output quantization

Tensor Core GDN can fuse gated RMSNorm/FP8 output. Separate BF16 GDN and GQA quantize 6,144 channels per row. B200 fused GQA postgate needs eligible 4,096-row strict, partial or causal groups and TP2 rank agreement. Clean decline gates then quantizes at group granularity, per grant for partial groups. [Fused finish](../src/text_attention_gdn.cu#L133)<!-- prefix: "__global__ v" --> · [TP2 dispatch](../../model-qwen-decoder/src/decoder_prefill.cpp#L178)<!-- prefix: "if (plan.pac" --> · [Eligibility and launch](../../ops-sm100-attention/src/text_attention_gqa.cu#L575)<!-- prefix: "std::optiona" -->

The row quantizer uses the warp path for complete 128-channel groups with 4 B-aligned BF16 input and E4M3 output. This applies to every valid row count. Width 6,144 launches six CTAs per row and writes 48 FP32 scales. Width 3,072 launches three CTAs and writes 24 scales per row. Maxima floor at `1e-10`. Scale uses FP32 round-to-nearest division by 448 and saturates E4M3 conversion. [Dispatch](../src/text_ops.cu#L536)<!-- prefix: "if (width % " --> · [Scale and conversion](../src/text/text_cuda_primitives.cu#L48)<!-- prefix: "const float " -->

### Fused activation quantization

| Fused RMSNorm path | Shape and fallback |
| --- | --- |
| Eight-lane | 2–32 launch rows of width 5,120 with residual. Packed decode uses bucket width for launch rows. Branch/residual/gain need 16 B alignment, E4M3 output 8 B. Other valid shapes use ordinary fused or separate RMSNorm/quantization by width and alignment. [Packed decode](https://github.com/para1lel/sglang.cpp/blob/93648269d852e0fee78f7af4d1c3ffe4897aa361/src/text/decoder_graph_packed.cpp#L270)<!-- prefix: "void PackedD" --> · [Prefill](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_tiles.cpp#L418)<!-- prefix: "void Chunk::" --> · [Selection](../src/text_normalization.cu#L721)<!-- prefix: "if (residual" --> |
| Grouped | 4,096×5,120, optional residual. Eligible eager B200 TP2 stages asynchronously, quantizes BF16-rounded values and stores normalized BF16 for GDN but skips that store for GQA/MLP. BF16/E4M3/scales need 16/8/4 B alignment. Capture/misalignment uses ordinary normalization with BF16 store. CUDA errors propagate. [Grouped dispatch](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_tiles.cpp#L432)<!-- prefix: "void Chunk::" --> · [Launcher](../src/text_normalization.cu#L689)<!-- prefix: "cudaError_t" --> · [Vector kernel](../src/text_normalization.cu#L122)<!-- prefix: "template <bo" --> · [BF16 consumers](../../model-qwen-decoder/src/decoder_prefill.cpp#L48)<!-- prefix: "normalize(ou" --> |

Packed decode can use [programmatic launch](../../ops-sm100-attention/docs/long-paged-decode.md#packed-rmsnorm-programmatic-launch) to start projection weight loads during fused RMSNorm.

The specialization preserves FP32 RMS accumulation and BF16 residuals. It quantizes BF16-rounded values with one FP32 scale per 128 channels. Scale and reciprocal use FP32 round-to-nearest division. The conversion saturates to finite E4M3. [RMS arithmetic](../src/text/rms_quantize.cu#L109)<!-- prefix: "float values" --> · [Quantizer](../src/text/rms_quantize.cu#L62)<!-- prefix: "static __dev" -->

## Constraints and failure behavior

The `sm_100a` TMA, TMEM, and `tcgen05` path requires capability 10.0, a matching image, sufficient opt-in shared memory, and tensor maps. Output slices must be disjoint from inputs and each other. A clean decline from cached launch preparation uses the original device check and shape-selected route. Clean tile declines try the remaining eligible tiles. If packing declines, the decoder projects slices separately. Ineligible Tensor Core calls use SIMT. CUDA errors propagate. [Build](../xmake.lua#L125)<!-- prefix: "target(\"sgla" --> · [Narrow packed launch](../src/prefill_fp8_sm100.cu#L691)<!-- prefix: "return launc" --> · [Cached preparation](../src/prefill_fp8_sm100.cu#L759)<!-- prefix: "const auto p" --> · [Separate projection](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_tiles.cpp#L629)<!-- prefix: "void Prefill" -->

Attention output quantization requires an FP32 scale buffer with ordinary float alignment. Partial groups or valid operands without 4 B packing use the scalar kernel. The row launcher rejects null pointers, nonpositive widths, and row counts outside 1 through 65,535. The selected launch returns its CUDA status. [Row launcher](../src/text_ops.cu#L529)<!-- prefix: "cudaError_t " -->

Fused SwiGLU shares the warp kernel and preserves BF16 intermediate rounding. Its warp path also requires at least 256 rows or 4,096 full groups across the tile. Gate, up, and E4M3 output must each have 4 B alignment. The group threshold is 31 rows at TP1 width 17,408 and 61 rows at TP2 width 8,704. The scalar kernel handles tiles outside these conditions. [SwiGLU launcher](../src/text_ops.cu#L548)<!-- prefix: "cudaError_t " -->

Recorded terminal CUDA errors outrank nonterminal launch returns. The wide activation launchers consume matching error records and leave unrelated nonterminal records for their callers. [Launch status](../src/text_normalization.cu#L493)<!-- prefix: "cudaError_t " -->

## Verification

On a reserved B200, compare complete BF16 projection slices with the 128×128 control for both QKV checkpoint shapes, ragged rows, and 128-column tails. Check gate/up, quantized activations and scales, and down outputs around 1,024 rows. For the paired down checker, build `packages/model-qwen-decoder/tests/text/fp8_prefill_tiling_check.cpp` and `packages/ops-sm100/tests/cuda_fixture.cpp` against both releases with the [standalone operator build](../../model-qwen-decoder/tests/decoder/README.md#wide-long-context-decode) and `-Wl,--wrap=cudaLaunchKernel -Wl,--wrap=cudaFuncGetAttributes`, then run the same checkpoint and fresh reference directory.

```bash
"$control_check" "$checkpoint" wide-base "$reference_dir"
"$candidate_check" "$checkpoint" paired "$reference_dir"
```

Require bitwise BF16 parity and a 320×1 grid, then exercise ineligibility, unavailable kernel, and hard launch errors. Check the collective at fixed grants and readers for four full tiles, unequal 4,096-row groups, and ordinary down. Match normalized and committed target and draft state and continuation. Distinguish clean decline from setup, descriptor, and GEMM errors.

For complete packed tiles, check CTA counts immediately below and at the device threshold. Compare all BF16 slices in eager execution and graph replay. Check gaps between output slices, mixed output alignment, rejection of overlapping views, and launch preparation error propagation.

For ranked ragged verification, compare raw BF16 logits, output and acceptance records, and terminal checkpoints on both ranks against the same decode schedule. Force the compact launch to decline and compare the sequence of subsequent FP8 calls. The isolated B200 normal and forced-decline checks matched 127,636,480 BF16 logits, 237 lane records, and 32 rank-local terminal checkpoints. See `artifacts/generalization/DraftParallel/tp2-fp8.CaInLX37/final.NaOxaC4C/result.sha256`.

An isolated two-B200 TP2 K4 check restored a checkpoint at about 67,889 tokens and used six sparse lanes with fixed seeded sampling. For target groups of 27, 29, and 30 rows, both versions matched 95,851,520 BF16 logits, 101 lane records, and 12 rank-local terminal checkpoints. A separate trace counted 512 to 256 FP8 nodes per rank in a warm 30-row replay. The standalone operator check matched 12,601,344 BF16 outputs across five projection shapes and row counts 25, 30, 39, 40, 79, and 80. See `artifacts/generalization/DraftParallel/tp2-m30.sirq9iQI/physical-results.txt`.

Compare normalization and attention output quantization bitwise for BF16, E4M3, and FP32 scales in eager and graph replay. Exercise packed TP1 and TP2 widths, partial groups, and valid BF16 or E4M3 addresses without 4 B packing. Test scalar floor cases and a scale-buffer shift of one float that retains warp dispatch. Check fused SwiGLU on both sides of its row and group thresholds. Include packed buckets with and without residuals. Use four 1,024-row tiles for strict groups and eight 512-row or sixteen 256-row grants for partial groups. Cover staged and per-lane readers, and raw grouped reads for partial groups. Compare against ordinary RMSNorm and separate BF16 gating on fixed grants and teacher histories. Require bitwise BF16 state, E4M3, FP32 scale and full BF16 vocabulary parity where arithmetic is preserved. Compare generated IDs separately with generated logprobs disabled. Time resident operators separately from [serving workloads](../../model-qwen/docs/performance.md#native-concurrent-workloads). [Full projection and quantization matrix](https://github.com/para1lel/sglang.cpp/blob/6debe50edccdeda34ff307235ed38e74b6b8f2ee/docs/fp8-prefill-projections.md#verification)

### Wide verifier checks

At fixed checkpoint, grants, widths, and attention, compare M40 against two M20 packets and wide quantization against packet submission. Require bitwise BF16 parity with a fixed split plan, and bitwise normalized, residual, E4M3, and FP32 outputs with and without residual. Check IDs, finishes, draft and acceptance counts, compact GDN bypass, and actual routes.

Compare depth-major and packet scoring at widths 8/16/32. Match full BF16 scores, winners, and committed state. Trace one head launch per active depth. An invalid INT8 winner retries with BF16 and stops only that lane's draft if no finite winner exists. Cover sparse slots, short drafts, K0–K4, sampling, constraints, caps, cancellation, and slot reuse. Check the scratch fallback for each tensor-parallel width. Explicit setup and launch errors propagate, terminal status wins, and unrelated CUDA records survive. Require zero bytes after retirement. [Full verifier controls and timing](https://github.com/para1lel/sglang.cpp/blob/6debe50edccdeda34ff307235ed38e74b6b8f2ee/docs/fp8-prefill-projections.md#wide-verifier-checks)

### Held-out model quality

The short held-out checkpoint study compared exact and Tensor Core with pinned SGLang on reasoning, typed JSON, teacher scores, and seeded sampling. Use matched histories to diagnose divergence. [Frozen quality results and source identity](https://github.com/para1lel/sglang.cpp/blob/4dd8c887c278c67744ed80e7feb2a825a92197a2/docs/fp8-prefill-projections.md#held-out-model-quality) · [Earlier short-text probe](https://github.com/para1lel/sglang.cpp/blob/4dd8c887c278c67744ed80e7feb2a825a92197a2/docs/fp8-prefill-projections.md#historical-short-text-observations) · [Current flags](../../api-protocols/docs/native-model-info.md#migrate-old-launch-commands)
