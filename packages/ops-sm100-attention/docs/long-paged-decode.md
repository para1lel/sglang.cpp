# Wide long paged decode

This guide covers wide TP2 projections and draft repair. [Target attention dispatch](singleton-gqa-decode.md#split-kv-target-attention) · [TP2 single-request split probe](singleton-gqa-decode.md#tp2-single-request-split-probe)

## Responsibilities and sources of truth

| Part | Responsibility | Source |
| --- | --- | --- |
| Verifier | Select rank-local projections and repair draft KV. | [Packed projection caller](../../model-qwen-decoder/src/runtime/execution/decoder_forward_layers.cpp#L375)<!-- prefix: "bool LayerBa" --> · [Former packed K0 source map](https://github.com/para1lel/sglang.cpp/blob/a5974ba4eb99bd8e8f890c2e7262a27dbc3aace1/docs/long-paged-decode.md#responsibilities-and-sources-of-truth) |

## Runtime path

### Fused packed GQA

The former K0 path fused KV append, split attention and gating with FP64 head recovery. [Frozen runtime and staging](https://github.com/para1lel/sglang.cpp/blob/a5974ba4eb99bd8e8f890c2e7262a27dbc3aace1/docs/long-paged-decode.md#fused-packed-gqa) · [Operand range regression](../../ops-sm100/docs/lessons.md#l006--fp16-operand-loss-in-split-gqa)

#### Fused long-reader KV unpack

Finite E4M3 KV with E8M0 codes 15–148 converts in pairs to BF16 directly into swizzled shared memory. NaNs or other codes use exact conversion/recovery. Preserve operands, geometry, splits, softmax order and FP64 head recovery. Prefill converts and scales separately. [Direct store](../src/text/gqa_decode_long.cu#L337)<!-- prefix: "*first = mak" --> · [Scaled conversion](../src/text/gqa_decode_long.cu#L307)<!-- prefix: "asm(\"cvt.rn." --> · [Exceptional conversion](../src/text/gqa_decode_long.cu#L317)<!-- prefix: "tmem_decode_" --> · [Fallback](../src/text/gqa/tmem_ops.cu#L47)<!-- prefix: "if (scale < " --> · [Prefill conversion](../src/text/gqa/tmem_ops.cu#L63)<!-- prefix: "__device__ _" -->

B200 matched 4,737,024 BF16 outputs in 44 cases (peak normalized FP64 error 0.002926 in both arms) and 245,760 in a wide case. Reader medians fell 1.9–3.2%. At 16 requests, 2KV and 67,968 tokens, 508.513→496.458 µs. `artifacts/generalization/TensorGraphs.long-exact-kv.gs0E6EYi/result.json`

### Packed FP8 projections

Packed eager/replay gate-up with 5,120 inputs and two 17,408 outputs use four stages at 16–32 rows. Bucket 16 uses 16 columns, 24/32 use 32. Four stages save TMEM/shared memory; other ordinary packed shapes use eight. Clean decline uses per-target GEMV. [Packed MLP](https://github.com/para1lel/sglang.cpp/blob/93648269d852e0fee78f7af4d1c3ffe4897aa361/src/text/decoder_graph_packed.cpp#L345)<!-- prefix: "check(text_f" --> · [Shape filter](../../ops-sm100/src/text/decode_proj_fp8.cu#L572)<!-- prefix: "bool use_mlp" --> · [Tile width](../../ops-sm100/src/text/decode_proj_fp8.cu#L827)<!-- prefix: "if (rows <= " --> · [Pipeline dispatch](../../ops-sm100/src/text/decode_proj_fp8.cu#L849)<!-- prefix: "const bool s" --> · [Low-row gate/up](../../ops-sm100/docs/fp8-prefill-projections.md#multi-lane-target-verification) · [Fallback](../../ops-sm100/src/text/fp8_projection.cu#L709)<!-- prefix: "const auto s" -->

#### Compact forty-row projections

B200 packs 40 rows into 48 MMA columns, reading 16+16+8 through four stages. Preserve K order/BF16 rounding. TP1/TP2 gate-up and clean declines use 64 columns. Propagate CUDA errors. Compare both ranks against ordinary BF16 at identical inputs. [Result loads](../../ops-sm100/src/text/decode_proj_fp8.cu#L205)<!-- prefix: "constexpr in" --> · [Store](../../ops-sm100/src/text/decode_proj_fp8.cu#L496)<!-- prefix: "} else if co" --> · [Dispatch](../../ops-sm100/src/text/decode_proj_fp8.cu#L677)<!-- prefix: "if (auto pac" -->

#### Wide target verification projections

B200 packed M80 uses four stages at 41–80 rows, M160 three at 81–160. The 320-thread CTA splits columns between two consumer warp groups. Mask unused rows and preserve FP32 order/BF16 rounding. Propagate CUDA errors.

Compare B200 rank-local BF16/canaries against FP32-order reference at 40/41, 79/80/81 and 159/160 in eager/replay/decline. Earlier M80 matched 256 checkpoint BF16 outputs/rank. Eager/mixed capture passed oracle and fallback. [Dispatch](../../ops-sm100/src/text/decode_proj_fp8.cu#L653)<!-- prefix: "std::optiona" --> · [Consumers](../../ops-sm100/src/text/decode_proj_fp8.cu#L188)<!-- prefix: "__device__ _" --> · [Store](../../ops-sm100/src/text/decode_proj_fp8.cu#L298)<!-- prefix: "__device__ v" --> · [Fallback](../../ops-sm100/docs/fp8-prefill-projections.md#multi-lane-target-verification)

#### Packed RMSNorm programmatic launch

The former packed K0 overlapped consumer weight staging with RMSNorm/FP8 preparation. [Frozen producer, graph edge, and consumer details](https://github.com/para1lel/sglang.cpp/blob/a5974ba4eb99bd8e8f890c2e7262a27dbc3aace1/docs/long-paged-decode.md#packed-rmsnorm-programmatic-launch) · [Launch attribute](../../ops-sm100/src/text/decode_proj_host.cu#L277)<!-- prefix: "attributes[0" -->

#### Ten-row TP2 verification projections

Two five-row K4 lanes share one B200 TP2 forward. Packed slices must be multiples of 128. Read 8+2 live columns per 16-column MMA with fixed K order/BF16 rounding. Clean decline and standalone gate/up use ordinary 16-column. [Packed dispatch](../../ops-sm100/src/text/decode_proj_fp8.cu#L742)<!-- prefix: "if (count ==" --> · [Ten result columns](../../ops-sm100/src/text/decode_proj_fp8.cu#L163)<!-- prefix: "__device__ _" --> · [K-group accumulation](../../ops-sm100/src/text/decode_proj_fp8.cu#L208)<!-- prefix: "for (int ind" -->

Ten-row TP2 5,120→8,704 gate/up can fuse SwiGLU with narrow scratch, contiguous FP8, one K split and full two-CTA cluster occupancy. Round gate/up in shared BF16 before BF16 SwiGLU/E4M3, with separate logits scratch for down values/FP32 scales. Unsupported setup separates projection and quantization. Propagate CUDA errors. [Verifier caller](../../model-qwen-decoder/src/runtime/execution/decoder_forward_layers.cpp#L375)<!-- prefix: "bool LayerBa" --> · [Cluster launch](../../ops-sm100/src/text/decode_proj_fp8.cu#L763)<!-- prefix: "std::optiona" --> · [Occupancy guard](../../ops-sm100/src/text/decode_proj_host.cu#L195)<!-- prefix: "std::optiona" -->

Compare checkpoint shards in eager/capture/fallback. Match full BF16 and canaries. Time hot and rotating B200 weights separately. [BF16 epilogue](../../ops-sm100/src/text/decode_proj_fp8.cu#L378)<!-- prefix: "__device__ v" --> · [Fallback](../../model-qwen-decoder/src/runtime/execution/decoder_forward_layers.cpp#L524)<!-- prefix: "if (wide && " -->

Single-B200 ten-row TP2 checkpoint operator, rotating-weight eager medians (µs/call).

| Call | Rank 0 | Rank 1 |
| --- | ---: | ---: |
| GQA QKV | 11.533 → 10.469 | 11.524 → 10.483 |
| GDN QKV | 11.920 → 10.896 | 11.931 → 10.924 |
| GQA output | 8.522 → 7.552 | 8.520 → 7.550 |
| GDN output | 8.519 → 7.524 | 8.519 → 7.524 |
| MLP, RMSNorm through down | 38.186 → 34.034 | 38.145 → 34.020 |

Rotating-weight MLP replay used 4→3 nodes and 37.426→33.100/37.424→33.095 µs (rank 0/1). Eager/replay/fallback matched with intact canaries.

### Sixteen-row TP2 draft repair

Ranked draft repairs local KV after commit on each rank. Without output callback, qualifying wide target can collect ≤16 lanes. Narrow and shortened groups retain request-local order. [Commit width](../../model-qwen-decoder/src/decoder_batch_step.cpp#L464)<!-- prefix: "int DecoderB" --> · [Ranked repair](../../model-qwen-decoder/src/decoder_tp.cpp#L270)<!-- prefix: "void Decoder" -->

Compare MXFP8 payload/scales and proposals in eager/replay, permuted/partial lanes, MRoPE and missing scratch. Archived primary-only probe matched 470,976 B. Sixteen-lane eager median 2.119→0.933 ms (21 samples), graph nodes 496→28, MRoPE 496. [former request-memory contract](https://github.com/para1lel/sglang.cpp/blob/6cf81a27829354551397d463113be002ea025343/docs/serving/request-memory.md#peer-draft-repair)

### Legacy wide eager decode

The current [grouped split reader](singleton-gqa-decode.md#split-kv-target-attention) also supports [long draft dispatch](../../api-protocols/docs/native-model-info.md#draft-attention). [Frozen compaction, split, and scratch layout](https://github.com/para1lel/sglang.cpp/blob/a5974ba4eb99bd8e8f890c2e7262a27dbc3aace1/docs/long-paged-decode.md#legacy-wide-eager-decode)

## Constraints and failure behavior

[Frozen eligibility, validation, and operand guards](https://github.com/para1lel/sglang.cpp/blob/a5974ba4eb99bd8e8f890c2e7262a27dbc3aace1/docs/long-paged-decode.md#constraints-and-failure-behavior) records the former K0 launcher and BF16 numerator rounding.

## Verification

On reserved B200 with Release SM100, follow [GQA verifier](../../model-qwen/docs/development.md#gqa-verification) and [wide K0 runbook](../../generation-scheduler/tests/batch/README.md#wide-k0-serving). For archived RMSNorm overlap, use checkpoint gains, weights and scales. Inspect graph edge type/ports using `cudaGraphGetEdges` or DOT. Check programmatic edges in SM100 control/early-trigger arms, small/full GDN/GQA buckets with/without residual, early trigger only in fused producer and aligned 32-row residual gate/up, and ordinary edges for GEMV. Require bitwise eager/replay parity while rebinding inputs. Match BF16 residual/norm/projection, E4M3 and FP32 scales. Alternate CUDA-event timing under hot and swept L2, sweep outside interval, trace overlap separately. Fix prompt/continuation, lane binds and budgets. Cover short/split attention and concurrent eager prefill.

Run both [long decode test runbook](../../model-qwen-decoder/tests/decoder/README.md#wide-long-context-decode) checks. Cover shuffled pages, distinct positions, masked tails, guards, ordered/FP64 parity where applicable, recovery, invalid descriptors and launch rejection. Use [split FP64 regression](../../ops-sm100/docs/lessons.md#l006--fp16-operand-loss-in-split-gqa) for operand ranges. [Operator verifier](../tests/decoder/long_decode_check.cu#L439)<!-- prefix: "void run(Mod" --> · [Error cases](../tests/decoder/long_decode_check.cu#L230)<!-- prefix: "void check_e" -->

For isolated staging, use checkpoint Q/KV, widths 24/32, full/padded masks and short tile/page boundaries. Rebind cache/table/positions twice per shape. Match BF16 and inactive sentinels against eager/fixed control. Time split+combine excluding uploads/readback.

Four-stage FP8: check BF16/padding at 16/24/32 eager/replay, plus 15/17/33, partial output and misalignment. Down is split-K control. Four-layer B200 replay matched and gate/up took 9.1–12.2% less time.

Checkpoint route: sparse slots, mixed lengths, seeded sampling, slot reuse and short replay lane. Count long split/combine. Admit 16 prompts before advancing, fix histories and slots at widths 16/11/5/4/1. Trace buckets/singleton/fallback and compare IDs. Capture full logits on forced histories. Report top-1, KL, teacher loss deltas and token count. [Route verifier](../../model-qwen-decoder/tests/decoder/long_decode_routes.cpp#L935)<!-- prefix: "int main(int" -->

### Compensated short target GQA

B200 full-context vector uses compensated split for unconstrained positive-MTP target at 1,024–2,047 visible including current. TP1 24Q/4KV, TP2 12Q/2KV per rank. Require readable pages, aligned buffers, projection/split scratch. Ordinary decode, draft and prefill dispatch separately. Synthetic 255 visible is operator only. [Position and constraints](../../model-qwen-decoder/src/text/gqa/verify_batch.cpp#L13)<!-- prefix: "bool short_s" -->

Round scaled FP32 weights to BF16, then round signed FP32 residual to BF16. Separate high/residual Tensor Core PV products merge FP32 split partials into BF16. Long from 2,048 keeps its arithmetic. Flagged heads use FP64 recovery. Clean decline uses established route. CUDA errors propagate. [Signed residual accumulation](../src/text/gqa_decode_split.cu#L481)<!-- prefix: "if constexpr" --> · [Combine dispatch](../src/text/gqa/target_split.cu#L262)<!-- prefix: "target_split" -->

Eager extracts eligible rows in mixed packets and can fuse preprocessing, append and gating for whole packets. TP1/TP2 graphs separate compensated/ordered/long rows and refresh live page, position and workspace bindings. [Eager dispatch](../../model-qwen-decoder/src/text/gqa/verify_batch.cpp#L18)<!-- prefix: "bool try_gqa" --> · [TP1 row binding](../../model-qwen-decoder/src/runtime/execution/decoder_verify_workspace.cpp#L198)<!-- prefix: "} else if (r" --> · [TP2 layout](../../model-qwen-decoder/src/runtime/execution/tp_verify_graph.cpp#L195)<!-- prefix: "if (short_sp" -->

### Compensated short target GQA qualification

Packed-KV FP64 criterion: absolute BF16 error divided by max(1, |reference|) ≤0.004. GraphRepair passed 62 measurements/geometry with peaks 0.003870499 (2KV) and 0.003859714 (4KV). Signed cancellation: 52 compensated/44 ordered cases peaked at 0.003640658, signed magnitude ≤0.0597 of absolute-term sum. All 24 reserved-exponent cases passed. [FP64 criterion](../tests/decoder/long_decode_check.cu#L330)<!-- prefix: "check(worst " -->

Bound witness matched eager/replay within arms: 248,320 logits, 160 teacher rows, 20 histories per native width, 82 dispatched changes and 49 exact ordered controls/width. Teacher loss is negative log-likelihood. Mean loss delta TP1 +0.004349 (95% −0.001411 to +0.011116), TP2 −0.004464 (−0.013115 to +0.003864). TP1 changed exact tie at 1,282 (763→3,147). TP2 winners stayed fixed.

All 16 upper-only rows at 2,048–2,056 matched. Seven of 13 other upper rows changed after earlier compensated rows with the same upper dispatch. Preserved 144 TP1 and 145 TP2 winners with margin >2× max logit change. `artifacts/generalization/mini-compare/short-gqa-teacher-corrected/` · `artifacts/generalization/GraphRepair/short-split.uaMLdJoV/qualification-cancellation.log`

### Packed route drift evidence

Historical packed runs diverged above width one. Fixed-input probes implicated FP8 projection reduction order and BF16 softmax-weight rounding. [Frozen drift details](https://github.com/para1lel/sglang.cpp/blob/6debe50edccdeda34ff307235ed38e74b6b8f2ee/docs/long-paged-decode.md#packed-route-drift-evidence)

Compare complete BF16 score rows bitwise across eligible graph widths and both low/high slot masks. Warmup must leave the required masks for measurement.
