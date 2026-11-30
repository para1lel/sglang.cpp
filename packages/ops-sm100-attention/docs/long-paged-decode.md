# Wide long paged decode

This guide covers wide TP2 projections and draft repair. [Target attention dispatch](singleton-gqa-decode.md#split-kv-target-attention) · [TP2 single-request split probe](singleton-gqa-decode.md#tp2-single-request-split-probe)

## Responsibilities and sources of truth

The verifier owns rank-local projection dispatch and KV repair. [Packed projection caller](../../model-qwen-decoder/src/runtime/execution/decoder_forward_layers.cpp#L375)<!-- prefix: "bool LayerBa" --> · [Former packed K0 source map](https://github.com/para1lel/sglang.cpp/blob/a5974ba4eb99bd8e8f890c2e7262a27dbc3aace1/docs/long-paged-decode.md#responsibilities-and-sources-of-truth)

## Runtime path

### Fused packed GQA

The former K0 path fused KV append, split attention and gating with FP64 head recovery. [Frozen runtime and staging](https://github.com/para1lel/sglang.cpp/blob/a5974ba4eb99bd8e8f890c2e7262a27dbc3aace1/docs/long-paged-decode.md#fused-packed-gqa) · [Operand range regression](../../ops-sm100/docs/lessons.md#l006--fp16-operand-loss-in-split-gqa)

#### Fused long-reader KV unpack

For finite E4M3 KV values and E8M0 scale codes 15–148, the long verifier converts packed pairs to BF16 and stores them directly in swizzled shared memory. FP8 NaNs and other scale codes use the exact conversion and recovery path. BF16 operands, tile geometry, split layout, softmax order, and FP64 head recovery stay fixed. Prefill converts and scales separately. [Direct store](../src/text/gqa_decode_long.cu#L337)<!-- prefix: "*first = mak" --> · [Scaled conversion](../src/text/gqa_decode_long.cu#L307)<!-- prefix: "asm(\"cvt.rn." --> · [Exceptional conversion](../src/text/gqa_decode_long.cu#L317)<!-- prefix: "tmem_decode_" --> · [Fallback](../src/text/gqa/tmem_ops.cu#L47)<!-- prefix: "if (scale < " --> · [Prefill conversion](../src/text/gqa/tmem_ops.cu#L63)<!-- prefix: "__device__ _" -->

On the B200 operator witness, 44 fixed-operand cases matched all 4,737,024 BF16 outputs and had the same peak normalized FP64 error of 0.002926. The separate wide case matched all 245,760 outputs. Median reader time fell 1.9%–3.2% across five timed shapes. For the two-local-KV-head, 16-request case at 67,968 tokens, median reader time was 508.513 µs before and 496.458 µs after. These are isolated reader measurements. See `artifacts/generalization/TensorGraphs.long-exact-kv.gs0E6EYi/result.json`.

### Packed FP8 projections

Packed eager and replay share bucket-width FP8 dispatch. The bucket path uses four stages for gate/up with 5,120 inputs, two 17,408-wide outputs, and 16–32 rows. Bucket 16 uses 16 columns. Buckets 24 and 32 use 32. [Packed MLP](https://github.com/para1lel/sglang.cpp/blob/93648269d852e0fee78f7af4d1c3ffe4897aa361/src/text/decoder_graph_packed.cpp#L345)<!-- prefix: "check(text_f" --> · [Shape filter](../../ops-sm100/src/text/decode_proj_fp8.cu#L572)<!-- prefix: "bool use_mlp" --> · [Tile width](../../ops-sm100/src/text/decode_proj_fp8.cu#L827)<!-- prefix: "if (rows <= " --> · [Pipeline dispatch](../../ops-sm100/src/text/decode_proj_fp8.cu#L849)<!-- prefix: "const bool s" --> · [Low-row gate/up](../../ops-sm100/docs/fp8-prefill-projections.md#multi-lane-target-verification)

Four stages reduce TMEM and shared storage. Other ordinary packed FP8 shapes use eight stages. A clean SM100 decline uses per-target GEMV. [Fallback](../../ops-sm100/src/text/fp8_projection.cu#L709)<!-- prefix: "const auto s" -->

#### Compact forty-row projections

B200 packs 40 rows into 48 MMA columns, reading 16+16+8 results through four stages. K-group order and BF16 rounding are preserved. TP1/TP2 gate/up and clean declines use 64 columns. CUDA errors propagate. [Result loads](../../ops-sm100/src/text/decode_proj_fp8.cu#L205)<!-- prefix: "constexpr in" --> · [Store](../../ops-sm100/src/text/decode_proj_fp8.cu#L496)<!-- prefix: "} else if co" --> · [Dispatch](../../ops-sm100/src/text/decode_proj_fp8.cu#L677)<!-- prefix: "if (auto pac" -->

Check both ranks' BF16 projection results against the ordinary projection path on identical 40-row inputs.

#### Wide target verification projections

Eligible packed B200 projections use four-stage M80 for 41–80 rows and three-stage M160 for 81–160. Each 320-thread CTA divides columns between two consumer warp groups. The epilogue masks unused rows and preserves FP32 reduction order and BF16 rounding. CUDA errors propagate. [Dispatch](../../ops-sm100/src/text/decode_proj_fp8.cu#L653)<!-- prefix: "std::optiona" --> · [Consumers](../../ops-sm100/src/text/decode_proj_fp8.cu#L188)<!-- prefix: "__device__ _" --> · [Store](../../ops-sm100/src/text/decode_proj_fp8.cu#L298)<!-- prefix: "__device__ v" --> · [Fallback](../../ops-sm100/docs/fp8-prefill-projections.md#multi-lane-target-verification)

On B200, compare BF16 outputs and canaries against the FP32-order reference at 40/41, 79/80/81, and 159/160 rows. Cover eager, replay, and clean declines. Compare rank-local TP2 results.

Earlier B200 M80 checkpoint-weight checks matched 256 BF16 projection outputs per rank. Independent eager and mixed-capture controls passed the FP32-order oracle and fallback checks.

#### Packed RMSNorm programmatic launch

The former packed K0 overlapped consumer weight staging with RMSNorm/FP8 preparation. [Frozen producer, graph edge, and consumer details](https://github.com/para1lel/sglang.cpp/blob/a5974ba4eb99bd8e8f890c2e7262a27dbc3aace1/docs/long-paged-decode.md#packed-rmsnorm-programmatic-launch) · [Launch attribute](../../ops-sm100/src/text/decode_proj_host.cu#L277)<!-- prefix: "attributes[0" -->

#### Ten-row TP2 verification projections

Two five-row K4 lanes share one B200 TP2 target forward. Packed projections require output slices in multiples of 128. Consumers read eight plus two live columns per 16-column MMA tile. K-group order and BF16 rounding stay fixed. Clean setup decline and standalone TP2 gate/up use the ordinary 16-column path. [Packed dispatch](../../ops-sm100/src/text/decode_proj_fp8.cu#L742)<!-- prefix: "if (count ==" --> · [Ten result columns](../../ops-sm100/src/text/decode_proj_fp8.cu#L163)<!-- prefix: "__device__ _" --> · [K-group accumulation](../../ops-sm100/src/text/decode_proj_fp8.cu#L208)<!-- prefix: "for (int ind" -->

At ten rows, TP2 can fuse 5,120-to-8,704 gate and up with SwiGLU quantization. It needs narrow scratch, contiguous FP8 inputs, one K split, and occupancy for all two-CTA clusters. Each pair rounds gate and up to BF16 in shared memory before BF16 SwiGLU and E4M3 quantization. Separate logits scratch holds E4M3 values and FP32 scales for down. Unsupported setup uses separate projections and quantization. Explicit CUDA errors propagate. [Verifier caller](../../model-qwen-decoder/src/runtime/execution/decoder_forward_layers.cpp#L375)<!-- prefix: "bool LayerBa" --> · [Cluster launch](../../ops-sm100/src/text/decode_proj_fp8.cu#L763)<!-- prefix: "std::optiona" --> · [Occupancy guard](../../ops-sm100/src/text/decode_proj_host.cu#L195)<!-- prefix: "std::optiona" --> · [BF16 epilogue](../../ops-sm100/src/text/decode_proj_fp8.cu#L378)<!-- prefix: "__device__ v" --> · [Fallback](../../model-qwen-decoder/src/runtime/execution/decoder_forward_layers.cpp#L524)<!-- prefix: "if (wide && " -->

Compare checkpoint shards across eager, capture, and clean fallback. Check full BF16 outputs and scratch guards. Time the isolated ten-row B200 projections with rotating and hot weights separately.

On one B200, ten-row operator replay used the checkpoint shards for each TP2 rank. The rotating-weight eager device medians compare the ordinary and packed paths in µs per call.

| Call | Rank 0 | Rank 1 |
| --- | ---: | ---: |
| GQA QKV | 11.533 → 10.469 | 11.524 → 10.483 |
| GDN QKV | 11.920 → 10.896 | 11.931 → 10.924 |
| GQA output | 8.522 → 7.552 | 8.520 → 7.550 |
| GDN output | 8.519 → 7.524 | 8.519 → 7.524 |
| MLP, RMSNorm through down | 38.186 → 34.034 | 38.145 → 34.020 |

The rotating-weight MLP graphs used three nodes per call instead of four. Their device medians fell from 37.426 to 33.100 µs on rank 0 and from 37.424 to 33.095 µs on rank 1. Eager, graph, and fallback outputs matched byte for byte with intact canaries.

### Sixteen-row TP2 draft repair

The current ranked draft repairs each rank’s KV after target commit. With no output callback, TP2 commit can collect up to sixteen lanes before repair for a qualifying wide target group. Each rank binds its own KV pages; narrow and shortened groups preserve the same per-request commit order. [Commit width](../../model-qwen-decoder/src/decoder_batch_step.cpp#L464)<!-- prefix: "int DecoderB" --> · [Ranked repair](../../model-qwen-decoder/src/decoder_tp.cpp#L270)<!-- prefix: "void Decoder" -->

The earlier primary-only wide repair is archived with the [former request-memory contract](https://github.com/para1lel/sglang.cpp/blob/6cf81a27829354551397d463113be002ea025343/docs/serving/request-memory.md#peer-draft-repair).

Match MXFP8 KV payloads, scales, and continuation proposals. Cover eager and graph, permuted and partial lanes, MRoPE, and missing scratch. In the archived single-B200 operator probe, checkpoint-weight replay matched 470,976 MXFP8 payload and scale bytes. For 16 lanes the isolated eager median fell from 2.119 to 0.933 ms over 21 samples, and the repair graph went from 496 to 28 nodes. MRoPE retained 496 nodes.

### Legacy wide eager decode

The current [grouped split reader](singleton-gqa-decode.md#split-kv-target-attention) also supports [long draft dispatch](../../api-protocols/docs/native-model-info.md#draft-attention). [Frozen compaction, split, and scratch layout](https://github.com/para1lel/sglang.cpp/blob/a5974ba4eb99bd8e8f890c2e7262a27dbc3aace1/docs/long-paged-decode.md#legacy-wide-eager-decode)

## Constraints and failure behavior

[Frozen eligibility, validation, and operand guards](https://github.com/para1lel/sglang.cpp/blob/a5974ba4eb99bd8e8f890c2e7262a27dbc3aace1/docs/long-paged-decode.md#constraints-and-failure-behavior) records the former K0 launcher and BF16 numerator rounding.

## Verification

Capture the RMSNorm and projection calls on a reserved B200 with checkpoint gains, weights, and scales. Inspect the dependency type and ports with `cudaGraphGetEdges` or CUDA graph DOT output. The SM100 control and early-trigger arms both have a programmatic edge. Test GDN and GQA at small and full bucket widths, with and without residual accumulation. Check that an unfused producer omits the early RMS trigger and forced GEMV uses ordinary edges. For gate and up, check that the early trigger requires the aligned 32-row residual path.

Compare complete BF16 residual, normalized, and projection outputs, E4M3 activations, and FP32 scales bitwise in eager and replay. Change the input between replays. Alternate arm order and time the pair with CUDA events under both warm and swept L2 conditions. Keep the sweep outside the timed interval. Collect node traces separately to measure overlap. Use event timings to measure latency.

For bounded decoder checks, use the same prompt and continuation IDs, lane bindings, and step budget in both arms. Compare complete BF16 scores for short and split-attention histories in eager and replay. Include a step with eager prefill alongside packed decode.

Use a Release SM100 build and one reserved B200. Run the [GQA verifier](../../model-qwen/docs/development.md#gqa-verification) and the [wide K0 runbook](../../generation-scheduler/tests/batch/README.md#wide-k0-serving) for the retained routes.

Build and run both checks in the [long decode test runbook](../../model-qwen-decoder/tests/decoder/README.md#wide-long-context-decode). The operator check uses shuffled pages, distinct lane positions, masked tails, and guarded scratch and output. It compares with ordered attention and FP64 on identical packed KV and checks recovery, invalid descriptors, and injected launch rejections. Run the [split FP64 regression](../../ops-sm100/docs/lessons.md#l006--fp16-operand-loss-in-split-gqa) for the operand-range controls. [Operator verifier](../tests/decoder/long_decode_check.cu#L439)<!-- prefix: "void run(Mod" --> · [Error cases](../tests/decoder/long_decode_check.cu#L230)<!-- prefix: "void check_e" -->

For a staging comparison, use prepared queries and packed KV from checkpoint captures. Include long batches at widths 24 and 32, full and padded masks, and short contexts near tile and page boundaries. Replay one graph per shape with two bindings that change cache pointers, page tables, and positions. Check complete BF16 output and inactive sentinels against eager and the fixed control. Time only split and combine with B200 CUDA events. Keep binding uploads and output readback outside the timed interval. These measurements cover the isolated attention operator.

For four-stage FP8, compare BF16 outputs and padding at widths 16, 24, and 32 in eager and graph. Cover widths 15, 17, and 33, a partial output tile, and misalignment. Use down projection as the split-K control. An isolated B200 replay across four checkpoint layers matched BF16 output and padding. Its gate and up graph launches took 9.1–12.2% less time than the eight-stage control at widths 16, 24, and 32.

The checkpoint route check exercises sparse slots, mixed context lengths, fixed-seed sampling, and slot reuse. It counts ordered split and combine launches for long lanes and checks graph capture and replay with a short lane. Use the optional BF16 capture and forced-token input to compare greedy choices on identical histories. [Route verifier](../../model-qwen-decoder/tests/decoder/long_decode_routes.cpp#L935)<!-- prefix: "int main(int" -->

For the direct checkpoint control, admit all 16 prompts before advancing. Keep prompt IDs, decode histories, and sparse logical slots fixed across arms. Exercise active widths 16, 11, 5, 4, and 1. Trace the packed buckets, singleton route, and any legacy fallback. Compare each emitted ID. To measure numerical drift on identical histories, capture complete logits and force the same continuation IDs in both arms. Report top-1, KL, and teacher-forced negative log-likelihood deltas with the tested token count.

### Compensated short target GQA

On B200, the full-context vector path can use compensated split-KV for unconstrained positive-MTP target verification at 1,024–2,047 visible tokens, including the current token. TP1 uses 24 query heads and four local KV heads. TP2 uses 12 query heads and two local KV heads per rank. The route requires readable pages, aligned buffers and valid projection and split scratch. Ordinary single-token decode, draft reads and prefill keep their own routes. The 255-visible synthetic operator case is outside the serving window. [Position and constraints](../../model-qwen-decoder/src/text/gqa/verify_batch.cpp#L13)<!-- prefix: "bool short_s" -->

The reader rounds each scaled softmax weight to BF16, subtracts that rounded value from the FP32 weight, then rounds the signed residual to BF16. It accumulates separate high and residual Tensor Core value products, combines split partials in FP32 and writes BF16 output. The eligible long split path from 2,048 visible tokens keeps its existing arithmetic. Live scale or reduction checks can send an affected head through the existing FP64 recovery. A clean eligibility decline keeps the established route, and CUDA failures propagate. [Signed residual accumulation](../src/text/gqa_decode_split.cu#L481)<!-- prefix: "if constexpr" --> · [Combine dispatch](../src/text/gqa/target_split.cu#L262)<!-- prefix: "target_split" -->

Eager verification selects eligible rows from mixed packets and can fuse preprocessing, KV append and gating when the whole packet qualifies. TP1 and TP2 verifier graphs group compensated rows separately from ordered rows and longer split rows. Replay refreshes page, position and workspace bindings before launching the selected groups. [Eager dispatch](../../model-qwen-decoder/src/text/gqa/verify_batch.cpp#L18)<!-- prefix: "bool try_gqa" --> · [TP1 row binding](../../model-qwen-decoder/src/runtime/execution/decoder_verify_workspace.cpp#L198)<!-- prefix: "} else if (r" --> · [TP2 layout](../../model-qwen-decoder/src/runtime/execution/tp_verify_graph.cpp#L195)<!-- prefix: "if (short_sp" -->

### Compensated short target GQA qualification

The packed-KV operator fixture keeps its `0.004` limit on absolute BF16 error divided by `max(1, |FP64 reference|)`. GraphRepair’s frozen compensated witness passed 62 measurements per KV geometry. Peak normalized error was `0.003870499` with two local KV heads and `0.003859714` with four. A signed-cancellation check covered 52 compensated and 44 ordered cases across both geometries. Both modes peaked at `0.003640658`, and the magnitude of each checked signed sum was at most `0.0597` of the sum of absolute terms. The operator check also passed all 24 reserved-exponent recovery cases. [FP64 criterion](../tests/decoder/long_decode_check.cu#L330)<!-- prefix: "check(worst " -->

The corresponding bound-verifier witness compared all 248,320 BF16 logits at 160 forced teacher rows across 20 fixed histories per native width. Eager and bound replay logits matched within each arm, with 82 ordered-to-compensated dispatches and 49 bitwise unchanged ordered controls per width. The paired mean negative log-likelihood change was +0.004349 for TP1 (95% interval −0.001411 to +0.011116) and −0.004464 for TP2 (−0.013115 to +0.003864). Both intervals span zero. TP1 changed one winner on an exact incumbent tie at 1,282 visible tokens, from ID 763 to ID 3,147. TP2 preserved every winner.

All 16 isolated upper-only rows at 2,048–2,056 visible tokens matched bitwise. Seven of 13 other upper rows changed after an earlier compensated row in the same lane and packet, despite retaining the same upper-reader dispatch. The fixed teacher histories preserved all 144 TP1 and 145 TP2 incumbent winners with margins greater than twice the row's maximum absolute logit change. The forced histories and the separate signed-cancellation operator check are recorded under `artifacts/generalization/mini-compare/short-gqa-teacher-corrected/` and `artifacts/generalization/GraphRepair/short-split.uaMLdJoV/qualification-cancellation.log`.

### Packed route drift evidence

Historical packed runs diverged above width one. Fixed-input probes implicated FP8 projection reduction order and BF16 softmax-weight rounding. [Frozen drift details](https://github.com/para1lel/sglang.cpp/blob/6debe50edccdeda34ff307235ed38e74b6b8f2ee/docs/long-paged-decode.md#packed-route-drift-evidence)

Compare complete BF16 score rows bitwise across eligible graph widths and both low/high slot masks. Warmup must leave the required masks for measurement.
