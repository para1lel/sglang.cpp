# Native prefill workspace

## Responsibilities and sources of truth

| Part | Responsibility | Source |
| --- | --- | --- |
| Decoder | Plan compatible grants and lend workspace spans to GQA and projections. | [Tile spans](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_tiles.cpp#L101)<!-- prefix: "PairedPrefil" --> · [Grant cursor](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_plan.cpp#L152)<!-- prefix: "bool next(Pr" --> |
| Attention | Select staged, raw grouped or lane-local readers and submit on the workspace stream. | [Staged launch](../../ops-sm100-attention/src/text/gqa/tmem_staged.cu#L573)<!-- prefix: "std::optiona" --> · [Grouped dispatch](../../model-qwen-decoder/src/decoder_prefill.cpp#L400)<!-- prefix: "void prefill" --> |

## Runtime path

B200 loans projection scratch to eligible eager 1,024-row text tiles and [partial-grant subgroups](../../ops-sm100-attention/docs/ordered-gqa-prefill.md#grouped-partial-grants). A full tile at start zero uses raw paired attention.

| Scratch | Span (inclusive start, exclusive end) | One tile / contents at 31,744 | Four tiles / maximum contents |
| --- | --- | --- | --- |
| BF16 K | `mlp_gate` and `mlp_up`, through `q_gate` boundary | 68 MiB / 64 MiB | 272 MiB / 256 MiB |
| BF16 V and invalid indices | `gdn_qkv`, `gdn_z`, `gdn_b`, `gdn_a` and GDN scratch, through `activation.values` boundary | 64.1875 MiB / 64 MiB + 4 KiB | 256.75 MiB / 256 MiB + 16 KiB |

Disjoint spans allow 127 bytes of alignment padding each. Subgroups round to pages, assign lane offsets and fit both spans through ≤131,072 visible tokens total. Predecode expands MXFP8 to BF16 and zero-fills beyond each visible end. Reuse needs no device allocation. GQA holds the spans through its last read, then MLP/GDN can overwrite before stream-ordered release. [Scratch sizing](../../ops-sm100-attention/src/text/gqa/tmem_staged.cu#L590)<!-- prefix: "const auto p" --> · [TMA pipeline](../../ops-sm100-attention/docs/flash-prefill.md#long-tile-tmem-pipeline) · [CUDA stream order](https://docs.nvidia.com/cuda/archive/13.4.3/cuda-programming-guide/02-basics/asynchronous-execution.html#cuda-stream-ordering) · [CUTLASS two-CTA pipeline](https://github.com/NVIDIA/cutlass/pull/2472)

### Dedicated long-context staging

One general-arena lease covers row scratch and disjoint 128-byte-aligned BF16 K/V planes. The V span ends with one `int` per page and local KV head. Round visibility to 128-token pages, up to 262,144 tokens. TP1 needs 512 MiB per plane plus 32 KiB metadata. TP2 needs 256 MiB per plane plus 16 KiB metadata per rank. Row scratch and alignment are additional. [Layout](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_workspace.cpp#L93)<!-- prefix: "const auto b" -->

Preferred resident segments have ≥128 rows, cached length and start ≥32,768. With none, consider cached length and start ≥16,384. Fallback keeps the 992-row resident extent or 128 rows when neither that extent nor ordinary long-serial applies. The larger ordinary long-serial extent wins in either lease. Eligible TP2 final segments of 1–127 rows in multirow grants can extend the preferred lease. Try that extension first, then original preferred, a smaller fallback if it saves pages, then row scratch alone. TP2 shares the minimum plane capacities and needs both resident flags for resident reads. A row-scratch-only rank disables staging on both. A fitting rank keeps its lease until prefill ends. [Planning](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_plan.cpp#L321)<!-- prefix: "PrefillStagi" --> · [Retry](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_workspace.cpp#L123)<!-- prefix: "const auto p" --> · [Rank agreement](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_tiles.cpp#L324)<!-- prefix: "PrefillGqaSt" -->

## Constraints and failure behavior

`workspace_bytes` reports the largest active step lease, including staging. The [arena](../../sequence-cache/docs/serving/request-memory.md) retains backing storage. `layerwise_prefill_groups` counts groups and `rows` their combined rows with `--trace-batches`. [Trace](../../generation-scheduler/src/batch_trace.cpp#L41)<!-- prefix: "if (stats.la" -->

| Condition | Outcome |
| --- | --- |
| Clean arena pressure | Retry leases as above. Ordinary prefill retries 128 rows after a large decline and then goes row-wise. Single rows use row-wise. Other allocation errors propagate. |
| Release event failure | Fence the owning stream before reuse. Explicit close checks status. [Arena release](../src/arena.cpp#L890)<!-- prefix: "cudaError_t " --> |
| Missing scratch, capture or optional resource, tensor-map or descriptor setup rejection | Decline before staging. Batch requires an explicit current-context stream and disjoint output, scratch and live ranges. [Range validation](../../ops-sm100-attention/src/text/gqa/tmem_staged.cu#L617)<!-- prefix: "if (!valid_s" --> |
| Recognized staged launch rejection | Use eligible raw or lane-local readers. Submitted predecode orders fallback and reuse. Unexpected and pending CUDA errors propagate. [Submission](../../ops-sm100-attention/src/text/gqa/tmem_staged.cu#L261)<!-- prefix: "std::optiona" --> |
| Paired graph capture | Capture raw with tensor maps by value and no staging scratch. Keep KV, pages, queries and output live through replay. [Raw launch](../../ops-sm100-attention/src/text/mxfp8_gqa_prefill_tmem.cu#L883)<!-- prefix: "std::optiona" --> · [CUDA capture](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-programming-guide/04-special-topics/cuda-graphs.html#stream-capture) |

## Multi-request text prefill

Generation and scoring share the [prefill planner](../../generation-scheduler/docs/batch-graphs.md#runtime-path). Each ≤1,024-row tile keeps grant order, rotary positions, media, KV, GDN state and output request-local. Fully restored GQA tiles project only queries and gates. Others append only uncovered KV. [Cache restore](../../sequence-cache/docs/prefix-cache.md#checkpoint-compatibility-and-resume)

### Projection pairs for MTP

At the first unconsumed grant, try resident causal preference, ranked cold pair, distinct full tiles, three/four causal tiles, then compatible terminal partials.

| Rows | Example | Active workspace |
| --- | --- | --- |
| 4,096 | Up to four full tiles, one four-tile causal grant, or two cold TP2 grants with two tiles each. | 1,022,230,528 B |
| 2,048 | Two full tiles, including nonadjacent eligible pairs. | 511,115,264 B |
| 1,024 | Ordinary tile. | 255,557,632 B |

Size reusable scratch for the largest group or ordinary tile. Try the resident plan with required planes, then ordinary groups, then replan at 2,048 or use ordinary prefill. TP2 acquires both leases before grouped submission and releases provisional leases before retrying. Grouped GDN uses disjoint request spans. GQA can select nonadjacent partners and read uncovered tiles individually. [Retry](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_plan.cpp#L395)<!-- prefix: "for (;;) {" --> · [Partners](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_staged_gqa.cpp#L401)<!-- prefix: "std::optiona" -->

### Paired 2,048-token TP2 prompts

B200 TP2 can group the first two full tiles from each of two distinct cold text grants at zero. Grants may continue. Attention and recurrence advance in request order. [Cold gate](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_plan.cpp#L57)<!-- prefix: "bool cold_pa" -->

### Seed scratch

Both TP2 ranks project and append rank-local draft KV from shifted prompt tokens and matched seed buffers. Starting draft prefixes must agree. Compare both seeds before the first target token. [Ranked seed](../../model-qwen-decoder/src/text/draft_projection.cpp#L750)<!-- prefix: "void MtpDraf" -->

### Partial-grant projection groups

Terminal partials from distinct grants stay in source order, with 256–1,024 rows on TP1 or 128–1,024 on TP2, up to 4,096 combined. Groups share projections and MLP. Uniform 8×512 or 16×256 can share [RMSNorm and postgate](../../ops-sm100/docs/fp8-prefill-projections.md#attention-output-quantization). [GQA](../../ops-sm100-attention/docs/ordered-gqa-prefill.md#grouped-partial-grants) and [GDN](../../ops-sm100/docs/gdn-prefill.md#grouped-partial-grants) qualify separately with lane-local fallback.

### Causal segments within one grant

Resident priority requires three or four full tiles in the first unconsumed text grant, start aligned to 1,024, cached length and start ≥32,768, and end ≤262,144. Both TP2 ranks need resident planes. Otherwise use ordinary order. GDN advances causally. Clean staged decline reads segments individually and ordinary prefill resumes at the first unprocessed row. [Resident eligibility](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_plan.cpp#L141)<!-- prefix: "bool prefer_" --> · [Scoped staging and planner evidence](https://github.com/para1lel/sglang.cpp/blob/667633240f097f63823274c735dfcec8f2d21799/packages/execution-cuda/docs/native-prefill-workspace.md#dedicated-long-context-staging)

### TP2 prefill reduction fusion

Eager Tensor Core TP2 can fuse peer BF16 sum, RMSNorm and E4M3 quantization. A 4,096-row causal group uses the vector operation. Other native groups use peer-row when MNNVL one-shot and two-shot both decline. Require two SM100 devices, bidirectional peer rank 0, native atomics and pool access. Capture or clean setup decline uses ordinary reduction and local normalization. First normalization stays local and final MLP reduces separately. Both ranks record projection-ready before waiting and read-complete before reuse. Round the sum to BF16 before residual, normalization and quantization. Submission errors synchronize both streams and prioritize terminal status. [Gate](../../model-qwen-decoder/src/decoder_prefill.cpp#L361)<!-- prefix: "const auto r" --> · [Events](../../model-qwen-decoder/src/runtime/execution/decoder_prefill_workspace.cpp#L201)<!-- prefix: "bool Prefill" -->

## Verification

Configure `xmake f --decoder-batch-plan-check=y` and run `decoder-batch-plan-check` for reservations, clipping, prompt order, reuse and occupancy. On reserved B200 compare staged/raw checkpoint Q and MXFP8 with remaps, offsets, masks, short tails, invalid V, repair and canaries. Require parity with scratch one byte short, one raw node during cold capture and same-stream ordering. Compare four/two/one lanes, aliasing, rejected streams and rejection of either launch. Unexpected errors propagate without relaunch. Later groups can stage after a clean decline. Count allocations, active/retained bytes and high-water marks. Time predecode plus attention in A/B/B/A order.

Fix grants and admissions. Compare scores, KV/scales, GDN history/carry, hidden/residual rows, IDs and terminal records. Include unequal starts, nonadjacent partners, tails, mixed decode, four 8,192-row grants and the 32,768-row budget. Deny 4,096-row scratch and then both sizes. Require narrower replan before submission or ordinary fallback. [Prior fixed-grant evidence](https://github.com/para1lel/sglang.cpp/blob/667633240f097f63823274c735dfcec8f2d21799/packages/execution-cuda/docs/native-prefill-workspace.md#causal-segments-within-one-grant)

### TP2 paired prefill replay

Compare first logits, proposals, acceptances and target/draft state on both ranks. Apply pressure to each rank and require zero transient bytes after synchronization.

<a id="tp2-grouped-rmsnorm-replay"></a>
<a id="tp2-causal-gqa-operator-replay"></a>
<a id="tp2-grouped-gateup-replay"></a>
<a id="tp2-packed-qkv-replay"></a>
<a id="tp2-grouped-attention-output-replay"></a>
<a id="tp2-long-down-projection-replay"></a>

Compare grouped RMSNorm, causal GQA, gate/up, packed QKV, attention out and long down on both ranks. Match BF16 tensors, quantized values, scales and teacher logits with preserved arithmetic. Exercise eager, replay, capture decline and submission faults. Include zero/nonzero cached rows, two 4,096-row grants, down at 4,096/1,024 and a 1,004-row decline. Check signed zero, cancellation, MNNVL at 51/80 rows and MTP4 continuation after rebinding.

Use Release, default Pixi, two reserved B200 UUIDs and NCCL Ring LL for peer parity. Run from the root.

```sh
source packages/model-qwen-decoder/tests/fixtures/native_build.sh
native_provider_environment "$build"
xmake f -o "$build" -m release --tp2-collective-check=y
xmake build tp2-prefill-peer-parity
NCCL_ALGO=Ring NCCL_PROTO=LL \
  bash packages/parallel-runtime/tests/decoder/tp2/run_collective_check.sh \
  "$gpu0" "$gpu1" "$build/bin/tp2-prefill-peer-parity"
```
