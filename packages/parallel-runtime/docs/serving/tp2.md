# TP2 serving

`--tp` accepts 1 or 2 and defaults to 1. TP2 enables eligible [ordinary and verification replay](../../../generation-scheduler/docs/batch-graphs.md#runtime-path) by default. `--eager` disables both. Each graph remains subject to rank-local state, topology, and shape eligibility. [TP option](../../../api-protocols/src/protocol.cpp#L298)<!-- prefix: "constexpr ch" --> · [Graph options](../../../api-protocols/src/protocol.cpp#L79)<!-- prefix: "arguments.en" -->

TP2 uses one node-local LMCache daemon, socket and namespace across both ranks. Each rank still needs independent device and transfer receipts. [Ranked transport](../../../sequence-cache/docs/serving/lmcache.md#ranked-tp2-transport)

Both ranks own target workers and store 16,896 target KV bytes per token per rank. Each rank loads its draft weight shard and maintains rank-local draft KV. Restore requires matching ranked coverage and a common GDN endpoint. See [ranked cache checks](../../../sequence-cache/docs/serving/lmcache.md#standalone-verification). [Primary draft weights](../../../model-qwen-decoder/src/runtime/model/decoder_lifecycle.cpp#L83)<!-- prefix: "model_->mtp_" --> · [Peer draft weights](../../../model-qwen-decoder/src/runtime/model/decoder_lifecycle.cpp#L89)<!-- prefix: "peer.mtp_wei" -->

See the [TP2 checkpoint and state partitioning investigation](../research/tp2.md) for the tensor layouts, cache sizing, and rank ownership.

TP2 shards draft projections and draft vocabulary scoring across the two ranks. The target BF16 vocabulary head stays on rank 0. The primary draft aliases its vocabulary rows from that head, and rank 1 loads its own draft rows. [Target head](../../../model-qwen-decoder/src/runtime/model/decoder_weights.cpp#L125)<!-- prefix: "lm_head = we" --> · [Draft shard bounds](../../../model-qwen-decoder/src/decoder_mtp.cpp#L112)<!-- prefix: "const int vo" --> · [Primary draft view](../../../model-qwen-decoder/src/decoder_mtp.cpp#L125)<!-- prefix: "this->lm_hea" --> · [Peer draft weights](../../../model-qwen-decoder/src/decoder_mtp.cpp#L127)<!-- prefix: "this->lm_hea" -->

In a six-lane K4 fixture with roughly 68,000 cached tokens, a prototype that split target vocabulary scoring and gathered peer logits raised the warm step median from about 15.05 ms to 15.37–15.46 ms. It matched 95,851,520 BF16 logits and the sampled grammar fixture. Keeping rank 0’s full-head fallback and enabling the peer shard with draft disabled would require another 1,271,398,400 B (1.184 GiB) of persistent peer weights. See `artifacts/generalization/DraftParallel/tp2-target-vocab.Udgc96Ha/physical-results.txt`.

## Two-rank wide verification

Each rank executes draft projections, KV append, attention and its vocabulary shard. Rank 0 selects from the rank-local winners with deterministic ties. Both ranks also seed and repair draft state. Eligible complete greedy groups can use packed M40/M80 target verification. If all selected speculative lanes are sampled and unconstrained, 5–16 lanes can share target forward through unequal proposal depths. That route preserves GQA and scoring packets, and falls back to one eager forward when the graph transport declines. Draft proposal, head scoring and repair follow their existing schedules. See [target-forward replay](../../../generation-scheduler/docs/batch-graphs.md#tp2-target-verification-graph). [Sampled target grouping](../../../model-qwen-decoder/src/text/decoder_batch_plan.cpp#L150)<!-- prefix: "WideMtpGroup" --> · [Proposal](../../../model-qwen-decoder/src/decoder_tp.cpp#L232)<!-- prefix: "bool Decoder" --> · [Ranked draft forward](../../../model-qwen-decoder/src/text/draft_projection.cpp#L404)<!-- prefix: "void MtpDraf" --> · [Winner merge](../../../model-qwen-decoder/src/text/draft_projection.cpp#L613)<!-- prefix: "int MtpDraft" --> · [Repair](../../../model-qwen-decoder/src/decoder_tp.cpp#L293)<!-- prefix: "void Decoder" --> · [Seeding](../../../model-qwen-decoder/src/decoder_tp.cpp#L330)<!-- prefix: "void Decoder" -->

Each rank gathers embeddings and scatters reduced states to row-owned buffers with one launch per stage. [Gather](../../../model-qwen-decoder/src/decoder_verify.cpp#L855)<!-- prefix: "check(gather" --> · [Scatter](../../../model-qwen-decoder/src/runtime/execution/decoder_forward_tp.cpp#L203)<!-- prefix: "check(scatte" -->

## Prerequisites and command

Use a sharded-checkpoint build and start [LMCache 0.5.8](../../../sequence-cache/docs/serving/lmcache.md#start-the-daemon) with both GPU UUIDs, omitting `--rank`. In the server shell expose the same GPUs in rank order. Use the daemon socket in the server command:

```sh
sglang-server --checkpoint MODEL --device 0 --port PORT --tp 2 \
  --mtp-steps 4 --lmcache-socket SOCKET
```

Add `--eager` to run the same policy without target graph replay.

## Two-rank allreduce transport

The [parallel runtime capability](../capability.md) provides the rank group and builds MNNVL from the package's CUDA source. NCCL handles devices or calls that decline multicast VMM or kernel eligibility. [Provider build](../../xmake.lua#L58)<!-- prefix: "target(\"sgla" --> · [Dispatch](../../src/rank_group.cpp#L435)<!-- prefix: "TpAllReduceR" -->

Ordinary MNNVL needs 16-byte alignment and whole 5,120-element BF16 rows. One shot supports up to 51 rows (1,048,576-byte cap) in eager execution or joined capture. Eager two shot needs 80 rows, two 819,200-byte stages per Lamport slot, and 400 concurrently resident blocks per GPU. [Workspace](../../src/mnnvl_ar.cu#L468)<!-- prefix: "state.twosho" --> · [Occupancy](../../src/mnnvl_ar.cu#L219)<!-- prefix: "bool twoshot" -->

NCCL handles ordinary oversize calls and independent captures when the transport permits them. Packed M80 verifier replay can use the joined MNNVL two-shot path when both ranks qualify. Mixed eager and captured streams are rejected. Enqueue errors propagate. Later calls use NCCL if neither rank enqueued. Partial enqueue fails the backend. [Error handling](../../src/rank_group.cpp#L282)<!-- prefix: "template <ty" --> See [TP2 prefill reduction fusion](../../../execution-cuda/docs/native-prefill-workspace.md#tp2-prefill-reduction-fusion).

One host thread enqueues both ranks in order. Each rank reserves 536,870,912 bytes with triple Lamport buffers. The rank sum normalizes negative zero to protect the sentinel. Multicast packs use 128-bit `multimem.st.relaxed.sys`. Unicast scatter and receive use ordinary accesses. [Sentinel](../../src/mnnvl_ar.cu#L19)<!-- prefix: "constexpr st" --> · [Multicast store](../../src/mnnvl_ar.cu#L118)<!-- prefix: "__device__ v" -->

`/metrics` counts successful enqueues per rank by transport and six NCCL fallback reasons. The verifier adds counters after successful replay of its managed graph. [Counters](../../../api-protocols/src/loads.cpp#L230)<!-- prefix: "emit_rank(\"t" --> · [Fallback reasons](../../src/rank_group.cpp#L82)<!-- prefix: "enum class A" -->

The TP2 serving fixture wraps NCCL submissions and compares output IDs across TP1 and TP2 and against target-only decode. Build the server, the model static libraries, and the execution and parallel test archives in the same build directory. Pass GPU UUIDs in model rank order and use a fresh output directory. [Fixture arguments](../../../model-qwen-decoder/tests/decoder/tp2/serving_check.sh#L5)<!-- prefix: "printf '%s\\n" --> · [Test archive selection](../../../model-qwen-decoder/tests/decoder/tp2/serving_check.sh#L33)<!-- prefix: "native_build" --> · [TP2 lease isolation](../../../sequence-cache/tests/prefix/README.md#tp2-release-isolation)

```sh
xmake build -P . -y sglang-server
xmake build -P . -y sglang_execution_cuda_test_fixture
xmake build -P . -y sglang_parallel_runtime_test_fixture
bash packages/model-qwen-decoder/tests/decoder/tp2/serving_check.sh \
  "$build" "$checkpoint" "$gpu0" "$gpu1" "$output"
```

### Verification reduction fusion

TP2 fuses one-shot MNNVL, RMSNorm, and quantization for ten packed verification rows or [eligible eager singletons](../../../generation-scheduler/docs/batch-graphs.md#eager-tp2-singleton-verification). Both ranks need aligned 5,120-wide operands and ten resident blocks per GPU. Clean declines use ordinary collectives and local preparation. Eligible [M10 graph replay](../../../generation-scheduler/docs/batch-graphs.md#tp2-target-verification-graph) retains fusion. A historical ordinary joined-capture fixture used MNNVL at ten rows and NCCL at 52. [Selection](../../../model-qwen-decoder/src/runtime/execution/decoder_forward_tp.cpp#L77)<!-- prefix: "struct TpRed" --> · [Capture](../../src/rank_group.cpp#L485)<!-- prefix: "bool RankGro" --> · [Preflight](../../src/mnnvl_ar.cu#L617)<!-- prefix: "bool MnnvlAl" -->

Each rank fuses 64 attention reductions with MLP input normalization and 63 MLP reductions with next-layer input normalization. The final MLP reduction stays separate. The kernel preserves the BF16 sum, residual, and normalization before E4M3 quantization with one FP32 scale per 128 channels. [Layer loop](../../../model-qwen-decoder/src/runtime/execution/decoder_forward_tp.cpp#L249)<!-- prefix: "const bool a" --> · [Arithmetic](../../../ops-sm100/src/text/rms_quantize.cu#L102)<!-- prefix: "template <bo" -->

The host validates inputs for both ranks before enqueuing them in order. Partial enqueue fails the group and propagates without an NCCL retry. On narrow fusion, a launched rank can wait indefinitely for its peer and require process termination. [Submission](../../src/mnnvl_ar.cu#L683)<!-- prefix: "ReduceNorm<R" --> · [Failure](../../src/rank_group.cpp#L282)<!-- prefix: "template <ty" -->

For ten-row verification on two B200s, compare both ranks' residuals, normalized output and E4M3 values and scales with ordinary reduction and local preparation. Check eligible graph replay and clean fallback.

<a id="forty-row-verification-fusion"></a>

### Wide verification fusion

On B200, both ranks need eligible packed verification with 40 or 80 rows, external packed FP8 buffers, and Tensor Core packing. The fused one-shot reduction requires aligned operands, one resident block per row on each GPU, and a mapped rejection word. The 80-row route also requires a 1,638,400-byte Lamport slot. A clean decline uses ordinary allreduce and local preparation for the rest of the forward. Eligible graph replay requires two-shot or one-shot support for its packed layout. In eager mode the final 80-row MLP reduction can use ordinary two shot or NCCL. [Shape gate](../../../model-qwen-decoder/src/runtime/execution/decoder_forward_tp.cpp#L173)<!-- prefix: "if (primary." --> · [Transport](../../src/rank_group.cpp#L512)<!-- prefix: "bool RankGro" --> · [Rejection word](../../src/mnnvl_workspace.cpp#L35-L50)<!-- prefix: "bool MnnvlAl" -->

If rank 1 rejects submission synchronously after rank 0 enqueues, the host publishes the launch epoch. Healthy rank-0 blocks poll it and exit. The host attempts to fence both streams, fails the group, and propagates the error. [Rank-0 poll](../../src/mnnvl_ar.cu#L322)<!-- prefix: "__device__ b" --> · [Host rejection](../../src/mnnvl_ar.cu#L646)<!-- prefix: "PairAtomic(*" -->

For eager 40- and 80-row verification on two B200s, compare against ordinary reduction using identical inputs. Check both ranks' states, eligible graph replay, clean fallback, and rank-1 submission rejection.
