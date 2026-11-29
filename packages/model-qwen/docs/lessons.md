# Qwen model development lessons

## L007 · Singleton route parity

Singleton graph attention diverged from eager when capture used a different operator. Keep the same singleton route before and after eligible launch rejection. The correction recovered all 352 fixed-history decode rows bitwise. [Bound attention](../../model-qwen-decoder/src/runtime/execution/decoder_forward_attention.cpp#L303)<!-- prefix: "void attend_" --> · [Frozen candidate and control results](https://github.com/para1lel/sglang.cpp/blob/6debe50edccdeda34ff307235ed38e74b6b8f2ee/docs/lessons.md#l007--singleton-route-parity)

Build using the [batch graph runbook](../../generation-scheduler/tests/batch/README.md). Set `out` to the Release build directory, `checkpoint` to the local checkpoint, and `GPU_UUID` to a reserved B200. Use a fresh `$out/singleton` directory.

```bash
GPU_UUID="${GPU_UUID:?Set the reserved B200 UUID}" \
    bash packages/generation-scheduler/tests/batch/run_batch_graph.sh "$out" "$checkpoint" "$out/singleton" singleton
python3 -IB packages/generation-scheduler/tests/batch/check_graph_evidence.py "$out/singleton" --singleton-only
```

Check slot 31, replacement, launch rejection, and later width-two replay. Require all 17 complete BF16 rows per arm, including four packed pairs missed by the initial observer. [Frozen observer, checkpoint rerun, and build identities](https://github.com/para1lel/sglang.cpp/blob/a5974ba4eb99bd8e8f890c2e7262a27dbc3aace1/docs/lessons.md#l007--singleton-route-parity)

## L009 · Terminal error during first packed decode setup

The former packed setup swallowed terminal CUDA failures and fell through to legacy dispatch. Only clean allocation OOM may retry after error checks and cleanup. Select an eligible bucket before requesting packed scratch. The frozen runbook at revision `9364826` includes runnable fault arms and the exact no-publication, launch, graph and BF16 checks. [revision `9364826`](https://github.com/para1lel/sglang.cpp/tree/93648269d852e0fee78f7af4d1c3ffe4897aa361) · [batch graph runbook](https://github.com/para1lel/sglang.cpp/blob/93648269d852e0fee78f7af4d1c3ffe4897aa361/tests/batch/README.md) · [Frozen terminal, OOM, and eligibility receipts](https://github.com/para1lel/sglang.cpp/blob/a5974ba4eb99bd8e8f890c2e7262a27dbc3aace1/docs/lessons.md#l009--terminal-error-during-first-packed-decode-setup)

## L010 · Rejected packed winner pin release

The original packed winner buffer used a deleter that logged a rejected `cudaFreeHost` and lost the pointer. The independent fault probe recovered the live pin by retrying from its observer. The repair gives the pin to [batch execution](../../generation-scheduler/docs/batch-graphs.md#constraints-and-failure-behavior), where drain and graph teardown precede release and a rejected free leaves the pin eligible for deferred reclamation.

The `packed-setup` procedure in [L009](#l009--terminal-error-during-first-packed-decode-setup) runs the rejected-free arm. Its observer rejects the first release of the winner-copy destination and requires a successful retry on that same address. The checker also requires a packed replay mask of `0x5`, six token IDs, and valid BF16 score records. [Fault arm](https://github.com/para1lel/sglang.cpp/blob/93648269d852e0fee78f7af4d1c3ffe4897aa361/tests/batch/run_batch_graph.sh#L95)<!-- prefix: "run_lanes pa" --> · [Assertions](https://github.com/para1lel/sglang.cpp/blob/93648269d852e0fee78f7af4d1c3ffe4897aa361/tests/batch/check_graph_evidence.py#L394)<!-- prefix: "def verify_p" -->

## L014 · Score scratch limits hid graph fallback

TP1 MTP verification reused a 248,320-element BF16 logits buffer for FP32 GQA scores. With 24 query heads and 128-token pages, only 40 whole pages fit. The verifier quietly ran eager when its exclusive row end exceeded 5,120. The score-slab check asserted the inline limit and exercised separate long scratch for ordinary batch decode. It did not exercise the MTP verifier at that boundary. [Inline score capacity](https://github.com/para1lel/sglang.cpp/blob/6cf81a27829354551397d463113be002ea025343/src/runtime/model/qwen_request.cpp#L256)<!-- prefix: "ExactGqaWork" --> · [Verifier gate](https://github.com/para1lel/sglang.cpp/blob/6cf81a27829354551397d463113be002ea025343/src/decoder_verify.cpp#L401)<!-- prefix: "eager_worksp" --> · [Score-slab check](https://github.com/para1lel/sglang.cpp/blob/6cf81a27829354551397d463113be002ea025343/tests/batch/check_score_slab.cpp#L141)<!-- prefix: "require(requ" -->

The default server enabled a separate TP2 verifier option when eager mode was off. Both C++ graph flags defaulted to `false`. TP2 verification graph dispatch read `tp_verification_graphs` independently of `cuda_graphs`. The TP2 graph required two lanes and ten rows and had a separate score limit of 256 positions. Long-history TP2 replay needed a direct graph check. [Server option wiring](https://github.com/para1lel/sglang.cpp/blob/6cf81a27829354551397d463113be002ea025343/apps/sglang-server.cpp#L405)<!-- prefix: "arguments.ma" --> · [C++ options](https://github.com/para1lel/sglang.cpp/blob/6cf81a27829354551397d463113be002ea025343/include/sglang/decoder_batch.h#L70)<!-- prefix: "bool tp_veri" --> · [TP2 position gate](https://github.com/para1lel/sglang.cpp/blob/6cf81a27829354551397d463113be002ea025343/src/runtime/execution/tp_verify_graph.cpp#L128)<!-- prefix: "row.position" -->

Check capture and warm replay through default HTTP and both explicit C++ graph options. Exercise row ends immediately below, at, and above each scratch limit. Include replay near the 262,144-token context limit and vary the active group and sampling policy. Observe which graph launched and record the reason for each supported decline. Compare IDs and committed state with eager execution at the same positions. Keep allocation and replay checks on the same verifier path. [Optimized route verification rules](../../../.agents/skills/coding-mode/SKILL.md#prepare-the-candidate)

**Correction verified in scoped checks.** TP1 and TP2 K4 singleton fixtures replayed near 262,144 tokens and matched eager continuation IDs. The TP1 fixture also checked committed state transitions. Direct C++ TP2 K0 checks exercised replay at widths 8, 16, and 32. A separate two-lane HTTP check observed default K0 replay and no replay with `--eager`. Greedy and seeded sampled responses matched. Keep HTTP option coverage and direct graph route coverage separate. [Graph checks](../../generation-scheduler/docs/batch-graphs.md#verification) · [MTP checks](mtp.md#verification-graph-checks)

## L015 · Target parallelism hid rank 0 drafting

The TP2 constructor loaded sharded target layers on both devices and assigned MTP weights only to the root model. Batch admission created a single draft request, with its draft KV owned by rank 0. Rank 1 built a target verification round without a draft request. Eligible peer repair prepared work from the root draft weights. That work assisted repair while proposal and persistent draft state remained on rank 0. [Draft weight ownership](https://github.com/para1lel/sglang.cpp/blob/6cf81a27829354551397d463113be002ea025343/src/decoder.cpp#L520)<!-- prefix: "model_-\u003emtp_" --> · [Draft request](https://github.com/para1lel/sglang.cpp/blob/6cf81a27829354551397d463113be002ea025343/src/decoder_batch.cpp#L108)<!-- prefix: "lane.draft =" --> · [Peer round](https://github.com/para1lel/sglang.cpp/blob/6cf81a27829354551397d463113be002ea025343/src/decoder_tp.cpp#L167)<!-- prefix: "return {null" --> · [Peer repair](https://github.com/para1lel/sglang.cpp/blob/6cf81a27829354551397d463113be002ea025343/src/decoder_tp.cpp#L181)<!-- prefix: "peer_repair " -->

Validation checked the target communicator and rank identity. Output agreement and target collectives could therefore pass with draft state and proposal work confined to one rank.

For a sharded draft policy, prove which weights each rank loads and which useful draft work each rank executes. Check proposal, acceptance and rejection repair, and committed KV on both ranks. Check cold seeding and restoration of the same endpoint from LMCache. Use controls that expose missing peer draft work and stale peer state. Report draft topology separately from target topology and measure its memory and latency costs. [Optimized route verification rules](../../../.agents/skills/coding-mode/SKILL.md#prepare-the-candidate)

**Correction verified in scoped checks.** The TP2 draft runs shard-local proposals and repairs on both ranks. Mixed greedy and sampled fixtures recorded useful proposal and repair rows on rank 1, including rank-1 vocabulary winners. A restart control restored both ranks’ draft state. Missing-rank controls exercised draft-only and target-GQA-only reuse, with matching seeded continuation. [Ranked draft contract](../../parallel-runtime/docs/serving/tp2.md#two-rank-wide-verification) · [Restart checks](../../sequence-cache/docs/prefix-cache.md#verification)

## L016 · A sampled packet tail needed scalar scratch

In `1303a994849c`, a mixed MTP packet reached post-target sampling with 13 rows, 12 staging slots, and no separate scalar scratch. The first 12 rows used batch staging. The last row passed a null scratch pointer to `cudaMemsetAsync`. Both TP1 graph and TP2 eager diagnostics reported `Sample target verification packet: invalid argument`. [Original scalar dispatch](https://github.com/para1lel/sglang.cpp/blob/1303a994849cdb15bb7e44b4a85e265bcfadca76/src/decoder_sampling.cu#L384)<!-- prefix: "if (batch_co" -->

**Corrected in `0c69f6d354ed`.** The sampler can reuse the first complete staging slot for the final row on the same CUDA stream. A nonempty packet with no usable scratch now fails before enqueuing work. The scoped model checks completed on TP1 graph and TP2 eager with the correction. [Scratch selection](https://github.com/para1lel/sglang.cpp/blob/0c69f6d354ed3044cfcff897dfa7a61c8a4c0782/src/decoder_sampling.cu#L381)<!-- prefix: "if (single_w" -->

When a chunked path falls back for its last row, test a packet one row larger than staging capacity with batch-only scratch. On a reserved CUDA GPU in the project Pixi environment, run the synthetic check without a checkpoint:

```bash
xmake f -m release --sampling-check=y
xmake build sampling-check
xmake run sampling-check
```

The packet regression must match seeded scalar IDs at every row. Invalid and empty packets must add zero graph nodes. Carry the regression to the pre-fix revision to reproduce the null-scratch failure. [Packet regression](https://github.com/para1lel/sglang.cpp/blob/0c69f6d354ed3044cfcff897dfa7a61c8a4c0782/tests/text/sampling_check.cpp#L106)<!-- prefix: "void check_p" --> · [Sampling check setup](../../api-protocols/tests/text/README.md#sampling)
