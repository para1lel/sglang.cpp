# SM100 operators development lessons

## L004 · Finite-input NaNs in page-parallel GQA

**Correction verified.** At 1,536 visible tokens, finite inputs overflowed FP32 QK scores or page-local value sums. Both cases returned NaNs in eager and graph modes while ordered replay and the FP64 oracle returned finite outputs.

The [merge guard](../../generation-scheduler/docs/batch-graphs.md#page-parallel-gqa-decode) sends an affected head and channel tile through ordered replay. The correction matched the ordered and FP64 outputs on both cases. Keep both cases in the GQA regression and run them with eager execution and graph replay.

## L006 · FP16 operand loss in split GQA

FP16 narrowing lost small Q channels before multiplying large K values and lost the weighted V operand in a second case. Keep BF16 Q and decoded KV, FP32 accumulation, and per-head FP64 replay on unsafe range. Use the reserved B200 regression from the repository root. [Query load](../../ops-sm100-attention/src/text/gqa_decode_split.cu#L177)<!-- prefix: "__device__ v" --> · [Regression cases](../../ops-sm100-attention/tests/decoder/gqa_split_fp64_check.cpp#L159)<!-- prefix: "int main() t" --> · [Frozen range probes and results](https://github.com/para1lel/sglang.cpp/blob/6debe50edccdeda34ff307235ed38e74b6b8f2ee/docs/lessons.md#l006--fp16-operand-loss-in-split-gqa)

```bash
out="$PWD/build/long-decode"
xmake f -P "$PWD" -o "$out" -p linux -a x86_64 -m release --long-decode-check=y
xmake build -P "$PWD" gqa-split-fp64-check
CUDA_VISIBLE_DEVICES="${GPU_UUID:?Set the reserved B200 UUID}" \
    "$out/bin/gqa-split-fp64-check"
```

Compare well-conditioned, query-range, and weighted-value cases with FP64. The former eager/replay packed probe and its receipts are in the archive. See the [packed drift evidence](../../ops-sm100-attention/docs/long-paged-decode.md#packed-route-drift-evidence) for residual drift.

## L012 · Manual CUDA launch arguments drifted from the kernel signature

In the unpublished long-target composition, `exact_scores_kernel` gained a
sixth parameter, `split_end`. The chunked draft path still packed five arguments
and crashed after one token per lane. The selected repair derives the host
argument pack from the kernel function pointer and passes `0` explicitly for
the chunked draft path. [Typed launcher](https://github.com/para1lel/sglang.cpp/blob/8e4f210b7cde78ab935faabaa0e3693467fa8b5b/include/sglang/text/gqa_decode_split.cuh#L17)<!-- prefix: "cudaError_t " --> · [Draft call](https://github.com/para1lel/sglang.cpp/blob/8e4f210b7cde78ab935faabaa0e3693467fa8b5b/include/sglang/text/mtp/gqa_long.cuh#L104)<!-- prefix: "auto status " -->

Keep launch arguments typed. At `8e4f210b`, omitting the sixth argument failed NVCC before object generation. The positive Release exercised chunked drafting and ordinary generation. [Frozen compile-control record](https://github.com/para1lel/sglang.cpp/blob/6debe50edccdeda34ff307235ed38e74b6b8f2ee/docs/lessons.md#l012--manual-cuda-launch-arguments-drifted-from-the-kernel-signature)
