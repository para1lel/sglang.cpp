# Batch CUDA Graph checks

In managed Pixi `default`, run from the repository root. Hold the shared UUID lock on an idle B200 throughout and set `GPU_UUID`.

```bash
out="$PWD/build/batch-graph-check"
checkpoint=/data0/shared/Qwen3.8-27B-FP8
xmake f -P "$PWD" -o "$out" -p linux -a x86_64 -m release \
    --mxfp8-gqa-check=y --batch-graph-lanes=y
xmake build -P "$PWD" sglang-server mxfp8-gqa-check batch-graph-lanes
GPU_UUID="${GPU_UUID:?Set the reserved B200 UUID}" \
    bash packages/generation-scheduler/tests/batch/run_batch_graph.sh "$out" "$checkpoint" "$out/evidence"
```

The runner starts fresh eager and graph processes with the selected prefill operators. Evidence includes inputs, HTTP SSE, full BF16 scores, scheduler traces, and CUPTI runtime and device records.

- **Operators.** Rebind distinct MXFP8 cache and page tables across positions 127 and 128. Check KV bytes, inactive storage, and BF16 attention. Rebind separate GDN history and recurrence banks. Compare output, BF16 history, and FP32 state with ordinary decode.
- **Lanes.** Vary sparse active sets at widths one through four. Compare greedy IDs and full BF16 scores against eager. Check cancellation, zero-budget retirement, and positive slot reuse. CUPTI must show one singleton graph's capture, launch, and destruction. The full width sweep requires eager B200 K0 decode at every width from two through 32.
- **Faults.** Inject unsupported capture, failed instantiation, replay rejection, scratch and instantiation allocation failures, and uncertain synchronization after launch. Check eager fallback, cleanup, and fail-closed behavior after uncertain completion.
- **Singleton.** Use slot 31 of 32. Check eager warmup, replay after replacement, mixed prefill, zero-budget retirement, the inline score limit, and width-local launch rejection. Match masks to CUPTI launches and compare full BF16 scores at both ends of the 1,536–2,560 visible-token page-parallel attention window.
- **K1 target.** Distinguish two-row target launches from K0 replay across sparse slots, replacement, and mixed K0/K1 decode. Multiple lanes, more than two target rows, and one-row budgets use eager. Preparation, capture, and instantiation rejection fall back to eager. Check same-slot reuse after drain. Launch-call errors, uncertain teardown, and terminal CUDA errors during normal execution or recovery disable further decode and admission. Compare greedy and seeded SSE, visibility limits, rejection, EOS, output caps, and cancellation.
- **Public HTTP.** Use distinct prompts at widths one through four. Check independent EOS and explicit stop, cancellation, overlapping replacement, and recovery. Run greedy and seeded sampled requests together and require eager decode. Both routes must match SSE and release request state.

Expect `Batch CUDA Graph operator, lane, fault and HTTP checks passed`. Rerun the [evidence checker](check_graph_evidence.py#L1)<!-- prefix: "\"\"\"Check rea" --> on saved evidence.

Run the singleton regression with a fresh evidence destination.

```bash
GPU_UUID="${GPU_UUID:?Set the reserved B200 UUID}" \
    bash packages/generation-scheduler/tests/batch/run_batch_graph.sh "$out" "$checkpoint" "$out/singleton" singleton
python3 -IB packages/generation-scheduler/tests/batch/check_graph_evidence.py "$out/singleton" --singleton-only
```

Run the slot-mask regression without a checkpoint or GPU.

```bash
python3 -IB packages/generation-scheduler/tests/batch/check_graph_evidence.py --check-slot-mask
```

With managed Pixi active, run the CPU output regression. It holds a token callback while the batch worker stages the next step. Abort drops the queued ID. Published stop and length drain queued IDs exactly once.

```bash
mkdir -p "$out"
bash packages/generation-scheduler/tests/batch/run_service_output_terminal.sh "$PWD" "$out/service-output-terminal"
```

Run the K1 probe with a fresh evidence destination.

```bash
GPU_UUID="${GPU_UUID:?Set the reserved B200 UUID}" \
    bash packages/generation-scheduler/tests/batch/run_batch_graph.sh "$out" "$checkpoint" "$out/k1" k1
python3 -IB packages/generation-scheduler/tests/batch/check_graph_evidence.py "$out/k1" --k1-only
```

## Wide K0 serving

With CUDA hidden, check valid limits, invalid inputs, and positive MTP depths at narrow and wide limits. Use fresh evidence.

```bash
python3 -IB packages/generation-scheduler/tests/batch/run_wide.py --binary "$out/bin/sglang-server" \
    --cpu-only --evidence "$out/wide-cli"
```

Build the lane probe and CUPTI observer against the same Release build. The lane probe wraps two symbols to check a full-width forward call and packed FP8 projection fan-out.

```bash
toolkit="${CONDA_PREFIX:?Activate the managed Pixi default environment}/targets/x86_64-linux"
source packages/model-qwen-decoder/tests/fixtures/native_build.sh
native_build_flags "$PWD" "$out" ''
native_provider_environment "$out"
forward=_ZNK6sglang7Decoder5Model7forwardEPKNS_7decoder11ForwardLaneEiP11CUstream_st
gemm=_ZN6sglang13text_fp8_gemmEPKhPK13__nv_bfloat16iiPKNS_17TextFp8ProjectionEiP11CUstream_st
cuda_lib=(-L"$toolkit/lib" -Wl,-rpath,"$toolkit/lib")
"${CXX:-c++}" -std=c++23 -O2 -Wall -Wextra -Werror -pthread \
    "${native_includes[@]}" packages/model-qwen-decoder/tests/batch/check_wide_lanes.cpp \
    "${native_sources[@]}" -Wl,--wrap="$forward" -Wl,--wrap="$gemm" \
    "${native_links[@]}" -o "$out/bin/check-wide-lanes"
"${CXX:-c++}" -std=c++23 -O2 -fPIC -shared -I"$toolkit/include" \
    packages/model-qwen-decoder/tests/batch/graph_activity.cpp "${cuda_lib[@]}" -lcupti -o "$out/bin/wide-activity.so"
CUDA_VISIBLE_DEVICES="${GPU_UUID:?Set the reserved B200 UUID}" CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python3 -IB packages/generation-scheduler/tests/batch/run_wide.py --binary "$out/bin/sglang-server" \
    --checkpoint "$checkpoint" --lanes "$out/bin/check-wide-lanes" \
    --activity "$out/bin/wide-activity.so" --evidence "$out/wide"
```

At widths 16 and 32, match native and HTTP IDs with serial output. Every client emits a token before the first `[DONE]`. Check queueing, cancellation, slot reuse, and zero retained request bytes. Require a full-width step, eager multi-lane decode, and at most 128 prompt and decode rows per step. The native probe requires one full-width eager call and eager pairs. A warmed highest-slot singleton replays with its mask bit and a matching CUPTI launch.

## CPU score slab check

Build `sglang_execution_cuda_test_fixture` in the same Release directory in managed Pixi. The execution provider uses host allocation and graph stubs without weights or a GPU.

```bash
build="${out:?Set out to the Release build directory}"
source packages/model-qwen-decoder/tests/fixtures/native_build.sh
native_build_flags "$PWD" "$build" execution
score_check="$build/bin/check-score-slab"
"${CXX:-c++}" -std=c++23 -O2 -Wall -Wextra -Werror -pthread \
    -ffunction-sections -fdata-sections -Wl,--gc-sections \
    "${native_includes[@]}" packages/model-qwen-decoder/tests/batch/check_score_slab.cpp \
    "${native_links[@]}" -o "$score_check"
CUDA_VISIBLE_DEVICES='' "$score_check"
```

Expect an allocation rejection for each of the four bound lanes followed by
`Score bounds, bounded ownership and executable reuse passed`.

## Scheduler admission

The full runner includes admission. Select `admission` for this check alone.

```bash
GPU_UUID="${GPU_UUID:?Set the reserved B200 UUID}" \
    bash packages/generation-scheduler/tests/batch/run_batch_graph.sh "$out" "$checkpoint" "$out/admission" admission
```

Record `/health` for omitted limits and widths one and four. Check low-concurrency progress and queueing at full occupancy. Reset one stream and require peer progress, waiter completion, and zero retained request bytes. The small-budget arm checks prompt boundaries and traces prompt, decode, and MTP verification rows. Media runs at capacity one and shares a step with text at default width.

The CLI accepts K1 through K4 at up to 32 active requests. Slots share one row budget. Verification groups hold up to four lanes. Wide K1 fills the default 32 slots and checks queueing and reuse. The trace accounts for every ready decoder, verification in every slot, and more than four verifier lanes in one iteration. HTTP workers can make slots ready on different iterations. The direct `DecoderBatch` arm selects all 32 ready lanes in one step. Require 64 verifier rows, target-only ID parity per lane, and complete release after cancellation.

Disable prefix caching for row accounting. For eager K4, pass `--case eager-cache` to `run_admission.py`. Distinct salts separate cold and primed requests. Check resident checkpoint publication, an 8,192-token hit, deterministic output, draft activity, and zero graph replays.

Run `run_admission.py --case pressure` separately for 32 requests totaling 32,769 prompt IDs. Use the trace's actual work per iteration. Arrival order and per-request tiles can limit work.

### KV admission fault

Use the Release server, its configured XMake source tree, and the reserved GPU for all three cases.

```bash
CUDA_VISIBLE_DEVICES="${GPU_UUID:?Set the reserved B200 UUID}" CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python3 -IB packages/generation-scheduler/tests/batch/run_admission.py --source "$PWD" --binary "$out/bin/sglang-server" \
    --case kv-capacity --case kv-context --case kv-drain \
    --checkpoint "$checkpoint" --evidence "$out/kv-admission-fault"
```

The runner replays XMake object and flag order to reproduce byte-identical `model-qwen-decoder` and `execution-cuda` baselines. It wraps arena lease and return calls in the decoder and stream synchronization in both packages. A shared library holds wrapper fault state. A test manifest loads both libraries with default limits and cache disabled. [Fault manifest and link verification](run_admission.py#L628-L689)<!-- prefix: "def build_fa" -->

A four-token prompt and 1,149-token output budget require nine KV pages. Allow the 36-byte GQA page-table lease, then fail the 2,949,120-byte GDN history lease while a peer decodes.

Capacity failure returns HTTP 503. The peer advances and a fresh request completes. Cancel the peer and check zero request bytes, return of the partial table lease, and success of a new stream. Terminal controls inject illegal-address status on the history lease or during synchronization after exhaustion on that lease. Both require HTTP 500 for the triggering and fresh requests and an SSE error for the active peer.

## Checkpoint lifecycle

Use the Release server, the pinned checkpoint, a reserved B200, and a fresh evidence directory.

```bash
CUDA_VISIBLE_DEVICES="${GPU_UUID:?Set the reserved B200 UUID}" CUDA_DEVICE_ORDER=PCI_BUS_ID \
    python3 -IB packages/generation-scheduler/tests/batch/checkpoint_lifecycle.py "$out/bin/sglang-server" \
    "$checkpoint" "$out/checkpoint-lifecycle"
```

Check resident caching, K4, the default 32,768-row budget, and exact resident GDN checkpoint counts after retirement. Traces show K4 verification, one-row decode at a crossed boundary, and retirement.

- The parent's 128-token prompt retains one GDN checkpoint. Both branches restore it and match cold IDs. Replaying the prompt hits the same entry and keeps the count stable.
- For prompt length `b`, probe `b` and every positive `b−2^k` for `k≥10`. The checkpoint count depends on prompt length.
- Abort and disconnect preserve published prefill checkpoints. Interrupted turns cannot become session parents.
- Reversing two stop strings changes the committed output within one K4 packet. Both continuations restore the prompt endpoint and match cold IDs.

Save server arguments, requests, responses, raw SSE, scheduler traces, and cache metrics.

