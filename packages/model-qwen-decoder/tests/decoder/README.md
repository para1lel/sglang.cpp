# Decoder CUDA checks

Run these Bash commands from the repository root in the managed Pixi `default` environment. Set `GPU_UUID` to an exclusively reserved B200 for CUDA checks.

```bash
root="$PWD"
model="$root/packages/model-qwen"
decoder="$root/packages/model-qwen-decoder"
ops="$root/packages/ops-sm100"
attention="$root/packages/ops-sm100-attention"
cache="$root/packages/sequence-cache"
release=(-p linux -a x86_64 -m release --qwen=y)
checkpoint=${checkpoint:-/data0/shared/Qwen3.8-27B-FP8}
route_cases="$cache/tests/prefix/route-cases.json"
source "$decoder/tests/fixtures/native_build.sh"
```

The native fixture helper supplies the model and client archives for standalone probes. `native_provider_environment` resolves the execution-CUDA, SM100 operator and attention, sequence-cache, and parallel-runtime shared libraries from the server's `bin/runtime.json`, along with the parallel provider's service-control and telemetry dependencies. Probes that wrap CUDA calls link the relevant test provider into the executable so the linker can intercept those calls. [Native fixture flags](../fixtures/native_build.sh#L3)<!-- prefix: "native_build" -->

## Batched target GDN

Supply four distinct token ID files of at least 145 whitespace-separated IDs each. Match scores, normalized rows, and committed KV and GDN state against scalar decode at cuts 0–5 and on replacement. The single-lane five-row probe uses eager warmup, graph capture, and graph reuse with cuts of 5, 2, and 0.

```bash
out="$root/build/gdn-verify"
xmake f -P "$root" -o "$out" "${release[@]}"
xmake build -P "$root" sglang-server
native_provider_environment "$out"
native_build_flags "$root" "$out" ''
"$CXX" -std=c++23 -O3 -pthread "${native_includes[@]}" \
    "$decoder/tests/decoder/gdn_verify_checkpoint.cpp" "${native_sources[@]}" \
    "${native_links[@]}" -o "$out/gdn-verify-check"
CUDA_VISIBLE_DEVICES="${GPU_UUID:?set the reserved B200 UUID}" \
    "$out/gdn-verify-check" "$checkpoint" lane0.txt lane1.txt lane2.txt lane3.txt
```

## FP8 projection aliases

This deterministic operator fixture uses synthetic inputs.

```bash
out="$root/build/fp8-alias"
xmake f -P "$root" -o "$out" "${release[@]}" --decode-fp8-alias-check=y
xmake build -P "$root" decode-fp8-alias-check
CUDA_VISIBLE_DEVICES="${GPU_UUID:?set the reserved B200 UUID}" "$out/bin/decode-fp8-alias-check"
```

Expect exit zero and `FP8 alias checks passed`. Lawful aliases must match ordinary GEMV and SwiGLU. Rejected aliases return `cudaErrorInvalidValue` before kernel submission.

## Decode bandwidth

The checkpoint probe links the execution-CUDA fixture to observe graph capture and launch. It loads the remaining providers from the server manifest.

```bash
out="$root/build/decode-bandwidth"
xmake f -P "$root" -o "$out" "${release[@]}" --decode-bandwidth-check=y
xmake build -P "$root" sglang-server decode-bandwidth-check sglang_execution_cuda_test_fixture
native_provider_environment "$out"
native_build_flags "$root" "$out" execution
"$CXX" -std=c++23 -O3 -Wall -Wextra -Werror "${native_includes[@]}" \
    "$decoder/tests/decoder/decode_graph_check.cpp" "${native_sources[@]}" \
    -Wl,--wrap=cudaGraphLaunch -Wl,--wrap=cudaStreamBeginCapture \
    "${native_links[@]}" -o "$out/decode-graph-check"
CUDA_VISIBLE_DEVICES="${GPU_UUID:?set the reserved B200 UUID}" "$out/bin/decode-bandwidth-check"
CUDA_VISIBLE_DEVICES="$GPU_UUID" "$out/decode-graph-check" "$checkpoint"
```

The operator probe matches BF16 GEMV and FP8 quantization bits and guards, and checks launch counts and dimensions on optimized and fallback paths. Four-lane head cases cover the first row pair, full and partial blocks, odd rows, unaligned input or weights, and another hidden width. Invalid inputs submit zero kernels.

The checkpoint probe requires one capture on the first default request and three launches on each of two default requests using the same graph. Eager captures and launches zero. All three match greedy IDs and full score bits.

## Grouped decode LM head

Check the width-four kernel, argmax, seeded sampler, and host winner copies for sparse slots at different positions. Cover eager, capture, replay, capture rejection, width changes, mixed prefill/decode, and slot reuse.

```bash
out="$root/build/grouped-head"
xmake f -P "$root" -o "$out" "${release[@]}" --grouped-head-routes=y
xmake build -P "$root" sglang-server grouped-head-routes
native_provider_environment "$out"
jq -r '.prompt[]' "$route_cases" > "$out/prompt.ids"
export CUDA_VISIBLE_DEVICES="${GPU_UUID:?set the reserved B200 UUID}"
for mode in eager graph rejected; do
    "$out/bin/grouped-head-routes" "$checkpoint" "$out/prompt.ids" candidate "$mode" \
        "$out/$mode.bf16" >"$out/$mode.log"
done
```

Run the probe linked against the original decoder and operator libraries with `base` in place of `candidate`, using the providers for that build. Match each mode's `token` lines and binary files. Each file holds one full BF16 logit row per returned token in log order.

## GDN prefill

The opt-in operator probe uses synthetic input. For the route probe, start an isolated [LMCache daemon](../../../sequence-cache/docs/serving/lmcache.md#start-the-daemon) on the reserved GPU with namespace `sglang`. Set `LMCACHE_SOCKET` to its socket.

```bash
out="$root/build/gdn-checks"
xmake f -P "$root" -o "$out" "${release[@]}" --gdn-check=y
xmake build -P "$root" sglang-server gdn-check gdn-routes
native_provider_environment "$out"
jq -r '.prompt[]' "$route_cases" > "$out/prompt.ids"
export CUDA_VISIBLE_DEVICES="${GPU_UUID:?set the reserved B200 UUID}"
"$out/bin/gdn-check"
"$out/bin/gdn-check" short paired "$out/ordered.bin"
"$out/bin/gdn-check" chunked
LMCACHE_SOCKET="${LMCACHE_SOCKET:?set the daemon socket}" \
    "$out/bin/gdn-routes" "$checkpoint" "$out/prompt.ids"
```

Check matrix and recurrence launches, FP64 output and state parity within tolerances, causality, and workspace guards. The checkpoint probe covers the first absolute tile, prefix restore, mixed prefill/decode, retired lane reuse, and cold versus restored continuation.

## Checkpoint metadata

Compare `/proc/self/maps` offsets with an independent read of the index and shard headers. Fixtures cover typed BF16 and FP8 byte readback, sparse offsets above 4 GiB, historical JSON number spellings, and invalid or truncated metadata.

```bash
out="$root/build/checkpoint-metadata"
xmake f -P "$root" -o "$out" "${release[@]}"
xmake build -P "$root" sglang_checkpoint
"$CXX" -std=c++23 -O3 -Wall -Wextra -Werror -I"$model/include" -I"$root/core/include" \
    "$model/tests/decoder/checkpoint_metadata_probe.cpp" -L"$out/lib" \
    -lsglang_checkpoint -lsglang_json -o "$out/checkpoint_metadata_probe"
python3 -B "$model/tests/decoder/test_checkpoint_metadata.py" \
    "$out/checkpoint_metadata_probe" "$checkpoint" --fixtures "$out"
```

## Wide long-context decode

The operator probes use synthetic MXFP8 attention. The graph probe cycles checkpoint token IDs.

```bash
out="$root/build/long-decode"
xmake f -P "$root" -o "$out" "${release[@]}" --long-decode-check=y
xmake build -P "$root" sglang-server long-decode-check long-decode-routes gqa-split-fp64-check
native_provider_environment "$out"
export CUDA_VISIBLE_DEVICES="${GPU_UUID:?set the reserved B200 UUID}"
"$out/bin/gqa-split-fp64-check"
jq -r '.prompt[]' "$route_cases" > "$out/prompt.ids"
for mode in full recovery small unaligned; do
    "$out/bin/long-decode-check" "$mode"
done
"$out/bin/long-decode-routes" "$checkpoint" "$out/prompt.ids"
```

For an ordered-only baseline, link the SM100 attention kernel and CUDA support archives from the same build.

```bash
toolkit="$CONDA_PREFIX/targets/x86_64-linux"
"$CXX" -std=c++23 -O3 -Dsglang=sglang_sm100_kernels -DSGLANG_GQA_ORDERED_ONLY \
    -I"$attention/include" -I"$ops/include" -I"$ops/tests" -I"$cache/include" -isystem "$toolkit/include" \
    "$attention/tests/decoder/gqa_split_fp64_check.cpp" "$ops/tests/cuda_fixture.cpp" \
    -Wl,--start-group "$out"/lib/libsglang_ops_sm100_attention_{kernels,arch}.a \
    "$out/lib/libsglang_ops_sm100_cuda_support.a" -Wl,--end-group \
    -L"$toolkit/lib" -L"$toolkit/lib/stubs" -Wl,-rpath,"$toolkit/lib" -lcudart -lcuda \
    -o "$out/gqa-ordered-fp64-check"
"$out/gqa-ordered-fp64-check"
```

The operator probe covers split/combine geometry, shuffled pages, contexts to 262,144 tokens, FP64 recovery, guards, invalid input, and launch faults. The checkpoint probe captures and replays singleton graphs across sparse slots, mixed lengths, seeded samples, and slot reuse. Count split/combine on eligible multi-lane B200 decode and require zero replay masks there.

An optional `LOGITS` path records raw BF16 logits for two groups of three
width-five steps. An optional `TEACHER` file after `LOGITS` supplies 15
whitespace-delimited IDs for the final three steps, ordered by step and ascending
slot. To align the histories from the start of decode, put one additional ID at the
beginning of the file. The check forces that ID as the first output in all five lanes.

### K4 boundary crossings

Build `long-decode-routes` with the commands above. Run the prompt generator with
Python and `tokenizers` (available in the pinned vLLM environment). It writes one
fixed 32,768-token prompt per lane and verifies the generated IDs against a digest.

```bash
python -B "$model/tests/decoder/make_k4_route_prompts.py" "$checkpoint/tokenizer.json" 32 > "$out/k4-32.ids"
CUDA_VISIBLE_DEVICES="$GPU_UUID" \
    "$out/bin/long-decode-routes" "$checkpoint" --mtp-crossings "$out/k4-32.ids"
```

The check requires full K4 acceptance and the expected output IDs. Each wave
must launch one grouped long reader and combine per GQA layer, with zero legacy
verification readers.

### Mixed K4 verification

Use the same prompt generator with `16` or `32` lanes. Set `mixed_ids` to the
resulting ID file.

```bash
CUDA_VISIBLE_DEVICES="$GPU_UUID" \
    "$out/bin/long-decode-routes" "$checkpoint" --mtp-mixed "$mixed_ids"
```

The check combines requests with all five rows eligible for the long reader,
requests with only a long suffix, and requests below position 32,768. It checks
one grouped reader and combine per GQA layer, ordinary eager readers, and
the expected output IDs for long-eligible requests.
