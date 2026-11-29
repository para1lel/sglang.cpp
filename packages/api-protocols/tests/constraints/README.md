# Native output constraints

Run from the repository root in managed Pixi. Set `build` to the matching [Release server build](../../../../README.md#build-on-the-project-host), `checkpoint` to Qwen3.8-27B-FP8, and `evidence` to a fresh directory for results.

```bash
tests=packages/api-protocols/tests/constraints
model_tests=packages/model-qwen/tests/constraints
decoder_tests=packages/model-qwen-decoder/tests/constraints
source packages/model-qwen-decoder/tests/fixtures/native_build.sh
native_build_flags "$PWD" "$build" ''
mkdir -p "$evidence"

host_flags=(-std=c++23 -O2 -Wall -Wextra -Werror)
tokenizer_links=(
    "$build/lib/libsglang_tokenizer.a" "$build/lib/libsglang_json.a"
    -L"$CONDA_PREFIX/lib" -Wl,-rpath,"$CONDA_PREFIX/lib" -licuuc -licudata -lcrypto
)
build_cpu_probes() {
    local suffix=$1
    shift
    "${CXX:-c++}" "${host_flags[@]}" "$@" -Ipackages/model-qwen/include -Icore/include \
        "$model_tests/token_probe.cpp" "${tokenizer_links[@]}" -o "$evidence/token-probe$suffix"
    "${CXX:-c++}" "${host_flags[@]}" "$@" "${native_includes[@]}" \
        "$decoder_tests/mtp_guard.cpp" "${native_links[@]}" -o "$evidence/mtp-guard$suffix"
}
build_cpu_probes ''
"$evidence/mtp-guard" "$checkpoint/tokenizer.json"
python "$model_tests/token_oracle.py" "$evidence/token-probe" \
    "$checkpoint/tokenizer.json" "$evidence/masks"
```

The CPU oracle independently derives eligible IDs and minimum token counts for literal byte languages. Check alternate segmentations, split UTF-8, overlapping repeats, budget, EOS, unsupported patterns, and dense mask versus ID list.

Reserve a B200 and expose its UUID via `CUDA_VISIBLE_DEVICES` for the native decoder and HTTP checks. `native_provider_environment` takes the provider paths from the matching server build's `bin/runtime.json`.

```bash
native_provider_environment "$build"
"${CXX:-c++}" "${host_flags[@]}" "${native_includes[@]}" \
    "$decoder_tests/mtp_native.cpp" "${native_sources[@]}" "${native_links[@]}" \
    -o "$evidence/mtp-native"
"$evidence/mtp-native" "$checkpoint"
```

The native probe matches serial and batched IDs with depth zero. Counters cover full, partial, and zero acceptance, replay, terminal drafts, and mixed-depth lanes.

The HTTP suite saves JSON and SSE. Set `LMCACHE_SOCKET` to the absolute socket path of an isolated, ready [daemon on that GPU](../../../sequence-cache/docs/serving/lmcache.md#start-the-daemon) for the cache case.

```bash
server="$build/bin/sglang-server"
python "$tests/http_contract.py" "$server" "$checkpoint" "$evidence/width-one"
python "$tests/http_contract.py" "$server" "$checkpoint" "$evidence/eager" --eager
python "$tests/http_contract.py" "$server" "$checkpoint" "$evidence/graph" \
    --width 4 --graph --mtp 1
for width in 1 4; do
    for depth in 1 2 3 4; do
        python "$tests/schema_integration.py" "$server" "$checkpoint" \
            "$evidence/w$width-k$depth" --width "$width" --graph --mtp "$depth"
    done
done
python "$tests/integration.py" "$server" "$checkpoint" "$evidence/prefix" \
    --width 4 --graph --lmcache-socket "$LMCACHE_SOCKET"
```

HTTP requires `jsonschema` 4.26.0. `http_contract.py --width 4 --graph --mtp 1` checks JSON, SSE, and verifier activity on one service. Each cache-off positive-depth `schema_integration.py` run matches token IDs and finish reasons with a depth-zero server. The schema runs check draft and verifier activity on both routes for finite-choice EBNF, regex, and JSON Schema. At width four, they also check joint verification and retirement after mixed requests.

For media rejection and recovery, append `--media-body "$media_request" --media-sha256 "$media_hash"` to a capacity-one command. The body must be a valid unconstrained chat request and must succeed before and after the rejected constrained media request.

For tool masks and strict tool schemas, use the [tool constraint checks](../../../model-qwen/docs/output-constraints.md#tool-constraint-checks), which build their CPU probe with the [tool probe launcher](build_tool_probe.sh#L4)<!-- prefix: "root=$(realp" -->.
