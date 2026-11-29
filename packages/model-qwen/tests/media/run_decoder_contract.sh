#!/bin/bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd -P)
model="$root/packages/model-qwen"
build=$(realpath "${1:?pass an existing release build directory}")
output=$(realpath -m "${2:?pass a disposable output executable path}")
checkpoint=${3:?pass the Qwen3.8-27B-FP8 checkpoint}
source "$model/tests/fixtures/native_build.sh"
native_build_flags "$root" "$build" 'execution operators'
native_provider_environment "$build"
symbols=$(nm --defined-only "$build/lib/libsglang_ops_sm100_client.a")
wrap=(-Wl,--wrap=_ZN6sglang7decoder11DeviceArena8allocateEm -Wl,--wrap=cudaStreamBeginCapture)
names=(mrope mrope_model rope append attend attend_tensor decode decode_vector seed_keys seed_norm)
patterns=('mrope_gqa_preprocessE.*P11CUstream_st$'
          'mrope_gqa_preprocessE.*GqaGeometryE$' 'text_gqa_preprocessE.*GqaGeometryE$'
          'mxfp8_kv_appendE.*GqaGeometryE$' 'mxfp8_gqa_attentionE.*GqaGeometryE$'
          'tensor_core_multirow_prefill_gqaENS_12Mxfp8KvCache.*PairedPrefillScratch'
          'exact_decode_gqa_attentionENS_12Mxfp8KvCache.*TableEi.*P11CUstream_stmb$'
          'vector_decode_gqa_attentionENS_12Mxfp8KvCache.*TableEi'
          'mrope_gqa_preprocess_keysE.*P11CUstream_st$' 'text_rms_norm_pair_rowsE')
for index in "${!names[@]}"; do
    symbol=$(awk -v pattern="${patterns[index]}" \
        '$2 == "T" && $3 ~ pattern {print $3}' <<<"$symbols")
    if [[ -z $symbol || $symbol == *$'\n'* ]]; then
        echo "Expected one Release symbol for ${names[index]}" >&2
        exit 2
    fi
    name=${names[index]}
    wrap+=("-Wl,--wrap=$symbol" "-Dreal_$name=__real_$symbol" "-Dtraced_$name=__wrap_$symbol")
done
"${CXX:-c++}" -std=c++23 -O2 -pthread -Wall -Wextra -Werror \
    "${native_includes[@]}" "$model/tests/media/decoder_contract.cpp" \
    "$model/tests/media/decoder_trace.cpp" "$model/tests/media/decoder_fixture.cpp" \
    "${native_sources[@]}" "${wrap[@]}" "${native_links[@]}" -o "$output"
if [[ ${MEDIA_CONTRACT_BUILD_ONLY:-0} != 1 ]]; then
    "$output" "$checkpoint"
fi
