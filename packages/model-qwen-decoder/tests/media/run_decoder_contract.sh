#!/bin/bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd -P)
model="$root/packages/model-qwen-decoder"
build=$(realpath "${1:?pass an existing release build directory}")
output=$(realpath -m "${2:?pass a disposable output executable path}")
checkpoint=${3:?pass the Qwen3.8-27B-FP8 checkpoint}
source "$model/tests/fixtures/native_build.sh"
native_build_flags "$root" "$build" 'execution operators'
native_provider_environment "$build"
symbols=$(nm --defined-only "$build/lib/libsglang_ops_sm100_client.a")
wrap=(-Wl,--wrap=_ZN6sglang7decoder11DeviceArena8allocateEm -Wl,--wrap=cudaStreamBeginCapture)
names=(mrope_model rope append attend attend_tensor decode decode_vector seed_keys seed_norm)
patterns=('mrope_gqa_preprocessE.*GqaGeometryV1$' 'text_gqa_preprocessE.*GqaGeometryV1$'
          'mxfp8_kv_appendE.*GqaGeometryV1$' 'mxfp8_gqa_attentionE.*GqaGeometryV1$'
          'tensor_core_multirow_prefill_gqaE.*PairedPrefillScratchV1$'
          'exact_decode_gqa_attentionE[0-9]+SglangOpsSm100Mxfp8KvCacheV1.*P11CUstream_stmb$'
          'vector_decode_gqa_attentionE[0-9]+SglangOpsSm100Mxfp8KvCacheV1.*P11CUstream_st$'
          'mrope_gqa_preprocess_keysE.*GqaGeometryV1$' 'text_rms_norm_pair_rowsE')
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
