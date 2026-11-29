#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd -P)
cache="$root/packages/sequence-cache"
scheduler="$root/packages/generation-scheduler"
model="$root/packages/model-qwen"
decoder="$root/packages/model-qwen-decoder"
output=$(realpath -m -- "${1:?Pass a directory for the CPU client binary}")
mkdir -p "$output"
toolkit=${CUDA_HOME:-${CONDA_PREFIX:?Use the managed Pixi default environment}}
crypto=(-lcrypto)
if [[ -n ${CONDA_PREFIX:-} ]]; then
    crypto=(-isystem "$CONDA_PREFIX/include" -L"$CONDA_PREFIX/lib"
            -Wl,-rpath,"$CONDA_PREFIX/lib" -lcrypto)
fi
includes=(-I"$cache/include" -I"$scheduler/include" -I"$model/include" -I"$decoder/include"
          -I"$root/core/include" -I"$root/packages/ops-sm100/include"
          -I"$root/packages/parallel-runtime/include"
          -isystem "$toolkit/targets/x86_64-linux/include")
common=("$cache"/src/*.cpp "$cache"/src/client/lmcache_*.cpp
        "$cache"/src/client/{binding,keys,prefix_cache_layout,prefix_payload,transfer}.cpp
        "$model/src/runtime/model/qwen_text_model.cpp" "$model/src/media/multimodal_prompt.cpp"
        "$model/src/media/decoder_media_identity.cpp"
        "$model/src/tokenizer/digest.cpp")
"${CC:-cc}" -std=c23 -O2 -Wall -Wextra -Werror \
    -I"$cache/include" -c "$cache/src/lmcache_pidfd.c" -o "$output/lmcache_pidfd.o"
common+=("$output/lmcache_pidfd.o")
"${CXX:-c++}" -std=c++23 -O1 -pthread -DSGLANG_SEQUENCE_CACHE_BUILTIN \
    -ffunction-sections -fdata-sections "${includes[@]}" \
    "$cache/tests/prefix/lmcache_rank_client.cpp" "${common[@]}" "${crypto[@]}" \
    -Wl,--gc-sections -o "$output/lmcache-rank-client"
CUDA_VISIBLE_DEVICES='' "${LMCACHE_PYTHON:-python3}" -B \
    "$cache/tests/prefix/lmcache_rank_roundtrip.py" \
    "$output/lmcache-rank-client"
"${CXX:-c++}" -std=c++23 -O1 -pthread -DSGLANG_SEQUENCE_CACHE_BUILTIN \
    -ffunction-sections -fdata-sections "${includes[@]}" \
    "$scheduler/tests/prefix/lmcache_service_client.cpp" \
    "$scheduler"/src/{batch_cache,batch_restore_join}.cpp \
    "$decoder/src/runtime/model/cache_identity.cpp" "${common[@]}" "${crypto[@]}" \
    -Wl,--gc-sections -o "$output/lmcache-service-client"
"$scheduler/tests/batch/run_indexed_admission.sh" "$root" "$output/indexed-admission"
CUDA_VISIBLE_DEVICES='' "${LMCACHE_PYTHON:-python3}" -B \
    "$cache/tests/prefix/lmcache_service_workers.py" \
    "$output/lmcache-service-client" "$output/indexed-admission"
