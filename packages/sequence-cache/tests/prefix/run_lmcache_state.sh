#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd -P)
cache="$root/packages/sequence-cache"
decoder="$root/packages/model-qwen-decoder"
scheduler="$root/packages/generation-scheduler"
build=$(realpath -- "${1:?Pass the release build directory}")
checkpoint=$(realpath -- "${2:?Pass the checkpoint directory}")
output=$(realpath -m -- "${3:?Pass a fresh evidence directory}")
gpu=${GPU_UUID:?Set the reserved B200 UUID}
mode=${4:-}
if [[ -n $mode && $mode != --serving-release-only ]]; then
    printf 'Unknown state probe mode: %s\n' "$mode" >&2
    exit 2
fi
source "$decoder/tests/fixtures/native_build.sh"
native_provider_environment "$build"
if [[ -z $mode ]]; then
    export LMCACHE_SOCKET=${LMCACHE_SOCKET:?Start the LMCache daemon on the same reserved GPU}
fi
mkdir "$output"

append=_ZN6sglang15mxfp8_kv_appendE28SglangOpsSm100Mxfp8KvCacheV1
append+=30SglangOpsSm100Mxfp8PageTableV1iiPK13__nv_bfloat16S4_P11CUstream_st
append+=27SglangOpsSm100GqaGeometryV1
names=(state graph release)
if [[ $mode == --serving-release-only ]]; then
    names=(release)
fi
for name in "${names[@]}"; do
    wrap=()
    fixtures=()
    extra_sources=()
    args=("$checkpoint")
    if [[ $name == state ]]; then
        fixtures=(execution operators)
        wrap=(-Wl,--wrap="$append" -Wl,--wrap=cudaMemcpyAsync -Wl,--wrap=cudaFree
              -Wl,--wrap=cudaMalloc -Wl,--wrap=cudaEventRecord)
        extra_sources=("$scheduler"/src/{batch_cache,batch_restore_join}.cpp
                       "$decoder/src/runtime/model/cache_identity.cpp")
    elif [[ $name == release ]]; then
        fixtures=(execution)
        wrap=(-Wl,--wrap=cudaEventRecord -Wl,--wrap=cudaEventQuery -Wl,--wrap=cudaFree
              -Wl,--wrap=cudaIpcGetMemHandle)
        args=()
        if [[ $mode == --serving-release-only ]]; then
            args=("$checkpoint")
        fi
    else
        extra_sources=("$scheduler/src/batch_request.cpp")
    fi
    native_build_flags "$root" "$build" "${fixtures[*]}"
    native_includes+=(-I"$scheduler/src" -I"$cache/tests/include")
    "${CXX:-c++}" -std=c++23 -O3 -pthread -ffunction-sections -fdata-sections \
        "${native_includes[@]}" "$cache/tests/prefix/lmcache_$name.cpp" \
        "$cache/tests/prefix/prefix_fixture.cpp" "${native_sources[@]}" "${extra_sources[@]}" \
        "${wrap[@]}" "${native_links[@]}" -Wl,--gc-sections -o "$output/lmcache-$name"
    CUDA_VISIBLE_DEVICES="$gpu" timeout --verbose --kill-after=5s "${LMCACHE_TEST_TIMEOUT:-5m}" \
        "$output/lmcache-$name" "${args[@]}" 2>&1 | tee "$output/$name.log"
done
