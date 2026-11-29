#!/usr/bin/env bash

tests=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
source=$(realpath -- "${1:?Pass the service source directory}")
core="$source/core"
packages="$source/packages"
model="$packages/model-qwen"
decoder="$packages/model-qwen-decoder"
scheduler="$packages/generation-scheduler"
cache="$packages/sequence-cache"
protocol="$packages/api-protocols"
output=$(realpath -m -- "${2:?Pass the output executable path}")
sdk=${CUDA_HOME:-${CONDA_PREFIX:?Use the managed Pixi default environment}}
crypto=(-lcrypto)
if [[ -n ${CONDA_PREFIX:-} ]]; then
    crypto=(-isystem "$CONDA_PREFIX/include" -L"$CONDA_PREFIX/lib"
            -Wl,-rpath,"$CONDA_PREFIX/lib" -lcrypto)
fi

service_includes=(
    -I"$model/include" -I"$decoder/include" -I"$scheduler/include" -I"$cache/include"
    -I"$protocol/include"
    -I"$packages/parallel-runtime/include" -I"$packages/http-transport/include" -I"$core/include"
    -I"$packages/ops-sm100/include"
    -isystem "$sdk/targets/x86_64-linux/include"
)
service_sources=(
    "$tests/service_decoder.cpp" "$tests/fixtures/service_script.cpp"
    "$scheduler/tests/fixtures/single_device_batch_executor.cpp"
    "$scheduler"/src/{batch_service,batch_service_cache,batch_state,batch_trace}.cpp
    "$scheduler"/src/{batch_cache,batch_executor,batch_restore_join,batch_admission_order}.cpp
    "$scheduler"/src/{batch_request,batch_text_stop}.cpp
    "$protocol"/src/detail/{model_client,text_stop}.cpp
    "$cache"/src/*.cpp "$cache"/src/client/lmcache_*.cpp
    "$cache"/src/client/{binding,keys,prefix_cache_layout,prefix_payload,transfer}.cpp
    "$model/src/runtime/model/qwen_text_model.cpp" "$decoder/src/runtime/model/cache_identity.cpp"
    "$model/src/runtime/execution/decoder_options.cpp"
    "$model/src/media/decoder_media_identity.cpp"
    "$model/src/media/multimodal_prompt.cpp" "$core"/src/{json,utf8}.cpp
)

build_service_fixture() {
    local fixture=$1
    shift
    local pidfd="$output.lmcache_pidfd.o"
    "${CC:-cc}" -std=c23 -O2 -Wall -Wextra -Werror \
        -I"$cache/include" -c "$cache/src/lmcache_pidfd.c" -o "$pidfd"
    "${CXX:-c++}" -std=c++23 -O2 -pthread -Wall -Wextra -Werror \
        -DSGLANG_SEQUENCE_CACHE_BUILTIN -DSGLANG_TEST_PREFIX_RESTORE_WAITING \
        -ffunction-sections -fdata-sections "${service_includes[@]}" \
        "$tests/$fixture.cpp" "${service_sources[@]}" "$pidfd" "$@" \
        "${crypto[@]}" -Wl,--gc-sections -o "$output"
}
