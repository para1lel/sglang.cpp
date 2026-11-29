#!/usr/bin/env bash

tests=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
source=$(realpath -- "${1:?Pass the service source directory}")
output=$(realpath -m -- "${2:?Pass the output executable path}")
sdk=${CUDA_HOME:-${CONDA_PREFIX:?Use the managed Pixi default environment}}
crypto=(-lcrypto)
if [[ -n ${CONDA_PREFIX:-} ]]; then
    crypto=(-isystem "$CONDA_PREFIX/include" -L"$CONDA_PREFIX/lib"
            -Wl,-rpath,"$CONDA_PREFIX/lib" -lcrypto)
fi

service_sources=(
    "$tests/service_decoder.cpp"
    "$tests/fixtures/service_script.cpp"
    "$source"/apps/server/{batch_service,batch_cache}.cpp
    "$source"/apps/server/detail/{batch_service_cache,batch_state,batch_trace,text_stop}.cpp
    "$source"/src/runtime/cache/{lmcache_client,lmcache_group}.cpp
    "$source"/src/runtime/cache/{prefix_cache_layout,prefix_payload}.cpp
    "$source"/src/runtime/execution/{batch_admission_order,decoder_options}.cpp
    "$source/src/runtime/model/qwen_text_model.cpp"
    "$source"/src/runtime/server/{batch_executor,batch_restore_join,cache_identity}.cpp
    "$source/src/runtime/server/single_device_batch_executor.cpp"
    "$source/src/media/multimodal_prompt.cpp" "$source/src/utf8.cpp"
)

service_features=()
if [[ $(<"$source/include/sglang/decoder_batch.h") == *prefix_restore_waiting* ]]; then
    service_features=(-DSGLANG_TEST_PREFIX_RESTORE_WAITING)
fi

build_service_fixture() {
    local fixture=$1
    shift
    "${CXX:-c++}" -std=c++23 -O2 -pthread -Wall -Wextra -Werror \
        -I"$source/include" -isystem "$sdk/targets/x86_64-linux/include" \
        "${service_features[@]}" "$tests/$fixture.cpp" "${service_sources[@]}" "$@" \
        "${crypto[@]}" -o "$output"
}
