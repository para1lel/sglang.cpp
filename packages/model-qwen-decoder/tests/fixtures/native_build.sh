#!/usr/bin/env bash

native_build_flags() {
    local source=$1 build=$2 topology=$3
    local packages="$source/packages"
    local model="$packages/model-qwen"
    local decoder="$packages/model-qwen-decoder"
    local prefix=${CONDA_PREFIX:?Run in the managed Pixi environment}
    local toolkit=${CUDA_TOOLKIT_ROOT:-$prefix/targets/x86_64-linux}
    local nccl=${NCCL_ROOT:-}
    if [[ -z $nccl ]]; then
        nccl=$(python -I -c 'import sysconfig
print(sysconfig.get_path("purelib") + "/nvidia/nccl")')
    fi
    native_includes=(-I"$source/core/include" -I"$model/include" -I"$decoder/include"
                     -isystem "$toolkit/include" -isystem "$nccl/include"
                     -I"$packages/execution-cuda/tests" -I"$packages/sequence-cache/tests/include")
    local package
    for package in ops-sm100 ops-sm100-attention execution-cuda sequence-cache parallel-runtime \
                   model-qwen-sampling model-qwen-vision generation-scheduler service-control \
                   telemetry; do
        native_includes+=(-I"$packages/$package/include")
    done
    native_sources=("$decoder"/tests/fixtures/{cuda_execution_fixture,model_execution_fixture}.cpp)
    native_inputs=("${native_sources[@]}" "$decoder/tests/fixtures/native_provider.h")
    native_libraries=("$build"/lib/libsglang_{decoder,checkpoint,model_qwen_text}.a
                      "$build/lib/libsglang_model_qwen_options.a"
                      "$build/lib/libsglang_model_qwen_media_identity.a"
                      "$build"/lib/libsglang_{vision,media_preprocess,tokenizer,json}.a
                      "$build"/lib/libsglang_{cuda_support,ops_sm100_client,sequence_cache_client}.a
                      "$build"/lib/libsglang_{parallel_client,sequence_cache_qwen}.a)
    local fixture
    for fixture in $topology; do
        case $fixture in
            execution) native_libraries+=("$build/lib/libsglang_execution_cuda_test_fixture.a") ;;
            parallel)
                native_libraries+=("$build/lib/libsglang_parallel_runtime_test_fixture.a"
                                   "$build/lib/libsglang_parallel_mnnvl_cuda.a")
                ;;
            operators)
                native_libraries+=("$build"/lib/libsglang_ops_sm100_{test_provider,kernels,arch}.a
                                   "$build/lib/libsglang_ops_sm100_cuda_support.a")
                ;;
        esac
    done
    native_links=(-Wl,--start-group "${native_libraries[@]}" -Wl,--end-group
                  -L"$toolkit/lib" -L"$toolkit/lib/stubs" -Wl,-rpath,"$toolkit/lib"
                  -lcuda -lcudart "$nccl/lib/libnccl.so.2" -Wl,-rpath,"$nccl/lib"
                  -L"$prefix/lib" -Wl,-rpath,"$prefix/lib"
                  -licuuc -licudata -lcrypto -lpthread -ldl)
}

native_provider_environment() {
    local build=$1 records
    records=$(python3 -IB - "$build/bin/runtime.json" <<'PY'
import json
import sys
from pathlib import Path

manifest = Path(sys.argv[1])
plugins = {entry["name"]: entry["path"] for entry in json.loads(manifest.read_bytes())["plugins"]}
for package in ("execution-cuda", "ops-sm100", "sequence-cache", "parallel-runtime",
                "telemetry", "service-control", "ops-sm100-attention", "model-qwen-sampling"):
    print((manifest.parent / plugins[package]).resolve(strict=True))
PY
    )
    local paths=()
    mapfile -t paths <<<"$records"
    export SGLANG_TEST_EXECUTION_CUDA_PLUGIN=${paths[0]}
    export SGLANG_TEST_OPS_SM100_PLUGIN=${paths[1]}
    export SGLANG_TEST_SEQUENCE_CACHE_PLUGIN=${paths[2]}
    export SGLANG_TEST_PARALLEL_PLUGIN=${paths[3]}
    export SGLANG_TEST_TELEMETRY_PLUGIN=${paths[4]}
    export SGLANG_TEST_SERVICE_CONTROL_PLUGIN=${paths[5]}
    export SGLANG_TEST_OPS_SM100_ATTENTION_PLUGIN=${paths[6]}
    export SGLANG_TEST_QWEN_SAMPLING_PLUGIN=${paths[7]}
}
