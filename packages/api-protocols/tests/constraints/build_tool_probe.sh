#!/usr/bin/env bash
set -euo pipefail

root=$(realpath -- "${1:?Pass the native source directory}")
build=$(realpath -- "${2:?Pass the matching Release build directory}")
output=$(realpath -m -- "${3:?Pass the output executable path}")
prefix=${CONDA_PREFIX:?Run in the managed Pixi environment}
model="$root/packages/model-qwen"
protocol="$root/packages/api-protocols"

"${CXX:-c++}" -std=c++23 -O2 -pthread -Wall -Wextra -Wpedantic -Werror \
    -ffunction-sections -fdata-sections -I"$protocol/include" \
    -I"$model/include" -I"$model/src/plugin" -I"$root/core/include" \
    -I"$root/packages/generation-scheduler/include" -I"$root/packages/http-transport/include" \
    -I"$root/packages/model-qwen-decoder/include" -I"$root/packages/parallel-runtime/include" \
    -isystem "$prefix/targets/x86_64-linux/include" -isystem "$prefix/include" \
    "$protocol/tests/constraints/tool_probe.cpp" \
    "$protocol"/src/{text_request,text_completion}.cpp \
    "$protocol"/src/{chat_media,http}.cpp \
    "$protocol"/src/detail/{chat_model,model_client,text_stop,wire_json}.cpp \
    -Wl,--start-group "$build"/lib/libsglang_{model_qwen_text,model_qwen_options}.a \
    "$build"/lib/libsglang_{media_preprocess,tokenizer,json}.a \
    -Wl,--end-group -L"$prefix/lib" -Wl,-rpath,"$prefix/lib" \
    -licuuc -licudata -lcrypto -Wl,--gc-sections,--no-undefined -o "$output"
