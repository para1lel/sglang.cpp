#!/usr/bin/env bash
set -euo pipefail

source=$(realpath -- "${1:?Pass the native loader source directory}")
build=${2:?Pass an existing Release build directory or - for a fresh fixture build}
output=$(realpath -m -- "${3:?Pass the output executable path}")
base=${SGLANG_HOST_ROOT:-/data1/shared/dongwu.chen}
fixture=packages/api-protocols/libsglang-chat-model-fixture.so.1.0.0
if [[ $build == - || ! -f "$build/$fixture" ]]; then
    work="$output.build"
    mkdir -p -- "$work/tmp"
    export XMAKE_CONFIGDIR="$work/config" XMAKE_GLOBALDIR="$work/global"
    export XMAKE_TMPDIR="$work/tmp" XMAKE_STATS=false
    build="$work/artifacts"
    "$base/bin/xmake" f -P "$source" -y -m release -o "$build" --qwen=n --chat-cpu-clock=y
    "$base/bin/xmake" build -P "$source" -y sglang-server
else
    build=$(realpath -- "$build")
fi

mkdir -p -- "$(dirname -- "$output")"
cp -- "$build/bin/sglang-server" "$output"
python3 -IB - "$build" "$output" <<'PY'
import json
import shutil
import sys
from pathlib import Path

build, binary = map(Path, sys.argv[1:])
manifest = json.loads((build / "bin/runtime.json").read_bytes())
plugins = binary.with_name(binary.name + ".plugins")
plugins.mkdir(exist_ok=True)
for entry in manifest["plugins"]:
    library = (build / "bin" / entry["path"]).resolve(strict=True)
    destination = plugins / library.name
    shutil.copy2(library, destination)
    entry["path"] = str(destination.relative_to(binary.parent))
shutil.copy2(build / "packages/api-protocols/libsglang-chat-clock.so", plugins)
binary.with_name(binary.name + ".runtime.json").write_text(json.dumps(manifest) + "\n")
PY
