#!/bin/bash
set -euo pipefail

base=${SGLANG_HOST_ROOT:?Use tools/build.sh to activate Pixi}
prefix=${CONDA_PREFIX:?Missing Pixi prefix}
host=${CXX:?Missing Pixi C++ compiler}
xmake="$base/bin/xmake"
offline=${SGLANG_BUILD_OFFLINE:-n}
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)

if [[ ${PIXI_PROJECT_MANIFEST:-} != "$base/pixi.toml" || ${PIXI_ENVIRONMENT_NAME:-} != default ]];
then
    echo "Use tools/build.sh to activate the managed Pixi workspace." >&2
    exit 1
fi

for program in "$host" "$prefix/bin/nvcc" "$("$host" -print-prog-name=as)" \
    "$("$host" -print-prog-name=ld)" "$("$host" -print-prog-name=cc1plus)"; do
    if [[ ! -x "$program" || "$(realpath -- "$program")" != "$prefix/"* ]]; then
        echo "Expected a Pixi tool under $prefix, found $program" >&2
        exit 1
    fi
done

if [[ -n "$SGLANG_BUILD_DIR" ]]; then
    inputs=$(printf '%s\n' "$root" "$prefix" "$host" && sha256sum "$base/pixi.lock" "$xmake")
    identity=$(printf '%s' "$inputs" | sha256sum)
    work="$SGLANG_BUILD_DIR/${identity%% *}"
    mkdir -p -- "$work"
elif [[ "$offline" == y ]]; then
    work=$(mktemp -d "${TMPDIR:-/tmp}/sglang-build.XXXXXXXX")
    trap 'rm -rf -- "$work"' EXIT
else
    work=$(mktemp -d "$base/cache/sglang-build.XXXXXXXX")
    trap 'rm -rf -- "$work"' EXIT
fi
echo "Build directory: $work"

cached_cutlass_archive() (
    set -e

    version=4.9.0dev
    commit=f8acf1aa78f96ff2f1ba7662fe495e5535c461bf
    checksum=773d01d7a901646dd9efff90c6bff183399e7330eefb03684ef0c7a984cb42f2
    directory="$base/cache/cutlass/$checksum"
    archive=${SGLANG_CUTLASS_ARCHIVE:-$directory/cutlass-$version.tar.gz}
    if [[ "$offline" == y ]]; then
        if [[ ! -f "$archive" ]] ||
            ! printf '%s  %s\n' "$checksum" "$archive" | sha256sum --check --status; then
            echo "Offline build requires a verified CUTLASS archive at $archive." >&2
            echo "Set SGLANG_CUTLASS_ARCHIVE or run tools/build.sh to populate the cache." >&2
            exit 1
        fi
        realpath -- "$archive"
        exit 0
    fi
    mkdir -p -- "$directory"
    exec 9>"$directory/download.lock"
    flock -w 90 9
    if ! printf '%s  %s\n' "$checksum" "$archive" | sha256sum --check --status &>/dev/null; then
        temporary=$(mktemp "$directory/archive.XXXXXXXX")
        trap 'rm -f -- "$temporary"' EXIT
        curl --fail --location --silent --show-error --connect-timeout 10 --max-time 90 \
            "https://codeload.github.com/NVIDIA/cutlass/tar.gz/$commit" \
            --output "$temporary"
        printf '%s  %s\n' "$checksum" "$temporary" | sha256sum --check --strict >&2
        mv -fT -- "$temporary" "$archive"
    fi
    printf '%s\n' "$archive"
)

cd -- "$root"
mkdir -p -- "$work/tmp"
export XMAKE_CONFIGDIR="$work/config" XMAKE_GLOBALDIR="$work/global"
export TMPDIR="$work/tmp" XMAKE_TMPDIR="$work/tmp" XMAKE_COLORTERM=nocolor
export CUDA_VISIBLE_DEVICES='' XMAKE_STATS=false
unset NVCC_PREPEND_FLAGS
"$base/bin/pixi" --version
"$xmake" --version | sed -n '1p'
"$host" --version | sed -n '1p'
"$prefix/bin/nvcc" --version
sha256sum "$base/pixi.toml" "$base/pixi.lock"
check=${SGLANG_MXFP8_CHECK:-n}
check_source=packages/ops-sm100-attention/tests/mxfp8_gqa_check.cu
if [[ "$check" == y && ! -f "$check_source" ]]; then
    echo "The optional MXFP8 check requires $check_source." >&2
    exit 1
fi
if [[ "$offline" == y || -z ${SGLANG_CUTLASS_ARCHIVE:-} ]]; then
    SGLANG_CUTLASS_ARCHIVE=$(cached_cutlass_archive)
fi
export SGLANG_CUTLASS_ARCHIVE
"$xmake" g --network=private
"$xmake" f -y -P . -o "$work/build" -p linux -a x86_64 -m release \
    --qwen=y --cuda="$prefix" --mxfp8-gqa-check="$check"
"$xmake" build -P . -v toolchain-probe

probe="$work/build/bin/toolchain-probe"
images=$("$prefix/bin/cuobjdump" --list-elf "$probe")
printf '%s\n' "$images"
grep -Eq 'sm_100\.cubin$' <<< "$images"
runtime=$(ldd "$probe" | awk '$1 ~ /^libcudart\.so/ {print $3}')
if [[ "$(realpath -e -- "$runtime")" != "$prefix/"* ]]; then
    echo "Expected the probe to load the Pixi CUDA runtime, found $runtime" >&2
    exit 1
fi
echo "CUDA runtime: $runtime"
sha256sum "$probe"

"$xmake" build -P . -v nvrtc-probe
nvrtc_probe="$work/build/bin/nvrtc-probe"
nvrtc_links=$(ldd "$nvrtc_probe")
nvrtc=$(awk '$1 ~ /^libnvrtc\.so/ {print $3}' <<< "$nvrtc_links")
if [[ "$(realpath -e -- "$nvrtc")" != "$prefix/"* ]]; then
    echo "Expected the NVRTC probe to load Pixi NVRTC, found $nvrtc" >&2
    exit 1
fi
echo "NVRTC library: $nvrtc"
sha256sum "$nvrtc_probe" "$nvrtc"

"$xmake" build -P . -v sglang-server
"$xmake" build -P . -v sglang-generate
bin="$work/build/bin"
sha256sum "$bin/sglang-server" "$bin/runtime.json" \
    "$bin/sglang-generate" "$bin/sglang-generate.runtime.json"
"$prefix/bin/python3" -IB - "$bin/runtime.json" "$bin/sglang-generate.runtime.json" <<'PY'
import json
import sys
from hashlib import file_digest
from pathlib import Path

libraries = set()
for manifest_name in sys.argv[1:]:
    manifest = Path(manifest_name)
    for plugin in json.loads(manifest.read_text(encoding="utf-8"))["plugins"]:
        libraries.add((manifest.parent / plugin["path"]).resolve(strict=True))
for library in sorted(libraries):
    with library.open("rb") as stream:
        print(f"{file_digest(stream, 'sha256').hexdigest()}  {library}")
PY

if [[ "$check" == y ]]; then
    "$xmake" build -P . -v mxfp8-gqa-check
    sha256sum "$work/build/bin/mxfp8-gqa-check"
fi

if [[ -n "$SGLANG_GPU_INDEX" ]]; then
    if [[ ${SGLANG_GPU_PROBE:-} == nvrtc-probe ]]; then
        driver=$(awk '$1 == "libcuda.so.1" {print $3}' <<< "$nvrtc_links")
        if ! driver=$(realpath -e -- "$driver") || [[ "$driver" == "$prefix/"* ]]; then
            echo "Expected the NVRTC probe to load the CUDA driver outside Pixi." >&2
            exit 1
        fi
        echo "CUDA driver: $driver"
        sha256sum "$driver"
        probe=$nvrtc_probe
    fi
    gpu=$(nvidia-smi -i "$SGLANG_GPU_INDEX" --query-gpu=name,uuid --format=csv,noheader)
    echo "Running on physical GPU $SGLANG_GPU_INDEX: $gpu"
    CUDA_VISIBLE_DEVICES="${gpu#*, }" "$probe"
fi
