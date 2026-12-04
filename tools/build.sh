#!/bin/bash
set -euo pipefail

usage() {
    echo "Usage: bash tools/build.sh [--build-dir DIRECTORY] [--gpu INDEX] [--nvrtc]"
    echo "                           [--mxfp8-check] [--offline]"
    echo "       bash tools/build.sh --deepseek-v41 [--build-dir DIRECTORY]"
    echo "                           [--install-dir DIRECTORY] [--cuda DIRECTORY]"
    echo "                           [--nccl-prefix DIRECTORY]"
    echo "                           [--cutlass-prefix DIRECTORY] [--offline]"
    echo "                           [--image-codec-prefix DIRECTORY]"
    echo "The default gate builds sglang-server, its plugins, sglang-generate and toolchain probes."
    echo "The DeepSeek gate builds and installs with Xmake, standalone CUDA and native NCCL."
    echo "Use --build-dir to retain incremental build files for this checkout."
    echo "Use --gpu to run on the physical device listed by nvidia-smi."
    echo "Add --nvrtc to select the runtime compilation probe for the GPU run."
    echo "Use --mxfp8-check to build the package's MXFP8 GQA check."
    echo "Offline DeepSeek builds use --cutlass-prefix or SGLANG_CUTLASS_ARCHIVE."
    echo "Offline DeepSeek builds also require SGLANG_DEEPGEMM_ARCHIVE."
    echo "Offline Qwen builds use Pixi and a local CUTLASS archive."
}

output_dir=''
install_dir=''
cuda_dir=''
nccl_dir=''
cutlass_dir=''
image_codec_dir=''
deepseek=n
gpu_index=''
gpu_probe=toolchain-probe
mxfp8_check=n
offline=n
while (( $# )); do
    case "$1" in
        --deepseek-v41) deepseek=y; shift ;;
        --install-dir|--cuda|--nccl-prefix|--cutlass-prefix|--image-codec-prefix)
            [[ -n ${2:-} ]] || { usage >&2; exit 2; }
            case "$1" in
                --install-dir) install_dir=$(realpath -m -- "$2") ;;
                --cuda) cuda_dir=$(realpath -m -- "$2") ;;
                --nccl-prefix) nccl_dir=$(realpath -m -- "$2") ;;
                --cutlass-prefix) cutlass_dir=$(realpath -m -- "$2") ;;
                --image-codec-prefix) image_codec_dir=$(realpath -m -- "$2") ;;
            esac
            shift 2 ;;
        --build-dir)
            [[ -n ${2:-} ]] || { usage >&2; exit 2; }
            output_dir=$(realpath -m -- "$2")
            shift 2 ;;
        --gpu)
            [[ ${2:-} =~ ^[0-9]+$ ]] || { usage >&2; exit 2; }
            gpu_index=$2
            shift 2 ;;
        --nvrtc) gpu_probe=nvrtc-probe; shift ;;
        --mxfp8-check) mxfp8_check=y; shift ;;
        --offline) offline=y; shift ;;
        --help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done

tools=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
base=${SGLANG_HOST_ROOT:-/data1/shared/dongwu.chen}
if [[ "$deepseek" == y ]]; then
    [[ -z "$gpu_index" && "$gpu_probe" == toolchain-probe && "$mxfp8_check" == n ]] || {
        usage >&2; exit 2;
    }
    root=$(cd -- "$tools/.." && pwd -P)
    work=${output_dir:-$root/build/deepseek-v41-native}
    install_dir=${install_dir:-$work/install}
    cuda_dir=${cuda_dir:-/usr/local/cuda}
    xmake=${SGLANG_XMAKE:-}
    if [[ -z "$xmake" ]]; then
        xmake=$(command -v xmake) || xmake="$base/bin/xmake"
    fi
    [[ -x "$xmake" && -x "$cuda_dir/bin/nvcc" ]] || {
        echo "Install Xmake and standalone CUDA, or set SGLANG_XMAKE and pass --cuda." >&2
        exit 2
    }
    if [[ "$offline" == y && -z "$cutlass_dir" && ! -f ${SGLANG_CUTLASS_ARCHIVE:-} ]]; then
        echo "Offline DeepSeek builds require --cutlass-prefix or SGLANG_CUTLASS_ARCHIVE." >&2
        exit 2
    fi
    if [[ -z "$cutlass_dir" && -n ${SGLANG_CUTLASS_ARCHIVE:-} ]]; then
        SGLANG_CUTLASS_ARCHIVE=$(realpath -e -- "$SGLANG_CUTLASS_ARCHIVE")
        export SGLANG_CUTLASS_ARCHIVE
    fi
    mkdir -p -- "$work/tmp"
    if [[ "$offline" == y && ! -f ${SGLANG_DEEPGEMM_ARCHIVE:-} ]]; then
        echo "Offline DeepSeek builds require SGLANG_DEEPGEMM_ARCHIVE." >&2
        exit 2
    fi
    if [[ -n ${SGLANG_DEEPGEMM_ARCHIVE:-} ]]; then
        SGLANG_DEEPGEMM_ARCHIVE=$(realpath -e -- "$SGLANG_DEEPGEMM_ARCHIVE")
        export SGLANG_DEEPGEMM_ARCHIVE
    fi
    export XMAKE_CONFIGDIR="$work/config" XMAKE_GLOBALDIR="$work/global"
    export XMAKE_TMPDIR="$work/tmp" TMPDIR="$work/tmp" XMAKE_STATS=false
    export CUDA_VISIBLE_DEVICES=''
    unset CONDA_PREFIX NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS
    selector=(-P "$root" -F "$root/xmake.lua")
    native_flags=(--qwen=n --deepseek-v41=y --cuda="$cuda_dir")
    if [[ -n "$nccl_dir" ]]; then native_flags+=(--nccl-prefix="$nccl_dir"); fi
    if [[ -n "$cutlass_dir" ]]; then native_flags+=(--cutlass-prefix="$cutlass_dir"); fi
    if [[ -n "$image_codec_dir" ]]; then
        native_flags+=(--image-codec-prefix="$image_codec_dir")
    fi
    "$xmake" f "${selector[@]}" -y -p linux -a x86_64 -m release -o "$work/build" \
        "${native_flags[@]}"
    "$xmake" build "${selector[@]}" -y -j "${SGLANG_BUILD_JOBS:-8}" sglang-server
    "$xmake" install "${selector[@]}" -y -o "$install_dir" sglang-server
    printf 'server=%s\nmanifest=%s\n' \
        "$install_dir/bin/sglang-server" "$install_dir/bin/runtime.json"
    exit
fi
[[ -z "$install_dir$cuda_dir$nccl_dir$cutlass_dir$image_codec_dir" ]] || { usage >&2; exit 2; }
/bin/bash "$tools/toolchain-xmake.sh"
pixi_flags=(--as-is)
network=()
if [[ "$offline" == y ]]; then
    pixi_flags=(--offline --locked --no-install)
else
    proxy=${all_proxy:-${ALL_PROXY:-http://127.0.0.1:7890}}
    network=(http_proxy="${http_proxy:-${HTTP_PROXY:-$proxy}}"
             https_proxy="${https_proxy:-${HTTPS_PROXY:-$proxy}}" all_proxy="$proxy")
fi
exec /usr/bin/env -i HOME="$HOME" PATH=/usr/bin:/bin \
    TMPDIR="${TMPDIR:-/tmp}" SGLANG_BUILD_OFFLINE="$offline" "${network[@]}" \
    SGLANG_HOST_ROOT="$base" SGLANG_BUILD_DIR="$output_dir" SGLANG_GPU_INDEX="$gpu_index" \
    SGLANG_GPU_PROBE="$gpu_probe" SGLANG_MXFP8_CHECK="$mxfp8_check" \
    SGLANG_CUTLASS_ARCHIVE="${SGLANG_CUTLASS_ARCHIVE:-}" \
    "$base/bin/pixi" run --manifest-path "$base/pixi.toml" \
    --environment default "${pixi_flags[@]}" \
    /bin/bash "$tools/build-probe.sh"
