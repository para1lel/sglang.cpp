#!/usr/bin/env bash
set -euo pipefail

source_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
build_dir=${1:?usage: bash build.sh BUILD_DIRECTORY}
ops_include=$(cd "$source_dir/../include" && pwd)
nvcc=${NVCC:-${CONDA_PREFIX:+$CONDA_PREFIX/bin/}nvcc}
flash_rev=b18ed7442d7da2fdc38eac11436e28acc04cb1e6
cutlass_rev=4faf1a1568cf1e4ad8ff71846a13e16f2a6a6f6b
flash_sha=d719bad2b032c70480a74e70fc6fe84628575a8a32024368eaecadfa08a2db6c
cutlass_sha=50a017597cb76ab5dfe15a2419dd445010aef731b5ff9354e8da6543de204b23
flash_license=6c73a30c14a2938abaa6afe98ebb19e6d81dac5bd4ace0cb05c61c20afa37b85
cutlass_license=7bc733829f16663593865344541c6dcc433beb6b6b555c8f86a43e9b399993cf
mkdir -p "$build_dir"
cd "$build_dir"
build_dir=$PWD
exec 9>build.lock
flock 9
stage=$(mktemp -d "$build_dir/.stage.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT

verify() {
    printf '%s  %s\n' "$1" "$2" | sha256sum --check
}

fetch() {
    local archive=$1 repo=$2 revision=$3 digest=$4 offline=$5
    if [[ ! -f $archive ]]; then
        if [[ -n $offline ]]; then
            cp "$offline" "$stage/$archive"
        else
            local url="https://codeload.github.com/$repo/tar.gz/$revision"
            curl --fail --location --silent --show-error --max-time 180 --retry 2 \
                --output "$stage/$archive" "$url"
        fi
        verify "$digest" "$stage/$archive"
        mv "$stage/$archive" "$archive"
    elif [[ -n $offline ]]; then
        verify "$digest" "$offline"
    fi
    verify "$digest" "$archive"
    tar -xzf "$archive" -C "$stage"
}

flash="$stage/FlashMLA-$flash_rev"
cutlass="$stage/cutlass-$cutlass_rev"
fetch flashmla.tar.gz vllm-project/FlashMLA "$flash_rev" "$flash_sha" \
    "${SGLANG_FLASHMLA_ARCHIVE:-}"
fetch cutlass.tar.gz NVIDIA/cutlass "$cutlass_rev" "$cutlass_sha" \
    "${SGLANG_FLASHMLA_CUTLASS_ARCHIVE:-}"
verify "$flash_license" "$flash/LICENSE"
verify "$cutlass_license" "$cutlass/LICENSE.txt"

flags=(-gencode arch=compute_100a,code=sm_100a -std=c++20 -O3
    --expt-relaxed-constexpr --expt-extended-lambda -DFLASH_MLA_IS_BUILD_ON_CUDA
    -Xcompiler=-fPIC,-fno-gnu-unique
    -I "$flash/csrc" -I "$flash/csrc/cuda_kernels"
    -I "$flash/csrc/3rdparty/kerutils/include" -I "$cutlass/include")
fused="$flash/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd"
objects=(flashmla_attention.o)
pids=()
kernels=(v41_h64_decode_nonorm v41fp4_h64_decode_nonorm v41_h64_prefill_nonorm)
cd "$stage"
sources=(flashmla/build.sh flashmla/flashmla_attention.cu
    include/sglang/ops/deepseek_v41.h include/sglang/ops/deepseek_v41_flashmla.h)
(cd "$source_dir/.." && sha256sum "${sources[@]}") > source.sha256
printf '%s  flashmla.tar.gz\n%s  cutlass.tar.gz\n' "$flash_sha" "$cutlass_sha" > vendor.sha256
for kernel in "${kernels[@]}"; do
    sha256sum "${fused#"$stage/"}/core_attn/instantiations/$kernel.cu" >> vendor.sha256
    objects+=("$kernel.o")
    "$nvcc" "${flags[@]}" -c "$fused/core_attn/instantiations/$kernel.cu" -o "$kernel.o" &
    pids+=("$!")
done
"$nvcc" "${flags[@]}" -I "$ops_include" \
    -c "$source_dir/flashmla_attention.cu" -o flashmla_attention.o &
pids+=("$!")
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
(( failed == 0 ))
(cd "$source_dir/.." && sha256sum --check "$stage/source.sha256")

ar rcsD libsglang_flashmla_attention.a "${objects[@]}"
mkdir -p licenses
cp "$flash/LICENSE" licenses/FlashMLA-MIT.txt
cp "$cutlass/LICENSE.txt" licenses/CUTLASS-BSD-3-Clause.txt
"$nvcc" --version > nvcc-version.txt
sha256sum libsglang_flashmla_attention.a source.sha256 vendor.sha256 nvcc-version.txt \
    licenses/*.txt > SHA256SUMS
mkdir -p "$build_dir/licenses"
mv licenses/*.txt "$build_dir/licenses/"
mv source.sha256 vendor.sha256 nvcc-version.txt libsglang_flashmla_attention.a "$build_dir/"
mv SHA256SUMS "$build_dir/"
