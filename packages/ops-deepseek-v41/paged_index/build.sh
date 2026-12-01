#!/usr/bin/env bash
set -euo pipefail

source_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ops_dir=$(cd "$source_dir/.." && pwd)
build_dir=${1:?usage: bash build.sh BUILD_DIRECTORY}
nvcc=${NVCC:-${CONDA_PREFIX:?}/bin/nvcc}
gemm_rev=44cba7d28066182852005c59052f035ebc18e211
select_rev=d96d33afe1fab0d6066da49cdc91e64c2bee65ea
cutlass_rev=f3fde58372d33e9a5650ba7b80fc48b3b49d40c8
gemm_sha=1e2c9444d40e6f65f83ebeccdb9763a64825605c2e57ee0e115ac0cb87b2728a
select_sha=88b9c40522bc361417c77e22447b406dffef27e1230f495279a30734c05ef6a4
cutlass_sha=2e5890306557bd87136e1d6914e4ee42536050b9116433848175520fd15991f2
host_cache=${SGLANG_HOST_ROOT:-${CONDA_PREFIX%/.pixi/envs/*}}/cache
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
    local label=$1 repo=$2 revision=$3 digest=$4 override=$5 filename=$1-$3.tar.gz
    local archive=$build_dir/$filename managed=$host_cache/$label/$digest/$filename
    if [[ ! -f $archive ]]; then
        if [[ -n $override ]]; then
            cp "$override" "$stage/$filename"
        elif [[ -f $managed ]]; then
            cp "$managed" "$stage/$filename"
        else
            curl --fail --location --silent --show-error --max-time 180 --retry 2 \
                --output "$stage/$filename" "https://codeload.github.com/$repo/tar.gz/$revision"
        fi
        verify "$digest" "$stage/$filename"
        mv "$stage/$filename" "$archive"
    fi
    verify "$digest" "$archive"
    mkdir -p "$stage/$label"
    tar -xzf "$archive" --strip-components=1 -C "$stage/$label"
}

fetch deepgemm deepseek-ai/DeepGEMM "$gemm_rev" "$gemm_sha" "${SGLANG_DEEPGEMM_ARCHIVE:-}"
fetch deepselect vllm-project/DeepSelect "$select_rev" "$select_sha" \
    "${SGLANG_DEEPSELECT_ARCHIVE:-}"
fetch cutlass NVIDIA/cutlass "$cutlass_rev" "$cutlass_sha" "${SGLANG_DEEPGEMM_CUTLASS_ARCHIVE:-}"
verify 6c73a30c14a2938abaa6afe98ebb19e6d81dac5bd4ace0cb05c61c20afa37b85 "$stage/deepgemm/LICENSE"
verify 0cea1d13524d5fef8bf4e4ca656b48e5db4276a12b4993f84d24456d70d43ef4 "$stage/deepselect/LICENSE"
verify 80a7a18b73d41f64dd9ca881af35938f8de88b18c728703251f4c94d1299884d "$stage/cutlass/LICENSE.txt"
cmp "$stage/deepgemm/LICENSE" "$source_dir/licenses/DeepGEMM-LICENSE"
cmp "$stage/deepselect/LICENSE" "$source_dir/licenses/DeepSelect-LICENSE"
cmp "$stage/cutlass/LICENSE.txt" "$source_dir/licenses/CUTLASS-LICENSE"
patch --batch -p1 -d "$stage/deepgemm" < "$source_dir/shared-page-table.patch"
patch --batch -p1 -d "$stage/deepselect" < "$source_dir/deepselect-const-asm.patch"

sources=(paged_index/build.sh paged_index/shared-page-table.patch
    paged_index/deepselect-const-asm.patch
    paged_index/index_adapter.cu paged_index/vendor_launch.cu paged_index/deepselect_launch.cu
    include/sglang/ops/deepseek_v41.h include/sglang/ops/deepseek_v41_paged_index.h
    include/sglang/ops/detail/paged_index_launch.h)
(cd "$ops_dir" && sha256sum "${sources[@]}") > "$stage/source.sha256"
flags=(-std=c++20 -gencode arch=compute_100a,code=sm_100a -O3
    --expt-relaxed-constexpr -Xcompiler=-fPIC,-fno-gnu-unique
    -I "$ops_dir/include" -I "$stage/cutlass/include")
cd "$stage"
"$nvcc" "${flags[@]}" -I "$stage/deepgemm/deep_gemm/include" \
    -c "$source_dir/vendor_launch.cu" -o vendor_launch.o &
first=$!
"$nvcc" "${flags[@]}" -DFLASH_MLA_IS_BUILD_ON_CUDA -I "$stage/deepselect/csrc" \
    -I "$stage/deepselect/csrc/3rdparty/kerutils/include" \
    -c "$source_dir/deepselect_launch.cu" -o deepselect_launch.o &
second=$!
"$nvcc" "${flags[@]}" -c "$source_dir/index_adapter.cu" -o index_adapter.o &
third=$!
failed=0
for pid in "$first" "$second" "$third"; do wait "$pid" || failed=1; done
(( failed == 0 ))
(cd "$ops_dir" && sha256sum --check "$stage/source.sha256")
ar rcsD libsglang_paged_index.a index_adapter.o vendor_launch.o deepselect_launch.o
sha256sum libsglang_paged_index.a source.sha256 > SHA256SUMS
mv libsglang_paged_index.a source.sha256 "$build_dir/"
mv SHA256SUMS "$build_dir/"
