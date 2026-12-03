#!/usr/bin/env bash
set -euo pipefail

if [[ $# == 1 && $1 == fetch-deepseek-v41 ]]; then
    source "$(dirname -- "${BASH_SOURCE[0]}")/deepseek-v41.sh"
    fetch_deepseek_trace
    exit
fi

if [[ $# != 4 ||
      ( $1 != 1 && $1 != 2 && $1 != deepseek-v41 && $1 != deepseek-v41-screen ) ||
      $2 != http*://* || -z $3 || -z $4 ]]; then
    printf 'Usage: bash %s %s <url> <served-model> <new-output-dir>\n' \
        "$0" '<1|2|deepseek-v41|deepseek-v41-screen>' >&2
    printf '       bash %s fetch-deepseek-v41\n' "$0" >&2
    printf 'Both DeepSeek modes require AGENTX_SERVER_LOG.\n' >&2
    exit 2
fi

mode=$1
client_dir=$(realpath "$(dirname "${BASH_SOURCE[0]}")")
cache=/data1/shared/dongwu.chen/cache/agentx-256k-client
tokenizer=/data0/shared/Qwen3.8-27B-FP8
trace_sha256=e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef
trace_revision=8fecd2fc56694469f758f0afbbb6335ad3043740
trace_dataset=semianalysisai/cc-traces-weka-062126-256k
selector=semianalysis_cc_traces_weka_062126_256k
trace_source="$cache/traces.jsonl"
runner=()
replay_options=(--benchmark-duration 1800)
export_outputs=(--no-export-outputs-json)
if [[ $mode == deepseek-v41* ]]; then
    source "$client_dir/deepseek-v41.sh"
    if [[ $3 != "$deepseek_model" ]]; then
        printf 'Expected served model %s.\n' "$deepseek_model" >&2
        exit 2
    fi
    cache=$deepseek_cache
    tokenizer=$deepseek_checkpoint
    trace_dataset=$deepseek_trace_dataset
    trace_revision=$deepseek_trace_revision
    trace_sha256=$deepseek_trace_sha256
    trace_source=$deepseek_trace
    selector=semianalysis_cc_traces_weka_062126
    concurrency=64
    duration=3600
    if [[ $mode == deepseek-v41-screen ]]; then
        duration=1200
        export_outputs=(--export-outputs-json)
    fi
    replay_options=(--max-context-length "$deepseek_context" --benchmark-duration "$duration"
        --benchmark-grace-period 30)
    runner=(taskset --cpu-list "${AGENTX_CLIENT_CPUS:-84-95}")
    verify_deepseek_checkpoint
else
    concurrency=$(($1 * 8))
fi
url=${2%/}
model=$3
output=$(realpath -m -- "$4")
if [[ $mode == deepseek-v41* ]]; then
    if [[ -z ${AGENTX_SERVER_LOG:-} ]]; then
        printf 'Set AGENTX_SERVER_LOG to the current DeepSeek launch log.\n' >&2
        exit 2
    fi
    collector=$client_dir/capture-deepseek-v41-memory.py
    memory_receipt=$(python3 -B "$collector" "$AGENTX_SERVER_LOG" "$url")
fi

work_dir="$cache/replay"
local_dataset="$work_dir/$trace_dataset"
if [[ $trace_source != "$local_dataset/traces.jsonl" ]]; then
    mkdir -p "$local_dataset"
    ln -sfn "$trace_source" "$local_dataset/traces.jsonl"
fi
if ! printf '%s  %s\n' "$trace_sha256" "$local_dataset/traces.jsonl" |
        sha256sum --check --status; then
    printf 'Missing or invalid pinned trace at %s.\n' "$local_dataset/traces.jsonl" >&2
    exit 1
fi

export PIXI_HOME="$cache/pixi-home" PIXI_CACHE_DIR="$cache/pixi"
export RATTLER_CACHE_DIR="$cache/rattler" UV_CACHE_DIR="$cache/uv"
export XDG_CACHE_HOME="$cache/xdg" HF_HOME="$cache/huggingface"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
tokenizer_digest=$(sha256sum "$tokenizer/tokenizer.json")
mmap_dir="$cache/mmap/$trace_sha256/${tokenizer_digest%% *}"
if [[ $mode == deepseek-v41* ]]; then
    if ! printf '%s  %s\n' "$deepseek_client_lock" "$client_dir/pixi.lock" |
            sha256sum --check --status; then
        printf 'Expected the pinned AgentX client lock at %s/pixi.lock.\n' "$client_dir" >&2
        exit 1
    fi
    mmap_dir+="/$deepseek_client_lock"
fi
export AIPERF_DATASET_MMAP_CACHE_DIR="$mmap_dir"
export CUDA_VISIBLE_DEVICES='' NO_PROXY='*' no_proxy='*'

mkdir -p -- "$(dirname -- "$output")"
mkdir -- "$output"
if [[ $mode == deepseek-v41* ]]; then
    printf '%s\n' "$memory_receipt" > "$output/server-memory.json"
fi
command=(
    "${runner[@]}" pixi run --no-config --locked --manifest-path "$client_dir/pixi.toml"
    agentx profile --scenario agentx
    --endpoint-type chat --url "$url" --model "$model"
    --tokenizer "$tokenizer" --public-dataset "$selector"
    "${replay_options[@]}" --concurrency "$concurrency"
    --use-server-token-count --export-level raw "${export_outputs[@]}"
    --ui none --output-artifact-dir "$output"
)
{
    printf 'trace_dataset=%s\ntrace_revision=%s\ntrace_sha256=%s\n' \
        "$trace_dataset" "$trace_revision" "$trace_sha256"
    if [[ $mode == deepseek-v41* ]]; then
        printf 'replay_mode=%s\n' "$mode"
        printf 'resolved_checkpoint=%q\n' "$(realpath -- "$tokenizer")"
        printf 'agentx_harness=%s\nagentx_wheel_sha256=%s\n' \
            "$deepseek_client_version" "$deepseek_client_wheel"
        sha256sum "$tokenizer/config.json" "$client_dir/score.py" "$client_dir/run-agentx.sh"
        sha256sum "$client_dir/capture-deepseek-v41-memory.py" "$output/server-memory.json"
        printf 'mmap_dir=%q\n' "$mmap_dir"
        printf '%s\n' 'HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1'
    fi
    sha256sum "$client_dir/pixi.lock" "$tokenizer/tokenizer.json" \
        "$tokenizer/tokenizer_config.json" "$tokenizer/chat_template.jinja"
    printf 'cwd=%q\ncommand=' "$work_dir"
    printf '%q ' "${command[@]}"
    printf '\n'
} > "$output/client-invocation.txt"

cd "$work_dir"
printf 'client_start_utc=%s\n' "$(date -u +%FT%TZ)" > "$output/client-status.txt"
set +e
"${command[@]}" 2>&1 | tee "$output/client-console.log"
status=("${PIPESTATUS[@]}")
set -e
printf 'client_end_utc=%s\nclient_exit_code=%s\ntee_exit_code=%s\n' \
    "$(date -u +%FT%TZ)" "${status[0]}" "${status[1]}" >> "$output/client-status.txt"
mmap_event='(?:Populated mmap cache entry [^ ]+/|'
mmap_event+='Memory-mapped dataset cache HIT(?: under lock)? \(key=)'
mapfile -t cache_keys < <(
    rg --no-filename --only-matching --replace '$1' "${mmap_event}([0-9a-f]{32})" \
        "$output/client-console.log" "$output/logs" 2>/dev/null | sort -u
)
manifest_captured=false
if (( ${#cache_keys[@]} == 1 )) && [[ -f "$mmap_dir/${cache_keys[0]}/manifest.json" ]]; then
    cp -- "$mmap_dir/${cache_keys[0]}/manifest.json" "$output/dataset-manifest.json"
    printf 'dataset_mmap_key=%s\n' "${cache_keys[0]}" >> "$output/client-status.txt"
    manifest_captured=true
fi
if (( status[0] != 0 )); then
    exit "${status[0]}"
fi
if [[ $mode == deepseek-v41* && $manifest_captured == false ]]; then
    printf 'Expected one replay mmap key and its manifest, found %d key(s).\n' \
        "${#cache_keys[@]}" >&2
    exit 1
fi
exit "${status[1]}"
