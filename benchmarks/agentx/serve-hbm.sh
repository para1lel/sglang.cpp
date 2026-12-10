#!/usr/bin/env bash
set -euo pipefail

case ${1:-} in
    native-deepseek-v41|vllm-deepseek-v41)
        exec bash "$(dirname -- "${BASH_SOURCE[0]}")/serve-deepseek-v41.sh" "$@"
        ;;
esac

usage() {
    printf 'Usage: bash %s native <1|2> <port> <server-bin> <runtime-manifest>\n' "$0" >&2
    printf '       bash %s vllm <1|2> <port>\n' "$0" >&2
    printf '       bash %s native-deepseek-v41 <port> <server-bin> <runtime-manifest> ' "$0" >&2
    printf '[--topology <tp4|tep4|dep4>] [--eager]\n' >&2
    printf '       bash %s vllm-deepseek-v41 [--topology <tp4|tep4|dep4> | tp4|tep4|dep4]\n' \
        "$0" >&2
    exit 2
}

if [[ $# -lt 3 || ( $2 != 1 && $2 != 2 ) || ! $3 =~ ^[1-9][0-9]{0,4}$ ]] ||
    (( $3 > 65535 )); then
    usage
fi

host=/data1/shared/dongwu.chen
checkpoint=/data0/shared/Qwen3.8-27B-FP8
tp=$2
port=$3
lanes=$((tp * 8))
visible=${CUDA_VISIBLE_DEVICES:-}
if [[ ! $visible =~ ^[^,[:space:]]+(,[^,[:space:]]+)?$ ]]; then
    printf 'Set CUDA_VISIBLE_DEVICES to the reserved GPUs in rank order.\n' >&2
    exit 2
fi
IFS=, read -r -a devices <<< "$visible"
if (( ${#devices[@]} != tp )) || [[ ${devices[0]} == "${devices[1]:-}" ]]; then
    printf 'Expected %s distinct entries in CUDA_VISIBLE_DEVICES.\n' "$tp" >&2
    exit 2
fi

check_native_manifest() {
    jq -e --arg checkpoint "$checkpoint" --arg tp "$tp" --arg lanes "$lanes" \
        --arg port "$port" '
        def model_keys:
            ["--checkpoint", "--device", "--tp", "--mtp-steps", "--mtp-k",
             "--gpu-memory-utilization", "--sampling-defaults", "--reasoning-parser",
             "--tool-call-parser"];
        def takes_value($name; $key):
            if $name == "model-qwen" then model_keys | index($key) != null
            elif $name == "serving-http" then
                (["--port", "--max-body-bytes", "--http-max-body-bytes", "--drain-timeout-s"]
                 | index($key) != null)
            else
                (["--trace-batches", "--eager", "--batch-cuda-graphs", "--enable-response-store"]
                 | index($key) == null) and ($key | startswith("--service-warm-seconds=") | not)
            end;
        def values($name):
            reduce .[] as $arg ({key: null, options: {}};
                if .key != null then .options[.key] = $arg | .key = null
                elif takes_value($name; $arg) then
                    .key = (if $arg == "--mtp-k" then "--mtp-steps" else $arg end)
                end) | .options;
        def same_number($key; $default; $expected):
            ((.[$key] // $default) | tonumber) == ($expected | tonumber);
        def compatible($name):
            if $name == "model-qwen" then
                (."--checkpoint" // $checkpoint) == $checkpoint
                and same_number("--device"; 0; 0)
                and same_number("--tp"; 1; $tp)
                and same_number("--mtp-steps"; 4; 4)
                and same_number("--gpu-memory-utilization"; 0.92; 0.92)
            elif $name == "inference-engine" then
                same_number("--max-active"; 8; $lanes)
                and same_number("--max-num-batched-tokens"; 32768; 32768)
                and same_number("--mtp-steps"; 4; 4)
                and same_number("--prefix-gqa-pages"; 0; 0)
                and same_number("--prefix-gdn-slots"; 0; 0)
            else same_number("--port"; 17384; $port)
            end;
        [.plugins[] | select(has("args")) | .name as $name
         | select(["model-qwen", "inference-engine", "serving-http"]
                  | index($name) != null)
         | .args | select(
             ($name == "inference-engine"
              and any(.[]; test("^--(prefix-cache-entries|eager)(=|$)")))
             or ($name == "model-qwen" and any(.[]; . == "--help" or . == "-h"))
             or (values($name) | compatible($name) | not))] | length == 0
    ' "$1" >/dev/null
}

case $1 in
    native)
        [[ $# == 5 && -x $4 && -f $5 ]] || usage
        server=$(realpath -- "$4")
        manifest=$5
        if [[ $manifest != /* ]]; then manifest=$PWD/$manifest; fi
        if ! check_native_manifest "$manifest"; then
            printf 'Native manifest arguments must preserve HBM-only AgentX settings.\n' >&2
            exit 2
        fi
        exec "$host/bin/pixi" run --no-config --manifest-path "$host/pixi.toml" \
            --environment default --offline --locked --no-install \
            "$server" --plugin-manifest "$manifest" --checkpoint "$checkpoint" \
            --device 0 --port "$port" --tp "$tp" --max-active "$lanes" --mtp-steps 4
        ;;
    vllm)
        [[ $# == 3 ]] || usage
        venv=$host/environments/vllm-81a8cb063e62/venv
        python=$venv/bin/python
        cuda=/usr/local/cuda-13.2
        compat=$host/software/cuda-compat-13.4/usr/local/cuda-13.4/compat
        if [[ ! -x $python ]]; then
            printf 'Provision the pinned environment with bash benchmarks/vllm/setup.sh.\n' >&2
            exit 2
        fi
        version=$("$python" -I -c 'from importlib.metadata import version; print(version("vllm"))')
        if [[ $version != 0.34.0rc1.dev787+g81a8cb063 ]]; then
            printf 'Unexpected vLLM version %s in %s.\n' "$version" "$venv" >&2
            exit 2
        fi
        kv_bytes=$(((96 + tp * 16) * 1024 * 1024 * 1024))
        attention='{"backend":"FLASHINFER","disable_flashinfer_q_quantization":true,'
        attention+='"use_trtllm_attention":true}'
        compilation='{"mode":"NONE","cudagraph_mode":"FULL_AND_PIECEWISE"}'
        speculative='{"method":"mtp","num_speculative_tokens":4}'
        exec env -i PATH="$venv/bin:$cuda/bin:/usr/bin:/bin" LANG=C.UTF-8 HOME="$HOME" \
            XDG_CACHE_HOME="${XDG_CACHE_HOME:-$host/cache/vllm-agentx}" \
            CUDA_VISIBLE_DEVICES="$visible" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_HOME="$cuda" \
            LD_LIBRARY_PATH="$compat" CC=/usr/bin/gcc CXX=/usr/bin/g++ \
            HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 VLLM_HAS_FLASHINFER_CUBIN=1 \
            VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=2 MAX_JOBS=2 \
            "$python" -I -B -m vllm.entrypoints.openai.api_server \
            --host 127.0.0.1 --port "$port" --model "$checkpoint" --served-model-name benchmark \
            --tensor-parallel-size "$tp" --dtype bfloat16 --kv-cache-dtype fp8_e4m3 \
            --mamba-cache-dtype bfloat16 --mamba-ssm-cache-dtype float32 \
            --attention-config "$attention" --compilation-config "$compilation" \
            --language-model-only --generation-config vllm --seed 0 --enable-prefix-caching \
            --enable-prompt-tokens-details --enable-chunked-prefill --max-model-len 262144 \
            --max-num-batched-tokens 32768 --max-num-seqs "$lanes" \
            --max-num-scheduled-tokens 32768 --async-scheduling \
            --kv-cache-memory-bytes "$kv_bytes" \
            --stream-interval 1 --speculative-config "$speculative"
        ;;
    *) usage ;;
esac
