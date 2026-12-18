#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$here/deepseek-v41.sh"

usage() {
    printf 'Usage: bash %s native-deepseek-v41 [<port>] <server-bin> <runtime-manifest> ' "$0" >&2
    printf '[--topology <tp2|tep2|tp4|tep4|dep4|dep8>] [--eager] [--lmcache-disable[=BOOL]] ' >&2
    printf '[--engram-host-offload [BOOL] | --engram-host-offload=BOOL ' >&2
    printf '| --no-engram-host-offload]\n' >&2
    printf '       Engram BOOL: true|false|1|0|on|off (default on)\n' >&2
    printf '       Port defaults to 17384, also accepts --port N or --port=N.\n' >&2
    printf '       Native DEP4 uses loopback ports N through N+7; DEP8 uses N through N+11.\n' >&2
    printf '       bash %s vllm-deepseek-v41 [--topology <tp2|tep2|tp4|tep4|dep4|dep8>]\n' \
        "$0" >&2
    exit 2
}

record_command() {
    printf '%s=' "$1"
    shift
    printf '%q ' "$@"
    printf '\n'
}

configure_topology() {
    topology_extra=()
    case $1 in
        tp2)
            topology=tp2 tp_size=2 dp_size=1 ep_size=1 world_size=2
            max_active=${AGENTX_MAX_ACTIVE:-64}
            dep_max_active=${AGENTX_DEP_MAX_ACTIVE:-16}
            dep_max_waiting=${AGENTX_DEP_MAX_WAITING:-128}
            dep_max_target_rows=${AGENTX_DEP_MAX_TARGET_ROWS:-8192}
            default_devices=0,1
            default_server_cpus=0-47
            topology_extra=(--dep-mixed-prefill-cap "${AGENTX_DEP_MIXED_PREFILL_CAP:-4096}")
            ;;
        tep2)
            topology=tep2 tp_size=2 dp_size=1 ep_size=2 world_size=2
            max_active=${AGENTX_MAX_ACTIVE:-64}
            dep_max_active=${AGENTX_DEP_MAX_ACTIVE:-32}
            dep_max_waiting=${AGENTX_DEP_MAX_WAITING:-128}
            dep_max_target_rows=${AGENTX_DEP_MAX_TARGET_ROWS:-8192}
            default_devices=0,1
            default_server_cpus=0-47
            topology_extra=(--dep-mixed-prefill-cap "${AGENTX_DEP_MIXED_PREFILL_CAP:-4096}")
            ;;
        tp4)
            topology=tp4 tp_size=4 dp_size=1 ep_size=1 world_size=4
            max_active=${AGENTX_MAX_ACTIVE:-64}
            dep_max_active=${AGENTX_DEP_MAX_ACTIVE:-64}
            dep_max_waiting=${AGENTX_DEP_MAX_WAITING:-128}
            dep_max_target_rows=${AGENTX_DEP_MAX_TARGET_ROWS:-32768}
            default_devices=1,4,5,7
            default_server_cpus=0-17,48-65
            ;;
        tep4)
            topology=tep4 tp_size=4 dp_size=1 ep_size=4 world_size=4
            max_active=${AGENTX_MAX_ACTIVE:-64}
            dep_max_active=${AGENTX_DEP_MAX_ACTIVE:-64}
            dep_max_waiting=${AGENTX_DEP_MAX_WAITING:-128}
            dep_max_target_rows=${AGENTX_DEP_MAX_TARGET_ROWS:-32768}
            default_devices=1,4,5,7
            default_server_cpus=0-17,48-65
            ;;
        dep4)
            topology=dep4 tp_size=1 dp_size=4 ep_size=4 world_size=4
            max_active=${AGENTX_MAX_ACTIVE:-320}
            dep_max_active=${AGENTX_DEP_MAX_ACTIVE:-64}
            dep_max_waiting=${AGENTX_DEP_MAX_WAITING:-128}
            dep_max_target_rows=${AGENTX_DEP_MAX_TARGET_ROWS:-32768}
            default_devices=0,1,2,3
            default_server_cpus=0-31
            topology_extra=(--lmcache-dram-gb "${AGENTX_LMCACHE_DRAM_GB:-256}"
                --lmcache-io-threads "${AGENTX_LMCACHE_IO_THREADS:-8}"
                --dep-prefill-interval
                "${SGLANG_DEP_PREFILL_INTERVAL:-${AGENTX_DEP_PREFILL_INTERVAL:-0}}")
            ;;
        dep8)
            topology=dep8 tp_size=1 dp_size=8 ep_size=8 world_size=8
            max_active=${AGENTX_MAX_ACTIVE:-640}
            dep_max_active=${AGENTX_DEP_MAX_ACTIVE:-64}
            dep_max_waiting=${AGENTX_DEP_MAX_WAITING:-128}
            dep_max_target_rows=${AGENTX_DEP_MAX_TARGET_ROWS:-32768}
            default_devices=0,1,2,3,4,5,6,7
            default_server_cpus=0-31,48-79
            topology_extra=(--lmcache-dram-gb "${AGENTX_LMCACHE_DRAM_GB:-512}"
                --lmcache-io-threads "${AGENTX_LMCACHE_IO_THREADS:-8}"
                --dep-prefill-interval
                "${SGLANG_DEP_PREFILL_INTERVAL:-${AGENTX_DEP_PREFILL_INTERVAL:-0}}")
            if [[ ! ${AGENTX_ENGRAM_HOST_OFFLOAD:-} =~ ^(1|true|on)$ ]]; then
                topology_extra+=(--no-engram-host-offload)
            fi
            ;;
        *)
            printf 'Unsupported topology %s; expected tp2, tep2, tp4, tep4, dep4, or dep8.\n' \
                "$1" >&2
            exit 2
            ;;
    esac
    append_topology_overrides
}

append_topology_overrides() {
    if [[ $topology != tep2 && -n ${AGENTX_DEP_MIXED_PREFILL_CAP:-} ]]; then
        topology_extra+=(--dep-mixed-prefill-cap "$AGENTX_DEP_MIXED_PREFILL_CAP")
    fi
    if [[ -n ${AGENTX_DEP_MAX_DECODE_DEBT:-} ]]; then
        topology_extra+=(--dep-max-decode-debt "$AGENTX_DEP_MAX_DECODE_DEBT")
    fi
    if [[ -n ${AGENTX_DEP_MAX_PREFILL_HOLD:-} ]]; then
        topology_extra+=(--dep-max-prefill-hold "$AGENTX_DEP_MAX_PREFILL_HOLD")
    fi
    local prefill_interval=${SGLANG_DEP_PREFILL_INTERVAL:-${AGENTX_DEP_PREFILL_INTERVAL:-}}
    if [[ $topology != dep4 && $topology != dep8 && -n $prefill_interval ]]; then
        topology_extra+=(--dep-prefill-interval "$prefill_interval")
    fi
    local prefill_flush_cap=${SGLANG_DEP_PREFILL_FLUSH_CAP:-${AGENTX_DEP_PREFILL_FLUSH_CAP:-}}
    if [[ -n $prefill_flush_cap ]]; then
        topology_extra+=(--dep-prefill-flush-cap "$prefill_flush_cap")
    fi
    if [[ $topology != dep8 && ${AGENTX_ENGRAM_HOST_OFFLOAD:-} =~ ^(0|false|off)$ ]]; then
        topology_extra+=(--no-engram-host-offload)
    fi
    if [[ ${AGENTX_LMCACHE_DISABLE:-} =~ ^(1|true|on)$ ]]; then
        topology_extra+=(--lmcache-disable)
    fi
}

reserve_devices() {
    local requested=${CUDA_VISIBLE_DEVICES:-$default_devices} lock_dir=/tmp/gpu-coord
    local device row index uuid name lock fd
    local -a devices uuids=() indexes=()
    IFS=, read -r -a devices <<< "$requested"
    (( ${#devices[@]} == world_size )) || usage
    for device in "${devices[@]}"; do
        [[ $device =~ ^[^,[:space:]]+$ ]] || usage
    done
    for device in "${devices[@]}"; do
        row=$(nvidia-smi --id="$device" --query-gpu=index,uuid,name --format=csv,noheader)
        IFS=, read -r index uuid name <<< "$row"
        uuid=${uuid# }
        if [[ $row == *$'\n'* || $uuid != GPU-* || $name != *B200* ]]; then
            printf 'Expected one B200 for %s, found %s.\n' "$device" "$row" >&2
            exit 1
        fi
        if [[ " ${uuids[*]} " == *" $uuid "* ]]; then
            printf 'GPU %s appears more than once in rank order.\n' "$uuid" >&2
            exit 1
        fi
        uuids+=("$uuid")
        indexes+=("$index")
    done
    for uuid in "${uuids[@]}"; do
        lock=$lock_dir/$uuid.lock
        exec {fd}<"$lock"
        flock -n -x "$fd" || { printf 'GPU lease held for %s.\n' "$uuid" >&2; exit 1; }
    done
    for index in "${indexes[@]}"; do
        lock=$lock_dir/$index.lock
        if [[ -e $lock ]]; then
            exec {fd}<"$lock"
            flock -n -x "$fd" || { printf 'GPU lease held for %s.\n' "$index" >&2; exit 1; }
        fi
    done
    python3 -I "$here/check-gpu-idle.py" "${uuids[@]}"
    ordered_uuids=$(IFS=,; printf '%s' "${uuids[*]}")
    printf 'gpu_ordinals_in_rank_order=%s\ngpu_uuids_in_rank_order=%s\n' \
        "$(IFS=,; printf '%s' "${indexes[*]}")" "$ordered_uuids"
}

validate_native_manifest() {
    jq -e '
        . as $manifest
        | all(["model-deepseek-v41", "runtime-cuda", "tokenizer-codec",
               "inference-engine", "serving-http"][];
              . as $name | any($manifest.plugins[]; .name == $name and (has("args") | not)))
    ' "$1" >/dev/null
}

serve_native() {
    local port=$1 server=$2 manifest=$3 path
    shift 3
    sha256sum -- "$server" "$manifest"
    while IFS= read -r path; do
        if [[ $path != /* ]]; then path=$(dirname -- "$manifest")/$path; fi
        sha256sum -- "$path"
    done < <(jq -r '.plugins[].path' "$manifest")
    local -a memory_override=()
    if [[ -n ${AGENTX_GPU_MEMORY_UTILIZATION:-} ]]; then
        memory_override=(--gpu-memory-utilization "$memory_utilization")
    fi
    if (( dp_size > 1 )); then
        port=$((port + 1))
    fi
    local -a extra_flags=("${topology_extra[@]}")
    local arg has_lmcache_disable=0
    for arg in "${extra_flags[@]}" "$@"; do
        if [[ $arg == --lmcache-disable || $arg == --lmcache-disable=1 ||
              $arg == --lmcache-disable=true || $arg == --lmcache-disable=on ]]; then
            has_lmcache_disable=1
            break
        fi
    done
    if (( has_lmcache_disable == 1 )); then
        local -a filtered=()
        local skip_next=0
        for arg in "${extra_flags[@]}"; do
            if (( skip_next == 1 )); then
                skip_next=0
                continue
            fi
            if [[ $arg == --lmcache-dram-gb || $arg == --lmcache-io-threads ]]; then
                skip_next=1
                continue
            fi
            filtered+=("$arg")
        done
        extra_flags=("${filtered[@]}")
    fi
    local -a command=(env
        CUDA_VISIBLE_DEVICES="$ordered_uuids" CUDA_DEVICE_ORDER=PCI_BUS_ID
        "$server" --plugin-manifest "$manifest" --checkpoint "$deepseek_checkpoint"
        --device 0 --port "$port" --tp "$tp_size" --dp "$dp_size" --ep "$ep_size"
        --dep-mtp-steps 5 --max-active "$max_active" --dep-max-active "$dep_max_active"
        --dep-max-target-rows "$dep_max_target_rows" --dep-prefix-rewind 140
        --dep-max-waiting "$dep_max_waiting" "${memory_override[@]}"
        "${extra_flags[@]}" "$@")
    if (( dp_size > 1 )); then
        exec taskset --cpu-list "$server_cpus" "$deepseek_host/.pixi/envs/default/bin/python" \
            -EBsu "$here/llmd_gateway.py" --ranks "$dp_size" "$native_port" "$deepseek_host" \
            "${command[@]}"
    fi
    command=(taskset --cpu-list "$server_cpus" "${command[@]}")
    record_command server "${command[@]}"
    exec "${command[@]}"
}

wait_for_url() {
    local pid=$1 url=$2 seconds=$3 deadline=$((SECONDS + $3))
    while (( SECONDS < deadline )) && kill -0 "$pid" 2>/dev/null; do
        if curl -fsS --noproxy '*' --max-time 4 "$url" >/dev/null 2>&1; then return; fi
        sleep 5
    done
    printf 'Server failed to become ready at %s within %s seconds.\n' "$url" "$seconds" >&2
    return 1
}

check_reference_packages() {
    local environment=$1 python=$1/venv/bin/python
    "$python" -I -c 'from importlib.metadata import version
for name, expected in (("vllm", "0.34.1rc1.dev457+g08c86d273"), ("vllm-router", "0.1.17")):
    if version(name) != expected:
        raise SystemExit(f"Expected {name} {expected}, found {version(name)}")
    print(f"{name}={expected}")'
    local vllm_wheel=vllm-0.34.1rc1.dev457+g08c86d273-cp38-abi3-manylinux_2_28_x86_64.whl
    local router_wheel=vllm_router-0.1.17-cp38-abi3-manylinux_2_28_x86_64.whl
    printf '%s  %s\n' \
        ea8ac4b3383fca3d976c624ce957d231f2b01854990d7d08bcd929c01ad0641e \
        "$environment/wheels/$vllm_wheel" \
        85c96bea4d573a49b5a8ae4c72ee3dfe733aba26b6f1ff1256e6142f1f42694d \
        "$environment/wheels/$router_wheel" | sha256sum --check
}

check_reference_model() {
    curl -fsS --noproxy '*' --max-time 10 "$1/v1/models" | jq -e \
        --arg model "$deepseek_model" --argjson context "$deepseek_context" '
        any(.data[]; .id == $model and (.max_model_len == null or .max_model_len == $context))
    ' >/dev/null
}

cleanup_reference() {
    local pid
    for pid in "$router_pid" "$engine_pid"; do
        [[ -z $pid ]] || kill -TERM -- "-$pid" 2>/dev/null || true
    done
    wait || true
}

build_reference_topology_flags() {
    engine_port=8000
    use_router=0
    engram_config='{"cpu_offload":false}'
    kernel_config='{"enable_flashinfer_autotune":true,"sparse_indexer_topk_backend":"deep_select"}'
    parallel_flags=(--tensor-parallel-size "$tp_size")
    if [[ $topology == tep2 || $topology == tep4 ]]; then
        parallel_flags+=(--enable-expert-parallel --enable-ep-weight-filter)
        kernel_config='{"enable_flashinfer_autotune":true,"moe_backend":"deep_gemm_mega_moe",'
        kernel_config+='"sparse_indexer_topk_backend":"deep_select"}'
    elif (( dp_size > 1 )); then
        engine_port=8100
        use_router=1
        parallel_flags=(--enable-expert-parallel --data-parallel-size "$dp_size"
            --enable-ep-weight-filter)
        engram_config='{"cpu_offload":false,"embedding_across_dp":true}'
        kernel_config='{"enable_flashinfer_autotune":true,"moe_backend":"deep_gemm_mega_moe",'
        kernel_config+='"sparse_indexer_topk_backend":"deep_select"}'
    fi
}

serve_reference() {
    local revision=08c86d27333cce0d8ac73c587e562394bf1ae0be
    local installation=$deepseek_host/environments/vllm-${revision:0:12}
    local venv=$installation/venv cache=$deepseek_cache cuda=/usr/local/cuda-13.2
    local compat=$deepseek_host/software/cuda-compat-13.4/usr/local/cuda-13.4/compat
    local attention='{"backend":"FLASHMLA_MEGA_ATTN_DSV41","indexer_kv_dtype":"mxfp4",'
    attention+='"indexer_sparse_logits":true,"sparse_mla_prefill_workspace_factor":4}'
    local graph='{"mode":"VLLM_COMPILE","cudagraph_mode":"FULL_AND_PIECEWISE",'
    graph+='"cudagraph_capture_sizes":[6,12,18,24,30,36,48,60,72,96,120,144,192,240,288,384,480,'
    graph+='576,768,1020,1536,2046,3072,4092,6144,8190],'
    graph+='"decoder_replay_cudagraph_capture_sizes":[6,12,18,24,30,36,48,60,72,96,120,144,192,'
    graph+='240,288,384,480,576,768,1020,1536,2048,2304,2560,2816,3072,3328,3584,3840,4096]}'
    local spec='{"method":"dspark","num_speculative_tokens":5,'
    spec+='"draft_sample_method":"probabilistic","rejection_sample_method":"block",'
    spec+='"enable_adaptive_verification":false}'
    build_reference_topology_flags
    local engine_url=http://127.0.0.1:$engine_port router_url=http://127.0.0.1:8000
    if [[ ! -x $venv/bin/vllm || ( $use_router == 1 && ! -x $venv/bin/vllm-router ) ||
          ! -x $cuda/bin/nvcc ]]; then
        printf 'Expected pinned vLLM in %s and CUDA 13.2 in %s.\n' "$venv" "$cuda" >&2
        exit 2
    fi
    check_reference_packages "$installation"
    printf 'vllm_revision=%s\n' "$revision"
    local port_filter='( sport = :8000 )'
    if (( use_router == 1 )); then port_filter='( sport = :8000 or sport = :8100 )'; fi
    if [[ -n $(ss -H -ltn "$port_filter") ]]; then
        printf 'A service already listens on the required port(s).\n' >&2
        exit 1
    fi
    mkdir -p "$cache"/{home,xdg,hub,torch,triton,vllm,flashinfer,cuda,tmp}
    local -a environment=(PATH="$venv/bin:$cuda/bin:/usr/bin:/bin" LANG=C.UTF-8
        HOME="$cache/home" TMPDIR="$cache/tmp" XDG_CACHE_HOME="$cache/xdg" HF_HOME="$cache/hub"
        NO_PROXY=localhost,127.0.0.1,::1 no_proxy=localhost,127.0.0.1,::1
        HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1)
    local -a engine=(setsid taskset --cpu-list "$server_cpus" env -i "${environment[@]}"
        CUDA_VISIBLE_DEVICES="$ordered_uuids" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_HOME="$cuda"
        LD_LIBRARY_PATH="$compat" CC=/usr/bin/gcc CXX=/usr/bin/g++ VLLM_NO_USAGE_STATS=1
        VLLM_CACHE_ROOT="$cache/vllm" TORCHINDUCTOR_CACHE_DIR="$cache/torch"
        TRITON_CACHE_DIR="$cache/triton" FLASHINFER_WORKSPACE_BASE="$cache/flashinfer"
        CUDA_CACHE_PATH="$cache/cuda" VLLM_ENGINE_READY_TIMEOUT_S=7200 VLLM_USE_V2_MODEL_RUNNER=1
        VLLM_RPC_TIMEOUT=600000 VLLM_ALLREDUCE_USE_SYMM_MEM=0 VLLM_RANDOMIZE_DP_DUMMY_INPUTS=1
        NCCL_CUMEM_ENABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        VLLM_USE_RUST_FRONTEND=1
        "$venv/bin/vllm" serve "$deepseek_checkpoint" --host 127.0.0.1 --port "$engine_port"
        --served-model-name "$deepseek_model" --max-model-len "$deepseek_context"
        --tokenizer-mode deepseek_v41 "${parallel_flags[@]}"
        --kv-cache-dtype fp8 --enable-cumem-allocator
        --attention-config "$attention" --kernel-config "$kernel_config"
        --engram-config "$engram_config"
        --gpu-memory-utilization "$memory_utilization" --max-num-seqs 128
        --prefill-schedule-interval 96
        --compilation-config "$graph" --max-cudagraph-capture-size 8190
        --max-num-batched-tokens 32768 --long-prefill-token-threshold 3072
        --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41 --enable-auto-tool-choice
        --speculative-config "$spec" --language-model-only --enable-prefix-caching
        --enable-prompt-tokens-details)
    record_command engine "${engine[@]}"
    trap cleanup_reference EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    "${engine[@]}" &
    engine_pid=$!
    wait_for_url "$engine_pid" "$engine_url/health" 7200
    check_reference_model "$engine_url"
    if (( use_router == 1 )); then
        local -a router=(setsid taskset --cpu-list "$server_cpus" env -i "${environment[@]}"
            CUDA_VISIBLE_DEVICES= "$venv/bin/vllm-router" --host 127.0.0.1 --port 8000
            --policy consistent_hash --intra-node-data-parallel-size "$dp_size"
            --worker-urls "$engine_url"
            --worker-startup-timeout-secs 1800)
        record_command router "${router[@]}"
        "${router[@]}" &
        router_pid=$!
        wait_for_url "$router_pid" "$router_url/v1/models" 1800
        check_reference_model "$router_url"
        printf 'server_ready=%s\n' "$router_url"
        wait -n "$engine_pid" "$router_pid"
    else
        printf 'server_ready=%s\n' "$engine_url"
        wait "$engine_pid"
    fi
}

set_native_port() {
    [[ -z $native_port && $1 =~ ^[1-9][0-9]{0,4}$ && $1 -le 65535 ]] || usage
    native_port=$1
}

parse_native_args() {
    local engram_bool='^(true|false|1|0|on|off)$'
    native_port= server= manifest=
    native_extra=()
    if [[ ${1:-} =~ ^[0-9]+$ ]]; then
        set_native_port "$1"
        shift
    fi
    while (( $# > 0 )); do
        case $1 in
            --port) [[ $# -ge 2 ]] || usage; set_native_port "$2"; shift 2 ;;
            --port=*) set_native_port "${1#*=}"; shift ;;
            --eager|--lmcache-disable|--lmcache-disable=*|--no-engram-host-offload)
                native_extra+=("$1")
                shift
                ;;
            --lmcache-dram-gb|--lmcache-io-threads|--dep-mixed-prefill-cap|\
            --dep-max-decode-debt|--dep-max-prefill-hold|\
            --dep-prefill-interval|--dep-prefill-flush-cap)
                [[ $# -ge 2 ]] || usage
                native_extra+=("$1" "$2")
                shift 2
                ;;
            --lmcache-dram-gb=*|--lmcache-io-threads=*|--dep-mixed-prefill-cap=*|\
            --dep-max-decode-debt=*|--dep-max-prefill-hold=*|\
            --dep-prefill-interval=*|--dep-prefill-flush-cap=*)
                native_extra+=("$1")
                shift
                ;;
            --engram-host-offload|--engram-host-offload=*)
                local option=$1
                shift
                if [[ $option == *=* ]]; then
                    [[ ${option#*=} =~ $engram_bool ]] || usage
                elif [[ ${1:-} =~ $engram_bool ]]; then
                    option+="=$1"
                    shift
                fi
                native_extra+=("$option")
                ;;
            --topology) [[ $# -ge 2 ]] || usage; requested_topology=$2; shift 2 ;;
            --topology=*) requested_topology=${1#*=}; shift ;;
            -*) usage ;;
            *)
                [[ -z $server && $# -ge 2 && -f $1 && -x $1 && -f $2 ]] || usage
                server=$(realpath -- "$1")
                manifest=$(realpath -- "$2")
                shift 2
                ;;
        esac
    done
    [[ -n $server ]] || usage
    native_port=${native_port:-17384}
    if ! validate_native_manifest "$manifest"; then
        printf 'Use the generated DeepSeek runtime manifest with shared CLI arguments.\n' >&2
        exit 2
    fi
}

parse_reference_args() {
    while (( $# > 0 )); do
        case $1 in
            tp2|tep2|tp4|tep4|dep4|dep8) requested_topology=$1; shift ;;
            --topology) [[ $# -ge 2 ]] || usage; requested_topology=$2; shift 2 ;;
            --topology=*) requested_topology=${1#*=}; shift ;;
            *) usage ;;
        esac
    done
}

requested_topology=${AGENTX_DEEPSEEK_TOPOLOGY:-dep4}
mode=${1:-}
case $mode in
    native-deepseek-v41) parse_native_args "${@:2}" ;;
    vllm-deepseek-v41) parse_reference_args "${@:2}" ;;
    *) usage ;;
esac
configure_topology "$requested_topology"
if [[ $mode == native-deepseek-v41 ]] && (( dp_size > 1 )); then
    max_gateway_port=$((65535 - dp_size - 3))
    port_span=$((dp_size + 4))
    if (( native_port > max_gateway_port )); then
        printf 'Native %s requires %d consecutive ports starting at 1..%d.\n' \
            "${topology^^}" "$port_span" "$max_gateway_port" >&2
        exit 2
    fi
    bash "$here/install-llmd.sh" --check
fi
memory_utilization=${AGENTX_GPU_MEMORY_UTILIZATION:-0.92}
if [[ ! $memory_utilization =~ ^(0?\.[0-9]*[1-9][0-9]*|1(\.0+)?)$ ]]; then
    printf 'AGENTX_GPU_MEMORY_UTILIZATION must be in (0, 1].\n' >&2
    exit 2
fi
printf 'topology=%s\ntp_size=%s\ndp_size=%s\nep_size=%s\n' \
    "$topology" "$tp_size" "$dp_size" "$ep_size"
printf 'gpu_memory_utilization=%s\nkv_cache_memory_policy=automatic\n' "$memory_utilization"
server_cpus=${AGENTX_SERVER_CPUS:-$default_server_cpus}
engine_pid= router_pid=
verify_deepseek_checkpoint
printf 'checkpoint=%q\nserver_cpus=%s\n' "$(realpath -- "$deepseek_checkpoint")" "$server_cpus"
reserve_devices
case $mode in
    native-deepseek-v41) serve_native "$native_port" "$server" "$manifest" "${native_extra[@]}" ;;
    vllm-deepseek-v41) serve_reference ;;
esac
