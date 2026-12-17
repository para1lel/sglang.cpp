deepseek_host=${SGLANG_HOST_ROOT:-/data1/shared/dongwu.chen}
deepseek_cache=$deepseek_host/cache/vllm-08c86d27333c
deepseek_checkpoint=$deepseek_host/DeepSeek-V4.1-Flash
deepseek_model=DeepSeek-V4.1-Flash
deepseek_context=1048576
deepseek_trace_dataset=semianalysisai/cc-traces-weka-062126
deepseek_trace_revision=23f152f6f0f9399a85901b89a6458def0ef16729
deepseek_trace_sha256=29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276
deepseek_trace=$deepseek_cache/replay/$deepseek_trace_dataset/traces.jsonl
deepseek_client_version=1.0.14
deepseek_client_lock=710a36ec0e441a4a482362524c811ee9db12863d9050f37a7c736f62ebfe6863
deepseek_client_wheel=43707f5377ef8095d9afec60aab1ecc8782aa878d022e528332a0b793d56ceaf

verify_deepseek_trace() {
    printf '%s  %s\n' "$deepseek_trace_sha256" "$1" | sha256sum --check
}

fetch_deepseek_trace() (
    if [[ -f $deepseek_trace ]]; then
        verify_deepseek_trace "$deepseek_trace"
        exit
    fi
    mkdir -p -- "$(dirname -- "$deepseek_trace")"
    temp_trace=$(mktemp -- "${deepseek_trace}.XXXXXXXX")
    trap 'rm -f -- "$temp_trace"' EXIT
    url="https://huggingface.co/datasets/$deepseek_trace_dataset/resolve/$deepseek_trace_revision"
    curl --fail --location --silent --show-error --retry 3 \
        --proxy "${HTTPS_PROXY:-http://127.0.0.1:12233}" "$url/traces.jsonl" -o "$temp_trace"
    verify_deepseek_trace "$temp_trace"
    mv -T -- "$temp_trace" "$deepseek_trace"
)

verify_deepseek_checkpoint() (
    cd -- "$deepseek_checkpoint"
    sha256sum --check <<'SUMS'
8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879  config.json
c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b  tokenizer.json
6ac8c8dc065ed118161d02dd532749ae3f52c243deac27872134fae2f50d8547  tokenizer_config.json
d959d804d5101b79a49b6ff1bf3c54cd5affa9a5a78c503d925f3090040b31c3  chat_template.jinja
SUMS
)
