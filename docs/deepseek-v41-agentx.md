# DeepSeek-V4.1-Flash AgentX on four B200s

This runbook defines the local AgentX comparison at TP1/DP4/EP4 and 64 replay lanes. It uses the full trace and real five-token DSpark verification. [Project performance standard](performance.md#agentx-performance-standard)

## Responsibilities and sources of truth

| Part | Responsibility | Source |
| --- | --- | --- |
| Checkpoint and tokenizer | Supply weights, chat template, and tokenization for both arms and the client. | [Checkpoint evidence](research/deepseek-v41-model.md#checkpoint-and-memory) |
| Native serving composition | Build and install the model, CUDA operator, transport, scheduler, cache, tokenizer, and HTTP plugins together. | [Native build and composition](../packages/model-deepseek-v41/docs/README.md#build-and-install) |
| Reference launcher | Start the pinned vLLM engine and its consistent-hash router. | [Reference launch](../benchmarks/agentx/serve-deepseek-v41.sh#L138)<!-- prefix: "serve_refere" --> |
| Replay client | Stage the pinned corpus, run the closed-loop replay, and capture the replay manifest and raw streams. | [Corpus staging](../benchmarks/agentx/deepseek-v41.sh#L18)<!-- prefix: "fetch_deepse" --> · [Replay invocation](../benchmarks/agentx/run-agentx.sh#L104)<!-- prefix: "command=(" --> |
| Project scorer | Join finalized profiling streams to request metrics and trace blocks. Compute token rates and cache hit rates. | [Project score](../benchmarks/agentx/score.py#L311)<!-- prefix: "def score(ru" --> |

### Frozen inputs

| Input | Identity |
| --- | --- |
| Model and alias | Both arms use `/data1/shared/dongwu.chen/DeepSeek-V4.1-Flash` and the served alias `DeepSeek-V4.1-Flash`. The local config matches the base checkpoint at `314113f8a7dadb388215396ba5fbee2c610a04d6`. Use the local checkpoint directory as the replay tokenizer. [Checkpoint and tokenizer hashes](research/deepseek-v41-agentx.md#workload-and-tokenizer) |
| Reference engine | `vllm-project/vllm` at `08c86d27333cce0d8ac73c587e562394bf1ae0be`, wheel `0.34.1rc1.dev457+g08c86d273`, SHA-256 `ea8ac4b3383fca3d976c624ce957d231f2b01854990d7d08bcd929c01ad0641e`. |
| Reference router | `vllm-router==0.1.17`, Linux x86-64 ABI3 wheel, SHA-256 `85c96bea4d573a49b5a8ae4c72ee3dfe733aba26b6f1ff1256e6142f1f42694d`. |
| Reference recipe | `b200_agentx_dep` / `dep4_c66`, JSON SHA-256 `d0c188a3a612d9bcc94a45ad32481bb23b9111d2ff95036abac2ffce0725cb36`. The local launcher applies the serving overrides below. [Recipe provenance](research/deepseek-v41-agentx.md#published-point-and-local-reference) |
| Replay | `agentx-harness==1.0.14`, wheel SHA-256 `43707f5377ef8095d9afec60aab1ecc8782aa878d022e528332a0b793d56ceaf`. The [standalone Pixi lock](../benchmarks/agentx/pixi.lock) has SHA-256 `710a36ec0e441a4a482362524c811ee9db12863d9050f37a7c736f62ebfe6863`. |
| Trace | `semianalysisai/cc-traces-weka-062126` at `23f152f6f0f9399a85901b89a6458def0ef16729`. `traces.jsonl` has 1,847,151,435 bytes and SHA-256 `29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276`. Use public selector `semianalysis_cc_traces_weka_062126`. [Pinned trace](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/blob/23f152f6f0f9399a85901b89a6458def0ef16729/traces.jsonl) |

## Runtime path

AgentX sends streaming Chat Completions with `ignore_eos` and `stream_options.include_usage`. Preserve its `X-Correlation-ID` header. Both arms use DeepSeek V4.1 chat rendering with high-effort thinking by default. Return a finish choice and terminal prompt and completion counts. Return `usage.prompt_tokens_details.cached_tokens`, including zero, before `[DONE]`. [Replay and wire semantics](research/deepseek-v41-agentx.md#workload-and-tokenizer)

The reference router listens on `127.0.0.1:8000`. It uses `consistent_hash` routing to the four internal data-parallel ranks through the engine on `127.0.0.1:8100`. The engine uses the recipe’s Rust frontend, Engram embedding across DP, FP8 KV selection, and 32,768 batch-token limit. It uses 128 sequence slots per rank and sizes its KV cache automatically. The launcher selects the local checkpoint and served alias. It enables language-model-only mode, prefix caching and prompt-token details. It uses the pinned recipe’s `FULL_AND_PIECEWISE` CUDA graph mode. The verifier uses probabilistic drafting, block rejection sampling, and adaptive verification disabled. [Reference configuration](research/deepseek-v41-agentx.md#published-point-and-local-reference)

The native scheduler owns rank admission and prefix reuse. It allows up to 24 running requests and 32,768 target rows per rank. The HTTP active-request limit is 64. The native replay rewind is at most 140 hit tokens. The reference rewinds at most 128. Record the native graph policy and observed replay counts with each run. [Native launch](../benchmarks/agentx/serve-deepseek-v41.sh#L75)<!-- prefix: "serve_native" --> · [Rank admission](research/deepseek-v41-routing-cache.md#rank-selection-and-admission) · [Prefix replay analysis](research/deepseek-v41-routing-cache.md#prefix-payload-and-replay)

The client uses seed `42` and starts trajectories uniformly within 25–75% of their recorded duration. It uses `first_turn_prefix` cache busting, a 300-second trace idle cap, and a 10-second system gap cap. Primers precede ten warmup requests per lane with up to 1,800 seconds of warmup grace. Profiling admits requests for 3,600 seconds and allows 30 seconds for drain. Fan-out can exceed 64 concurrent HTTP requests. [Phase boundaries](research/deepseek-v41-agentx.md#client-command-and-phase-boundaries)

## Constraints and failure behavior

Use a fresh engine for each replay. Match all four physical GPU UUIDs in rank order. Keep topology, CPU placement, context and sampling settings in the run receipt. Use a context limit of 1,048,576 tokens on both the client and server. Measure both arms with GPU-resident prefix reuse and real K=5 verification.

The published InferenceX configuration used 66 lanes and synthetic rejection sampling with acceptance length 3.51. Its `DeepSeek-V4.1-Flash-1017` checkpoint has different shard hashes from the local base checkpoint. Use local C64 scores for this contract. [Published and local identities](research/deepseek-v41-agentx.md#published-point-and-local-reference)

A formal run requires a successful client exit, `submission_valid: true`, and a nonzero finalized cohort. Confirm that the loader selects all 393 source traces at the 1,048,576-token context limit. Check the profiling concurrency, dispatch duration, and drain period against this contract. Divide profiling errors by completed attempts. If the completed-attempt count is unavailable or zero, use profiling successes plus errors. Require a failure fraction of at most 10%. Require TTFT and ITL samples through at least 3,420 seconds from profiling start. Record errors, cancellations, and context-overflow skips. Context overflow can occur after chat rendering. Check complete request timing, terminal usage, cache reporting, and manifest joins. The strict scorer exits nonzero on a coverage failure. [Coverage validation](../benchmarks/agentx/score.py#L259)<!-- prefix: "def deepseek" -->

## Verification

### Prepare the project host

Use Bash from the repository root. Reserve four idle B200s with mutual NV18 connectivity. Check `nvidia-smi -L` and `nvidia-smi topo -m` before launch. Use the rank order and CPU sets below on the comparison host. If they change, record the new placement for both arms.

| Rank | GPU index | UUID |
| ---: | ---: | --- |
| 0 | 1 | `GPU-9a94015a-6a0d-1ae1-82db-b6736b77562e` |
| 1 | 4 | `GPU-57c04c1a-9ae4-b231-f31a-5f4367e759a8` |
| 2 | 5 | `GPU-b79a7675-b3d5-9a92-e2c5-fa4769d6d281` |
| 3 | 7 | `GPU-3c08cbc3-d8b3-c723-c086-a775f6a17f2a` |

```bash
export PATH="/data1/shared/dongwu.chen/bin:$PATH"
export CUDA_VISIBLE_DEVICES=GPU-9a94015a-6a0d-1ae1-82db-b6736b77562e,GPU-57c04c1a-9ae4-b231-f31a-5f4367e759a8,GPU-b79a7675-b3d5-9a92-e2c5-fa4769d6d281,GPU-3c08cbc3-d8b3-c723-c086-a775f6a17f2a
export AGENTX_SERVER_CPUS=0-17,48-65
export AGENTX_CLIENT_CPUS=84-95
bash benchmarks/agentx/run-agentx.sh fetch-deepseek-v41
```

The fetch command stages the pinned trace and checks its digest. Use the project host proxy to fetch inputs. The profiler uses the public selector from the staged corpus offline. A missing or mismatched trace stops the replay. The launcher acquires the host GPU leases before starting either server. Use the separate locked client environment on both arms. [Host environment](../AGENTS.md#working-on-this-server)
Both arms default to 0.92 GPU-memory utilization and size their KV caches automatically. Leave `AGENTX_GPU_MEMORY_UTILIZATION` unset for the formal comparison. The launch logs record the utilization and memory policy. [Launcher policy](../benchmarks/agentx/serve-deepseek-v41.sh#L230-L235)<!-- prefix: "memory_utili" -->

### Start the reference arm

Use the pinned environment at `/data1/shared/dongwu.chen/environments/vllm-08c86d27333c/venv`. It requires CUDA 13.2 at `/usr/local/cuda-13.2` and the project’s CUDA 13.4 compatibility libraries. Keep ports 8000 and 8100 free. Execute the launcher in one terminal. Use a new startup log for each launch and retain it with the run.

```bash
mkdir -p "$PWD/artifacts"
server_log=$(mktemp "$PWD/artifacts/vllm-deepseek-v41-startup.XXXXXX.log")
bash benchmarks/agentx/serve-hbm.sh vllm-deepseek-v41 > "$server_log" 2>&1
```

Wait for `server_ready=http://127.0.0.1:8000` in the launcher output. The launcher allows 7,200 seconds for engine `/health` and 1,800 seconds for router `/v1/models`. Both endpoints must advertise `DeepSeek-V4.1-Flash` in `/v1/models`. Check the engine’s configured context limit in the startup log. Collect `/metrics` from port 8100. Retain startup logs if a subprocess exits or readiness fails.

### Start the native arm

Build and install the native Release with standalone CUDA, native NCCL, libjpeg and libpng. Use the pinned CUTLASS archive or extracted headers and a fresh build directory. Pass `--image-codec-prefix` if the codec SDK is outside the system paths. [Native build inputs](../packages/model-deepseek-v41/docs/README.md#build-and-install)

```bash
build_dir="$PWD/build/deepseek-v41-agentx"
install_prefix="$build_dir/install"
export SGLANG_CUTLASS_ARCHIVE=/absolute/path/to/cutlass-4.9.0dev.tar.gz
bash tools/build.sh --deepseek-v41 --offline --cuda /usr/local/cuda-13.4 \
    --build-dir "$build_dir" --install-dir "$install_prefix"
```

Retain the source revision, toolchain versions, CUTLASS source identity, build output, and resolved dependencies of the installed server and plugins. Use the installed launcher and its adjacent manifest with shared command-line arguments enabled. Run the server on the same four B200 PCI devices in the same rank order as the reference. Write both launcher streams to a new startup log for each launch. [Build and install wrapper](../tools/build.sh#L64-L105)<!-- prefix: "if [[ \"$deep" --> · [Native command receipt](../benchmarks/agentx/serve-deepseek-v41.sh#L75-L90)<!-- prefix: "serve_native" -->

```bash
mkdir -p "$PWD/artifacts"
server_log=$(mktemp "$PWD/artifacts/native-deepseek-v41-startup.XXXXXX.log")
bash benchmarks/agentx/serve-deepseek-v41.sh native-deepseek-v41 17384 \
    "$install_prefix/bin/sglang-server" "$install_prefix/bin/runtime.json" > "$server_log" 2>&1
```

Append `--eager` to measure the same native build with graph replay disabled. Record which mode the command requests.

Require `/ready` to return HTTP 200. Capture `/_runtime` before replay. Check that `state` is `active` and the intended plugins are loaded. Verify the model alias and context limit in `/v1/models`. Check the following values in `/server_info`.

| Scope | Expected settings |
| --- | --- |
| Model and cache | `tensor_parallel=1`, `ep_size=4`, `mtp_steps=5`, `enable_multimodal=true`, `resident_prefix_cache=true`, `dep_prefix_rewind_rows=140` |
| Admission | `max_running_requests=64`, `dep_max_target_rows_per_rank=32768`, `dep_max_waiting_per_rank=64` |
| Rank state | Four `internal_states` entries. Each has `effective_max_running_requests_per_dp=24`. |
| Decode mode | For the graph launch, `eager=false` and `batch_cuda_graphs=true`. For `--eager`, `eager=true` and `batch_cuda_graphs=false`. |

Record the cache capacity reported by the server. Capture `/_runtime` again after drain and require the same epoch. [Native readiness](../packages/http-transport/docs/http-server.md#readiness) · [Runtime feedback](../packages/http-transport/docs/http-server.md#real-traffic-feedback) · [Native launch settings](../benchmarks/agentx/serve-deepseek-v41.sh#L75)<!-- prefix: "serve_native" -->

For the graph launch, retain the `graph ready` and per-rank `graph memory` records before replay. They report capture time, memory use and counts for target, draft and verifier graphs. Save the first replay's `graph wave` records. They show actual rows, bucket size, padding and replay counts for each rank. To trace every wave in a diagnostic run, add `--trace-batches` to the emitted server command. [Startup capture](../packages/model-deepseek-v41/src/session.cpp#L286-L321)<!-- prefix: "void Session" --> · [Wave diagnostics](../packages/model-deepseek-v41/src/session.cpp#L727-L769)<!-- prefix: "void Session" -->

The packed cache uses 256-token pages of 227,840 bytes each. From `/server_info`, retain `gpu_memory_utilization`, `dep_cache_pages_per_rank`, `dep_page_tokens`, and `dep_page_bytes`. Keep the model’s startup and full-width memory logs with the run. [Native layout and diagnostics](../packages/model-deepseek-v41/docs/README.md#runtime-path)

### Check inline image chat

Use the native Release and wait for `/ready` before sending the probe. Confirm `/model_info` reports `has_image_understanding: true`. Use `corn.jpeg` from the base checkpoint's `inference/examples/images` directory. [Pinned JPEG fixture](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/examples/images/corn.jpeg)

```bash
image=/data1/shared/dongwu.chen/DeepSeek-V4.1-Flash/inference/examples/images/corn.jpeg
mime=image/jpeg
python3 - "$image" "$mime" > deepseek-v41-image-check.json <<'PY'
import base64
import json
import sys
import urllib.request
from pathlib import Path

url = f"data:{sys.argv[2]};base64," + base64.b64encode(Path(sys.argv[1]).read_bytes()).decode()
body = {
    "model": "DeepSeek-V4.1-Flash",
    "messages": [{"role": "user", "content": [
        {"type": "text", "text": "Image: "},
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": "\nName the pictured subject in one word."},
    ]}],
    "max_tokens": 1, "temperature": 0, "return_token_ids": True,
}
http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
request = urllib.request.Request(
    "http://127.0.0.1:17384/v1/chat/completions",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json"},
)
with http.open(request, timeout=120) as response:
    result = json.load(response)
print(json.dumps(result, indent=2))
usage = result["usage"]
assert usage["prompt_tokens"] == 231 and usage["completion_tokens"] == 1
assert usage["prompt_tokens_details"]["cached_tokens"] == 0
assert result["prompt_token_ids"].count(129264) == 189
PY
```

The default chat template expects 231 prompt tokens, including 189 image tokens. Keep `deepseek-v41-image-check.json` with the launch receipt. To check PNG, use a 450 × 308 PNG file and set `mime=image/png`. The expected token counts stay the same. Restart the engine before formal replay. [Formats and cache identity](../packages/model-deepseek-v41/docs/README.md#inline-image-chat)

The 2026-12-03 installed Release probe returned 231 prompt tokens, 189 image positions, one completion token and zero cached tokens. The default template put its single generated token in `reasoning_content`. The broader image check stopped when a cached PNG repeat changed the greedy token. The request receipt is `artifacts/deepseek-v41-takeover-image-proof/live-final/requests.jsonl`, SHA-256 `9b6e2622325fd7a4f6a1074c1bd8193a2931ab47841d5c7d9e74f2aa3c893d4c`.

#### Measured image requests

The pinned vLLM B04 image run enabled vision and configured five DSpark draft steps. It captured top-20 scores on ranks 0 and 1. The scored probe disabled thinking for its one-token requests. The native `208ffe53c699` Release ran TP1/DP4/EP4 with default CUDA graphs and five configured DSpark steps. The comparison pairs the same ranks, images and cache phases. Only eight of the 18 pairs had matching replay geometry. B04 replayed 128 rows on hot hits, and native replayed 140.

The selected token matched in 14 of 18 pairs. None of the pairs passed the score thresholds of 0.5 nats peak error, 0.25 nats mean error and 12 shared alternatives. On both ranks, the carrot JPEG selected token `15684` cold and on repeat. The short corn JPEG selected `77590` on both engines. An independent PNG selected `25002` cold and `10865` on repeat in both engines. The hot-minus-cold change in log odds for `10865` against `25002` was +0.5 nats on B04 and +2.125 nats on native. After JPEG-to-PNG substitution, B04 selected `540` then `10865`. Native selected `1187` then `540`.

Both engines reported 0, 1,024, 256 and 1,024 cached tokens for the cold JPEG, its repeat, the PNG substitution and its repeat. The changed image preserved the text prefix before its span. Native also passed all 48 public Chat Completions and Responses HTTP, usage and cache-counter checks. Ten PNG repeat output-equality controls failed. These checks qualify cache accounting. Image score and repeat-output equivalence remain open.

The native comparison is `artifacts/deepseek-v41-takeover-image-proof/live-208ffe53c699/pinned-phasewise.json`, SHA-256 `8d23906fdae4652c0f36e86e0446b9c8891897d050034dc1c97cfd3fc60758e1`. The same directory contains `public-requests.jsonl`, SHA-256 `3f001c4748ba7833e08e9144b8508c95ee010bcf02856c6cb2d0df78167dca0a`. B04's `pinned-k5-combined-04/launch.json` has SHA-256 `65866a6b5323743282716008dcd5f77f4ae416a1991857eb15dda7e9e4366a69`. Its image receipt is `artifacts/deepseek-v41-takeover-image-proof/pinned-k5-image-02/requests.jsonl`, SHA-256 `ccda09eb9316370351299486d6393e4aa594bc64ed3d6cefd47b804aac8d4e6e`.

### Preflight and replay

Set `server_url` to `http://127.0.0.1:8000` for the reference or `http://127.0.0.1:17384` for native. Send a streaming probe to the selected URL before the fresh formal launch.

```bash
curl --fail-with-body --no-buffer --noproxy '*' --max-time 120 \
    "$server_url/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -H 'X-Correlation-ID: deepseek-v41-probe' \
    --data-binary '{"model":"DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":8,"ignore_eos":true,"stream":true,"stream_options":{"include_usage":true}}'
```

Check the finish choice, terminal token counts, explicit zero cached tokens, and `[DONE]`. Keep the preflight receipt. Complete cache-reuse and DSpark correctness checks before formal measurement. Restart the engine after probes. [Model proof sequence](research/deepseek-v41-model.md#proposed-build-and-proof-sequence) · [Cache acceptance cases](research/deepseek-v41-routing-cache.md#acceptance-cases)

From another terminal, apply the same client CPU placement. Set `arm` to `vllm` or `native`. Use a new output directory for each run. Set `server_log` to the absolute path of that launch’s startup log.

```bash
mkdir -p "$PWD/artifacts"
run=$(mktemp -d "$PWD/artifacts/deepseek-v41-${arm}.XXXXXX")
out="$run/replay"
AGENTX_SERVER_LOG="$server_log" bash benchmarks/agentx/run-agentx.sh deepseek-v41 \
    "$server_url" DeepSeek-V4.1-Flash "$out" &&
python3 benchmarks/agentx/score.py "$out" --chips 4 \
    --manifest "$out/dataset-manifest.json" --require-valid > "$run/score.json"
```

Keep the wrapper exit status and harness verdict. Retain the startup log and `server-memory.json`. It records the live cache capacity and rank UUIDs. Require `agentx-c64-auto-092` for the formal comparison. Inspect `score.json` for request coverage and omissions. Report P90 TTFT and ITL. [Memory receipt capture](../benchmarks/agentx/run-agentx.sh#L61-L68)<!-- prefix: "if [[ $mode " -->

If the replay remains in primers or warmup, compare the client phase timestamps with `/metrics` samples. On native, use `sglang_cpp:dep_fresh_rows_total` per rank to track fresh prefill rows. Use `vllm:request_prefill_kv_computed_tokens_count` and `vllm:generation_tokens_total` to check completed prefills and generated tokens. Retain the first-token timestamps and prefill progress with startup diagnostics. Formal scoring begins with the profiling phase. [Native prefill rows](../packages/api-protocols/src/loads.cpp#L364-L366)<!-- prefix: "emit_rank(\"m" --> · [Completion counters](../packages/api-protocols/src/loads.cpp#L402-L406)<!-- prefix: "emit(\"vllm:p" -->

### Screen native performance before the formal replay

Use the native settings above. Set `client_dir` to a frozen copy of `benchmarks/agentx` with its locked Pixi environment. The screen dispatches for 1,200 seconds.

```bash
run=$(mktemp -d "$PWD/artifacts/deepseek-v41-native-screen.XXXXXX")
out="$run/replay"
AGENTX_SERVER_LOG="$server_log" bash "$client_dir/run-agentx.sh" deepseek-v41-screen \
    "$server_url" DeepSeek-V4.1-Flash "$out" &&
python3 "$client_dir/score.py" "$out" --chips 4 \
    --manifest "$out/dataset-manifest.json" --screen > "$run/screen-score.json"
```

Keep `outputs.json`, raw streams, and the score. The diagnostic score checks coverage and reports profiling metrics. It records the harness verdict separately from project submission validity.

Start a fresh formal replay only if the screen passes coverage and is near enough to the pinned vLLM baseline to have a credible chance of passing.

### Score and retain evidence

Score profiling turns with successful transport, a finish choice, `[DONE]`, and matched request counts. Include profiling turns that finalize during drain. Use a common scoring rule across arms. Closed-loop timing can produce different finalized turns.

| Metric | Calculation |
| --- | --- |
| P90 normalized interactivity | Reciprocal of the linearly interpolated p90 of end-to-end seconds per output token. Use positive latencies and output lengths. |
| Input and output tokens/s/B200 | Divide each token sum by four times the observed span. The span begins at the first scored request start and ends at the last scored response. Include cached tokens in the input count. |
| Actual KV hit rate | Divide summed terminal cached tokens by summed terminal prompt tokens. Count each logical token once. |
| Theoretical KV hit rate | Divide summed hit blocks by total 64-token blocks on the same turns. Cross-check the harness aggregate with its own coverage. |

Retain commands, executable and dependency hashes, plugin manifest and libraries, and checkpoint, tokenizer, and corpus identities. Preserve GPU topology, clocks, other processes, CPU placement, logs, and effective engine settings. Keep phase timestamps, raw SSE, `profile_export_aiperf.json`, `profile_export.jsonl`, and `dataset-manifest.json`. Capture engine metrics before warmup and after drain. Sample `/metrics` through warmup and profiling to retain counters at the phase boundary. Keep score numerators, denominators, timing coverage, and exclusions with the verdict. Compare cache reuse on matched turns. [Scoring details](research/deepseek-v41-agentx.md#valid-scoring-and-reuse)

## Measured native context generation and prefix reuse

The C11 Release used fused FlashMLA and `--deepseek_v41_paged_index=y` on B200s `1,4,5,7` in that rank order. It ran eagerly with TP1/DP4/EP4 and five configured DSpark steps. It enabled prefix caching with 56,552 pages per rank and a 140-token rewind. The target budget was 32,768 rows per rank per wave. The probe sent one streaming `/generate` request at a time to rank 0 with temperature zero, a four-token output limit, and EOS ignored.

| Request | Prompt tokens | Cached tokens | Replayed rows | Fresh rows | Output token IDs |
| --- | ---: | ---: | ---: | ---: | --- |
| Cold prefix seed | 131,068 | 0 | 0 | 131,068 | `9575, 14, 12240, 38318` |
| Warm extension | 262,140 | 130,816 | 140 | 131,324 | `4181, 603, 671, 41273` |
| Cold full context | 1,048,572 | 0 | 0 | 1,048,572 | `80901, 101694, 347, 201` |

The cold full-context request used a separate cache salt. Its first token arrived in 53.109 seconds and the stream completed in 53.165 seconds. Terminal usage reported 1,048,572 prompt tokens and four completion tokens, for 1,048,576 tokens total. It finished at the four-token length limit. The active rank ran 31 prefill waves of 32,768 rows and one of 32,764 rows. Each of the three idle ranks participated in all 35 target waves.

The warm extension reused the seed's cache salt. Its terminal usage confirmed 130,816 cached tokens. Scheduler counters recorded 140 replay rows within that cached prefix and 131,324 fresh rows.

The three requests reported zero DSpark rounds.

The launch candidate SHA-256 is `936d4a8c03b408f4ee166b846ad433fac325194150ed5e848c80b12dc331f271`. Its `combined-11-context/source.json` has SHA-256 `c1031359faf32058236ca1da0a440e0ee1db42c03ed1000d791182ba52be70ce`. The native launch receipt and the three request bodies, SSE streams, and counter snapshots are under `artifacts/deepseek-v41-serving/receipt-15-c11/`. The wire audit is `artifacts/deepseek-v41-numerics/c11-context-ladder-audit.json`, SHA-256 `f7c1e383a27be12072743c18363c8807f102299bd8fc32a0e23d29fe70441ce0`.

These single-request text observations qualify native context generation and prefix reuse. Native C64 throughput and interactivity require the formal AgentX replay in this runbook.

### Matched text diagnostics

The official B04 K5 text probe recorded speculative rounds. It compared four text prompts against the pinned K0 non-speculative control. The selected token matched in 43 of 44 same-history positions. The top-20 score maps differed at all 44 positions. Each case stops at its first token divergence. The receipt is `artifacts/deepseek-v41-takeover-model/router-correction/pinned-k5-combined-04/comparison.json`, SHA-256 `662d101fdb0141abac595da73fc52930ce8da430977ab846a2df8a45eed756c0`.

## Measured vLLM reference baseline

The 2026-12-01 formal replay used the pinned vLLM engine and router on B200s `1,4,5,7` in that rank order. It ran TP1/DP4/EP4 with 64 lanes, 3,600 seconds of dispatch, and a 30-second drain. The client exited successfully. The strict scorer accepted all 11,120 profiling requests with zero errors, cancellations, context-overflow skips, or excluded rows. The scoring span was 3,625.836 seconds. This historical run predates the automatic memory policy.

| Metric | vLLM reference |
| --- | ---: |
| P90 normalized interactivity (output tokens/s/user) | 46.415365 |
| Input tokens/s/B200, including cached tokens | 111,318.754341 |
| Output tokens/s/B200 | 776.985228 |
| P90 time to first token (ms) | 3,548.88 |
| P90 inter-token latency (ms) | 7.223 |
| Actual KV hit rate | 96.81919% |
| Theoretical KV hit rate | 97.33903% |

The configured context limit was 1,048,576 tokens. The largest observed prompt was 853,121 tokens, and the largest prompt plus completion was 855,049 tokens. API usage covered all 11,120 scored requests.

The run evidence is under `artifacts/deepseek-v41-reference/formal-01/`. The strict scorer exited zero and reproduced `score.json` byte for byte.

| Receipt | SHA-256 |
| --- | --- |
| `score.json` and `strict-score.json` | `baf72c4f0aa870c3b7699ff8ed5827786632d9d4b4cf6d004adc7b4184973190` |
| `metrics-summary.json` | `17970a791800ec49469f507128c0cee79513bd5092ae59a04d3ccc80423103bf` |
| `replay/dataset-manifest.json` | `7f1dc2c70b2fa7759701e034a861003c6a52368cd9ba225aab7fe83de5421b62` |
| `results.sha256` | `1d225abd7de1d30c1b00661c15525f09a6290f98d383dbde62809f16014228c1` |

