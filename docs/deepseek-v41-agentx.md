# DeepSeek-V4.1-Flash AgentX on four B200s

Compare the local base checkpoint on four B200s at TP1/DP4/EP4, C64, full WEKA and real K=5 DSpark. [Project standard](performance.md#agentx-performance-standard)

## Responsibilities and sources of truth

| Part | Responsibility | Source |
| --- | --- | --- |
| Native server | Build and install the serving graph. | [Build](../packages/model-deepseek-v41/docs/README.md#build-and-install) |
| Reference | Launch pinned vLLM and router. | [Launcher](../benchmarks/agentx/serve-deepseek-v41.sh#L132)<!-- prefix: "serve_refere" --> |
| Client and scorer | Stage the corpus, replay and score finalized profiling streams. | [Stage](../benchmarks/agentx/deepseek-v41.sh#L18)<!-- prefix: "fetch_deepse" --> · [Replay](../benchmarks/agentx/run-agentx.sh#L104)<!-- prefix: "command=(" --> · [Score](../benchmarks/agentx/score.py#L311)<!-- prefix: "def score(ru" --> |

### Frozen inputs

| Input | Pin |
| --- | --- |
| Checkpoint, alias and tokenizer | `/data1/shared/dongwu.chen/DeepSeek-V4.1-Flash`, alias `DeepSeek-V4.1-Flash`, base `314113f8a7dadb388215396ba5fbee2c610a04d6`. [File hashes](research/deepseek-v41-agentx.md#workload-and-tokenizer) |
| vLLM and router | `08c86d27333cce0d8ac73c587e562394bf1ae0be`, wheel `0.34.1rc1.dev457+g08c86d273`, router `0.1.17`. [Wheel SHA-256 pins](../benchmarks/agentx/serve-deepseek-v41.sh#L101-L114)<!-- prefix: "check_refere" --> |
| Reference recipe | `b200_agentx_dep` / `dep4_c66`. [Recipe digest and overrides](research/deepseek-v41-agentx.md#published-point-and-local-reference) |
| Replay | `agentx-harness==1.0.14`, locked Pixi. [Wheel and lock digests](research/deepseek-v41-agentx.md#workload-and-tokenizer) · [Lock](../benchmarks/agentx/pixi.lock) |
| Trace | `semianalysis_cc_traces_weka_062126`, revision `23f152f6f0f9399a85901b89a6458def0ef16729`, SHA-256 `29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276`. [Pinned trace](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/blob/23f152f6f0f9399a85901b89a6458def0ef16729/traces.jsonl) |

## Runtime path

Replay streaming Chat Completions with `ignore_eos`, `stream_options.include_usage`, `X-Correlation-ID` and default high-effort thinking. Require a finish choice, terminal prompt/completion counts and explicit `usage.prompt_tokens_details.cached_tokens` before `[DONE]`. [Wire contract](research/deepseek-v41-agentx.md#workload-and-tokenizer)

Reference uses `consistent_hash`, Rust, DP Engram, FP8 KV, 32,768 batch tokens, 128 slots/rank and `FULL_AND_PIECEWISE` graphs. Use probabilistic drafting, block rejection and no adaptive verification. Native admits 24 active requests/rank and 64 HTTP requests. Rewind limits are 140 native and 128 reference. [Routing](research/deepseek-v41-routing-cache.md#rank-selection-and-admission) · [Rewind](research/deepseek-v41-routing-cache.md#prefix-payload-and-replay)

## Constraints and failure behavior

Use fresh engines, matched UUID order, CPU and sampling settings, GPU-resident prefix reuse and 1,048,576-token client and server context. Both arms auto-size KV at 0.92. Leave `AGENTX_GPU_MEMORY_UTILIZATION` unset. Historical InferenceX C66 used synthetic acceptance length 3.51 and different `1017` shards. [Launcher policy](../benchmarks/agentx/serve-deepseek-v41.sh#L224-L229)<!-- prefix: "memory_utili" --> · [Published point](research/deepseek-v41-agentx.md#published-point-and-local-reference)

Use all 393 traces. Seed 42 selects starts at 25–75% of trace duration. Keep `first_turn_prefix` busting, 300-second idle and 10-second system gap caps. Primers precede ten warmup requests/lane with 1,800 seconds of grace. Fan-out can exceed C64 HTTP concurrency. [Phase boundaries](research/deepseek-v41-agentx.md#client-command-and-phase-boundaries)

Formal coverage requires 3,600 seconds dispatch, 30 seconds drain, successful client exit, `submission_valid: true` and a nonzero finalized cohort. Require TTFT and ITL coverage through second 3,420. Profiling errors must be ≤10% of completed attempts, or of successes plus errors if completed attempts is unavailable or zero. Record cancellations and context overflow after rendering. Strict scoring fails on coverage omissions. [Coverage check](../benchmarks/agentx/score.py#L259)<!-- prefix: "def deepseek" -->

## Verification

### Numerical acceptance

Use independent mathematical references, with higher precision when available, and upstream tolerances for matching arithmetic, inputs, dtype, shape and backend. Require exact layout, copied bytes, replay, masks, causality, KV ownership, cache identity, isolation, termination and specified routing, ties and indices for identical inputs. Preserve upstream exact checks for equivalent arithmetic. Use repeated matched measurements to select the fastest validated implementation per supported case. [Operator qualification](performance.md#operator-qualification)

| Operator | Acceptance |
| --- | --- |
| Sparse prefill before quantization | FP32 reference, per-element absolute `<8e-4` or relative `<3.01/128` for normal inputs. Cosine difference `≤1e-5` in DeepSeek FlashMLA and `≤7e-6` in deployed vLLM. [DeepSeek/DeepInfer `bfba1fdf`](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/tests/test-sparse-prefill.py#L34-L43) · [vLLM `b18ed744`](https://github.com/vllm-project/FlashMLA/blob/b18ed7442d7da2fdc38eac11436e28acc04cb1e6/tests/test_flash_mla_sparse_prefill.py#L346-L351) · [vLLM pin](https://github.com/vllm-project/vllm/blob/08c86d27333cce0d8ac73c587e562394bf1ae0be/cmake/external_projects/flashmla.cmake#L21-L22) |
| Fused E4M3 | Dequantize. Normal-input absolute `<1.1e-3` or relative `<1.01/8` per element and cosine difference `≤1e-3`. [Prefill](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/tests/test-fused-norm-rope-attn-rope-cast.py#L294-L330) · [Decode](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/tests/test-fused-norm-rope-attn-rope-cast.py#L412-L436) · [Comparator](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/tests/kernelkit/compare.py#L75-L104) |
| DeepGEMM | `calc_diff <0.001` FP8×FP8, `<0.01` FP8×FP4, `<0.02` FP4×FP4. Multiply original BF16 operands before packing. Match output dtype and valid grouped rows. [Thresholds](https://github.com/vllm-project/DeepGEMM/blob/44cba7d28066182852005c59052f035ebc18e211/tests/generators.py#L69-L74) · [Dense](https://github.com/vllm-project/DeepGEMM/blob/44cba7d28066182852005c59052f035ebc18e211/tests/generators.py#L374-L398) · [Grouped](https://github.com/vllm-project/DeepGEMM/blob/44cba7d28066182852005c59052f035ebc18e211/tests/generators.py#L402-L438) · [Grouped check](https://github.com/vllm-project/DeepGEMM/blob/44cba7d28066182852005c59052f035ebc18e211/tests/test_fp8_fp4.py#L154-L165) |
| MegaMoE SM100 | Emulated `calc_diff <1e-5` aggregate, `<1e-4` max per token, `<2e-3` versus FP64. Exact outputs for exact-input cases, relaunches and graph replay. Exact receive counts. Optional same-recipe dispatch/GEMM/activation/combine comparison requires exact outputs and counts. [Checks](https://github.com/vllm-project/DeepGEMM/blob/44cba7d28066182852005c59052f035ebc18e211/tests/test_mega_moe.py#L782-L832) |

Teacher-force identical held-out histories and reuse one reference for matched candidates. Base model-level limits on matched reference variation or official quality criteria. Diagnose first greedy divergence. The four-prompt top-20 limits apply to that fixture. Pass operator and quick fixed-history checks before short performance comparisons. [Target-only fixture](lessons.md#l017--golden-generation-missed-held-out-score-failures) · [Formal gate](performance.md#agentx-performance-standard)

### Prepare the project host

From the repository root in Bash, use `nvidia-smi -L` and `nvidia-smi topo -m` to confirm idle B200s `1,4,5,7` with mutual NV18. Match and record placement changes. The launcher leases GPUs. Fetch via host proxy. Replay verifies pins offline. [Host environment](../AGENTS.md#working-on-this-server)

```bash
export PATH="/data1/shared/dongwu.chen/bin:$PATH"
export CUDA_VISIBLE_DEVICES=GPU-9a94015a-6a0d-1ae1-82db-b6736b77562e,GPU-57c04c1a-9ae4-b231-f31a-5f4367e759a8,GPU-b79a7675-b3d5-9a92-e2c5-fa4769d6d281,GPU-3c08cbc3-d8b3-c723-c086-a775f6a17f2a
export AGENTX_SERVER_CPUS=0-17,48-65 AGENTX_CLIENT_CPUS=84-95
bash benchmarks/agentx/run-agentx.sh fetch-deepseek-v41
mkdir -p "$PWD/artifacts"
```

### Start the reference arm

Use `/data1/shared/dongwu.chen/environments/vllm-08c86d27333c/venv`, CUDA `/usr/local/cuda-13.2` and host CUDA 13.4 compatibility libraries. Free ports 8000 and 8100.

```bash
server_log=$(mktemp "$PWD/artifacts/vllm-deepseek-v41-startup.XXXXXX.log")
bash benchmarks/agentx/serve-hbm.sh vllm-deepseek-v41 > "$server_log" 2>&1
```

Wait for `server_ready=http://127.0.0.1:8000`. Engine `/health` and router `/v1/models` wait 7,200 and 1,800 seconds respectively. Check both model listings and engine context. Scrape port 8100 `/metrics`.

### Start the native arm

Install a [pinned Release build](../packages/model-deepseek-v41/docs/README.md#build-and-install). Record source, toolchain, dependencies, manifest and artifact hashes. Match the vLLM GPU order.

```bash
server_log=$(mktemp "$PWD/artifacts/native-deepseek-v41-startup.XXXXXX.log")
bash benchmarks/agentx/serve-deepseek-v41.sh native-deepseek-v41 17384 \
    "$install_prefix/bin/sglang-server" "$install_prefix/bin/runtime.json" > "$server_log" 2>&1
```

Require `/ready` HTTP 200, the alias and context in `/v1/models`, and identical active `/_runtime` epoch and intended plugins before replay and after drain. [Readiness](../packages/http-transport/docs/http-server.md#readiness) · [Epoch](../packages/http-transport/docs/http-server.md#real-traffic-feedback)

| `/server_info` | Expected |
| --- | --- |
| Model | `tensor_parallel=1`, `ep_size=4`, `mtp_steps=5`, `enable_multimodal=true`, `resident_prefix_cache=true`, `dep_prefix_rewind_rows=140` |
| Admission | `max_running_requests=64`, `dep_max_target_rows_per_rank=32768`, `dep_max_waiting_per_rank=64`, four `internal_states` with `effective_max_running_requests_per_dp=24` |
| Decode | `eager=false`, `batch_cuda_graphs=true`. Append `--eager` for `eager=true`, `batch_cuda_graphs=false`. |

Retain `graph ready`, per-rank `graph memory` and first-replay `graph wave` data (time, memory, live/padded rows, buckets and counts). Use `--trace-batches` for all diagnostic waves. Record `gpu_memory_utilization`, `dep_cache_pages_per_rank`, `dep_page_tokens`, `dep_page_bytes` and startup/full-width memory including `media_root_bytes`. [Capture](../packages/model-deepseek-v41/src/session.cpp#L343-L378)<!-- prefix: "void Session" --> · [Waves](../packages/model-deepseek-v41/src/session.cpp#L784-L827)<!-- prefix: "void Session" --> · [Cache planning](../packages/model-deepseek-v41/docs/README.md#cache-planning)

### Check inline image chat

Check `/model_info.has_image_understanding`. Use the base checkpoint's 450 × 308 `corn.jpeg` or matching-size PNG (`mime=image/png`). Keep the JSON receipt. [JPEG fixture](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/examples/images/corn.jpeg) · [Image contract](../packages/model-deepseek-v41/docs/README.md#inline-image-chat)

```bash
image=/data1/shared/dongwu.chen/DeepSeek-V4.1-Flash/inference/examples/images/corn.jpeg
mime=image/jpeg
receipt=artifacts/deepseek-v41-image-check.json
jq -n --arg mime "$mime" --rawfile b64 <(base64 -w0 "$image") '
  {model:"DeepSeek-V4.1-Flash",max_tokens:1,temperature:0,return_token_ids:true,
   messages:[{role:"user",content:[{type:"text",text:"Image: "},
     {type:"image_url",image_url:{url:("data:"+$mime+";base64,"+$b64)}},
     {type:"text",text:"\nName the pictured subject in one word."}]}]}' |
  curl -fsS --noproxy '*' --max-time 120 http://127.0.0.1:17384/v1/chat/completions \
    -H 'Content-Type: application/json' --data-binary @- > "$receipt" &&
jq -e '.usage.prompt_tokens == 231 and .usage.completion_tokens == 1 and
  .usage.prompt_tokens_details.cached_tokens == 0 and
  ([.prompt_token_ids[] | select(. == 129264)] | length == 189)' "$receipt"
```

#### Measured image requests

The December 3 Release matched counts and emitted `reasoning_content`. On ranks 0–1, B04 versus native `208ffe53c699` (graph K5, thinking disabled) matched 14/18 selected tokens and 8/18 replay geometries. The top-20 diagnostic passed 0/18 at 0.5 nats peak, 0.25 nats mean and 12 shared alternatives. Both reported cache counts `0/1024/256/1024` for JPEG, repeat, PNG substitution and repeat. Native passed 48 HTTP/usage/cache checks across Chat Completions and Responses. Ten PNG-repeat equality controls failed. [Numerical policy](#numerical-acceptance)

Under `artifacts/deepseek-v41-takeover-image-proof/`, SHA-256 receipts are `live-final/requests.jsonl` `9b6e2622325fd7a4f6a1074c1bd8193a2931ab47841d5c7d9e74f2aa3c893d4c`, `live-208ffe53c699/pinned-phasewise.json` `8d23906fdae4652c0f36e86e0446b9c8891897d050034dc1c97cfd3fc60758e1`, `live-208ffe53c699/public-requests.jsonl` `3f001c4748ba7833e08e9144b8508c95ee010bcf02856c6cb2d0df78167dca0a`, `pinned-k5-combined-04/launch.json` `65866a6b5323743282716008dcd5f77f4ae416a1991857eb15dda7e9e4366a69` and `pinned-k5-image-02/requests.jsonl` `ccda09eb9316370351299486d6393e4aa594bc64ed3d6cefd47b804aac8d4e6e`.

### Preflight and replay

Set `server_url` to `http://127.0.0.1:8000` or `http://127.0.0.1:17384`. Probe streaming before formal launch.

```bash
curl --fail-with-body --no-buffer --noproxy '*' --max-time 120 \
    "$server_url/v1/chat/completions" -H 'Content-Type: application/json' \
    -H 'X-Correlation-ID: deepseek-v41-probe' \
    --data-binary '{"model":"DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":8,"ignore_eos":true,"stream":true,"stream_options":{"include_usage":true}}'
```

Keep the probe receipt with terminal fields and zero hits. Check cache and DSpark, then restart. Set `arm=vllm` or `arm=native` and `server_log` to the fresh absolute path. [Proof sequence](research/deepseek-v41-model.md#proposed-build-and-proof-sequence) · [Cache cases](research/deepseek-v41-routing-cache.md#acceptance-cases)

```bash
run=$(mktemp -d "$PWD/artifacts/deepseek-v41-${arm}.XXXXXX")
out="$run/replay"
AGENTX_SERVER_LOG="$server_log" bash benchmarks/agentx/run-agentx.sh deepseek-v41 \
    "$server_url" DeepSeek-V4.1-Flash "$out" &&
python3 benchmarks/agentx/score.py "$out" --chips 4 \
    --manifest "$out/dataset-manifest.json" --require-valid > "$run/score.json"
```

Require memory receipt policy `agentx-c64-auto-092`. For stalls, compare phase timestamps and first-token times against `sglang_cpp:dep_fresh_rows_total`, `vllm:request_prefill_kv_computed_tokens_count` and `vllm:generation_tokens_total`. [Memory capture](../benchmarks/agentx/run-agentx.sh#L61-L68)<!-- prefix: "if [[ $mode " --> · [Native prefill](../packages/api-protocols/src/loads.cpp#L364-L366)<!-- prefix: "emit_rank(\"m" --> · [Completions](../packages/api-protocols/src/loads.cpp#L402-L406)<!-- prefix: "emit(\"vllm:p" -->

### Screen native performance before the formal replay

For the native screen, reuse the full replay and score commands above with `arm=native` and both script paths under a frozen, Pixi-locked copy of `benchmarks/agentx`. Change the mode to `deepseek-v41-screen` and replace `--require-valid` with `--screen`. Keep `outputs.json`, streams and score. Require coverage and performance near the [pinned first 1,200 seconds](#current-automatic-budget-comparison) before formal replay.

### Score and retain evidence

Score successful finalized profiling streams, including drain completions, with matching usage/counts and manifest joins. Report P90 TTFT and ITL, inverse P90 end-to-end seconds/output token, input/output tokens per observed second per B200, summed cached/prompt tokens and matched hit/total 64-token blocks. Span runs from first scored request to last scored response. Input includes cached tokens. Closed-loop cohorts can differ. [Scoring](research/deepseek-v41-agentx.md#valid-scoring-and-reuse)

Retain topology, clocks, competing processes, launch settings, wrapper status, `server-memory.json`, phase logs, raw SSE, `profile_export_aiperf.json`, `profile_export.jsonl`, `dataset-manifest.json` and coverage/exclusions. Sample `/metrics` before warmup, during warmup/profiling and after drain. Compare reuse on matched turns.

## Measured native context generation and prefix reuse

C11 eager DEP4 used fused FlashMLA, `--deepseek_v41_paged_index=y`, 56,552 pages/rank and K5 with zero observed rounds. Rank 0 `/generate` probes used temperature zero and ignored EOS. Cold seed 131,068 tokens. Warm 262,140-token extension hit 130,816, replayed 140 and computed 131,324. Cold 1,048,572 plus four output reached context (TTFT 53.109 s). Receipts `artifacts/deepseek-v41-serving/receipt-15-c11/`. Audit `artifacts/deepseek-v41-numerics/c11-context-ladder-audit.json` SHA-256 `f7c1e383a27be12072743c18363c8807f102299bd8fc32a0e23d29fe70441ce0`. Candidate and `combined-11-context/source.json` SHA-256 `936d4a8c03b408f4ee166b846ad433fac325194150ed5e848c80b12dc331f271` and `c1031359faf32058236ca1da0a440e0ee1db42c03ed1000d791182ba52be70ce`.

### Matched text diagnostics

B04 K5 versus K0: 43/44 same-history tokens matched, all 44 top-20 maps differed. `artifacts/deepseek-v41-takeover-model/router-correction/pinned-k5-combined-04/comparison.json` SHA-256 `662d101fdb0141abac595da73fc52930ce8da430977ab846a2df8a45eed756c0`.

## Current automatic-budget comparison

At 0.92, vLLM formal scored 10,852 requests and reached 756.492 output tokens/s/B200, 44.704 output tokens/s/user and 95.676% KV hits. The first 1,200-second cohort reached 674.596 and 47.414 in those units. Strict score `artifacts/deepseek-v41-takeover-perf/pinned-formal-auto092-recovery-01/strict-score.json`, SHA-256 `01098c6eca2b2d83427a333dce192bc6d5f27ccd1933965d01f841ae39c32a46`.

Native `66763324` graph K5 finalized 2,287 requests with 131,953 pages/rank and 96.145% hits. Its 20-minute `diagnostic_screen` reached 409.439/26.330, 60.7%/55.5% of that first cohort. Native formal qualification remains open. Receipt `artifacts/deepseek-v41-takeover-perf/native-screen-20m/material-screen-02/score-comparison.json`, SHA-256 `72cf3693644fe4478c7f8244ad0bc732433025a0809828f74a588261294d1a5e`.

## Measured vLLM reference baseline

The historical 2026-12-01 C64 used fixed 12 GiB/rank. It scored 11,120 over 3,625.836 s with zero errors, cancellations, overflows or exclusions. Interactivity 46.415365, input/output 111,318.754341/776.985228 tokens/s/B200, P90 TTFT/ITL 3,548.88/7.223 ms, actual/theoretical hits 96.81919%/97.33903%. Largest prompt 853,121, with output 855,049. Strict score reproduced in `artifacts/deepseek-v41-reference/formal-01/`.

| Receipt | SHA-256 |
| --- | --- |
| `score.json`, `strict-score.json` | `baf72c4f0aa870c3b7699ff8ed5827786632d9d4b4cf6d004adc7b4184973190` |
| `metrics-summary.json` | `17970a791800ec49469f507128c0cee79513bd5092ae59a04d3ccc80423103bf` |
| `replay/dataset-manifest.json` | `7f1dc2c70b2fa7759701e034a861003c6a52368cd9ba225aab7fe83de5421b62` |
| `results.sha256` | `1d225abd7de1d30c1b00661c15525f09a6290f98d383dbde62809f16014228c1` |

