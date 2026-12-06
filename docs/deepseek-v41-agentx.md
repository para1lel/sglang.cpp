# DeepSeek-V4.1-Flash AgentX on four B200s

Local base checkpoint, four B200s, TP1/DP4/EP4, C64, full WEKA, real K5 DSpark. [Project standard](performance.md#agentx-performance-standard)

## Responsibilities and sources of truth

| Part | Responsibility | Source |
| --- | --- | --- |
| Native server | Build and serve. | [Build](../packages/model-deepseek-v41/docs/README.md#build-and-install) |
| Reference | Serve pinned vLLM/router. | [Launcher](../benchmarks/agentx/serve-deepseek-v41.sh#L132)<!-- prefix: "serve_refere" --> |
| Client | Stage, replay and score. | [Stage](../benchmarks/agentx/deepseek-v41.sh#L18)<!-- prefix: "fetch_deepse" --> · [Replay](../benchmarks/agentx/run-agentx.sh#L104)<!-- prefix: "command=(" --> · [Score](../benchmarks/agentx/score.py#L311)<!-- prefix: "def score(ru" --> |

### Frozen inputs

| Input | Pin |
| --- | --- |
| Checkpoint, alias and tokenizer | `/data1/shared/dongwu.chen/DeepSeek-V4.1-Flash`, alias `DeepSeek-V4.1-Flash`, base `314113f8a7dadb388215396ba5fbee2c610a04d6`. [File hashes](research/deepseek-v41-agentx.md#workload-and-tokenizer) |
| vLLM and router | `08c86d27333cce0d8ac73c587e562394bf1ae0be`, wheel `0.34.1rc1.dev457+g08c86d273`, router `0.1.17`. [Wheel SHA-256 pins](../benchmarks/agentx/serve-deepseek-v41.sh#L101-L114)<!-- prefix: "check_refere" --> |
| Reference recipe | `b200_agentx_dep` / `dep4_c66`. [Recipe digest and overrides](research/deepseek-v41-agentx.md#published-point-and-local-reference) |
| Replay | `agentx-harness==1.0.14`, locked Pixi. [Wheel and lock digests](research/deepseek-v41-agentx.md#workload-and-tokenizer) · [Lock](../benchmarks/agentx/pixi.lock) |
| Trace | `semianalysis_cc_traces_weka_062126`, revision `23f152f6f0f9399a85901b89a6458def0ef16729`, SHA-256 `29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276`. [Pinned trace](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/blob/23f152f6f0f9399a85901b89a6458def0ef16729/traces.jsonl) |

## Runtime path

Stream Chat Completions with `ignore_eos`, `stream_options.include_usage`, `X-Correlation-ID` and default high-effort thinking. Before `[DONE]`, require finish choice, prompt/completion counts and explicit `usage.prompt_tokens_details.cached_tokens`. [Wire contract](research/deepseek-v41-agentx.md#workload-and-tokenizer)

Reference uses Rust `consistent_hash`, DP Engram, FP8 KV, 32,768 batch tokens, 128 slots/rank and `FULL_AND_PIECEWISE`. Use probabilistic drafting and block rejection with adaptive verification disabled. Native admits 24 active/rank and 64 HTTP. Rewind is 140 native and 128 reference. [Routing](research/deepseek-v41-routing-cache.md#rank-selection-and-admission), [Rewind](research/deepseek-v41-routing-cache.md#prefix-payload-and-replay)

## Constraints and failure behavior

Match GPU UUID order, CPUs and sampling. Start fresh engines with resident prefixes and 1,048,576-token client/server context. Both auto-size KV at 0.92. Leave `AGENTX_GPU_MEMORY_UTILIZATION` unset. Published InferenceX C66 used synthetic acceptance 3.51 and different `1017` shards. [Policy](../benchmarks/agentx/serve-deepseek-v41.sh#L224-L229)<!-- prefix: "memory_utili" -->, [Published point](research/deepseek-v41-agentx.md#published-point-and-local-reference)

All 393 traces, seed 42, starts at 25–75%. Keep `first_turn_prefix` busting, idle/system gaps capped at 300s/10s, primers and ten warmups/lane with 1,800s grace. Fan-out can exceed C64. [Phases](research/deepseek-v41-agentx.md#client-command-and-phase-boundaries)

Formal coverage requires 3,600s dispatch, 30s drain, successful exit, `submission_valid: true`, finalized requests and TTFT/ITL through 3,420s. Error cap is 10% of completed attempts, or successes plus errors if attempts are zero or absent. Record cancellations and context overflows. [Strict coverage](../benchmarks/agentx/score.py#L259)<!-- prefix: "def deepseek" -->

## Verification

### Numerical acceptance

Use independent higher-precision references and upstream tolerances for matched arithmetic, inputs and backend. Preserve upstream exact checks for layout, replay, causality, KV ownership, routing, ties and indices. Use matched measurements after acceptance. [Operator qualification](performance.md#operator-qualification)

| Operator | Acceptance |
| --- | --- |
| Sparse prefill before quantization | FP32 reference, per-element absolute `<8e-4` or relative `<3.01/128` for normal inputs. Cosine difference `≤1e-5` in DeepSeek FlashMLA and `≤7e-6` in deployed vLLM. [DeepSeek/DeepInfer `bfba1fdf`](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/tests/test-sparse-prefill.py#L34-L43) · [vLLM `b18ed744`](https://github.com/vllm-project/FlashMLA/blob/b18ed7442d7da2fdc38eac11436e28acc04cb1e6/tests/test_flash_mla_sparse_prefill.py#L346-L351) · [vLLM pin](https://github.com/vllm-project/vllm/blob/08c86d27333cce0d8ac73c587e562394bf1ae0be/cmake/external_projects/flashmla.cmake#L21-L22) |
| Fused E4M3 | Dequantize. Normal-input absolute `<1.1e-3` or relative `<1.01/8` per element and cosine difference `≤1e-3`. [Prefill](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/tests/test-fused-norm-rope-attn-rope-cast.py#L294-L330) · [Decode](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/tests/test-fused-norm-rope-attn-rope-cast.py#L412-L436) · [Comparator](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/tests/kernelkit/compare.py#L75-L104) |
| DeepGEMM | `calc_diff <0.001` FP8×FP8, `<0.01` FP8×FP4, `<0.02` FP4×FP4. Multiply original BF16 operands before packing. Match output dtype and valid grouped rows. [Thresholds](https://github.com/vllm-project/DeepGEMM/blob/44cba7d28066182852005c59052f035ebc18e211/tests/generators.py#L69-L74) · [Dense](https://github.com/vllm-project/DeepGEMM/blob/44cba7d28066182852005c59052f035ebc18e211/tests/generators.py#L374-L398) · [Grouped](https://github.com/vllm-project/DeepGEMM/blob/44cba7d28066182852005c59052f035ebc18e211/tests/generators.py#L402-L438) · [Grouped check](https://github.com/vllm-project/DeepGEMM/blob/44cba7d28066182852005c59052f035ebc18e211/tests/test_fp8_fp4.py#L154-L165) |
| MegaMoE SM100 | Emulated `calc_diff <1e-5` aggregate, `<1e-4` max per token, `<2e-3` versus FP64. Exact outputs for exact-input cases, relaunches and graph replay. Exact receive counts. Optional same-recipe dispatch/GEMM/activation/combine comparison requires exact outputs and counts. [Checks](https://github.com/vllm-project/DeepGEMM/blob/44cba7d28066182852005c59052f035ebc18e211/tests/test_mega_moe.py#L782-L832) |

Teacher-force identical held-out histories. Apply matched reference variation or official quality criteria and diagnose first greedy divergence. Pass fixed-history and operator checks before screening. [Top-20 fixture](lessons.md#l017--golden-generation-missed-held-out-score-failures) · [Formal gate](performance.md#agentx-performance-standard)

### Prepare the project host

Confirm idle B200s `1,4,5,7`, mutual NV18 (`nvidia-smi -L`, `nvidia-smi topo -m`). Record placement changes. Launcher leases GPUs. Fetch via host proxy, replay offline. [Host](../AGENTS.md#working-on-this-server)

```bash
export PATH="/data1/shared/dongwu.chen/bin:$PATH"
export CUDA_VISIBLE_DEVICES=GPU-9a94015a-6a0d-1ae1-82db-b6736b77562e,GPU-57c04c1a-9ae4-b231-f31a-5f4367e759a8,GPU-b79a7675-b3d5-9a92-e2c5-fa4769d6d281,GPU-3c08cbc3-d8b3-c723-c086-a775f6a17f2a
export AGENTX_SERVER_CPUS=0-17,48-65 AGENTX_CLIENT_CPUS=84-95
bash benchmarks/agentx/run-agentx.sh fetch-deepseek-v41
mkdir -p "$PWD/artifacts"
```

### Start the reference arm

Use `/data1/shared/dongwu.chen/environments/vllm-08c86d27333c/venv`, `/usr/local/cuda-13.2` and host CUDA 13.4 compatibility libraries. Free ports 8000 and 8100.

```bash
server_log=$(mktemp "$PWD/artifacts/vllm-deepseek-v41-startup.XXXXXX.log")
bash benchmarks/agentx/serve-hbm.sh vllm-deepseek-v41 > "$server_log" 2>&1
```

Wait for `server_ready=http://127.0.0.1:8000`. Engine `/health` and router `/v1/models` timeouts are 7,200s/1,800s. Check model listings and engine context, scrape `8100/metrics`.

### Start the native arm

Install [pinned Release](../packages/model-deepseek-v41/docs/README.md#build-and-install). Record source, toolchain, dependencies, manifest and binary hashes. Match vLLM GPU order.

```bash
server_log=$(mktemp "$PWD/artifacts/native-deepseek-v41-startup.XXXXXX.log")
bash benchmarks/agentx/serve-deepseek-v41.sh native-deepseek-v41 17384 \
    "$install_prefix/bin/sglang-server" "$install_prefix/bin/runtime.json" > "$server_log" 2>&1
```

Require `/ready` 200 and correct `/v1/models` alias/context. Check `/_runtime` epoch and plugins before replay and after drain. [Readiness](../packages/http-transport/docs/http-server.md#readiness) · [Epoch](../packages/http-transport/docs/http-server.md#real-traffic-feedback)

| `/server_info` | Expected |
| --- | --- |
| Model | `tensor_parallel=1`, `ep_size=4`, `mtp_steps=5`, `enable_multimodal=true`, `resident_prefix_cache=true`, `dep_prefix_rewind_rows=140` |
| Admission | `max_running_requests=64`, `dep_max_target_rows_per_rank=32768`, `dep_max_waiting_per_rank=64`, four `internal_states` with `effective_max_running_requests_per_dp=24` |
| Decode | `eager=false`, `batch_cuda_graphs=true`. Append `--eager` for `eager=true`, `batch_cuda_graphs=false`. |

Keep `graph ready`, rank `graph memory` and first `graph wave` with time, memory, rows, buckets and counts. `--trace-batches` covers all waves. Record KV utilization, page capacity/size and startup/full-width `media_root_bytes`. [Capture](../packages/model-deepseek-v41/src/session.cpp#L343-L378)<!-- prefix: "void Session" -->, [Waves](../packages/model-deepseek-v41/src/session.cpp#L786-L829)<!-- prefix: "void Session" -->, [Cache planning](../packages/model-deepseek-v41/docs/README.md#cache-planning)

### Check inline image chat

Check `/model_info.has_image_understanding`. Probe 450 × 308 `corn.jpeg` or matching PNG (`mime=image/png`). Retain JSON. [Fixture](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/examples/images/corn.jpeg) · [Image contract](../packages/model-deepseek-v41/docs/README.md#inline-image-chat)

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

December 3 Release matched counts and emitted `reasoning_content`. B04 versus `208ffe53c699` (ranks 0–1, graph K5, thinking disabled) matched 14/18 selected tokens and 8/18 replay geometries. Top-20 passed 0/18 at 0.5 peak/0.25 mean nats and 12 shared alternatives. JPEG, repeat, PNG substitution and repeat matched cache counts `0/1024/256/1024`. Native passed 48 chat/Responses HTTP/usage/cache checks and failed ten PNG-repeat equality controls. [Numerical policy](#numerical-acceptance)

Under `artifacts/deepseek-v41-takeover-image-proof/`, SHA-256 receipts are `live-final/requests.jsonl` `9b6e2622325fd7a4f6a1074c1bd8193a2931ab47841d5c7d9e74f2aa3c893d4c`, `live-208ffe53c699/pinned-phasewise.json` `8d23906fdae4652c0f36e86e0446b9c8891897d050034dc1c97cfd3fc60758e1`, `live-208ffe53c699/public-requests.jsonl` `3f001c4748ba7833e08e9144b8508c95ee010bcf02856c6cb2d0df78167dca0a`, `pinned-k5-combined-04/launch.json` `65866a6b5323743282716008dcd5f77f4ae416a1991857eb15dda7e9e4366a69` and `pinned-k5-image-02/requests.jsonl` `ccda09eb9316370351299486d6393e4aa594bc64ed3d6cefd47b804aac8d4e6e`.

### Preflight and replay

Probe streaming at `server_url=http://127.0.0.1:8000` or `http://127.0.0.1:17384`.

```bash
curl --fail-with-body --no-buffer --noproxy '*' --max-time 120 \
    "$server_url/v1/chat/completions" -H 'Content-Type: application/json' \
    -H 'X-Correlation-ID: deepseek-v41-probe' \
    --data-binary '{"model":"DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":8,"ignore_eos":true,"stream":true,"stream_options":{"include_usage":true}}'
```

Retain zero-hit receipt. Check cache/DSpark and restart. Set `arm=vllm` or `arm=native` and absolute `server_log`. [Proof sequence](research/deepseek-v41-model.md#proposed-build-and-proof-sequence), [Cache cases](research/deepseek-v41-routing-cache.md#acceptance-cases)

```bash
run=$(mktemp -d "$PWD/artifacts/deepseek-v41-${arm}.XXXXXX")
out="$run/replay"
AGENTX_SERVER_LOG="$server_log" bash benchmarks/agentx/run-agentx.sh deepseek-v41 \
    "$server_url" DeepSeek-V4.1-Flash "$out" &&
python3 benchmarks/agentx/score.py "$out" --chips 4 \
    --manifest "$out/dataset-manifest.json" --require-valid > "$run/score.json"
```

Require `agentx-c64-auto-092` memory receipt. For stalls, join phase and first-token times to fresh rows, computed prefill tokens and generation tokens. [Memory](../benchmarks/agentx/run-agentx.sh#L61-L68)<!-- prefix: "if [[ $mode " -->, [Prefill](../packages/api-protocols/src/loads.cpp#L364-L366)<!-- prefix: "emit_rank(\"m" -->, [Generation](../packages/api-protocols/src/loads.cpp#L402-L406)<!-- prefix: "emit(\"vllm:p" -->

### Screen native performance before the formal replay

For screens, substitute `deepseek-v41-screen` and scorer `--screen` for `deepseek-v41` and `--require-valid`. Keep `outputs.json`, streams and coverage. [Comparison](#current-automatic-budget-comparison)

### Score and retain evidence

Join finalized profiling successes to usage and traces. Divide input (including hits) and output by chips and first scored start to last response. Report P90 TTFT/ITL, inverse P90 latency/token, hit/prompt tokens and matched/total 64-token blocks. Closed-loop cohorts can differ. [Scoring](research/deepseek-v41-agentx.md#valid-scoring-and-reuse)

Keep launch settings, topology, clocks, competing processes, exit status, `server-memory.json`, phase logs, SSE, `profile_export_aiperf.json`, `profile_export.jsonl`, manifest, coverage and exclusions. Sample `/metrics` before/during warmup, during profiling and after drain. Compare matched-turn reuse.

## Measured native context generation and prefix reuse

Eager C11 used fused FlashMLA, paged index and 56,552 pages/rank. Extension 262,140 from seed 131,068 hit 130,816, replayed 140 and computed 131,324. Cold 1,048,572 + 4 TTFT was 53.109s. Audit, candidate and source SHA-256: `f7c1e383a27be12072743c18363c8807f102299bd8fc32a0e23d29fe70441ce0`, `936d4a8c03b408f4ee166b846ad433fac325194150ed5e848c80b12dc331f271`, `c1031359faf32058236ca1da0a440e0ee1db42c03ed1000d791182ba52be70ce`.

Cold graph K5 DEP4 C11 (1,048,572 + 4, rank 0) hit zero cached tokens and matched eager IDs `[80901, 101694, 347, 201]`. TTFT 48.584s, 35 target waves, 4,095 retained pages. Build `prefix.long` IDs. Stream `/generate` with rank 0, fresh salt, temperature zero, `ignore_eos` and four new tokens. `receipt.json` SHA-256 `1eec3eb6cd48a06d2910121105e1a55e6e1aab504c2366b37228828fce2340a9`. [Fixture](../packages/model-deepseek-v41/tests/production_fixtures.json#L67-L71)<!-- prefix: "\"long\": {" --> · [Construction](../packages/model-deepseek-v41/tests/production_oracle.py#L58-L73)<!-- prefix: "def fixtures" -->

### Matched text diagnostics

B04 K5 versus K0: 43/44 same-history tokens matched, all 44 top-20 maps differed. `artifacts/deepseek-v41-takeover-model/router-correction/pinned-k5-combined-04/comparison.json` SHA-256 `662d101fdb0141abac595da73fc52930ce8da430977ab846a2df8a45eed756c0`.

## Current automatic-budget comparison

Formal pinned vLLM hour (auto 0.92): 10,852 finalized, 756.492 output tok/s/B200, 44.704 tok/s/user, 95.676% KV hits. Strict score SHA-256 `01098c6eca2b2d83427a333dce192bc6d5f27ccd1933965d01f841ae39c32a46`. [PR #11](https://github.com/para1lel/sglang.cpp/pull/11)

First 1,200s of vLLM profiling admitted 3,232 credits. By 1,230s, 3,228 finalized and four were right-censored. Later admissions competed during grace. `pinned-1200-cohort.json` SHA-256 `77d2e14cdce4c89bed8641646156c4e65138864ab08a0ca952678584dcef36c2`.

Native screens used real K5 graphs, auto 0.92, full WEKA, 1M context, C64 and zero errors/overflows. The control used compact prefill. The composite added tiled verifier and direct Q. The third tested adaptive indexing on the composite with vectorized draft WO-B. Canonical expert qualified separately. [Operator evidence](../packages/model-deepseek-v41/docs/README.md#verification)

| 1,200-second diagnostic | Finalized | Input tok/s/B200 | Output tok/s/B200 | P90 interactivity tok/s/user | P90 TTFT / ITL (ms) | KV hit actual / theoretical |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pinned vLLM first cohort | 3,228 | 88,441.50 | 674.60 | 47.41 | — | 96.03% / — |
| Native control | 2,698 | 70,490.59 | 550.50 | 37.77 | 814.15 / 23.39 | 96.38% / 96.88% |
| Native composite | 2,688 | 69,416.08 | 548.33 | 38.58 | 737.85 / 23.01 | 96.21% / 96.81% |
| Native composite with adaptive index | 2,710 | 70,383.27 | 550.39 | 40.24 | 764.05 / 21.91 | 96.42% / 96.84% |

The third screen trailed vLLM by 18.41% in output and 15.12% in interactivity. Native formal qualification remains open. SHA-256 in screen order: `screen-score.json` `84001b870389a8323c9d3c13d4a9ce3c3f8e95612b890c3db61ff3b8e4d6f614`, `terminal-comparison.json` `5d45f4e938b2a1a975202f625fe2120c0c9607ce821efe8120f130d7320d50b5`, `terminal-score.json` `765f94165c29a30336f110985c738906a165e4dd066a979d3114c97182055716`.

Earlier Screen09 (`a8175b2d0113df0ac46e4227faafb4d1e0b6f778`, 130,899 pages/rank) excluded 707 warmups and finalized 2,688 of 2,689 profiling requests with one grace cancellation. It scored 547.61 output tok/s/B200 and 38.34 tok/s/user, 18.82% and 19.13% below the vLLM cohort. P90 TTFT/ITL 739.39/23.68 ms. `score-comparison.json` SHA-256 `afe70832af169e34f7c766c588ed955ac2e824c684ab2f0128ef324db2af842f`, `terminal.json` `9e75737a5da5ab424fa32cd820b8718c1779c7f9d75693ff587789bc98996e04`. [PR #11](https://github.com/para1lel/sglang.cpp/pull/11)

## Measured vLLM reference baseline

Historical 2026-12-01 C64 (fixed 12 GiB/rank): 11,120 finalized over 3,625.836s, zero errors/cancellations/overflows/exclusions. Interactivity 46.415365, input/output 111,318.754341/776.985228 tok/s/B200, P90 TTFT/ITL 3,548.88/7.223 ms, actual/theoretical hits 96.81919%/97.33903%. Max prompt 853,121, combined 855,049. Reproduced strict score under `artifacts/deepseek-v41-reference/formal-01/`.

| Receipt | SHA-256 |
| --- | --- |
| `score.json`, `strict-score.json` | `baf72c4f0aa870c3b7699ff8ed5827786632d9d4b4cf6d004adc7b4184973190` |
| `metrics-summary.json` | `17970a791800ec49469f507128c0cee79513bd5092ae59a04d3ccc80423103bf` |
| `replay/dataset-manifest.json` | `7f1dc2c70b2fa7759701e034a861003c6a52368cd9ba225aab7fe83de5421b62` |
| `results.sha256` | `1d225abd7de1d30c1b00661c15525f09a6290f98d383dbde62809f16014228c1` |

