# AgentX 256k benchmark

Formal AgentX profiles use the local Qwen checkpoint and 30 minutes of dispatch on NVIDIA B200. See the [replay methodology][methodology] and [InferenceX reporting reference][leaderboard].

## Frozen inputs

| Input | Identity |
| --- | --- |
| vLLM source | `vllm-project/vllm` at `81a8cb063e6247fe254d7caf7e98a6691d71022a`. Use `/data1/shared/dongwu.chen/environments/vllm-81a8cb063e62` with wheel `0.34.0rc1.dev787+g81a8cb063`, SHA-256 `25358fa092260117176d78f4efeabfd06a0e49731d29bbcffd717dfedc498ad9`. [Pinned vLLM environment](../../../benchmarks/vllm/README.md) |
| Model and tokenizer | `/data0/shared/Qwen3.8-27B-FP8` for both engines and the replay tokenizer. The checkpoint matches Qwen revision `c3a462cc3d38cf351f3b26cbd763469eeb74ef81` and supports 262,144 tokens. [Checkpoint record](research/checkpoint.md) |
| Trace | `semianalysisai/cc-traces-weka-062126-256k`, revision `8fecd2fc56694469f758f0afbbb6335ad3043740`, file `traces.jsonl`. SHA-256 `e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef`. The corpus has 393 trajectories and 68,266 recorded requests. The largest recorded request has 255,999 combined input and output tokens. [Pinned trace][trace] · [Corpus description][corpus] |
| Replay and scoring | `agentx-harness==1.0.14` in its own Python environment. The [client lock](../../../benchmarks/agentx/pixi.lock) has SHA-256 `710a36ec0e441a4a482362524c811ee9db12863d9050f37a7c736f62ebfe6863`. Use InferenceX revision `d490919c996b5169a3e9345ae3c64e32ccfba357` for the published request metrics. [Standalone client][client] · [Metric source][scorer] |

## Run matrix

Use GPU-resident prefix reuse for both engines. Match GPU UUIDs and rank order across each pair. Native widths can overlap across separate NUMA nodes.

| TP | Engines | Physical GPUs in rank order | Live agent clients | Dispatch |
| ---: | --- | --- | ---: | ---: |
| 1 | Native and pinned vLLM | B200 6 | 8 | 1,800 s |
| 2 | Native and pinned vLLM | B200 1, 2 | 16 | 1,800 s |

TP1 uses B200 6 (`GPU-d4d87d81-ea84-5dd0-7167-3e1c48fde29b`), NUMA 1, server CPUs `72-81`, and client CPUs `82-83`. TP2 uses NUMA 0, server CPUs `12-21,24-33`, and client CPUs `22-23,34-35`. Rank 0 is B200 1 (`GPU-9a94015a-6a0d-1ae1-82db-b6736b77562e`). Rank 1 is B200 2 (`GPU-7e25f95a-29b7-9f94-ce9a-2a2871cf7c0c`). At startup, confirm UUIDs, rank order, and availability.

## Execution

1. Freeze commands. Verify 262,144 context tokens, a 32,768-token batch limit, four-token MTP, and 8/16 active slots at TP1/TP2. Record effective sampling and KV format. This checkpoint has no published SPEED-Bench acceptance calibration.
2. Start fresh unprofiled engines with matched GPU order and server affinity. Check native `/server_info` for `resident_prefix_cache=true` and `gpu_memory_utilization=0.92`. [Native server information](../../api-protocols/docs/native-model-info.md#server-information)
3. Verify vLLM APC is enabled and CPU KV offload is disabled. The launcher sets FlashInfer attention, FP8 E4M3 KV, `--generation-config vllm`, and GPU KV capacity of 112 GiB at TP1 and 128 GiB per rank at TP2. Preserve the effective engine settings. [vLLM launcher](https://github.com/para1lel/sglang.cpp/blob/c57320482e834b93f389054a2aa5c619523cce78/benchmarks/agentx/serve-hbm.sh#L109)<!-- prefix: "kv_bytes=$((" --> · [Pinned environment](../../../benchmarks/vllm/README.md)
4. Verify streaming `/v1/chat/completions`, tokenizer, context, and terminal prompt, completion, and cache counts. Save the readiness receipt. Start fresh after cache-populating probes.
5. Verify trace digest, seed `42`, 25–75% trajectory start range, and `first_turn_prefix` cache busting. Warm up ten requests per lane with whole trajectories. Replay timing and subagent dependencies on eight lanes per GPU. Fan-out can exceed lane count.
6. Dispatch for 1,800 seconds after warmup. Allow 30 seconds for drain. Score valid profiling responses through drain. Record phase boundaries. [Replay methodology][methodology]

From the repository root, set `GPU_UUIDS` and `SERVER_CPUS` from the run matrix. Use a native Release manifest that preserves benchmark settings. [Native manifest checks](https://github.com/para1lel/sglang.cpp/blob/c57320482e834b93f389054a2aa5c619523cce78/benchmarks/agentx/serve-hbm.sh#L31)<!-- prefix: "check_native" -->

```bash
CUDA_VISIBLE_DEVICES="$GPU_UUIDS" taskset --cpu-list "$SERVER_CPUS" \
  bash benchmarks/agentx/serve-hbm.sh native "$TP" "$PORT" "$SERVER_BIN" "$RUNTIME_MANIFEST"
CUDA_VISIBLE_DEVICES="$GPU_UUIDS" taskset --cpu-list "$SERVER_CPUS" \
  bash benchmarks/agentx/serve-hbm.sh vllm "$TP" "$PORT"
```

Put Pixi on `PATH`. Fetch dependencies and trace through `http://127.0.0.1:7890`. Stage the trace at `/data1/shared/dongwu.chen/cache/agentx-256k-client/traces.jsonl`. The wrapper verifies it and uses the offline client lock. From the repository root, use matrix client affinity and a new `RUN_DIR`. Set `SERVED_MODEL` to `Qwen3.8-27B-FP8` (native) or `benchmark` (vLLM). [Replay command](https://github.com/para1lel/sglang.cpp/blob/c57320482e834b93f389054a2aa5c619523cce78/benchmarks/agentx/run-agentx.sh#L39)<!-- prefix: "agentx profi" -->

```bash
taskset --cpu-list "$CLIENT_CPUS" bash benchmarks/agentx/run-agentx.sh \
  "$TP" "$SERVER_URL" "$SERVED_MODEL" "$RUN_DIR"
```

## Scoring and evidence

Score profiling turns with successful transport, a finish choice, and `[DONE]`. Use final usage counts. Report failures, timeouts, cancellations, context-overflow skips, and usage coverage. Measure from the first retained request start to the last retained response end.

Score the wrapper's raw export with the captured dataset manifest. [AgentX scorer](https://github.com/para1lel/sglang.cpp/blob/c57320482e834b93f389054a2aa5c619523cce78/benchmarks/agentx/score.py#L302)<!-- prefix: "def main() -" -->

```bash
python3 benchmarks/agentx/score.py "$RUN_DIR" --chips "$TP" \
  --manifest "$RUN_DIR/dataset-manifest.json"
```

| Metric | Unit | Scoring input and method |
| --- | --- | --- |
| P90 end-to-end normalized interactivity | output tokens/s/user | Take the reciprocal of the linearly interpolated 90th percentile of request end-to-end seconds per output token. Use positive latencies and output lengths. [InferenceX metric][scorer] |
| Input token throughput per chip | input tokens/s/chip | Divide server-reported input tokens by the observation span and physical chip count. Include cached input tokens in the count. [Scorer][scorer] |
| Output token throughput per chip | output tokens/s/chip | Divide server-reported completion tokens by the same span and chip count. [Scorer][scorer] |
| Actual KV cache hit rate | % | Divide the sum of server-reported `usage.prompt_tokens_details.cached_tokens` by the sum of `usage.prompt_tokens` over the same turns. Count logical tokens once at TP2. Report usage coverage and use engine counters to corroborate reuse. [Native final stream usage](../../api-protocols/src/text_completion.cpp#L201)<!-- prefix: "void finish_" --> |
| Theoretical KV cache hit rate | % | Divide the replay's hit blocks by its total 64-token blocks over the same finalized turns. Keep the harness aggregate `theoretical_prefix_cache_hit` as a cross-check. Report any difference in the scoring cohorts. [InferenceX metric][scorer] |

Theoretical KV hit rate depends on the finalized cohort. Compare actual cache reuse on matched turns. [Pinned scorer][scorer]

Under `artifacts/agentx-256k/`, seal commands, effective settings, binary and dependency digests, and workload identities. Preserve topology, clocks, competing-process snapshots, CPU and memory placement, replay plan, phase timestamps, raw SSE, metric exports, and dataset manifest. Save engine counters at warmup, dispatch, and drain boundaries. Retain score numerators, denominators, and exclusions.

## Timed AgentX results

Closed-loop runs can finalize different turns. Each score uses its own cohort and observation span. [Native HBM-only TP1 results](agentx-256k-tp1.md)

### Native TP2 on B200 2 and 3

The native Release at `4c6ca420574f5336bdce32fa78033832ae30fe9a` ran on B200 2 (`GPU-7e25f95a-29b7-9f94-ce9a-2a2871cf7c0c`) and B200 3 (`GPU-ceeff2f7-3f39-50b4-8d29-576159781b9d`), in that rank order. GPU 1 was occupied, and other GPUs on the host ran concurrent jobs. The selected pair used NV18 on NUMA 0, with server CPUs `12-21,24-33` and client CPUs `22-23,34-35`. The run used 16 lanes, 176 warmup completions, and 1,800 seconds of dispatch. Resident prefix reuse was enabled at `gpu_memory_utilization=0.92`.

| Release | Finalized / sent | P90 tok/s/user | Input tok/s/chip | Output tok/s/chip | Actual / theoretical KV | Output tokens | Observation (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4c6ca420` | 1,267 / 1,267 | 53.81 | 36,507.87 | 330.23 | 95.03% / 96.35% | 1,197,746 | 1,813.509118803 |

The harness accepted the submission. All 1,267 requests had complete stream, timing, usage, and trace block records. Eight finished during drain. There were zero errors, cancellations, context-overflow skips, or scoring exclusions. The score counted 132,414,696 input tokens, 125,839,232 cached input tokens, and 1,987,723 hit blocks out of 2,063,064. The server counter increase matched the cached input token total.

The Release inventory SHA-256 is `722fce44ca3719261c398c202021315cb17ba574fe1af14cbe5a222bf55409f3`. In `artifacts/agentx-256k/pr10-4c6ca420-tp2/`, `native/formal/score.json` has SHA-256 `e22be2ab9e2d8105c82639af83c85bc15e737d96a900504dc048d120414cd91f`. The dataset manifest SHA-256 is `b6605c6ebae6c731079e5edf7d441f290a794d239ef01092a114e4f4e939b703`.

The verified 91-file evidence inventory in the same directory is `native-receipt.sha256`, SHA-256 `a2fb4180691f2ca41207bf3ff710d8e4b3fb17b0f47fe0d12266f8eecd51aedf`.

### Native HBM-only TP2

Both runs used [B200 1 and 2](#run-matrix), 16 lanes, 176 warmup completions, and 1,800 seconds of dispatch. Profiling had full coverage and zero errors, cancellations, or overflow skips.

| Release | Finalized / sent | P90 tok/s/user | Input tok/s/chip | Output tok/s/chip | Actual / theoretical KV | Output tokens | Observation (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous | 1,171 / 1,171 | 36.03 | 34,297.77 | 306.95 | 91.54% / 96.42% | 1,118,592 | 1,822.078251660 |
| Merged | 1,231 / 1,231 | 43.92 | 35,450.51 | 322.61 | 94.13% / 96.38% | 1,178,284 | 1,826.156370056 |

Merged commit `7e226d04e3b70643d4e3fa985a6c0cdea699b24e`. Manifest SHA-256 `0b3d912634ebb171e24d3f4e8dee565bbf96c09b591d9d7872f449ca75f2c828`. Scorer SHA-256 `ac8b134bf255fa94e361611d6559a2f613f683cda10410e9e46e775c3edbbfd8`.

Under `artifacts/agentx-256k/`, `tp2-hardware-final-integration/formal-loan-1800.receipts/` has `frozen-evidence.sha256` digest `061ddab0d1d125db96db0df6dbcaa53f07f6ede946f983c32b1b259a78f59b67`. The digest for `tp2-hardware-merged-final/merged-main-1800.receipts/` is `688c910dfcfe25688048691f618567d3ba2e93477cf36c2ead59635ba02baae4`. Handoff `tp2-hardware-merged-final/receipts/merged-controller.WXM6gqju/final-handoff.sha256` has SHA-256 `4cc68cfc6948ff48afa972f20bfeedc4033b530948a0beba77d48d248475412e`.

[methodology]: https://inferencex.semianalysis.com/agentx/methodology
[leaderboard]: https://inferencex.semianalysis.com/zh/infx/inference/deepseek-v41-flash
[trace]: https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k/blob/8fecd2fc56694469f758f0afbbb6335ad3043740/traces.jsonl
[corpus]: https://inferencex.semianalysis.com/agentx/cc-traces-weka-062126-256k
[client]: https://github.com/SemiAnalysisAI/InferenceX/blob/d490919c996b5169a3e9345ae3c64e32ccfba357/inferencex-e2e/docs/agentx-standalone.md
[scorer]: https://github.com/SemiAnalysisAI/InferenceX/blob/d490919c996b5169a3e9345ae3c64e32ccfba357/inferencex-e2e/infx/results/agentic/request_metrics.py
