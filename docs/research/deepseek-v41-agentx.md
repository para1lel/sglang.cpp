# DeepSeek-V4.1-Flash AgentX 1M at 64 clients

Compare the same local checkpoint and tokenizer with AgentX 1.0.14, the full June 21 WEKA trace, 64 live lanes and one hour of profiling. Normalize by four physical B200s. The local comparator uses real DSpark K=5 block verification. The published C66 result uses golden acceptance and a different checkpoint and vLLM revision. Sources inspected 2026-12-01 against `sglang.cpp` baseline `c57320482e834b93f389054a2aa5c619523cce78`. This source study did not download the corpus or execute a run. [AgentX methodology](https://inferencex.semianalysis.com/infx/agentx/methodology) · [Archived fixed-budget run](../deepseek-v41-agentx.md#measured-vllm-reference-baseline)

## Workload and tokenizer

| Input | Frozen identity |
| --- | --- |
| Harness | `agentx-harness==1.0.14`, wheel SHA-256 `43707f5377ef8095d9afec60aab1ecc8782aa878d022e528332a0b793d56ceaf` |
| Public selector | `semianalysis_cc_traces_weka_062126` |
| Corpus | `semianalysisai/cc-traces-weka-062126`, revision `23f152f6f0f9399a85901b89a6458def0ef16729`, `traces.jsonl`, 1,847,151,435 bytes, LFS SHA-256 `29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276` |
| Model and tokenizer | `/data1/shared/dongwu.chen/DeepSeek-V4.1-Flash`, alias `DeepSeek-V4.1-Flash`, config matching `314113f8a7dadb388215396ba5fbee2c610a04d6` |

The pinned card lists 393 sessions, 56,798 main requests, 42,029 subagent requests and 1,697 subagent groups. Its 98,827 requests contain 21,635,381,376 input and 106,474,498 output tokens. The methodology’s 135,282 requests describe reconstruction-ratio analysis. These are corpus figures. Record resolved checkpoint and tokenizer hashes for each run. The checkpoint audit checked headers and names. [Pinned card](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126/blob/23f152f6f0f9399a85901b89a6458def0ef16729/README.md) · [LFS identity](https://huggingface.co/api/datasets/semianalysisai/cc-traces-weka-062126/tree/23f152f6f0f9399a85901b89a6458def0ef16729) · [Checkpoint and tokenizer hashes](deepseek-v41-model.md#checkpoint-and-memory)

The loader reconstructs synthetic text from session-scoped chained 64-token blocks. Shared blocks preserve reuse. The graph retains main turns, branches, joins, detached auxiliary turns and delays. Set `max_tokens` from recorded output with a floor of one. Primers have budget one. Fan-out can exceed 64 HTTP requests. The 990,016 proxy-token input cutoff precedes chat rendering and output allowance. Preflight kept all 393 trajectories at the client and server bound of 1,048,576. Its largest recorded input plus output was 996,579 tokens (`artifacts/deepseek-v41-reference/client-corpus-validation.txt:3`). Check rendered length and report overflow skips separately. [Methodology](https://inferencex.semianalysis.com/infx/agentx/methodology) · Installed `aiperf/dataset/loader/weka_trace.py:1029,1989`.

The client builds synthetic text. The server uses `deepseek_v41` with high-effort thinking by default and `add_special_tokens=False`. Stream with `ignore_eos` and `stream_options.include_usage=true`. The harness’s `--apply-chat-template` adjusts local estimates. Use server token counts for scoring. Return terminal `prompt_tokens`, `completion_tokens` and `prompt_tokens_details.cached_tokens`, including zero. Enable `--enable-prompt-tokens-details` in vLLM and preserve the field through the router. [Tokenizer](https://github.com/vllm-project/vllm/blob/08c86d27333cce0d8ac73c587e562394bf1ae0be/vllm/tokenizers/deepseek_v41.py#L284) · [Rust usage](https://github.com/vllm-project/vllm/blob/08c86d27333cce0d8ac73c587e562394bf1ae0be/rust/src/server/src/routes/openai/chat_completions.rs#L673) · [Serialization](https://github.com/vllm-project/vllm/blob/08c86d27333cce0d8ac73c587e562394bf1ae0be/rust/src/server/src/routes/openai/utils/types.rs#L785-L788)

## Client command and phase boundaries

Stage the verified file as `semianalysisai/cc-traces-weka-062126/traces.jsonl` below the replay directory. Run there offline with `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1`. The wheel’s selector lacks an internal revision pin. A bare `--input-file` requires an invalidating override. Key mmap storage by corpus and tokenizer. Copy the manifest for the exact mmap key. Use a fresh server and artifact directory per arm. For publication telemetry, use `--server-metrics` with the `vllm:` series prefix. [Quickstart](https://inferencex.semianalysis.com/infx/agentx/quickstart) · [Replay driver](https://github.com/SemiAnalysisAI/InferenceX/blob/d490919c996b5169a3e9345ae3c64e32ccfba357/inferencex-e2e/infx/bench/agentic/replay.py#L141) · [Manifest capture](https://github.com/para1lel/sglang.cpp/blob/c57320482e834b93f389054a2aa5c619523cce78/benchmarks/agentx/run-agentx.sh#L64)<!-- prefix: "mmap_event='" -->

Pass the base URL, such as `http://127.0.0.1:8000` for the reference router. The standalone CLI also accepts `--endpoint /v1/chat/completions`. The pinned driver maps `AIPERF_MAX_CONTEXT_LENGTH` to `--max-context-length`. [Quickstart](https://inferencex.semianalysis.com/infx/agentx/quickstart) · [Driver flags](https://github.com/SemiAnalysisAI/InferenceX/blob/d490919c996b5169a3e9345ae3c64e32ccfba357/inferencex-e2e/infx/bench/agentic/replay.py#L141)

```bash
pixi run --no-config --locked --manifest-path "$repo/benchmarks/agentx/pixi.toml" \
  agentx profile --scenario agentx --endpoint-type chat --url "$url" \
  --model "$served_model" --tokenizer "$checkpoint" \
  --public-dataset semianalysis_cc_traces_weka_062126 \
  --max-context-length 1048576 --concurrency 64 \
  --benchmark-duration 3600 --benchmark-grace-period 30 \
  --use-server-token-count --export-level raw --no-export-outputs-json \
  --ui none --output-artifact-dir "$out"
```

Seed 42 starts uniformly within 25–75% of each session. Primers materialize active branches before ten warmups per lane, with 1,800 s warmup grace. Profiling admits for 3,600 s and keeps profiling identity through the 30 s drain. Exclude primers, warmups and cancelled tails. Retain first-turn-prefix cache busting, 300 s trace idle cap, 10 s system gap cap, 393 entries and 1 s slices. Server speed changes the closed-loop cohort. [Methodology](https://inferencex.semianalysis.com/infx/agentx/methodology) · Installed `aiperf/common/scenario/inferencex_agentx_mvp.py:7-77`.

Preserve `X-Correlation-ID`. Both routers prioritize `X-Session-ID`, `X-User-ID`, `X-Tenant-ID`, then `X-Correlation-ID`. AgentX omits `X-Session-Affinity` by default. `AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID=true` adds an explicit session header. The Dynamo equivalent is `AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true`. [Router 0.1.14](https://github.com/vllm-project/router/blob/v0.1.14/src/policies/hash_key.rs#L12) · [Router 0.1.17](https://github.com/vllm-project/router/blob/v0.1.17/src/policies/hash_key.rs#L12) · [AgentX headers](https://inferencex.semianalysis.com/infx/agentx/quickstart#optional-routing-headers)

## Published point and local reference

| Identity | Published DEP4 | Local comparison |
| --- | --- | --- |
| Placement | 66 clients, TP1/DP4/EP4, four allocated B200s | 64 clients, four B200s. Baseline GPUs `1,4,5,7` with mutual NV18, server CPUs `0–17,48–65`, client CPUs `84–95`. |
| Model | `deepseek-ai/DeepSeek-V4.1-Flash-1017`, observed HF HEAD `08c8657f02291e11b6f6b63e0e16014f8e748518` | Local base checkpoint on both arms |
| vLLM | `40941f2c4ba96fba0a7e282a5355e89cd74d9ac5` | `08c86d27333cce0d8ac73c587e562394bf1ae0be` |
| Router | 0.1.14 | 0.1.17 |
| DSpark K=5 | Synthetic rejection, thinking acceptance length 3.51 | Real probabilistic block rejection, adaptation disabled |

Recipe `b200_agentx_dep` selects `dep4_c66`. Its JSON SHA-256 is `d0c188a3a612d9bcc94a45ad32481bb23b9111d2ff95036abac2ffce0725cb36`. Image `vllm/vllm-openai:cu134-nightly-40941f2c4ba96fba0a7e282a5355e89cd74d9ac5@sha256:d2a073f6b4da63907c8374313f66407798035649cc4b574287df6d20050753c6`. InferenceX run `41894132869` adds alias and context limit. Its router disables retries, times out after 14,400 s and exposes metrics on `127.0.0.1:18000`. [Recipe JSON and exact arguments](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash.json?hardware=b200&strategy=single_node_dep&features=tool_calling%2Creasoning%2Cspec_decoding%2Ctext_only&preset=b200_agentx_dep&frontend=rust) · [Publication PR](https://github.com/SemiAnalysisAI/InferenceX/pull/4786) · [Published YAML](https://github.com/SemiAnalysisAI/InferenceX/blob/0463ed3924e75fb0ae0b3ee9928a4a58823fb261/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsv41flash/vllm/b200-fp4-mtp/agentic.yaml#L88)

The published recipe uses `VLLM_USE_RUST_FRONTEND=1`, port 8100, `--data-parallel-size 4 --enable-expert-parallel`, distributed Engram, `FLASHMLA_MEGA_ATTN_DSV41`, FP8 KV, MXFP4 index keys and `deep_gemm_mega_moe`. It sets 32,768 batch tokens, 128 slots per rank, interval 96, long-prefill threshold 3,072 and fixed 12 GiB (`--kv-cache-memory-bytes 12884901888`). Select `deepseek_v41` for tokenizer, tool-call and reasoning parsers with `--enable-auto-tool-choice --language-model-only`.

The current C64 comparison auto-sizes KV at 0.92 without a byte override, with explicit prefix caching and prompt-token details. The pinned full hour measured 95.676% actual KV hits. `artifacts/deepseek-v41-takeover-perf/pinned-formal-auto092-01/effective-auto-budget.json` records the sizing and context. `artifacts/deepseek-v41-takeover-perf/native-screen-20m/material-screen-02/score-comparison.json` stores the full hour and first 1,200 seconds under `comparison.pinned_full_hour` and `comparison.pinned_first_1200_seconds`. [Current reference launch](../deepseek-v41-agentx.md#start-the-reference-arm) · [Current 0.92 auto-KV results](../deepseek-v41-agentx.md#current-automatic-budget-comparison)

```bash
vllm-router --host 0.0.0.0 --port 8000 --policy consistent_hash \
  --intra-node-data-parallel-size 4 --worker-urls http://localhost:8100 \
  --worker-startup-timeout-secs 1800
```

The local reference preserves the recipe’s real verifier (`artifacts/deepseek-v41-reference/run.sh:71`). Use matching modes across arms. Real verification on synthetic text measures local behavior. Official speculative throughput uses the golden lengths including the target token, 3.51 for thinking and 4.07 otherwise. Accuracy uses real verification. Issue #5091 reports `--enable-ep-weight-filter` can omit draft experts at the published revision. Synthetic acceptance can hide the effect. Record the filter setting and verify drafter loading. [Golden curve](https://github.com/SemiAnalysisAI/InferenceX/blob/d490919c996b5169a3e9345ae3c64e32ccfba357/inferencex-e2e/infx/golden_al_distribution/deepseek-v4.1-flash__dspark__native__probabilistic-block.yaml) · [Driver override](https://github.com/SemiAnalysisAI/InferenceX/blob/d490919c996b5169a3e9345ae3c64e32ccfba357/inferencex-e2e/infx/srt_slurm/synthetic_acceptance.py#L317) · [Filter issue](https://github.com/SemiAnalysisAI/InferenceX/issues/5091)

```bash
--speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"synthetic","synthetic_acceptance_length":3.51,"enable_adaptive_verification":false}'
```

## Valid scoring and reuse

Require `submission_valid: true`, nonzero profiling completions and at most 10% failures. Divide errors by completed attempts, falling back to successes plus errors. The harness floor is 900 s. Official profiling is 3,600 s. TTFT and ITL coverage must reach 3,420 s (95%) from phase start. Report overflow, failures and cancellations separately. Official host offload applies the GPU allocation fraction to a 3 TB host DRAM cap. [Methodology](https://inferencex.semianalysis.com/infx/agentx/methodology) · Installed `aiperf/records/records_manager.py:1901`.

Keep `profile_export_aiperf.json`, `profile_export.jsonl`, raw SSE or all shards, exact `dataset-manifest.json`, invocation, environment and exit status. Join profiling rows by request ID and exclude unsuccessful streams and skips. Require finish choice, `[DONE]`, matching terminal counts, timestamps, cache usage and manifest joins. Reconcile counters and report coverage gaps. [SSE parsing](https://github.com/para1lel/sglang.cpp/blob/c57320482e834b93f389054a2aa5c619523cce78/benchmarks/agentx/score.py#L73)<!-- prefix: "def stream_u" --> · [Manifest join](https://github.com/para1lel/sglang.cpp/blob/c57320482e834b93f389054a2aa5c619523cce78/benchmarks/agentx/score.py#L102)<!-- prefix: "def trace_bl" -->

| Metric | Denominator and cohort |
|---|---|
| Input or output tokens/s/B200 | Sum the respective terminal usage counts over finalized profiling streams. Divide by `4 × (max(request_end_ns) − min(request_start_ns)) / 1e9`. |
| p90 E2E-normalized interactivity | Take the reciprocal of the linearly interpolated p90 of `request_latency_ms / 1000 / completion_tokens` for count-matched requests with positive latency and output. Units are output tokens/s/user. |
| Actual KV hit % | `100 × sum(cached_tokens) / sum(prompt_tokens)` from terminal usage. |
| Theoretical KV hit % | `100 × sum(hit_blocks) / sum(total_blocks)` for the same completed turns, joined by `conversation_id` and `turn_index`. Compare sums with harness `theoretical_prefix_cache_hit.sum/count`. |

Report TTFT and ITL with matched cohort rates. Distinguish issuance duration from scoring span. The project scorer applies stricter finalized-SSE and usage coverage than upstream aggregation. Run `python3 benchmarks/agentx/score.py "$out" --chips 4 --manifest "$out/dataset-manifest.json" --require-valid` and archive its JSON. [Coverage check](../../benchmarks/agentx/score.py#L259)<!-- prefix: "def deepseek" --> · [Baseline scorer](https://github.com/para1lel/sglang.cpp/blob/c57320482e834b93f389054a2aa5c619523cce78/benchmarks/agentx/score.py#L213)<!-- prefix: "def score(ru" --> · [Upstream aggregation](https://github.com/SemiAnalysisAI/InferenceX/blob/d490919c996b5169a3e9345ae3c64e32ccfba357/inferencex-e2e/infx/results/agentic/request_metrics.py)

Baseline lockfile SHA-256 `710a36ec0e441a4a482362524c811ee9db12863d9050f37a7c736f62ebfe6863`. Baseline scorer SHA-256 `ac8b134bf255fa94e361611d6559a2f613f683cda10410e9e46e775c3edbbfd8`.
