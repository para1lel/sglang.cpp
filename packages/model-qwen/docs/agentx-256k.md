# AgentX 256k benchmark

Formal AgentX profiles use the local Qwen checkpoint and 30 minutes of dispatch on NVIDIA B200. See the [replay methodology][methodology] and [InferenceX reporting reference][leaderboard]. The [PR5 recovery record](pr5-recovery.md) locates the archives.

## Frozen inputs

| Input | Identity |
| --- | --- |
| Archived native source | `b0596c25eab50dfbe4b5a340da3a06f84f89b339`, tree `b250c6c96860e860ca4983d78c9b2bac02e6e06f`, Release binary SHA-256 `59748dd6424d97019d49360fe42d87ea9d6aaaf5472ed98cdfc19b41a3a806d8`. Release manifest `artifacts/pool-w6/release/b0596c25eab50dfbe4b5a340da3a06f84f89b339/official-release.sha256`, SHA-256 `9f40fb17faec4914bfb845584bc1afacc13c30f744b89f2d062d0fd7639671e3`. |
| Takeover native seal | `d24ce1408eec8b17391224010f758449fdcfc8e0`, tree `abc83213fc5e1da444fde62b6820e88bc68eda86`, Release binary SHA-256 `e3347fc834fbbbc8ddd0f1ff4f07b57790703d0b979075e175d126036f1dea75`. |
| Final PR5 native seal | `081d990bc1b170e69c16616f5c5d322ee14f6b8a`, tree `4990ee11d41dc6f357c48534429f3d71bd0c5f16`, Release binary SHA-256 `27d51c1224a5ec3e47f7c11842310cd8d7f463bed5679df5f4c0c281623b8fa9`. |
| Archived native LMCache | Wheel `0.5.8`, SHA-256 `4ec775bda3a8c5f1f5b1ef0bbc441b666db86b57c3c2a7bcba47a4f6550b07cd`. Each width used one private daemon. [Daemon setup](../../sequence-cache/docs/serving/lmcache.md#start-the-daemon) |
| vLLM source | `vllm-project/vllm` at `81a8cb063e6247fe254d7caf7e98a6691d71022a`. Use `/data1/shared/dongwu.chen/environments/vllm-81a8cb063e62`. Both runs use `0.34.0rc1.dev787+g81a8cb063`, wheel SHA-256 `25358fa092260117176d78f4efeabfd06a0e49731d29bbcffd717dfedc498ad9`. [Pinned vLLM environment](../../../benchmarks/vllm/README.md) |
| Model and tokenizer | `/data0/shared/Qwen3.8-27B-FP8` for both engines and the replay tokenizer. The checkpoint matches Qwen revision `c3a462cc3d38cf351f3b26cbd763469eeb74ef81` and supports 262,144 tokens. [Checkpoint record](research/checkpoint.md) |
| Trace | `semianalysisai/cc-traces-weka-062126-256k`, revision `8fecd2fc56694469f758f0afbbb6335ad3043740`, file `traces.jsonl`. SHA-256 `e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef`. The corpus has 393 trajectories and 68,266 recorded requests. The largest recorded request has 255,999 combined input and output tokens. [Pinned trace][trace] · [Corpus description][corpus] |
| Replay and scoring | `agentx-harness==1.0.14` in its own Python environment. The [client lock](../../../benchmarks/agentx/pixi.lock) has SHA-256 `710a36ec0e441a4a482362524c811ee9db12863d9050f37a7c736f62ebfe6863`. Use InferenceX revision `d490919c996b5169a3e9345ae3c64e32ccfba357` for the published request metrics. [Standalone client][client] · [Metric source][scorer] |

The takeover and final PR5 seals are under `agentx-qualification-82dfde5b/sealed/<commit>/` in the [recovery root](pr5-recovery.md#recover-archived-evidence). The takeover and final seal receipts have SHA-256 `b2d438d26e2e2f8eed8c4829cc1fe3b0aa100b56a84be423ddc253ec5feae7c6` and `97d0e38a4c32de9194344dce732ff556b5ca8f5bd584e22bc7894d82201da94c`, respectively. Both include the same frozen scorer, SHA-256 `ac8b134bf255fa94e361611d6559a2f613f683cda10410e9e46e775c3edbbfd8`.

## Run matrix

Use local GPU prefix reuse for both engines. The archived comparisons used CPU offload at 64 GiB per GPU. Match GPU UUIDs and rank order across each pair. Native widths can overlap across separate NUMA nodes.

| TP | Engines | Physical GPUs in rank order | Live agent clients | Dispatch |
| ---: | --- | --- | ---: | ---: |
| 1 | Native and pinned vLLM | B200 6 | 8 | 1,800 s |
| 2 | Native and pinned vLLM | B200 1, 2 | 16 | 1,800 s |

TP1 uses B200 6 (`GPU-d4d87d81-ea84-5dd0-7167-3e1c48fde29b`), NUMA 1, server CPUs `72-81`, and client CPUs `82-83`. TP2 uses NUMA 0, server CPUs `12-21,24-33`, and client CPUs `22-23,34-35`. Rank 0 is B200 1 (`GPU-9a94015a-6a0d-1ae1-82db-b6736b77562e`). Rank 1 is B200 2 (`GPU-7e25f95a-29b7-9f94-ce9a-2a2871cf7c0c`). At startup, confirm UUIDs, rank order, and availability.

## Execution

1. Freeze commands. Verify 262,144 context tokens and 8/16 active slots at TP1/TP2. Record batch limit, sampling, KV format, and draft depth. This checkpoint has no published SPEED-Bench acceptance calibration.
2. Start fresh unprofiled engines with matched GPU order and server affinity. Check native `/server_info` for `resident_prefix_cache=true`, `lmcache_enabled=false`, and `lmcache_available=false`. [Native server information](../../api-protocols/docs/native-model-info.md#server-information)
3. Verify vLLM APC is enabled and CPU KV offload is disabled. Preserve the effective engine settings. [Pinned environment](../../../benchmarks/vllm/README.md)
4. Verify streaming `/v1/chat/completions`, tokenizer, context, and terminal prompt, completion, and cache counts. Save the readiness receipt. Start fresh after cache-populating probes.
5. Verify trace digest, seed `42`, 25–75% trajectory start range, and `first_turn_prefix` cache busting. Warm up ten requests per lane with whole trajectories. Replay timing and subagent dependencies on eight lanes per GPU. Fan-out can exceed lane count.
6. Dispatch for 1,800 seconds after warmup. Allow 30 seconds for drain. Score valid profiling responses through drain. Record phase boundaries. [Replay methodology][methodology]

From the repository root, set `GPU_UUIDS` and `SERVER_CPUS` from the run matrix. Use a native Release manifest that preserves benchmark settings. [Native manifest checks](../../../benchmarks/agentx/serve-hbm.sh#L31)<!-- prefix: "check_native" -->

```bash
CUDA_VISIBLE_DEVICES="$GPU_UUIDS" taskset --cpu-list "$SERVER_CPUS" \
  bash benchmarks/agentx/serve-hbm.sh native "$TP" "$PORT" "$SERVER_BIN" "$RUNTIME_MANIFEST"
CUDA_VISIBLE_DEVICES="$GPU_UUIDS" taskset --cpu-list "$SERVER_CPUS" \
  bash benchmarks/agentx/serve-hbm.sh vllm "$TP" "$PORT"
```

Put Pixi on `PATH`. Fetch dependencies and trace through `http://127.0.0.1:7890`. Stage the trace at `/data1/shared/dongwu.chen/cache/agentx-256k-client/traces.jsonl`. The wrapper verifies it and uses the offline client lock. From the repository root, use matrix client affinity and a new `RUN_DIR`. Set `SERVED_MODEL` to `Qwen3.8-27B-FP8` (native) or `benchmark` (vLLM). [Replay command](../../../benchmarks/agentx/run-agentx.sh#L39)<!-- prefix: "agentx profi" -->

```bash
taskset --cpu-list "$CLIENT_CPUS" bash benchmarks/agentx/run-agentx.sh \
  "$TP" "$SERVER_URL" "$SERVED_MODEL" "$RUN_DIR"
```

## Scoring and evidence

Score profiling turns with successful transport, a finish choice, and `[DONE]`. Use final usage counts. Report failures, timeouts, cancellations, context-overflow skips, and usage coverage. Measure from the first retained request start to the last retained response end.

Score the wrapper's raw export with the captured dataset manifest. [AgentX scorer](../../../benchmarks/agentx/score.py#L302)<!-- prefix: "def main() -" -->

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

Under `artifacts/agentx-256k/`, seal commands, effective settings, binary and dependency digests, and workload identities. Preserve topology, clocks, competing-process snapshots, CPU and memory placement, replay plan, phase timestamps, raw SSE, metric exports, and dataset manifest. Save engine counters at warmup, dispatch, and drain boundaries. Retain score numerators, denominators, and exclusions. [Archived manifest digests](#run-receipts)

## Timed AgentX results

Closed-loop runs can finalize different turns. Each score uses its own cohort and observation span. [Native HBM-only TP1 results](agentx-256k-tp1.md)

### Native HBM-only TP2

Both runs used [B200 1 and 2](#run-matrix), 16 lanes, 176 warmup completions, and 1,800 seconds of dispatch. Profiling had full coverage and zero errors, cancellations, or overflow skips.

| Release | Finalized / sent | P90 tok/s/user | Input tok/s/chip | Output tok/s/chip | Actual / theoretical KV | Output tokens | Observation (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous | 1,171 / 1,171 | 36.03 | 34,297.77 | 306.95 | 91.54% / 96.42% | 1,118,592 | 1,822.078251660 |
| Merged | 1,231 / 1,231 | 43.92 | 35,450.51 | 322.61 | 94.13% / 96.38% | 1,178,284 | 1,826.156370056 |

Merged commit `7e226d04e3b70643d4e3fa985a6c0cdea699b24e`. Manifest SHA-256 `0b3d912634ebb171e24d3f4e8dee565bbf96c09b591d9d7872f449ca75f2c828`. Scorer SHA-256 `ac8b134bf255fa94e361611d6559a2f613f683cda10410e9e46e775c3edbbfd8`.

Under `artifacts/agentx-256k/`, `tp2-hardware-final-integration/formal-loan-1800.receipts/` has `frozen-evidence.sha256` digest `061ddab0d1d125db96db0df6dbcaa53f07f6ede946f983c32b1b259a78f59b67`. The digest for `tp2-hardware-merged-final/merged-main-1800.receipts/` is `688c910dfcfe25688048691f618567d3ba2e93477cf36c2ead59635ba02baae4`. Handoff `tp2-hardware-merged-final/receipts/merged-controller.WXM6gqju/final-handoff.sha256` has SHA-256 `4cc68cfc6948ff48afa972f20bfeedc4033b530948a0beba77d48d248475412e`.

### Archived native LMCache results

This campaign used Release `c7a6ab2114b8859b91c7fd66bd24aa6c6aa3815e` with the formal replay and B200 placement above. Each run started a fresh private LMCache 0.5.8 daemon with 64 GiB per GPU. The installed Release receipt is `artifacts/gpu-scaled-prefix-pool/RoundtripQA/installed-release.sha256`, SHA-256 `4e22df3e730b4438887e4f0a6b60b2f6c700b1ce3ebbf4aef96305e9cc52f0e9`.

TP1 used the default eight active requests. TP2 set `--max-active 16` to serve the 16 replay lanes and match the archived formal admission setting. Both used defaults for the 32,768-token batch limit, MTP4, `.88` GPU memory utilization and automatic prefix pools. Checkpoint sampling was `temperature=1.0`, `top_k=20`, `top_p=0.95`. Final PR5 explicitly set the same admission, batch and MTP limits and memory utilization. The two `c7a6ab2` runs reported the `qwen3` reasoning parser. Final PR5 reported no reasoning parser.

The automatic pools reported 16,384 and 32,768 GQA pages and 93 and 293 GDN slots at TP1 and TP2, respectively. TP2 sharded the MTP draft across both ranks.

| TP | P90 output tokens/s/user | Input tokens/s/chip | Output tokens/s/chip | Actual KV hit | Theoretical KV hit | Finalized / sent |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 35.93 | 36,340.73 | 325.48 | 91.27% | 96.07% | 765 / 765 |
| 2 | 25.23 | 29,678.07 | 275.02 | 93.69% | 96.43% | 1,037 / 1,037 |

| TP | Observation (s) | Chip-seconds | Input tokens | Cached input tokens | Output tokens | Theoretical hit / total blocks |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,805.963948822 | 1,805.963948822 | 65,630,048 | 59,899,801 | 587,808 | 981,385 / 1,021,523 |
| 2 | 1,821.155392381 | 3,642.310784762 | 108,096,757 | 101,278,221 | 1,001,726 | 1,624,008 / 1,684,110 |

Both profiles dispatched for 1,800 seconds and allowed a 30-second drain. Warmup finalized 87 TP1 and 176 TP2 requests. Profiling contributed 765 and 1,037 positive-latency samples, respectively. Every finalized request had terminal SSE usage, timings and matched theoretical blocks. Both runs recorded zero errors, cancellations, HTTP rejections and context-overflow skips. Peak combined prompt and completion lengths were 248,081 and 256,383 tokens, below the 262,144-token cap. Every scored stream reached its replay completion-token cap.

The eight-slot TP2 diagnostic used the same 16 replay lanes. Its server admitted up to eight active and eight waiting completions. The 16 snapshot primers finished before warmup fan-out filled the queue. Of 110 credits sent, 93 returned and 17 were still in flight at abort. Raw records include 16 complete streams and 77 queue-full HTTP 503s (31 root, 46 subagent). The first terminal root failure stopped warmup. Profiling dispatched zero requests. [HTTP admission](../../api-protocols/src/prefix_controls.cpp#L679)<!-- prefix: "const int id" -->

Closed-loop replay shared 745 TP1 and 988 TP2 finalized turns with Final PR5. The vLLM results below come from earlier campaigns.

Run receipts are under `artifacts/agentx-256k/c7a6ab2/`. The dataset manifests match the archived native manifest in [run receipts](#run-receipts). Formal runs include the raw SSE, per-request metrics, phase timestamps, and scores reproduced from the frozen scorer.

| Run directory | Result document SHA-256 | `run.sha256` SHA-256 |
| --- | --- | --- |
| `native-tp1/` | `score.json` `1a5fc3289b9de099b9af0fc5c176e1e0135126c492cf4751be65df53126cf760` | `2107496fd9f457fd1ccd41742c94167c63e913c07fefe9d659f6f8d1ce453e60` |
| `native-tp2-c16/` | `score.json` `640c46dff13ba1c0169724ab2ace93e39bd822d42d8bd9df326606e74ca76011` | `9752e6217f5c9742f46e349e18458f43d2de0a83fd6e09eb0d4f566e9357bc40` |
| `native-tp2/` | `failure-audit.json` `491bedc779210f331f4a496d75e46ae01f107dc78247469437bc2a4528ce03b6` | `9364f009ebbc73415c6e8c2fc22febdf9adf130d65e044bea899585d00e449e1` |

### Final PR5 comparison

The campaign used fresh servers and matching GPU reservations at each width. All six arms used 262,144 context, 32,768 batch tokens, MTP4, and the formal replay settings. Native used `.88` GPU memory utilization and a private LMCache daemon. vLLM reserved 112 GiB of GPU KV at TP1 and 128 GiB per rank at TP2. [Sampling and cache settings](#effective-server-and-cache-settings)

Both native seals had 16,384 GQA pages and 93 GDN slots at TP1, and 32,768 pages and 293 slots at TP2. Both TP2 seals sharded the draft. Outer manifests varied by engine. Embedded replay metadata for 9,602 conversations was byte-identical. [Manifest digests](#run-receipts)

| TP | Engine | P90 output tokens/s/user | Input tokens/s/chip | Output tokens/s/chip | Actual KV hit | Theoretical KV hit | Finalized / sent |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Takeover native | 27.35 | 35,438.38 | 324.01 | 90.59% | 95.97% | 758 / 758 |
| 1 | Final native | 27.27 | 34,854.17 | 314.15 | 90.12% | 95.97% | 749 / 750 |
| 1 | Pinned vLLM | 59.44 | 40,953.93 | 371.94 | 94.47% | 95.94% | 848 / 848 |
| 2 | Takeover native | 21.59 | 27,755.26 | 259.79 | 93.04% | 96.24% | 982 / 982 |
| 2 | Final native | 22.47 | 28,022.64 | 260.05 | 92.90% | 96.22% | 991 / 991 |
| 2 | Pinned vLLM | 54.51 | 37,154.64 | 338.21 | 94.73% | 96.22% | 1,295 / 1,295 |

| TP | Final compared with | P90 interactivity | Input/chip | Output/chip | Actual KV hit | Theoretical KV hit |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Takeover | −0.30% | −1.65% | −3.04% | −0.46 pp | +0.003 pp |
| 1 | Pinned vLLM | −54.13% | −14.89% | −15.54% | −4.35 pp | +0.027 pp |
| 2 | Takeover | +4.06% | +0.96% | +0.10% | −0.14 pp | −0.018 pp |
| 2 | Pinned vLLM | −58.79% | −24.58% | −23.11% | −1.84 pp | +0.006 pp |

All six arms reported zero request errors. Final TP1 finalized 749 of 750 requests and canceled one at grace expiry. Its last scored stream finished 27.10 seconds after dispatch stopped. Client phase completion followed a separate 10-second wait for the cancellation acknowledgment. The other five arms finalized every dispatched request.

Joining by conversation, turn, and depth matched 739 TP1 and 968 TP2 turns across all three arms. Prompt and output lengths matched across all arms on 18 and 43 turns. On the 178 TP1 and 298 TP2 native pairs with equal prompt, output, and cached lengths, median paired final-minus-takeover TTFT was +37.15 and −17.89 ms, respectively. Median paired end-to-end latency changed by +75.13 and −89.63 ms. [Raw receipts and checksums](pr5-recovery.md#formal-agentx-256k-results)

### Archived formal comparison

| TP | Engine | P90 E2E normalized interactivity (output tokens/s/user) | Input tokens/s/chip | Output tokens/s/chip | Actual KV hit (%) | Theoretical KV hit (%) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Native + LMCache | 15.92 | 32,105.11 | 280.34 | 89.62 | 96.06 |
| 1 | vLLM + Simple KV Offload | 53.66 | 39,992.77 | 365.52 | 94.24 | 95.94 |
| 2 | Native + LMCache | 11.86 | 21,646.81 | 188.91 | 89.76 | 95.76 |
| 2 | vLLM + Simple KV Offload | 53.05 | 36,530.15 | 331.35 | 94.83 | 96.32 |

Native actual KV hit rates were 4.61 percentage points below vLLM at TP1 and 5.07 points below at TP2. They were 6.43 and 6.00 points below replay theory. Compared with vLLM, native P90 interactivity was 70.3% lower at TP1 and 77.6% lower at TP2. Input throughput per chip was 19.7% and 40.7% lower. Output throughput per chip was 23.3% and 43.0% lower.

#### Observation and coverage

The client used seed `42` and dispatched for 1,800.000 s at both native widths. Each finalized turn had timing, final token and cache usage, trace blocks, and a positive-latency P90 sample. The theoretical block totals matched the harness. All four arms had zero errors or context-overflow skips.

| TP | Engine | Finalized / sent | Observation (s) | Chip-seconds | Input tokens | Cached input tokens | Output tokens | Theoretical hit / total blocks |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Native | 700 / 700 | 1,819.387376379 | 1,819.387376379 | 58,411,631 | 52,351,147 | 510,054 | 873,305 / 909,140 |
| 1 | vLLM | 837 / 837 | 1,819.132212561 | 1,819.132212561 | 72,752,129 | 68,558,464 | 664,926 | 1,086,537 / 1,132,567 |
| 2 | Native | 794 / 795 | 1,820.045293517 | 3,640.090587034 | 78,796,354 | 70,725,911 | 687,645 | 1,175,325 / 1,227,395 |
| 2 | vLLM | 1,260 / 1,260 | 1,804.876589299 | 3,609.753178598 | 131,864,832 | 125,046,272 | 1,196,076 | 1,978,892 / 2,054,481 |

Native TP1 engine counters matched finalized warmup and profiling SSE exactly. Native TP2 canceled one request at the 30-second grace deadline. That request had no exported raw row and was excluded from the score. TP2 whole-run engine counters exceeded finalized warmup and profiling SSE by 136,993 input, 7,483 output, and 136,993 cached input tokens. The audit found this gap consistent with the cancellation.

#### Effective server and cache settings

Native used 8/16 running-request slots, a 32,768-token batch limit, 262,144 context, and four-token MTP with model sampling defaults. Target GQA used `grouped-split`. At `--gpu-memory-utilization 0.88`, the automatic HBM prefix pools reported 16,384 GQA pages and 49 GDN checkpoint slots at TP1. TP2 reported 32,768 pages and 107 slots. The native GQA and draft caches used MXFP8. LMCache 0.5.8 reported `0.5.8+native-v5` over SLC3. [Native prefix cache](../../sequence-cache/docs/prefix-cache.md#checkpoint-compatibility-and-resume)

The sampled resident target GQA high-water was 16,384 of 16,384 pages at TP1 and 32,672 of 32,768 pages at TP2. The gauge counts resident prefix pages. Active requests and transfers can also hold page leases. See each native arm's `client/server_metrics_export.json` in the [run receipts](#run-receipts). [Resident page accounting](../../sequence-cache/src/prefix_residency.cpp#L742)<!-- prefix: "void PrefixR" -->

The archived replay payloads omitted temperature, top-k, and top-p. Native used checkpoint defaults (`temperature=1.0`, `top_k=20`, `top_p=0.95`). Both vLLM arms used `--generation-config vllm`, which selected vLLM defaults (`temperature=1.0`, `top_k=0`, `top_p=1.0`). The measurements compare those effective policies. [Run receipts](#run-receipts) · [vLLM default resolution](https://github.com/vllm-project/vllm/blob/81a8cb063e6247fe254d7caf7e98a6691d71022a/vllm/config/model.py#L1978)

At TP1, each engine used one GPU for the target and MTP draft. At TP2, native split the target across both ranks and ran the MTP draft on rank 0. The pinned vLLM TP2 configuration recorded tensor parallel size 2 for both the target and draft.

Across warmup, profiling, and drain, native reused 58,096,283 coherent target prompt tokens at TP1 and 84,306,125 at TP2. Read-only GQA reuse extended beyond the coherent span by 3,607,563 rows at TP1 and 4,106,343 at TP2. In these archived runs, each width read zero GQA and zero draft payload bytes from LMCache. Both widths wrote GQA and draft payloads, read GDN payloads, and recorded zero cache I/O errors. At TP2 the GQA and draft read-byte counters were zero on each rank. [Counter receipts](#run-receipts)

Both vLLM widths used four-token Qwen MTP, FlashInfer attention, FP8 E4M3 KV, and `SimpleCPUOffloadConnector`. GPU KV capacity was 112 GiB at TP1 and 128 GiB per rank at TP2. Both arms recorded CPU stores with zero external hits. All measured vLLM cache hits came from GPUs.

#### Run receipts

The native runs are under `artifacts/agentx-256k/b0596c25/campaign/runs/attempt-02/`. The independent reconciliation is `artifacts/agentx-256k/b0596c25/verification/audit-b0596c25.json`, SHA-256 `20d0bf903909acada7d494f63170805311bf2f556fe35a05009fe93da1cc81bc`. The vLLM receipts under `artifacts/agentx-256k/runs/` are from the previously measured runs.

The archived native dataset manifests have SHA-256 `b6605c6ebae6c731079e5edf7d441f290a794d239ef01092a114e4f4e939b703`. The archived vLLM manifests have SHA-256 `770b45c8e068db2fd4d9829f846f8443f5acd452be0d14d9f738b9f3122d71d6`. Only the cache key, creation time, and mapped byte count differ. The embedded replay metadata is byte-identical across all four runs, with SHA-256 `91644e1a1759069c2687f4c697796925fe32f6028b1f80c2e5dfdfc763bfd8b6`.

The historical scorer join matched 698 finalized turns at TP1 and 793 at TP2 by conversation, turn, and depth. Output lengths matched on every joined turn. Prompt lengths matched on 153 and 238 turns, respectively. The [recovery root](pr5-recovery.md#recover-archived-evidence) holds `ax/historical-formal-tp1-join.json` and `ax/historical-formal-tp2-join.json`, SHA-256 `f87ccac81906daefbf7ea95c0afa190855c6f9d6003c9ee02cfec1103f8f65a6` and `dd6eed24ce2c5db37b59558ec24e0f87dd6937e701b4a05b5ee760997626d6e3`.

The native run directories each contain `server-command.sh` and `lmcache-command.sh`. Each vLLM run directory contains `server/server-command.sh` and `server/live-argv.bin`.

For each native width, `measurement-counter-deltas.json` records the measured-window byte deltas. `sglang_cpp:lmcache_gqa_read_bytes_total` and `sglang_cpp:lmcache_draft_read_bytes_total` are zero in both files. `sglang_cpp:lmcache_gdn_read_bytes_total` is 13,548,879,872 at TP1 and 15,860,457,472 at TP2.

| Run directory | `score.json` SHA-256 | `run.sha256` SHA-256 |
| --- | --- | --- |
| `native-tp1/` | `5cfef92c7af992392d4ec846ce0fdb039a42b3fd2474904fce0e9e93fbf5e100` | `1a5ecd0024f01c9081e5877b8b3bab38b96470337a1d66bbe53f403d3b5fddfe` |
| `vllm-tp1/` | `5633e6b6cce333d3311e1ea4874a15115aa0f8626b1985255428f45d853ff5cb` | `86be678c2a3c44f9d6278f143bd5897bba09298d46c382e173ee79043e37ecaa` |
| `native-tp2/` | `22c4624f6eb1a8864508f66d9df1aad84e1571bda46a0278a7731c819857eaf2` | `c97d42587cccd55d8a3fac5a3a0ab4d437bb36d2a3dce0615295c0dde1ccbf9f` |
| `vllm-tp2/` | `c79f6d33492c2f1408559f817b5f1020a98c9f5131f78a582082df49fce38e2b` | `a37ddc962e4d830e236f29e397aa5621c47a8c51706eb803094e2397a8431424` |

## Prefix pool sizing diagnostics

Later historical B200 settings gave 93 GDN slots at TP1 and 293 at TP2. The `b0596c25` formal runs used 49 and 107 slots, respectively. [Allocator rules](../../sequence-cache/docs/prefix-cache.md#runtime-path)

The 420-second TP1 comparison held peak GPU memory at 162,162 MiB on one B200 and pinned both pool splits. The candidate moved from 16,384 to 15,387 target pages and from 93 to 121 GDN slots. Both arms kept 16,384 draft pages and filled their GDN slots. Peak leased target pages fell from 15,151 to 14,910, leaving 477 candidate pages through drain. Formal TP1 resident occupancy alone reached 16,384 pages.

The TP1 score moved from 243.14 to 246.20 output tokens/s/chip, 22.12 to 21.67 P90 interactivity, and 90.71% to 92.21% cache hit rate. In the final 120 seconds, 105 matched turns had the same payload after removing the random cache-bust marker and the same output. Prompt lengths differed by one to three tokens. Uncached prompt tokens fell from 651,719 to 564,295. Median time to first token rose from 847 to 1,156 ms and median end-to-end latency fell from 4,804 to 4,447 ms. LMCache evicted records in both arms and GDN checkpoint-equivalent reloads fell from 13 to 12.

The TP1 receipts are `ax/tp1-pool-study/comparison.json`, SHA-256 `009e9b11d4d827b42aa990cedb613e3976032404fbc4cfee63808071f276ca05`, and `ax/tp1-pool-study/payload-join.json`, SHA-256 `e6a46c601a73bb15f07cc1d16c2c7c8dddc50d2f204e12a5137706d1b059fb37`, in the [PR5 recovery root](pr5-recovery.md#recover-archived-evidence).

The 210-second TP2 comparison used two B200s, 16 lanes, MTP4, a 32,768-token batch limit, and `0.88` GPU memory utilization. Both arms used stock LMCache 0.5.8 LRU with a 128 GiB host arena. The candidate cut target pages from 32,768 to 31,744 and increased GDN slots from 293 to 321. Both kept 32,768 draft pages. During profiling and drain, both filled GDN and sampled resident target occupancy peaked at 31,464 and 30,513 pages, respectively.

The 22 finalized turns with byte-identical inputs reused 1,996,628 of 2,163,097 prompt tokens in each arm. Sampled output content differed. Both fixed long returns lost their exact GDN endpoints in HBM and LMCache on both ranks. They still reused independent GQA and draft rows and reported zero coherent cached tokens.

The TP2 comparison is recorded in `qualification/gdn-sizing-tp2/sizing-disposition.txt` in the [PR5 recovery root](pr5-recovery.md#recover-archived-evidence), SHA-256 `d07dadd476c17a7d9ff8f8d1502bf641c2fc56b57d7e1108a2b08ff2ac16852e`.

Keep the automatic split for this workload. Compare coherent reuse on identical inputs, check leased target pages through drain, and check exact GDN retention on every rank before trading pages for slots. Short sizing diagnostics leave the formal AgentX results unchanged.

[methodology]: https://inferencex.semianalysis.com/agentx/methodology
[leaderboard]: https://inferencex.semianalysis.com/zh/infx/inference/deepseek-v41-flash
[trace]: https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126-256k/blob/8fecd2fc56694469f758f0afbbb6335ad3043740/traces.jsonl
[corpus]: https://inferencex.semianalysis.com/agentx/cc-traces-weka-062126-256k
[client]: https://github.com/SemiAnalysisAI/InferenceX/blob/d490919c996b5169a3e9345ae3c64e32ccfba357/inferencex-e2e/docs/agentx-standalone.md
[scorer]: https://github.com/SemiAnalysisAI/InferenceX/blob/d490919c996b5169a3e9345ae3c64e32ccfba357/inferencex-e2e/infx/results/agentic/request_metrics.py
[offload]: https://github.com/vllm-project/vllm/blob/81a8cb063e6247fe254d7caf7e98a6691d71022a/vllm/config/vllm.py#L1231
[capacity]: https://github.com/vllm-project/vllm/blob/81a8cb063e6247fe254d7caf7e98a6691d71022a/vllm/config/cache.py#L412
