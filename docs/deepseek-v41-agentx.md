# DeepSeek-V4.1-Flash AgentX on four B200s

Formal local qualification: `/data1/shared/dongwu.chen/DeepSeek-V4.1-Flash`, four NV18-connected B200s on NUMA-aligned GPU quads (`0,1,2,3` or `4,5,6,7`; prior C64 parity used `1,4,5,7`), **TP4** (`tp=4, dp=1, ep=1`), **TEP4** (`tp=4, dp=1, ep=4`), and **DEP4** (`tp=1, dp=4, ep=4`), `64` max concurrency per DP instance (`64` for TP4/TEP4, `256` for DEP4), 1,048,576-token context, official CUTLASS `v4.9.0`, full WEKA trace, real K5 DSpark, and automatic `0.92` KV sizing. Interactive 10-chart dark-mode report: `benchmarks/agentx/deepseek_v41_report.html`. See [AgentX performance standard](performance.md#agentx-performance-standard) and [DeepSeek architecture invariants](architecture.md#deepseek-v41-flash).

## Frozen inputs

| Input | Pin |
| --- | --- |
| Checkpoint & tokenizer | `/data1/shared/dongwu.chen/DeepSeek-V4.1-Flash`, alias `DeepSeek-V4.1-Flash`, base `314113f8a7dadb388215396ba5fbee2c610a04d6` |
| vLLM & router | `/data1/shared/dongwu.chen/environments/vllm-08c86d27333c/venv`, commit `08c86d27333cce0d8ac73c587e562394bf1ae0be`, wheel `0.34.1rc1.dev457+g08c86d273`, `vllm-router==0.1.17` |
| Reference recipe | `b200_agentx_dep` / `dep4_c66` (local run uses real K5 DSpark, not published InferenceX C66 synthetic 3.51 acceptance) |
| Replay harness | `agentx-harness==1.0.14` (`benchmarks/agentx/pixi.lock`) |
| CUTLASS headers | Official NVIDIA CUTLASS `v4.9.0` (`0383f97e16189dd5872503395e2f9be7dcf26c3f`, `cutlass-4.9.0.tar.gz`) |
| LMCache L2 pool | Standalone CPU-only LMCache `v0.5.9` (`1f3b3a4732d912fb91d93828f83f2e374a234671`, `/data1/shared/dongwu.chen/environments/lmcache-0.5.9`) |
| Trace | `semianalysis_cc_traces_weka_062126`, rev `23f152f6f0f9399a85901b89a6458def0ef16729`, SHA-256 `29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276` |

## Runtime and coverage invariants

- **Engine parity**: Use NUMA-aligned mutual NV18 B200 quads (`0,1,2,3` on NUMA0 or `4,5,6,7` on NUMA1; prior C64 vLLM parity used `1,4,5,7`) with matching GPU UUID order, CPU placement, sampling, fresh resident prefix pools, and 1,048,576-token context. Leave `AGENTX_GPU_MEMORY_UTILIZATION` unset so both arms auto-size KV at `0.92`.
- **Topologies and cache**: Native supports **TP4** (`tp=4, dp=1, ep=1`, `max_active=64`), **TEP4** (`tp=4, dp=1, ep=4`, `max_active=64`), and **DEP4** (`tp=1, dp=4, ep=4`, `max_active=256`), admitting up to `64` active requests and `128` waiters per DP instance (`32,768` target rows/DP), 256-token pages (890 B/tok), and `min(hit, 140)` rewind. Reference vLLM runs Rust `consistent_hash`, DP Engram, FP8/NVFP4 KV, 32,768 batch tokens, 128 slots/rank, `FULL_AND_PIECEWISE`, and 128-row prefix rewind. Both use probabilistic drafting and block rejection with adaptive verification disabled.
- **Workload & formal gate**: All 393 traces, seed 42, 25–75% starts, `first_turn_prefix` busting, 10 warmups/lane (1,800 s grace), 3,600 s dispatch + 30 s drain. Stream Chat Completions with `ignore_eos`, `stream_options.include_usage`, `X-Correlation-ID`, and default high-effort thinking; emit `usage.prompt_tokens_details.cached_tokens` before `[DONE]`. Formal validity requires `submission_valid: true`, TTFT/ITL through 3,420 s, and ≤10% error rate.

## Numerical acceptance

Pass independent operator checks and teacher-forced held-out top-20 logprob checks (`packages/model-deepseek-v41/tests/production_oracle.py`, ≥12 shared tokens/step, peak ≤0.5 nats, mean ≤0.25 nats; see [L017](lessons.md#l017--golden-generation-missed-held-out-score-failures)) before screening.

| Operator | Acceptance criteria |
| --- | --- |
| Sparse prefill (pre-quant) | vs. FP32 reference: per-element abs `<8e-4` or rel `<3.01/128`; cosine diff `≤1e-5` (FlashMLA) / `≤7e-6` (vLLM). |
| Fused E4M3 | Dequantized normal inputs: abs `<1.1e-3` or rel `<1.01/8`; cosine diff `≤1e-3`. |
| FP8/FP4 GEMM | vs. original BF16 operands: `calc_diff <0.001` (FP8×FP8), `<0.01` (FP8×FP4), `<0.02` (FP4×FP4). |
| MegaMoE SM100 | Emulated `calc_diff <1e-5` aggregate, `<1e-4` max/token, `<2e-3` vs. FP64; exact outputs and receive counts on exact-input/replay cases. |

## Host setup, launch, and replay

Confirm an idle NUMA-aligned B200 quad (`0,1,2,3` or `4,5,6,7` via `nvidia-smi -L` and `nvidia-smi topo -m`) and stage the trace via proxy before replaying offline:

```bash
export PATH="/data1/shared/dongwu.chen/bin:$PATH"
export CUDA_VISIBLE_DEVICES=0,1,2,3
export AGENTX_SERVER_CPUS=0-47 AGENTX_CLIENT_CPUS=48-63
bash benchmarks/agentx/run-agentx.sh fetch-deepseek-v41
```

Start either the vLLM reference (ports 8000/8100; wait for `server_ready=http://127.0.0.1:8000`) or the installed native Release server (port 17384, selecting `--topology tp4|tep4|dep4`; native enables the standalone CPU-only LMCache `v0.5.9` shared disk KV pool by default—pass `--lmcache-disable` for HBM-only runs; require `/ready` 200 and verify `/server_info` reports matching `tensor_parallel`/`ep_size`, `mtp_steps=5`, `resident_prefix_cache=true`, `dep_prefix_rewind_rows=140`, `max_running_requests` (`64` for TP4/TEP4, `256` for DEP4), `effective_max_running_requests_per_dp=64`, `eager=false`, `batch_cuda_graphs=true`, and `lmcache.enabled=true`/`lmcache.ready=true` when enabled):

```bash
# Reference arm
server_log=$(mktemp "$PWD/artifacts/vllm-deepseek-v41-startup.XXXXXX.log")
bash benchmarks/agentx/serve-hbm.sh vllm-deepseek-v41 > "$server_log" 2>&1

# Native arm (--topology tp4 | tep4 | dep4)
server_log=$(mktemp "$PWD/artifacts/native-deepseek-v41-startup.XXXXXX.log")
bash benchmarks/agentx/serve-deepseek-v41.sh native-deepseek-v41 17384 \
    "$install_prefix/bin/sglang-server" "$install_prefix/bin/runtime.json" \
    --topology dep4 > "$server_log" 2>&1
```

Run formal replay (`arm=vllm` or `arm=native`, `server_url=http://127.0.0.1:8000` or `:17384`). Render the single-file dark-mode 10-chart HTML report (`benchmarks/agentx/deepseek_v41_report.html`) with `benchmarks/agentx/render_report.py`:

```bash
run=$(mktemp -d "$PWD/artifacts/deepseek-v41-${arm}.XXXXXX")
AGENTX_SERVER_LOG="$server_log" bash benchmarks/agentx/run-agentx.sh deepseek-v41 \
    "$server_url" DeepSeek-V4.1-Flash "$run/replay" &&
python3 benchmarks/agentx/score.py "$run/replay" --chips 4 \
    --manifest "$run/replay/dataset-manifest.json" --require-valid > "$run/score.json"
```

## Latest verified results (auto 0.92 KV)

- **Sealed 3,600 s 4-GPU qualification (NUMA0 GPUs `0,1,2,3`, auto `0.92` KV, CUTLASS `v4.9.0`)**: All three topologies passed `submission_valid=true` on the full WEKA trace (`1M` context, real K5 DSpark); full interactive telemetry is embedded in `benchmarks/agentx/deepseek_v41_report.html`.

| Sealed 3,600 s config (commit) | Out tok/s/chip | In tok/s/chip | P90 E2E tok/s/user | P90 TTFT / ITL (ms) | KV hit act / theo | Turns (err) | Pages/rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `TP4 · c=8` (`ac085115`) | 105.78 | 14,357.9 | 168.66 | 328.2 / 4.88 | 97.43% / 97.73% | 1,367 (0) | 144,558 |
| `TEP4 · c=24` (`1cf85aea`) | 263.55 | 42,508.9 | 128.68 | 373.8 / 6.20 | 97.32% / 97.80% | 3,821 (0) | 144,147 |
| `DEP4 · c=128` HBM-only (`d2984cd6`) | 1,333.65 | 166,219.5 | 66.04 | 846.1 / 12.25 | 96.45% / 96.93% | 18,404 (1) | 112,989 |
| `DEP4 · c=128` LMCache `v0.5.9` (`082c5b54`) | **1,338.29** | **167,273.28** | **68.44** | **785.78 / 11.88** | **96.57% / 96.94%** | **18,522 (0)** | 112,920 |

- **LMCache `v0.5.9` `DEP4 · c=128` qualification (`082c5b54`, NUMA0 GPUs `0,1,2,3`, auto `0.92` KV, `112,920` pages/rank)**: Passed `submission_valid=true` with `0` errors across `18,522` finalized turns, improving every headline metric over the sealed HBM-only baseline (`d2984cd6`): `+0.35%` output throughput (`1,338.29` tok/s/chip), `+0.63%` input throughput (`167,273.28` tok/s/chip), `+3.63%` P90 E2E interactivity (`68.44` tok/s/user), `−7.13%` P90 TTFT (`785.78 ms`), `−3.00%` P90 ITL (`11.88 ms`), and `96.57% / 96.94%` KV hit (`99.62%` of theoretical). Runtime telemetry recorded `543,237` pages offloaded (`113.55 GiB` on `/data0` NVMe against the `2.765 TiB` cap), `16,672` pages (`4.27M` tokens) asynchronously reloaded across `108,646` HBM evictions and cross-DP misses, `l1_used_bytes=0`, `0 MiB` GPU memory in the LMCache daemon, `0` offload/load errors, and clean `16 s` exit deletion.
- **Qualification notes**: On `TP4 · c=8`, the closed-loop trace spends `79.63%` in client think time, capping even a `0 ms` GPU at `132.83` out tok/s/chip; native reaches `79.6%` of that ceiling at `95.5–96.2%` GPU busy. On HBM-only `DEP4 · c=128` (`d2984cd6`), the peak 10-minute slice reached `1,471.77` out tok/s/chip, `1/ITL90 = 81.63` tok/s, and the single transport error (`0.0054%`) stayed far below the `10%` validity limit.
- **Prior C64 DEP4 vs. pinned vLLM (3,600 s, GPUs `1,4,5,7`, auto `0.92` KV)**: Both arms passed `submission_valid=true` with zero errors (`page_capacity=123,146` native). Native zero-DeepGEMM (`187cc6f3`) finalized `10,966` turns (`104,265.41` in / `763.50` out tok/s/B200, P90 `79.18` tok/s/user, `554.47 / 10.63 ms` TTFT/ITL, `96.36% / 97.18%` KV hit), ahead of pinned vLLM PR #11 (`10,852` turns, `756.492` out tok/s/B200, P90 `44.704` tok/s/user, `95.676%` KV hit) by **`+0.93%` output throughput** and **`+77.1%` (`1.77x`) P90 interactivity** (see [L024](lessons.md#l024--single-rank-dep4-prefills-stalled-decode-behind-ep-barriers)).
