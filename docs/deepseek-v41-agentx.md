# DeepSeek-V4.1-Flash AgentX on four B200s

Formal local comparison: `/data1/shared/dongwu.chen/DeepSeek-V4.1-Flash`, four NV18-connected B200s, TP1/DP4/EP4, C64, 1,048,576-token context, full WEKA trace, real K5 DSpark, and automatic `0.92` KV sizing. See [AgentX performance standard](performance.md#agentx-performance-standard) and [DeepSeek architecture invariants](architecture.md#deepseek-v41-flash).

## Frozen inputs

| Input | Pin |
| --- | --- |
| Checkpoint & tokenizer | `/data1/shared/dongwu.chen/DeepSeek-V4.1-Flash`, alias `DeepSeek-V4.1-Flash`, base `314113f8a7dadb388215396ba5fbee2c610a04d6` |
| vLLM & router | `/data1/shared/dongwu.chen/environments/vllm-08c86d27333c/venv`, commit `08c86d27333cce0d8ac73c587e562394bf1ae0be`, wheel `0.34.1rc1.dev457+g08c86d273`, `vllm-router==0.1.17` |
| Reference recipe | `b200_agentx_dep` / `dep4_c66` (local run uses real K5 DSpark, not published InferenceX C66 synthetic 3.51 acceptance) |
| Replay harness | `agentx-harness==1.0.14` (`benchmarks/agentx/pixi.lock`) |
| Trace | `semianalysis_cc_traces_weka_062126`, rev `23f152f6f0f9399a85901b89a6458def0ef16729`, SHA-256 `29b6a19e751ff5230771519aab755f80a0f43a4ba9cf96b72d3a6a437ec99276` |

## Runtime and coverage invariants

- **Engine parity**: Match GPU UUID order (`1,4,5,7` mutual NV18), CPU placement, sampling, fresh resident prefix pools, and 1,048,576-token context. Leave `AGENTX_GPU_MEMORY_UTILIZATION` unset so both arms auto-size KV at `0.92` (verify `agentx-c64-auto-092` memory receipt).
- **Routing and cache**: Reference runs Rust `consistent_hash`, DP Engram, FP8/NVFP4 KV, 32,768 batch tokens, 128 slots/rank, `FULL_AND_PIECEWISE`, and 128-row prefix rewind. Native admits 24 active/rank, 64 waiters/rank, 32,768 target rows/rank, 64 HTTP active, 256-token pages (890 B/tok), and `min(hit, 140)` rewind. Both use probabilistic drafting and block rejection with adaptive verification disabled.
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

Confirm idle B200s `1,4,5,7` (`nvidia-smi -L`, `nvidia-smi topo -m`) and stage the trace via proxy before replaying offline:

```bash
export PATH="/data1/shared/dongwu.chen/bin:$PATH"
export CUDA_VISIBLE_DEVICES=GPU-9a94015a-6a0d-1ae1-82db-b6736b77562e,GPU-57c04c1a-9ae4-b231-f31a-5f4367e759a8,GPU-b79a7675-b3d5-9a92-e2c5-fa4769d6d281,GPU-3c08cbc3-d8b3-c723-c086-a775f6a17f2a
export AGENTX_SERVER_CPUS=0-17,48-65 AGENTX_CLIENT_CPUS=84-95
bash benchmarks/agentx/run-agentx.sh fetch-deepseek-v41
```

Start either the vLLM reference (ports 8000/8100; wait for `server_ready=http://127.0.0.1:8000`) or the installed native Release server (port 17384; require `/ready` 200 and verify `/server_info` reports `tensor_parallel=1`, `ep_size=4`, `mtp_steps=5`, `resident_prefix_cache=true`, `dep_prefix_rewind_rows=140`, `max_running_requests=64`, `effective_max_running_requests_per_dp=24`, `eager=false`, `batch_cuda_graphs=true`):

```bash
# Reference arm
server_log=$(mktemp "$PWD/artifacts/vllm-deepseek-v41-startup.XXXXXX.log")
bash benchmarks/agentx/serve-hbm.sh vllm-deepseek-v41 > "$server_log" 2>&1

# Native arm
server_log=$(mktemp "$PWD/artifacts/native-deepseek-v41-startup.XXXXXX.log")
bash benchmarks/agentx/serve-deepseek-v41.sh native-deepseek-v41 17384 \
    "$install_prefix/bin/sglang-server" "$install_prefix/bin/runtime.json" > "$server_log" 2>&1
```

Run formal replay (`arm=vllm` or `arm=native`, `server_url=http://127.0.0.1:8000` or `:17384`). For 1,200 s native screening, substitute `deepseek-v41-screen` and `--screen` for `deepseek-v41` and `--require-valid`:

```bash
run=$(mktemp -d "$PWD/artifacts/deepseek-v41-${arm}.XXXXXX")
AGENTX_SERVER_LOG="$server_log" bash benchmarks/agentx/run-agentx.sh deepseek-v41 \
    "$server_url" DeepSeek-V4.1-Flash "$run/replay" &&
python3 benchmarks/agentx/score.py "$run/replay" --chips 4 \
    --manifest "$run/replay/dataset-manifest.json" --require-valid > "$run/score.json"
```

## Latest verified results (auto 0.92 KV)

- **Formal 3,600 s comparison**: Both arms ran four NV18 B200s (`1,4,5,7`), full WEKA trace, 1M context, C64, real K5 DSpark, auto `0.92` KV (`page_capacity=123,146` on native), `submission_valid=true`, `issues=[]`, zero errors, and zero skipped turns. Native zero-DeepGEMM (`187cc6f3`) finalized `10,966` turns (`1,510,022,763` input / `11,057,357` output tokens over `3,620.62 s`), ahead of pinned vLLM (PR #11) by **`+0.93%` in output throughput** and **`+77.1%` (`1.77x`) in P90 interactivity**.

| Formal 3,600 s arm | Finalized | Input tok/s/B200 | Output tok/s/B200 | P90 tok/s/user | P90 TTFT / ITL (ms) | KV hit actual / theo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pinned vLLM (PR #11) | 10,852 | — | 756.492 | 44.704 | — | 95.676% / — |
| Native zero-DeepGEMM (`187cc6f3`) | 10,966 | 104,265.41 | 763.50 | 79.18 | 554.47 / 10.63 | 96.36% / 97.18% |

- **Formal steady-state and wave telemetry (`187cc6f3`)**: Second-half steady state (`S4–S6`) sustained `837.9` output tok/s/B200 (`803.7 / 829.1 / 881.0`); latency medians were `191.5 ms` TTFT and `7.53 ms` ITL (`1/TPOT` p50/p90/p99 = `132.8 / 173.3 / 220.2` tok/s). The run executed `155,733` waves (`23.25 ms/w` average; `19.50 ms/w` pure decode at `95.8%` GPU busy; `2,898.6` peak-Q2 output tok/s/B200). Full-60m C64 output is bounded by AgentX's `~13.53 s` closed-loop client think time (`avg_active_concurrency ~ 21/64`; see [L024](lessons.md#l024--single-rank-dep4-prefills-stalled-decode-behind-ep-barriers)).
- **1,200 s diagnostic screens**: Matched 1,200 s cohorts compare the first 1,200 s of pinned vLLM (finalized by 1,230 s; 4 right-censored) against prior native DeepGEMM screens and native zero-DeepGEMM (`187cc6f3`, `submission_valid=true`, 0 errors, `21.71 ms/w`).

| 1,200 s diagnostic | Finalized | Input tok/s/B200 | Output tok/s/B200 | P90 tok/s/user | P90 TTFT / ITL (ms) | KV hit actual / theo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pinned vLLM first cohort | 3,228 | 88,441.50 | 674.60 | 47.41 | — | 96.03% / — |
| Native control | 2,698 | 70,490.59 | 550.50 | 37.77 | 814.15 / 23.39 | 96.38% / 96.88% |
| Native composite | 2,688 | 69,416.08 | 548.33 | 38.58 | 737.85 / 23.01 | 96.21% / 96.81% |
| Native composite + adaptive index | 2,710 | 70,383.27 | 550.39 | 40.24 | 764.05 / 21.91 | 96.42% / 96.84% |
| Native zero-DeepGEMM (`187cc6f3`) | 3,228 | 88,352.50 | 672.89 | 77.33 | 661.11 / 10.87 | 95.98% / 96.86% |

In the 1,200 s screen, `187cc6f3` gains **`+22.3%` in output throughput** and **`+92.2%` in P90 interactivity** over the prior native baseline (`+63.1%` P90 interactivity over the vLLM first cohort).
