# Qwen3.8-27B-FP8 AgentX 256k benchmark

Formal AgentX profiles compare native Release and pinned vLLM on `Qwen3.8-27B-FP8` over 1,800 s of dispatch (+ 30 s drain) on NVIDIA B200. See [AgentX performance standard](../../../docs/performance.md#agentx-performance-standard), [Architecture invariants](../../../docs/architecture.md#qwen38-27b-fp8), and [Pinned vLLM environment](../../../benchmarks/vllm/README.md).

## Frozen inputs

| Input | Identity |
| --- | --- |
| Checkpoint & tokenizer | `/data0/shared/Qwen3.8-27B-FP8` matching `Qwen/Qwen3.8-27B-FP8` rev `c3a462cc3d38cf351f3b26cbd763469eeb74ef81` (81 files, 1,606 safetensors across 64 layer shards + `outside.safetensors` + `mtp.safetensors`, 30.89 GB, 262,144 ctx) |
| Pinned vLLM | `/data1/shared/dongwu.chen/environments/vllm-81a8cb063e62`, commit `81a8cb063e6247fe254d7caf7e98a6691d71022a`, wheel `0.34.0rc1.dev787+g81a8cb063` |
| Trace | `semianalysisai/cc-traces-weka-062126-256k`, rev `8fecd2fc56694469f758f0afbbb6335ad3043740`, SHA-256 `e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef` (393 trajectories, 68,266 requests, max 255,999 tokens) |
| Replay & scoring | `agentx-harness==1.0.14` (`benchmarks/agentx/pixi.lock`); InferenceX scorer rev `d490919c996b5169a3e9345ae3c64e32ccfba357` |

## Run matrix and execution

Match physical GPU UUIDs, rank order, CPU sets, GPU-resident prefix reuse, 262,144 ctx, 32,768 batch limit, and MTP4 across each native/vLLM pair. Native uses `gpu_memory_utilization=0.92` (`GET /server_info`); vLLM uses FlashInfer, FP8 E4M3 KV, APC on, CPU offload off, `--generation-config vllm`, and 112 GiB (TP1) or 128 GiB/rank (TP2) GPU KV. Replay uses seed 42, 25–75% starts, `first_turn_prefix` busting, and 10 warmups/lane.

| TP | Physical GPUs (rank order) | NUMA | Server CPUs | Client CPUs | Lanes |
| ---: | --- | ---: | --- | --- | ---: |
| 1 | B200 6 (`GPU-d4d87d81-ea84-5dd0-7167-3e1c48fde29b`) | 1 | `72-81` | `82-83` | 8 |
| 2 | B200 1 (`GPU-9a94015a-...`), B200 2 (`GPU-7e25f95a-...`) | 0 | `12-21,24-33` | `22-23,34-35` | 16 |

Start fresh unprofiled servers from the repository root (`SERVED_MODEL` is `Qwen3.8-27B-FP8` for native, `benchmark` for vLLM; stage trace at `/data1/shared/dongwu.chen/cache/agentx-256k-client/traces.jsonl` via `http://127.0.0.1:12233` before running offline):

```bash
# Launch native or pinned vLLM
CUDA_VISIBLE_DEVICES="$GPU_UUIDS" taskset --cpu-list "$SERVER_CPUS" \
    bash benchmarks/agentx/serve-hbm.sh native "$TP" "$PORT" "$SERVER_BIN" "$RUNTIME_MANIFEST"
CUDA_VISIBLE_DEVICES="$GPU_UUIDS" taskset --cpu-list "$SERVER_CPUS" \
    bash benchmarks/agentx/serve-hbm.sh vllm "$TP" "$PORT"

# Replay and score
taskset --cpu-list "$CLIENT_CPUS" bash benchmarks/agentx/run-agentx.sh \
    "$TP" "$SERVER_URL" "$SERVED_MODEL" "$RUN_DIR" &&
python3 benchmarks/agentx/score.py "$RUN_DIR" --chips "$TP" \
    --manifest "$RUN_DIR/dataset-manifest.json"
```

## Scoring and evidence

Score finalized profiling turns with transport success, finish choice, `[DONE]`, and final usage over `[first_start, last_end]` (including 30 s drain). Seal commands, effective settings, digests, topology, raw SSE, exports, dataset manifest, and phase-boundary `/metrics` under `artifacts/agentx-256k/`.

- **P90 E2E interactivity (tok/s/user)**: Reciprocal of linearly interpolated P90 request end-to-end seconds per output token.
- **Input / output tok/s/chip**: Server-reported prompt (including cached) or completion tokens divided by observation span and chip count.
- **Actual / theoretical KV hit (%)**: Sum of `cached_tokens / prompt_tokens` (counted once logically at TP2) vs. replay hit / total 64-token trace blocks over finalized turns.

## Latest verified native results (`a675249c`)

Both formal 1,800 s (+ 30 s drain) runs used native Release `a675249c`, `gpu_memory_utilization=0.92`, full coverage, `submission_valid=true`, and zero errors, cancellations, overflows, or exclusions. TP1 ran on B200 6, raising P90 interactivity by **`+17.6%`** over `4c6ca420`. TP2 ran on NV18 B200 2 & 3 on NUMA 0 (`99.88%` MNNVL one-shot; GPU 1 was occupied), raising output throughput by **`+4.1%`** over `4c6ca420`.

| Arm | Finalized / sent | P90 tok/s/user | Input tok/s/chip | Output tok/s/chip | Actual / theo KV | Output tokens | Span (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TP1 (`4c6ca420`) | 839 / 839 | 50.21 | 40,542.38 | 367.658 | 92.58% / 95.96% | 662,226 | 1,801.20 |
| TP1 (`a675249c`) | 838 / 838 | 59.05 | 40,090.89 | 366.91 | 92.96% / 95.95% | 666,936 | 1,817.69 |
| TP2 (`4c6ca420`) | 1,267 / 1,267 | 53.81 | 36,507.87 | 330.23 | 95.03% / 96.35% | 1,197,746 | 1,813.51 |
| TP2 (`a675249c`) | 1,320 / 1,320 | 51.28 | 37,708.27 | 343.70 | 94.49% / 96.24% | 1,248,334 | 1,816.04 |

Reproduce these qualified baselines from Git commits `a675249c` and `4c6ca420` using the frozen inputs and commands above.
