# sglang.cpp

`sglang.cpp` is a C++23 and CUDA C++ inference engine for `Qwen3.8-27B-FP8` on one or two NVIDIA B200 GPUs and `DeepSeek-V4.1-Flash` on four B200s. A single thin `sglang-server` host binary loads all-dynamic V2 `.so` plugins from a trusted local `runtime.json` manifest (`--plugin-manifest`). The repository provides nine dynamic plugins (`runtime-cuda`, `tokenizer-codec`, `kvcache-lmcache`, `ops-qwen`, `ops-deepseek-v41`, `model-qwen`, `model-deepseek-v41`, `inference-engine`, and `serving-http`) composed per build target.

## Build Qwen3.8-27B-FP8 on the project host

Use `/data0/shared/Qwen3.8-27B-FP8` and the locked Pixi environment (GCC 15, CUDA 13.4) from the repository root:

```bash
export PATH="/data1/shared/dongwu.chen/bin:$PATH"
host() {
    pixi run --locked --manifest-path /data1/shared/dongwu.chen/pixi.toml \
        --environment default "$@"
}

bash tools/toolchain-xmake.sh --install
host bash -c 'xmake f -P . -y -p linux -a x86_64 -m release -o build \
    --qwen=y --cuda="$CONDA_PREFIX"'
host xmake build -P . -y sglang-server
```

XMake writes `build/bin/runtime.json` with pinned plugin versions and relative `.so` paths under `build/packages/`. Pass `--plugin-manifest PATH` to select another manifest, or install `sglang-server`, its manifest, dynamic plugins, and public C headers:

```bash
host xmake install -P . -o "$install_prefix" sglang-server
```

## CPU-only minimal build and tests

Configure `--qwen=n --deepseek-v41=n` to build `sglang-server` with a minimal `[serving-http]` manifest:

```bash
xmake f -P . -y -p linux -a x86_64 -m release -o build/core \
    --qwen=n --deepseek-v41=n
xmake build -P . -y sglang-server
```

Run the V2 plugin runtime and architecture contract suites against the CPU build:

```bash
SGLANG_BUILD_DIR=build/core host pytest \
    tests/test_plugin_runtime_v2.py \
    tests/test_plugin_architecture_contract.py
```

Run the live HTTP API contract and inference accuracy suites against a running server:

```bash
SGLANG_TEST_BASE_URL=http://127.0.0.1:17384 host pytest \
    tests/test_http_api_contract.py \
    tests/test_inference_accuracy.py
```

## Serve Qwen3.8-27B-FP8

Set `GPU_UUID` to a reserved B200 (or comma-separated `GPU_UUIDS` in rank order with `--tp 2`). The server listens on `127.0.0.1:17384`, enables GPU-resident prefix reuse, and defaults to `--gpu-memory-utilization 0.92` and `--mtp-steps 4`:

```bash
CUDA_VISIBLE_DEVICES="${GPU_UUID:?set reserved B200 UUID}" \
    host ./build/bin/sglang-server
```

```bash
curl --fail-with-body -N http://127.0.0.1:17384/v1/chat/completions \
    -H 'Content-Type: application/json' \
    --data-binary '{"model":"Qwen3.8-27B-FP8","messages":[{"role":"user","content":"Say hello in one sentence."}],"max_tokens":64,"stream":true}'
```

Inspect effective settings on `GET /server_info`, readiness on `GET /ready`, and loaded plugins on `GET /_runtime`.

## Runtime control and hot-reload

Send `SIGHUP` to reload the active `runtime.json` manifest incrementally while unchanged plugins stay resident. Use `POST /_runtime/reload`, `POST /_runtime/plug`, and `POST /_runtime/unplug` for local manifest reloads and dynamic plugin plug or unplug. See [Versioned plugins](docs/plugins.md) for the nine-plugin map, C11 ABI contract, plugin partitioning rules, and extension governance.

## Build and serve DeepSeek-V4.1-Flash

Build with CUDA 13.4, standalone NCCL, a pinned CUTLASS prefix or archive, and libpng/libjpeg.

```bash
bash tools/build.sh --deepseek-v41 --offline \
    --cuda "${CUDA_ROOT:?set CUDA prefix}" \
    --nccl-prefix "${NCCL_ROOT:?set NCCL prefix}" \
    --cutlass-prefix "${CUTLASS_ROOT:?set CUTLASS prefix}" \
    --build-dir build/deepseek-v41 --install-dir build/deepseek-v41/install
```

DEP4, TP4, and TEP4 enable two independent uses of host memory by default.

- **Engram weights.** All four GPUs share two tables in host memory (about 189 GiB total). The loader checks for 32 GiB of spare RAM system-wide and on the selected NUMA node when placement is fixed. The driver selects the page size for CUDA virtual memory mappings. Use `--no-engram-host-offload` or `--engram-host-offload=false` to shard the tables across GPU memory. The bare `--engram-host-offload` flag enables host placement. The launcher also accepts a boolean value (`true`, `false`, `1`, `0`, `on`, `off`). Use a space or `=` before the value.
- **Prefix KV cache.** Standalone CPU-only LMCache `v0.5.9` stores reusable KV pages directly in shared DRAM. At 80% DRAM occupancy, LMCache moves the least recently used pages to disk until occupancy falls to 70%. On a disk hit, LMCache reads the page through a temporary DRAM buffer and keeps the cached copy on disk. Pass `--lmcache-disable` to disable the LMCache daemon and both tiers. This leaves Engram placement unchanged.

LMCache requires Python and a tmpfs at `/dev/shm`. It sets both capacity limits at startup. Each tier needs room for at least one 229,376-byte slot. Fatal spill failures stop the daemon and clear `lmcache.ready`.

| Tier | Default capacity | `sglang-server` options |
| --- | --- | --- |
| DRAM | Half the smaller of Linux `MemAvailable` and remaining cgroup memory. Free space in `/dev/shm` also limits capacity after a reserve of 5% of that space or 1 GiB, whichever is smaller. | Use `--lmcache-dram-gb N` to reduce the cap in GiB. |
| Disk | Half the free space on the selected filesystem, rounded down to whole slots and capped at 262,144 slots (56 GiB). The default directory is `/data0/shared/dongwu.chen/tmp`. | Use `--lmcache-disk-dir PATH` to select the directory. Use `--lmcache-disk-gb N` to reduce the cap in GiB. |

Remove `--lmcache-staging-gb` from existing launch commands. The server rejects this retired option.

### Launch DEP4 through the llm-d gateway

Set `GPU_UUIDS` to the B200 UUIDs for GPUs 0–3 or 4–7 on one NUMA node in rank order, separated by commas. Run the installer even if you have the earlier loopback build. It pins the llm-d endpoint picker (EPP) `llm-d-epp-1.1.0-loopback-trailers` and Envoy `1.40.2`. The launcher verifies both binaries before starting TP1/DP4/EP4 with K5 DSpark.

To limit the allowed CPU list, export `AGENTX_SERVER_CPUS` before launch.

```bash
bash benchmarks/agentx/install-llmd.sh
CUDA_VISIBLE_DEVICES="${GPU_UUIDS:?set four B200 UUIDs}" \
    bash benchmarks/agentx/serve-deepseek-v41.sh native-deepseek-v41 \
    ./build/deepseek-v41/install/bin/sglang-server \
    ./build/deepseek-v41/install/bin/runtime.json --topology dep4
```

The launcher groups allowed CPU threads by physical core and orders cores by their lowest allowed CPU ID. With at least eight physical cores, EPP gets the last two cores and Envoy gets the preceding two, including all allowed sibling threads on each core. The native server and LMCache share the remaining cores. With fewer cores or unavailable topology, all roles share the full allowed CPU list and the launcher logs the reason in `cpu_sharing`.

Wait for `gateway_ready=1` and `server_ready=http://127.0.0.1:17384`. Use this Envoy URL for AgentX. Keep the next seven loopback ports private. One `sglang-server` process serves ranks 0–3 on ports 17385–17388. The picker uses ports 17389–17391 for gRPC, health, and metrics.

Reuse the same `X-Correlation-ID` header value across turns for session affinity. Omit `data_parallel_rank`. For new sessions, the picker weighs active request counts and estimated pending prefill rows, including queued and staging requests. Envoy forwards response bodies directly to clients. The picker uses internal response trailers to track completion without receiving generated text.

Starting `sglang-server` directly bypasses the gateway. Each DEP4 port selects one rank, starting with rank 0 at `--port`. Direct serving can run without Python with `--lmcache-disable`. The [native DEP4 gateway launcher](docs/deepseek-v41-agentx.md#native-dep4-gateway) still requires Python.

Wait for HTTP 200 on `GET /ready`. Verify `DeepSeek-V4.1-Flash` on `GET /v1/models`. With the defaults, check `GET /server_info` for `engram_offload.enabled=true`, `lmcache.storage="dram_disk"`, and `lmcache.ready=true`. Read `lmcache.dram_capacity_bytes` and `lmcache.disk_capacity_bytes` for the effective capacities. Then stream `POST /v1/chat/completions` with `"stream": true` and `"stream_options": {"include_usage": true}`.

The [official DeepSeek AgentX DEP4 run](docs/deepseek-v41-agentx.md) on `05115c69` passed validation at concurrency 128 over 3,600 seconds. P90 time to first token was 753.60 ms and P90 inter-token latency was 12.360 ms. Output throughput reached 1,325.50 tokens per second per GPU.

## Documentation

- [Architecture invariants](docs/architecture.md) — Qwen3.8, DeepSeek-V4.1 DEP4, prefix cache, graphs, and HTTP contracts.
- [Versioned plugins](docs/plugins.md) — Nine-plugin V2 map, C11 ABI, hot-reload, partitioning, and extension governance.
- [Development guide](docs/development.md) — Isolated builds, pre-commit rules, header placement, fixtures, and plugin size limits.
- [Performance standard](docs/performance.md) — AgentX rules, short comparisons, streaming metrics, and operator qualification.
- [Qwen AgentX 256k](packages/model-qwen/docs/agentx-256k.md) · [DeepSeek AgentX DEP4](docs/deepseek-v41-agentx.md) · [Pinned vLLM environment](benchmarks/vllm/README.md)
- [Development lessons](docs/lessons.md) — Active lessons L001–L024.
