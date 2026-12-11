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

Build with CUDA 13.4, standalone NCCL, a pinned CUTLASS prefix or archive, and libpng/libjpeg (pass `--lmcache-disable` for Python-free serving):

```bash
bash tools/build.sh --deepseek-v41 --offline \
    --cuda "${CUDA_ROOT:?set CUDA prefix}" \
    --nccl-prefix "${NCCL_ROOT:?set NCCL prefix}" \
    --cutlass-prefix "${CUTLASS_ROOT:?set CUTLASS prefix}" \
    --build-dir build/deepseek-v41 --install-dir build/deepseek-v41/install
```

Reserve four locally connected B200s in rank order and launch TP1/DP4/EP4 with K5 DSpark:

```bash
CUDA_VISIBLE_DEVICES="${GPU_UUIDS:?set four B200 UUIDs}" \
    ./build/deepseek-v41/install/bin/sglang-server \
    --plugin-manifest ./build/deepseek-v41/install/bin/runtime.json \
    --checkpoint /data1/shared/dongwu.chen/DeepSeek-V4.1-Flash \
    --tp 1 --dp 4 --ep 4 --dep-mtp-steps 5
```

DeepSeek-V4.1 launches enable the standalone CPU-only LMCache `v0.5.9` shared disk KV pool by default. It writes asynchronously to a per-run directory under `/data0/shared/dongwu.chen/tmp` capped at `free_data0 / 2`, removes the directory on exit, and never reuses it across restarts. Pass `--lmcache-disable` to run HBM-only.

Wait for HTTP 200 on `GET /ready` and verify `DeepSeek-V4.1-Flash` on `GET /v1/models`. Then stream `POST /v1/chat/completions` with `"stream": true` and `"stream_options": {"include_usage": true}`.

## Documentation

- [Architecture invariants](docs/architecture.md) — Qwen3.8, DeepSeek-V4.1 DEP4, prefix cache, graphs, and HTTP contracts.
- [Versioned plugins](docs/plugins.md) — Nine-plugin V2 map, C11 ABI, hot-reload, partitioning, and extension governance.
- [Development guide](docs/development.md) — Isolated builds, pre-commit rules, header placement, fixtures, and plugin size limits.
- [Performance standard](docs/performance.md) — AgentX rules, short comparisons, streaming metrics, and operator qualification.
- [Qwen AgentX 256k](packages/model-qwen/docs/agentx-256k.md) · [DeepSeek AgentX DEP4](docs/deepseek-v41-agentx.md) · [Pinned vLLM environment](benchmarks/vllm/README.md)
- [Development lessons](docs/lessons.md) — Active lessons L001–L024.
