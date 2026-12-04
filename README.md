# sglang.cpp

sglang.cpp loads versioned native packages to serve Qwen3.8-27B-FP8 on one or two NVIDIA B200 GPUs. The Qwen build also supports offline token-ID generation. A separate composition targets DeepSeek-V4.1-Flash on four B200s. The launcher loads a local package manifest and manages package lifecycles.

## Build on the project host

On the Linux x86-64 project host, use the checkpoint at
`/data0/shared/Qwen3.8-27B-FP8` and the locked Pixi environment with GCC 15 and
CUDA 13.4. The build uses C++23 for both host and CUDA source. Run these commands
from the repository root in Bash.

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
host xmake build -P . -y sglang-generate
```

Use `host ./build/bin/sglang-generate --help` for token-ID generation and
`host ./build/bin/sglang-server --help` for serving options.

`sglang-server` builds the launcher and the [packages in its serving composition](docs/plugins.md#responsibilities-and-sources-of-truth). XMake writes
`build/bin/runtime.json` with the package versions and shared library paths
under `build/packages/`. `sglang-generate` writes its own manifest beside the
generator. Run `sglang-server --plugin-manifest PATH` to select a local
manifest. Relative library paths resolve from that manifest.

Install either executable with its manifest, package libraries, and public C
headers. External consumers can include these headers from `$install_prefix/include`.

```bash
host xmake install -P . -o "$install_prefix" sglang-server
host xmake install -P . -o "$install_prefix" sglang-generate
```

Configure `--qwen=n` for a CPU build with HTTP transport, service control, and
telemetry. It can serve runtime status and reports unavailable inference on
`/ready`. The lifecycle checks use a C++ compiler and Python 3.

```bash
xmake f -P . -y -p linux -a x86_64 -m release -o build/core --qwen=n
xmake build -P . sglang-server
xmake run -P . composition-lifecycle-check
xmake run -P . plugin-lifecycle-check
```

<a id="serve-token-ids-over-http"></a>

## Serve chat completions

Select the UUID of your reserved B200 and start the server in the same shell.

```bash
nvidia-smi -L
read -r -p 'Reserved B200 UUID: ' GPU_UUID
CUDA_VISIBLE_DEVICES="${GPU_UUID:?set the reserved B200 UUID}" \
    host ./build/bin/sglang-server
```

The server listens on `127.0.0.1:17384`. Send a streaming request from another shell.

```bash
curl --fail-with-body -N http://127.0.0.1:17384/v1/chat/completions \
    -H 'Content-Type: application/json' \
    --data-binary '{
        "model": "Qwen3.8-27B-FP8",
        "messages": [{"role": "user", "content": "Say hello in one sentence."}],
        "max_tokens": 64,
        "stream": true
    }'
```

To serve on two reserved B200s, set `GPU_UUIDS` to their comma-separated UUIDs in
rank order and run `CUDA_VISIBLE_DEVICES="$GPU_UUIDS" host ./build/bin/sglang-server --tp 2`.
Use `GET /server_info` to verify the effective configuration. [Server information](packages/api-protocols/docs/native-model-info.md#server-information)

The server reuses GPU-resident prefixes by default. The GPU memory fraction defaults to `0.92`.
Use `--gpu-memory-utilization` to set a different fraction. [Native prefix cache](packages/sequence-cache/docs/prefix-cache.md)

## Build and serve DeepSeek-V4.1-Flash

Build with XMake, CUDA 13.4, standalone NCCL, pinned CUTLASS and DeepGEMM, and the libpng and libjpeg development libraries. The build uses Python 3 to prepare the DeepGEMM header. The installed server is Python-free. The project host can use its existing Pixi packages for libpng and libjpeg. Use `--image-codec-prefix` if both libraries are installed under a custom prefix. Set `CUDA_ROOT`, `NCCL_ROOT` and `CUTLASS_ROOT` to their installation prefixes. Set `SGLANG_DEEPGEMM_ARCHIVE` to the pinned archive for offline builds. The build installs the server, runtime manifest and native plugins together. [DeepGEMM archive pin](core/deepgemm-index.lua#L6-L15)<!-- prefix: "local versio" -->

```bash
export SGLANG_DEEPGEMM_ARCHIVE=/absolute/path/to/deepgemm-44cba7d28066182852005c59052f035ebc18e211.tar.gz
bash tools/build.sh --deepseek-v41 --offline \
    --cuda "${CUDA_ROOT:?set the CUDA toolkit prefix}" \
    --nccl-prefix "${NCCL_ROOT:?set the NCCL prefix}" \
    --cutlass-prefix "${CUTLASS_ROOT:?set the CUTLASS prefix}" \
    --build-dir build/deepseek-v41 --install-dir build/deepseek-v41/install
```

Reserve four locally connected B200s. Set `GPU_UUIDS` to their comma-separated UUIDs in rank order. Start the server with the local DeepSeek checkpoint.

```bash
CUDA_VISIBLE_DEVICES="${GPU_UUIDS:?set four reserved B200 UUIDs}" \
    ./build/deepseek-v41/install/bin/sglang-server \
    --plugin-manifest ./build/deepseek-v41/install/bin/runtime.json \
    --checkpoint /data1/shared/dongwu.chen/DeepSeek-V4.1-Flash \
    --tp 1 --dp 4 --ep 4 --dep-mtp-steps 5
```

Wait for HTTP 200 from `http://127.0.0.1:17384/ready`. Check `/v1/models` for `DeepSeek-V4.1-Flash`. Send a streaming chat request from another shell.

```bash
curl --fail-with-body -N http://127.0.0.1:17384/v1/chat/completions \
    -H 'Content-Type: application/json' \
    --data-binary '{
        "model": "DeepSeek-V4.1-Flash",
        "messages": [{"role": "user", "content": "Say hello in one sentence."}],
        "reasoning_effort": "none",
        "max_tokens": 64,
        "stream": true,
        "stream_options": {"include_usage": true}
    }'
```

Check for a finish choice, terminal usage, and `[DONE]`. See the package guide for installation, serving modes, and qualification. [DeepSeek package guide](packages/model-deepseek-v41/docs/README.md)

## API and performance

- The default DeepSeek build accepts inline JPEG and PNG images and decoded RGB8 images through `image_url`. The default Qwen build accepts decoded RGB8 images and video. Qwen inline PNG and MP4 support uses the optional libpng and FFmpeg build. [Chat API](packages/api-protocols/docs/chat-serving.md)
- Text completions accept UTF-8 prompts and expose the benchmark token-ID API.
  [Text API](packages/api-protocols/docs/text-serving.md) · [Token-ID wire contract](packages/api-protocols/docs/text-serving.md#token-id-streaming-alias)
- See the HTTP guides for host lifecycle, discovery, readiness, and admission.
  [HTTP transport](packages/http-transport/docs/http-server.md) · [Qwen HTTP API](packages/api-protocols/docs/http-server.md)
- AgentX compares each native configuration against its pinned vLLM reference. [Model-specific benchmark contracts](docs/performance.md#agentx-performance-standard) · [Historical Qwen results](packages/model-qwen/docs/agentx-256k.md#timed-agentx-results) · [DeepSeek DEP4 runbook](docs/deepseek-v41-agentx.md)
- Find development commands in the [project guide](docs/development.md) and
  [Qwen package guide](packages/model-qwen/docs/development.md).
