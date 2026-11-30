# sglang.cpp

sglang.cpp composes versioned native packages to serve **Qwen3.8-27B-FP8** on
one or two NVIDIA B200 GPUs and run offline token-ID generation. The core
launcher loads the local package manifest and manages package lifecycles.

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

Native serves with GPU-resident prefix reuse by default. Pass an absolute
`--lmcache-socket` to opt into CPU offload. [Native prefix cache](packages/sequence-cache/docs/prefix-cache.md) · [LMCache setup](packages/sequence-cache/docs/serving/lmcache.md)

## API and performance

- The default build accepts text and decoded RGB8 images and video. Inline PNG
  and MP4 require the optional libpng and FFmpeg build. [Chat API](packages/api-protocols/docs/chat-serving.md)
- Text completions accept UTF-8 prompts and expose the benchmark token-ID API.
  [Text API](packages/api-protocols/docs/text-serving.md) · [Token-ID wire contract](packages/api-protocols/docs/text-serving.md#token-id-streaming-alias)
- See the HTTP guides for host lifecycle, discovery, readiness, and admission.
  [HTTP transport](packages/http-transport/docs/http-server.md) · [Qwen HTTP API](packages/api-protocols/docs/http-server.md)
- AgentX 256k compares native and pinned vLLM with GPU-resident prefix reuse
  on matching TP1 and TP2 devices. [Benchmark procedure](docs/performance.md#agentx-performance-standard) · [Archived results](packages/model-qwen/docs/agentx-256k.md#timed-agentx-results)
- Find development commands in the [project guide](docs/development.md) and
  [Qwen package guide](packages/model-qwen/docs/development.md).
