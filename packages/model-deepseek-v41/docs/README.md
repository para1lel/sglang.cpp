# DeepSeek-V4.1-Flash serving

## Responsibilities and sources of truth

`model-deepseek-v41` loads the text checkpoint and exports `sglang.model` and `sglang.model.batch` from one runtime instance. It links the DeepSeek CUDA operators and uses `sglang.parallel.dep` for placement and exchange. The shared protocol and scheduler packages own HTTP requests and rank admission. [Plugin composition](../../../docs/plugins.md#responsibilities-and-sources-of-truth) · [Checkpoint and layouts](../../../docs/research/deepseek-v41-model.md#checkpoint-and-memory)

## Runtime path

Follow the [host build and streaming request](../../../README.md#build-and-serve-deepseek-v41-flash). The build uses `--qwen=n --deepseek-v41=y` and generates a `runtime.json` beside `sglang-server`.

From that configuration, use the same `host` helper to install the server. Set `install_prefix` to a writable installation directory.

```bash
host xmake install -P . -o "$install_prefix" sglang-server
host "$install_prefix/bin/sglang-server" --help
```

The installed launcher reads the adjacent manifest and lists the DeepSeek options. Use the installed executable in the same launch command. Omit `--plugin-manifest` to use the adjacent manifest. [Manifest selection](../../../docs/plugins.md#load-drain-and-update)

The deployment uses tensor parallelism 1, data parallelism 4, and expert parallelism 4. Use `--dep-mtp-steps 5` for DSpark or `--dep-mtp-steps 0` to load the target alone. The DEP scheduler runs eagerly without CUDA graph capture. [Supported model arguments](../src/runtime.cpp#L68)<!-- prefix: "void apply(S" --> · [Eager scheduler setup](../../generation-scheduler/src/scheduler_service.cpp#L31)<!-- prefix: "config_.eage" --> · [Scheduler and replay limits](../../generation-scheduler/docs/batch-admission.md#deepseek-dep4-admission)

## Constraints and failure behavior

Use a local DeepSeek-V4.1-Flash checkpoint and compatible B200 devices in one host. The parser names for reasoning and tool calls are `deepseek_v41`. The maximum configured context is 1,048,576 tokens. Chat accepts text and supports non-strict function tools with `auto` and `none` choices. [Checkpoint identity](../../../docs/deepseek-v41-agentx.md#frozen-inputs)

Check the startup diagnostic if the manifest, checkpoint, or visible GPU group is rejected. Wait for `/ready` before sending requests. Use `/server_info` to inspect the effective settings and `/v1/loads` for rank load. [HTTP readiness](../../http-transport/docs/http-server.md#readiness) · [DEP4 readiness settings](../../../docs/deepseek-v41-agentx.md#start-the-native-arm) · [Rank load](../../generation-scheduler/docs/serving/loads.md)

## Verification

Use the configured project-host environment and local official checkpoint. The CPU identity check reads the checked-in token IDs and checkpoint digests. The CPU scheduler fixture exercises rank-local admission. [Fixture inputs](../tests/production_fixtures.json#L3-L15)<!-- prefix: "\"checkpoint\"" -->

```bash
host xmake run -P . deepseek-v41-production-oracle fixtures
host xmake build -P . generation-scheduler-dep4-check
host xmake run -P . generation-scheduler-dep4-check
```

The CPU checks cover checkpoint identity and rank scheduling. Native four-GPU serving qualification is pending. The [AgentX runbook](../../../docs/deepseek-v41-agentx.md) specifies the matched reference and native performance procedures.
