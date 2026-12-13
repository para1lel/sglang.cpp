# Development guide

`sglang.cpp` builds a thin C++23 host (`core/`, `sglang-server`) and all-dynamic V2 `.so` plugin packages (C++23 and `sm_100` / `sm_100a` CUDA C++) under `packages/<name>/`. Keep each package's headers, implementation, and tests self-contained, verify every C11 ABI at its production call site, and retain raw evidence in ignored `artifacts/`. See [Dynamic plugin architecture](plugins.md) and [Performance standard](performance.md).

## Isolated builds

Use `bash tools/build.sh` for repeatable host builds (`--build-dir` reuses incremental output; `--offline` requires a local `SGLANG_CUTLASS_ARCHIVE` or `--cutlass-prefix`):

```bash
# Default Qwen composition (Pixi environment)
bash tools/build.sh --offline --build-dir artifacts/build-qwen

# Offline DeepSeek composition (standalone CUDA + NCCL + official CUTLASS v4.9.0 archive; builds ops-deepseek-v41 + model-deepseek-v41)
SGLANG_CUTLASS_ARCHIVE=/data1/shared/dongwu.chen/cache/cutlass/<sha256>/cutlass-4.9.0.tar.gz \
bash tools/build.sh --deepseek-v41 --offline --build-dir artifacts/build-deepseek \
    --install-dir artifacts/install-deepseek --cuda /usr/local/cuda --nccl-prefix /path/to/nccl
```

For a read-only Release build (Qwen `--qwen=y`, DeepSeek `--qwen=n --deepseek-v41=y`, or standalone CPU `--qwen=n --deepseek-v41=n`) from a private canonical `$snapshot` and `$work`:

```bash
export XMAKE_CONFIGDIR="$work/config" XMAKE_GLOBALDIR="$work/global"
export XMAKE_BUILDDIR="$work/build" XMAKE_TMPDIR="$work/tmp" TMPDIR="$work/tmp"
export XDG_CONFIG_HOME="$work/config" CUDA_CACHE_PATH="$work/cuda-cache"
cd -- "$snapshot" && test "$(pwd -P)" = "$snapshot"
xmake f -y -P "$snapshot" -F "$snapshot/xmake.lua" -o "$work/build" -m release \
    -p linux -a x86_64 --qwen=y --cuda="$CONDA_PREFIX"
xmake build -P "$snapshot" -F "$snapshot/xmake.lua" -v sglang-server
xmake install -P "$snapshot" -F "$snapshot/xmake.lua" -y -o "$work/install" sglang-server
sha256sum "$snapshot/xmake.lua" "$work/install/bin/sglang-server" "$work/install/bin/runtime.json"
```

Keep `bin/` and `packages/` together when installing or relocating artifacts (`runtime.json` resolves relative plugin `.so` paths from its own directory). After applying patches to `$snapshot`, verify added/modified files with `sha256sum --check` and confirm deletions before configuring.

Build DeepSeek `ops-deepseek-v41` (SM100a CUDA) and `model-deepseek-v41` (C++23) with pinned CUTLASS `v4.9.0`/CuTe headers. Keep notices in `share/licenses/`. Qualify from an independent install without external vLLM dependencies. Only direct `sglang-server --lmcache-disable` supports Python-free serving. The default LMCache daemon and [DEP4 launcher](deepseek-v41-agentx.md#native-dep4-gateway) require Python independently. See [L019](lessons.md#l019--native-serving-hid-build-and-link-dependencies).

## Repository constraints

### Repository fixtures

Keep maintained fixtures (including the four `compact-c16.*.sqlite` databases) in root `fixtures/`. Git hooks track regular fixture files up to **25 MiB (26,214,400 bytes)** each, including subdirectories. Keep larger fixtures local (e.g., via `.git/info/exclude`) and write temporary outputs to ignored `artifacts/`.

### Native header placement

Place every native header under `core/include/` or `packages/<name>/include/` (`sglang/<owner>/detail/` for private headers, `sglang/<owner>/testing/` for test headers; use underscores in `<owner>`). Pre-commit requires an `include` path component on all added/modified native headers and enforces declaration-only headers (including `.ipp`/`.tpp`): put function bodies, lambdas, and `= default` definitions in `.cpp`/`.cu` files (`= delete` on first declaration is the sole exception). Installed SDKs ship only the pure-C11 core ABI headers `core/include/sglang/core/plugin_api.h` and `core/include/sglang/abi/*.h` (`core/xmake.lua`, `core/install_artifacts.lua`).

### Plugin boundaries and verification

Every directory under `packages/` must build a dynamic V2 `.so` plugin (`set_kind("shared")`, exporting only `sglang_plugin_v2`, with zero cross-package static `.a` exports, zero cross-package `detail/` includes, zero `.cu` symlinks, zero `STB_GNU_UNIQUE`, and zero `atexit`/`__cxa_thread_atexit`). Run the plugin and accuracy suites when touching host, ABI, runtime, or serving layers:

- `tests/test_plugin_runtime_v2.py`: pure-C11 ABI compilation, lifecycle, DAG resolution, hot-plug/unplug, incremental reload, and rollback tests.
- `tests/test_plugin_architecture_contract.py`: static repository invariants, standalone CPU `serving-http` live plug/unplug/SIGHUP/self-reload tests, and ELF binary audits.
- `tests/test_http_api_contract.py`: opt-in black-box HTTP contract suite (`SGLANG_TEST_BASE_URL`).
- `tests/test_inference_accuracy.py`: opt-in first-principles accuracy regression suite comparing live servers against pinned vLLM or baseline references (`SGLANG_TEST_BASE_URL`, `SGLANG_ACCURACY_REF`).

For native DEP4, set `SGLANG_TEST_BASE_URL` to the [gateway URL](deepseek-v41-agentx.md#native-dep4-gateway), for example `http://127.0.0.1:17384`. The live client requires `Server: envoy` on `/server_info`. Run `tests/test_http_api_contract.py`, `tests/test_http_dp_routing.py` and `tests/test_http_transport.py` without other traffic. The transport suite connects directly to native rank 0. The routing suite checks listener rank, shared session history, cross-port cancellation, conflicting rank assertions and stream cleanup. For accuracy checks, `SGLANG_ACCURACY_DP_RANK=R` sends native `/generate` requests directly to port `G+1+R` for rank `R` (0–3). Keep the gateway base URL and leave the rank unset for normal routing.

Require replay preflight to accept Envoy and reject all four backend URLs. Retain executable hashes, configurations and ready/final snapshots. Reconcile EPP assignments with Envoy upstreams and per-rank admissions. Count drain cancellations separately.

Reject overlapping `/generate` IDs. Roll back partial registration before unlocking. Keep IDs through engine drain and session commit or rollback. Release them before JSON, `[DONE]` or terminal errors. Test immediate cross-rank reuse with expanded batches and delayed cleanup, with and without the [HTTP marker](architecture.md#http-transport-and-sglang-api-invariants).

For saturation probes, reconcile Envoy upstreams with per-rank counters and both scorer totals. The [EPP logger](https://github.com/kubernetes-sigs/controller-runtime/blob/v0.25.3/pkg/log/zap/zap.go#L198-L205) records the first 100 occurrences per second, then every hundredth. [Zap groups by level and message](https://github.com/uber-go/zap/blob/v1.28.0/zapcore/sampler.go#L213-L230). Keep missing internal EPP IDs null. Totals cannot establish individual assignments.

**`6fa43988` live checks.** All 58 HTTP cases passed. Reuse covered 128 requests, 512 items and 127 immediate handoffs. Seven frozen checks through 65,726 tokens showed zero logprob drift. The suite skipped a live comparison. During saturation, 28 of 229 schedule IDs went unlogged. The strict ID join failed. Aggregate counts reconciled.

- Test affinity, saturation and backlog from queue through wave commit. Keep `running_requests` lane-only. At peak 40, compare zero active requests against one with zero pending rows. Expect the first rank to win at 104,857 pending rows and lose at 104,858. Only successful unmarked bodyless `GET /metrics/dep_prefill` polls support reuse. Idle connections release admission and close on shutdown.
- Test aliases, forged routing headers and EPP outages. On `39a41254`, pausing EPP caused HTTP 503 after 13.641 s without dispatch. HTTP/2 keepalive expired. Recovery opened a fresh TLS connection. The 5 s response timeout cannot bound picker outages.
- Compare JSON, streams and errors directly and through Envoy. For Ollama, verify the final decoded text. Interrupt upstream after `[DONE]` and during a trailer. Check EPP’s active count after disconnect. A bare final zero chunk can give clients HTTP 200 while EPP records cancellation.
- FIN permits replies after complete requests. FIN cannot distinguish abandonment from half-close. Cancellation may await RST, write failure, abort or shutdown. Test both FIN and RST. After revocation, check Messages block boundaries and Responses sequence numbers on errors.
- At saturation, verify HEAD, marked and unmarked 503s. Allow 500 ms for 64 KiB headers and 2 s to write. After `SHUT_WR`, drain ≤1 s within the body budget. Count `epochs[].rejected_requests` once each. Transport-wide `/_runtime` counter `overload_drops` covers failures through half-close, excluding drain expiry. Neither proves receipt.
- Send `SIGTERM` to the launcher. Allow 30 s for Envoy drain. Check both final snapshots independently, even after timeout. Check cleanup of all listeners, children and GPU leases.

Allow 32 GiB beyond the remaining aligned Engram allocation. The loader checks global `MemAvailable` and bound-node capacity every 2 GiB. It discounts `Dirty` and `Writeback` against inactive file pages first, then active ones. Node capacity adds all remaining inactive pages and half the remaining active pages to `MemFree`. Missing bound-node fields fail loading. Unbound fallback checks global capacity only. Registered memory requests `MADV_HUGEPAGE` without forced collapse. See [placement evidence](deepseek-v41-agentx.md#native-memory-checks).

For [tiered LMCache](plugins.md#deepseek-external-kv-storage), provide writable `/dev/shm`, an `O_DIRECT` disk directory and the LMCache 0.5.9 environment. Set `SGLANG_KVCACHE_LMCACHE_SO` to the built plugin. Run `tests/test_kvcache_lmcache.py`, `tests/test_lmcache_pressure.py` and `tests/test_lmcache_budget.py` with pytest. Check for skipped integration cases.

- Check both capacity ceilings and `lmcache.pages_stored`, `pages_loaded`, `pages_not_admitted`, `loads_err` and `stores_err` in `/server_info`. `load_prepares` counts attempted windows per load. Engine `lmcache_load_miss_pages` includes missing prefix hints.
- Record `stores_partial`, `loads_busy` and `shm_population_failures`. Under `lmcache.daemon`, verify `healthy`, `l2_adapter_count=1`, `l2_backend=fs_native` and `l2_use_odirect=true`. Record `l1_entries`, `l1_used_bytes`, `spill_errors`, `disk_read_errors` and `disk_delete_errors`. Report zero activity explicitly.
- Force watermark crossings with a small pool. Reconcile physical files with `lmcache.daemon.l2_entries`, `l2_quarantined_entries` and `l2_used_bytes`. Require positive `spill_pages` and `disk_read_pages` with exact restored bytes. Check prefix eviction order, duplicate stores, damaged files and cold reads during disjoint spills.
- Interrupt spill and disk polling separately. Check readiness before requesting statistics. Inject lost CLEAR replies and confirmed deletion failures. Check hint invalidation and [recovery](plugins.md#deepseek-external-kv-storage). Kill the daemon. Test failed restart and idle retry from a short-lived thread. Require fresh storage, no stale hits and one epoch advance.
- Cross the CLEAR deadline on the final receive. Accept validated success or confirmed retry. Reject incomplete replies and late progress. Progress cannot extend the absolute 20-interval limit.

Exercise disk reads separately when [AgentX](deepseek-v41-agentx.md#formal-dep4-result) fits DRAM. A historical 25-slot DEP4 control settled at 17 DRAM and seven disk pages. It read 24 disk pages without persistent duplication. Five resets cleared both tiers.

### Plugin code size

Each plugin under `packages/<name>/` may contain at most **30,000 physical lines of code** (checked against the selected Git index; 30,000 passes; keep a 24,000-line soft buffer per [Plugin partitioning rules](plugins.md#plugin-partitioning-and-extension-rules)). The classifier (`.agents/checks/plugin_lines.py`) counts UTF-8 implementation, headers, tests, benchmarks, tools, build/config scripts, and `sglang-code` markdown fences, including blank lines and comments, while excluding binary data, prose, licenses, and data-only fixtures. Symbolic links and Git submodules under `packages/` are rejected. Measure staged sizes with:

```bash
python -IB .agents/checks/staged_check.py --plugin-lines
```

## Pre-commit checks and formatting

Run `.githooks/pre-commit` from the repository root to validate the staged index against `HEAD` (without mutating the index or working tree):

- **No comments in touched code**: Staged additions or edits in code files must contain zero comments (shebangs, preprocessor directives, quoted literals, and here-documents are allowed).
- **Formatting**: `clang-format` covers C/C++/CUDA/headers; `ruff format` covers Python.
- **Static analysis**: `clang-tidy` checks changed lines and critical analyzer findings across host and `sm_100`/`sm_100a` CUDA targets; `ruff` checks Python lint and syntax.
- **Docs and rules**: `.agents/checks/check_rules.py` checks markdown word limits (`<= 1,500` visible words), local link targets, header placement, declaration-only headers, and directory entry limits.

```bash
clang-format --style=file:.clang-format -i ./path/to/file.cu
ruff format --config=ruff.toml --no-cache ./path/to/file.py
```
