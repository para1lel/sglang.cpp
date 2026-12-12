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
- `tests/test_http_api_contract.py`: opt-in 19-test black-box HTTP contract suite (`SGLANG_TEST_BASE_URL`).
- `tests/test_inference_accuracy.py`: opt-in first-principles accuracy regression suite comparing live servers against pinned vLLM or baseline references (`SGLANG_TEST_BASE_URL`, `SGLANG_ACCURACY_REF`).

For native DEP4, set `SGLANG_TEST_BASE_URL` to the [gateway URL](deepseek-v41-agentx.md#native-dep4-gateway), for example `http://127.0.0.1:17384`. The live client requires `Server: envoy` on `/server_info`. Run `tests/test_http_api_contract.py` and `tests/test_http_dp_routing.py` without other traffic. The routing suite checks listener rank, shared session history, cross-port cancellation, conflicting rank assertions and stream cleanup. For accuracy checks, `SGLANG_ACCURACY_DP_RANK=R` sends native `/generate` requests directly to port `G+1+R` for rank `R` (0–3). Keep the gateway base URL and leave the rank unset for normal routing.

For the gateway control, verify that replay preflight accepts the gateway and rejects all four backend URLs. Reconcile EPP assignments with Envoy upstreams and per-rank admission counters after shutdown. Count drain cancellations separately. In the `bbbb555a28` control, pausing the picker returned HTTP 503 without backend admission. Generation resumed after recovery.

Check disk reads separately when [AgentX](deepseek-v41-agentx.md#formal-dep4-result) stays within DRAM capacity. The tiered DEP4 control used a 25-slot DRAM pool. With 24 unique pages, occupancy settled at 17 DRAM pages and seven disk pages. The probe read 24 disk pages through temporary DRAM without persistent duplication. Five resets cleared both tiers.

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
