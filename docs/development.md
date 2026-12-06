# Development guide

`sglang.cpp` builds C++23 and CUDA C++ (`sm_100` / `sm_100a`) versioned plugin packages under `packages/<name>/`. Keep each package's headers, implementation, and tests self-contained, verify every C ABI at its production call site, and retain raw evidence in ignored `artifacts/`. See [Versioned plugins](plugins.md) and [Performance standard](performance.md).

## Isolated builds

For host checks, run `bash tools/build.sh` (`--build-dir` reuses a build keyed by checkout, toolchain, and lockfile; `--offline` requires verified `SGLANG_CUTLASS_ARCHIVE` and `SGLANG_DEEPGEMM_ARCHIVE` archives). For a read-only Release build from a private canonical `$snapshot` and `$work` inside locked Pixi:

```bash
export XMAKE_CONFIGDIR="$work/config" XMAKE_GLOBALDIR="$work/global"
export XMAKE_BUILDDIR="$work/build" XMAKE_TMPDIR="$work/tmp" TMPDIR="$work/tmp"
export XDG_CONFIG_HOME="$work/config" CUDA_CACHE_PATH="$work/cuda-cache"
cd -- "$snapshot" && test "$(pwd -P)" = "$snapshot"
xmake f -y -P "$snapshot" -F "$snapshot/xmake.lua" -o "$work/build" -m release \
    -p linux -a x86_64 --qwen=y --cuda="$CONDA_PREFIX"
xmake build -P "$snapshot" -F "$snapshot/xmake.lua" -v sglang-server
sha256sum "$snapshot/xmake.lua" "$work/build/bin/sglang-server" "$work/build/bin/runtime.json"
```

Keep `bin/` and `packages/` together when installing or relocating artifacts. After applying patches to `$snapshot`, verify added/modified files with `sha256sum --check` and confirm deletions before configuring.

For DeepSeek production builds, compile maintained C++ and CUDA sources with pinned CUTLASS/CuTe and DeepGEMM headers, keep third-party license notices (`share/licenses/`), and qualify from a clean, independent install without runtime Python or external vLLM dependencies. See [L019](lessons.md#l019--native-serving-hid-build-and-link-dependencies).

## Repository constraints

### Repository fixtures

Keep maintained fixtures (including the four `compact-c16.*.sqlite` databases) in root `fixtures/`. Git hooks track regular fixture files up to **25 MiB (26,214,400 bytes)** each, including subdirectories. Keep larger fixtures local (e.g., via `.git/info/exclude`) and write temporary outputs to ignored `artifacts/`.

### Native header placement

Place every native header under `core/include/` or `packages/<name>/include/` (`sglang/<owner>/detail/` for private headers, `sglang/<owner>/testing/` for test headers; use underscores in `<owner>`). Pre-commit requires an `include` path component on all added/modified native headers and enforces declaration-only headers (including `.ipp`/`.tpp`): put function bodies, lambdas, and `= default` definitions in `.cpp`/`.cu` files (`= delete` on first declaration is the sole exception). Installed SDKs ship only declared public ABI headers (`core/install_artifacts.lua`).

### Plugin code size

Each plugin under `packages/<name>/` may contain at most **30,000 physical lines of code** (checked against the selected Git index; 30,000 passes). The classifier (`.agents/checks/plugin_lines.py`) counts UTF-8 implementation, headers, tests, benchmarks, tools, build/config scripts, and `sglang-code` markdown fences, including blank lines and comments, while excluding binary data, prose, licenses, and data-only fixtures. Symbolic links and Git submodules under `packages/` are rejected. Measure staged sizes with:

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
