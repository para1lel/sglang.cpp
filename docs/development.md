# Development guide

## Responsibilities and sources of truth

The core loads packages from a local manifest, resolves versioned capabilities, and manages dependency-ordered activation, teardown and recovery. Packages define their capability contracts, acquire and release resources, and verify behavior through the deployed boundary. Service control owns admission and drain. HTTP transport owns the listener, framing and probes. Telemetry records completed requests and attributes traffic to the serving composition. [Plugin contract](plugins.md) · [Service operations](../packages/http-transport/docs/http-server.md) · [Qwen development](../packages/model-qwen/docs/development.md)

Keep tracked project headers declaration-only, including internal headers, `.ipp` and `.tpp`. Put function definitions in compiled sources. Use `= delete` on the first declaration of a deleted function. The managed native toolchain uses C++23. Record the license, version and execution path of new dependencies. [Repository rules](../AGENTS.md#integrating-changes)

## Runtime path

Build from a pinned source identity with an [isolated build](isolated-builds.md). Compile the host and each affected package, then exercise the changed capability through its normal public entry point. Test compatibility and failure behavior at the package boundary before measuring end-to-end performance. Retain raw evidence in ignored `artifacts/` and put accepted procedures in maintained documentation. [Execution identity](../.agents/skills/coding-mode/references/execution-identity.md) · [Performance standard](performance.md)

Keep a package's headers, implementation, docs and tests with the package. Verify each new C ABI at its production call site as well as through its package check. When splitting a capability, account for dependency order, ownership of borrowed values and device resources, and a drain with work still in flight. The checkpoint and benchmark instructions apply to the assembled Qwen serving graph. [Package map](plugins.md#responsibilities-and-sources-of-truth) · [Qwen serving guide](../packages/model-qwen/docs/serving.md)

### DeepSeek production dependencies

Build DeepSeek model and operator code from maintained C++ and CUDA sources in the existing plugin composition. Use pinned CUTLASS and CuTe C++ headers where needed. Keep required license notices with derived code. [Dependency lesson](lessons.md#l019--native-serving-hid-build-and-link-dependencies)

Qualify the production dependency boundary with a clean, independent build and install. Record configure and build inputs, tool invocations, and package and link dependencies. Inspect the installed server and plugin libraries for their resolved dependencies. Start the installed composition and exercise its public entry points. Keep the benchmark client and vLLM oracle in their separate environments. [Isolated builds](isolated-builds.md) · [DeepSeek serving guide](../packages/model-deepseek-v41/docs/README.md) · [Reference environment](deepseek-v41-agentx.md#start-the-reference-arm)

## Constraints and failure behavior

### Repository fixtures

Keep maintained fixtures, including the four `compact-c16.*.sqlite` databases, in the repository-root `fixtures/` directory.
Track regular fixture files by default up to and including 25 MiB (26,214,400 bytes) per file. [Fixture directory](../fixtures/)

Keep larger fixtures local. You can exclude a directory of local fixtures through Git's `info/exclude` file.
Write temporary raw output to ignored `artifacts/`.

### Native header placement

Put native headers under `core/include/` or the owning package's `packages/<name>/include/`.
Use `sglang/<owner>/detail/` for private implementation headers and `sglang/<owner>/testing/` for test headers.
Use underscores in place of hyphens in the owner directory name.
Pre-commit requires an exact `include` directory component for each added or modified native header path in the selected Git index.
The check covers regular files and symbolic links, including destinations of renames, copies and type changes.
It skips deletions and submodule entries. [Placement check](../.agents/checks/check_rules.py#L325-L336)<!-- prefix: "def check_he" -->

Private and test headers support in-tree build targets. Public ABI headers and their public dependencies form the installed SDK.
The composition installs only the headers declared for installation by its dependencies. [SDK installation](../core/install_artifacts.lua#L73-L75)<!-- prefix: "local header" -->

<a id="framework-code-size"></a>

### Plugin code size

Each plugin may contain at most **30,000 physical lines of code**. Apply the limit to every `packages/<name>/` directory and its descendants.
Pre-commit checks each plugin against this limit using file contents and modes from the selected Git index. Exactly 30,000 lines pass.

Count implementation, headers, tests, benchmarks, tools, standalone examples, build scripts and configuration that defines executable steps.
Count maintained generated and vendored source. The check identifies whole code files by source suffix, executable build or configuration path, shebang, or extensionless executable mode. A `package.json` with scripts also counts. [File classifier](../.agents/checks/plugin_lines.py#L189-L205)<!-- prefix: "def count_fi" -->

Include blank lines, comments and a final line without a newline. LF, CRLF and CR each end one physical line. Recognized source must be UTF-8 without NUL bytes. Exclude binary data, licenses, prose, illustrative code, data-only fixtures and scalar tool settings.

Stage plugin content as regular files. Pre-commit and the size report reject symbolic links and Git submodules at `packages/`, at `packages/<name>/`, or anywhere inside a plugin.

Mark a maintained program embedded in a document or fixture with `sglang-code` in its Markdown fence info string, such as `python sglang-code`. The check counts the fence body.

Keep plugin-owned code in its package. When dividing responsibilities between plugins, define the capability and dependency at the C ABI boundary.
Preserve supported behavior, numerical semantics, ownership, failure behavior and AgentX performance. [Plugin contract](plugins.md) · [Implementation standards](../.agents/skills/coding-mode/references/code-standards.md#maintained-size-limits) · [AgentX performance standard](performance.md#agentx-performance-standard)

### Historical framework code census

The pre-plugin revision recorded **133,369 physical lines across 547 code files** under the former repository-wide counting rule. [Historical source](https://github.com/para1lel/sglang.cpp/tree/adf795a5966574e4f38a8b8abe0babe5ac5afd26)

| Baseline paths | Physical lines |
| --- | ---: |
| `src/` | 43,886 |
| `include/` | 10,968 |
| `apps/` | 17,393 |
| `tests/` | 46,023 |
| `benchmarks/` | 9,186 |
| `tools/` | 2,391 |
| `.agents/` | 2,866 |
| `.githooks/` | 37 |
| `xmake.lua` | 619 |
| Total | 133,369 |

The command below reproduces the file census for that revision. Use the per-plugin pre-commit check to assess current sources.

```sh
revision=adf795a5966574e4f38a8b8abe0babe5ac5afd26
git grep -a -c -e '^' "$revision" -- \
  '*.cpp' '*.cu' '*.cuh' '*.h' '*.py' '*.sh' '*.lua' .githooks .agents/gates.json |
  awk -F: '{ files++; lines += $NF } END { print files, lines }'
```

### Report staged plugin code size

Use the default Pixi Python from the repository root. The report lists each plugin's code file count and physical line count.

```bash
python -IB .agents/checks/staged_check.py --plugin-lines
```

Exit status `1` identifies all plugin directories above the limit. Exit status `2` means the checker could not read, classify, or validate the selected index.

## Verification

### Check and format staged source

Use the [installed hooks in default Pixi](../AGENTS.md#integrating-changes). To reproduce pre-commit checks without committing, run `.githooks/pre-commit` from the repository root. The hook checks the selected index against `HEAD` and ignores unstaged and untracked files. A nonzero status indicates a check or tool failure. The hook leaves the index and working tree unchanged.

Clang-format covers C, C++, CUDA and their headers. Ruff covers Python and stubs. Format checks use staged additions and replacements. New files, renamed files and files whose type changes are checked in full.

Clang-tidy checks changed lines and new critical analyzer findings. CUDA analysis covers host and `sm_100` or `sm_100a` device code, with extra device-only passes for selected sources. A deleted header can trigger analysis of its surviving consumers. Parse and dependency errors also fail the check.

Ruff checks changed-line and newly introduced diagnostics, including annotation and type-only import rules. Syntax errors also fail the check. Test assertions and script output have scoped exceptions.

Selected XMake builds run offline. Prepare their package archives before the offline build. [Qwen archive setup](../packages/model-qwen/docs/development.md#cuda-build-dependency)

Run the formatter command printed by the hook on working-tree content that matches the staged ranges. Stage the intended edits and repeat the check. Omit range options to format a full file.

```bash
clang-format --style=file:.clang-format -i ./path/to/file.cu
ruff format --config=ruff.toml --no-cache ./path/to/file.py
```
