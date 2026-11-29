# Development guide

## Responsibilities and sources of truth

The core loads packages from a local manifest, resolves versioned capabilities, and manages dependency-ordered activation, teardown and recovery. Packages define their capability contracts, acquire and release resources, and verify behavior through the deployed boundary. Service control owns admission and drain. HTTP transport owns the listener, framing and probes. Telemetry records completed requests and attributes traffic to the serving composition. [Plugin contract](plugins.md) · [Service operations](../packages/http-transport/docs/http-server.md) · [Qwen development](../packages/model-qwen/docs/development.md)

Keep tracked project headers declaration-only, including internal headers, `.ipp` and `.tpp`. Put function definitions in compiled sources. Use `= delete` on the first declaration of a deleted function. The managed native toolchain uses C++23. Record the license, version and execution path of new dependencies. [Repository rules](../AGENTS.md#integrating-changes)

## Runtime path

Build from a pinned source identity with an [isolated build](isolated-builds.md). Compile the host and each affected package, then exercise the changed capability through its normal public entry point. Test compatibility and failure behavior at the package boundary before measuring end-to-end performance. Retain raw evidence in ignored `artifacts/` and put accepted procedures in maintained documentation. [Execution identity](../.agents/skills/coding-mode/references/execution-identity.md) · [Performance standard](performance.md)

Keep a package's headers, implementation, docs and tests with the package. Verify each new C ABI at its production call site as well as through its package check. When splitting a capability, account for dependency order, ownership of borrowed values and device resources, and a drain with work still in flight. The checkpoint and benchmark instructions apply to the assembled Qwen serving graph. [Package map](plugins.md#responsibilities-and-sources-of-truth) · [Qwen serving guide](../packages/model-qwen/docs/serving.md)

## Constraints and failure behavior

### Framework code size

All maintained framework code must fit within **30,000 physical lines**. Count production code, headers, tests, benchmarks, tools, hooks, build code and configurations that define executable steps. Include maintained generated and vendored code and any maintained program embedded in a document or fixture. Count blank lines, comments and a final line without a newline. Exclude prose, licenses, fixtures consumed only as data, scalar tool settings and unmodified dependencies outside the tree. Preserve supported behavior, numerical semantics, resource ownership, failure behavior and AgentX performance. [Implementation standards](../.agents/skills/coding-mode/references/code-standards.md#maintained-size-limits) · [AgentX performance standard](performance.md#agentx-performance-standard)

The fixed source baseline contains **133,369 physical lines across 547 code files**. Meeting the cap requires a net reduction of at least **103,369 lines** from that baseline. [Baseline source](https://github.com/para1lel/sglang.cpp/tree/adf795a5966574e4f38a8b8abe0babe5ac5afd26)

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

The baseline covers the repository before packages moved and the current inventory includes their relocated code. Audit each candidate for added or relocated code, including new languages, extensionless programs, executable configuration and code embedded in documents or fixtures. Report the candidate inventory against its exact commit or tree. When a dependency takes over a responsibility, record its pin, license, purpose, local integration or adaptation and execution or deployment cost.

```sh
revision=adf795a5966574e4f38a8b8abe0babe5ac5afd26
git grep -a -c -e '^' "$revision" -- \
  '*.cpp' '*.cu' '*.cuh' '*.h' '*.py' '*.sh' '*.lua' .githooks .agents/gates.json |
  awk -F: '{ files++; lines += $NF } END { print files, lines }'
```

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
