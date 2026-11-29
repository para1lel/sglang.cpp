# Isolated XMake builds

For host checks, run `bash tools/build.sh` from the source snapshot. Its
[build probe](../tools/build-probe.sh#L25)<!-- prefix: "if [[ -n \"$S" --> uses fresh scratch
by default. `--build-dir` retains a build under an identity derived from the
checkout, toolchain and lockfile. The probe prints the work directory and hashes
the outputs.

For a Release server build, leave the shared checkout read-only. Export the
selected source tree to a private snapshot and enter that snapshot inside locked
Pixi. Use absolute, canonical `$work` and `$snapshot` paths and create the private
directories before invoking XMake.

After applying a patch, verify the resulting files from the private snapshot root
before configuring XMake. Use `sha256sum --check` with an independent manifest of
the intended contents of every added or modified file. List paths relative to the
snapshot root. For each expected deletion, check `test ! -e "$path" && test ! -L "$path"`.
Stop if any check fails.

Use the managed CUDA environment for the full serving composition and pass
`--cuda="$CONDA_PREFIX"` when configuring. For the CPU composition, configure
with `--qwen=n`. [CUDA build dependency](../packages/model-qwen/docs/development.md#cuda-build-dependency)

```bash
export XMAKE_CONFIGDIR="$work/config" XMAKE_GLOBALDIR="$work/global"
export XMAKE_BUILDDIR="$work/build" XMAKE_TMPDIR="$work/tmp"
export TMPDIR="$work/tmp" XDG_CONFIG_HOME="$work/config"
export CUDA_CACHE_PATH="$work/cuda-cache"
cd -- "$snapshot"
test "$(pwd -P)" = "$snapshot"
xmake f -y -P "$snapshot" -F "$snapshot/xmake.lua" -o "$work/build" -m release -p linux -a x86_64 \
    --qwen=y --cuda="$CONDA_PREFIX"
xmake build -P "$snapshot" -F "$snapshot/xmake.lua" -v sglang-server
binary=$(realpath -e "$work/build/bin/sglang-server")
test "$binary" = "$work/build/bin/sglang-server"
sha256sum "$snapshot/xmake.lua" "$binary" "$work/build/bin/runtime.json"
```

Retain the shared library hashes and keep the build's `bin/` and `packages/`
directories together. [Install layout](../packages/http-transport/docs/http-server.md#build-and-install)

Retain the source tree or patch identity, Pixi lock hash, effective directory and
arguments, private configuration files, verbose compile and link log, and
resolved executable hash. Check that the configured output and executable path
belong to the private work directory. A fresh identity requires evidence of
compilation and linking. A successful no-op can refer to an earlier build or an
enclosing project. Compare the shared checkout status and index before and after
the build when recording read-only custody.
