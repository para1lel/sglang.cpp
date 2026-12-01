#!/usr/bin/env bash
set -euo pipefail

fixture=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$fixture/../../../.." && pwd)
: "${CONDA_PREFIX:?Use the managed Pixi default environment}"
out=${READER_QUEUE_OUT:-$root/build/prefix-readers}
mkdir -p "$out"

xmake=${XMAKE:-xmake}
out=$(realpath -- "$out")
work="$out/.xmake"
mkdir -p -- "$work/tmp"
export XMAKE_CONFIGDIR="$work/config" XMAKE_GLOBALDIR="$work/global"
export XMAKE_TMPDIR="$work/tmp" XMAKE_STATS=false
build="$work/build"
"$xmake" f -P "$root" -y -m release -o "$build" --qwen=n --chat-cpu-clock=n
"$xmake" build -P "$root" -y reader-queue
cp -- "$build/bin/reader-queue" "$build/bin/libreader-queue.so.1.0.0" \
    "$build/bin/libsglang-http-transport.so.1.0.0" \
    "$build/packages/service-control/libsglang-service-control.so.1.0.0" \
    "$build/packages/telemetry/libsglang-telemetry.so.1.0.0" "$out"
cat > "$out/reader-queue.runtime.json" <<'EOF'
{
    "coordinator": "service-control",
    "plugins": [
        {"name":"telemetry","version":"1.0.0","path":"libsglang-telemetry.so.1.0.0"},
        {"name":"service-control","version":"1.0.0","path":"libsglang-service-control.so.1.0.0"},
        {"name":"http-transport","version":"1.0.0","path":"libsglang-http-transport.so.1.0.0"},
        {"name":"reader-queue","version":"1.0.0","path":"libreader-queue.so.1.0.0"}
    ]
}
EOF
if [[ $# -eq 0 ]]; then
    set -- --cache-off --cache-on --reader-failure --worker-failure --flush --listen-backlog
fi
for mode; do
    timeout 20s "$out/reader-queue" "$mode"
done
