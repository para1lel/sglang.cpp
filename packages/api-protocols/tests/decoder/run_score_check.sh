#!/usr/bin/env bash
set -euo pipefail

if (( $# != 2 )); then
    echo "Usage: $0 TOKENIZER_JSON OUTPUT" >&2
    exit 2
fi
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd -P)
tokenizer=$(realpath -- "$1")
output=$(realpath -m -- "$2")
base=${SGLANG_HOST_ROOT:-/data1/shared/dongwu.chen}
work="$output/build"
mkdir -p "$work/tmp"
export XMAKE_CONFIGDIR="$work/config" XMAKE_GLOBALDIR="$work/global"
export XMAKE_TMPDIR="$work/tmp" XMAKE_STATS=false
"$base/bin/xmake" f -P "$root" -y -m release -o "$work/artifacts" --qwen=n --chat-cpu-clock=y
"$base/bin/xmake" build -P "$root" -y score-check
cp -- "$work/artifacts/bin/score-check" "$output/score-check"
"$output/score-check" "$tokenizer"
