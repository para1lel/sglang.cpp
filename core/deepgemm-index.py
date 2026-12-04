import hashlib
import re
import sys
from pathlib import Path

HEADER = "deep_gemm/impls/sm100_mqa_logits.cuh"
INPUT_SHA256 = "71eacb3527ce512ed0d41701919870617e542de53f834bd035657093d39843cb"
PATCH_SHA256 = "c77ec97091f141f4fcca3c826d86bdb19478f81fdbfc9ec4aaab57558fd310a5"
OUTPUT_SHA256 = "71c84126b8108bff4c061f26fbdb1bc11c3cdd81a8e3b2ccaf11740644f9479d"
HUNK = re.compile(rb"^@@ -(\d+),\d+ \+\d+,\d+ @@")


def checked(data: bytes, expected: str, path: Path) -> bytes:
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}")
    return data


def apply_patch(source: bytes, patch: bytes) -> bytes:
    lines = source.splitlines(keepends=True)
    result = []
    cursor = 0
    for record in patch.splitlines(keepends=True)[2:]:
        if start := HUNK.match(record):
            next_line = int(start[1]) - 1
            result.extend(lines[cursor:next_line])
            cursor = next_line
            continue
        operation, line = record[:1], record[1:]
        if operation != b"+":
            if lines[cursor] != line:
                raise ValueError(f"DeepGEMM patch context differs at line {cursor + 1}")
            cursor += 1
        if operation != b"-":
            result.append(line)
    result.extend(lines[cursor:])
    return b"".join(result)


def generate(include: Path) -> None:
    source = include / HEADER
    patch = Path(__file__).with_suffix(".patch")
    original = checked(source.read_bytes(), INPUT_SHA256, source)
    delta = checked(patch.read_bytes(), PATCH_SHA256, patch)
    target = source.with_name("sm100_stock_ordered_mqa_logits.cuh")
    target.write_bytes(checked(apply_patch(original, delta), OUTPUT_SHA256, target))


def verify(include: Path, expected: str) -> None:
    target = (include / HEADER).with_name("sm100_stock_ordered_mqa_logits.cuh")
    checked(target.read_bytes(), expected, target)


if __name__ == "__main__":
    _, path, *expected = sys.argv
    include = Path(path)
    if expected:
        verify(include, *expected)
    else:
        generate(include)
