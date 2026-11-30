"""Repeat cross-feature HTTP coverage with the JSON Schema layer enabled."""

import sys
from pathlib import Path

from http_contract import arguments
from integration import grammars, run
from schema_http import response_format

sys.path.insert(
    0, str(Path(__file__).resolve().parents[4] / "packages/model-qwen/tests/constraints")
)
from schema_oracle import object_of, validate


def main() -> None:
    schema = object_of({"z": {"enum": [True, False]}, "a": {"type": "null"}}, ["z", "a"])
    fields = grammars() | {
        "response_format": (response_format(schema), response_format({"type": "null"}), "null"),
    }
    run(arguments(allow_resident_cache=True), fields, validate)


if __name__ == "__main__":
    main()
