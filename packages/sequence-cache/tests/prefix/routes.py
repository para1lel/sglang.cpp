"""HTTP evidence helpers for prefix route fixtures."""

from __future__ import annotations

import gzip
import http.client
import json
from contextlib import closing
from http import HTTPStatus
from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from pathlib import Path

MODEL = "Qwen3.8-27B-FP8"
HEADERS = {"Content-Type": "application/json", "Connection": "close"}


class TokenUsage(TypedDict):
    prompt_tokens: int
    completion_tokens: int
    prompt_tokens_details: dict[str, int]


class Routes:
    def __init__(self, port: int, directory: Path) -> None:
        self.port = port
        self.directory = directory

    def raw(
        self,
        name: str,
        body: dict[str, object],
        code: int = HTTPStatus.OK,
        route: str = "/v1/completions",
    ) -> tuple[bytes, str]:
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        with closing(http.client.HTTPConnection("127.0.0.1", self.port, timeout=90)) as connection:
            connection.request("POST", route, encoded, HEADERS)
            with connection.getresponse() as response:
                raw = response.read()
                status = response.status
                content = response.headers.get_content_type()
        (self.directory / f"{name}.request.json").write_bytes(encoded)
        with gzip.open(self.directory / f"{name}.response.gz", "wb") as stream:
            stream.write(raw)
        assert status == code, (name, status, raw[:240])
        if code != HTTPStatus.OK:
            assert content == "application/json", name
            assert "error" in json.loads(raw), name
        return raw, content

    @staticmethod
    def usage(name: str, usage: TokenUsage, prompt: int, completion: int, cached: int) -> None:
        assert usage["prompt_tokens"] == prompt, name
        assert usage["completion_tokens"] == completion, name
        assert usage["prompt_tokens_details"] == {"cached_tokens": cached}, (name, usage)
        if "total_tokens" in usage:
            assert usage["total_tokens"] == prompt + completion, name
