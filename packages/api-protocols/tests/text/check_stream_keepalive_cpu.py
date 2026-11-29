"""Verify SSE deadlines across stop-buffered steps with the scripted CPU server."""

from __future__ import annotations

import argparse
import http.client
import json
import os
import sys
from contextlib import closing
from http import HTTPStatus
from pathlib import Path
from typing import Literal, TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_chat_layer1 import save, server
from test_native_chat import CHAT, HEADERS, MODEL, tokenizer_pieces


class TextDelta(TypedDict, total=False):
    role: str
    content: str


class StreamChoice(TypedDict, total=False):
    finish_reason: str
    delta: TextDelta
    text: str


class StreamUsage(TypedDict):
    completion_tokens: int
    prompt_tokens: int


class StreamPacket(TypedDict, total=False):
    choices: list[StreamChoice]
    usage: StreamUsage


Frame = StreamPacket | Literal["keepalive", "[DONE]"]


def frames(port: int, path: str, body: dict[str, object]) -> list[Frame]:
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=10)) as connection:
        connection.request("POST", path, json.dumps(body), HEADERS)
        with connection.getresponse() as response:
            assert response.status == HTTPStatus.OK, response.status
            content_type = response.headers.get_content_type()
            assert content_type == "text/event-stream", content_type
            wire = response.read()
    result: list[Frame] = []
    for frame in wire.removesuffix(b"\n\n").split(b"\n\n"):
        if frame == b":":
            result.append("keepalive")
        else:
            assert frame.startswith(b"data: "), frame
            result.append("[DONE]" if frame == b"data: [DONE]" else json.loads(frame[6:]))
    return result


def check(
    port: int, route: str, body: dict[str, object], content: str, evidence: Path
) -> list[str]:
    packets = frames(port, route, body)
    save(evidence, packets)
    assert packets[-1] == "[DONE]", packets
    usage_packet = packets[-2]
    assert isinstance(usage_packet, dict), usage_packet
    usage = usage_packet["usage"]
    assert usage["completion_tokens"] == len(content), usage
    assert usage["prompt_tokens"] > 0, usage
    finish_packet = packets[-3]
    assert isinstance(finish_packet, dict), finish_packet
    assert finish_packet["choices"][0]["finish_reason"] == "length", finish_packet
    observed = []
    roles = []
    for packet in packets[:-3]:
        if packet == "keepalive":
            observed.append(packet)
            continue
        assert isinstance(packet, dict), packet
        choice = packet["choices"][0]
        if route == CHAT:
            delta = choice["delta"]
            if "role" in delta:
                roles.append(delta["role"])
            text = delta.get("content")
            if text:
                observed.append(text)
        elif choice["text"]:
            observed.append(choice["text"])
    assert roles == (["assistant"] if route == CHAT else []), packets
    return observed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    args.evidence.mkdir(parents=True)
    content = "!!!!!!!A!!!B!!!!!!C"
    singles = {
        piece[0]: token
        for token, piece in tokenizer_pieces(args.checkpoint).items()
        if len(piece) == 1
    }
    script = args.evidence / "token-ids.txt"
    script.write_text(
        "13 " + " ".join(str(singles[byte]) for byte in content.encode()) + "\n",
        encoding="utf-8",
    )
    os.environ["SGLANG_TEST_CHAT_OUTPUT_IDS"] = str(script.resolve())
    os.environ["SGLANG_TEST_STREAM_CLOCK"] = "1"
    body = {
        "model": MODEL,
        "max_tokens": len(content),
        "seed": 13,
        "stop": "!" * 20,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    with server(args.binary, args.checkpoint, args.evidence / "server", 1) as port:
        text = check(
            port,
            "/v1/completions",
            body | {"prompt": "Hello"},
            content,
            args.evidence / "text.json",
        )
        chat = check(
            port,
            CHAT,
            body | {"messages": [{"role": "user", "content": "Hello"}], "enable_thinking": False},
            content,
            args.evidence / "chat.json",
        )
    expected = ["keepalive", "!!!!!!!A", "!!!B", "keepalive", "!!!!!!C"]
    assert text == chat == expected, {"text": text, "chat": chat}
    print("text and chat stop-buffered keepalive deadlines passed")


if __name__ == "__main__":
    main()
