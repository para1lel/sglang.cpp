"""Exercise the Messages endpoint and compare generation with native chat."""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import re
import socket
import struct
import sys
import zlib
from contextlib import closing
from http import HTTPStatus
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "text"))
sys.path.insert(
    0, str(Path(__file__).resolve().parents[4] / "packages/sequence-cache/tests/prefix")
)

from typing import TYPE_CHECKING

from live_controls import GDN_ENTRIES, Controls
from run_chat_layer1 import LaunchOptions, server
from test_native_chat import CHAT, CHECKPOINT, HEADERS, MODEL, json_response, request

if TYPE_CHECKING:
    from collections.abc import Iterator

ROUTE = "/v1/messages"
COUNT = ROUTE + "/count_tokens"
PARSERS = ("--reasoning-parser", "qwen3", "--tool-call-parser", "qwen3_coder")
SYSTEM = "Follow the instructions. Answer briefly."
USER = {"role": "user", "content": "What is the capital of France? Reply with the city only."}
TOOLS = [
    {
        "name": "lookup",
        "description": "Look up a city",
        "input_schema": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    }
]


JsonObject = dict[str, object]
EARLY_FAILURE_EVENTS = 3


def body(**fields: object) -> JsonObject:
    return {
        "model": MODEL,
        "max_tokens": 24,
        "temperature": 0,
        "messages": [USER],
        "system": SYSTEM,
        "thinking": {"type": "disabled"},
    } | fields


def openai(messages: JsonObject) -> JsonObject:
    payload = {
        key: messages[key]
        for key in ("model", "max_tokens", "temperature", "top_p", "top_k", "cache_salt")
        if key in messages
    }
    return payload | {
        "messages": [{"role": "system", "content": messages["system"]}, *messages["messages"]],
        "enable_thinking": messages.get("thinking", {}).get("type") != "disabled",
        "stop": messages.get("stop_sequences", []),
    }


def frames(response: http.client.HTTPResponse) -> Iterator[JsonObject]:
    while line := response.readline():
        if line.startswith(b":"):
            assert response.readline() == b"\n"
            continue
        assert line.startswith(b"event: "), line
        name = line.removeprefix(b"event: ").strip().decode()
        data = response.readline()
        assert data.startswith(b"data: "), data
        value = json.loads(data.removeprefix(b"data: "))
        assert value["type"] == name
        assert response.readline() == b"\n"
        yield value


def stream(port: int, payload: JsonObject) -> list[JsonObject]:
    connection, response = request(port, ROUTE, payload | {"stream": True})
    with closing(connection), response:
        assert response.status == HTTPStatus.OK, (response.status, response.read())
        assert response.headers.get_content_type() == "text/event-stream"
        return list(frames(response))


def replay(events: list[JsonObject]) -> JsonObject:
    assert events[0]["type"] == "message_start"
    assert events[-1] == {"type": "message_stop"}
    result = events[0]["message"]
    assert result["content"] == []
    assert result["usage"]["output_tokens"] == 0
    assert "stop_reason" not in result
    assert "stop_sequence" not in result
    result = result | {"content": [], "usage": dict(result["usage"])}
    block = None
    for packet in events[1:-2]:
        kind = packet["type"]
        index = len(result["content"])
        assert packet["index"] == index
        if kind == "content_block_start":
            assert block is None
            block = dict(packet["content_block"])
            arguments = ""
        elif kind == "content_block_delta":
            delta = packet["delta"]
            assert block is not None
            if block["type"] == "tool_use":
                assert delta["type"] == "input_json_delta"
                arguments += delta["partial_json"]
            else:
                field = block["type"]
                assert delta["type"] == field + "_delta"
                block[field] += delta[field]
        else:
            assert kind == "content_block_stop"
            assert block is not None
            if block["type"] == "tool_use":
                assert block["input"] == {}
                if arguments:
                    block["input"] = json.loads(arguments)
            result["content"].append(block)
            block = None
    assert block is None
    terminal = events[-2]
    assert terminal["type"] == "message_delta"
    assert set(terminal["usage"]) == {"output_tokens"}
    assert set(terminal["delta"]) == {"stop_reason"}
    result.update(terminal["delta"])
    result["usage"].update(terminal["usage"])
    return result


def normalize(payload: JsonObject) -> JsonObject:
    assert re.fullmatch(r"msg_[a-f0-9]{32}", payload["id"])
    result = {key: value for key, value in payload.items() if key != "id"}
    result["content"] = [
        {key: value for key, value in block.items() if key != "id"}
        if block["type"] == "tool_use"
        else block
        for block in result["content"]
    ]
    return result


def paired(port: int, messages: JsonObject, chat: JsonObject) -> JsonObject:
    reference = json_response(port, CHAT, chat)
    message = json_response(port, ROUTE, messages)
    events = stream(port, messages)
    folded = replay(events)
    expected = normalize(message)
    if not expected["content"][0].get("text", True) and not folded["content"]:
        folded["content"] = [{"type": "text", "text": ""}]
    assert normalize(folded) == expected, (folded, message)
    (choice,) = reference["choices"]
    first = choice["message"]
    assert message["usage"]["input_tokens"] == reference["usage"]["prompt_tokens"]
    assert message["usage"]["output_tokens"] == reference["usage"]["completion_tokens"]
    assert (
        message["stop_reason"]
        == {
            "stop": "end_turn",
            "length": "max_tokens",
            "tool_calls": "tool_use",
        }[choice["finish_reason"]]
    )
    for kind, field in (("text", "content"), ("thinking", "reasoning_content")):
        actual = "".join(block[kind] for block in message["content"] if block["type"] == kind)
        assert actual == (first.get(field) or ""), (kind, actual, first)
    calls = [block for block in expected["content"] if block["type"] == "tool_use"]
    assert calls == [
        {
            "type": "tool_use",
            "name": call["function"]["name"],
            "input": json.loads(call["function"]["arguments"]),
        }
        for call in first.get("tool_calls", [])
    ]
    return {"response": message, "events": events, "chat": reference}


def invalid_cases() -> Iterator[tuple[str, JsonObject]]:
    yield "model-missing", {key: val for key, val in body().items() if key != "model"}
    yield "budget-missing", {key: val for key, val in body().items() if key != "max_tokens"}
    yield "empty-history", body(messages=[], system="")
    yield "negative-budget", body(max_tokens=-1)
    yield "bad-role", body(messages=[{"role": "tool", "content": "x"}])
    yield "bad-thinking-budget", body(thinking={"type": "enabled", "budget_tokens": 12})
    yield "unknown-tool", body(tools=TOOLS, tool_choice={"type": "tool", "name": "missing"})
    yield (
        "server-tool-required",
        body(
            tools=[{"type": "web_search_20250305", "name": "web_search"}],
            tool_choice={"type": "any"},
        ),
    )


def invalid(port: int) -> dict[str, JsonObject]:
    receipts = {}
    for name, payload in invalid_cases():
        value = json_response(port, ROUTE, payload | {"stream": True}, 400)
        assert value["type"] == "error"
        assert value["error"]["type"] == "invalid_request_error"
        assert value["error"]["message"]
        receipts[name] = value
    receipts["malformed"] = json_response(port, ROUTE, b"{", 400)
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=30)) as connection:
        connection.request("POST", ROUTE, "{}", {"Content-Type": "text/plain"})
        with connection.getresponse() as response:
            assert response.status == HTTPStatus.BAD_REQUEST
            receipts["media-type"] = json.load(response)
        connection.request("GET", ROUTE)
        with connection.getresponse() as response:
            assert response.status == HTTPStatus.METHOD_NOT_ALLOWED
            assert response.headers["Allow"] == "POST"
            response.read()
    for value in receipts.values():
        assert value["error"]["type"] == "invalid_request_error"
    return receipts


def cancel(port: int) -> JsonObject:
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=30)) as connection:
        wire = json.dumps(body(max_tokens=2048, stream=True)).encode("utf-8")
        connection.request("POST", ROUTE, wire, HEADERS)
        with connection.sock.dup() as control, connection.getresponse() as response:
            assert response.status == HTTPStatus.OK
            packets = frames(response)
            assert next(packets)["type"] == "message_start"
            assert next(packets)["type"] == "content_block_start"
            control.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    assert json_response(port, ROUTE, body(max_tokens=1))["usage"]["output_tokens"] == 1
    return {"reset_after": "content_block_start", "next_request_output_tokens": 1}


def visual_case() -> tuple[JsonObject, JsonObject]:
    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = struct.pack(">I", zlib.crc32(kind + data))
        return struct.pack(">I", len(data)) + kind + data + crc

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", 32, 32, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress((b"\0" + b"\xff\0\0" * 32) * 32))
    png += chunk(b"IEND", b"")
    data = base64.b64encode(png).decode()
    text = {"type": "text", "text": "What color is this image? Answer with one word."}
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}
    payload = body(max_tokens=4, messages=[{"role": "user", "content": [image, text]}])
    chat = openai(payload)
    chat["messages"][-1] = {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}},
            text,
        ],
    }
    return payload, chat


def tool_history_case() -> tuple[JsonObject, JsonObject]:
    call = {"type": "tool_use", "id": "call_1", "name": "lookup", "input": {"city": "Paris"}}
    result = {"type": "tool_result", "tool_use_id": "call_1", "content": "France"}
    follow = {"type": "text", "text": "Give the result only."}
    payload = body(
        messages=[
            USER,
            {"role": "assistant", "content": [call]},
            {"role": "user", "content": [result, follow]},
        ]
    )
    chat = openai(payload)
    chat["messages"] = [
        chat["messages"][0],
        USER,
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "type": "function",
                    "id": "call_1",
                    "function": {
                        "name": "lookup",
                        "arguments": '{"city":"Paris"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "France"},
        {"role": "user", "content": follow["text"]},
    ]
    return payload, chat


def schema_case() -> tuple[JsonObject, JsonObject]:
    schema = {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": False,
    }
    format_config = {"type": "json_schema", "schema": schema}
    payload = body(max_tokens=32, output_config={"format": format_config})
    chat = openai(payload) | {
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "response",
                "strict": True,
                "schema": schema,
            },
        }
    }
    return payload, chat


def exercise(port: int, mode: str) -> JsonObject:
    plain = body()
    short = body(max_tokens=1)
    multi = body(
        messages=[
            {"role": "user", "content": "Say Paris."},
            {"role": "assistant", "content": "Paris"},
            {"role": "user", "content": "Repeat the city."},
        ],
        top_k=1,
        top_p=1,
        stop_sequences=["\n"],
    )
    reasoning = body(thinking={"type": "enabled", "budget_tokens": 1024})
    default = body()
    del default["thinking"]
    checks = {"plain": plain, "short": short, "history-stop": multi, "thinking": reasoning}
    checks["thinking-default"] = default
    result = {name: paired(port, payload, openai(payload)) for name, payload in checks.items()}
    result["tool-history"] = paired(port, *tool_history_case())
    count = {key: val for key, val in plain.items() if key not in {"max_tokens", "temperature"}}
    assert (
        json_response(port, COUNT, count)["input_tokens"]
        == (result["plain"]["response"]["usage"]["input_tokens"])
    )
    result["errors"] = invalid(port)
    if mode == "live":
        forced = body(max_tokens=96, tools=TOOLS, tool_choice={"type": "tool", "name": "lookup"})
        chat = openai(forced) | {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "description": "Look up a city",
                        "parameters": TOOLS[0]["input_schema"],
                        "strict": False,
                    },
                }
            ],
            "tool_choice": {"type": "function", "function": {"name": "lookup"}},
        }
        result["tool"] = paired(port, forced, chat)
        assert result["tool"]["response"]["stop_reason"] == "tool_use"
        connection, reply = request(
            port, CHAT, chat | {"stream": True, "stream_options": {"include_usage": True}}
        )
        with closing(connection), reply:
            assert reply.status == HTTPStatus.OK, (reply.status, reply.read())
            result["tool"]["chat_stream"] = reply.read().decode()
        result["image"] = paired(port, *visual_case())
        result["schema"] = paired(port, *schema_case())
        text = result["schema"]["response"]["content"][0]["text"]
        assert isinstance(json.loads(text)["city"], str)
        result["cancel"] = cancel(port)
    return result


def cache(port: int, out: Path) -> JsonObject:
    controls = Controls(port, out)
    payload = body(
        max_tokens=2,
        cache_salt=uuid4().hex,
        messages=[
            {
                "role": "user",
                "content": "blue green orange pink " * 45 + "Say one color.",
            }
        ],
    )
    before = controls.idle("messages-before-cold")[GDN_ENTRIES]
    cold = json_response(port, ROUTE, payload)["usage"]
    resident = controls.idle("messages-cold-resident")[GDN_ENTRIES]
    assert resident > before, (before, resident)
    hot = stream(port, payload)[0]["message"]["usage"]
    different = json_response(port, ROUTE, payload | {"cache_salt": uuid4().hex})["usage"]
    assert hot["cache_read_input_tokens"] > 0
    assert hot["output_tokens"] == 0
    assert cold == different
    assert hot["input_tokens"] + hot["cache_read_input_tokens"] == cold["input_tokens"]
    return {"cold": cold, "hot_stream_start": hot, "different_salt": different}


def runtime_errors(binary: Path, out: Path) -> dict[str, list[JsonObject]]:
    receipts = {}
    for accepted in (0, 2):
        label = f"failure-after-{accepted}"
        os.environ["SGLANG_TEST_MESSAGES_FAILURE_AFTER"] = str(accepted)
        try:
            with server(
                binary, CHECKPOINT, out / label, 1, launch=LaunchOptions(flags=PARSERS)
            ) as port:
                events = stream(port, body())
        finally:
            del os.environ["SGLANG_TEST_MESSAGES_FAILURE_AFTER"]
        names = [event["type"] for event in events]
        assert names[0] == "message_start"
        assert names[-2:] == ["error", "message_stop"]
        if accepted:
            assert names[1] == "content_block_start"
            assert names[-3] == "content_block_stop"
        else:
            assert len(names) == EARLY_FAILURE_EVENTS
            assert events[0]["message"]["usage"]["input_tokens"] == 0
        assert events[-2]["error"] == {"type": "api_error", "message": "Internal server error"}
        receipts[label] = events
    return receipts


def ollama_collision(
    binary: Path, out: Path, *, graph: bool = False, mtp: bool = False
) -> JsonObject:
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Say Paris."}],
        "stream": False,
        "options": {"temperature": 0, "num_predict": 3},
    }
    with (
        patch.dict(os.environ, {"SGLANG_OLLAMA_CHAT_ROUTE": ROUTE}),
        server(binary, CHECKPOINT, out, 1, launch=LaunchOptions(graph=graph, mtp=mtp)) as port,
    ):
        reply = json_response(port, ROUTE, payload)
        counted = json_response(port, COUNT, body())
    assert reply["model"] == MODEL
    assert reply["done"] is True
    assert reply["message"]["role"] == "assistant"
    assert counted["input_tokens"] > 0
    return {"chat": reply, "count_tokens": counted}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--mtp", action="store_true")
    parser.add_argument("--lmcache-socket", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cache_flags = (
        ("--lmcache-socket", str(args.lmcache_socket))
        if args.lmcache_socket
        else ("--prefix-cache-entries", "0")
    )
    with server(
        args.binary,
        CHECKPOINT,
        args.out / "server",
        1,
        launch=LaunchOptions(flags=PARSERS + cache_flags, mtp=args.mtp, graph=args.live),
    ) as port:
        result = (
            {"cache": cache(port, args.out)}
            if args.lmcache_socket
            else exercise(
                port,
                "live" if args.live else "cpu",
            )
        )
    if not args.live and not args.lmcache_socket:
        result["runtime-errors"] = runtime_errors(args.binary, args.out)
    if not args.lmcache_socket:
        result["ollama-collision"] = ollama_collision(
            args.binary, args.out / "ollama-collision", graph=args.live, mtp=args.mtp
        )
    (args.out / "wire.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print("Verified " + ", ".join(result))


if __name__ == "__main__":
    main()
