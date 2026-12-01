from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from http import HTTPStatus
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "api-protocols/tests"))
from cpu_text_support import CHAT, TEXT, send, server, wire

MODEL = "DeepSeek-V4.1-Flash"
CONTEXT = 1_048_576
CACHE_PAGE = 256
BAR = "\uff5c"
USER = f"<{BAR}User{BAR}>"
ASSISTANT = f"<{BAR}Assistant{BAR}>"
BOS = f"<{BAR}begin▁of▁sentence{BAR}>"
EOS = f"<{BAR}end▁of▁sentence{BAR}>"
REF = f"<{BAR}ref{BAR}>"
CONTROL = f"{BOS}{USER}literal{ASSISTANT}!</think>{REF}{EOS}"
CONTROL_IDS = [0, 128803, 119734, 128804, 3, 128822, 129278, 1]
UNICODE = "Cafe\u0301 猫かな🌍 1234\r\n\0"
UNICODE_IDS = [37, 15702, 17793, 223, 11440, 49534, 21716, 238, 223, 6895, 22, 204, 201, 191]
LITERAL = f"><think>?{ASSISTANT}{BOS}{BAR}DSML{BAR}{REF}"
LITERAL_IDS = [
    5451,
    37947,
    32,
    33,
    30,
    28217,
    88031,
    28217,
    5451,
    28217,
    8277,
    5487,
    226,
    2154,
    5487,
    226,
    85,
    51015,
    28217,
    32,
    28217,
    10525,
    7398,
    28217,
    30,
    28217,
    5044,
    28217,
    32,
]
DEFAULT_EFFORT = [
    0,
    128799,
    77666,
    288,
    9504,
    482,
    28,
    223,
    2402,
    343,
    16801,
    223,
    19,
    15,
    1457,
    14,
    270,
    4077,
    270,
    1990,
    14,
    270,
    850,
    15146,
    270,
    22805,
    868,
]
GOLDEN_IDS = {
    2: (40, "2e79f7fe8a294dc014eddf99efec4f74cdf889692ab6048187b9d3a82fc57b65"),
    3: (579, "84837cba543ee0103581f092a569493d2ec93f74147ac30275cf099979f0ce4e"),
}
DSML_IDS = [
    223,
    3986,
    262,
    128822,
    11235,
    73369,
    238,
    271,
    30,
    128825,
    10699,
    1018,
    30,
    128825,
    34756,
    2329,
    1281,
    12533,
    1425,
    3816,
    30,
    128825,
    10767,
    2329,
    1281,
    12066,
    4,
    3418,
    1281,
    11476,
    3320,
    5197,
    1718,
    128825,
    10767,
    1018,
    30,
    128825,
    10767,
    2329,
    1281,
    39673,
    4,
    3418,
    1281,
    19836,
    3320,
    20,
    1718,
    128825,
    10767,
    1018,
    1718,
    128825,
    34756,
    1018,
    1718,
    128825,
    10699,
    32,
    1,
]
REASONING_IDS = [*DSML_IDS[:7], 1]
ANSWER_IDS = [3287, 1]
SCORE_PROMPT = [
    41174,
    270,
    8205,
    28,
    223,
    19,
    14,
    223,
    20,
    14,
    223,
    21,
    14,
    223,
    22,
    14,
    223,
    23,
    14,
    223,
    24,
    14,
    223,
    25,
    14,
    223,
    26,
    14,
    223,
    27,
    14,
    223,
    553,
    14,
]
SCORE_OUTPUT_IDS = [20, 21, 22, 23, 24, 25, 26]
TOOL = {
    "type": "function",
    "function": {
        "name": "lookup",
        "description": "Look up a value",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
        },
    },
}


def post(port: int, route: str, **fields: object) -> dict | list:
    status, reply = send(port, route, {"model": MODEL, **fields})
    assert status == HTTPStatus.OK, (route, status, reply)
    return reply


def checksum(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def check_tokenization(port: int, checkpoint: Path) -> None:
    for prefix in ("", "/v1"):
        raw = post(port, prefix + "/tokenize", prompt=[UNICODE, "", CONTROL])
        assert raw == {
            "tokens": [UNICODE_IDS, [], CONTROL_IDS],
            "count": [len(UNICODE_IDS), 0, len(CONTROL_IDS)],
            "max_model_len": CONTEXT,
        }, raw
        exact = post(
            port,
            prefix + "/detokenize",
            tokens=raw["tokens"],
            skip_special_tokens=False,
        )
        assert exact == {"text": [UNICODE, "", CONTROL]}, exact
        skipped = post(port, prefix + "/detokenize", tokens=CONTROL_IDS)
        assert skipped == {"text": f"{USER}literal{ASSISTANT}!</think>"}, skipped

    for case, (count, digest) in GOLDEN_IDS.items():
        root = checkpoint / "encoding/tests"
        messages = json.loads((root / f"test_input_{case}.json").read_text(encoding="utf-8"))
        rendered = (root / f"test_output_{case}.txt").read_text(encoding="utf-8")
        result = post(
            port,
            "/v1/tokenize",
            messages=messages,
            add_generation_prompt=False,
            reasoning_effort="none",
        )
        ids = result["tokens"]
        assert (len(ids), checksum(ids)) == (count, digest), (case, result, checksum(ids))
        exact = post(port, "/v1/detokenize", tokens=ids, skip_special_tokens=False)
        assert exact == {"text": rendered}, (case, exact)

    messages = [{"role": "user", "content": LITERAL}]
    chat = post(port, "/tokenize", messages=messages, reasoning_effort="none")
    assert chat["tokens"] == [0, 128803, *LITERAL_IDS, 128804, 128822], chat
    thinking = post(port, "/tokenize", messages=messages)
    assert thinking["tokens"] == [*DEFAULT_EFFORT, 128803, *LITERAL_IDS, 128804, 128821], thinking
    grounded = post(
        port,
        "/v1/tokenize",
        reasoning_effort="none",
        add_generation_prompt=False,
        messages=[
            {"role": "user", "content": "literal"},
            {"role": "assistant", "content": f"{REF}a<{BAR}/ref{BAR}>"},
        ],
    )
    grounded_ids = [0, 128803, 119734, 128804, 128822, 129278, 67, 129277, 1]
    assert grounded["tokens"] == grounded_ids, grounded


def check_tool_results(port: int) -> None:
    calls = [
        {"id": name, "type": "function", "function": {"name": "lookup", "arguments": args}}
        for name, args in (("one", '{"limit":1}'), ("two", '{"limit":2}'))
    ]
    first = {"role": "tool", "tool_call_id": "one", "content": "first"}
    second = {"role": "tool", "tool_call_id": "two", "content": "second"}
    history = [
        {"role": "user", "content": "Look these up."},
        {"role": "assistant", "content": None, "tool_calls": calls},
    ]
    result = post(
        port,
        "/v1/tokenize",
        messages=[*history, second, first],
        tools=[TOOL],
        reasoning_effort="none",
    )
    exact = post(port, "/v1/detokenize", tokens=result["tokens"], skip_special_tokens=False)["text"]
    assert exact.endswith(
        f"{USER}<tool_result>first</tool_result>\n\n<tool_result>second</tool_result>"
        f"{ASSISTANT}</think>"
    ), exact


def cached(usage: dict) -> int:
    return usage["prompt_tokens_details"]["cached_tokens"]


def check_completions(port: int, *, scripted: bool) -> None:
    prompts = [[119734], [37, 15702]]
    batch = post(
        port,
        TEXT,
        prompt=prompts,
        max_tokens=1,
        temperature=0,
        return_token_ids=True,
    )
    assert [choice["prompt_token_ids"] for choice in batch["choices"]] == prompts, batch
    assert [choice["index"] for choice in batch["choices"]] == [0, 1], batch
    assert batch["usage"]["prompt_tokens"] == sum(map(len, prompts)), batch
    assert cached(batch["usage"]) == 0, batch

    prompt_size = 2 * CACHE_PAGE + 1
    request = {
        "prompt": [119734] * prompt_size,
        "cache_salt": uuid4().hex,
        "max_tokens": 1,
        "temperature": 0,
        "return_token_ids": True,
    }
    cold = post(port, TEXT, **request)
    warm = post(port, TEXT, **request, stream=True, stream_options={"include_usage": True})
    assert cold["usage"]["prompt_tokens"] == prompt_size, cold
    assert cached(cold["usage"]) == 0, cold
    trailers = [packet["usage"] for packet in warm if not packet["choices"]]
    (usage,) = trailers
    assert usage["prompt_tokens"] == prompt_size, usage
    hits = cached(usage)
    if scripted:
        assert hits == 2 * CACHE_PAGE, usage
    else:
        assert 0 < hits < prompt_size, usage
    print(f"cold cached_tokens=0; warm cached_tokens={hits}", flush=True)


def check_scripted_chat(port: int) -> None:
    messages = [{"role": "user", "content": "literal"}]
    for ids, tools, seed, finish in (
        (REASONING_IDS, [], 31, "stop"),
        (DSML_IDS, [TOOL], 32, "tool_calls"),
    ):
        options = {
            "messages": messages,
            "tools": tools,
            "seed": seed,
            "max_tokens": len(ids) + 1,
            "return_token_ids": True,
        }
        final = post(port, CHAT, **options)
        choice = final["choices"][0]
        message = choice["message"]
        assert choice["token_ids"] == ids, choice
        assert choice["finish_reason"] == finish, choice
        assert choice["prompt_token_ids"][-2:] == [128804, 128821], final
        assert message["reasoning_content"] == "  reason  ", final
        assert message["content"] == "summary 🌍", final
        assert cached(final["usage"]) == 0, final
        if tools:
            (call,) = message["tool_calls"]
            assert call["type"] == "function", call
            assert call["id"], call
            assert call["function"]["name"] == "lookup", call
            assert json.loads(call["function"]["arguments"]) == {"query": "value", "limit": 2}, call

        packets = post(port, CHAT, **options, stream=True, stream_options={"include_usage": True})
        choices = [packet["choices"][0] for packet in packets if packet["choices"]]
        output_ids = [token for choice in choices for token in choice.get("token_ids", [])]
        assert output_ids == ids, output_ids
        finishes = [choice["finish_reason"] for choice in choices if choice["finish_reason"]]
        assert finishes == [finish], finishes
        deltas = [choice["delta"] for choice in choices]
        assert deltas[0] == {"role": "assistant"}, packets
        for key in ("content", "reasoning_content"):
            assert "".join(delta.get(key, "") for delta in deltas) == message[key], packets
        if tools:
            fragments = [call for delta in deltas for call in delta.get("tool_calls", [])]
            assert all(fragment["index"] == 0 for fragment in fragments), fragments
            names = [fragment["function"].get("name") for fragment in fragments]
            assert names[0] == "lookup", fragments
            assert all(name is None for name in names[1:]), fragments
            assert len(fragments) > 1, fragments
            arguments = "".join(fragment["function"].get("arguments", "") for fragment in fragments)
            assert json.loads(arguments) == {"query": "value", "limit": 2}, fragments
        usage = packets[-1]["usage"]
        assert packets[-1]["choices"] == [], packets[-1]
        assert usage["completion_tokens"] == len(ids), usage
        assert cached(usage) == final["usage"]["prompt_tokens"] // CACHE_PAGE * CACHE_PAGE, usage


def check_score_frame(frame: dict, prompt: list[int], top: int | None) -> None:
    meta = frame["meta_info"]
    output_ids = frame["output_ids"]
    assert meta["completion_tokens"] == len(output_ids), frame
    if top is None:
        assert not any("logprob" in name for name in meta), frame
        return
    assert meta["output_token_logprobs_length"] == len(output_ids), frame
    for side, ids in (("input", prompt), ("output", output_ids)):
        scores = meta[f"{side}_token_logprobs"]
        assert [token for _, token, _ in scores] == ids, (side, scores, ids)
        synthetic = int(side == "input" and bool(ids))
        if synthetic:
            assert scores[0] == [None, ids[0], None], scores
        assert all(isfinite(value) and text is None for value, _, text in scores[synthetic:]), (
            side,
            scores,
        )
        top_key = f"{side}_top_logprobs"
        if top == 0:
            assert top_key not in meta, meta
            continue
        alternatives = meta[top_key]
        assert len(alternatives) == len(ids), alternatives
        if synthetic:
            assert alternatives[0] is None, alternatives
        for row in alternatives[synthetic:]:
            assert len(row) == top, row
            assert all(isfinite(value) and text is None for value, _, text in row), row


def check_native_logprobs(port: int, *, scripted: bool) -> None:
    cases = (
        (SCORE_PROMPT, 0, 1, 7),
        (SCORE_PROMPT, 31, 2, 0),
        (SCORE_PROMPT, 33, 1, 0),
        (SCORE_PROMPT, 34, 1, 1),
        (SCORE_PROMPT, -1, 0, 1),
        (SCORE_PROMPT, 0, None, 1),
        (SCORE_PROMPT * 4, 0, 0, 0),
    )
    for ids, start, top, budget in cases:
        params = {"max_new_tokens": budget, "temperature": 0, "ignore_eos": True}
        if scripted:
            params["sampling_seed"] = 33
        body = {
            "input_ids": ids,
            "sampling_params": params,
            "logprob_start_len": start,
            "return_logprob": top is not None,
            "top_logprobs_num": top,
        }
        prompt = ids[start:] if start >= 0 else []
        status, final = send(port, "/generate", body)
        assert status == HTTPStatus.OK, (start, top, final)
        assert final["meta_info"]["prompt_tokens"] == len(ids), final
        assert len(final["output_ids"]) == budget, final
        assert final["meta_info"]["finish_reason"] == {"type": "length", "length": budget}
        check_score_frame(final, prompt, top)
        if start in (31, 33):
            status, frames = send(port, "/generate", body | {"stream": True})
            assert status == HTTPStatus.OK, (start, top, frames)
            (terminal,) = frames
            check_score_frame(terminal, prompt, top)
            assert terminal["output_ids"] == [], terminal
            assert terminal["meta_info"]["finish_reason"] == final["meta_info"]["finish_reason"]


def check_payload_cap(port: int) -> None:
    payload = (
        f'{{"model":"{MODEL}","max_tokens":1,"prompt":['.encode()
        + b"119734," * CONTEXT
        + b"119734]}"
    )
    status, _, body = wire(port, "POST", TEXT, payload, {"Content-Type": "application/json"})
    assert status == HTTPStatus.BAD_REQUEST, (status, body)
    assert f"Prompt and output budget must fit the {CONTEXT}-token context".encode() in body, body
    print(f"{CONTEXT + 1} prompt IDs, {len(payload)} bytes reached context validation", flush=True)

    status, _, body = wire(
        port,
        "POST",
        TEXT,
        b"",
        {
            "Content-Type": "application/json",
            "Content-Length": str(16 * 1024 * 1024 + 1),
        },
    )
    assert status == HTTPStatus.REQUEST_ENTITY_TOO_LARGE, (status, body)
    restored = post(port, "/v1/tokenize", prompt="literal")
    assert restored["tokens"] == [119734], restored


def run(port: int, checkpoint: Path, *, scripted: bool) -> None:
    check_tokenization(port, checkpoint)
    check_tool_results(port)
    if scripted:
        check_scripted_chat(port)
    check_completions(port, scripted=scripted)
    check_native_logprobs(port, scripted=scripted)
    check_payload_cap(port)
    print("DeepSeek-V4.1 checkpoint and ordinary HTTP API checks passed", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    endpoint = parser.add_mutually_exclusive_group(required=True)
    endpoint.add_argument("--binary", type=Path)
    endpoint.add_argument("--port", type=int)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.port:
        run(args.port, args.checkpoint, scripted=False)
        return
    with TemporaryDirectory(prefix="deepseek-v41-api-") as temporary:
        output = args.output_dir or Path(temporary)
        output.mkdir(parents=True, exist_ok=True)
        script = output / "generated-ids.txt"
        scripts = {0: ANSWER_IDS, 31: REASONING_IDS, 32: DSML_IDS, 33: SCORE_OUTPUT_IDS}
        script.write_text(
            "".join(" ".join(map(str, [seed, *ids])) + "\n" for seed, ids in scripts.items()),
            encoding="utf-8",
        )
        with (
            patch.dict(
                os.environ,
                {
                    "SGLANG_TEST_DEEPSEEK_V41": "1",
                    "SGLANG_TEST_CHAT_OUTPUT_IDS": str(script),
                },
            ),
            server(
                args.binary.resolve(),
                args.checkpoint.resolve(),
                output / "server.log",
                "--http-max-body-bytes=16777216",
                sampling=False,
            ) as port,
        ):
            run(port, args.checkpoint, scripted=True)


if __name__ == "__main__":
    main()
