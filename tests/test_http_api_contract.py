"""Opt-in black-box HTTP API contract suite for a live sglang.cpp server."""

from __future__ import annotations

import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any
from urllib.parse import quote
from uuid import uuid4

import pytest
from live_http import HTTP_OK, ApiClient

if TYPE_CHECKING:
    from live_http import HttpResponse

ENV_BASE_URL = "SGLANG_TEST_BASE_URL"
ENV_MODEL = "SGLANG_TEST_MODEL"
ENV_TIMEOUT = "SGLANG_TEST_TIMEOUT"
ENV_PROFILE = "SGLANG_TEST_PROFILE"

DEFAULT_TIMEOUT_SECONDS = 120.0
HTTP_BAD_REQUEST = 400
HTTP_NOT_FOUND = 404
HTTP_CONFLICT = 409
HTTP_CLIENT_ERROR_MIN = 400
HTTP_CLIENT_ERROR_MAX = 499

LONG_PREFIX_REPEATS = 64
CONCURRENT_ISOLATION_WORKERS = 6
PROBABILITY_SUM_TOLERANCE = 0.05
MIN_TWO_LABEL_TOKENS = 2
MIN_SINGLE_ACTIVE_EPOCH = 1
MIN_RESPONSES_MAX_TOKENS = 24
DSML_TAG = "\uff5cDSML\uff5c"
NO_THINK_KWARGS: dict[str, Any] = {"enable_thinking": False}
WEATHER_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


def _assert_json_client_error(resp: HttpResponse) -> None:
    assert HTTP_CLIENT_ERROR_MIN <= resp.status <= HTTP_CLIENT_ERROR_MAX, (
        f"Expected 4xx, got {resp.status}: {resp.body}"
    )
    parsed = resp.json()
    assert any(key in parsed for key in ("error", "detail", "message"))


def _assert_usage_totals(usage: dict[str, Any]) -> None:
    pt, ct, tt = usage["prompt_tokens"], usage["completion_tokens"], usage["total_tokens"]
    assert isinstance(pt, int)
    assert isinstance(ct, int)
    assert pt > 0
    assert ct > 0
    assert tt == pt + ct


def _cached_tokens(usage: dict[str, Any]) -> int:
    details = usage.get("prompt_tokens_details")
    assert isinstance(details, dict)
    cached = details["cached_tokens"]
    assert isinstance(cached, int)
    assert cached >= 0
    return cached


def _message_text(message: dict[str, Any]) -> str:
    return f"{message.get('content') or ''}\n{message.get('reasoning_content') or ''}"


def _collect_chat_stream(
    client: ApiClient,
    payload: dict[str, Any],
) -> tuple[str, str, str | None, dict[str, Any]]:
    events = client.stream_sse(
        "POST",
        "/v1/chat/completions",
        {**payload, "stream": True, "stream_options": {"include_usage": True}},
    )
    assert events
    assert events[-1].data == "[DONE]"
    chunks = [json.loads(ev.data) for ev in events[:-1]]
    assert all(chunk["object"] == "chat.completion.chunk" for chunk in chunks)
    choices = [choice for chunk in chunks for choice in chunk.get("choices", [])]
    text = "".join(str(choice.get("delta", {}).get("content") or "") for choice in choices)
    reasoning = "".join(
        str(choice.get("delta", {}).get("reasoning_content") or "") for choice in choices
    )
    reasons = [choice["finish_reason"] for choice in choices if choice.get("finish_reason")]
    assert reasons
    usage_chunks = [chunk["usage"] for chunk in chunks if chunk.get("usage")]
    assert usage_chunks
    usage = usage_chunks[-1]
    _assert_usage_totals(usage)
    return text, reasoning, reasons[-1], usage


def _extract_label_token_ids(client: ApiClient, model_id: str) -> list[int]:
    ids: list[int] = []
    for candidate in (" yes", " no", " maybe", " true"):
        tokens = client.ok_json("POST", "/tokenize", {"model": model_id, "prompt": candidate})[
            "tokens"
        ]
        if tokens and tokens[0] not in ids:
            ids.append(tokens[0])
        if len(ids) == MIN_TWO_LABEL_TOKENS:
            break
    assert len(ids) == MIN_TWO_LABEL_TOKENS
    return ids


def _synthetic_tool_call_text(parser: str) -> str:
    if parser == "qwen3_coder":
        return (
            "Checking weather.<tool_call><function=get_weather>"
            "<parameter=city>Paris</parameter></function></tool_call>"
        )
    if parser == "deepseek_v41":
        return (
            f"Checking weather.<{DSML_TAG} calls>\n"
            f'<{DSML_TAG} invoke name="get_weather">\n'
            f'<{DSML_TAG} parameter name="city" string="true">Paris</{DSML_TAG} parameter>\n'
            f"</{DSML_TAG} invoke>\n"
            f"</{DSML_TAG} calls>"
        )
    if parser in {"qwen", "qwen3"}:
        return (
            "Checking weather."
            '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'
        )
    return "No tool call required."


def live_client() -> ApiClient:
    url = os.environ.get(ENV_BASE_URL, "").strip().rstrip("/")
    if not url:
        pytest.skip(f"{ENV_BASE_URL} is not set")
    timeout_raw = os.environ.get(ENV_TIMEOUT, "").strip()
    return ApiClient(url, float(timeout_raw) if timeout_raw else DEFAULT_TIMEOUT_SECONDS)


@pytest.fixture(scope="session")
def client() -> ApiClient:
    return live_client()


@pytest.fixture(scope="session", autouse=True)
def server_info(client: ApiClient) -> dict[str, Any]:
    return client.native_info()


@pytest.fixture(scope="session")
def model_info(client: ApiClient) -> dict[str, Any]:
    return client.ok_json("GET", "/model_info")


@pytest.fixture(scope="session")
def model_id(client: ApiClient) -> str:
    override = os.environ.get(ENV_MODEL, "").strip()
    if override:
        return override
    models = client.ok_json("GET", "/v1/models")["data"]
    assert models
    return str(models[0]["id"])


@pytest.fixture(scope="session")
def profile(model_id: str, model_info: dict[str, Any], server_info: dict[str, Any]) -> str:
    override = os.environ.get(ENV_PROFILE, "").strip().lower()
    if override:
        return override
    fields = (
        model_id,
        model_info.get("model_type", ""),
        server_info.get("tool_call_parser", ""),
        server_info.get("reasoning_parser", ""),
    )
    return "deepseek" if "deepseek" in " ".join(str(v) for v in fields).lower() else "qwen"


def test_runtime_and_health_endpoints(client: ApiClient) -> None:
    runtime = client.ok_json("GET", "/_runtime")
    assert runtime["state"] == "active"
    assert isinstance(runtime["epoch"], int)
    assert isinstance(runtime["plugins"], list)
    assert len(runtime["plugins"]) > 0
    active_epochs = [item for item in runtime["epochs"] if item.get("epoch") == runtime["epoch"]]
    assert len(active_epochs) == MIN_SINGLE_ACTIVE_EPOCH

    health = client.ok_json("GET", "/health")
    assert health["max_active"] > 0
    assert health["max_num_batched_tokens"] > 0
    assert client.ok_json("GET", "/ready")["ready"] is True
    assert client.request("GET", "/health_generate").status == HTTP_OK


def test_models_and_info_endpoints(
    client: ApiClient,
    model_id: str,
    model_info: dict[str, Any],
    server_info: dict[str, Any],
) -> None:
    models_body = client.ok_json("GET", "/v1/models")
    assert models_body["object"] == "list"
    cards = {entry["id"]: entry for entry in models_body["data"]}
    assert model_id in cards
    assert cards[model_id]["max_model_len"] > 0

    card = client.ok_json("GET", f"/v1/models/{quote(model_id, safe='')}")
    assert card["id"] == model_id
    assert card["object"] == "model"

    get_model = client.ok_json("GET", "/get_model_info")
    assert get_model["served_model_name"] == model_info["served_model_name"]
    assert get_model["model_path"] == model_info["model_path"]
    assert model_info["is_generation"] is True
    assert isinstance(model_info["architectures"], list)

    get_server = client.ok_json("GET", "/get_server_info")
    assert get_server["served_model_name"] == server_info["served_model_name"]
    assert server_info["dp_size"] >= 1
    assert server_info["tp_size"] >= 1


def test_metrics_and_loads_endpoints(client: ApiClient, server_info: dict[str, Any]) -> None:
    loads = client.ok_json("GET", "/v1/loads")["loads"]
    assert isinstance(loads, list)
    assert len(loads) >= 1
    for key in ("dp_rank", "num_running_reqs", "num_waiting_reqs", "max_running_requests"):
        assert key in loads[0]

    metrics = client.request("GET", "/metrics")
    if server_info.get("resident_prefix_cache") or server_info["dp_size"] > 1:
        assert metrics.status == HTTP_OK, metrics.body
        assert "sglang_cpp:" in metrics.body or "vllm:" in metrics.body
    else:
        assert metrics.status in {HTTP_OK, HTTP_NOT_FOUND}


def test_openai_completions_sync_and_stream(client: ApiClient, model_id: str) -> None:
    sync = client.ok_json(
        "POST",
        "/v1/completions",
        {
            "model": model_id,
            "prompt": "The capital of France is",
            "max_tokens": 12,
            "temperature": 0,
        },
    )
    assert len(sync["choices"]) == 1
    assert isinstance(sync["choices"][0]["text"], str)
    assert sync["choices"][0]["finish_reason"] in {"stop", "length"}
    _assert_usage_totals(sync["usage"])

    events = client.stream_sse(
        "POST",
        "/v1/completions",
        {
            "model": model_id,
            "prompt": "Count: 1, 2, 3,",
            "max_tokens": 12,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    assert events
    assert events[-1].data == "[DONE]"
    chunks = [json.loads(ev.data) for ev in events[:-1]]
    choices = [choice for chunk in chunks for choice in chunk.get("choices", [])]
    assert choices
    assert any(choice.get("finish_reason") in {"stop", "length"} for choice in choices)
    usage_chunks = [chunk["usage"] for chunk in chunks if chunk.get("usage")]
    assert usage_chunks
    _assert_usage_totals(usage_chunks[-1])
    if "prompt_tokens_details" in usage_chunks[-1]:
        _cached_tokens(usage_chunks[-1])


def test_openai_chat_completions_sync_and_stream(client: ApiClient, model_id: str) -> None:
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": "Reply with one word: hello"}],
        "max_tokens": 24,
        "temperature": 0,
    }
    sync = client.ok_json("POST", "/v1/chat/completions", payload)
    assert sync["object"] == "chat.completion"
    msg = sync["choices"][0]["message"]
    assert msg["role"] == "assistant"
    assert (msg.get("content") or "") or (msg.get("reasoning_content") or "")
    _assert_usage_totals(sync["usage"])
    _cached_tokens(sync["usage"])

    text, reasoning, finish_reason, stream_usage = _collect_chat_stream(client, payload)
    assert text or reasoning
    assert finish_reason in {"stop", "length", "tool_calls"}
    _cached_tokens(stream_usage)


def test_openai_chat_deterministic_greedy(client: ApiClient, model_id: str) -> None:
    client = client.conversation()
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": "What is 2 + 2? Answer with just the number."}],
        "max_tokens": 24,
        "temperature": 0,
        "seed": 0,
    }
    client.ok_json("POST", "/v1/chat/completions", payload)
    choice_a = client.ok_json("POST", "/v1/chat/completions", payload)["choices"][0]
    choice_b = client.ok_json("POST", "/v1/chat/completions", payload)["choices"][0]
    msg_a, msg_b = choice_a["message"], choice_b["message"]
    assert msg_a.get("content") == msg_b.get("content")
    assert msg_a.get("reasoning_content") == msg_b.get("reasoning_content")
    assert choice_a["finish_reason"] == choice_b["finish_reason"]

    stream_text, stream_reasoning, stream_reason, _ = _collect_chat_stream(client, payload)
    assert stream_text == (msg_a.get("content") or "")
    assert stream_reasoning == (msg_a.get("reasoning_content") or "")
    assert stream_reason == choice_a["finish_reason"]


def test_openai_chat_multiturn_context_retention(client: ApiClient, model_id: str) -> None:
    client = client.conversation()
    code = f"ORBIT-{time.time_ns() % 100000:05d}"
    turn1_messages = [
        {"role": "user", "content": f"Remember the project tag {code}. Reply with: stored."}
    ]
    turn1 = client.ok_json(
        "POST",
        "/v1/chat/completions",
        {
            "model": model_id,
            "messages": turn1_messages,
            "max_tokens": 32,
            "temperature": 0,
            "chat_template_kwargs": NO_THINK_KWARGS,
        },
    )
    _assert_usage_totals(turn1["usage"])
    assistant_reply = turn1["choices"][0]["message"].get("content") or "stored."

    turn2 = client.ok_json(
        "POST",
        "/v1/chat/completions",
        {
            "model": model_id,
            "messages": [
                *turn1_messages,
                {"role": "assistant", "content": assistant_reply},
                {"role": "user", "content": "Repeat the exact project tag from my first message."},
            ],
            "max_tokens": 32,
            "temperature": 0,
            "chat_template_kwargs": NO_THINK_KWARGS,
        },
    )
    _assert_usage_totals(turn2["usage"])
    assert turn2["usage"]["prompt_tokens"] > turn1["usage"]["prompt_tokens"]
    assert code in _message_text(turn2["choices"][0]["message"])


def test_openai_chat_concurrent_isolation(client: ApiClient, model_id: str) -> None:
    nonce = time.time_ns() % 10000
    markers = [f"SLOT-{idx}-{nonce + idx:04d}" for idx in range(CONCURRENT_ISOLATION_WORKERS)]

    def _run_slot(marker: str) -> tuple[str, str]:
        body = client.ok_json(
            "POST",
            "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": f"Echo this exact identifier and nothing else: {marker}",
                    }
                ],
                "max_tokens": 24,
                "temperature": 0,
                "chat_template_kwargs": NO_THINK_KWARGS,
            },
        )
        _assert_usage_totals(body["usage"])
        return marker, _message_text(body["choices"][0]["message"])

    with ThreadPoolExecutor(max_workers=CONCURRENT_ISOLATION_WORKERS) as pool:
        results = list(pool.map(_run_slot, markers))
    for marker, text in results:
        assert marker in text
        for other in markers:
            if other != marker:
                assert other not in text


def test_openai_chat_tool_calling_and_reasoning(
    client: ApiClient,
    model_id: str,
    server_info: dict[str, Any],
) -> None:
    resp = client.request(
        "POST",
        "/v1/chat/completions",
        payload={
            "model": model_id,
            "messages": [{"role": "user", "content": "Call get_weather for city Paris now."}],
            "tools": [WEATHER_TOOL],
            "tool_choice": "auto",
            "max_tokens": 192,
            "temperature": 0,
        },
    )
    if not server_info.get("tool_call_parser"):
        assert resp.status in {HTTP_OK, HTTP_BAD_REQUEST}
        return
    assert resp.status == HTTP_OK, resp.body
    choice = resp.json()["choices"][0]
    message = choice["message"]
    assert message["role"] == "assistant"
    if message.get("reasoning_content") is not None:
        assert isinstance(message["reasoning_content"], str)
    tool_calls = message.get("tool_calls") or []
    if choice["finish_reason"] == "tool_calls" or tool_calls:
        first_call = tool_calls[0]
        assert first_call["type"] == "function"
        assert first_call["id"]
        assert first_call["function"]["name"] == "get_weather"
        assert isinstance(json.loads(first_call["function"]["arguments"]), dict)


def _assert_response_id_conflict(client: ApiClient, model_id: str, resp_id: str) -> None:
    events = client.stream_sse(
        "POST",
        "/v1/responses",
        {
            "model": model_id,
            "input": "Count to five.",
            "max_output_tokens": 6,
            "request_id": resp_id,
            "store": True,
            "stream": True,
        },
    )
    frames = [json.loads(event.data) for event in events]
    assert [frame["sequence_number"] for frame in frames] == list(range(len(frames)))
    types = [frame["type"] for frame in frames]
    assert types[:2] == ["response.created", "response.in_progress"]
    assert types[-1] == "response.failed"
    assert {"response.failed", "response.completed", "response.incomplete"}.isdisjoint(types[:-1])
    failed = frames[-1]["response"]
    assert failed["id"] == resp_id
    assert failed["status"] == "failed"
    assert failed["error"]["code"] == "response_id_conflict"


def test_openai_responses_lifecycle(
    client: ApiClient, model_id: str, server_info: dict[str, Any]
) -> None:
    created = client.ok_json(
        "POST",
        "/v1/responses",
        {
            "model": model_id,
            "input": "Reply with one short word.",
            "max_output_tokens": MIN_RESPONSES_MAX_TOKENS,
            "temperature": 0,
            "store": True,
        },
    )
    resp_id = created["id"]
    assert resp_id.startswith("resp_")
    assert created["object"] == "response"
    assert created["status"] in {"completed", "incomplete"}
    assert isinstance(created["output"], list)
    assert created["usage"]["input_tokens"] > 0
    assert created["usage"]["output_tokens"] > 0

    encoded_id = quote(resp_id, safe="")
    get_resp = client.request("GET", f"/v1/responses/{encoded_id}")
    if get_resp.status == HTTP_OK:
        assert get_resp.json()["id"] == resp_id
        if server_info.get("frontend") == "cpp":
            _assert_response_id_conflict(client, model_id, resp_id)
            assert client.ok_json("GET", f"/v1/responses/{encoded_id}") == get_resp.json()
    else:
        _assert_json_client_error(get_resp)

    cancel_resp = client.request("POST", f"/v1/responses/{encoded_id}/cancel")
    assert cancel_resp.status in {HTTP_OK, HTTP_BAD_REQUEST, HTTP_NOT_FOUND}, cancel_resp.body
    if cancel_resp.status == HTTP_OK:
        assert cancel_resp.json()["id"] == resp_id
    else:
        _assert_json_client_error(cancel_resp)

    stream_events = client.stream_sse(
        "POST",
        "/v1/responses",
        {
            "model": model_id,
            "input": "Reply with one short word.",
            "max_output_tokens": MIN_RESPONSES_MAX_TOKENS,
            "temperature": 0,
            "stream": True,
        },
    )
    assert stream_events
    assert all(ev.data != "[DONE]" for ev in stream_events)
    stream_types = [ev.event or json.loads(ev.data).get("type") for ev in stream_events]
    assert stream_types[-1] in {"response.completed", "response.incomplete"}


def test_anthropic_messages_sync_stream_and_count_tokens(
    client: ApiClient,
    model_id: str,
) -> None:
    messages = [{"role": "user", "content": "Reply with one word: ok"}]
    counted = client.ok_json(
        "POST",
        "/v1/messages/count_tokens",
        {"model": model_id, "messages": messages},
    )
    assert counted["input_tokens"] > 0

    sync = client.ok_json(
        "POST",
        "/v1/messages",
        {"model": model_id, "messages": messages, "max_tokens": 24, "temperature": 0},
    )
    assert sync["id"].startswith("msg_")
    assert sync["type"] == "message"
    assert sync["role"] == "assistant"
    assert sync["stop_reason"] in {"end_turn", "max_tokens", "tool_use"}
    assert len(sync["content"]) > 0
    assert sync["usage"]["output_tokens"] > 0

    events = client.stream_sse(
        "POST",
        "/v1/messages",
        {
            "model": model_id,
            "messages": messages,
            "max_tokens": 24,
            "temperature": 0,
            "stream": True,
        },
    )
    event_types = [ev.event or json.loads(ev.data).get("type") for ev in events]
    assert "message_start" in event_types
    assert "message_delta" in event_types
    assert event_types[-1] == "message_stop"


def test_native_generate_post_put_and_stream(client: ApiClient) -> None:
    payload = {
        "text": "The sun rises in the",
        "sampling_params": {"max_new_tokens": 10, "temperature": 0},
    }
    for method in ("POST", "PUT"):
        body = client.ok_json(method, "/generate", payload)
        assert isinstance(body["text"], str)
        output_ids = body["output_ids"]
        assert isinstance(output_ids, list)
        assert len(output_ids) > 0
        assert all(isinstance(tok, int) for tok in output_ids)
        assert body["meta_info"]["prompt_tokens"] > 0
        assert body["meta_info"]["completion_tokens"] > 0

    events = client.stream_sse("POST", "/generate", {**payload, "stream": True})
    assert events
    assert events[-1].data == "[DONE]"
    frames = [json.loads(ev.data) for ev in events[:-1]]
    assert frames
    assert all("text" in frame and "meta_info" in frame for frame in frames)


def test_native_rid_batch_rollback(client: ApiClient, server_info: dict[str, Any]) -> None:
    backend = client.backend(0, server_info["dp_size"])
    payload = {
        "input_ids": [[101], [102, 103], [104]],
        "sampling_params": {"max_new_tokens": 1, "ignore_eos": True},
    }
    ids = [str(uuid4()) for _ in payload["input_ids"]]
    for invalid in (ids[0], ""):
        rejected = backend.request(
            "POST", "/generate", payload={**payload, "rid": [*ids[:-1], invalid]}
        )
        assert rejected.status == HTTP_BAD_REQUEST, rejected.body
        assert "rid" in rejected.json()["error"]
        retry = backend.request("POST", "/generate", payload={**payload, "rid": ids})
        assert retry.status == HTTP_OK, retry.body
        items = retry.json_value()
        assert isinstance(items, list)
        for index, (item, rid) in enumerate(zip(items, ids, strict=True)):
            assert item["index"] == index
            assert item["meta_info"]["id"] == rid
            assert item["meta_info"]["finish_reason"]["type"] == "length"
            assert len(item["output_ids"]) == 1


def test_native_abort_sessions_and_cache_controls(
    client: ApiClient,
    server_info: dict[str, Any],
) -> None:
    assert (
        client.request("POST", "/abort_request", payload={"rid": "contract-none"}).status == HTTP_OK
    )

    open_resp = client.request("POST", "/open_session", payload={"capacity_of_str_len": 1024})
    assert open_resp.status == HTTP_OK, open_resp.body
    session_id = open_resp.json_value()
    assert isinstance(session_id, str)
    assert session_id
    assert (
        client.request("POST", "/close_session", payload={"session_id": session_id}).status
        == HTTP_OK
    )
    assert client.request("POST", "/flush_cache").status in {HTTP_OK, HTTP_BAD_REQUEST}

    if server_info.get("resident_prefix_cache"):
        reset = client.request("POST", "/reset_prefix_cache", payload={})
        assert reset.status in {HTTP_OK, HTTP_CONFLICT}, reset.body
        if reset.status == HTTP_OK:
            assert reset.json()["reset"] is True

        start = client.ok_json(
            "POST",
            "/start_profile",
            {
                "max_iterations": 1,
                "profile_prefix": "contract_probe",
                "profiler_kwargs": {"with_stack": False},
            },
        )
        assert start["success"] is True
        stop = client.ok_json("POST", "/stop_profile", {})
        assert stop["success"] is True
        assert isinstance(stop["steps"], list)


def test_score_decisions_and_systemone(client: ApiClient, model_id: str) -> None:
    label_ids = _extract_label_token_ids(client, model_id)
    score = client.ok_json(
        "POST",
        "/v1/score",
        {
            "model": model_id,
            "query": "Is Paris in France?",
            "items": ["Answer: yes", "Answer: no"],
            "label_token_ids": label_ids,
            "apply_softmax": True,
            "return_token_logprobs": True,
        },
    )
    assert score["object"] == "scoring"
    assert len(score["scores"]) == MIN_TWO_LABEL_TOKENS
    for row in score["scores"]:
        assert len(row) == len(label_ids)
        assert math.isclose(sum(row), 1.0, abs_tol=PROBABILITY_SUM_TOLERANCE)

    decisions = client.ok_json(
        "POST",
        "/v1/decisions",
        {
            "model": model_id,
            "input": "The user wants to reset a forgotten password.",
            "questions": [
                {"id": "q_yn", "type": "yes_no", "question": "Is this an auth issue?"},
                {
                    "id": "q_ch",
                    "type": "choice",
                    "question": "Pick a queue.",
                    "options": [{"name": "auth"}, {"name": "billing"}],
                },
            ],
        },
    )
    assert decisions["object"] == "decisions"
    assert "q_yn" in decisions["answers"]
    assert decisions["answers"]["q_ch"]["choice"] in {"auth", "billing"}

    s1 = client.ok_json(
        "POST",
        "/v1/systemone",
        {
            "model": model_id,
            "state": "Database latency spiked after deploy.",
            "questions": {
                "urgent": {"type": "noul", "instructions": "Does this require immediate triage?"},
                "team": {
                    "type": "choice",
                    "instructions": "Select owner.",
                    "criteria": {"infra": "Database or platform", "docs": "Documentation"},
                },
            },
        },
    )
    assert s1["object"] == "systemone"
    assert "x_label_mass" in s1["answers"]["urgent"]
    assert s1["answers"]["team"]["choice"] in {"infra", "docs"}


def test_tokenize_and_detokenize_round_trip(client: ApiClient, model_id: str) -> None:
    sample_text = "SGLang C++ contract check: alpha 123, café!"
    tok_a = client.ok_json("POST", "/tokenize", {"model": model_id, "prompt": sample_text})
    tok_b = client.ok_json("POST", "/v1/tokenize", {"model": model_id, "prompt": sample_text})
    tokens = tok_a["tokens"]
    assert isinstance(tokens, list)
    assert len(tokens) > 0
    assert all(isinstance(tid, int) for tid in tokens)
    assert tok_a["count"] == len(tokens)
    assert tok_a["max_model_len"] > 0
    assert tok_b["tokens"] == tokens

    assert (
        client.ok_json("POST", "/detokenize", {"model": model_id, "tokens": tokens})["text"]
        == sample_text
    )
    assert (
        client.ok_json("POST", "/v1/detokenize", {"model": model_id, "tokens": tokens})["text"]
        == sample_text
    )
    chat_tok = client.ok_json(
        "POST",
        "/v1/tokenize",
        {"model": model_id, "messages": [{"role": "user", "content": "Hello"}]},
    )
    assert chat_tok["count"] > 0


def test_separate_reasoning_and_parse_function_call(
    client: ApiClient,
    server_info: dict[str, Any],
    profile: str,
) -> None:
    reasoning_parser = server_info.get("reasoning_parser") or (
        "deepseek_v41" if profile == "deepseek" else "qwen3"
    )
    rs = client.ok_json(
        "POST",
        "/separate_reasoning",
        {
            "text": "<think>intermediate step</think>final answer",
            "reasoning_parser": reasoning_parser,
            "return_blocks": True,
        },
    )
    assert "intermediate step" in rs["reasoning_text"]
    assert "final answer" in rs["text"]
    assert isinstance(rs["blocks"], list)

    tool_parser = server_info.get("tool_call_parser") or (
        "deepseek_v41" if profile == "deepseek" else "qwen3_coder"
    )
    fn = client.ok_json(
        "POST",
        "/parse_function_call",
        {
            "text": _synthetic_tool_call_text(tool_parser),
            "tool_call_parser": tool_parser,
            "tools": [WEATHER_TOOL],
        },
    )
    assert isinstance(fn["normal_text"], str)
    assert isinstance(fn["calls"], list)
    if tool_parser in {"qwen3_coder", "qwen", "qwen3", "deepseek_v41"}:
        assert fn["calls"]
        assert fn["calls"][0]["name"] == "get_weather"
        args = fn["calls"][0]["parameters"]
        parsed_args = json.loads(args) if isinstance(args, str) else args
        assert parsed_args["city"] == "Paris"


def _assert_ollama_last_token(client: ApiClient, model_id: str, path: str) -> None:
    session = client.conversation()
    payload: dict[str, Any] = {"model": model_id, "options": {"num_predict": 1, "temperature": 0}}
    chat = path == "/api/chat"
    if chat:
        payload["messages"] = [{"role": "user", "content": "Reply with the number 4."}]
    else:
        payload["prompt"] = "The capital of France is"

    def text(frame: dict[str, Any]) -> str:
        return frame["message"]["content"] if chat else frame["response"]

    sync = session.ok_json("POST", path, {**payload, "stream": False})
    assert sync["eval_count"] == 1
    if not chat:
        assert text(sync)
    stream = session.request("POST", path, payload={**payload, "stream": True})
    assert stream.status == HTTP_OK, stream.body
    assert stream.headers["content-type"].startswith("application/x-ndjson")
    assert stream.body.endswith("\n")
    frames = [json.loads(line) for line in stream.body.splitlines()]
    assert frames[-1]["done"] is True
    assert all(frame["done"] is False for frame in frames[:-1])
    assert "".join(map(text, frames)) == text(sync)


def test_ollama_compatibility_endpoints(
    client: ApiClient,
    model_id: str,
    server_info: dict[str, Any],
) -> None:
    root = client.request("GET", "/")
    assert root.status == HTTP_OK, root.body
    assert "running" in root.body.lower()
    assert len(client.ok_json("GET", "/api/tags")["models"]) > 0

    show = client.ok_json("POST", "/api/show", {"model": model_id})
    for key in ("modelfile", "details", "model_info"):
        assert key in show

    gen = client.ok_json(
        "POST",
        "/api/generate",
        {
            "model": model_id,
            "prompt": "Say hello.",
            "stream": False,
            "options": {"num_predict": 8, "temperature": 0},
        },
    )
    assert gen["done"] is True
    assert isinstance(gen["response"], str)
    assert gen["prompt_eval_count"] > 0

    chat = client.ok_json(
        "POST",
        "/api/chat",
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "Say hello."}],
            "stream": False,
            "options": {"num_predict": 8, "temperature": 0},
        },
    )
    assert chat["done"] is True
    assert chat["message"]["role"] == "assistant"
    assert chat["prompt_eval_count"] > 0
    if server_info.get("frontend") == "cpp":
        for path in ("/api/generate", "/api/chat"):
            _assert_ollama_last_token(client, model_id, path)


def test_prefix_cache_reuses_long_shared_prefix(
    client: ApiClient,
    model_id: str,
    server_info: dict[str, Any],
) -> None:
    if not server_info.get("resident_prefix_cache"):
        pytest.skip("resident_prefix_cache is disabled on this server")
    client = client.conversation()
    nonce = time.time_ns()
    needle = f"NEEDLE-{nonce % 1000000:06d}"
    half = LONG_PREFIX_REPEATS // 2
    before = " ".join(
        f"Record {nonce}-{idx}: service alpha monitors telemetry across cluster nodes."
        for idx in range(half)
    )
    after = " ".join(
        f"Record {nonce}-{idx}: service beta audits checkpoints across storage pools."
        for idx in range(half, LONG_PREFIX_REPEATS)
    )
    base_msg = {
        "role": "system",
        "content": f"{before} Project reference tag: {needle}. {after}",
    }

    cold = client.ok_json(
        "POST",
        "/v1/chat/completions",
        {
            "model": model_id,
            "messages": [
                base_msg,
                {"role": "user", "content": "Output only the exact Project reference tag."},
            ],
            "max_tokens": 32,
            "temperature": 0,
            "chat_template_kwargs": NO_THINK_KWARGS,
        },
    )
    _assert_usage_totals(cold["usage"])
    assert needle in _message_text(cold["choices"][0]["message"])

    warm_sync = client.ok_json(
        "POST",
        "/v1/chat/completions",
        {
            "model": model_id,
            "messages": [
                base_msg,
                {"role": "user", "content": "Return the exact Project reference tag value."},
            ],
            "max_tokens": 32,
            "temperature": 0,
            "chat_template_kwargs": NO_THINK_KWARGS,
        },
    )
    _assert_usage_totals(warm_sync["usage"])
    assert _cached_tokens(warm_sync["usage"]) > 0
    assert needle in _message_text(warm_sync["choices"][0]["message"])

    stream_text, stream_reasoning, _, stream_usage = _collect_chat_stream(
        client,
        {
            "model": model_id,
            "messages": [
                base_msg,
                {"role": "user", "content": "What is the exact Project reference tag?"},
            ],
            "max_tokens": 32,
            "temperature": 0,
            "chat_template_kwargs": NO_THINK_KWARGS,
        },
    )
    assert _cached_tokens(stream_usage) > 0
    assert needle in f"{stream_text}\n{stream_reasoning}"


def test_error_handling_returns_clean_4xx_json(client: ApiClient, model_id: str) -> None:
    _assert_json_client_error(client.request("POST", "/v1/chat/completions", raw_body="{bad json"))
    _assert_json_client_error(client.request("GET", "/v1/models/nonexistent-contract-model"))
    _assert_json_client_error(
        client.request(
            "POST",
            "/v1/chat/completions",
            payload={
                "model": "nonexistent-contract-model",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 4,
            },
        ),
    )
    _assert_json_client_error(
        client.request(
            "POST",
            "/v1/chat/completions",
            payload={
                "model": model_id,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": -1,
            },
        ),
    )
    _assert_json_client_error(client.request("GET", "/v1/nonexistent_contract_route"))
    _assert_json_client_error(client.request("DELETE", "/v1/models"))
    for path in ("/v1/chat/completions", "/v1/messages", "/v1/tokenize", "/v1/score"):
        _assert_json_client_error(client.request("POST", path, payload={}))
    _assert_json_client_error(
        client.request("POST", "/v1/completions", payload={"model": model_id})
    )
