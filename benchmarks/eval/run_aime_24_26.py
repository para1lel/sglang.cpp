from __future__ import annotations

import argparse
import http.client
import io
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

HTTP_OK = 200
AIME_MIN = 0
AIME_MAX = 999
DEFAULT_DATASET = Path("artifacts/eval/aime_24_26.jsonl")
DEFAULT_CONCURRENCY = 90
DEFAULT_EFFORT = "max"
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 1.0
DEFAULT_MAX_TOKENS = 900_000
DEFAULT_TIMEOUT = 86_400.0
DEFAULT_PROMPT_SUFFIX = (
    "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
)
VALID_EFFORT_NAMES = frozenset({"none", "minimal", "low", "medium", "high", "xhigh", "max"})
MIN_EFFORT_BUDGET = 1
MAX_EFFORT_BUDGET = 100
EXPECTED_PER_YEAR = 30
EXPECTED_YEARS = (2024, 2025, 2026)
EXPECTED_TOTAL_PROBLEMS = EXPECTED_PER_YEAR * len(EXPECTED_YEARS)
MAX_TOKEN_COUNT = 2**63 - 1

THINK_TAG_RE = re.compile(r"<(/?)think(?:\s[^<>]*)?>", re.IGNORECASE)
ANSWER_MARKER_RE = re.compile(
    r"(?P<box>\\(?:boxed|fbox)\b)\s*"
    r"|\b(?:answer|final(?:\s+(?:answer|result))?)\s*(?:is\b(?:\s*:)?|[:=])"
    r"|\b(?:therefore|thus|hence|so)[,\s]+(?:the\s+)?(?:value|result|number|sum|count|answer)"
    r"[^.\n\\]{0,40}?(?:\bis\b|=)",
    re.IGNORECASE,
)
BOX_SUFFIX_RE = re.compile(r"(?:\.|\\text\{\.\})?(?:\s*(?:\\[)\]]|\${1,2}))?(?:\s*\*\*)?\.?")
BOX_JOIN_RE = re.compile(
    r"(?:\\pmod\s*\{\s*[0-9]+\s*\}\s*)?(?:\\[)\]]|\${1,2})?\s*"
    r"(?:or|and|[+*/=-]|\\(?:times|cdot|div|pm))\s*(?:\\[(\[]|\${1,2})?",
    re.IGNORECASE,
)
ASSIGNMENT_RE = re.compile(r"(?:[a-z](?:_[0-9]+)?|answer)\s*=\s*", re.IGNORECASE)
LATEX_WRAPPER_RE = re.compile(
    r"(?:\\(?:text|textbf|textit|textrm|mathrm|mathbf|mathit|mathsf|mathtt|boldsymbol|operatorname)"
    r"\s*)?\{\s*"
)
LATEX_SPACE_RE = re.compile(r"\\(?:q?quad(?![a-zA-Z])|[,;:!])|~")
LATEX_STYLE_RE = re.compile(r"\\(?:displaystyle|textstyle)(?![a-zA-Z])\s*")
FRAC_RE = re.compile(r"\\(?:d|t)?frac\s*\{\s*(-?\d+)\s*\}\s*\{\s*(-?\d+)\s*\}")
SIMPLE_INT_RE = re.compile(r"[+-]?[0-9]+(?:\.0+)?")
MATH_DELIMITERS = ((r"\(", r"\)"), (r"\[", r"\]"), ("$$", "$$"), ("$", "$"))
MODULAR_BOX_RE = re.compile(
    r"(?:(?:[a-zA-Z](?:_[0-9]+)?\s*\\equiv\s*)?"
    r"(?P<dividends>(?:[+-]?[0-9]+\s*\\equiv\s*)+))?"
    r"\\(?:boxed|fbox)\s*\{\s*(?P<residue>[0-9]+)\s*\}\s*"
    r"\\pmod\s*\{\s*(?P<modulus>[0-9]+)\s*\}"
)
MODULAR_PROSE_RE = re.compile(
    r"\A(?:(?:thus|so|hence|therefore|consequently|finally)[,:]?\s+)?"
    r"(?:(?:it follows that|we (?:obtain|get|have)|(?:the )?(?:remainder|residue|result)(?: is)?)"
    r"[,:]?\s+)?",
    re.IGNORECASE,
)
REQUEST_ERRORS = (
    OSError,
    http.client.HTTPException,
    TypeError,
    ValueError,
    RuntimeError,
)


@dataclass(frozen=True)
class AimeProblem:
    id: str
    year: int
    problem_number: int
    problem: str
    answer: int


@dataclass(frozen=True)
class EvalConfig:
    base_url: str
    model: str
    dataset: Path
    concurrency: int
    reasoning_effort: str | int
    temperature: float
    top_p: float
    max_tokens: int
    timeout: float
    seed: int | None
    prompt_suffix: str
    save_reasoning: bool
    stream: bool = True


@dataclass(frozen=True)
class ProblemResult:
    id: str
    year: int
    problem_number: int
    gold_answer: int
    predicted_answer: int | None
    correct: bool
    extraction_method: str
    finish_reason: str | None
    prompt_tokens: int
    completion_tokens: int
    reasoning_chars: int
    latency_seconds: float
    error: str | None
    content: str
    reasoning_content: str | None = None


def parse_reasoning_effort(raw: str) -> str | int:
    text = raw.strip().lower()
    if text in VALID_EFFORT_NAMES:
        return text
    if text.isdigit():
        value = int(text)
        if MIN_EFFORT_BUDGET <= value <= MAX_EFFORT_BUDGET:
            return value
    raise ValueError(
        f"Invalid reasoning_effort {raw!r}: expected 1..100 or one of {sorted(VALID_EFFORT_NAMES)}"
    )


def _problem_text(raw: dict[str, Any], key: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing or invalid {key}")
    return value.strip()


def _problem_integer(raw: dict[str, Any], key: str) -> int:
    value = raw.get(key)
    if isinstance(value, str) and value.strip().isdecimal():
        return int(value)
    if type(value) is not int:
        raise TypeError(f"Missing or invalid {key}: {value!r}")
    return value


def parse_problem_record(raw: dict[str, Any]) -> AimeProblem:
    problem_id = _problem_text(raw, "id")
    problem = _problem_text(raw, "problem")
    year = _problem_integer(raw, "year")
    problem_number = _problem_integer(raw, "problem_number")
    answer = _problem_integer(raw, "answer")
    if year not in EXPECTED_YEARS:
        raise ValueError(f"Unexpected year {year} for {problem_id}")
    if not 1 <= problem_number <= EXPECTED_PER_YEAR:
        raise ValueError(f"Invalid problem_number {problem_number} for {problem_id}")
    if not AIME_MIN <= answer <= AIME_MAX:
        raise ValueError(f"Answer {answer} out of [0, 999] for {problem_id}")
    return AimeProblem(
        id=problem_id,
        year=year,
        problem_number=problem_number,
        problem=problem,
        answer=answer,
    )


def _problem_rows(path: Path) -> Iterator[AimeProblem]:
    with path.open(encoding="utf-8") as lines:
        for line_no, line in enumerate(lines, start=1):
            if line.isspace():
                continue
            parsed = json.loads(line)
            if not isinstance(parsed, dict):
                raise TypeError(f"Expected JSON object on line {line_no} of {path}")
            yield parse_problem_record(parsed)


def load_dataset(
    path: Path,
    *,
    years: Sequence[int] | None = None,
    limit: int = 0,
) -> list[AimeProblem]:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    if limit < 0:
        raise ValueError("--limit must be nonnegative")
    year_filter = set(years or EXPECTED_YEARS)
    if not year_filter.issubset(EXPECTED_YEARS):
        raise ValueError(f"--years must be selected from {EXPECTED_YEARS}")
    problems: list[AimeProblem] = []
    seen_ids: set[str] = set()
    seen_slots: set[tuple[int, int]] = set()
    seen_texts: set[str] = set()
    for item in _problem_rows(path):
        if item.id in seen_ids:
            raise ValueError(f"Duplicate problem id {item.id!r} in {path}")
        slot = (item.year, item.problem_number)
        if slot in seen_slots:
            raise ValueError(f"Duplicate year/problem number {slot} in {path}")
        text = " ".join(item.problem.split())
        if text in seen_texts:
            raise ValueError(f"Duplicate problem text for {item.id} in {path}")
        seen_ids.add(item.id)
        seen_slots.add(slot)
        seen_texts.add(text)
        if item.year in year_filter:
            problems.append(item)
    expected = len(year_filter) * EXPECTED_PER_YEAR
    if len(problems) != expected:
        raise ValueError(f"Expected {expected} selected problems in {path}, got {len(problems)}")
    return problems[:limit] if limit else problems


def _strip_math_delimiters(expr: str) -> str:
    for left, right in MATH_DELIMITERS:
        if expr.startswith(left) and expr.endswith(right):
            return expr[len(left) : -len(right)].strip()
    return expr


def _strip_latex_wrappers(expr: str) -> str:
    text = LATEX_SPACE_RE.sub(" ", _strip_math_delimiters(expr.strip())).strip()
    style = LATEX_STYLE_RE.match(text)
    start, end = (style.end() if style else 0), len(text)
    while start < end and text[end - 1] == "}":
        wrapper = LATEX_WRAPPER_RE.match(text, start, end)
        if wrapper is None:
            break
        start = wrapper.end()
        end -= 1
        while start < end and text[end - 1].isspace():
            end -= 1
    return text[start:end].removesuffix(".")


def _parse_int_literal(token: str) -> int | None:
    try:
        if SIMPLE_INT_RE.fullmatch(token):
            return int(token.partition(".")[0])
        frac = FRAC_RE.fullmatch(token)
        if frac is not None:
            num, den = int(frac[1]), int(frac[2])
            if den and num % den == 0:
                return num // den
    except ValueError:
        return None
    return None


def normalize_aime_expr(expr: str) -> int | None:
    cleaned = _strip_latex_wrappers(expr)
    assignment = ASSIGNMENT_RE.match(cleaned)
    if assignment:
        cleaned = _strip_latex_wrappers(cleaned[assignment.end() :])
    value = _parse_int_literal(cleaned.strip())
    return value if value is not None and AIME_MIN <= value <= AIME_MAX else None


def visible_final_text(message: dict[str, Any]) -> str:
    raw = message.get("content")
    if not isinstance(raw, str):
        return ""
    depth = start = 0
    for tag in THINK_TAG_RE.finditer(raw):
        if tag[1]:
            depth = max(depth - 1, 0)
            start = tag.end()
        else:
            depth += 1
    return "" if depth else raw[start:].strip()


def _box_end(text: str, start: int) -> int | None:
    depth = 0
    for pos in range(start, len(text)):
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
            if depth == 0:
                return pos
    return None


def _modular_formula(text: str) -> str:
    formula = text.strip().removesuffix(".").rstrip()
    for left, right in MATH_DELIMITERS:
        if formula.endswith(right):
            prefix, opening, inner = formula[: -len(right)].rpartition(left)
            if not opening or r"\pmod" in prefix or prefix.rstrip().endswith(("$", r"\[", r"\(")):
                return ""
            if re.search(r"(?:\bor|\band|\bnot|\\\w+|[+*/=-])\s*$", prefix, re.IGNORECASE):
                return ""
            return inner.strip().removesuffix(".").rstrip()
    return MODULAR_PROSE_RE.sub("", formula, count=1)


def _modular_residue(text: str) -> str:
    formula = LATEX_SPACE_RE.sub(" ", _modular_formula(text)).strip()
    match = MODULAR_BOX_RE.fullmatch(formula)
    if match is None:
        return ""
    modulus = _parse_int_literal(match["modulus"])
    residue = _parse_int_literal(match["residue"])
    if modulus is None or residue is None or not 0 <= residue < modulus:
        return ""
    for term in re.finditer(r"[+-]?[0-9]+", match["dividends"] or ""):
        dividend = _parse_int_literal(term[0])
        if dividend is None or dividend % modulus != residue:
            return ""
    return match["residue"]


def _final_expression(text: str) -> tuple[str, str]:
    start = end = cursor = phrase_start = 0
    method = "bare_int"
    ambiguous = False
    while marker := ANSWER_MARKER_RE.search(text, cursor):
        if not marker["box"]:
            start = cursor = phrase_start = marker.end()
            method = "fallback_phrase"
            continue
        ambiguous = method == "boxed" and bool(
            BOX_JOIN_RE.fullmatch(text[cursor : marker.start()].strip())
        )
        start = marker.end()
        method = "boxed"
        if text.startswith("{", start):
            closing = _box_end(text, start)
            if closing is None:
                return "", method
            start += 1
            end = closing
            cursor = closing + 1
        else:
            number = SIMPLE_INT_RE.match(text, start)
            end = cursor = number.end() if number else start
    if method == "boxed":
        suffix = LATEX_SPACE_RE.sub(" ", text[cursor:]).strip()
        if ambiguous:
            return "", method
        if suffix.startswith(r"\pmod"):
            return _modular_residue(text[phrase_start:]), method
        return (text[start:end] if BOX_SUFFIX_RE.fullmatch(suffix) else ""), method
    candidate = text[start:].strip().removesuffix(".").rstrip()
    return _strip_math_delimiters(candidate), method


def extract_aime_answer(message: dict[str, Any]) -> tuple[int | None, str]:
    text = visible_final_text(message)
    if not text:
        return None, "empty_content"
    expr, method = _final_expression(text)
    if method == "boxed":
        value = normalize_aime_expr(expr)
        return value, "boxed" if value is not None else "boxed_unparsed"
    if SIMPLE_INT_RE.fullmatch(expr):
        value = _parse_int_literal(expr)
        if value is not None and AIME_MIN <= value <= AIME_MAX:
            return value, method
    return None, "not_found"


def build_chat_payload(problem: AimeProblem, cfg: EvalConfig) -> dict[str, Any]:
    content = problem.problem + cfg.prompt_suffix
    payload: dict[str, Any] = {
        "model": cfg.model,
        "messages": [{"role": "user", "content": content}],
        "reasoning_effort": cfg.reasoning_effort,
        "temperature": cfg.temperature,
        "top_p": cfg.top_p,
        "max_tokens": cfg.max_tokens,
        "stream": cfg.stream,
    }
    if cfg.stream:
        payload["stream_options"] = {"include_usage": True}
    if cfg.seed is not None:
        payload["seed"] = cfg.seed
    return payload


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return obj


def _stream_events(resp: http.client.HTTPResponse) -> Iterator[str]:
    if resp.headers.get_content_type() != "text/event-stream":
        raise ValueError("Expected a chat event stream")
    with io.TextIOWrapper(resp, encoding="utf-8") as stream:
        while line := stream.readline(1 << 20):
            if not line.endswith("\n"):
                raise ValueError("Oversized or incomplete SSE line")
            if line == "\n" or line.startswith(":"):
                continue
            if not line.startswith("data:") or stream.readline(2) != "\n":
                raise ValueError("Expected one data line per chat event")
            data = line[5:].strip()
            if data == "[DONE]":
                if stream.read(1) or resp.length:
                    raise ValueError("Invalid stream termination")
                return
            yield data
    raise ValueError("Missing [DONE] event")


def _stream_chunks(resp: http.client.HTTPResponse, model: str) -> Iterator[dict[str, Any]]:
    stream_id = None
    decoder = json.JSONDecoder(object_pairs_hook=_unique_object)
    for data in _stream_events(resp):
        chunk = decoder.decode(data)
        if not isinstance(chunk, dict) or chunk.get("error") is not None:
            raise ValueError(f"Invalid chat event: {data[:512]}")
        if chunk.get("object") != "chat.completion.chunk" or chunk.get("model") != model:
            raise ValueError("Unexpected stream object or model")
        uid = chunk.get("id")
        if not isinstance(uid, str) or not uid or (stream_id is not None and uid != stream_id):
            raise ValueError("Missing or inconsistent chat ID")
        stream_id = uid
        yield chunk


def _stream_completion(resp: http.client.HTTPResponse, model: str) -> dict[str, Any]:
    chunks = _stream_chunks(resp, model)
    content, reasoning = io.StringIO(), io.StringIO()
    for index, chunk in enumerate(chunks):
        choice = _completion_choice(chunk)
        delta = choice.get("delta")
        if "index" not in choice or not isinstance(delta, dict) or chunk.get("usage") is not None:
            raise ValueError("Malformed chat choice or premature usage")
        if delta.get("role") != ("assistant" if index == 0 else None):
            raise ValueError("Expected a single initial assistant role")
        if delta.keys() - {"role", "content", "reasoning_content"}:
            raise ValueError("Unexpected non-text chat delta")
        for key, output in (("content", content), ("reasoning_content", reasoning)):
            if delta.get(key) is not None:
                output.write(delta[key])
        finish = choice.get("finish_reason")
        if finish is not None:
            break
    else:
        raise ValueError("Missing final chat choice")
    final = next(chunks, {})
    if final.get("choices") != [] or next(chunks, None) is not None:
        raise ValueError("Expected only a usage event before [DONE]")
    usage = final.get("usage")
    if not isinstance(usage, dict) or "total_tokens" not in usage:
        raise ValueError("Missing final token usage")
    message = {"role": "assistant", "content": content.getvalue()}
    message["reasoning_content"] = reasoning.getvalue()
    return {"choices": [{"message": message, "finish_reason": finish}], "usage": usage}


class JsonHttpClient:
    def __init__(self, base_url: str, timeout: float) -> None:
        self.base_url = base_url.strip().rstrip("/").removesuffix("/v1")
        self.timeout = timeout
        self._url = urlsplit(self.base_url)
        if self._url.scheme not in {"http", "https"} or not self._url.hostname:
            raise ValueError(f"Unsupported base URL: {base_url!r}")

    def request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        conn_cls = (
            http.client.HTTPSConnection
            if self._url.scheme == "https"
            else http.client.HTTPConnection
        )
        conn = conn_cls(self._url.hostname, self._url.port, timeout=self.timeout)
        headers: dict[str, str] = {}
        body: bytes | None = None
        if payload is not None:
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            headers["Content-Type"] = "application/json"
        try:
            conn.request(method, self._url.path + path, body=body, headers=headers)
            with conn.getresponse() as resp:
                if resp.status != HTTP_OK:
                    detail = resp.read(512).decode("utf-8", errors="replace")
                    raise RuntimeError(f"{method} {path} -> HTTP {resp.status}: {detail}")
                if payload and payload.get("stream"):
                    return _stream_completion(resp, payload["model"])
                raw = resp.read()
        finally:
            conn.close()
        parsed = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
        if not isinstance(parsed, dict):
            raise TypeError(f"Expected JSON object from {method} {path}")
        return parsed


def discover_model(client: JsonHttpClient) -> str:
    body = client.request_json("GET", "/v1/models")
    models = body.get("data")
    if not isinstance(models, list) or not models:
        raise RuntimeError(f"No models reported by {client.base_url}/v1/models")
    model = models[0].get("id") if isinstance(models[0], dict) else None
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Missing model ID in /v1/models")
    return model


def _token_count(usage: dict[str, Any], key: str) -> int:
    count = usage.get(key)
    if type(count) is not int or not 0 <= count <= MAX_TOKEN_COUNT:
        raise ValueError(f"Invalid usage.{key}: {count!r}")
    return count


def _completion_usage(body: dict[str, Any]) -> tuple[int, int]:
    usage = body.get("usage")
    if not isinstance(usage, dict):
        raise TypeError("Expected usage object in completion")
    prompt = _token_count(usage, "prompt_tokens")
    completion = _token_count(usage, "completion_tokens")
    if "total_tokens" in usage and _token_count(usage, "total_tokens") != prompt + completion:
        raise ValueError("Inconsistent usage.total_tokens")
    return prompt, completion


def _completion_choice(body: dict[str, Any]) -> dict[str, Any]:
    if body.get("error") is not None:
        raise RuntimeError(f"Completion error: {str(body['error'])[:512]}")
    choices = body.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ValueError("Expected one chat completion choice")
    choice = choices[0]
    index = choice.get("index", 0)
    if type(index) is not int or index != 0:
        raise ValueError(f"Invalid choice index: {index!r}")
    return choice


def _completion_message(choice: dict[str, Any]) -> dict[str, Any]:
    message = choice.get("message")
    if not isinstance(message, dict) or message.get("role", "assistant") != "assistant":
        raise ValueError("Expected an assistant message")
    if message.get("tool_calls") or message.get("function_call") is not None:
        raise ValueError("Unexpected tool call in AIME answer")
    if not isinstance(message.get("content"), str):
        raise TypeError("Expected string message.content")
    reasoning = message.get("reasoning_content")
    if reasoning is not None and not isinstance(reasoning, str):
        raise TypeError("Expected string or null message.reasoning_content")
    return message


def evaluate_problem(
    client: JsonHttpClient,
    problem: AimeProblem,
    cfg: EvalConfig,
) -> ProblemResult:
    started = time.monotonic()
    payload = build_chat_payload(problem, cfg)
    finish_reason = pred = error = None
    content = reasoning = ""
    prompt_tokens = completion_tokens = 0
    try:
        body = client.request_json("POST", "/v1/chat/completions", payload)
        choice = _completion_choice(body)
        finish = choice.get("finish_reason")
        finish_reason = finish if isinstance(finish, str) else None
        if finish_reason not in ("stop", "length"):
            raise ValueError(f"Invalid finish_reason: {finish!r}")
        message = _completion_message(choice)
        content = message["content"]
        reasoning = message.get("reasoning_content") or ""
        prompt_tokens, completion_tokens = _completion_usage(body)
        if not prompt_tokens or not 0 < completion_tokens <= cfg.max_tokens:
            raise ValueError("Reported token counts outside the requested AIME budget")
    except REQUEST_ERRORS as exc:
        error = f"{type(exc).__name__}: {exc}"
        method = "error"
    else:
        if finish_reason == "stop":
            pred, method = extract_aime_answer(message)
        else:
            method = "truncated"
    return ProblemResult(
        id=problem.id,
        year=problem.year,
        problem_number=problem.problem_number,
        gold_answer=problem.answer,
        predicted_answer=pred,
        correct=pred == problem.answer,
        extraction_method=method,
        finish_reason=finish_reason,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        reasoning_chars=len(reasoning),
        latency_seconds=round(time.monotonic() - started, 3),
        error=error,
        content=content,
        reasoning_content=reasoning if cfg.save_reasoning else None,
    )


def percentile(values: Sequence[int], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return float(ordered[lo])
    weight = rank - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def _validate_results(results: Sequence[ProblemResult], problems: Sequence[AimeProblem]) -> None:
    expected = {(p.id, p.year, p.problem_number, p.answer) for p in problems}
    actual = {(r.id, r.year, r.problem_number, r.gold_answer) for r in results}
    if not expected or len(results) != len(problems) or len(actual) != len(results):
        raise ValueError("Expected exactly one result per selected problem")
    if actual != expected:
        raise ValueError("Result IDs, years, problem numbers or answers differ from the selection")
    for row in results:
        if row.error is None and row.finish_reason not in ("stop", "length"):
            raise ValueError(f"Invalid successful finish for {row.id}")
        complete = row.error is None and row.finish_reason == "stop"
        if not complete and row.predicted_answer is not None:
            raise ValueError(f"Prediction on incomplete response for {row.id}")
        if row.correct != (row.predicted_answer == row.gold_answer):
            raise ValueError(f"Inconsistent score for {row.id}")


def summarize_results(
    results: Sequence[ProblemResult],
    wall_seconds: float,
    cfg: EvalConfig,
    *,
    problems: Sequence[AimeProblem] | None = None,
) -> dict[str, Any]:
    _validate_results(results, problems if problems is not None else load_dataset(cfg.dataset))
    ordered = sorted(results, key=lambda r: (r.year, r.problem_number))
    years = sorted({r.year for r in ordered})
    per_year: dict[str, dict[str, Any]] = {}
    for year in years:
        subset = [r for r in ordered if r.year == year]
        correct = sum(int(r.correct) for r in subset)
        total = len(subset)
        per_year[str(year)] = {
            "correct": correct,
            "total": total,
            "accuracy_pct": round(100.0 * correct / total, 2) if total else 0.0,
            "errors": sum(int(r.error is not None) for r in subset),
            "truncated": sum(int(r.finish_reason == "length") for r in subset),
            "no_answer": sum(int(r.error is None and r.predicted_answer is None) for r in subset),
        }
    total_n = len(ordered)
    total_correct = sum(int(r.correct) for r in ordered)
    comp_tokens = [r.completion_tokens for r in ordered if r.error is None]
    prompt_tokens = [r.prompt_tokens for r in ordered if r.error is None]
    return {
        "config": {
            "base_url": cfg.base_url,
            "model": cfg.model,
            "dataset": str(cfg.dataset),
            "concurrency": cfg.concurrency,
            "reasoning_effort": cfg.reasoning_effort,
            "temperature": cfg.temperature,
            "top_p": cfg.top_p,
            "max_tokens": cfg.max_tokens,
            "timeout": cfg.timeout,
            "seed": cfg.seed,
            "prompt_suffix": cfg.prompt_suffix,
            "save_reasoning": cfg.save_reasoning,
            "stream": cfg.stream,
        },
        "summary": {
            "total_correct": total_correct,
            "total_problems": total_n,
            "accuracy_pct": round(100.0 * total_correct / total_n, 2) if total_n else 0.0,
            "wall_seconds": round(wall_seconds, 3),
            "errors": sum(int(r.error is not None) for r in ordered),
            "truncated": sum(int(r.finish_reason == "length") for r in ordered),
            "no_answer": sum(int(r.error is None and r.predicted_answer is None) for r in ordered),
            "mean_prompt_tokens": (
                round(sum(prompt_tokens) / len(prompt_tokens), 1) if prompt_tokens else 0.0
            ),
            "mean_completion_tokens": (
                round(sum(comp_tokens) / len(comp_tokens), 1) if comp_tokens else 0.0
            ),
            "p50_completion_tokens": round(percentile(comp_tokens, 50.0), 1),
            "p90_completion_tokens": round(percentile(comp_tokens, 90.0), 1),
            "max_completion_tokens": max(comp_tokens, default=0),
            "total_completion_tokens": sum(comp_tokens),
        },
        "by_year": per_year,
        "problems": [asdict(r) for r in ordered],
    }


def print_report(report: dict[str, Any]) -> None:
    summary = report["summary"]
    cfg = report["config"]
    print(
        f"AIME 2024-2026 Eval | model={cfg['model']} effort={cfg['reasoning_effort']} "
        f"conc={cfg['concurrency']} max_tokens={cfg['max_tokens']}"
    )
    for year, stats in sorted(report["by_year"].items()):
        print(
            f"  {year}: {stats['correct']}/{stats['total']} ({stats['accuracy_pct']:.2f}%) "
            f"[err={stats['errors']} trunc={stats['truncated']} no_ans={stats['no_answer']}]"
        )
    print(
        f"  Total: {summary['total_correct']}/{summary['total_problems']} = "
        f"{summary['accuracy_pct']:.2f}% | wall={summary['wall_seconds']:.1f}s | "
        f"err={summary['errors']} trunc={summary['truncated']} no_ans={summary['no_answer']} | "
        f"comp_toks mean={summary['mean_completion_tokens']:.0f} "
        f"p90={summary['p90_completion_tokens']:.0f} max={summary['max_completion_tokens']}"
    )


def _expect(condition: object, message: str) -> None:
    if not condition:
        raise RuntimeError(f"Self-test failed: {message}")


def _test_extraction() -> None:
    cases: list[tuple[dict[str, Any], int | None, str]] = [
        ({"content": "Therefore the answer is \\boxed{204}."}, 204, "boxed"),
        ({"content": "Final result: \\boxed{042}"}, 42, "boxed"),
        ({"content": "Thus \\boxed{000}."}, 0, "boxed"),
        ({"content": "Step 1 \\boxed{12}, final \\boxed{\\textbf{099}}."}, 99, "boxed"),
        ({"content": "Final: \\boxed{\\text{042}}"}, 42, "boxed"),
        ({"content": "Answer: \\fbox{809}"}, 809, "boxed"),
        ({"content": "Compute \\boxed{\\frac{408}{2}}."}, 204, "boxed"),
        ({"content": "So \\boxed{n = 735}."}, 735, "boxed"),
        ({"content": "Result: \\boxed{1000}."}, None, "boxed_unparsed"),
        ({"content": "Result: \\boxed{-5}."}, None, "boxed_unparsed"),
        ({"content": "The final answer is 315."}, 315, "fallback_phrase"),
        ({"content": r"\boxed{42}. The final answer is 71."}, 71, "fallback_phrase"),
        ({"content": "The final answer is 42.5."}, None, "not_found"),
        ({"content": "The final answer is 1,234."}, None, "not_found"),
        ({"content": "The final answer is 42 / 7."}, None, "not_found"),
        ({"content": r"\boxed 42.5"}, None, "boxed_unparsed"),
        ({"content": r"\boxed{42}. The final answer is \boxed{777"}, None, "boxed_unparsed"),
        ({"content": r"The answer is \boxed{42"}, None, "boxed_unparsed"),
        ({"content": r"<think>a</think><think>\boxed{42}"}, None, "empty_content"),
        ({"content": r"<think><think>x</think>\boxed{42}"}, None, "empty_content"),
        ({"content": r"Answer: \(042\)."}, 42, "fallback_phrase"),
        ({"content": r"Answer: 42.000."}, 42, "fallback_phrase"),
        ({"content": r"Answer: 42 or 71."}, None, "not_found"),
        ({"content": r"\boxed{\frac{42}{0}}"}, None, "boxed_unparsed"),
        ({"content": r"\boxed{\frac{42}{5}}"}, None, "boxed_unparsed"),
        ({"content": r"\boxed{42} / 7"}, None, "boxed_unparsed"),
        ({"content": r"\boxed{Answer: 42"}, None, "boxed_unparsed"),
        ({"content": r"\boxed{\boxed{42}"}, None, "boxed_unparsed"),
        ({"content": r"\boxed{x<=42}"}, None, "boxed_unparsed"),
        ({"content": r"\boxed{x!=42}"}, None, "boxed_unparsed"),
        ({"content": r"\boxed{n == 42}"}, None, "boxed_unparsed"),
        ({"content": r"\boxed{3=4}"}, None, "boxed_unparsed"),
        ({"content": r"\boxed{4\quad2}"}, None, "boxed_unparsed"),
        ({"content": r"\boxed{4~2}"}, None, "boxed_unparsed"),
        ({"content": r"\boxed{42}\,\]"}, 42, "boxed"),
        ({"content": r"\boxed{42} or \boxed{11}"}, None, "boxed_unparsed"),
        ({"content": r"<think foo>\boxed{42}"}, None, "empty_content"),
        ({"content": "5!"}, None, "not_found"),
        ({"content": r"\[35\equiv \boxed{3}\pmod{8}.\]"}, 3, "boxed"),
        ({"content": r"\boxed{7}\pmod{11}"}, 7, "boxed"),
        ({"content": r"\boxed{7}\pmod{7}"}, None, "boxed_unparsed"),
        ({"content": r"\boxed{7}\pmod{11"}, None, "boxed_unparsed"),
        ({"content": r"35\equiv \boxed{2}\pmod{8}"}, None, "boxed_unparsed"),
        ({"content": r"\boxed{7}\pmod{11}+1"}, None, "boxed_unparsed"),
        ({"content": r"Thus \boxed{7}\pmod{11}"}, 7, "boxed"),
        ({"content": r"\[N\equiv 27\equiv 5\equiv \boxed{5}\pmod{11}\]"}, 5, "boxed"),
        ({"content": r"27\equiv 6\equiv \boxed{6}\pmod{11}"}, None, "boxed_unparsed"),
        ({"content": r"N\equiv \boxed{5}\pmod{11}"}, None, "boxed_unparsed"),
        ({"content": "007"}, 7, "bare_int"),
        (
            {"content": "", "reasoning_content": "Maybe \\boxed{204} works..."},
            None,
            "empty_content",
        ),
        (
            {"content": "<think>Scratchpad \\boxed{999}"},
            None,
            "empty_content",
        ),
        (
            {"content": "<think>Wrong \\boxed{111}</think>\nFinal: \\boxed{222}"},
            222,
            "boxed",
        ),
        (
            {"content": "<think>Draft \\boxed{111}</think>\nNo number here."},
            None,
            "not_found",
        ),
    ]
    for msg, expected_val, expected_method in cases:
        got_val, got_method = extract_aime_answer(msg)
        _expect(
            got_val == expected_val and got_method == expected_method,
            f"msg={msg!r} expected=({expected_val}, {expected_method}) "
            f"got=({got_val}, {got_method})",
        )


def _test_payload_and_summary(dataset_path: Path) -> None:
    _expect(parse_reasoning_effort("max") == "max", "effort max")
    _expect(parse_reasoning_effort("100") == MAX_EFFORT_BUDGET, "effort 100")
    _expect(
        JsonHttpClient("http://127.0.0.1:17384/v1/", 10.0).base_url == "http://127.0.0.1:17384",
        "base_url /v1 normalization",
    )
    sample = parse_problem_record(
        {
            "id": "aime_2024_01",
            "year": 2024,
            "problem_number": 1,
            "problem": "Find $x$.",
            "answer": 204,
        }
    )
    cfg = EvalConfig(
        base_url="http://127.0.0.1:17384",
        model="DeepSeek-V4.1-Flash",
        dataset=dataset_path,
        concurrency=DEFAULT_CONCURRENCY,
        reasoning_effort="max",
        temperature=DEFAULT_TEMPERATURE,
        top_p=DEFAULT_TOP_P,
        max_tokens=DEFAULT_MAX_TOKENS,
        timeout=DEFAULT_TIMEOUT,
        seed=None,
        prompt_suffix=DEFAULT_PROMPT_SUFFIX,
        save_reasoning=False,
    )
    payload = build_chat_payload(sample, cfg)
    _expect("tools" not in payload, "pure chat must not send tools")
    _expect(payload["reasoning_effort"] == "max", "payload reasoning_effort")
    _expect(payload["max_tokens"] == DEFAULT_MAX_TOKENS, "payload max_tokens")
    if dataset_path.is_file():
        problems = load_dataset(dataset_path)
        _expect(
            len(problems) == EXPECTED_TOTAL_PROBLEMS,
            f"expected 90 problems, got {len(problems)}",
        )
        for year in EXPECTED_YEARS:
            count = sum(1 for p in problems if p.year == year)
            _expect(
                count == EXPECTED_PER_YEAR,
                f"expected 30 problems for {year}, got {count}",
            )
    fake = [
        ProblemResult(
            id="aime_2024_01",
            year=2024,
            problem_number=1,
            gold_answer=204,
            predicted_answer=204,
            correct=True,
            extraction_method="boxed",
            finish_reason="stop",
            prompt_tokens=120,
            completion_tokens=4000,
            reasoning_chars=12000,
            latency_seconds=12.5,
            error=None,
            content="\\boxed{204}",
        ),
        ProblemResult(
            id="aime_2025_01",
            year=2025,
            problem_number=1,
            gold_answer=70,
            predicted_answer=None,
            correct=False,
            extraction_method="empty_content",
            finish_reason="length",
            prompt_tokens=100,
            completion_tokens=cfg.max_tokens,
            reasoning_chars=300000,
            latency_seconds=120.0,
            error=None,
            content="",
        ),
    ]
    selected = [sample, AimeProblem("aime_2025_01", 2025, 1, "Find $y$.", 70)]
    report = summarize_results(fake, 120.0, cfg, problems=selected)
    _expect(report["summary"]["total_correct"] == 1, "summary total_correct")
    _expect(report["summary"]["truncated"] == 1, "summary truncated")
    _expect(report["summary"]["no_answer"] == 1, "summary no_answer")


def run_self_test(dataset_path: Path) -> None:
    _test_extraction()
    _test_payload_and_summary(dataset_path)
    print(f"SELF_TEST_OK (dataset={dataset_path}, exists={dataset_path.is_file()})")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Concurrent AIME 2024-2026 evaluator for sglang-server."
    )
    parser.add_argument("--base-url", default="", help="OpenAI-compatible server base URL.")
    parser.add_argument("--model", default="", help="Served model name (auto-discovered if empty).")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--reasoning-effort", default=DEFAULT_EFFORT)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--top-p", type=float, default=DEFAULT_TOP_P)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="Socket timeout (s)")
    parser.add_argument("--stream", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--years", type=int, nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--prompt-suffix", default=DEFAULT_PROMPT_SUFFIX)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--save-reasoning", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    return parser


def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    if not args.base_url.strip():
        raise ValueError("--base-url is required unless --self-test is passed")
    if args.concurrency < 1:
        raise ValueError(f"--concurrency must be >= 1, got {args.concurrency}")
    if args.max_tokens < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError("Expected positive --max-tokens and finite, positive --timeout")
    effort = parse_reasoning_effort(args.reasoning_effort)
    problems = load_dataset(args.dataset, years=args.years, limit=args.limit)
    if not problems:
        raise ValueError("No problems selected for evaluation")
    client = JsonHttpClient(args.base_url, args.timeout)
    model = args.model.strip() or discover_model(client)
    cfg = EvalConfig(
        base_url=client.base_url,
        model=model,
        dataset=args.dataset,
        concurrency=min(args.concurrency, len(problems)),
        reasoning_effort=effort,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        seed=args.seed,
        prompt_suffix=args.prompt_suffix,
        save_reasoning=args.save_reasoning,
        stream=args.stream,
    )
    started = time.monotonic()
    results: list[ProblemResult] = []
    with ThreadPoolExecutor(max_workers=cfg.concurrency) as pool:
        futures = [pool.submit(evaluate_problem, client, prob, cfg) for prob in problems]
        results.extend(fut.result() for fut in as_completed(futures))
    wall = time.monotonic() - started
    report = summarize_results(results, wall, cfg, problems=problems)
    print_report(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Saved report to {args.output}")
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        run_self_test(args.dataset)
        return
    run_eval(args)


if __name__ == "__main__":
    main()
