"""Chat token identity for selected tokens and byte-level logprob alternatives."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TokenKey = tuple[bytes, str]


@dataclass(frozen=True)
class ChatStepRaw:
    token_key: TokenKey
    logprob: float
    top: tuple[tuple[TokenKey, float], ...]


@dataclass(frozen=True)
class ChatRun:
    prompt_ids: tuple[int, ...]
    output_ids: tuple[int, ...]
    steps: tuple[ChatStepRaw, ...]


ChatWave = list[tuple[int, str, ChatRun | None, str | None]]


def _chat_token_key(entry: dict[str, Any]) -> TokenKey:
    raw, text = entry["bytes"], entry["token"]
    if not isinstance(raw, list) or not isinstance(text, str):
        raise TypeError("Missing chat token bytes or text")
    if any(type(b) is not int for b in raw):
        raise ValueError("Invalid chat token bytes")
    piece = bytes(raw)
    if not piece or piece.decode("utf-8", errors="replace") != text:
        raise ValueError("Chat token text disagrees with its raw bytes")
    return piece, text


def parse_chat_steps(raw_content: list[dict[str, Any]], width: int) -> tuple[ChatStepRaw, ...]:
    out: list[ChatStepRaw] = []
    for row in raw_content:
        items = [(_chat_token_key(item), float(item["logprob"])) for item in row["top_logprobs"]]
        ordered = sorted(items, key=lambda item: (-item[1], item[0]))
        selected, lp = _chat_token_key(row), float(row["logprob"])
        values = dict(items)
        if len(items) != width or len(values) != width:
            raise ValueError("Ambiguous or missing chat top logprobs")
        if values.get(selected) != lp or not all(math.isfinite(v) and v <= 0 for _, v in items):
            raise ValueError("Chat selected logprob disagrees with top logprobs")
        out.append(ChatStepRaw(selected, lp, tuple(ordered)))
    return tuple(out)


def _byte_pieces(tokenizer: dict[str, Any]) -> dict[bytes, int]:
    model = tokenizer["model"]
    if model["type"] != "BPE" or tokenizer["decoder"]["type"] != "ByteLevel":
        raise ValueError("Expected a ByteLevel BPE tokenizer")
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    inverse = {chr(i): i for i in direct}
    for code, byte in enumerate(sorted(set(range(256)) - direct), start=256):
        inverse[chr(code)] = byte
    added = {entry["id"]: entry["content"] for entry in tokenizer["added_tokens"]}
    if len(added) != len(tokenizer["added_tokens"]):
        raise ValueError("Duplicate added token ID")
    pieces = {text.encode(): tid for tid, text in added.items()}
    ids = set(added)
    for text, tid in model["vocab"].items():
        if tid in added:
            if added[tid] != text:
                raise ValueError("Conflicting added token and vocabulary ID")
            continue
        if tid in ids:
            raise ValueError("Duplicate vocabulary ID")
        ids.add(tid)
        pieces[bytes(inverse[c] for c in text)] = tid
    if not pieces or b"" in pieces or len(pieces) != len(ids):
        raise ValueError("Empty or ambiguous tokenizer byte pieces")
    if any(type(tid) is not int or not 0 <= tid < len(ids) for tid in ids):
        raise ValueError("Invalid tokenizer ID")
    return pieces


@dataclass(frozen=True)
class ChatVocabulary:
    ids: dict[bytes, int]
    sha256: str
    path: Path

    def verify(self, run: ChatRun) -> None:
        if any(tid >= len(self.ids) for tid in (*run.prompt_ids, *run.output_ids)):
            raise ValueError("Unknown chat token ID for pinned tokenizer")
        if not run.steps:
            return
        for tid, step in zip(run.output_ids, run.steps, strict=True):
            if self.ids.get(step.token_key[0]) != tid:
                raise ValueError(f"Selected token ID {tid} disagrees with pinned tokenizer bytes")
            if any(key[0] not in self.ids for key, _ in step.top):
                raise ValueError("Unknown top token bytes in chat response")

    def verify_wave(self, wave: ChatWave) -> None:
        for _, _, run, _ in wave:
            if run is not None:
                self.verify(run)


def chat_vocabulary(info: dict[str, Any], model: str) -> ChatVocabulary | None:
    file = os.environ.get("SGLANG_ACCURACY_TOKENIZER_JSON", "").strip()
    pin = os.environ.get("SGLANG_ACCURACY_TOKENIZER_SHA256", "").strip()
    if not file and not pin:
        return None
    path = Path(file)
    if not pin or not path.is_absolute() or path.name != "tokenizer.json":
        raise ValueError("Supply both an absolute tokenizer.json path and its SHA-256")
    served = info.get("tokenizer_path")
    if info.get("served_model_name") != model or served not in {str(path), str(path.parent)}:
        raise ValueError("Tokenizer path or model differs from the served identity")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("Tokenizer SHA-256 mismatch")
    return ChatVocabulary(_byte_pieces(json.loads(raw)), pin, path)
