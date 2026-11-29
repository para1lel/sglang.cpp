"""Compare pinned decoded RGB8 and inline PNG/MP4 through native HTTP."""

import argparse
import base64
import json
import re
import subprocess
import sys
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

from http_routes import CHAT, MODEL, RGB8, Json, exchange, received, serve, stream_result

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / ".agents/checks"))
from tool_process import run_executable

FIXTURES = Path(__file__).resolve().with_name("fixtures")
MEDIA_KINDS = ("image", "video")
CODECS = {"png16", "avformat", "avcodec", "swscale", "avutil"}
RGB_CHANNELS = 3


def api_provider(binary: Path) -> tuple[Path, Path]:
    manifest = binary.with_name(f"{binary.name}.runtime.json")
    if not manifest.exists():
        manifest = binary.with_name("runtime.json")
    runtime = json.loads(manifest.read_bytes())
    paths = [plugin["path"] for plugin in runtime["plugins"] if plugin["name"] == "api-protocols"]
    assert len(paths) == 1, (manifest, paths)
    return manifest, (manifest.parent / paths[0]).resolve(strict=True)


def codec_dependencies(binary: Path, report: Path) -> tuple[set[str], dict[str, str]]:
    elf = run_executable(
        ["readelf", "-d", binary], stdout=subprocess.PIPE, text=True, check=True
    ).stdout
    linked = run_executable(["ldd", binary], stdout=subprocess.PIPE, text=True, check=True).stdout
    report.with_suffix(".readelf").write_text(elf)
    report.with_suffix(".ldd").write_text(linked)
    direct = set(re.findall(r"\(NEEDED\).*?\[lib([^.\]]+)\.so", elf))
    resolved = dict(re.findall(r"lib([^.\s]+)\.so\S*\s+=>\s+(\S+)", linked))
    assert "not found" not in linked, (binary, linked)
    return direct & CODECS, {name: resolved[name] for name in resolved.keys() & CODECS}


def check_linkage(args: argparse.Namespace) -> None:
    prefix = (args.codec_prefix / "lib").resolve()
    linkage = {}
    for label, server, expected in (
        ("default", args.default, set()),
        ("enabled", args.enabled, CODECS),
    ):
        binary = server.resolve(strict=True)
        manifest, provider = api_provider(binary)
        server_direct, server_resolved = codec_dependencies(binary, args.evidence / label)
        assert not server_direct, (binary, server_direct)
        assert not server_resolved, (binary, server_resolved)
        direct, resolved = codec_dependencies(provider, args.evidence / f"{label}-api-protocols")
        assert direct == expected, (provider, direct, expected)
        assert resolved.keys() == expected, (provider, resolved, expected)
        for name, library in resolved.items():
            assert Path(library).resolve().parent == prefix, (name, library, prefix)
        linkage[label] = {
            "server": str(binary),
            "manifest": str(manifest),
            "api-protocols": str(provider),
            "codecs": resolved,
        }
    (args.evidence / "linkage.json").write_text(
        json.dumps(linkage, indent=2, sort_keys=True) + "\n"
    )


def read_request(name: str) -> tuple[Json, bytes]:
    case = json.loads((FIXTURES / f"{name}.case.json").read_bytes())
    data = (FIXTURES / f"{name}.http-body").read_bytes()
    assert sha256(data).hexdigest() == case["request_sha256"]
    assert len(data) == case["request_bytes"]
    return case, data


def decoded_request(case: Json, frozen: bytes, path: Path) -> bytes:
    body = json.loads(frozen)
    part = body["messages"][0]["content"][0]
    kind = part["type"]
    media = case["media"]
    fields = {}
    if kind == "video_url":
        height, width, channels = media["decoded_frame_shape"]
        indices = media["sample_indices"]
        hashes = [media["decoded_rgb8_sha256"][index] for index in indices]
        fields = {
            "source_fps": media["fps"],
            "frame_indices": indices,
            "source_frame_count": media["loader_metadata"]["total_num_frames"],
        }
        del body["media_io_kwargs"], body["mm_processor_kwargs"]
    else:
        height, width, channels = media["decoded_shape"]
        hashes = [media["decoded_rgb8_sha256"]]
    pixels = path.read_bytes()
    size = height * width * channels
    assert channels == RGB_CHANNELS, path
    assert len(pixels) == size * len(hashes), path
    for index, expected in enumerate(hashes):
        assert sha256(pixels[index * size : (index + 1) * size]).hexdigest() == expected, path
    part[kind] = {
        "url": RGB8 + base64.b64encode(pixels).decode(),
        "height": height,
        "width": width,
        **fields,
    }
    body["model"] = MODEL
    return json.dumps(body).encode()


def post(evidence: Path, port: int, label: str, request: bytes, expected: tuple[int, str]) -> bytes:
    (evidence / f"{label}.request").write_bytes(request)
    code, kind, raw = exchange(port, CHAT, request)
    (evidence / f"{label}.body").write_bytes(raw)
    (evidence / f"{label}.http").write_text(f"{code} {kind}\n")
    assert (code, kind) == expected, (label, code, raw[:300])
    return raw


def validate(args: argparse.Namespace, port: int, label: str, request: bytes, case: Json) -> Json:
    body = json.loads(request)
    raw = post(args.evidence, port, f"{label}-sse", request, (200, "text/event-stream"))
    budget = body["max_tokens"]
    ids, usage, prompt = stream_result(raw, budget)
    frames = raw.rstrip(b"\n").split(b"\n\n")
    events = [json.loads(frame[6:]) for frame in frames[:-1]]
    assert frames[-1] == b"data: [DONE]"
    expected_prompt = case["effective_input_ids"]
    assert prompt == expected_prompt
    assert usage["prompt_tokens"] == len(expected_prompt)
    assert events[-1]["choices"] == []
    assert events[-1].get("prompt_token_ids") is None
    for index, event in enumerate(events[:-1]):
        assert event.get("prompt_token_ids") == (expected_prompt if index == 0 else None)
        (choice,) = event["choices"]
        assert choice["index"] == 0
        assert choice.get("stop_reason") is None
        tokens = choice.get("token_ids") or []
        assert type(tokens) is list
        assert all(type(token) is int and token >= 0 for token in tokens)
    text = "".join(event["choices"][0]["delta"].get("content") or "" for event in events[:-1])

    body["stream"] = False
    del body["stream_options"]
    reply = json.loads(
        post(
            args.evidence,
            port,
            f"{label}-json",
            json.dumps(body).encode(),
            (200, "application/json"),
        )
    )
    assert received(reply, budget) == (ids, usage), label
    assert reply["prompt_token_ids"] == prompt == case["effective_input_ids"], label
    (choice,) = reply["choices"]
    assert choice["message"] == {"role": "assistant", "content": text}, label
    return {
        "prompt_ids": prompt,
        "output_ids": ids,
        "usage": usage,
        "finish": choice["finish_reason"],
        "text": text,
    }


def reject(args: argparse.Namespace, port: int, label: str, request: bytes, reason: str) -> None:
    reply = json.loads(post(args.evidence, port, label, request, (400, "application/json")))
    assert reason in reply["error"]["message"].lower(), (label, reply)


def invalid_requests(name: str, request: bytes) -> Iterator[tuple[str, bytes, str]]:
    body = json.loads(request)
    part = body["messages"][0]["content"][0]
    payload = part[part["type"]]
    prefix, _, encoded = payload["url"].partition(",")
    payload["url"] = prefix + ",AB=="
    yield "base64", json.dumps(body).encode(), "canonical base64"
    payload["url"] = prefix + ",AAAA"
    reason = "png" if name == "image" else "mp4"
    yield "container", json.dumps(body).encode(), reason
    if name == "image":
        png = bytearray(base64.b64decode(encoded))
        png[16:20] = (1025).to_bytes(4, "big")
        payload["url"] = prefix + "," + base64.b64encode(png).decode()
        yield "geometry", json.dumps(body).encode(), "png dimensions"


def run(args: argparse.Namespace) -> None:
    args.evidence.mkdir()
    check_linkage(args)
    pairs = {}
    for name in MEDIA_KINDS:
        case, frozen = read_request(name)
        pixels = args.rgb / name / "input" / "frames.rgb8"
        pairs[name] = (case, frozen, decoded_request(case, frozen, pixels))

    outcomes = {}
    for mode, binary, options in (
        ("default", args.default, ()),
        ("enabled", args.enabled, ()),
        ("eager", args.enabled, ("--eager",)),
    ):
        current = SimpleNamespace(server=binary, checkpoint=args.checkpoint, evidence=args.evidence)
        with serve(current, mode, "--max-active", "1", "--mtp-steps", "0", *options) as (port, _):
            for name, (case, frozen, decoded) in pairs.items():
                label = f"{mode}-{name}"
                if mode == "default":
                    reject(args, port, f"{label}-disabled", frozen, "enabled inline media")
                if mode == "enabled":
                    for suffix, request, reason in invalid_requests(name, frozen):
                        reject(args, port, f"{label}-{suffix}", request, reason)
                requests = {
                    "default": (("decoded", decoded),),
                    "enabled": (("decoded", decoded), ("compressed", frozen)),
                    "eager": (("compressed", frozen),),
                }[mode]
                for encoding, request in requests:
                    result = validate(args, port, f"{label}-{encoding}", request, case)
                    assert outcomes.setdefault(name, result) == result, (label, encoding)
    (args.evidence / "parity.json").write_text(json.dumps(outcomes, indent=2) + "\n")
    print("Plugin codec linkage, host neutrality, and frozen decoded/encoded responses match.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("default", "enabled", "codec_prefix", "checkpoint", "rgb", "evidence"):
        parser.add_argument(argument, type=Path)
    run(parser.parse_args())
