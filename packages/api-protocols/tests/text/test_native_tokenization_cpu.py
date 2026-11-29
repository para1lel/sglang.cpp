"""Exercise native tokenization HTTP routes with the Qwen checkpoint and CPU server."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpu_text_support import CpuTextContract, control_response, raw_control, run_cpu_suite, server
from test_native_generate_cpu import abort, generate_client, get

if TYPE_CHECKING:
    from http.client import HTTPResponse

TOKENIZE = ("/tokenize", "/v1/tokenize")
DETOKENIZE = ("/detokenize", "/v1/detokenize")
HEADERS = {"Content-Type": "application/json"}
CONTEXT = 262144
SPECIAL_TOKENS = [248045, 87, 248046]
UNICODE_TOKENS = [109266, 10838, 234, 235, 50203, 3825, 188]


def packet(response: HTTPResponse) -> tuple[int, dict[str, object]]:
    assert response.headers.get_content_type() == "application/json", response.headers
    return response.status, json.load(response)


def post(
    port: int, path: str, body: dict[str, object] | bytes, headers: dict[str, str] = HEADERS
) -> tuple[int, dict[str, object]]:
    if not isinstance(body, bytes):
        body = json.dumps(body).encode()
    with control_response(port, "POST", path, body, headers) as response:
        return packet(response)


class NativeTokenization(CpuTextContract):
    log_name = "tokenization.log"

    def check_error(
        self,
        result: tuple[int, dict[str, object]],
        status: int,
        category: str,
        message: str | None = None,
    ) -> None:
        actual_status, payload = result
        self.assertEqual(actual_status, status, payload)
        self.assertIsInstance(payload.get("message"), str)
        self.assertTrue(payload["message"])
        self.assertEqual(
            payload,
            {
                "object": "error",
                "type": category,
                "code": status,
                "param": None,
                "message": message or payload["message"],
            },
        )

    def test_tokenize_shapes_and_checkpoint_ids(self) -> None:
        special = "<|im_start|>x<|im_end|>"
        unicode = "你好 🌍 café e\u0301\0"
        cases = (
            ({"prompt": special}, SPECIAL_TOKENS, 3),
            (
                {"prompt": [unicode, "", special], "add_special_tokens": False},
                [UNICODE_TOKENS, [], SPECIAL_TOKENS],
                [7, 0, 3],
            ),
            ({"prompt": []}, [], []),
        )
        for route in TOKENIZE:
            for request, ids, count in cases:
                with self.subTest(route=route, request=request):
                    self.assertEqual(
                        post(self.port, route, request),
                        (200, {"tokens": ids, "count": count, "max_model_len": CONTEXT}),
                    )
        self.assertNotIn("cpu admit", self.log.read_text())

    def test_detokenize_shapes_and_special_tokens(self) -> None:
        cases = (
            ({"tokens": SPECIAL_TOKENS}, "x"),
            (
                {"tokens": [UNICODE_TOKENS, [], [162], SPECIAL_TOKENS]},
                ["你好 🌍 café é\0", "", "\ufffd", "x"],
            ),
            ({"tokens": SPECIAL_TOKENS, "skip_special_tokens": "off"}, "<|im_start|>x<|im_end|>"),
            ({"tokens": []}, ""),
        )
        for route in DETOKENIZE:
            for request, text in cases:
                with self.subTest(route=route, request=request):
                    self.assertEqual(post(self.port, route, request), (200, {"text": text}))
            request = {"tokens": ["\u00a0+2_4_8_0_4_5.00\u202f", "0_8_7", "248046"]}
            self.assertEqual(post(self.port, route, request), (200, {"text": "x"}))
        self.assertNotIn("cpu admit", self.log.read_text())

    def test_route_errors_and_recovery(self) -> None:
        for route in TOKENIZE + DETOKENIZE:
            valid = {"prompt": ""} if route in TOKENIZE else {"tokens": []}
            invalid = {"prompt": ["x", 1]} if route in TOKENIZE else {"tokens": [1, []]}
            for body, headers in (
                (b"{", HEADERS),
                (b"[]", HEADERS),
                (invalid, HEADERS),
                (valid, {"Content-Type": "text/plain"}),
            ):
                with self.subTest(route=route, body=body, headers=headers):
                    self.check_error(post(self.port, route, body, headers), 400, "Bad Request")
            self.assertEqual(
                post(self.port, route, valid, {"Content-Type": "Application/JSON; charset=utf-8"})[
                    0
                ],
                200,
            )
        for route in DETOKENIZE:
            result = post(self.port, route, {"tokens": [["-1"], ["0__1"]]})
            message = "Expected tokens to be integers in a flat or nested array"
            self.check_error(result, 400, "Bad Request", message)
            self.check_error(
                post(self.port, route, {"tokens": [[], [248320]]}),
                400,
                "BadRequestError",
                "Invalid input: token id 248320 is out of vocabulary; valid range is [0, 248320).",
            )
        self.check_error(
            post(self.port, TOKENIZE[0], {"prompt": "x", "stream": True}),
            501,
            "NotImplementedError",
        )

    def test_score_methods_on_wire(self) -> None:
        body = b'{"detail":"Method Not Allowed"}'
        for method in ("GET", "PUT", "OPTIONS", "HEAD"):
            with self.subTest(method=method):
                status, headers, data = raw_control(self.port, method, "/v1/score")
                self.assertEqual(status, 405)
                self.assertEqual(headers.get_all("Allow"), ["POST"])
                self.assertEqual(headers.get_content_type(), "application/json")
                self.assertEqual(headers["Content-Length"], str(len(body)))
                self.assertEqual(data, b"" if method == "HEAD" else body)
        status, scores = post(self.port, "/v1/score", {"items": [], "label_token_ids": [32]})
        self.assertEqual((status, scores["scores"]), (200, []))

    def test_missing_tokenizer_errors_and_retry(self) -> None:
        with TemporaryDirectory(dir=self.output) as directory:
            checkpoint = Path(directory)
            log = self.output / "missing-tokenizer.log"
            with server(self.binary, checkpoint, log, "--prefix-cache-entries", "0") as port:
                self.check_error(
                    post(port, TOKENIZE[0], {"prompt": "x"}), 500, "InternalServerError"
                )
                self.check_error(
                    post(port, DETOKENIZE[0], {"tokens": [87]}), 500, "InternalServerError"
                )
                self.assertEqual(post(port, DETOKENIZE[1], {"tokens": []}), (200, {"text": ""}))
                (checkpoint / "tokenizer.json").symlink_to(self.checkpoint / "tokenizer.json")
                self.assertEqual(post(port, DETOKENIZE[0], {"tokens": [87]}), (200, {"text": "x"}))
            self.assertNotIn("cpu admit", log.read_text())

    def test_tokenization_progress_during_generation(self) -> None:
        with TemporaryDirectory(dir=self.output) as directory:
            gate = Path(directory) / "step"
            log = self.output / "tokenization-progress.log"
            with (
                patch.dict("os.environ", SGLANG_TEST_BATCH_STEP_GATE=str(gate)),
                server(self.binary, self.checkpoint, log, "--max-active", "1") as port,
                generate_client(
                    port,
                    {
                        "input_ids": [32],
                        "sampling_params": {"sampling_seed": -41, "max_new_tokens": 2},
                    },
                ) as running,
            ):
                deadline = time.monotonic() + 5
                while "cpu admit slot=0" not in log.read_text():
                    self.assertLess(time.monotonic(), deadline, log.read_text())
                    time.sleep(0.01)
                self.assertEqual(
                    post(port, TOKENIZE[1], {"prompt": "x"}),
                    (200, {"tokens": [87], "count": 1, "max_model_len": CONTEXT}),
                )
                self.assertEqual(post(port, DETOKENIZE[1], {"tokens": [87]}), (200, {"text": "x"}))
                self.assertEqual(get(port, "/health")[0], 200)
                abort(running)
            self.assertEqual(log.read_text().count("cpu admit"), 1)

    def test_ollama_context_integer_text(self) -> None:
        payload = {"model": "Qwen3.8-27B-FP8", "prompt": "", "stream": False}
        for value in ("0_1", "\u00a0-0_0.00\u202f", "1" * 4301):
            status, result = post(self.port, "/api/generate", {**payload, "context": [value]})
            self.assertEqual((status, result["response"], result["done"]), (200, "", True))
        message = "context: Input should be a list of integers"
        for value in ("0__1", "_1", "1_", "1.0_0", "\x1c1"):
            result = post(self.port, "/api/generate", {**payload, "context": [value]})
            self.check_error(result, 400, "Bad Request", message)


if __name__ == "__main__":
    run_cpu_suite(NativeTokenization, __file__, __doc__)
