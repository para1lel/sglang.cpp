"""Check native generate request validation and framing through the CPU server."""

from __future__ import annotations

import json
from http import HTTPStatus

from cpu_text_support import check_native_error, raw_control, receipts, server
from test_native_text import HEADERS, MODEL

GENERATE = "/generate"


class NativeGenerateRequestCases:
    def test_strict_requests_and_framing(self) -> None:
        invalid = [
            ([], "JSON object"),
            ({}, "exactly one"),
            ({"text": "", "input_ids": None}, "text"),
            ({"text": "A", "input_ids": [32]}, "exactly one"),
            ({"input_ids": []}, "input_ids"),
            *[({"input_ids": [token]}, "input_ids") for token in (-1, 248320, True, 1.5)],
            *[
                ({"text": "A", key: value}, key)
                for key, value in (
                    ("model", MODEL),
                    ("stream", 1),
                    ("lora_path", "adapter"),
                    ("return_logprob", True),
                    ("return_routed_experts", True),
                    ("image_data", []),
                    ("sampling_params", [{}]),
                    ("cache_salt", "x" * 257),
                )
            ],
            *[
                ({"text": "A", "sampling_params": {key: value}}, key)
                for key, value in (
                    ("max_new_tokens", None),
                    ("max_new_tokens", -1),
                    ("max_new_tokens", 1.5),
                    ("n", 0),
                    ("top_p", 0),
                    ("temperature", -1),
                    ("min_p", 2),
                    ("top_k", 0),
                    ("sampling_seed", 2**63),
                    ("ignore_eos", "yes"),
                    ("stop", ["X", 1]),
                    ("stop_regex", "X"),
                    ("regex", 1),
                    ("frequency_penalty", 2.01),
                    ("repetition_penalty", 0),
                )
            ],
            ({"text": "A", "sampling_params": {"stop_token_ids": [-1]}}, "vocabulary"),
            ({"input_ids": [0, 1], "sampling_params": {"max_new_tokens": 262143}}, "context"),
        ]
        first = len(receipts(self.log))
        for payload, field in invalid:
            with self.subTest(payload=str(payload)[:300]):
                check_native_error(self, self.port, payload, field)
        for method, payload, headers, expected in (
            ("POST", None, HEADERS, 411),
            ("POST", b'{"text":"A",}', HEADERS, 400),
            ("POST", b'{"text":"A"}', {"Content-Type": "text/plain"}, 415),
            ("PUT", b'{"text":"A"}', {"Content-Type": "text/plain"}, 415),
            (
                "PUT",
                b'{"text":"A","sampling_params":{"max_new_tokens":1,"sampling_seed":0}}',
                HEADERS,
                HTTPStatus.OK,
            ),
        ):
            with self.subTest(method=method, headers=headers, payload=payload):
                status, received, data = raw_control(self.port, method, GENERATE, payload, headers)
                self.assertEqual(status, expected, data)
                self.assertEqual(received.get_content_type(), "application/json")
                if expected == HTTPStatus.OK:
                    self.check_packet(json.loads(data), "A", [32], {"type": "length", "length": 1})
                else:
                    self.assertIn("message", json.loads(data)["error"])
                    self.assertEqual(len(receipts(self.log)), first)
        self.assertEqual(len(receipts(self.log)), first + 1)

    def test_regex_request_validation(self) -> None:
        invalid = (
            ({"regex": "["}, {}, "regex"),
            ({"regex": "A", "max_new_tokens": 0}, {}, "max_new_tokens"),
            ({"regex": "A", "ignore_eos": True}, {}, "model EOS"),
            ({"regex": "A", "stop_token_ids": [32]}, {}, "model EOS"),
            ({"regex": "A", "temperature": 0}, {"return_logprob": True}, "logprobs"),
        )
        first = len(receipts(self.log))
        for params, fields, message in invalid:
            with self.subTest(params=params, fields=fields):
                payload = {"text": "A", "stream": True, "sampling_params": params, **fields}
                check_native_error(self, self.port, payload, message)
        mixed = {"input_ids": [[32], [33]], "sampling_params": [{"regex": "A"}, {"regex": False}]}
        check_native_error(self, self.port, mixed, "regex must be a string")
        self.assertEqual(len(receipts(self.log)), first)
        items = self.generate(
            {
                "text": ["A", "B"],
                "sampling_params": [
                    {"regex": None, "max_new_tokens": 1},
                    {"regex": "", "max_new_tokens": 1},
                ],
            }
        )
        for item in items:
            self.check_packet(item, "A", [32], {"type": "length", "length": 1})

    def test_invalid_batch_never_admits_a_lane(self) -> None:
        invalid = [
            ({"text": ["A", ""]}, "text"),
            ({"input_ids": [[32], [248320]]}, "input_ids"),
            ({"input_ids": [[32], 33]}, "input_ids"),
            (
                {"text": ["A", "B"], "sampling_params": [{"max_new_tokens": 1}, {"top_p": 0}]},
                "top_p",
            ),
            (
                {"text": ["A", "B"], "sampling_params": [{}, {"repetition_penalty": 2.01}]},
                "repetition_penalty",
            ),
            ({"text": ["A", "B"], "sampling_params": [{}]}, "sampling_params"),
            ({"text": ["A", "B"], "cache_salt": ["a", "x" * 257]}, "cache_salt"),
            ({"text": ["A", "B"], "cache_salt": ["a"]}, "cache_salt"),
            (
                {
                    "input_ids": [[32], [33, 34]],
                    "sampling_params": [{"max_new_tokens": 1}, {"max_new_tokens": 262143}],
                },
                "context",
            ),
            ({"input_ids": [[32], [33]], "sampling_params": {"max_new_tokens": 131073}}, "total"),
            ({"text": ["A"] * 33}, "batch items"),
            ({"text": ["A", ""], "stream": True}, "text"),
        ]
        log = self.output / "batch-invalid.log"
        with server(self.binary, self.checkpoint, log, "--max-active", "2") as port:
            for payload, field in invalid:
                with self.subTest(field=field, payload=str(payload)[:240]):
                    check_native_error(self, port, payload, field)
                self.assertNotIn("cpu admit", log.read_text())
