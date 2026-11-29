"""Exercise native text stops with the real tokenizer, scheduler and loopback HTTP."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpu_text_support import (
    TEXT,
    SuiteOptions,
    body,
    post_response,
    receipts,
    run_cpu_suite,
    server,
)
from test_native_chat import tokenizer_pieces
from test_native_generate_cpu import GENERATE
from test_native_generated_logprobs_cpu import (
    ReplyChecks,
    assert_output_logprobs,
    checked_exchange,
    scripted_server,
)


def options(seed: int, budget: int, **extra: object) -> dict[str, object]:
    return {"temperature": 0, "sampling_seed": seed, "max_new_tokens": budget, **extra}


def stopped(match: str | int) -> dict[str, object]:
    return {"type": "stop", "matched": match}


def length(count: int) -> dict[str, object]:
    return {"type": "length", "length": count}


class NativeTextStops(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        pieces = tokenizer_pieces(cls.checkpoint)
        by_piece = {piece: token for token, piece in pieces.items() if piece}
        cls.letters = [by_piece[bytes([letter])] for letter in b"ABCDEQZ"]
        cls.hello = by_piece[b"hello"]
        cls.snow = [by_piece[bytes([byte])] for byte in "⛄".encode()]
        cls.eos = 248046
        cls.special = 248047
        a, b, c, d, e, q, z = cls.letters
        scripts = {
            120: [cls.hello, q],
            121: [z, a, b, a, b, q],
            122: [a, *cls.snow, b, q],
            123: [a, b, c, d, e, q],
            124: [a, cls.snow[0], b],
            125: [a, b, a, q],
            126: [a, cls.eos, b],
            127: [a, cls.special, b, q],
            128: [a, cls.special, cls.hello, q],
            129: [a, cls.special, b, q, a, b, e],
            130: [a, cls.special, *cls.snow, b, q],
            131: [a, cls.hello, cls.special, q],
        }
        cls.log = cls.output / "text-stops.log"
        flags = ("--max-active", "2", "--mtp-steps", "0")
        with_script = scripted_server(
            cls, "text-stops.ids", scripts, cls.log, *flags, SGLANG_TEST_SCRIPTED_MTP="1"
        )
        cls.port = cls.enterClassContext(with_script)

    def exchange(
        self,
        params: dict[str, object] | list[dict[str, object]],
        *,
        stream: bool,
        port: int | None = None,
        inputs: list[int] | list[list[int]] | None = None,
        expected_status: int = 200,
        **fields: object,
    ) -> dict[str, object] | list[dict[str, object]]:
        packet = {
            "input_ids": inputs or [32],
            "sampling_params": params,
            "stream": stream,
            **fields,
        }
        checks = ReplyChecks(status=expected_status, native_eof="EOF before DONE")
        return checked_exchange(self, GENERATE, packet, self.port if port is None else port, checks)

    def terminal(
        self,
        packet: dict[str, object],
        text: str,
        ids: list[int],
        reason: dict[str, object],
        prompts: int = 1,
    ) -> None:
        self.assertEqual(packet["text"], text)
        self.assertEqual(packet["output_ids"], ids)
        meta = packet["meta_info"]
        self.assertEqual(meta["finish_reason"], reason)
        self.assertEqual(meta["prompt_tokens"], prompts)
        self.assertEqual(meta["completion_tokens"], len(ids))
        self.assertEqual(meta["cached_tokens"], 0)
        self.assertTrue(meta["id"])

    def sequence(
        self,
        frames: list[dict[str, object]],
        expected: tuple[str, list[int], dict[str, object]],
        *,
        intermediate: list[str] | None = None,
        prompts: int = 1,
    ) -> None:
        text, ids, reason = expected
        self.assertTrue(frames)
        final = frames[-1]
        self.terminal(final, text, ids, reason, prompts)
        for frame in frames[:-1]:
            self.assertEqual(frame["meta_info"]["id"], final["meta_info"]["id"])
            self.assertIsNone(frame["meta_info"]["finish_reason"])
            self.assertTrue(text.startswith(frame["text"]), frames)
            count = frame["meta_info"]["completion_tokens"]
            self.assertEqual(frame["output_ids"], ids[:count])
        if intermediate is not None:
            self.assertEqual([frame["text"] for frame in frames[:-1]], intermediate)

    def scalar(
        self,
        params: dict[str, object] | list[dict[str, object]],
        text: str,
        ids: list[int],
        reason: dict[str, object],
        intermediate: list[str] | None,
        **kwargs: object,
    ) -> None:
        plain = self.exchange(params, stream=False, **kwargs)
        self.assertNotIn("index", plain)
        self.terminal(plain, text, ids, reason)
        frames = self.exchange(params, stream=True, **kwargs)
        self.assertTrue(all("index" not in frame for frame in frames))
        self.sequence(frames, (text, ids, reason), intermediate=intermediate)

    def check_batch(
        self,
        params: dict[str, object] | list[dict[str, object]],
        inputs: list[list[int]],
        expected: list[tuple[str, list[int], dict[str, object]]],
        *,
        samples: int = 1,
        require_unindexed: bool = True,
        **fields: object,
    ) -> list[list[dict[str, object]]]:
        plain = self.exchange(params, stream=False, inputs=inputs, **fields)
        frames = self.exchange(params, stream=True, inputs=inputs, **fields)
        self.assertEqual(len(plain), len(expected))
        self.assertEqual({frame["index"] for frame in frames}, set(range(len(expected))))
        packets = []
        for index, (text, ids, reason) in enumerate(expected):
            lane = [frame for frame in frames if frame["index"] == index]
            with self.subTest(index=index):
                if require_unindexed:
                    self.assertNotIn("index", plain[index])
                prompts = len(inputs[index // samples])
                self.terminal(plain[index], text, ids, reason, prompts)
                self.sequence(lane, (text, ids, reason), prompts=prompts)
            packets.append([plain[index], *lane])
        return packets

    def check_invalid_batch(
        self, seed: int, field: str, values: tuple[object, ...], **valid: object
    ) -> None:
        before = len(receipts(self.log))
        for value in values:
            with self.subTest(value=value):
                params = [options(seed, 2, **valid), options(seed, 2, **{field: value})]
                error = self.exchange(params, stream=True, inputs=[[32], [33]], expected_status=400)
                self.assertIn(field, error["error"]["message"])
        self.assertEqual(len(receipts(self.log)), before)

    def test_partial_token_and_cross_token_overlap(self) -> None:
        a, b, _, _, _, _, z = self.letters
        self.scalar(options(120, 4, stop="ll"), "he", [self.hello], stopped("ll"), [])
        self.scalar(
            options(121, 8, stop=["BAB", "ABA"]), "Z", [z, a, b, a], stopped("ABA"), ["Z", "Z", "Z"]
        )

    def test_utf8_and_length_releases_held_prefix(self) -> None:
        a, b, *_ = self.letters
        self.scalar(options(122, 8, stop="⛄B"), "A", [a, *self.snow, b], stopped("⛄B"), ["A"] * 4)
        self.scalar(options(122, 4, stop="⛄B"), "A⛄", [a, *self.snow], length(4), ["A"] * 3)
        self.scalar(options(124, 2, stop="⛄"), "A�", [a, self.snow[0]], length(2), ["A"])
        self.scalar(
            options(125, 4, stop="ABAB"),
            "ABAQ",
            [a, b, a, self.letters[5]],
            length(4),
            ["", "", ""],
        )

    def test_scalar_id_only_fast_path(self) -> None:
        a, b, *_ = self.letters
        for stop in (None, []):
            with self.subTest(stop=stop):
                params = options(123, 6, stop=stop, stop_token_ids=[b])
                self.scalar(params, "A", [a, b], stopped(b), ["A"])
        self.scalar(
            options(124, 4, stop_token_ids=[b]), "A�", [a, self.snow[0], b], stopped(b), ["A", "A"]
        )

    def test_no_stop_trim_text_and_length(self) -> None:
        a, b, c, *_ = self.letters
        for value, text in ((False, "A"), (None, "A"), (True, "ABC")):
            with self.subTest(value=value):
                self.scalar(
                    options(123, 6, stop="BC", no_stop_trim=value),
                    text,
                    [a, b, c],
                    stopped("BC"),
                    ["A", "A"],
                )
        self.scalar(
            options(120, 4, stop="ll", no_stop_trim=True), "hell", [self.hello], stopped("ll"), []
        )
        self.scalar(options(123, 2, stop="BC", no_stop_trim=True), "AB", [a, b], length(2), ["A"])
        self.scalar(
            options(122, 8, stop="⛄B", no_stop_trim=True),
            "A⛄B",
            [a, *self.snow, b],
            stopped("⛄B"),
            ["A"] * 4,
        )

    def test_no_stop_trim_token_ids_and_eos(self) -> None:
        a, b, *_ = self.letters
        for value, text in ((False, "A"), (True, "AB")):
            with self.subTest(value=value):
                self.scalar(
                    options(123, 6, stop_token_ids=[b], no_stop_trim=value),
                    text,
                    [a, b],
                    stopped(b),
                    ["A"],
                )
                self.scalar(
                    options(126, 6, no_stop_trim=value),
                    "A",
                    [a, self.eos],
                    stopped(self.eos),
                    ["A"],
                )
        self.scalar(
            options(123, 6, stop_token_ids=[a], no_stop_trim=True), "A", [a], stopped(a), []
        )

    def test_skip_special_tokens_defaults_and_terminal_ids(self) -> None:
        a, b, *_ = self.letters
        special = "<|object_ref_start|>"
        for params in (
            {},
            {"skip_special_tokens": None},
            {"skip_special_tokens": True},
            {"skip_special_tokens": False},
        ):
            with self.subTest(params=params):
                visible = params.get("skip_special_tokens") is False
                prefix = "A" + (special if visible else "")
                self.scalar(
                    options(127, 3, **params),
                    prefix + "B",
                    [a, self.special, b],
                    length(3),
                    ["A", prefix],
                )
        for trim, text in ((False, "A"), (True, "A<|im_end|>")):
            self.scalar(
                options(126, 6, skip_special_tokens=False, no_stop_trim=trim),
                text,
                [a, self.eos],
                stopped(self.eos),
                ["A"],
            )
        self.scalar(
            options(
                127, 6, stop_token_ids=[self.special], skip_special_tokens=False, no_stop_trim=True
            ),
            "A" + special,
            [a, self.special],
            stopped(self.special),
            ["A"],
        )

    def test_skip_special_tokens_text_match_and_indexed_scores(self) -> None:
        a, b, *_ = self.letters
        special = "<|object_ref_start|>"
        params = [
            options(127, 4, stop=special, skip_special_tokens=False),
            options(127, 4, stop=special, skip_special_tokens=False, no_stop_trim=True),
            options(127, 3, stop=special),
        ]
        scores = {"return_logprob": True, "top_logprobs_num": 2, "return_text_in_logprobs": True}
        inputs = [[self.special], [self.special, a], [self.special, a, b]]
        expected = [
            ("A", [a, self.special], stopped(special)),
            ("A" + special, [a, self.special], stopped(special)),
            ("A", [a, self.special], stopped(special)),
        ]
        packets = self.check_batch(params, inputs, expected, require_unindexed=False, **scores)
        for index, lane in enumerate(packets):
            with self.subTest(index=index):
                for frame in lane:
                    selected = frame["meta_info"]["output_token_logprobs"]
                    self.assertEqual([entry[1] for entry in selected], frame["output_ids"])
                    if len(selected) > 1:
                        self.assertEqual(selected[1], [-0.5, self.special, special])

    def test_hidden_text_match_defaults_and_id_precedence(self) -> None:
        a, *_ = self.letters
        special = "<|object_ref_start|>"
        for visibility in (
            {},
            {"skip_special_tokens": None},
            {"skip_special_tokens": True},
            {"skip_special_tokens": False},
        ):
            shown = visibility.get("skip_special_tokens") is False
            for keep in (False, True):
                with self.subTest(visibility=visibility, keep=keep):
                    retained = "A" + special if shown and keep else "A"
                    params = options(127, 4, no_stop_trim=keep, **visibility)
                    self.scalar(
                        params | {"stop": special},
                        retained,
                        [a, self.special],
                        stopped(special),
                        ["A"],
                    )
                    self.scalar(
                        params | {"stop": special, "stop_token_ids": [self.special]},
                        retained,
                        [a, self.special],
                        stopped(special),
                        ["A"],
                    )
                    self.scalar(
                        params | {"stop_token_ids": [self.special]},
                        retained,
                        [a, self.special],
                        stopped(self.special),
                        ["A"],
                    )
        eos = "<|im_end|>"
        for keep in (False, True):
            for skip in (False, True):
                retained = "A" + eos if keep and not skip else "A"
                self.scalar(
                    options(126, 4, stop=eos, no_stop_trim=keep, skip_special_tokens=skip),
                    retained,
                    [a, self.eos],
                    stopped(eos),
                    ["A"],
                )

    def test_text_stops_span_hidden_and_visible_pieces(self) -> None:
        a, b, *_ = self.letters
        special = "<|object_ref_start|>"
        for skip in (False, True):
            for keep in (False, True):
                with self.subTest(skip=skip, keep=keep):
                    snow_prefix = ["A"] * 4 + ["A⛄" if skip else "A"]
                    for stop, seed, ids, prefix, hidden, intermediate in (
                        (
                            special + "he",
                            128,
                            [a, self.special, self.hello],
                            "A",
                            "Ahello",
                            ["A"] * 2,
                        ),
                        (
                            special + "⛄B",
                            130,
                            [a, self.special, *self.snow, b],
                            "A",
                            "A⛄B",
                            snow_prefix,
                        ),
                        (
                            "lo" + special,
                            131,
                            [a, self.hello, self.special],
                            "Ahel",
                            "Ahello",
                            ["A", "Ahel"],
                        ),
                    ):
                        text = hidden if skip else (prefix + stop if keep else prefix)
                        self.scalar(
                            options(
                                seed, 8, stop=stop, no_stop_trim=keep, skip_special_tokens=skip
                            ),
                            text,
                            ids,
                            stopped(stop),
                            intermediate,
                        )
                    stop = "A" + special + "B"
                    text = "AB" if skip else (stop if keep else "")
                    self.scalar(
                        options(127, 6, stop=stop, no_stop_trim=keep, skip_special_tokens=skip),
                        text,
                        [a, self.special, b],
                        stopped(stop),
                        ["", ""],
                    )

    def test_rendered_join_releases_on_length_or_trims_after_raw_match(self) -> None:
        a, b, _, _, _, q, _ = self.letters
        initial = [a, self.special, b]
        self.scalar(options(127, 3, stop="AB"), "AB", initial, length(3), ["", ""])
        for keep, text in ((False, ""), (True, "AB")):
            self.scalar(
                options(129, 7, stop="AB", no_stop_trim=keep),
                text,
                [*initial, q, a, b],
                stopped("AB"),
                [""] * 5,
            )

    def test_invalid_skip_special_tokens_does_not_admit_batch(self) -> None:
        self.check_invalid_batch(127, "skip_special_tokens", (0, "false", [], {}))

    def test_no_stop_trim_broadcast_to_parallel_samples(self) -> None:
        a, b, c, *_ = self.letters
        params = options(123, 6, n=2, stop="BC", no_stop_trim=True)
        inputs = [[a], [a, b]]
        expected = [("ABC", [a, b, c], stopped("BC"))] * 4
        self.check_batch(params, inputs, expected, samples=2)

    def test_no_stop_trim_indexed_json_and_scored_sse(self) -> None:
        a, b, c, *_ = self.letters
        params = [
            options(123, 6, stop="BC", no_stop_trim=True),
            options(123, 6, stop="QZ", stop_token_ids=[b], no_stop_trim=True),
            options(123, 6, stop="BC", no_stop_trim=False),
        ]
        inputs = [[a], [a, b], [a, b, c]]
        scores = {
            "return_logprob": [True, True, False],
            "top_logprobs_num": [2, 2, 0],
            "return_text_in_logprobs": True,
        }
        expected = [
            ("ABC", [a, b, c], stopped("BC")),
            ("AB", [a, b], stopped(b)),
            ("A", [a, b, c], stopped("BC")),
        ]

        def token_text(token: int) -> str:
            return chr(ord("A") + self.letters.index(token))

        packets = self.check_batch(params, inputs, expected, **scores)
        for index, lane in enumerate(packets):
            with self.subTest(index=index):
                for frame in lane:
                    if not scores["return_logprob"][index]:
                        self.assertFalse(any("logprob" in key for key in frame["meta_info"]))
                    else:
                        assert_output_logprobs(self, frame, token_text, 2, alternative_text='"')

    def test_invalid_no_stop_trim_does_not_admit_batch(self) -> None:
        self.check_invalid_batch(123, "no_stop_trim", (0, "true", [], {}))

    def test_per_item_batch_json_and_sse(self) -> None:
        a, b, c, d, *_ = self.letters
        params = [
            options(123, 6, stop="BC"),
            options(123, 4, stop=["DX"]),
            options(120, 4, stop="ell"),
        ]
        inputs = [[a], [a, b], [a, b, c]]
        expected = [
            ("A", [a, b, c], stopped("BC")),
            ("ABCD", [a, b, c, d], length(4)),
            ("h", [self.hello], stopped("ell")),
        ]
        self.check_batch(params, inputs, expected)

    def test_invalid_stop_does_not_admit_batch(self) -> None:
        self.check_invalid_batch(123, "stop", (3, {"text": "B"}, ["B", None], ["B"] * 33), stop="B")

    def check_openai(
        self,
        port: int,
        payload: dict[str, object],
        expected: tuple[str, list[int], str],
    ) -> None:
        _, ids, _ = expected
        with post_response(port, TEXT, payload) as response:
            self.assertEqual(response.status, 200)
            result = json.load(response)
        (choice,) = result["choices"]
        self.assertEqual((choice["text"], choice["token_ids"], choice["finish_reason"]), expected)
        self.assertEqual(result["usage"]["completion_tokens"], len(ids))

    def test_openai_nonstream_keeps_ids_and_reason(self) -> None:
        a, b, c, *_ = self.letters
        for seed, stop, text, ids, reason, budget in (
            (120, "ll", "he", [self.hello], "stop", 4),
            (123, "BC", "A", [a, b, c], "stop", 5),
            (123, "BC", "AB", [a, b], "length", 2),
        ):
            with self.subTest(seed=seed, stop=stop, budget=budget):
                payload = body(TEXT, seed=seed, stop=stop, max_tokens=budget, temperature=0)
                self.check_openai(self.port, payload, (text, ids, reason))

    def test_default_mtp_stream_completes_with_coalesced_steps(self) -> None:
        a, b, c, d, e, q, z = self.letters
        log = self.output / "text-stops-default-mtp.log"
        with server(self.binary, self.checkpoint, log, "--max-active", "2") as port:
            self.scalar(
                options(121, 8, stop=["BAB", "ABA"]),
                "ZA",
                [z, a, b, a, b],
                stopped("BAB"),
                ["Z"],
                port=port,
            )
            self.scalar(
                options(121, 8, stop=["ABA", "BAB"]),
                "Z",
                [z, a, b, a],
                stopped("ABA"),
                ["Z"],
                port=port,
            )
            payload = body(TEXT, seed=121, stop=["BAB", "ABA"], max_tokens=8, temperature=0)
            self.check_openai(port, payload, ("Z", [z, a, b, a], "stop"))
            self.scalar(
                options(123, 6, stop="QZ"),
                "ABCDEQ",
                [a, b, c, d, e, q],
                length(6),
                ["A"],
                port=port,
            )

    def test_mtp_clips_before_callback_and_delivers_terminal(self) -> None:
        a, b, c, d, e, q, _ = self.letters
        log = self.output / "text-stops-mtp.log"
        with server(
            self.binary, self.checkpoint, log, "--max-active", "2", "--mtp-steps", "3"
        ) as port:
            for budget in (3, 4, 7):
                with self.subTest(budget=budget):
                    start = len(log.read_text(encoding="utf-8").splitlines())
                    self.scalar(
                        options(123, budget, stop="BC"),
                        "A",
                        [a, b, c],
                        stopped("BC"),
                        ["A"],
                        port=port,
                    )
                    lines = log.read_text(encoding="utf-8").splitlines()[start:]
                    self.assertEqual(lines.count("cpu scripted mtp tokens=2 terminal=1"), 2)
                    self.assertFalse(
                        any(line.startswith("cpu cancel slot=") for line in lines), lines
                    )
            self.scalar(
                options(123, 6, stop="BC", stop_token_ids=[d]),
                "A",
                [a, b, c],
                stopped("BC"),
                ["A"],
                port=port,
            )
            self.scalar(
                options(123, 7, stop="BC", no_stop_trim=True),
                "ABC",
                [a, b, c],
                stopped("BC"),
                ["A"],
                port=port,
            )
            special_stop = "<|object_ref"
            self.scalar(
                options(127, 4, stop=special_stop, skip_special_tokens=False, no_stop_trim=True),
                "A" + special_stop,
                [a, self.special],
                stopped(special_stop),
                ["A"],
                port=port,
            )
            self.scalar(
                options(127, 4, stop=special_stop, no_stop_trim=True),
                "A",
                [a, self.special],
                stopped(special_stop),
                ["A"],
                port=port,
            )
            for budget in (6, 3):
                payload = body(TEXT, seed=123, stop="BC", max_tokens=budget, temperature=0)
                self.check_openai(port, payload, ("A", [a, b, c], "stop"))
            self.scalar(
                options(123, 5, stop="QZ"), "ABCDE", [a, b, c, d, e], length(5), ["A"], port=port
            )
            self.scalar(
                options(123, 6, stop="QZ"),
                "ABCDEQ",
                [a, b, c, d, e, q],
                length(6),
                ["A", "ABCDE"],
                port=port,
            )


def main() -> None:
    run_cpu_suite(
        NativeTextStops, __file__, __doc__, options=SuiteOptions(select_tests=True, verbosity=1)
    )


if __name__ == "__main__":
    main()
