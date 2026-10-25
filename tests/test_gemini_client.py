from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from highlight.config import gemini_api_keys, split_gemini_api_keys
from highlight.gemini_client import (
    api_key_id,
    gate_slot,
    log_gemini_request,
    ready_pairs,
    reset_runtime_state,
)
from highlight.gemini_limit import GATE


class KeyParseTests(unittest.TestCase):
    def test_split_keys(self) -> None:
        self.assertEqual(
            split_gemini_api_keys("a, b;c\nd"),
            ("a", "b", "c", "d"),
        )

    def test_gemini_api_keys_from_env(self) -> None:
        with patch.dict(
            "os.environ",
            {"GEMINI_API_KEYS": "key1,key2", "GEMINI_API_KEY": "ignored"},
            clear=False,
        ):
            self.assertEqual(gemini_api_keys(), ("key1", "key2"))

    def test_gemini_api_key_multi_in_single_var(self) -> None:
        with patch.dict(
            "os.environ",
            {"GEMINI_API_KEY": "one two", "GEMINI_API_KEYS": ""},
            clear=False,
        ):
            self.assertEqual(gemini_api_keys(), ("one", "two"))


class ReadyPairsTests(unittest.TestCase):
    def setUp(self) -> None:
        GATE.reset()
        reset_runtime_state()

    def tearDown(self) -> None:
        GATE.reset()
        reset_runtime_state()

    def test_ready_pairs_prefer_second_key_when_first_blocked(self) -> None:
        keys = ("k1xxxx1111", "k2yyyy2222")
        models = ("m1",)
        GATE.block(gate_slot(keys[0], "m1"), "rpd", 1.0)
        pairs = ready_pairs(keys, models)
        self.assertEqual(pairs, [(keys[1], "m1")])


class RequestLogTests(unittest.TestCase):
    def test_writes_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "gemini.jsonl"
            with patch(
                "highlight.gemini_client.gemini_request_log_path", return_value=path
            ):
                log_gemini_request(
                    source="selector",
                    label="map",
                    key="abcdefghijklmnop",
                    model="gemini-3.7-flash",
                    prompt="window candidates please",
                    attempt=1,
                    ok=True,
                    elapsed_ms=12.5,
                    response_chars=40,
                )
            rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["label"], "map")
            self.assertEqual(rows[0]["key"], api_key_id("abcdefghijklmnop"))
            self.assertTrue(rows[0]["ok"])
            self.assertEqual(rows[0]["prompt_chars"], len("window candidates please"))


if __name__ == "__main__":
    unittest.main()
