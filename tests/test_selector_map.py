from __future__ import annotations

import threading
import time
import unittest
from unittest.mock import patch

from highlight.models import Utterance
from highlight.selector import _windows, map_candidates


def _utt(i: int, start: float, end: float) -> Utterance:
    return Utterance(id=i, start=start, end=end, text=f"u{i}")


def _span(minutes: float) -> list[Utterance]:
    n = max(1, int(minutes))
    return [_utt(i, i * 60.0, i * 60.0 + 50.0) for i in range(n)]


class WindowSplitTests(unittest.TestCase):
    def test_overlap_is_one_minute(self) -> None:
        windows = _windows(_span(41))
        self.assertGreaterEqual(len(windows), 2)
        first_end = windows[0][-1].end
        second_start = windows[1][0].start
        self.assertLess(second_start, first_end)


class MapConcurrencyTests(unittest.TestCase):
    def test_runs_windows_in_parallel(self) -> None:
        lock = threading.Lock()
        inflight = 0
        peak = 0
        calls = 0

        def fake_gemini(prompt: str, *, temperature: float, label: str = "") -> dict:
            nonlocal inflight, peak, calls
            with lock:
                inflight += 1
                peak = max(peak, inflight)
                calls += 1
            time.sleep(0.12)
            with lock:
                inflight -= 1
            return {"candidates": []}

        utterances = _span(80)
        self.assertGreaterEqual(len(_windows(utterances)), 4)
        with (
            patch("highlight.selector._gemini_json", side_effect=fake_gemini),
            patch("highlight.selector.gemini_map_concurrency", return_value=3),
        ):
            started = time.perf_counter()
            map_candidates(utterances)
            elapsed = time.perf_counter() - started
        self.assertEqual(calls, len(_windows(utterances)))
        self.assertGreaterEqual(peak, 2)
        self.assertLessEqual(peak, 3)
        self.assertLess(elapsed, 0.12 * calls * 0.7)


class MapConcurrencyEnvTests(unittest.TestCase):
    def test_env_clamp(self) -> None:
        from highlight.config import gemini_map_concurrency

        with patch.dict("os.environ", {"GEMINI_MAP_CONCURRENCY": "4"}):
            self.assertEqual(gemini_map_concurrency(), 4)
        with patch.dict("os.environ", {"GEMINI_MAP_CONCURRENCY": "99"}):
            self.assertEqual(gemini_map_concurrency(), 20)
        with patch.dict("os.environ", {"GEMINI_MAP_CONCURRENCY": "nope"}):
            self.assertEqual(gemini_map_concurrency(), 9)
