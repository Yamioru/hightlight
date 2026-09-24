from __future__ import annotations

import unittest
from unittest.mock import patch

from highlight.models import HighlightClip, ShortPlan
from highlight.speech_trim import (
    Fragment,
    _fragments_median_sec,
    refine_short_plans,
    split_long_fragments,
)


class SplitLongFragmentsTests(unittest.TestCase):
    def test_brick_splits_into_sentences_proportionally(self) -> None:
        brick = Fragment(
            index=0,
            start=100.0,
            end=120.0,
            text="Первое предложение тут. Второе длиннее первого предложения! И третье?",
        )
        out = split_long_fragments([brick])
        self.assertEqual(len(out), 3)
        # Непрерывность и пропорциональность длине текста
        self.assertAlmostEqual(out[0].start, 100.0)
        self.assertAlmostEqual(out[-1].end, 120.0)
        for a, b in zip(out, out[1:]):
            self.assertAlmostEqual(a.end, b.start)
        self.assertGreater(out[1].end - out[1].start, out[0].end - out[0].start)
        self.assertEqual(out[1].text, "Второе длиннее первого предложения!")
        # Индексы перенумерованы заново
        self.assertEqual([f.index for f in out], [0, 1, 2])

    def test_short_cue_and_unpunctuated_brick_stay(self) -> None:
        short = Fragment(index=0, start=0.0, end=3.0, text="Короткий кусок. Да.")
        brick = Fragment(index=1, start=10.0, end=30.0, text="сплошной текст без точек вообще никак")
        out = split_long_fragments([short, brick])
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0].text, short.text)
        self.assertEqual(out[1].text, brick.text)

    def test_median(self) -> None:
        frags = [Fragment(index=i, start=i * 10.0, end=i * 10.0 + d, text="x") for i, d in enumerate([2.0, 20.0, 4.0])]
        self.assertEqual(_fragments_median_sec(frags), 4.0)
        self.assertEqual(_fragments_median_sec([]), 0.0)


def _plan_with_debug(debug: dict) -> ShortPlan:
    story = HighlightClip(
        start=100.0, end=120.0, kind="story", score=1.0, hook="x", edge_debug=debug
    )
    return ShortPlan(
        title="t", description="", cover_lines=[], hooks=[], story=story, rank=1
    )


def _fine_fragments() -> list[Fragment]:
    return [
        Fragment(index=i, start=96.0 + i * 2.0, end=98.0 + i * 2.0, text=f"s{i}.")
        for i in range(16)
    ]


class RefineRetrimTests(unittest.TestCase):
    def _run(self, plan: ShortPlan) -> list[int]:
        calls: list[int] = []

        def fake_trim(plans, fragments, on_progress=None):
            calls.append(len(plans))
            return plans

        with patch("highlight.speech_trim.trim_short_plans", side_effect=fake_trim):
            refine_short_plans([plan], _fine_fragments())
        return calls

    def test_retrim_when_cues_got_finer(self) -> None:
        plan = _plan_with_debug({"topic_trim": True, "topic_trim_cue_med": 20.0})
        self.assertEqual(self._run(plan), [1])

    def test_retrim_legacy_flag_without_median(self) -> None:
        plan = _plan_with_debug({"topic_trim": True})
        self.assertEqual(self._run(plan), [1])

    def test_skip_when_granularity_same(self) -> None:
        plan = _plan_with_debug({"topic_trim": True, "topic_trim_cue_med": 2.0})
        self.assertEqual(self._run(plan), [])


if __name__ == "__main__":
    unittest.main()
