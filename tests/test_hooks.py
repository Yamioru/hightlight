from __future__ import annotations

import unittest
from unittest.mock import patch

from highlight.models import Candidate, HighlightClip, Utterance
from highlight.selector import _hook_pool, find_hooks
from highlight.snap import snap_hooks


def _u(i: int, start: float, text: str, *, dur: float = 20.0) -> Utterance:
    return Utterance(
        id=i,
        start=start,
        end=start + dur,
        text=text,
        role="unknown",
        speech_kind="original",
    )


class GigaamHookPoolTests(unittest.TestCase):
    def test_twenty_second_bricks_are_eligible(self) -> None:
        utts = [
            _u(0, 0, "ну ладно поехали дальше в катку"),
            _u(1, 20, "я дебил блин это пиздец"),
            _u(2, 40, "сейчас монитор разобью"),
        ]
        cands = [
            Candidate(
                start=20,
                end=40,
                score=0.9,
                kinds=["funny"],
                reason="tilt",
                hook="дебил",
            )
        ]
        pool = _hook_pool(utts, cands, [])
        self.assertGreaterEqual(len(pool), 1)
        self.assertTrue(any(u.id == 1 for u in pool))

    def test_fallback_hooks_when_gemini_empty(self) -> None:
        utts = [_u(0, 0, "я дебил блин"), _u(1, 20, "всё, выключаю это нахуй")]
        cands = [
            Candidate(0, 40, 0.8, ["rage"], "x", "дебил"),
        ]
        with patch("highlight.selector._gemini_json", return_value={"hooks": []}):
            hooks = find_hooks(utts, cands)
        self.assertGreaterEqual(len(hooks), 1)
        snapped = snap_hooks(hooks, utts)
        self.assertGreaterEqual(len(snapped), 1)
        self.assertLessEqual(max(h.duration for h in snapped), 5.0)

    def test_snap_trims_long_punch_to_caption(self) -> None:
        u = _u(0, 100, "сначала долгий заход в тему и потом я дебил блин")
        clip = HighlightClip(
            start=100,
            end=120,
            kind="hook",
            score=0.9,
            hook="я дебил блин",
            flavor="cringe",
        )
        snapped = snap_hooks([clip], [u])
        self.assertEqual(len(snapped), 1)
        self.assertLessEqual(snapped[0].duration, 5.0)
        self.assertGreaterEqual(snapped[0].start, 100.0)
        self.assertLessEqual(snapped[0].end, 121.0)
        self.assertGreater(snapped[0].start, 102.0)


class HookPhraseTests(unittest.TestCase):
    def test_format_lists_parts_inside_brick(self) -> None:
        from highlight.selector import _format_hook_utterances

        body = _format_hook_utterances(
            [_u(0, 0, "сначала долгий заход в тему. я дебил блин. потом лут")]
        )
        self.assertIn("куски:", body)
        self.assertIn("я дебил блин", body)

    def test_gemini_quote_is_the_hook(self) -> None:
        utts = [_u(0, 0, "сначала долгий заход в тему и потом я дебил блин и лут")]
        payload = {
            "hooks": [
                {
                    "start_id": 0,
                    "end_id": 0,
                    "part": "b",
                    "quote": "я дебил блин",
                    "flavor": "cringe",
                    "hook": "я дебил блин",
                }
            ]
        }
        with patch("highlight.selector._gemini_json", return_value=payload):
            hooks = find_hooks(utts, [])
        self.assertEqual(hooks[0].hook, "я дебил блин")
        snapped = snap_hooks(hooks, utts)
        self.assertGreaterEqual(len(snapped), 1)
        self.assertLessEqual(snapped[0].duration, 5.0)
        self.assertGreater(snapped[0].start, 3.0)

    def test_laughter_alone_does_not_outrank_text(self) -> None:
        from highlight.selector import _fallback_hook_score

        laugh = _u(0, 0, "ну ладно поехали дальше")
        laugh.events = ["laughter"]
        punch = _u(1, 20, "я дебил блин")
        self.assertGreater(_fallback_hook_score(punch), _fallback_hook_score(laugh))
