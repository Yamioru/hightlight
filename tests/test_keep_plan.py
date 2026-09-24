from __future__ import annotations

import tempfile
import unittest
from unittest.mock import patch

from highlight import pipeline as pl
from highlight.models import HighlightClip, HighlightMeta


def _meta(clips: list[HighlightClip]) -> HighlightMeta:
    return HighlightMeta(
        mode="mix",
        title="t",
        title_alt=[],
        cover_lines=["a", "b"],
        description="",
        tags=[],
        thumbnail_start=0.0,
        clips=clips,
    )


class KeepPlanEdgesTests(unittest.TestCase):
    def test_no_neural_nets_on_keep_plan(self) -> None:
        clips = [
            HighlightClip(
                start=10.0,
                end=30.0,
                kind="story",
                score=0.5,
                hook="x",
                edge_debug={"speech_start": 10.5, "speech_end": 29.5},
            )
        ]
        hl = _meta(clips)
        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch.object(
                    pl, "split_clips_on_local_speech", side_effect=AssertionError("VAD")
                ),
                patch.object(
                    pl, "refine_clips_with_words", side_effect=AssertionError("whisper")
                ),
                patch.object(
                    pl, "verify_highlight_clips", side_effect=AssertionError("verify")
                ),
            ):
                pl._keep_plan_edges(hl)
        self.assertEqual(len(hl.clips), 1)
        self.assertEqual(hl.clips[0].kind, "story")
        # Keep-plan must not move edges: 1080p cut == 240p preview.
        self.assertEqual(hl.clips[0].start, 10.0)
        self.assertEqual(hl.clips[0].end, 30.0)
