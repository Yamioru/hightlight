from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from highlight.cover import render_short_cta_png
from highlight.models import Candidate, HighlightClip, ShortPlan, Utterance
from highlight.selector import reduce_highlight
from highlight.shorts import _resolve_hook_text, _vertical_filter
from highlight.snap import enforce_non_hook_disjoint
from highlight.ui.jobs import JobRunner
from highlight.youtube import _video_formats, find_source_video


def _clip(start: float, end: float, kind: str, score: float = 0.5) -> HighlightClip:
    return HighlightClip(start=start, end=end, kind=kind, score=score, hook=kind)


def _utterances() -> list[Utterance]:
    return [
        Utterance(id=i, start=float(i * 10), end=float(i * 10 + 8), text=f"u{i}")
        for i in range(20)
    ]


class ReliableBuildTests(unittest.TestCase):
    def test_promotional_short_cta_falls_back_to_moment_title(self) -> None:
        plan = ShortPlan(
            title="Почему этот выбор оказался ошибкой?",
            description="",
            cover_lines=["Больше историй", "на канале"],
            hooks=[],
            cta="БОЛЬШЕ ИСТОРИЙ НА КАНАЛЕ",
        )
        self.assertEqual(
            _resolve_hook_text(plan), "Почему этот выбор оказался ошибкой?"
        )
        plan.cta = "ЗАХОДИ НА СТРИМЫ!"
        self.assertEqual(
            _resolve_hook_text(plan), "Почему этот выбор оказался ошибкой?"
        )

    def test_short_cta_has_equal_visible_vertical_padding(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "cta.png"
            render_short_cta_png(
                output,
                "ПОЧЕМУ ОН ЭТО СДЕЛАЛ?",
                size=(1080, 1920),
                seam_y=800,
            )
            image = Image.open(output).convert("RGBA")
            alpha_box = image.getchannel("A").getbbox()
            white = image.convert("RGB").point(
                lambda value: 255 if value > 240 else 0
            ).convert("L")
            text_box = white.getbbox()
            self.assertIsNotNone(alpha_box)
            self.assertIsNotNone(text_box)
            assert alpha_box is not None and text_box is not None
            top_pad = text_box[1] - alpha_box[1]
            bottom_pad = alpha_box[3] - text_box[3]
            self.assertLessEqual(abs(top_pad - bottom_pad), 2)

    def test_gemini_selects_highlight_duration(self) -> None:
        response = {
            "title": "выбранный хайлайт",
            "chosen_duration_min": 21,
            "clips": [
                {
                    "start_id": 1,
                    "end_id": 4,
                    "kind": "story",
                    "score": 0.9,
                    "hook": "история",
                }
            ],
        }
        candidate = Candidate(
            start=10,
            end=48,
            score=0.9,
            kinds=["story"],
            reason="test",
            hook="история",
            start_id=1,
            end_id=4,
        )
        with patch("highlight.selector._gemini_json", return_value=response):
            result = reduce_highlight(
                _utterances(),
                [candidate],
                mode="mix",
                min_min=20,
                max_min=30,
                preferred_min=25,
                reserved_min=1.0,
                source_title="stream",
                uploader="channel",
            )
        self.assertEqual(result.target_duration_min, 21)

    def test_manual_game_crop_is_used_for_short_bottom(self) -> None:
        graph = _vertical_filter(
            1920,
            1080,
            (1400, 20, 1900, 320),
            top_h=700,
            bot_h=1220,
            game_crop_norm=[0.2, 0.1, 0.7, 0.9],
        )
        self.assertIn("[s2]crop=960:864:384:108", graph)

    def test_preview_format_falls_up_to_360_instead_of_144(self) -> None:
        formats = _video_formats(240)
        self.assertIn("height>=216", formats[0])
        self.assertIn("height<=240", formats[0])
        self.assertIn("height>=216", formats[1])
        self.assertIn("height<=360", formats[1])

    def test_low_or_truncated_source_is_not_reused(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "source.mp4"
            source.write_bytes(b"x" * 600_000)
            with (
                patch("highlight.youtube.is_valid_video", return_value=True),
                patch("highlight.youtube.probe_height", return_value=144),
                patch("highlight.youtube.probe_duration", return_value=1000),
            ):
                self.assertIsNone(
                    find_source_video(Path(temp), expected_duration=1000, min_height=240)
                )
            with (
                patch("highlight.youtube.is_valid_video", return_value=True),
                patch("highlight.youtube.probe_height", return_value=360),
                patch("highlight.youtube.probe_duration", return_value=100),
            ):
                self.assertIsNone(
                    find_source_video(Path(temp), expected_duration=1000, min_height=240)
                )

    def test_non_hook_clips_are_disjoint_but_hook_may_repeat(self) -> None:
        hook = _clip(10, 28, "hook", 1.0)
        greeting = _clip(0, 28, "greeting", 1.0)
        story = _clip(20, 68, "story", 0.8)
        later = _clip(60, 98, "story", 0.7)

        out = enforce_non_hook_disjoint(
            [hook, greeting, story, later], _utterances()
        )

        self.assertIn(hook, out)
        non_hooks = sorted((c for c in out if c.kind != "hook"), key=lambda c: c.start)
        self.assertEqual(len(non_hooks), 3)
        self.assertTrue(all(a.end <= b.start for a, b in zip(non_hooks, non_hooks[1:])))
        self.assertLess(hook.start, greeting.end)

    def test_bookend_wins_overlap_with_main_content(self) -> None:
        story = _clip(140, 198, "story", 0.9)
        farewell = _clip(190, 218, "farewell", 1.0)

        out = enforce_non_hook_disjoint([story, farewell], _utterances())

        self.assertIn(farewell, out)
        self.assertIn(story, out)
        self.assertLessEqual(story.end, farewell.start)

    def test_job_cancel_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            tmp_path = Path(temp)
            runner = JobRunner(tmp_path)

            def work(log):
                while True:
                    log("tick")
                    time.sleep(0.01)

            job = runner.submit(
                "run",
                "test build",
                work,
                params={"url": "https://youtu.be/P8AI1Z8ILw8", "from_cache": False},
            )
            deadline = time.time() + 3
            while job.status != "running" and time.time() < deadline:
                time.sleep(0.01)
            self.assertEqual(job.status, "running")

            runner.cancel(job.id)
            while job.finished is None and time.time() < deadline:
                time.sleep(0.01)
            self.assertEqual(job.status, "cancelled")
            self.assertIsNotNone(job.finished)

            data = json.loads((tmp_path / ".ui_jobs.json").read_text(encoding="utf-8"))
            saved = next(row for row in data["jobs"] if row["id"] == job.id)
            self.assertEqual(saved["status"], "cancelled")
            self.assertTrue(saved["params"]["url"].endswith("P8AI1Z8ILw8"))

    def test_running_job_loads_as_interrupted(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            tmp_path = Path(temp)
            (tmp_path / ".ui_jobs.json").write_text(
                json.dumps(
                    {
                        "jobs": [
                            {
                                "id": "old",
                                "kind": "run",
                                "label": "old build",
                                "status": "running",
                                "params": {"url": "https://youtu.be/P8AI1Z8ILw8"},
                                "log": ["working"],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            runner = JobRunner(tmp_path)
            job = runner.get("old")
            self.assertIsNotNone(job)
            assert job is not None
            self.assertEqual(job.status, "interrupted")
            self.assertTrue(job.to_dict()["can_resume"])


if __name__ == "__main__":
    unittest.main()
