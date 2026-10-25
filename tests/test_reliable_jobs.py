from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from highlight.config import SHORT_CTA_MAX_CHARS, SHORT_CTA_MAX_WORDS
from highlight.cover import render_short_cta_png
from highlight.models import Candidate, HighlightClip, ShortPlan, Utterance
from highlight.selector import fit_short_cta, reduce_highlight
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
            title="Почему он это сделал?",
            description="",
            cover_lines=["Больше историй", "на канале"],
            hooks=[],
            cta="БОЛЬШЕ ИСТОРИЙ НА КАНАЛЕ",
        )
        self.assertEqual(
            _resolve_hook_text(plan), "Почему он это сделал?"
        )
        plan.cta = "ЗАХОДИ НА СТРИМЫ!"
        self.assertEqual(
            _resolve_hook_text(plan), "Почему он это сделал?"
        )

    def test_long_short_cta_is_clipped_to_the_bar(self):
        raw = "Что происходит с мозгом, когда слишком долго играешь в эту игру"
        text = fit_short_cta(raw)
        self.assertLessEqual(len(text), SHORT_CTA_MAX_CHARS)
        self.assertLessEqual(len(text.split()), SHORT_CTA_MAX_WORDS)
        self.assertNotEqual(text, raw)
        plan = ShortPlan(
            title="короткий",
            description="",
            cover_lines=[],
            hooks=[],
            cta=raw,
        )
        hooked = _resolve_hook_text(plan)
        self.assertEqual(hooked, text)
        self.assertLessEqual(len(hooked), SHORT_CTA_MAX_CHARS)

    def test_job_log_stamps_msk_clock_and_hides_sse_noise(self) -> None:
        from highlight.ui.jobs import Job

        job = Job(id="x", kind="short_draft", label="t")
        job.emit("hello")
        job.emit(
            "Exception in callback _ProactorBasePipeTransport._call_connection_lost(None)"
        )
        job.emit("ConnectionResetError: [WinError 10054] разрыв")
        self.assertEqual(len(job.log), 1)
        self.assertRegex(job.log[0], r"^\[\d{2}:\d{2}:\d{2}\] hello$")
        self.assertIn("hello", job.log[0])

    def test_specific_short_cta_is_kept(self):
        kept = "Он думал, это обычный выбор"
        self.assertEqual(fit_short_cta(kept), kept)
        plan = ShortPlan(
            title="короткий",
            description="",
            cover_lines=[],
            hooks=[],
            cta=kept,
        )
        self.assertEqual(_resolve_hook_text(plan), kept)

    def test_hype_cover_lines_match_style_e(self) -> None:
        from highlight.cover import hype_cover_lines

        self.assertEqual(
            hype_cover_lines(["квадратные женщины", "майнкрафт"]),
            ["КВАДРАТНЫЕ ЖЕНЩИНЫ", "МАЙНКРАФТ"],
        )
        self.assertEqual(hype_cover_lines([]), ["ОР НА СТРИМЕ", "СМОТРИ"])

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
                params={"url": "https://youtu.be/TESTSTREAM1", "from_cache": False},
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

            # Файл обновляется сразу после job.finished — ждём финальную запись.
            saved: dict = {}
            while time.time() < deadline:
                data = json.loads((tmp_path / ".ui_jobs.json").read_text(encoding="utf-8"))
                saved = next(row for row in data["jobs"] if row["id"] == job.id)
                if saved["status"] == "cancelled":
                    break
                time.sleep(0.01)
            self.assertEqual(saved["status"], "cancelled")
            self.assertTrue(saved["params"]["url"].endswith("TESTSTREAM1"))

    def test_queued_job_is_announced_on_running_log(self) -> None:
        started = threading.Event()
        release = threading.Event()

        def work(log):
            started.set()
            log("working")
            release.wait(timeout=3)

        with tempfile.TemporaryDirectory() as temp:
            runner = JobRunner(Path(temp))
            first = runner.submit("run", "first", work, params={"url": "https://youtu.be/x"})
            self.assertTrue(started.wait(3))
            deadline = time.time() + 2
            while first.status != "running" and time.time() < deadline:
                time.sleep(0.01)
            second = runner.submit(
                "short_draft",
                "second",
                lambda log: {"ok": True},
                params={"stream_id": "sid"},
            )
            deadline = time.time() + 2
            while (
                not any("очередь: second" in line for line in first.log)
                or not any("ожидание очереди" in line for line in second.log)
            ) and time.time() < deadline:
                time.sleep(0.01)
            self.assertTrue(
                any("очередь: second" in line for line in first.log),
                list(first.log),
            )
            self.assertTrue(
                any("ожидание очереди" in line for line in second.log),
                list(second.log),
            )
            release.set()
            deadline = time.time() + 3
            while second.finished is None and time.time() < deadline:
                time.sleep(0.01)
            self.assertEqual(second.status, "ok")
            self.assertTrue(
                any("из очереди" in line for line in second.log),
                list(second.log),
            )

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
                                "params": {"url": "https://youtu.be/TESTSTREAM1"},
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

    def test_short_draft_can_resume_with_params(self) -> None:
        from highlight.ui.jobs import Job

        job = Job(
            id="sd1",
            kind="short_draft",
            label="черновики",
            status="error",
            params={"stream_id": "JY7t70b5uJY", "video_encoder": "gpu"},
        )
        self.assertTrue(job.to_dict()["can_resume"])
        empty = Job(id="sd0", kind="short_draft", label="x", status="error")
        self.assertFalse(empty.to_dict()["can_resume"])
        run = Job(
            id="r1",
            kind="run",
            label="сборка",
            status="interrupted",
            params={"url": "https://youtu.be/TESTSTREAM1"},
        )
        self.assertTrue(run.to_dict()["can_resume"])

    def test_file_src_busts_cache_with_mtime(self) -> None:
        from highlight.ui.projects import _file_src

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "short.mp4"
            path.write_bytes(b"x")
            url = _file_src("abc", "highlight/shorts_draft/1/short.mp4", path)
            self.assertTrue(
                url.startswith("/api/files/abc/highlight/shorts_draft/1/short.mp4?v=")
            )

    def test_replace_video_and_leftover_build(self) -> None:
        from highlight.shorts import _replace_video, _short_output_ready

        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp)
            src = dest / "short.__build.mp4"
            out = dest / "short.mp4"
            src.write_bytes(b"new")
            out.write_bytes(b"old")
            self.assertFalse(_short_output_ready(dest))
            _replace_video(src, out)
            self.assertEqual(out.read_bytes(), b"new")
            self.assertFalse(src.exists())

    def test_skip_done_requires_matching_split_draft(self) -> None:
        from highlight.models import HighlightClip, ShortPlan
        from highlight.shorts import _short_output_ready

        plan = ShortPlan(
            title="Лего Титаник",
            description="",
            cover_lines=[],
            hooks=[],
            story=HighlightClip(
                start=7131.4, end=7160.97, kind="story", score=1.0, hook="титаник"
            ),
            rank=5,
        )
        with tempfile.TemporaryDirectory() as temp, patch(
            "highlight.shorts.is_valid_video", return_value=True
        ):
            dest = Path(temp)
            (dest / "short.mp4").write_bytes(b"x")
            (dest / "short.json").write_text(
                '{"title": "Лего Титаник", "story": {"start": 7136.4, "end": 7160.97, "edge_debug": {}}}',
                encoding="utf-8",
            )
            self.assertFalse(_short_output_ready(dest, plan))
            (dest / "short.json").write_text(
                '{"title": "Лего Титаник", "story": {"start": 7136.4, "end": 7160.97, "edge_debug": {"silence_split": true}}}',
                encoding="utf-8",
            )
            self.assertFalse(_short_output_ready(dest, plan))
            (dest / "short.json").write_text(
                '{"title": "Лего Титаник", "cta": "Лего Титаник", "story": {"start": 7136.4, "end": 7160.97, "edge_debug": {"silence_split": true, "script_verify": {"ok": true}}}}',
                encoding="utf-8",
            )
            self.assertTrue(_short_output_ready(dest, plan))
            (dest / "short.json").write_text(
                '{"title": "другой", "story": {"start": 7136.4, "end": 7160.97, "edge_debug": {"silence_split": true, "script_verify": {"ok": true}}}}',
                encoding="utf-8",
            )
            self.assertFalse(_short_output_ready(dest, plan))

    def test_prepare_landscape_cuts_story_from_highlight_clip(self) -> None:
        from highlight.models import HighlightMeta
        from highlight.shorts import _prepare_landscape_clips

        parent = HighlightClip(
            start=100.0, end=160.0, kind="story", score=1.0, hook="x"
        )
        story = HighlightClip(
            start=110.0, end=145.6, kind="story", score=1.0, hook="x"
        )
        meta = HighlightMeta(
            mode="mix",
            title="t",
            title_alt=[],
            cover_lines=[],
            description="",
            tags=[],
            thumbnail_start=0.0,
            clips=[parent],
            video_id="id",
        )
        plan = ShortPlan(
            title="t",
            description="",
            cover_lines=[],
            hooks=[],
            story=story,
            include_hooks=False,
            rank=1,
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            short_dir = root / "short"
            short_dir.mkdir()
            parent_src = root / "clip_000.mp4"
            parent_src.write_bytes(b"src")

            def _cut(src, dest, **_kwargs):
                dest.write_bytes(b"cut")
                return dest

            with patch("highlight.shorts.cut_normalized", side_effect=_cut) as cut, patch(
                "highlight.shorts._story_clip_ok", return_value=False
            ), patch("highlight.shorts.is_valid_video", return_value=True), patch(
                "highlight.shorts._parent_story_clip", return_value=parent
            ), patch(
                "highlight.shorts._parent_story_file", return_value=parent_src
            ), patch(
                "highlight.shorts._download_clip"
            ) as download:
                out = _prepare_landscape_clips(
                    short_dir,
                    plan,
                    highlight=meta,
                    work=root,
                    url="https://example.invalid",
                    quality=240,
                    clip_paths=None,
                    on_progress=None,
                )
        cut.assert_called_once()
        download.assert_not_called()
        kwargs = cut.call_args.kwargs
        self.assertAlmostEqual(kwargs["ss"], 10.0, places=2)
        self.assertAlmostEqual(kwargs["duration"], 35.6, places=2)
        self.assertEqual(kwargs["height"], 240)
        self.assertTrue(out)

    def test_shorts_binds_editor_cutters(self) -> None:
        import highlight.shorts as shorts
        from highlight.editor import cut_normalized, prepare_clips

        self.assertIs(shorts.cut_normalized, cut_normalized)
        self.assertIs(shorts.prepare_clips, prepare_clips)
        self.assertIn("cut_normalized", shorts._prepare_landscape_clips.__code__.co_names)
        self.assertIn("prepare_clips", shorts._download_clip.__code__.co_names)

    def test_download_clip_uses_prepare_clips(self) -> None:
        from highlight.shorts import _download_clip

        clip = HighlightClip(start=66.6, end=90.0, kind="story", score=1.0, hook="x")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dest = root / "shorts_draft" / "2" / "clips" / "story_001.mp4"
            dest.parent.mkdir(parents=True)
            cut = root / "cut.mp4"
            cut.write_bytes(b"ok")

            def _prepare(url, clips, work, **kwargs):
                self.assertEqual(url, "https://example.invalid")
                self.assertEqual(clips, [clip])
                self.assertEqual(kwargs["height"], 240)
                return [cut]

            with patch("highlight.shorts.prepare_clips", side_effect=_prepare) as prep, patch(
                "highlight.shorts.is_valid_video", return_value=True
            ), patch("highlight.shorts.pick_source_cache", return_value=None), patch(
                "highlight.shorts.source_meets_height", return_value=False
            ):
                out = _download_clip(
                    "https://example.invalid",
                    clip,
                    dest,
                    work=root,
                    quality=240,
                )
            prep.assert_called_once()
            self.assertEqual(out, dest)
            self.assertEqual(dest.read_bytes(), b"ok")

    def test_story_raw_span_keeps_extend_room(self) -> None:
        from highlight.config import SHORT_MAX_SEC, SHORT_RAW_PAD_SEC
        from highlight.shorts import _story_raw_span

        piece = HighlightClip(start=100.0, end=132.0, kind="story", score=1.0, hook="x")
        start, end = _story_raw_span([piece])
        self.assertAlmostEqual(start, 100.0 - SHORT_RAW_PAD_SEC, places=2)
        self.assertGreaterEqual(end, 100.0 + SHORT_MAX_SEC + SHORT_RAW_PAD_SEC - 0.05)

    def test_clamp_short_pieces_duration_caps_at_59s(self) -> None:
        from highlight.config import SHORT_MAX_SEC
        from highlight.shorts import clamp_short_pieces_duration

        pieces = [_clip(0, 40, "story"), _clip(50, 80, "story")]
        out = clamp_short_pieces_duration(pieces)
        total = sum(p.duration for p in out)
        self.assertLessEqual(total, SHORT_MAX_SEC + 0.05)
        self.assertGreaterEqual(total, SHORT_MAX_SEC - 0.2)
        self.assertAlmostEqual(out[0].duration, 40.0)
        self.assertAlmostEqual(out[-1].duration, SHORT_MAX_SEC - 40.0, places=2)

    def test_generate_short_candidates_reuses_file_when_not_fresh(self) -> None:
        from highlight.models import HighlightMeta
        from highlight.shorts import SHORT_CANDIDATES_FILE, generate_short_candidates

        plan = ShortPlan(
            title="уже выбран",
            description="",
            cover_lines=[],
            hooks=[],
            rank=1,
        )
        highlight = HighlightMeta(
            mode="mix",
            title="x",
            title_alt=[],
            cover_lines=[],
            description="",
            tags=[],
            thumbnail_start=0.0,
            clips=[],
        )
        with tempfile.TemporaryDirectory() as temp:
            hl = Path(temp)
            (hl / SHORT_CANDIDATES_FILE).write_text(
                json.dumps({"candidates": [plan.to_dict()]}),
                encoding="utf-8",
            )
            with patch("highlight.shorts.pick_short_candidates") as pick:
                out = generate_short_candidates(
                    hl,
                    highlight=highlight,
                    utterances=[],
                    fresh=False,
                )
            pick.assert_not_called()
            self.assertEqual(len(out), 1)
            self.assertEqual(out[0].title, "уже выбран")

    def test_ensure_story_raw_downloads_once_then_recuts(self) -> None:
        from highlight.shorts import _ensure_story_raw

        wide = HighlightClip(start=100.0, end=140.0, kind="story", score=1.0, hook="x")
        slim = HighlightClip(start=108.0, end=128.0, kind="story", score=1.0, hook="x")
        grown = HighlightClip(start=90.0, end=200.0, kind="story", score=1.0, hook="x")
        hits: list[tuple[float, float]] = []

        def _dl(_url, dest, start, end, **_kwargs):
            hits.append((start, end))
            Path(dest).parent.mkdir(parents=True, exist_ok=True)
            Path(dest).write_bytes(b"raw")
            return dest

        def _valid(path, **_kwargs):
            p = Path(path)
            return p.is_file() and p.stat().st_size > 2

        with tempfile.TemporaryDirectory() as temp:
            short_dir = Path(temp)
            (short_dir / "clips").mkdir()
            with patch("highlight.shorts.download_section", side_effect=_dl), patch(
                "highlight.shorts.is_valid_video", side_effect=_valid
            ), patch("highlight.shorts.pick_source_cache", return_value=None), patch(
                "highlight.shorts.source_meets_height", return_value=False
            ):
                first, t0, t1 = _ensure_story_raw(
                    short_dir,
                    [wide],
                    url="https://example.invalid",
                    work=short_dir,
                    quality=240,
                    on_progress=None,
                )
                second, a, b = _ensure_story_raw(
                    short_dir,
                    [slim],
                    url="https://example.invalid",
                    work=short_dir,
                    quality=240,
                    on_progress=None,
                )
                self.assertEqual(first, second)
                self.assertEqual(len(hits), 1)
                self.assertEqual(t0, a)
                self.assertEqual(t1, b)
                _ensure_story_raw(
                    short_dir,
                    [grown],
                    url="https://example.invalid",
                    work=short_dir,
                    quality=240,
                    on_progress=None,
                )
        self.assertEqual(len(hits), 2)
        self.assertLess(hits[0][1], hits[1][1])

    def test_prepare_landscape_cuts_split_pieces_from_one_raw(self) -> None:
        from highlight.models import HighlightMeta
        from highlight.shorts import _prepare_landscape_clips

        a = HighlightClip(start=100.0, end=118.0, kind="story", score=1.0, hook="x")
        b = HighlightClip(start=122.0, end=140.0, kind="story", score=1.0, hook="x")
        meta = HighlightMeta(
            mode="mix",
            title="t",
            title_alt=[],
            cover_lines=[],
            description="",
            tags=[],
            thumbnail_start=0.0,
            clips=[],
            video_id="id",
        )
        plan = ShortPlan(
            title="t",
            description="",
            cover_lines=[],
            hooks=[],
            story=a,
            include_hooks=False,
            rank=1,
        )
        plan.story.edge_debug = {
            "story_pieces": [
                {"start": a.start, "end": a.end},
                {"start": b.start, "end": b.end},
            ]
        }

        def _dl(_url, dest, start, end, **_kwargs):
            Path(dest).write_bytes(b"raw")
            return dest

        def _cut(src, dest, **_kwargs):
            Path(dest).write_bytes(b"cut")
            return dest

        def _valid(path, **_kwargs):
            p = Path(path)
            return p.is_file() and p.stat().st_size > 2

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            short_dir = root / "short"
            (short_dir / "clips").mkdir(parents=True)
            with patch("highlight.shorts.download_section", side_effect=_dl) as dl, patch(
                "highlight.shorts.cut_normalized", side_effect=_cut
            ) as cut, patch("highlight.shorts.is_valid_video", side_effect=_valid), patch(
                "highlight.shorts._story_clip_ok", return_value=False
            ), patch("highlight.shorts.pick_source_cache", return_value=None), patch(
                "highlight.shorts.source_meets_height", return_value=False
            ), patch("highlight.shorts._download_clip") as hook_dl:
                out = _prepare_landscape_clips(
                    short_dir,
                    plan,
                    highlight=meta,
                    work=root,
                    url="https://example.invalid",
                    quality=240,
                    clip_paths=None,
                    on_progress=None,
                )
        dl.assert_called_once()
        self.assertEqual(cut.call_count, 2)
        hook_dl.assert_not_called()
        self.assertEqual(len(out), 2)


class SpeechTrimTests(unittest.TestCase):
    def test_split_clips_on_long_internal_silence(self) -> None:
        from highlight.config import SPLIT_KEEP_PAUSE_SEC, WORD_END_SLACK
        from highlight.speech_trim import Fragment, split_clips_on_silence

        clip = HighlightClip(
            start=0.0, end=20.0, kind="story", score=1.0, hook="дыра", reason="8s"
        )
        fragments = [
            Fragment(index=0, start=0.0, end=4.0, text="первая мысль"),
            Fragment(index=1, start=12.5, end=20.0, text="вторая мысль"),
        ]
        pieces = split_clips_on_silence([clip], fragments)
        self.assertEqual(len(pieces), 2)
        self.assertAlmostEqual(
            pieces[0].end, 4.0 + WORD_END_SLACK + SPLIT_KEEP_PAUSE_SEC, places=2
        )
        self.assertAlmostEqual(pieces[1].start, 12.5 - SPLIT_KEEP_PAUSE_SEC, places=2)
        self.assertEqual(pieces[0].start, 0.0)
        self.assertEqual(pieces[1].end, 20.0)
        self.assertNotEqual((pieces[0].edge_debug or {}).get("join"), "skip")
        self.assertEqual(pieces[1].edge_debug.get("join"), "skip")
        self.assertEqual(pieces[0].hook, clip.hook)
        self.assertEqual(pieces[1].reason, clip.reason)

    def test_four_second_gap_does_not_split(self) -> None:
        from highlight.speech_trim import Fragment, split_clips_on_silence

        clip = HighlightClip(
            start=0.0, end=16.0, kind="story", score=1.0, hook="пауза", reason="4s"
        )
        fragments = [
            Fragment(index=0, start=0.0, end=4.0, text="эээ"),
            Fragment(index=1, start=8.0, end=16.0, text="дальше"),
        ]
        pieces = split_clips_on_silence([clip], fragments)
        self.assertEqual(len(pieces), 1)
        self.assertEqual(pieces[0].start, 0.0)
        self.assertEqual(pieces[0].end, 16.0)

    def test_ten_second_gap_splits_inside_pause_not_word(self) -> None:
        from highlight.config import SPLIT_KEEP_PAUSE_SEC, WORD_END_SLACK
        from highlight.speech_trim import Fragment, split_clips_on_silence

        clip = HighlightClip(
            start=0.0, end=24.0, kind="story", score=1.0, hook="кола", reason="10s"
        )
        first = Fragment(index=0, start=0.0, end=4.0, text="до")
        second = Fragment(index=1, start=14.5, end=24.0, text="после")
        pieces = split_clips_on_silence([clip], [first, second])
        self.assertEqual(len(pieces), 2)
        cut_end = pieces[0].end
        cut_start = pieces[1].start
        self.assertAlmostEqual(
            cut_end, 4.0 + WORD_END_SLACK + SPLIT_KEEP_PAUSE_SEC, places=2
        )
        self.assertAlmostEqual(cut_start, 14.5 - SPLIT_KEEP_PAUSE_SEC, places=2)
        self.assertGreater(cut_end, first.end)
        self.assertLess(cut_end, second.start)
        self.assertGreater(cut_start, first.end)
        self.assertLess(cut_start, second.start)

    def test_short_gap_drops_tiny_lead_in(self) -> None:
        from highlight.config import SHORT_INTERNAL_SILENCE_SEC, SPLIT_KEEP_PAUSE_SEC
        from highlight.speech_trim import Fragment, split_clips_on_silence

        clip = HighlightClip(
            start=0.0, end=22.0, kind="story", score=1.0, hook="зелдаки", reason=""
        )
        fragments = [
            Fragment(index=0, start=0.0, end=2.0, text="со мной играют"),
            Fragment(index=1, start=7.0, end=22.0, text="ты как думаешь сколько зелдаков"),
        ]
        pieces = split_clips_on_silence(
            [clip], fragments, max_silence_sec=SHORT_INTERNAL_SILENCE_SEC
        )
        self.assertEqual(len(pieces), 1)
        self.assertGreaterEqual(pieces[0].start, 7.0 - SPLIT_KEEP_PAUSE_SEC - 0.05)
        self.assertLess(pieces[0].start, 7.0)
        self.assertEqual(pieces[0].end, 22.0)

    def test_stretched_word_does_not_block_draft6_vad_split(self) -> None:
        from highlight.config import SHORT_INTERNAL_SILENCE_SEC, SPLIT_KEEP_PAUSE_SEC
        from highlight.shorts import drop_skip_stubs
        from highlight.speech_trim import _split_on_vad

        clip = HighlightClip(
            start=7131.4,
            end=7160.97,
            kind="story",
            score=1.0,
            hook="тилтаник",
            reason="",
        )
        words = [
            {"start": 7131.40, "end": 7131.70, "text": "со"},
            {"start": 7131.70, "end": 7131.95, "text": "мной"},
            {"start": 7131.95, "end": 7132.14, "text": "играют"},
            {"start": 7132.14, "end": 7137.76, "text": "так"},
            {"start": 7137.80, "end": 7138.10, "text": "ты"},
            {"start": 7138.10, "end": 7138.40, "text": "как"},
            {"start": 7138.40, "end": 7160.50, "text": "думаешь сколько зелдаков"},
        ]
        vad = [(7131.4, 7132.4), (7137.6, 7160.5)]
        pieces = drop_skip_stubs(
            _split_on_vad(
                clip, words, vad, max_silence_sec=SHORT_INTERNAL_SILENCE_SEC
            )
        )
        self.assertEqual(len(pieces), 1)
        self.assertGreaterEqual(pieces[0].start, 7137.6 - SPLIT_KEEP_PAUSE_SEC - 0.05)
        self.assertLess(pieces[0].start, 7138.0)
        self.assertEqual(pieces[0].end, 7160.97)

    def test_short_end_pad_keeps_audio_tail_after_last_speech(self) -> None:
        from highlight.config import (
            SHORT_END_AUDIO_FADE_SEC,
            SHORT_END_PAD_SEC,
            SHORT_END_VIDEO_FADE_SEC,
        )
        from highlight.shorts import ensure_short_end_pad
        from highlight.speech_trim import clamp_fades_to_speech

        clip = HighlightClip(
            start=7136.4,
            end=7160.97,
            kind="story",
            score=1.0,
            hook="титаник",
            edge_debug={
                "speech_start": 7137.6,
                "speech_end": 7161.32,
                "fade_out": 0.04,
            },
        )
        clamp_fades_to_speech([clip])
        out = ensure_short_end_pad([clip])
        tail = SHORT_END_PAD_SEC + SHORT_END_AUDIO_FADE_SEC
        self.assertAlmostEqual(out[0].end, 7161.32 + tail, places=2)
        self.assertAlmostEqual(
            float(out[0].edge_debug["fade_out"]), SHORT_END_AUDIO_FADE_SEC, places=2
        )
        self.assertAlmostEqual(
            float(out[0].edge_debug["video_fade_out"]), SHORT_END_VIDEO_FADE_SEC, places=2
        )

    def test_snap_story_end_keeps_last_word_past_cue_bound(self) -> None:
        from highlight.speech_trim import snap_story_end_to_words

        clip = HighlightClip(
            start=7194.7,
            end=7234.03,
            kind="story",
            score=1.0,
            hook="замок",
            edge_debug={"speech_end": 7234.03},
        )
        words = [
            {"start": 7232.80, "end": 7233.20, "text": "это"},
            {"start": 7233.20, "end": 7234.48, "text": "убожество"},
            {"start": 7234.50, "end": 7234.90, "text": "конечно"},
        ]
        out = snap_story_end_to_words(clip, words)
        self.assertAlmostEqual(out.end, 7234.48, places=2)
        self.assertAlmostEqual(float(out.edge_debug["speech_end"]), 7234.48, places=2)

    def test_trim_story_to_topic_drops_isaac_lead_in(self) -> None:
        from highlight.speech_trim import Fragment, trim_story_to_topic

        cues = [
            Fragment(0, 7187.52, 7190.14, "подбирается"),
            Fragment(
                1,
                7190.60,
                7201.01,
                "тут же надо в центр встать до сучка я построил домик в майнкрафте надеюсь не",
            ),
            Fragment(
                2,
                7201.01,
                7209.13,
                "говно я помню знаешь хотел сделать запомнил 15 лет назад тогда хотел",
            ),
            Fragment(
                3,
                7209.13,
                7213.51,
                "сделать замок и знаете что сделал сделал просто каменную рюмку я сделал палку",
            ),
            Fragment(4, 7213.51, 7216.77, "такую мне казалось как я была идея сделать"),
            Fragment(
                5,
                7216.77,
                7234.03,
                "замок и диснейлендская рюмка на воде это убожество",
            ),
        ]
        clip = HighlightClip(
            start=7187.52,
            end=7235.03,
            kind="story",
            score=0.85,
            hook="замок",
        )
        words = [
            {"start": 7190.60, "end": 7191.10, "text": "тут"},
            {"start": 7191.10, "end": 7191.40, "text": "же"},
            {"start": 7191.40, "end": 7192.00, "text": "надо"},
            {"start": 7196.80, "end": 7197.20, "text": "я"},
            {"start": 7198.10, "end": 7198.70, "text": "построил"},
            {"start": 7198.70, "end": 7199.20, "text": "домик"},
            {"start": 7199.20, "end": 7200.40, "text": "майнкрафте"},
        ]
        topic = "Как стример строил замок в Майнкрафте 15 лет назад ЧТО ОН ПОСТРОИЛ В MINECRAFT?"
        out = trim_story_to_topic(clip, cues, topic, max_sec=59.0, words=words)
        self.assertGreaterEqual(out.start, 7196.5)
        self.assertLess(out.start, 7199.0)
        self.assertGreater(out.end, 7230.0)
        self.assertNotIn("подбирается", " ".join(f.text for f in cues if f.start >= out.start - 0.05))

    def test_trim_story_to_topic_keeps_magazine_punchline(self) -> None:
        from highlight.speech_trim import Fragment, trim_story_to_topic

        cues = [
            Fragment(
                0,
                8838.24,
                8899.74,
                "нормально подай мне карту нужно 99 голды у меня куда мне столько",
            ),
            Fragment(
                1,
                8899.74,
                8920.26,
                "еще в эту комнату заходить как будто нет такого в магазин я вспомнил меня кореш недавно мне рассказал",
            ),
            Fragment(
                2,
                8920.26,
                8927.76,
                "историю он короче играл с европейцами там с англичанами с американцами в игру",
            ),
            Fragment(3, 8927.76, 8934.60, "ему вот он стоян и говорил ай гоу ту мэгазин"),
            Fragment(
                4,
                8934.60,
                8940.84,
                "когда рассказал я угорал ваще жизнь типа вроде такая херня до полного",
            ),
        ]
        clip = HighlightClip(
            start=8838.24,
            end=8941.84,
            kind="story",
            score=0.85,
            hook="английский",
        )
        topic = (
            "Как друг общался с американцами: I go to magazine "
            "КАК ОН ОБЩАЛСЯ С АНГЛИЧАНАМИ? АНГЛИЙСКИЙ ЯЗЫК"
        )
        out = trim_story_to_topic(clip, cues, topic, max_sec=59.0)
        self.assertGreaterEqual(out.start, 8899.0)
        self.assertLess(out.start, 8922.0)
        self.assertGreaterEqual(out.end, 8940.0)
        self.assertLess(out.duration, 50.0)

    def test_trim_story_to_topic_finishes_cut_off_sentence(self) -> None:
        from highlight.speech_trim import Fragment, trim_story_to_topic

        cues = [
            Fragment(0, 1748.11, 1750.41, "Так"),
            Fragment(1, 1750.41, 1756.00, "Мужчин должен быть чуть более привлекательной обезьяной"),
            Fragment(2, 1756.00, 1762.42, "Это слишком высокий и недостижимый план"),
            Fragment(3, 1762.42, 1764.46, "Планку ты задрал, Велес, я тебе так скажу"),
            Fragment(4, 1764.46, 1767.14, "Это слишком высокая"),
            Fragment(5, 1767.14, 1771.26, "Я думаю, мужчин, которых хоть чуть"),
            Fragment(6, 1771.26, 1773.58, "Чуть привлекательные обезьяны"),
            Fragment(7, 1773.58, 1775.70, "Их, в принципе, не знаю, по пальцу одной руки"),
            Fragment(8, 1775.70, 1777.72, "Пересчитать можно на нашей планете"),
            Fragment(9, 1777.72, 1779.96, "Мне кажется, надо быть более"),
            Fragment(10, 1779.96, 1780.50, "Знаешь"),
            Fragment(11, 1780.50, 1786.37, "Более щедрым"),
            Fragment(12, 1786.37, 1787.37, "На такие вещи"),
            Fragment(13, 1787.37, 1789.77, "Инкоррекцию, кстати, тоже привет, я видел, он заходил"),
        ]
        clip = HighlightClip(
            start=1750.41,
            end=1771.26,
            kind="story",
            score=0.82,
            hook="красота",
        )
        topic = (
            "Философия мужской красоты от стримера "
            "КАКОЙ СТАНДАРТ КРАСОТЫ У МУЖЧИН?"
        )
        out = trim_story_to_topic(clip, cues, topic, max_sec=59.0)
        self.assertLess(out.start, 1753.0)
        self.assertGreaterEqual(out.end, 1786.0)
        self.assertLess(out.end, 1788.0)

    def test_drop_skip_stubs_removes_short_lead_keeps_two_beats(self) -> None:
        from highlight.shorts import drop_skip_stubs

        lead = HighlightClip(
            start=0.0, end=4.0, kind="story", score=1.0, hook="lead", reason=""
        )
        topic = HighlightClip(
            start=9.0,
            end=30.0,
            kind="story",
            score=1.0,
            hook="topic",
            reason="",
            edge_debug={"join": "skip"},
        )
        out = drop_skip_stubs([lead, topic])
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].start, 9.0)
        self.assertNotEqual((out[0].edge_debug or {}).get("join"), "skip")

        a = HighlightClip(start=0.0, end=12.0, kind="story", score=1.0, hook="a")
        b = HighlightClip(
            start=16.0,
            end=31.0,
            kind="story",
            score=1.0,
            hook="b",
            edge_debug={"join": "skip"},
        )
        both = drop_skip_stubs([a, b])
        self.assertEqual(len(both), 2)
        self.assertEqual([c.hook for c in both], ["a", "b"])

    def test_word_snap_moves_edge_off_mid_word(self) -> None:
        from highlight.speech_trim import snap_clip_to_words

        clip = HighlightClip(
            start=3.2, end=10.4, kind="story", score=1.0, hook="слово", reason=""
        )
        words = [
            {"start": 3.0, "end": 3.8, "text": "начало"},
            {"start": 10.0, "end": 10.8, "text": "конец"},
        ]
        out = snap_clip_to_words(clip, words)
        self.assertAlmostEqual(out.start, 3.0, places=2)
        self.assertAlmostEqual(out.end, 10.8, places=2)

    def test_fill_after_shrink_is_chronological(self) -> None:
        from highlight.snap import fill_from_candidates

        kept = [
            HighlightClip(
                start=100.0, end=820.0, kind="story", score=1.0, hook="kept", reason="a"
            )
        ]
        candidates = [
            Candidate(
                start=2000.0,
                end=2120.0,
                score=0.99,
                kinds=["story"],
                reason="late",
                hook="late",
            ),
            Candidate(
                start=900.0,
                end=1020.0,
                score=0.2,
                kinds=["story"],
                reason="mid",
                hook="mid",
            ),
        ]
        utterances: list[Utterance] = []
        uid = 0
        for t0, t1 in ((100.0, 820.0), (900.0, 1020.0), (2000.0, 2120.0)):
            t = t0
            while t < t1:
                utterances.append(
                    Utterance(
                        id=uid,
                        start=t,
                        end=min(t + 8.0, t1),
                        text="фраза ок.",
                    )
                )
                uid += 1
                t += 12.0
        out = fill_from_candidates(
            kept,
            candidates,
            utterances,
            target_sec=850.0,
            max_sec=900.0,
            min_sec=800.0,
            stories=True,
            by_time=True,
        )
        hooks = [c.hook for c in out]
        self.assertEqual(hooks, ["kept", "mid"])
        starts = [c.start for c in out]
        self.assertEqual(starts, sorted(starts))

    def test_bookends_are_not_split_on_silence(self) -> None:
        from highlight.speech_trim import Fragment, split_clips_on_silence

        hook = HighlightClip(start=0.0, end=20.0, kind="hook", score=1.0, hook="хук")
        fragments = [
            Fragment(index=0, start=0.0, end=3.0, text="а"),
            Fragment(index=1, start=12.0, end=20.0, text="б"),
        ]
        out = split_clips_on_silence([hook], fragments)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].start, 0.0)
        self.assertEqual(out[0].end, 20.0)

    def test_pad_speech_edges_silence_vs_mid_gap(self) -> None:
        from highlight.config import EDGE_FADE_SEC, EDGE_SILENCE_SEC
        from highlight.speech_trim import Fragment, pad_speech_edges

        fragments = [
            Fragment(index=0, start=0.0, end=2.0, text="чужое"),
            Fragment(index=1, start=5.0, end=7.0, text="тема"),
            Fragment(index=2, start=10.0, end=12.0, text="дальше"),
        ]
        start, end, fade_in, fade_out, speech_start, speech_end = pad_speech_edges(
            5.0, 7.0, fragments
        )
        self.assertAlmostEqual(start, 5.0 - EDGE_SILENCE_SEC, places=2)
        self.assertAlmostEqual(end, 7.0 + EDGE_SILENCE_SEC, places=2)
        self.assertAlmostEqual(speech_start, 5.0, places=2)
        self.assertAlmostEqual(speech_end, 7.0, places=2)
        self.assertLessEqual(fade_in, EDGE_FADE_SEC)
        self.assertAlmostEqual(fade_in, min(EDGE_FADE_SEC, speech_start - start), places=2)
        self.assertAlmostEqual(fade_out, min(EDGE_FADE_SEC, end - speech_end), places=2)

        tight = [
            Fragment(index=0, start=0.0, end=2.0, text="привет"),
            Fragment(index=1, start=2.2, end=6.0, text="я этот шорт повязал слишком туго"),
            Fragment(index=2, start=6.3, end=9.0, text="поехали"),
        ]
        start, end, fade_in, fade_out, speech_start, speech_end = pad_speech_edges(
            2.2, 6.0, tight
        )
        self.assertAlmostEqual(start, (2.0 + 2.2) / 2.0, places=2)
        self.assertAlmostEqual(end, (6.0 + 6.3) / 2.0, places=2)
        self.assertLessEqual(fade_out, 0.2)
        self.assertAlmostEqual(fade_out, end - speech_end, places=2)
        self.assertAlmostEqual(fade_in, speech_start - start, places=2)

    def test_fade_stays_in_pad_after_cut_on_word(self) -> None:
        from highlight.speech_trim import clamp_fades_to_speech

        clip = HighlightClip(
            start=12.2,
            end=16.2,
            kind="story",
            score=1.0,
            hook="тема",
            edge_debug={"speech_start": 12.2, "speech_end": 16.0, "fade_in": 0.6, "fade_out": 0.6},
        )
        clamp_fades_to_speech([clip])
        self.assertAlmostEqual(clip.edge_debug["fade_in"], 0.04, places=2)
        self.assertAlmostEqual(clip.edge_debug["fade_out"], 0.2, places=2)

    def test_preferred_duration_has_trim_headroom(self) -> None:
        from highlight.config import MAX_DURATION_MIN, PREFERRED_DURATION_MIN

        self.assertEqual(PREFERRED_DURATION_MIN, 25)
        self.assertEqual(MAX_DURATION_MIN, 30)
        self.assertLess(PREFERRED_DURATION_MIN, MAX_DURATION_MIN)

    def test_fit_clip_budget_drops_past_max(self) -> None:
        from highlight.models import HighlightClip
        from highlight.snap import fit_clip_budget

        clips = [
            HighlightClip(start=0, end=10 * 60, kind="story", score=0.9, hook="a"),
            HighlightClip(start=800, end=800 + 12 * 60, kind="story", score=0.4, hook="b"),
            HighlightClip(start=2000, end=2000 + 10 * 60, kind="story", score=0.8, hook="c"),
        ]
        out = fit_clip_budget(
            clips, target_sec=25 * 60, max_sec=30 * 60, min_sec=20 * 60
        )
        self.assertLessEqual(sum(c.duration for c in out), 30 * 60 + 0.1)
        self.assertLessEqual(sum(c.duration for c in out), 25 * 60 * 1.04 + 1.0)
        self.assertGreaterEqual(sum(c.duration for c in out), 20 * 60)

    def test_short_three_cues_trim_around_topic(self) -> None:
        from highlight.speech_trim import Fragment, trim_short_plans

        story = HighlightClip(
            start=10.0,
            end=19.0,
            kind="story",
            score=1.0,
            hook="шорт туго",
            reason="сидеть тяжело",
        )
        plan = ShortPlan(
            title="шорт слишком туго",
            description="",
            cover_lines=[],
            hooks=[],
            story=story,
            cta="шорт туго сидеть тяжело",
            reason="конкретная фраза",
        )
        fragments = [
            Fragment(index=0, start=10.0, end=12.0, text="привет как дела"),
            Fragment(
                index=1,
                start=12.2,
                end=16.0,
                text="я этот шорт повязал слишком туго сидеть тяжело",
            ),
            Fragment(index=2, start=16.4, end=19.0, text="ну ладно поехали в катку"),
        ]
        with patch(
            "highlight.selector.pick_topic_cue_spans", return_value=[(1, 1)]
        ):
            out = trim_short_plans([plan], fragments)
        trimmed = out[0].story
        assert trimmed is not None
        self.assertGreater(trimmed.start, 11.5)
        self.assertLess(trimmed.end, 16.8)
        fade_in = float(trimmed.edge_debug.get("fade_in") or 0)
        self.assertLessEqual(fade_in, 0.2)
        self.assertLessEqual(fade_in, trimmed.edge_debug["speech_start"] - trimmed.start + 0.001)
        self.assertTrue(trimmed.edge_debug.get("topic_trim"))

    def test_highlight_drops_greeting_at_story_edge(self) -> None:
        from highlight.speech_trim import Fragment, trim_highlight_clips

        clip = HighlightClip(
            start=10.0,
            end=18.0,
            kind="story",
            score=1.0,
            hook="шорт туго",
            reason="тема про шорт",
        )
        fragments = [
            Fragment(index=0, start=10.0, end=12.0, text="всем привет"),
            Fragment(
                index=1,
                start=12.2,
                end=16.0,
                text="я этот шорт повязал слишком туго сидеть тяжело",
            ),
            Fragment(index=2, start=16.4, end=18.0, text="поехали"),
        ]
        with patch(
            "highlight.selector.pick_topic_cue_spans", return_value=[(1, 1)]
        ):
            out = trim_highlight_clips([clip], fragments)
        self.assertGreater(out[0].start, 11.5)
        fade_in = float(out[0].edge_debug.get("fade_in") or 0)
        self.assertLessEqual(fade_in, 0.2)

    def test_skip_join_has_no_scale_in(self) -> None:
        from highlight.editor import clip_join_style

        first = HighlightClip(start=0.0, end=5.0, kind="story", score=1.0, hook="а")
        second = HighlightClip(
            start=12.0,
            end=20.0,
            kind="story",
            score=1.0,
            hook="а",
            edge_debug={"join": "skip"},
        )
        self.assertEqual(clip_join_style(first, second), "skip")
        self.assertEqual(clip_join_style(second, None), "skip")
        hook = HighlightClip(start=0.0, end=2.0, kind="hook", score=1.0, hook="х")
        self.assertEqual(clip_join_style(hook, second), "hook")
        story = HighlightClip(start=0.0, end=5.0, kind="story", score=1.0, hook="б")
        self.assertEqual(clip_join_style(story, None), "snap")

    def test_topic_span_parser_reads_clip_ids(self) -> None:
        from highlight.selector import pick_topic_cue_spans

        windows = [
            {"topic": "a", "cues": [{"id": 0, "text": "x"}]},
            {"topic": "b", "cues": [{"id": 0, "text": "y"}]},
        ]
        with patch(
            "highlight.selector._gemini_json",
            return_value={"clips": [{"i": 0, "first": 2, "last": 5}, {"i": 1, "first": 0, "last": 0}]},
        ):
            spans = pick_topic_cue_spans(windows)
        self.assertEqual(spans, [(2, 5), (0, 0)])

    def test_tail_silence_pad_is_three_and_a_half(self) -> None:
        from highlight.config import TAIL_SILENCE_PAD

        self.assertEqual(TAIL_SILENCE_PAD, 3.5)

    def test_vad_snap_binds_next_utterance_min(self) -> None:
        import highlight.vad_snap as vad
        from highlight.config import NEXT_UTTERANCE_MIN

        self.assertEqual(vad.NEXT_UTTERANCE_MIN, NEXT_UTTERANCE_MIN)

    def test_local_whisper_splits_cola_silence_but_keeps_laugh(self) -> None:
        from highlight.speech_trim import split_clips_on_local_speech

        clip = HighlightClip(
            start=0.0, end=30.0, kind="story", score=1.0, hook="кола"
        )
        words = [
            {"start": 0.2, "end": 4.0, "text": "начало"},
            {"start": 20.5, "end": 28.0, "text": "продолжили"},
        ]
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
            wav = Path(handle.name)
            handle.write(b"RIFF")
        try:
            with patch(
                "highlight.asr_local.transcribe_window_words", return_value=words
            ), patch(
                "highlight.vad_snap.speech_segments", return_value=[]
            ):
                pieces = split_clips_on_local_speech([clip], wav, [])
            self.assertEqual(len(pieces), 2)
            self.assertEqual(pieces[1].edge_debug.get("join"), "skip")

            laugh = HighlightClip(
                start=0.0, end=30.0, kind="story", score=1.0, hook="смех"
            )
            with patch(
                "highlight.asr_local.transcribe_window_words", return_value=words
            ), patch(
                "highlight.vad_snap.speech_segments",
                return_value=[(4.2, 19.8)],
            ):
                kept = split_clips_on_local_speech([laugh], wav, [])
            self.assertEqual(len(kept), 1)
            self.assertEqual(kept[0].start, 0.0)
            self.assertEqual(kept[0].end, 30.0)

            veto = HighlightClip(
                start=0.0, end=30.0, kind="story", score=1.0, hook="слово в дырке"
            )
            with patch(
                "highlight.asr_local.transcribe_window_words",
                return_value=[
                    {"start": 0.2, "end": 4.0, "text": "начало"},
                    {"start": 10.0, "end": 11.0, "text": "слово"},
                    {"start": 20.5, "end": 28.0, "text": "продолжили"},
                ],
            ), patch(
                "highlight.vad_snap.speech_segments",
                return_value=[(0.2, 4.0), (20.4, 28.2)],
            ):
                blocked = split_clips_on_local_speech([veto], wav, [])
            self.assertEqual(len(blocked), 1)

            stretched = HighlightClip(
                start=0.0, end=22.0, kind="story", score=1.0, hook="так на паузе"
            )
            with patch(
                "highlight.asr_local.transcribe_window_words",
                return_value=[
                    {"start": 0.2, "end": 2.1, "text": "играют"},
                    {"start": 2.1, "end": 7.7, "text": "так"},
                    {"start": 7.7, "end": 20.0, "text": "думаешь сколько зелдаков"},
                ],
            ), patch(
                "highlight.vad_snap.speech_segments",
                return_value=[(0.2, 2.2), (7.6, 20.0)],
            ):
                from highlight.config import SHORT_INTERNAL_SILENCE_SEC, SPLIT_KEEP_PAUSE_SEC

                cut = split_clips_on_local_speech(
                    [stretched],
                    wav,
                    [],
                    max_silence_sec=SHORT_INTERNAL_SILENCE_SEC,
                )
            self.assertEqual(len(cut), 1)
            self.assertGreaterEqual(cut[0].start, 7.6 - SPLIT_KEEP_PAUSE_SEC - 0.05)
            self.assertLess(cut[0].start, 7.7)
        finally:
            wav.unlink(missing_ok=True)


class YoutubeTagsAndLocalesTests(unittest.TestCase):
    def test_topic_tags_fit_100_chars(self) -> None:
        from highlight.config import (
            YT_TOPIC_TAGS_MAX_CHARS,
            compose_youtube_tags,
            youtube_tags_char_count,
        )

        topic = [
            "Disco Elysium",
            "Принс Джериан",
            "вторая глава",
            "кортизол",
            "визуальная новелла",
            "детектив",
        ]
        fitted = compose_youtube_tags(topic=topic, standard=[])
        self.assertLessEqual(youtube_tags_char_count(fitted), YT_TOPIC_TAGS_MAX_CHARS)
        self.assertTrue(fitted)
        self.assertEqual(fitted[0], "Disco Elysium")

    def test_generic_topic_tags_are_dropped(self) -> None:
        from highlight.config import (
            DEFAULT_YT_TAGS,
            compose_youtube_tags,
            filter_topic_tags,
        )

        self.assertTrue(DEFAULT_YT_TAGS)
        kept = filter_topic_tags(
            ["Авито", "истории", "нарезка", "постирония", "хайлайты", "Бесконечное лето"]
        )
        self.assertEqual(kept, ["Авито", "Бесконечное лето"])
        merged = compose_youtube_tags(
            topic=["истории", "Авито", "нарезка"],
            standard=["Streamer"],
        )
        self.assertIn("Авито", merged)
        self.assertNotIn("истории", merged)
        self.assertNotIn("нарезка", merged)

    def test_compose_puts_game_and_topic_before_standard(self) -> None:
        from highlight.config import (
            YT_TAGS_MAX_CHARS,
            compose_youtube_tags,
            youtube_tags_char_count,
        )

        standard = ["Streamer", "dota2", "патч 7.38", "мета 7.38"] + [
            f"filler{i:02d}" for i in range(80)
        ]
        merged = compose_youtube_tags(
            game=["Prince Jerian", "The Life and Suffering of Prince Jerian"],
            topic=["вторая глава", "кортизол"],
            standard=standard,
        )
        self.assertEqual(merged[0], "Prince Jerian")
        self.assertIn("вторая глава", merged)
        self.assertLessEqual(youtube_tags_char_count(merged), YT_TAGS_MAX_CHARS)
        self.assertLess(len(merged), 2 + 2 + len(standard))

    def test_youtube_tag_budget_counts_quotes_for_spaces(self) -> None:
        from highlight.config import (
            DEFAULT_YT_TAGS,
            YT_TAGS_MAX_CHARS,
            compose_youtube_tags,
            fit_youtube_tags,
            youtube_tag_cost,
            youtube_tags_char_count,
        )

        self.assertEqual(youtube_tag_cost("Foo-Baz"), 7)
        self.assertEqual(youtube_tag_cost("Foo Baz"), 9)
        self.assertEqual(youtube_tags_char_count(["Foo Baz"]), 9)
        long_game = "The Binding of Isaac: Repentance+"
        self.assertGreater(len(long_game), 30)
        fitted = fit_youtube_tags([long_game, "Isaac", "Streamer"])
        self.assertNotIn(long_game, fitted)
        self.assertIn("Isaac", fitted)
        merged = compose_youtube_tags(
            game=[long_game, long_game],
            topic=["Disco Elysium", "Dota 2", "Minecraft", "Baldur's Gate 3"],
            standard=list(DEFAULT_YT_TAGS),
        )
        self.assertLessEqual(youtube_tags_char_count(merged), YT_TAGS_MAX_CHARS)
        self.assertIn("Disco Elysium", merged)

    def test_plan_highlight_prune_keeps_newest(self) -> None:
        from highlight.yt_upload import plan_highlight_prune

        videos = [
            {"id": "old1", "title": "a", "published": "2026-01-01T00:00:00Z"},
            {"id": "new1", "title": "b", "published": "2026-08-01T00:00:00Z"},
            {"id": "mid1", "title": "c", "published": "2026-04-01T00:00:00Z"},
        ]
        plan = plan_highlight_prune(videos, keep=2)
        self.assertEqual([row["id"] for row in plan["keep_videos"]], ["new1", "mid1"])
        self.assertEqual([row["id"] for row in plan["delete_videos"]], ["old1"])
        empty = plan_highlight_prune(videos, keep=10)
        self.assertEqual(empty["delete_videos"], [])
        self.assertEqual(empty["total"], 3)

    def test_auto_dub_locales_are_fifteen(self) -> None:
        from highlight.yt_localize import AUTO_DUB_LOCALES

        codes = [c for c, _ in AUTO_DUB_LOCALES]
        self.assertEqual(len(AUTO_DUB_LOCALES), 15)
        self.assertEqual(len(set(codes)), 15)
        self.assertIn("en", codes)
        self.assertIn("uk", codes)
        self.assertNotIn("sw", codes)
        self.assertNotIn("ml", codes)

    def test_localize_models_skip_thinking_flash(self) -> None:
        from highlight.yt_localize import _localize_models

        first = _localize_models()[0]
        self.assertNotIn("3.6", first)
        self.assertNotIn("3.5", first)
        self.assertIn("flash", first)

    def test_translate_packaging_uses_one_gemini_call(self) -> None:
        from highlight.yt_localize import AUTO_DUB_LOCALES, translate_packaging

        locs = {
            code: {
                "title": f"{code} title",
                "prose": f"{code} prose",
                "chapter_titles": [],
                "stream_labels": [],
                "timecodes_header": "Timestamps:",
                "on_stream_header": "On stream:",
            }
            for code, _ in AUTO_DUB_LOCALES
        }
        with patch("highlight.yt_localize._gemini_json", return_value={"localizations": locs}) as mock:
            out = translate_packaging("заголовок", "описание", prose="описание")
        self.assertEqual(mock.call_count, 1)
        self.assertEqual(len(out), 15)
        self.assertEqual(out["en"]["title"], "en title")

    def test_stream_dir_from_short_rank(self) -> None:
        from highlight.config import stream_dir_from_title

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "abc123"
            hl = root / "highlight"
            rank2 = hl / "shorts" / "2"
            rank2.mkdir(parents=True)
            title = rank2 / "title.txt"
            title.write_text("t", encoding="utf-8")
            (hl / "highlight.json").write_text("{}", encoding="utf-8")
            # resolve(): на Windows CI temp бывает в 8.3-форме (RUNNER~1).
            self.assertEqual(stream_dir_from_title(title), root.resolve())

    def test_category_from_ydl_gaming(self) -> None:
        from highlight.youtube import category_from_ydl

        cid, name = category_from_ydl({"categories": ["Gaming"]})
        self.assertEqual(cid, "20")
        self.assertEqual(name, "Gaming")
        cid, name = category_from_ydl({"categories": ["Entertainment"]})
        self.assertEqual(cid, "24")
        self.assertEqual(name, "Entertainment")
        cid, _ = category_from_ydl({})
        self.assertEqual(cid, "20")

    def test_snippet_language_is_russian(self) -> None:
        from highlight.config import youtube_snippet_language

        fields = youtube_snippet_language()
        self.assertEqual(fields["defaultLanguage"], "ru")
        self.assertEqual(fields["defaultAudioLanguage"], "ru")

    def test_upload_date_from_ydl_uses_moscow_day(self) -> None:
        from datetime import datetime
        from zoneinfo import ZoneInfo

        from highlight.youtube import upload_date_from_ydl

        ts = int(
            datetime(2026, 8, 28, 23, 30, tzinfo=ZoneInfo("Europe/Moscow")).timestamp()
        )
        self.assertEqual(upload_date_from_ydl({"timestamp": ts}), "20260828")
        self.assertEqual(upload_date_from_ydl({"upload_date": "20260815"}), "20260815")

    def test_resolve_upload_tags_uses_file_only(self) -> None:
        from highlight.config import resolve_upload_category, resolve_upload_tags

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "sid"
            hl = root / "highlight"
            hl.mkdir(parents=True)
            (root / "meta.json").write_text(
                json.dumps(
                    {
                        "category_id": "20",
                        "game": "Disco Elysium",
                        "game_en": "Disco Elysium",
                    }
                ),
                encoding="utf-8",
            )
            (hl / "highlight.json").write_text(
                json.dumps({"tags": ["Ким Кицураги", "прекогниция"]}),
                encoding="utf-8",
            )
            title = hl / "title.txt"
            title.write_text("хайлайт\n", encoding="utf-8")
            tags = resolve_upload_tags(title, standard=["Streamer", "twitch"])
            self.assertEqual(tags, ["Streamer", "twitch"])
            self.assertNotIn("Disco Elysium", tags)
            self.assertNotIn("Ким Кицураги", tags)
            self.assertEqual(resolve_upload_category(title), "20")

    def test_delete_project_removes_folder(self) -> None:
        from highlight.ui.projects import delete_project, project_dir

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            work = project_dir(root, "AbCdEfGhIjk")
            (work / "highlight" / "shorts_draft" / "1").mkdir(parents=True)
            (work / "source.mp4").write_bytes(b"src")
            (work / "highlight" / "highlight.mp4").write_bytes(b"hl")
            (work / "highlight" / "shorts_draft" / "1" / "short.mp4").write_bytes(b"s")
            delete_project(root, "AbCdEfGhIjk")
            self.assertFalse(work.exists())
            with self.assertRaises(FileNotFoundError):
                delete_project(root, "AbCdEfGhIjk")
            with self.assertRaises(ValueError):
                delete_project(root, "..")

    def test_short_plan_roundtrip_tags(self) -> None:
        plan = ShortPlan(
            title="момент",
            description="",
            cover_lines=[],
            hooks=[],
            tags=["вторая глава", "Prince Jerian"],
        )
        restored = ShortPlan.from_dict(plan.to_dict())
        self.assertEqual(restored.tags, ["вторая глава", "Prince Jerian"])

    def test_plan_from_locked_draft_keeps_cut_and_uses_crop(self) -> None:
        from highlight.shorts import SHORT_DRAFT_DIR, plan_from_locked_draft

        draft = ShortPlan(
            title="момент",
            description="",
            cover_lines=[],
            hooks=[],
            story=HighlightClip(
                start=12.5,
                end=48.0,
                kind="story",
                score=1.0,
                hook="x",
                edge_debug={
                    "silence_split": True,
                    "script_verify": True,
                    "story_pieces": [
                        {"start": 12.5, "end": 30.0},
                        {"start": 32.0, "end": 48.0},
                    ],
                },
            ),
            rank=3,
        )
        candidate = ShortPlan(
            title="момент",
            description="",
            cover_lines=[],
            hooks=[],
            story=_clip(10.0, 70.0, "story"),
            rank=3,
            game_crop_norm=[0.1, 0.2, 0.9, 0.95],
        )
        with tempfile.TemporaryDirectory() as temp:
            hl = Path(temp)
            dest = hl / SHORT_DRAFT_DIR / "3"
            dest.mkdir(parents=True)
            (dest / "short.json").write_text(
                json.dumps(draft.to_dict()), encoding="utf-8"
            )
            out = plan_from_locked_draft(hl, candidate)
        self.assertAlmostEqual(out.story.start, 12.5)
        self.assertAlmostEqual(out.story.end, 48.0)
        self.assertEqual(out.game_crop_norm, [0.1, 0.2, 0.9, 0.95])
        self.assertEqual(
            (out.story.edge_debug or {}).get("story_pieces")[1]["end"],
            48.0,
        )

    def test_plan_from_locked_draft_allows_renamed_title(self) -> None:
        from highlight.shorts import SHORT_DRAFT_DIR, plan_from_locked_draft

        draft = ShortPlan(
            title="старый момент",
            description="",
            cover_lines=[],
            hooks=[],
            story=_clip(12.0, 40.0, "story"),
            rank=2,
        )
        candidate = ShortPlan(
            title="новый момент",
            description="",
            cover_lines=[],
            hooks=[],
            story=_clip(12.0, 40.0, "story"),
            rank=2,
        )
        with tempfile.TemporaryDirectory() as temp:
            hl = Path(temp)
            dest = hl / SHORT_DRAFT_DIR / "2"
            dest.mkdir(parents=True)
            (dest / "short.json").write_text(
                json.dumps(draft.to_dict()), encoding="utf-8"
            )
            out = plan_from_locked_draft(hl, candidate)
        # Переименование — не «другой момент»: свежий текст подхватывается.
        self.assertEqual(out.title, "новый момент")
        self.assertEqual((out.story.start, out.story.end), (12.0, 40.0))

    def test_plan_from_locked_draft_rejects_other_moment(self) -> None:
        from highlight.shorts import SHORT_DRAFT_DIR, plan_from_locked_draft

        draft = ShortPlan(
            title="момент",
            description="",
            cover_lines=[],
            hooks=[],
            story=_clip(12.0, 40.0, "story"),
            rank=2,
        )
        candidate = ShortPlan(
            title="момент",
            description="",
            cover_lines=[],
            hooks=[],
            story=_clip(500.0, 560.0, "story"),
            rank=2,
        )
        with tempfile.TemporaryDirectory() as temp:
            hl = Path(temp)
            dest = hl / SHORT_DRAFT_DIR / "2"
            dest.mkdir(parents=True)
            (dest / "short.json").write_text(
                json.dumps(draft.to_dict()), encoding="utf-8"
            )
            with self.assertRaisesRegex(RuntimeError, "другого момента"):
                plan_from_locked_draft(hl, candidate)

    def test_build_one_short_keep_cuts_skips_gemini_and_whisper(self) -> None:
        from highlight.models import HighlightMeta
        from highlight.shorts import _build_one_short

        story = _clip(12.5, 48.0, "story")
        plan = ShortPlan(
            title="момент",
            description="",
            cover_lines=[],
            hooks=[],
            story=story,
            rank=1,
        )
        meta = HighlightMeta(
            mode="mix",
            title="x",
            title_alt=[],
            cover_lines=[],
            description="",
            tags=[],
            thumbnail_start=0.0,
            clips=[story],
        )
        with tempfile.TemporaryDirectory() as temp:
            hl = Path(temp)
            dest = hl / "short"
            with patch("highlight.shorts.refine_short_plans") as refine, patch(
                "highlight.shorts.trim_story_to_topic"
            ) as trim, patch("highlight.shorts.split_clips_on_local_speech") as split, patch(
                "highlight.shorts.verify_short_story"
            ) as verify:
                out = _build_one_short(
                    dest,
                    plan,
                    highlight_dir=hl,
                    highlight=meta,
                    work=hl,
                    url="https://youtu.be/x",
                    quality=1080,
                    skip_download=True,
                    no_cover=True,
                    clip_paths=None,
                    utterances=[],
                    yt_id="",
                    on_progress=None,
                    keep_cuts=True,
                    no_captions=True,
                )
            refine.assert_not_called()
            trim.assert_not_called()
            split.assert_not_called()
            verify.assert_not_called()
            self.assertEqual(out, dest / "title.txt")
            saved = json.loads((dest / "short.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(saved["story"]["start"], 12.5)
            self.assertAlmostEqual(saved["story"]["end"], 48.0)

    def test_build_shorts_selected_ranks_locks_draft_cuts(self) -> None:
        from highlight.shorts import SHORT_CANDIDATES_FILE, SHORT_DRAFT_DIR, build_shorts

        draft = ShortPlan(
            title="момент",
            description="",
            cover_lines=[],
            hooks=[],
            story=_clip(22.0, 55.0, "story"),
            rank=3,
        )
        candidate = ShortPlan(
            title="момент",
            description="",
            cover_lines=[],
            hooks=[],
            story=_clip(10.0, 70.0, "story"),
            rank=3,
            game_crop_norm=[0.2, 0.3, 0.8, 0.9],
        )
        captured: dict[str, object] = {}

        def _fake_build(short_dir, plan, **kwargs):
            captured["keep_cuts"] = kwargs.get("keep_cuts")
            captured["start"] = plan.story.start if plan.story else None
            captured["crop"] = list(plan.game_crop_norm)
            return short_dir / "short.mp4"

        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            hl = work / "highlight"
            hl.mkdir()
            (hl / SHORT_CANDIDATES_FILE).write_text(
                json.dumps({"candidates": [candidate.to_dict()]}),
                encoding="utf-8",
            )
            dest = hl / SHORT_DRAFT_DIR / "3"
            dest.mkdir(parents=True)
            (dest / "short.json").write_text(
                json.dumps(draft.to_dict()), encoding="utf-8"
            )
            with patch(
                "highlight.shorts.load_manual_webcam_box", return_value=(0, 0, 10, 10)
            ), patch("highlight.shorts._build_one_short", side_effect=_fake_build), patch(
                "highlight.shorts._trim_plans_with_cues"
            ) as trim, patch("highlight.asr_local.warmup_word_model") as warmup:
                build_shorts(hl, work=work, selected_ranks=[3], on_progress=None)
        self.assertTrue(captured.get("keep_cuts"))
        self.assertAlmostEqual(captured.get("start"), 22.0)
        self.assertEqual(captured.get("crop"), [0.2, 0.3, 0.8, 0.9])
        trim.assert_not_called()
        warmup.assert_not_called()


if __name__ == "__main__":
    unittest.main()
