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
from highlight.selector import fit_short_cta, reduce_highlight
from highlight.shorts import _resolve_hook_text, _vertical_filter
from highlight.config import SHORT_CTA_MAX_CHARS, SHORT_CTA_MAX_WORDS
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


class SpeechTrimTests(unittest.TestCase):
    def test_split_clips_on_long_internal_silence(self) -> None:
        from highlight.config import SPLIT_KEEP_PAUSE_SEC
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
        self.assertAlmostEqual(pieces[0].end, 4.0 + SPLIT_KEEP_PAUSE_SEC, places=2)
        self.assertAlmostEqual(pieces[1].start, 12.5 - SPLIT_KEEP_PAUSE_SEC, places=2)
        self.assertEqual(pieces[0].start, 0.0)
        self.assertEqual(pieces[1].end, 20.0)
        self.assertNotEqual((pieces[0].edge_debug or {}).get("join"), "skip")
        self.assertEqual(pieces[1].edge_debug.get("join"), "skip")
        self.assertEqual(pieces[0].hook, clip.hook)
        self.assertEqual(pieces[1].reason, clip.reason)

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

        self.assertEqual(PREFERRED_DURATION_MIN, 29)
        self.assertEqual(MAX_DURATION_MIN, 32)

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
        finally:
            wav.unlink(missing_ok=True)


class YoutubeTagsAndLocalesTests(unittest.TestCase):
    def test_topic_tags_fit_100_chars(self) -> None:
        from highlight.config import YT_TOPIC_TAGS_MAX_CHARS, compose_youtube_tags, youtube_tags_char_count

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

    def test_compose_puts_game_and_topic_before_standard(self) -> None:
        from highlight.config import (
            YT_TAGS_MAX_CHARS,
            compose_youtube_tags,
            youtube_tags_char_count,
        )

        standard = ["Cake", "dota2", "патч 7.38", "мета 7.38"] + [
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

    def test_auto_dub_locales_are_fifteen(self) -> None:
        from highlight.yt_localize import AUTO_DUB_LOCALES

        codes = [c for c, _ in AUTO_DUB_LOCALES]
        self.assertEqual(len(AUTO_DUB_LOCALES), 15)
        self.assertEqual(len(set(codes)), 15)
        self.assertIn("en", codes)
        self.assertIn("uk", codes)
        self.assertNotIn("sw", codes)
        self.assertNotIn("ml", codes)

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
            self.assertEqual(stream_dir_from_title(title), root)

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

    def test_resolve_upload_tags_reads_meta_and_plan(self) -> None:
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
            tags = resolve_upload_tags(title, standard=["Cake", "twitch"])
            self.assertEqual(tags[0], "Disco Elysium")
            self.assertIn("Ким Кицураги", tags)
            self.assertIn("Cake", tags)
            self.assertEqual(resolve_upload_category(title), "20")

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


if __name__ == "__main__":
    unittest.main()
