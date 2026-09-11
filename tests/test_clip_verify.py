from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from highlight.clip_verify import (
    apply_edge_action,
    ensure_clip_script,
    parse_action,
    verify_clip,
    verify_highlight_clips,
    words_to_text,
)
from highlight.models import HighlightClip, Utterance
from highlight.speech_trim import Fragment


def _clip(**kwargs) -> HighlightClip:
    data = dict(
        start=10.0,
        end=20.0,
        kind="story",
        score=1.0,
        hook="корова",
        script="я рассказываю про корову и он её купил",
    )
    data.update(kwargs)
    return HighlightClip(**data)


def _fragments() -> list[Fragment]:
    return [
        Fragment(0, 4.0, 10.0, "привет заходил"),
        Fragment(1, 10.0, 16.0, "я рассказываю про корову"),
        Fragment(2, 16.0, 22.0, "и тогда он купил"),
        Fragment(3, 22.0, 40.0, "следующая тема чат"),
    ]


def _utterances() -> list[Utterance]:
    return [
        Utterance(id=1, start=10.0, end=16.0, text="я рассказываю про корову"),
        Utterance(id=2, start=16.0, end=22.0, text="и тогда он купил"),
    ]


class ClipVerifyTests(unittest.TestCase):
    def test_parse_action_unknown_is_ok(self) -> None:
        action, why = parse_action({"action": "nope", "why": "x"})
        self.assertEqual(action, "ok")
        self.assertEqual(why, "x")

    def test_words_to_text(self) -> None:
        self.assertEqual(
            words_to_text([{"text": "привет"}, {"text": " мир "}]),
            "привет мир",
        )

    def test_trim_start_drops_first_cue(self) -> None:
        clip = apply_edge_action(_clip(), "trim_start", _fragments(), min_sec=2.4)
        self.assertAlmostEqual(clip.start, 16.0, places=2)
        self.assertAlmostEqual(clip.end, 20.0, places=2)

    def test_trim_end_drops_last_cue(self) -> None:
        clip = apply_edge_action(
            _clip(end=22.0), "trim_end", _fragments(), min_sec=2.4
        )
        self.assertAlmostEqual(clip.start, 10.0, places=2)
        self.assertAlmostEqual(clip.end, 16.0, places=2)

    def test_missing_script_filled_from_utterances(self) -> None:
        clip = ensure_clip_script(
            _clip(script=""),
            _utterances(),
            gemini_json=lambda *_a, **_k: {},
        )
        self.assertIn("корову", clip.script)

    def test_verify_skips_without_wav(self) -> None:
        out = verify_clip(_clip(), None, _fragments(), _utterances())
        self.assertIsNotNone(out)
        assert out is not None
        debug = (out.edge_debug or {}).get("script_verify") or {}
        self.assertEqual(debug.get("action"), "skipped")

    def test_extend_end_takes_next_cue(self) -> None:
        clip = apply_edge_action(_clip(), "extend_end", _fragments(), max_sec=59.0)
        self.assertGreater(clip.end, 20.0)
        self.assertAlmostEqual(clip.end, 22.0, places=2)

    def test_extend_end_after_cue_takes_following_topic(self) -> None:
        clip = apply_edge_action(
            _clip(end=22.0), "extend_end", _fragments(), max_sec=59.0
        )
        self.assertAlmostEqual(clip.end, 40.0, places=2)

    def test_extend_start_completes_overlapping_cue(self) -> None:
        clip = apply_edge_action(
            _clip(start=13.0), "extend_start", _fragments(), max_sec=59.0
        )
        self.assertAlmostEqual(clip.start, 10.0, places=2)

    def test_verify_extend_end_then_ok(self) -> None:
        rounds = {"n": 0}

        def transcribe(_wav, t0, t1):
            if t1 <= 20.5:
                return [{"start": 10.0, "end": 12.0, "text": "я рассказываю"}]
            return [
                {"start": 10.0, "end": 12.0, "text": "я рассказываю"},
                {"start": 16.0, "end": 21.0, "text": "он купил"},
            ]

        def gemini(prompt, **_kwargs):
            if "Сравни" in prompt:
                rounds["n"] += 1
                if rounds["n"] == 1:
                    return {"action": "extend_end", "why": "обрыв"}
                return {"action": "ok", "why": "целое"}
            return {"script": "я рассказываю про корову и он её купил"}

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
            wav = Path(handle.name)
            handle.write(b"xxxx")
        try:
            out = verify_clip(
                _clip(),
                wav,
                _fragments(),
                _utterances(),
                max_sec=59.0,
                min_sec=8.0,
                transcribe=transcribe,
                gemini_json=gemini,
            )
        finally:
            wav.unlink(missing_ok=True)
        self.assertIsNotNone(out)
        assert out is not None
        self.assertGreater(out.end, 20.0)
        self.assertTrue((out.edge_debug or {}).get("script_verify", {}).get("ok"))

    def test_verify_trim_start(self) -> None:
        rounds = {"n": 0}

        def transcribe(_wav, t0, t1):
            if t0 < 15:
                return [
                    {"start": 10.0, "end": 11.0, "text": "привет"},
                    {"start": 16.0, "end": 18.0, "text": "корова"},
                ]
            return [{"start": 16.0, "end": 18.0, "text": "корова"}]

        def gemini(prompt, **_kwargs):
            if "Сравни" in prompt:
                rounds["n"] += 1
                if rounds["n"] == 1:
                    return {"action": "trim_start", "why": "заход"}
                return {"action": "ok", "why": "чисто"}
            return {"script": "корова"}

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
            wav = Path(handle.name)
            handle.write(b"xxxx")
        try:
            out = verify_clip(
                _clip(),
                wav,
                _fragments(),
                _utterances(),
                max_sec=59.0,
                min_sec=2.4,
                transcribe=transcribe,
                gemini_json=gemini,
            )
        finally:
            wav.unlink(missing_ok=True)
        self.assertIsNotNone(out)
        assert out is not None
        self.assertAlmostEqual(out.start, 16.0, places=2)

    def test_verify_drop(self) -> None:
        def transcribe(_wav, t0, t1):
            return [{"start": 10.0, "end": 12.0, "text": "совсем другое"}]

        def gemini(prompt, **_kwargs):
            if "Сравни" in prompt:
                return {"action": "drop", "why": "не та история"}
            return {"script": "корова"}

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
            wav = Path(handle.name)
            handle.write(b"xxxx")
        try:
            out = verify_clip(
                _clip(),
                wav,
                _fragments(),
                _utterances(),
                transcribe=transcribe,
                gemini_json=gemini,
            )
        finally:
            wav.unlink(missing_ok=True)
        self.assertIsNone(out)

    def test_highlight_skips_hooks(self) -> None:
        hook = _clip(kind="hook", start=0.0, end=3.0, script="")
        story = _clip()

        def transcribe(_wav, t0, t1):
            return [{"start": 10.0, "end": 18.0, "text": "я рассказываю про корову и он её купил"}]

        def gemini(prompt, **_kwargs):
            if "Сравни" in prompt:
                return {"action": "ok", "why": "совпало"}
            return {"script": "я рассказываю про корову и он её купил"}

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
            wav = Path(handle.name)
            handle.write(b"xxxx")
        try:
            out = verify_highlight_clips(
                [hook, story],
                wav,
                _fragments(),
                _utterances(),
                transcribe=transcribe,
                gemini_json=gemini,
            )
        finally:
            wav.unlink(missing_ok=True)
        self.assertEqual(out[0].kind, "hook")
        self.assertNotIn("script_verify", out[0].edge_debug or {})
        self.assertIn("script_verify", out[1].edge_debug or {})


class WhisperWindowCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        import highlight.asr_local as asr

        asr._WORD_CACHE.clear()
        asr._WAV_MEM = None

    def tearDown(self) -> None:
        import highlight.asr_local as asr

        asr._WORD_CACHE.clear()
        asr._WAV_MEM = None

    def test_subset_window_reuses_cached_words(self) -> None:
        from unittest.mock import patch

        import highlight.asr_local as asr

        calls: list[tuple[float, float]] = []
        payload = [
            {"start": 10.0, "end": 11.0, "text": "привет"},
            {"start": 18.0, "end": 19.0, "text": "пока"},
        ]

        def infer(_model, _wav, t0, t1):
            calls.append((t0, t1))
            return [w for w in payload if w["end"] > t0 and w["start"] < t1]

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
            wav = Path(handle.name)
            handle.write(b"xxxx")
        try:
            with patch.object(asr, "_load_word_model", return_value=object()), patch.object(
                asr, "_infer_window_words", side_effect=infer
            ):
                first = asr.transcribe_window_words(wav, 10.0, 20.0)
                second = asr.transcribe_window_words(wav, 10.0, 19.0)
        finally:
            wav.unlink(missing_ok=True)
        self.assertEqual(len(calls), 1)
        self.assertEqual([w["text"] for w in first], ["привет", "пока"])
        self.assertEqual([w["text"] for w in second], ["привет", "пока"])

    def test_extend_infers_only_new_edge(self) -> None:
        from unittest.mock import patch

        import highlight.asr_local as asr

        calls: list[tuple[float, float]] = []

        def infer(_model, _wav, t0, t1):
            calls.append((round(t0, 2), round(t1, 2)))
            return [{"start": t0, "end": min(t1, t0 + 0.4), "text": f"{t0:.0f}"}]

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
            wav = Path(handle.name)
            handle.write(b"xxxx")
        try:
            with patch.object(asr, "_load_word_model", return_value=object()), patch.object(
                asr, "_infer_window_words", side_effect=infer
            ):
                asr.transcribe_window_words(wav, 10.0, 20.0)
                asr.transcribe_window_words(wav, 10.0, 25.0)
        finally:
            wav.unlink(missing_ok=True)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], (10.0, 20.0))
        self.assertGreaterEqual(calls[1][0], 18.0)
        self.assertLess(calls[1][1], 25.2)
        self.assertGreater(calls[1][1], 24.5)


class GigaamWindowTests(unittest.TestCase):
    def setUp(self) -> None:
        import highlight.asr_local as asr

        asr._WORD_CACHE.clear()
        asr._WAV_MEM = None

    def tearDown(self) -> None:
        import highlight.asr_local as asr

        asr._WORD_CACHE.clear()
        asr._WAV_MEM = None

    def test_gigaam_engine_skips_whisper(self) -> None:
        from unittest.mock import patch

        import highlight.asr_local as asr

        payload = [{"start": 1.0, "end": 1.3, "text": "ок"}]
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
            wav = Path(handle.name)
            handle.write(b"xxxx")
        try:
            with (
                patch.object(asr, "_load_word_model") as whisper,
                patch.object(asr, "_infer_window_words") as whisper_infer,
                patch.object(asr, "_infer_gigaam_window_words", return_value=payload),
                patch("highlight.asr_engines.cached_gigaam_model", return_value=object()),
            ):
                words = asr.transcribe_window_words(wav, 1.0, 2.0, engine="gigaam")
        finally:
            wav.unlink(missing_ok=True)
        self.assertEqual(words, payload)
        whisper.assert_not_called()
        whisper_infer.assert_not_called()

    def test_gigaam_result_offsets_words(self) -> None:
        import highlight.asr_local as asr

        word = type("W", (), {"text": "да", "start": 0.2, "end": 0.5})()
        raw = type("R", (), {"words": [word], "segments": None, "text": "да"})()
        out = asr._gigaam_result_to_words(raw, 10.0, 12.0)
        self.assertEqual(out, [{"start": 10.2, "end": 10.5, "text": "да"}])


if __name__ == "__main__":
    unittest.main()
