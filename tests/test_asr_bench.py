from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from highlight.asr_engines import _load_gigaam, parse_engines, timed_transcribe
from highlight.config import parse_asr_engine


class ParseEnginesTests(unittest.TestCase):
    def test_default_whisper_and_gigaam(self) -> None:
        self.assertEqual(parse_engines(None), ["whisper", "gigaam"])
        self.assertEqual(parse_engines(""), ["whisper", "gigaam"])
        self.assertEqual(parse_engines("nope"), ["whisper", "gigaam"])

    def test_keeps_order_and_drops_unknown(self) -> None:
        self.assertEqual(parse_engines("gigaam, whisper, gigaam"), ["gigaam", "whisper"])
        self.assertEqual(parse_engines(["gigaam", "whisper"]), ["gigaam", "whisper"])
        self.assertEqual(parse_engines("qwen, whisper"), ["whisper"])


class ParseAsrEngineTests(unittest.TestCase):
    def test_aliases(self) -> None:
        self.assertEqual(parse_asr_engine(None), "whisper")
        self.assertEqual(parse_asr_engine("giga"), "gigaam")
        self.assertEqual(parse_asr_engine("v3_e2e_rnnt"), "gigaam")
        self.assertEqual(parse_asr_engine("faster-whisper"), "whisper")

    def test_rejects_unknown(self) -> None:
        with self.assertRaises(ValueError):
            parse_asr_engine("qwen")

    def test_scope_pins_engine(self) -> None:
        from highlight.config import asr_engine_scope, current_asr_engine

        self.assertEqual(current_asr_engine(), "whisper")
        with asr_engine_scope("gigaam"):
            self.assertEqual(current_asr_engine(), "gigaam")
        self.assertEqual(current_asr_engine(), "whisper")


class TimedTranscribeTests(unittest.TestCase):
    def test_failure_stays_in_column(self) -> None:
        with patch(
            "highlight.asr_engines.transcribe_text",
            side_effect=RuntimeError("нет пакета"),
        ):
            row = timed_transcribe("gigaam", Path("x.wav"), duration_sec=10.0)
        self.assertFalse(row["ok"])
        self.assertIn("нет пакета", row["error"])
        self.assertEqual(row["text"], "")
        self.assertEqual(row["id"], "gigaam")

    def test_success_text_and_rtf(self) -> None:
        with patch("highlight.asr_engines.transcribe_text", return_value="  привет  "):
            row = timed_transcribe("whisper", Path("x.wav"), duration_sec=10.0)
        self.assertTrue(row["ok"])
        self.assertEqual(row["text"], "привет")
        self.assertGreaterEqual(row["elapsed_sec"], 0.0)
        self.assertGreaterEqual(row["rtf"], 0.0)


class GigaamLoadTests(unittest.TestCase):
    def test_pypi_without_v3_falls_back_to_v2(self) -> None:
        class Pkg:
            loaded = ""

            @staticmethod
            def load_model(name: str, **_kwargs: object) -> str:
                if name in {"v3_e2e_rnnt", "e2e_rnnt"}:
                    raise ValueError("Model 'v3_e2e_rnnt' not found")
                Pkg.loaded = name
                return "model"

        with (
            patch("highlight.asr_engines._gigaam_ckpt_ready", return_value=False),
            patch("highlight.asr_engines._maybe_to_cuda", side_effect=lambda m: m),
            patch("highlight.asr_engines.pytorch_cuda_ok", return_value=False),
        ):
            model = _load_gigaam(Pkg, on_progress=None)
        self.assertEqual(model, "model")
        self.assertEqual(Pkg.loaded, "v2_rnnt")

    def test_cached_v3_does_not_try_v2(self) -> None:
        class Pkg:
            tried: list[str] = []

            @staticmethod
            def load_model(name: str, **_kwargs: object) -> str:
                Pkg.tried.append(name)
                return "v3-model"

        with (
            patch(
                "highlight.asr_engines._gigaam_ckpt_ready",
                side_effect=lambda name: name == "v3_e2e_rnnt",
            ),
            patch("highlight.asr_engines._maybe_to_cuda", side_effect=lambda m: m),
            patch("highlight.asr_engines.pytorch_cuda_ok", return_value=False),
        ):
            model = _load_gigaam(Pkg, on_progress=None)
        self.assertEqual(model, "v3-model")
        self.assertEqual(Pkg.tried, ["v3_e2e_rnnt"])

    def test_cuda_error_does_not_download_v2(self) -> None:
        class Pkg:
            @staticmethod
            def load_model(name: str, **_kwargs: object) -> str:
                raise RuntimeError("CUDA error: no kernel image is available for execution")

        with (
            patch("highlight.asr_engines._gigaam_ckpt_ready", return_value=False),
            patch("highlight.asr_engines.pytorch_cuda_ok", return_value=False),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                _load_gigaam(Pkg, on_progress=None)
        self.assertIn("CUDA", str(ctx.exception))


class EngineErrorTests(unittest.TestCase):
    def test_cuda_kernel_error_is_short(self) -> None:
        from highlight.asr_engines import _short_engine_error

        msg = _short_engine_error(
            RuntimeError("CUDA error: no kernel image is available for execution")
        )
        self.assertIn("PyTorch", msg)
        self.assertIn("cu128", msg)
        self.assertNotIn("stacktrace", msg.lower())
