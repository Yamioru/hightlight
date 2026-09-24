from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from highlight.config import OperationCancelled
from highlight.retry import (
    JOB_AUTO_RETRY_MAX,
    invalidate_stage_artifacts,
    is_hard_fatal,
    is_suspect,
    is_transient,
    job_retry_delay,
    retry_call,
    should_auto_retry_job,
)
from highlight.ui.jobs import JobRunner


class ClassifyTests(unittest.TestCase):
    def test_transient_timeout(self) -> None:
        self.assertTrue(is_transient(TimeoutError("timed out")))
        self.assertTrue(is_transient(ConnectionError("connection reset")))
        self.assertTrue(should_auto_retry_job(TimeoutError("x")))

    def test_suspect_logical_messages(self) -> None:
        for msg in (
            "Нейросеть не нашла интересных моментов стримера.",
            "Gemini не ответил: Expecting value: line 1 column 1 (char 0)",
            "Пустая расшифровка.",
            "После snap не осталось клипов в режиме mix.",
        ):
            with self.subTest(msg=msg):
                exc = RuntimeError(msg)
                self.assertTrue(is_suspect(exc), msg)
                self.assertTrue(should_auto_retry_job(exc), msg)
                self.assertFalse(is_hard_fatal(exc), msg)

    def test_hard_fatal_cancel_and_missing(self) -> None:
        self.assertTrue(is_hard_fatal(OperationCancelled("Остановлено пользователем")))
        self.assertTrue(is_hard_fatal(RuntimeError("Нет файла для загрузки: x.mp4")))
        self.assertTrue(is_hard_fatal(RuntimeError("invalid_grant: Token revoked")))
        self.assertFalse(should_auto_retry_job(OperationCancelled("stop")))

    def test_job_retry_delay_grows(self) -> None:
        delays = [job_retry_delay(i) for i in range(JOB_AUTO_RETRY_MAX)]
        self.assertGreaterEqual(delays[0], 30.0)
        self.assertGreaterEqual(delays[-1], delays[0])
        self.assertLessEqual(delays[-1], 900.0)


class RetryCallTests(unittest.TestCase):
    def test_succeeds_after_transient(self) -> None:
        calls = {"n": 0}

        def flaky() -> str:
            calls["n"] += 1
            if calls["n"] < 3:
                raise ConnectionError("connection reset")
            return "ok"

        with patch("highlight.retry.time.sleep", return_value=None):
            self.assertEqual(retry_call(flaky, attempts=5, base=0.01), "ok")
        self.assertEqual(calls["n"], 3)

    def test_stops_on_hard_fatal(self) -> None:
        def boom() -> None:
            raise OperationCancelled("Остановлено пользователем")

        with self.assertRaises(OperationCancelled):
            retry_call(boom, attempts=5, base=0.01)

    def test_stops_on_non_transient(self) -> None:
        def boom() -> None:
            raise RuntimeError("privacy: unlisted, private или public")

        with self.assertRaises(RuntimeError):
            retry_call(boom, attempts=5, base=0.01)


class InvalidateStageTests(unittest.TestCase):
    def test_drops_candidates_on_suspect(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            (work / "candidates.json").write_text("{}", encoding="utf-8")
            (work / "hooks.json").write_text("{}", encoding="utf-8")
            (work / "utterances.json").write_text("[]", encoding="utf-8")
            removed = invalidate_stage_artifacts(
                work, RuntimeError("не нашла интересных моментов")
            )
            self.assertIn("candidates.json", removed)
            self.assertFalse((work / "candidates.json").is_file())
            self.assertTrue((work / "utterances.json").is_file())


class JobAutoRetryTests(unittest.TestCase):
    def test_suspect_fail_then_ok(self) -> None:
        calls = {"n": 0}

        def work(log):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("Нейросеть не нашла интересных моментов стримера.")
            log("ok-run")
            return {"ok": True}

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
            runner = JobRunner(Path(temp))
            with patch("highlight.retry.job_retry_delay", return_value=0.05), patch.object(
                JobRunner, "_rebuild_run", return_value=None
            ):
                job = runner.submit(
                    "run",
                    "test2",
                    work,
                    params={"url": "https://youtu.be/P8AI1Z8ILw8", "from_cache": False},
                )
                deadline = time.time() + 10
                while job.status not in {"ok", "error", "cancelled"} and time.time() < deadline:
                    time.sleep(0.05)
            self.assertEqual(job.status, "ok", list(job.log))
            self.assertGreaterEqual(calls["n"], 2)
            self.assertTrue(job.params.get("from_cache"))
            self.assertGreaterEqual(int(job.params.get("_auto_retries") or 0), 1)

    def test_hard_fatal_no_retry(self) -> None:
        calls = {"n": 0}

        def work(log):
            calls["n"] += 1
            raise RuntimeError("Нет файла для загрузки: missing.mp4")

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
            runner = JobRunner(Path(temp))
            job = runner.submit("run", "fatal", work, params={"url": "https://youtu.be/x"})
            deadline = time.time() + 3
            while job.status not in {"ok", "error", "cancelled"} and time.time() < deadline:
                time.sleep(0.02)
            self.assertEqual(calls["n"], 1)
            self.assertEqual(job.status, "error")
            self.assertEqual(int(job.params.get("_auto_retries") or 0), 0)


class UploadSoftLocalizeTests(unittest.TestCase):
    def test_localize_failure_does_not_raise(self) -> None:
        from highlight import yt_upload

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            media = root / "h.mp4"
            media.write_bytes(b"0" * 100)
            title = root / "title.txt"
            title.write_text("Title\n\nDesc\n", encoding="utf-8")
            hl = root / "highlight"
            hl.mkdir()

            with patch.object(yt_upload, "upload_mp4", return_value="vid123"), patch.object(
                yt_upload, "add_to_highlights_playlist", return_value={}
            ), patch.object(yt_upload, "wait_until_processed", return_value="processed"), patch(
                "highlight.yt_localize.localize_video_from_title_file",
                side_effect=RuntimeError("Gemini не ответил: boom"),
            ), patch.object(yt_upload, "upload_thumbnail_retry"):
                notes: list[str] = []
                vid = yt_upload.upload_and_package(
                    media,
                    title,
                    is_highlight=True,
                    highlight_dir=hl,
                    package=True,
                    on_progress=notes.append,
                )
            self.assertEqual(vid, "vid123")
            self.assertTrue(any("переводы" in n for n in notes))
            self.assertTrue((hl / "youtube_id.txt").is_file())

    def test_existing_video_id_skips_upload(self) -> None:
        from highlight import yt_upload

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            media = root / "h.mp4"
            media.write_bytes(b"0" * 100)
            title = root / "title.txt"
            title.write_text("Title\n", encoding="utf-8")
            notes: list[str] = []
            with patch.object(yt_upload, "upload_mp4") as up, patch.object(
                yt_upload, "wait_until_processed", return_value="processed"
            ), patch(
                "highlight.yt_localize.localize_video_from_title_file"
            ), patch.object(yt_upload, "add_to_highlights_playlist"):
                vid = yt_upload.upload_and_package(
                    media,
                    title,
                    is_highlight=False,
                    package=False,
                    existing_video_id="already",
                    on_progress=notes.append,
                )
            self.assertEqual(vid, "already")
            up.assert_not_called()


if __name__ == "__main__":
    unittest.main()
