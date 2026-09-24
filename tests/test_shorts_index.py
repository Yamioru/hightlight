from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from highlight import shorts as sh
from highlight.chapters import format_title_file
from highlight.models import HighlightClip, ShortPlan
from highlight.ui.projects import _shorts_payload


def _clip(start: float = 10.0, end: float = 40.0) -> HighlightClip:
    return HighlightClip(start=start, end=end, kind="story", score=0.8, hook="х")


def _plan(rank: int, title: str = "t") -> ShortPlan:
    return ShortPlan(
        title=f"{title}{rank}",
        description="",
        cover_lines=[],
        hooks=[],
        story=_clip(),
        rank=rank,
    )


class ShortsIndexMergeTests(unittest.TestCase):
    def test_merge_keeps_previous_finals(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hl = Path(tmp)
            sh.write_shorts_index(hl, [_plan(1), _plan(2)])
            sh.write_shorts_index(hl, [_plan(4)], merge=True)
            rows = sh.load_shorts_index(hl)
        self.assertEqual([int(r["rank"]) for r in rows], [1, 2, 4])
        self.assertEqual(rows[2]["dir"], "shorts/4")

    def test_merge_replaces_same_rank(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hl = Path(tmp)
            sh.write_shorts_index(hl, [_plan(1, "old"), _plan(2)])
            sh.write_shorts_index(hl, [_plan(2, "new")], merge=True)
            rows = sh.load_shorts_index(hl)
        self.assertEqual([int(r["rank"]) for r in rows], [1, 2])
        self.assertEqual(rows[1]["title"], "new2")

    def test_selected_ranks_keep_candidate_rank(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hl = Path(tmp)
            built: list[tuple[Path, int]] = []

            def fake_build(dest, plan, **kwargs):
                dest.mkdir(parents=True, exist_ok=True)
                (dest / "short.mp4").write_bytes(b"x")
                built.append((dest, int(plan.rank)))
                return dest / "short.mp4"

            candidates = [_plan(3), _plan(7)]
            with (
                patch.object(sh, "load_short_candidates", return_value=candidates),
                patch.object(sh, "plan_from_locked_draft", side_effect=lambda _hl, c: c),
                patch.object(sh, "load_manual_webcam_box", return_value=(0, 0, 1, 1)),
                patch.object(sh, "resolve_highlight_yt_id", return_value=None),
                patch.object(sh, "_build_one_short", side_effect=fake_build),
            ):
                outs = sh.build_shorts(hl, work=hl.parent, selected_ranks=[3, 7])
            self.assertEqual(len(outs), 2)
            self.assertEqual([rank for _, rank in built], [3, 7])
            self.assertEqual(
                [dest.name for dest, _ in built], ["3", "7"]
            )
            rows = sh.load_shorts_index(hl)
            self.assertEqual([int(r["rank"]) for r in rows], [3, 7])


class ShortsPayloadDiskUnionTests(unittest.TestCase):
    def test_orphan_final_dirs_still_listed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hl = Path(tmp)
            # Index knows only rank 1; shorts/2 exists on disk from an older build.
            sh.write_shorts_index(hl, [_plan(1)])
            orphan = hl / "shorts" / "2"
            orphan.mkdir(parents=True)
            (orphan / "short.mp4").write_bytes(b"x")
            (orphan / "title.txt").write_text("orphan\n", encoding="utf-8")
            rows = _shorts_payload(hl, "vid")
        ranks = [int(r["rank"]) for r in rows]
        self.assertEqual(ranks, [1, 2])
        orphan_row = rows[1]
        self.assertTrue(orphan_row["has_short"])
        self.assertEqual(orphan_row["title"], "orphan")
        self.assertIn("shorts/2/short.mp4", orphan_row["src"])

    def test_index_row_without_file_not_duplicated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hl = Path(tmp)
            sh.write_shorts_index(hl, [_plan(1)])
            rows = _shorts_payload(hl, "vid")
        self.assertEqual(len(rows), 1)
        self.assertFalse(rows[0]["has_short"])


class ShortCandidateTextTests(unittest.TestCase):
    def _write_candidates(self, hl: Path, plans: list[ShortPlan]) -> None:
        sh.write_json(
            hl / sh.SHORT_CANDIDATES_FILE,
            {"candidates": [p.to_dict() for p in plans]},
        )

    def test_edit_title_updates_candidates_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hl = Path(tmp)
            self._write_candidates(hl, [_plan(1), _plan(2)])
            plan = sh.save_short_candidate_text(hl, 2, title="  НОВОЕ   НАЗВАНИЕ ")
            self.assertEqual(plan.title, "НОВОЕ НАЗВАНИЕ")
            loaded = {p.rank: p for p in sh.load_short_candidates(hl)}
            self.assertEqual(loaded[2].title, "НОВОЕ НАЗВАНИЕ")
            self.assertEqual(loaded[1].title, "t1")

    def _write_draft(self, hl: Path, plan: ShortPlan) -> Path:
        """Draft dir as _build_one_short leaves it (resolved cta, edge_debug).

        topic_trim_span — окно кандидата на момент тримма (10–40 у _clip);
        сам story при сборке мог расшириться за его пределы.
        """
        draft = hl / "shorts_draft" / str(plan.rank)
        draft.mkdir(parents=True)
        plan.cta = sh._resolve_hook_text(plan)
        plan.story.edge_debug = {
            "silence_split": True,
            "script_verify": True,
            "topic_trim_span": [10.0, 40.0],
        }
        sh.write_json(draft / "short.json", plan.to_dict())
        (draft / "short.mp4").write_bytes(b"x")
        return draft

    def test_edit_makes_draft_stale_but_keeps_preview(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hl = Path(tmp)
            self._write_candidates(hl, [_plan(3)])
            draft = self._write_draft(hl, _plan(3))
            with patch.object(sh, "is_valid_video", return_value=True):
                candidate = sh.load_short_candidates(hl)[0]
                self.assertTrue(sh._short_output_ready(draft, candidate))
                sh.save_short_candidate_text(hl, 3, cta="НОВАЯ ЗАВЯЗКА")
                candidate = sh.load_short_candidates(hl)[0]
                self.assertFalse(sh._short_output_ready(draft, candidate))
            # Файл на месте — превью не пропадает; в черновике старый текст.
            self.assertTrue((draft / "short.mp4").is_file())
            stale = sh.load_short_plan_file(draft / "short.json")
            self.assertIsNotNone(stale)
            self.assertEqual(stale.title, "t3")

    def test_edit_syncs_final_title_txt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hl = Path(tmp)
            self._write_candidates(hl, [_plan(2)])
            final = hl / "shorts" / "2"
            final.mkdir(parents=True)
            old = _plan(2)
            old.description = "описание #Shorts"
            sh.write_json(final / "short.json", old.to_dict())
            (final / "title.txt").write_text(
                format_title_file(old.title, [], old.description), encoding="utf-8"
            )
            sh.save_short_candidate_text(hl, 2, title="ПРАВКА", cta="ЗАВЯЗКА")
            synced = sh.load_short_plan_file(final / "short.json")
            self.assertIsNotNone(synced)
            self.assertEqual(synced.title, "ПРАВКА")
            self.assertEqual(synced.cta, "ЗАВЯЗКА")
            self.assertEqual(synced.description, "описание #Shorts")
            title_txt = (final / "title.txt").read_text(encoding="utf-8")
            self.assertIn("ПРАВКА", title_txt)
            self.assertIn("Описание #Shorts", title_txt)

    def test_retrimmed_candidate_invalidates_draft(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hl = Path(tmp)
            self._write_candidates(hl, [_plan(3)])
            draft = self._write_draft(hl, _plan(3))
            with patch.object(sh, "is_valid_video", return_value=True):
                candidate = sh.load_short_candidates(hl)[0]
                self.assertTrue(sh._short_output_ready(draft, candidate))
                # Перетрим подвинул конец окна раньше — черновик устарел.
                candidate.story = replace(candidate.story, end=30.0)
                self.assertFalse(sh._short_output_ready(draft, candidate))

    def test_extended_draft_accepted_for_1080p_and_ready(self) -> None:
        """Рендер расширяет края за окно кандидата — это всё ещё тот же момент."""
        with tempfile.TemporaryDirectory() as tmp:
            hl = Path(tmp)
            draft_plan = _plan(2)
            draft_plan.story = _clip(12.36, 49.2)  # topic-core расширил конец
            draft = self._write_draft(hl, draft_plan)
            candidate = _plan(2)  # окно 10–40
            out = sh.plan_from_locked_draft(hl, candidate)
            self.assertEqual((out.story.start, out.story.end), (12.36, 49.2))
            with patch.object(sh, "is_valid_video", return_value=True):
                self.assertTrue(sh._short_output_ready(draft, candidate))

    def test_locked_draft_overlays_text_but_checks_story(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hl = Path(tmp)
            self._write_draft(hl, _plan(5))
            renamed = _plan(5, title="new")  # тот же момент 10–40
            renamed.cta = "НОВАЯ"
            plan = sh.plan_from_locked_draft(hl, renamed)
            self.assertEqual(plan.title, "new5")
            self.assertEqual(plan.cta, "НОВАЯ")
            self.assertEqual((plan.story.start, plan.story.end), (10.0, 40.0))
            other = _plan(5)
            other.story = _clip(100.0, 160.0)
            with self.assertRaises(RuntimeError):
                sh.plan_from_locked_draft(hl, other)

    def test_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hl = Path(tmp)
            self._write_candidates(hl, [_plan(1)])
            with self.assertRaises(RuntimeError):
                sh.save_short_candidate_text(hl, 1, title="   ")
            with self.assertRaises(RuntimeError):
                sh.save_short_candidate_text(hl, 1, cta="x" * 41)
            with self.assertRaises(RuntimeError):
                sh.save_short_candidate_text(hl, 9, title="нет такого")


if __name__ == "__main__":
    unittest.main()
