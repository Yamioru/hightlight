from __future__ import annotations

import unittest

from highlight.chapters import build_chapters, format_timecode_blocks
from highlight.models import HighlightClip


def _story(start: float, end: float, hook: str) -> HighlightClip:
    return HighlightClip(
        start=start,
        end=end,
        kind="story",
        score=1.0,
        hook=hook,
    )


class ChapterDedupTests(unittest.TestCase):
    def test_consecutive_split_pieces_share_one_chapter(self) -> None:
        clips = [
            _story(4397, 4462, "Лошадь и вороньи лапки"),
            _story(4464, 4500, "Лошадь и вороньи лапки"),
            _story(4503, 4568, "Влечение к квадратным женщинам"),
            _story(4538, 4600, "Влечение к квадратным женщинам"),
        ]
        chapters = build_chapters(clips, intro_sec=20.0, bridge_sec=0.0)
        titles = [ch.title for ch in chapters]
        self.assertEqual(
            titles,
            [
                "Заставка",
                "Лошадь и вороньи лапки",
                "Влечение к квадратным женщинам",
            ],
        )
        horse = next(ch for ch in chapters if "Лошадь" in ch.title)
        square = next(ch for ch in chapters if "квадрат" in ch.title.casefold())
        self.assertEqual(horse.stream, 4397)
        self.assertEqual(square.stream, 4503)

        block = format_timecode_blocks(
            clips,
            video_id="fEoquqZ1sIw",
            intro_sec=20.0,
            bridge_sec=0.0,
        )
        horse_lines = [
            line for line in block.splitlines() if "Лошадь и вороньи лапки" in line
        ]
        square_lines = [
            line
            for line in block.splitlines()
            if "Влечение к квадратным женщинам" in line
        ]
        self.assertEqual(len(horse_lines), 2, block)
        self.assertEqual(len(square_lines), 2, block)
        self.assertIn("youtu.be/fEoquqZ1sIw?t=4397", block)
        self.assertNotIn("youtu.be/fEoquqZ1sIw?t=4464", block)
        self.assertIn("youtu.be/fEoquqZ1sIw?t=4503", block)
        self.assertNotIn("youtu.be/fEoquqZ1sIw?t=4538", block)

    def test_different_consecutive_titles_stay(self) -> None:
        clips = [
            _story(100, 160, "Парадокс зрительских комплиментов"),
            _story(200, 280, "Как «Бесконечное лето» ломает жизни"),
        ]
        titles = [
            ch.title
            for ch in build_chapters(clips, intro_sec=0.0, bridge_sec=0.0)
            if ch.title != "Заставка"
        ]
        self.assertEqual(
            titles,
            [
                "Парадокс зрительских комплиментов",
                "Как «Бесконечное лето» ломает жизни",
            ],
        )


class StreamDateTests(unittest.TestCase):
    def test_description_gets_stream_date_once(self) -> None:
        from highlight.chapters import apply_real_chapters, format_stream_date_line

        self.assertEqual(
            format_stream_date_line("20260828"),
            "Стрим от 28 августа 2026",
        )
        clips = [_story(100, 160, "Тема")]
        first = apply_real_chapters(
            "ирония про болото.",
            clips,
            video_id="fEoquqZ1sIw",
            intro_sec=0.0,
            bridge_sec=0.0,
            stream_date="20260828",
        )
        self.assertIn("Стрим от 28 августа 2026", first)
        self.assertLess(first.casefold().index("ирония"), first.index("Стрим от"))
        self.assertLess(first.index("Стрим от"), first.index("Таймкоды"))
        again = apply_real_chapters(
            first,
            clips,
            video_id="fEoquqZ1sIw",
            intro_sec=0.0,
            bridge_sec=0.0,
            stream_date="20260828",
        )
        self.assertEqual(again.count("Стрим от 28 августа 2026"), 1)
