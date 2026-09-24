from __future__ import annotations

import unittest
from datetime import date

from highlight.yt_schedule import plan_publish_slots


class PublishSlotRankTests(unittest.TestCase):
    def test_non_contiguous_ranks_get_slots(self) -> None:
        # Ручная сборка сохраняет номер кандидата: индекс может быть 2,3,7.
        slots = plan_publish_slots(
            3, stream_id="x", base_date=date(2026, 9, 20), ranks=[2, 3, 7]
        )
        self.assertEqual([s["rank"] for s in slots["shorts"]], [2, 3, 7])
        self.assertEqual(slots["n_uploads"], 4)

    def test_default_ranks_contiguous(self) -> None:
        slots = plan_publish_slots(2, stream_id="x", base_date=date(2026, 9, 20))
        self.assertEqual([s["rank"] for s in slots["shorts"]], [1, 2])

    def test_ranks_capped_at_four(self) -> None:
        slots = plan_publish_slots(
            6, stream_id="x", base_date=date(2026, 9, 20), ranks=[1, 2, 3, 4, 5, 6]
        )
        self.assertEqual([s["rank"] for s in slots["shorts"]], [1, 2, 3, 4])


if __name__ == "__main__":
    unittest.main()
