from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from highlight.selector import HOOK_PROMPT
from highlight.topics import (
    HOOK_EXAMPLES_MAX,
    find_hook_examples_file,
    hook_examples_block,
    load_hook_examples,
)


class HookExamplesTests(unittest.TestCase):
    def test_load_keeps_case_and_strips_quotes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hook_examples.txt"
            path.write_text(
                "# комментарий\n\n«Ну Да, провал»\n\"второй\"\nну да, ПРОВАЛ\nx\n",
                encoding="utf-8",
            )
            self.assertEqual(load_hook_examples(path), ["Ну Да, провал", "второй"])
        self.assertEqual(load_hook_examples(None), [])

    def test_load_caps_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hook_examples.txt"
            path.write_text("\n".join(f"фраза {i}" for i in range(40)), encoding="utf-8")
            self.assertEqual(len(load_hook_examples(path)), HOOK_EXAMPLES_MAX)

    def test_block_without_examples_is_generic(self) -> None:
        block = hook_examples_block([])
        self.assertIn("Калибр энергии", block)
        self.assertNotIn("- «", block)
        self.assertEqual(block, hook_examples_block(None))

    def test_block_with_examples_lists_them(self) -> None:
        block = hook_examples_block(["раз два", "три"])
        self.assertIn("- «раз два»", block)
        self.assertIn("- «три»", block)

    def test_prompt_renders_with_and_without_examples(self) -> None:
        for examples in ([], ["своя фраза"]):
            text = HOOK_PROMPT.format(
                body="[0] текст",
                examples_block=hook_examples_block(examples),
                skip_block="",
            )
            self.assertIn("НЕ собирай мемы", text)
            if examples:
                self.assertIn("своя фраза", text)

    def test_file_lookup_prefers_project_then_root_then_example(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            work = Path(tmp) / "work"
            root.mkdir()
            work.mkdir()
            with patch("highlight.topics.ROOT", root):
                self.assertIsNone(find_hook_examples_file(work, None))
                (root / "hook_examples.example.txt").write_text("# only comments\n", encoding="utf-8")
                found = find_hook_examples_file(work, None)
                self.assertEqual(found, root / "hook_examples.example.txt")
                self.assertEqual(load_hook_examples(found), [])
                (root / "hook_examples.txt").write_text("общая\n", encoding="utf-8")
                self.assertEqual(find_hook_examples_file(work, None), root / "hook_examples.txt")
                (work / "hook_examples.txt").write_text("своя\n", encoding="utf-8")
                self.assertEqual(find_hook_examples_file(work, None), work / "hook_examples.txt")
