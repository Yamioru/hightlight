from __future__ import annotations

import os
import sys
import unittest
from unittest.mock import patch

from highlight.config import _no_window_kwargs, run_cmd


@unittest.skipUnless(os.name == "nt", "windows only")
class NoWindowKwargsTests(unittest.TestCase):
    def test_flags_when_no_console(self) -> None:
        import ctypes

        with patch.object(
            ctypes.windll.kernel32, "GetConsoleWindow", return_value=0
        ):
            kwargs = _no_window_kwargs()
        self.assertIn("startupinfo", kwargs)
        self.assertTrue(kwargs["creationflags"])

    def test_empty_when_console_attached(self) -> None:
        import ctypes

        with patch.object(
            ctypes.windll.kernel32, "GetConsoleWindow", return_value=1234
        ):
            self.assertEqual(_no_window_kwargs(), {})

    def test_run_cmd_capture_still_works(self) -> None:
        out = run_cmd([sys.executable, "-c", "print('hi')"], capture=True)
        self.assertEqual(out.stdout.strip(), "hi")
