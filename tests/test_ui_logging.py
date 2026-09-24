from __future__ import annotations

import logging
import unittest

from highlight.ui.app import _AsyncioSendNoiseFilter


def _record(message: str) -> logging.LogRecord:
    return logging.LogRecord("asyncio", logging.ERROR, __file__, 1, message, (), None)


class AsyncioSendNoiseFilterTests(unittest.TestCase):
    def test_drops_socket_send_noise(self) -> None:
        record = _record("socket.send() raised exception.")
        self.assertFalse(_AsyncioSendNoiseFilter().filter(record))

    def test_keeps_other_messages(self) -> None:
        record = _record("Task was destroyed but it is pending!")
        self.assertTrue(_AsyncioSendNoiseFilter().filter(record))


if __name__ == "__main__":
    unittest.main()
