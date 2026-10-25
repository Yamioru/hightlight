from __future__ import annotations

import time
import unittest
from unittest.mock import patch

from highlight.gemini_limit import GATE, classify_quota, retry_after_s


class QuotaClassifyTests(unittest.TestCase):
    def test_rpm_with_retry_in(self) -> None:
        err = RuntimeError(
            "429 RESOURCE_EXHAUSTED. Please retry in 52.3s. "
            "Quota exceeded for metric: "
            "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"
        )
        kind, wait = classify_quota(err) or ("", 0.0)
        self.assertEqual(kind, "rpm")
        self.assertGreaterEqual(wait, 52.3)
        self.assertLessEqual(wait, 60.0)
        self.assertAlmostEqual(retry_after_s(err) or 0.0, 52.3, places=1)

    def test_rpd_skips_model(self) -> None:
        err = RuntimeError(
            "429 RESOURCE_EXHAUSTED quota exceeded "
            "GenerateRequestsPerDayPerProjectPerModel-FreeTier"
        )
        kind, wait = classify_quota(err) or ("", 0.0)
        self.assertEqual(kind, "rpd")
        self.assertGreater(wait, 60.0)

    def test_not_quota(self) -> None:
        self.assertIsNone(classify_quota(ValueError("bad json")))

    def test_retry_delay_single_group_no_crash(self) -> None:
        # Раньше: "retryDelay": "34s" матчился _RETRY_DELAY (одна группа),
        # и found.group(2) ронял разбор с IndexError: no such group.
        err = RuntimeError('429 RESOURCE_EXHAUSTED … "retryDelay": "34s"')
        self.assertEqual(retry_after_s(err), 34.0)

    def test_retry_in_milliseconds(self) -> None:
        self.assertEqual(retry_after_s(RuntimeError("retry in 1500 ms")), 1.5)


class GateTests(unittest.TestCase):
    def setUp(self) -> None:
        GATE.reset()

    def tearDown(self) -> None:
        GATE.reset()

    def test_rpm_hides_then_restores(self) -> None:
        models = ("gemini-3.7-flash", "gemini-3.6-flash")
        GATE.block("gemini-3.7-flash", "rpm", 0.25)
        self.assertEqual(GATE.ready(models), ["gemini-3.6-flash"])
        time.sleep(0.3)
        self.assertEqual(GATE.ready(models), ["gemini-3.7-flash", "gemini-3.6-flash"])

    def test_rpd_stays_dead(self) -> None:
        models = ("gemini-3.7-flash", "gemini-3.6-flash")
        GATE.block("gemini-3.7-flash", "rpd", 9.0)
        self.assertEqual(GATE.ready(models), ["gemini-3.6-flash"])


class GeminiJsonFallbackTests(unittest.TestCase):
    def setUp(self) -> None:
        GATE.reset()
        import highlight.gemini_client as gc
        import highlight.selector as selector

        selector._active_model = None
        selector._limit_notices.clear()
        gc.reset_runtime_state()

    def tearDown(self) -> None:
        GATE.reset()
        import highlight.gemini_client as gc

        gc.reset_runtime_state()

    def _patch_client(self, selector, client_factory):
        from contextlib import ExitStack

        stack = ExitStack()
        stack.enter_context(patch.object(selector, "resolve_keys", return_value=["key-aaa"]))
        stack.enter_context(
            patch.object(selector, "client_for", side_effect=lambda *a, **k: client_factory())
        )
        stack.enter_context(
            patch.object(
                selector,
                "gemini_models",
                return_value=("gemini-3.7-flash", "gemini-3.6-flash"),
            )
        )
        stack.enter_context(patch.object(selector, "sleep_until"))
        stack.enter_context(patch.object(selector, "log_gemini_request"))
        return stack

    def test_rpm_waits_then_falls_back(self) -> None:
        calls: list[str] = []

        class _Resp:
            text = '{"ok": true}'

        class _Client:
            def __init__(self) -> None:
                self.models = self

            def generate_content(self, model: str, contents: str, config: object) -> _Resp:
                calls.append(model)
                if model == "gemini-3.7-flash":
                    raise RuntimeError(
                        "429 RESOURCE_EXHAUSTED. Please retry in 40.0s. "
                        "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"
                    )
                return _Resp()

        import highlight.selector as selector

        with self._patch_client(selector, _Client):
            started = time.perf_counter()
            data = selector._gemini_json("hi", temperature=0.4)
            elapsed = time.perf_counter() - started
        self.assertEqual(data, {"ok": True})
        self.assertEqual(
            calls, ["gemini-3.7-flash", "gemini-3.7-flash", "gemini-3.6-flash"]
        )
        self.assertLess(elapsed, 2.0)

    def test_empty_answer_hops_to_next_model(self) -> None:
        calls: list[str] = []

        class _Resp:
            def __init__(self, text: str) -> None:
                self.text = text

        class _Client:
            def __init__(self) -> None:
                self.models = self

            def generate_content(self, model: str, contents: str, config: object) -> _Resp:
                calls.append(model)
                if model == "gemini-3.7-flash":
                    return _Resp("")
                return _Resp('{"ok": true}')

        import highlight.selector as selector

        with self._patch_client(selector, _Client), patch.object(selector, "sleep_backoff"):
            data = selector._gemini_json("hi", temperature=0.4)
        self.assertEqual(data, {"ok": True})
        self.assertEqual(
            calls,
            ["gemini-3.7-flash"] * 3 + ["gemini-3.6-flash"],
        )

    def test_rpd_skips_37_on_next_call(self) -> None:
        calls: list[str] = []

        class _Resp:
            text = '{"ok": true}'

        class _Client:
            def __init__(self) -> None:
                self.models = self

            def generate_content(self, model: str, contents: str, config: object) -> _Resp:
                calls.append(model)
                if model == "gemini-3.7-flash":
                    raise RuntimeError(
                        "429 RESOURCE_EXHAUSTED "
                        "GenerateRequestsPerDayPerProjectPerModel-FreeTier"
                    )
                return _Resp()

        import highlight.selector as selector

        with self._patch_client(selector, _Client):
            selector._gemini_json("a", temperature=0.4)
            selector._gemini_json("b", temperature=0.4)
        self.assertEqual(calls.count("gemini-3.7-flash"), 1)
        self.assertGreaterEqual(calls.count("gemini-3.6-flash"), 2)

    def test_swaps_api_key_on_rpd(self) -> None:
        calls: list[tuple[str, str]] = []

        class _Resp:
            text = '{"ok": true}'

        class _Client:
            def __init__(self, key: str) -> None:
                self.key = key
                self.models = self

            def generate_content(self, model: str, contents: str, config: object) -> _Resp:
                calls.append((self.key, model))
                if self.key == "key-one" and model == "gemini-3.7-flash":
                    raise RuntimeError(
                        "429 RESOURCE_EXHAUSTED "
                        "GenerateRequestsPerDayPerProjectPerModel-FreeTier"
                    )
                return _Resp()

        import highlight.selector as selector

        def client_for(key: str, **kwargs: object) -> _Client:
            return _Client(key)

        with (
            patch.object(selector, "resolve_keys", return_value=["key-one", "key-two"]),
            patch.object(selector, "client_for", side_effect=client_for),
            patch.object(
                selector,
                "gemini_models",
                return_value=("gemini-3.7-flash",),
            ),
            patch.object(selector, "sleep_until"),
            patch.object(selector, "log_gemini_request"),
        ):
            data = selector._gemini_json("hi", temperature=0.4)
        self.assertEqual(data, {"ok": True})
        self.assertEqual(calls[0], ("key-one", "gemini-3.7-flash"))
        self.assertEqual(calls[-1], ("key-two", "gemini-3.7-flash"))
