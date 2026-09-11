from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Literal

from highlight.config import (
    BOOKEND_KINDS,
    SCRIPT_VERIFY_ROUNDS,
    SHORT_MAX_SEC,
    SHORT_MIN_STORY_SEC,
    STORY_CLIP_MAX_SEC,
    format_ts_short,
)
from highlight.models import HighlightClip, Utterance
from highlight.speech_trim import Fragment, complete_trailing_thought

ProgressCb = Callable[[str], None] | None


class ScriptVerifyDropped(RuntimeError):
    """Clip/short did not match its intended script after edge fixes."""


Action = Literal["ok", "trim_start", "trim_end", "extend_start", "extend_end", "drop"]
_ACTIONS = frozenset(
    {"ok", "trim_start", "trim_end", "extend_start", "extend_end", "drop"}
)
_SLOP = 0.08
_LOOKAHEAD_SEC = 22.0

SCRIPT_FILL_PROMPT = """Перескажи выбранные реплики связным текстом на 2–8 предложений.

Это речь, которая должна прозвучать в клипе. Не выдумывай фактов, которых нет в репликах.
Не пиши CTA, title, хештеги и обращения к зрителю.

hook: {hook}
reason: {reason}

Реплики:
{body}

Верни JSON:
{{"script":"..."}}
"""

SCRIPT_CHECK_PROMPT = """Ты монтажёр. Сравни, что должно звучать в клипе, с тем, что реально попало в вырезку.

script — задуманная речь (пересказ выбранных реплик).
asr — расшифровка обрезанного куска.

Выбери ОДНО действие:
- ok — мысль целая, по краям нет чужой темы
- trim_start — в начале чужое (привет, другая тема, заход)
- trim_end — в конце чужое / следующая тема
- extend_start — нет завязки, клип начинается с середины мысли
- extend_end — мысль оборвана, нет конца фразы или панчлайна
- drop — это вообще не та история

Секунды не угадывай.

script:
{script}

asr:
{whisper}

Верни JSON:
{{"action":"ok","why":"коротко"}}
"""


def overlapping_utterance_text(
    utterances: list[Utterance], start: float, end: float
) -> str:
    bits = [
        (u.text or "").strip()
        for u in utterances
        if u.end > start + 0.05 and u.start < end - 0.05
    ]
    return " ".join(b for b in bits if b)


def words_to_text(words: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for row in words:
        text = str(row.get("text") or "").strip()
        if text:
            parts.append(text)
    return " ".join(parts)


def parse_action(raw: object) -> tuple[Action, str]:
    if not isinstance(raw, dict):
        return "ok", "нет JSON"
    action = str(raw.get("action") or "ok").strip().lower()
    if action not in _ACTIONS:
        action = "ok"
    why = str(raw.get("why") or "").strip()
    return action, why  # type: ignore[return-value]


def fragments_inside(
    fragments: list[Fragment], start: float, end: float
) -> list[Fragment]:
    return [
        f for f in fragments if f.end > start + _SLOP and f.start < end - _SLOP
    ]


def prev_fragment(fragments: list[Fragment], t: float) -> Fragment | None:
    overlapping = [f for f in fragments if f.start < t - _SLOP and f.end > t + _SLOP]
    if overlapping:
        return overlapping[0]
    before = [f for f in fragments if f.end <= t + 0.05]
    return before[-1] if before else None


def next_fragment(fragments: list[Fragment], t: float) -> Fragment | None:
    overlapping = [f for f in fragments if f.start < t - _SLOP and f.end > t + _SLOP]
    if overlapping:
        return overlapping[-1]
    after = [f for f in fragments if f.start >= t - 0.05]
    return after[0] if after else None


def neighbor_bounds(
    clips: list[HighlightClip], index: int
) -> tuple[float | None, float | None]:
    clip = clips[index]
    prev_end: float | None = None
    next_start: float | None = None
    for j, other in enumerate(clips):
        if j == index or other.kind in BOOKEND_KINDS:
            continue
        if other.end <= clip.start + 0.25:
            prev_end = other.end if prev_end is None else max(prev_end, other.end)
        if other.start >= clip.end - 0.25:
            next_start = (
                other.start if next_start is None else min(next_start, other.start)
            )
    return prev_end, next_start


def apply_edge_action(
    clip: HighlightClip,
    action: Action,
    fragments: list[Fragment],
    *,
    min_start: float = 0.0,
    max_end: float | None = None,
    min_sec: float = 0.0,
    max_sec: float = STORY_CLIP_MAX_SEC,
    wav: Path | None = None,
    transcribe: Callable[..., list[dict[str, Any]]] | None = None,
) -> HighlightClip:
    """Move one edge by a cue. Seconds are not taken from Gemini."""
    if action in {"ok", "drop"}:
        return clip
    start, end = clip.start, clip.end
    inside = fragments_inside(fragments, start, end)
    if action == "trim_start" and len(inside) >= 2:
        start = inside[1].start
    elif action == "trim_end" and len(inside) >= 2:
        end = inside[-2].end
    elif action == "extend_start":
        prev = prev_fragment(fragments, start)
        if prev is not None:
            start = prev.start
    elif action == "extend_end":
        nxt = next_fragment(fragments, end)
        if nxt is not None:
            end = max(end, nxt.end)
        if wav is not None and transcribe is not None:
            try:
                words = transcribe(wav, max(min_start, start), end + _LOOKAHEAD_SEC)
            except Exception:
                words = []
            if words:
                grown = complete_trailing_thought(replace(clip, start=start, end=end), words)
                end = max(end, grown.end)
    start = max(min_start, start)
    if max_end is not None:
        end = min(end, max_end)
    if end <= start + 0.35:
        return clip
    if max_sec > 0 and end - start > max_sec + 0.05:
        if action in {"extend_start", "trim_end"}:
            start = max(start, end - max_sec)
        else:
            end = min(end, start + max_sec)
    if min_sec > 0 and end - start < min_sec - 0.05:
        return clip
    if abs(start - clip.start) < 0.04 and abs(end - clip.end) < 0.04:
        return clip
    return replace(clip, start=start, end=end)


def ensure_clip_script(
    clip: HighlightClip,
    utterances: list[Utterance],
    *,
    gemini_json: Callable[..., dict[str, Any]] | None = None,
) -> HighlightClip:
    if (clip.script or "").strip():
        return clip
    body = overlapping_utterance_text(utterances, clip.start, clip.end)
    fallback = body.strip()
    fn = gemini_json
    if fn is None:
        from highlight.selector import _gemini_json as fn
    if body:
        try:
            from highlight.selector import _esc

            data = fn(
                SCRIPT_FILL_PROMPT.format(
                    hook=_esc(clip.hook or ""),
                    reason=_esc(clip.reason or ""),
                    body=_esc(body[:6000]),
                ),
                temperature=0.2,
            )
            filled = str((data or {}).get("script") or "").strip()
            if filled:
                return replace(clip, script=filled)
        except Exception:
            pass
    if fallback:
        return replace(clip, script=fallback)
    return clip


def whisper_clip(
    wav: Path,
    clip: HighlightClip,
    *,
    transcribe: Callable[..., list[dict[str, Any]]] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    fn = transcribe
    if fn is None:
        from highlight.asr_local import transcribe_window_words as fn
    try:
        words = fn(wav, clip.start, clip.end)
    except Exception:
        words = []
    return words_to_text(words), words


def judge_clip(
    script: str,
    whisper: str,
    *,
    gemini_json: Callable[..., dict[str, Any]] | None = None,
) -> tuple[Action, str]:
    if gemini_json is None:
        from highlight.selector import _gemini_json as gemini_json
    if not (whisper or "").strip():
        return "extend_end", "пустая расшифровка"
    try:
        from highlight.selector import _esc

        data = gemini_json(
            SCRIPT_CHECK_PROMPT.format(
                script=_esc((script or "")[:4000]),
                whisper=_esc((whisper or "")[:4000]),
            ),
            temperature=0.1,
        )
        return parse_action(data)
    except Exception as exc:
        return "ok", f"проверка не удалась: {exc}"


def _record(
    clip: HighlightClip,
    *,
    ok: bool,
    action: str,
    rounds: int,
    whisper: str,
    why: str,
) -> HighlightClip:
    debug = dict(clip.edge_debug or {})
    debug["script_verify"] = {
        "ok": ok,
        "action": action,
        "rounds": rounds,
        "whisper": (whisper or "")[:400],
        "why": why,
    }
    return replace(clip, edge_debug=debug)


def verify_clip(
    clip: HighlightClip,
    wav: Path | None,
    fragments: list[Fragment],
    utterances: list[Utterance],
    *,
    max_sec: float = STORY_CLIP_MAX_SEC,
    min_sec: float = 0.0,
    min_start: float = 0.0,
    max_end: float | None = None,
    transcribe: Callable[..., list[dict[str, Any]]] | None = None,
    gemini_json: Callable[..., dict[str, Any]] | None = None,
    on_progress: ProgressCb = None,
) -> HighlightClip | None:
    """Return adjusted clip, or None to drop. Bookends should be skipped by caller."""
    clip = ensure_clip_script(clip, utterances, gemini_json=gemini_json)
    if wav is None or not wav.is_file():
        return _record(
            clip, ok=True, action="skipped", rounds=0, whisper="", why="нет audio.wav"
        )
    last_whisper = ""
    last_action: Action = "ok"
    last_why = ""
    current = clip
    for round_i in range(1, SCRIPT_VERIFY_ROUNDS + 1):
        started = time.perf_counter()
        last_whisper, _words = whisper_clip(
            wav, current, transcribe=transcribe
        )
        whisper_s = time.perf_counter() - started
        last_action, last_why = judge_clip(
            current.script, last_whisper, gemini_json=gemini_json
        )
        if on_progress:
            from highlight.config import current_asr_engine

            label = "GigaAM" if current_asr_engine() == "gigaam" else "Whisper"
            on_progress(
                f"script {round_i}/{SCRIPT_VERIFY_ROUNDS}: {last_action} "
                f"{format_ts_short(current.start)}–{format_ts_short(current.end)}"
                f"  {label} {whisper_s:.1f}с"
            )
        if last_action == "ok":
            return _record(
                current,
                ok=True,
                action="ok",
                rounds=round_i,
                whisper=last_whisper,
                why=last_why,
            )
        if last_action == "drop":
            return None
        moved = apply_edge_action(
            current,
            last_action,
            fragments,
            min_start=min_start,
            max_end=max_end,
            min_sec=min_sec,
            max_sec=max_sec,
            wav=wav,
            transcribe=transcribe,
        )
        if abs(moved.start - current.start) < 0.04 and abs(moved.end - current.end) < 0.04:
            break
        current = moved
    if last_action == "drop":
        return None
    # Thought still slightly short: keep the best window.
    keep = last_action in {"extend_end", "extend_start", "ok"}
    if not keep and last_action.startswith("trim"):
        keep = True
    if not keep:
        return None
    return _record(
        current,
        ok=last_action == "ok",
        action=last_action,
        rounds=SCRIPT_VERIFY_ROUNDS,
        whisper=last_whisper,
        why=last_why or "лимит кругов",
    )


def verify_highlight_clips(
    clips: list[HighlightClip],
    wav: Path | None,
    fragments: list[Fragment],
    utterances: list[Utterance],
    *,
    transcribe: Callable[..., list[dict[str, Any]]] | None = None,
    gemini_json: Callable[..., dict[str, Any]] | None = None,
    on_progress: ProgressCb = None,
) -> list[HighlightClip]:
    out: list[HighlightClip] = []
    working = list(clips)
    i = 0
    while i < len(working):
        clip = working[i]
        if clip.kind in BOOKEND_KINDS:
            out.append(clip)
            i += 1
            continue
        if on_progress:
            on_progress(f"текст клипа {i + 1}/{len(working)} {clip.kind}")
        prev_end, next_start = neighbor_bounds(working, i)
        got = verify_clip(
            clip,
            wav,
            fragments,
            utterances,
            max_sec=STORY_CLIP_MAX_SEC,
            min_sec=2.4,
            min_start=0.0 if prev_end is None else prev_end,
            max_end=next_start,
            transcribe=transcribe,
            gemini_json=gemini_json,
            on_progress=on_progress,
        )
        if got is not None:
            out.append(got)
            working[i] = got
        i += 1
    return out


def verify_short_story(
    story: HighlightClip,
    wav: Path | None,
    fragments: list[Fragment],
    utterances: list[Utterance],
    *,
    transcribe: Callable[..., list[dict[str, Any]]] | None = None,
    gemini_json: Callable[..., dict[str, Any]] | None = None,
    on_progress: ProgressCb = None,
) -> HighlightClip | None:
    return verify_clip(
        story,
        wav,
        fragments,
        utterances,
        max_sec=SHORT_MAX_SEC,
        min_sec=SHORT_MIN_STORY_SEC,
        transcribe=transcribe,
        gemini_json=gemini_json,
        on_progress=on_progress,
    )
