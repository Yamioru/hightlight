from __future__ import annotations

from pathlib import Path
from typing import Callable

from highlight.asr_local import transcribe_window_words
from highlight.config import (
    ASR_COMPUTE_TYPE,
    ASR_DEVICE_DEFAULT,
    HOOK_CLIP_SLACK,
    HOOK_ONSET_LOOKBACK,
    HOOK_SYLLABLE_BLEED,
    WHISPER_MODEL_DEFAULT,
    WORD_EDGE_WINDOW,
)
from highlight.models import HighlightClip, Utterance
from highlight.snap import (
    clamp_clip_overlaps,
    clamp_end_before_next,
    edge_text,
    find_hook_punchline,
    find_utterance_at,
    next_utterance_after,
    prev_utterance_before,
)
from highlight.vad_snap import _fill_edge_debug, _kind_max_sec

ProgressCb = Callable[[str], None] | None


def refine_clips_with_words(
    clips: list[HighlightClip],
    utterances: list[Utterance],
    audio_path: Path | None,
    *,
    model_size: str = WHISPER_MODEL_DEFAULT,
    device: str = ASR_DEVICE_DEFAULT,
    compute_type: str = ASR_COMPUTE_TYPE,
    on_progress: ProgressCb = None,
) -> list[HighlightClip]:
    """Move clip edges to Whisper word bounds. Never cut inside a word."""
    if not clips:
        return clips
    if not audio_path or not audio_path.exists():
        if on_progress:
            on_progress("слова: нет audio.wav — края как есть")
        return clips
    if on_progress:
        on_progress(f"края слов {len(clips)} клипов…")
    kw = {
        "model_size": model_size,
        "device": device,
        "compute_type": compute_type,
    }
    for i, clip in enumerate(clips):
        if on_progress and len(clips) > 6 and i in {0, len(clips) // 2}:
            on_progress(f"края слов {i + 1}/{len(clips)}")
        _snap_one(clip, utterances, audio_path, **kw)
        _fill_edge_debug(clip, utterances)
    return clamp_clip_overlaps(clips)


def _snap_one(
    clip: HighlightClip,
    utterances: list[Utterance],
    wav_path: Path,
    **kw,
) -> None:
    win = WORD_EDGE_WINDOW
    if clip.edge_debug.get("topic_trim"):
        win = max(win, 2.4)
    word_start = None
    punch = find_hook_punchline(clip, utterances) if clip.kind == "hook" else None
    prev = (
        prev_utterance_before(utterances, punch.start, exclude_id=punch.id)
        if punch is not None
        else None
    )
    floor = (prev.end + 0.02) if prev is not None else 0.0
    if clip.kind != "hook":
        start_words = transcribe_window_words(
            wav_path, clip.start - win, clip.start + win, **kw
        )
        for w in start_words:
            if w["start"] + 0.02 < clip.start < w["end"] - 0.03:
                clip.start = max(0.0, float(w["start"]))
                word_start = str(w["text"])
                break
    elif punch is not None:
        clip.start = max(clip.start, floor)
        start_words = transcribe_window_words(
            wav_path,
            max(0.0, max(floor, clip.start - win)),
            punch.start + 0.45,
            **kw,
        )
        punch_keys = set(_junk_ok_words(punch.text))
        prev_keys = set(_junk_ok_words(prev.text)) if prev is not None else set()
        first_punch = None
        for w in start_words:
            if _is_junk_word(w["text"]):
                continue
            key = _word_key(w["text"])
            if punch_keys and key not in punch_keys:
                continue
            if key in prev_keys and key not in punch_keys:
                continue
            if w["end"] <= floor:
                continue
            if first_punch is None or w["start"] < first_punch["start"]:
                first_punch = w
            if w["start"] + 0.02 < clip.start < w["end"] - 0.03:
                clip.start = max(floor, float(w["start"]) - 0.04)
                word_start = str(w["text"])
                break
        if word_start is None and first_punch is not None:
            if clip.start > float(first_punch["start"]) + 0.04:
                clip.start = max(floor, float(first_punch["start"]) - 0.04)
                word_start = str(first_punch["text"])
        clip.start = max(clip.start, punch.start - HOOK_ONSET_LOOKBACK)
        clip.start = max(clip.start, floor)

    end_words = transcribe_window_words(
        wav_path, clip.end - win, clip.end + win, **kw
    )
    word_end = None
    last = punch or find_utterance_at(utterances, clip.end)
    ceil = last.end if last else clip.end
    nxt = next_utterance_after(
        utterances, ceil, exclude_id=None if last is None else last.id
    )
    cap = None if clip.kind == "hook" else _kind_max_sec(clip.kind)
    slack = HOOK_CLIP_SLACK if clip.kind == "hook" else 0.4
    keep_full = True if clip.kind == "hook" else (cap is None or (ceil - clip.start) <= cap + slack)
    punch_words = set(_junk_ok_words(last.text if last else ""))
    for w in end_words:
        if _is_junk_word(w["text"]):
            continue
        if clip.kind == "hook" and punch_words and _word_key(w["text"]) not in punch_words:
            continue
        if w["start"] + 0.03 < clip.end < w["end"] - 0.02:
            new_end = float(w["end"])
            if cap is not None:
                new_end = min(new_end, clip.start + cap + slack)
            if clip.kind == "hook" and nxt is not None:
                new_end = min(new_end, nxt.start + 0.08)
            clip.end = clamp_end_before_next(
                max(clip.end, new_end),
                ceil,
                nxt,
                keep_full=keep_full,
                bleed=HOOK_SYLLABLE_BLEED if clip.kind == "hook" else 0.0,
            )
            word_end = str(w["text"])
            break
    clip.edge_text = edge_text(utterances, clip.start, clip.end)
    clip.edge_debug = {
        **clip.edge_debug,
        "word_start": word_start,
        "word_end": word_end,
        "clip_start": round(clip.start, 3),
        "clip_end": round(clip.end, 3),
        "duration": round(clip.duration, 3),
    }


_JUNK_WORDS = {
    "субтитры",
    "субтитр",
    "subtitle",
    "subtitles",
    "music",
    "applause",
    "laughter",
}


def _word_key(text: str) -> str:
    return "".join(ch for ch in (text or "").lower() if ch.isalnum())


def _is_junk_word(text: str) -> bool:
    key = _word_key(text)
    if not key:
        return True
    if key in _JUNK_WORDS:
        return True
    raw = (text or "").strip()
    return raw.startswith("[") or raw.startswith("(")


def _junk_ok_words(text: str) -> set[str]:
    return {w for w in (_word_key(part) for part in (text or "").split()) if w}
