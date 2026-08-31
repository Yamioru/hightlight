from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from highlight.config import (
    FAREWELL_MAX_SEC,
    GREETING_MAX_SEC,
    HOOK_CLIP_MAX,
    HOOK_CLIP_SLACK,
    HOOK_ONSET_LOOKBACK,
    HOOK_SYLLABLE_BLEED,
    NEXT_UTTERANCE_GUARD,
    NEXT_UTTERANCE_MIN,
    PAD_BEFORE,
    SPEECH_END_PAD,
    VAD_EDGE_PAD,
    VAD_TAIL_LOOKAHEAD,
    VAD_WORD_LOOKBACK,
)
from highlight.models import HighlightClip, Utterance
from highlight.snap import (
    cap_end_to_utterances,
    clamp_clip_overlaps,
    clamp_end_before_next,
    edge_text,
    find_hook_punchline,
    find_utterance_at,
    next_utterance_after,
    prev_utterance_before,
    silence_tail_end,
)

ProgressCb = Callable[[str], None] | None

_VAD: tuple[Any, Any] | None = None
_VAD_FAILED = False


def refine_clips_with_vad(
    clips: list[HighlightClip],
    utterances: list[Utterance],
    audio_path: Path | None,
    *,
    on_progress: ProgressCb = None,
) -> list[HighlightClip]:
    """Extend clip edges to speech onset/offset. Never cut inside a Whisper utterance."""
    if not clips:
        return clips
    if not audio_path or not audio_path.exists():
        if on_progress:
            on_progress("VAD: нет audio.wav — края по репликам")
        _clamp_to_utterances(clips, utterances)
        return clips
    model, get_ts = _load_vad()
    if model is None or get_ts is None:
        if on_progress:
            on_progress("VAD недоступен — края по репликам")
        _clamp_to_utterances(clips, utterances)
        return clips
    if on_progress:
        on_progress(f"VAD края {len(clips)} клипов…")
    for clip in clips:
        if clip.kind == "hook":
            start, end, debug = _refine_hook(
                audio_path, clip, utterances, model, get_ts
            )
        else:
            start, end, debug = _refine_range(
                audio_path,
                clip.start,
                clip.end,
                utterances,
                model,
                get_ts,
                kind=clip.kind,
            )
        if end - start < 0.5:
            continue
        clip.start = start
        clip.end = end
        clip.edge_text = edge_text(utterances, start, end)
        clip.edge_debug = {**clip.edge_debug, **debug}
        _fill_edge_debug(clip, utterances)
    for clip in clips:
        if "covering_id" not in clip.edge_debug:
            _fill_edge_debug(clip, utterances)
    return clamp_clip_overlaps(clips)


def _clamp_to_utterances(clips: list[HighlightClip], utterances: list[Utterance]) -> None:
    for clip in clips:
        if clip.kind == "hook":
            start, end, debug = _lock_hook_to_punchline(clip, utterances)
            clip.start = start
            clip.end = end
            clip.edge_text = edge_text(utterances, start, end)
            clip.edge_debug = {**clip.edge_debug, **debug}
            _fill_edge_debug(clip, utterances)
            continue
        start, end = _utterance_floor_ceil(utterances, clip.start, clip.end)
        clip.start = min(clip.start, start)
        ceil_end = end
        cap = _kind_max_sec(clip.kind)
        slack = 0.4
        keep_full = cap is None or (ceil_end - clip.start) <= cap + slack
        if keep_full:
            clip.end = max(clip.end, ceil_end) + SPEECH_END_PAD
            if clip.kind not in {"greeting", "farewell"}:
                silence = silence_tail_end(utterances, ceil_end)
                clip.end = max(clip.end, silence)
            else:
                silence = ceil_end
            nxt = next_utterance_after(utterances, ceil_end)
            clip.end = clamp_end_before_next(clip.end, ceil_end, nxt)
        else:
            silence = ceil_end
            clip.end = cap_end_to_utterances(
                clip.start, max(clip.end, ceil_end), utterances, max_sec=cap, slack=slack
            )
        clip.edge_text = edge_text(utterances, clip.start, clip.end)
        clip.edge_debug = {
            **clip.edge_debug,
            "ceil_end": ceil_end,
            "vad_extra": None,
            "vad_more": None,
            "speech_end_pad": SPEECH_END_PAD,
            "silence_end": silence,
        }
        _fill_edge_debug(clip, utterances)


def _utterance_floor_ceil(
    utterances: list[Utterance], start: float, end: float
) -> tuple[float, float]:
    first = find_utterance_at(utterances, start)
    last = find_utterance_at(utterances, end)
    floor = first.start if first else start
    ceil = last.end if last else end
    return floor, ceil


def speech_segments(wav_path: Path, t0: float, t1: float) -> list[tuple[float, float]]:
    """Speech/vocal activity in [t0, t1] as absolute times. Empty if VAD unavailable."""
    model, get_ts = _load_vad()
    if model is None or get_ts is None:
        return []
    return _speech_in(wav_path, t0, t1, model, get_ts)


def _load_vad() -> tuple[Any, Any]:
    global _VAD, _VAD_FAILED
    if _VAD_FAILED:
        return None, None
    if _VAD is not None:
        return _VAD
    try:
        from silero_vad import get_speech_timestamps, load_silero_vad

        model = load_silero_vad()
        _VAD = (model, get_speech_timestamps)
        return _VAD
    except Exception:
        pass
    try:
        import torch

        model, utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            trust_repo=True,
            verbose=False,
        )
        get_speech_timestamps = utils[0]
        _VAD = (model, get_speech_timestamps)
        return _VAD
    except Exception:
        _VAD_FAILED = True
        return None, None


def _lock_hook_to_punchline(
    clip: HighlightClip, utterances: list[Utterance]
) -> tuple[float, float, dict[str, Any]]:
    punch = find_hook_punchline(clip, utterances)
    if punch is None:
        return clip.start, max(clip.end, clip.start + 1.0), {
            "floor_start": round(clip.start, 3),
            "ceil_end": round(clip.end, 3),
            "vad_onset": None,
            "vad_extra": None,
            "vad_more": None,
            "speech_end_pad": SPEECH_END_PAD,
            "silence_end": round(clip.end, 3),
        }
    nxt = next_utterance_after(utterances, punch.end, exclude_id=punch.id)
    start = max(0.0, punch.start - PAD_BEFORE)
    end = punch.end + SPEECH_END_PAD
    end = clamp_end_before_next(end, punch.end, nxt, bleed=HOOK_SYLLABLE_BLEED)
    return start, end, {
        "floor_start": round(punch.start, 3),
        "ceil_end": round(punch.end, 3),
        "vad_onset": None,
        "vad_extra": None,
        "vad_more": None,
        "speech_end_pad": SPEECH_END_PAD,
        "silence_end": round(punch.end, 3),
        "punch_id": punch.id,
        "punch_start": round(punch.start, 3),
        "punch_end": round(punch.end, 3),
    }


def _refine_hook(
    wav_path: Path,
    clip: HighlightClip,
    utterances: list[Utterance],
    model: Any,
    get_ts: Any,
) -> tuple[float, float, dict[str, Any]]:
    """Keep one punchline. VAD may move edges only inside (prev.end, next.start)."""
    start, end, debug = _lock_hook_to_punchline(clip, utterances)
    punch = find_hook_punchline(clip, utterances)
    if punch is None:
        return start, end, debug
    prev = prev_utterance_before(utterances, punch.start, exclude_id=punch.id)
    nxt = next_utterance_after(utterances, punch.end, exclude_id=punch.id)
    floor = prev.end if prev is not None else max(0.0, punch.start - HOOK_ONSET_LOOKBACK)
    search0 = max(0.0, max(floor, punch.start - HOOK_ONSET_LOOKBACK))
    bleed_hi = (
        nxt.start + HOOK_SYLLABLE_BLEED if nxt is not None else punch.end + HOOK_ONSET_LOOKBACK
    )
    search1 = min(bleed_hi, punch.end + HOOK_ONSET_LOOKBACK)
    segs = _speech_in(wav_path, search0, search1, model, get_ts)
    mid = (punch.start + punch.end) / 2
    island = _island_at(segs, punch.start + 0.04) or _island_at(segs, mid)
    onset = None
    extra = None
    if island is not None:
        a, b = island
        a = max(a, floor)
        if floor + 0.04 < a < punch.start - 0.03:
            onset = a
            start = max(floor + 0.02 if prev is not None else 0.0, a - 0.06)
        elif a > punch.start + 0.10:
            onset = a
            start = max(floor, a - 0.08)
        gap_next = (nxt.start - punch.end) if nxt is not None else 99.0
        if gap_next <= 0.05:
            found = _last_speech(
                wav_path,
                punch.end - 0.06,
                min(bleed_hi, punch.end + HOOK_SYLLABLE_BLEED),
                model,
                get_ts,
            )
            if found is not None and found > punch.end:
                extra = found
                end = max(
                    end,
                    min(found + 0.04, punch.end + HOOK_SYLLABLE_BLEED),
                )
        elif b > punch.end + 0.03:
            extra = b
            room = nxt.start - (
                NEXT_UTTERANCE_GUARD if gap_next > 0.17 else NEXT_UTTERANCE_MIN
            ) if nxt is not None else b + 0.08
            end = min(b + 0.08, room, punch.end + max(SPEECH_END_PAD, b - punch.end + 0.08))
        end = clamp_end_before_next(end, punch.end, nxt, bleed=HOOK_SYLLABLE_BLEED)
    else:
        found = _last_speech(
            wav_path, punch.end - 0.08, min(search1, punch.end + 0.4), model, get_ts
        )
        if found is not None and found > punch.end + 0.04:
            extra = found
            end = clamp_end_before_next(
                min(found + 0.08, punch.end + 0.4),
                punch.end,
                nxt,
                bleed=HOOK_SYLLABLE_BLEED,
            )
    debug = {
        **debug,
        "vad_onset": None if onset is None else round(onset, 3),
        "vad_extra": None if extra is None else round(extra, 3),
        "prev_end": round(floor, 3),
        "next_start": None if nxt is None else round(nxt.start, 3),
    }
    return start, end, debug


def _kind_max_sec(kind: str) -> float | None:
    if kind == "hook":
        return HOOK_CLIP_MAX
    if kind == "greeting":
        return GREETING_MAX_SEC
    if kind == "farewell":
        return FAREWELL_MAX_SEC
    return None


def _refine_range(
    wav_path: Path,
    start: float,
    end: float,
    utterances: list[Utterance],
    model: Any,
    get_ts: Any,
    *,
    kind: str = "story",
) -> tuple[float, float, dict[str, Any]]:
    orig_start, orig_end = start, end
    floor_start, ceil_end = _utterance_floor_ceil(utterances, start, end)
    tight = kind in {"hook", "greeting", "farewell"}
    cap = _kind_max_sec(kind)
    slack = HOOK_CLIP_SLACK if kind == "hook" else 0.4
    lookback = VAD_WORD_LOOKBACK if tight else VAD_EDGE_PAD

    if kind == "hook":
        if floor_start < orig_start and orig_start - floor_start <= lookback:
            start = min(orig_start, floor_start)
        else:
            start = orig_start
    else:
        start = min(start, floor_start)

    segs = _speech_in(wav_path, max(0.0, start - lookback), start + 0.2, model, get_ts)
    island = _island_at(segs, start)
    onset = None
    if island is not None:
        a, _b = island
        if start > a + 0.04:
            onset = a
            start = max(0.0, orig_start - lookback, a - 0.08)
    else:
        onset = _first_speech(wav_path, start - lookback, start + 0.12, model, get_ts)
        if onset is not None and onset < start:
            if kind != "hook" or start - onset <= lookback:
                start = max(0.0, onset)
    start = max(0.0, start)
    if kind == "hook":
        start = max(start, orig_start - lookback)

    nxt = next_utterance_after(utterances, ceil_end)
    keep_full = cap is None or (ceil_end - start) <= cap + slack
    walked = ceil_end
    extra = None
    if keep_full:
        end = max(orig_end, ceil_end)
        if tight:
            end = ceil_end + SPEECH_END_PAD
            silence = ceil_end
        else:
            limit = (
                nxt.start - NEXT_UTTERANCE_GUARD
                if nxt is not None
                else ceil_end + 12.0
            )
            walked = _walk_speech_end(
                wav_path, ceil_end, limit, model, get_ts, VAD_TAIL_LOOKAHEAD
            )
            extra = walked if walked > ceil_end + 0.04 else None
            if walked > end:
                end = walked
            end = max(end, ceil_end) + SPEECH_END_PAD
            silence = silence_tail_end(utterances, ceil_end)
            end = max(end, silence)
        end = _extend_end_island(
            wav_path, end, start, cap, slack, nxt, ceil_end, model, get_ts, keep_full=True
        )
        end = clamp_end_before_next(end, ceil_end, nxt, keep_full=True)
    else:
        silence = ceil_end
        end = cap_end_to_utterances(
            start, max(orig_end, ceil_end), utterances, max_sec=cap or HOOK_CLIP_MAX, slack=slack
        )
        end = _extend_end_island(
            wav_path, end, start, cap, slack, nxt, ceil_end, model, get_ts, keep_full=False
        )
        end = clamp_end_before_next(end, ceil_end, nxt, keep_full=False)
    if end <= start:
        end = start + 1.0
    debug = {
        "floor_start": round(floor_start, 3),
        "ceil_end": round(ceil_end, 3),
        "vad_onset": None if onset is None else round(onset, 3),
        "vad_extra": None if extra is None else round(extra, 3),
        "vad_more": None if extra is None else round(walked, 3),
        "speech_end_pad": SPEECH_END_PAD,
        "silence_end": round(silence, 3),
    }
    return start, end, debug


def _island_at(
    segs: list[tuple[float, float]], t: float, pad: float = 0.05
) -> tuple[float, float] | None:
    for a, b in segs:
        if a - pad <= t <= b + pad:
            return a, b
    return None


def _extend_end_island(
    wav_path: Path,
    end: float,
    start: float,
    cap: float | None,
    slack: float,
    nxt: Utterance | None,
    ceil_end: float,
    model: Any,
    get_ts: Any,
    *,
    keep_full: bool,
) -> float:
    """If the cut sits inside speech, finish the island (within cap/next replica)."""
    segs = _speech_in(wav_path, max(0.0, end - 0.35), end + slack + 0.35, model, get_ts)
    island = _island_at(segs, end)
    if island is None:
        return end
    _a, b = island
    if end >= b - 0.04:
        return end
    hard = b + SPEECH_END_PAD
    if cap is not None:
        hard = min(hard, start + cap + slack)
    if nxt is not None:
        room = NEXT_UTTERANCE_GUARD if (nxt.start - ceil_end) > 0.17 else 0.04
        hard = min(hard, nxt.start - room)
    if not keep_full:
        hard = min(hard, start + (cap or HOOK_CLIP_MAX) + slack)
    return max(end, hard)


def _fill_edge_debug(clip: HighlightClip, utterances: list[Utterance]) -> None:
    ceil = clip.edge_debug.get("ceil_end")
    last_t = float(ceil) if ceil is not None else clip.end
    last = find_utterance_at(utterances, last_t)
    first = find_utterance_at(utterances, clip.start)
    nxt = next_utterance_after(
        utterances,
        last.end if last else last_t,
        exclude_id=None if last is None else last.id,
    )
    gap = None
    if last is not None and nxt is not None:
        gap = round(nxt.start - last.end, 3)
    clip.edge_debug.update(
        {
            "kind": clip.kind,
            "clip_start": round(clip.start, 3),
            "clip_end": round(clip.end, 3),
            "duration": round(clip.duration, 3),
            "covering_id": None if last is None else last.id,
            "covering_text": "" if last is None else last.text,
            "whisper_start": None if last is None else round(last.start, 3),
            "whisper_end": None if last is None else round(last.end, 3),
            "start_id": None if first is None else first.id,
            "start_text": "" if first is None else first.text[:80],
            "next_id": None if nxt is None else nxt.id,
            "next_start": None if nxt is None else round(nxt.start, 3),
            "gap_to_next": gap,
            "pad": SPEECH_END_PAD,
        }
    )


def edge_records(clips: list[HighlightClip]) -> list[dict[str, Any]]:
    return [{**c.edge_debug, "i": i, "kind": c.kind} for i, c in enumerate(clips)]


def _first_speech(
    wav_path: Path,
    t0: float,
    t1: float,
    model: Any,
    get_ts: Any,
) -> float | None:
    segs = _speech_in(wav_path, t0, t1, model, get_ts)
    if not segs:
        return None
    return segs[0][0]


def _last_speech(
    wav_path: Path,
    t0: float,
    t1: float,
    model: Any,
    get_ts: Any,
) -> float | None:
    segs = _speech_in(wav_path, t0, t1, model, get_ts)
    if not segs:
        return None
    return segs[-1][1]


def _walk_speech_end(
    wav_path: Path,
    start_t: float,
    limit: float,
    model: Any,
    get_ts: Any,
    lookahead: float,
) -> float:
    """Keep extending while VAD hears speech, up to the next replica."""
    end = start_t
    for _ in range(16):
        if end >= limit - 0.05:
            break
        found = _last_speech(
            wav_path,
            max(start_t, end - 0.2),
            min(end + lookahead, limit),
            model,
            get_ts,
        )
        if found is None or found <= end + 0.04:
            break
        end = min(found, limit)
    return end


def _speech_in(
    wav_path: Path,
    t0: float,
    t1: float,
    model: Any,
    get_ts: Any,
) -> list[tuple[float, float]]:
    t0 = max(0.0, t0)
    if t1 <= t0 + 0.05:
        return []
    wav = _read_slice(wav_path, t0, t1 - t0)
    if wav is None:
        return []
    try:
        ts = get_ts(
            wav,
            model,
            sampling_rate=16000,
            return_seconds=True,
            min_speech_duration_ms=80,
            min_silence_duration_ms=180,
            speech_pad_ms=80,
            threshold=0.45,
        )
    except TypeError:
        try:
            ts = get_ts(wav, model, sampling_rate=16000)
        except Exception:
            return []
    except Exception:
        return []
    out: list[tuple[float, float]] = []
    for item in ts or []:
        if isinstance(item, dict):
            a = float(item.get("start") or 0)
            b = float(item.get("end") or a)
        else:
            a = float(item[0])
            b = float(item[1])
        out.append((t0 + a, t0 + b))
    return out


def _read_slice(path: Path, start: float, dur: float):
    try:
        import numpy as np
        import soundfile as sf
        import torch
    except Exception:
        return None
    start = max(0.0, start)
    try:
        info = sf.info(str(path))
        sr = int(info.samplerate or 16000)
        frame0 = int(start * sr)
        nframes = max(1, int(dur * sr))
        audio, file_sr = sf.read(str(path), start=frame0, frames=nframes, dtype="float32", always_2d=False)
    except Exception:
        return None
    if audio is None or getattr(audio, "size", 0) < 160:
        return None
    if getattr(audio, "ndim", 1) > 1:
        audio = audio.mean(axis=1)
    sr = int(file_sr or 16000)
    if sr != 16000:
        n = int(len(audio) * 16000 / sr)
        if n < 160:
            return None
        idx = np.linspace(0, len(audio) - 1, n)
        audio = np.interp(idx, np.arange(len(audio)), audio).astype("float32")
    return torch.from_numpy(audio)
