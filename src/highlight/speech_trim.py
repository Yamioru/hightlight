from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from highlight.config import (
    ASR_COMPUTE_TYPE,
    ASR_DEVICE_DEFAULT,
    BOOKEND_KINDS,
    EDGE_FADE_SEC,
    EDGE_SILENCE_SEC,
    GENERIC_TOPIC_TAGS,
    MAX_INTERNAL_SILENCE_SEC,
    SHORT_INTERNAL_SILENCE_SEC,
    SPLIT_KEEP_PAUSE_SEC,
    WHISPER_MODEL_DEFAULT,
    WORD_END_SLACK,
    format_ts_short,
)
from highlight.models import Cue, HighlightClip, ShortPlan, Utterance
from highlight.snap import clamp_clip_overlaps, edge_text

ProgressCb = Callable[[str], None] | None

_NO_SPLIT = BOOKEND_KINDS
_MIN_PIECE_SEC = 2.4
_CUE_WINDOW_PAD = 4.0
_MAX_CUES_IN_PROMPT = 56
_MIN_EDGE_FADE = 0.04
# Whisper often parks one short word across a pause (e.g. «так» 5.6s).
_WORD_OCCUPANCY_MAX_SEC = 1.8
_TRAILING_LOOKAHEAD_SEC = 22.0
_TRAILING_CUE_MAX_SEC = 8.5
_ASIDE_RE = re.compile(r"\b(привет|заходил|не ответил)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Fragment:
    index: int
    start: float
    end: float
    text: str


_SENTENCE_SPLIT_MIN_SEC = 7.0
_SENTENCE_RE = re.compile(r"(?<=[.!?…])\s+(?=[А-ЯA-ZЁ0-9«\"'(])")


def split_long_fragments(
    fragments: list[Fragment], *, min_sec: float = _SENTENCE_SPLIT_MIN_SEC
) -> list[Fragment]:
    """Split coarse ASR bricks (GigaAM ~20 s) into sentence-level pseudo-cues.

    Timings are char-proportional interpolations — good enough for Gemini to
    pick sentence-clean edges; exact word times need Whisper word-snap.
    """
    out: list[Fragment] = []
    for frag in fragments:
        text = (frag.text or "").strip()
        dur = frag.end - frag.start
        if dur < min_sec or not text:
            out.append(frag)
            continue
        parts = [p.strip() for p in _SENTENCE_RE.split(text) if p.strip()]
        if len(parts) < 2:
            out.append(frag)
            continue
        total = sum(len(p) for p in parts)
        cursor = frag.start
        for part in parts:
            share = dur * (len(part) / total)
            out.append(Fragment(index=frag.index, start=cursor, end=cursor + share, text=part))
            cursor += share
    return [replace(f, index=i) for i, f in enumerate(out)]


def _fragments_median_sec(fragments: list[Fragment]) -> float:
    durs = sorted(f.end - f.start for f in fragments)
    if not durs:
        return 0.0
    return durs[len(durs) // 2]


def load_cues(work: Path) -> list[Cue]:
    for path in (
        work / "cues.json",
        work / "asr" / "cues_enriched.json",
        work / "asr" / "cues.json",
    ):
        if not path.is_file():
            continue
        loaded = _cues_from_path(path)
        if loaded:
            return loaded
    return []


def _cues_from_path(path: Path) -> list[Cue]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(raw, list):
        return []
    out: list[Cue] = []
    for row in raw:
        if not isinstance(row, dict):
            continue
        try:
            start = float(row.get("start") or 0)
            end = float(row.get("end") or 0)
        except (TypeError, ValueError):
            continue
        text = str(row.get("text") or "").strip()
        if end <= start or not text:
            continue
        out.append(
            Cue(
                start=start,
                end=end,
                text=text,
                speaker=str(row.get("speaker") or "unknown"),
                events=list(row.get("events") or []),
            )
        )
    out.sort(key=lambda c: (c.start, c.end))
    return out


def fragments_from_cues(cues: list[Cue]) -> list[Fragment]:
    return [
        Fragment(index=i, start=c.start, end=c.end, text=c.text)
        for i, c in enumerate(cues)
    ]


def fragments_from_utterances(utterances: list[Utterance]) -> list[Fragment]:
    return [
        Fragment(index=i, start=u.start, end=u.end, text=u.text)
        for i, u in enumerate(utterances)
    ]


def fragments_for_work(work: Path, utterances: list[Utterance]) -> list[Fragment]:
    cues = load_cues(work)
    if cues:
        return split_long_fragments(fragments_from_cues(cues))
    return split_long_fragments(fragments_from_utterances(utterances))


def fragments_in_window(
    fragments: list[Fragment],
    start: float,
    end: float,
    *,
    pad: float = _CUE_WINDOW_PAD,
) -> list[Fragment]:
    lo = start - pad
    hi = end + pad
    return [f for f in fragments if f.end > lo and f.start < hi]


_TOPIC_STOP = frozenset(
    {
        "как",
        "что",
        "это",
        "для",
        "про",
        "или",
        "его",
        "ее",
        "они",
        "она",
        "был",
        "была",
        "этот",
        "эта",
        "там",
        "тут",
        "вот",
        "уже",
        "еще",
        "меня",
        "мне",
        "тебе",
        "когда",
        "после",
        "перед",
        "очень",
        "просто",
        "короче",
        "вообще",
        "типа",
        "надо",
        "центр",
        "встать",
        "назад",
        "тогда",
        "хотел",
        "сделать",
        "знаете",
        "надеюсь",
        "юмор",
        "игры",
        "игра",
        "гейминг",
        "видео",
        "момент",
        "момента",
        "воспоминания",
        "ситуацию",
        "ситуация",
        "познания",
    }
) | {tag.casefold().replace("ё", "е") for tag in GENERIC_TOPIC_TAGS}

_TOPIC_ALIASES = {
    "magazine": ("магазин", "мегазин", "мэгазин"),
    "minecraft": ("майнкрафт", "майнкрафте"),
    "майнкрафт": ("minecraft", "майнкрафте"),
    "майнкрафте": ("minecraft", "майнкрафт"),
}


def _norm_topic_token(text: str) -> str:
    return re.sub(r"[^a-zа-я0-9]+", "", (text or "").casefold().replace("ё", "е"))


def topic_keys(*parts: str) -> set[str]:
    keys: set[str] = set()
    for part in parts:
        for raw in re.findall(r"[A-Za-zА-Яа-яЁё0-9]+", part or ""):
            tok = _norm_topic_token(raw)
            if len(tok) < 4 or tok in _TOPIC_STOP:
                continue
            keys.add(tok)
            for alias in _TOPIC_ALIASES.get(tok, ()):
                keys.add(alias)
    return keys


def _token_hits_topic(word: str, keys: set[str]) -> bool:
    tok = _norm_topic_token(word)
    if len(tok) < 3:
        return False
    for key in keys:
        if tok == key:
            return True
        if len(key) >= 5 and (key in tok or tok in key):
            return True
    return False


def topic_hit_count(text: str, keys: set[str]) -> int:
    if not keys:
        return 0
    return sum(
        1
        for raw in re.findall(r"[A-Za-zА-Яа-яЁё0-9]+", text or "")
        if _token_hits_topic(raw, keys)
    )


def trim_story_to_topic(
    clip: HighlightClip,
    fragments: list[Fragment],
    topic: str,
    *,
    max_sec: float = 59.0,
    min_sec: float = 8.0,
    words: list[dict[str, Any]] | None = None,
) -> HighlightClip:
    """Keep the cue span that actually matches the short's title/CTA, not the lead-in."""
    keys = topic_keys(topic)
    local = fragments_in_window(
        fragments, clip.start, clip.end + _TRAILING_LOOKAHEAD_SEC, pad=0.15
    )
    if not local or not keys:
        return _cap_story_duration(clip, max_sec)
    scores = [topic_hit_count(f.text, keys) for f in local]
    core = [
        i
        for i, frag in enumerate(local)
        if frag.start < clip.end + 0.2 and frag.end > clip.start - 0.2 and scores[i]
    ]
    if not core:
        return _cap_story_duration(clip, max_sec)
    lo = core[0]
    hi = core[-1]
    if lo > 0:
        prev = local[lo - 1]
        prev_dur = prev.end - prev.start
        if prev.end >= local[lo].start - 1.0 and 6.0 <= prev_dur <= 22.0:
            lo -= 1
    extra_limit = clip.end + _TRAILING_LOOKAHEAD_SEC
    while hi + 1 < len(local):
        nxt = local[hi + 1]
        if nxt.start > extra_limit or _ASIDE_RE.search(nxt.text or ""):
            break
        if nxt.start <= local[hi].end + 1.0 and (nxt.end - nxt.start) <= _TRAILING_CUE_MAX_SEC:
            hi += 1
        else:
            break
    start = max(clip.start, local[lo].start)
    end = local[hi].end
    if end - start < min(min_sec, clip.duration) * 0.6:
        return _cap_story_duration(clip, max_sec)
    out = replace(clip, start=start, end=end)
    debug = dict(out.edge_debug or {})
    debug["topic_core"] = True
    debug["topic_start"] = round(start, 3)
    debug["topic_end"] = round(end, 3)
    out = replace(out, edge_debug=debug)
    if words:
        out = snap_story_start_to_topic(out, words, topic)
    return _cap_story_duration(out, max_sec, keep_end=True)


def snap_story_start_to_topic(
    clip: HighlightClip,
    words: list[dict[str, Any]],
    topic: str,
    *,
    look_sec: float = 16.0,
    max_pad_sec: float = 2.2,
) -> HighlightClip:
    """Move the cut to the first topic word so a mixed cue doesn't keep the previous beat."""
    keys = topic_keys(topic)
    if not keys or not words:
        return clip
    window = [
        w
        for w in words
        if float(w.get("end") or 0) > clip.start - 0.05
        and float(w.get("start") or 0) < clip.start + look_sec
    ]
    first: dict[str, Any] | None = None
    for w in window:
        if _token_hits_topic(str(w.get("text") or ""), keys):
            first = w
            break
    if first is None:
        return clip
    onset = float(first.get("start") or clip.start)
    ordered = sorted(window, key=lambda w: float(w.get("start") or 0))
    new_start = onset
    for w in reversed(ordered):
        ws = float(w.get("start") or 0)
        we = float(w.get("end") or 0)
        if we > onset + 0.05:
            continue
        if new_start - we >= 0.45:
            break
        if onset - ws > max_pad_sec:
            break
        new_start = max(clip.start, ws)
    new_start = max(clip.start, min(new_start, onset))
    if clip.end - new_start < 2.4:
        return clip
    debug = dict(clip.edge_debug or {})
    debug["topic_word_start"] = round(new_start, 3)
    return replace(clip, start=new_start, edge_debug=debug)


def snap_story_end_to_words(
    clip: HighlightClip,
    words: list[dict[str, Any]],
    *,
    occupancy_sec: float = 1.8,
) -> HighlightClip:
    """Extend the cut to the real end of the last word so Whisper cue bounds don't chop it."""
    last: dict[str, Any] | None = None
    for w in words:
        try:
            start = float(w.get("start") or 0)
            end = float(w.get("end") or 0)
        except (TypeError, ValueError):
            continue
        if end <= start or end - start > occupancy_sec:
            continue
        if start >= clip.end:
            continue
        if end < clip.end - 1.5:
            continue
        if last is None or end > float(last.get("end") or 0):
            last = w
    if last is None:
        return clip
    speech_end = float(last["end"])
    debug = dict(clip.edge_debug or {})
    debug["speech_end"] = speech_end
    debug["topic_word_end"] = round(speech_end, 3)
    return replace(clip, end=max(clip.end, speech_end), edge_debug=debug)


def complete_trailing_thought(
    clip: HighlightClip,
    words: list[dict[str, Any]],
    *,
    occupancy_sec: float = 1.8,
    gap_sec: float = SHORT_INTERNAL_SILENCE_SEC,
    max_burst_sec: float = 12.0,
    min_burst_sec: float = 1.2,
    stub_sec: float = 1.0,
) -> HighlightClip:
    """Keep a short punchline after a pause so the last sentence is not cut off.

    Groq often parks the reaction in a 20s+ cue, so topic-trim stops at the
    previous cue. Word timestamps show a compact burst after the hole — take
    that one burst, not the next ramble.
    """
    compact: list[tuple[float, float]] = []
    for w in words:
        try:
            start = float(w.get("start") or 0)
            end = float(w.get("end") or 0)
        except (TypeError, ValueError):
            continue
        if end <= start or end - start > occupancy_sec:
            continue
        compact.append((start, end))
    compact.sort()
    if not compact:
        return clip
    bursts: list[list[tuple[float, float]]] = [[compact[0]]]
    for start, end in compact[1:]:
        if start - bursts[-1][-1][1] > gap_sec:
            bursts.append([(start, end)])
        else:
            bursts[-1].append((start, end))

    def _dur(burst: list[tuple[float, float]]) -> float:
        return burst[-1][1] - burst[0][0]

    idx = None
    for i, burst in enumerate(bursts):
        if any(start < clip.end for start, _end in burst):
            idx = i
    if idx is None:
        return clip
    new_end = max(clip.end, bursts[idx][-1][1])
    for burst in bursts[idx + 1 :]:
        dur = _dur(burst)
        if dur < stub_sec:
            continue
        if dur > max_burst_sec or dur < min_burst_sec:
            break
        new_end = burst[-1][1]
        break
    if new_end <= clip.end + 0.04:
        return clip
    debug = dict(clip.edge_debug or {})
    debug["trailing_thought_end"] = round(new_end, 3)
    debug["speech_end"] = new_end
    return replace(clip, end=new_end, edge_debug=debug)


def _cap_story_duration(
    clip: HighlightClip,
    max_sec: float,
    *,
    keep_end: bool = True,
) -> HighlightClip:
    if max_sec <= 0 or clip.duration <= max_sec + 0.05:
        return clip
    if keep_end:
        start = max(clip.start, clip.end - max_sec)
        return replace(clip, start=start)
    return replace(clip, end=clip.start + max_sec)


def _fade_for_pad(pad: float) -> float:
    return min(EDGE_FADE_SEC, max(_MIN_EDGE_FADE, pad))


def pad_speech_edges(
    start: float,
    end: float,
    fragments: list[Fragment],
    *,
    lo: float = 0.0,
    hi: float | None = None,
) -> tuple[float, float, float, float, float, float]:
    """Return (start, end, fade_in, fade_out, speech_start, speech_end).

    Fade lives only in the pad before/after wanted speech, never on the word.
    Neighbor cues measure the pause; they are not kept as extra speech.
    """
    inside = [f for f in fragments if f.end > start + 0.02 and f.start < end - 0.02]
    if not inside:
        fade = _fade_for_pad(EDGE_FADE_SEC)
        return start, end, fade, fade, start, end
    first, last = inside[0], inside[-1]
    speech_start, speech_end = first.start, last.end
    prev = _prev_fragment(fragments, first)
    nxt = _next_fragment(fragments, last)

    if prev is None or first.start - prev.end >= EDGE_SILENCE_SEC:
        new_start = first.start - EDGE_SILENCE_SEC
    else:
        new_start = (prev.end + first.start) / 2.0

    if nxt is None or nxt.start - last.end >= EDGE_SILENCE_SEC:
        new_end = last.end + EDGE_SILENCE_SEC
    else:
        new_end = (last.end + nxt.start) / 2.0

    new_start = max(lo, new_start)
    if hi is not None:
        new_end = min(hi, new_end)
    if new_end - new_start < 0.5:
        fade_in = _fade_for_pad(speech_start - start)
        fade_out = _fade_for_pad(end - speech_end)
        return start, end, fade_in, fade_out, speech_start, speech_end
    fade_in = _fade_for_pad(speech_start - new_start)
    fade_out = _fade_for_pad(new_end - speech_end)
    return new_start, new_end, fade_in, fade_out, speech_start, speech_end


def clamp_fades_to_speech(clips: list[HighlightClip]) -> list[HighlightClip]:
    """Keep afade inside the pad; if the cut sits on a word, use a click fade."""
    for clip in clips:
        if clip.kind in _NO_SPLIT:
            continue
        debug = dict(clip.edge_debug or {})
        raw_start = debug.get("speech_start")
        raw_end = debug.get("speech_end")
        try:
            speech_start = float(raw_start) if raw_start is not None else clip.start
            speech_end = float(raw_end) if raw_end is not None else clip.end
        except (TypeError, ValueError):
            speech_start, speech_end = clip.start, clip.end
        debug["speech_start"] = speech_start
        debug["speech_end"] = speech_end
        debug["fade_in"] = _fade_for_pad(speech_start - clip.start)
        debug["fade_out"] = _fade_for_pad(clip.end - speech_end)
        clip.edge_debug = debug
    return clips


def apply_keep_span(
    fragments: list[Fragment],
    first: int,
    last: int,
) -> list[Fragment]:
    if not fragments:
        return []
    first = max(0, min(int(first), len(fragments) - 1))
    last = max(first, min(int(last), len(fragments) - 1))
    return fragments[first : last + 1]


def paint_edge_fades(
    clips: list[HighlightClip],
    fragments: list[Fragment],
) -> list[HighlightClip]:
    """Tighten story edges to 1s silence / mid-gap without calling Gemini."""
    out: list[HighlightClip] = []
    for clip in clips:
        if clip.kind in _NO_SPLIT:
            out.append(clip)
            continue
        start, end, fade_in, fade_out, speech_start, speech_end = pad_speech_edges(
            clip.start, clip.end, fragments
        )
        debug = dict(clip.edge_debug or {})
        debug["fade_in"] = fade_in
        debug["fade_out"] = fade_out
        debug["speech_start"] = speech_start
        debug["speech_end"] = speech_end
        out.append(replace(clip, start=start, end=end, edge_debug=debug))
    return out


def split_clips_on_silence(
    clips: list[HighlightClip],
    fragments: list[Fragment],
    *,
    max_silence_sec: float | None = None,
) -> list[HighlightClip]:
    if not clips:
        return []
    gap = MAX_INTERNAL_SILENCE_SEC if max_silence_sec is None else max_silence_sec
    out: list[HighlightClip] = []
    for clip in clips:
        if clip.kind in _NO_SPLIT:
            out.append(clip)
            continue
        out.extend(_split_one(clip, fragments, max_silence_sec=gap))
    return clamp_clip_overlaps(out)


def split_clips_on_local_speech(
    clips: list[HighlightClip],
    wav_path: Path | None,
    fallback: list[Fragment],
    *,
    model_size: str = WHISPER_MODEL_DEFAULT,
    device: str = ASR_DEVICE_DEFAULT,
    compute_type: str = ASR_COMPUTE_TYPE,
    on_progress: ProgressCb = None,
    max_silence_sec: float | None = None,
) -> list[HighlightClip]:
    """Re-transcribe each Gemini clip; split true silence, keep laughs/vocals."""
    if not clips:
        return []
    gap = MAX_INTERNAL_SILENCE_SEC if max_silence_sec is None else max_silence_sec
    if wav_path is None or not wav_path.is_file():
        return split_clips_on_silence(clips, fallback, max_silence_sec=gap)
    from highlight.asr_local import transcribe_window_words
    from highlight.vad_snap import speech_segments

    kw = {
        "model_size": model_size,
        "device": device,
        "compute_type": compute_type,
    }
    out: list[HighlightClip] = []
    work = [
        c
        for c in clips
        if c.kind not in _NO_SPLIT and c.duration >= gap + _MIN_PIECE_SEC
    ]
    n_work = len(work)
    done = 0
    for clip in clips:
        if clip.kind in _NO_SPLIT:
            out.append(clip)
            continue
        if clip.duration < gap + _MIN_PIECE_SEC:
            out.append(clip)
            continue
        done += 1
        started = time.perf_counter()
        try:
            words = transcribe_window_words(wav_path, clip.start, clip.end, **kw)
        except Exception:
            words = []
        if on_progress:
            from highlight.config import current_asr_engine

            label = "GigaAM" if current_asr_engine() == "gigaam" else "Whisper"
            on_progress(
                f"точный {label} внутри клипа {done}/{n_work} "
                f"{format_ts_short(clip.start)}–{format_ts_short(clip.end)} "
                f"{time.perf_counter() - started:.1f}с"
            )
        try:
            vocals = speech_segments(wav_path, clip.start, clip.end)
        except Exception:
            vocals = []
        if vocals:
            pieces = _split_on_vad(clip, words, vocals, max_silence_sec=gap)
        else:
            local = _busy_fragments(words, [])
            if not local:
                local = [
                    f
                    for f in fallback
                    if f.end > clip.start + 0.05 and f.start < clip.end - 0.05
                ]
            pieces = _split_one(clip, local, max_silence_sec=gap) if local else [clip]
        out.extend(pieces)
    return clamp_clip_overlaps(out)


def snap_clip_to_words(
    clip: HighlightClip,
    words: list[dict[str, Any]] | list[Fragment],
) -> HighlightClip:
    """If a cut sits inside a word, move it to word.start / word.end."""
    spans = _as_spans(words)
    start, end = _nudge_off_spans(clip.start, clip.end, spans)
    if abs(start - clip.start) < 0.001 and abs(end - clip.end) < 0.001:
        return clip
    if end - start < _MIN_PIECE_SEC:
        return clip
    debug = dict(clip.edge_debug or {})
    debug["word_snap"] = True
    return replace(clip, start=start, end=end, edge_debug=debug)


def _busy_fragments(
    words: list[dict[str, Any]],
    vad_spans: list[tuple[float, float]],
) -> list[Fragment]:
    """VAD occupancy plus words (veto). Tiny holes merge; long holes stay for split."""
    spans: list[tuple[float, float, str]] = []
    for row in words:
        try:
            start = float(row.get("start") or 0)
            end = float(row.get("end") or 0)
        except (TypeError, ValueError):
            continue
        text = str(row.get("text") or "").strip()
        if end <= start:
            continue
        spans.append((start, end, text))
    for start, end in vad_spans:
        if end - start < 0.08:
            continue
        spans.append((float(start), float(end), "[vocal]"))
    if not spans:
        return []
    spans.sort(key=lambda s: (s[0], s[1]))
    merged: list[tuple[float, float, str]] = [spans[0]]
    for start, end, text in spans[1:]:
        ps, pe, pt = merged[-1]
        if start <= pe + 0.35:
            label = pt if pt and pt != "[vocal]" else text
            merged[-1] = (ps, max(pe, end), label)
        else:
            merged.append((start, end, text))
    return [
        Fragment(index=i, start=s, end=e, text=t)
        for i, (s, e, t) in enumerate(merged)
    ]


def trim_highlight_clips(
    clips: list[HighlightClip],
    fragments: list[Fragment],
    *,
    on_progress: ProgressCb = None,
) -> list[HighlightClip]:
    mids = [(i, clip) for i, clip in enumerate(clips) if clip.kind not in _NO_SPLIT]
    if not mids:
        return clips
    windows, local_lists = _windows_for_clips([clip for _, clip in mids], fragments)
    if on_progress:
        on_progress(f"края по теме: {len(windows)} клипов…")
    spans = _topic_spans(windows, on_progress=on_progress)
    out = list(clips)
    for (idx, clip), local, span in zip(mids, local_lists, spans):
        out[idx] = _apply_topic_to_clip(clip, local, span, fragments)
    return out


def trim_short_plans(
    plans: list[ShortPlan],
    fragments: list[Fragment],
    *,
    on_progress: ProgressCb = None,
) -> list[ShortPlan]:
    windows: list[dict[str, Any]] = []
    local_lists: list[list[Fragment]] = []
    for plan in plans:
        story = plan.story
        if story is None:
            local_lists.append([])
            windows.append({"topic": plan.title or "", "cues": []})
            continue
        local = _cap_fragments(fragments_in_window(fragments, story.start, story.end))
        local_lists.append(local)
        topic = " ".join(
            p
            for p in (plan.title, plan.cta, plan.reason, story.hook, story.reason)
            if p
        )
        windows.append(
            {
                "topic": topic.strip(),
                "cues": [
                    {
                        "id": j,
                        "start": round(f.start, 2),
                        "end": round(f.end, 2),
                        "text": (f.text or "")[:180],
                    }
                    for j, f in enumerate(local)
                ],
            }
        )
    if on_progress:
        on_progress("шортсы: уточняю края по кускам речи…")
    spans = _topic_spans(windows, on_progress=on_progress)
    out: list[ShortPlan] = []
    for plan, local, span in zip(plans, local_lists, spans):
        if plan.story is None or not local:
            out.append(plan)
            continue
        story = _apply_topic_to_clip(plan.story, local, span, fragments)
        out.append(replace(plan, story=story))
    return out


def refine_short_plans(
    plans: list[ShortPlan],
    fragments: list[Fragment],
    *,
    on_progress: ProgressCb = None,
) -> list[ShortPlan]:
    pending_idx = []
    for i, plan in enumerate(plans):
        story = plan.story
        if story is None:
            continue
        debug = story.edge_debug or {}
        if not debug.get("topic_trim"):
            pending_idx.append(i)
            continue
        # Перетрим, если с прошлого раза куски стали заметно мельче
        # (например, 20-секундные кирпичи GigaAM → предложения).
        old_med = float(debug.get("topic_trim_cue_med") or 0.0)
        local = fragments_in_window(fragments, story.start, story.end)
        new_med = _fragments_median_sec(local)
        if new_med and (not old_med or old_med - new_med > 1.5):
            pending_idx.append(i)
    if pending_idx:
        pending = [plans[i] for i in pending_idx]
        trimmed = trim_short_plans(pending, fragments, on_progress=on_progress)
        out = list(plans)
        for i, plan in zip(pending_idx, trimmed):
            out[i] = plan
    else:
        out = list(plans)
    for plan in out:
        if plan.story is not None:
            clamp_fades_to_speech([plan.story])
    return out


def _windows_for_clips(
    clips: list[HighlightClip],
    fragments: list[Fragment],
) -> tuple[list[dict[str, Any]], list[list[Fragment]]]:
    windows: list[dict[str, Any]] = []
    local_lists: list[list[Fragment]] = []
    for clip in clips:
        local = _cap_fragments(fragments_in_window(fragments, clip.start, clip.end))
        local_lists.append(local)
        windows.append(
            {
                "topic": f"{clip.hook or ''} {clip.reason or ''}".strip() or clip.kind,
                "cues": [
                    {
                        "id": j,
                        "start": round(f.start, 2),
                        "end": round(f.end, 2),
                        "text": (f.text or "")[:180],
                    }
                    for j, f in enumerate(local)
                ],
            }
        )
    return windows, local_lists


def _apply_topic_to_clip(
    clip: HighlightClip,
    local: list[Fragment],
    span: tuple[int, int] | None,
    all_fragments: list[Fragment],
) -> HighlightClip:
    pool = all_fragments or local
    if span is not None and local:
        kept = apply_keep_span(local, span[0], span[1])
        if kept:
            start, end, fade_in, fade_out, speech_start, speech_end = pad_speech_edges(
                kept[0].start, kept[-1].end, pool, lo=0.0
            )
        else:
            start, end, fade_in, fade_out, speech_start, speech_end = pad_speech_edges(
                clip.start, clip.end, pool, lo=0.0
            )
            kept = []
    else:
        kept = [f for f in local if f.end > clip.start + 0.02 and f.start < clip.end - 0.02]
        start, end, fade_in, fade_out, speech_start, speech_end = pad_speech_edges(
            clip.start, clip.end, pool, lo=0.0
        )
    debug = dict(clip.edge_debug or {})
    debug["topic_trim"] = True
    debug["topic_trim_cue_med"] = round(_fragments_median_sec(local), 2)
    debug["topic_trim_span"] = [round(start, 3), round(end, 3)]
    debug["fade_in"] = fade_in
    debug["fade_out"] = fade_out
    debug["speech_start"] = speech_start
    debug["speech_end"] = speech_end
    if span is not None:
        debug["keep_first"] = span[0]
        debug["keep_last"] = span[1]
    if kept:
        if len(kept) > 1:
            debug["keep_text"] = kept[0].text[:40] + "…" + kept[-1].text[-40:]
        else:
            debug["keep_text"] = kept[0].text[:80]
    uts = [
        Utterance(id=f.index, start=f.start, end=f.end, text=f.text) for f in pool
    ]
    return replace(
        clip,
        start=start,
        end=end,
        edge_debug=debug,
        edge_text=edge_text(uts, start, end) if uts else clip.edge_text,
    )


def _split_one(
    clip: HighlightClip,
    fragments: list[Fragment],
    *,
    max_silence_sec: float = MAX_INTERNAL_SILENCE_SEC,
) -> list[HighlightClip]:
    speech = [
        f
        for f in fragments
        if f.end > clip.start + 0.05 and f.start < clip.end - 0.05
    ]
    speech.sort(key=lambda f: (f.start, f.end))
    if len(speech) < 2:
        return [clip]
    groups: list[list[Fragment]] = [[speech[0]]]
    for frag in speech[1:]:
        gap = frag.start - max(f.end for f in groups[-1])
        if gap > max_silence_sec:
            groups.append([frag])
        else:
            groups[-1].append(frag)
    groups = _merge_tiny_groups(groups, max_silence_sec=max_silence_sec)
    orig_start = speech[0].start
    if not groups:
        return [clip]
    span_groups = [[(f.start, f.end) for f in group] for group in groups]
    if len(groups) < 2:
        if groups[0][0].start - orig_start > 2.0:
            return _pieces_from_span_groups(clip, span_groups, _as_spans(speech)) or [clip]
        return [clip]
    return _pieces_from_span_groups(clip, span_groups, _as_spans(speech))


def _split_on_vad(
    clip: HighlightClip,
    words: list[dict[str, Any]],
    vad_spans: list[tuple[float, float]],
    *,
    max_silence_sec: float = MAX_INTERNAL_SILENCE_SEC,
) -> list[HighlightClip]:
    """Split only true VAD holes ≥ threshold with no word in the gap."""
    vad = _merge_time_spans(
        [(float(s), float(e)) for s, e in vad_spans if e - s >= 0.08]
    )
    vad = [
        (s, e)
        for s, e in vad
        if e > clip.start + 0.05 and s < clip.end - 0.05
    ]
    word_spans = _as_spans(words)
    if not vad:
        local = _busy_fragments(words, [])
        return _split_one(clip, local, max_silence_sec=max_silence_sec) if local else [clip]
    first_speech = vad[0][0]
    groups: list[list[tuple[float, float]]] = [[vad[0]]]
    for span in vad[1:]:
        gap_lo = max(p[1] for p in groups[-1])
        gap_hi = span[0]
        if (gap_hi - gap_lo) > max_silence_sec and not _span_hits(
            word_spans, gap_lo, gap_hi
        ):
            groups.append([span])
        else:
            groups[-1].append(span)
    groups = _merge_tiny_span_groups(groups, max_silence_sec=max_silence_sec)
    if not groups:
        return [clip]
    if len(groups) < 2:
        if groups[0][0][0] - first_speech > 2.0:
            return _pieces_from_span_groups(clip, groups, word_spans) or [clip]
        return [clip]
    return _pieces_from_span_groups(clip, groups, word_spans)


def _pieces_from_span_groups(
    clip: HighlightClip,
    groups: list[list[tuple[float, float]]],
    snap_spans: list[tuple[float, float]],
) -> list[HighlightClip]:
    pieces: list[HighlightClip] = []
    n = len(groups)
    for gi, group in enumerate(groups):
        g_start = min(s for s, _ in group)
        g_end = max(e for _, e in group)
        speech_end = g_end + WORD_END_SLACK
        start = max(clip.start, g_start - SPLIT_KEEP_PAUSE_SEC)
        if gi == n - 1:
            end = clip.end
        else:
            end = min(clip.end, speech_end + SPLIT_KEEP_PAUSE_SEC)
        start, end = _nudge_off_spans(start, end, snap_spans)
        if end - start < _MIN_PIECE_SEC:
            continue
        debug = dict(clip.edge_debug or {})
        debug["speech_start"] = g_start
        debug["speech_end"] = speech_end
        debug["fade_in"] = _fade_for_pad(g_start - start)
        debug["fade_out"] = _fade_for_pad(end - speech_end)
        if gi > 0:
            debug["join"] = "skip"
        pieces.append(replace(clip, start=start, end=end, edge_debug=debug))
    return pieces or [clip]


def _as_spans(
    words: list[dict[str, Any]] | list[Fragment] | None,
) -> list[tuple[float, float]]:
    spans: list[tuple[float, float]] = []
    for w in words or []:
        if isinstance(w, Fragment):
            start, end = w.start, w.end
        elif isinstance(w, dict):
            try:
                start = float(w.get("start") or 0)
                end = float(w.get("end") or 0)
            except (TypeError, ValueError):
                continue
        else:
            continue
        if end > start:
            spans.append((start, end))
    return spans


def _nudge_off_spans(
    start: float, end: float, spans: list[tuple[float, float]]
) -> tuple[float, float]:
    new_start, new_end = start, end
    for s, e in spans:
        if e - s > _WORD_OCCUPANCY_MAX_SEC:
            continue
        if s + 0.02 < new_start < e - 0.03:
            new_start = s
        if s + 0.03 < new_end < e - 0.02:
            new_end = e
    if new_end - new_start < _MIN_PIECE_SEC:
        return start, end
    return new_start, new_end


def _span_hits(spans: list[tuple[float, float]], lo: float, hi: float) -> bool:
    """True if a compact word sits in the gap. Stretched Whisper timestamps do not veto."""
    return any(
        e - s <= _WORD_OCCUPANCY_MAX_SEC and e > lo + 0.05 and s < hi - 0.05
        for s, e in spans
    )


def _merge_time_spans(
    spans: list[tuple[float, float]], join: float = 0.35
) -> list[tuple[float, float]]:
    if not spans:
        return []
    ordered = sorted(spans)
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        ps, pe = merged[-1]
        if start <= pe + join:
            merged[-1] = (ps, max(pe, end))
        else:
            merged.append((start, end))
    return merged


def _merge_tiny_span_groups(
    groups: list[list[tuple[float, float]]],
    *,
    max_silence_sec: float = MAX_INTERNAL_SILENCE_SEC,
) -> list[list[tuple[float, float]]]:
    if len(groups) < 2:
        return groups
    merged: list[list[tuple[float, float]]] = [list(groups[0])]
    for group in groups[1:]:
        dur = max(e for _, e in group) - min(s for s, _ in group)
        gap = min(s for s, _ in group) - max(e for _, e in merged[-1])
        if dur < _MIN_PIECE_SEC and gap <= max_silence_sec:
            merged[-1].extend(group)
        elif dur < _MIN_PIECE_SEC:
            continue
        else:
            merged.append(list(group))
    if len(merged) >= 2:
        first_dur = max(e for _, e in merged[0]) - min(s for s, _ in merged[0])
        if first_dur < _MIN_PIECE_SEC:
            rest_dur = sum(
                max(e for _, e in g) - min(s for s, _ in g) for g in merged[1:]
            )
            if rest_dur >= _MIN_PIECE_SEC:
                merged = merged[1:]
            else:
                merged[1] = merged[0] + merged[1]
                merged = merged[1:]
    return merged


def _merge_tiny_groups(
    groups: list[list[Fragment]],
    *,
    max_silence_sec: float = MAX_INTERNAL_SILENCE_SEC,
) -> list[list[Fragment]]:
    if len(groups) < 2:
        return groups
    merged: list[list[Fragment]] = [list(groups[0])]
    for group in groups[1:]:
        dur = max(f.end for f in group) - group[0].start
        gap = group[0].start - max(f.end for f in merged[-1])
        if dur < _MIN_PIECE_SEC and gap <= max_silence_sec:
            merged[-1].extend(group)
        elif dur < _MIN_PIECE_SEC:
            continue
        else:
            merged.append(list(group))
    if len(merged) >= 2:
        first_dur = max(f.end for f in merged[0]) - merged[0][0].start
        if first_dur < _MIN_PIECE_SEC:
            rest_dur = sum(
                max(f.end for f in g) - g[0].start for g in merged[1:]
            )
            if rest_dur >= _MIN_PIECE_SEC:
                merged = merged[1:]
            else:
                merged[1] = merged[0] + merged[1]
                merged = merged[1:]
    return merged


def _prev_fragment(fragments: list[Fragment], current: Fragment) -> Fragment | None:
    earlier = [
        f
        for f in fragments
        if f.end <= current.start + 0.03 and f.index != current.index
    ]
    if not earlier:
        return None
    return max(earlier, key=lambda f: f.end)


def _next_fragment(fragments: list[Fragment], current: Fragment) -> Fragment | None:
    later = [
        f
        for f in fragments
        if f.start >= current.end - 0.03 and f.index != current.index
    ]
    if not later:
        return None
    return min(later, key=lambda f: f.start)


def _cap_fragments(fragments: list[Fragment], limit: int = _MAX_CUES_IN_PROMPT) -> list[Fragment]:
    if len(fragments) <= limit:
        return fragments
    step = len(fragments) / limit
    picked: list[Fragment] = []
    seen: set[int] = set()
    for i in range(limit):
        idx = min(len(fragments) - 1, int(i * step))
        if idx in seen:
            continue
        seen.add(idx)
        picked.append(fragments[idx])
    if fragments and picked and fragments[-1].index != picked[-1].index:
        picked.append(fragments[-1])
    return picked


def _topic_spans(
    windows: list[dict[str, Any]],
    *,
    on_progress: ProgressCb = None,
) -> list[tuple[int, int] | None]:
    n = len(windows)
    if not n or all(not w.get("cues") for w in windows):
        return [None] * n
    try:
        from highlight.selector import pick_topic_cue_spans

        raw = pick_topic_cue_spans(windows)
    except Exception as exc:
        if on_progress:
            on_progress(f"края по теме: Gemini не ответил ({exc})")
        return [None] * n
    if len(raw) < n:
        raw = list(raw) + [None] * (n - len(raw))
    return raw[:n]
