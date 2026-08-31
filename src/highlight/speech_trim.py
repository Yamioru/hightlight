from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from highlight.config import (
    ASR_COMPUTE_TYPE,
    ASR_DEVICE_DEFAULT,
    BOOKEND_KINDS,
    EDGE_FADE_SEC,
    EDGE_SILENCE_SEC,
    MAX_INTERNAL_SILENCE_SEC,
    SPLIT_KEEP_PAUSE_SEC,
    WHISPER_MODEL_DEFAULT,
)
from highlight.models import Cue, HighlightClip, ShortPlan, Utterance
from highlight.snap import clamp_clip_overlaps, edge_text

ProgressCb = Callable[[str], None] | None

_NO_SPLIT = BOOKEND_KINDS
_MIN_PIECE_SEC = 2.4
_CUE_WINDOW_PAD = 4.0
_MAX_CUES_IN_PROMPT = 56
_MIN_EDGE_FADE = 0.04


@dataclass(frozen=True)
class Fragment:
    index: int
    start: float
    end: float
    text: str


def load_cues(work: Path) -> list[Cue]:
    path = work / "cues.json"
    if not path.is_file():
        return []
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
        return fragments_from_cues(cues)
    return fragments_from_utterances(utterances)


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
) -> list[HighlightClip]:
    if not clips:
        return []
    out: list[HighlightClip] = []
    for clip in clips:
        if clip.kind in _NO_SPLIT:
            out.append(clip)
            continue
        out.extend(_split_one(clip, fragments))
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
) -> list[HighlightClip]:
    """Re-Whisper each Gemini clip; split true silence, keep laughs/vocals."""
    if not clips:
        return []
    if wav_path is None or not wav_path.is_file():
        return split_clips_on_silence(clips, fallback)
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
        if c.kind not in _NO_SPLIT
        and c.duration >= MAX_INTERNAL_SILENCE_SEC + _MIN_PIECE_SEC
    ]
    n_work = len(work)
    done = 0
    for clip in clips:
        if clip.kind in _NO_SPLIT:
            out.append(clip)
            continue
        if clip.duration < MAX_INTERNAL_SILENCE_SEC + _MIN_PIECE_SEC:
            out.append(clip)
            continue
        done += 1
        if on_progress:
            on_progress(f"точный Whisper внутри клипа {done}/{n_work}…")
        try:
            words = transcribe_window_words(wav_path, clip.start, clip.end, **kw)
        except Exception:
            words = []
        try:
            vocals = speech_segments(wav_path, clip.start, clip.end)
        except Exception:
            vocals = []
        local = _busy_fragments(words, vocals)
        if not local:
            local = [
                f
                for f in fallback
                if f.end > clip.start + 0.05 and f.start < clip.end - 0.05
            ]
        out.extend(_split_one(clip, local) if local else [clip])
    return clamp_clip_overlaps(out)


def _busy_fragments(
    words: list[dict[str, Any]],
    vad_spans: list[tuple[float, float]],
) -> list[Fragment]:
    """Words plus non-speech vocals (laugh, mm). Tiny holes merge; 3.5s holes stay."""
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
        on_progress("шортсы: уточняю края по Whisper-кускам…")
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
    pending_idx = [
        i
        for i, plan in enumerate(plans)
        if plan.story is not None
        and not (plan.story.edge_debug or {}).get("topic_trim")
    ]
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


def _split_one(clip: HighlightClip, fragments: list[Fragment]) -> list[HighlightClip]:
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
        gap = frag.start - groups[-1][-1].end
        if gap > MAX_INTERNAL_SILENCE_SEC:
            groups.append([frag])
        else:
            groups[-1].append(frag)
    groups = _merge_tiny_groups(groups)
    if len(groups) < 2:
        return [clip]
    pieces: list[HighlightClip] = []
    for gi, group in enumerate(groups):
        g_start = group[0].start
        g_end = max(f.end for f in group)
        if gi == 0:
            start = clip.start
        else:
            start = max(clip.start, g_start - SPLIT_KEEP_PAUSE_SEC)
        if gi == len(groups) - 1:
            end = clip.end
        else:
            end = min(clip.end, g_end + SPLIT_KEEP_PAUSE_SEC)
        if end - start < _MIN_PIECE_SEC:
            continue
        debug = dict(clip.edge_debug or {})
        debug["speech_start"] = g_start
        debug["speech_end"] = g_end
        debug["fade_in"] = _fade_for_pad(g_start - start)
        debug["fade_out"] = _fade_for_pad(end - g_end)
        if gi > 0:
            debug["join"] = "skip"
        pieces.append(replace(clip, start=start, end=end, edge_debug=debug))
    return pieces or [clip]


def _merge_tiny_groups(groups: list[list[Fragment]]) -> list[list[Fragment]]:
    if len(groups) < 2:
        return groups
    merged: list[list[Fragment]] = [list(groups[0])]
    for group in groups[1:]:
        dur = max(f.end for f in group) - group[0].start
        if dur < _MIN_PIECE_SEC:
            merged[-1].extend(group)
        else:
            merged.append(list(group))
    if len(merged) >= 2:
        first_dur = max(f.end for f in merged[0]) - merged[0][0].start
        if first_dur < _MIN_PIECE_SEC:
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
