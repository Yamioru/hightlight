from __future__ import annotations

import re

from highlight.config import (
    BOOKEND_KINDS,
    BOOKEND_MAX_UTTERANCES,
    BOOKEND_MIN_SEC,
    FAREWELL_MAX_SEC,
    GREETING_MAX_SEC,
    HOOK_CLIP_MAX,
    HOOK_CLIP_MIN,
    HOOK_CLIP_SLACK,
    HOOK_MAX_TOTAL,
    HOOK_MIN_SPEECH_SEC,
    HOOK_MIN_TEXT,
    HOOK_SPEECH_RATIO,
    HOOK_SYLLABLE_BLEED,
    HYPE_FILL_MIN_SEC,
    HYPE_KINDS,
    MIX_HYPE_RATIO,
    NEXT_UTTERANCE_GUARD,
    NEXT_UTTERANCE_MIN,
    PAD_AFTER,
    PAD_BEFORE,
    STORY_CLIP_MAX_SEC,
    STORY_EXTEND_SEC,
    STORY_FILL_MIN_SEC,
    TAIL_SILENCE_GAP,
    TAIL_SILENCE_PAD,
)
from highlight.models import Candidate, HighlightClip, Utterance
from highlight.transcript import is_continuation, utterance_looks_open


def find_utterance_at(utterances: list[Utterance], t: float) -> Utterance | None:
    if not utterances:
        return None
    for u in utterances:
        if u.start - 0.05 <= t <= u.end + 0.05:
            return u
    best = min(utterances, key=lambda u: min(abs(u.start - t), abs(u.end - t)))
    return best


def edge_text(utterances: list[Utterance], start: float, end: float) -> dict[str, str]:
    first = find_utterance_at(utterances, start)
    last = find_utterance_at(utterances, end)
    return {
        "start": (first.text[:80] if first else ""),
        "end": (last.text[-80:] if last else ""),
    }


def next_utterance_after(
    utterances: list[Utterance],
    t: float,
    *,
    exclude_id: int | None = None,
) -> Utterance | None:
    """Next replica at or after t. A line that starts exactly at t still counts.

    Whisper often splits two replicas on the same timestamp (end_a == start_b).
    Requiring start > t + 0.02 skipped that neighbor and the clip ate its first
    syllable.
    """
    later = [
        u
        for u in utterances
        if u.start >= t - 0.001 and (exclude_id is None or u.id != exclude_id)
    ]
    if not later:
        return None
    return min(later, key=lambda u: (u.start, u.id))


def prev_utterance_before(
    utterances: list[Utterance],
    t: float,
    *,
    exclude_id: int | None = None,
) -> Utterance | None:
    earlier = [
        u
        for u in utterances
        if u.end <= t + 0.001 and (exclude_id is None or u.id != exclude_id)
    ]
    if not earlier:
        return None
    return max(earlier, key=lambda u: (u.end, u.id))


def clamp_end_before_next(
    end: float,
    ceil_end: float,
    nxt: Utterance | None,
    *,
    keep_full: bool = True,
    bleed: float = 0.0,
) -> float:
    """Keep the last replica intact; 0.15s gap only if the pause is long enough.

    `bleed` lets the last syllable finish a few ms into the next replica when
    Whisper split two lines on the same timestamp.
    """
    if keep_full:
        end = max(end, ceil_end)
    if nxt is None:
        return end
    gap = nxt.start - ceil_end
    if gap > NEXT_UTTERANCE_GUARD + 0.02:
        return min(end, nxt.start - NEXT_UTTERANCE_GUARD)
    limit = nxt.start - NEXT_UTTERANCE_MIN
    if bleed > 0:
        limit = max(limit, min(nxt.start + bleed, ceil_end + bleed))
    return min(end, max(ceil_end if keep_full else end, limit))


def cap_end_to_utterances(
    start: float,
    end: float,
    utterances: list[Utterance],
    *,
    max_sec: float,
    slack: float = HOOK_CLIP_SLACK,
) -> float:
    """Cut at the last whole replica that fits, never at an arbitrary timestamp."""
    if end - start <= max_sec + slack:
        last = find_utterance_at(utterances, end)
        ceil = last.end if last else end
        return clamp_end_before_next(end, ceil, next_utterance_after(utterances, ceil))
    limit = start + max_sec + slack
    last_ok: Utterance | None = None
    for u in utterances:
        if u.end <= start + 0.02:
            continue
        if u.start >= limit:
            continue
        if u.end <= limit and (last_ok is None or u.end > last_ok.end):
            last_ok = u
    if last_ok is not None:
        e = last_ok.end + PAD_AFTER
        return clamp_end_before_next(
            e, last_ok.end, next_utterance_after(utterances, last_ok.end)
        )
    return min(end, start + max_sec)


def silence_tail_end(utterances: list[Utterance], ceil_end: float) -> float:
    """If the next replica is far, spend up to TAIL_SILENCE_PAD of the pause."""
    nxt = next_utterance_after(utterances, ceil_end)
    if nxt is None:
        return ceil_end + TAIL_SILENCE_PAD
    gap = nxt.start - ceil_end
    if gap > TAIL_SILENCE_GAP:
        extra = min(TAIL_SILENCE_PAD, max(0.0, gap - NEXT_UTTERANCE_GUARD))
        return clamp_end_before_next(ceil_end + extra, ceil_end, nxt)
    return ceil_end


def snap_range(
    utterances: list[Utterance],
    start: float,
    end: float,
    *,
    pad_before: float = PAD_BEFORE,
    pad_after: float = PAD_AFTER,
    stories: bool = False,
    silence_tail: bool = True,
) -> tuple[float, float]:
    if not utterances:
        return max(0.0, start - pad_before), end + pad_after
    first_idx = _index_covering(utterances, start)
    last_idx = _index_covering(utterances, end)
    if last_idx < first_idx:
        last_idx = first_idx

    first_idx = _extend_start(utterances, first_idx, stories=stories)
    last_idx = _extend_thought(utterances, last_idx, stories=stories)
    if last_idx < first_idx:
        last_idx = first_idx
    snapped_start = max(0.0, utterances[first_idx].start - pad_before)
    last_end = utterances[last_idx].end
    snapped_end = last_end + pad_after
    if silence_tail:
        snapped_end = max(snapped_end, silence_tail_end(utterances, last_end))
    nxt = next_utterance_after(utterances, last_end)
    snapped_end = clamp_end_before_next(snapped_end, last_end, nxt)
    if stories:
        snapped_start = max(snapped_start, start - STORY_EXTEND_SEC)
        snapped_end = min(snapped_end, end + STORY_EXTEND_SEC)
        if snapped_end - snapped_start > STORY_CLIP_MAX_SEC:
            snapped_end = cap_end_to_utterances(
                snapped_start, snapped_end, utterances, max_sec=STORY_CLIP_MAX_SEC
            )
    if snapped_end <= snapped_start:
        snapped_end = snapped_start + 1.0
    return snapped_start, snapped_end


def snap_clips(
    clips: list[HighlightClip],
    utterances: list[Utterance],
    *,
    target_sec: float,
    max_sec: float,
    stories: bool = False,
    min_sec: float | None = None,
) -> list[HighlightClip]:
    snapped: list[HighlightClip] = []
    for clip in clips:
        use_story = stories and clip.kind == "story"
        start, end = snap_range(utterances, clip.start, clip.end, stories=use_story)
        snapped.append(
            HighlightClip(
                start=start,
                end=end,
                kind=clip.kind,
                score=clip.score,
                hook=clip.hook,
                reason=clip.reason,
                script=clip.script,
                complete=True,
                protected=clip.protected or clip.kind in BOOKEND_KINDS,
                flavor=clip.flavor,
                edge_text=edge_text(utterances, start, end),
            )
        )
    snapped = merge_neighbors(snapped, gap=2.0, protect_kinds=set(BOOKEND_KINDS))
    snapped = [
        c
        for c in snapped
        if c.kind in BOOKEND_KINDS
        or c.kind in HYPE_KINDS
        or c.duration >= STORY_FILL_MIN_SEC
    ]
    snapped = _fit_budget(
        snapped, target_sec=target_sec, max_sec=max_sec, min_sec=min_sec
    )
    for clip in snapped:
        clip.edge_text = edge_text(utterances, clip.start, clip.end)
        clip.complete = True
        if clip.kind in BOOKEND_KINDS:
            clip.protected = True
    return snapped


def find_hook_punchline(clip: HighlightClip, utterances: list[Utterance]) -> Utterance | None:
    """The one ASR replica that is the hook punchline — not neighbors."""
    if not utterances:
        return None
    cached = clip.edge_debug.get("punch_id")
    if cached is not None:
        for u in utterances:
            if u.id == cached:
                return u
    hook = (clip.hook or "").strip()
    mid = (clip.start + clip.end) / 2
    window = [
        u
        for u in utterances
        if u.end >= clip.start - 2.0
        and u.start <= clip.end + 2.0
        and (u.speech_kind or "original") not in {"game_vo", "chat_read"}
    ]
    if not window:
        return find_utterance_at(utterances, mid) or find_utterance_at(
            utterances, clip.start
        )

    def score(u: Utterance) -> tuple[float, float]:
        text_s = _hook_text_score(hook, u.text)
        overlap = min(clip.end, u.end) - max(clip.start, u.start)
        time_s = 0.5 if overlap > 0.15 else 0.0
        if u.start - 0.15 <= mid <= u.end + 0.15:
            time_s += 1.0
        return (text_s + time_s, -abs((u.start + u.end) / 2 - mid))

    return max(window, key=score)


def _hook_text_score(hook: str, text: str) -> float:
    hw = _hook_words(hook)
    tw = _hook_words(text)
    if not hw or not tw:
        return 0.0
    hay = " ".join(tw)
    needle = " ".join(hw)
    if needle and needle in hay:
        return 4.0
    common = len(set(hw) & set(tw))
    return common / max(len(hw), 1)


def _hook_words(text: str) -> list[str]:
    return re.findall(r"[а-яёa-z0-9]+", (text or "").lower())


def split_hook_phrases(text: str) -> list[str]:
    """Break a long ASR brick into short ripped-phrase candidates."""
    blob = re.sub(r"\s+", " ", (text or "").strip())
    if not blob:
        return []
    chunks = re.split(r"(?<=[.!?…])\s+|(?:\s+[—–-]\s+)", blob)
    phrases: list[str] = []
    for chunk in chunks:
        chunk = chunk.strip(" .,;:—–-")
        words = chunk.split()
        if not words:
            continue
        if len(words) <= 12:
            if len(words) >= 2 or len(chunk) >= 6:
                phrases.append(chunk)
            continue
        for i in range(0, len(words), 7):
            piece = " ".join(words[i : i + 7])
            if len(piece) >= 4:
                phrases.append(piece)
    if not phrases:
        words = blob.split()
        for i in range(0, len(words), 7):
            phrases.append(" ".join(words[i : i + 7]))
    return phrases


def locate_quote(text: str, quote: str) -> tuple[int, int] | None:
    """Character span of quote inside an ASR brick, or None."""
    raw = text or ""
    q = re.sub(r"\s+", " ", (quote or "").strip().strip("«»\"“”'`"))
    if not raw or not q:
        return None
    low = raw.lower()
    ql = q.lower()
    idx = low.find(ql)
    if idx >= 0:
        return idx, idx + len(q)
    words = _hook_words(ql)
    for n in range(len(words), 1, -1):
        for k in range(0, len(words) - n + 1):
            chunk = " ".join(words[k : k + n])
            idx = low.find(chunk)
            if idx >= 0:
                return idx, idx + len(chunk)
    for phrase in split_hook_phrases(raw):
        pl = phrase.lower()
        if pl in ql or ql in pl:
            idx = low.find(pl)
            if idx >= 0:
                return idx, idx + len(phrase)
    return None


def _hook_window(punch: Utterance, clip: HighlightClip) -> tuple[float, float]:
    """Cut a ripped phrase out of a long ASR brick; keep short replicas whole."""
    start = punch.start
    end = punch.end
    dur = end - start
    cap = HOOK_CLIP_MAX + HOOK_CLIP_SLACK
    if dur <= cap:
        return max(0.0, start - PAD_BEFORE), end + PAD_AFTER
    text = punch.text or ""
    needle = (clip.hook or "").strip()
    span = locate_quote(text, needle) if needle else None
    if span is None and text:
        scored = split_hook_phrases(text)
        if scored:
            needle = max(scored, key=lambda p: _hook_text_score(clip.hook, p) + len(p) * 0.001)
            span = locate_quote(text, needle)
    if span is not None and text:
        i0, i1 = span
        n = max(len(text), 1)
        t0 = start + dur * (i0 / n)
        t1 = start + dur * (i1 / n)
        if t1 < t0:
            t0, t1 = t1, t0
        if t1 - t0 < HOOK_CLIP_MIN:
            extra = (HOOK_CLIP_MIN - (t1 - t0)) / 2
            t0 -= extra
            t1 += extra
        if t1 - t0 > HOOK_CLIP_MAX:
            t1 = t0 + HOOK_CLIP_MAX
        t0 = max(start, t0)
        t1 = min(end, max(t0 + 0.35, t1))
        return max(0.0, t0 - PAD_BEFORE), t1 + PAD_AFTER
    return max(0.0, end - HOOK_CLIP_MAX - PAD_BEFORE), end + PAD_AFTER


def snap_hooks(clips: list[HighlightClip], utterances: list[Utterance]) -> list[HighlightClip]:
    """One punchline per hook. Long ASR bricks are trimmed to HOOK_CLIP_MAX."""
    out: list[HighlightClip] = []
    total = 0.0
    for clip in clips:
        punch = find_hook_punchline(clip, utterances)
        if punch is None:
            continue
        start, end = _hook_window(punch, clip)
        long_brick = (punch.end - punch.start) > (HOOK_CLIP_MAX + HOOK_CLIP_SLACK)
        end = clamp_end_before_next(
            end,
            punch.end if not long_brick else end,
            next_utterance_after(utterances, punch.end, exclude_id=punch.id),
            keep_full=not long_brick,
            bleed=HOOK_SYLLABLE_BLEED,
        )
        made = HighlightClip(
            start=start,
            end=end,
            kind="hook",
            score=clip.score,
            hook=clip.hook,
            reason=clip.reason,
            script=clip.script,
            complete=True,
            protected=True,
            flavor=clip.flavor or "funny",
            edge_text=edge_text(utterances, start, end),
            edge_debug={
                **clip.edge_debug,
                "punch_id": punch.id,
                "punch_start": round(punch.start, 3),
                "punch_end": round(punch.end, 3),
            },
        )
        if not hook_has_speech(made, utterances):
            continue
        dur = made.duration
        if total + dur > HOOK_MAX_TOTAL and out:
            break
        out.append(made)
        total += dur
    return out


def hook_has_speech(clip: HighlightClip, utterances: list[Utterance]) -> bool:
    """True if the hook covers a real streamer line, not silence/game VO."""
    inside = [
        u
        for u in utterances
        if u.end >= clip.start - 0.05 and u.start <= clip.end + 0.05
    ]
    speech = [
        u
        for u in inside
        if (u.role or "") in {"streamer", "unknown", ""}
        and (u.speech_kind or "original") not in {"game_vo", "chat_read"}
        and len((u.text or "").strip()) >= HOOK_MIN_TEXT
    ]
    if not speech:
        return False
    spoken = sum(
        max(0.0, min(u.end, clip.end) - max(u.start, clip.start)) for u in speech
    )
    if spoken < HOOK_MIN_SPEECH_SEC:
        return False
    dur = max(clip.duration, 0.01)
    if spoken / dur < HOOK_SPEECH_RATIO:
        return False
    return True


def drop_empty_hooks(
    clips: list[HighlightClip], utterances: list[Utterance]
) -> list[HighlightClip]:
    kept: list[HighlightClip] = []
    for clip in clips:
        if clip.kind == "hook" and not hook_has_speech(clip, utterances):
            continue
        kept.append(clip)
    return kept


def snap_bookend(
    utterances: list[Utterance],
    start: float,
    end: float,
    *,
    max_sec: float,
    max_n: int = BOOKEND_MAX_UTTERANCES,
    min_sec: float = BOOKEND_MIN_SEC,
) -> tuple[float, float]:
    """Hello/bye + a couple of lines. Whole replicas only, no story-length extend."""
    if not utterances:
        return max(0.0, start - PAD_BEFORE), min(end, start + max_sec) + PAD_AFTER
    first_idx = _index_covering(utterances, start)
    last_idx = _index_covering(utterances, end)
    if last_idx < first_idx:
        last_idx = first_idx
    last_idx = min(last_idx, first_idx + max(0, max_n - 1))

    def span(a: int, b: int) -> tuple[float, float]:
        s = max(0.0, utterances[a].start - PAD_BEFORE)
        last_end = utterances[b].end
        e = last_end + PAD_AFTER
        e = clamp_end_before_next(
            e, last_end, next_utterance_after(utterances, last_end)
        )
        if e <= s:
            e = s + 1.0
        return s, e

    s, e = span(first_idx, last_idx)
    while last_idx > first_idx and (e - s) > max_sec:
        last_idx -= 1
        s, e = span(first_idx, last_idx)
    while last_idx < min(len(utterances) - 1, first_idx + max_n - 1) and (e - s) < min_sec:
        nxt_u = utterances[last_idx + 1]
        if nxt_u.start - utterances[last_idx].end > 2.5:
            break
        last_idx += 1
        s, e = span(first_idx, last_idx)
        if (e - s) > max_sec:
            last_idx -= 1
            s, e = span(first_idx, last_idx)
            break
    return s, e


def cap_hype_share(
    clips: list[HighlightClip],
    ratio: float = MIX_HYPE_RATIO,
) -> list[HighlightClip]:
    """Keep hype flashes from eating the stories runtime."""
    hype = [c for c in clips if c.kind in HYPE_KINDS and c.kind != "hook"]
    rest = [c for c in clips if c.kind not in HYPE_KINDS or c.kind == "hook"]
    if not hype:
        return clips

    def tot(xs: list[HighlightClip]) -> float:
        return sum(c.duration for c in xs)

    hype.sort(key=lambda c: c.score)
    while hype and tot(hype) > ratio * max(tot(rest) + tot(hype), 1.0) and len(hype) > 1:
        hype.pop(0)
    out = rest + hype
    out.sort(key=lambda c: c.start)
    return out


def assemble_bookends(
    middle: list[HighlightClip],
    greeting: HighlightClip | list[HighlightClip] | None,
    farewell: HighlightClip | None,
    *,
    target_sec: float,
    max_sec: float,
    min_sec: float | None = None,
    hooks: list[HighlightClip] | None = None,
) -> list[HighlightClip]:
    """hooks → greeting → content → farewell. Budget cuts only the middle."""
    greetings = _as_clip_list(greeting)
    out: list[HighlightClip] = []
    for hook in hooks or []:
        hook.kind = "hook"
        hook.protected = True
        out.append(hook)
    for g in greetings:
        g.kind = "greeting"
        g.protected = True
        out.append(g)
    mid = [c for c in middle if c.kind not in BOOKEND_KINDS]
    if farewell:
        farewell.kind = "farewell"
        farewell.protected = True
    reserved = sum(h.duration for h in (hooks or []))
    reserved += sum(g.duration for g in greetings)
    reserved += farewell.duration if farewell else 0.0
    mid_target = max(60.0, target_sec - reserved)
    mid_max = max(mid_target, max_sec - reserved)
    mid_min = None
    if min_sec is not None:
        mid_min = max(60.0, min_sec - reserved)
    mid = _fit_budget(
        mid, target_sec=mid_target, max_sec=mid_max, min_sec=mid_min
    )
    filtered: list[HighlightClip] = []
    for c in mid:
        if c.kind in BOOKEND_KINDS:
            continue
        if any(_overlap_ratio(c, g) > 0.5 for g in greetings):
            continue
        if farewell and _overlap_ratio(c, farewell) > 0.5:
            continue
        filtered.append(c)
    out.extend(sorted(filtered, key=lambda c: c.start))
    if farewell:
        out.append(farewell)
    return out


def _as_clip_list(value: HighlightClip | list[HighlightClip] | None) -> list[HighlightClip]:
    if value is None:
        return []
    if isinstance(value, list):
        return [c for c in value if c is not None]
    return [value]


def merge_neighbors(
    clips: list[HighlightClip],
    gap: float = 2.0,
    protect_kinds: set[str] | None = None,
) -> list[HighlightClip]:
    if not clips:
        return []
    protect_kinds = protect_kinds or set()
    ordered = sorted(clips, key=lambda c: c.start)
    out = [ordered[0]]
    for clip in ordered[1:]:
        prev = out[-1]
        if prev.kind in protect_kinds or clip.kind in protect_kinds:
            out.append(clip)
            continue
        if prev.kind == "story" or clip.kind == "story":
            out.append(clip)
            continue
        if clip.start <= prev.end + gap:
            prev.end = max(prev.end, clip.end)
            prev.score = max(prev.score, clip.score)
            if clip.hook and clip.hook not in prev.hook:
                prev.hook = f"{prev.hook}; {clip.hook}".strip("; ")
            if len(clip.reason) > len(prev.reason):
                prev.reason = clip.reason
            prev.protected = prev.protected or clip.protected
        else:
            out.append(clip)
    return out


def clamp_clip_overlaps(clips: list[HighlightClip]) -> list[HighlightClip]:
    """Keep timeline order: a clip cannot start inside the previous one."""
    if not clips:
        return []
    out = [clips[0]]
    for clip in clips[1:]:
        prev = out[-1]
        if clip.kind == "hook" or prev.kind == "hook":
            out.append(clip)
            continue
        if clip.start < prev.end:
            clip.start = prev.end
        if clip.end - clip.start < 0.6:
            continue
        out.append(clip)
    return out


def enforce_non_hook_disjoint(
    clips: list[HighlightClip],
    utterances: list[Utterance],
    *,
    epsilon: float = 0.02,
) -> list[HighlightClip]:
    """Remove source-time repeats; cold-open hooks are the only exception.

    Conflicting non-hook clips are trimmed at whole-utterance boundaries.
    Greeting/farewell win over regular content. The returned list keeps the
    editorial order (hooks → greeting → content → farewell).
    """
    if not clips:
        return []

    def priority(clip: HighlightClip) -> tuple[int, float]:
        return (2 if clip.kind in {"greeting", "farewell"} else 1, clip.score)

    def trim_start(clip: HighlightClip, boundary: float) -> bool:
        candidates = [
            u for u in utterances
            if u.start >= boundary - epsilon and u.end <= clip.end + epsilon
        ]
        if not candidates:
            return False
        old = clip.start
        clip.start = max(clip.start, candidates[0].start)
        clip.edge_text = edge_text(utterances, clip.start, clip.end)
        clip.edge_debug = {
            **clip.edge_debug,
            "dedupe_trim_start": [round(old, 3), round(clip.start, 3)],
        }
        return clip.duration >= 0.6

    def trim_end(clip: HighlightClip, boundary: float) -> bool:
        candidates = [
            u for u in utterances
            if u.start >= clip.start - epsilon and u.end <= boundary + epsilon
        ]
        if not candidates:
            return False
        old = clip.end
        clip.end = min(clip.end, candidates[-1].end)
        clip.edge_text = edge_text(utterances, clip.start, clip.end)
        clip.edge_debug = {
            **clip.edge_debug,
            "dedupe_trim_end": [round(old, 3), round(clip.end, 3)],
        }
        return clip.duration >= 0.6

    non_hooks = sorted(
        (c for c in clips if c.kind != "hook"),
        key=lambda c: (c.start, -priority(c)[0], -priority(c)[1]),
    )
    kept: list[HighlightClip] = []
    dropped: set[int] = set()
    for clip in non_hooks:
        while kept and clip.start < kept[-1].end - epsilon:
            prev = kept[-1]
            if priority(clip) > priority(prev):
                if trim_end(prev, clip.start):
                    break
                dropped.add(id(prev))
                kept.pop()
                continue
            if trim_start(clip, prev.end):
                break
            dropped.add(id(clip))
            break
        if id(clip) not in dropped:
            kept.append(clip)

    allowed = {id(c) for c in kept}
    return [
        c for c in clips
        if c.kind == "hook" or (id(c) in allowed and id(c) not in dropped)
    ]


def _overlap_ratio(a: HighlightClip, b: HighlightClip) -> float:
    lo = max(a.start, b.start)
    hi = min(a.end, b.end)
    if hi <= lo:
        return 0.0
    return (hi - lo) / max(a.duration, 0.01)


def _span_overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def clip_from_candidate(cand: Candidate) -> HighlightClip:
    kinds = [k for k in (cand.kinds or []) if k]
    if "story" in kinds or "life" in kinds:
        kind = "story"
    elif any(k in HYPE_KINDS for k in kinds):
        kind = next(k for k in kinds if k in HYPE_KINDS)
    else:
        kind = kinds[0] if kinds else "story"
    return HighlightClip(
        start=cand.start,
        end=cand.end,
        kind=kind,
        score=cand.score,
        hook=cand.hook,
        reason=cand.reason,
        complete=True,
    )


def resolve_story_windows(
    clips: list[HighlightClip],
    candidates: list[Candidate],
    *,
    min_overlap: float = 15.0,
) -> list[HighlightClip]:
    """Split snap-inflated blobs back into map-stage candidate windows."""
    if not clips or not candidates:
        return list(clips)
    out: list[HighlightClip] = []
    seen: list[tuple[float, float]] = []
    for clip in clips:
        if clip.kind in BOOKEND_KINDS or clip.kind in HYPE_KINDS:
            out.append(clip)
            continue
        hits = [
            cand
            for cand in candidates
            if _span_overlap(clip.start, clip.end, cand.start, cand.end) >= min_overlap
        ]
        if not hits:
            out.append(clip)
            continue
        hits.sort(key=lambda c: c.start)
        for cand in hits:
            made = clip_from_candidate(cand)
            made.score = max(made.score, clip.score)
            if any(_span_overlap(made.start, made.end, s, e) > min_overlap for s, e in seen):
                continue
            out.append(made)
            seen.append((made.start, made.end))
    out.sort(key=lambda c: c.start)
    return out


def fill_from_candidates(
    clips: list[HighlightClip],
    candidates: list[Candidate],
    utterances: list[Utterance],
    *,
    target_sec: float,
    max_sec: float,
    min_sec: float,
    stories: bool,
    by_time: bool = False,
) -> list[HighlightClip]:
    """Add unused map candidates until the middle reaches min/target duration.

    ``by_time=True`` walks unused stories in stream order (after trim/split).
    Default keeps score order as a pre-trim safety net.
    """
    kept = list(clips)
    if not candidates or _total(kept) >= min_sec:
        return kept

    def overlaps(c: HighlightClip, pool: list[HighlightClip]) -> bool:
        return any(
            _overlap_ratio(c, p) > 0.15
            for p in pool
            if p.kind not in BOOKEND_KINDS
        )

    extras: list[HighlightClip] = []
    order = sorted(
        candidates, key=(lambda c: c.start) if by_time else (lambda c: -c.score)
    )
    for cand in order:
        if _total(kept) + _total(extras) >= target_sec:
            break
        made = clip_from_candidate(cand)
        is_story = made.kind == "story"
        start, end = snap_range(
            utterances,
            made.start,
            made.end,
            stories=stories and is_story,
        )
        made.start, made.end = start, end
        made.complete = True
        made.edge_text = edge_text(utterances, start, end)
        min_dur = STORY_FILL_MIN_SEC if is_story else HYPE_FILL_MIN_SEC
        if made.duration < min_dur:
            continue
        if overlaps(made, kept) or overlaps(made, extras):
            continue
        if _total(kept) + _total(extras) + made.duration > max_sec:
            continue
        extras.append(made)
    if not extras:
        return kept
    kept = merge_neighbors(
        kept + extras, gap=2.0, protect_kinds=set(BOOKEND_KINDS)
    )
    kept = _fit_budget(
        kept, target_sec=target_sec, max_sec=max_sec, min_sec=min_sec
    )
    for clip in kept:
        clip.edge_text = edge_text(utterances, clip.start, clip.end)
        clip.complete = True
    return kept


def _index_covering(utterances: list[Utterance], t: float) -> int:
    for i, u in enumerate(utterances):
        if u.start - 0.15 <= t <= u.end + 0.15:
            return i
    return min(
        range(len(utterances)),
        key=lambda i: min(abs(utterances[i].start - t), abs(utterances[i].end - t)),
    )


def _is_game_vo(u: Utterance) -> bool:
    return (u.speech_kind or "") == "game_vo" or u.role == "other"


def _extend_start(utterances: list[Utterance], first_idx: int, *, stories: bool) -> int:
    idx = first_idx
    max_extra = 8 if stories else 6
    extra = 0
    while idx > 0 and extra < max_extra:
        prev = utterances[idx - 1]
        current = utterances[idx]
        if _is_game_vo(prev) and (current.start - prev.end) > 0.35:
            break
        gap = current.start - prev.end
        open_end = utterance_looks_open(prev.text)
        cont = is_continuation(current.text)
        if stories:
            if open_end or (gap < 0.5 and cont):
                idx -= 1
                extra += 1
                continue
            break
        if open_end or (gap < 0.6 and cont):
            idx -= 1
            extra += 1
            continue
        break
    return idx


def _extend_thought(utterances: list[Utterance], last_idx: int, *, stories: bool) -> int:
    idx = last_idx
    max_extra = 8 if stories else 6
    extra = 0
    while idx < len(utterances) - 1 and extra < max_extra:
        current = utterances[idx]
        nxt = utterances[idx + 1]
        if _is_game_vo(nxt) and (nxt.start - current.end) > 0.35:
            break
        gap = nxt.start - current.end
        open_end = utterance_looks_open(current.text)
        cont = is_continuation(nxt.text)
        if stories:
            if open_end or (gap < 0.55 and cont):
                idx += 1
                extra += 1
                continue
            break
        if open_end or (gap < 1.2 and cont):
            idx += 1
            extra += 1
            continue
        break
    return idx


def fit_clip_budget(
    clips: list[HighlightClip],
    *,
    target_sec: float,
    max_sec: float,
    min_sec: float | None = None,
) -> list[HighlightClip]:
    """Drop weakest middle clips so the highlight stays within min/target/max."""
    return _fit_budget(
        clips, target_sec=target_sec, max_sec=max_sec, min_sec=min_sec
    )


def _fit_budget(
    clips: list[HighlightClip],
    *,
    target_sec: float,
    max_sec: float,
    min_sec: float | None = None,
) -> list[HighlightClip]:
    """Drop weakest non-protected clips instead of truncating a story."""
    kept = list(clips)
    floor = min_sec if min_sec is not None else target_sec * 0.88

    def weakest_droppable(items: list[HighlightClip]) -> int | None:
        idxs = [i for i, c in enumerate(items) if not c.protected and c.kind not in BOOKEND_KINDS]
        if not idxs:
            return None
        return min(idxs, key=lambda i: items[i].score)

    while kept and _total(kept) > max_sec:
        weakest_i = weakest_droppable(kept)
        if weakest_i is None:
            break
        kept.pop(weakest_i)
    ceiling = min(max_sec, target_sec * 1.04)
    if _total(kept) > ceiling:
        while kept and _total(kept) > ceiling and len(kept) > 1:
            weakest_i = weakest_droppable(kept)
            if weakest_i is None:
                break
            trial = kept[:weakest_i] + kept[weakest_i + 1 :]
            if _total(trial) < floor:
                break
            kept = trial
    middle = [c for c in kept if c.kind not in BOOKEND_KINDS]
    greeting = [c for c in kept if c.kind == "greeting"]
    farewell = [c for c in kept if c.kind == "farewell"]
    hooks = [c for c in kept if c.kind == "hook"]
    middle.sort(key=lambda c: c.start)
    return hooks + greeting + middle + farewell


def _total(clips: list[HighlightClip]) -> float:
    return sum(c.duration for c in clips)
