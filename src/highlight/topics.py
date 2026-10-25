from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from highlight.config import HYPE_KINDS, ROOT
from highlight.models import Candidate, HighlightClip, Utterance

AVOID_STORY_MIN_SEC = 40.0


def load_topic_list(path: Path | None) -> list[str]:
    if path is None or not path.exists():
        return []
    topics: list[str] = []
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = line.strip()
        if not raw or raw.startswith("#"):
            continue
        key = raw.lower()
        if len(key) < 3 or key in seen:
            continue
        seen.add(key)
        topics.append(key)
    return topics


def find_topic_file(work: Path, explicit: Path | None, name: str) -> Path | None:
    if explicit and explicit.exists():
        return explicit
    example = ROOT / f"{Path(name).stem}.example.txt"
    for cand in (work / name, ROOT / name, example):
        if cand.exists():
            return cand
    return None


def find_skip_topics_file(work: Path, explicit: Path | None) -> Path | None:
    return find_topic_file(work, explicit, "skip_topics.txt")


def find_avoid_topics_file(work: Path, explicit: Path | None) -> Path | None:
    return find_topic_file(work, explicit, "avoid_topics.txt")


def load_skip_topics(path: Path | None) -> list[str]:
    return load_topic_list(path)


def load_avoid_topics(path: Path | None) -> list[str]:
    return load_topic_list(path)


HOOK_EXAMPLES_FILE = "hook_examples.txt"
HOOK_EXAMPLES_MAX = 12


def find_hook_examples_file(work: Path, explicit: Path | None = None) -> Path | None:
    """hook_examples.txt: фразы-ориентиры стримера для холодного открытия."""
    return find_topic_file(work, explicit, HOOK_EXAMPLES_FILE)


def load_hook_examples(path: Path | None) -> list[str]:
    """Как load_topic_list, но регистр сохраняется — это цитаты, не подстроки."""
    if path is None or not path.exists():
        return []
    out: list[str] = []
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = line.strip().strip("«»\"'")
        if not raw or raw.startswith("#"):
            continue
        key = raw.lower()
        if len(key) < 2 or key in seen:
            continue
        seen.add(key)
        out.append(raw)
        if len(out) >= HOOK_EXAMPLES_MAX:
            break
    return out


def hook_examples_block(examples: list[str] | None) -> str:
    """Блок «калибр энергии» для HOOK_PROMPT.

    С примерами — конкретные фразы этого стримера как ориентир тона.
    Без примеров — общее описание, чтобы промпт работал для любого канала.
    """
    if examples:
        lines = "\n".join(f"- «{ex}»" for ex in examples[:HOOK_EXAMPLES_MAX])
        return (
            "Калибр энергии — фразы, которые ЭТОТ стример реально говорил "
            "(примеры ТОНА, не чеклист мемов; если прозвучало похожее — бери в приоритете):\n"
            f"{lines}\n"
        )
    return (
        "Калибр энергии (примеры ТОНА, не чеклист мемов):\n"
        "- короткое стыдное признание — «зачем он это сказал»\n"
        "- хаотичный выкрик без смысла — живая реакция, не зачитывание мема\n"
        "- самоирония одной фразой: назвал себя идиотом, признал провал\n"
        "- короткий тильт: угроза монитору, клавиатуре, игре\n"
        "- резкое прощание или уход «в сердцах»\n"
    )


def skip_prompt_block(
    hard: list[str] | None = None,
    soft: list[str] | None = None,
) -> str:
    parts: list[str] = []
    if hard:
        parts.append(
            "НИКОГДА не включай моменты про эти темы: " + ", ".join(hard[:40]) + "."
        )
    if soft:
        parts.append(
            "Лучше не выбирай ОТДЕЛЬНЫЕ моменты про: "
            + ", ".join(soft[:40])
            + ". Если тема мельком внутри другой истории или приветствия — можно оставить."
        )
    if not parts:
        return ""
    return "\n".join(parts) + "\n"


def text_hits_topic(text: str, topics: list[str]) -> str | None:
    if not topics:
        return None
    blob = (text or "").lower()
    if not blob:
        return None
    for topic in topics:
        if topic and topic in blob:
            return topic
    return None


def utterance_hits_topic(u: Utterance, topics: list[str]) -> str | None:
    return text_hits_topic(u.text or "", topics)


def utterances_in_range(
    utterances: list[Utterance], start: float, end: float
) -> list[Utterance]:
    return [u for u in utterances if u.end >= start - 0.05 and u.start <= end + 0.05]


def range_hits_topic(
    utterances: list[Utterance],
    start: float,
    end: float,
    topics: list[str],
    extra: str = "",
) -> str | None:
    hit = text_hits_topic(extra, topics)
    if hit:
        return hit
    parts: list[str] = []
    for u in utterances_in_range(utterances, start, end):
        hit = utterance_hits_topic(u, topics)
        if hit:
            return hit
        parts.append(u.text or "")
    return text_hits_topic(" ".join(parts), topics)


def clip_hits_topic(
    clip: HighlightClip,
    utterances: list[Utterance],
    topics: list[str],
) -> str | None:
    extra = " ".join(
        [
            clip.hook or "",
            clip.reason or "",
            (clip.edge_text or {}).get("start") or "",
            (clip.edge_text or {}).get("end") or "",
        ]
    )
    return range_hits_topic(utterances, clip.start, clip.end, topics, extra=extra)


def candidate_hits_topic(
    cand: Candidate,
    utterances: list[Utterance],
    topics: list[str],
) -> str | None:
    extra = f"{cand.hook} {cand.reason}"
    return range_hits_topic(utterances, cand.start, cand.end, topics, extra=extra)


def filter_candidates(
    candidates: list[Candidate],
    utterances: list[Utterance],
    hard: list[str],
    soft: list[str] | None = None,
) -> tuple[list[Candidate], list[tuple[Candidate, str]]]:
    kept: list[Candidate] = []
    dropped: list[tuple[Candidate, str]] = []
    for cand in candidates:
        hit = candidate_hits_topic(cand, utterances, hard)
        if hit:
            dropped.append((cand, hit))
            continue
        hit_soft = _avoid_as_own_moment(cand, utterances, soft or [])
        if hit_soft:
            dropped.append((cand, hit_soft))
            continue
        kept.append(cand)
    return kept, dropped


def _avoid_as_own_moment(
    cand: Candidate,
    utterances: list[Utterance],
    soft: list[str],
) -> str | None:
    """Drop dedicated inserts; keep long stories that only mention the topic."""
    if not soft:
        return None
    labeled = text_hits_topic(f"{cand.hook} {cand.reason}", soft)
    if labeled:
        return labeled
    dur = cand.end - cand.start
    kinds = [str(k).lower() for k in (cand.kinds or [])]
    story = "story" in kinds or dur >= AVOID_STORY_MIN_SEC
    if story and dur >= AVOID_STORY_MIN_SEC:
        return None
    return candidate_hits_topic(cand, utterances, soft)


def filter_hooks(
    clips: list[HighlightClip],
    utterances: list[Utterance],
    hard: list[str],
    soft: list[str] | None = None,
) -> tuple[list[HighlightClip], list[tuple[HighlightClip, str]]]:
    topics = list(hard) + list(soft or [])
    if not topics:
        return clips, []
    kept: list[HighlightClip] = []
    dropped: list[tuple[HighlightClip, str]] = []
    for clip in clips:
        hit = clip_hits_topic(clip, utterances, topics)
        if hit:
            dropped.append((clip, hit))
        else:
            kept.append(clip)
    return kept, dropped


def carve_clip(
    clip: HighlightClip,
    utterances: list[Utterance],
    topics: list[str],
    *,
    min_keep: float = 1.5,
) -> tuple[list[HighlightClip], list[str]]:
    """Drop hard-banned utterances inside a clip; keep the rest as pieces."""
    if not topics:
        return [clip], []
    inside = utterances_in_range(utterances, clip.start, clip.end)
    if not inside:
        hit = clip_hits_topic(clip, utterances, topics)
        return ([], [hit] if hit else []) if hit else ([clip], [])
    blocked_topics: list[str] = []
    runs: list[list[Utterance]] = []
    current: list[Utterance] = []
    any_blocked = False
    for u in inside:
        hit = utterance_hits_topic(u, topics)
        if hit:
            any_blocked = True
            blocked_topics.append(hit)
            if current:
                runs.append(current)
                current = []
            continue
        current.append(u)
    if current:
        runs.append(current)
    if not any_blocked:
        return [clip], []
    if not runs:
        return [], blocked_topics
    out: list[HighlightClip] = []
    for run in runs:
        start = max(clip.start, run[0].start)
        end = min(clip.end, run[-1].end)
        if end - start < min_keep:
            continue
        piece = replace(clip, start=start, end=end)
        out.append(piece)
    return out, blocked_topics


def apply_middle_skip(
    clips: list[HighlightClip],
    utterances: list[Utterance],
    hard: list[str],
    soft: list[str] | None = None,
) -> tuple[list[HighlightClip], list[str]]:
    out: list[HighlightClip] = []
    notes: list[str] = []
    soft = soft or []
    for clip in clips:
        if clip.kind in HYPE_KINDS and clip.kind != "story":
            hit = clip_hits_topic(clip, utterances, hard + soft)
            if hit:
                notes.append(f"{clip.kind} {clip.start:.0f}s тема «{hit}»")
                continue
            out.append(clip)
            continue
        pieces, blocked = carve_clip(clip, utterances, hard, min_keep=3.0)
        if blocked and not pieces:
            notes.append(f"{clip.kind} {clip.start:.0f}s тема «{blocked[0]}»")
        elif blocked:
            notes.append(
                f"{clip.kind} {clip.start:.0f}s пропуск «{blocked[0]}» → {len(pieces)} куск."
            )
        out.extend(pieces)
    return out, notes
