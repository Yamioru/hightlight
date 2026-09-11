from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Mode = Literal["mix", "hype", "stories"]
AsrBackend = Literal["local", "groq", "youtube"]
SpeechKind = Literal["original", "chat_read", "chat_reply", "game_vo"]
Kind = Literal[
    "story",
    "funny",
    "rage",
    "clutch",
    "drama",
    "chat",
    "life",
    "greeting",
    "farewell",
    "hook",
]


@dataclass
class Cue:
    start: float
    end: float
    text: str
    speaker: str = "unknown"
    events: list[str] = field(default_factory=list)


@dataclass
class Utterance:
    id: int
    start: float
    end: float
    text: str
    speaker: str = "unknown"
    role: str = "unknown"  # streamer | other | unknown
    events: list[str] = field(default_factory=list)
    speech_kind: str = "original"  # original | chat_read | chat_reply | game_vo


@dataclass
class VideoMeta:
    id: str
    title: str
    duration: float
    url: str
    uploader: str = ""
    webpage_url: str = ""
    category_id: str = "20"
    category_name: str = "Gaming"
    game: str = ""
    game_en: str = ""
    upload_date: str = ""  # YYYYMMDD, calendar day of the stream (MSK)


@dataclass
class Candidate:
    start: float
    end: float
    score: float
    kinds: list[str]
    reason: str
    hook: str
    start_id: int | None = None
    end_id: int | None = None


@dataclass
class HighlightClip:
    start: float
    end: float
    kind: str
    score: float
    hook: str
    reason: str = ""
    script: str = ""
    complete: bool = True
    protected: bool = False
    flavor: str = ""
    edge_text: dict[str, str] = field(default_factory=dict)
    edge_debug: dict[str, Any] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class HighlightMeta:
    mode: Mode
    title: str
    title_alt: list[str]
    cover_lines: list[str]
    description: str
    tags: list[str]
    thumbnail_start: float
    clips: list[HighlightClip]
    video_id: str = ""
    source_title: str = ""
    target_duration_min: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ShortPlan:
    """Vertical Short: optional cold-open hooks + one story teaser."""

    title: str
    description: str
    cover_lines: list[str]
    hooks: list[HighlightClip]
    story: HighlightClip | None = None
    reason: str = ""
    hooks_sec: float = 0.0
    remain_sec: float = 0.0
    video_id: str = ""
    source_title: str = ""
    stream_url: str = ""
    cta: str = ""
    cta_place: str = "seam"
    include_hooks: bool = True
    rank: int = 1
    game_crop_norm: list[float] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ShortPlan:
        def _clip(row: dict[str, Any]) -> HighlightClip:
            fields = {k: v for k, v in row.items() if k in HighlightClip.__dataclass_fields__}
            return HighlightClip(**fields)

        story_raw = raw.get("story")
        hooks = [_clip(row) for row in (raw.get("hooks") or []) if isinstance(row, dict)]
        if "include_hooks" in raw:
            include_hooks = bool(raw.get("include_hooks"))
        else:
            include_hooks = bool(hooks)
        return cls(
            title=str(raw.get("title") or ""),
            description=str(raw.get("description") or ""),
            cover_lines=[str(x) for x in (raw.get("cover_lines") or []) if str(x).strip()],
            hooks=hooks,
            story=_clip(story_raw) if isinstance(story_raw, dict) else None,
            reason=str(raw.get("reason") or ""),
            hooks_sec=float(raw.get("hooks_sec") or 0.0),
            remain_sec=float(raw.get("remain_sec") or 0.0),
            video_id=str(raw.get("video_id") or ""),
            source_title=str(raw.get("source_title") or ""),
            stream_url=str(raw.get("stream_url") or ""),
            cta=str(raw.get("cta") or ""),
            cta_place=str(raw.get("cta_place") or "seam"),
            include_hooks=include_hooks,
            rank=max(1, int(raw.get("rank") or 1)),
            game_crop_norm=[
                float(x) for x in (raw.get("game_crop_norm") or [])[:4]
            ],
            tags=[str(x) for x in (raw.get("tags") or []) if str(x).strip()],
        )
