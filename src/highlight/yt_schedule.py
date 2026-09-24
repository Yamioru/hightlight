from __future__ import annotations

import json
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any

from highlight.config import ROOT, write_json

MSK = timezone(timedelta(hours=3))
YT_SCHEDULE_FILE = "youtube_schedule.json"
HIGHLIGHT_TIME = time(16, 15)
# (day_offset_from_highlight, clock) for shorts rank 1..4
SHORT_SLOTS: tuple[tuple[int, time], ...] = (
    (0, time(16, 15)),
    (0, time(18, 0)),
    (0, time(20, 0)),
    (1, time(14, 0)),
)


def schedule_path() -> Path:
    return ROOT / YT_SCHEDULE_FILE


def load_ledger() -> dict[str, Any]:
    path = schedule_path()
    if not path.is_file():
        return {"timezone": "Europe/Moscow", "last_highlight_date": "", "entries": []}
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except Exception:
        return {"timezone": "Europe/Moscow", "last_highlight_date": "", "entries": []}
    if not isinstance(data, dict):
        return {"timezone": "Europe/Moscow", "last_highlight_date": "", "entries": []}
    data.setdefault("timezone", "Europe/Moscow")
    data.setdefault("last_highlight_date", "")
    data.setdefault("entries", [])
    return data


def save_ledger(data: dict[str, Any]) -> Path:
    path = schedule_path()
    write_json(path, data)
    return path


def now_msk(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(MSK)
    if now.tzinfo is None:
        return now.replace(tzinfo=MSK)
    return now.astimezone(MSK)


def _parse_date(raw: str) -> date | None:
    text = (raw or "").strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def next_highlight_date(
    *,
    stream_id: str = "",
    now: datetime | None = None,
) -> tuple[date, bool]:
    """Return (base_day, reused). Reuse a future slot already booked for this stream."""
    msk = now_msk(now)
    tomorrow = msk.date() + timedelta(days=1)
    ledger = load_ledger()
    sid = (stream_id or "").strip()
    for row in ledger.get("entries") or []:
        if not isinstance(row, dict):
            continue
        if str(row.get("stream_id") or "") != sid:
            continue
        booked = _parse_date(str(row.get("date") or ""))
        if booked is None:
            continue
        if combine_msk(booked, HIGHLIGHT_TIME) > msk:
            return booked, True
    last = _parse_date(str(ledger.get("last_highlight_date") or ""))
    if last is None:
        return tomorrow, False
    nxt = last + timedelta(days=1)
    if nxt < tomorrow:
        return tomorrow, False
    return nxt, False


def combine_msk(day: date, clock: time) -> datetime:
    return datetime.combine(day, clock, tzinfo=MSK)


def to_rfc3339_utc(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=MSK)
    utc = dt.astimezone(timezone.utc)
    return utc.strftime("%Y-%m-%dT%H:%M:%SZ")


def format_msk_label(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=MSK)
    local = dt.astimezone(MSK)
    months = (
        "янв",
        "фев",
        "мар",
        "апр",
        "мая",
        "июн",
        "июл",
        "авг",
        "сен",
        "окт",
        "ноя",
        "дек",
    )
    mon = months[local.month - 1]
    return f"{local.day} {mon} {local.year}, {local.strftime('%H:%M')} МСК"


def plan_publish_slots(
    n_shorts: int,
    *,
    stream_id: str = "",
    base_date: date | None = None,
    now: datetime | None = None,
    ranks: list[int] | None = None,
) -> dict[str, Any]:
    # ranks: фактические номера из shorts.json (могут быть не 1..N, а напр. 2,3,7 —
    # ручная сборка сохраняет номер кандидата из TOP-10).
    if ranks:
        rank_list = [int(r) for r in ranks][:4]
    else:
        rank_list = list(range(1, max(0, min(4, int(n_shorts))) + 1))
    n = len(rank_list)
    reused = False
    if base_date is None:
        base_date, reused = next_highlight_date(stream_id=stream_id, now=now)
    hl_at = combine_msk(base_date, HIGHLIGHT_TIME)
    shorts: list[dict[str, Any]] = []
    for i, rank in enumerate(rank_list):
        day_off, clock = SHORT_SLOTS[i]
        at = combine_msk(base_date + timedelta(days=day_off), clock)
        shorts.append(
            {
                "rank": rank,
                "at": at.isoformat(),
                "at_utc": to_rfc3339_utc(at),
                "label": format_msk_label(at),
            }
        )
    return {
        "base_date": base_date.isoformat(),
        "reused": reused,
        "highlight": {
            "at": hl_at.isoformat(),
            "at_utc": to_rfc3339_utc(hl_at),
            "label": format_msk_label(hl_at),
        },
        "shorts": shorts,
        "n_uploads": 1 + n,
        "quota_note": (
            f"{1 + n} загрузок ≈ {(1 + n) * 1600} единиц квоты YouTube "
            "(videos.insert). Дневной лимит часто 10000."
        ),
    }


def record_highlight_slot(
    stream_id: str,
    base_date: date,
    *,
    highlight_id: str = "",
    copy_to: Path | None = None,
) -> Path:
    ledger = load_ledger()
    sid = (stream_id or "").strip()
    day = base_date.isoformat()
    entries = [e for e in (ledger.get("entries") or []) if isinstance(e, dict)]
    rest = [e for e in entries if str(e.get("stream_id") or "") != sid]
    rest.append({"stream_id": sid, "highlight_id": highlight_id, "date": day})
    last = _parse_date(str(ledger.get("last_highlight_date") or ""))
    if last is None or base_date > last:
        ledger["last_highlight_date"] = day
    ledger["entries"] = rest[-80:]
    ledger["timezone"] = "Europe/Moscow"
    path = save_ledger(ledger)
    if copy_to is not None:
        dest = Path(copy_to)
        dest.mkdir(parents=True, exist_ok=True)
        write_json(dest / YT_SCHEDULE_FILE, ledger)
    return path
