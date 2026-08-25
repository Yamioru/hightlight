from __future__ import annotations

import datetime as dt
import json
import re
import time
from pathlib import Path

from groq import Groq

from highlight.config import (
    CONTINUATION_START,
    GROQ_ASD,
    GROQ_ASH,
    GROQ_CHUNK_OVERLAP,
    GROQ_CHUNK_SEC,
    GROQ_MAX_FILE_MB,
    GROQ_WHISPER_MODEL,
    OPEN_END_WORDS,
    PAUSE_SPLIT,
    groq_api_key,
    run_cmd,
    sleep_backoff,
    which_ffmpeg,
    write_json,
)
from highlight.models import Cue, Utterance
from highlight.youtube import parse_caption_file

SENTENCE_END = re.compile(r"[.?!…]+[»\"”']?\s*$")


def cues_from_captions(path: Path) -> list[Cue]:
    return parse_caption_file(path)


def cues_to_utterances(cues: list[Cue], pause: float = PAUSE_SPLIT) -> list[Utterance]:
    if not cues:
        return []
    groups: list[list[Cue]] = []
    current = [cues[0]]
    for cue in cues[1:]:
        gap = cue.start - current[-1].end
        last = current[-1].text.strip()
        same_speaker = (cue.speaker or "unknown") == (current[-1].speaker or "unknown")
        if gap >= pause or SENTENCE_END.search(last) or not same_speaker:
            groups.append(current)
            current = [cue]
        else:
            current.append(cue)
    groups.append(current)
    utterances: list[Utterance] = []
    for group in groups:
        text = " ".join(c.text.strip() for c in group if c.text.strip())
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            continue
        speakers = [c.speaker for c in group if c.speaker and c.speaker != "unknown"]
        speaker = max(set(speakers), key=speakers.count) if speakers else (group[0].speaker or "unknown")
        events: list[str] = []
        for c in group:
            for e in c.events or []:
                if e not in events:
                    events.append(e)
        utterances.append(
            Utterance(
                id=len(utterances),
                start=group[0].start,
                end=max(c.end for c in group),
                text=text,
                speaker=speaker,
                role="unknown",
                events=events,
                speech_kind="original",
            )
        )
    return utterances


def assign_streamer_roles(utterances: list[Utterance]) -> list[Utterance]:
    """Longest total speech duration → streamer."""
    totals: dict[str, float] = {}
    for u in utterances:
        sp = u.speaker or "unknown"
        if sp == "unknown":
            continue
        totals[sp] = totals.get(sp, 0.0) + max(0.0, u.end - u.start)
    if not totals:
        for u in utterances:
            u.role = "unknown"
        return utterances
    streamer = max(totals, key=totals.get)
    for u in utterances:
        if u.speaker == streamer:
            u.role = "streamer"
            u.speaker = "streamer"
        elif u.speaker and u.speaker != "unknown":
            u.role = "other"
        else:
            u.role = "unknown"
    return utterances


def utterance_looks_open(text: str) -> bool:
    text = text.strip()
    if not text:
        return True
    words = re.findall(r"[а-яёa-z0-9]+", text.lower(), flags=re.I)
    last = words[-1] if words else ""
    if last in OPEN_END_WORDS:
        return True
    if SENTENCE_END.search(text):
        return False
    return True


def is_continuation(text: str) -> bool:
    low = text.strip().lower()
    if not low:
        return False
    first = low.split()[0]
    two = " ".join(low.split()[:2])
    return first in CONTINUATION_START or two in CONTINUATION_START


_CHAT_READ_RE = re.compile(
    r"(пишет|написал[аи]?|в чате|чат говорит|чат пишет|читаю чат|"
    r"сообщение от|дон[ао]т|спасибо за подписк)",
    re.I,
)
_LATIN_RE = re.compile(r"[A-Za-z]+")
_CYR_RE = re.compile(r"[А-Яа-яЁё]+")


def tag_speech_kinds(
    utterances: list[Utterance],
    nicks: list[str] | None = None,
) -> list[Utterance]:
    """Mark chat-read / game VO so stories are the streamer's own words."""
    nick_set = {n.strip().lower() for n in (nicks or []) if n.strip()}
    for u in utterances:
        if u.role == "other":
            u.speech_kind = "game_vo"
            continue
        if u.role != "streamer" and _mostly_english(u.text):
            u.speech_kind = "game_vo"
            continue
        if _looks_chat_read(u.text, nick_set):
            u.speech_kind = "chat_read"
            continue
        u.speech_kind = "original"
    for i, u in enumerate(utterances):
        if u.speech_kind != "original" or u.role != "streamer":
            continue
        prev = utterances[i - 1] if i else None
        if (
            prev
            and prev.speech_kind == "chat_read"
            and u.start - prev.end < 4.0
        ):
            u.speech_kind = "chat_reply"
    return utterances


def _mostly_english(text: str) -> bool:
    lat = len(_LATIN_RE.findall(text))
    cyr = len(_CYR_RE.findall(text))
    if lat + cyr < 4:
        return False
    return lat / max(1, lat + cyr) >= 0.65


def _looks_chat_read(text: str, nick_set: set[str]) -> bool:
    raw = text.strip()
    if not raw:
        return False
    if _CHAT_READ_RE.search(raw):
        return True
    words = re.findall(r"[A-Za-zА-Яа-яЁё0-9_]+", raw)
    if not words:
        return False
    first = words[0].lower()
    if nick_set and first in nick_set and len(words) <= 8:
        return True
    if nick_set and len(words) <= 6:
        low = raw.lower()
        for nick in nick_set:
            if len(nick) >= 3 and nick in low.split()[:3]:
                return True
    return False


def transcribe_audio(wav_path: Path, cache_dir: Path, duration_hint: float | None = None) -> list[Cue]:
    """Chunked Groq Whisper with daily/hourly limits and chunk cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    usage_path = cache_dir / "groq_usage.json"
    ffmpeg = which_ffmpeg()
    duration = _audio_duration(wav_path)
    if duration_hint:
        duration = max(duration, duration_hint)

    chunks: list[tuple[float, float]] = []
    t = 0.0
    while t < duration:
        end = min(duration, t + GROQ_CHUNK_SEC)
        chunks.append((t, end))
        if end >= duration:
            break
        t = end - GROQ_CHUNK_OVERLAP

    all_cues: list[Cue] = []
    for idx, (start, end) in enumerate(chunks):
        chunk_json = cache_dir / f"chunk_{idx:04d}.json"
        if chunk_json.exists():
            payload = json.loads(chunk_json.read_text(encoding="utf-8"))
            all_cues.extend(_cues_from_payload(payload, start))
            continue
        chunk_dur = end - start
        _assert_quota(usage_path, chunk_dur)
        mp3 = cache_dir / f"chunk_{idx:04d}.mp3"
        if not mp3.exists() or mp3.stat().st_size < 1000:
            run_cmd(
                [
                    ffmpeg,
                    "-y",
                    "-ss",
                    f"{start:.3f}",
                    "-t",
                    f"{chunk_dur:.3f}",
                    "-i",
                    str(wav_path),
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-b:a",
                    "48k",
                    str(mp3),
                ],
                capture=True,
            )
        size_mb = mp3.stat().st_size / (1024 * 1024)
        if size_mb > GROQ_MAX_FILE_MB:
            raise RuntimeError(
                f"Чанк {idx} весит {size_mb:.1f} МБ (лимит Groq {GROQ_MAX_FILE_MB} МБ). "
                "Сократите битрейт вручную или поставьте субтитры YouTube."
            )
        payload = _groq_transcribe(mp3)
        write_json(chunk_json, payload)
        _record_usage(usage_path, chunk_dur)
        all_cues.extend(_cues_from_payload(payload, start))
        time.sleep(0.4)
    all_cues.sort(key=lambda c: c.start)
    return all_cues


def _audio_duration(path: Path) -> float:
    from highlight.config import which_ffprobe

    proc = run_cmd(
        [
            which_ffprobe(),
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture=True,
    )
    try:
        return float(proc.stdout.strip())
    except ValueError:
        return 0.0


def _cues_from_payload(payload: dict, offset: float) -> list[Cue]:
    cues: list[Cue] = []
    for seg in payload.get("segments") or []:
        text = str(seg.get("text") or "").strip()
        if not text:
            continue
        start = float(seg.get("start") or 0) + offset
        end = float(seg.get("end") or start + 1) + offset
        cues.append(Cue(start=start, end=end, text=text))
    if not cues and payload.get("text"):
        cues.append(Cue(start=offset, end=offset + 1, text=str(payload["text"]).strip()))
    return cues


def _groq_transcribe(path: Path) -> dict:
    client = Groq(api_key=groq_api_key())
    last_err: Exception | None = None
    for attempt in range(6):
        try:
            with path.open("rb") as fh:
                kwargs = dict(
                    file=(path.name, fh.read(), "audio/mpeg"),
                    model=GROQ_WHISPER_MODEL,
                    language="ru",
                    response_format="verbose_json",
                )
            try:
                result = client.audio.transcriptions.create(
                    **kwargs,
                    timestamp_granularities=["segment"],
                )
            except TypeError:
                result = client.audio.transcriptions.create(**kwargs)
            if hasattr(result, "model_dump"):
                return result.model_dump()
            if isinstance(result, dict):
                return result
            if hasattr(result, "model_dump_json"):
                return json.loads(result.model_dump_json())
            return {"text": str(result)}
        except Exception as exc:
            last_err = exc
            msg = str(exc).lower()
            if "429" in msg or "rate" in msg or "quota" in msg:
                sleep_backoff(attempt, base=8.0)
                continue
            if attempt < 2:
                sleep_backoff(attempt, base=2.0)
                continue
            raise
    raise RuntimeError(f"Groq Whisper не ответил: {last_err}")


def _load_usage(path: Path) -> dict:
    today = dt.date.today().isoformat()
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("date") != today:
            data = {"date": today, "audio_seconds": 0.0, "events": []}
    else:
        data = {"date": today, "audio_seconds": 0.0, "events": []}
    return data


def _assert_quota(path: Path, chunk_sec: float) -> None:
    data = _load_usage(path)
    used_day = float(data.get("audio_seconds") or 0)
    if used_day + chunk_sec > GROQ_ASD:
        raise RuntimeError(
            f"Бесплатный Groq: лимит ~{GROQ_ASD / 3600:.0f} ч аудио в сутки. "
            f"Уже использовано {used_day / 3600:.1f} ч. "
            "Продолжите завтра с --from-cache (чанки уже в кэше) "
            "или скачайте видео, у которого есть субтитры YouTube."
        )
    now = time.time()
    hour_ago = now - 3600
    events = [e for e in data.get("events") or [] if float(e.get("ts") or 0) >= hour_ago]
    used_hour = sum(float(e.get("sec") or 0) for e in events)
    if used_hour + chunk_sec > GROQ_ASH:
        wait = 60.0
        if events:
            wait = max(5.0, 3600 - (now - float(events[0]["ts"])) + 2)
        time.sleep(min(wait, 600))


def _record_usage(path: Path, chunk_sec: float) -> None:
    data = _load_usage(path)
    data["audio_seconds"] = float(data.get("audio_seconds") or 0) + chunk_sec
    events = list(data.get("events") or [])
    events.append({"ts": time.time(), "sec": chunk_sec})
    hour_ago = time.time() - 3600
    data["events"] = [e for e in events if float(e.get("ts") or 0) >= hour_ago]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
