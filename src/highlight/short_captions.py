from __future__ import annotations

import re
from pathlib import Path
from typing import Callable

from highlight.config import (
    SHORT_H,
    SHORT_W,
    ffmpeg_vencode,
    run_cmd,
)
from highlight.models import Utterance
from highlight.youtube import is_valid_video

ProgressCb = Callable[[str], None] | None

_TOKEN_RE = re.compile(r"[0-9A-Za-zА-Яа-яЁё]+(?:-[0-9A-Za-zА-Яа-яЁё]+)?", re.UNICODE)


def burn_short_captions(
    ffmpeg: str,
    video: Path,
    short_dir: Path,
    *,
    windows: list[dict],
    work: Path,
    top_h: int,
    utterances: list[Utterance] | None = None,
    on_progress: ProgressCb = None,
) -> Path:
    """Copy short.mp4 and burn huge spoken-word ASS into short_captions.mp4."""
    dest = short_dir / "short_captions.mp4"
    ass_path = short_dir / "captions.ass"
    if dest.exists():
        dest.unlink()
    words = _collect_concat_words(
        windows,
        work=work,
        utterances=utterances or [],
        on_progress=on_progress,
    )
    cues = _group_caption_cues(words)
    _write_ass(ass_path, cues, top_h=top_h)
    if not cues:
        if on_progress:
            on_progress("слов речи нет — short_captions.mp4 без надписей")
        return _copy_video(video, dest)
    if on_progress:
        on_progress(f"слова речи: {len(cues)} плашек → short_captions.mp4")
    tmp = short_dir / "short.__cap.mp4"
    if tmp.exists():
        tmp.unlink()
    ass_esc = ass_path.resolve().as_posix().replace("\\", "/").replace(":", "\\:")
    proc = run_cmd(
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-stats",
            "-i",
            str(video),
            "-vf",
            f"ass='{ass_esc}'",
            *ffmpeg_vencode(movflags=True),
            str(tmp),
        ],
        capture=True,
        check=False,
    )
    if proc.returncode == 0 and is_valid_video(tmp):
        tmp.replace(dest)
        return dest
    if on_progress:
        on_progress("ASS не наложился — копирую short.mp4 в short_captions.mp4")
    if tmp.exists():
        tmp.unlink()
    return _copy_video(video, dest)


def _copy_video(src: Path, dest: Path) -> Path:
    import shutil

    shutil.copy2(src, dest)
    return dest


def _collect_concat_words(
    windows: list[dict],
    *,
    work: Path,
    utterances: list[Utterance],
    on_progress: ProgressCb,
) -> list[dict]:
    wav = work / "cache" / "audio.wav"
    have_wav = wav.is_file()
    if on_progress and windows:
        if have_wav:
            from highlight.config import current_asr_engine

            label = "GigaAM" if current_asr_engine() == "gigaam" else "Whisper"
            on_progress(f"{label}: слова речи по окнам шортса…")
        else:
            on_progress("нет audio.wav — слова из расшифровки")
    out: list[dict] = []
    for row in windows:
        src_start = float(row.get("src_start") or 0.0)
        take = float(row.get("take") or 0.0)
        offset = float(row.get("offset") or 0.0)
        src_end = float(row.get("src_end") or (src_start + take))
        if take < 0.2:
            continue
        raw = []
        if have_wav:
            from highlight.asr_local import transcribe_window_words

            raw = transcribe_window_words(wav, src_start, src_end)
        if not raw:
            raw = _words_from_utterances(utterances, src_start, src_end)
        out.extend(_shift_to_concat(raw, src_start=src_start, offset=offset, take=take))
    return out


def _words_from_utterances(
    utterances: list[Utterance], t0: float, t1: float
) -> list[dict]:
    words: list[dict] = []
    for utt in utterances:
        start = max(float(utt.start), t0)
        end = min(float(utt.end), t1)
        if end - start < 0.08:
            continue
        tokens = _tokenize(utt.text)
        if not tokens:
            continue
        step = (end - start) / len(tokens)
        for i, tok in enumerate(tokens):
            ws = start + i * step
            we = start + (i + 1) * step
            words.append({"start": ws, "end": we, "text": tok})
    return words


def _shift_to_concat(
    words: list[dict], *, src_start: float, offset: float, take: float
) -> list[dict]:
    out: list[dict] = []
    for item in words:
        rel = float(item.get("start") or 0.0) - src_start
        rel_end = float(item.get("end") or 0.0) - src_start
        if rel_end <= 0.02 or rel >= take - 0.02:
            continue
        rel = max(0.0, rel)
        rel_end = min(take, max(rel + 0.08, rel_end))
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        out.append({"start": offset + rel, "end": offset + rel_end, "text": text})
    return out


def _tokenize(text: str) -> list[str]:
    return [m.group(0) for m in _TOKEN_RE.finditer(text or "")]


def _clean_token(text: str) -> str:
    hits = _tokenize(text)
    return " ".join(hits)


def _is_short_token(text: str) -> bool:
    return 0 < len(text) <= 4


def _group_caption_cues(words: list[dict]) -> list[dict]:
    tokens: list[dict] = []
    for item in words:
        cleaned = _clean_token(str(item.get("text") or ""))
        if not cleaned:
            continue
        tokens.append(
            {
                "start": float(item["start"]),
                "end": max(float(item["end"]), float(item["start"]) + 0.12),
                "text": cleaned,
            }
        )
    tokens.sort(key=lambda w: w["start"])
    grouped: list[dict] = []
    i = 0
    while i < len(tokens):
        cur = tokens[i]
        nxt = tokens[i + 1] if i + 1 < len(tokens) else None
        if (
            nxt is not None
            and _is_short_token(cur["text"])
            and _is_short_token(nxt["text"])
            and (nxt["start"] - cur["end"]) < 0.38
        ):
            grouped.append(
                {
                    "start": cur["start"],
                    "end": max(nxt["end"], cur["end"]),
                    "text": f"{cur['text']} {nxt['text']}",
                }
            )
            i += 2
            continue
        grouped.append(cur)
        i += 1
    for i, cue in enumerate(grouped):
        nxt_start = grouped[i + 1]["start"] if i + 1 < len(grouped) else cue["end"] + 1.2
        cue["end"] = min(max(cue["end"], cue["start"] + 0.16), nxt_start - 0.02)
        if cue["end"] <= cue["start"]:
            cue["end"] = cue["start"] + 0.12
        cue["text"] = cue["text"].upper()
    return [c for c in grouped if c["end"] > c["start"] + 0.05]


def _caption_y(top_h: int) -> int:
    """Lower half of gameplay, below the seam hook bar."""
    bar_half = 80
    game_h = max(1, SHORT_H - top_h)
    y = top_h + int(game_h * 0.72)
    y = max(y, top_h + bar_half + 90)
    return min(y, SHORT_H - 140)


def _write_ass(path: Path, cues: list[dict], *, top_h: int) -> None:
    y = _caption_y(top_h)
    x = SHORT_W // 2
    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {SHORT_W}\n"
        f"PlayResY: {SHORT_H}\n"
        "WrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n"
        "\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: Word,Arial Black,100,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,"
        "-1,0,0,0,100,100,0,0,1,10,0,5,40,40,0,1\n"
        "\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    lines = [header]
    for cue in cues:
        text = _ass_escape(str(cue["text"]))
        start = _ass_time(float(cue["start"]))
        end = _ass_time(float(cue["end"]))
        lines.append(
            f"Dialogue: 0,{start},{end},Word,,0,0,0,,"
            rf"{{\an5\pos({x},{y})\bord10\shad0}}{text}"
            "\n"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")


def _ass_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "(").replace("}", ")")


def _ass_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    return f"{h}:{m:02d}:{s:05.2f}"
