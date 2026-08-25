from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from highlight.config import (
    CREDITS_MAX_SEC,
    CREDITS_MIN_SEC,
    CREDITS_SEC_PER_NICK,
    ROOT,
    run_cmd,
    which_ffmpeg,
    which_ffprobe,
)


def load_nicks(path: Path | None) -> list[str]:
    if path is None or not path.exists():
        return []
    nicks: list[str] = []
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        nick = line.strip()
        if not nick or nick.startswith("#"):
            continue
        key = nick.lower()
        if key in seen:
            continue
        seen.add(key)
        nicks.append(nick)
    return nicks


def find_nicks_file(work: Path, explicit: Path | None) -> Path | None:
    if explicit and explicit.exists():
        return explicit
    for cand in (work / "chat_nicks.txt", ROOT / "chat_nicks.txt"):
        if cand.exists():
            return cand
    return None


def default_credits_music() -> Path | None:
    bundled = ROOT / "assets" / "credits.mp3"
    if bundled.exists() and bundled.stat().st_size > 1000:
        return bundled
    try:
        ensure_credits_music(bundled)
    except Exception:
        return bundled if bundled.exists() else None
    return bundled if bundled.exists() and bundled.stat().st_size > 1000 else None


def ensure_credits_music(dest: Path, *, force: bool = False) -> Path:
    """Quiet dark-ambient pad for chat credits (generated locally, no kick loop)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not force and dest.exists() and dest.stat().st_size > 1000:
        return dest
    sr = 44100
    dur = 32.0
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(11)

    def midi(m: float) -> float:
        return 440.0 * (2.0 ** ((m - 69.0) / 12.0))

    def pad(freq: float, amp: float, attack: float, phase: float) -> np.ndarray:
        env = np.minimum(t / attack, 1.0) * np.minimum((dur - 0.2 - t).clip(min=0) / 5.0, 1.0)
        detune = 1.0 + 0.0028 * np.sin(2 * math.pi * 0.06 * t + phase)
        fund = np.sin(2 * math.pi * freq * detune * t + phase)
        odd = 0.28 * np.sin(2 * math.pi * freq * 2.0 * t + phase * 1.2)
        return amp * env * (fund + odd)

    left = np.zeros(n, dtype=np.float64)
    left += pad(midi(33), 0.24, 6.0, 0.15)
    left += pad(midi(45), 0.16, 5.0, 1.05)
    left += pad(midi(48), 0.11, 7.5, 2.1)
    left += pad(midi(52), 0.09, 8.0, 0.6)
    left += pad(midi(55), 0.05, 9.5, 1.7)
    swell = 0.62 + 0.38 * np.sin(2 * math.pi * t / 18.0)
    left *= swell
    left += 0.07 * np.sin(2 * math.pi * 38.0 * t) * (0.5 + 0.5 * np.sin(2 * math.pi * 0.12 * t)) ** 3
    left += rng.standard_normal(n) * 0.008
    # Dark one-pole lowpass (~1.4 kHz).
    alpha = 0.18
    acc = 0.0
    lp = np.empty(n, dtype=np.float64)
    for i, x in enumerate(left):
        acc += alpha * (x - acc)
        lp[i] = acc
    peak = float(np.max(np.abs(lp))) or 1.0
    lp = lp / peak * 0.58
    delay = int(0.018 * sr)
    right = np.concatenate((np.zeros(delay), lp[:-delay])) * 0.96
    stereo = np.column_stack((lp, right)).astype(np.float32)

    wav = dest.with_suffix(".wav")
    import wave

    pcm = (stereo * 32767.0).clip(-32767, 32767).astype(np.int16)
    with wave.open(str(wav), "wb") as fh:
        fh.setnchannels(2)
        fh.setsampwidth(2)
        fh.setframerate(sr)
        fh.writeframes(pcm.tobytes())
    ffmpeg = which_ffmpeg()
    run_cmd(
        [ffmpeg, "-y", "-i", str(wav), "-c:a", "libmp3lame", "-b:a", "192k", str(dest)],
        capture=True,
    )
    if wav.exists():
        wav.unlink()
    return dest


def credits_duration(nicks: list[str]) -> float:
    if not nicks:
        return 0.0
    return min(
        CREDITS_MAX_SEC,
        max(CREDITS_MIN_SEC, CREDITS_SEC_PER_NICK * len(nicks) + 4.0),
    )


def render_credits(
    dest: Path,
    nicks: list[str],
    *,
    music: Path | None,
    size: tuple[int, int] = (1920, 1080),
) -> Path | None:
    if not nicks:
        return None
    dest.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    dur = credits_duration(nicks)
    ass = dest.with_suffix(".ass")
    _write_ass(ass, nicks, dur=dur, size=size)
    ffmpeg = which_ffmpeg()
    ass_esc = ass.as_posix().replace("\\", "/").replace(":", "\\:")
    vf = (
        f"color=c=0x0a0908:s={w}x{h}:d={dur:.2f}:r=30,"
        "noise=alls=12:allf=t,"
        f"ass='{ass_esc}'"
    )
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "lavfi",
        "-i",
        vf,
    ]
    music_path = music if music and music.exists() else default_credits_music()
    if music_path and music_path.exists():
        cmd += [
            "-stream_loop",
            "-1",
            "-i",
            str(music_path),
            "-t",
            f"{dur:.2f}",
            "-af",
            f"volume=0.16,afade=t=in:st=0:d=0.8,afade=t=out:st={max(0.5, dur - 2.2):.2f}:d=2.0",
            "-shortest",
        ]
    else:
        cmd += [
            "-f",
            "lavfi",
            "-t",
            f"{dur:.2f}",
            "-i",
            "anullsrc=r=48000:cl=stereo",
        ]
    cmd += [
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-b:a",
        "192k",
        str(dest),
    ]
    run_cmd(cmd, capture=True)
    if not dest.exists() or dest.stat().st_size < 1000:
        return None
    return dest


def _write_ass(path: Path, nicks: list[str], *, dur: float, size: tuple[int, int]) -> None:
    w, h = size
    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {w}\n"
        f"PlayResY: {h}\n"
        "WrapStyle: 2\n"
        "\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Title,Arial,{max(18, round(42 * h / 1080))},&H00D2C6AA,&H00000000,&H00100C0A,&H80000000,-1,0,0,0,100,100,0,0,1,3,0,5,40,40,40,1\n"
        f"Style: Nick,Arial,{max(14, round(36 * h / 1080))},&H00ECE4D2,&H00000000,&H00100C0A,&H80000000,0,0,0,0,100,100,0,0,1,2,0,5,40,40,40,1\n"
        "\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    end = _ass_time(dur)
    body = (
        f"Dialogue: 0,0:00:00.00,{end},Title,,0,0,0,,"
        r"{\fad(400,400)}чат. спасибо что были"
        "\n"
    )
    # Scroll nicks as one block
    block = r"\N".join(_ass_escape(n) for n in nicks)
    travel = h + 80 * min(40, len(nicks) + 4)
    body += (
        f"Dialogue: 0,0:00:00.80,{end},Nick,,0,0,0,,"
        r"{\an8\move("
        f"{w // 2},{h + 40},{w // 2},{-travel}"
        r")}"
        f"{block}\n"
    )
    path.write_text(header + body, encoding="utf-8")


def _ass_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "(").replace("}", ")")


def _ass_time(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def probe_duration(path: Path) -> float:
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
        return 1.0
