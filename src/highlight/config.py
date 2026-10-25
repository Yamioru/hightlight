from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
load_dotenv()

_cancel_state = threading.local()


class OperationCancelled(RuntimeError):
    """Raised at a safe boundary when the current UI job was stopped."""


@contextmanager
def cancellation_scope(event: threading.Event):
    previous = getattr(_cancel_state, "event", None)
    _cancel_state.event = event
    try:
        yield
    finally:
        _cancel_state.event = previous


def cancellation_requested() -> bool:
    event = getattr(_cancel_state, "event", None)
    return bool(event is not None and event.is_set())


def check_cancelled() -> None:
    if cancellation_requested():
        raise OperationCancelled("Остановлено пользователем")

WINDOW_SEC = 20 * 60
WINDOW_OVERLAP = 60
PAUSE_SPLIT = 1.2
NEIGHBOR_GAP = 3.0
PAD_BEFORE = 0.12
PAD_AFTER = 0.55
DOWNLOAD_PAD = 3.0
HOOK_ONSET_LOOKBACK = 0.9
HOOK_SYLLABLE_BLEED = 0.12
CUT_SEEK_STAMP = "abs_ss_transcode_v1"
MIN_DURATION_MIN = 20
PREFERRED_DURATION_MIN = 25
MAX_DURATION_MIN = 30
STORY_CLIP_MAX_SEC = 330.0
STORY_EXTEND_SEC = 75.0
STORY_FILL_MIN_SEC = 18.0
HYPE_FILL_MIN_SEC = 12.0
TITLE_CARD_SEC = 0.0
VIDEO_HEIGHT_DEFAULT = 1080
PREVIEW_HEIGHT = 240
FULL_SOURCE_MAX_HEIGHT = 360
DEFAULT_MODE = "mix"
HYPE_KINDS = frozenset({"funny", "rage", "clutch", "drama", "hook"})
BOOKEND_KINDS = frozenset({"greeting", "farewell", "hook"})
MIX_HYPE_RATIO = 0.28
VAD_EDGE_PAD = 2.5
VAD_TAIL_LOOKAHEAD = 2.5
VAD_WORD_LOOKBACK = 1.2
SPEECH_END_PAD = 0.55
TAIL_SILENCE_PAD = 3.5
TAIL_SILENCE_GAP = 0.8
MAX_INTERNAL_SILENCE_SEC = 8.0
SPLIT_KEEP_PAUSE_SEC = 1.2
WORD_END_SLACK = 0.35
EDGE_SILENCE_SEC = 1.0
EDGE_FADE_SEC = 1.0
EDGE_FADE_LOOSE_SEC = 0.15
SKIP_DIP_SEC = 0.3
SKIP_AFADE_SEC = 0.5
SKIP_DIP_WASH = False  # True = audio wash only, no black dip on join=skip
NEXT_UTTERANCE_GUARD = 0.15
NEXT_UTTERANCE_MIN = 0.04
HOOK_TARGET_SEC = 15.0
HOOK_MIN_TOTAL = 12.0
HOOK_MAX_TOTAL = 18.0
SHORT_MAX_SEC = 59.0
SHORT_MIN_STORY_SEC = 8.0
# One YouTube fetch for a short: room to trim/extend without another download.
SHORT_RAW_PAD_SEC = 24.0
SCRIPT_VERIFY_ROUNDS = 3
SHORT_INTERNAL_SILENCE_SEC = 3.5
SHORT_SKIP_STUB_SEC = 6.0
SHORT_END_PAD_SEC = 0.1
SHORT_END_AUDIO_FADE_SEC = 0.3
SHORT_END_VIDEO_FADE_SEC = 2.0
SHORT_COUNT_MIN = 1
SHORT_COUNT_MAX = 4
SHORT_COUNT_PREF = 3
SHORT_CONCAT_PAD = 0.15
SHORT_W = 1080
SHORT_H = 1920
SHORT_TOP_RATIO = 0.42
SHORT_TOP_MIN_RATIO = 0.30
SHORT_TOP_MAX_RATIO = 0.45
SHORT_HASHTAGS = "#Shorts #dota2 #highlights #twitch"
SHORT_SKIP_START_SEC = 10 * 60
SHORT_CTA_DEFAULT = "ТУТ ВСЁ ПОШЛО НЕ ПО ПЛАНУ"
SHORT_CTA_MAX_CHARS = 36
SHORT_CTA_MAX_WORDS = 7
SHORT_CTA_BAR_ALPHA = 168
WEBCAM_MIN_W_RATIO = 0.22
WEBCAM_MIN_H_RATIO = 0.32
WEBCAM_MAX_W_RATIO = 0.42
WEBCAM_MAX_H_RATIO = 0.50
WEBCAM_SCORE_MIN = 0.78
HOOK_CLIP_MIN = 1.0
HOOK_CLIP_MAX = 4.0
HOOK_CLIP_SLACK = 0.4
WORD_EDGE_WINDOW = 1.2
HOOK_MIN_SPEECH_SEC = 0.7
HOOK_MIN_TEXT = 6
HOOK_SPEECH_RATIO = 0.45
GREETING_MAX_SEC = 30.0
FAREWELL_MAX_SEC = 25.0
BOOKEND_MIN_SEC = 8.0
BOOKEND_MAX_UTTERANCES = 5
END_FADE_SEC = 2.6
AUDIO_XFADE = 0.12
PUNCH_FRAMES = 6
PUNCH_ZOOM = 1.00
SNAP_HEAD_FRAMES = 6
SNAP_HEAD_SCALE = 0.90
SNAP_TAIL_FRAMES = 8
SNAP_TAIL_SEC = 0.22
INTRO_SOUND = ROOT / "assets" / "intro.mp3"
INTRO_ZOOM_START = 1.0
INTRO_ZOOM_HUSH = 1.0
INTRO_ZOOM = 1.15
INTRO_HIT_FALLBACK = 2.0
INTRO_RUMBLE_SEC = 1.0
INTRO_HUSH_SEC = 1.0
INTRO_PUNCH_FRAMES = 8
BRIDGE_SEC = 1.2
CREDITS_MIN_SEC = 8.0
CREDITS_MAX_SEC = 25.0
CREDITS_SEC_PER_NICK = 0.4

GROQ_ASH = 7200
GROQ_ASD = 28800
GROQ_MAX_FILE_MB = 24
GROQ_CHUNK_SEC = 10 * 60
GROQ_CHUNK_OVERLAP = 2.0

# Сначала свежие Flash (3.x). Лимиты RPM/RPD у каждой модели свои.
# flash-latest в конце: часто алиас на ту же 3.7 и делит с ней квоту.
GEMINI_MODELS_DEFAULT = (
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3-flash-preview",
    "gemini-2.5-flash",
    "gemini-flash-latest",
)
# Бесплатный Flash обычно ~10 RPM. Держим 9, чтобы не упираться в 429.
GEMINI_MAP_CONCURRENCY = 9
GROQ_WHISPER_MODEL = "whisper-large-v3-turbo"

# Local GPU ASR
DEFAULT_ASR = "local"
WHISPER_MODEL_DEFAULT = "large-v3"
ASR_DEVICE_DEFAULT = "cuda"
ASR_COMPUTE_TYPE = "float16"
ASR_CHUNK_SEC = 10 * 60
ASR_CHUNK_OVERLAP = 2.0
ASR_ENGINE_DEFAULT = "whisper"
ASR_ENGINES = ("whisper", "gigaam")
GIGAAM_CHUNK_SEC = 20.0
GREETING_WINDOW_SEC = 20 * 60
FAREWELL_WINDOW_SEC = 25 * 60
EVENT_SCORE_THRESHOLD = 0.25
EVENT_LABELS = (
    "Laughter",
    "Baby laughter",
    "Giggle",
    "Chuckle, chortle",
    "Crying, sobbing",
    "Baby cry, infant cry",
    "Screaming",
    "Shout",
    "Yell",
    "Applause",
    "Cheering",
    "Crowd",
)
EVENT_ALIAS = {
    "Laughter": "laughter",
    "Baby laughter": "laughter",
    "Giggle": "laughter",
    "Chuckle, chortle": "laughter",
    "Crying, sobbing": "crying",
    "Baby cry, infant cry": "crying",
    "Screaming": "scream",
    "Shout": "scream",
    "Yell": "scream",
    "Applause": "applause",
    "Cheering": "cheering",
    "Crowd": "cheering",
}

CONTINUATION_START = frozenset(
    {
        "и",
        "а",
        "ну",
        "ну вот",
        "короче",
        "в общем",
        "вообще",
        "так",
        "типа",
        "это",
        "вот",
        "да",
        "нет",
        "ну это",
        "и вот",
        "и короче",
        "потому",
        "потому что",
        "если",
        "когда",
        "чтобы",
        "но",
    }
)

OPEN_END_WORDS = frozenset(
    {
        "и",
        "а",
        "но",
        "что",
        "как",
        "когда",
        "если",
        "потому",
        "короче",
        "типа",
        "ну",
        "вот",
        "это",
        "под",
        "в",
        "на",
        "с",
        "к",
        "у",
        "от",
        "из",
        "для",
        "про",
        "чтобы",
        "который",
        "которая",
        "которые",
        "там",
        "тут",
        "ещё",
        "еще",
        "просто",
        "типа",
        "будто",
        "именно",
    }
)


def mode_output_name(mode: str) -> str:
    return "highlight" if mode == "mix" else mode


def split_gemini_api_keys(raw: str) -> tuple[str, ...]:
    """Split GEMINI_API_KEY / GEMINI_API_KEYS on commas, semicolons, or whitespace."""
    parts = re.split(r"[\s,;]+", (raw or "").strip())
    out: list[str] = []
    for part in parts:
        item = part.strip()
        if item and item not in out:
            out.append(item)
    return tuple(out)


def gemini_api_keys() -> tuple[str, ...]:
    """One or more Gemini API keys. GEMINI_API_KEYS wins, else GEMINI_API_KEY (multi ok)."""
    multi = (os.getenv("GEMINI_API_KEYS") or "").strip()
    single = (os.getenv("GEMINI_API_KEY") or "").strip()
    keys = split_gemini_api_keys(multi) if multi else ()
    if not keys:
        keys = split_gemini_api_keys(single)
    if not keys:
        raise RuntimeError(
            "Нет GEMINI_API_KEY. Скопируйте .env.example в .env и вставьте ключ "
            "(можно несколько через запятую или GEMINI_API_KEYS=...)."
        )
    return keys


def gemini_api_key() -> str:
    """Active/first Gemini API key (compat). Prefer gemini_api_keys() for failover."""
    return gemini_api_keys()[0]


def gemini_models() -> tuple[str, ...]:
    preferred = os.getenv("GEMINI_MODEL", "").strip()
    if preferred:
        rest = tuple(m for m in GEMINI_MODELS_DEFAULT if m != preferred)
        return (preferred, *rest)
    return GEMINI_MODELS_DEFAULT


def gemini_map_concurrency() -> int:
    raw = (os.getenv("GEMINI_MAP_CONCURRENCY") or "").strip()
    if raw:
        try:
            return max(1, min(20, int(raw)))
        except ValueError:
            pass
    return GEMINI_MAP_CONCURRENCY


def groq_api_key() -> str:
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Нет GROQ_API_KEY. Нужен для расшифровки, если на видео нет субтитров.")
    return key


def which_ffmpeg() -> str:
    exe = shutil.which("ffmpeg") or shutil.which("ffmpeg.exe")
    if not exe:
        raise RuntimeError(
            "ffmpeg не найден в PATH. Установите ffmpeg и перезапустите терминал."
        )
    return exe


def which_ffprobe() -> str:
    exe = shutil.which("ffprobe") or shutil.which("ffprobe.exe")
    if not exe:
        raise RuntimeError("ffprobe не найден в PATH (идёт вместе с ffmpeg).")
    return exe


_NVENC_ARGV = (
    "-c:v",
    "h264_nvenc",
    "-preset",
    "p4",
    "-tune",
    "hq",
    "-rc",
    "vbr",
    "-cq",
    "20",
    "-b:v",
    "0",
    "-profile:v",
    "high",
)
_X264_ARGV = ("-c:v", "libx264", "-preset", "veryfast", "-crf", "20")
VIDEO_ENCODER_DEFAULT = "gpu"
_tls = threading.local()
_nvenc_ok: bool | None = None
_encoder_cache: dict[str, tuple[str, ...]] = {}


def parse_video_encoder(raw: str | None) -> str:
    """Return gpu | cpu | auto. Empty uses env HIGHLIGHT_VIDEO_ENCODER, else gpu."""
    text = (raw if raw is not None else os.getenv("HIGHLIGHT_VIDEO_ENCODER", "")).strip().lower()
    if not text:
        return VIDEO_ENCODER_DEFAULT
    if text in {"cpu", "x264", "libx264"}:
        return "cpu"
    if text in {"gpu", "nvenc", "h264_nvenc", "cuda"}:
        return "gpu"
    if text == "auto":
        return "auto"
    raise ValueError("video encoder: gpu, cpu или auto")


def parse_asr_engine(raw: str | None) -> str:
    text = (raw or "").strip().lower()
    if not text:
        return ASR_ENGINE_DEFAULT
    if text in {"giga", "gigaam", "gigaam-v3", "v3", "v3_e2e_rnnt"}:
        return "gigaam"
    if text in {"whisper", "faster-whisper", "large-v3"}:
        return "whisper"
    raise ValueError("asr-engine: whisper или gigaam")


def current_asr_engine() -> str:
    override = getattr(_tls, "asr_engine", None)
    if override:
        return override
    return ASR_ENGINE_DEFAULT


def bind_asr_engine(choice: str | None) -> str:
    engine = parse_asr_engine(choice)
    _tls.asr_engine = engine
    return engine


@contextmanager
def asr_engine_scope(choice: str | None):
    """Pin local ASR (whisper / gigaam) for this thread: transcript, snap, verify."""
    prev = getattr(_tls, "asr_engine", None)
    had = hasattr(_tls, "asr_engine")
    _tls.asr_engine = parse_asr_engine(choice)
    try:
        yield _tls.asr_engine
    finally:
        if had:
            _tls.asr_engine = prev
        elif hasattr(_tls, "asr_engine"):
            delattr(_tls, "asr_engine")


def _wanted_video_encoder() -> str:
    override = getattr(_tls, "choice", None)
    if override:
        return override
    return parse_video_encoder(None)


@contextmanager
def video_encoder_scope(choice: str | None):
    """Pin montage codec for this thread (gpu NVENC / cpu libx264)."""
    prev = getattr(_tls, "choice", None)
    had = hasattr(_tls, "choice")
    _tls.choice = parse_video_encoder(choice)
    try:
        yield _tls.choice
    finally:
        if had:
            _tls.choice = prev
        elif hasattr(_tls, "choice"):
            delattr(_tls, "choice")


def _nvenc_encodes(ffmpeg: str) -> bool:
    probe = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=256x256:d=0.12:r=30",
        "-frames:v",
        "3",
        *_NVENC_ARGV,
        "-pix_fmt",
        "yuv420p",
        "-an",
        "-f",
        "null",
        "-",
    ]
    try:
        proc = subprocess.run(
            probe,
            capture_output=True,
            text=True,
            timeout=25,
            encoding="utf-8",
            errors="replace",
            **_no_window_kwargs(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return proc.returncode == 0


def nvenc_available() -> bool:
    global _nvenc_ok
    if _nvenc_ok is not None:
        return _nvenc_ok
    try:
        ffmpeg = which_ffmpeg()
    except RuntimeError:
        _nvenc_ok = False
        return False
    _nvenc_ok = _nvenc_encodes(ffmpeg)
    return _nvenc_ok


def _ensure_video_encoder() -> tuple[str, ...]:
    want = _wanted_video_encoder()
    cached = _encoder_cache.get(want)
    if cached is not None:
        return cached
    if want == "cpu" or not nvenc_available():
        argv = _X264_ARGV
    else:
        argv = _NVENC_ARGV
    _encoder_cache[want] = argv
    return argv


def ffmpeg_encoder_name() -> str:
    argv = _ensure_video_encoder()
    return argv[1] if len(argv) > 1 else "libx264"


def ffmpeg_encoder_notice() -> str:
    want = _wanted_video_encoder()
    name = ffmpeg_encoder_name()
    if want == "cpu":
        return "кодек видео: libx264 (CPU)"
    if name == "h264_nvenc":
        return "кодек видео: h264_nvenc (NVENC, GPU)"
    return "кодек видео: libx264 (CPU; NVENC недоступен)"


def video_encoder_status() -> dict[str, object]:
    want = parse_video_encoder(None)
    nvenc = nvenc_available()
    resolved = "libx264" if want == "cpu" or not nvenc else "h264_nvenc"
    return {"default": want, "nvenc": nvenc, "resolved": resolved}


def ffmpeg_vencode(
    *,
    audio: bool = True,
    pix_fmt: bool = True,
    movflags: bool = False,
) -> list[str]:
    """H.264 encode args: NVENC when the GPU/ffmpeg allow it, else libx264."""
    args = list(_ensure_video_encoder())
    if pix_fmt:
        args += ["-pix_fmt", "yuv420p"]
    if audio:
        args += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]
    if movflags:
        args += ["-movflags", "+faststart"]
    return args


def find_intro_sound(explicit: Path | None = None) -> Path | None:
    """assets/intro.mp3 from repo root or cwd; optional --intro-sound wins."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    candidates.extend(
        [
            INTRO_SOUND,
            Path.cwd() / "assets" / "intro.mp3",
            ROOT / "assets" / "intro.mp3",
        ]
    )
    seen: set[str] = set()
    for path in candidates:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        try:
            if path.is_file() and path.stat().st_size > 1000:
                return path
        except OSError:
            continue
    return None


def _no_window_kwargs() -> dict:
    """Hide child console windows when this process has no console itself.

    After an in-UI restart the server is DETACHED (no console); every
    ffmpeg/ffprobe child would otherwise pop its own console window.
    With a real console (CLI) output keeps flowing there untouched.
    """
    if os.name != "nt":
        return {}
    try:
        import ctypes

        if ctypes.windll.kernel32.GetConsoleWindow():  # type: ignore[attr-defined]
            return {}
    except Exception:
        pass
    startupinfo = subprocess.STARTUPINFO()
    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startupinfo.wShowWindow = 0  # SW_HIDE
    return {
        "startupinfo": startupinfo,
        "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0),
    }


def run_cmd(
    args: list[str],
    *,
    check: bool = True,
    capture: bool = False,
    cwd: Path | None = None,
    retries: int | None = None,
) -> subprocess.CompletedProcess[str]:
    argv = list(args)
    name = Path(argv[0]).name.lower() if argv else ""
    if "ffmpeg" in name and "ffprobe" not in name and "-hide_banner" not in argv:
        argv = [argv[0], "-hide_banner", *argv[1:]]
    if retries is None:
        # Overnight encode flakes (NVENC driver hiccups) — soft retry only for ffmpeg.
        retries = 2 if ("ffmpeg" in name and "ffprobe" not in name) else 0

    def _once() -> subprocess.CompletedProcess[str]:
        check_cancelled()
        proc = subprocess.Popen(
            argv,
            stdout=subprocess.PIPE if capture else None,
            stderr=subprocess.PIPE if capture else None,
            text=True,
            cwd=cwd,
            encoding="utf-8",
            errors="replace",
            **_no_window_kwargs(),
        )
        stdout = ""
        stderr = ""
        while True:
            try:
                stdout, stderr = proc.communicate(timeout=0.25)
                break
            except subprocess.TimeoutExpired:
                if cancellation_requested():
                    proc.terminate()
                    try:
                        proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    raise OperationCancelled("Остановлено пользователем")
        completed = subprocess.CompletedProcess(argv, proc.returncode, stdout, stderr)
        if check and proc.returncode:
            raise subprocess.CalledProcessError(
                proc.returncode, argv, output=stdout, stderr=stderr
            )
        return completed

    if retries <= 0:
        return _once()
    from highlight.retry import retry_call

    return retry_call(
        _once,
        attempts=max(1, int(retries) + 1),
        base=2.0,
        label=Path(argv[0]).name if argv else "cmd",
    )


def canvas_size(height: int) -> tuple[int, int]:
    """Output frame for `-q`. 240 is a fast preview; 1080 is the final cut."""
    h = int(height)
    if h >= 1080:
        return 1920, 1080
    if h >= 720:
        return 1280, 720
    if h >= 480:
        return 854, 480
    if h >= 360:
        return 640, 360
    return 426, 240


def normalize_quality(height: int) -> int:
    return canvas_size(height)[1]


def vf_fit(width: int, height: int, *, extra: str = "") -> str:
    return (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,fps=30{extra}"
    )


def youtube_t_url(video_id: str, seconds: float) -> str:
    return f"https://youtu.be/{video_id}?t={max(0, int(seconds))}"


def youtube_watch_url(video_id: str) -> str:
    return f"https://youtu.be/{video_id.strip()}"


HIGHLIGHT_YT_ID_FILE = "youtube_id.txt"
_SHORT_STREAM_LINE = re.compile(
    r"(?im)^(?:стрим|stream)\s*:\s*https?://\S+\s*$"
)
_SHORT_CONTINUE_LINE = re.compile(
    r"(?im)^продолжение в хайлайте стрима\s*:\s*https?://\S+\s*$"
)


def save_highlight_youtube_id(highlight_dir: Path, video_id: str) -> Path:
    vid = (video_id or "").strip()
    dest = highlight_dir / HIGHLIGHT_YT_ID_FILE
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(vid + "\n", encoding="utf-8")
    return dest


def load_highlight_youtube_id(highlight_dir: Path) -> str:
    path = highlight_dir / HIGHLIGHT_YT_ID_FILE
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8").strip().splitlines()[0].strip()


def apply_short_highlight_link(text: str, yt_id: str) -> str:
    """Drop old stream URL; add youtu.be link to the uploaded highlight."""
    body = _SHORT_CONTINUE_LINE.sub("", _SHORT_STREAM_LINE.sub("", text or ""))
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    vid = (yt_id or "").strip()
    if not vid:
        return body
    url = youtube_watch_url(vid)
    if url in body:
        return body
    return (body + f"\n\nПродолжение в хайлайте стрима: {url}").strip()


# YouTube snippet.tags — суммарно ≤ 500 символов (лимит API).
# Пробел в теге YouTube считает как кавычки вокруг фразы (+2 к лимиту).
# Нейтральный запасной список. Свой ник, игру и ключевые слова канала
# положите в youtube_tags.txt (см. youtube_tags.example.txt).
DEFAULT_YT_TAGS: tuple[str, ...] = (
    "стрим",
    "хайлайты",
    "хайлайт",
    "лучшие моменты",
    "нарезка стрима",
    "смешные моменты",
    "прохождение",
    "twitch",
    "highlights",
    "stream highlights",
    "funny moments",
    "gaming",
    "games",
    "shorts",
)
YT_TAGS_MAX_CHARS = 500
YT_TAG_MAX_CHARS = 30
YT_TOPIC_TAGS_MAX_CHARS = 100
DEFAULT_YT_CATEGORY_ID = "20"
DEFAULT_YT_LANGUAGE = "ru"
YT_TAGS_FILE = "youtube_tags.txt"
YT_TAGS_EXAMPLE = "youtube_tags.example.txt"
_YT_TAGS_SOURCE_HINT = {
    "project": "этот стрим (хайлайт и шортс)",
    "global": "общие теги (youtube_tags.txt в корне)",
    "example": "шаблон youtube_tags.example.txt",
    "builtin": "встроенный список",
}


def youtube_snippet_language() -> dict[str, str]:
    """Title/description + audio language. Stops Studio from guessing en-US."""
    return {
        "defaultLanguage": DEFAULT_YT_LANGUAGE,
        "defaultAudioLanguage": DEFAULT_YT_LANGUAGE,
    }


# Gemini topic tags: format/tone words, not searchable entities.
GENERIC_TOPIC_TAGS: frozenset[str] = frozenset(
    {
        "истории",
        "история",
        "нарезка",
        "нарезки",
        "постирония",
        "ирония",
        "антихайп",
        "хайлайты",
        "хайлайт",
        "highlights",
        "highlight",
        "twitch",
        "стрим",
        "стримы",
        "стример",
        "моменты",
        "лучшие моменты",
        "твич хайлайты",
        "клипы",
        "клип",
        "compilation",
        "recap",
        "stories",
        "story",
        "funny",
        "memes",
        "мем",
        "мемы",
        "вайб",
        "ору",
        "топ",
        "лучший",
        "подкаст",
        "games",
        "game",
        "top",
        "stream",
        "shorts",
        "шортс",
        "youtube",
        "видео",
        "контент",
        "разговоры",
        "разговор",
        "монолог",
        "монологи",
        "вспышки",
        "гаги",
    }
)


def _clean_youtube_tags(tags: list[str] | tuple[str, ...]) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in tags:
        tag = " ".join(str(raw).split()).strip()
        tag = re.sub(r'[<>|]+', "", tag).strip()
        if not tag or len(tag) > YT_TAG_MAX_CHARS:
            continue
        if tag.lower() in seen:
            continue
        seen.add(tag.lower())
        cleaned.append(tag)
    return cleaned


def filter_topic_tags(tags: list[str] | tuple[str, ...]) -> list[str]:
    """Drop format/tone words; keep game names, brands, books, searchable topics."""
    return [
        tag
        for tag in _clean_youtube_tags(tags)
        if tag.casefold() not in GENERIC_TOPIC_TAGS
    ]


def parse_youtube_tags_text(text: str) -> list[str]:
    """Comma- or newline-separated tags; `#` starts a comment."""
    parts: list[str] = []
    for line in (text or "").splitlines():
        raw = line.split("#", 1)[0]
        parts.extend(raw.split(","))
    return _clean_youtube_tags(parts)


def format_youtube_tags_text(tags: list[str] | tuple[str, ...]) -> str:
    return ", ".join(_clean_youtube_tags(tags))


def youtube_tag_cost(tag: str) -> int:
    """YouTube's snippet.tags budget for one keyword, including quote wrapping."""
    n = len(tag)
    if " " in tag:
        n += 2
    return n


def youtube_tags_char_count(tags: list[str] | tuple[str, ...]) -> int:
    cleaned = _clean_youtube_tags(tags)
    if not cleaned:
        return 0
    return sum(youtube_tag_cost(t) for t in cleaned) + len(cleaned) - 1


def stream_dir_from_title(title_file: Path) -> Path | None:
    """`output/<stream_id>` for highlight/title.txt or a short's title.txt."""
    src = Path(title_file).expanduser().resolve()
    parent = src.parent
    if parent.name == "short":
        parent = parent.parent
    elif parent.parent.name in {"shorts", "shorts_draft"} and parent.name.isdigit():
        parent = parent.parent.parent
    if parent.name == "highlight" or (parent / "highlight.json").is_file():
        return parent.parent
    return None


def youtube_tags_candidates(work: Path | None = None) -> list[Path]:
    out: list[Path] = []
    if work is not None:
        out.append(Path(work) / YT_TAGS_FILE)
    out.append(ROOT / YT_TAGS_FILE)
    out.append(ROOT / YT_TAGS_EXAMPLE)
    return out


def find_youtube_tags_file(
    work: Path | None = None,
    explicit: Path | None = None,
) -> Path | None:
    if explicit is not None:
        path = Path(explicit)
        return path if path.is_file() else None
    for cand in youtube_tags_candidates(work):
        if cand.is_file():
            return cand
    return None


def load_youtube_tags(
    work: Path | None = None,
    *,
    title_file: Path | None = None,
    explicit: Path | None = None,
) -> list[str]:
    resolved = Path(work) if work is not None else None
    if resolved is None and title_file is not None:
        resolved = stream_dir_from_title(title_file)
    path = find_youtube_tags_file(resolved, explicit)
    if path is None:
        return list(DEFAULT_YT_TAGS)
    tags = parse_youtube_tags_text(path.read_text(encoding="utf-8", errors="replace"))
    return tags or list(DEFAULT_YT_TAGS)


def youtube_tags_info(
    work: Path | None = None,
    *,
    title_file: Path | None = None,
    explicit: Path | None = None,
) -> dict[str, object]:
    resolved = Path(work) if work is not None else None
    if resolved is None and title_file is not None:
        resolved = stream_dir_from_title(title_file)
    path = find_youtube_tags_file(resolved, explicit)
    tags = load_youtube_tags(resolved, explicit=explicit)
    fitted = fit_youtube_tags(tags)
    project_path = (resolved / YT_TAGS_FILE) if resolved is not None else None
    has_override = bool(project_path and project_path.is_file())
    if path is None:
        source = "builtin"
    elif path.name == YT_TAGS_EXAMPLE:
        source = "example"
    elif project_path is not None and path.resolve() == project_path.resolve():
        source = "project"
    else:
        source = "global"
    used = youtube_tags_char_count(fitted)
    hint = (
        f"{_YT_TAGS_SOURCE_HINT[source]} · {len(fitted)} из {len(tags)} тегов "
        f"в лимите YouTube ({used}/{YT_TAGS_MAX_CHARS} симв.)"
    )
    return {
        "tags": tags,
        "text": format_youtube_tags_text(tags),
        "fitted": fitted,
        "fitted_chars": used,
        "source": source,
        "hint": hint,
        "path": str(path) if path else "",
        "has_override": has_override,
    }


def save_youtube_tags_text(path: Path, text: str) -> Path:
    dest = Path(path)
    tags = parse_youtube_tags_text(text)
    if not tags:
        if dest.is_file():
            dest.unlink()
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(format_youtube_tags_text(tags) + "\n", encoding="utf-8")
    return dest


def fit_youtube_tags(tags: list[str] | tuple[str, ...], *, limit: int = YT_TAGS_MAX_CHARS) -> list[str]:
    """Keep tag order; drop from the end until joined length fits YouTube's cap."""
    cleaned = _clean_youtube_tags(tags)
    while cleaned:
        if youtube_tags_char_count(cleaned) <= limit:
            return cleaned
        cleaned.pop()
    return cleaned


def load_stream_meta_json(work: Path | None) -> dict:
    if work is None:
        return {}
    path = Path(work) / "meta.json"
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return raw if isinstance(raw, dict) else {}


def game_tags_from_meta(meta: dict | None) -> list[str]:
    if not meta:
        return []
    out: list[str] = []
    for key in ("game", "game_en"):
        val = " ".join(str(meta.get(key) or "").split()).strip()
        if val:
            out.append(val)
    return out


def topic_tags_from_title_file(title_file: Path | None) -> list[str]:
    if title_file is None:
        return []
    folder = Path(title_file).expanduser().resolve().parent
    for name in ("short.json", "highlight.json"):
        path = folder / name
        if not path.is_file():
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(raw, dict):
            return [str(x) for x in (raw.get("tags") or []) if str(x).strip()]
    return []


def compose_youtube_tags(
    *,
    game: list[str] | tuple[str, ...] | None = None,
    topic: list[str] | tuple[str, ...] | None = None,
    standard: list[str] | tuple[str, ...] | None = None,
    topic_limit: int = YT_TOPIC_TAGS_MAX_CHARS,
    limit: int = YT_TAGS_MAX_CHARS,
) -> list[str]:
    """Game + topical extras (≤100 chars) first, then the channel's standard tags."""
    topic_fitted = fit_youtube_tags(filter_topic_tags(topic or []), limit=topic_limit)
    return fit_youtube_tags(
        [*(game or []), *topic_fitted, *(standard or [])],
        limit=limit,
    )


def resolve_upload_tags(
    title_file: Path | None = None,
    *,
    work: Path | None = None,
    standard: list[str] | None = None,
    explicit: Path | None = None,
) -> list[str]:
    resolved = Path(work) if work is not None else None
    if resolved is None and title_file is not None:
        resolved = stream_dir_from_title(title_file)
    if standard is None:
        standard = load_youtube_tags(
            resolved, title_file=title_file, explicit=explicit
        )
    return fit_youtube_tags(standard)


def resolve_upload_category(
    title_file: Path | None = None,
    *,
    work: Path | None = None,
) -> str:
    resolved = Path(work) if work is not None else None
    if resolved is None and title_file is not None:
        resolved = stream_dir_from_title(title_file)
    cid = str(load_stream_meta_json(resolved).get("category_id") or "").strip()
    return cid if cid.isdigit() else DEFAULT_YT_CATEGORY_ID


def format_ts(seconds: float) -> str:
    seconds = max(0.0, seconds)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"


def format_ts_short(seconds: float) -> str:
    seconds = int(max(0, float(seconds)))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def parse_json_loose(text: str) -> object:
    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", raw)
        if not match:
            raise
        return json.loads(match.group(0))


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def sleep_backoff(attempt: int, base: float = 4.0) -> None:
    time.sleep(min(60.0, base * (2 ** attempt)))
