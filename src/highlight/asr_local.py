from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

from highlight.config import (
    ASR_CHUNK_OVERLAP,
    ASR_CHUNK_SEC,
    ASR_COMPUTE_TYPE,
    ASR_DEVICE_DEFAULT,
    ASR_ENGINE_DEFAULT,
    EVENT_ALIAS,
    EVENT_LABELS,
    EVENT_SCORE_THRESHOLD,
    GIGAAM_CHUNK_SEC,
    WHISPER_MODEL_DEFAULT,
    current_asr_engine,
    parse_asr_engine,
    run_cmd,
    which_ffmpeg,
    which_ffprobe,
    write_json,
)
from highlight.models import Cue
from highlight.transcript import assign_streamer_roles, cues_to_utterances

ProgressCb = Callable[[str], None] | None


def _whisper_cpu_threads() -> int:
    return max(1, os.cpu_count() or 4)


def transcribe_local(
    wav_path: Path,
    cache_dir: Path,
    *,
    model_size: str = WHISPER_MODEL_DEFAULT,
    device: str = ASR_DEVICE_DEFAULT,
    compute_type: str = ASR_COMPUTE_TYPE,
    engine: str = ASR_ENGINE_DEFAULT,
    on_progress: ProgressCb = None,
) -> list:
    """Local ASR (Whisper или GigaAM) + diarize + PANNs → Utterance list."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    duration = _audio_duration(wav_path)
    engine = parse_asr_engine(engine)
    if engine == "gigaam":
        cues = _gigaam_cues(
            wav_path,
            cache_dir / "gigaam",
            duration=duration,
            on_progress=on_progress,
        )
    else:
        cues = _whisper_cues(
            wav_path,
            cache_dir / "whisper",
            duration=duration,
            model_size=model_size,
            device=device,
            compute_type=compute_type,
            on_progress=on_progress,
        )
    speakers = _diarize_segments(wav_path, cache_dir / "diarize.json", on_progress=on_progress)
    events = _panns_events(
        wav_path,
        cache_dir / "events.json",
        duration=duration,
        device=device,
        on_progress=on_progress,
    )
    cues = _attach_speakers(cues, speakers)
    cues = _attach_events(cues, events)
    write_json(cache_dir / "cues_enriched.json", [_cue_dict(c) for c in cues])
    utterances = cues_to_utterances(cues)
    utterances = assign_streamer_roles(utterances)
    write_json(cache_dir / "utterances_local.json", [_utt_dict(u) for u in utterances])
    write_json(cache_dir / f"utterances_{engine}.json", [_utt_dict(u) for u in utterances])
    if on_progress:
        on_progress(f"локальный ASR готов: {len(utterances)} реплик")
    return utterances


def _cue_dict(c: Cue) -> dict:
    return {
        "start": c.start,
        "end": c.end,
        "text": c.text,
        "speaker": c.speaker,
        "events": list(c.events),
    }


def _utt_dict(u) -> dict:
    return {
        "id": u.id,
        "start": u.start,
        "end": u.end,
        "text": u.text,
        "speaker": u.speaker,
        "role": u.role,
        "events": list(u.events),
        "speech_kind": getattr(u, "speech_kind", "original") or "original",
    }


def _audio_duration(path: Path) -> float:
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


def _gigaam_cues(
    wav_path: Path,
    cache_dir: Path,
    *,
    duration: float,
    on_progress: ProgressCb,
) -> list[Cue]:
    from highlight.asr_engines import transcribe_gigaam_file
    from highlight.config import check_cancelled

    cache_dir.mkdir(parents=True, exist_ok=True)
    chunks: list[tuple[float, float]] = []
    t = 0.0
    while t < duration:
        end = min(duration, t + GIGAAM_CHUNK_SEC)
        chunks.append((t, end))
        if end >= duration:
            break
        t = end
    all_cues: list[Cue] = []
    for idx, (start, end) in enumerate(chunks):
        check_cancelled()
        chunk_json = cache_dir / f"chunk_{idx:04d}.json"
        if chunk_json.exists():
            payload = json.loads(chunk_json.read_text(encoding="utf-8"))
            all_cues.extend(_cues_from_whisper_payload(payload, start))
            if on_progress:
                on_progress(f"gigaam кэш {idx + 1}/{len(chunks)}")
            continue
        if on_progress:
            on_progress(
                f"gigaam {idx + 1}/{len(chunks)} ({start / 60:.1f}–{end / 60:.1f} мин)"
            )
        chunk_wav = cache_dir / f"chunk_{idx:04d}.wav"
        if not chunk_wav.exists() or chunk_wav.stat().st_size < 1000:
            run_cmd(
                [
                    which_ffmpeg(),
                    "-y",
                    "-ss",
                    f"{start:.3f}",
                    "-t",
                    f"{max(0.5, end - start):.3f}",
                    "-i",
                    str(wav_path),
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    str(chunk_wav),
                ],
                capture=True,
            )
        text = transcribe_gigaam_file(
            chunk_wav,
            on_progress=on_progress if idx == 0 else None,
        )
        payload = {
            "segments": [
                {
                    "start": 0.0,
                    "end": max(0.5, end - start),
                    "text": text,
                }
            ]
        }
        write_json(chunk_json, payload)
        all_cues.extend(_cues_from_whisper_payload(payload, start))
    all_cues.sort(key=lambda c: c.start)
    return all_cues


def _whisper_cues(
    wav_path: Path,
    cache_dir: Path,
    *,
    duration: float,
    model_size: str,
    device: str,
    compute_type: str,
    on_progress: ProgressCb,
) -> list[Cue]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        from faster_whisper import WhisperModel  # noqa: F401 — проверка, что пакет установлен
    except ImportError as exc:
        raise RuntimeError(
            "Нет faster-whisper. Установите: pip install faster-whisper "
            "и CUDA-сборку torch под вашу GPU."
        ) from exc

    chunks: list[tuple[float, float]] = []
    t = 0.0
    while t < duration:
        end = min(duration, t + ASR_CHUNK_SEC)
        chunks.append((t, end))
        if end >= duration:
            break
        t = end - ASR_CHUNK_OVERLAP

    all_cues: list[Cue] = []
    model = None
    for idx, (start, end) in enumerate(chunks):
        chunk_json = cache_dir / f"chunk_{idx:04d}.json"
        if chunk_json.exists():
            payload = json.loads(chunk_json.read_text(encoding="utf-8"))
            all_cues.extend(_cues_from_whisper_payload(payload, start))
            if on_progress:
                on_progress(f"whisper кэш {idx + 1}/{len(chunks)}")
            continue
        if model is None:
            had = _WORD_MODEL is not None and _WORD_MODEL_KEY == (
                model_size,
                device,
                compute_type,
            )
            if on_progress and not had:
                on_progress(
                    f"загрузка Whisper {model_size} ({device}, CPU×{_whisper_cpu_threads()})…"
                )
            model = _load_word_model(
                model_size, device, compute_type, on_progress=None
            )
            if model is None:
                raise RuntimeError("Не удалось загрузить Whisper.")
            if on_progress and had:
                on_progress(f"Whisper {model_size} уже в памяти")
        if on_progress:
            on_progress(f"whisper {idx + 1}/{len(chunks)} ({start / 60:.1f}–{end / 60:.1f} мин)")
        from highlight.config import which_ffmpeg

        chunk_wav = cache_dir / f"chunk_{idx:04d}.wav"
        if not chunk_wav.exists() or chunk_wav.stat().st_size < 1000:
            run_cmd(
                [
                    which_ffmpeg(),
                    "-y",
                    "-ss",
                    f"{start:.3f}",
                    "-t",
                    f"{max(0.5, end - start):.3f}",
                    "-i",
                    str(wav_path),
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    str(chunk_wav),
                ],
                capture=True,
            )
        payload_segs = _whisper_segment_payloads(
            model,
            str(chunk_wav),
            on_progress=on_progress,
        )
        payload = {"segments": payload_segs}
        write_json(chunk_json, payload)
        all_cues.extend(_cues_from_whisper_payload(payload, start))
    all_cues.sort(key=lambda c: c.start)
    return all_cues


def _vad_unavailable(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "onnxruntime" in text or "vad filter" in text or "_array_api" in text


def _whisper_segment_payloads(
    model: Any,
    wav: str,
    *,
    on_progress: ProgressCb,
) -> list[dict[str, Any]]:
    kwargs = {
        "language": "ru",
        "word_timestamps": False,
        "condition_on_previous_text": False,
    }

    def _collect(vad: bool) -> list[dict[str, Any]]:
        segments, _info = model.transcribe(wav, vad_filter=vad, **kwargs)
        out: list[dict[str, Any]] = []
        for seg in segments:
            out.append(
                {
                    "start": float(seg.start),
                    "end": float(seg.end),
                    "text": (seg.text or "").strip(),
                }
            )
        return out

    try:
        return _collect(True)
    except Exception as exc:
        if not _vad_unavailable(exc):
            raise
        if on_progress:
            on_progress("Silero VAD недоступен (NumPy/onnxruntime) — Whisper без фильтра")
        return _collect(False)


def _cues_from_whisper_payload(payload: dict, offset: float) -> list[Cue]:
    cues: list[Cue] = []
    for seg in payload.get("segments") or []:
        text = str(seg.get("text") or "").strip()
        if not text:
            continue
        cues.append(
            Cue(
                start=float(seg.get("start") or 0) + offset,
                end=float(seg.get("end") or 0) + offset,
                text=text,
            )
        )
    return cues


_PANNS_CKPT_NAME = "Cnn14_mAP=0.431.pth"
_PANNS_CKPT_URL = (
    "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1"
)
_PANNS_CKPT_MIN_BYTES = 300_000_000


def _read_wav_for_silero(path: str, sampling_rate: int = 16000):
    """Load wav for Silero VAD without torchcodec (torchaudio 2.9+)."""
    import numpy as np
    import soundfile as sf
    import torch

    audio, sr = sf.read(path, dtype="float32")
    if getattr(audio, "ndim", 1) > 1:
        audio = audio.mean(axis=1)
    wav = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
    if int(sr) != int(sampling_rate) and wav.numel() > 1:
        import torchaudio

        wav = torchaudio.transforms.Resample(int(sr), int(sampling_rate))(
            wav.unsqueeze(0)
        ).squeeze(0)
    return wav.squeeze(0)


@contextmanager
def _silero_soundfile_audio():
    try:
        import silero_vad
        import silero_vad.utils_vad as vad_utils
    except ImportError:
        yield
        return
    orig_pkg = getattr(silero_vad, "read_audio", None)
    orig_mod = getattr(vad_utils, "read_audio", None)
    silero_vad.read_audio = _read_wav_for_silero
    vad_utils.read_audio = _read_wav_for_silero
    try:
        yield
    finally:
        if orig_pkg is not None:
            silero_vad.read_audio = orig_pkg
        if orig_mod is not None:
            vad_utils.read_audio = orig_mod


def _http_download(url: str, dest: Path, *, min_bytes: int, on_progress: ProgressCb) -> None:
    import httpx

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    if part.exists():
        try:
            part.unlink()
        except OSError:
            pass
    with httpx.Client(follow_redirects=True, timeout=120.0) as client:
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("Content-Length") or 0)
            n = 0
            last = -1
            with part.open("wb") as out:
                for chunk in resp.iter_bytes(1024 * 256):
                    if not chunk:
                        continue
                    out.write(chunk)
                    n += len(chunk)
                    if on_progress and total > 0:
                        pct = int(n * 100 / total)
                        if pct >= last + 10:
                            last = pct
                            on_progress(
                                f"качаю {dest.name} {n / 1e6:.0f}/{total / 1e6:.0f} МБ"
                            )
    size = part.stat().st_size if part.is_file() else 0
    if size < min_bytes:
        try:
            part.unlink(missing_ok=True)
        except OSError:
            pass
        raise RuntimeError(f"скачался битый {dest.name} ({size} байт)")
    part.replace(dest)


def _panns_data_dir() -> Path:
    return Path.home() / "panns_data"


def _panns_checkpoint_path() -> Path:
    return _panns_data_dir() / _PANNS_CKPT_NAME


def _ensure_panns_checkpoint(*, on_progress: ProgressCb = None) -> Path:
    dest = _panns_checkpoint_path()
    if dest.is_file() and dest.stat().st_size >= _PANNS_CKPT_MIN_BYTES:
        return dest
    if dest.exists():
        try:
            dest.unlink()
        except OSError:
            pass
    if on_progress:
        on_progress("нет весов PANNs — качаю Cnn14 (~327 МБ, один раз)")
    _http_download(
        _PANNS_CKPT_URL,
        dest,
        min_bytes=_PANNS_CKPT_MIN_BYTES,
        on_progress=on_progress,
    )
    return dest


def _diarize_segments(
    wav_path: Path,
    cache_path: Path,
    *,
    on_progress: ProgressCb,
) -> list[tuple[float, float, str]]:
    if cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        return [(float(a), float(b), str(s)) for a, b, s in raw]
    if on_progress:
        on_progress("диаризация спикеров…")
    try:
        from diarize import diarize
    except ImportError:
        if on_progress:
            on_progress("пакет diarize не установлен — без спикеров")
        return []
    try:
        with _silero_soundfile_audio():
            result = diarize(str(wav_path))
    except Exception as exc:
        msg = " ".join(str(exc).split())
        if on_progress:
            on_progress(f"диаризация не удалась ({msg}) — без спикеров")
        return []
    segments: list[tuple[float, float, str]] = []
    items = result
    if hasattr(result, "segments"):
        items = result.segments
    elif isinstance(result, dict) and "segments" in result:
        items = result["segments"]
    for item in items or []:
        if isinstance(item, dict):
            start = float(item.get("start") or item.get("start_time") or 0)
            end = float(item.get("end") or item.get("end_time") or start)
            sp = str(item.get("speaker") or item.get("label") or "SPEAKER_00")
        elif isinstance(item, (list, tuple)) and len(item) >= 3:
            start, end, sp = float(item[0]), float(item[1]), str(item[2])
        else:
            start = float(getattr(item, "start", getattr(item, "start_time", 0)))
            end = float(getattr(item, "end", getattr(item, "end_time", start)))
            sp = str(getattr(item, "speaker", getattr(item, "label", "SPEAKER_00")))
        segments.append((start, end, sp))
    write_json(cache_path, segments)
    return segments


def _ensure_panns_labels() -> None:
    """panns_inference expects ~/panns_data/class_labels_indices.csv on import."""
    home = Path.home()
    data_dir = home / "panns_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    labels_csv = data_dir / "class_labels_indices.csv"
    if labels_csv.exists() and labels_csv.stat().st_size > 1000:
        return
    url = (
        "https://raw.githubusercontent.com/qiuqiangkong/audioset_tagging_cnn/"
        "master/metadata/class_labels_indices.csv"
    )
    try:
        import httpx

        with httpx.Client(follow_redirects=True, timeout=60.0) as client:
            resp = client.get(url)
            resp.raise_for_status()
            labels_csv.write_bytes(resp.content)
    except Exception:
        # Minimal stub so import doesn't crash; tagging will be empty
        if not labels_csv.exists():
            labels_csv.write_text(
                "index,mid,display_name\n0,/m/0dgw9r,Human sounds\n",
                encoding="utf-8",
            )


def _panns_events(
    wav_path: Path,
    cache_path: Path,
    *,
    duration: float,
    device: str,
    on_progress: ProgressCb,
) -> list[tuple[float, float, str]]:
    if cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        return [(float(a), float(b), str(s)) for a, b, s in raw]
    if on_progress:
        on_progress("детекция смеха/ора (PANNs)…")
    try:
        _ensure_panns_labels()
        ckpt = _ensure_panns_checkpoint(on_progress=on_progress)
        import soundfile as sf
        from panns_inference import AudioTagging
        from panns_inference import labels as panns_labels
    except Exception as exc:
        if on_progress:
            on_progress(f"panns-inference недоступен ({exc}) — без событий")
        return []

    try:
        at = AudioTagging(
            checkpoint_path=str(ckpt),
            device=("cuda" if device.startswith("cuda") else "cpu"),
        )
    except Exception:
        try:
            at = AudioTagging(checkpoint_path=str(ckpt), device="cpu")
        except Exception as exc:
            if on_progress:
                on_progress(f"PANNs не запустился ({exc})")
            return []

    wanted = set(EVENT_LABELS)
    label_to_idx = {name: i for i, name in enumerate(panns_labels) if name in wanted}
    if not label_to_idx:
        for i, name in enumerate(panns_labels):
            for w in wanted:
                if w.lower() in name.lower():
                    label_to_idx[name] = i

    events: list[tuple[float, float, str]] = []
    window = 10.0
    hop = 5.0
    t = 0.0
    while t < duration:
        if on_progress and int(t) % 600 < hop:
            on_progress(f"PANNs ~{t / 60:.0f} мин")
        try:
            audio, sr = sf.read(
                str(wav_path),
                start=int(t * 16000),
                stop=int((t + window) * 16000),
                dtype="float32",
            )
        except Exception:
            break
        if audio is None or len(audio) < 1600:
            break
        if getattr(audio, "ndim", 1) > 1:
            audio = audio.mean(axis=1)
        try:
            clipwise, _ = at.inference(audio[None, :])
            scores = clipwise[0]
        except Exception:
            t += hop
            continue
        for name, idx in label_to_idx.items():
            if idx >= len(scores):
                continue
            if float(scores[idx]) >= EVENT_SCORE_THRESHOLD:
                alias = EVENT_ALIAS.get(name, name.lower())
                events.append((t, min(duration, t + window), alias))
        t += hop

    events.sort()
    merged: list[tuple[float, float, str]] = []
    for start, end, lab in events:
        if merged and merged[-1][2] == lab and start <= merged[-1][1] + 1.0:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end), lab)
        else:
            merged.append((start, end, lab))
    write_json(cache_path, merged)
    return merged


def _attach_speakers(cues: list[Cue], speakers: list[tuple[float, float, str]]) -> list[Cue]:
    if not speakers:
        return cues
    for cue in cues:
        mid = (cue.start + cue.end) / 2
        best = None
        best_ov = 0.0
        for a, b, sp in speakers:
            lo = max(cue.start, a)
            hi = min(cue.end, b)
            ov = max(0.0, hi - lo)
            if ov > best_ov:
                best_ov = ov
                best = sp
            elif best is None and a <= mid <= b:
                best = sp
        if best:
            cue.speaker = best
    return cues


def _attach_events(cues: list[Cue], events: list[tuple[float, float, str]]) -> list[Cue]:
    if not events:
        return cues
    for cue in cues:
        found: list[str] = []
        for a, b, lab in events:
            if b < cue.start - 0.5 or a > cue.end + 0.5:
                continue
            if lab not in found:
                found.append(lab)
        cue.events = found
    return cues


_WORD_MODEL = None
_WORD_MODEL_KEY: tuple[str, str, str] | None = None
_WORD_CACHE: list[tuple[str, float, float, tuple[str, ...], list[dict]]] = []
_WORD_CACHE_LIMIT = 64
_WAV_MEM: tuple[str, float, Any] | None = None
_COVER_SLOP = 0.12
_DELTA_MAX_SEC = 12.0
_DELTA_OVERLAP_SEC = 1.0
_GIGAAM_SHORT_SEC = 24.5


def warmup_word_model(
    *,
    wav_path: Path | None = None,
    model_size: str = WHISPER_MODEL_DEFAULT,
    device: str = ASR_DEVICE_DEFAULT,
    compute_type: str = ASR_COMPUTE_TYPE,
    engine: str | None = None,
    on_progress: ProgressCb = None,
) -> None:
    """Load the selected ASR (and audio.wav) once so later windows do not pay startup."""
    name = parse_asr_engine(engine) if engine else current_asr_engine()
    if name == "gigaam":
        from highlight.asr_engines import cached_gigaam_model

        cached_gigaam_model(on_progress=on_progress)
    else:
        _load_word_model(model_size, device, compute_type, on_progress=on_progress)
    if wav_path is not None and wav_path.is_file():
        _wav_samples(wav_path, on_progress=on_progress)


def transcribe_window_words(
    wav_path: Path,
    t0: float,
    t1: float,
    *,
    model_size: str = WHISPER_MODEL_DEFAULT,
    device: str = ASR_DEVICE_DEFAULT,
    compute_type: str = ASR_COMPUTE_TYPE,
    engine: str | None = None,
    on_progress: ProgressCb = None,
) -> list[dict]:
    """Word timestamps for a short window, as absolute times on wav_path."""
    t0 = max(0.0, float(t0))
    t1 = max(t0 + 0.35, float(t1))
    name = parse_asr_engine(engine) if engine else current_asr_engine()
    key = (name, model_size, device, compute_type)
    path_key = str(wav_path.resolve()) if wav_path.exists() else str(wav_path)
    hit = _cache_lookup(path_key, t0, t1, key)
    if hit is not None:
        return hit
    if name == "gigaam":
        from highlight.asr_engines import cached_gigaam_model

        model = cached_gigaam_model(on_progress=None)
        infer = _infer_gigaam_window_words
        label = "GigaAM"
    else:
        model = _load_word_model(model_size, device, compute_type, on_progress=on_progress)
        infer = _infer_window_words
        label = "Whisper"
    if model is None:
        return []
    delta_src = _cache_extend_base(path_key, t0, t1, key)
    started = time.perf_counter()
    if delta_src is not None:
        dt0, dt1, base = delta_src
        extra = infer(model, wav_path, dt0, dt1)
        if extra:
            words = _merge_window_words(base, extra)
        else:
            words = infer(model, wav_path, t0, t1)
    else:
        words = infer(model, wav_path, t0, t1)
    elapsed = time.perf_counter() - started
    if on_progress:
        from highlight.config import format_ts_short

        on_progress(
            f"{label} окна {format_ts_short(t0)}–{format_ts_short(t1)} {elapsed:.1f}с"
        )
    _cache_store(path_key, t0, t1, key, words)
    return words


def words_in_window(
    words: list[dict], t0: float, t1: float
) -> list[dict]:
    return [
        w
        for w in words
        if float(w.get("end") or 0) > t0 - 0.02
        and float(w.get("start") or 0) < t1 + 0.02
    ]


def _cache_lookup(
    path_key: str,
    t0: float,
    t1: float,
    key: tuple[str, ...],
) -> list[dict] | None:
    for p, a, b, k, words in reversed(_WORD_CACHE):
        if p != path_key or k != key:
            continue
        if abs(a - t0) <= 0.04 and abs(b - t1) <= 0.04:
            return list(words)
        if a <= t0 + _COVER_SLOP and b >= t1 - _COVER_SLOP:
            return words_in_window(words, t0, t1)
    return None


def _cache_extend_base(
    path_key: str,
    t0: float,
    t1: float,
    key: tuple[str, ...],
) -> tuple[float, float, list[dict]] | None:
    """If a cached window almost covers the request, infer only the new edge."""
    best: tuple[float, float, list[dict], float] | None = None
    for p, a, b, k, words in reversed(_WORD_CACHE):
        if p != path_key or k != key:
            continue
        overlap = min(b, t1) - max(a, t0)
        if overlap < (t1 - t0) * 0.55:
            continue
        extra_left = max(0.0, a - t0)
        extra_right = max(0.0, t1 - b)
        extra = extra_left + extra_right
        if extra <= 0.08 or extra > _DELTA_MAX_SEC:
            continue
        if extra_left > 0.08 and extra_right > 0.08:
            continue
        if best is None or extra < best[3]:
            best = (a, b, words, extra)
    if best is None:
        return None
    a, b, words, _extra = best
    if t0 < a - 0.08:
        return max(0.0, t0), min(t1, a + _DELTA_OVERLAP_SEC), list(words)
    if t1 > b + 0.08:
        return max(t0, b - _DELTA_OVERLAP_SEC), t1, list(words)
    return None


def _merge_window_words(base: list[dict], extra: list[dict]) -> list[dict]:
    if not extra:
        return list(base)
    extra_start = min(float(w.get("start") or 0) for w in extra)
    extra_end = max(float(w.get("end") or 0) for w in extra)
    kept = [
        w
        for w in base
        if float(w.get("end") or 0) <= extra_start + 0.08
        or float(w.get("start") or 0) >= extra_end - 0.08
    ]
    merged = kept + list(extra)
    merged.sort(key=lambda w: (float(w.get("start") or 0), float(w.get("end") or 0)))
    return merged


def _cache_store(
    path_key: str,
    t0: float,
    t1: float,
    key: tuple[str, ...],
    words: list[dict],
) -> None:
    _WORD_CACHE.append((path_key, t0, t1, key, list(words)))
    overflow = len(_WORD_CACHE) - _WORD_CACHE_LIMIT
    if overflow > 0:
        del _WORD_CACHE[:overflow]


def _wav_samples(wav_path: Path, *, on_progress: ProgressCb = None) -> Any | None:
    global _WAV_MEM
    try:
        st = wav_path.stat()
    except OSError:
        return None
    path_key = str(wav_path.resolve())
    if (
        _WAV_MEM is not None
        and _WAV_MEM[0] == path_key
        and abs(_WAV_MEM[1] - st.st_mtime) < 0.01
    ):
        return _WAV_MEM[2]
    if on_progress:
        on_progress("читаю audio.wav в память…")
    started = time.perf_counter()
    audio = None
    try:
        from faster_whisper.audio import decode_audio

        audio = decode_audio(str(wav_path), sampling_rate=16000)
    except Exception:
        audio = None
    if audio is None:
        return None
    _WAV_MEM = (path_key, st.st_mtime, audio)
    if on_progress:
        on_progress(f"audio.wav в памяти {time.perf_counter() - started:.1f}с")
    return audio


def _infer_gigaam_window_words(model: Any, wav_path: Path, t0: float, t1: float) -> list[dict]:
    audio = _wav_samples(wav_path)
    if audio is not None:
        try:
            i0 = max(0, int(t0 * 16000))
            i1 = min(len(audio), max(i0 + 1, int(t1 * 16000)))
            chunk = audio[i0:i1]
            if getattr(chunk, "size", 0) < 400:
                return []
            return _gigaam_words_from_samples(model, chunk, t0, t1)
        except Exception:
            pass
    return _gigaam_words_from_ffmpeg(model, wav_path, t0, t1)


def _gigaam_words_from_samples(model: Any, audio: Any, t0: float, t1: float) -> list[dict]:
    import os
    import tempfile

    import numpy as np
    import soundfile as sf

    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim > 1:
        samples = samples.reshape(-1)
    if samples.size < 400:
        return []
    fd, name = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    tmp = Path(name)
    try:
        sf.write(str(tmp), samples, 16000)
        return _gigaam_words_from_file(model, tmp, t0, t1)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _gigaam_words_from_ffmpeg(model: Any, wav_path: Path, t0: float, t1: float) -> list[dict]:
    import os
    import tempfile

    fd, name = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    tmp = Path(name)
    try:
        run_cmd(
            [
                which_ffmpeg(),
                "-y",
                "-ss",
                f"{t0:.3f}",
                "-t",
                f"{max(0.35, t1 - t0):.3f}",
                "-i",
                str(wav_path),
                "-ac",
                "1",
                "-ar",
                "16000",
                str(tmp),
            ],
            capture=True,
            check=False,
        )
        if not tmp.exists() or tmp.stat().st_size < 400:
            return []
        return _gigaam_words_from_file(model, tmp, t0, t1)
    except Exception:
        return []
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _gigaam_words_from_file(model: Any, wav_file: Path, t0: float, t1: float) -> list[dict]:
    span = max(0.35, t1 - t0)
    path = str(wav_file)
    longform = span > _GIGAAM_SHORT_SEC and hasattr(model, "transcribe_longform")
    try:
        raw = _gigaam_call_transcribe(model, path, longform=longform)
    except ValueError:
        if longform or not hasattr(model, "transcribe_longform"):
            raise
        raw = _gigaam_call_transcribe(model, path, longform=True)
    return _gigaam_result_to_words(raw, t0, t1)


def _gigaam_call_transcribe(model: Any, path: str, *, longform: bool) -> Any:
    fn = model.transcribe_longform if longform else model.transcribe
    try:
        return fn(path, word_timestamps=True)
    except TypeError:
        return fn(path)


def _gigaam_result_to_words(raw: Any, t0: float, t1: float) -> list[dict]:
    from highlight.asr_engines import _coerce_transcript

    out: list[dict] = []
    items = getattr(raw, "words", None)
    if items:
        out.extend(_offset_word_items(items, t0))
    else:
        for seg in getattr(raw, "segments", None) or []:
            out.extend(_offset_word_items(getattr(seg, "words", None) or [], t0))
    if out:
        return out
    text = _coerce_transcript(raw)
    if text:
        return [{"start": t0, "end": max(t0 + 0.05, t1), "text": text}]
    return []


def _offset_word_items(items: Any, t0: float) -> list[dict]:
    words: list[dict] = []
    for item in items or []:
        if isinstance(item, dict):
            ws = float(item.get("start") or 0.0) + t0
            we = float(item.get("end") or ws) + t0
            text = str(item.get("text") or item.get("word") or "").strip()
        else:
            ws = float(getattr(item, "start", 0) or 0) + t0
            we = float(getattr(item, "end", 0) or ws) + t0
            text = str(
                getattr(item, "text", None) or getattr(item, "word", "") or ""
            ).strip()
        if not text:
            continue
        if we <= ws:
            we = ws + 0.05
        words.append({"start": ws, "end": we, "text": text})
    return words


def _infer_window_words(model: Any, wav_path: Path, t0: float, t1: float) -> list[dict]:
    audio = _wav_samples(wav_path)
    if audio is not None:
        try:
            i0 = max(0, int(t0 * 16000))
            i1 = min(len(audio), max(i0 + 1, int(t1 * 16000)))
            chunk = audio[i0:i1]
            if getattr(chunk, "size", 0) < 400:
                return []
            return _words_from_transcribe(model, chunk, t0)
        except Exception:
            pass
    return _infer_window_words_ffmpeg(model, wav_path, t0, t1)


def _words_from_transcribe(model: Any, audio: Any, t0: float) -> list[dict]:
    segments, _info = model.transcribe(
        audio,
        language="ru",
        vad_filter=False,
        word_timestamps=True,
        condition_on_previous_text=False,
    )
    words: list[dict] = []
    for seg in segments:
        for item in getattr(seg, "words", None) or []:
            ws = float(getattr(item, "start", 0) or 0) + t0
            we = float(getattr(item, "end", 0) or ws) + t0
            text = str(
                getattr(item, "word", None) or getattr(item, "text", "") or ""
            ).strip()
            if not text:
                continue
            if we <= ws:
                we = ws + 0.05
            words.append({"start": ws, "end": we, "text": text})
    return words


def _infer_window_words_ffmpeg(model: Any, wav_path: Path, t0: float, t1: float) -> list[dict]:
    import os
    import tempfile

    from highlight.config import which_ffmpeg

    fd, name = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    tmp_path = Path(name)
    try:
        run_cmd(
            [
                which_ffmpeg(),
                "-y",
                "-ss",
                f"{t0:.3f}",
                "-t",
                f"{t1 - t0:.3f}",
                "-i",
                str(wav_path),
                "-ac",
                "1",
                "-ar",
                "16000",
                str(tmp_path),
            ],
            capture=True,
            check=False,
        )
        if not tmp_path.exists() or tmp_path.stat().st_size < 400:
            return []
        return _words_from_transcribe(model, str(tmp_path), t0)
    except Exception:
        return []
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


def _load_word_model(
    model_size: str,
    device: str,
    compute_type: str,
    *,
    on_progress: ProgressCb = None,
):
    global _WORD_MODEL, _WORD_MODEL_KEY
    key = (model_size, device, compute_type)
    if _WORD_MODEL is not None and _WORD_MODEL_KEY == key:
        return _WORD_MODEL
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return None
    threads = _whisper_cpu_threads()
    if on_progress:
        on_progress(
            f"загрузка Whisper {model_size} ({device}, CPU×{threads}) в память…"
        )
    started = time.perf_counter()
    try:
        _WORD_MODEL = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            cpu_threads=threads,
        )
    except Exception:
        try:
            if on_progress:
                on_progress("CUDA недоступна — Whisper на CPU (медленно)")
            _WORD_MODEL = WhisperModel(
                model_size,
                device="cpu",
                compute_type="int8",
                cpu_threads=threads,
            )
            key = (model_size, "cpu", "int8")
        except Exception:
            _WORD_MODEL = None
            _WORD_MODEL_KEY = None
            return None
    _WORD_MODEL_KEY = key
    if on_progress:
        on_progress(
            f"Whisper {model_size} готов {time.perf_counter() - started:.1f}с — дальше без перезагрузки"
        )
    return _WORD_MODEL

