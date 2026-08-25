from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from highlight.config import (
    ASR_CHUNK_OVERLAP,
    ASR_CHUNK_SEC,
    ASR_COMPUTE_TYPE,
    ASR_DEVICE_DEFAULT,
    EVENT_ALIAS,
    EVENT_LABELS,
    EVENT_SCORE_THRESHOLD,
    WHISPER_MODEL_DEFAULT,
    run_cmd,
    which_ffprobe,
    write_json,
)
from highlight.models import Cue
from highlight.transcript import assign_streamer_roles, cues_to_utterances


ProgressCb = Callable[[str], None] | None


def transcribe_local(
    wav_path: Path,
    cache_dir: Path,
    *,
    model_size: str = WHISPER_MODEL_DEFAULT,
    device: str = ASR_DEVICE_DEFAULT,
    compute_type: str = ASR_COMPUTE_TYPE,
    on_progress: ProgressCb = None,
) -> list:
    """faster-whisper + diarize + PANNs → enriched Utterance list."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    duration = _audio_duration(wav_path)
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
        from faster_whisper import WhisperModel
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
            if on_progress:
                on_progress(f"загрузка Whisper {model_size} ({device})…")
            try:
                model = WhisperModel(model_size, device=device, compute_type=compute_type)
            except Exception:
                if on_progress:
                    on_progress("CUDA недоступна — Whisper на CPU (медленно)")
                model = WhisperModel(model_size, device="cpu", compute_type="int8")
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
        segments, _info = model.transcribe(
            str(chunk_wav),
            language="ru",
            vad_filter=True,
            word_timestamps=False,
            condition_on_previous_text=False,
        )
        payload_segs = []
        for seg in segments:
            payload_segs.append(
                {
                    "start": float(seg.start),
                    "end": float(seg.end),
                    "text": (seg.text or "").strip(),
                }
            )
        payload = {"segments": payload_segs}
        write_json(chunk_json, payload)
        all_cues.extend(_cues_from_whisper_payload(payload, start))
    all_cues.sort(key=lambda c: c.start)
    return all_cues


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
        result = diarize(str(wav_path))
    except Exception as exc:
        if on_progress:
            on_progress(f"диаризация не удалась ({exc}) — без спикеров")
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
        import soundfile as sf
        from panns_inference import AudioTagging, labels as panns_labels
    except Exception as exc:
        if on_progress:
            on_progress(f"panns-inference недоступен ({exc}) — без событий")
        return []

    try:
        at = AudioTagging(checkpoint_path=None, device=("cuda" if device.startswith("cuda") else "cpu"))
    except Exception:
        try:
            at = AudioTagging(checkpoint_path=None, device="cpu")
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


def transcribe_window_words(
    wav_path: Path,
    t0: float,
    t1: float,
    *,
    model_size: str = WHISPER_MODEL_DEFAULT,
    device: str = ASR_DEVICE_DEFAULT,
    compute_type: str = ASR_COMPUTE_TYPE,
) -> list[dict]:
    """Word timestamps for a short window, as absolute times on wav_path."""
    t0 = max(0.0, float(t0))
    t1 = max(t0 + 0.35, float(t1))
    model = _load_word_model(model_size, device, compute_type)
    if model is None:
        return []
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
        segments, _info = model.transcribe(
            str(tmp_path),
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
    except Exception:
        return []
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


def _load_word_model(model_size: str, device: str, compute_type: str):
    global _WORD_MODEL, _WORD_MODEL_KEY
    key = (model_size, device, compute_type)
    if _WORD_MODEL is not None and _WORD_MODEL_KEY == key:
        return _WORD_MODEL
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return None
    try:
        _WORD_MODEL = WhisperModel(model_size, device=device, compute_type=compute_type)
    except Exception:
        try:
            _WORD_MODEL = WhisperModel(model_size, device="cpu", compute_type="int8")
            key = (model_size, "cpu", "int8")
        except Exception:
            _WORD_MODEL = None
            _WORD_MODEL_KEY = None
            return None
    _WORD_MODEL_KEY = key
    return _WORD_MODEL

