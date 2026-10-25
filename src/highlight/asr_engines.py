from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any, Callable

from highlight.config import (
    ASR_COMPUTE_TYPE,
    ASR_DEVICE_DEFAULT,
    WHISPER_MODEL_DEFAULT,
)

ProgressCb = Callable[[str], None] | None

ENGINE_IDS = ("whisper", "gigaam")
ENGINE_LABELS = {
    "whisper": "Whisper large-v3",
    "gigaam": "GigaAM",
}


def parse_engines(raw: str | list[str] | None) -> list[str]:
    if raw is None:
        return list(ENGINE_IDS)
    if isinstance(raw, str):
        parts = [p.strip().lower() for p in raw.replace(";", ",").split(",")]
    else:
        parts = [str(p).strip().lower() for p in raw]
    out: list[str] = []
    for name in parts:
        if name in ENGINE_IDS and name not in out:
            out.append(name)
    return out or list(ENGINE_IDS)


def transcribe_text(
    engine: str,
    wav_path: Path,
    *,
    on_progress: ProgressCb = None,
) -> str:
    name = (engine or "").strip().lower()
    if name == "whisper":
        return _transcribe_whisper(wav_path, on_progress=on_progress)
    if name == "gigaam":
        return _transcribe_gigaam(wav_path, on_progress=on_progress)
    raise RuntimeError(f"Неизвестный ASR-движок: {engine}")


def timed_transcribe(
    engine: str,
    wav_path: Path,
    *,
    duration_sec: float,
    on_progress: ProgressCb = None,
) -> dict[str, Any]:
    label = ENGINE_LABELS.get(engine, engine)
    started = time.perf_counter()
    try:
        text = transcribe_text(engine, wav_path, on_progress=on_progress)
        elapsed = time.perf_counter() - started
        rtf = elapsed / duration_sec if duration_sec > 0.05 else 0.0
        return {
            "id": engine,
            "label": label,
            "ok": True,
            "elapsed_sec": round(elapsed, 3),
            "rtf": round(rtf, 4),
            "text": (text or "").strip(),
            "error": "",
        }
    except Exception as exc:
        elapsed = time.perf_counter() - started
        rtf = elapsed / duration_sec if duration_sec > 0.05 else 0.0
        return {
            "id": engine,
            "label": label,
            "ok": False,
            "elapsed_sec": round(elapsed, 3),
            "rtf": round(rtf, 4),
            "text": "",
            "error": _short_engine_error(exc),
        }


def _short_engine_error(exc: BaseException) -> str:
    text = str(exc).strip() or type(exc).__name__
    low = text.lower()
    if "no kernel image" in low or "cuda capability" in low:
        return pytorch_cuda_hint()
    if "_array_api" in low or "onnxruntime" in low:
        first = text.splitlines()[0]
        return (
            f"{first} — NumPy 2 сломал onnxruntime. "
            'Остановите UI и: py -3 -m pip install "numpy<2"'
        )
    return text.splitlines()[0][:500]


def pytorch_cuda_ok() -> bool:
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        x = torch.zeros(8, device="cuda")
        y = (x + 1).sum()
        torch.cuda.synchronize()
        return float(y.item()) == 8.0
    except Exception:
        return False


_TORCH_CUDA_INSTALL_HINT = (
    "Нужен torch с CUDA 12.8+: py -3 -m pip install --upgrade torch torchvision "
    "torchaudio --index-url https://download.pytorch.org/whl/cu128"
)


def pytorch_cuda_hint() -> str:
    try:
        import torch

        name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "GPU"
        cap = (
            torch.cuda.get_device_capability(0)
            if torch.cuda.is_available()
            else (0, 0)
        )
        ver = getattr(torch, "__version__", "?")
        return (
            f"PyTorch {ver} не запускает ядра на {name} (sm_{cap[0]}{cap[1]}). "
            "Whisper (faster-whisper) карту видит, GigaAM — это torch. "
            + _TORCH_CUDA_INSTALL_HINT
        )
    except Exception:
        return "CUDA-ядра PyTorch недоступны на этой видеокарте. " + _TORCH_CUDA_INSTALL_HINT


def _transcribe_whisper(wav_path: Path, *, on_progress: ProgressCb) -> str:
    from highlight.asr_local import _load_word_model

    model = _load_word_model(
        WHISPER_MODEL_DEFAULT,
        ASR_DEVICE_DEFAULT,
        ASR_COMPUTE_TYPE,
        on_progress=on_progress,
    )
    if model is None:
        raise RuntimeError("Не удалось загрузить Whisper (faster-whisper).")
    if on_progress:
        on_progress("Whisper распознаёт окно…")
    # Стенд уже вырезал окно: Silero VAD не нужен и ломается на NumPy 2 + старый onnxruntime.
    segments, _info = model.transcribe(
        str(wav_path),
        language="ru",
        vad_filter=False,
        word_timestamps=False,
        condition_on_previous_text=False,
    )
    parts: list[str] = []
    for seg in segments:
        text = str(getattr(seg, "text", "") or "").strip()
        if text:
            parts.append(text)
    return " ".join(parts).strip()


def _transcribe_gigaam(wav_path: Path, *, on_progress: ProgressCb) -> str:
    model = cached_gigaam_model(on_progress=on_progress)
    if on_progress:
        if pytorch_cuda_ok():
            on_progress("GigaAM распознаёт окно…")
        else:
            on_progress(
                "GigaAM на CPU (PyTorch без ядер для этой GPU) — "
                "для 10 минут лучше окно 1–3 мин"
            )
    wav_sec = _wav_duration(wav_path)
    if wav_sec <= 24.5:
        raw = model.transcribe(str(wav_path))
    else:
        raw = _gigaam_longform_or_chunks(
            model, wav_path, wav_sec, on_progress=on_progress
        )
    return _coerce_transcript(raw)


def transcribe_gigaam_file(wav_path: Path, *, on_progress: ProgressCb = None) -> str:
    model = cached_gigaam_model(on_progress=on_progress)
    return _coerce_transcript(model.transcribe(str(wav_path)))


_GIGAAM_MODEL: Any = None
_GIGAAM_LABEL = ""


def gigaam_cache_dir() -> Path:
    return Path.home() / ".cache" / "gigaam"


def _gigaam_ckpt_path(name: str) -> Path:
    return gigaam_cache_dir() / f"{name}.ckpt"


def _gigaam_ckpt_ready(name: str) -> bool:
    path = _gigaam_ckpt_path(name)
    try:
        return path.is_file() and path.stat().st_size > 1_000_000
    except OSError:
        return False


def cached_gigaam_model(*, on_progress: ProgressCb = None) -> Any:
    global _GIGAAM_MODEL, _GIGAAM_LABEL
    if _GIGAAM_MODEL is not None:
        if on_progress:
            on_progress(f"GigaAM {_GIGAAM_LABEL} уже в памяти")
        return _GIGAAM_MODEL
    try:
        import gigaam
    except ImportError as exc:
        raise RuntimeError(
            "Нет GigaAM. Установите: "
            "py -3 -m pip install git+https://github.com/salute-developers/GigaAM.git"
        ) from exc
    _GIGAAM_MODEL = _load_gigaam(gigaam, on_progress=on_progress)
    return _GIGAAM_MODEL


def _gigaam_torch_device() -> str:
    return "cuda" if pytorch_cuda_ok() else "cpu"


def _gigaam_model_missing(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "not found" in text or "available model names" in text


def _load_gigaam_named(gigaam: Any, name: str) -> Any:
    device = _gigaam_torch_device()
    cache = str(gigaam_cache_dir())
    last: Exception | None = None
    for kwargs in (
        {"device": device, "download_root": cache},
        {"download_root": cache},
        {"device": device},
        {},
    ):
        try:
            model = gigaam.load_model(name, **kwargs)
            if device == "cuda":
                return _maybe_to_cuda(model)
            if hasattr(model, "to"):
                try:
                    return model.to("cpu")
                except Exception:
                    return model
            return model
        except TypeError as exc:
            last = exc
            continue
        except Exception as exc:
            last = exc
            break
    if last is not None:
        raise last
    raise RuntimeError(f"Не удалось загрузить GigaAM {name}.")


def _gigaam_candidates() -> list[str]:
    wanted = ["v3_e2e_rnnt"]
    if _gigaam_ckpt_ready("v3_e2e_rnnt"):
        return wanted
    for name in ("e2e_rnnt", "v2_rnnt", "rnnt"):
        if name not in wanted:
            wanted.append(name)
    return wanted


def _load_gigaam(gigaam: Any, *, on_progress: ProgressCb) -> Any:
    global _GIGAAM_LABEL
    last: Exception | None = None
    for name in _gigaam_candidates():
        cached = _gigaam_ckpt_ready(name) or (
            name == "e2e_rnnt" and _gigaam_ckpt_ready("v3_e2e_rnnt")
        )
        if on_progress:
            if cached:
                on_progress(f"GigaAM {name} с диска ~/.cache/gigaam — не качаю")
            elif name.startswith("v3") or name == "e2e_rnnt":
                on_progress(f"первый раз: качаю GigaAM {name} в ~/.cache/gigaam")
            else:
                on_progress(
                    f"в пакете нет v3 — {name} из кэша. Для v3: "
                    "py -3 -m pip install git+https://github.com/salute-developers/GigaAM.git"
                )
        try:
            model = _load_gigaam_named(gigaam, name)
            _GIGAAM_LABEL = name
            if on_progress:
                on_progress(f"GigaAM {name} готов")
            return model
        except Exception as exc:
            last = exc
            if _gigaam_model_missing(exc):
                continue
            raise
    if last is not None:
        raise last
    raise RuntimeError("Не удалось загрузить GigaAM.")


def _wav_duration(path: Path) -> float:
    from highlight.asr_local import _audio_duration

    return float(_audio_duration(path) or 0.0)


def _gigaam_longform_or_chunks(
    model: Any,
    wav_path: Path,
    duration: float,
    *,
    on_progress: ProgressCb,
) -> Any:
    if hasattr(model, "transcribe_longform"):
        try:
            if on_progress:
                on_progress("GigaAM longform (окно длиннее 25 с)…")
            return model.transcribe_longform(str(wav_path))
        except Exception as exc:
            if on_progress:
                on_progress(
                    f"GigaAM longform недоступен ({exc}); режу на куски по 20 с"
                )
    return _gigaam_chunks(model, wav_path, duration, on_progress=on_progress)


def _gigaam_chunks(
    model: Any,
    wav_path: Path,
    duration: float,
    *,
    on_progress: ProgressCb,
) -> str:
    import tempfile

    from highlight.config import run_cmd, which_ffmpeg

    ffmpeg = which_ffmpeg()
    texts: list[str] = []
    chunk = 20.0
    hop = 19.0
    with tempfile.TemporaryDirectory(prefix="gigaam_") as tmp:
        tdir = Path(tmp)
        start = 0.0
        index = 0
        while start < duration - 0.2:
            end = min(duration, start + chunk)
            dest = tdir / f"c{index:03d}.wav"
            run_cmd(
                [
                    ffmpeg,
                    "-y",
                    "-ss",
                    f"{start:.3f}",
                    "-t",
                    f"{end - start:.3f}",
                    "-i",
                    str(wav_path),
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    str(dest),
                ],
                capture=True,
            )
            if on_progress:
                on_progress(f"GigaAM кусок {start:.0f}–{end:.0f} с")
            chunk_text = _coerce_transcript(model.transcribe(str(dest)))
            if chunk_text:
                texts.append(chunk_text)
            if end >= duration:
                break
            start += hop
            index += 1
    return " ".join(texts)


def _maybe_to_cuda(model: Any) -> Any:
    try:
        if pytorch_cuda_ok() and hasattr(model, "to"):
            return model.to("cuda")
    except Exception:
        pass
    return model


def _coerce_transcript(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw.strip()
    if isinstance(raw, dict):
        return str(raw.get("text") or raw.get("transcription") or "").strip()
    text = getattr(raw, "text", None)
    if text:
        return str(text).strip()
    if isinstance(raw, (list, tuple)):
        parts: list[str] = []
        for item in raw:
            chunk = _coerce_transcript(item)
            if chunk:
                parts.append(chunk)
        return " ".join(parts).strip()
    return str(raw).strip()


def _release_cuda(model: Any = None) -> None:
    try:
        del model
    except Exception:
        pass
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
