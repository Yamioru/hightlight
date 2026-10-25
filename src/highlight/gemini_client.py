"""Shared Gemini API key pool, clients, and request logging."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from google import genai

from highlight.config import ROOT, gemini_api_key, gemini_api_keys
from highlight.gemini_limit import GATE, Kind, ModelLimitGate

_clients_lock = threading.Lock()
_clients: dict[str, genai.Client] = {}
_log_lock = threading.Lock()
_active_lock = threading.Lock()
_active_key: str | None = None
_active_model: str | None = None
_key_notice_lock = threading.Lock()
_key_notices: set[str] = set()


def api_key_id(key: str) -> str:
    """Short stable id for logs (never the full secret)."""
    k = (key or "").strip()
    if not k:
        return "?"
    if len(k) <= 8:
        return k
    return f"{k[:4]}…{k[-4:]}"


def gate_slot(key: str, model: str) -> str:
    return f"{api_key_id(key)}|{model}"


def gemini_request_log_path() -> Path:
    raw = (os.getenv("GEMINI_REQUEST_LOG") or "").strip()
    if raw:
        return Path(raw).expanduser()
    return ROOT / "logs" / "gemini_requests.jsonl"


def prompt_fingerprint(prompt: str) -> str:
    return hashlib.sha256((prompt or "").encode("utf-8", errors="replace")).hexdigest()[:12]


def infer_call_label(prompt: str, explicit: str = "") -> str:
    if (explicit or "").strip():
        return explicit.strip()
    head = (prompt or "")[:240].lower()
    rules = (
        ("map", ("candidates", "window", "выбери моменты")),
        ("hooks", ("hook", "холодн", "punch")),
        ("bookends", ("приветств", "прощани", "greeting", "farewell")),
        ("shorts", ("short", "шортс")),
        ("topic_cues", ("cue", "topic", "обрежь")),
        ("reduce", ("highlight", "таймкод", "duration")),
        ("game", ("игр", "game")),
        ("localize", ("localiz", "перевод", "title")),
    )
    for label, tokens in rules:
        if any(t in head for t in tokens):
            return label
    return "other"


def log_gemini_request(
    *,
    source: str,
    label: str,
    key: str,
    model: str,
    prompt: str,
    attempt: int,
    ok: bool,
    elapsed_ms: float,
    error: str = "",
    response_chars: int = 0,
) -> None:
    """Append one JSONL row per generate_content attempt."""
    path = gemini_request_log_path()
    row = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": source,
        "label": infer_call_label(prompt, label),
        "key": api_key_id(key),
        "model": model,
        "attempt": int(attempt),
        "prompt_chars": len(prompt or ""),
        "prompt_sha": prompt_fingerprint(prompt),
        "prompt_head": " ".join((prompt or "").split())[:180],
        "ok": bool(ok),
        "elapsed_ms": round(float(elapsed_ms), 1),
        "response_chars": int(response_chars),
        "error": " ".join((error or "").split())[:200],
    }
    line = json.dumps(row, ensure_ascii=False)
    with _log_lock:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError:
            return


def client_for(key: str, *, timeout_ms: int | None = None) -> genai.Client:
    """Cached Client per API key (and optional timeout)."""
    from google.genai import types

    kid = api_key_id(key)
    cache_key = f"{kid}|{timeout_ms or 0}"
    with _clients_lock:
        hit = _clients.get(cache_key)
        if hit is not None:
            return hit
        kwargs: dict[str, Any] = {"api_key": key}
        if timeout_ms is not None:
            kwargs["http_options"] = types.HttpOptions(timeout=timeout_ms)
        client = genai.Client(**kwargs)
        _clients[cache_key] = client
        return client


def ready_pairs(
    keys: list[str] | tuple[str, ...],
    models: list[str] | tuple[str, ...],
    *,
    gate: ModelLimitGate | None = None,
) -> list[tuple[str, str]]:
    """(key, model) still allowed by the gate, preferring the last successful pair."""
    g = gate if gate is not None else GATE
    slots = [gate_slot(k, m) for k in keys for m in models]
    ready_slots = set(g.ready(slots))
    pairs = [(k, m) for k in keys for m in models if gate_slot(k, m) in ready_slots]
    with _active_lock:
        ak, am = _active_key, _active_model
    if ak and am and (ak, am) in pairs:
        rest = [p for p in pairs if p != (ak, am)]
        return [(ak, am), *rest]
    # Prefer sticking to the active key even if the model changed.
    if ak:
        same_key = [p for p in pairs if p[0] == ak]
        other = [p for p in pairs if p[0] != ak]
        if same_key:
            return [*same_key, *other]
    return pairs


def wait_s_pairs(
    keys: list[str] | tuple[str, ...],
    models: list[str] | tuple[str, ...],
    *,
    gate: ModelLimitGate | None = None,
) -> float | None:
    g = gate if gate is not None else GATE
    slots = [gate_slot(k, m) for k in keys for m in models]
    return g.wait_s(slots)


def block_pair(
    key: str,
    model: str,
    kind: Kind,
    seconds: float,
    *,
    gate: ModelLimitGate | None = None,
) -> None:
    g = gate if gate is not None else GATE
    g.block(gate_slot(key, model), kind, seconds)


def skip_missing_pair(
    key: str,
    model: str,
    *,
    gate: ModelLimitGate | None = None,
) -> None:
    g = gate if gate is not None else GATE
    g.skip_missing(gate_slot(key, model))


def note_success(key: str, model: str) -> None:
    global _active_key, _active_model
    with _active_lock:
        _active_key, _active_model = key, model


def note_key_swap(prev_key: str, new_key: str, reason: str) -> None:
    if api_key_id(prev_key) == api_key_id(new_key):
        return
    tag = f"{api_key_id(prev_key)}->{api_key_id(new_key)}:{reason}"
    with _key_notice_lock:
        if tag in _key_notices:
            return
        _key_notices.add(tag)
    print(
        f"Gemini API key: {api_key_id(new_key)} "
        f"(было {api_key_id(prev_key)}, {reason})"
    )


def next_pair(
    keys: list[str] | tuple[str, ...],
    models: list[str] | tuple[str, ...],
    current_key: str,
    current_model: str,
    *,
    gate: ModelLimitGate | None = None,
) -> tuple[str, str] | None:
    for key, model in ready_pairs(keys, models, gate=gate):
        if key != current_key or model != current_model:
            return key, model
    return None


def reset_runtime_state() -> None:
    """Tests only."""
    global _active_key, _active_model
    with _active_lock:
        _active_key = None
        _active_model = None
    with _key_notice_lock:
        _key_notices.clear()
    with _clients_lock:
        _clients.clear()


def resolve_keys() -> list[str]:
    """Keys from env; falls back to single gemini_api_key()."""
    try:
        keys = list(gemini_api_keys())
    except Exception:
        keys = []
    if keys:
        return keys
    return [gemini_api_key()]
