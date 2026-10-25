from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from highlight.chapters import (
    apply_real_chapters,
    format_timecode_blocks,
    format_title_file,
)
from highlight.clip_verify import verify_highlight_clips
from highlight.config import (
    ASR_COMPUTE_TYPE,
    ASR_DEVICE_DEFAULT,
    ASR_ENGINE_DEFAULT,
    BOOKEND_KINDS,
    DEFAULT_ASR,
    DOWNLOAD_PAD,
    FAREWELL_MAX_SEC,
    FULL_SOURCE_MAX_HEIGHT,
    GREETING_MAX_SEC,
    MAX_DURATION_MIN,
    MIN_DURATION_MIN,
    PREFERRED_DURATION_MIN,
    WHISPER_MODEL_DEFAULT,
    bind_asr_engine,
    find_intro_sound,
    gemini_map_concurrency,
    mode_output_name,
    normalize_quality,
    parse_asr_engine,
    write_json,
)
from highlight.credits import credits_duration, find_nicks_file, load_nicks
from highlight.editor import (
    assemble,
    bridge_duration,
    intro_duration,
    pick_thumb_from_clips,
    prepare_clips,
)
from highlight.models import AsrBackend, Candidate, HighlightMeta, Mode, Utterance, VideoMeta
from highlight.selector import find_bookends, find_hooks, map_candidates, reduce_highlight
from highlight.snap import (
    assemble_bookends,
    cap_hype_share,
    drop_empty_hooks,
    edge_text,
    enforce_non_hook_disjoint,
    fill_from_candidates,
    fit_clip_budget,
    resolve_story_windows,
    snap_bookend,
    snap_clips,
    snap_hooks,
)
from highlight.speech_trim import (
    clamp_fades_to_speech,
    fragments_for_work,
    split_clips_on_local_speech,
    trim_highlight_clips,
)
from highlight.srtutil import write_highlight_srt
from highlight.topics import (
    apply_middle_skip,
    carve_clip,
    filter_candidates,
    filter_hooks,
    find_avoid_topics_file,
    find_hook_examples_file,
    find_skip_topics_file,
    load_avoid_topics,
    load_hook_examples,
    load_skip_topics,
)
from highlight.transcript import (
    assign_streamer_roles,
    cues_from_captions,
    cues_to_utterances,
    tag_speech_kinds,
    transcribe_audio,
)
from highlight.vad_snap import edge_records, refine_clips_with_vad
from highlight.word_snap import refine_clips_with_words
from highlight.youtube import (
    complete_stream_meta,
    download_audio,
    download_captions,
    extract_meta,
    host_ok,
    pick_source_cache,
    probe_height,
    source_meets_height,
)

console = Console()


def run_pipeline(
    url: str,
    *,
    modes: list[Mode],
    skip_download: bool = False,
    from_cache: bool = False,
    no_cover: bool = False,
    burn_subs: bool = False,
    output_root: Path = Path("output"),
    quality: int = 1080,
    asr: AsrBackend = DEFAULT_ASR,  # type: ignore[assignment]
    asr_engine: str = ASR_ENGINE_DEFAULT,
    whisper_model: str = WHISPER_MODEL_DEFAULT,
    device: str = ASR_DEVICE_DEFAULT,
    chat_nicks: Path | None = None,
    credits_music: Path | None = None,
    skip_topics: Path | None = None,
    avoid_topics: Path | None = None,
    hook_examples: Path | None = None,
    intro_sound: Path | None = None,
    keep_plan: bool = False,
    no_short: bool = False,
) -> None:
    if not host_ok(url):
        raise RuntimeError("Нужна ссылка на YouTube (youtube.com / youtu.be).")
    if keep_plan:
        from_cache = True
    quality = normalize_quality(quality)
    bind_asr_engine(asr_engine)

    console.rule("[bold]метаданные")
    console.print("[dim]спрашиваю YouTube, это может занять 10–60 секунд…[/]")
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        progress.add_task("метаданные ролика…", total=None)
        meta, info = extract_meta(url)
    work = output_root / meta.id
    work.mkdir(parents=True, exist_ok=True)
    cached_meta: dict = {}
    if (work / "meta.json").is_file():
        try:
            raw = json.loads((work / "meta.json").read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                cached_meta = raw
        except Exception:
            cached_meta = {}
    complete_stream_meta(meta, info, cached=cached_meta)
    write_json(work / "meta.json", asdict(meta))
    console.print(f"[green]{meta.title}[/]  ({meta.duration / 3600:.1f} ч)  id={meta.id}")

    utterances = _load_utterances(
        url,
        meta,
        info,
        work,
        from_cache=from_cache,
        asr=asr,
        asr_engine=asr_engine,
        whisper_model=whisper_model,
        device=device,
    )
    nicks_path = find_nicks_file(work, chat_nicks)
    nicks = load_nicks(nicks_path)
    if nicks:
        console.print(f"ники чата: {len(nicks)} ({nicks_path})")
    skip_path = find_skip_topics_file(work, skip_topics)
    skip_list = load_skip_topics(skip_path)
    avoid_path = find_avoid_topics_file(work, avoid_topics)
    avoid_list = load_avoid_topics(avoid_path)
    if skip_list:
        console.print(f"запрещённые темы: {len(skip_list)} ({skip_path})")
    if avoid_list:
        console.print(f"лучше не вставлять: {len(avoid_list)} ({avoid_path})")
    hook_examples_path = find_hook_examples_file(work, hook_examples)
    hook_examples_list = load_hook_examples(hook_examples_path)
    if hook_examples_list:
        console.print(f"фразы-ориентиры для хуков: {len(hook_examples_list)} ({hook_examples_path})")
    utterances = tag_speech_kinds(utterances, nicks=nicks)
    cache_name = "utterances_local.json" if asr == "local" else "utterances.json"
    write_json(work / cache_name, [asdict(u) for u in utterances])
    # keep legacy name for tools that expect it
    write_json(work / "utterances.json", [asdict(u) for u in utterances])
    console.print(f"реплик: {len(utterances)}")

    if keep_plan:
        console.print(f"[dim]--keep-plan: нарезку не трогаю, собираю {quality}p[/]")

    if not keep_plan:
        console.rule("[bold]приветствие / прощание")
    bookends_path = work / "bookends.json"
    greeting = farewell = None
    if keep_plan:
        pass
    elif from_cache and bookends_path.exists():
        import json

        raw = json.loads(bookends_path.read_text(encoding="utf-8"))
        from highlight.models import HighlightClip

        if raw.get("greeting"):
            greeting = HighlightClip(**{k: v for k, v in raw["greeting"].items() if k in HighlightClip.__dataclass_fields__})
            greeting.protected = True
            greeting.kind = "greeting"
        if raw.get("farewell"):
            farewell = HighlightClip(**{k: v for k, v in raw["farewell"].items() if k in HighlightClip.__dataclass_fields__})
            farewell.protected = True
            farewell.kind = "farewell"
        console.print("bookends из кэша")
    elif not keep_plan:
        greeting, farewell = find_bookends(
            utterances, skip_topics=skip_list, avoid_topics=avoid_list
        )
        write_json(
            bookends_path,
            {
                "greeting": asdict(greeting) if greeting else None,
                "farewell": asdict(farewell) if farewell else None,
            },
        )
    if greeting and not keep_plan:
        gs, ge = snap_bookend(
            utterances, greeting.start, greeting.end, max_sec=GREETING_MAX_SEC
        )
        greeting.start, greeting.end = gs, ge
        greeting.edge_text = edge_text(utterances, gs, ge)
        greeting.protected = True
        greeting.kind = "greeting"
    if farewell and not keep_plan:
        fs, fe = snap_bookend(
            utterances, farewell.start, farewell.end, max_sec=FAREWELL_MAX_SEC
        )
        farewell.start, farewell.end = fs, fe
        farewell.edge_text = edge_text(utterances, fs, fe)
        farewell.protected = True
        farewell.kind = "farewell"
    if not keep_plan:
        write_json(
            bookends_path,
            {
                "greeting": asdict(greeting) if greeting else None,
                "farewell": asdict(farewell) if farewell else None,
            },
        )
    greetings: list = []
    if keep_plan:
        farewell = None
        hooks = []
    else:
        if greeting:
            greetings, blocked_g = carve_clip(greeting, utterances, skip_list, min_keep=1.5)
            if blocked_g:
                console.print(f"[dim]приветствие: пропуск темы «{blocked_g[0]}»[/]")
            for g in greetings:
                console.print(f"приветствие: {g.start:.0f}–{g.end:.0f}s — {g.hook}")
        if farewell:
            farewells, blocked_f = carve_clip(farewell, utterances, skip_list, min_keep=1.5)
            if blocked_f:
                console.print(f"[dim]прощание: пропуск темы «{blocked_f[0]}»[/]")
            farewell = max(farewells, key=lambda c: c.duration) if farewells else None
            if farewell:
                console.print(f"прощание: {farewell.start:.0f}–{farewell.end:.0f}s — {farewell.hook}")

        candidates = _load_candidates(
            utterances,
            work,
            from_cache=from_cache,
            skip_topics=skip_list,
            avoid_topics=avoid_list,
        )
        write_json(work / "candidates.json", [asdict(c) for c in candidates])
        candidates, dropped_c = filter_candidates(
            candidates, utterances, skip_list, avoid_list
        )
        if dropped_c:
            console.print(f"[dim]кандидатов отброшено по темам: {len(dropped_c)}[/]")
        console.print(f"кандидатов: {len(candidates)}")
        if not candidates:
            raise RuntimeError("Нейросеть не нашла интересных моментов стримера.")

        console.rule("[bold]холодное открытие")
        hooks = _load_hooks(
            utterances,
            candidates,
            work,
            from_cache=from_cache,
            skip_topics=skip_list,
            avoid_topics=avoid_list,
            hook_examples=hook_examples_list,
        )
        hooks = snap_hooks(hooks, utterances)
        write_json(work / "hooks.json", [asdict(h) for h in hooks])
        hooks, dropped_h = filter_hooks(hooks, utterances, skip_list, avoid_list)
        if dropped_h:
            console.print(f"[dim]хуков отброшено по темам: {len(dropped_h)}[/]")
        if hooks:
            total_h = sum(h.duration for h in hooks)
            console.print(f"холодное открытие: {len(hooks)} кусков, {total_h:.1f}s")
            for h in hooks:
                console.print(f"  [{h.flavor or 'funny'}] {h.start:.0f}s — {h.hook}")
        else:
            console.print("[dim]хуков нет — ролик начнётся с приветствия[/]")

    audio_wav = work / "cache" / "audio.wav"

    for mode in modes:
        console.rule(f"[bold]режим {mode}")
        dest = work / mode_output_name(mode)
        dest.mkdir(parents=True, exist_ok=True)
        splash_dir = dest / "splash"
        cover_path = dest / "cover.jpg"
        # Preview is for approving cuts, so do not spend SDXL/rembg time on artwork.
        skip_cover = bool(quality <= 240 or no_cover or (keep_plan and cover_path.exists()))
        if splash_dir.exists() and not skip_cover:
            import shutil

            shutil.rmtree(splash_dir, ignore_errors=True)
        plan_path = dest / "highlight.json"
        cached_plan = None
        if from_cache and plan_path.exists():
            import json

            raw = json.loads(plan_path.read_text(encoding="utf-8"))
            cached_plan = _meta_from_dict(raw, mode, meta)
            if keep_plan:
                console.print(f"нарезка из highlight.json, собираю {quality}p")
            else:
                console.print("title/описание из кэша, snap и VAD пересчитываю")

        if keep_plan:
            if cached_plan is None:
                raise RuntimeError(
                    f"Нет {plan_path.name} в {dest}. Сначала соберите хайлайт, "
                    f"потом --keep-plan -q {quality}."
                )
            highlight = cached_plan
            _keep_plan_edges(highlight)
            console.print(
                "[dim]края ровно как в highlight.json — VAD, слова и проверку текста не гоняю[/]"
            )
        else:
            reserved = sum(g.duration for g in greetings) + (
                farewell.duration if farewell else 0.0
            ) + sum(h.duration for h in hooks)
            edit_overhead = (
                intro_duration(intro_sound)
                + bridge_duration(hooks)
                + credits_duration(nicks)
            )
            if cached_plan is not None:
                highlight = cached_plan
                raw_middle = [c for c in highlight.clips if c.kind not in BOOKEND_KINDS]
            else:
                highlight = reduce_highlight(
                    utterances,
                    candidates,
                    mode=mode,
                    min_min=MIN_DURATION_MIN,
                    max_min=MAX_DURATION_MIN,
                    preferred_min=PREFERRED_DURATION_MIN,
                    reserved_min=(reserved + edit_overhead) / 60.0,
                    source_title=meta.title,
                    uploader=meta.uploader,
                    skip_topics=skip_list,
                    avoid_topics=avoid_list,
                )
                highlight.video_id = meta.id
                raw_middle = highlight.clips

            chosen_min = float(highlight.target_duration_min or 0)
            duration_source = "Gemini"
            if chosen_min <= 0:
                chosen_min = (
                    edit_overhead + reserved + sum(c.duration for c in raw_middle)
                ) / 60.0
                duration_source = "Кэш старого плана"
            chosen_min = max(
                float(MIN_DURATION_MIN), min(float(MAX_DURATION_MIN), chosen_min)
            )
            highlight.target_duration_min = float(PREFERRED_DURATION_MIN)
            target_sec = max(60.0, PREFERRED_DURATION_MIN * 60.0 - edit_overhead)
            max_sec = max(120.0, MAX_DURATION_MIN * 60.0 - edit_overhead)
            min_sec = max(60.0, MIN_DURATION_MIN * 60.0 - edit_overhead)
            console.print(
                f"{duration_source}: набор ~{chosen_min:.1f} мин "
                f"(сборка к {PREFERRED_DURATION_MIN}, допустимо "
                f"{MIN_DURATION_MIN}–{MAX_DURATION_MIN}; "
                f"служебные части ~{edit_overhead / 60:.1f} мин)"
            )

            n_raw = len(raw_middle)
            raw_middle = resolve_story_windows(raw_middle, candidates)
            if len(raw_middle) != n_raw:
                console.print(
                    f"склеенные истории разобрал на {len(raw_middle)} фрагментов"
                )
            mid_target = max(60.0, target_sec - reserved)
            mid_max = max(120.0, max_sec - reserved)
            mid_min = max(60.0, min_sec - reserved)
            middle = snap_clips(
                raw_middle,
                utterances,
                target_sec=mid_target,
                max_sec=mid_max,
                min_sec=mid_min,
                stories=(mode != "hype"),
            )
            n_mid = len(middle)
            middle = fill_from_candidates(
                middle,
                candidates,
                utterances,
                target_sec=mid_target,
                max_sec=mid_max,
                min_sec=mid_min,
                stories=(mode != "hype"),
            )
            if len(middle) > n_mid:
                console.print(
                    f"добор из кандидатов: +{len(middle) - n_mid}, "
                    f"середина ~{sum(c.duration for c in middle) / 60:.1f} мин"
                )
            if mode == "mix":
                middle = cap_hype_share(middle)
            middle, skip_notes = apply_middle_skip(middle, utterances, skip_list, avoid_list)
            for note in skip_notes:
                console.print(f"[dim]пропуск: {note}[/]")
            highlight.clips = assemble_bookends(
                middle,
                greetings,
                farewell,
                target_sec=target_sec,
                max_sec=max_sec,
                min_sec=min_sec,
                hooks=hooks,
            )
            highlight.clips = refine_clips_with_vad(
                highlight.clips,
                utterances,
                audio_wav if audio_wav.exists() else None,
                on_progress=lambda msg: console.print(f"  {msg}"),
            )
            fragments = fragments_for_work(work, utterances)
            highlight.clips = trim_highlight_clips(
                highlight.clips,
                fragments,
                on_progress=lambda msg: console.print(f"  {msg}"),
            )
            highlight.clips = refine_clips_with_words(
                highlight.clips,
                utterances,
                audio_wav if audio_wav.exists() else None,
                model_size=whisper_model,
                device=device,
                compute_type=ASR_COMPUTE_TYPE,
                on_progress=lambda msg: console.print(f"  {msg}"),
            )
            highlight.clips = clamp_fades_to_speech(highlight.clips)
            n_pieces = len(highlight.clips)
            highlight.clips = split_clips_on_local_speech(
                highlight.clips,
                audio_wav if audio_wav.exists() else None,
                fragments,
                model_size=whisper_model,
                device=device,
                compute_type=ASR_COMPUTE_TYPE,
                on_progress=lambda msg: console.print(f"  {msg}"),
            )
            highlight.clips = refine_clips_with_words(
                highlight.clips,
                utterances,
                audio_wav if audio_wav.exists() else None,
                model_size=whisper_model,
                device=device,
                compute_type=ASR_COMPUTE_TYPE,
                on_progress=lambda msg: console.print(f"  {msg}"),
            )
            highlight.clips = clamp_fades_to_speech(highlight.clips)
            if len(highlight.clips) != n_pieces:
                console.print(
                    f"паузы без речи: {n_pieces} → {len(highlight.clips)} клипов"
                )
            clip_sec = sum(c.duration for c in highlight.clips)
            if clip_sec < min_sec:
                n_fill = len(highlight.clips)
                highlight.clips = fill_from_candidates(
                    highlight.clips,
                    candidates,
                    utterances,
                    target_sec=target_sec,
                    max_sec=max_sec,
                    min_sec=min_sec,
                    stories=(mode != "hype"),
                    by_time=True,
                )
                added = len(highlight.clips) - n_fill
                if added:
                    console.print(
                        f"добор после пауз: +{added}, "
                        f"~{sum(c.duration for c in highlight.clips) / 60:.1f} мин"
                    )
                    highlight.clips = refine_clips_with_words(
                        highlight.clips,
                        utterances,
                        audio_wav if audio_wav.exists() else None,
                        model_size=whisper_model,
                        device=device,
                        compute_type=ASR_COMPUTE_TYPE,
                        on_progress=lambda msg: console.print(f"  {msg}"),
                    )
                    n_split2 = len(highlight.clips)
                    highlight.clips = split_clips_on_local_speech(
                        highlight.clips,
                        audio_wav if audio_wav.exists() else None,
                        fragments,
                        model_size=whisper_model,
                        device=device,
                        compute_type=ASR_COMPUTE_TYPE,
                        on_progress=lambda msg: console.print(f"  {msg}"),
                    )
                    highlight.clips = refine_clips_with_words(
                        highlight.clips,
                        utterances,
                        audio_wav if audio_wav.exists() else None,
                        model_size=whisper_model,
                        device=device,
                        compute_type=ASR_COMPUTE_TYPE,
                        on_progress=lambda msg: console.print(f"  {msg}"),
                    )
                    highlight.clips = clamp_fades_to_speech(highlight.clips)
                    if len(highlight.clips) != n_split2:
                        console.print(
                            f"паузы без речи: {n_split2} → {len(highlight.clips)} клипов"
                        )
                still = sum(c.duration for c in highlight.clips)
                if still < min_sec:
                    console.print(
                        f"[yellow]добор: не хватило кандидатов, "
                        f"~{still / 60:.1f} мин (пол {MIN_DURATION_MIN})[/]"
                    )
            n_hooks = sum(1 for c in highlight.clips if c.kind == "hook")
            highlight.clips = drop_empty_hooks(highlight.clips, utterances)
            dropped_dead = n_hooks - sum(1 for c in highlight.clips if c.kind == "hook")
            if dropped_dead:
                console.print(f"[dim]хуков без речи отброшено: {dropped_dead}[/]")
            packed = sum(c.duration for c in highlight.clips)
            ceiling = min(max_sec, target_sec * 1.04)
            if packed > ceiling + 0.5:
                highlight.clips = fit_clip_budget(
                    highlight.clips,
                    target_sec=target_sec,
                    max_sec=max_sec,
                    min_sec=min_sec,
                )
                now = sum(c.duration for c in highlight.clips)
                if abs(now - packed) > 0.5:
                    console.print(
                        f"уложил хронометраж: ~{packed / 60:.1f} → ~{now / 60:.1f} мин "
                        f"(цель {PREFERRED_DURATION_MIN}, потолок {MAX_DURATION_MIN})"
                    )
            if not highlight.clips:
                raise RuntimeError(f"После snap не осталось клипов в режиме {mode}.")

        before_dedupe = len(highlight.clips)
        highlight.clips = enforce_non_hook_disjoint(highlight.clips, utterances)
        dropped_overlap = before_dedupe - len(highlight.clips)
        if dropped_overlap:
            console.print(
                f"[dim]повторяющихся не-hook моментов отброшено: {dropped_overlap}[/]"
            )
        if not highlight.clips:
            raise RuntimeError(f"После удаления повторов не осталось клипов в режиме {mode}.")
        fragments = fragments_for_work(work, utterances)
        n_script = len(highlight.clips)
        if keep_plan:
            dropped_script = 0
        else:
            highlight.clips = verify_highlight_clips(
                highlight.clips,
                audio_wav if audio_wav.exists() else None,
                fragments,
                utterances,
                on_progress=lambda msg: console.print(f"  {msg}"),
            )
            dropped_script = n_script - len(highlight.clips)
        if dropped_script:
            console.print(f"[dim]клипов отброшено по тексту: {dropped_script}[/]")
        highlight.clips = enforce_non_hook_disjoint(highlight.clips, utterances)
        if not keep_plan:
            packed = sum(c.duration for c in highlight.clips)
            ceiling = min(max_sec, target_sec * 1.04)
            if packed > ceiling + 0.5:
                highlight.clips = fit_clip_budget(
                    highlight.clips,
                    target_sec=target_sec,
                    max_sec=max_sec,
                    min_sec=min_sec,
                )
                now = sum(c.duration for c in highlight.clips)
                if abs(now - packed) > 0.5:
                    console.print(
                        f"уложил хронометраж после текста: ~{packed / 60:.1f} → ~{now / 60:.1f} мин"
                    )
        highlight.clips = clamp_fades_to_speech(highlight.clips)
        if not highlight.clips:
            raise RuntimeError(f"После проверки текста не осталось клипов в режиме {mode}.")
        write_json(dest / "edges.json", edge_records(highlight.clips))
        _print_edge_logs(highlight.clips)
        highlight.video_id = highlight.video_id or meta.id
        if find_intro_sound(intro_sound) is None:
            from highlight.config import INTRO_SOUND

            raise RuntimeError(
                f"Нет стинга заставки. Положите mp3 в {INTRO_SOUND} или укажите --intro-sound."
            )
        intro_off = intro_duration(intro_sound)
        bridge_off = bridge_duration(highlight.clips)
        cred_off = credits_duration(nicks)
        highlight.description = apply_real_chapters(
            highlight.description,
            highlight.clips,
            video_id=highlight.video_id or meta.id,
            intro_sec=intro_off,
            bridge_sec=bridge_off,
            credits_sec=cred_off,
            stream_date=meta.upload_date,
        )
        write_json(plan_path, highlight.to_dict())
        (dest / "chapters.txt").write_text(
            format_timecode_blocks(
                highlight.clips,
                video_id=highlight.video_id or meta.id,
                intro_sec=intro_off,
                bridge_sec=bridge_off,
                credits_sec=cred_off,
            )
            + "\n",
            encoding="utf-8",
        )

        total = sum(c.duration for c in highlight.clips)
        console.print(f"[bold]{highlight.title}[/]")
        console.print(f"клипов: {len(highlight.clips)}, длительность ~ {total / 60:.1f} мин")
        console.print(f"качество: {quality}p")
        for line in (dest / "chapters.txt").read_text(encoding="utf-8").splitlines()[:8]:
            console.print(f"  {line}")

        if skip_download:
            (dest / "title.txt").write_text(
                format_title_file(
                    highlight.title,
                    highlight.title_alt,
                    highlight.description,
                ),
                encoding="utf-8",
            )
            console.print("[yellow]--skip-download: видео не качаю, план в highlight.json[/]")
            _maybe_build_short(
                dest,
                work=work,
                highlight=highlight,
                utterances=utterances,
                url=url,
                quality=quality,
                keep_plan=keep_plan,
                skip_download=True,
                no_cover=skip_cover,
                no_short=no_short,
                uploader=meta.uploader,
            )
            continue

        clip_work = work / f"media_{mode_output_name(mode)}_{quality}p"
        source_cache = pick_source_cache(work, quality, video_id=meta.id)
        if source_meets_height(source_cache, quality):
            console.print(
                f"  режу из {source_cache.name} ({probe_height(source_cache)}p)"
            )
        else:
            low = work / "source.mp4"
            low_h = probe_height(low) if low.exists() else 0
            if low_h and low_h < quality - 24:
                console.print(
                    f"  {low.name} {low_h}p — для {quality}p качаю только фрагменты хайлайта"
                )
            elif quality > FULL_SOURCE_MAX_HEIGHT:
                console.print(
                    f"  качаю только фрагменты хайлайта в {quality}p, без полного стрима"
                )
            else:
                console.print(f"  качаю превью {quality}p (можно целиком source.mp4)")
        console.print(f"  скачиваю/режу {len(highlight.clips)} клипов ({quality}p)…")
        paths = prepare_clips(
            url,
            highlight.clips,
            clip_work,
            height=quality,
            download_pad=DOWNLOAD_PAD,
            source_cache=source_cache,
            on_progress=lambda msg: console.print(f"  {msg}"),
        )
        write_json(dest / "edges.json", edge_records(highlight.clips))
        write_json(plan_path, highlight.to_dict())
        for rec in edge_records(highlight.clips):
            short_by = float(rec.get("short_by") or 0)
            if short_by > 0.08:
                console.print(
                    f"[yellow]нарезка короче ожидаемого на {short_by:.3f}s "
                    f"clip #{rec.get('i')} {rec.get('kind')} "
                    f"t={rec.get('ffmpeg_t')} probed={rec.get('probed_duration')}[/]"
                )
        thumb_src = None
        thumb_time = 1.0
        if not skip_cover:
            console.print("  ищу кадр с вебкой…")
            picked = pick_thumb_from_clips(highlight, highlight.clips, paths)
            if picked:
                thumb_src, thumb_time = picked
        srt_path = None
        console.print(f"заставка: {intro_off:.2f} с перед хуками")
        if bridge_off:
            console.print(f"переход хуки→приветствие: {bridge_off:.2f} с")
        if burn_subs:
            srt_path = write_highlight_srt(
                dest / "highlight.srt",
                highlight.clips,
                utterances,
                stories=False,
                offset=intro_off,
                bridge_sec=bridge_off,
            )
        console.print(f"  сборка highlight.mp4 ({quality}p)…")
        assemble(
            paths,
            highlight,
            dest,
            mode=mode,
            no_cover=skip_cover,
            burn_subs=burn_subs,
            work=clip_work,
            source_for_thumb=thumb_src,
            thumb_time=thumb_time,
            srt_path=srt_path,
            highlight_clips=highlight.clips,
            nicks=nicks,
            credits_music=credits_music,
            intro_sound=intro_sound,
            on_progress=lambda msg: console.print(f"  {msg}"),
            height=quality,
        )
        console.print(f"[green]готово:[/] {dest / 'highlight.mp4'}")
        console.print(f"[dim]копия:[/] {dest / f'highlight.{quality}p.mp4'}")
        _maybe_build_short(
            dest,
            work=work,
            highlight=highlight,
            utterances=utterances,
            url=url,
            quality=quality,
            keep_plan=keep_plan,
            skip_download=False,
            no_cover=skip_cover,
            no_short=no_short,
            clip_paths=paths,
            uploader=meta.uploader,
        )


def _keep_plan_edges(highlight: HighlightMeta) -> None:
    """Assemble the saved plan exactly: same start/end as the preview render.

    No VAD/Whisper/verify and no re-padding — only fade clamp from the saved
    edge_debug, which is idempotent for plans written by the current code.
    """
    highlight.clips = clamp_fades_to_speech(highlight.clips)


def _load_utterances(
    url: str,
    meta: VideoMeta,
    info: dict,
    work: Path,
    *,
    from_cache: bool,
    asr: str,
    asr_engine: str = ASR_ENGINE_DEFAULT,
    whisper_model: str,
    device: str,
) -> list[Utterance]:
    engine = parse_asr_engine(asr_engine)
    local_cache = work / "asr" / f"utterances_{engine}.json"
    whisper_legacy = work / "asr" / "utterances_local.json"
    legacy = work / "utterances.json"
    if from_cache:
        paths = [local_cache]
        if engine == "whisper":
            paths.append(whisper_legacy)
            paths.append(legacy)
        for path in paths:
            if path.exists():
                raw = json.loads(path.read_text(encoding="utf-8"))
                return [Utterance(**{k: v for k, v in row.items() if k in Utterance.__dataclass_fields__}) for row in raw]

    console.rule(f"[bold]расшифровка ({asr}" + (f"/{engine}" if asr == "local" else "") + ")")
    audio_path = work / "cache" / "audio.wav"

    if asr == "local":
        if not audio_path.exists():
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console,
            ) as progress:
                progress.add_task("скачиваю аудио…", total=None)
                download_audio(url, audio_path)
        from highlight.asr_local import transcribe_local

        def on_progress(msg: str) -> None:
            console.print(f"  {msg}")

        return transcribe_local(
            audio_path,
            work / "asr",
            model_size=whisper_model,
            device=device,
            engine=engine,
            on_progress=on_progress,
        )

    if asr == "youtube":
        cap_dir = work / "captions"
        cap_path = download_captions(info, cap_dir)
        if not cap_path:
            raise RuntimeError("Субтитров YouTube нет. Используйте --asr local или --asr groq.")
        console.print(f"субтитры YouTube: {cap_path.name}")
        cues = cues_from_captions(cap_path)
        write_json(work / "cues.json", [asdict(c) for c in cues])
        uts = cues_to_utterances(cues)
        return assign_streamer_roles(uts)

    # groq
    console.print("[yellow]Groq Whisper (лимит ~8 ч/сутки)[/]")
    if meta.duration > 8 * 3600:
        console.print(
            "[yellow]стрим длиннее 8 часов: чанки кэшируются, продолжите с --from-cache.[/]"
        )
    if not audio_path.exists():
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            progress.add_task("скачиваю аудио…", total=None)
            download_audio(url, audio_path)
    cues = transcribe_audio(audio_path, work / "cache" / "whisper", meta.duration)
    write_json(work / "cues.json", [asdict(c) for c in cues])
    if not cues:
        raise RuntimeError("Пустая расшифровка.")
    return assign_streamer_roles(cues_to_utterances(cues))


def _load_candidates(
    utterances: list[Utterance],
    work: Path,
    *,
    from_cache: bool,
    skip_topics: list[str] | None = None,
    avoid_topics: list[str] | None = None,
) -> list[Candidate]:
    cached = work / "candidates.json"
    if from_cache and cached.exists():
        import json

        raw = json.loads(cached.read_text(encoding="utf-8"))
        return [Candidate(**row) for row in raw]
    console.rule("[bold]анализ (Gemini map)")
    console.print(f"  параллельно до {gemini_map_concurrency()} окон")

    def on_progress(i: int, n: int) -> None:
        console.print(f"  готово {i}/{n}")

    return map_candidates(
        utterances,
        on_progress=on_progress,
        skip_topics=skip_topics,
        avoid_topics=avoid_topics,
    )


def _load_hooks(
    utterances: list[Utterance],
    candidates: list[Candidate],
    work: Path,
    *,
    from_cache: bool,
    skip_topics: list[str] | None = None,
    avoid_topics: list[str] | None = None,
    hook_examples: list[str] | None = None,
) -> list:
    from highlight.models import HighlightClip

    cached = work / "hooks.json"
    if from_cache and cached.exists():
        import json

        raw = json.loads(cached.read_text(encoding="utf-8"))
        hooks = []
        for row in raw:
            fields = {k: v for k, v in row.items() if k in HighlightClip.__dataclass_fields__}
            clip = HighlightClip(**fields)
            clip.kind = "hook"
            clip.protected = True
            hooks.append(clip)
        if hooks:
            console.print("hooks из кэша")
            return hooks
        console.print("hooks.json пустой — собираю заново")
    return find_hooks(
        utterances,
        candidates,
        skip_topics=skip_topics,
        avoid_topics=avoid_topics,
        hook_examples=hook_examples,
    )


def _print_edge_logs(clips) -> None:
    console.print("[dim]края клипов:[/]")
    for rec in edge_records(clips):
        gap = rec.get("gap_to_next")
        gap_s = f"{gap:.2f}s" if isinstance(gap, (int, float)) else "-"
        text = (rec.get("covering_text") or "")[-60:].replace("\n", " ")
        word = rec.get("word_start") or rec.get("word_end")
        word_s = f" word={word}" if word else ""
        console.print(
            f"  #{rec.get('i')} {rec.get('kind')} u#{rec.get('covering_id')} "
            f"whisper {rec.get('whisper_end')}→{rec.get('clip_end')} "
            f"gap={gap_s} vad+={rec.get('vad_more')} pad={rec.get('pad')}{word_s} | {text}"
        )


def _meta_from_dict(raw: dict, mode: Mode, video: VideoMeta) -> HighlightMeta:
    from highlight.models import HighlightClip

    clips = []
    for c in raw.get("clips") or []:
        fields = {k: v for k, v in c.items() if k in HighlightClip.__dataclass_fields__}
        clips.append(HighlightClip(**fields))
    return HighlightMeta(
        mode=mode,
        title=str(raw.get("title") or ""),
        title_alt=list(raw.get("title_alt") or []),
        cover_lines=list(raw.get("cover_lines") or []),
        description=str(raw.get("description") or ""),
        tags=list(raw.get("tags") or []),
        thumbnail_start=float(raw.get("thumbnail_start") or 0),
        clips=clips,
        video_id=video.id,
        source_title=video.title,
        target_duration_min=float(raw.get("target_duration_min") or 0),
    )


def _maybe_build_short(
    dest: Path,
    *,
    work: Path,
    highlight: HighlightMeta,
    utterances: list[Utterance],
    url: str,
    quality: int,
    keep_plan: bool,
    skip_download: bool,
    no_cover: bool,
    no_short: bool,
    clip_paths: list[Path] | None = None,
    uploader: str = "",
) -> None:
    if no_short or quality > 240:
        return
    from highlight.shorts import generate_short_candidates

    console.rule("[bold]кандидаты для шортсов")
    generate_short_candidates(
        dest,
        highlight=highlight,
        utterances=utterances,
        uploader=uploader,
        on_progress=lambda msg: console.print(f"  {msg}"),
    )
