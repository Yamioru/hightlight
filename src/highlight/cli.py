from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console

from highlight.config import (
    ASR_DEVICE_DEFAULT,
    ASR_ENGINE_DEFAULT,
    DEFAULT_ASR,
    DEFAULT_MODE,
    WHISPER_MODEL_DEFAULT,
    parse_asr_engine,
    which_ffmpeg,
)
from highlight.models import Mode
from highlight.pipeline import run_pipeline

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

console = Console()

app = typer.Typer(
    add_completion=False,
    pretty_exceptions_show_locals=False,
    help="Хайлайт YouTube-стрима: CLI или highlight ui",
)


def _looks_like_url(token: str) -> bool:
    t = token.lower()
    return (
        t.startswith("http://")
        or t.startswith("https://")
        or "youtube.com" in t
        or "youtu.be" in t
    )


@app.command("run")
def run_cmd(
    url: Annotated[str, typer.Argument(help="Ссылка на YouTube")],
    mode: Annotated[str, typer.Option("--mode", "-m", help="mix | hype | stories | both")] = DEFAULT_MODE,
    asr: Annotated[str, typer.Option("--asr", help="local | groq | youtube")] = DEFAULT_ASR,
    asr_engine: Annotated[
        str,
        typer.Option("--asr-engine", help="local ASR: whisper | gigaam"),
    ] = ASR_ENGINE_DEFAULT,
    whisper_model: Annotated[str, typer.Option("--whisper-model", help="Модель faster-whisper")] = WHISPER_MODEL_DEFAULT,
    device: Annotated[str, typer.Option("--device", help="cuda | cpu")] = ASR_DEVICE_DEFAULT,
    skip_download: Annotated[bool, typer.Option("--skip-download", help="Только расшифровка и план нарезки")] = False,
    from_cache: Annotated[bool, typer.Option("--from-cache", help="Не качать заново, если уже есть кэш")] = False,
    no_cover: Annotated[bool, typer.Option("--no-cover", help="Не собирать обложку")] = False,
    subs: Annotated[bool, typer.Option("--subs", help="Прожечь русские субтитры в хайлайт")] = False,
    output: Annotated[Path, typer.Option("--output", "-o", help="Папка выхода")] = Path("output"),
    quality: Annotated[int, typer.Option("--quality", "-q", help="Высота: 240 превью, 1080 финал")] = 1080,
    keep_plan: Annotated[
        bool,
        typer.Option(
            "--keep-plan",
            help="Не менять нарезку, только пересобрать видео",
        ),
    ] = False,
    chat_nicks: Annotated[Path | None, typer.Option("--chat-nicks", help="Файл ников чата")] = None,
    credits_music: Annotated[Path | None, typer.Option("--credits-music", help="Музыка под титры")] = None,
    skip_topics: Annotated[Path | None, typer.Option("--skip-topics", help="Жёсткий запрет тем")] = None,
    avoid_topics: Annotated[Path | None, typer.Option("--avoid-topics", help="Темы лучше не вставлять")] = None,
    hook_examples: Annotated[Path | None, typer.Option("--hook-examples", help="Фразы-ориентиры стримера для холодного открытия")] = None,
    intro_sound: Annotated[Path | None, typer.Option("--intro-sound", help="Стинг заставки")] = None,
    no_short: Annotated[
        bool,
        typer.Option("--no-short", help="Не собирать вертикальные Shorts"),
    ] = False,
    video_encoder: Annotated[
        Optional[str],
        typer.Option(
            "--video-encoder",
            help="Монтаж: gpu (NVENC) | cpu (libx264) | auto. Не Whisper (--device).",
        ),
    ] = None,
) -> None:
    """Собрать хайлайт из стрима."""
    mode_l = mode.lower().strip()
    if mode_l not in {"mix", "hype", "stories", "both"}:
        raise typer.BadParameter("mode: mix, hype, stories или both")
    asr_l = asr.lower().strip()
    if asr_l not in {"local", "groq", "youtube"}:
        raise typer.BadParameter("asr: local, groq или youtube")
    try:
        engine_l = parse_asr_engine(asr_engine)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    modes: list[Mode]
    if mode_l == "both":
        modes = ["hype", "stories"]
    else:
        modes = [mode_l]  # type: ignore[list-item]
    try:
        which_ffmpeg()
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc
    try:
        from highlight.config import asr_engine_scope, parse_video_encoder, video_encoder_scope

        try:
            parse_video_encoder(video_encoder)
        except ValueError as enc_exc:
            raise typer.BadParameter(str(enc_exc)) from enc_exc
        with video_encoder_scope(video_encoder), asr_engine_scope(engine_l):
            run_pipeline(
                url,
                modes=modes,
                skip_download=skip_download,
                from_cache=from_cache,
                no_cover=no_cover,
                burn_subs=subs,
                output_root=output,
                quality=quality,
                asr=asr_l,  # type: ignore[arg-type]
                asr_engine=engine_l,
                whisper_model=whisper_model,
                device=device,
                chat_nicks=chat_nicks,
                credits_music=credits_music,
                skip_topics=skip_topics,
                avoid_topics=avoid_topics,
                hook_examples=hook_examples,
                intro_sound=intro_sound,
                keep_plan=keep_plan,
                no_short=no_short,
            )
    except Exception as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc


@app.command("translate")
def translate_cmd(
    video_id: Annotated[
        str,
        typer.Argument(help="ID ролика на YouTube (из URL после v=) или полная ссылка"),
    ],
    title_file: Annotated[
        Optional[Path],
        typer.Option(
            "--from",
            "-f",
            help="title.txt хайлайта (по умолчанию output/<id>/highlight/title.txt)",
        ),
    ] = None,
    cover: Annotated[
        Optional[Path],
        typer.Option("--cover", help="Обложка JPEG (по умолчанию cover.jpg рядом с title.txt)"),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Только перевести и сохранить localizations.json"),
    ] = False,
    fresh: Annotated[
        bool,
        typer.Option("--fresh", help="Игнорировать сохранённые localizations.json и перевести заново"),
    ] = False,
    force_login: Annotated[
        bool,
        typer.Option("--force-login", help="Снова открыть браузер для OAuth"),
    ] = False,
    no_cover: Annotated[
        bool,
        typer.Option("--no-cover", help="Не заливать обложку"),
    ] = False,
    yt_tags: Annotated[
        Optional[Path],
        typer.Option(
            "--yt-tags",
            help="Файл тегов через запятую (иначе output/<id>/youtube_tags.txt, затем youtube_tags.txt в корне)",
        ),
    ] = None,
) -> None:
    """RU title/description/tags + переводы + обложка в Studio."""
    from highlight.youtube import video_id_from_url
    from highlight.yt_localize import AUTO_DUB_LOCALES, localize_video_from_title_file

    vid = video_id.strip()
    if "youtube.com" in vid or "youtu.be" in vid or vid.startswith("http"):
        parsed = video_id_from_url(vid)
        if not parsed:
            console.print("[red]Не смог вытащить video id из ссылки[/]")
            raise typer.Exit(1)
        vid = parsed

    src = title_file or (Path("output") / vid / "highlight" / "title.txt")
    if not src.is_file():
        # Often title is under stream id folder while YT id differs
        console.print(f"[red]Нет файла: {src}[/]")
        console.print("Укажите --from путь к title.txt")
        raise typer.Exit(1)

    cover_path = None if no_cover else cover
    if cover_path is None and not no_cover:
        guess = src.with_name("cover.jpg")
        cover_path = guess if guess.is_file() else None

    console.print(
        f"языков автодубляжа: {len(AUTO_DUB_LOCALES)} "
        f"({', '.join(c for c, _ in AUTO_DUB_LOCALES[:6])}…)"
    )
    tags = None
    if yt_tags is not None:
        if not yt_tags.is_file():
            console.print(f"[red]Нет файла тегов: {yt_tags}[/]")
            raise typer.Exit(1)
        from highlight.config import resolve_upload_tags

        tags = resolve_upload_tags(src, explicit=yt_tags)

    console.print(
        "[dim]Заливаю RU описание + теги + переводы"
        + (" + обложку" if cover_path else "")
        + ". Переводы сохраняются в localizations.json после каждого чанка.[/]"
    )
    try:
        locs = localize_video_from_title_file(
            vid,
            src,
            dry_run=dry_run,
            force_login=force_login,
            fresh=fresh,
            cover=cover_path,
            upload_cover=not no_cover,
            tags=tags,
            on_progress=lambda msg: console.print(f"  {msg}"),
        )
    except Exception as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc

    from highlight.shorts import highlight_dir_from_title, sync_short_highlight_link

    hl_dir, is_short_title = highlight_dir_from_title(src)
    if hl_dir is not None and not is_short_title:
        if not dry_run:
            from highlight.yt_upload import add_to_highlights_playlist

            try:
                add_to_highlights_playlist(
                    vid, on_progress=lambda msg: console.print(f"  {msg}")
                )
            except Exception as exc:
                console.print(f"[yellow]плейлист «Хайлайты» не обновлён: {exc}[/]")
        synced = sync_short_highlight_link(hl_dir, vid)
        if synced is not None:
            console.print(f"ссылка в шортсе → {synced}")

    console.print(f"[green]готово: {len(locs)} локалей[/]")
    if dry_run:
        console.print("[yellow]--dry-run: в Studio ничего не заливал[/]")
    else:
        console.print(
            f"проверьте: https://studio.youtube.com/video/{vid}/edit"
        )


@app.command("covers")
def covers_cmd(
    target: Annotated[
        str,
        typer.Argument(
            help="ID стрима / папка highlight / путь к output/<id>/highlight"
        ),
    ],
    output: Annotated[
        Path, typer.Option("--output", "-o", help="Корень output")
    ] = Path("output"),
) -> None:
    """Сгенерировать варианты обложек для A/B в Studio (covers_ab/)."""
    from highlight.covers_ab import generate_cover_variants

    raw = Path(target)
    if raw.is_dir() and (
        (raw / "highlight.json").is_file() or (raw / "cover.jpg").is_file()
    ):
        highlight_dir = raw
    elif (output / target / "highlight").is_dir():
        highlight_dir = output / target / "highlight"
    elif raw.is_dir():
        highlight_dir = raw
    else:
        highlight_dir = output / target / "highlight"
    if not highlight_dir.is_dir():
        console.print(f"[red]Нет папки хайлайта: {highlight_dir}[/]")
        raise typer.Exit(1)
    try:
        paths = generate_cover_variants(
            highlight_dir,
            on_progress=lambda msg: console.print(f"  {msg}"),
        )
    except Exception as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc
    console.print(f"[green]{len(paths)} обложек → {highlight_dir / 'covers_ab'}[/]")
    console.print("как тестировать: covers_ab/how_to_ab.txt")


@app.command("short")
def short_cmd(
    target: Annotated[
        str,
        typer.Argument(help="ID стрима / папка highlight / путь к output/<id>/highlight"),
    ],
    output: Annotated[
        Path, typer.Option("--output", "-o", help="Корень output")
    ] = Path("output"),
    quality: Annotated[
        int, typer.Option("--quality", "-q", help="Высота исходников: 240 или 1080")
    ] = 1080,
    fresh: Annotated[
        bool,
        typer.Option("--fresh", help="Заново спросить Gemini (1–4 шортса) и перенарезать"),
    ] = False,
    no_cover: Annotated[
        bool,
        typer.Option("--no-cover", help="Не собирать обложку шортса"),
    ] = False,
    skip_download: Annotated[
        bool,
        typer.Option("--skip-download", help="Только short.json + title.txt"),
    ] = False,
    pick_webcam: Annotated[
        bool,
        typer.Option("--pick-webcam", help="Сначала выделить вебку мышью"),
    ] = False,
    highlight_id: Annotated[
        Optional[str],
        typer.Option(
            "--highlight-id",
            help="YouTube id залитого хайлайта (не стрима) для ссылки в описании шортса",
        ),
    ] = None,
    video_encoder: Annotated[
        Optional[str],
        typer.Option(
            "--video-encoder",
            help="Монтаж: gpu (NVENC) | cpu (libx264) | auto",
        ),
    ] = None,
    asr_engine: Annotated[
        str,
        typer.Option("--asr-engine", help="края и проверка текста: whisper | gigaam"),
    ] = ASR_ENGINE_DEFAULT,
) -> None:
    """Собрать или пересобрать 1–4 вертикальных Short (у каждого short.mp4 и short_captions.mp4)."""
    from highlight.shorts import build_short, resolve_highlight_dir

    highlight_dir = resolve_highlight_dir(target, output)
    if not (highlight_dir / "highlight.json").is_file():
        console.print(f"[red]Нет highlight.json в {highlight_dir}[/]")
        console.print("Сначала соберите хайлайт, либо укажите папку highlight.")
        raise typer.Exit(1)
    try:
        which_ffmpeg()
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc
    if pick_webcam:
        from highlight.webcam_pick import pick_webcam_interactive

        try:
            pick_webcam_interactive(
                highlight_dir,
                on_progress=lambda msg: console.print(f"  {msg}"),
            )
        except Exception as exc:
            console.print(f"[red]{exc}[/]")
            raise typer.Exit(1) from exc
    try:
        from highlight.config import (
            asr_engine_scope,
            parse_asr_engine,
            parse_video_encoder,
            video_encoder_scope,
        )

        try:
            parse_video_encoder(video_encoder)
        except ValueError as enc_exc:
            raise typer.BadParameter(str(enc_exc)) from enc_exc
        try:
            engine_l = parse_asr_engine(asr_engine)
        except ValueError as asr_exc:
            raise typer.BadParameter(str(asr_exc)) from asr_exc
        with video_encoder_scope(video_encoder), asr_engine_scope(engine_l):
            out = build_short(
                highlight_dir,
                work=highlight_dir.parent,
                quality=quality,
                fresh=fresh,
                skip_download=skip_download,
                no_cover=no_cover,
                highlight_yt_id=highlight_id,
                on_progress=lambda msg: console.print(f"  {msg}"),
            )
    except Exception as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc
    console.print(f"[green]готово:[/] {out}")
    title = highlight_dir / "short" / "title.txt"
    if title.is_file():
        console.print(
            f"translate: highlight translate SHORT_VIDEO_ID --from {title}"
        )


@app.command("webcam")
def webcam_cmd(
    target: Annotated[
        str,
        typer.Argument(help="ID стрима / папка highlight"),
    ],
    output: Annotated[
        Path, typer.Option("--output", "-o", help="Корень output")
    ] = Path("output"),
    clear: Annotated[
        bool,
        typer.Option("--clear", help="Удалить ручную область вебки"),
    ] = False,
) -> None:
    """Выделить вебку мышью на кадре (сохраняет webcam_box.json)."""
    from highlight.shorts import resolve_highlight_dir
    from highlight.webcam_pick import clear_manual_webcam_box, pick_webcam_interactive

    highlight_dir = resolve_highlight_dir(target, output)
    if not highlight_dir.is_dir():
        console.print(f"[red]Нет папки хайлайта: {highlight_dir}[/]")
        raise typer.Exit(1)
    if clear:
        clear_manual_webcam_box(highlight_dir)
        console.print("ручную вебку сбросил — дальше автопоиск")
        return
    try:
        dest = pick_webcam_interactive(
            highlight_dir,
            on_progress=lambda msg: console.print(f"  {msg}"),
        )
    except Exception as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc
    console.print(f"[green]область: {dest}[/]")
    console.print("пересоберите шортс: highlight short " + highlight_dir.parent.name)


@app.command("yt-prune")
def yt_prune_cmd(
    keep: Annotated[
        int,
        typer.Option("--keep", "-k", help="Сколько самых новых хайлайтов оставить"),
    ] = 10,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Только показать, что удалилось бы"),
    ] = False,
    force_login: Annotated[
        bool,
        typer.Option("--force-login", help="Снова открыть браузер для OAuth"),
    ] = False,
) -> None:
    """Удалить с канала хайлайты старше последних --keep в плейлисте «Хайлайты»."""
    if keep < 1:
        raise typer.BadParameter("keep должен быть ≥ 1")
    from highlight.yt_upload import delete_old_highlights

    try:
        plan = delete_old_highlights(
            keep=keep,
            dry_run=dry_run,
            force_login=force_login,
            on_progress=lambda msg: console.print(f"  {msg}"),
        )
    except Exception as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc
    drop = plan.get("delete_videos") or []
    if not drop:
        console.print("[green]удалять нечего[/]")
        return
    if dry_run:
        console.print(f"[yellow]--dry-run: {len(drop)} роликов не удалял[/]")
        return
    failed = plan.get("failed") or []
    if failed:
        console.print(f"[yellow]ошибок: {len(failed)}[/]")
        raise typer.Exit(1)
    console.print(f"[green]удалено: {len(plan.get('deleted') or [])}[/]")


@app.command("ui")
def ui_cmd(
    port: Annotated[int, typer.Option("--port", "-p", help="Порт localhost")] = 8765,
    output: Annotated[
        Path, typer.Option("--output", "-o", help="Корень output")
    ] = Path("output"),
    no_browser: Annotated[
        bool,
        typer.Option("--no-browser", help="Не открывать браузер"),
    ] = False,
) -> None:
    """Локальный интерфейс в браузере (только 127.0.0.1)."""
    try:
        import fastapi  # noqa: F401
        import uvicorn  # noqa: F401
    except ImportError:
        console.print("[red]Нужны fastapi и uvicorn: pip install fastapi uvicorn[/]")
        raise typer.Exit(1) from None
    from highlight.ui.app import serve_ui

    console.print(f"http://127.0.0.1:{port}  (output: {output})")
    serve_ui(output=output, port=port, no_browser=no_browser)


def main(argv: Optional[list[str]] = None) -> None:
    """Entry: `highlight URL` → run; `highlight ui|translate|covers|short|webcam|yt-prune …`."""
    args = list(sys.argv[1:] if argv is None else argv)
    if args and not args[0].startswith("-"):
        known = {
            "run",
            "translate",
            "covers",
            "short",
            "webcam",
            "ui",
            "yt-prune",
            "help",
        }
        if args[0] not in known and (_looks_like_url(args[0]) or len(args[0]) == 11):
            if _looks_like_url(args[0]):
                sys.argv = [sys.argv[0], "run", *args]
    app()


# setuptools entry point
def app_entry() -> None:
    main()


if __name__ == "__main__":
    main()
