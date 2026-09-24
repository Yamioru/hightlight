# Архитектура Highlight CLI

Карта модулей. Как этапы идут по времени — [docs/pipeline.md](docs/pipeline.md). Константы и CLI — [docs/reference.md](docs/reference.md).

CLI на Python 3.10+. Из ссылки на YouTube-стрим собирает один хайлайт (**20–30 мин**, готовый ролик ~**25**) и вертикальные Shorts 1080×1920. Расшифровка по умолчанию локальная на GPU. Монтаж: **NVENC** (`h264_nvenc`), иначе `libx264`. Полный стрим в 1080p не качается.

## Слои

```
cli.py            — Typer: run / translate / covers / short / webcam / ui
pipeline.py       — оркестрация шагов и кэш
    youtube.py        — yt-dlp: метаданные, категория/игра, субтитры, секции, аудио
    asr_local.py      — faster-whisper + diarize + PANNs
    transcript.py     — VTT/json3, реплики, Groq Whisper, роли, speech_kind
    selector.py       — Gemini: map/reduce, bookends, hooks, шортсы, detect_stream_game
    topics.py         — skip_topics.txt / avoid_topics.txt
    snap.py           — snap к полным репликам, cap истории, добор, budget
    vad_snap.py       — Silero VAD только наружу
    word_snap.py      — Whisper word timestamps на краях
    speech_trim.py    — cue-trim темы, split тишины, local Whisper, fade в паузе
    splash.py         — intro still + YuNet (лицо в углу); SDXL только в covers_ab
    cover.py          — кадр, грейд, текст 16:9 и 9:16, CTA-плашка
    editor.py         — нарезка, intro, hard-cut хуки, bridge, scale-in, fade-to-black
    shorts.py         — TOP-10, драфты, вертикальный 9:16
    short_captions.py — ASS-субтитры → short_captions.mp4
    webcam_pick.py    — ручная вебка → webcam_box.json
    credits.py        — титры ников + музыка
    srtutil.py        — SRT готового ролика
    chapters.py       — таймкоды хайлайта + ссылки на стрим
    yt_localize.py    — 15 локалей + RU snippet/tags/thumbnail
    yt_upload.py      — videos.insert, publishAt, плейлист «Хайлайты»
    yt_schedule.py    — слоты МСК, youtube_schedule.json
    ui/               — FastAPI 127.0.0.1, очередь GPU-задач
Запустить Highlight.bat — py -3, health-check, браузер
    covers_ab.py      — A/B обложек
    models.py         — VideoMeta, Utterance, HighlightMeta, ShortPlan
    config.py         — ключи, лимиты, теги, ASR/VAD/intro
```

## Поток данных

```
URL → extract_meta + complete_stream_meta (category, game)
    → audio.wav + ASR → utterances.json + cues.json
    → speech_kind + skip/avoid
    → Gemini bookends / hooks / reduce
    → snap → VAD → cue-trim → word-snap → split тишины
    → editor (intro → hooks → bridge → body)
    → highlight.mp4 + title.txt + cover.jpg
    → short_candidates.json → выбранные short.mp4
    → upload + tags из файла + 15 localizations
```

Подробности: [docs/README.md](docs/README.md).

## Контракты

`Utterance`: `{id, start, end, text, speaker, role, events[], speech_kind}`.  
`speech_kind`: `original | chat_read | chat_reply | game_vo`.

`VideoMeta`: ещё `category_id`, `category_name`, `game`, `game_en` (пишутся в `meta.json`).

`HighlightClip.protected` — greeting / farewell / hook. У hook есть `flavor`. У story/hype есть `script` — задуманная речь клипа. В `edge_debug`: `speech_start`, `speech_end`, `fade_in`, `fade_out`, `join`, `script_verify`.

`HighlightMeta.target_duration_min` — цель готового ролика (**25 мин**, пол 20, потолок 30).

`ShortPlan`: rank, `include_hooks`, story, title/description, **cta** (≤36 символов, ≤7 слов), `cta_place=seam`, `game_crop_norm`, **tags**.

## Кэш

`output/<video_id>/`: ASR-чанки, `meta.json`, `utterances.json`, `cues.json`, `bookends.json`, `hooks.json`, `candidates.json`, `source.mp4` (превью ≤360p), `highlight/`, `youtube_tags.txt`. Полного `source.1080p.mp4` нет.

`--from-cache` бережёт ASR/candidates/hooks; пересчитывает snap + VAD + speech_trim.  
`--keep-plan` собирает видео ровно по таймкодам из `highlight.json` (1-в-1 как 240p-превью) — без Whisper/VAD/проверки скрипта и без пересчёта краёв.

## Ограничения

Локальный UI, не публичный сервис. 10-часовой ASR на GPU долгий — кэш чанков обязателен. Первый запуск качает модели. Без NVENC монтаж идёт через `libx264`. Скачивание с YouTube может нарушать ToS. Поле Studio «Game title» через Data API недоступно.
