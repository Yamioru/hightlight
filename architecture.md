# Архитектура Highlight

Карта модулей и контракты данных. Как этапы идут по времени — [docs/pipeline.md](docs/pipeline.md). Константы и CLI — [docs/reference.md](docs/reference.md). Практика разработки — [docs/development.md](docs/development.md).

CLI и локальный UI на Python 3.10+. Из ссылки на YouTube-стрим собирает один хайлайт (**20–30 мин**, готовый ролик ~**25**) и вертикальные Shorts 1080×1920. Расшифровка по умолчанию локальная на GPU. Монтаж: **NVENC** (`h264_nvenc`), иначе `libx264`. Полный стрим в 1080p не качается.

## Репозиторий

```
src/highlight/        пакет (ниже — по слоям)
tests/                unittest без сети, GPU и моделей
docs/                 документация; docs/images — скриншоты UI для README
assets/               intro.mp3, credits.mp3, YuNet .onnx
.github/              CI (ruff + unittest, Ubuntu/Windows, py3.10/3.11), шаблоны issue/PR
requirements-ci.txt   лёгкий набор зависимостей для тестов (без torch/ML)
*.example.txt         шаблоны пользовательских файлов: теги, skip/avoid темы
Запустить Highlight.bat   лаунчер UI для Windows
```

Тяжёлые ML-зависимости импортируются лениво внутри функций: `config.py` и `models.py` должны оставаться дешёвыми для импорта.

## Слои

```
cli.py            — Typer: run / translate / covers / short / webcam / yt-prune / ui
pipeline.py       — оркестрация шагов и кэш
    youtube.py        — yt-dlp: метаданные, категория/игра, субтитры, секции, аудио, фрагменты
    asr_engines.py    — выбор локального движка: faster-whisper | GigaAM, проверка CUDA
    asr_local.py      — faster-whisper + diarize + PANNs, чанки с кэшем
    transcript.py     — VTT/json3, реплики, Groq Whisper, роли, speech_kind
    gemini_client.py  — пул API-ключей, клиенты, выбор пары ключ+модель, JSONL-лог запросов
    gemini_limit.py   — gate лимитов RPM/RPD на пару ключ+модель
    selector.py       — Gemini-промпты: map/reduce, bookends, hooks, шортсы, detect_stream_game
    topics.py         — skip_topics.txt / avoid_topics.txt / hook_examples.txt (блок «калибр энергии»)
    snap.py           — snap к полным репликам, cap истории, добор, budget
    vad_snap.py       — Silero VAD только наружу
    word_snap.py      — Whisper word timestamps на краях
    speech_trim.py    — cue-trim темы, split тишины, local Whisper, fade в паузе
    clip_verify.py    — проверка, что клип соответствует задуманному script
    splash.py         — intro still + YuNet (лицо в углу); SDXL только в covers_ab
    cover.py          — кадр, грейд, текст 16:9 и 9:16, CTA-плашка
    covers_ab.py      — A/B обложек
    editor.py         — нарезка, intro, hard-cut хуки, bridge, scale-in, fade-to-black
    shorts.py         — TOP-10, черновики, вертикальный 9:16
    short_captions.py — ASS-субтитры → short_captions.mp4
    webcam_pick.py    — ручная вебка → webcam_box.json
    credits.py        — титры ников + музыка
    srtutil.py        — SRT готового ролика
    chapters.py       — таймкоды хайлайта + ссылки на стрим
    yt_localize.py    — OAuth, 15 локалей + RU snippet/tags/thumbnail
    yt_upload.py      — videos.insert, publishAt, плейлист «Хайлайты», prune
    yt_schedule.py    — слоты МСК, youtube_schedule.json
    retry.py          — классификация ошибок (временные / подозрительные / фатальные), retry_call
    ui/               — FastAPI 127.0.0.1: app.py (эндпоинты), jobs.py (очередь GPU-задач,
                        авто-повтор, persist), projects.py (payload проекта), static/ (HTML/CSS/JS)
    models.py         — VideoMeta, Utterance, HighlightMeta, HighlightClip, ShortPlan
    config.py         — ключи, лимиты, теги, ASR/VAD/intro, run_cmd, cancellation_scope
```

## Поток данных

```
URL → extract_meta + complete_stream_meta (category, game)
    → audio.wav + ASR → utterances.json + cues.json
    → speech_kind + skip/avoid
    → Gemini bookends / hooks / map → reduce
    → snap → VAD → cue-trim → word-snap → split тишины → clip_verify
    → скачать только фрагменты (1080p) → editor (intro → hooks → bridge → body → титры)
    → highlight.mp4 + title.txt + cover.jpg
    → short_candidates.json → shorts_draft/ → выбранные short.mp4 (+ captions)
    → upload по расписанию + теги из файла + 15 localizations + плейлист
```

Подробности: [docs/README.md](docs/README.md).

## Контракты

`Utterance`: `{id, start, end, text, speaker, role, events[], speech_kind}`.  
`speech_kind`: `original | chat_read | chat_reply | game_vo`.

`VideoMeta`: ещё `category_id`, `category_name`, `game`, `game_en`, `upload_date` (пишутся в `meta.json`).

`HighlightClip.protected` — greeting / farewell / hook. У hook есть `flavor`. У story/hype есть `script` — задуманная речь клипа. В `edge_debug`: `speech_start`, `speech_end`, `fade_in`, `fade_out`, `join`, `script_verify`.

`HighlightMeta.target_duration_min` — цель готового ролика (**25 мин**, пол 20, потолок 30).

`ShortPlan`: rank, `include_hooks`, story, title/description, **cta** (≤36 символов, ≤7 слов), `cta_place=seam`, `game_crop_norm`, **tags**. Сериализация — `to_dict` / `from_dict`; файлы `short_candidates.json` (`{"candidates": [...]}`), `shorts.json` (`{"shorts": [{rank, include_hooks, dir, title}]}`), `short.json` в папке каждого шортса.

### Gemini

`selector._gemini_json(prompt, *, temperature, label)` — единственная точка вызова модели в пайплайне. Ключи — `gemini_client.resolve_keys()` (`GEMINI_API_KEYS` или `GEMINI_API_KEY` через запятую), модели — цепочка из `config`. Лимиты считаются на пару ключ+модель (`gemini_limit.GATE`): RPM — подождать и повторить, затем другая пара; RPD — пара закрыта до конца дня. Каждая попытка пишется в `logs/gemini_requests.jsonl` (ключ — только в сокращённом виде `abcd…wxyz`).

### Пользовательские списки

`skip_topics.txt`, `avoid_topics.txt`, `hook_examples.txt`, `youtube_tags.txt` — личные настройки канала, в `.gitignore`. Поиск: `output/<id>/` → корень репо → `*.example.txt` (`topics.find_topic_file`). Шаблоны в репозитории содержат только инструкции: без файла пользователя промпты и теги остаются нейтральными. `HOOK_PROMPT` получает `{examples_block}` из `topics.hook_examples_block()` — цитаты стримера, если файл есть, иначе описание тона словами.

### Теги YouTube

На загрузку идут теги игры + темы Gemini + стандартный список. Стандартный список берётся по приоритету: `output/<id>/youtube_tags.txt` → `youtube_tags.txt` в корне → `youtube_tags.example.txt` → `config.DEFAULT_YT_TAGS`. Встроенный список **нейтральный** (жанровые слова без ника и игры): персональные теги канала — только в файлах из `.gitignore`.

### UI

`JobRunner` (`ui/jobs.py`): одна задача за раз, очередь FIFO, статусы `queued → running → ok | error | cancelled`, после перезапуска сервера незавершённые становятся `interrupted`. История — `output/.ui_jobs.json`; файл обновляется до того, как ожидающие уведомляются о завершении. Для kinds из `_AUTO_RETRY_KINDS` временные и «подозрительные» ошибки ведут к cooldown и повтору с `from_cache` (до `JOB_AUTO_RETRY_MAX`). Фронтенд общается через JSON-эндпоинты `/api/...` и SSE-лог `/api/jobs/{id}/log`; статус задачи отражается в `data-status` бейджа.

## Кэш

`output/<video_id>/`: ASR-чанки, `meta.json`, `utterances.json`, `cues.json`, `bookends.json`, `hooks.json`, `candidates.json`, `source.mp4` (превью ≤360p), `highlight/`, `youtube_tags.txt`. Полного `source.1080p.mp4` нет.

`--from-cache` бережёт ASR/candidates/hooks; пересчитывает snap + VAD + speech_trim.  
`--keep-plan` собирает видео ровно по таймкодам из `highlight.json` (1-в-1 как 240p-превью) — без Whisper/VAD/проверки скрипта и без пересчёта краёв.

## Ограничения

Локальный UI, не публичный сервис. 10-часовой ASR на GPU долгий — кэш чанков обязателен. Первый запуск качает модели. Без NVENC монтаж идёт через `libx264`. Скачивание с YouTube может нарушать ToS. Поле Studio «Game title» через Data API недоступно. Проверено только на Windows + NVIDIA; тесты и CI — также на Linux.
