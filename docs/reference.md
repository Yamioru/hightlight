# Справка: CLI, env, файлы, константы

## CLI

Установка пакета: `pip install -e .`. Команда `highlight`. Голый URL без подкоманды = `run`.

```
highlight URL [--mode mix|hype|stories|both]
             [--asr local|groq|youtube] [--device cuda|cpu]
             [--whisper-model large-v3]
             [--video-encoder gpu|cpu|auto]
             [--chat-nicks path.txt] [--credits-music path.mp3]
             [--skip-topics path.txt] [--avoid-topics path.txt]
             [--hook-examples path.txt] [--intro-sound path.mp3]
             [--skip-download] [--from-cache] [--keep-plan]
             [--no-cover] [--no-short] [--subs]
             [-o output] [-q 240|360|720|1080]

highlight translate VIDEO_ID [--from title.txt]
                             [--yt-tags path.txt] [--cover path.jpg]
                             [--no-cover] [--dry-run] [--fresh]
                             [--force-login]

highlight covers STREAM_ID|highlight_dir [-o output]

highlight short STREAM_ID|highlight_dir
             [--fresh] [--pick-webcam] [--highlight-id YT_ID]
             [--video-encoder gpu|cpu|auto]
             [--no-cover] [--skip-download] [-q 1080] [-o output]

highlight webcam STREAM_ID|highlight_dir [--clear]

highlight ui [--port 8765] [-o output] [--no-browser]
```

`--video-encoder` — только монтаж ffmpeg, не Whisper. Whisper: `--device`.

`--subs` прожигает русские субтитры в хайлайт (SRT сдвигается на intro и bridge).

`--skip-download` — план без скачивания видео.

Смысл `--from-cache` / `--keep-plan`: [pipeline.md](pipeline.md).

Ночной прогон: UI-джобы `run` / shorts / upload при временных и «подозрительных» ошибках (сеть, Gemini пустой ответ → «нет моментов») ждут и повторяют с кэшем (до 5 раз). Hard-fatal (cancel, нет файла, `invalid_grant`) — сразу стоп. Подробнее: [pipeline.md](pipeline.md#устойчивость-ночной-прогон).

## Переменные окружения

Файл `.env` в корне (см. `.env.example`).

| Переменная | Зачем |
| --- | --- |
| `GEMINI_API_KEY` | Обязательно. Один или несколько ключей через запятую/пробел. |
| `GEMINI_API_KEYS` | Альтернатива: список ключей (если задан — важнее `GEMINI_API_KEY`). При лимите RPM/RPD свап на следующий ключ/модель. |
| `GEMINI_REQUEST_LOG` | JSONL-лог каждого `generate_content` (по умолчанию `logs/gemini_requests.jsonl`). |
| `GEMINI_MODEL` | Первая модель в цепочке. Иначе `gemini-3.7-flash` → 3.6 → 3.5 → 2.5. Минутный 429 — сначала ждём до 30 с и пробуем ту же модель, повторный 429 — следующая. |
| `GEMINI_MAP_CONCURRENCY` | Сколько окон map слать сразу. По умолчанию 9 (бесплатный Flash ≈ 10 RPM). |
| `GROQ_API_KEY` | Только `--asr groq`. |
| `YT_COOKIES` / `YT_COOKIES_FROM_BROWSER` | Скачивание, если 403. |
| `YT_PLAYER_CLIENTS` | По умолчанию `web_embedded,android`. `web_safari` HLS и `android_vr` часто 403. `mweb` не используем. |
| `YT_PO_TOKEN` | PO Token, если Google его требует. |
| `YT_OAUTH_CLIENT` | Путь к Desktop OAuth JSON. |
| `YT_OAUTH_TOKEN` | Кэш токена; иначе `.yt_oauth_token.json`. |
| `HIGHLIGHT_VIDEO_ENCODER` | `gpu` / `cpu` / `auto`. |

Torch с CUDA ставится отдельно (индекс cu124), не из `pip install -e .`. Для тестов и CI без GPU — `requirements-ci.txt` (см. [development.md](development.md)).

## Дерево output

```
output/
  .ui_jobs.json                 история UI-задач
  <stream_id>/
    meta.json                   id, title, category_id, game, game_en, upload_date
    utterances.json             реплики ASR
    cues.json                   мелкие куски Whisper
    candidates.json
    bookends.json
    hooks.json
    source.mp4                  превью ≤360p, не 1080p
    cache/audio.wav
    asr/                        чанки Whisper
    youtube_tags.txt            опционально, только этот стрим
    chat_nicks.txt              опционально
    skip_topics.txt / avoid_topics.txt / hook_examples.txt
    youtube_schedule.json       копия ledger
    media_highlight_240p/       нарезанные клипы
    media_highlight_1080p/
    highlight/                  (или hype/ / stories/)
      highlight.json            план: clips, title, tags, target_duration_min
      highlight.mp4
      highlight.240p.mp4 / highlight.1080p.mp4
      title.txt
      chapters.txt
      cover.jpg
      edges.json
      youtube_id.txt            id залитого хайлайта
      shorts.json
      short_candidates.json
      webcam_box.json
      covers_ab/
      localizations.json        если translate с этого title.txt
      short/                    rank 1
        short.json
        short.mp4
        short_captions.mp4
        title.txt
        cover.jpg
        captions.ass
      shorts/2/ … /4/
      shorts_draft/1/ …
```

Корень репо (gitignore): `youtube_tags.txt`, `skip_topics.txt`, `avoid_topics.txt`, `hook_examples.txt`, `youtube_schedule.json`, `.yt_oauth_token.json`, `.env`. Для каждого текстового списка в репозитории есть `*.example.txt`.

Обязательный ассет: `assets/intro.mp3`. Титры: `assets/credits.mp3` под ники.

## Константы (`config.py`)

Актуальные значения — в коде. Ниже снимок, с которым сверена эта документация.

| Имя | Значение | Смысл |
| --- | --- | --- |
| `MIN_DURATION_MIN` | 20 | пол хайлайта |
| `PREFERRED_DURATION_MIN` | 25 | цель готового хайлайта |
| `MAX_DURATION_MIN` | 30 | потолок |
| `STORY_CLIP_MAX_SEC` | 330 | одна история |
| `STORY_EXTEND_SEC` | 75 | дотянуть окно |
| `TAIL_SILENCE_PAD` | 3.5 с | хвост после фразы |
| `TAIL_SILENCE_GAP` | 0.8 с | когда хвост включается |
| `MAX_INTERNAL_SILENCE_SEC` | 8.0 | дырка → split (кола, не «эээ») |
| `SPLIT_KEEP_PAUSE_SEC` | 1.2 | пауза на стыке кусков |
| `WORD_END_SLACK` | 0.35 | Whisper часто заканчивает слово раньше звука |
| `EDGE_SILENCE_SEC` | 1.0 | pad до/после речи |
| `EDGE_FADE_SEC` | 0.6 | макс. afade, режется до pad |
| `SKIP_DIP_SEC` / `SKIP_AFADE_SEC` | 0.3 / 0.5 | стык `join=skip` |
| `HOOK_MIN/MAX_TOTAL` | 12–18 с | холодное открытие |
| `GREETING_MAX_SEC` | 30 | |
| `FAREWELL_MAX_SEC` | 25 | |
| `BRIDGE_SEC` | 1.2 | хуки → greeting |
| `END_FADE_SEC` | 2.6 | в чёрный |
| `SHORT_MAX_SEC` | 59 | |
| `SHORT_INTERNAL_SILENCE_SEC` | 3.5 | дырка внутри шортса → split |
| `SHORT_SKIP_STUB_SEC` | 6 | короткий заход/хвост после паузы выкидывается |
| `SHORT_COUNT_MIN/PREF/MAX` | 1 / 3 / 4 | |
| `SHORT_CTA_MAX_CHARS` | 36 | |
| `SHORT_CTA_MAX_WORDS` | 7 | |
| `SHORT_W` × `SHORT_H` | 1080×1920 | |
| `SHORT_SKIP_START_SEC` | 600 | не брать начало стрима |
| `YT_TAGS_MAX_CHARS` | 500 | лимит API |
| `YT_TOPIC_TAGS_MAX_CHARS` | 100 | доп. темы |
| `WINDOW_SEC` | 20 мин | Gemini map |
| `GEMINI_MAP_CONCURRENCY` | 9 | параллельные окна map |

Локали перевода (без `ru`): 15 штук — [youtube.md](youtube.md).

## Модули → файлы

См. [architecture.md](../architecture.md). Тесты — в `tests/`, по файлу на область (`test_reliable_jobs.py`, `test_shorts_index.py`, `test_gemini_client.py`, …); запуск описан в [development.md](development.md).

## Модели и API

- Gemini текст: цепочка 3.7 → 3.6 → 3.5 → 2.5. Можно несколько API-ключей (`GEMINI_API_KEY=a,b` или `GEMINI_API_KEYS`). Лимиты считаются на пару ключ+модель: RPM — wait-first, потом другой ключ/модель; RPD — ключ+модель мёртвы до конца дня. Каждый `generate_content` пишется в `logs/gemini_requests.jsonl` (override: `GEMINI_REQUEST_LOG`). Локализация предпочитает быстрый flash, без thinking.
- Local: faster-whisper, diarize, PANNs, silero-vad, rembg, SDXL-Turbo, YuNet.
- Groq: `whisper-large-v3-turbo`.
- YouTube Data API v3: `videos.insert/update`, `thumbnails.set`, `playlistItems`, `channels.list`. Game title — нет.

## Типичные сбои

Подробнее с решениями — [faq.md](faq.md).

- Нет `assets/intro.mp3` — сборка падает.
- 403 googlevideo — cookies / PO token / другой player client; не ffmpeg `-ss` по progressive URL.
- NVENC ломает склейку — UI «CPU» / `--video-encoder cpu`.
- Хайлайт сильно короче 25 мин — trim после Gemini, см. [cuts.md](cuts.md).
- Шортс без вебки в UI — сначала `webcam_box.json`.
- Translate без OAuth Desktop — API Key недостаточно.
