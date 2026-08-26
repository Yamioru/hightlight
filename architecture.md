# Архитектура Highlight CLI

CLI на Python 3.10+: из ссылки на YouTube-стрим собирает **один** хайлайт (**24–31 минут**, цель 28) — несколько отдельных историй стримера плюс самые яркие вспышки (ор, ржака, тильт). Не два куска по 8–10 минут. Рамка ролика: **заставка → холодное открытие → bridge → приветствие → контент → прощание → титры чата (если есть ники)**; последние ~2.6 с уходят в чёрный. Расшифровка по умолчанию **локальная на GPU**; монтаж кодирует **NVENC** (`h264_nvenc`), если ffmpeg и драйвер это умеют, иначе `libx264` на CPU. Видео скачивается только выбранными кусками.

## Слои

```
cli.py            — Typer (run / translate / covers / short / webcam / ui)
pipeline.py       — оркестрация шагов и кэш
    youtube.py        — yt-dlp: метаданные, субтитры, секции видео, аудио
    asr_local.py      — faster-whisper + diarize + PANNs
    transcript.py     — VTT/json3, реплики, Groq Whisper, роли, speech_kind
    selector.py       — Gemini map/reduce + find_bookends + find_hooks + pick_short_moment
    topics.py         — skip_topics.txt / avoid_topics.txt (локальные, в gitignore); дефолты в *.example.txt
    snap.py           — snap к полным репликам, не склеивать сюжеты, cap истории, добор из candidates, budget
    vad_snap.py       — Silero VAD только наружу (не резать внутрь реплики)
    word_snap.py      — Whisper word timestamps на краях клипа (не резать слово)
    splash.py         — локальная обложка: SDXL-Turbo фон + rembg-лицо; intro still полный кадр + YuNet-bbox вебки
    cover.py          — кадр, underground-грейд fallback, текст на обложке (16:9 и 9:16)
    editor.py         — нарезка, заставка (full-frame→вебка), hard-cut хуки, whoosh-bridge, scale-in тела, fade-to-black в конце
    shorts.py         — вертикальный Short 1080×1920: хуки + story-затравка; исходники в highlight/short/
    short_captions.py — второй файл шортса: крупные слова речи (ASS) поверх short.mp4
    webcam_pick.py    — ручное выделение вебки (CLI tk / UI canvas) → webcam_box.json
    credits.py        — титры ников чата + CC0 музыка
    srtutil.py        — SRT готового ролика (сдвиг на интро и bridge)
    chapters.py       — таймкоды хайлайта + ссылки на момент в исходном стриме
    yt_localize.py    — Gemini-перевод + YouTube: RU title/description/tags, localizations, thumbnail
    yt_upload.py      — videos.insert (только по кнопке UI), канал, список uploads
    ui/               — локальный FastAPI на 127.0.0.1: очередь GPU-задач, статика, кодек монтажа, теги YouTube
    covers_ab.py      — варианты обложек для A/B в Studio (`highlight covers`)
    models.py         — контракты данных (HighlightMeta, ShortPlan, …)
    config.py         — ключи, лимиты, youtube_tags.txt / DEFAULT_YT_TAGS, SHORT_MAX_SEC, константы ASR/bookends/VAD/intro
```
## Пайплайн

1. Метаданные ролика (`VideoMeta`).
2. ASR (default `local`): faster-whisper + diarize + PANNs → `Utterance`.
3. `speech_kind`: `original | chat_read | chat_reply | game_vo`.
4. Fallback: `--asr groq` или `--asr youtube`.
5. Gemini `find_bookends` + отдельный `find_hooks` (cold open) + map/reduce `mix`. Reduce собирает **5–10 отдельных историй** по 1.5–5 мин на 24–31 мин ролика, а не 2 блока по 9 минут. Темы: `skip_topics.txt` — никогда; `avoid_topics.txt` — не отдельным моментом (мемкоины), мельком внутри истории/приветствия ок.
6. Snap к **целым** репликам (начало и конец мысли). Silero VAD на краях может только **сдвинуть start раньше / end позже**, никогда внутрь реплики Whisper: зазор 0.15 с до следующей реплики ставится только если пауза длиннее, иначе клип держит `ceil_end`. **История = одна тема.** `merge_neighbors` не склеивает `story` с соседями. Окно кандидата дотягивается максимум на `STORY_EXTEND_SEC` 75 с; потолок сюжета `STORY_CLIP_MAX_SEC` 5.5 мин. Раздутый кэш-клип, который накрыл несколько кандидатов, `resolve_story_windows` режет обратно на исходные окна. Если середина короче 24 мин — `fill_from_candidates` добирает непересекающиеся сюжеты из `candidates.json`. Бюджет не выкидывает клип, если из-за этого ролик станет короче минимума. У **историй**: после последней реплики `SPEECH_END_PAD` 0.55 с; если пауза > 0.8 с — ещё до **7 с** (`TAIL_SILENCE_PAD`), VAD дотягивает хвост. **Хук = одна реплика ASR** (текст панчлайна / окно Gemini): `[u.start − PAD_BEFORE, u.end + PAD_AFTER]`. Соседей не клеим, `end = start + 4` запрещён — одна фраза может быть 4–6 с. Реплика, которая **стартует ровно в момент конца** панчлайна, считается следующей (Whisper часто так режет); в неё не заезжаем дальше `HOOK_SYLLABLE_BLEED` 0.12 с. VAD/word_snap двигают края хука **только в зазоре** `(prev.end, next.start)`: если Whisper опоздал — start к реальному onset; если рано кончил — end к концу острова/слова. Нельзя тянуть start в предыдущую фразу. Greeting/farewell без 7-секундного хвоста. После VAD — `word_snap` на краях (мусор вроде «Субтитры» игнор). CLI печатает шаги склейки. Нарезка: `-ss` **до** `-i` + transcode. **Не** `-c copy`. Если есть превью-исходник (`source.mp4`) — им режем только `-q 240/360`. Для 1080p исходник той же высоты не качается: только range-фрагменты. Хуки без 120 мс audio fade (только click 20 мс). Таймкоды в описании считает монтаж по реальной склейке (интро + хуки + bridge), не Gemini. В описании два блока: главы хайлайта (хуки как **Хайп**) и отдельно ссылки на моменты исходного стрима (`https://youtu.be/<id>?t=`, без часов стрима в тексте). Заголовки и строки `title.txt` — с большой буквы.
7. Скачать секции, склейка: **intro → hooks (10–20 с) → bridge → greeting (~30 с) → контент → farewell (~25 с)**; в конце титры чата, если есть ники. Последние ~2.6 с ролика fade-to-black. Без title-card. `-q 240` — превью 426×240; весь стрим в 240p качать можно (`source.mp4`). `-q 1080` — финал 1920×1080: **только куски хайлайта**. Сначала HLS (ffmpeg `-ss` по плейлисту — только нужные сегменты). Если HLS нет или мало высоты — progressive DASH: байтовый `&range=` в query googlevideo (не HTTP `Range`: ffmpeg `-ss` по videoplayback даёт 403). 240p `source.mp4` не апскейлится. `--keep-plan` не трогает snap/VAD, только пересобирает видео. Клипы: `media_*_240p` / `media_*_1080p`; если прошлые 1080p-клипы были из низкого исходника — перекачиваются. Копии `highlight.240p.mp4` и `highlight.1080p.mp4`. Кодирование H.264: по умолчанию **NVENC** (`h264_nvenc`), иначе `libx264`. Переключатель: UI «Видео GPU/CPU» (шапка), CLI `--video-encoder gpu|cpu|auto`, env `HIGHLIGHT_VIDEO_ENCODER`. Фильтры (scale-in, blur, xfade, 9:16) на CPU — полного CUDA-пайплайна под этот граф нет. Нарезка и склейка: `-ss` **до** `-i` + transcode **H.264** (`h264_nvenc` / fallback `libx264`). **Не** `-c copy`. Фильтры (scale-in, blur, xfade, 9:16) остаются на CPU — у них нет полного CUDA-эквивалента; узкое место было в кодировании. `HIGHLIGHT_VIDEO_ENCODER=cpu` принудительно `libx264`.
8. Обложка: YuNet-лицо в углу (не чат) → rembg без фона; фон — локальный SDXL-Turbo img2img; текст Pillow.
9. Шортс (если не `--no-short`): второй запрос Gemini `pick_short_moment` по уже собранному `highlight.json`. Холодное открытие = те же хуки (без удлинения) + один `kind=story` кусок-затравка (не funny/rage), мысль закончена, суммарно ≤ `SHORT_MAX_SEC` 59 с. Story не берём из первых `SHORT_SKIP_START_SEC` (10 мин) — часто интро без вебки. Нет intro/bridge/титров. Вёрстка 1080×1920: два плотных сегмента — вебка `scale+crop` на всю ширину сверху (высота по аспекту bbox, clamp 0.30–0.45 кадра), геймплей на остаток; без blur-поля вокруг вебки. Поверх `short.mp4` на весь ролик — плашка-крючок ровно на стыке вебки и игры (центр полосы = реальный `top_h`): полупрозрачный чёрный прямоугольник, белый CAPS; текст пишет Gemini (`cta`, интрига момента вроде «НЕ ПОВТОРЯЙТЕ ЭТО ДОМА!»). Второй файл `short_captions.mp4` = копия `short.mp4` + крупные слова речи (Whisper `transcribe_window_words` по окнам хуков/story, fallback — слова из `Utterance`; ASS, 1 слово, редко 2 коротких, в нижней половине геймплея). Старый кэш «продолжение в хайлайте — ссылка в описании» при пересборке заменяется на cover_lines/title. PNG + ffmpeg overlay. Вебка: YuNet+Haar по углам кадра (лицо в оверлее); если мимо — `highlight webcam` (мышью обвести область) пишет `webcam_box.json` и шортс берёт её. Артефакты: `highlight/short/` (`short.json`, `clips/`, `boxes.json`, `cta.png`, `short.mp4`, `short_captions.mp4`, `captions.ass`, `title.txt`, `cover.jpg`). В описании шортса нет ссылки на исходный стрим; когда известен id залитого хайлайта (`highlight/youtube_id.txt` или `--highlight-id`) — строка `Продолжение в хайлайте стрима: https://youtu.be/<id>`. `--keep-plan` переиспользует `short.json` (описание со ссылкой переписывается). Команда `highlight short` пишет оба mp4; готовые папки в `output/` сами не пересобираются.

`--from-cache` не трогает ASR/candidates/`hooks.json`; **по умолчанию** пересчитывает snap+VAD+word_snap (в том числе разбор склеенных сюжетов и добор из кандидатов до 24–31 мин) и сбрасывает `splash/`. `--keep-plan` (включает `--from-cache`) оставляет клипы как в `highlight.json` и только пересобирает видео — так из 240p-превью делают 1080p, **скачивая только куски хайлайта**. Тонкий план из двух кусков `--keep-plan` не починит. Клипы перерезаются, если длительность не совпала (±80 мс), сменилось качество, или 1080p-папка собрана из низкого `source.mp4`. Края пишутся в `highlight/edges.json`. Описание и `chapters.txt` — два блока: таймкоды хайлайта (главы YouTube; хуки = **Хайп**) и отдельно «На стриме» со ссылками `https://youtu.be/<id>?t=` без часов стрима. Весь текст в `title.txt` с большой буквы.

Кэш: `output/<video_id>/asr/`, `bookends.json`, `hooks.json`, `candidates.json`, `source.mp4` (240p/360p превью), `youtube_tags.txt` (теги этого стрима), `highlight/` (`youtube_id.txt` — id залитого хайлайта), `highlight/short/`. Полного `source.1080p.mp4` нет — 1080p только кусками.

## Режим mix

| | `mix` (по умолчанию) |
|---|---|
| Содержание | истории + редкие вспышки |
| Клип | одна история 1.5–5.5 мин, без склейки соседних тем; вспышка короткая |
| Обложка | SDXL-Turbo фон + лицо вебки без фона |
| Склейки | тело: scale-in 0.90→1.00 на блюр-pad + RGB-хвост без crop; хуки hard cut; audio fade 120 мс (хуки — click 20 мс, чтобы не есть слог); не xfade поверх речи |
| Рамка | intro → hooks → bridge → greeting → контент → farewell → титры чата (если есть ники); конец fade-to-black |
| Тон | андерграунд, антихайп, ирония |
| Cold open | 12–18 с вырванных фраз (funny / cringe / rage); без тишины/игры; дубли с телом ролика ок |

## Контракты

`Utterance`: `{id, start, end, text, speaker, role, events[], speech_kind}`.
`HighlightClip`: `protected` для greeting/farewell/hook; у hook ещё `flavor` = funny|cringe|rage.
`ShortPlan`: хуки холодного открытия + опциональный story-клип, title/description/cover_lines, **cta** (крючок на экране, CAPS на стыке вебки) и **cta_place** (`seam`).

Хуки ищет отдельный Gemini-вызов (`HOOK_PROMPT`): калибр энергии («я сосал», «67», «я обосрался»), не чеклист мемов. Нужно смешно/кринжово, когда это говорит этот стример. Кусок без речи стримера (тишина, игра, пение без панчлайна) отбрасывается. Хук — **одна целая реплика** из расшифровки, без hard-cut 4 с и без склейки соседних фраз.

Приветствие и прощание — **короткие bookends**: «привет/пока + ещё 1–3 фразы», потолок `GREETING_MAX_SEC` 30 с / `FAREWELL_MAX_SEC` 25 с, не больше 5 реплик. Не весь старт/конец стрима.

Запрещённые темы: локальные `skip_topics.txt` / `avoid_topics.txt` в корне (в `.gitignore`) или `output/<id>/`. Шаблоны: [`skip_topics.example.txt`](skip_topics.example.txt) — жёсткий бан (вырезаются даже изнутри клипа); [`avoid_topics.example.txt`](avoid_topics.example.txt) — лучше не вставлять отдельным хуком/вспышкой; если мельком в истории или приветствии — оставляем. Если своего файла нет, берётся example (мемкоины в avoid). Можно `--skip-topics` / `--avoid-topics`.

Теги YouTube (хайлайт и шортс — **один** список): `youtube_tags.txt` в корне (gitignore) или `output/<id>/youtube_tags.txt` только для этого стрима. Шаблон [`youtube_tags.example.txt`](youtube_tags.example.txt). Через запятую; `#` — комментарий. Ужимаются до 500 символов с конца. В UI — поле в карточке YouTube (сохранить для видео / как общие). CLI: `--yt-tags`. Если своего файла нет — example, иначе встроенный `DEFAULT_YT_TAGS`.

После последней реплики, если до следующей пауза > 0.8 с, клип тянется ещё до **7 с** (`TAIL_SILENCE_PAD`). Whisper часто ставит конец фразы рано и не записывает хвост; VAD идёт по паузе, пока есть голос, и останавливается за 0.15 с до следующей реплики, **не заезжая внутрь** текущей, если пауза короче 0.15 с.

После последней реплики, если до следующей пауза > 0.8 с, клип тянется ещё до **7 с** (`TAIL_SILENCE_PAD`). Whisper часто ставит конец фразы рано и не записывает хвост; VAD идёт по паузе, пока есть голос, и останавливается за 0.15 с до следующей реплики, **не заезжая внутрь** текущей, если пауза короче 0.15 с.

## Интро

Перед хуками — **обязательный** стинг целиком из [`assets/intro.mp3`](assets/intro.mp3) (длительность = длина mp3, без нарезки). Без этого файла сборка падает. Видеоряд: **полный** кадр стрима 1920×1080, underground-грейд, без текста. YuNet даёт bbox вебки в этих координатах (если лица нет — лёгкий центр-зум `INTRO_ZOOM` 1.15).

1. ~1 с — тихое ворчание: медленный Ken Burns с полного кадра **в** 16:9 вокруг bbox вебки.
2. ~1 с — затишье: hold крупного плана вебки.
3. удар Стива (пик громкости во второй половине трека, иначе ~2.0 с) — вебка **отдаляется** обратно в полный кадр стрима до конца mp3.

Аудио заставки без fade-in; hard cut в первый хук, **без whoosh**. Хуки между собой тоже hard cut (без punch/snap). Опционально `--intro-sound`. `render_title_card` не используется. SRT (`--subs`) сдвигается на длину интро и на `BRIDGE_SEC` после хуков.

После последнего хука, до приветствия — вставленный **bridge ~1.2 с** (между холодным открытием и greeting): scale-in + RGB последнего кадра хука (без crop) + `xfade=zoomin` в полный первый кадр greeting + crushed black + **whoosh только здесь**. Не перекрывает речь. Если хуков нет — bridge не клеится.

Отдельного аутро-клипа нет: последние ~2.6 с финального куска (`END_FADE_SEC`) плавно гаснут в чёрный вместе со звуком. Если есть ники — это конец титров; если нет — конец прощания. [`assets/credits.mp3`](assets/credits.mp3) играет только под титры ников (тихий dark-ambient pad, без kick-loop).

## Обложка

1. Кадр, где YuNet видит лицо в **углу** (центр кадра = игра, чат отсекается по коже/рёбрам).
2. rembg (U2Net) — лицо без фона.
3. Фон: `stabilityai/sdxl-turbo` img2img 4 шага; при OOM — Pillow-грейд.
4. Текст `cover_lines` — Pillow.

## API и локальные модели

- Gemini текст: `gemini-3.6-flash` → … → `gemini-2.5-flash`.
- Local: faster-whisper (полный ASR + короткие word timestamps на краях клипа), diarize, PANNs, silero-vad, rembg, SDXL-Turbo, YuNet. Монтаж: ffmpeg **h264_nvenc** или `libx264` (`--video-encoder` / UI «Видео» / `HIGHLIGHT_VIDEO_ENCODER`). Whisper — отдельно `--device cuda|cpu`.
- Groq: optional `--asr groq`.

Ключи: `GEMINI_API_KEY`, опционально `GROQ_API_KEY`.
YouTube скачивание: `YT_COOKIES` / `YT_COOKIES_FROM_BROWSER`. 1080p-куски: клиенты `web_safari` / `android_vr` (без GVS PO Token). Формат выбираем сами (высота как число — yt-dlp `height<=1080` падает, если height пришёл строкой). Предпочитаем HLS; иначе `&range=` через yt-dlp urlopen, без ffmpeg-seek по googlevideo. `mweb` не используем. Опционально `YT_PO_TOKEN`, `YT_PLAYER_CLIENTS`.

Переводы в Studio (`highlight translate` или кнопка «Упаковать» в UI): Gemini → `videos.localizations` на языки матрицы автодубляжа (~29, без `ru`). Параллельно заливает **русский** title/description из `title.txt`, **теги** (`output/<id>/youtube_tags.txt` → корневой `youtube_tags.txt` → example, ужимаются до 500 символов) и **обложку** `cover.jpg` (`thumbnails.set`). Черновик переводов пишется в `localizations.json` после каждого чанка Gemini — повторный запуск продолжает с места обрыва (`--fresh` переводит заново). OAuth Desktop: `YT_OAUTH_CLIENT` = путь к `client_secret….json` (YouTube Data API v3). Токен: `.yt_oauth_token.json`. API Key для записи не подходит. Загрузка **файла** `highlight.mp4` / `short.mp4` / `short_captions.mp4` (`videos.insert`) есть только в UI и **только после подтверждения**; CLI сам ничего не заливает.

A/B обложек (`highlight covers`): после сборки хайлайта генерирует варианты в `highlight/covers_ab/` (baseline, грейд+текст, SDXL сильнее/крупнее лицо, alt-текст, без текста) + `how_to_ab.txt` для Test & Compare в Studio. Победителя можно залить: `highlight translate VIDEO_ID --cover path\to\winner.jpg`.

Шортс: отдельные `title.txt` / `cover.jpg` в `highlight/short/`. Всегда два ролика: `short.mp4` (плашка-крючок) и `short_captions.mp4` (та же плашка + крупные слова речи). Описание короткое, без таймкодов, с `#Shorts`, без URL стрима. На кадре весь ролик — плашка-крючок на стыке вебки (чёрный полупрозрачный фон, белый CAPS; Gemini `cta`). Ссылка на полный хайлайт: `Продолжение в хайлайте стрима: https://youtu.be/<highlight_id>` (id ролика на YouTube после загрузки, не id стрима). Пишется в `highlight/youtube_id.txt` при `highlight translate HIGHLIGHT_ID --from …/highlight/title.txt` или вручную `highlight short … --highlight-id HIGHLIGHT_ID`. Translate шортса: `highlight translate SHORT_ID --from output\<id>\highlight\short\title.txt` (теги те же, что у хайлайта: `youtube_tags.txt` стрима или общие; id шортса в `youtube_id.txt` не пишется). UI: вторая кнопка «Загрузить шортс с текстом…» и `packTarget=short_captions` — тот же `title.txt` / обложка / теги.

## CLI

```
highlight URL [--duration 28] [--mode mix|hype|stories|both]
             [--asr local|groq|youtube] [--device cuda] [--whisper-model large-v3]
             [--video-encoder gpu|cpu|auto]
             [--chat-nicks path.txt] [--credits-music path.mp3]
             [--skip-topics path.txt] [--avoid-topics path.txt]
             [--intro-sound path.mp3]
             [--skip-download] [--from-cache] [--keep-plan] [--no-cover] [--no-short] [--subs]
             [-o output] [-q 240|360|720|1080]

highlight translate VIDEO_ID [--from output/<id>/highlight/title.txt]
                             [--yt-tags path.txt] [--cover path.jpg] [--no-cover]
                             [--dry-run] [--fresh] [--force-login]

highlight covers STREAM_ID|highlight_dir [-o output]

highlight short STREAM_ID|highlight_dir [--fresh] [--pick-webcam] [--highlight-id YT_ID]
             [--video-encoder gpu|cpu|auto]
             [--no-cover] [--skip-download] [-q 1080] [-o output]

highlight webcam STREAM_ID|highlight_dir [--clear]

highlight ui [--port 8765] [-o output] [--no-browser]
```

`highlight URL …` собирает хайлайт (`run`) и сразу шортс (оба mp4). `translate` заливает RU упаковку + локали + обложку. `covers` — варианты обложек для A/B. `short` — создать шортс из готового хайлайта или пересобрать из `short/` (`short.mp4` + `short_captions.mp4`). `webcam` — вручную обвести вебку на кадре. `ui` — локальный браузерный интерфейс (только `127.0.0.1`): те же операции кнопками, живой лог, загрузка mp4 на канал **только после подтверждения**. CLI не убирается.

## Ограничения

Локальный UI, не публичный сервис. 10-часовой ASR на GPU долгий — кэш чанков обязателен. Первый SDXL-Turbo / rembg / YuNet качает модели. Монтаж без NVENC или с `--video-encoder cpu` / UI «CPU» идёт через `libx264`. Скачивание с YouTube может нарушать ToS.
