# Архитектура Highlight CLI

> Актуальный контракт хронометража: ручного `--duration` нет. Gemini выбирает `target_duration_min` готового видео в диапазоне **20–30 минут** с мягкой целью **25 минут**; при нехватке сильных моментов допускается результат 20–24 минуты. Из бюджета клипов заранее вычитаются intro, bridge и титры.

CLI на Python 3.10+: из ссылки на YouTube-стрим собирает **один** хайлайт (**24–31 минут**, цель 28) — несколько отдельных историй стримера плюс самые яркие вспышки (ор, ржака, тильт). Не два куска по 8–10 минут. Рамка ролика: **заставка → холодное открытие → bridge → приветствие → контент → прощание → титры чата (если есть ники)**; последние ~2.6 с уходят в чёрный. Расшифровка по умолчанию **локальная на GPU**; монтаж кодирует **NVENC** (`h264_nvenc`), если ffmpeg и драйвер это умеют, иначе `libx264` на CPU. Видео скачивается только выбранными кусками.

## Слои

```
cli.py            — Typer (run / translate / covers / short / webcam / ui)
pipeline.py       — оркестрация шагов и кэш
    youtube.py        — yt-dlp: метаданные, субтитры, секции видео, аудио
    asr_local.py      — faster-whisper + diarize + PANNs
    transcript.py     — VTT/json3, реплики, Groq Whisper, роли, speech_kind
    selector.py       — Gemini map/reduce + find_bookends + find_hooks + TOP-10 short candidates
    topics.py         — skip_topics.txt / avoid_topics.txt (локальные, в gitignore); дефолты в *.example.txt
    snap.py           — snap к полным репликам, не склеивать сюжеты, cap истории, добор из candidates, budget
    vad_snap.py       — Silero VAD только наружу (не резать внутрь реплики)
    word_snap.py      — Whisper word timestamps на краях клипа (не резать слово)
    splash.py         — локальная обложка: SDXL-Turbo фон + rembg-лицо; intro still полный кадр + YuNet-bbox вебки
    cover.py          — кадр, underground-грейд fallback, текст на обложке (16:9 и 9:16)
    editor.py         — нарезка, заставка (full-frame→вебка), hard-cut хуки, whoosh-bridge, scale-in тела, fade-to-black в конце
    shorts.py         — short_candidates.json; ручной выбор → вертикальные Short 1080×1920
    short_captions.py — второй файл шортса: крупные слова речи (ASS) поверх short.mp4
    webcam_pick.py    — ручное выделение вебки (CLI tk / UI canvas) → webcam_box.json
    credits.py        — титры ников чата + CC0 музыка
    srtutil.py        — SRT готового ролика (сдвиг на интро и bridge)
    chapters.py       — таймкоды хайлайта + ссылки на момент в исходном стриме
    yt_localize.py    — Gemini-перевод + YouTube: RU title/description/tags, localizations, thumbnail
    yt_upload.py      — videos.insert, канал/uploads, publishAt; хайлайт → playlistItems.insert в «Хайлайты»
    yt_schedule.py    — слоты МСК (хайлайт 16:15, шортсы 16:15/18:00/20:00/+1д 14:00), youtube_schedule.json
    ui/               — локальный FastAPI на 127.0.0.1: очередь GPU-задач, статика, кодек монтажа, теги YouTube
Запустить Highlight.bat — Windows launcher: `py -3`, health-check, ожидание готовности и открытие UI
    covers_ab.py      — варианты обложек для A/B в Studio (`highlight covers`)
    models.py         — контракты данных (HighlightMeta, ShortPlan, …)
    config.py         — ключи, лимиты, youtube_tags.txt / DEFAULT_YT_TAGS, SHORT_MAX_SEC, константы ASR/bookends/VAD/intro
```
## Пайплайн

1. Метаданные ролика (`VideoMeta`).
2. ASR (default `local`): faster-whisper + diarize + PANNs → `Utterance`.
3. `speech_kind`: `original | chat_read | chat_reply | game_vo`.
4. Fallback: `--asr groq` или `--asr youtube`.
5. Gemini `find_bookends` + отдельный `find_hooks` (cold open) + map/reduce `mix`. Reduce получает диапазон **20–30 мин** и мягкую цель **25 мин**, учитывает hooks/greeting/farewell плюс служебные части и возвращает `chosen_duration_min` вместе с сильными историями. Snap использует выбранную Gemini цель; при бедном материале результат может быть 20–24 минуты.
6. Snap к **целым** репликам (начало и конец мысли). Silero VAD на краях может только **сдвинуть start раньше / end позже**, никогда внутрь реплики Whisper: зазор 0.15 с до следующей реплики ставится только если пауза длиннее, иначе клип держит `ceil_end`. **История = одна тема.** `merge_neighbors` не склеивает `story` с соседями. Окно кандидата дотягивается максимум на `STORY_EXTEND_SEC` 75 с; потолок сюжета `STORY_CLIP_MAX_SEC` 5.5 мин. Раздутый кэш-клип, который накрыл несколько кандидатов, `resolve_story_windows` режет обратно на исходные окна. Если середина короче 24 мин — `fill_from_candidates` добирает непересекающиеся сюжеты из `candidates.json`. Бюджет не выкидывает клип, если из-за этого ролик станет короче минимума. У **историй**: после последней реплики `SPEECH_END_PAD` 0.55 с; если пауза > 0.8 с — ещё до **7 с** (`TAIL_SILENCE_PAD`), VAD дотягивает хвост. **Хук = одна реплика ASR** (текст панчлайна / окно Gemini): `[u.start − PAD_BEFORE, u.end + PAD_AFTER]`. Соседей не клеим, `end = start + 4` запрещён — одна фраза может быть 4–6 с. Реплика, которая **стартует ровно в момент конца** панчлайна, считается следующей (Whisper часто так режет); в неё не заезжаем дальше `HOOK_SYLLABLE_BLEED` 0.12 с. VAD/word_snap двигают края хука **только в зазоре** `(prev.end, next.start)`. Greeting/farewell без 7-секундного хвоста. После VAD/word snap `enforce_non_hook_disjoint` запрещает любое пересечение greeting/story/hype/farewell по исходному времени: менее приоритетный клип обрезается по границам целых реплик либо удаляется. Только `hook` может повторять основную часть или другой hook; правило применяется и к `--keep-plan`. CLI печатает шаги склейки. Нарезка: `-ss` **до** `-i` + transcode. **Не** `-c copy`. Хуки без 120 мс audio fade (только click 20 мс). Таймкоды в описании считает монтаж по реальной склейке (интро + хуки + bridge), не Gemini.
7. Скачать секции, склейка: **intro → hooks (10–20 с) → bridge → greeting (~30 с) → контент → farewell (~25 с)**; в конце титры чата, если есть ники. Последние ~2.6 с ролика fade-to-black. Без title-card. `-q 240` — превью 426×240 без генерации обложек SDXL/rembg; полный preview-кэш хранится как `source.mp4`. Кэш принимается только при достаточных высоте и длительности: 144p удаляется, а если точного 240p нет, скачивается ближайший формат не ниже 216p (обычно 360p) и масштабируется в 240p. `-q 1080` — финал 1920×1080: **только куски хайлайта**. Сначала HLS (ffmpeg `-ss` по плейлисту — только нужные сегменты). Если HLS нет или мало высоты — progressive DASH: байтовый `&range=` в query googlevideo (не HTTP `Range`: ffmpeg `-ss` по videoplayback даёт 403). `--keep-plan` не пересчитывает snap/VAD, но валидирует непересечение и пересобирает видео. Клипы: `media_*_240p` / `media_*_1080p`; если прошлые 1080p-клипы были из низкого исходника — перекачиваются. Копии `highlight.240p.mp4` и `highlight.1080p.mp4`. Кодирование H.264: по умолчанию **NVENC** (`h264_nvenc`), иначе `libx264`. Переключатель: UI «Видео GPU/CPU» (шапка), CLI `--video-encoder gpu|cpu|auto`, env `HIGHLIGHT_VIDEO_ENCODER`. Фильтры (scale-in, blur, xfade, 9:16) на CPU — полного CUDA-пайплайна под этот граф нет.
8. Обложка: YuNet-лицо в углу (не чат) → rembg без фона; фон — локальный SDXL-Turbo img2img; текст Pillow.
9. Шортсы (если не `--no-short`): отдельный `/api/jobs/shortlist` принимает выбранный project либо новую YouTube-ссылку, получает/переиспользует ASR и `candidates.json` всего стрима и сохраняет **TOP-10** непересекающихся моментов в `highlight/short_candidates.json`; highlight.json и preview-видео для этого не нужны. 240p-пайплайн тоже запускает подбор автоматически, но видео шортсов не строит. Project API отдаёт title/CTA/reason/таймкод, UI показывает галочки и ссылку на исходный стрим. Для ручной вебки shortlist скачивает короткий 360p sample, если других клипов ещё нет. У каждого кандидата есть `game_crop_norm`: endpoint кадра возвращает фиксированную рамку с аспектом нижней панели, UI позволяет только перетаскивать её, а endpoint crop сохраняет координаты в `short_candidates.json`. При монтаже `_vertical_filter` использует этот crop только для нижней игровой части; без него работает `_game_crop`. Пользователь сохраняет общий `webcam_box.json` и отправляет выбранные rank в `/api/jobs/short`; сервер требует ручную вебку и принудительно собирает только 1080×1920.

`--from-cache` не трогает ASR/candidates/`hooks.json`; **по умолчанию** пересчитывает snap+VAD+word_snap (в том числе разбор склеенных сюжетов и добор из кандидатов до 24–31 мин) и сбрасывает `splash/`. `--keep-plan` (включает `--from-cache`) оставляет клипы как в `highlight.json` и только пересобирает видео — так из 240p-превью делают 1080p, **скачивая только куски хайлайта**. Тонкий план из двух кусков `--keep-plan` не починит. Клипы перерезаются, если длительность не совпала (±80 мс), сменилось качество, или 1080p-папка собрана из низкого `source.mp4`. Края пишутся в `highlight/edges.json`. Описание и `chapters.txt` — два блока: таймкоды хайлайта (главы YouTube; хуки = **Хайп**) и отдельно «На стриме» со ссылками `https://youtu.be/<id>?t=` без часов стрима. Весь текст в `title.txt` с большой буквы.

Кэш: `output/<video_id>/asr/`, `bookends.json`, `hooks.json`, `candidates.json`, `source.mp4` (240p/360p превью), `youtube_tags.txt`, `highlight/short_candidates.json`, `highlight/` (`youtube_id.txt`, `shorts.json` — индекс выбранных шортсов), `highlight/short/`, `highlight/shorts/N/`. Ledger слотов: `youtube_schedule.json` в корне репо (gitignore) и копия в `output/<id>/`. Полного `source.1080p.mp4` нет — 1080p только кусками.

UI-задачи выполняются одним `JobRunner` и сохраняются в `output/.ui_jobs.json` вместе с параметрами запуска и хвостом лога. При старте сервера сохранённые `queued/running` становятся `interrupted`; браузер через `GET /api/jobs` восстанавливает задачу и SSE. `POST /api/jobs/{id}/cancel` выставляет кооперативный флаг: yt-dlp проверяет его progress hook, `run_cmd` завершает активный ffmpeg, а Python/GPU-этап останавливается на следующей безопасной границе. `POST /api/jobs/{id}/force-cancel` синхронно фиксирует `cancelled`, запускает detached helper, завершает весь процесс через `os._exit` и через ~1 с поднимает тот же UI на том же port/output; браузер ждёт `/api/health` и восстанавливает историю. Это жёсткая граница для неразрывных GPU/C-вызовов. `POST /api/jobs/{id}/resume` повторяет сохранённый `run` с `from_cache=true`; `keep_plan` остаётся независимым режимом неизменной нарезки.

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
`HighlightMeta.target_duration_min`: выбранная Gemini цель готового хайлайта, 20–30 мин (предпочтительно 25); хранится в `highlight.json` для повторной сборки из кэша.
`ShortPlan`: rank, **include_hooks**, хуки / story, title/description/cover_lines, **cta**, **cta_place** и индивидуальный `game_crop_norm` для нижней панели. CTA — интригующая завязка/вопрос именно к этому моменту, без обращённых к зрителю призывов «заходи/смотри/переходи», приглашений на стрим или канал, подписки и ссылок; старые рекламные CTA фильтруются при сборке. В `seam` плашка целиком ниже вебки, а отступы считаются от фактического glyph bbox.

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
YouTube скачивание: `YT_COOKIES` / `YT_COOKIES_FROM_BROWSER`. Клиенты по умолчанию `web_embedded` + `android` (`web_safari` HLS и `android_vr` сейчас дают HTTP 403). Формат выбираем сами (высота как число — yt-dlp `height<=1080` падает, если height пришёл строкой). Предпочитаем HLS; иначе `&range=` через yt-dlp urlopen, без ffmpeg-seek по googlevideo. `mweb` не используем. Опционально `YT_PO_TOKEN`, `YT_PLAYER_CLIENTS`.

Переводы в Studio (`highlight translate` или кнопка «Упаковать» в UI): Gemini → `videos.localizations` на языки матрицы автодубляжа (~29, без `ru`). Параллельно заливает **русский** title/description из `title.txt`, **теги** (`output/<id>/youtube_tags.txt` → корневой `youtube_tags.txt` → example, ужимаются до 500 символов) и **обложку** `cover.jpg` (`thumbnails.set`). Хайлайт после загрузки или упаковки существующего ролика идемпотентно добавляется через `playlistItems.insert` в плейлист: сначала точное `Хайлайты`/`Highlights`, затем название с `хайлайт`, затем единственный пользовательский плейлист; шортсы не добавляются. Черновик переводов пишется в `localizations.json` после каждого чанка Gemini — повторный запуск продолжает с места обрыва (`--fresh` переводит заново). OAuth Desktop: `YT_OAUTH_CLIENT` = путь к `client_secret….json` (YouTube Data API v3). Токен: `.yt_oauth_token.json`. API Key для записи не подходит. Загрузка **файла** (`videos.insert`) есть только в UI и **только после подтверждения**. Кнопка хайлайта — пакет: хайлайт + все шортсы с `privacyStatus=private` и `publishAt` (МСК: хайлайт и шортс 1 в 16:15 следующего свободного дня, шортс 2 в 18:00, 3 в 20:00, 4 на следующий день в 14:00). В слот ролики становятся **public**. Ledger `youtube_schedule.json` в корне (gitignore): один хайлайт на календарный день; повтор того же stream_id не сжигает новый день. Одиночные кнопки шортса — сразу unlisted, без сетки.

A/B обложек (`highlight covers`): после сборки хайлайта генерирует варианты в `highlight/covers_ab/` (baseline, грейд+текст, SDXL сильнее/крупнее лицо, alt-текст, без текста) + `how_to_ab.txt` для Test & Compare в Studio. Победителя можно залить: `highlight translate VIDEO_ID --cover path\to\winner.jpg`.

Шортс: Gemini выбирает 1–4 супер-ролика (лучше 3). Rank 1 (хуки + story) в `highlight/short/`; 2–4 только story в `highlight/shorts/N/`. В каждой папке `short.mp4` + `short_captions.mp4` + `title.txt` + `cover.jpg`. Описание короткое, с `#Shorts`, без URL стрима; ссылка на залитый хайлайт во всех title. UI «Загрузить хайлайт» планирует пакет по сетке МСК; файл каждого шортса выбираешь в диалоге. Одиночные кнопки шортса — ручная заливка без сетки.

## CLI

```
highlight URL [--mode mix|hype|stories|both]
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

`highlight URL …` собирает хайлайт (`run`) и сразу 1–4 шортса. `translate` заливает RU упаковку + локали + обложку. `covers` — варианты обложек для A/B. `short` — пересобрать набор шортсов из готового хайлайта. `webcam` — вручную обвести вебку на кадре. `ui` — локальный браузерный интерфейс (только `127.0.0.1`): те же операции кнопками, живой лог; кнопка хайлайта ставит хайлайт и шортсы в расписание МСК **только после подтверждения**. CLI не убирается.

## Ограничения

Локальный UI, не публичный сервис. 10-часовой ASR на GPU долгий — кэш чанков обязателен. Первый SDXL-Turbo / rembg / YuNet качает модели. Монтаж без NVENC или с `--video-encoder cpu` / UI «CPU» идёт через `libx264`. Скачивание с YouTube может нарушать ToS.
