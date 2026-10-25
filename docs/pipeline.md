# Пайплайн хайлайта

Оркестратор: [`src/highlight/pipeline.py`](../src/highlight/pipeline.py) `run_pipeline`. Точка входа CLI: `highlight URL` → команда `run`. UI: `POST /api/jobs/run`.

Режимы (`--mode`): `mix` (по умолчанию), `hype`, `stories`, `both` (hype и stories двумя папками). Ниже — путь `mix`.

## 1. Метаданные

`extract_meta` ([youtube.py](../src/highlight/youtube.py)) через yt-dlp: id, title, duration, uploader, url.

Категория YouTube из `categories` yt-dlp (`Gaming` → `20`, `Entertainment` → `24`, иначе снова `20`).

Игра: если в `meta.json` ещё нет ключа `game`, один вызов Gemini (`detect_stream_game`) по названию, тегам источника и описанию. Just Chatting / нет игры → пустые строки. Результат пишется в `output/<id>/meta.json`: `category_id`, `category_name`, `game`, `game_en`. Повторный прогон не спрашивает Gemini снова, даже если игра пустая.

Папка работы: `output/<youtube_id>/`.

## 2. Расшифровка

По умолчанию `--asr local`: аудио → `cache/audio.wav` → faster-whisper `large-v3` на CUDA чанками по 10 мин с overlap 2 с. Диаризация + PANNs (смех, крик, аплодисменты) → `events[]`.

Кэш: `output/<id>/asr/` (чанки), `utterances.json`, при local ещё `utterances_local.json`. Есть ещё `cues.json` — более мелкие куски Whisper, нужны для cue-trim. Если cues крупные (кирпичи GigaAM ~20 с), `split_long_fragments` режет их на псевдо-куски по предложениям с интерполяцией таймкодов по длине текста — cue-trim тогда работает на границах предложений.

Fallback:

- `--asr groq` — Whisper на Groq, чанки ≤24 МБ / 10 мин.
- `--asr youtube` — русские субтитры ролика (ручные, иначе авто).

`--from-cache` не гоняет ASR, если `utterances.json` уже есть.

Затем `tag_speech_kinds` ([transcript.py](../src/highlight/transcript.py)):

| speech_kind | Смысл | В истории стримера |
| --- | --- | --- |
| `original` | свои слова | да |
| `chat_read` | читает чат | нет (как сюжет) |
| `chat_reply` | отвечает чату | вспышка ок |
| `game_vo` | игра / NPC / чужой VO | никогда |

Ники чата: `chat_nicks.txt` в корне или `output/<id>/` (`--chat-nicks`).

## 3. Запреты тем

[`topics.py`](../src/highlight/topics.py):

- `skip_topics.txt` — жёсткий бан, вырезается даже из середины клипа.
- `avoid_topics.txt` — лучше не брать отдельным хуком/вспышкой; мельком в истории оставляем.
- `hook_examples.txt` — не запрет, а ориентир: реальные фразы стримера для холодного открытия (см. шаг 6).

Ищутся в `output/<id>/`, затем корень репо, затем `*.example.txt`. Свои файлы в gitignore; CLI: `--skip-topics`, `--avoid-topics`, `--hook-examples`.

## 4. Bookends: приветствие и прощание

Gemini `find_bookends` смотрит первые ~20 мин и последние ~25 мин. Потолок: greeting 30 с, farewell 25 с, не больше 5 реплик. Snap к целым фразам (`snap_bookend`). Кэш: `bookends.json`.

`--from-cache` с готовым `bookends.json` не переспрашивает Gemini. `--keep-plan` bookends не трогает (берёт клипы из `highlight.json`).

Запрещённые темы вырезаются `carve_clip`.

## 5. Кандидаты (Gemini map)

Стрим режется на окна **20 мин** с overlap **60 с**. Окна независимы: map шлёт их пачками (`GEMINI_MAP_CONCURRENCY`, по умолчанию 9, под бесплатный ~10 RPM). На каждое окно — JSON кандидатов: истории и вспышки. Merge в `candidates.json`.

`--from-cache` переиспользует файл.

## 6. Холодное открытие (hooks)

Отдельный Gemini (`HOOK_PROMPT`): 12–18 с вырванных фраз. Каждый кусок ASR может быть ~20 с — модель выбирает короткий `quote` внутри кирпича (куски a/b/c), монтаж режет только эту фразу. Смех/ор в events — бонус к тексту, не отдельный хук. Кэш: `hooks.json`.

**Калибр энергии.** Промпту нужен ориентир, как «звучит» смешно и кринжово именно у этого стримера. Он берётся из `hook_examples.txt` (`topics.hook_examples_block`): до 12 коротких реальных фраз стримера, по одной на строку — модель ищет похожие по тону и берёт их в приоритете. Без файла промпт описывает тон словами (стыдное признание, выкрик без смысла, самоирония, тильт) и работает для любого канала. В репозитории лежит только шаблон `hook_examples.example.txt`; сами фразы — личная настройка в gitignore.

## 7. Reduce: выбор клипов и длины

`reduce_highlight` получает кандидатов и просит JSON: title, description, **tags** (темы этого хайлайта), `chosen_duration_min`, clips.

В промпт цель **~25 минут** готового ролика (пол 20, потолок 30). Запас «на trim» больше не закладываем — иначе при плотной речи выходит 30–32 мин.

Диапазон: `MIN_DURATION_MIN=20`, `PREFERRED=25`, `MAX=30`. Из бюджета вычитаются greeting, farewell, hooks, intro, bridge, титры. После snap/trim, если всё ещё длиннее цели, слабые клипы выкидываются.

После ответа:

1. `resolve_story_windows` — разнять склеенные сюжеты.
2. `snap_clips` — целые реплики, cap истории 5.5 мин, extend ≤75 с.
3. `fill_from_candidates` — добор, если середина коротковата **до trim**.
4. `mix`: вспышки не больше ~28% середины (`cap_hype_share`).
5. skip/avoid на середине.
6. `assemble_bookends`: hooks + greeting + middle + farewell.

После trim+split, если сумма клипов **< 20 мин**, второй `fill_from_candidates(..., by_time=True)`: неиспользованные истории по времени стрима, без cue-trim. `--keep-plan` этот добор не трогает.

## 8. Края и тишина

Порядок в `run_pipeline` (не `--keep-plan`):

1. Silero VAD — только **сдвинуть start раньше / end позже**.
2. `trim_highlight_clips` — Gemini по cues срезает чужую тему с краёв.
3. Word-snap — не резать слово.
4. `clamp_fades_to_speech`.
5. `split_clips_on_local_speech` — Silero VAD режет дырки **> 8 с** без слов и без вокала; стык в паузе (+0.35 с slack, 1.2 с pad).
6. снова word-snap и `clamp_fades_to_speech`.
7. если < 20 мин — добор по времени стрима, word-snap, мягкий split.
8. `drop_empty_hooks`.
9. `enforce_non_hook_disjoint` — greeting/story/hype/farewell не пересекаются по времени стрима. Hook может дублировать тело.
10. `verify_highlight_clips` — Whisper вырезки, сверка со `script`, сдвиг края по cue (до 3 кругов). Greeting/hook/farewell не трогаем.
11. снова `enforce_non_hook_disjoint`; если сумма > потолка — `fit_clip_budget`.

`--keep-plan`: сборка из готового `highlight.json` **ровно по его таймкодам** — без Gemini, VAD, word-snap, проверки `script` и без повторного подтягивания краёв. 1080p режется так же, как 240p-превью.

Подробности: [cuts.md](cuts.md).

## 9. Текст ролика

`apply_real_chapters` считает таймкоды **по склейке** (intro + хуки + bridge), не по оценкам Gemini. Два блока в `title.txt` / `chapters.txt`:

- главы хайлайта (хуки = «Хайп»); подряд идущие одинаковые названия (куски одной темы после разреза тишины) схлопываются в одну главу и одну ссылку на стрим;
- «На стриме» — ссылки `https://youtu.be/<id>?t=` без часов стрима.

Текст с большой буквы. После абзаца Gemini — строка даты стрима (`Стрим от 28 августа 2026`, из `upload_date` в `meta.json`, день по Москве).

## 10. Скачивание кусков и склейка

`--skip-download` останавливается на `highlight.json` + `title.txt`.

Иначе `prepare_clips` ([editor.py](../src/highlight/editor.py) / [youtube.py](../src/highlight/youtube.py)):

- `-q 240`: превью, можно целиком `source.mp4` ≤360p; 144p не считается кэшем.
- `-q 1080`: **только фрагменты** хайлайта. HLS предпочтителен; иначе DASH `&range=` в query (не HTTP Range — ffmpeg-seek по googlevideo даёт 403).

Нарезка: `-ss` **до** `-i` + transcode. Не `-c copy`. Клипы: `media_highlight_240p/` или `media_highlight_1080p/`. Перерезаются, если длительность уехала >80 мс или сменилось `-q`.

`assemble`: intro → hooks (hard cut) → bridge ~1.2 с → greeting → тело (scale-in) → farewell → титры ников → fade-to-black ~2.6 с. Кодек: NVENC или libx264.

Выход: `highlight/highlight.mp4` и копия `highlight.240p.mp4` / `highlight.1080p.mp4`.

## 11. Обложка

Только если качество >240 и нет `--no-cover`. Кадр → underground-грейд → Pillow-текст в стиле E (`mode=hype`, строки CAPS из `cover_lines`). Без rembg/SDXL. A/B варианты: `highlight covers` → `covers_ab/`.

## 12. Шортсы

На `-q 240` пайплайн вызывает `generate_short_candidates` (TOP-10), но **не** собирает 1080p-шортсы. Сборка вертикали — отдельная кнопка/команда. См. [shorts.md](shorts.md).

`--no-short` пропускает этот шаг.

## Intro

Обязателен [`assets/intro.mp3`](../assets/intro.mp3) (или `--intro-sound`). Длина стинга = длина mp3. Без файла сборка падает.

Видеоряд 1920×1080, underground-грейд, без текста. YuNet bbox вебки:

1. ~1 с — Ken Burns с полного кадра в 16:9 вокруг вебки.
2. ~1 с — hold крупного плана.
3. удар (пик громкости, иначе ~2.0 с) — отъезд обратно в полный кадр.

Аудио без fade-in; hard cut в первый хук. Whoosh только на bridge после хуков.

## `--from-cache` и `--keep-plan`

| Флаг | ASR | Gemini plan | Snap/VAD/trim | Видео |
| --- | --- | --- | --- | --- |
| нет | заново при отсутствии кэша | заново | заново | заново |
| `--from-cache` | кэш | bookends/hooks/candidates/title из файлов, если есть | **пересчёт** | заново |
| `--keep-plan` (включает from-cache) | кэш | клипы как в `highlight.json` | нет, таймкоды 1-в-1 | пересборка |

Типично: сначала `-q 240`, потом `--keep-plan -q 1080`.

## Устойчивость (ночной прогон)

Временные сбои (сеть, YouTube 429/5xx, ffmpeg/NVENC flake) и «подозрительные» логические ошибки (пустой ответ Gemini → «нет моментов», «Gemini не ответил», пустая расшифровка) **не роняют джоб сразу**:

1. Короткий `retry_call` внутри операции.
2. Длинный cooldown (1–15 мин) и авто-повтор джоба с `--from-cache` (до 5 раз); при необходимости сбрасываются только `candidates.json` / `hooks.json`, ASR/wav сохраняются.
3. Hard-fatal без повтора: отмена пользователем, нет входного файла/URL, OAuth `invalid_grant`.

После успешной заливки переводы/обложка/плейлист — soft-fail (ролик уже на канале). Пустой хайлайт за успех не выдаём.

## Режимы

| | mix | hype | stories |
| --- | --- | --- | --- |
| Содержание | истории + ≤25–28% вспышек | тильт, ржака, клатч | монологи |
| Тон title | lowercase, ирония | CAPS-кликбейт | спокойный |

Папка выхода: `highlight/` для mix, `hype/` / `stories/` для остальных.
