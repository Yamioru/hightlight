# Shorts

Вертикальные ролики 1080×1920 из уже выбранных историй хайлайта (или из кандидатов всего стрима). Код: [`shorts.py`](../src/highlight/shorts.py), [`selector.py`](../src/highlight/selector.py), [`short_captions.py`](../src/highlight/short_captions.py), [`cover.py`](../src/highlight/cover.py).

## Два входа

**Из хайлайта** (`highlight short STREAM_ID`): нужен `highlight.json`. Gemini берёт story-клипы готового монтажа.

**UI «Собрать выбранные в 1080p»**: чертёж из `shorts_draft/<rank>/short.json` (те же таймкоды, что у 240p). Gemini и Whisper нарезку не трогают. Нужны черновик, вебка и низ. `highlight.json` не обязателен.

**Shortlist по стриму** (`POST /api/jobs/shortlist`): highlight.json и 240p-превью **не нужны**. Берутся ASR + `candidates.json` всего стрима (при необходимости map заново). Пишет `highlight/short_candidates.json` — TOP-10 непересекающихся моментов. 240p-пайплайн хайлайта тоже вызывает подбор, но 1080p-шортсы не собирает.

Первые **10 минут стрима** в шортсы не идут (`SHORT_SKIP_START_SEC`) — часто вступление без вебки.

## Сколько роликов

Gemini сам решает: минимум 1, максимум 4, лучше 3 (`SHORT_COUNT_*`). Слабыми до 3 не дотягивает.

| Rank | Папка | Состав |
| --- | --- | --- |
| 1 | `highlight/short/` | холодные хуки + одна story |
| 2–4 | `highlight/shorts/N/` | только story |

Индекс: `highlight/shorts.json`.

`--fresh` заново спрашивает Gemini. Готовые папки сами не пересобираются, пока не попросите.

Драфты 240p всех TOP-10: `highlight/shorts_draft/N/` (кнопка «драфт» / `POST /api/jobs/short-draft`) — низкое качество, авто вебка + game crop, чтобы выбрать моменты.

## Лимиты ролика

- Максимум **59 с** (`SHORT_MAX_SEC`).
- Story не короче **8 с**.
- Внутри шортса дырка **> 3.5 с** (`SHORT_INTERNAL_SILENCE_SEC`) режет кусок. Короткий заход до паузы (чужая фраза на 1–6 с) отбрасывается, ролик начинается с темы. У хайлайта порог другой: 8 с (кола).
- Rank 1: хуки занимают часть, на story остаётся остаток.
- Rank 2–4: без хуков, story до 59 с.
- Мысль закончена (целые utterance id), окна не пересекаются.
- Не брать funny/rage как основу шортса — вспышки уже в холодном старте rank 1.

После механической обрезки Whisper читает вырезку и сверяет её с полем `script` (связный пересказ выбранных реплик). Край двигается по cue, до 3 кругов. Совсем чужая история отбрасывается. Старые драфты без `script_verify` в `edge_debug` пересобираются.

## Вёрстка 9:16

Кадр 1080×1920:

- **Верх** (~42% высоты, зажим 30–45%) — вебка.
- **Шов** — CTA-плашка (`cta_place: seam`), целиком ниже вебки.
- **Низ** — игра.

Вебка в UI **обязательна вручную** (`webcam_box.json`, нормализованные 0…1). Автопоиск есть как fallback в CLI, в UI сервер требует ручную область перед 1080p.

Нижняя панель: у каждого кандидата свой `game_crop_norm` `[left, top, right, bottom]`. В UI кнопка «Выбрать низ»: рамка **фиксированного** аспекта нижней панели, её только двигают, размер не меняют. Без сохранённого crop — `_game_crop` автоматически.

## CTA

Поле `cta` в `short.json` / плане.

- 4–7 слов, **до 36 символов** с пробелами (`SHORT_CTA_MAX_CHARS` / `SHORT_CTA_MAX_WORDS`).
- Завязка именно **этого** момента, не канал.
- Запрещены призывы зрителю: заходи, приходи, смотри, досмотри, переходи, подпишись, жми; приглашение на стрим; «больше историй на канале».
- Рекламные и слишком длинные строки `fit_short_cta` сжимает или подменяет title момента (`_resolve_hook_text`).

Плашка полупрозрачная, текст по вертикали центрируется по glyph bbox, равные отступы сверху и снизу.

Промпты CTA нарочно не раздувают: менять длину/тон без запроса не нужно.

## Субтитры

Каждый собранный шортс даёт два файла:

- `short.mp4` — картинка + звук, без жжёных слов;
- `short_captions.mp4` — те же кадры + крупные ASS-слова речи (не авто-CC YouTube).

В пакете загрузки по умолчанию берут `short_captions.mp4`, если файл есть.

## Тексты

`title.txt`: заголовок ≤100 символов, описание 2–4 предложения, хештеги `#Shorts`, **без** URL исходного стрима.

После загрузки хайлайта в описание всех шортсов подставляется:

`Продолжение в хайлайте стрима: https://youtu.be/<HIGHLIGHT_ID>`

Id пишется в `highlight/youtube_id.txt` командой `translate` / упаковкой. Если шортс собираете позже: `highlight short STREAM_ID --highlight-id YT_ID --skip-download`.

Теги шортса на загрузке — тот же файл, что у хайлайта (`youtube_tags.txt`). Gemini их не пишет. См. [youtube.md](youtube.md).

## Обложка шортса

9:16, те же `cover_lines`, лицо вебки + игра. `--no-cover` пропускает.

## Команды

```powershell
highlight short STREAM_ID
highlight short output\STREAM_ID\highlight --fresh
highlight short STREAM_ID --pick-webcam
highlight webcam STREAM_ID
highlight webcam STREAM_ID --clear
highlight translate SHORT_ID --from output\STREAM_ID\highlight\short\title.txt
highlight translate SHORT_ID --from output\STREAM_ID\highlight\shorts\2\title.txt
```

CLI `short` требует уже существующий `highlight.json`. Shortlist без хайлайта — только UI.
