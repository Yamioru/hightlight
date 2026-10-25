# YouTube: теги, игра, загрузка, переводы

Загрузка файла (`videos.insert`) есть **только в UI** и только после подтверждения. CLI `highlight translate` упаковывает уже залитый ролик (title, tags, обложка, 15 локалей).

## OAuth

Нужен **Desktop OAuth client JSON**, не API Key.

1. Google Cloud Console → включить **YouTube Data API v3**.
2. OAuth consent (External) → вы тестовый пользователь.
3. Credentials → OAuth client ID → Desktop → скачать JSON.
4. В `.env`: `YT_OAUTH_CLIENT=C:\path\client_secret_….json`
5. Первый запуск откроет браузер (аккаунт **владельца канала**). Токен: `.yt_oauth_token.json` (или `YT_OAUTH_TOKEN`).
6. Скоуп: `youtube.force-ssl`. Analytics-скоуп не добавляли — иначе пришлось бы логиниться заново.

## Категория и игра

При скачивании метаданных стрима:

- `category_id` копируется с источника (`Gaming` = `20` и т.д.). Fallback — Gaming.
- Gemini извлекает `game` / `game_en` в `meta.json`.

На `videos.insert` уходит этот `categoryId` и для хайлайта, и для шортсов.

Поле Studio **«Game title» через Data API выставить нельзя**. Игра ставится первыми тегами (и часто в title). YouTube нередко сам привязывает игру.

## Теги

Лимит API: **500 символов** суммарно (длины тегов + запятые).

На загрузку идут **только** теги из файла (потом обрезка с конца до 500). Gemini теги не генерирует.

Источники по приоритету:

1. `output/<id>/youtube_tags.txt` — только этот стрим
2. `youtube_tags.txt` в корне (gitignore)
3. `youtube_tags.example.txt`
4. встроенный `DEFAULT_YT_TAGS`

Формат: через запятую, `#` — комментарий. UI: поле в карточке YouTube (сохранить для видео / как общие). CLI: `--yt-tags`.

Встроенный `DEFAULT_YT_TAGS` — нейтральный набор («стрим», «хайлайты», «highlights», …). Ник стримера, название канала и жанровые теги задаются в `youtube_tags.txt` — так один и тот же код подходит любому каналу.

## Загрузка пакета (UI «Загрузить хайлайт»)

`upload_and_package` + `run_upload_bundle`:

- privacy `private` + `publishAt`;
- в слот ролики становятся **public**;
- хайлайт идёт в плейлист **«Хайлайты»** (точное имя / Highlights / название с «хайлайт» / единственный плейлист канала). Шортсы туда не кладутся. Повтор того же video id не дублирует item.

Сетка МСК ([yt_schedule.py](../src/highlight/yt_schedule.py)):

| Ролик | Время |
| --- | --- |
| хайлайт | 16:15 базового дня |
| шортс 1 (с хуками) | 16:15 |
| шортс 2 | 18:00 |
| шортс 3 | 20:00 |
| шортс 4 | 14:00 следующего дня |

Базовый день = следующий свободный после последней **запланированной** даты. Один хайлайт на календарный день. Повтор того же `stream_id` не сжигает новый день.

Ledger: `youtube_schedule.json` в корне (gitignore) и копия в `output/<id>/`.

В диалоге — таблица слотов и селект файла шортса (`short_captions.mp4` по умолчанию).

Одиночные кнопки шортса в UI — сразу **unlisted**, без сетки (отладка).

5 роликов за клик едят квоту `videos.insert`; лимит API не обходится.

## Упаковка / translate

После `videos.insert` (или для уже залитого id):

```powershell
highlight translate VIDEO_ID --from output\STREAM_ID\highlight\title.txt
highlight translate VIDEO_ID --dry-run
highlight translate VIDEO_ID --fresh
highlight translate VIDEO_ID --no-cover
highlight translate VIDEO_ID --yt-tags youtube_tags.txt
```

Делает:

- RU title + description из `title.txt`;
- теги из файла (`youtube_tags.txt`);
- `categoryId` из `meta.json`;
- обложку `cover.jpg` (`thumbnails.set`, с ретраями пока YouTube обрабатывает файл);
- переводы title/description на **15** языков.

Черновик `localizations.json` рядом с `title.txt`. Все 15 языков — один запрос на flash-lite (если сорвался — два параллельных). Обрыв → запустите снова. `--fresh` переводит с нуля.

Если `--from` это `highlight/title.txt`, id пишется в `youtube_id.txt` и в описания шортсов подставляется ссылка на хайлайт. Плейлист «Хайлайты» обновляется.

## 15 языков

Русский — `defaultLanguage=ru` и `defaultAudioLanguage=ru` (и хайлайт, и шортс), в каталоге локалей русского **нет**. Без `defaultAudioLanguage` Studio иногда ставит `en-US` по английскому VO игры.

`AUTO_DUB_LOCALES` ([yt_localize.py](../src/highlight/yt_localize.py)):

`en`, `es`, `hi`, `pt`, `ar`, `id`, `ja`, `ko`, `de`, `fr`, `tr`, `vi`, `zh-Hans`, `uk`, `pl`.

С YouTube audio на русском автодубляж обычно только в английский; остальные локали помогают поиску по переведённым title/description.

Аналитику «на каких языках смотрели» Data API не отдаёт (есть страна, нет языка UI). Список из 15 — мировые крупные локали плюс `uk` для СНГ. На каждый upload аналитика не дёргается.

## Обложки A/B

```powershell
highlight covers STREAM_ID
```

Варианты в `highlight/covers_ab/` + `how_to_ab.txt` для Test & Compare в Studio. Победителя: `highlight translate VIDEO_ID --cover path\to\winner.jpg`.
