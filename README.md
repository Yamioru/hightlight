# Highlight CLI

Один хайлайт с русскоязычного YouTube-стрима:

- **истории**, которые рассказал стример (до конца мысли)
- плюс самые яркие **вспышки** — ор, ржака, тильт, панчлайн
- рамка: **приветствие → контент → прощание**
- тон: андерграунд / антихайп / ирония

Стрим до 10 часов **сначала не качается целиком в 1080p**: аудио + ASR, затем Gemini выбирает длину готового хайлайта в диапазоне **20–30 минут**, стремясь примерно к **25 минутам**. Если сильных моментов мало, ролик остаётся короче 25 вместо добора проходными эпизодами. В расчёт входят заставка, bridge и титры. `-q 1080` качает только выбранные фрагменты.

## Что нужно

- Python 3.10+ (лучше 3.11+)
- [ffmpeg](https://ffmpeg.org/download.html) в `PATH` (сборка с NVENC — gyan/BtbN full)
- NVIDIA GPU + CUDA (Whisper, SDXL-Turbo, кодирование ролика через NVENC)
- Ключ [Gemini](https://aistudio.google.com/apikey) для отбора моментов
- Ключ [Groq](https://console.groq.com/) — только для `--asr groq`
- VPN на `python.exe` / `highlight.exe` / `yt-dlp.exe`, если YouTube/модели режутся

## Установка (GPU)

```powershell
cd C:\hightlight
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

pip install -e .
copy .env.example .env
```

В `.env`: `GEMINI_API_KEY=...` (и при необходимости Groq / cookies).

## Запуск без консоли

На Windows дважды щёлкните **`Запустить Highlight.bat`** в корне проекта. Лаунчер использует рабочую команду `py -3`, ждёт ответа UI на `127.0.0.1:8765` и открывает браузер. Окно запуска можно свернуть, но нельзя закрывать во время работы сервера. Если запуск не удался, ошибка останется в окне; повторный запуск при уже работающем сервере просто откроет страницу.

Первый запуск скачает Whisper / PANNs / Silero / rembg / SDXL-Turbo / YuNet (несколько ГБ).

Нарезка и склейка ролика по умолчанию через **NVENC**. В шапке UI переключатель **Видео: GPU / CPU** (если NVENC ломает склейку — CPU). CLI: `--video-encoder cpu`. Whisper по-прежнему `--device`. В логе: `кодек видео: h264_nvenc` или `libx264`.

## Интерфейс

Команды CLI можно не вводить — локальная страница с кнопками (сборка, шортс, вебка, обложки, YouTube). Монтаж тот же. Загрузка на канал **только после подтверждения**, сама не стартует.

```powershell
highlight ui
# http://127.0.0.1:8765
highlight ui --port 8765 --no-browser
```

Текущая задача остаётся доступной после перезагрузки страницы: UI снова подключается к её логу. **Остановить** завершает активный yt-dlp/ffmpeg и останавливает Python-этап на ближайшей безопасной границе. **Остановить сейчас** гарантированно завершает весь процесс сборки вместе с UI и автоматически поднимает сервер заново через несколько секунд; задача заранее сохраняется как `cancelled`. После ошибки, остановки, сна компьютера или перезапуска UI кнопка **«Продолжить с последней точки»** запускает сборку с `from-cache`: готовые аудио, ASR-чанки, Gemini-планы, исходник и клипы не считаются заново. История задач и параметры запуска хранятся в `output/.ui_jobs.json`.

Кнопка **«Загрузить хайлайт»** — пакет: хайлайт и все шортсы. В диалоге таблица слотов МСК и селект файла каждого шортса (`short_captions.mp4` по умолчанию, если есть). YouTube принимает ролики как **private + publishAt**; в слот они становятся **public**. Загруженный хайлайт автоматически добавляется без дублей в плейлист **«Хайлайты»** (по точному/похожему названию, либо в единственный пользовательский плейлист канала); шортсы туда не добавляются. Один хайлайт на календарный день. Базовый день = следующий свободный после последней **запланированной** даты.

| Ролик | Время |
| --- | --- |
| хайлайт | 16:15 базового дня |
| шортс 1 (с нарезкой хуков) | 16:15 |
| шортс 2 | 18:00 |
| шортс 3 | 20:00 |
| шортс 4 (если Gemini взял 4) | 14:00 следующего дня |

Ledger: `youtube_schedule.json` в корне репо (gitignore) и копия в `output/<id>/`. Одиночные кнопки шортса — сразу unlisted, без сетки (отладка). 5 роликов за клик едят квоту `videos.insert`; лимит API не обходим.

### Переводы в YouTube Studio (после загрузки ролика)

Нужен **OAuth Client JSON**, не API Key:

1. [Google Cloud Console](https://console.cloud.google.com/) → проект → **APIs & Services** → включить **YouTube Data API v3**.
2. **OAuth consent screen** (External) → добавить себя тестовым пользователем.
3. **Credentials** → **Create credentials** → **OAuth client ID** → Application type **Desktop app** → Download JSON.
4. В `.env`:
   ```
   YT_OAUTH_CLIENT=C:\path\client_secret_xxxxx.json
   ```
5. После загрузки хайлайта:
   ```powershell
   pip install -e .
   highlight translate VIDEO_ID --from output\STREAM_ID\highlight\title.txt
   highlight translate VIDEO_ID --yt-tags youtube_tags.txt
   highlight translate VIDEO_ID --dry-run   # только localizations.json
   highlight translate VIDEO_ID --fresh     # перевести заново, игнор кэша
   highlight translate VIDEO_ID --no-cover  # без обложки
   ```
   Первый раз откроется браузер (войти аккаунтом **владельца канала**). Токен сохранится в `.yt_oauth_token.json`.

`translate` заливает: **RU** title + description из `title.txt`, **теги** из `youtube_tags.txt` (хайлайт и шортс — один список; через запятую), **обложку** `cover.jpg`, плюс переводы title/description на языки автодубляжа (~29). Сначала ищется `output/<id>/youtube_tags.txt` (этот стрим), затем `youtube_tags.txt` в корне репо (gitignore), затем шаблон [`youtube_tags.example.txt`](youtube_tags.example.txt). YouTube режет суммарно до 500 символов. В UI то же поле в карточке YouTube. CLI: `--yt-tags path.txt`. Черновик `localizations.json` рядом с `title.txt` — сохраняется после каждого чанка; при обрыве просто запустите команду снова. Если `--from` — `highlight/title.txt` длинного ролика, id сохраняется в `youtube_id.txt` и в описание шортса подставляется ссылка на этот хайлайт.

Варианты обложек для A/B в Studio (отдельная команда, после сборки видео):

```powershell
highlight covers 2xnNrVmjNPE
# или: highlight covers output\2xnNrVmjNPE\highlight
```

Файлы появятся в `highlight/covers_ab/` (+ `how_to_ab.txt`). Победителя: `highlight translate VIDEO_ID --cover path\to\winner.jpg`.

Шортс из уже собранного хайлайта (без пересборки длинного ролика):

```powershell
highlight short 2xnNrVmjNPE
highlight short output\2xnNrVmjNPE\highlight --fresh
```

Выход: `highlight/short/` (rank 1, хуки + story) и при необходимости `highlight/shorts/2/`…`/4/` (только story). В каждой папке `short.mp4` + `short_captions.mp4` + `title.txt` + `cover.jpg`. Gemini сам решает, сколько супер-шортсов (1–4, лучше 3). `--fresh` заново выбирает набор. Готовые папки в `output/` сами не пересобираются.

В описании шортса ссылка на **залитый хайлайт**, не на исходный стрим: `Продолжение в хайлайте стрима: https://youtu.be/HIGHLIGHT_ID`. Id появляется после `highlight translate HIGHLIGHT_ID --from …\highlight\title.txt` (пишется в `highlight/youtube_id.txt` и сразу правит `short/title.txt`). Если шортс собираете позже:

```powershell
highlight short 2xnNrVmjNPE --highlight-id N8S7JqvzZio --skip-download
```

Если вебка обрезается неправильно — обведите её мышью на кадре:

```powershell
highlight webcam 2xnNrVmjNPE
highlight short 2xnNrVmjNPE
# или сразу: highlight short 2xnNrVmjNPE --pick-webcam
```

Сохраняется `highlight/webcam_box.json` (нормализованные координаты). `--clear` у `webcam` сбрасывает ручную область. Для каждого кандидата шортса в UI есть **«Выбрать низ»**: открывается кадр с готовой рамкой пропорций нижней панели. Рамка не меняет размер — её нужно перетащить на нужную область игры и сохранить. Координаты индивидуальны для каждого шортса; без них используется автоматический crop.

## Запуск

```powershell
highlight "https://www.youtube.com/watch?v=VIDEO_ID"
highlight URL -q 240
highlight URL --keep-plan -q 1080
highlight URL --from-cache
highlight URL --chat-nicks chat_nicks.txt
highlight translate VIDEO_ID --from output\STREAM_ID\highlight\title.txt
highlight covers STREAM_ID
highlight short STREAM_ID
highlight webcam STREAM_ID
highlight ui
highlight short STREAM_ID --fresh
highlight URL --no-short
```

`-q 240` собирает превью 426×240 и не генерирует обложки через SDXL/rembg. Если YouTube не отдаёт ровно 240p, берётся ближайший небольшой источник выше (обычно 360p), затем уменьшается до 240p; 144p не считается готовым 240p-кэшем. Когда нарезка нравится: `--keep-plan -q 1080` — те же таймкоды, видео 1080p **только кусками хайлайта** (весь стрим в 1080p не качается). `--from-cache` без `--keep-plan` по-прежнему пересчитывает snap+VAD.

В `title.txt` / `chapters.txt` два списка: таймкоды хайлайта (для глав YouTube; хуки = «Хайп») и отдельно ссылки на те же моменты в исходном стриме (`?t=`, без часов стрима). Текст с большой буквы.

По исходным таймкодам greeting, основная часть и farewell не пересекаются: конфликт обрезается по границам целых реплик или удаляется. Повтор основной части разрешён только в холодном открытии (`hook`).

`--from-cache` не гоняет ASR заново, но **пересчитывает нарезку (snap+VAD)**, если нет `--keep-plan`. Обложка создаётся только для финального качества, не для 240p. Клипы перерезаются, если таймкоды изменились или сменилось `-q`.

Выход: `output/<id>/highlight/` — `highlight.mp4`, `cover.jpg`, `title.txt`, `highlight.json`. TOP-10 можно запустить отдельной кнопкой сразу по ссылке на весь стрим: готовый хайлайт и 240p-превью не нужны, существующие ASR/`candidates.json` переиспользуются. Список сохраняется в `short_candidates.json` с текстом и ссылками на таймкод. CTA на плашке — короткая интригующая завязка именно этого момента, без рекламы канала и призывов «досмотреть до конца»; текст визуально центрируется с равными верхним и нижним отступами. В UI отметьте моменты, вручную сохраните область вебки и нажмите «Собрать выбранные в 1080p».

Перевод шортса после загрузки:

```powershell
highlight translate SHORT_VIDEO_ID --from output\STREAM_ID\highlight\short\title.txt
highlight translate SHORT_VIDEO_ID --from output\STREAM_ID\highlight\shorts\2\title.txt
```

`title.txt` шортса без таймкодов, с `#Shorts` и ссылкой на полный хайлайт (`youtu.be/…`, не стрим). Теги те же, что у хайлайта.

## Как это работает

1. Аудио → faster-whisper + diarize + PANNs
2. Реплики: свои слова / чтение чата / ответ / VO игры
3. Gemini выбирает истории и вспышки, greeting/farewell
4. Snap к целым фразам; VAD только **дотягивает** края, не режет внутрь слова
5. Монтаж: hard cut, без title-card и без вспышек света
6. Обложка: локальный SDXL-Turbo (фон игры) + лицо с вебки без фона (rembg)
7. Титры чата, если есть файл ников
8. 240p: Gemini готовит TOP-10 кандидатов; выбранные в UI моменты собираются в шортсы 1080p после ручной разметки вебки

## Юридическое

Для личного использования контента, на который у вас есть права. Скачивание с YouTube может нарушать правила платформы.
