# Highlight CLI

Локальный пайплайн: из русскоязычного YouTube-стрима собирает **один хайлайт** и **1–4 Shorts**.

Хайлайт — истории стримера до конца мысли плюс яркие вспышки (ор, ржака, тильт). Рамка ролика: **заставка → холодное открытие → bridge → приветствие → контент → прощание → титры чата**. Тон: андерграунд / антихайп / ирония.

Готовый хайлайт — около **25 минут** (пол **20**, потолок **30**). Сборка целится в 25 и выкидывает слабые куски, если набор длиннее. Ручного `--duration` нет.

Весь стрим в 1080p не качается: сначала аудио + ASR, затем только выбранные фрагменты (`-q 1080`).

Подробно по этапам: **[документация](docs/README.md)**.

## Что нужно

- Python 3.10+ (лучше 3.11+)
- [ffmpeg](https://ffmpeg.org/download.html) в `PATH` (сборка с NVENC — gyan/BtbN full)
- NVIDIA GPU + CUDA (Whisper, SDXL-Turbo, кодирование через NVENC)
- Ключ [Gemini](https://aistudio.google.com/apikey)
- Ключ [Groq](https://console.groq.com/) — только для `--asr groq`
- VPN на `python.exe` / `highlight.exe` / `yt-dlp.exe`, если YouTube или модели режутся

## Установка (GPU)

```powershell
cd C:\hightlight
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

pip install -e .
copy .env.example .env
```

В `.env`: `GEMINI_API_KEY=...` (и при необходимости Groq, cookies, OAuth). См. [справку](docs/reference.md).

## Запуск без консоли

На Windows дважды щёлкните **`Запустить Highlight.bat`**. Лаунчер использует `py -3`, ждёт UI на `127.0.0.1:8765` и открывает браузер. Окно запуска можно свернуть, но нельзя закрывать, пока сервер работает. Если UI уже запущен, повторный клик просто откроет страницу.

Первый запуск скачает Whisper / PANNs / Silero / rembg / SDXL-Turbo / YuNet (несколько ГБ).

Монтаж по умолчанию — **NVENC**. В шапке UI: **Видео: GPU / CPU**. CLI: `--video-encoder cpu`. Whisper по-прежнему `--device`. В логе: `кодек видео: h264_nvenc` или `libx264`.

## Интерфейс

```powershell
highlight ui
# http://127.0.0.1:8765
highlight ui --port 8765 --no-browser
```

Загрузка на канал **только после подтверждения**. Как устроены задачи, остановка и «Продолжить»: [docs/ui.md](docs/ui.md).

**Не перезапускайте UI**, пока идёт живая задача — оборвётся ffmpeg/yt-dlp/GPU.

Кнопка **«Загрузить хайлайт»** — пакет: хайлайт + все шортсы по сетке МСК (private → public в слот). Один хайлайт на календарный день. Расписание: [docs/youtube.md](docs/youtube.md).

## Команды

```powershell
highlight "https://www.youtube.com/watch?v=VIDEO_ID"
highlight URL -q 240
highlight URL --keep-plan -q 1080
highlight URL --from-cache
highlight translate VIDEO_ID --from output\STREAM_ID\highlight\title.txt
highlight covers STREAM_ID
highlight short STREAM_ID
highlight webcam STREAM_ID
highlight ui
```

Полный список флагов — в [docs/reference.md](docs/reference.md).

Типичный цикл: `-q 240` (превью нарезки) → если ок, `--keep-plan -q 1080` (те же таймкоды, видео 1080p кусками).

`--from-cache` не гоняет ASR заново, но **пересчитывает snap + VAD + speech_trim**, если нет `--keep-plan`.

## Выход

`output/<id>/highlight/` — `highlight.mp4`, `cover.jpg`, `title.txt`, `highlight.json`. Шортсы: `highlight/short/` (rank 1) и `highlight/shorts/2`…`/4`. Дерево файлов: [docs/reference.md](docs/reference.md#дерево-output).

## Документация

| Файл | О чём |
| --- | --- |
| [docs/README.md](docs/README.md) | Оглавление |
| [docs/pipeline.md](docs/pipeline.md) | Хайлайт поэтапно |
| [docs/cuts.md](docs/cuts.md) | Snap, VAD, тишина, фейды |
| [docs/shorts.md](docs/shorts.md) | Shorts |
| [docs/youtube.md](docs/youtube.md) | Теги, игра, загрузка, 15 языков |
| [docs/ui.md](docs/ui.md) | Локальный UI |
| [docs/reference.md](docs/reference.md) | CLI, env, константы |
| [architecture.md](architecture.md) | Карта модулей |

## Юридическое

Для личного использования контента, на который у вас есть права. Скачивание с YouTube может нарушать правила платформы.
