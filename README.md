<div align="center">

# Highlight

**Из многочасового YouTube-стрима — готовый хайлайт на 20–30 минут и несколько Shorts. Локально, на своей видеокарте.**

[![CI](https://github.com/Yamioru/hightlight/actions/workflows/ci.yml/badge.svg)](https://github.com/Yamioru/hightlight/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Windows%20%C2%B7%20NVIDIA%20GPU-blue)](#требования)
[![faster-whisper](https://img.shields.io/badge/ASR-faster--whisper%20%7C%20GigaAM-orange)](docs/pipeline.md)
[![Gemini](https://img.shields.io/badge/LLM-Gemini-8E75B2)](docs/pipeline.md)
[![FastAPI](https://img.shields.io/badge/UI-FastAPI-009688?logo=fastapi&logoColor=white)](docs/ui.md)

[Возможности](#возможности) · [Как работает](#как-работает) · [Быстрый старт](#быстрый-старт) · [Интерфейс](#интерфейс) · [CLI](#cli) · [Документация](#документация) · [Архитектура](#архитектура)

<img src="docs/images/ui-main.png" alt="Highlight UI: проект, карточки сборки и Shorts, превью справа" width="920">

</div>

---

## Что это

Highlight — пет-проект для одной конкретной задачи: стример отыграл 5–10 часов, а на канал нужно выложить **нарезку, которую смотрят**. Не «лучшие моменты по громкости», а истории, рассказанные до конца, плюс яркие вспышки (ор, смех, тильт), собранные в ролик с заставкой, холодным открытием, приветствием, прощанием и титрами чата.

Весь тяжёлый труд выполняется локально: расшифровка речи на GPU, нарезка и склейка через ffmpeg с NVENC. В облако уходит только текст — Gemini выбирает моменты и придумывает названия. Полный стрим в 1080p не скачивается: сначала аудио и расшифровка, затем только нужные фрагменты.

> Проект писался под русскоязычные стримы и Windows с NVIDIA. Это инструмент «для себя», выложенный как портфолио, а не продукт для широкой аудитории — см. [ограничения](#ограничения-и-статус).

## Возможности

- **Локальный ASR на GPU** — faster-whisper или GigaAM, диаризация, детекция событий (смех, крик) через PANNs. Многочасовой стрим расшифровывается по чанкам с кэшем.
- **Отбор моментов через Gemini** — map/reduce по 20-минутным окнам, отдельные промпты для приветствия и прощания, холодного открытия (хуков), историй и TOP-10 кандидатов в Shorts. Ротация нескольких API-ключей и цепочки моделей при 429.
- **Аккуратные края клипов** — snap к целым репликам, Silero VAD, word-timestamps Whisper, срез чужой темы в начале и тишины внутри, фейды в паузах. Подробно: [docs/cuts.md](docs/cuts.md).
- **Монтаж** — заставка с лицом стримера (YuNet), хард-каты хуков, bridge, scale-in, титры с никами чата и музыкой, fade-to-black. NVENC по умолчанию, `libx264` как запасной вариант.
- **Shorts 1080×1920** — вебка сверху, игра снизу (область выбирается мышью), CTA-плашка на стыке, субтитры по словам (`.ass`), черновики всех кандидатов перед финальной сборкой.
- **Обложки** — кадр, грейд, крупный текст 16:9 и 9:16, A/B-варианты для выбора в UI.
- **Публикация на YouTube** — OAuth, загрузка хайлайта и Shorts одним пакетом по расписанию (МСК), плейлист, теги из файла, переводы названия и описания на 15 языков, обложка.
- **Локальный UI** — FastAPI на `127.0.0.1`, очередь GPU-задач, живой лог, остановка на безопасной точке и «Продолжить с последней точки» после сбоя или перезапуска.
- **Устойчивость к ночным прогонам** — временные ошибки сети, YouTube и ffmpeg не роняют задачу: пауза и повтор с кэшем до пяти раз.

## Как работает

```mermaid
flowchart LR
    url["Ссылка на стрим"] --> meta["yt-dlp: метаданные,<br/>категория, игра"]
    meta --> audio["Аудио + ASR на GPU<br/>(Whisper / GigaAM)"]
    audio --> utt["utterances.json<br/>реплики, роли, события"]
    utt --> gemini["Gemini: приветствие,<br/>хуки, истории, TOP-10"]
    gemini --> edges["Края: snap → VAD →<br/>cue-trim → тишина"]
    edges --> dl["Скачать только<br/>нужные фрагменты 1080p"]
    dl --> editor["ffmpeg: intro → хуки →<br/>bridge → тело → титры"]
    editor --> hl["highlight.mp4<br/>title.txt · cover.jpg"]
    editor --> shorts["Shorts 9:16<br/>черновики → 1080p"]
    hl --> yt["YouTube: расписание,<br/>теги, 15 локалей"]
    shorts --> yt
```

Пошагово, с константами и причинами каждого решения: [docs/pipeline.md](docs/pipeline.md).

## Быстрый старт

### Требования

| Что | Зачем |
| --- | --- |
| Windows 10/11, Python 3.10+ | Основная платформа; тесты и CI также идут на Linux |
| NVIDIA GPU с CUDA | Whisper, SDXL-Turbo для обложек, NVENC для монтажа |
| [ffmpeg](https://ffmpeg.org/download.html) в `PATH` | Сборка с NVENC (gyan.dev «full» или BtbN) |
| Ключ [Gemini API](https://aistudio.google.com/apikey) | Отбор моментов и тексты. Бесплатного тарифа хватает |
| Ключ [Groq](https://console.groq.com/) | Только для `--asr groq` (облачный Whisper вместо локального) |
| OAuth Desktop client (Google Cloud) | Только для загрузки на YouTube — см. [docs/youtube.md](docs/youtube.md#oauth) |

### Установка

```powershell
git clone https://github.com/Yamioru/hightlight.git
cd hightlight
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1

# PyTorch с CUDA ставится отдельно (индекс под вашу версию CUDA)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

pip install -e .
copy .env.example .env
```

В `.env` впишите `GEMINI_API_KEY=...`. Остальные переменные (несколько ключей, cookies для yt-dlp, OAuth) описаны в [docs/reference.md](docs/reference.md#переменные-окружения).

Личные настройки канала живут в текстовых файлах из `.gitignore` — для каждого в репозитории есть `*.example.txt` с инструкцией:

| Файл | Зачем |
| --- | --- |
| `youtube_tags.txt` | Ник канала и теги для загрузки на YouTube |
| `hook_examples.txt` | Несколько реальных фраз стримера — ориентир тона для холодного открытия |
| `skip_topics.txt` / `avoid_topics.txt` | Темы, которые нельзя или нежелательно вставлять в нарезку |

Первый запуск скачает модели (Whisper, PANNs, Silero, rembg, SDXL-Turbo, YuNet) — несколько гигабайт.

### Запуск

```powershell
highlight ui            # откроет http://127.0.0.1:8765
```

Или на Windows дважды щёлкните **`Запустить Highlight.bat`** — лаунчер поднимет сервер, дождётся его и откроет браузер. Окно можно свернуть, но не закрывать, пока идёт задача.

Типичный цикл работы:

1. Вставить ссылку, собрать **240p-превью** — быстро проверить, что Gemini выбрал и как легли края.
2. Если всё устраивает — **1080p с keep-plan**: те же таймкоды, скачиваются и монтируются только нужные фрагменты.
3. Отметить понравившиеся Shorts из черновиков, задать вебку, собрать в 1080p.
4. Выбрать обложку, нажать **«Загрузить хайлайт…»** — хайлайт и Shorts встанут в расписание на канале.

## Интерфейс

Три колонки: проекты (по одному на стрим), карточки этапов и рабочая область с логом и превью. Загрузка на канал — только после явного подтверждения в диалоге.

<table>
  <tr>
    <td width="50%"><img src="docs/images/ui-shorts.png" alt="Карточка Shorts: TOP-10 кандидатов, черновики, выбор вебки"></td>
    <td width="50%"><img src="docs/images/ui-youtube.png" alt="Карточки обложек и YouTube: A/B-варианты, теги, загрузка по расписанию"></td>
  </tr>
  <tr>
    <td align="center"><sub>Shorts: кандидаты с CTA, превью черновиков, рамка для вебки</sub></td>
    <td align="center"><sub>Обложки A/B и публикация: теги, приватность, расписание</sub></td>
  </tr>
</table>

Как устроены очередь задач, остановка и «Продолжить»: [docs/ui.md](docs/ui.md).

## CLI

Все возможности UI доступны из командной строки; голый URL без подкоманды — это `run`.

| Команда | Что делает |
| --- | --- |
| `highlight URL` | Полный цикл: ASR → Gemini → монтаж → хайлайт + TOP-10 для Shorts |
| `highlight URL -q 240` | Быстрое превью нарезки в низком качестве |
| `highlight URL --keep-plan -q 1080` | Пересобрать видео 1-в-1 по уже готовому плану |
| `highlight URL --from-cache` | Не качать и не расшифровывать заново, пересчитать только края |
| `highlight short STREAM_ID` | Собрать Shorts по сохранённым кандидатам (`--fresh`, `--pick-webcam`) |
| `highlight covers STREAM_ID` | Сгенерировать A/B-варианты обложки |
| `highlight webcam STREAM_ID` | Выделить область вебкамеры мышью |
| `highlight translate VIDEO_ID --from title.txt` | Залить название, описание, теги, 15 переводов и обложку в Studio |
| `highlight yt-prune --keep 10` | Удалить старые хайлайты с канала, оставив N последних |
| `highlight ui` | Локальный веб-интерфейс |

Полный список флагов — в [docs/reference.md](docs/reference.md#cli).

### Результат

```
output/<stream_id>/
  meta.json · utterances.json · cues.json      метаданные и расшифровка
  highlight/
    highlight.mp4 · title.txt · cover.jpg       готовый ролик
    highlight.json                              план: клипы, таймкоды, названия
    short_candidates.json · shorts_draft/       TOP-10 и черновики Shorts
    short/ · shorts/2 … /4                      финальные Shorts (mp4, субтитры, обложка)
    covers_ab/                                  варианты обложки
```

Полное дерево: [docs/reference.md](docs/reference.md#дерево-output).

## Документация

| Документ | О чём |
| --- | --- |
| [docs/README.md](docs/README.md) | Оглавление и порядок чтения |
| [docs/pipeline.md](docs/pipeline.md) | Хайлайт поэтапно: ASR, Gemini, монтаж, устойчивость |
| [docs/cuts.md](docs/cuts.md) | Края клипов: snap, VAD, тишина, фейды |
| [docs/shorts.md](docs/shorts.md) | Shorts: TOP-10, черновики, 9:16, CTA, субтитры |
| [docs/youtube.md](docs/youtube.md) | OAuth, теги, расписание, плейлист, локализации |
| [docs/ui.md](docs/ui.md) | Локальный UI: очередь задач, остановка, API |
| [docs/reference.md](docs/reference.md) | CLI, переменные окружения, дерево `output/`, константы |
| [docs/faq.md](docs/faq.md) | Типичные проблемы и их решения |
| [docs/development.md](docs/development.md) | Как устроен код, тесты, как добавить этап или команду |
| [architecture.md](architecture.md) | Карта модулей, поток данных, контракты |

## Архитектура

```
src/highlight/
  cli.py             Typer: run / short / covers / webcam / translate / yt-prune / ui
  pipeline.py        оркестрация этапов и кэш
  youtube.py         yt-dlp: метаданные, субтитры, аудио, фрагменты
  asr_local.py       faster-whisper · diarize · PANNs       asr_engines.py  Whisper | GigaAM
  selector.py        Gemini: промпты и разбор ответов      gemini_client.py ключи, модели, лимиты
  snap.py · vad_snap.py · word_snap.py · speech_trim.py    края клипов
  editor.py          ffmpeg-монтаж                        splash.py · cover.py · credits.py
  shorts.py          вертикальные Shorts                  short_captions.py · webcam_pick.py
  yt_upload.py · yt_localize.py · yt_schedule.py           публикация
  ui/                FastAPI + очередь задач + статика
```

Подробная карта, контракты данных (`Utterance`, `HighlightClip`, `ShortPlan`) и схема кэша — в [architecture.md](architecture.md).

**Стек:** Python 3.10+, Typer, FastAPI, yt-dlp, ffmpeg, faster-whisper, GigaAM, Silero VAD, PANNs, OpenCV/YuNet, Pillow, rembg, diffusers (SDXL-Turbo), google-genai, YouTube Data API v3. Фронтенд UI — ванильные HTML/CSS/JS без сборки.

## Ограничения и статус

- Проверено только на **Windows + NVIDIA**. На CPU или без NVENC всё работает, но медленно; на Linux/macOS не тестировалось.
- **Русскоязычный контент**: промпты Gemini, титры, переводы и расписание (МСК) заточены под русские стримы.
- Это **локальный инструмент**, а не сервис: UI слушает только `127.0.0.1`, без авторизации, одна GPU-задача за раз.
- Скачивание с YouTube может нарушать условия платформы. Используйте для контента, права на который у вас есть.
- Поле «Game title» в Studio через Data API не выставляется — игра идёт первыми тегами.

### Roadmap

- [ ] Профили языка (промпты и локали не только для RU)
- [ ] Поддержка Twitch VOD как источника
- [ ] Докеризация CPU-варианта для Linux
- [ ] Редактор таймлайна в UI: сдвиг краёв клипа мышью перед 1080p
- [ ] Выбор LLM-провайдера (OpenAI-совместимые API, локальные модели)

## Участие

Баги и идеи — через [issues](https://github.com/Yamioru/hightlight/issues). Как поднять dev-окружение без GPU и прогнать тесты: [CONTRIBUTING.md](CONTRIBUTING.md). История изменений: [CHANGELOG.md](CHANGELOG.md).

## Лицензия

[MIT](LICENSE) © 2026 Yamioru
