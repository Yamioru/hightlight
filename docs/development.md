# Разработка

Как устроен код, как запускать тесты без GPU и куда добавлять новое. Карта модулей и контракты данных — в [architecture.md](../architecture.md); здесь — практика.

## Окружение

Юнит-тесты не трогают сеть, GPU и модели: всё внешнее (Gemini, ffmpeg, yt-dlp, YouTube API) мокается. Тяжёлые зависимости (`torch`, `faster-whisper`, `diffusers`, `rembg`, …) импортируются в коде лениво — внутри функций, а не на уровне модуля. Поэтому для разработки достаточно лёгкого набора:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-ci.txt      # лёгкие зависимости + ruff
pip install --no-deps -e .              # сам пакет без torch и ML
```

Полная установка для реальной сборки роликов — в [README](../README.md#быстрый-старт).

## Проверки

```powershell
ruff check src tests
python -m unittest discover -s tests
python -m unittest tests.test_shorts_index -v     # один модуль
```

CI ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)) делает то же самое на Ubuntu и Windows, Python 3.10 и 3.11. Тесты, которым нужен `torch`, помечены `skipTest` при его отсутствии.

Правило: новый тест не должен ходить в интернет, читать ваш `.env` или зависеть от файлов вне `tempfile.TemporaryDirectory()`.

## Структура репозитория

```
src/highlight/        код пакета (см. architecture.md)
  ui/static/          index.html · app.css · app.js — без сборщика
tests/                unittest, по файлу на область
docs/                 документация; docs/images — скриншоты для README
assets/               intro.mp3, credits.mp3, YuNet .onnx
*.example.txt         шаблоны пользовательских списков (теги, темы)
.env.example          все переменные окружения с комментариями
requirements-ci.txt   лёгкий набор зависимостей для тестов и CI
```

Ленивые импорты — осознанное решение: `highlight.config` и `highlight.models` импортируются везде, поэтому они не должны тянуть ничего тяжёлого.

## Как добавить…

### …этап пайплайна

1. Логика — отдельный модуль в `src/highlight/` с чистыми функциями: вход — данные из `models.py` или `Path`, выход — тоже данные. Никаких `print` — передавайте `on_progress: Callable[[str], None] | None`.
2. Подключение — в `pipeline.py` в нужном месте цепочки. Решите, что кэшируется в `output/<id>/` и как этап ведёт себя при `--from-cache` / `--keep-plan` (таблица в [pipeline.md](pipeline.md), раздел про `--from-cache` и `--keep-plan`).
3. Если этап делает внешние вызовы — заверните их в `retry.retry_call` и решите, какие ошибки считать временными (`retry.py`).
4. Константы — в `config.py`, с комментарием «зачем» и значением в таблице [reference.md](reference.md#константы-configpy).
5. Тест — в `tests/`, на чистые функции, без ffmpeg.
6. Обновите [architecture.md](../architecture.md) (карта модулей, поток данных) и соответствующий документ в `docs/`.

### …команду CLI

`cli.py` на Typer. Добавьте функцию с декоратором `@app.command("name")`, параметры — через `Annotated[..., typer.Option(...)]` с русскими `help`. Для `-o` / `--output`, `-q` / `--quality`, `--video-encoder`, `--asr-engine` используйте те же имена и значения по умолчанию, что в соседних командах. Опишите команду в [reference.md](reference.md#cli) и, если она пользовательская, в таблице README.

### …эндпоинт UI

Сервер — `ui/app.py` (FastAPI), долгие операции — через `JobRunner` в `ui/jobs.py`:

1. Тело запроса — `pydantic.BaseModel` рядом с остальными (`RunBody`, `UploadBody`, …).
2. Всё, что дольше секунды, — `_submit(kind, label, fn, params=…)`. Функция `fn(progress)` получает колбэк для строк лога и должна периодически его вызывать: через него же приходит отмена (`OperationCancelled`).
3. Если задачу можно продолжить после сбоя — добавьте `kind` в `_AUTO_RETRY_KINDS` и научите `_rebuild_run` восстанавливать замыкание из `params`.
4. Фронтенд — `ui/static/app.js`: функция `api()` для запросов, `startJob()` для задач, `watchJob()` подпишется на SSE-лог. Разметка — `index.html`; `id` элементов используются из JS, не переименовывайте их без поиска по `app.js`.
5. Поменяли `app.css` / `app.js` — обновите `?v=` в `index.html`, иначе браузер возьмёт старую версию из кэша.

Загрузка на YouTube и удаление — только с `confirmed: true` в теле запроса и после диалога подтверждения на фронтенде.

### …переменную окружения

Читайте через `os.getenv` в `config.py` (функция с дефолтом и валидацией), опишите в `.env.example` и в таблице [reference.md](reference.md#переменные-окружения).

## Пользовательские данные

Ник канала, теги, темы, ключи и токены живут в файлах из `.gitignore`. В код и `*.example.*` они не попадают: встроенные дефолты (`DEFAULT_YT_TAGS` и т. п.) должны быть нейтральными и подходить любому каналу.

## Стиль

- Python 3.10+, `from __future__ import annotations`, типы везде, где они помогают читать.
- `ruff` с правилами `E`, `F`, `W`, `I`; длина строки не проверяется (`E501` выключен), но стремитесь к 100.
- Сообщения для пользователя (лог, UI, `help`) — по-русски; имена в коде и комментарии — как удобнее, в репозитории смешанный стиль.
- Коммиты — одна строка о сути в повелительном наклонении.
