# Локальный UI

Сервер: FastAPI + uvicorn, **только** `http://127.0.0.1:8765` (порт меняется `--port`). Это не публичный сервис.

```powershell
highlight ui
highlight ui --port 8765 --no-browser -o output
```

Windows: **`Запустить Highlight.bat`** — `py -3`, ждёт `/api/health`, открывает браузер. Окно лаунчера не закрывать, пока нужен сервер.

Код: [`ui/app.py`](../src/highlight/ui/app.py), [`ui/jobs.py`](../src/highlight/ui/jobs.py), [`ui/projects.py`](../src/highlight/ui/projects.py), статика в `ui/static/` (HTML/CSS/JS без сборщика).

## Экран

![Главный экран](images/ui-main.png)

Три колонки: слева **проекты** (по одному на стрим, `output/<id>/`), в центре **карточки этапов** — 1 Собрать хайлайт → 2 Shorts → 3 Обложки → 4 YouTube, справа **лог** текущей задачи и **превью** готовых файлов. Карточки 2–4 активируются, когда выбран проект. Бейдж над логом показывает статус задачи (в очереди / выполняется / готово / ошибка / остановлено / прервано).

| | |
| --- | --- |
| ![Shorts](images/ui-shorts.png) | ![YouTube](images/ui-youtube.png) |

## Правило оператора

**Не перезапускайте процесс UI, пока идёт живая задача.** Обрыв убьёт ffmpeg / yt-dlp / Whisper на полуслове. Останавливайте кнопками ниже.

Монтаж GPU/CPU — переключатель **Видео** в шапке (`HIGHLIGHT_VIDEO_ENCODER` / `--video-encoder`). На Whisper не влияет.

## Очередь задач

Один `JobRunner`: задачи идут **последовательно** (один GPU). История: `output/.ui_jobs.json` (id, kind, params, хвост лога, status).

При старте сервера незавершённые `queued`/`running` становятся `interrupted`. Браузер через `GET /api/jobs` подхватывает задачу и SSE-лог.

Текущая задача переживает перезагрузку **страницы** (не процесса): UI снова подключается к логу.

### Остановка

| Кнопка | Что делает |
| --- | --- |
| Остановить | Кооперативный флаг. yt-dlp видит его в progress hook, `run_cmd` гасит ffmpeg, Python останавливается на следующей безопасной границе (`check_cancelled`). |
| Остановить сейчас | Пишет `cancelled`, detached helper, `os._exit`, через ~1 с поднимает тот же UI на том же порте. Для зависшего C/GPU. |
| Продолжить с последней точки | Только kind `run` в status error/cancelled/interrupted. Повтор с `from_cache=true`. Нарезка пересчитается (snap/trim), ASR нет. `keep_plan` — отдельный режим. |

Не рвите процесс из Диспетчера задач, если можно нажать «Остановить».

## Кнопки и API

Сборка хайлайта: `POST /api/jobs/run` — контракт этого URL **не менять** без нужды (фронт завязан).

| Действие | Job kind | Endpoint |
| --- | --- | --- |
| Собрать хайлайт | `run` | `POST /api/jobs/run` |
| Продолжить | `run` | `POST /api/jobs/{id}/resume` |
| TOP-10 шортсов | `shortlist` | `POST /api/jobs/shortlist` |
| Драфты 240p | `short-draft` | `POST /api/jobs/short-draft` |
| Собрать выбранные шортсы 1080p | `short` | `POST /api/jobs/short` |
| Обложки A/B | `covers` | `POST /api/jobs/covers` |
| Упаковать (переводы) | `package` | `POST /api/jobs/package` |
| Загрузить пакет | `upload` | `POST /api/jobs/upload` |
| Войти в YouTube | — | `POST /api/jobs/yt-login` |

Проекты: `GET /api/projects`, `GET /api/projects/{id}`, `DELETE /api/projects/{id}?confirmed=true` — целиком папка `output/<id>/` (исходник, ASR, хайлайт, шортсы). На YouTube не трогает. Если по этому стриму идёт задача — 409. В сайдбаре кнопка × и диалог подтверждения. Файлы превью: `GET /api/files/{id}/...`.

Вебка: `GET/POST/DELETE .../webcam`. Низ шортса: `.../short-candidates/{rank}/frame` и `.../crop` (рамка фиксированного аспекта, только drag).

Теги: `GET/PUT /api/tags` (глобальные или per-stream). На загрузку уходит только этот список, без игры и тем Gemini.

YouTube: `GET /api/youtube/me`, `GET /api/youtube/uploads`. План слотов: `GET /api/projects/{id}/publish-plan`.

Лог: `GET /api/jobs/{id}/log` (SSE). Health: `GET /api/health`.

## Typical flow в UI

1. Вставить ссылку на стрим, собрать `-q 240` (превью нарезки, TOP-10 кандидатов).
2. Послушать `highlight.240p.mp4`. Если нарезка ок — финал `--keep-plan` 1080p (та же кнопка с keep-plan / отдельный прогон).
3. Shortlist / драфты → отметить моменты → обвести вебку и низ → собрать 1080p.
4. При необходимости A/B обложек.
5. «Загрузить хайлайт» — таблица слотов МСК, выбор файла шортса, подтверждение.
6. Упаковка переводов, если заливали без package или чините метаданные.

Одиночная заливка шортса — unlisted сразу, без календарной сетки.
