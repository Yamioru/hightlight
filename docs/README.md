# Документация Highlight

Highlight — локальный инструмент: YouTube-стрим → хайлайт 20–30 минут (готовый ролик около 25) + вертикальные Shorts. Код в `src/highlight/`. Установка и запуск — в корневом [README.md](../README.md). Карта модулей и контракты данных — в [architecture.md](../architecture.md).

## Разделы

| Документ | Для кого | О чём |
| --- | --- | --- |
| [pipeline.md](pipeline.md) | все | Как собирается хайлайт шаг за шагом: метаданные, ASR, Gemini, монтаж, устойчивость к сбоям |
| [cuts.md](cuts.md) | кто правит нарезку | Края клипов: snap к репликам, VAD, срез чужой темы, тишина, фейды. Почему ролик короче цели Gemini |
| [shorts.md](shorts.md) | все | TOP-10 кандидатов, черновики, вертикальная сборка 9:16, CTA-плашка, субтитры |
| [youtube.md](youtube.md) | кто публикует | OAuth, категория и игра, теги, загрузка пакетом по расписанию, плейлист, 15 локалей |
| [ui.md](ui.md) | оператор | Локальная страница: проекты, очередь задач, остановка и «Продолжить», HTTP API |
| [reference.md](reference.md) | справка | Все команды CLI и флаги, переменные `.env`, дерево `output/`, константы |
| [faq.md](faq.md) | когда что-то сломалось | NVENC, квоты Gemini, 403 от YouTube, OAuth, долгий первый запуск |
| [development.md](development.md) | разработчик | Структура кода, тесты без GPU, как добавить этап, команду CLI или эндпоинт UI |

## Как читать

**Если вы оператор** (хотите собирать и выкладывать ролики): [README](../README.md) → [ui.md](ui.md) → [youtube.md](youtube.md) → [faq.md](faq.md). В [pipeline.md](pipeline.md) загляните, когда захотите понять, почему Gemini выбрал именно это.

**Если вы разработчик**: [architecture.md](../architecture.md) → [pipeline.md](pipeline.md) → [cuts.md](cuts.md) → [development.md](development.md). Затем [reference.md](reference.md) как настольную таблицу констант.

## Коротко, как устроено

```
Стрим → метаданные (категория + игра)
      → аудио + Whisper / GigaAM
      → Gemini выбирает greeting / hooks / истории
      → snap к целым фразам
      → срезать чужую тему и тишину внутри клипов
      → склеить intro → хуки → bridge → тело → титры
      → Shorts из лучших кусков
      → залить: теги из файла + переводы + расписание
```

Gemini берёт запас по длине, потому что после него пайплайн ещё режет паузы. Добора после trim нет.

## Соглашения в документации

- Пути вида `output/<id>/highlight/…` — относительно корня `output/`, который задаётся `-o` / `--output` (по умолчанию `output/` в репозитории).
- Константы (`PREFERRED_DURATION_MIN`, `SHORT_MAX_SEC`, …) живут в `src/highlight/config.py`; в документах приводится снимок значений, актуальные — в коде.
- Файлы в `.gitignore` (`.env`, `youtube_tags.txt`, `skip_topics.txt`, `avoid_topics.txt`, `youtube_schedule.json`, `.yt_oauth_token.json`) — ваши личные настройки. Для них в репозитории лежат `*.example.*`.
