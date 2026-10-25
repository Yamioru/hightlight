# Как участвовать

Спасибо за интерес к проекту. Ниже — минимум, чтобы быстро поднять окружение и не сломать то, что уже работает.

## Окружение для разработки

Юнит-тесты не требуют GPU, torch и моделей: тяжёлые зависимости импортируются в коде лениво.

```powershell
git clone https://github.com/Yamioru/hightlight.git
cd hightlight
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements-ci.txt
pip install --no-deps -e .
```

Для реальной сборки хайлайтов нужна полная установка (`pip install -e .` + torch с CUDA) — см. [README.md](README.md#быстрый-старт).

## Проверки перед коммитом

```powershell
ruff check src tests
python -m unittest discover -s tests
```

То же самое выполняет CI на Ubuntu и Windows для Python 3.10 и 3.11.

## Где что лежит

- `src/highlight/` — код. Карта модулей и контракты данных — в [architecture.md](architecture.md).
- `docs/` — документация по этапам пайплайна, Shorts, YouTube и UI. Оглавление — [docs/README.md](docs/README.md).
- `tests/` — `unittest`, без сети и без моделей. Внешние вызовы (Gemini, ffmpeg, yt-dlp) мокаются.

Подробнее о том, как добавить команду CLI, эндпоинт UI или этап пайплайна — в [docs/development.md](docs/development.md).

## Правила

- **`architecture.md` обязателен к обновлению**, если меняются модули, слои, контракты API или схемы JSON в `output/`.
- Логика без сети: новые тесты не должны ходить в YouTube, Gemini или качать модели.
- Пользовательские данные (ник канала, теги, темы, ключи) живут в файлах из `.gitignore` — `youtube_tags.txt`, `skip_topics.txt`, `avoid_topics.txt`, `.env`. В код и примеры их не коммитим.
- Сообщения коммитов — в повелительном наклонении, по-английски или по-русски, одной строкой о сути («Add …», «Fix …», «Убрать …»).

## Issues и PR

Для багов и идей есть шаблоны в `.github/ISSUE_TEMPLATE/`. Перед большим PR лучше открыть issue и обсудить подход.
