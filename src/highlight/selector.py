from __future__ import annotations

import re
import time
from typing import Any

from google import genai
from google.genai import types

from highlight.config import (
    FAREWELL_MAX_SEC,
    FAREWELL_WINDOW_SEC,
    GREETING_MAX_SEC,
    GREETING_WINDOW_SEC,
    HOOK_MAX_TOTAL,
    HOOK_MIN_TOTAL,
    NEIGHBOR_GAP,
    SHORT_CONCAT_PAD,
    SHORT_CTA_DEFAULT,
    SHORT_HASHTAGS,
    SHORT_MAX_SEC,
    SHORT_MIN_STORY_SEC,
    SHORT_SKIP_START_SEC,
    apply_short_highlight_link,
    WINDOW_OVERLAP,
    WINDOW_SEC,
    format_ts_short,
    gemini_api_key,
    gemini_models,
    parse_json_loose,
    sleep_backoff,
)
from highlight.models import (
    Candidate,
    HighlightClip,
    HighlightMeta,
    Mode,
    ShortPlan,
    Utterance,
)
from highlight.snap import edge_text, find_utterance_at, snap_bookend, snap_range
from highlight.topics import skip_prompt_block, utterance_hits_topic


def _esc(text: str) -> str:
    return text.replace("{", "{{").replace("}", "}}")

MAP_PROMPT = """Ты редактор хайлайтов русскоязычных стримов (андерграунд / антихайп / ирония).

На входе — нумерованные реплики с таймкодами. Есть role=streamer/other и speech_kind:
- original — свои слова стримера
- chat_read — стример читает чат / повторяет чужое сообщение (это НЕ история)
- chat_reply — ответ на чат (можно как вспышку, если смешно/ор)
- game_vo — игра, NPC, туториал, чужой VO (НИКОГДА не история стримера)

Игнорируй гринд, AFK, лут/смерти без реакции стримера, голое чтение чата, речь игры.

Нужны: (1) истории/монологи стримера (speech_kind=original), (2) яркие вспышки — ор, ржака, тильт, панчлайн, смешной ответ чату.
События laughter/scream повышают шанс funny/rage.

Верни JSON:
{{
  "candidates": [
    {{
      "start_id": 12,
      "end_id": 20,
      "score": 0.0,
      "kinds": ["story"|"funny"|"rage"|"clutch"|"drama"|"chat"|"life"],
      "reason": "почему это стример, а не игра/чтение чата",
      "hook": "короткая подпись момента"
    }}
  ]
}}

Правила:
- start_id и end_id — целые реплики, нельзя середину фразы.
- story только если speech_kind=original (не chat_read, не game_vo).
- funny/rage можно на chat_reply + laughter/scream.
- Не включай приветствие/прощание (это отдельный шаг).
- Максимум 8 кандидатов. Пустой список, если в окне ничего нет.
- score от 0 до 1. Не выдумывай id.
{skip_block}
Реплики:
{body}
"""

BOOKEND_PROMPT = """Найди на русском стриме короткое ПРИВЕТСТВИЕ и короткое ПРОЩАНИЕ стримера (не NPC/игра).

greeting: «всем привет» / представление / привет чату + ещё 1–3 фразы. НЕ весь старт стрима.
farewell: «всем пока» / «спокойной ночи» + ещё 1–3 фразы. НЕ весь конец стрима.
end_id не дальше чем на 4 реплики от start_id (всего 2–5 реплик). Не монолог.

Верни JSON:
{{
  "greeting": {{"start_id": 0, "end_id": 3, "hook": "...", "reason": "..."}} | null,
  "farewell": {{"start_id": 100, "end_id": 102, "hook": "...", "reason": "..."}} | null
}}

Только целые id из списка. Если явного нет — ближайшие 2–4 реплики стримера у края окна.
{skip_block}
Реплики начала:
{head}

Реплики конца:
{tail}
"""

HOOK_PROMPT = """Ты монтируешь холодное открытие хайлайта русскоязычного стрима: 10–20 секунд коротких нарезков, как превью ролика.

Это ОТДЕЛЬНО от историй середины. Нужны фразы, вырванные из контекста: смешно УСЛЫШАТЬ, кринжово, стыдно, ор на ровном месте.

Калибр энергии (примеры ТОНА, не чеклист мемов):
- «я сосал» — короткое стыдное признание. Если стример буквально так сказал — бери в приоритете.
- «67» / «six seven» — хаотичный выкрик без смысла; только живая реакция, не зачитывание мема.
- «ну да, я обосрался»
- «я разобью этот монитор сейчас»
- «я дебил блин»
- «всем пока я иду нахуй»

НЕ собирай мемы. Не бери фразу только потому что это тренд. Нужно то, что смешно или кринжово, когда ЭТОТ стример это говорит — самосожжение, неловкость, тильт, панчлайн из его контекста.

Смесь вкусов:
- funny — панчлайн, самоирония, абсурд
- cringe — неловкость, странное признание, «зачем он это сказал» (хотя бы 1–2, если есть)
- rage — короткий тильт / угроза монитору

Правила:
- Только id из списка. Одна реплика или две соседние.
- Каждая фраза закончена (не середина слова).
- Только живая речь стримера: слышны слова. Не бери тишину, геймплей без реплики, пение/фон без панчлайна.
- 6–8 кусков в РЕДАКЦИОННОМ порядке (не по времени стрима): удар, кринж, ещё удар.
- Не бери game_vo и голое чтение чата (speech=chat_read / game_vo).
- Не бери приветствие и прощание.
{skip_block}
Верни JSON:
{{
  "hooks": [
    {{
      "start_id": 12,
      "end_id": 12,
      "flavor": "funny"|"cringe"|"rage",
      "score": 0.9,
      "hook": "короткая подпись",
      "reason": "почему смешно или кринж"
    }}
  ]
}}

Реплики:
{body}
"""

SHORT_PROMPT = """Ты монтируешь YouTube Short (вертикальное видео ≤ {max_sec:.0f} с) из уже собранного хайлайта.

Холодное открытие (хуки) УЖЕ в шортсе, {hooks_sec:.1f} с. Их нельзя удлинять и нельзя менять.
После хуков нужен ОДИН кусок kind=story — затравка: зритель понимает, о чём речь, и хочет продолжение в полном хайлайте.
Не бери funny/rage/clutch/drama — вспышки уже были в холодном старте.
Не спойлери финал длинной истории. Мысль ЗАКОНЧЕНА (целые start_id–end_id), не обрыв на полуслове.
Можно взять не начало истории, а пик / завязку / цельную интересную мысль ВНУТРИ выбранной story.
Длина story ≈ {remain:.1f} с (минимум {min_story:.0f} с, максимум {remain:.1f} с). Только id из списка story.
НЕ бери моменты из первых {skip_min:.0f} минут стрима — там часто вступление без вебки.

Хайлайт: {source_title}
Канал: {uploader}
Title хайлайта: {hl_title}

Хуки (уже в шортсе):
{hooks_block}

Story-клипы хайлайта и их реплики:
{stories_block}

Верни JSON:
{{
  "title": "заголовок шортса ≤ 100 символов, не копия title хайлайта",
  "cover_lines": ["2–5 слов", "ещё 2–5 слов"],
  "description": "2–4 коротких предложения без таймкодов, без глав и без URL (ссылку на хайлайт подставит монтаж). В конце хештеги, обязательно #Shorts",
  "cta": "1 строка ≤ 42 символа НА ЭКРАН шортса: deadpan/ирония, обязательно смысл «продолжение в хайлайте» и «ссылка в описании». Без URL, без эмодзи, без CAPS",
  "cta_place": "seam",
  "start_id": 120,
  "end_id": 135,
  "reason": "почему это хорошая затравка"
}}
cta_place: seam — полоска между вебкой и игрой; low — низ кадра над кнопками YouTube.
cta не копирует title. Примеры тона: «дальше в хайлайте — ссылка в описании», «полный разбор в хайлайте, тык в описание».
"""

REDUCE_MIX = """Ты монтируешь ОДИН хайлайт русскоязычного стрима.

Тон: андерграунд, антихайп, ирония, постирония. Не ора-CAPS кликбейт и не спокойный подкаст.
Основа — ИСТОРИИ стримера (свои слова, speech_kind=original). Плюс самые яркие ВСПЫШКИ: ор, ржака, панчлайн, тильт.
Вспышки — не больше ~25% хронометража середины. Не вставляй вспышку в середину незаконченной истории.
Не бери: чтение чата без реакции, диалоги/VO игры, NPC, гринд.

Приветствие и прощание добавятся отдельно — НЕ включай их в clips.

История = ОДИН сюжет, один clip start_id–end_id до конца мысли (чаще 1.5–5 мин, максимум ~6). Не склеивай разные темы в один clip, даже если они идут подряд. Не пиши несколько хуков через точку с запятой. Нельзя оборвать на «и короче я ему говорю».
Вспышка = короткий законченный кусок (часто 8–40 сек), kind=funny|rage|clutch|drama.

Собери СЕРЕДИНУ на {target_min} минут (допустимо {min_min}–{max_min}). Нужно НЕСКОЛЬКО отдельных историй (обычно 5–10), а не 2 длинных куска. Хронометраж набирай ЧИСЛОМ историй: лучше шесть по 3–5 минут, чем две по 9. Короткая законченная история (1.5–3 мин) лучше, чем пропуск.

Верни JSON:
{{
  "title": "deadpan/ироничный заголовок 40–70 символов, скорее lowercase, без CAPS-оры, НЕ копия названия стрима",
  "title_alt": ["ещё суше", "второй вариант"],
  "cover_lines": ["2–5 слов", "ещё 2–5 слов"],
  "description": "ирония, БЕЗ таймкодов (их проставит монтаж)",
  "tags": ["тег1", "тег2"],
  "thumbnail_id": 15,
  "clips": [
    {{
      "start_id": 10,
      "end_id": 40,
      "kind": "story",
      "score": 0.9,
      "hook": "...",
      "reason": "..."
    }}
  ]
}}

cover_lines — две короткие строки на превью, не весь title, без жёлтого кликбейта.
thumbnail_id — id реплики с лицом/эмоцией из выбранных клипов.
Клипы не пересекаются сильно. Не обрывай мысль.

Стрим: {source_title}
Канал: {uploader}
{skip_block}
Кандидаты:
{body}
"""

REDUCE_HYPE = """Ты монтируешь ВАЙРАЛЬНЫЙ хайлайт русскоязычного стрима (режим hype).

Из кандидатов собери СЕРЕДИНУ на {target_min} минут (допустимо {min_min}–{max_min}). Приветствие и прощание добавятся отдельно — НЕ включай их сюда.
Приоритет: тильт, ржака, клатч, драма, панчлайн, спор с чатом. Разнообразие. Короткие куски ок, но каждая мысль ЗАКОНЧЕНА (целые start_id–end_id).

Стример vs игра: только речь стримера.

Верни JSON:
{{
  "title": "кликбейт 40–70 символов, CAPS на ударных словах, по-русски, НЕ копия названия стрима",
  "title_alt": ["ещё жёстче", "второй вариант"],
  "cover_lines": ["2–5 СЛОВ", "2–5 СЛОВ"],
  "description": "хук, БЕЗ таймкодов (их проставит монтаж)",
  "tags": ["тег1", "тег2"],
  "thumbnail_id": 15,
  "clips": [
    {{
      "start_id": 10,
      "end_id": 18,
      "kind": "rage",
      "score": 0.9,
      "hook": "...",
      "reason": "..."
    }}
  ]
}}

cover_lines — две короткие ора-строки на превью, не весь title.
thumbnail_id — id реплики с пиком эмоции из выбранных клипов.
Клипы не пересекаются сильно. Не обрывай рассказ на полуслове.

Стрим: {source_title}
Канал: {uploader}
{skip_block}
Кандидаты:
{body}
"""

REDUCE_STORIES = """Ты монтируешь РАЗГОВОРНЫЙ сборник историй русскоязычного стрима (режим stories).

Нужно: какие истории рассказал стример, что с ним произошло, личные монологи, ответы чату «по делу». Не вайральные гаги и не игровой экшен ради экшена.
Приветствие и прощание добавятся отдельно — НЕ включай их в clips.

Одна история = ОДИН сюжет, один clip start_id–end_id до конца мысли/панчлайна (чаще 1.5–5 мин, максимум ~6). Не склеивай разные темы в один clip. Не пиши несколько хуков через точку с запятой. Нельзя нарезать рассказ на шутки. Нельзя оборвать на «и короче я ему говорю».

Собери СЕРЕДИНУ на {target_min} минут (допустимо {min_min}–{max_min}) из НЕСКОЛЬКИХ отдельных историй (обычно 5–10). Хронометраж набирай числом историй, не двумя кусками по 8–10 минут. Короткая законченная история лучше, чем пропуск.

Верни JSON:
{{
  "title": "спокойный заголовок про истории со стрима, без ора и CAPS-кликбейта",
  "title_alt": ["вариант 2", "вариант 3"],
  "cover_lines": ["ИСТОРИИ СО СТРИМА", "тема в 2–5 слов"],
  "description": "о чём сборник, БЕЗ таймкодов (их проставит монтаж)",
  "tags": ["тег1", "тег2"],
  "thumbnail_id": 15,
  "clips": [
    {{
      "start_id": 10,
      "end_id": 40,
      "kind": "story",
      "score": 0.9,
      "hook": "о чём история",
      "reason": "..."
    }}
  ]
}}

Стрим: {source_title}
Канал: {uploader}
{skip_block}
Кандидаты:
{body}
"""


def find_bookends(
    utterances: list[Utterance],
    skip_topics: list[str] | None = None,
    avoid_topics: list[str] | None = None,
) -> tuple[HighlightClip | None, HighlightClip | None]:
    if not utterances:
        return None, None
    t0 = utterances[0].start
    t1 = utterances[-1].end
    head = [
        u
        for u in utterances
        if u.start <= t0 + GREETING_WINDOW_SEC and (u.role in {"streamer", "unknown"} or not u.role)
    ]
    tail = [
        u
        for u in utterances
        if u.end >= t1 - FAREWELL_WINDOW_SEC and (u.role in {"streamer", "unknown"} or not u.role)
    ]
    if not head:
        head = utterances[: min(40, len(utterances))]
    if not tail:
        tail = utterances[max(0, len(utterances) - 40) :]
    data = _gemini_json(
        BOOKEND_PROMPT.format(
            head=_esc(_format_utterances(head)),
            tail=_esc(_format_utterances(tail)),
            skip_block=skip_prompt_block(skip_topics or [], avoid_topics or []),
        ),
        temperature=0.2,
    )
    greeting = _bookend_clip(data.get("greeting"), utterances, kind="greeting")
    farewell = _bookend_clip(data.get("farewell"), utterances, kind="farewell")
    if greeting is None:
        greeting = _fallback_edge_clip(utterances, edge="start")
    if farewell is None:
        farewell = _fallback_edge_clip(utterances, edge="end")
    return greeting, farewell


_HOOK_KEYWORDS = (
    "сосал",
    "обосрал",
    "обосрался",
    "кринж",
    "дебил",
    "монитор",
    "разобью",
    "нахуй",
    "пиздец",
    "стыдно",
    "обосра",
)


def find_hooks(
    utterances: list[Utterance],
    candidates: list[Candidate] | None = None,
    skip_topics: list[str] | None = None,
    avoid_topics: list[str] | None = None,
) -> list[HighlightClip]:
    banned = list(skip_topics or []) + list(avoid_topics or [])
    pool = _hook_pool(utterances, candidates or [], banned)
    if not pool:
        return []
    data: dict[str, Any] = {}
    try:
        data = _gemini_json(
            HOOK_PROMPT.format(
                body=_esc(_format_utterances(pool)),
                skip_block=skip_prompt_block(skip_topics or [], avoid_topics or []),
            ),
            temperature=0.75,
        )
    except Exception:
        data = {}
    hooks = _hooks_from_response(data, utterances)
    if not hooks:
        hooks = _fallback_hooks(pool)
    return _cap_hooks_total(hooks)


def pick_short_moment(
    highlight: HighlightMeta,
    utterances: list[Utterance],
    *,
    uploader: str = "",
) -> ShortPlan:
    """Second Gemini call: story teaser after the same cold-open hooks."""
    hooks = [c for c in highlight.clips if c.kind == "hook"]
    stories = _short_story_pool(highlight.clips)
    hooks_sec = sum(h.duration for h in hooks)
    remain = max(0.0, SHORT_MAX_SEC - hooks_sec - SHORT_CONCAT_PAD)
    video_id = highlight.video_id or ""
    stream_url = f"https://www.youtube.com/watch?v={video_id}" if video_id else ""
    plan = ShortPlan(
        title="",
        description="",
        cover_lines=[],
        hooks=hooks,
        story=None,
        hooks_sec=hooks_sec,
        remain_sec=remain,
        video_id=video_id,
        source_title=highlight.source_title or "",
        stream_url=stream_url,
    )
    story: HighlightClip | None = None
    data: dict[str, Any] = {}
    if stories and remain >= SHORT_MIN_STORY_SEC:
        try:
            data = _gemini_json(
                SHORT_PROMPT.format(
                    max_sec=SHORT_MAX_SEC,
                    hooks_sec=hooks_sec,
                    remain=remain,
                    min_story=SHORT_MIN_STORY_SEC,
                    skip_min=SHORT_SKIP_START_SEC / 60.0,
                    source_title=_esc(highlight.source_title or ""),
                    uploader=_esc(uploader or ""),
                    hl_title=_esc(highlight.title or ""),
                    hooks_block=_esc(_format_short_hooks(hooks)),
                    stories_block=_esc(_format_short_stories(stories, utterances)),
                ),
                temperature=0.55,
            )
        except Exception:
            data = {}
        story = _story_from_short_response(data, stories, utterances, remain)
        if story is None:
            story = _fallback_short_story(stories, utterances, remain)
    plan.story = story
    plan.title = _clip_short_title(str(data.get("title") or "").strip()) or _default_short_title(
        highlight, story
    )
    cover = [str(x).strip() for x in (data.get("cover_lines") or []) if str(x).strip()]
    while len(cover) < 2:
        cover.append(story.hook[:28] if story and story.hook else "шортс")
    plan.cover_lines = cover[:2]
    plan.reason = str(data.get("reason") or (story.reason if story else ""))
    plan.description = _short_description(
        str(data.get("description") or "").strip(),
        highlight=highlight,
        story=story,
        highlight_yt_id="",
    )
    plan.cta = _short_cta(str(data.get("cta") or ""))
    plan.cta_place = _short_cta_place(str(data.get("cta_place") or ""))
    return plan


def _short_story_pool(clips: list[HighlightClip]) -> list[HighlightClip]:
    stories = [c for c in clips if c.kind == "story"]
    late = [c for c in stories if c.start >= SHORT_SKIP_START_SEC]
    if late:
        return late
    if not stories:
        return []
    ordered = sorted(stories, key=lambda c: c.start)
    cut = max(1, len(ordered) // 2)
    return ordered[cut:] or ordered[-1:]


def _format_short_hooks(hooks: list[HighlightClip]) -> str:
    if not hooks:
        return "(хуков нет — шортс начнётся со story)"
    lines = []
    for h in hooks:
        lines.append(
            f"- [{h.flavor or 'funny'}] {format_ts_short(h.start)}–{format_ts_short(h.end)} "
            f"({h.duration:.1f}s) {h.hook}"
        )
    return "\n".join(lines)


def _format_short_stories(
    stories: list[HighlightClip], utterances: list[Utterance]
) -> str:
    blocks: list[str] = []
    for i, clip in enumerate(stories):
        head = (
            f"### story #{i} {format_ts_short(clip.start)}–{format_ts_short(clip.end)} "
            f"({clip.duration:.0f}s) hook={clip.hook}\n"
            f"  reason: {clip.reason}"
        )
        uts = [
            u
            for u in utterances
            if u.end >= clip.start and u.start <= clip.end
        ]
        body = _format_utterances(uts) if uts else "(нет реплик)"
        blocks.append(head + "\n" + body)
    text = "\n\n".join(blocks)
    if len(text) > 180_000:
        text = text[:180_000]
    return text


def _story_from_short_response(
    data: dict[str, Any],
    stories: list[HighlightClip],
    utterances: list[Utterance],
    remain: float,
) -> HighlightClip | None:
    start_id = data.get("start_id")
    end_id = data.get("end_id")
    times = None
    if isinstance(start_id, int) and isinstance(end_id, int):
        times = _ids_to_times(start_id, end_id, utterances)
    if times is None:
        return None
    start, end = times
    if start < SHORT_SKIP_START_SEC:
        return None
    parent = _parent_story(stories, start, end)
    if parent is None:
        return None
    return _fit_story_window(
        parent,
        utterances,
        start,
        end,
        remain,
        hook=str(data.get("reason") or parent.hook),
        reason=str(data.get("reason") or parent.reason),
    )


def _fallback_short_story(
    stories: list[HighlightClip],
    utterances: list[Utterance],
    remain: float,
) -> HighlightClip | None:
    if not stories:
        return None
    parent = max(stories, key=lambda c: (c.score, c.start, c.duration))
    return _fit_story_window(
        parent,
        utterances,
        parent.start,
        min(parent.end, parent.start + remain),
        remain,
        hook=parent.hook,
        reason=parent.reason or "затравка с начала лучшей истории",
    )


def _parent_story(
    stories: list[HighlightClip], start: float, end: float
) -> HighlightClip | None:
    mid = (start + end) / 2
    covering = [s for s in stories if s.start - 0.25 <= mid <= s.end + 0.25]
    if covering:
        return covering[0]
    best: HighlightClip | None = None
    best_ov = 0.0
    for s in stories:
        ov = min(s.end, end) - max(s.start, start)
        if ov > best_ov:
            best_ov = ov
            best = s
    if best is not None and best_ov >= 1.0:
        return best
    return None


def _fit_story_window(
    parent: HighlightClip,
    utterances: list[Utterance],
    start: float,
    end: float,
    remain: float,
    *,
    hook: str,
    reason: str,
) -> HighlightClip | None:
    start = max(parent.start, min(start, parent.end - 0.4))
    end = min(parent.end, max(end, start + 0.4))
    start, end = snap_range(
        utterances, start, end, stories=False, silence_tail=False
    )
    start = max(parent.start, start)
    end = min(parent.end, end)
    if end <= start:
        return None
    uts = [
        u
        for u in utterances
        if u.end > start + 0.05 and u.start < end - 0.05
    ]
    if uts:
        start = max(parent.start, uts[0].start)
        end = min(parent.end, uts[-1].end)
        while uts and (end - start) > remain + 0.05:
            uts = uts[:-1]
            if not uts:
                break
            end = min(parent.end, uts[-1].end)
    else:
        end = min(end, start + remain)
    if end - start < min(SHORT_MIN_STORY_SEC, remain) * 0.6:
        end = min(parent.end, start + min(remain, parent.duration))
    if end - start < 1.0:
        return None
    if end - start > remain:
        end = start + remain
    return HighlightClip(
        start=start,
        end=end,
        kind="story",
        score=parent.score,
        hook=hook or parent.hook,
        reason=reason or parent.reason,
        complete=True,
        protected=False,
        flavor=parent.flavor,
        edge_text=edge_text(utterances, start, end),
    )


def _short_cta(raw: str) -> str:
    text = re.sub(r"https?://\S+", "", raw or "", flags=re.I)
    text = re.sub(r"\s+", " ", text).strip(" .")
    text = text.lower()
    if len(text) > 56:
        cut = text[:56]
        text = cut.rsplit(" ", 1)[0] if " " in cut else cut
    blob = text
    has_hl = "хайлайт" in blob or "highlight" in blob
    has_link = "описан" in blob or "ссылк" in blob
    if not text or not has_hl:
        return SHORT_CTA_DEFAULT
    if not has_link:
        text = text.rstrip(" .,") + " — ссылка в описании"
        if len(text) > 56:
            return SHORT_CTA_DEFAULT
    return text


def _short_cta_place(raw: str) -> str:
    p = (raw or "").strip().lower()
    if p in {"low", "bottom", "низ", "внизу"}:
        return "low"
    return "seam"


def _clip_short_title(title: str) -> str:
    t = (title or "").strip()
    return t[:100]


def _default_short_title(highlight: HighlightMeta, story: HighlightClip | None) -> str:
    if story and story.hook:
        return story.hook.strip()[:100]
    t = (highlight.title or "шортс со стрима").strip()
    return t[:100]


def _short_description(
    prose: str,
    *,
    highlight: HighlightMeta,
    story: HighlightClip | None,
    highlight_yt_id: str = "",
) -> str:
    text = (prose or "").strip()
    if not text:
        hook = (story.hook if story else highlight.title) or "момент со стрима"
        text = f"{hook.rstrip('.')}. Полный хайлайт — на канале."
    if "#short" not in text.lower():
        text = text.rstrip() + "\n\n" + SHORT_HASHTAGS
    return apply_short_highlight_link(text, highlight_yt_id)


def _hook_pool(
    utterances: list[Utterance],
    candidates: list[Candidate],
    skip_topics: list[str] | None = None,
) -> list[Utterance]:
    spans = [
        (c.start, c.end)
        for c in candidates
        if any(k in {"funny", "rage", "drama", "clutch"} for k in (c.kinds or []))
    ]
    scored: list[tuple[float, Utterance]] = []
    for u in utterances:
        if u.role not in {"streamer", "unknown", ""}:
            continue
        if (u.speech_kind or "original") in {"game_vo", "chat_read"}:
            continue
        dur = u.end - u.start
        if dur < 0.6 or dur > 8.0:
            continue
        text = (u.text or "").strip()
        if len(text) < 4:
            continue
        if utterance_hits_topic(u, skip_topics or []):
            continue
        score = 0.15
        events = u.events or []
        if "laughter" in events:
            score += 0.35
        if "scream" in events:
            score += 0.3
        low = text.lower()
        if any(k in low for k in _HOOK_KEYWORDS):
            score += 0.45
        if "сосал" in low:
            score += 0.5
        for a, b in spans:
            if u.start >= a - 0.5 and u.end <= b + 0.5:
                score += 0.25
                break
        if dur <= 4.0:
            score += 0.1
        scored.append((score, u))
    scored.sort(key=lambda x: (-x[0], x[1].start))
    picked: list[Utterance] = []
    seen: set[int] = set()
    for score, u in scored:
        if u.id in seen:
            continue
        if score >= 0.4 or len(picked) < 40:
            picked.append(u)
            seen.add(u.id)
        if len(picked) >= 48:
            break
    picked.sort(key=lambda u: u.start)
    return picked


def _hooks_from_response(data: dict[str, Any], utterances: list[Utterance]) -> list[HighlightClip]:
    raw_list = data.get("hooks") if isinstance(data, dict) else None
    if not isinstance(raw_list, list):
        return []
    out: list[HighlightClip] = []
    seen: set[int] = set()
    for raw in raw_list:
        if not isinstance(raw, dict):
            continue
        clip = _clip_from_ids({**raw, "kind": "hook"}, utterances)
        if not clip:
            continue
        flavor = str(raw.get("flavor") or "funny").lower()
        if flavor not in {"funny", "cringe", "rage"}:
            flavor = "funny"
        clip.kind = "hook"
        clip.protected = True
        clip.flavor = flavor
        if clip.reason:
            clip.reason = f"{flavor}: {clip.reason}"
        else:
            clip.reason = flavor
        key = int(round(clip.start * 10))
        if key in seen:
            continue
        seen.add(key)
        out.append(clip)
    return out


def _fallback_hooks(pool: list[Utterance]) -> list[HighlightClip]:
    ranked = sorted(pool, key=lambda u: _fallback_hook_score(u), reverse=True)
    out: list[HighlightClip] = []
    flavors = ("funny", "cringe", "rage", "funny", "cringe", "funny", "rage", "funny")
    for i, u in enumerate(ranked[:8]):
        flavor = flavors[i % len(flavors)]
        low = (u.text or "").lower()
        if "сосал" in low or "обосрал" in low or "стыдно" in low:
            flavor = "cringe"
        elif any(w in low for w in ("монитор", "разобью", "нахуй", "пиздец")):
            flavor = "rage"
        out.append(
            HighlightClip(
                start=u.start,
                end=u.end,
                kind="hook",
                score=min(1.0, 0.55 + _fallback_hook_score(u) * 0.2),
                hook=(u.text or "")[:60],
                reason=f"{flavor}: эвристика холодного открытия",
                complete=True,
                protected=True,
                flavor=flavor,
                edge_text={"start": (u.text or "")[:80], "end": (u.text or "")[-80:]},
            )
        )
    return out


def _fallback_hook_score(u: Utterance) -> float:
    score = 0.2
    low = (u.text or "").lower()
    if "сосал" in low:
        score += 1.0
    if any(k in low for k in _HOOK_KEYWORDS):
        score += 0.4
    if u.events:
        score += 0.3
    dur = u.end - u.start
    if 1.0 <= dur <= 4.0:
        score += 0.2
    return score


def _cap_hooks_total(hooks: list[HighlightClip]) -> list[HighlightClip]:
    out: list[HighlightClip] = []
    total = 0.0
    for clip in hooks:
        dur = clip.duration
        if total >= HOOK_MAX_TOTAL:
            break
        if out and total + dur > HOOK_MAX_TOTAL:
            break
        out.append(clip)
        total += dur
        if len(out) >= 8 and total >= HOOK_MIN_TOTAL:
            break
    return out


def _bookend_clip(raw: Any, utterances: list[Utterance], *, kind: str) -> HighlightClip | None:
    if not raw or not isinstance(raw, dict):
        return None
    clip = _clip_from_ids({**raw, "kind": kind, "score": float(raw.get("score") or 0.99)}, utterances)
    if not clip:
        return None
    start, end = snap_bookend(
        utterances,
        clip.start,
        clip.end,
        max_sec=GREETING_MAX_SEC if kind == "greeting" else FAREWELL_MAX_SEC,
    )
    clip.start, clip.end = start, end
    clip.kind = kind
    clip.protected = True
    clip.score = max(clip.score, 0.99)
    return clip


def _fallback_edge_clip(utterances: list[Utterance], *, edge: str) -> HighlightClip | None:
    pool = [u for u in utterances if u.role == "streamer"] or utterances
    if not pool:
        return None
    if edge == "start":
        u = pool[0]
        end_u = pool[min(3, len(pool) - 1)]
        kind = "greeting"
        hook = "приветствие стрима"
        max_sec = GREETING_MAX_SEC
    else:
        u = pool[max(0, len(pool) - 4)]
        end_u = pool[-1]
        kind = "farewell"
        hook = "прощание стрима"
        max_sec = FAREWELL_MAX_SEC
    start, end = snap_bookend(utterances, u.start, end_u.end, max_sec=max_sec)
    return HighlightClip(
        start=start,
        end=end,
        kind=kind,
        score=0.95,
        hook=hook,
        reason="эвристика края стрима",
        complete=True,
        protected=True,
        edge_text={
            "start": u.text[:80],
            "end": end_u.text[-80:],
        },
    )


def map_candidates(
    utterances: list[Utterance],
    *,
    on_progress=None,
    skip_topics: list[str] | None = None,
    avoid_topics: list[str] | None = None,
) -> list[Candidate]:
    windows = _windows(utterances)
    found: list[Candidate] = []
    skip_block = skip_prompt_block(skip_topics or [], avoid_topics or [])
    for i, window in enumerate(windows):
        if on_progress:
            on_progress(i + 1, len(windows))
        body = _format_utterances(window)
        data = _gemini_json(
            MAP_PROMPT.format(body=_esc(body), skip_block=skip_block),
            temperature=0.4,
        )
        for raw in data.get("candidates") or []:
            cand = _candidate_from_ids(raw, utterances)
            if cand:
                found.append(cand)
        time.sleep(6.5)
    return _merge_candidates(found)


def reduce_highlight(
    utterances: list[Utterance],
    candidates: list[Candidate],
    *,
    mode: Mode,
    target_min: int,
    min_min: int,
    max_min: int,
    source_title: str,
    uploader: str,
    skip_topics: list[str] | None = None,
    avoid_topics: list[str] | None = None,
) -> HighlightMeta:
    body = _format_candidates(candidates, utterances)
    safe_title = source_title.replace("{", "(").replace("}", ")")
    safe_uploader = uploader.replace("{", "(").replace("}", ")")
    skip_block = skip_prompt_block(skip_topics or [], avoid_topics or [])
    if mode == "hype":
        prompt = REDUCE_HYPE.format(
            target_min=target_min,
            min_min=min_min,
            max_min=max_min,
            source_title=safe_title,
            uploader=safe_uploader,
            body=_esc(body),
            skip_block=skip_block,
        )
        temperature = 0.85
    elif mode == "stories":
        prompt = REDUCE_STORIES.format(
            target_min=target_min,
            min_min=min_min,
            max_min=max_min,
            source_title=safe_title,
            uploader=safe_uploader,
            body=_esc(body),
            skip_block=skip_block,
        )
        temperature = 0.45
    else:
        prompt = REDUCE_MIX.format(
            target_min=target_min,
            min_min=min_min,
            max_min=max_min,
            source_title=safe_title,
            uploader=safe_uploader,
            body=_esc(body),
            skip_block=skip_block,
        )
        temperature = 0.7
    data = _gemini_json(prompt, temperature=temperature)
    clips = []
    for raw in data.get("clips") or []:
        clip = _clip_from_ids(raw, utterances)
        if clip:
            clips.append(clip)
    if not clips:
        raise RuntimeError(f"Gemini не выбрал клипы для режима {mode}.")
    thumb_id = data.get("thumbnail_id")
    thumb_t = clips[0].start + min(3.0, clips[0].duration / 2)
    if isinstance(thumb_id, int) and 0 <= thumb_id < len(utterances):
        thumb_t = (utterances[thumb_id].start + utterances[thumb_id].end) / 2
    cover_lines = [str(x).strip() for x in (data.get("cover_lines") or []) if str(x).strip()]
    while len(cover_lines) < 2:
        cover_lines.append("ну да" if mode == "mix" else ("ХАЙЛАЙТ" if mode == "hype" else "ИСТОРИИ"))
    title = str(data.get("title") or "").strip() or (
        "опять этот стрим" if mode == "mix" else (
            "ЛУЧШИЕ МОМЕНТЫ СТРИМА" if mode == "hype" else "Истории со стрима"
        )
    )
    return HighlightMeta(
        mode=mode,
        title=title[:120],
        title_alt=[str(x) for x in (data.get("title_alt") or [])][:4],
        cover_lines=cover_lines[:2],
        description=str(data.get("description") or "").strip(),
        tags=[str(x) for x in (data.get("tags") or [])][:20],
        thumbnail_start=float(thumb_t),
        clips=clips,
        source_title=source_title,
    )


def _windows(utterances: list[Utterance]) -> list[list[Utterance]]:
    if not utterances:
        return []
    t_end = utterances[-1].end
    start = utterances[0].start
    out: list[list[Utterance]] = []
    while start < t_end:
        end = start + WINDOW_SEC
        batch = [u for u in utterances if u.end >= start and u.start <= end]
        if batch:
            out.append(batch)
        nxt = start + WINDOW_SEC - WINDOW_OVERLAP
        if nxt <= start:
            break
        start = nxt
        if start >= t_end:
            break
    return out


def _format_utterances(batch: list[Utterance]) -> str:
    lines = []
    for u in batch:
        role = u.role or "unknown"
        sp = u.speaker or "unknown"
        ev = ",".join(u.events) if u.events else "-"
        sk = u.speech_kind or "original"
        lines.append(
            f"[{u.id}] role={role} speaker={sp} speech={sk} "
            f"{format_ts_short(u.start)}-{format_ts_short(u.end)} "
            f"events={ev} | {u.text}"
        )
    text = "\n".join(lines)
    if len(text) > 120_000:
        text = text[:120_000]
    return text


def _format_candidates(cands: list[Candidate], utterances: list[Utterance]) -> str:
    lines = []
    for i, c in enumerate(cands):
        snippet = _snippet(utterances, c.start, c.end)
        kinds = ",".join(c.kinds)
        kinds_hint = _speech_hint(utterances, c.start, c.end)
        lines.append(
            f"#{i} ids={c.start_id}-{c.end_id} {format_ts_short(c.start)}-{format_ts_short(c.end)} "
            f"score={c.score:.2f} kinds={kinds} speech={kinds_hint} hook={c.hook}\n"
            f"  reason: {c.reason}\n  text: {snippet}"
        )
    text = "\n".join(lines)
    if len(text) > 200_000:
        text = text[:200_000]
    return text


def _speech_hint(utterances: list[Utterance], start: float, end: float) -> str:
    kinds: list[str] = []
    for u in utterances:
        if u.end < start or u.start > end:
            continue
        k = u.speech_kind or "original"
        if k not in kinds:
            kinds.append(k)
    return ",".join(kinds) or "original"


def _snippet(utterances: list[Utterance], start: float, end: float, limit: int = 400) -> str:
    parts = [u.text for u in utterances if u.end >= start and u.start <= end]
    text = " ".join(parts)
    if len(text) > limit:
        return text[: limit // 2] + " … " + text[-limit // 2 :]
    return text


def _ids_to_times(start_id: int, end_id: int, utterances: list[Utterance]) -> tuple[float, float] | None:
    by_id = {u.id: u for u in utterances}
    if start_id not in by_id or end_id not in by_id:
        return None
    a, b = by_id[start_id], by_id[end_id]
    if b.end < a.start:
        a, b = b, a
    return a.start, b.end


def _candidate_from_ids(raw: dict[str, Any], utterances: list[Utterance]) -> Candidate | None:
    start_id = raw.get("start_id")
    end_id = raw.get("end_id")
    times = None
    if isinstance(start_id, int) and isinstance(end_id, int):
        times = _ids_to_times(start_id, end_id, utterances)
    if times is None:
        try:
            times = (float(raw["start"]), float(raw["end"]))
        except (KeyError, TypeError, ValueError):
            return None
    start, end = times
    if end <= start:
        return None
    kinds = raw.get("kinds") or []
    if isinstance(kinds, str):
        kinds = [kinds]
    score = float(raw.get("score") or 0.5)
    score = min(1.0, max(0.0, score))
    return Candidate(
        start=start,
        end=end,
        score=score,
        kinds=[str(k) for k in kinds],
        reason=str(raw.get("reason") or ""),
        hook=str(raw.get("hook") or ""),
        start_id=start_id if isinstance(start_id, int) else None,
        end_id=end_id if isinstance(end_id, int) else None,
    )


def _clip_from_ids(raw: dict[str, Any], utterances: list[Utterance]) -> HighlightClip | None:
    cand = _candidate_from_ids(raw, utterances)
    if not cand:
        return None
    kind = str(raw.get("kind") or (cand.kinds[0] if cand.kinds else "story"))
    flavor = str(raw.get("flavor") or "")
    return HighlightClip(
        start=cand.start,
        end=cand.end,
        kind=kind,
        score=cand.score,
        hook=cand.hook,
        reason=cand.reason,
        complete=True,
        protected=kind in {"greeting", "farewell", "hook"},
        flavor=flavor,
        edge_text={
            "start": (find_utterance_at(utterances, cand.start).text[:80] if find_utterance_at(utterances, cand.start) else ""),
            "end": (find_utterance_at(utterances, cand.end).text[-80:] if find_utterance_at(utterances, cand.end) else ""),
        },
    )


def _merge_candidates(cands: list[Candidate]) -> list[Candidate]:
    if not cands:
        return []
    ordered = sorted(cands, key=lambda c: c.start)
    out = [ordered[0]]
    for cand in ordered[1:]:
        prev = out[-1]
        if cand.start <= prev.end + NEIGHBOR_GAP:
            prev.end = max(prev.end, cand.end)
            prev.score = max(prev.score, cand.score)
            prev.kinds = list(dict.fromkeys(prev.kinds + cand.kinds))
            if cand.end_id is not None:
                prev.end_id = cand.end_id if prev.end_id is None else max(prev.end_id, cand.end_id)
            if cand.hook and cand.hook not in prev.hook:
                prev.hook = f"{prev.hook}; {cand.hook}".strip("; ")
        else:
            out.append(cand)
    return out


_logged_model = False


def _gemini_json(prompt: str, *, temperature: float) -> dict[str, Any]:
    global _logged_model
    client = genai.Client(api_key=gemini_api_key())
    last_err: Exception | None = None
    for model in gemini_models():
        use_temp = True
        for attempt in range(5):
            try:
                cfg_kwargs: dict[str, Any] = {"response_mime_type": "application/json"}
                if use_temp:
                    cfg_kwargs["temperature"] = temperature
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(**cfg_kwargs),
                )
                text = (response.text or "").strip()
                data = parse_json_loose(text)
                if not isinstance(data, dict):
                    raise ValueError("Gemini вернул не объект JSON")
                if not _logged_model:
                    print(f"Gemini: {model}")
                    _logged_model = True
                return data
            except Exception as exc:
                last_err = exc
                msg = str(exc).lower()
                if use_temp and any(
                    w in msg for w in ("temperature", "sampling", "thinking_level", "not supported")
                ):
                    use_temp = False
                    continue
                if "429" in msg or "resource exhausted" in msg or "quota" in msg:
                    sleep_backoff(attempt, base=8.0)
                    continue
                if "not found" in msg or ("invalid" in msg and "model" in msg):
                    break
                sleep_backoff(attempt, base=3.0)
        continue
    raise RuntimeError(f"Gemini не ответил: {last_err}")
