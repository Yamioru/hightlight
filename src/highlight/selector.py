from __future__ import annotations

import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from google.genai import types

from highlight.config import (
    BOOKEND_KINDS,
    FAREWELL_MAX_SEC,
    FAREWELL_WINDOW_SEC,
    GREETING_MAX_SEC,
    GREETING_WINDOW_SEC,
    HOOK_CLIP_MAX,
    HOOK_MAX_TOTAL,
    HOOK_MIN_TOTAL,
    NEIGHBOR_GAP,
    SHORT_CONCAT_PAD,
    SHORT_COUNT_MAX,
    SHORT_COUNT_MIN,
    SHORT_COUNT_PREF,
    SHORT_CTA_MAX_CHARS,
    SHORT_CTA_MAX_WORDS,
    SHORT_HASHTAGS,
    SHORT_MAX_SEC,
    SHORT_MIN_STORY_SEC,
    SHORT_SKIP_START_SEC,
    WINDOW_OVERLAP,
    WINDOW_SEC,
    apply_short_highlight_link,
    check_cancelled,
    format_ts_short,
    gemini_map_concurrency,
    gemini_models,
    parse_json_loose,
    sleep_backoff,
)
from highlight.gemini_client import (
    api_key_id,
    block_pair,
    client_for,
    log_gemini_request,
    next_pair,
    note_key_swap,
    note_success,
    ready_pairs,
    resolve_keys,
    skip_missing_pair,
    wait_s_pairs,
)
from highlight.gemini_limit import (
    classify_quota,
    sleep_until,
)
from highlight.models import (
    Candidate,
    HighlightClip,
    HighlightMeta,
    Mode,
    ShortPlan,
    Utterance,
)
from highlight.snap import (
    edge_text,
    find_utterance_at,
    locate_quote,
    snap_bookend,
    snap_range,
    split_hook_phrases,
)
from highlight.topics import hook_examples_block, skip_prompt_block, utterance_hits_topic


def _esc(text: str) -> str:
    return text.replace("{", "{{").replace("}", "}}")


GAME_DETECT_PROMPT = """Определи, в какую видеоигру играет стример на этом ролике.

Название: {title}
Категория YouTube: {category}
Теги источника: {tags}
Описание:
{description}

Верни JSON:
{{"game":"официальное или общепринятое имя","game_en":"English official name"}}

Если Just Chatting / IRL / подкаст / нет игры — оба поля пустые строки.
Не выдумывай. Если в названии в [] или | указана игра — бери её.
Пиши конкретное имя (Dota 2, Disco Elysium, The Life and Suffering of Prince Jerian), не жанр.
"""


def detect_stream_game(
    *,
    title: str,
    tags: list[str] | tuple[str, ...] | None = None,
    description: str = "",
    category_name: str = "",
) -> tuple[str, str]:
    """Official game name (RU/common, English) or empty strings."""
    data = _gemini_json(
        GAME_DETECT_PROMPT.format(
            title=_esc(title or ""),
            category=_esc(category_name or ""),
            tags=_esc(", ".join(str(x) for x in (tags or [])[:24])),
            description=_esc((description or "")[:1500]),
        ),
        temperature=0.1,
        label="game",
    )
    game = " ".join(str(data.get("game") or "").split()).strip()
    game_en = " ".join(str(data.get("game_en") or "").split()).strip()
    if game.casefold() in {"just chatting", "irl", "none", "n/a", "-"}:
        game = ""
    if game_en.casefold() in {"just chatting", "irl", "none", "n/a", "-"}:
        game_en = ""
    return game, game_en


MAP_PROMPT = """Ты редактор хайлайтов русскоязычных стримов (андерграунд / антихайп / ирония).

На входе — нумерованные реплики с таймкодами. Есть role=streamer/other и speech_kind:
- original — свои слова стримера
- chat_read — стример читает чат / повторяет чужое сообщение (это НЕ история)
- chat_reply — ответ на чат (можно как вспышку, если смешно/ор)
- game_vo — игра, NPC, туториал, чужой VO (НИКОГДА не история стримера)

Игнорируй гринд, AFK, лут/смерти без реакции стримера, голое чтение чата, речь игры.

Нужны: (1) истории/монологи стримера (speech_kind=original), (2) яркие вспышки — смешная/кринжовая/тильтовая ФРАЗА стримера.
laughter/scream в events — только бонус к уже смешному тексту. Не делай клип из одного смеха, крика или тишины без слов.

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
- funny/rage — по словам стримера. Смех/ор рядом усиливают, но без фразы кандидата нет.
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

Это ОТДЕЛЬНО от историй середины. Нужны фразы, ВЫРВАННЫЕ из контекста: смешно УСЛЫШАТЬ, кринжово, стыдно, абсурд на ровном месте.

Каждый [id] — это кусок ASR на ~20 секунд, НЕ одна фраза. Внутри «текст» и готовые «куски» a) b) c). Бери ОДИН короткий кусок (2–12 слов), не весь кирпич.

{examples_block}
НЕ собирай мемы. Не бери фразу только потому что это тренд. Нужно то, что смешно или кринжово, когда ЭТОТ стример это говорит — самосожжение, неловкость, тильт, панчлайн из его контекста.

Смесь вкусов:
- funny — панчлайн, самоирония, абсурд
- cringe — неловкость, странное признание, «зачем он это сказал» (хотя бы 1–2, если есть)
- rage — короткий тильт / угроза монитору

Правила:
- Только id из списка. quote — точные слова из «текст» этого id (лучше скопируй кусок a/b/c).
- Одна вырванная фраза, не две соседние реплики и не весь 20-секундный кирпич.
- Каждая фраза закончена (не середина слова).
- Только живая речь: слышны слова. Смех/ор (events) — бонус к смешной фразе, сами по себе хук не являются.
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
      "part": "b",
      "quote": "я дебил блин",
      "flavor": "funny"|"cringe"|"rage",
      "score": 0.9,
      "hook": "я дебил блин",
      "reason": "почему смешно или кринж"
    }}
  ]
}}
part — буква куска (a/b/c), если берёшь её. quote и hook — одна и та же короткая фраза.

Реплики:
{body}
"""

SHORT_PROMPT = """Ты монтируешь набор YouTube Shorts из уже собранного хайлайта.

Выбери, сколько есть ПРЯМ супер-крутых отдельных шортсов по наполнению: минимум {count_min}, максимум {count_max}, лучше {count_pref}. Не дотягивай до трёх слабыми — лучше один огонь, чем три «норм». Каждый шортс — отдельный момент, зритель хочет досмотреть и открыть полный хайлайт.

Rank 1 — самый сильный. У него в начале будет холодное открытие (хуки) {hooks_sec:.1f} с; на story останется ≈ {remain:.1f} с (минимум {min_story:.0f} с).
Rank 2–4 — БЕЗ хуков, только story до {max_sec:.0f} с.

Не бери funny/rage/clutch/drama как основу — вспышки уже в холодном старте rank 1.
Не спойлери финал длинной истории. Мысль ЗАКОНЧЕНА (целые start_id–end_id), не обрыв на полуслове.
Можно взять не начало истории, а пик / завязку / цельную мысль ВНУТРИ выбранной story.
Окна НЕ пересекаются (разные истории или разные куски). Только id из списка story.
НЕ бери моменты из первых {skip_min:.0f} минут стрима — там часто вступление без вебки.

Хайлайт: {source_title}
Канал: {uploader}
Title хайлайта: {hl_title}

Хуки (только у rank 1):
{hooks_block}

Story-клипы хайлайта и их реплики:
{stories_block}

Верни JSON:
{{
  "shorts": [
    {{
      "rank": 1,
      "title": "заголовок ≤ 100 символов, не копия title хайлайта",
      "cover_lines": ["2–5 слов", "ещё 2–5 слов"],
      "description": "2–4 коротких предложения без таймкодов, без глав и без URL (ссылку на хайлайт подставит монтаж). В конце хештеги, обязательно #Shorts",
      "cta": "крючок НА ЭКРАН: интригующее предисловие, вопрос или обещание конкретного поворота ИМЕННО ЭТОГО момента. 4–7 слов, до 36 символов с пробелами — сжатая версия того же крючка, не пустой кликбейт. Не раскрывай панчлайн. Никаких обращённых к зрителю призывов: заходи, приходи, смотри, досмотри, переходи, подпишись, жми. Не приглашай на стрим или канал. Без рекламы, ссылок и эмодзи. Не копируй title",
      "cta_place": "seam",
      "start_id": 120,
      "end_id": 135,
      "reason": "почему это супер-шортс",
      "script": "2–8 предложений: связный пересказ ТОЛЬКО выбранных реплик, законченная мысль, без выдуманных фактов и без CTA"
    }}
  ]
}}
cta_place: seam — полоска ровно на стыке вебки и игры.
cta_place: seam — полоска ровно на стыке вебки и игры.
cta — это завязка ближайших секунд, как раньше: конкретный факт, странная деталь или вопрос по ЭТОМУ куску. Сожми мысль, не подменяй её шаблоном. Хорошо: «ОН ДУМАЛ, ЭТО ОБЫЧНЫЙ ВЫБОР», «ОДНА ФРАЗА ВСЁ ИЗМЕНИЛА», «ПОЧЕМУ ИГРА ЭТО ПОЗВОЛИЛА?», «ЧТО С МОЗГОМ ПРИ ПЕРЕГРУЗКЕ». Плохо: «ПОЧЕМУ ОН ЭТО СДЕЛАЛ?», «ЭТО БЫЛА НЕ ОШИБКА», «ВЫ НЕ ПОВЕРИТЕ», «СМОТРИ ДО КОНЦА». Не рекламируй канал и другие видео.
rank: 1 = лучший, дальше по убыванию силы.
script — речь, которая должна прозвучать в шортсе; не CTA и не title.
"""

SHORT_CANDIDATES_PROMPT = """Ты выбираешь TOP-10 моментов для будущих YouTube Shorts.

Нужны ровно {count} лучших НЕПЕРЕСЕКАЮЩИХСЯ моментов из готового хайлайта,
по убыванию силы. Каждый момент должен быть самостоятельным, понятным без
контекста и укладываться максимум в {max_sec:.0f} секунд. Не обрывай мысль.
Используй только id реплик из перечисленных клипов. Не бери greeting/farewell.

Хайлайт: {source_title}
Канал: {uploader}
Title хайлайта: {hl_title}

Клипы и реплики:
{stories_block}

Верни JSON:
{{
  "shorts": [
    {{
      "rank": 1,
      "title": "что произойдёт в шортсе, ≤100 символов. СТРОГО законченная, грамматически целая фраза, понятная сама по себе. Запрещён обрыв мысли: фраза не может заканчиваться союзом, предлогом или недоговорённым придаточным. Плохо: «Я НЕ ЗНАЛ ЧТО ОНА», «СО МНОЙ СЛЕДУЮЩИМ», «КОГДА ОН ЗАШЁЛ». Хорошо: «Я НЕ ЗНАЛ, ЧТО ОНА НАПИШЕТ», «СО МНОЙ СЛЕДУЮЩИМ ИГРОКОМ», «ЧТО ОН УВИДЕЛ В КОНЦЕ»",
      "cover_lines": ["2–5 слов", "ещё 2–5 слов"],
      "description": "2–4 предложения, в конце #Shorts",
      "cta": "интригующее предисловие или вопрос по содержанию ЭТОГО момента, 4–7 слов и до 36 символов: конкретная завязка, не универсальный кликбейт и не обрыв придаточного. Без панчлайна. Запрещены любые призывы зрителю («заходи», «приходи», «смотри», «переходи», «подпишись», «жми»), приглашение на стрим/канал, хайлайт и ссылки",
      "cta_place": "seam",
      "start_id": 120,
      "end_id": 135,
      "reason": "почему момент входит в TOP-10",
      "script": "2–8 предложений: связный пересказ ТОЛЬКО выбранных реплик, законченная мысль, без выдуманных фактов и без CTA"
    }}
  ]
}}

CTA должен заинтересовать тем, что произойдёт в самом шортсе. Пиши как раньше — живая конкретная завязка момента — только короче, чтобы фраза целиком влезла на полоску (до 36 символов). Хорошо: «ОН ДУМАЛ, ЭТО ОБЫЧНЫЙ ВЫБОР», «ОДНА ФРАЗА ВСЁ ИЗМЕНИЛА», «ПОЧЕМУ ИГРА ЭТО ПОЗВОЛИЛА?». Плохо: пустой кликбейт «ПОЧЕМУ ОН ЭТО СДЕЛАЛ?», «ЭТО ИЗМЕНИТ ВСЁ», «ВЫ НЕ ПОВЕРИТЕ», призывы «БОЛЬШЕ ИСТОРИЙ НА КАНАЛЕ», «СМОТРИ ДО КОНЦА», «ЗАХОДИ НА СТРИМЫ», «ПОДПИШИСЬ».
script — речь, которая должна прозвучать в шортсе; не CTA и не title.
"""

TOPIC_CUE_PROMPT = """Ты монтажёр хайлайта/шортса. Для каждого клипа даны мелкие куски речи (Whisper) по порядку и тема клипа.

Выбери непрерывный диапазон cue id, который относится к ЭТОЙ теме.

Правила:
- С краёв сними приветствия, прощания и чужую следующую тему (вопрос из чата, новая тема в конце — не включай).
- Край — строго граница предложения: last должен заканчиваться законченной фразой с точкой/вопросом/восклицанием, а не обрывом на полуслове; first должен начинаться с начала фразы, а не с её середины.
- Середину не дырявь: first..last — сплошной кусок, без выкидывания серединных реплик.
- Соседние куски (±1) нужны только как контекст края, не включай их в first/last, если они про другое.
- Если вся тема в одном куске — first=last=этот id.
- Если сомневаешься — почти весь диапазон, срежь только явно чужое по краям.

Клипы:
{body}

Верни JSON:
{{"clips":[{{"i":0,"first":2,"last":8}}]}}
i — индекс клипа (0-based). first/last — id кусков внутри этого клипа.
"""

REDUCE_MIX = """Ты монтируешь ОДИН хайлайт русскоязычного стрима.

Тон: андерграунд, антихайп, ирония, постирония. Не ора-CAPS кликбейт и не спокойный подкаст.
Основа — ИСТОРИИ стримера (свои слова, speech_kind=original). Плюс самые яркие ВСПЫШКИ: ор, ржака, панчлайн, тильт.
Вспышки — не больше ~25% хронометража середины. Не вставляй вспышку в середину незаконченной истории.
Не бери: чтение чата без реакции, диалоги/VO игры, NPC, гринд.

Приветствие и прощание добавятся отдельно — НЕ включай их в clips.

История = ОДИН сюжет, один clip start_id–end_id до конца мысли (чаще 1.5–5 мин, максимум ~6). Не склеивай разные темы в один clip, даже если они идут подряд. Не пиши несколько хуков через точку с запятой. Нельзя оборвать на «и короче я ему говорю».
Вспышка = короткий законченный кусок (часто 8–40 сек), kind=funny|rage|clutch|drama.

Сам выбери итоговую длину хайлайта от {min_min} до {max_min} минут по количеству действительно сильных моментов. Стремись примерно к {preferred_min} минутам — это длина готового ролика, не закладывай запас «на потом». Если сильного материала мало — ближе к {min_min}, не добивай проходным. Если много — можно до {max_min}, но не длиннее. Приветствие, прощание, хуки, заставка и переходы займут примерно {reserved_min:.1f} мин. Нужно НЕСКОЛЬКО отдельных историй (обычно 5–10), а не 2 длинных куска.

Верни JSON:
{{
  "title": "deadpan/ироничный заголовок 40–70 символов, скорее lowercase, без CAPS-оры, НЕ копия названия стрима",
  "title_alt": ["ещё суше", "второй вариант"],
  "cover_lines": ["2–5 слов", "ещё 2–5 слов"],
  "description": "ирония, БЕЗ таймкодов (их проставит монтаж)",
  "chosen_duration_min": 25,
  "thumbnail_id": 15,
  "clips": [
    {{
      "start_id": 10,
      "end_id": 40,
      "kind": "story",
      "score": 0.9,
      "hook": "...",
      "reason": "...",
      "script": "2–8 предложений: связный пересказ ТОЛЬКО выбранных реплик, законченная мысль, без выдуманных фактов и без CTA"
    }}
  ]
}}

cover_lines — две короткие строки на превью, не весь title, без жёлтого кликбейта.
script — что должно прозвучать в клипе (речь стримера), не реклама и не title.
thumbnail_id — id реплики с лицом/эмоцией из выбранных клипов.
Клипы не пересекаются сильно. Не обрывай мысль.

Стрим: {source_title}
Канал: {uploader}
{skip_block}
Кандидаты:
{body}
"""

REDUCE_HYPE = """Ты монтируешь ВАЙРАЛЬНЫЙ хайлайт русскоязычного стрима (режим hype).

Сам выбери итоговую длину хайлайта от {min_min} до {max_min} минут по плотности сильных моментов и стремись примерно к {preferred_min} — это длина готового ролика, без запаса «на trim». Приветствие, прощание, хуки, заставка и переходы займут примерно {reserved_min:.1f} мин. Если сильных моментов мало, не заполняй длину проходными эпизодами.
Приоритет: тильт, ржака, клатч, драма, панчлайн, спор с чатом. Разнообразие. Короткие куски ок, но каждая мысль ЗАКОНЧЕНА (целые start_id–end_id).

Стример vs игра: только речь стримера.

Верни JSON:
{{
  "title": "кликбейт 40–70 символов, CAPS на ударных словах, по-русски, НЕ копия названия стрима",
  "title_alt": ["ещё жёстче", "второй вариант"],
  "cover_lines": ["2–5 СЛОВ", "2–5 СЛОВ"],
  "description": "хук, БЕЗ таймкодов (их проставит монтаж)",
  "chosen_duration_min": 25,
  "thumbnail_id": 15,
  "clips": [
    {{
      "start_id": 10,
      "end_id": 18,
      "kind": "rage",
      "score": 0.9,
      "hook": "...",
      "reason": "...",
      "script": "2–8 предложений: связный пересказ ТОЛЬКО выбранных реплик, законченная мысль, без выдуманных фактов и без CTA"
    }}
  ]
}}

cover_lines — две короткие ора-строки на превью, не весь title.
script — что должно прозвучать в клипе (речь стримера), не реклама и не title.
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

Сам выбери итоговую длину хайлайта от {min_min} до {max_min} минут по числу интересных законченных историй и стремись примерно к {preferred_min} — это длина готового ролика, без запаса «на trim». Приветствие, прощание, хуки, заставка и переходы займут примерно {reserved_min:.1f} мин. Если хороших историй мало, не добивай хронометраж проходными разговорами.

Верни JSON:
{{
  "title": "спокойный заголовок про истории со стрима, без ора и CAPS-кликбейта",
  "title_alt": ["вариант 2", "вариант 3"],
  "cover_lines": ["ИСТОРИИ СО СТРИМА", "тема в 2–5 слов"],
  "description": "о чём сборник, БЕЗ таймкодов (их проставит монтаж)",
  "chosen_duration_min": 25,
  "thumbnail_id": 15,
  "clips": [
    {{
      "start_id": 10,
      "end_id": 40,
      "kind": "story",
      "score": 0.9,
      "hook": "о чём история",
      "reason": "...",
      "script": "2–8 предложений: связный пересказ ТОЛЬКО выбранных реплик, законченная мысль, без выдуманных фактов и без CTA"
    }}
  ]
}}

script — что должно прозвучать в клипе (речь стримера), не реклама и не title.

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
        label="bookends",
    )
    greeting = _bookend_clip(data.get("greeting"), utterances, kind="greeting")
    farewell = _bookend_clip(data.get("farewell"), utterances, kind="farewell")
    if greeting is None:
        greeting = _fallback_edge_clip(utterances, edge="start")
    if farewell is None:
        farewell = _fallback_edge_clip(utterances, edge="end")
    return greeting, farewell


# Общие маркеры тильта/самоиронии для запасного отбора без Gemini.
_HOOK_KEYWORDS = (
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
    hook_examples: list[str] | None = None,
) -> list[HighlightClip]:
    banned = list(skip_topics or []) + list(avoid_topics or [])
    pool = _hook_pool(utterances, candidates or [], banned)
    if not pool:
        pool = [
            u
            for u in utterances
            if (u.speech_kind or "original") not in {"game_vo", "chat_read"}
            and len((u.text or "").strip()) >= 4
        ][:48]
    data: dict[str, Any] = {}
    try:
        if pool:
            data = _gemini_json(
                HOOK_PROMPT.format(
                    body=_esc(_format_hook_utterances(pool)),
                    examples_block=hook_examples_block(hook_examples),
                    skip_block=skip_prompt_block(skip_topics or [], avoid_topics or []),
                ),
                temperature=0.75,
                label="hooks",
            )
    except Exception:
        data = {}
    hooks = _hooks_from_response(data, utterances)
    if not hooks:
        hooks = _fallback_hooks(pool)
    if not hooks:
        hooks = _fallback_hooks(
            [
                u
                for u in utterances
                if (u.speech_kind or "original") not in {"game_vo", "chat_read"}
                and len((u.text or "").strip()) >= 4
            ][:48]
        )
    return _cap_hooks_total(hooks)


def pick_short_moment(
    highlight: HighlightMeta,
    utterances: list[Utterance],
    *,
    uploader: str = "",
) -> ShortPlan:
    """One short (rank 1). Prefer pick_short_moments for the full set."""
    return pick_short_moments(highlight, utterances, uploader=uploader)[0]


def pick_short_moments(
    highlight: HighlightMeta,
    utterances: list[Utterance],
    *,
    uploader: str = "",
) -> list[ShortPlan]:
    """Gemini: 1–4 super shorts; rank 1 keeps the cold-open hooks."""
    hooks = [c for c in highlight.clips if c.kind == "hook"]
    stories = _short_story_pool(highlight.clips)
    hooks_sec = sum(h.duration for h in hooks)
    remain_hooks = max(0.0, SHORT_MAX_SEC - hooks_sec - SHORT_CONCAT_PAD)
    remain_plain = max(SHORT_MIN_STORY_SEC, SHORT_MAX_SEC - SHORT_CONCAT_PAD)
    video_id = highlight.video_id or ""
    stream_url = f"https://www.youtube.com/watch?v={video_id}" if video_id else ""
    data: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    if stories:
        try:
            data = _gemini_json(
                SHORT_PROMPT.format(
                    count_min=SHORT_COUNT_MIN,
                    count_max=SHORT_COUNT_MAX,
                    count_pref=SHORT_COUNT_PREF,
                    max_sec=SHORT_MAX_SEC,
                    hooks_sec=hooks_sec,
                    remain=remain_hooks,
                    min_story=SHORT_MIN_STORY_SEC,
                    skip_min=SHORT_SKIP_START_SEC / 60.0,
                    source_title=_esc(highlight.source_title or ""),
                    uploader=_esc(uploader or ""),
                    hl_title=_esc(highlight.title or ""),
                    hooks_block=_esc(_format_short_hooks(hooks)),
                    stories_block=_esc(_format_short_stories(stories, utterances)),
                ),
                temperature=0.55,
                label="shorts",
            )
        except Exception:
            data = {}
        raw_list = data.get("shorts")
        if isinstance(raw_list, list):
            rows = [r for r in raw_list if isinstance(r, dict)]
        elif data.get("start_id") is not None:
            rows = [data]
    plans: list[ShortPlan] = []
    used: list[HighlightClip] = []
    rows.sort(key=lambda r: int(r.get("rank") or 99))
    for row in rows:
        if len(plans) >= SHORT_COUNT_MAX:
            break
        include_hooks = len(plans) == 0
        remain = remain_hooks if include_hooks else remain_plain
        story = _story_from_short_response(row, stories, utterances, remain)
        if story is None:
            continue
        if any(_story_overlap(story, prev) for prev in used):
            continue
        used.append(story)
        plans.append(
            _fill_short_plan(
                highlight,
                row,
                hooks=hooks if include_hooks else [],
                story=story,
                include_hooks=include_hooks,
                rank=len(plans) + 1,
                hooks_sec=hooks_sec if include_hooks else 0.0,
                remain_sec=remain,
                video_id=video_id,
                stream_url=stream_url,
            )
        )
    if not plans:
        story = _fallback_short_story(stories, utterances, remain_hooks) if stories else None
        plans.append(
            _fill_short_plan(
                highlight,
                data if isinstance(data, dict) else {},
                hooks=hooks,
                story=story,
                include_hooks=True,
                rank=1,
                hooks_sec=hooks_sec,
                remain_sec=remain_hooks,
                video_id=video_id,
                stream_url=stream_url,
            )
        )
    return plans


def pick_short_candidates(
    highlight: HighlightMeta,
    utterances: list[Utterance],
    *,
    uploader: str = "",
    count: int = 10,
    min_start: float = SHORT_SKIP_START_SEC,
) -> list[ShortPlan]:
    """Rank text-only short candidates for manual selection in the UI."""
    count = max(1, min(10, int(count)))
    pool = [
        c
        for c in highlight.clips
        if c.kind not in BOOKEND_KINDS and c.start >= min_start
    ]
    if not pool:
        pool = [c for c in highlight.clips if c.kind not in BOOKEND_KINDS]
    if not pool:
        return []
    video_id = highlight.video_id or ""
    stream_url = f"https://www.youtube.com/watch?v={video_id}" if video_id else ""
    rows: list[dict[str, Any]] = []
    try:
        data = _gemini_json(
            SHORT_CANDIDATES_PROMPT.format(
                count=count,
                max_sec=SHORT_MAX_SEC,
                source_title=_esc(highlight.source_title or ""),
                uploader=_esc(uploader or ""),
                hl_title=_esc(highlight.title or ""),
                stories_block=_esc(_format_short_stories(pool, utterances)),
            ),
            temperature=0.45,
            label="short_candidates",
        )
        raw = data.get("shorts")
        if isinstance(raw, list):
            rows = [r for r in raw if isinstance(r, dict)]
    except Exception:
        rows = []

    plans: list[ShortPlan] = []
    used: list[HighlightClip] = []
    rows.sort(key=lambda r: int(r.get("rank") or 99))
    for row in rows:
        if len(plans) >= count:
            break
        story = _story_from_short_response(
            row,
            pool,
            utterances,
            SHORT_MAX_SEC - SHORT_CONCAT_PAD,
            min_start=min_start,
        )
        if story is None or any(_story_overlap(story, prev) for prev in used):
            continue
        used.append(story)
        plans.append(
            _fill_short_plan(
                highlight,
                row,
                hooks=[],
                story=story,
                include_hooks=False,
                rank=len(plans) + 1,
                hooks_sec=0.0,
                remain_sec=SHORT_MAX_SEC - SHORT_CONCAT_PAD,
                video_id=video_id,
                stream_url=stream_url,
            )
        )

    for parent in sorted(pool, key=lambda c: (c.score, c.duration), reverse=True):
        if len(plans) >= count:
            break
        story = _fit_story_window(
            parent,
            utterances,
            parent.start,
            min(parent.end, parent.start + SHORT_MAX_SEC - SHORT_CONCAT_PAD),
            SHORT_MAX_SEC - SHORT_CONCAT_PAD,
            hook=parent.hook,
            reason=parent.reason,
        )
        if story is None or any(_story_overlap(story, prev) for prev in used):
            continue
        used.append(story)
        plans.append(
            _fill_short_plan(
                highlight,
                {},
                hooks=[],
                story=story,
                include_hooks=False,
                rank=len(plans) + 1,
                hooks_sec=0.0,
                remain_sec=SHORT_MAX_SEC - SHORT_CONCAT_PAD,
                video_id=video_id,
                stream_url=stream_url,
            )
        )
    return plans


def _story_overlap(a: HighlightClip, b: HighlightClip, *, pad: float = 1.0) -> bool:
    return min(a.end, b.end) - max(a.start, b.start) > pad


def _fill_short_plan(
    highlight: HighlightMeta,
    data: dict[str, Any],
    *,
    hooks: list[HighlightClip],
    story: HighlightClip | None,
    include_hooks: bool,
    rank: int,
    hooks_sec: float,
    remain_sec: float,
    video_id: str,
    stream_url: str,
) -> ShortPlan:
    title = _clip_short_title(str(data.get("title") or "").strip()) or _default_short_title(
        highlight, story
    )
    cover = [str(x).strip() for x in (data.get("cover_lines") or []) if str(x).strip()]
    while len(cover) < 2:
        cover.append(story.hook[:28] if story and story.hook else "шортс")
    script = str(data.get("script") or (story.script if story else "") or "").strip()
    if story is not None and script and script != story.script:
        from dataclasses import replace as _replace_clip

        story = _replace_clip(story, script=script)
    return ShortPlan(
        title=title,
        description=_short_description(
            str(data.get("description") or "").strip(),
            highlight=highlight,
            story=story,
            highlight_yt_id="",
        ),
        cover_lines=cover[:2],
        hooks=list(hooks),
        story=story,
        reason=str(data.get("reason") or (story.reason if story else "")),
        hooks_sec=hooks_sec,
        remain_sec=remain_sec,
        video_id=video_id,
        source_title=highlight.source_title or "",
        stream_url=stream_url,
        cta=_short_cta(str(data.get("cta") or "")),
        cta_place=_short_cta_place(str(data.get("cta_place") or "")),
        include_hooks=include_hooks,
        rank=rank,
        tags=[],
    )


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
    *,
    min_start: float = SHORT_SKIP_START_SEC,
) -> HighlightClip | None:
    start_id = data.get("start_id")
    end_id = data.get("end_id")
    times = None
    if isinstance(start_id, int) and isinstance(end_id, int):
        times = _ids_to_times(start_id, end_id, utterances)
    if times is None:
        return None
    start, end = times
    if start < min_start:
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
        script=str(data.get("script") or parent.script or ""),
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


def pick_topic_cue_spans(
    windows: list[dict[str, Any]],
) -> list[tuple[int, int] | None]:
    """One Gemini call: which cue ids in each window match that clip's topic."""
    n = len(windows)
    if not n:
        return []
    chunks: list[str] = []
    for i, win in enumerate(windows):
        cues = win.get("cues") or []
        lines = [f"## clip {i}  topic: {_esc(str(win.get('topic') or ''))}"]
        if not cues:
            lines.append("(нет кусков)")
        else:
            for row in cues:
                cid = int(row.get("id") or 0)
                text = _esc(str(row.get("text") or ""))
                lines.append(
                    f"  [{cid}] {float(row.get('start') or 0):.1f}-{float(row.get('end') or 0):.1f} {text}"
                )
        chunks.append("\n".join(lines))
    data = _gemini_json(
        TOPIC_CUE_PROMPT.format(body="\n\n".join(chunks)),
        temperature=0.15,
        label="topic_cues",
    )
    rows = data.get("clips")
    if not isinstance(rows, list):
        rows = data.get("spans")
    if not isinstance(rows, list):
        rows = data.get("items")
    if not isinstance(rows, list):
        return [None] * n
    by_i: dict[int, tuple[int, int] | None] = {}
    ordered: list[tuple[int, int] | None] = []
    for row in rows:
        if not isinstance(row, dict):
            ordered.append(None)
            continue
        first = row.get("first", row.get("start_id", row.get("first_id")))
        last = row.get("last", row.get("end_id", row.get("last_id")))
        span: tuple[int, int] | None = None
        try:
            if first is not None and last is not None:
                a, b = int(first), int(last)
                if b < a:
                    a, b = b, a
                span = (a, b)
        except (TypeError, ValueError):
            span = None
        idx_raw = row.get("i", row.get("index"))
        if idx_raw is not None:
            try:
                by_i[int(idx_raw)] = span
            except (TypeError, ValueError):
                ordered.append(span)
        else:
            ordered.append(span)
    out: list[tuple[int, int] | None] = []
    for i in range(n):
        if i in by_i:
            out.append(by_i[i])
        elif i < len(ordered):
            out.append(ordered[i])
        else:
            out.append(None)
    return out


def _fit_story_window(
    parent: HighlightClip,
    utterances: list[Utterance],
    start: float,
    end: float,
    remain: float,
    *,
    hook: str,
    reason: str,
    script: str = "",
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
        script=(script or parent.script or "").strip(),
        complete=True,
        protected=False,
        flavor=parent.flavor,
        edge_text=edge_text(utterances, start, end),
    )


def fit_short_cta(raw: str) -> str:
    """Keep on-screen hook text short enough for the 9:16 seam bar."""
    text = re.sub(r"https?://\S+", "", raw or "", flags=re.I)
    text = re.sub(r"\s+", " ", text).strip(" ")
    words = [word for word in text.split() if word]
    if len(words) > SHORT_CTA_MAX_WORDS:
        text = " ".join(words[:SHORT_CTA_MAX_WORDS])
    if len(text) > SHORT_CTA_MAX_CHARS:
        cut = text[:SHORT_CTA_MAX_CHARS]
        text = cut.rsplit(" ", 1)[0] if " " in cut else cut
        text = text.strip(" ,.—–-;:")
    return text


def _short_cta(raw: str) -> str:
    text = fit_short_cta(raw)
    blob = text.casefold().replace("ё", "е")
    banned = (
        "на канале",
        "больше истор",
        "полный хайлайт",
        "ссылк",
        "подпиш",
        "досмотр",
        "до конца",
        "не переключ",
        "на стрим",
        "заходи",
        "заходите",
        "приходи",
        "приходите",
        "загляни",
        "загляните",
        "переходи",
        "переходите",
        "смотри ",
        "смотрите ",
        "подписывай",
        "подпишись",
        "нажми",
        "жми",
    )
    if any(phrase in blob for phrase in banned):
        return ""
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
        if dur < 0.6:
            continue
        text = (u.text or "").strip()
        if len(text) < 4:
            continue
        if utterance_hits_topic(u, skip_topics or []):
            continue
        score = 0.15
        low = text.lower()
        text_hit = any(k in low for k in _HOOK_KEYWORDS) or "сосал" in low
        in_span = False
        for a, b in spans:
            if u.start >= a - 0.5 and u.end <= b + 0.5:
                in_span = True
                score += 0.25
                break
        if any(k in low for k in _HOOK_KEYWORDS):
            score += 0.45
        if "сосал" in low:
            score += 0.5
        events = u.events or []
        if (text_hit or in_span) and "laughter" in events:
            score += 0.12
        if (text_hit or in_span) and "scream" in events:
            score += 0.1
        if dur <= 4.0:
            score += 0.1
        elif dur > 8.0:
            score -= 0.05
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
    seen: set[tuple[int, str]] = set()
    for raw in raw_list:
        if not isinstance(raw, dict):
            continue
        clip = _clip_from_ids({**raw, "kind": "hook"}, utterances)
        if not clip:
            continue
        flavor = str(raw.get("flavor") or "funny").lower()
        if flavor not in {"funny", "cringe", "rage"}:
            flavor = "funny"
        quote = _hook_quote_from_raw(raw, utterances)
        if quote:
            clip.hook = quote[:80]
        clip.kind = "hook"
        clip.protected = True
        clip.flavor = flavor
        if clip.reason:
            clip.reason = f"{flavor}: {clip.reason}"
        else:
            clip.reason = flavor
        key = (int(round(clip.start * 10)), (clip.hook or "").casefold()[:40])
        if key in seen:
            continue
        seen.add(key)
        out.append(clip)
    return out


def _hook_quote_from_raw(raw: dict[str, Any], utterances: list[Utterance]) -> str:
    quote = str(raw.get("quote") or "").strip().strip("«»\"“”")
    part = str(raw.get("part") or "").strip().lower()
    start_id = raw.get("start_id")
    brick = None
    if isinstance(start_id, int):
        brick = next((u for u in utterances if u.id == start_id), None)
    phrases = split_hook_phrases(brick.text) if brick else []
    part_quote = ""
    if part and part[0].isalpha() and phrases:
        idx = ord(part[0]) - ord("a")
        if 0 <= idx < len(phrases):
            part_quote = phrases[idx]
    if brick and quote and locate_quote(brick.text or "", quote) is not None:
        return quote
    if part_quote:
        return part_quote
    if not quote:
        quote = str(raw.get("hook") or "").strip()
    if brick and quote and locate_quote(brick.text or "", quote) is None and phrases:
        quote = max(
            phrases,
            key=lambda p: len(set(_hook_words_local(p)) & _hook_words_local(quote)),
        )
    return quote


def _hook_words_local(text: str) -> set[str]:
    return set(re.findall(r"[а-яёa-z0-9]+", (text or "").lower()))


def _fallback_hooks(pool: list[Utterance]) -> list[HighlightClip]:
    ranked = sorted(pool, key=lambda u: _fallback_hook_score(u), reverse=True)
    out: list[HighlightClip] = []
    flavors = ("funny", "cringe", "rage", "funny", "cringe", "funny", "rage", "funny")
    for i, u in enumerate(ranked[:8]):
        phrase = _best_fallback_phrase(u)
        flavor = flavors[i % len(flavors)]
        low = phrase.lower()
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
                hook=phrase[:80],
                reason=f"{flavor}: эвристика холодного открытия",
                complete=True,
                protected=True,
                flavor=flavor,
                edge_text={"start": phrase[:80], "end": phrase[-80:]},
            )
        )
    return out


def _best_fallback_phrase(u: Utterance) -> str:
    phrases = split_hook_phrases(u.text or "") or [(u.text or "").strip()]
    return max(phrases, key=_phrase_hook_score)


def _phrase_hook_score(text: str) -> float:
    score = 0.1
    low = (text or "").lower()
    words = low.split()
    if 2 <= len(words) <= 12:
        score += 0.25
    if "сосал" in low:
        score += 1.0
    if any(k in low for k in _HOOK_KEYWORDS):
        score += 0.4
    return score


def _fallback_hook_score(u: Utterance) -> float:
    score = _phrase_hook_score(u.text or "")
    if (u.events or []) and any(k in (u.text or "").lower() for k in _HOOK_KEYWORDS):
        score += 0.15
    return score


def _cap_hooks_total(hooks: list[HighlightClip]) -> list[HighlightClip]:
    out: list[HighlightClip] = []
    total = 0.0
    for clip in hooks:
        # Long ASR bricks will be trimmed at snap; don't drop the rest of the cold open.
        dur = min(clip.duration, HOOK_CLIP_MAX)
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
    if not windows:
        return []
    skip_block = skip_prompt_block(skip_topics or [], avoid_topics or [])
    workers = min(gemini_map_concurrency(), len(windows))
    found: list[Candidate] = []
    done = 0

    def one(window: list[Utterance]) -> list[Candidate]:
        check_cancelled()
        body = _format_utterances(window)
        data = _gemini_json(
            MAP_PROMPT.format(body=_esc(body), skip_block=skip_block),
            temperature=0.4,
            label="map",
        )
        out: list[Candidate] = []
        for raw in data.get("candidates") or []:
            cand = _candidate_from_ids(raw, utterances)
            if cand:
                out.append(cand)
        return out

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(one, window) for window in windows]
        try:
            for fut in as_completed(futs):
                check_cancelled()
                found.extend(fut.result())
                done += 1
                if on_progress:
                    on_progress(done, len(windows))
        except Exception:
            for fut in futs:
                fut.cancel()
            raise
    return _merge_candidates(found)


def reduce_highlight(
    utterances: list[Utterance],
    candidates: list[Candidate],
    *,
    mode: Mode,
    min_min: int,
    max_min: int,
    preferred_min: int,
    reserved_min: float,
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
            min_min=min_min,
            max_min=max_min,
            preferred_min=preferred_min,
            reserved_min=reserved_min,
            source_title=safe_title,
            uploader=safe_uploader,
            body=_esc(body),
            skip_block=skip_block,
        )
        temperature = 0.85
    elif mode == "stories":
        prompt = REDUCE_STORIES.format(
            min_min=min_min,
            max_min=max_min,
            preferred_min=preferred_min,
            reserved_min=reserved_min,
            source_title=safe_title,
            uploader=safe_uploader,
            body=_esc(body),
            skip_block=skip_block,
        )
        temperature = 0.45
    else:
        prompt = REDUCE_MIX.format(
            min_min=min_min,
            max_min=max_min,
            preferred_min=preferred_min,
            reserved_min=reserved_min,
            source_title=safe_title,
            uploader=safe_uploader,
            body=_esc(body),
            skip_block=skip_block,
        )
        temperature = 0.7
    data = _gemini_json(prompt, temperature=temperature, label=f"reduce_{mode}")
    try:
        chosen_duration = float(data.get("chosen_duration_min") or 0)
    except (TypeError, ValueError):
        chosen_duration = 0.0
    clips = []
    for raw in data.get("clips") or []:
        clip = _clip_from_ids(raw, utterances)
        if clip:
            clips.append(clip)
    if not clips:
        raise RuntimeError(f"Gemini не выбрал клипы для режима {mode}.")
    if chosen_duration <= 0:
        chosen_duration = reserved_min + sum(clip.duration for clip in clips) / 60.0
    chosen_duration = max(float(min_min), min(float(max_min), chosen_duration))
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
        tags=[],
        thumbnail_start=float(thumb_t),
        clips=clips,
        source_title=source_title,
        target_duration_min=chosen_duration,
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


def _format_hook_utterances(batch: list[Utterance]) -> str:
    letters = "abcdefghijklmnopqrstuvwxyz"
    lines: list[str] = []
    for u in batch:
        bonus = ""
        if u.events:
            bonus = f" бонус={','.join(u.events)} (не хук само по себе)"
        lines.append(
            f"[{u.id}] {format_ts_short(u.start)}-{format_ts_short(u.end)} "
            f"speech={u.speech_kind or 'original'}{bonus}"
        )
        lines.append(f"  текст: {u.text}")
        phrases = split_hook_phrases(u.text or "")
        if phrases:
            bits = " | ".join(
                f"{letters[i]}) «{p}»" for i, p in enumerate(phrases[:12])
            )
            lines.append(f"  куски: {bits}")
    text = "\n".join(lines)
    if len(text) > 120_000:
        text = text[:120_000]
    return text


def _format_utterances(batch: list[Utterance]) -> str:
    lines = []
    for u in batch:
        role = u.role or "unknown"
        sp = u.speaker or "unknown"
        ev = ",".join(u.events) if u.events else "-"
        sk = u.speech_kind or "original"
        extra = f" бонус={ev}" if ev != "-" else "бонус=-"
        lines.append(
            f"[{u.id}] role={role} speaker={sp} speech={sk} "
            f"{format_ts_short(u.start)}-{format_ts_short(u.end)} "
            f"{extra} | {u.text}"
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
        script=str(raw.get("script") or "").strip(),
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


_active_model: str | None = None
_logged_model_lock = threading.Lock()
_limit_notices: set[tuple[str, str, str]] = set()


def _note_gemini_model(model: str, key: str = "") -> None:
    global _active_model
    with _logged_model_lock:
        kid = api_key_id(key) if key else ""
        for item in [row for row in _limit_notices if row[0] == model and (not kid or row[2] == kid)]:
            _limit_notices.discard(item)
        if _active_model != model:
            if _active_model:
                print(f"Gemini: {model} (было {_active_model})")
            else:
                print(f"Gemini: {model}")
            _active_model = model


def _note_gemini_limit(
    model: str,
    kind: str,
    fallback: str | None,
    why: str = "",
    *,
    key: str = "",
) -> None:
    kid = api_key_id(key) if key else ""
    notice = (model, kind, kid)
    with _logged_model_lock:
        if notice in _limit_notices:
            return
        _limit_notices.add(notice)
        who = f"{model}[{kid}]" if kid else model
        extra = f", беру {fallback}" if fallback else ""
        detail = f" — {why}" if why else ""
        print(f"Gemini {who}: лимит {kind.upper()}{extra}{detail}")


def _note_gemini_wait(model: str, wait_s: float, *, key: str = "") -> None:
    kid = api_key_id(key) if key else ""
    notice = (model, "rpm-wait", kid)
    with _logged_model_lock:
        if notice in _limit_notices:
            return
        _limit_notices.add(notice)
        who = f"{model}[{kid}]" if kid else model
        print(f"Gemini {who}: лимит RPM — жду {wait_s:.0f}с и пробую снова")


def _err_snippet(exc: BaseException, limit: int = 140) -> str:
    return " ".join(str(exc).split())[:limit]


def _gemini_json(
    prompt: str,
    *,
    temperature: float,
    label: str = "",
) -> dict[str, Any]:
    keys = resolve_keys()
    models = gemini_models()
    last_err: Exception | None = None
    deadline = time.monotonic() + 300.0
    rpm_waits = 0
    empty_fails = 0
    last_key = keys[0]
    while time.monotonic() < deadline:
        check_cancelled()
        pairs = ready_pairs(keys, models)
        if not pairs:
            wait = wait_s_pairs(keys, models)
            if wait is None:
                break
            sleep_until(min(wait, 15.0))
            continue
        key, model = pairs[0]
        if key != last_key:
            note_key_swap(last_key, key, "другой ключ готов")
            last_key = key
            rpm_waits = 0
            empty_fails = 0
        client = client_for(key)
        use_temp = True
        switched = False
        for attempt in range(3):
            started = time.perf_counter()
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
                log_gemini_request(
                    source="selector",
                    label=label,
                    key=key,
                    model=model,
                    prompt=prompt,
                    attempt=attempt + 1,
                    ok=True,
                    elapsed_ms=(time.perf_counter() - started) * 1000.0,
                    response_chars=len(text),
                )
                _note_gemini_model(model, key)
                note_success(key, model)
                return data
            except Exception as exc:
                last_err = exc
                log_gemini_request(
                    source="selector",
                    label=label,
                    key=key,
                    model=model,
                    prompt=prompt,
                    attempt=attempt + 1,
                    ok=False,
                    elapsed_ms=(time.perf_counter() - started) * 1000.0,
                    error=str(exc),
                )
                msg = str(exc).lower()
                if use_temp and any(
                    w in msg
                    for w in ("temperature", "sampling", "thinking_level", "not supported")
                ):
                    use_temp = False
                    continue
                quota = classify_quota(exc)
                if quota:
                    kind, wait_s = quota
                    if kind != "rpd" and rpm_waits < 1:
                        rpm_waits += 1
                        _note_gemini_wait(model, wait_s, key=key)
                        sleep_until(min(max(wait_s, 5.0), 30.0))
                        continue
                    block_pair(key, model, kind, wait_s)
                    nxt = next_pair(keys, models, key, model)
                    fallback = (
                        f"{nxt[1]}[{api_key_id(nxt[0])}]" if nxt else None
                    )
                    _note_gemini_limit(
                        model,
                        kind,
                        fallback,
                        _err_snippet(exc),
                        key=key,
                    )
                    if nxt and nxt[0] != key:
                        note_key_swap(key, nxt[0], f"лимит {kind.upper()}")
                    switched = True
                    break
                if "not found" in msg or ("invalid" in msg and "model" in msg):
                    skip_missing_pair(key, model)
                    switched = True
                    break
                empty_fails += 1
                if empty_fails >= 3:
                    block_pair(key, model, "rpm", 20.0)
                    with _logged_model_lock:
                        print(
                            f"Gemini {model}[{api_key_id(key)}]: "
                            f"пустой/битый ответ x3 — пробую другую"
                        )
                    switched = True
                    break
                sleep_backoff(attempt, base=3.0)
        if switched:
            rpm_waits = 0
            empty_fails = 0
            continue
    raise RuntimeError(f"Gemini не ответил: {last_err}")
