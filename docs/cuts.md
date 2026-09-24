# Нарезка: snap, тишина, фейды

После Gemini клипы ещё живут на таймкодах стрима. Этот слой делает так, чтобы склейка не резала слова, не держала минуту колы и не гасила звук на последнем слоге.

Модули: [`snap.py`](../src/highlight/snap.py), [`vad_snap.py`](../src/highlight/vad_snap.py), [`word_snap.py`](../src/highlight/word_snap.py), [`speech_trim.py`](../src/highlight/speech_trim.py), [`clip_verify.py`](../src/highlight/clip_verify.py), кусок [`editor.py`](../src/highlight/editor.py).

## Порядок в пайплайне

Для обычной сборки (не `--keep-plan`):

1. `snap_clips` / `snap_hooks` / `snap_bookend` — целые реплики ASR.
2. `refine_clips_with_vad` — Silero, только наружу.
3. `trim_highlight_clips` — Gemini по `cues.json`: какая непрерывная тема.
4. `refine_clips_with_words` — word timestamps на краях.
5. `clamp_fades_to_speech`.
6. `split_clips_on_local_speech` — второй Whisper + Silero VAD внутри уже выбранного клипа.
7. снова `refine_clips_with_words` (новые края после разреза) и `clamp_fades_to_speech`.
8. если сумма клипов **< 20 мин** — `fill_from_candidates(..., by_time=True)`: неиспользованные истории по времени стрима, без cue-trim. На добор — word-snap и мягкий split (те же 8 с).
9. `drop_empty_hooks`.
10. `enforce_non_hook_disjoint`.
11. `verify_highlight_clips` — Whisper окна клипа vs поле `script`, край двигается по cue (до 3 кругов). Greeting/hook/farewell не гоняем.
12. снова `enforce_non_hook_disjoint`; если сумма > потолка — `fit_clip_budget`.

`--keep-plan` собирает ровно по таймкодам из `highlight.json`: никаких нейросетей (ни VAD, ни Whisper, ни Gemini) и никакого пересчёта краёв — разрез 1-в-1 как в превью 240p. Добор на `--keep-plan` не трогает: это финальная нарезка 1080p.

## Snap к репликам

История = **одна тема**, один `start_id`–`end_id`. Соседние сюжеты не склеиваются (`merge_neighbors` не клеит `story`).

- Потолок сюжета: `STORY_CLIP_MAX_SEC` = 330 с (5.5 мин).
- Дотянуть окно кандидата: максимум `STORY_EXTEND_SEC` = 75 с.
- После последней реплики: `SPEECH_END_PAD` 0.55 с. Если до следующей пауза > `TAIL_SILENCE_GAP` 0.8 с — хвост ещё до `TAIL_SILENCE_PAD` **3.5 с** (не 7). VAD идёт по голосу и останавливается за `NEXT_UTTERANCE_GUARD` 0.15 с до следующей реплики.

Хук = **одна** реплика: `[u.start − PAD_BEFORE, u.end + PAD_AFTER]` (0.12 / 0.55 с). Реплика, которая стартует ровно в конец панчлайна, считается следующей; в неё не заезжаем дальше `HOOK_SYLLABLE_BLEED` 0.12 с. `end = start + 4` запрещён.

Greeting/farewell без 3.5-секундного хвоста, потолок 30 / 25 с.

`enforce_non_hook_disjoint`: greeting, story, hype, farewell не пересекаются по **исходному** времени. Конфликт режется по границам целых реплик или клип выбрасывается. Только `hook` может повторять основную часть.

## VAD

Silero смотрит `audio.wav`. Имеет право только **расширить** клип (start раньше, end позже), никогда сжать внутрь текущей реплики Whisper. Окно: `VAD_EDGE_PAD` 2.5 с наружу, lookahead хвоста 2.5 с.

Если пауза до следующей реплики короче 0.15 с, клип держит `ceil_end` — не лезет в чужую фразу.

## Word-snap

На краях клипа (±`WORD_EDGE_WINDOW` 1.2 с) ещё раз гоняется Whisper с word timestamps. Граница не ставится серединой слова.

## Cue-trim (тема)

`cues.json` — мелкие куски, не крупные utterances. Если файла нет, берутся utterances.

`trim_highlight_clips` для **средних** клипов (не hook/greeting/farewell) одним JSON просит Gemini: `first`/`last` cue id, которые относятся к теме клипа. Края с чужой темой снимаются, середину дырявить нельзя.

Затем `pad_speech_edges`: оставить ~1 с тишины до/после нужной речи (`EDGE_SILENCE_SEC`) или середину промежутка до соседнего cue, если пауза короче секунды.

## Split по тишине

Два уровня.

### По уже известным репликам

`split_clips_on_silence`: если между cue/utterance дырка **> 8 с** (`MAX_INTERNAL_SILENCE_SEC`), клип распадается. Стык в паузе: конец куска = конец речи + `WORD_END_SLACK` 0.35 с + `SPLIT_KEEP_PAUSE_SEC` 1.2 с, начало следующего = следующая речь − 1.2 с. Куски короче ~2.4 с сливаются обратно. Если рез попал внутрь слова — край сдвигается на `word.start` / `word.end`.

Это **не** видело тишину внутри одной длинной utterance (стример пьёт колу 20 с, Whisper отдал один блок).

### Local Whisper на выбранном клипе

`split_clips_on_local_speech`: для каждого среднего клипа длиннее порога —

- Silero VAD этого окна — **сигнал разреза**;
- word timestamps — только veto: если в «тишине» есть слово, дырку не режем.

Режется только дырка без голоса и без слов **≥ 8 с** (кола, не «эээ»). Смех, «мм», всхлип без слов по VAD **не** режутся. Пауза 4 с клип не делит.

Нет `audio.wav` → fallback на `split_clips_on_silence`.

Bookends и hooks не сплитятся (`BOOKEND_KINDS`).

Стык после разреза: `join=skip` — короткий чёрный dip (`SKIP_DIP_SEC` 0.3 с) + afade (`SKIP_AFADE_SEC` 0.5 с), без SNAP_HEAD. Это не «дырка в истории», а склейка двух кусков одной темы без мёртвого воздуха. В таймкодах куски с одним `hook` не дублируются: остаётся первая глава и первая ссылка «На стриме».

## Фейды

Раньше afade 0.6 с ставился от **файла** клипа — и мог съесть последнее слово, если pad был меньше 0.6 с.

Сейчас `clamp_fades_to_speech`:

- `speech_start` / `speech_end` — желаемая речь;
- `fade_in` = min(0.6, pad до речи);
- `fade_out` = min(0.6, pad после речи);
- если рез на слове (pad ≈ 0) — клик ~0.04 с, не 0.6 с.

Хуки: без 120 мс audio fade, только click 20 мс, чтобы не есть слог. Тело: `AUDIO_XFADE` 0.12 с, если pad позволяет. Конец ролика: `END_FADE_SEC` 2.6 с в чёрный.

## Почему хайлайт короче цели

Пример: Gemini вернул `chosen_duration_min: 29`, в `highlight.json` сумма клипов ещё большая, а `highlight.mp4` был ~9 мин.

Цепочка ужимает **после** reduce:

- cue-trim снимает приветствия/следующую тему с краёв истории (край — граница предложения; кирпичи ASR > 7 с предварительно режутся на предложения `split_long_fragments`, а `topic_trim_cue_med` в edge_debug заставляет перетримать, если куски стали мельче);
- split выкидывает внутренние паузы ≥ 8 с;
- VAD на краях не добавляет материал, только двигает край.

`fill_from_candidates` до trim — страховка, если Gemini уже отдал меньше 20 мин. После trim+split, если сумма снова **< 20 мин**, второй добор: неиспользованные кандидаты **по `start` стрима**, целая история (`snap_range`, минимум `STORY_FILL_MIN_SEC`), без пересечений, вставка в середину по времени стрима. Хуки / приветствие / прощание не переставляются. На добор — word-snap и мягкий split, **без** повторного cue-trim (он съедает края). Стоп при ≥ 20 мин, цель ~25, потолок 30. Если после trim всё ещё длиннее 30 — слабые клипы выкидываются. Кандидатов не хватило — лог, материал не выдумываем.

`--keep-plan` добор не запускает. Уже залитый короткий ролик сам не вырастет: нужна сборка без `--keep-plan`.

## Отладка краёв

`highlight/edges.json` и лог `края клипов:`: covering utterance, whisper vs clip end, gap, vad+, pad, `join`, `word=`.

`edge_debug.join = skip` — стык после вырезания тишины.
